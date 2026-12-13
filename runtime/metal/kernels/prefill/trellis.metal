#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/trellis_staged.h"

// One rotation block of one row. The scratch holds the high plane followed
// by the low plane, each [rows, input_size], with no row padding.
kernel void trellis_rotate_rows(device const bfloat *input [[buffer(0)]], device const uint *signs [[buffer(1)]],
                                device bfloat *rotated [[buffer(2)]], constant TrellisPrefillParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[TRELLIS_SCRATCH];
  const uint size = p.projection.rot_in, k = p.projection.input_size;
  auto hi = rotated + ulong(group.y) * k;
  trellis_rotate_row(input + ulong(group.y) * k, signs, hi, hi + ulong(p.rows) * k, group.x * size, size, tid, tmp);
}

template <bool Residual>
inline void trellis_prefill_tile(device bfloat *rotated, device const uint *tiles, device const uint *signs,
                                 device const float *scales, device bfloat *out, device const bfloat *residual,
                                 constant TrellisPrefillParams &p, uint2 group, uint tid, threadgroup half *stage) {
  const uint first = group.x * TRELLIS_THREADS, row = group.y * TRELLIS_PREFILL_ROWS;
  const uint k = p.projection.input_size, rows = min(p.rows - row, TRELLIS_PREFILL_ROWS);
  auto hi = rotated + ulong(row) * k;
  trellis_staged<TRELLIS_PREFILL_ROWS>(hi, hi + ulong(p.rows) * k, tiles, signs, scales, p.projection.code, k,
                                       first, rows, tid, stage, [&](uint r, uint c, float v) {
    const ulong at = ulong(row + r) * p.projection.out_stride + p.projection.out_offset + first + c;
    if constexpr (Residual) v += float(residual[at]);
    out[at] = bfloat(v);
  });
}

#define TRELLIS_PREFILL_ARGS                                                                                          \
  device bfloat *rotated [[buffer(0)]], device const uint *tiles [[buffer(1)]], device const uint *signs [[buffer(2)]], \
      device const float *scales [[buffer(3)]], device bfloat *out [[buffer(4)]]
#define TRELLIS_PREFILL_GROUP uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void trellis_prefill(TRELLIS_PREFILL_ARGS, constant TrellisPrefillParams &p [[buffer(5)]],
                            TRELLIS_PREFILL_GROUP) {
  threadgroup half stage[kTrellisStages];
  trellis_prefill_tile<false>(rotated, tiles, signs, scales, out, rotated, p, group, tid, stage);
}
kernel void trellis_prefill_r(TRELLIS_PREFILL_ARGS, device const bfloat *residual [[buffer(5)]],
                              constant TrellisPrefillParams &p [[buffer(6)]], TRELLIS_PREFILL_GROUP) {
  threadgroup half stage[kTrellisStages];
  trellis_prefill_tile<true>(rotated, tiles, signs, scales, out, residual, p, group, tid, stage);
}

// The GGUF decode fragment keeps the weights in registers for up to 16 rows.
// Four 32-column fragments meet after K for the output rotation. Each row
// plane is tightly packed, so the left operand must stop at the live row count.
template <bool Residual>
inline void trellis_matrix_tile(device bfloat *hi, device const uint *tiles, device const uint *signs,
                                device const float *scales, device bfloat *out, device const bfloat *residual,
                                constant TrellisPrefillParams &p, uint first, uint tid, threadgroup float *parts) {
  static_assert(TRELLIS_MATRIX_ROWS == kMatrixFragmentRows && TRELLIS_THREADS == 4 * GGUF_COLUMN_COLUMNS);
  constexpr uint splits = TRELLIS_MATRIX_SPLITS;
  const uint part = tid / TRELLIS_THREADS, sg = tid % TRELLIS_THREADS / 32;
  const auto coord = matrix_coord(tid % 32);
  const uint k = p.projection.input_size, code = p.projection.code, rows = p.rows;
  auto lo = hi + ulong(rows) * k;
  const auto input = [&](device bfloat *x, uint pos) {
    auto a = tensor(x, dextents<int, 2>{int(k), int(rows)}, array<int, 2>{1, int(k)});
    return a.template slice<kMatrixStep, dynamic_extent>(pos, 0);
  };
  StagedMatmul<kMatrixFragmentRows, GGUF_COLUMN_COLUMNS, kMatrixStep> op;
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(input(hi, 0)), decltype(right), float>();
  gguf_zero(acc);
  for (uint pos = part * kMatrixStep; pos < k; pos += splits * kMatrixStep) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint c = first + sg * GGUF_COLUMN_COLUMNS + coord.y + 8 * j;
      const auto t = tiles + (ulong(c / 16) * (k / 16) + pos / 16) * trellis_words(code);
      const half4 values = trellis_weights(t, code, c % 16, coord.x / 4);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) right[4 * j + i] = values[i];
    }
    auto a = input(hi, pos), b = input(lo, pos);
    op.run(a, right, acc);
    op.run(b, right, acc);
  }
  gguf_elements(acc, [&](uint r, uint c, float value) {
    if (r < rows) parts[(part * kMatrixFragmentRows + r) * TRELLIS_THREADS + sg * GGUF_COLUMN_COLUMNS + c] = value;
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  trellis_finish<kMatrixFragmentRows, splits>(hi, lo, signs, scales, code, k, first, rows, tid, parts,
                                             [&](uint r, uint c, float v) {
    const ulong at = ulong(r) * p.projection.out_stride + p.projection.out_offset + first + c;
    if constexpr (Residual) v += float(residual[at]);
    out[at] = bfloat(v);
  });
}

kernel void trellis_matrix(TRELLIS_PREFILL_ARGS, constant TrellisPrefillParams &p [[buffer(5)]],
                           TRELLIS_PREFILL_GROUP) {
  threadgroup float parts[TRELLIS_MATRIX_SPLITS * TRELLIS_THREADS * TRELLIS_MATRIX_ROWS];
  trellis_matrix_tile<false>(rotated, tiles, signs, scales, out, rotated, p, group.x * TRELLIS_THREADS, tid, parts);
}
kernel void trellis_matrix_r(TRELLIS_PREFILL_ARGS, device const bfloat *residual [[buffer(5)]],
                             constant TrellisPrefillParams &p [[buffer(6)]], TRELLIS_PREFILL_GROUP) {
  threadgroup float parts[TRELLIS_MATRIX_SPLITS * TRELLIS_THREADS * TRELLIS_MATRIX_ROWS];
  trellis_matrix_tile<true>(rotated, tiles, signs, scales, out, residual, p, group.x * TRELLIS_THREADS, tid, parts);
}
#undef TRELLIS_PREFILL_ARGS
#undef TRELLIS_PREFILL_GROUP
