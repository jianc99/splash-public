#pragma clang fp reassociate(off)
#include "metal/kernels/common/trellis_staged.h"

// Two planes, high then low. Matrix tiles pad each plane to a multiple of
// 16 rows, or 8 when both planes fit in one fragment. Prefill dispatches exactly the live rows.
kernel void trellis_rotate_rows(device const bfloat *input [[buffer(0)]], device const uint *signs [[buffer(1)]],
                                device bfloat *rotated [[buffer(2)]], constant TrellisPrefillParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint2 grid [[threadgroups_per_grid]], uint2 threads [[threads_per_threadgroup]]) {
  threadgroup float tmp[TRELLIS_SCRATCH];
  const uint size = p.projection.rot_in, k = p.projection.input_size, base = group.x * size;
  auto hi = rotated + ulong(group.y) * k;
  auto lo = hi + ulong(grid.y) * k;
  if (group.y >= p.rows) {
    for (uint i = tid; i < size; i += threads.x) hi[base + i] = lo[base + i] = 0;
    return;
  }
  trellis_rotate_row(input + ulong(group.y) * k, signs, hi, lo, base, size, tid, threads.x, tmp);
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

template <bool Residual>
inline void trellis_matrix_tile(device bfloat *hi, device const uint *tiles, device const uint *signs,
                                device const float *scales, device bfloat *out, device const bfloat *residual,
                                constant TrellisPrefillParams &p, uint2 group, uint tid, threadgroup float *parts) {
  const uint k = p.projection.input_size, code = p.projection.code;
  const uint first = group.x * TRELLIS_THREADS, row = group.y * kMatrixFragmentRows;
  const uint live = min(p.rows - row, TRELLIS_MATRIX_ROWS);
  // Only a batch of at most eight rows places both planes in one
  // fragment. A short tail of a larger batch still uses two fragments.
  const uint rows = min(p.rows, TRELLIS_MATRIX_ROWS);
  const uint blocks = (p.rows + kMatrixFragmentRows - 1) / kMatrixFragmentRows;
  const uint stride = p.rows <= kMatrixFragmentRows / 2 ? kMatrixFragmentRows / 2 : blocks * kMatrixFragmentRows;
  hi += ulong(row) * k;
  auto lo = hi + ulong(stride) * k;
  if (k % 64) trellis_matrix_sums<32>(hi, lo, tiles, k, code, rows, first, tid, parts);
  else trellis_matrix_sums<64>(hi, lo, tiles, k, code, rows, first, tid, parts);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  trellis_finish<kMatrixFragmentRows, TRELLIS_MATRIX_SPLITS, TRELLIS_MATRIX_THREADS / 32>(
      hi, lo, signs, scales, code, k, first, live, tid, parts, [&](uint r, uint c, float v) {
    const ulong at = ulong(row + r) * p.projection.out_stride + p.projection.out_offset + first + c;
    if constexpr (Residual) v += float(residual[at]);
    out[at] = bfloat(v);
  });
}

kernel void trellis_matrix(TRELLIS_PREFILL_ARGS, constant TrellisPrefillParams &p [[buffer(5)]],
                           TRELLIS_PREFILL_GROUP) {
  threadgroup float parts[TRELLIS_MATRIX_SPLITS * TRELLIS_THREADS * TRELLIS_MATRIX_ROWS];
  trellis_matrix_tile<false>(rotated, tiles, signs, scales, out, rotated, p, group, tid, parts);
}
kernel void trellis_matrix_r(TRELLIS_PREFILL_ARGS, device const bfloat *residual [[buffer(5)]],
                             constant TrellisPrefillParams &p [[buffer(6)]], TRELLIS_PREFILL_GROUP) {
  threadgroup float parts[TRELLIS_MATRIX_SPLITS * TRELLIS_THREADS * TRELLIS_MATRIX_ROWS];
  trellis_matrix_tile<true>(rotated, tiles, signs, scales, out, residual, p, group, tid, parts);
}
#undef TRELLIS_PREFILL_ARGS
#undef TRELLIS_PREFILL_GROUP

// The indexer's narrow FP32 projection uses no device scratch. After the
// input transform, eight lanes share each output and sum their K slices
// in float. Each lane keeps the same four-element position in every tile.
kernel void trellis_index_f32(device const bfloat *input, device const uint *tiles, device const uint *signs,
                               device const float *scales, device float *out, constant TrellisParams &p,
                               uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup float tmp[TRELLIS_SCRATCH];
  const uint k = p.input_size;
  input += ulong(group.y) * k;
  const auto store = [&](uint i, float value) { tmp[i] = value; };
  if (k == 2048) trellis_rotate_large<2, true>(input, signs, tid, tmp, store);
  else trellis_rotate_large<4, true>(input, signs, tid, tmp, store);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint first = group.x * TRELLIS_THREADS, row = first + tid / 8, quad = tid % 4;
  const auto strip = tiles + ulong(row / 16) * (k / 16) * TrellisT6;
  float4 sum = 0;
  // Both index widths are multiples of 64. Two lanes split the groups
  // of four tiles while keeping their quad in the rotated input.
  for (uint i = (tid % 8 / 4) * 4; i < k / 16; i += 8) {
    const auto tile = reinterpret_cast<device const uint4 *>(strip + i * TrellisT6);
    const uint4 bytes = trellis_bytes(tile, TrellisT6, row % 16, quad);
#pragma unroll
    for (ushort t = 0; t < 4; ++t) {
      const float4 w = float4(as_type<uchar4>(bytes[t])) - trellis_centre(TrellisT6);
      sum += w * reinterpret_cast<threadgroup float4 *>(tmp)[(i + t) * 4 + quad];
    }
  }
  float v = (sum.x + sum.y) + (sum.z + sum.w);
#pragma unroll
  for (ushort d = 1; d < 8; d *= 2) v += simd_shuffle_xor(v, d);
  // Finish reading the rotated input before reusing its storage for output sums.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid % 8 == 0) tmp[tid / 8] = v * scales[row];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32) {
    float4 a;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) a[j] = tmp[tid + j * 32];
    a = hadamard4(hadamard32(a, tid));
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint c = first + j * 32 + tid;
      const ulong at = ulong(group.y) * p.out_stride + p.out_offset + c;
      out[at] = trellis_signed(a[j] * rsqrt(float(TRELLIS_THREADS)), signs + k / 32, c);
    }
  }
}
