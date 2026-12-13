#pragma clang fp reassociate(off)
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
#undef TRELLIS_PREFILL_ARGS
#undef TRELLIS_PREFILL_GROUP
