#include "metal/kernels/common/trellis.h"

// A block of 128 columns shares its input transform. Projection offsets
// are destination coordinates only, including when adding a residual.
template <class Out, bool Residual>
inline void trellis_linear_tile(device const bfloat *input, device const uint *tiles, device const uint *signs,
                                device const float *scales, device Out *output, device const bfloat *residual,
                                constant TrellisParams &p, uint2 group, uint tid, threadgroup float *scratch) {
  const uint first = group.x * TRELLIS_THREADS;
  float value = trellis_project128(input + ulong(group.y) * p.input_size, tiles, signs, scales, p.code,
                                   p.input_size, p.rot_in, first, tid, scratch);
  const ulong at = ulong(group.y) * p.out_stride + p.out_offset + first + tid;
  if constexpr (Residual) value += float(residual[at]);
  output[at] = Out(value);
}

#define TRELLIS_ARGS(Out)                                                                                             \
  device const bfloat *input [[buffer(0)]], device const uint *tiles [[buffer(1)]], device const uint *signs [[buffer(2)]], \
      device const float *scales [[buffer(3)]], device Out *output [[buffer(4)]]
#define TRELLIS_GROUP uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

kernel void trellis_linear(TRELLIS_ARGS(bfloat), constant TrellisParams &p [[buffer(5)]], TRELLIS_GROUP) {
  threadgroup float scratch[TRELLIS_SCRATCH];
  trellis_linear_tile<bfloat, false>(input, tiles, signs, scales, output, input, p, group, tid, scratch);
}
kernel void trellis_linear_f32(TRELLIS_ARGS(float), constant TrellisParams &p [[buffer(5)]], TRELLIS_GROUP) {
  threadgroup float scratch[TRELLIS_SCRATCH];
  trellis_linear_tile<float, false>(input, tiles, signs, scales, output, input, p, group, tid, scratch);
}
kernel void trellis_linear_r(TRELLIS_ARGS(bfloat), device const bfloat *residual [[buffer(5)]],
                             constant TrellisParams &p [[buffer(6)]], TRELLIS_GROUP) {
  threadgroup float scratch[TRELLIS_SCRATCH];
  trellis_linear_tile<bfloat, true>(input, tiles, signs, scales, output, residual, p, group, tid, scratch);
}
#undef TRELLIS_ARGS
#undef TRELLIS_GROUP
