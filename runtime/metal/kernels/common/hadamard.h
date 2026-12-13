#pragma once
#include <metal_stdlib>

using namespace metal;

// Unnormalized Walsh-Hadamard butterflies. Callers choose where to apply
// signs and normalization and which dimensions live in each lane.
inline float4 hadamard4(float4 v) {
  const float2 a(v.x + v.y, v.x - v.y), b(v.z + v.w, v.z - v.w);
  return float4(a + b, a - b);
}

// One transform per component, across a 32-lane simdgroup.
template <class T>
inline T hadamard32(T v, uint lane) {
#pragma unroll
  for (ushort stride = 1; stride < 32; stride *= 2) {
    const T peer = simd_shuffle_xor(v, stride);
    v = (lane & stride) ? peer - v : v + peer;
  }
  return v;
}

// Complete a power-of-two block whose consecutive groups of 32 have
// already been transformed. Each pair has one writer at each stride.
template <uint Threads>
inline void hadamard_finish(threadgroup float *values, uint size, uint tid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 32; stride < size; stride *= 2) {
    for (uint pair = tid; pair < size / 2; pair += Threads) {
      const uint lo = pair + (pair & ~(stride - 1));
      const float x = values[lo], y = values[lo + stride];
      values[lo] = x + y;
      values[lo + stride] = x - y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
