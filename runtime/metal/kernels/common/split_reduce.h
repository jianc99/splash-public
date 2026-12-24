#pragma once
#include <metal_stdlib>
using namespace metal;

// The last threadgroup of an output tile to arrive adds the partials, which each stored through a device
// coherent(device) pointer, in split order, and resets the counter.

// True in every thread of the threadgroup that arrives last. Another threadgroup's store is visible only between two
// device-scope fences, the storing thread's after it and the loading thread's before it, so every thread fences.
inline bool split_arrive_last(device atomic_uint *counter, uint splits,
                              uint thread_index, threadgroup uint *arrival) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  threadgroup_barrier(mem_flags::mem_none);
  if (thread_index == 0)
    *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (*arrival != splits - 1)
    return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  return true;
}

// split_arrive_last where one simdgroup alone stores the partials and arrives.
inline bool split_arrive_last_simdgroup(device atomic_uint *counter, uint splits, uint lane) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  simdgroup_barrier(mem_flags::mem_none);
  uint arrival = 0;
  if (lane == 0)
    arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
  if (simd_broadcast(arrival, 0) != splits - 1)
    return false;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  return true;
}

// The first `count` sums of load(split, i) over the splits, a split at a time, so that its loads are in flight together.
template <ushort N, class T, class Load>
__attribute__((always_inline)) inline void split_sums(thread T (&sums)[N], uint splits, uint count, Load load) {
#pragma clang fp reassociate(off)
#pragma unroll
  for (ushort i = 0; i < N; ++i) sums[i] = T(0.0f);
  for (uint s = 0; s < splits; ++s)
#pragma unroll
    for (ushort i = 0; i < N; ++i)
      if (i < count) sums[i] += load(s, i);
}
// `threads` share a tile's sums: load(split, row, column) gives four columns of partials, and store(row, column, sum)
// takes one or, of a float2x4, two sums. Each thread loads as many rows, as a condition of its own would part the loads.
template <uint Columns, class T = float4, class Load, class Store>
__attribute__((always_inline)) inline void split_add(uint splits, uint rows, uint threads, uint thread_index, Load load,
                                                     Store store) {
  constexpr ushort Pass = 128 / sizeof(T);   // 32 registers of sums and as many of loads
  const uint step = threads * 4 / Columns, count = (rows + step - 1) / step, column = thread_index % (Columns / 4) * 4;
  const auto row = [&](uint i) { return thread_index / (Columns / 4) + i * step; };
  if (row(0) >= rows) return;
  for (uint first = 0; first < count; first += Pass) {
    T sums[Pass];
    split_sums(sums, splits, count - first, [&](uint s, uint i) { return load(s, min(row(first + i), rows - 1), column); });
#pragma unroll
    for (ushort i = 0; i < Pass; ++i)
      if (first + i < count && row(first + i) < rows)
#pragma unroll
        for (ushort c = 0; c < 4; ++c) {
          if constexpr (is_same_v<T, float4>) store(row(first + i), column + c, sums[i][c]);
          else store(row(first + i), column + c, sums[i][0][c], sums[i][1][c]);
        }
  }
}

inline void split_release(device atomic_uint *counter, uint thread_index) {
  if (thread_index == 0)
    atomic_store_explicit(counter, 0u, memory_order_relaxed);
}
