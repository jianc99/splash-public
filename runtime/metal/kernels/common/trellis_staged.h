#pragma once

#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/trellis.h"

// Store the transformed row once for all its output blocks. A second bf16
// plane keeps the rounding error of the first, so both matmuls use the same
// staged weights and accumulate into one fp32 result.
inline void trellis_rotate_row(device const bfloat *input, device const uint *signs, device bfloat *hi,
                               device bfloat *lo, uint base, uint size, uint tid, threadgroup float *tmp) {
  trellis_rotate_input(input, signs, base, size, tid, tmp);
  const float unit = rsqrt(float(size));
  for (uint i = tid; i < size; i += TRELLIS_THREADS) {
    const float v = tmp[i] * unit;
    const bfloat rounded = bfloat(v);
    hi[base + i] = rounded;
    lo[base + i] = bfloat(v - float(rounded));
  }
}

constant constexpr uint kTrellisStages = (TRELLIS_THREADS / 32) * kStagedSimdgroupStage;

// T2 through T3 centre at 32347/256. Stage the exact integer q - 126,
// then add (126 - 32347/256) times the input sum to every dot before
// scaling it. The other four codes' centred half-integers fit half exactly.
constant constexpr float kTrellisCentreDelta = 126.0f - 32347.0f / 256.0f;

inline half4 trellis_weights(device const uint *t, uint code, uint row, uint quad) {
  float4 w = code == TrellisT6 ? trellis_quad(t, TrellisT6, row, quad) : trellis_quad(t, code, row, quad);
  if (code <= TrellisT3) w -= kTrellisCentreDelta;
  return half4(w);
}

// The output transform spans the full 128 columns, after all K partitions are combined.
template <ushort Rows, ushort Parts, class Store>
inline void trellis_finish(device bfloat *hi, device bfloat *lo, device const uint *signs, device const float *scales,
                           uint code, uint k, uint first, uint rows, uint tid, threadgroup float *sums, Store store) {
  const uint sg = tid / 32, lane = tid % 32;
  constexpr uint N = 32;
  for (uint r = sg; r < rows; r += 4 * Parts) {
    float correction = 0;
    if (code <= TrellisT3) {
      float sum = 0;
      for (uint i = lane; i < k; i += 32) sum += float(hi[r * k + i]) + float(lo[r * k + i]);
      correction = kTrellisCentreDelta * simd_sum(sum);
    }
    float4 v;
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uint c = j * N + lane;
      float total = 0;
#pragma unroll
      for (uint part = 0; part < Parts; ++part) total += sums[(part * Rows + r) * TRELLIS_THREADS + c];
      v[j] = (total + correction) * scales[first + c];
    }
    v = hadamard4(hadamard32(v, lane));
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uint c = j * N + lane;
      store(r, c, trellis_signed(v[j] * rsqrt(float(TRELLIS_THREADS)), signs + k / 32, first + c));
    }
  }
}

// One simdgroup stages four 16 x 16 tiles as a 32-column, 32-input
// matmul2d operand. Each lane unpacks four consecutive inputs at a time.
inline void trellis_stage(device const uint *tiles, uint code, uint k, uint column, uint pos, uint lane,
                          threadgroup half *stage) {
#pragma unroll
  for (uint strip = 0; strip < 8; ++strip) {
    const uint i = lane + 32 * strip;
    const uint out = column + i / 8, quad = i % 8;
    const ulong tile = ulong(out / 16) * (k / 16) + pos / 16 + quad / 4;
    const auto t = tiles + tile * trellis_words(code);
    reinterpret_cast<threadgroup half4 *>(stage)[i] = trellis_weights(t, code, out % 16, quad % 4);
  }
}

// Four simdgroups each own 32 columns. Once their K walks finish, reuse the
// stages for all 128 columns and let one simdgroup finish each live row.
// hi and lo start at the tile's first input row. store receives tile-relative
// coordinates. Both rotation and matrix multiplication use 128 threads.
template <ushort Rows, class Store>
inline void trellis_staged(device bfloat *hi, device bfloat *lo, device const uint *tiles, device const uint *signs,
                           device const float *scales, uint code, uint k, uint first, uint rows, uint tid,
                           threadgroup half *stage, Store store) {
  constexpr ushort N = GGUF_STAGED_COLUMNS, K = GGUF_STAGED_STEP;
  static_assert(N == 32 && K == 32 && TRELLIS_THREADS == 4 * N);
  static_assert(Rows * TRELLIS_THREADS * sizeof(float) <= kTrellisStages * sizeof(half));
  StagedMatmul<Rows, N, K> op;
  const uint lane = tid % 32, sg = tid / 32, column = first + sg * N;
  auto my = stage + sg * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, N, K>(hi, k, my);
  gguf_zero(acc);
  // Dynamic slice heights prevent even the last partial tile from reading
  // another expert or past the end of either rotated plane.
  const auto input = [&](device bfloat *x, uint pos) {
    auto a = tensor(x, dextents<int, 2>{int(k), int(rows)}, array<int, 2>{1, int(k)});
    return a.template slice<K, dynamic_extent>(pos, 0);
  };
  for (uint pos = 0; pos < k; pos += K) {
    auto s = my + ((pos / K) & 1) * K * N;
    trellis_stage(tiles, code, k, column, pos, lane, s);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto b = staged_right<N, K>(s);
    auto a0 = input(hi, pos), a1 = input(lo, pos);
    op.run(a0, b, acc);
    op.run(a1, b, acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto sums = reinterpret_cast<threadgroup float *>(stage);
  gguf_elements(acc, [&](uint r, uint c, float v) { sums[r * TRELLIS_THREADS + sg * N + c] = v; });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  trellis_finish<Rows, 1>(hi, lo, signs, scales, code, k, first, rows, tid, sums, store);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
