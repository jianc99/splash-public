#pragma once

#include "metal/kernels/common/gguf_matrix_tile.h"

#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/trellis.h"

// A 1024-point Walsh-Hadamard transform is two 32-point transforms
// separated by a transpose. Swizzle the low five address bits so both
// traversals use distinct banks. Finish the remaining 2 or 4 blocks in
// registers, in the same butterfly order as trellis_rotate_input.
template <ushort Blocks, bool InPlace = false, class Store>
inline void trellis_rotate_large(device const bfloat *input, device const uint *signs, uint tid,
                                 threadgroup float *tmp, Store store) {
  const uint lane = tid % 32, row = tid / 32;
#pragma unroll
  for (ushort j = 0; j < Blocks; ++j) {
    const uint i = tid + j * 1024;
    tmp[i ^ row] = hadamard32(trellis_signed(float(input[i]), signs, i), lane);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint transposed = lane * 32 + row;
  float4 v = 0;
#pragma unroll
  for (ushort j = 0; j < Blocks; ++j) v[j] = tmp[(transposed ^ lane) + j * 1024];
  if constexpr (InPlace) threadgroup_barrier(mem_flags::mem_threadgroup);
  v = hadamard32(v, lane);
  if constexpr (Blocks == 4) v = hadamard4(v);
  else v.xy = float2(v.x + v.y, v.x - v.y);
#pragma unroll
  for (ushort j = 0; j < Blocks; ++j) {
    const float x = v[j] * rsqrt(float(Blocks * 1024));
    store(transposed + j * 1024, x);
  }
}

// Round the normalized rotation to BF16 once, as in gguf_rotate.
// Both matrix paths accumulate the products in FP32.
inline void trellis_rotate_row(device const bfloat *input, device const uint *signs, device bfloat *rotated,
                               uint base, uint size, uint tid, uint threads, threadgroup float *tmp) {
  const auto store = [&](uint i, float value) { rotated[base + i] = bfloat(value); };
  if (threads == 1024) {
    if (size == 2048) trellis_rotate_large<2>(input + base, signs + base / 32, tid, tmp, store);
    else trellis_rotate_large<4>(input + base, signs + base / 32, tid, tmp, store);
  } else {
    trellis_rotate_input(input, signs, base, size, tid, tmp);
    const float unit = rsqrt(float(size));
    for (uint i = tid; i < size; i += TRELLIS_THREADS) store(i, tmp[i] * unit);
  }
}

constant constexpr uint kTrellisStages = (TRELLIS_THREADS / 32) * kStagedSimdgroupStage;

// T2 through T3 centre at 32347/256. Stage the exact integer q - 126,
// then add (126 - 32347/256) times the input sum to every dot before
// scaling it. The other four codes' centred half-integers fit half exactly.
constant constexpr float kTrellisCentreDelta = 126.0f - 32347.0f / 256.0f;

inline half4 trellis_weights(TrellisTile t, uint code, uint row, uint quad) {
  float4 w = code == TrellisT6 ? trellis_quad(t, TrellisT6, row, quad) : trellis_quad(t, code, row, quad);
  if (code <= TrellisT3) w -= kTrellisCentreDelta;
  return half4(w);
}

// The output transform spans the full 128 columns, after all K partitions are combined.
template <ushort Rows, ushort Parts, ushort Groups, class Store>
inline void trellis_finish(device bfloat *rotated, device const uint *signs, device const float *scales,
                           uint code, uint k, uint first, uint rows, uint tid, threadgroup float *sums, Store store) {
  const uint sg = tid / 32, lane = tid % 32;
  constexpr uint N = 32;
  for (uint r = sg; r < rows; r += Groups) {
    float correction = 0;
    if (code <= TrellisT3) {
      float sum = 0;
      const uint offset = r * k;
#pragma unroll 8
      for (uint i = lane; i < k; i += 32) sum += float(rotated[offset + i]);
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
    const auto t = trellis_tile(tiles, tile, trellis_words(code), k);
    reinterpret_cast<threadgroup half4 *>(stage)[i] = trellis_weights(t, code, out % 16, quad % 4);
  }
}

// On the families with a calibrated GGUF matrix tile, the right operand
// contains quads from Columns / 8 groups of columns per 16-input tile.
// A projection has one encoding or, for MoE, a routed and a shared encoding.
constant uint kTrellisCode [[function_constant(0)]];
constant uint kTrellisSharedCode [[function_constant(1)]];
constant uint kTrellisRegisterWeights [[function_constant(2)]];
constant bool kTrellisRegisters = kTrellisRegisterWeights != 0;

// Like GGUF staged_linear, unpack two codes per half2. At 512 the
// spacing is 0.5, so both 512 + q and 512 + centre are exact even for
// half-integer centres. T2 through T3 use 126 and correct after the dot.
inline half4 trellis_unpack(uint bytes, half centre) {
  const auto even = as_type<half2>(((bytes << 1) & 0x01fe01feu) | 0x60006000u);
  const auto odd = as_type<half2>(((bytes >> 7) & 0x01fe01feu) | 0x60006000u);
  return half4(even, odd).xzyw - (512.0h + centre);
}

template <ushort Columns, ushort Step, class Right>
__attribute__((always_inline)) inline void trellis_matrix_right(
    thread Right &right, device const uint *tiles, uint k, uint format, uint pos, ushort2 coord) {
  constexpr ushort groups = Columns / 8;
  const half centre = format <= TrellisT3 ? 126.0h : half(trellis_centre(format));
#pragma unroll
  for (ushort j = 0; j < groups; ++j) {
    const uint c = coord.y + 8 * j;
    const auto index = ulong(j / 2) * (k / 16) + pos / 16;
    if constexpr (Step == 64) {
      const auto tile = reinterpret_cast<device const uint4 *>(tiles + index * format);
      const uint4 bytes = trellis_bytes(tile, format, c % 16, coord.x / 4);
#pragma unroll
      for (ushort t = 0; t < 4; ++t) {
        const half4 values = trellis_unpack(bytes[t], centre);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) right[4 * (t * groups + j) + i] = values[i];
      }
    } else {
#pragma unroll
      for (ushort t = 0; t < Step / 16; ++t) {
        const auto tile = trellis_tile(tiles, index + t, format, k);
        const uint bytes = trellis_bytes(tile, format, c % 16, coord.x / 4);
        const half4 values = trellis_unpack(bytes, centre);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) right[4 * (t * groups + j) + i] = values[i];
      }
    }
  }
}

// Both the register and staged tiles consume the same packed weights.
template <ushort Columns, ushort Step, ushort Splits, class Op, class Input, class Right, class Acc>
__attribute__((always_inline)) inline void trellis_accumulate(
    thread Op &op, Input input, thread Right &right, thread Acc &acc, device const uint *tiles,
    uint k, uint code, uint column, ushort2 coord, uint part) {
  // Each simdgroup starts on a 16-column boundary. Address its first
  // strip once, then walk the inputs with two 8-column groups per strip.
  static_assert(Columns % 16 == 0);
  tiles += ulong(column / 16) * (k / 16) * code;
  const auto accumulate = [&](uint format) __attribute__((always_inline)) {
    for (uint pos = part * Step; pos < k; pos += Splits * Step) {
      trellis_matrix_right<Columns, Step>(right, tiles, k, format, pos, coord);
      auto a = input(pos);
      op.run(a, right, acc);
    }
  };
  if (kTrellisSharedCode != kTrellisCode && code == kTrellisSharedCode)
    accumulate(kTrellisSharedCode);
  else
    accumulate(kTrellisCode);
}

// Four simdgroups each own 32 columns. Once their K walks finish, reuse the
// stages for all 128 columns and let one simdgroup finish each live row.
// rotated starts at the tile's first input row. store receives tile-relative
// coordinates. Both rotation and matrix multiplication use 128 threads.
template <ushort Rows, ushort K, class Store>
__attribute__((always_inline)) inline void trellis_staged_tile(
    device bfloat *rotated, device const uint *tiles, device const uint *signs,
    device const float *scales, uint code, uint k, uint first, uint rows, uint tid, threadgroup half *stage, Store store) {
  constexpr ushort N = GGUF_STAGED_COLUMNS;
  static_assert(N == 32 && GGUF_STAGED_STEP == 32 && TRELLIS_THREADS == 4 * N);
  static_assert(Rows * TRELLIS_THREADS * sizeof(float) <= kTrellisStages * sizeof(half));
  StagedMatmul<Rows, N, K> op;
  const uint lane = tid % 32, sg = tid / 32, column = first + sg * N;
  auto my = stage + sg * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, N, K>(rotated, k, my);
  gguf_zero(acc);
  // Each K step is complete. Only the row count can be short, so bound
  // its view to this expert even on the last partial tile.
  const auto input = [&](uint pos) {
    return tensor(rotated + pos, extents<int, K, dynamic_extent>{int(rows)}, array<int, 2>{1, int(k)});
  };
  if (K == 64 || kTrellisRegisters) {
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    trellis_accumulate<N, K, 1>(op, input, right, acc, tiles, k, code, column, matrix_coord(lane), 0);
  } else {
    for (uint pos = 0; pos < k; pos += K) {
      auto s = my + ((pos / K) & 1) * K * N;
      trellis_stage(tiles, code, k, column, pos, lane, s);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto b = staged_right<N, K>(s);
      auto a = input(pos);
      op.run(a, b, acc);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto sums = reinterpret_cast<threadgroup float *>(stage);
  gguf_elements(acc, [&](uint r, uint c, float v) { sums[r * TRELLIS_THREADS + sg * N + c] = v; });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  trellis_finish<Rows, 1, TRELLIS_THREADS / 32>(rotated, signs, scales, code, k, first, rows, tid, sums, store);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <ushort Rows, class Store>
inline void trellis_staged(device bfloat *rotated, device const uint *tiles, device const uint *signs,
                           device const float *scales, uint code, uint k, uint first, uint rows, uint tid,
                           threadgroup half *stage, Store store) {
  // Sparse experts and the last prompt tile often fill at most half
  // the rows. Keep the same weight operand and shrink the accumulator.
  if (!kTrellisRegisters || k % 64)
    trellis_staged_tile<Rows, 32>(rotated, tiles, signs, scales, code, k, first, rows, tid, stage, store);
  else if (rows <= 16)
    trellis_staged_tile<16, 64>(rotated, tiles, signs, scales, code, k, first, rows, tid, stage, store);
  else
    trellis_staged_tile<Rows, 64>(rotated, tiles, signs, scales, code, k, first, rows, tid, stage, store);
}

// The GGUF decode fragment keeps the weights in registers for up to 16 rows.
// Eight 16-column fragments meet after K for the output rotation.
template <ushort Step, ushort Splits = TRELLIS_MATRIX_SPLITS>
__attribute__((always_inline)) inline void trellis_matrix_sums(
    device bfloat *rotated, device const uint *tiles, uint k, uint code, uint rows, uint first,
    uint tid, threadgroup float *parts) {
  constexpr uint columns = TRELLIS_MATRIX_COLUMNS, groups = TRELLIS_THREADS / columns;
  static_assert(TRELLIS_MATRIX_ROWS == kMatrixFragmentRows && columns == 16);
  const uint part = tid / (32 * groups), sg = tid / 32 % groups;
  const auto coord = matrix_coord(tid % 32);
  const auto input = [&](uint pos) {
    return tensor(rotated + pos, extents<int, Step, kMatrixFragmentRows>(), array<int, 2>{1, int(k)});
  };
  StagedMatmul<kMatrixFragmentRows, columns, Step> op;
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(input(0)), decltype(right), float>();
  gguf_zero(acc);
  trellis_accumulate<columns, Step, Splits>(op, input, right, acc, tiles, k, code, first + sg * columns, coord, part);
  gguf_elements(acc, [&](uint r, uint c, float value) {
    if (r < rows) parts[(part * kMatrixFragmentRows + r) * TRELLIS_THREADS + sg * columns + c] = value;
  });
}
