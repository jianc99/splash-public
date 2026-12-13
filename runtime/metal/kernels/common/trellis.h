#pragma once

#include "metal/abi/Trellis.h"

#ifdef __METAL_VERSION__
#include "metal/kernels/common/hadamard.h"
struct TrellisTile {
  device const uint32_t *data;
  // Packed groups have four adjacent words in one aligned load. A
  // single-tile group (K not divisible by 64) uses scalar reads.
  uint32_t stride, lane;

  uint32_t operator[](uint32_t i) const {
    return stride == 4 ? reinterpret_cast<device const metal::uint4 *>(data)[i][lane] : data[i];
  }
  TrellisTile operator+(uint32_t i) const { return {data + i * stride, stride, lane}; }
};

inline TrellisTile trellis_tile(device const uint32_t *data, uint64_t index, uint32_t words, uint32_t inputs) {
  if (trellis_tile_stride(inputs) == 1) return {data + index * words, 1, 0};
  return {data + (index & ~uint64_t(3)) * words, 4, uint32_t(index & 3)};
}
using TrellisQuad = metal::float4;
#define TRELLIS_CONSTANT constant constexpr
#else
#include <array>
using TrellisTile = const uint32_t *;
using TrellisQuad = std::array<float, 4>;
#define TRELLIS_CONSTANT inline constexpr
#endif

// Independent implementation of FITQ 1.0 sections 6.1-6.3. Phase constants and
// code parameters from Morrowmake, Copyright 2026, CC BY 4.0:
// https://github.com/Morrowmake/fitq/blob/794c838a678cc720d5cd69ebc80cf7ae52c1b2d7/FORMAT.md
// https://creativecommons.org/licenses/by/4.0/
TRELLIS_CONSTANT uint32_t kTrellisSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
TRELLIS_CONSTANT uint32_t kTrellisQ0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
TRELLIS_CONSTANT uint32_t kTrellisQ1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
#undef TRELLIS_CONSTANT

// 64 steps, so the circular stream has two words per bit of step width.
inline constexpr uint32_t trellis_ring_words(uint32_t code) {
  return code <= TrellisT3 ? code : code == TrellisT3p5 ? 12u : 16u;
}

#ifndef __METAL_VERSION__
// Restore one oQh v2 tile to FITQ word order without expanding the weights.
// blocks points to this tile's first four words. Adjacent blocks of the same
// tile are blockStride words apart (four times the actual group width).
// tileStride interleaves corresponding words when the input spans 64-column blocks.
inline void trellis_unpack_tile(uint32_t *tile, const uint32_t *blocks, uint32_t code, uint32_t blockStride,
                                uint32_t tileStride = 1) {
  const uint32_t group = trellis_words(code) / 4;
  const uint32_t coarse = trellis_ring_words(code) / 4;
  const uint32_t fine = group - coarse;
  for (uint32_t part = 0; part < 4; ++part) {
    // Each 16-step part has fine then coarse words. Its first four words
    // precede all parts' tails. FITQ stores the complete coarse ring first.
    for (uint32_t i = 0; i < group; ++i) {
      const uint32_t index = i < 4 ? 4 * part + i : 16 + (group - 4) * part + (i - 4);
      const uint32_t dest = i < fine ? 4 * coarse + part * fine + i : part * coarse + (i - fine);
      tile[dest * tileStride] = blocks[(index / 4) * blockStride + index % 4];
    }
  }
}
#endif

// Align the step's last bit to the low bit. The preceding word wraps
// within the coarse ring, never into the fine bits of a split code.
template <class Tile>
inline auto trellis_state(Tile tile, uint32_t words, uint32_t step) {
  const uint32_t last = (step + 1) * (words / 2) - 1;
  const uint32_t word = last / 32;
  const uint32_t shift = 31 - (last % 32);
  const auto previous = tile[word ? word - 1 : words - 1];
  // Splitting the left shift avoids shifting by 32 when shift is zero.
  return (tile[word] >> shift) | ((previous << (31 - shift)) << 1);
}

// T5 packs eight triples per byte lane of three words. Six are contiguous,
// the final two occupy the top two bits of each byte in the three words.
template <class Tile>
inline auto trellis_fine3(Tile fine, uint32_t step) {
  const uint32_t slot = step % 8;
  const auto group = fine + 3 * (step / 8);
  if (slot < 6) return (group[slot / 2] >> (3 * (slot % 2))) & 0x07070707u;
  if (slot == 6) return ((group[0] >> 6) & 0x03030303u) | ((group[1] >> 4) & 0x04040404u);
  return ((group[1] >> 7) & 0x01010101u) | ((group[2] >> 5) & 0x06060606u);
}

// Four consecutive columns at (row, 4 * quad), for a validated code and
// a complete 16 x 16 FITQ tile. Scaling and rotations belong to the caller.
template <class Tile>
inline auto trellis_bytes(Tile tile, uint32_t code, uint32_t row, uint32_t quad) {
  const uint32_t step = 4 * row + quad;
  const uint32_t words = trellis_ring_words(code);
  auto state = trellis_state(tile, words, step);
  decltype(state) values;
  if (code <= TrellisT3) {
    const auto mix = state * kTrellisSyAv[quad];
    values = mix + (mix & 0x87878787u) * 17u;
  } else {
    const auto fine = tile + words;
    const auto x = code == TrellisT3p5 ? state & 0x00FFFFFFu : state;
    const auto mix = x * kTrellisQ0[quad];
    constexpr uint32_t mask = 0x0F0F0F0Fu;
    auto coarse = (mix & mask) + ((mix >> 4) & mask);
    if (code != TrellisT3p5) coarse += (x * kTrellisQ1[quad]) & mask;
    // The largest result is 229, so these sums never carry across bytes.
    if (code <= TrellisT4) {
      values = coarse + 4 * ((fine[row] >> (2 * quad)) & 0x03030303u);
    } else if (code == TrellisT5) {
      values = 4 * coarse + 7 * trellis_fine3(fine, step);
    } else {
      values = 4 * coarse + 3 * ((fine[step / 2] >> (4 * (step % 2))) & mask);
    }
  }
  return values;
}

inline constexpr float trellis_centre(uint32_t code) {
  return code <= TrellisT3 ? 32347.0f / 256.0f : code == TrellisT3p5 ? 21.0f : code == TrellisT4 ? 28.5f
                                              : code == TrellisT5 ? 114.5f : 112.5f;
}

inline TrellisQuad trellis_quad(TrellisTile tile, uint32_t code, uint32_t row, uint32_t quad) {
  const uint32_t values = trellis_bytes(tile, code, row, quad);
  const float centre = trellis_centre(code);
  return {float(values & 255u) - centre, float((values >> 8) & 255u) - centre,
          float((values >> 16) & 255u) - centre, float(values >> 24) - centre};
}

#ifdef __METAL_VERSION__
using namespace metal;

inline float trellis_signed(float x, device const uint *signs, uint i) {
  return (signs[i / 32] >> (i % 32)) & 1u ? -x : x;
}

// Both the register dot and the matrix tile start with H(D x).
inline void trellis_rotate_input(device const bfloat *input, device const uint *signs, uint base, uint size,
                                 uint tid, threadgroup float *scratch) {
  for (uint i = tid; i < size; i += TRELLIS_THREADS)
    scratch[i] = hadamard32(trellis_signed(float(input[base + i]), signs, base + i), tid);
  hadamard_finish<TRELLIS_THREADS>(scratch, size, tid);
}

// FITQ section 7. One input vector and one expert's planes, in 16 x 16
// tile order. The checkpoint's row scales already include the code unit.
// The scratch can be reused for another projection on return.
inline float trellis_project128(device const bfloat *input, device const uint *tiles, device const uint *signs,
                                device const float *scales, uint code, uint input_size, uint rot_in,
                                uint first_output, uint tid, threadgroup float *scratch) {
  const uint row = first_output + tid;
  const uint words = trellis_words(code);
  const auto strip = tiles + ulong(row / 16) * (input_size / 16) * words;
  const float unit = rsqrt(float(rot_in));
  float4 sums = 0;
  for (uint base = 0; base < input_size; base += rot_in) {
    trellis_rotate_input(input, signs, base, rot_in, tid, scratch);
    // Specialize only the dot product so the bit windows and fine planes
    // are constant for the entire strip. Every thread takes the same case.
    const auto accumulate = [&](uint format) __attribute__((always_inline)) {
      for (uint k = 0; k < rot_in; k += 16) {
        const auto tile = trellis_tile(strip, (base + k) / 16, words, input_size);
#pragma unroll
        for (uint q = 0; q < 4; ++q) {
          const uint i = k + 4 * q;
          const float4 x(scratch[i], scratch[i + 1], scratch[i + 2], scratch[i + 3]);
          sums += (x * unit) * trellis_quad(tile, format, row % 16, q);
        }
      }
    };
    switch (code) {
    case TrellisT2: accumulate(TrellisT2); break;
    case TrellisT2p5: accumulate(TrellisT2p5); break;
    case TrellisT3: accumulate(TrellisT3); break;
    case TrellisT3p5: accumulate(TrellisT3p5); break;
    case TrellisT4: accumulate(TrellisT4); break;
    case TrellisT5: accumulate(TrellisT5); break;
    case TrellisT6: accumulate(TrellisT6); break;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float y = ((sums.x + sums.y) + (sums.z + sums.w)) * scales[row];
  scratch[tid] = hadamard32(y, tid);
  hadamard_finish<TRELLIS_THREADS>(scratch, TRELLIS_THREADS, tid);
  const float result = trellis_signed(scratch[tid] * rsqrt(float(TRELLIS_THREADS)), signs + input_size / 32, row);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return result;
}
#endif
