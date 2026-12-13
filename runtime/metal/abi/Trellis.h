#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Splash's code numbers are the word counts of the 16 x 16 tiles.
// FITQ 1.0 section 6.1 names the codes by string on disk.
enum TrellisCode : uint32_t {
  TrellisT2 = 16,
  TrellisT2p5 = 20,
  TrellisT3 = 24,
  TrellisT3p5 = 28,
  TrellisT4 = 32,
  TrellisT5 = 40,
  TrellisT6 = 48,
};

inline constexpr uint32_t trellis_words(uint32_t code) {
  switch (code) {
  case TrellisT2:
  case TrellisT2p5:
  case TrellisT3:
  case TrellisT3p5:
  case TrellisT4:
  case TrellisT5:
  case TrellisT6:
    return code;
  default:
    return 0;
  }
}

// A 64-input matrix step reads the same word of four adjacent 16x16
// tiles. Store those words together. No padding for shorter input blocks.
inline constexpr uint32_t trellis_tile_stride(uint32_t inputs) {
  return inputs % 64 == 0 ? 4 : 1;
}

#define TRELLIS_THREADS 128u
#define TRELLIS_SCRATCH 4096u

// One threadgroup per input row and 128 output columns. Signs hold
// input_size / 32 input words followed by one word per 32 output columns.
struct TrellisParams {
  uint32_t code;
  uint32_t input_size;
  uint32_t rot_in; // power of two in [32, TRELLIS_SCRATCH], divides input_size
  uint32_t out_stride;
  uint32_t out_offset;
};
static_assert(sizeof(TrellisParams) == 20, "trellis projection parameters are 20 bytes on both sides");

// Short steps split K within the same 128 output columns.
#define TRELLIS_MATRIX_ROWS 16u
#define TRELLIS_MATRIX_COLUMNS 16u
#define TRELLIS_MATRIX_SPLITS 2u
#define TRELLIS_MATRIX_THREADS (TRELLIS_THREADS / TRELLIS_MATRIX_COLUMNS * 32u * TRELLIS_MATRIX_SPLITS)

// Each prefill tile decodes one set of weights for 32 input rows.
#define TRELLIS_PREFILL_ROWS 32u
struct TrellisPrefillParams {
  TrellisParams projection;
  uint32_t rows;
};
static_assert(sizeof(TrellisPrefillParams) == 24);
