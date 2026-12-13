#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Trellis.h"
#include "ops/Weights.hpp"

#include <string_view>

namespace splash::ops {

void requireTrellis(const QuantizedSegment &segment, uint32_t experts, std::string_view label);

// Share a matrix tile across rows when the segment has enough work for
// 16 full threadgroups. Below that, one group per row exposes more parallelism.
// The plan sizes the shared rotation buffer with the whole projection's width,
// an upper bound for each separately dispatched segment.
inline constexpr uint32_t trellisMatrixRows(uint32_t columns) noexcept {
  constexpr uint32_t elements = 16 * TRELLIS_PREFILL_ROWS * TRELLIS_THREADS;
  return 1 + (elements - 1) / columns;
}

inline constexpr uint64_t trellisRotationBytes(uint32_t rows, uint32_t inputs, uint32_t columns,
                                                FloatOutput output) noexcept {
  return output == FloatOutput::BFloat16 && rows >= trellisMatrixRows(columns) ? uint64_t{rows} * inputs * 4 : 0;
}

void addTrellis(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &segment,
                metal::MetalBuffer output, uint32_t rows, uint32_t stride, FloatOutput type,
                metal::MetalBuffer residual = {}, metal::MetalBuffer rotated = {});

} // namespace splash::ops
