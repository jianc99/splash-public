#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Trellis.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Weights.hpp"

#include <algorithm>
#include <string_view>

namespace splash::ops {

void requireTrellis(const QuantizedSegment &segment, uint32_t experts, std::string_view label);

enum class TrellisTile { Linear, Matrix, Prefill };

// The register tile splits K four ways, exposing four times as many
// simdgroups per output block. A pair of rows still favors independent dots.
inline constexpr uint32_t trellisPrefillRows(uint32_t columns) noexcept {
  return 1 + (16 * TRELLIS_PREFILL_ROWS * TRELLIS_THREADS - 1) / columns;
}

inline constexpr uint32_t trellisMatrixRows(uint32_t columns) noexcept {
  return std::max(3u, 1 + (trellisPrefillRows(columns) - 1) / TRELLIS_MATRIX_SPLITS);
}

inline TrellisTile trellisTile(uint32_t rows, uint32_t columns, const ProjectionCalibration &projection) {
  // The GGUF register layout is valid only on families with a matrix law.
  if (projection.matrixSplits && rows <= TRELLIS_MATRIX_ROWS && rows >= trellisMatrixRows(columns))
    return TrellisTile::Matrix;
  return rows >= trellisPrefillRows(columns) ? TrellisTile::Prefill : TrellisTile::Linear;
}

// Upper bound over all devices, row counts up to rows and segments within
// columns. A smaller batch can still use the register tile's two planes.
inline constexpr uint64_t trellisRotationBytes(uint32_t rows, uint32_t inputs, uint32_t columns,
                                                FloatOutput output) noexcept {
  if (output == FloatOutput::Float32) return 0;
  if (rows < trellisPrefillRows(columns)) {
    rows = std::min(rows, TRELLIS_MATRIX_ROWS);
    if (rows < trellisMatrixRows(columns)) return 0;
  }
  return uint64_t{rows} * inputs * 4;
}

void addTrellis(metal::CommandGraph &graph, const ProjectionCalibration &projection,
                metal::MetalBuffer input, const QuantizedSegment &segment,
                metal::MetalBuffer output, uint32_t rows, uint32_t stride, FloatOutput type,
                metal::MetalBuffer residual = {}, metal::MetalBuffer rotated = {});

} // namespace splash::ops
