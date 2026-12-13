#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Trellis.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Weights.hpp"

#include <string_view>

namespace splash::ops {

void requireTrellis(const QuantizedSegment &segment, uint32_t experts, std::string_view label);

enum class TrellisTile { Linear, Matrix, Prefill };

inline constexpr uint32_t trellisPrefillRows(uint32_t columns) noexcept {
  return 1 + (16 * TRELLIS_PREFILL_ROWS * TRELLIS_THREADS - 1) / columns;
}

// Eight register tiles expose enough parallel work across M. Beyond
// that, the larger prefill tile amortizes more weight decodes.
inline constexpr uint32_t kTrellisMatrixLimit = 8 * TRELLIS_MATRIX_ROWS;

inline constexpr uint32_t trellisPlaneRows(uint32_t rows) noexcept {
  if (!rows || rows > kTrellisMatrixLimit) return rows;
  if (rows <= TRELLIS_MATRIX_ROWS / 2) return TRELLIS_MATRIX_ROWS / 2;
  return (rows + TRELLIS_MATRIX_ROWS - 1) / TRELLIS_MATRIX_ROWS * TRELLIS_MATRIX_ROWS;
}

inline TrellisTile trellisTile(uint32_t rows, uint32_t columns, const ProjectionCalibration &projection) {
  if (projection.matrixSplits)
    return rows <= kTrellisMatrixLimit ? TrellisTile::Matrix : TrellisTile::Prefill;
  return rows >= trellisPrefillRows(columns) ? TrellisTile::Prefill : TrellisTile::Linear;
}

// Bound all devices and row counts up to rows. A single matrix tile
// needs a full left operand even when the batch occupies only one row.
inline constexpr uint64_t trellisRotationBytes(uint32_t rows, uint32_t inputs, FloatOutput output) noexcept {
  if (!rows || output == FloatOutput::Float32) return 0;
  return uint64_t{trellisPlaneRows(rows)} * inputs * 4;
}

void addTrellis(metal::CommandGraph &graph, const ProjectionCalibration &projection,
                metal::MetalBuffer input, const QuantizedSegment &segment,
                metal::MetalBuffer output, uint32_t rows, uint32_t stride, FloatOutput type,
                metal::MetalBuffer residual = {}, metal::MetalBuffer rotated = {});

} // namespace splash::ops
