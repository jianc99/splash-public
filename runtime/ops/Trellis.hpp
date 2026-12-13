#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Trellis.h"
#include "ops/KernelCalibration.hpp"
#include "ops/Weights.hpp"

#include <span>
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

inline constexpr uint32_t trellisPaddedRows(uint32_t rows) noexcept {
  if (!rows || rows > kTrellisMatrixLimit) return rows;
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
  return uint64_t{trellisPaddedRows(rows)} * inputs * sizeof(uint16_t);
}

// Like GGUF expert kernels, specialize for the formats present in this
// projection. Only staged tiles select between register and memory loads.
void specializeTrellis(metal::CommandGraph &graph, uint32_t code, uint32_t shared, bool matrix, bool registers);

void addTrellis(metal::CommandGraph &graph, const ProjectionCalibration &projection,
                metal::MetalBuffer input, std::span<const QuantizedSegment> segments,
                metal::MetalBuffer output, uint32_t rows, uint32_t stride, FloatOutput type,
                metal::MetalBuffer residual = {}, metal::MetalBuffer rotated = {});

} // namespace splash::ops
