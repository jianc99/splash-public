#include "ops/Trellis.hpp"

#include "ops/BufferExtent.hpp"

#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {

QuantizedSegment QuantizedSegment::trellis(uint32_t code, uint32_t rotIn, uint32_t rotOut,
                                           uint32_t outputSize, uint32_t inputSize, metal::MetalBuffer words,
                                           metal::MetalBuffer signs, metal::MetalBuffer scales) {
  QuantizedSegment result{std::move(words), std::move(signs), std::move(scales), outputSize, inputSize,
                          0, GGUF_FMT_COUNT, Layout::Trellis, code, rotIn, rotOut};
  requireTrellis(result, 1, "trellis weights");
  return result;
}

void requireTrellis(const QuantizedSegment &s, uint32_t experts, std::string_view label) {
  const uint64_t n = s.outputSize, k = s.inputSize;
  if (!s.isTrellis() || !trellis_words(s.trellisCode) || !n || !k || !experts || n % experts ||
      n / experts % TRELLIS_THREADS || s.rotOut != TRELLIS_THREADS || !std::has_single_bit(s.rotIn) ||
      s.rotIn < 32 || s.rotIn > TRELLIS_SCRATCH || k % s.rotIn)
    throw std::invalid_argument(std::string(label) + " has invalid trellis dimensions");
  requireBytes(s.plane0, (n / 16) * (k / 16) * s.trellisCode * sizeof(uint32_t), label);
  requireBytes(s.plane1, (k * experts + n) / 8, label);
  requireBytes(s.meta, n * sizeof(float), label);
}

void specializeTrellis(metal::CommandGraph &graph, uint32_t code, uint32_t shared, bool matrix, bool registers) {
  const uint32_t formats[]{code, shared, uint32_t(registers)};
  graph.specialize({formats, matrix ? 2u : 3u});
}

void addTrellis(metal::CommandGraph &graph, const ProjectionCalibration &projection,
                metal::MetalBuffer input, std::span<const QuantizedSegment> segments,
                metal::MetalBuffer output, uint32_t rows, uint32_t stride, FloatOutput type,
                metal::MetalBuffer residual, metal::MetalBuffer rotated) {
  const void *previousSigns = nullptr;
  uint32_t previousSize = 0, previousRotation = 0;
  for (const auto &s : segments) {
    requireTrellis(s, 1, "trellis projection");
    if (!rows || uint64_t{s.columnOffset} + s.outputSize > stride || (residual && type != FloatOutput::BFloat16))
      throw std::invalid_argument("invalid trellis projection destination");
    requireBytes(input, uint64_t{rows} * s.inputSize * 2, "trellis input");
    requireBytes(output, uint64_t{rows} * stride * elementBytes(type), "trellis output");
    const TrellisParams params{s.trellisCode, s.inputSize, s.rotIn, stride, s.columnOffset};
    if (residual) requireBytes(residual, uint64_t{rows} * stride * 2, "trellis residual");
    const auto path = type == FloatOutput::Float32 ? TrellisTile::Linear : trellisTile(rows, s.outputSize, projection);
    if (type == FloatOutput::Float32 && projection.matrixSplits && s.trellisCode == TrellisT6 &&
        s.inputSize == s.rotIn && s.rotIn >= 2048) {
      graph.add("trellis_index_f32", {input, s.plane0, s.plane1, s.meta, output}, params,
                {s.outputSize / TRELLIS_THREADS, rows, 1}, {1024, 1, 1});
    } else if (path != TrellisTile::Linear) {
      const bool matrix = path == TrellisTile::Matrix;
      const auto rotationRows = matrix ? trellisPaddedRows(rows) : rows;
      const auto bytes = uint64_t{rotationRows} * s.inputSize * sizeof(uint16_t);
      requireBytes(rotated, bytes, "trellis rotated input");
      const TrellisPrefillParams tile{params, rows};
      // Each segment keeps its own output signs and scales. Only the first
      // K bits of its immutable sign plane participate in the input rotation.
      const void *signs = segments.size() > 1 ? s.plane1.contents() : nullptr;
      if (!previousSigns || !signs || previousSize != s.inputSize || previousRotation != s.rotIn ||
          std::memcmp(previousSigns, signs, s.inputSize / 8) != 0) {
        const auto threads = projection.matrixSplits && s.rotIn >= 2048 ? 1024u : TRELLIS_THREADS;
        graph.add("trellis_rotate_bf16", {input, s.plane1, rotated}, tile, {s.inputSize / s.rotIn, rotationRows, 1},
                  {threads, 1, 1});
        previousSigns = signs;
        previousSize = s.inputSize;
        previousRotation = s.rotIn;
      }
      const auto height = matrix ? TRELLIS_MATRIX_ROWS : TRELLIS_PREFILL_ROWS;
      const auto blocks = (rows + height - 1) / height;
      std::vector<metal::MetalBuffer> buffers{rotated, s.plane0, s.plane1, s.meta, output};
      if (residual) buffers.push_back(residual);
      const auto kernel = matrix ? (residual ? "trellis_matrix_r" : "trellis_matrix")
                                 : (residual ? "trellis_prefill_r" : "trellis_prefill");
      graph.add(kernel, std::move(buffers), tile, {s.outputSize / TRELLIS_THREADS, blocks, 1},
                {matrix ? TRELLIS_MATRIX_THREADS : TRELLIS_THREADS, 1, 1});
      specializeTrellis(graph, s.trellisCode, s.trellisCode, matrix, projection.matrixSplits.has_value());
    } else if (residual) {
      graph.add("trellis_linear_r", {input, s.plane0, s.plane1, s.meta, output, residual}, params,
                {s.outputSize / TRELLIS_THREADS, rows, 1}, {TRELLIS_THREADS, 1, 1});
    } else {
      graph.add(type == FloatOutput::Float32 ? "trellis_linear_f32" : "trellis_linear",
                {input, s.plane0, s.plane1, s.meta, output}, params,
                {s.outputSize / TRELLIS_THREADS, rows, 1}, {TRELLIS_THREADS, 1, 1});
    }
  }
}

} // namespace splash::ops
