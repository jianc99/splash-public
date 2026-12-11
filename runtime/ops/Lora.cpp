#include "ops/Lora.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/Lora.h"
#include "ops/BufferExtent.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace splash::ops::lora {
namespace {

// A kernel's B rows of a segment's `columns` columns.
void requireB(const metal::MetalBuffer &b, uint32_t columns, uint32_t rank) {
  if (columns % GGUF_STAGED_COLUMNS || !rank || rank % GGUF_STAGED_STEP)
    throw std::invalid_argument("a LoRA update takes whole column tiles and whole steps of rank");
  requireBytes(b, uint64_t{columns} * rank * sizeof(uint16_t), "LoRA B");
}

} // namespace

// The neural accelerator's tile takes at least 16 rows and inputs in
// multiples of 32.
FloatTile floatTile(const Linear &linear, uint32_t rows, uint32_t outputSize, uint32_t inputSize) {
  const FloatTile tile = linear.ggufFloatTile(SPLASH_PREFILL_TOKEN_BUDGET, outputSize, GGUF_FMT_BF16);
  return tile == FloatTile::NeuralAccelerator && (rows < 16 || inputSize % 32) ? FloatTile::Simdgroup : tile;
}

LoraRows addDown(metal::CommandGraph &graph, const Linear &linear, metal::MetalBuffer x, uint32_t rows,
                 const ProjectionLora *first, const ProjectionLora *second, metal::MetalBuffer t, bool decode) {
  if (first && !*first) first = nullptr;
  if (second && !*second) second = nullptr;
  if (!first) first = std::exchange(second, nullptr);
  if (!first) throw std::invalid_argument("no LoRA update to project");
  if (!rows || (second && second->a.inputSize != first->a.inputSize) || (decode && rows > kMaximumStagedRows))
    throw std::invalid_argument("invalid LoRA down projection");
  LoraRows result{std::move(t), first->values() + (second ? second->values() : 0), {0, first->values()}};
  const uint32_t inputSize = first->a.inputSize;
  requireBytes(x, uint64_t{rows} * inputSize * sizeof(uint16_t), "LoRA down input");
  requireBytes(result.t, rowsBytes(rows, result.stride), "LoRA t");
  // A decode step's few rows run one fragment of rows a threadgroup, K in
  // GGUF_FLOAT_FEW_SPLITS parts (gguf_float_few_bf16_bf16).
  if (decode) {
    const GgufFloatParams params{rows, inputSize, {first->values(), second ? second->values() : 0},
                                 {result.stride, result.stride}, {result.offsets[0], result.offsets[1]}};
    graph.add("gguf_float_few_bf16_bf16",
              {std::move(x), first->a.plane0, result.t, second ? second->a.plane0 : first->a.plane0, result.t},
              params, {(params.output_size[0] + params.output_size[1]) / 8, (rows + 7) / 8, 1},
              {32 * GGUF_FLOAT_FEW_SPLITS, 1, 1});
    return result;
  }
  FloatProjection projections[2];
  uint32_t count = 0;
  for (const ProjectionLora *update : {first, second})
    if (update) {
      projections[count] = {&update->a, result.t, result.stride, result.offsets[count],
                            floatTile(linear, rows, update->values(), inputSize)};
      ++count;
    }
  addGgufFloat(graph, std::move(x), {projections, count}, rows, FloatOutput::BFloat16);
  return result;
}

void addTile(metal::CommandGraph &graph, const Projection &p, const LoraRows &down, metal::MetalBuffer sums,
             LinearEpilogue epilogue, metal::MetalBuffer aux, metal::MetalBuffer y, uint32_t rows,
             FloatOutput destination) {
  const ProjectionLora &update = p.lora;
  const auto &segments = p.blocks().segments;
  if (!update || update.segments.size() != segments.size() || !rows)
    throw std::invalid_argument("a LoRA update holds one segment per segment of its projection");
  if (epilogue != LinearEpilogue::None && epilogue != LinearEpilogue::Residual &&
      epilogue != LinearEpilogue::UpWithGate)
    throw std::invalid_argument("a LoRA tile runs a plain, residual or up-with-gate epilogue");
  if (destination == FloatOutput::Float32 && epilogue != LinearEpilogue::None)
    throw std::invalid_argument("an fp32 LoRA tile takes no epilogue");
  const uint64_t values = uint64_t{rows} * p.outputSize;
  requireBytes(sums, values * sizeof(float), "LoRA sums");
  requireBytes(y, values * elementBytes(destination), "LoRA output");
  requireBytes(down.t, rowsBytes(rows, down.stride), "LoRA t");
  if (epilogue != LinearEpilogue::None)
    requireBytes(aux, values * sizeof(uint16_t), epilogue == LinearEpilogue::Residual ? "LoRA residual" : "LoRA gate");
  const std::string kernel = kernelInstance(epilogue == LinearEpilogue::None       ? "lora_tile_a"
                                            : epilogue == LinearEpilogue::Residual ? "lora_tile_r"
                                                                                   : "lora_tile_g",
                                            destination);
  // Every segment's rows take the epilogue, a segment without a correction its sums alone: up to three consecutive
  // segments a dispatch, each correction's B in its slot, a slot without one binding another buffer no tile reads.
  constexpr size_t kDispatchSegments = std::extent_v<decltype(LoraTileParams::cols)>;
  for (size_t first = 0; segments.size() > first; first += kDispatchSegments) {
    const size_t count = std::min(kDispatchSegments, segments.size() - first);
    LoraTileParams params{rows, p.outputSize, {0, 0, 0}, segments[first].columnOffset,
                          GgufLora{update.rank, down.stride, 0, {0, 0, 0}}};
    std::array<metal::MetalBuffer, kDispatchSegments> b{};
    uint32_t columnTiles = 0;
    for (size_t k = 0; k < count; ++k) {
      const QuantizedSegment &s = segments[first + k];
      const ProjectionLora::Segment &segment = update.segments[first + k];
      params.cols[k] = s.outputSize;
      columnTiles += (s.outputSize + GGUF_STAGED_COLUMNS - 1) / GGUF_STAGED_COLUMNS;
      if (!segment.b) continue;
      requireB(segment.b, s.outputSize, update.rank);
      params.lora.flags |= 1u << k;
      params.lora.t_offset[k] = down.offsets[0] + segment.slot * update.rank;
      b[k] = segment.b;
    }
    const metal::MetalBuffer spare = b[0] ? b[0] : b[1] ? b[1] : b[2] ? b[2] : down.t;
    graph.add(kernel,
              {sums, down.t, b[0] ? b[0] : spare, b[1] ? b[1] : spare, b[2] ? b[2] : spare,
               epilogue == LinearEpilogue::None ? sums : aux, y},
              params, {columnTiles, (rows + kTileRows - 1) / kTileRows, 1}, {32, 1, 1});
  }
}

void addSharedSwigluScale(metal::CommandGraph &graph, metal::MetalBuffer gate, metal::MetalBuffer inter,
                          metal::MetalBuffer scalars, uint32_t rows, uint32_t width, bool gated) {
  if (!rows || !width) throw std::invalid_argument("invalid shared swiglu rows");
  requireBytes(gate, uint64_t{rows} * width * sizeof(uint16_t), "shared swiglu gate");
  requireBytes(inter, uint64_t{rows} * width * sizeof(uint16_t), "shared swiglu intermediate");
  if (gated) requireBytes(scalars, uint64_t{rows} * sizeof(float), "shared swiglu scalar gate");
  graph.add("shared_swiglu_scale", {std::move(gate), std::move(inter), std::move(scalars)},
            SharedSwigluParams{rows, width, gated ? 1u : 0u}, {(width + 255) / 256, rows, 1}, {256, 1, 1});
}

void addSharedScalarGate(metal::CommandGraph &graph, metal::MetalBuffer x, metal::MetalBuffer w,
                         metal::MetalBuffer scalars, uint32_t rows, uint32_t hidden) {
  if (!rows || !hidden) throw std::invalid_argument("invalid shared scalar gate rows");
  requireBytes(x, uint64_t{rows} * hidden * sizeof(uint16_t), "shared scalar gate input");
  requireBytes(w, uint64_t{hidden} * sizeof(float), "shared scalar gate weight");
  requireBytes(scalars, uint64_t{rows} * sizeof(float), "shared scalar gate output");
  graph.add("shared_scalar_gate", {std::move(x), std::move(w), std::move(scalars)}, SharedScalarParams{rows, hidden},
            {rows, 1, 1}, {256, 1, 1});
}

} // namespace splash::ops::lora
