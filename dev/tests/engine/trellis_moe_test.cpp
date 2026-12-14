#include "LinearNumerics.hpp"
#include "MoeStep.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/TrellisMoe.h"
#include "metal/kernels/common/trellis.h"
#include "ops/ExecutionPlans.hpp"
#include "ops/KernelSelection.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <optional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// The oQh expert passes of a MoE block (ops/MoE.cpp addTrellisExperts) against a CPU reference of each route, on tiles
// of one to four 16-row fragments, in registers and staged (a device without the matrix tile), on the decode, verify
// and prefill plans selectMoe gives a trellis block.
namespace {
using namespace splash;
using namespace splash::ops;
using test::require;

template <typename Params> Params paramsOf(const metal::ComputeDispatch &dispatch) {
  require(dispatch.bytes.size() == 1 && dispatch.bytes[0].index == dispatch.buffers.size() &&
              dispatch.bytes[0].sizeBytes == sizeof(Params),
          "wrong MoE parameter binding");
  Params params;
  std::memcpy(&params, dispatch.bytes[0].data, sizeof(params));
  return params;
}

void hadamard(std::vector<float> &v, uint32_t size) {
  for (uint32_t step = 1; step < size; step *= 2)
    for (size_t i = 0; i < v.size(); i += 2 * step)
      for (uint32_t j = 0; j < step; ++j) {
        const float a = v[i + j], b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
  for (auto &x : v) x *= 1.f / std::sqrt(float(size));
}

// One tensor of an expert's slot (metal/abi/TrellisMoe.h) on one bf16 row: its input rotated and rounded to bf16 once,
// as the passes' rotation rounds it, the dot, scales and output transform in fp32, times `factor`, in bf16.
std::vector<uint16_t> project(const QuantizedSegment &w, uint32_t slot, uint32_t n, const uint16_t *in, float factor) {
  const uint32_t k = w.inputSize, code = w.trellisCode;
  const auto *signs = static_cast<const uint32_t *>(w.plane1.contents()) + slot * ((k + n) / 32);
  const auto *scales = static_cast<const float *>(w.meta.contents()) + slot * n;
  const auto *words = static_cast<const uint32_t *>(w.plane0.contents()) + slot * (k / 16) * (n / 16) * code;
  const auto sign = [&](uint32_t i) { return (signs[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f; };
  std::vector<float> x(k), y(n);
  for (uint32_t i = 0; i < k; ++i) x[i] = sign(i) * test::bf16ToFloat(in[i]);
  hadamard(x, w.rotIn);
  for (auto &value : x) value = test::bf16ToFloat(test::floatToBf16(value));
  // The interleave of four adjacent tiles' words (K a multiple of 64) undone into a FITQ tile.
  for (uint32_t i = 0; i < n; i += 16)
    for (uint32_t j = 0; j < k; j += 16) {
      uint32_t tile[TrellisT6];
      const auto *base = words + ((i / 16) * (k / 16) + j / 64 * 4) * code + j / 16 % 4;
      for (uint32_t t = 0; t < code; ++t) tile[t] = base[4 * t];
      for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t q = 0; q < 4; ++q) {
          const auto values = trellis_quad(tile, code, r, q);
          for (uint32_t v = 0; v < 4; ++v) y[i + r] += x[j + 4 * q + v] * values[v];
        }
    }
  for (uint32_t i = 0; i < n; ++i) y[i] *= scales[i];
  hadamard(y, TRELLIS_OUTPUT_BLOCK);
  std::vector<uint16_t> result(n);
  for (uint32_t i = 0; i < n; ++i) result[i] = test::floatToBf16(sign(k + i) * y[i] * factor);
  return result;
}

// The block's outputs: each row's residual plus its routes' outputs times their weights, a route's gate and up in
// bf16 times the expert's scales, silu(gate) * up in bf16, its down. A verify lane's first and last rows route their
// shared expert alone.
std::vector<uint16_t> reference(const BlockMoeWeights &w, const MoeBuffers &b, const MoePlan &plan) {
  const auto shape = plan.shape();
  const auto *input = static_cast<const uint16_t *>(b.input.contents());
  const auto *residual = static_cast<const uint16_t *>(b.residual.contents());
  const auto *selected = static_cast<const uint32_t *>(b.scratch.selectedExperts.contents());
  const auto *weights = static_cast<const float *>(b.scratch.routingWeights.contents());
  const auto *slots = static_cast<const uint32_t *>(w.slotTable.contents());
  const auto *scales = static_cast<const float *>(w.expertScales.contents());
  std::vector<uint16_t> output(plan.rows() * shape.hiddenSize);
  for (uint32_t r = 0; r < plan.rows(); ++r) {
    const uint32_t start = r * shape.hiddenSize;
    std::vector<float> sum(shape.hiddenSize);
    for (uint32_t j = 0; j < shape.hiddenSize; ++j) sum[j] = test::bf16ToFloat(residual[start + j]);
    for (uint32_t i = 0; i < shape.routesPerToken(); ++i) {
      if (b.lanes && (r % 16 == 0 || r % 16 == 15) && i < shape.expertsPerToken) continue;
      const auto at = r * shape.routesPerToken() + i, e = selected[at];
      const bool shared = i == shape.expertsPerToken;
      require(shared ? e == shape.experts : e < shape.experts, "invalid expert selection");
      const auto apply = [&](const BlockExpertProjection &p, uint32_t part, const uint16_t *x) {
        return project(shared ? p.shared : p.routed, shared ? 0 : slots[e], p.shared.outputSize, x,
                       shared ? 1.f : scales[part * shape.experts + e]);
      };
      auto gate = apply(w.gate, 0, input + start);
      const auto up = apply(w.up, 1, input + start);
      for (uint32_t j = 0; j < gate.size(); ++j) {
        const float g = test::bf16ToFloat(gate[j]);
        gate[j] = test::floatToBf16(g / (1.f + std::exp(-g)) * test::bf16ToFloat(up[j]));
      }
      const auto out = apply(w.down, 2, gate.data());
      for (uint32_t j = 0; j < shape.hiddenSize; ++j) sum[j] += weights[at] * test::bf16ToFloat(out[j]);
    }
    for (uint32_t j = 0; j < shape.hiddenSize; ++j) output[start + j] = test::floatToBf16(sum[j]);
  }
  return output;
}

struct Block {
  MoeShape shape;
  BlockMoeWeights weights;
};

// A trellis block of `experts` experts, top `top` of them a row and a gated shared expert: hidden 1024 or 2048,
// experts of 512, gate/up rotated in blocks of the hidden size, down in 512, routed codes `routed` (gate and up) and
// `down`, the shared expert's T6 and T5. Each expert's slot holds signs of its own, the up's input signs the gate's.
Block makeBlock(metal::MetalBackend &backend, uint32_t hidden, uint32_t experts, uint32_t top, uint32_t routed,
                uint32_t down, uint32_t seed) {
  constexpr uint32_t width = 512;
  Block block{MoeShape{hidden, experts, top, width}, {}};
  block.shape.trellisExperts = true;
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const auto segment = [&](uint32_t n, uint32_t k, uint32_t count, uint32_t code) {
    return QuantizedSegment::trellis(code, k, TRELLIS_OUTPUT_BLOCK, count * n, k,
                                     buffer(uint64_t{count} * (n / 16) * (k / 16) * trellis_words(code) * 4),
                                     buffer(uint64_t{count} * (n + k) / 8), buffer(uint64_t{count} * n * 4));
  };
  BlockMoeWeights &w = block.weights;
  w.slots = experts;
  w.router = QuantizedSegment::floats(experts, hidden, buffer(uint64_t{experts} * hidden * 4));
  w.sharedScalarGate = QuantizedSegment::floats(1, hidden, buffer(hidden * 4));
  w.slotTable = buffer(experts * 4);
  w.expertScales = buffer(3 * experts * 4);
  w.gate = {segment(width, hidden, experts, routed), segment(width, hidden, 1, TrellisT6)};
  w.up = {segment(width, hidden, experts, routed), segment(width, hidden, 1, TrellisT6)};
  w.down = {segment(hidden, width, experts, down), segment(hidden, width, 1, TrellisT5)};
  w.fusedTrellisGateUp = true;
  std::mt19937 random(seed);
  const auto number = [&] { return (int(random() % 201) - 100) * .005f; };
  const auto fill = [](const metal::MetalBuffer &buffer, auto value) {
    auto *p = static_cast<decltype(value()) *>(buffer.contents());
    for (uint64_t i = 0; i < buffer.sizeBytes() / sizeof(*p); ++i) p[i] = value();
  };
  fill(w.router.plane0, number);
  fill(w.sharedScalarGate.plane0, number);
  fill(w.expertScales, [&] { return 1.0f + number(); });
  auto *slots = static_cast<uint32_t *>(w.slotTable.contents());
  for (uint32_t i = 0; i < experts; ++i) slots[i] = experts - 1 - i;
  for (const auto *projection : {&w.gate, &w.up, &w.down})
    for (const auto *part : {&projection->routed, &projection->shared}) {
      fill(part->plane0, [&] { return uint32_t(random()); });
      fill(part->plane1, [&] { return uint32_t(random()); });
      fill(part->meta, [&] { return (1.0f + number()) * .001f; });
    }
  // oQh's gate_up_proj: the up's input signs are the gate's, in every slot.
  const auto copyInput = [](const QuantizedSegment &gate, const QuantizedSegment &up, uint32_t count) {
    const uint32_t input = gate.inputSize / 8, stride = input + gate.outputSize / count / 8;
    for (uint32_t i = 0; i < count; ++i)
      std::memcpy(static_cast<uint8_t *>(up.plane1.contents()) + i * stride,
                  static_cast<const uint8_t *>(gate.plane1.contents()) + i * stride, input);
  };
  copyInput(w.gate.routed, w.up.routed, experts);
  copyInput(w.gate.shared, w.up.shared, 1);
  w.chunks = residentExpertChunks(w);
  return block;
}

MoeBuffers buffersFor(metal::MetalBackend &backend, const MoePlan &plan, uint32_t lanes) {
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const uint32_t hidden = plan.shape().hiddenSize, rows = plan.rows();
  MoeBuffers b;
  b.input = buffer(uint64_t{plan.inputRows()} * hidden * 2);
  b.residual = buffer(uint64_t{rows} * hidden * 2);
  b.output = buffer(uint64_t{rows} * hidden * 2);
  if (lanes) {
    b.lanes = lanes;
    b.laneRows = buffer(lanes * sizeof(SplashLaneRows));
    // Each 16-row verify lane drops its first and last row.
    for (uint32_t lane = 0; lane < lanes; ++lane)
      static_cast<SplashLaneRows *>(b.laneRows.contents())[lane] = {lane * 16 + 1, 14};
  }
  for (const MoeScratchField &field : kMoeScratchFields)
    if (const auto bytes = plan.workspace().*field.bytes) b.scratch.*field.buffer = buffer(bytes);
  std::mt19937 random(rows);
  auto *x = static_cast<uint16_t *>(b.input.contents());
  for (uint64_t i = 0; i < uint64_t{plan.inputRows()} * hidden; ++i)
    x[i] = test::floatToBf16((int(random() % 201) - 100) * .005f);
  auto *r = static_cast<uint16_t *>(b.residual.contents());
  for (uint64_t i = 0; i < uint64_t{rows} * hidden; ++i) r[i] = test::floatToBf16((int(random() % 201) - 100) * .002f);
  return b;
}

// The step of `rows` rows (verify lanes of 16 rows when `verified`) on the plan selectMoe gives, every tile on the
// staged instances when `staged` (MoeConfig::trellisStaged, the plan of a device without the matrix tile): its
// dispatches, and its outputs against the reference. Returns the step's expert tiles' live rows.
std::vector<uint32_t> check(metal::MetalBackend &backend, const Block &block, uint32_t rows, bool verified,
                            bool staged = false, std::optional<MoeExpertTile> expertTile = std::nullopt) {
  const auto calibration = KernelCalibration::of(backend.capabilities());
  const StepKind step = verified || rows <= kMaximumDecodeTileRows ? StepKind::Decode : StepKind::Prefill;
  MoeConfig config =
      selectMoe(calibration, Int8Activations::On, step, block.shape, block.weights.router.formatId, rows);
  require(config.trellisStaged == !calibration.projection.matrixSplits,
          "a trellis block stages its weights where the device has no matrix tile");
  if (staged) config.trellisStaged = true;
  if (expertTile) config.expertTile = *expertTile;
  const MoePlan plan = MoE::plan(block.shape, rows, config);
  require(plan.tileRows() >= 16 && !config.narrowRows && !config.int8Passes && !config.chainedPasses,
          "a trellis block's plan gathers onto 16-row tiles at least");
  MoeBuffers b = buffersFor(backend, plan, verified ? rows / 16 : 0);
  const std::string label =
      std::to_string(rows) + (verified ? " verified rows" : " rows") + (config.trellisStaged ? " staged" : "");
  metal::CommandGraph graph;
  test::addMoeStep(graph, b, block.weights, plan);
  const auto steps = graph.dispatches();
  const auto named = [&](const std::string &name) {
    const auto at = std::find_if(steps.begin(), steps.end(), [&](const auto &d) { return d.pipelineName == name; });
    require(at != steps.end(), label + ": no " + name);
    return *at;
  };
  const std::string tile = std::string("_") + (config.trellisStaged ? "s" : "") + "m" + std::to_string(plan.tileRows());
  const auto gather = named("moe_trellis_rotate_b" + std::to_string(block.shape.hiddenSize));
  std::vector<metal::ComputeDispatch> passes;
  std::ranges::copy_if(steps, std::back_inserter(passes),
                       [&](const auto &d) { return d.pipelineName == "moe_trellis_pass" + tile; });
  require(passes.size() == 2, label + ": a gate/up pass and a down pass");
  const auto &gateUp = passes[0], &down = passes[1];
  const auto rotateDown = named("moe_trellis_rotate_b512");
  const auto g = paramsOf<MoeTrellisRotateParams>(gather), d = paramsOf<MoeTrellisRotateParams>(rotateDown);
  require(g.source == MOE_TRELLIS_GATHER && d.source == MOE_TRELLIS_SWIGLU && g.projection == 0 &&
              d.projection == 2 && g.width == block.shape.hiddenSize &&
              d.width == 512 && gather.buffers[6].buffer.sameView(b.scratch.groupedInput) &&
              rotateDown.buffers[0].buffer.sameView(b.scratch.expertIntermediate),
          label + ": wrong trellis rotations");
  const auto p = paramsOf<MoeTrellisPassParams>(gateUp), q = paramsOf<MoeTrellisPassParams>(down);
  require(p.projection == 0 &&
              q.projection == 2 &&
              p.routed_code == block.weights.gate.routed.trellisCode && p.shared_code == TrellisT6 &&
              q.routed_code == block.weights.down.routed.trellisCode && q.shared_code == TrellisT5 &&
              p.sums_offset == g.sums_offset && q.sums_offset == d.sums_offset &&
              gateUp.threadsPerThreadgroup.x == trellis_tile_threads(config.trellisStaged) &&
              gateUp.threadgroups.x == 2 * 512 / TRELLIS_OUTPUT_BLOCK &&
              down.threadgroups.x == block.shape.hiddenSize / TRELLIS_OUTPUT_BLOCK &&
              gateUp.indirectThreadgroups.buffer.sameView(b.scratch.tileCount) &&
              gateUp.addresses.buffers == block.weights.chunks.planes() &&
              gateUp.buffers[11].buffer.sameView(b.scratch.expertIntermediate) &&
              down.buffers[11].buffer.sameView(b.scratch.expertOutput),
          label + ": wrong trellis passes");
  for (const MoeScratchField &field : kMoeScratchFields) {
    const auto &buffer = b.scratch.*field.buffer;
    if (buffer) std::memset(buffer.contents(), 0xff, buffer.sizeBytes());
  }
  std::memset(b.output.contents(), 0xff, b.output.sizeBytes());
  static_cast<void>(backend.submitCommandAsync(steps).wait());
  const auto *out = static_cast<const uint16_t *>(b.output.contents());
  const auto expected = reference(block.weights, b, plan);
  double error = 0, norm = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const double y = test::bf16ToFloat(expected[i]), diff = test::bf16ToFloat(out[i]) - y;
    require(std::isfinite(diff), label + ": non-finite trellis MoE output");
    error += diff * diff;
    norm += y * y;
  }
  require(norm > 0 && std::sqrt(error / norm) < .003,
          label + ": trellis MoE differs from the CPU reference (" + std::to_string(std::sqrt(error / norm)) + ")");
  const auto *count = static_cast<const uint32_t *>(b.scratch.tileCount.contents());
  const auto *tiles = static_cast<const MoeTileDescriptor *>(b.scratch.tileDescriptors.contents());
  std::vector<uint32_t> live;
  for (uint32_t t = 0; t < count[0]; ++t) live.push_back(tiles[t].rows);
  return live;
}

// Every decode plan of up to eight verify lanes, and the prefill plans, within their arenas.
void checkArena(const metal::MetalBackend &backend) {
  const ExecutionPlans plans(backend.capabilities(), Int8Activations::On);
  constexpr uint32_t maximum = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
  constexpr auto router = QuantizedSegment::kFloat32;
  MoeShape shape{2048, 256, 8, 512};
  shape.trellisExperts = true;
  const auto arena = plans.moeWorkspace(shape, router, maximum, StepKind::Decode);
  for (uint32_t rows = 1; rows <= maximum; ++rows) {
    const auto plan = plans.moe(shape, router, rows, StepKind::Decode);
    require(plan.tileRows() >= 16 && plan.workspace().groupedInputBytes >= trellisGroupedBytes(shape, rows, plan.tileRows()),
            "a trellis decode plan's grouped input holds its rotated rows");
    for (auto field : kMoeWorkspaceFields)
      require(plan.workspace().*field <= arena.*field, "trellis step exceeds the eight-lane arena");
  }
  const auto prefill = plans.moeWorkspace(shape, router, SPLASH_PREFILL_TOKEN_BUDGET, StepKind::Prefill);
  for (uint32_t rows : {64u, 65u, 128u, 255u, 256u, 257u, 2048u}) {
    const auto plan = plans.moe(shape, router, rows, StepKind::Prefill);
    for (auto field : kMoeWorkspaceFields)
      require(plan.workspace().*field <= prefill.*field, "trellis step exceeds the prefill arena");
  }
}

// What the passes refuse: a gate and up that are not one gate_up_proj, and routed and shared experts of other
// rotation blocks in a pass.
void checkRefusals(metal::MetalBackend &backend) {
  Block block = makeBlock(backend, 1024, 8, 2, TrellisT3, TrellisT4, 1);
  const auto calibration = KernelCalibration::of(backend.capabilities());
  const MoePlan plan = MoE::plan(
      block.shape, 1, selectMoe(calibration, Int8Activations::On, StepKind::Decode, block.shape, block.weights.router.formatId, 1));
  const MoeBuffers b = buffersFor(backend, plan, 0);
  const auto refuses = [&](BlockMoeWeights weights, const char *error, const std::string &what) {
    weights.chunks = residentExpertChunks(weights);
    metal::CommandGraph graph;
    test::rejects([&] { test::addMoeStep(graph, b, weights, plan); }, error, "accepted " + what);
    require(graph.empty(), "encoded a refused trellis block: " + what);
  };
  BlockMoeWeights apart = block.weights;
  apart.fusedTrellisGateUp = false;
  refuses(apart, "one input rotation and code", "trellis gate and up apart");
  BlockMoeWeights small = block.weights;
  small.down.shared.rotIn = 256;
  refuses(small, "one rotation block a pass", "routed and shared downs of other rotation blocks");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: trellis-moe METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkArena(backend);
    checkRefusals(backend);
    // Top 2 of 8 (the 35B's ratio, top 8 of 256, at a test's weights) on the plans the device selects, and prompt
    // chunks on 32- and 64-row tiles whatever its calibration picks: tiles of one to four fragments.
    const Block small = makeBlock(backend, 1024, 8, 2, TrellisT3, TrellisT4, 7);
    const Block wide = makeBlock(backend, 2048, 16, 4, TrellisT3p5, TrellisT3, 11);
    uint32_t fragments[5] = {};
    for (const auto &[block, rows, verified] :
         {std::tuple{&small, 1u, false}, std::tuple{&small, 2u, false}, std::tuple{&small, 3u, false},
          std::tuple{&small, 9u, false}, std::tuple{&small, 16u, true}, std::tuple{&small, 33u, false},
          std::tuple{&small, 64u, true}, std::tuple{&small, 80u, true}, std::tuple{&small, 129u, false},
          std::tuple{&small, 256u, false}, std::tuple{&small, 420u, false}, std::tuple{&wide, 1u, false}, std::tuple{&wide, 7u, false},
          std::tuple{&wide, 48u, true}, std::tuple{&wide, 200u, false}})
      for (const uint32_t rows : check(backend, *block, rows, verified)) ++fragments[(rows + 15) / 16];
    for (const auto &[rows, tile] : {std::pair{129u, MoeExpertTile::M32}, std::pair{420u, MoeExpertTile::M64}})
      for (const uint32_t live : check(backend, small, rows, false, false, tile)) ++fragments[(live + 15) / 16];
    require(fragments[1] && fragments[2] && fragments[3] && fragments[4], "the steps ran tiles of one to four fragments");
    // Every tile on the staged instances, as a device without the matrix tile runs them.
    for (const auto &[block, rows, verified] :
         {std::tuple{&small, 3u, false}, std::tuple{&small, 64u, true}, std::tuple{&small, 129u, false},
          std::tuple{&wide, 48u, true}})
      static_cast<void>(check(backend, *block, rows, verified, true));
    static_cast<void>(check(backend, small, 420, false, true, MoeExpertTile::M64));
    std::cout << "trellis-moe: " << fragments[1] << "/" << fragments[2] << "/"
              << fragments[3] << "/" << fragments[4] << " tiles of 1-4 fragments PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "trellis-moe: FAIL: " << error.what() << '\n';
    return 1;
  }
}
