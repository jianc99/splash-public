#include "LinearNumerics.hpp"
#include "MoeStep.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/TrellisMoe.h"
#include "ops/ExecutionPlans.hpp"
#include "ops/KernelSelection.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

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

// Compare complete routing, expert passes and combine with the single-row kernels.
// Each projection has independent signs, including both shared gate and up.
void compare(metal::MetalBackend &backend, const BlockMoeWeights &weights, MoeBuffers b, const MoePlan &plan) {
  std::mt19937 random(42);
  const auto fill = [](const metal::MetalBuffer &buffer, auto value) {
    auto *p = static_cast<decltype(value()) *>(buffer.contents());
    for (uint64_t i = 0; i < buffer.sizeBytes() / sizeof(*p); ++i) p[i] = value();
  };
  const auto number = [&] { return (int(random() % 201) - 100) * .005f; };
  fill(b.input, [&] { return test::floatToBf16(number()); });
  fill(b.residual, [] { return uint16_t{0}; });
  fill(weights.router.plane0, number);
  fill(weights.sharedScalarGate.plane0, number);
  fill(weights.expertScales, [&] { return 1.0f + number(); });
  auto *slots = static_cast<uint32_t *>(weights.slotTable.contents());
  for (uint32_t i = 0; i < weights.slots; ++i) slots[i] = weights.slots - 1 - i;
  for (const auto *projection : {&weights.gate, &weights.up, &weights.down}) {
    for (const auto *part : {&projection->routed, &projection->shared}) {
      const auto word = [&] { return uint32_t(random()); };
      fill(part->plane0, word);
      fill(part->plane1, word);
      fill(part->meta, [&] { return (1.0f + number()) * .001f; });
    }
  }
  const bool matrix = plan.configuration().trellisMatrix;
  const auto shape = plan.shape();
  const uint32_t rows = plan.rows(), routes = rows * shape.routesPerToken();
  if (matrix) {
    require(plan.tileRows() == 8 && !plan.configuration().narrowRows &&
                plan.workspace().groupedInputBytes >= 4ull * (routes + 7) *
                    std::max(shape.hiddenSize, shape.expertIntermediateSize),
            "short trellis step lacks padded input planes");
    // Each 16-row verify lane drops its first and last row. Shared
    // routes remain live, so the packed route list ends before capacity.
    for (uint32_t lane = 0; lane < b.lanes; ++lane)
      static_cast<SplashLaneRows *>(b.laneRows.contents())[lane] = {lane * 16 + 1, 14};
    test::requireExtent(backend, b.scratch.groupedInput, plan.workspace().groupedInputBytes, 2,
                        "MoE grouped input", [&](metal::CommandGraph &g, const metal::MetalBuffer &view) {
                          auto shortened = b;
                          shortened.scratch.groupedInput = view;
                          test::addMoeStep(g, shortened, weights, plan);
                        });
  }
  const auto run = [&](bool reference) {
    auto config = plan.configuration();
    if (reference) config.trellisMatrix = false;
    if (reference && !matrix) {
      b.lanes = 1;
      b.laneRows = test::sharedBuffer(backend, sizeof(SplashLaneRows));
      *static_cast<SplashLaneRows *>(b.laneRows.contents()) = {0, plan.rows()};
    }
    metal::CommandGraph graph;
    test::addMoeStep(graph, b, weights, MoE::plan(shape, rows, config));
    const auto steps = graph.dispatches();
    require(steps.size() == (reference ? 6 : 10), "wrong trellis expert dispatch count");
    if (reference || !matrix)
      require(steps[3].pipelineName == (reference ? "moe_trellis_gate_up" : "moe_trellis_rotate"),
              "wrong trellis expert path");
    if (!matrix && !reference)
      for (uint32_t i : {4u, 6u, 8u})
        require(steps[i].pipelineName == "moe_trellis_staged" &&
                    steps[i].constants == std::vector<uint32_t>{uint32_t(config.trellisRegisters)},
                "wrong trellis weight specialization");
    if (matrix && !reference)
      for (uint32_t i : {3u, 5u, 7u}) {
        const auto &rotate = steps[i], &multiply = steps[i + 1];
        require(rotate.pipelineName == "moe_trellis_matrix_rotate" && rotate.threadgroups.y == routes &&
                    multiply.pipelineName == "moe_trellis_matrix" && multiply.threadsPerThreadgroup.x == 256 &&
                    multiply.threadgroups.y == plan.maximumTiles() &&
                    multiply.indirectThreadgroups.buffer.sameView(b.scratch.tileCount),
                "wrong trellis matrix dispatch");
      }
    for (const MoeScratchField &field : kMoeScratchFields) {
      const auto &buffer = b.scratch.*field.buffer;
      if (buffer) std::memset(buffer.contents(), 0xff, buffer.sizeBytes());
    }
    std::memset(b.output.contents(), 0xff, b.output.sizeBytes());
    static_cast<void>(backend.submitCommandAsync(steps).wait());
    if (matrix && b.lanes) {
      const auto *indices = static_cast<const uint32_t *>(b.scratch.routeRows.contents());
      const uint32_t live = routes - 2 * b.lanes * shape.expertsPerToken;
      require(indices[routes - 1] + 1 == live, "wrong verified trellis route count");
      for (uint32_t i = 0; i < routes; ++i) {
        const auto row = i / shape.routesPerToken() % 16;
        const bool skipped = (row == 0 || row == 15) && i % shape.routesPerToken() < shape.expertsPerToken;
        require(skipped ? indices[i] == UINT32_MAX : indices[i] < live, "verified trellis route mismatch");
      }
    }
    const auto *out = static_cast<const uint16_t *>(b.output.contents());
    return std::vector<uint16_t>(out, out + b.output.sizeBytes() / sizeof(*out));
  };
  const auto actual = run(false), reference = run(true);
  double error = 0, norm = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    const double y = test::bf16ToFloat(reference[i]), diff = test::bf16ToFloat(actual[i]) - y;
    error += diff * diff;
    norm += y * y;
  }
  require(norm > 0 && std::sqrt(error / norm) < .003, "staged Trellis MoE differs from the single-row path");
}

// Qwen4-35B, eight full verify lanes. A smaller matrix step may need
// more scratch than the longest step, which uses the ordinary kernels.
void checkArena(const metal::MetalBackend &backend) {
  const ExecutionPlans plans(backend.capabilities(), Int8Activations::On);
  constexpr uint32_t maximum = SPLASH_MAXIMUM_BATCH_WIDTH * SPLASH_TARGET_VERIFY_ROWS;
  constexpr auto router = QuantizedSegment::kFloat32;
  MoeShape shape{2048, 256, 8, 512};
  shape.trellisExperts = true;
  const auto arena = plans.moeWorkspace(shape, router, maximum, StepKind::Decode);
  const bool matrix = plans.calibration().projection.matrixSplits.has_value();
  for (uint32_t rows = 1; rows <= maximum; ++rows) {
    const auto plan = plans.moe(shape, router, rows, StepKind::Decode);
    require(plan.configuration().trellisMatrix == (matrix && rows <= 64), "wrong trellis matrix boundary");
    for (auto field : kMoeWorkspaceFields)
      require(plan.workspace().*field <= arena.*field, "trellis step exceeds the eight-lane arena");
  }
  shape.trellisExperts = false;
  require(!plans.moe(shape, router, 64, StepKind::Decode).configuration().trellisMatrix,
          "trellis matrix selected for mixed layers");
}

// Encode at the exact plane extents. A large prompt ends in a partial
// shared tile and exercises both halves of a 64-row grouping.
void check(metal::MetalBackend &backend, uint32_t rows, bool verified, MoeExpertTile tile = MoeExpertTile::M8,
           bool calibrated = false) {
  const bool large = calibrated && rows == 9;
  const uint32_t hidden = large ? 2048 : 256, width = large ? 512 : 128, experts = 8;
  MoeShape shape{hidden, experts, large ? 8u : 2u, width};
  shape.trellisExperts = calibrated;
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const auto segment = [&](uint32_t n, uint32_t k, uint32_t count, uint32_t code, uint32_t rotation) {
    return QuantizedSegment::trellis(code, rotation, 128, count * n, k,
        buffer(count * (n / 16) * (k / 16) * trellis_words(code) * 4),
        buffer(count * (n + k) / 8), buffer(count * n * 4));
  };
  BlockMoeWeights weights;
  weights.slots = experts;
  weights.router = QuantizedSegment::floats(experts, hidden, buffer(experts * hidden * 4));
  weights.sharedScalarGate = QuantizedSegment::floats(1, hidden, buffer(hidden * 4));
  weights.slotTable = buffer(experts * 4);
  weights.expertScales = buffer(3 * experts * 4);
  weights.gate = {segment(width, hidden, experts, calibrated ? TrellisT2 : TrellisT3, hidden),
                  segment(width, hidden, 1, TrellisT4, 64)};
  weights.up = {segment(width, hidden, experts, TrellisT3, hidden),
                segment(width, hidden, 1, calibrated ? TrellisT2p5 : TrellisT5, 128)};
  weights.down = {segment(hidden, width, experts, calibrated ? (rows % 2 ? TrellisT3p5 : TrellisT5) : TrellisT4, width),
                  segment(hidden, width, 1, TrellisT6, 32)};

  MoeConfig config;
  config.expertTile = tile;
  config.chainedPasses = verified;
  if (calibrated) {
    const auto calibration = KernelCalibration::of(backend.capabilities());
    config = selectMoe(calibration, Int8Activations::On, verified ? StepKind::Decode : StepKind::Prefill,
                       shape, weights.router.formatId, rows);
    const bool registers = calibration.projection.matrixSplits.has_value();
    require(config.trellisMatrix == (registers && rows <= 64) &&
                config.trellisRegisters == (registers && rows > 64),
            "wrong trellis expert selection");
    if (!registers && rows <= 64) return;
  }
  const MoePlan plan = MoE::plan(shape, rows, config);
  MoeBuffers b;
  b.input = buffer(plan.inputRows() * hidden * 2);
  b.residual = buffer(rows * hidden * 2);
  b.output = buffer(rows * hidden * 2);
  if (verified) {
    b.lanes = calibrated ? rows / 16 : 1;
    b.laneRows = buffer(b.lanes * sizeof(SplashLaneRows));
  }
  for (const MoeScratchField &field : kMoeScratchFields)
    if (const auto bytes = plan.workspace().*field.bytes) b.scratch.*field.buffer = buffer(bytes);

  if (calibrated || rows > 64) return compare(backend, weights, b, plan);

  metal::CommandGraph graph;
  test::addMoeStep(graph, b, weights, plan);
  const auto steps = graph.dispatches();
  require(steps.size() == 6 && steps[2].pipelineName == (verified ? "moe_group_routes_verified" : "moe_group_routes") &&
              !paramsOf<MoeGroupParams>(steps[2]).chained && steps[5].pipelineName == "moe_combine",
          "unexpected Trellis MoE routing or combine");
  const auto &gate = steps[3], &down = steps[4];
  const uint32_t routes = rows * shape.routesPerToken();
  require(gate.pipelineName == "moe_trellis_gate_up" && down.pipelineName == "moe_trellis_down" &&
              gate.threadgroups.x == 1 && down.threadgroups.x == 2 && gate.threadgroups.y == routes &&
              down.threadgroups.y == routes && gate.threadsPerThreadgroup.x == 128 && down.threadsPerThreadgroup.x == 128,
          "wrong Trellis MoE grid");
  require(gate.buffers.size() == 19 && down.buffers.size() == 13 &&
              gate.buffers[0].buffer.sameView(b.input) && gate.buffers[10].buffer.sameView(weights.gate.shared.plane1) &&
              gate.buffers[14].buffer.sameView(weights.up.routed.meta) &&
              gate.buffers[18].buffer.sameView(b.scratch.expertIntermediate) &&
              down.buffers[0].buffer.sameView(b.scratch.expertIntermediate) &&
              down.buffers[12].buffer.sameView(b.scratch.expertOutput),
          "wrong Trellis MoE buffer binding");
  const auto gu = paramsOf<TrellisMoeGateUpParams>(gate);
  const auto d = paramsOf<TrellisMoeParams>(down);
  require(gu.gate.routes == routes && gu.gate.output_size == width && gu.gate.projection.code == TrellisT3 &&
              gu.gate.projection.shared_rot_in == 64 && gu.up.shared_code == TrellisT5 && d.output_size == hidden &&
              d.input_size == width && d.projection.code == TrellisT4 && d.projection.shared_rot_in == 32,
          "wrong Trellis MoE expert layout");

  auto &signs = weights.down.routed.plane1;
  test::requireExtent(backend, signs, signs.sizeBytes(), 4, "MoE expert down",
      [&](metal::CommandGraph &g, const metal::MetalBuffer &view) {
        auto changed = weights;
        changed.down.routed.plane1 = view;
        test::addMoeStep(g, b, changed, plan);
      });
  weights.up.shared = {};
  metal::CommandGraph refused;
  test::rejects([&] { test::addMoeStep(refused, b, weights, plan); }, "MoE shared up", "accepted missing shared up");
  require(refused.empty(), "encoded an incomplete Trellis MoE block");
}
} // namespace

int main(int argc, char **argv) {
  try {
    test::require(argc == 2, "usage: trellis-moe METALLIB");
    metal::MetalBackend backend(argv[1]);
    checkArena(backend);
    check(backend, 1, true);
    check(backend, 17, false);
    check(backend, 129, false);
    check(backend, 113, false, MoeExpertTile::M64);
    for (uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 16u, 64u, 65u, 129u})
      check(backend, rows, rows == 16 || rows == 64, MoeExpertTile::M8, true);
    std::cout << "trellis_moe_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "trellis_moe_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
