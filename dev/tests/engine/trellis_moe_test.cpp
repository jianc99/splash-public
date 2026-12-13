#include "LinearNumerics.hpp"
#include "MoeStep.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/TrellisMoe.h"
#include "metal/kernels/common/trellis.h"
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

// The single-row kernels rotate in FP32. For a staged projection, store
// the normalized row in BF16 once, then keep the dot and output transform
// in FP32. Read one logical expert, without the GPU's grouped row mapping.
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

std::vector<uint16_t> project(const QuantizedSegment &w, uint32_t slot, uint32_t n, const uint16_t *in,
                              float factor, bool staged) {
  const uint32_t k = w.inputSize, code = w.trellisCode;
  const auto *signs = static_cast<const uint32_t *>(w.plane1.contents()) + slot * ((k + n) / 32);
  const auto *scales = static_cast<const float *>(w.meta.contents()) + slot * n;
  const auto *words = static_cast<const uint32_t *>(w.plane0.contents()) + slot * (k / 16) * (n / 16) * code;
  const auto sign = [&](uint32_t i) { return (signs[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f; };
  std::vector<float> x(k), y(n);
  for (uint32_t i = 0; i < k; ++i) x[i] = sign(i) * test::bf16ToFloat(in[i]);
  hadamard(x, w.rotIn);
  if (staged)
    for (auto &value : x) value = test::bf16ToFloat(test::floatToBf16(value));
  // These experts have whole 64-input groups. Unpack the four-way
  // interleave into a canonical FITQ tile before decoding its rows.
  require(k % 64 == 0, "unexpected test expert width");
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
  hadamard(y, 128);
  std::vector<uint16_t> result(n);
  for (uint32_t i = 0; i < n; ++i) result[i] = test::floatToBf16(sign(k + i) * y[i] * factor);
  return result;
}

std::vector<uint16_t> reference(const BlockMoeWeights &w, const MoeBuffers &b, const MoePlan &plan, bool staged) {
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
      if (plan.configuration().trellisMatrix && b.lanes && (r % 16 == 0 || r % 16 == 15) && i < shape.expertsPerToken) continue;
      const auto at = r * shape.routesPerToken() + i, e = selected[at];
      const bool shared = i == shape.expertsPerToken;
      require(shared ? e == shape.experts : e < shape.experts, "invalid expert selection");
      const auto apply = [&](const BlockExpertProjection &p, uint32_t part, const uint16_t *x) {
        return project(shared ? p.shared : p.routed, shared ? 0 : slots[e], p.shared.outputSize, x,
                       shared ? 1.f : scales[part * shape.experts + e], staged);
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

// Check grouped expert passes and combine against a token-order CPU reference.
// Exercise both independent projections and a split gate/up input.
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
  if (weights.fusedTrellisGateUp) {
    const auto copyInput = [](const QuantizedSegment &gate, const QuantizedSegment &up, uint32_t count) {
      const auto input = gate.inputSize / 8;
      const auto stride = input + gate.outputSize / count / 8;
      for (uint32_t i = 0; i < count; ++i)
        std::memcpy(static_cast<uint8_t *>(up.plane1.contents()) + i * stride,
                    static_cast<const uint8_t *>(gate.plane1.contents()) + i * stride, input);
    };
    copyInput(weights.gate.routed, weights.up.routed, weights.slots);
    copyInput(weights.gate.shared, weights.up.shared, 1);
  }
  const bool matrix = plan.configuration().trellisMatrix;
  const auto shape = plan.shape();
  const uint32_t rows = plan.rows(), routes = rows * shape.routesPerToken();
  if (matrix) {
    require(plan.tileRows() == 8 && !plan.configuration().narrowRows &&
                plan.workspace().groupedInputBytes >= 2ull * (routes + 15) *
                    std::max(shape.hiddenSize, shape.expertIntermediateSize),
            "short trellis step lacks a padded input plane");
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
  const auto run = [&](bool direct) {
    auto config = plan.configuration();
    if (direct) config.trellisMatrix = false;
    if (direct && !matrix) {
      b.lanes = 1;
      b.laneRows = test::sharedBuffer(backend, sizeof(SplashLaneRows));
      *static_cast<SplashLaneRows *>(b.laneRows.contents()) = {0, plan.rows()};
    }
    metal::CommandGraph graph;
    test::addMoeStep(graph, b, weights, MoE::plan(shape, rows, config));
    const auto steps = graph.dispatches();
    if (direct) {
      require(steps.size() == 6 && steps[3].pipelineName == "moe_trellis_gate_up", "wrong expert reference");
    } else {
      require(steps.size() == (weights.fusedTrellisGateUp ? 9 : 10), "wrong trellis expert dispatch count");
      uint32_t index = 3;
      for (uint32_t pass = 0; pass < 3; ++pass) {
        if (pass != 1 || !weights.fusedTrellisGateUp) {
          const auto &rotate = steps[index++];
          const bool large = (matrix || config.trellisRegisters) && shape.hiddenSize == 2048 && pass < 2;
          require(rotate.threadsPerThreadgroup.x == (large ? 1024u : TRELLIS_THREADS), "wrong rotation width");
          require(rotate.pipelineName == "moe_trellis_rotate_bf16" && rotate.buffers.size() == 7 &&
                      rotate.addresses.buffers == weights.chunks.planes() &&
                      rotate.buffers[2].buffer.sameView(b.scratch.routeRows) &&
                      rotate.threadgroups.y == routes, "wrong trellis input transform");
        }
        const auto &p = pass == 0 ? weights.gate : pass == 1 ? weights.up : weights.down;
        std::vector<uint32_t> expected{p.routed.trellisCode, p.shared.trellisCode};
        if (!matrix) expected.push_back(config.trellisRegisters);
        const auto &multiply = steps[index++];
        require(multiply.constants == expected, "wrong trellis formats");
        require(multiply.buffers.size() == 8 && multiply.buffers[0].buffer.sameView(b.scratch.groupedInput) &&
                    multiply.addresses.buffers == weights.chunks.planes(),
                "wrong trellis input binding");
        if (matrix)
          require(multiply.pipelineName == "moe_trellis_matrix" && multiply.threadsPerThreadgroup.x == 256 &&
                      multiply.threadgroups.y == plan.maximumTiles() &&
                      multiply.indirectThreadgroups.buffer.sameView(b.scratch.tileCount),
                  "wrong trellis matrix dispatch");
        else
          require(multiply.pipelineName == "moe_trellis_staged", "wrong trellis staged dispatch");
      }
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
    const auto expected = reference(weights, b, plan, !direct);
    double error = 0, norm = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const double y = test::bf16ToFloat(expected[i]), diff = test::bf16ToFloat(out[i]) - y;
      error += diff * diff;
      norm += y * y;
    }
    require(norm > 0 && std::sqrt(error / norm) < .003, "Trellis MoE differs from CPU reference");
  };
  run(false);
  run(true);
}

// Qwen4-35B, eight full verify lanes. The matrix pass can handle holes in
// the verified route list. Only a sufficiently full prefill uses staging.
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
    require(plan.configuration().trellisMatrix == matrix, "wrong trellis verify path");
    for (auto field : kMoeWorkspaceFields)
      require(plan.workspace().*field <= arena.*field, "trellis step exceeds the eight-lane arena");
  }
  const auto prefill = plans.moeWorkspace(shape, router, SPLASH_PREFILL_TOKEN_BUDGET, StepKind::Prefill);
  const auto warm = plans.prefillRowClasses(std::pair{shape, router}, {}, {}, true);
  require(!matrix || std::ranges::find(warm, 256u) != warm.end(), "long trellis prefill not warmed");
  for (uint32_t rows : {64u, 65u, 128u, 255u, 256u, 257u}) {
    const auto plan = plans.moe(shape, router, rows, StepKind::Prefill);
    require(plan.configuration().trellisMatrix == (matrix && rows < 256) &&
                plan.configuration().trellisRegisters == (matrix && rows >= 256),
            "wrong trellis prefill boundary");
    for (auto field : kMoeWorkspaceFields)
      require(plan.workspace().*field <= prefill.*field, "trellis step exceeds the prefill arena");
  }
  shape.trellisExperts = false;
  require(!plans.moe(shape, router, 64, StepKind::Decode).configuration().trellisMatrix,
          "trellis matrix selected without trellis experts");
}

// Encode at the exact plane extents. A large prompt ends in a partial
// shared tile and exercises both halves of a 64-row grouping.
void check(metal::MetalBackend &backend, uint32_t rows, bool verified, MoeExpertTile tile = MoeExpertTile::M8,
           bool calibrated = false, bool fused = false) {
  const bool large = calibrated && rows == 9;
  // 2 of 64 has the production ratio of 8 of 256, without large weights.
  const uint32_t hidden = large || (fused && rows == 256) ? 2048 : 256;
  const uint32_t width = large ? 512 : 128;
  const uint32_t experts = calibrated && rows >= 65 ? 64 : 8;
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
                  segment(width, hidden, 1, TrellisT4, hidden == 2048 ? hidden : 64)};
  weights.up = {segment(width, hidden, experts, TrellisT3, hidden),
                segment(width, hidden, 1, calibrated ? TrellisT2p5 : TrellisT5, hidden == 2048 ? hidden : 128)};
  weights.down = {segment(hidden, width, experts, calibrated ? (rows % 2 ? TrellisT3p5 : TrellisT5) : TrellisT4, width),
                  segment(hidden, width, 1, TrellisT6, 32)};

  weights.fusedTrellisGateUp = fused;
  if (fused) weights.up.shared.rotIn = weights.gate.shared.rotIn;
  weights.chunks = residentExpertChunks(weights);
  MoeConfig config;
  config.expertTile = tile;
  config.chainedPasses = verified;
  if (calibrated) {
    const auto calibration = KernelCalibration::of(backend.capabilities());
    config = selectMoe(calibration, Int8Activations::On, verified ? StepKind::Decode : StepKind::Prefill,
                       shape, weights.router.formatId, rows);
    const bool registers = calibration.projection.matrixSplits.has_value();
    require(config.trellisMatrix == (registers && rows < 256) &&
                config.trellisRegisters == (registers && rows >= 256),
            "wrong trellis expert selection");
    if (!registers && rows < 256) return;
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
  require(gate.buffers.size() == 13 && down.buffers.size() == 10 &&
              gate.buffers[0].buffer.sameView(b.input) && gate.buffers[7].buffer.sameView(weights.gate.shared.plane1) &&
              gate.addresses.buffers == weights.chunks.planes() && down.addresses.buffers == gate.addresses.buffers &&
              gate.addresses.buffers->at(5).sameView(weights.up.routed.meta) &&
              gate.buffers[12].buffer.sameView(b.scratch.expertIntermediate) &&
              down.buffers[0].buffer.sameView(b.scratch.expertIntermediate) &&
              down.buffers[9].buffer.sameView(b.scratch.expertOutput),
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
        changed.chunks = residentExpertChunks(changed);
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
    for (uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 65u, 129u, 255u, 256u})
      check(backend, rows, false, MoeExpertTile::M8, true);
    for (uint32_t rows : {16u, 64u, 80u, 128u}) check(backend, rows, true, MoeExpertTile::M8, true);
    check(backend, 80, true, MoeExpertTile::M8, true, true);
    check(backend, 256, false, MoeExpertTile::M8, true, true);
    std::cout << "trellis_moe_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "trellis_moe_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
