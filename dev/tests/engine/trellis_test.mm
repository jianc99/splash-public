// FITQ 1.0 section 6.8 tile checks, dense projections, and resident MoE.
// The checksum pairs are from Morrowmake, Copyright 2026, CC BY 4.0.
// https://github.com/Morrowmake/fitq/blob/794c838a678cc720d5cd69ebc80cf7ae52c1b2d7/FORMAT.md
// https://creativecommons.org/licenses/by/4.0/
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/MoE.h"
#include "metal/abi/TrellisMoe.h"
#include "metal/kernels/common/trellis.h"
#include "ops/Linear.hpp"
#include "ops/Trellis.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {
using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;
using test::sharedBuffer;

struct Vector {
  TrellisCode code;
  float centre;
  uint32_t sum, check;
};

constexpr Vector kTiles[] = {
    {TrellisT2, 32347.f / 256, 32953, 0x43d88e},   {TrellisT2p5, 32347.f / 256, 31815, 0x3f11f1},
    {TrellisT3, 32347.f / 256, 33981, 0x40ff36},   {TrellisT3p5, 21.f, 5395, 0x0a6906},
    {TrellisT4, 28.5f, 7444, 0x0e8e63},           {TrellisT5, 114.5f, 29464, 0x395cea},
    {TrellisT6, 112.5f, 29236, 0x38d490},
};

uint32_t next(uint32_t &state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = sharedBuffer(backend, values.size() * sizeof(T));
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}

// Generate tensors directly in FITQ order. The first tile is the specification's.
struct Matrix {
  uint32_t code, k, n, rotation;
  std::vector<uint32_t> words, signs;
  std::vector<float> scales;
  MetalBuffer tiles, bits, rows;

  Matrix(MetalBackend &backend, uint32_t code, uint32_t k, uint32_t n, uint32_t rotation,
         uint32_t slots = 1, uint32_t seed = 0x12345678)
      : code(code), k(k), n(n), rotation(rotation), words(slots * n * k / 256 * code),
        signs(slots * (n + k) / 32), scales(slots * n) {
    for (auto &word : words) word = next(seed);
    for (auto &word : signs) word = next(seed);
    for (auto &scale : scales) scale = (8 + next(seed) % 32) / 16384.f;
    // Keep the CPU reference in FITQ order. Only the GPU view interleaves
    // corresponding words of four adjacent K tiles, never across rows.
    if (k % 64 == 0) {
      tiles = sharedBuffer(backend, words.size() * sizeof(uint32_t));
      auto *dst = static_cast<uint32_t *>(tiles.contents());
      for (size_t base = 0; base < words.size(); base += 4 * code)
        for (uint32_t word = 0; word < code; ++word)
          for (uint32_t tile = 0; tile < 4; ++tile)
            *dst++ = words[base + tile * code + word];
    } else {
      tiles = upload(backend, words);
    }
    bits = upload(backend, signs);
    rows = upload(backend, scales);
  }

  float sign(uint32_t i, uint32_t slot = 0) const {
    return (signs[slot * ((k + n) / 32) + i / 32] >> (i % 32)) & 1u ? -1.f : 1.f;
  }
};

// Use the entries of the normalized Hadamard matrix directly, independently of the GPU butterflies.
double h(uint32_t i, uint32_t j, uint32_t width) {
  return (std::popcount(i & j) % 2 ? -1.0 : 1.0) / std::sqrt(width);
}

std::vector<float> project(const Matrix &w, const uint16_t *input, bool staged, uint32_t slot = 0,
                           double *blockMagnitude = nullptr) {
  std::vector<double> x(w.k), y(w.n);
  for (uint32_t i = 0; i < w.k; ++i) {
    const uint32_t base = i - i % w.rotation;
    for (uint32_t j = 0; j < w.rotation; ++j)
      x[i] += h(i % w.rotation, j, w.rotation) * w.sign(base + j, slot) * bf16ToFloat(input[base + j]);
  }
  // Only the staged path stores H(Dx) as BF16. Round after the entire
  // normalized rotation, before the dot, not its products or partial sums.
  if (staged)
    for (auto &value : x) value = bf16ToFloat(floatToBf16(float(value)));
  for (uint32_t i = 0; i < w.n; ++i) {
    for (uint32_t j = 0; j < w.k; j += 4) {
      const auto *tile = w.words.data() + (((slot * w.n + i) / 16) * (w.k / 16) + j / 16) * w.code;
      const auto q = trellis_quad(tile, w.code, i % 16, (j % 16) / 4);
      for (uint32_t v = 0; v < 4; ++v) y[i] += x[j + v] * q[v];
    }
    y[i] *= w.scales[slot * w.n + i];
  }
  // Every row of H128 has the same absolute coefficients. Bound the
  // final seven additions by their inputs, including when they cancel.
  if (blockMagnitude)
    for (uint32_t j = 0; j < w.n; ++j)
      blockMagnitude[j / 128] += std::abs(y[j]) / std::sqrt(128.0);
  std::vector<float> result(w.n);
  for (uint32_t i = 0; i < w.n; ++i) {
    double total = 0;
    for (uint32_t j = 0; j < 128; ++j) total += h(i % 128, j, 128) * y[i / 128 * 128 + j];
    result[i] = float(total) * w.sign(w.k + i, slot);
  }
  return result;
}

static_assert(ops::trellisPrefillRows(8192) == 8 && ops::trellisPrefillRows(2048) == 32);
static_assert(ops::trellisPrefillRows(512) == 128 && ops::trellisPrefillRows(3072) == 22);

static_assert(ops::trellisPaddedRows(1) == 16 && ops::trellisPaddedRows(8) == 16);
static_assert(ops::trellisPaddedRows(9) == 16 && ops::trellisPaddedRows(16) == 16);

static_assert(ops::trellisPaddedRows(17) == 32 && ops::trellisPaddedRows(33) == 48);
static_assert(ops::trellisPaddedRows(127) == 128 && ops::trellisPaddedRows(129) == 129);

template <uint32_t n, uint32_t k = 192, uint32_t rotation = 64>
void dense(MetalBackend &backend, const Vector &v, uint32_t count) {
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Decode);
  const auto &projection = linear.calibration().projection;
  constexpr uint32_t offset = 13, stride = n + 37;
  const Matrix w(backend, v.code, k, n, rotation);
  uint32_t sum = 0, check = 0;
  for (uint32_t i = 0; i < 256; ++i) {
    const uint32_t q = uint32_t(trellis_quad(w.words.data(), v.code, i / 16, i % 16 / 4)[i % 4] + v.centre);
    sum += q;
    check += (i + 1) * q;
  }
  require(sum == v.sum && check == v.check, "FITQ tile checksum mismatch");

  // Long batches expose each column of the first tile with rotated unit
  // vectors. In a short batch, one impulse per block makes the rotated row
  // constant, so omitting the T2 through T3 centre correction is visible.
  std::vector<uint16_t> x(count * k), residual(count * stride);
  const bool shortBatch = count <= 16;
  if (shortBatch) {
    for (uint32_t j = 0; j < k; j += rotation) x[j] = floatToBf16(w.sign(j));
  } else {
    for (uint32_t i = 0; i < 16; ++i)
      for (uint32_t j = 0; j < rotation; ++j)
        x[i * k + j] = floatToBf16(w.sign(j) * h(i, j, rotation));
  }
  for (uint32_t i = (shortBatch ? 1 : 16) * k; i < count * k; ++i)
    x[i] = floatToBf16((int(i * 3 % 127) - 63) / 64.f);
  // A rotation above the FP16 range with an inexact BF16 mantissa.
  // Powers of two make the input and its signed sums exact in FP32.
  if constexpr (k == 64 && rotation == 64) {
    auto *last = x.data() + (count - 1) * k;
    std::fill_n(last, k, uint16_t{0});
    last[0] = floatToBf16(0x1p20f);
    last[1] = floatToBf16(0x1p10f);
  }
  for (uint32_t i = 0; i < residual.size(); ++i) residual[i] = floatToBf16((int(i % 17) - 8) / 16.f);

  auto segment = ops::QuantizedSegment::trellis(w.code, rotation, 128, n, k, w.tiles, w.bits, w.rows);
  segment.columnOffset = offset;
  const auto input = upload(backend, x), aux = upload(backend, residual);
  const auto out = sharedBuffer(backend, (count + 1) * stride * 4);
  const auto guarded = (count + TRELLIS_PREFILL_ROWS) * stride;
  const auto bf = sharedBuffer(backend, guarded * 2), added = sharedBuffer(backend, guarded * 2);
  for (auto b : {out, bf, added}) std::memset(b.contents(), 0xda, b.sizeBytes());
  CommandGraph graph;
  ops::addTrellis(graph, projection, input, {&segment, 1}, out, count, stride, ops::FloatOutput::Float32);
  if constexpr (k == 2048 && rotation == k && n == 128)
    require((graph.dispatches().front().pipelineName == "trellis_index_f32") ==
                (v.code == TrellisT6 && projection.matrixSplits.has_value()),
            "wrong FP32 indexer path");
  const uint64_t bytes = ops::trellisRotationBytes(count, k, ops::FloatOutput::BFloat16);
  const auto tile = ops::trellisTile(count, n, projection);
  if (shortBatch)
    require((tile == ops::TrellisTile::Matrix) == projection.matrixSplits.has_value(), "wrong device matrix tile");
  if (!shortBatch && projection.matrixSplits)
    require(tile == (count <= 128 ? ops::TrellisTile::Matrix : ops::TrellisTile::Prefill),
            "wrong multi-tile projection");
  const auto rotated = bytes ? sharedBuffer(backend, bytes) : MetalBuffer{};
  ops::addTrellis(graph, projection, input, {&segment, 1}, bf, count, stride, ops::FloatOutput::BFloat16, {}, rotated);
  ops::addTrellis(graph, projection, input, {&segment, 1}, added, count, stride, ops::FloatOutput::BFloat16, aux, rotated);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *tail = static_cast<const float *>(out.contents()) + count * stride;
  require(std::all_of(tail, tail + stride, [](float v) { return std::bit_cast<uint32_t>(v) == 0xdadadada; }),
          "FP32 trellis projection wrote past the last row");
  for (auto buffer : {bf, added}) {
    const auto *data = static_cast<const uint16_t *>(buffer.contents());
    require(std::all_of(data + count * stride, data + guarded, [](uint16_t v) { return v == 0xdada; }),
            "trellis wrote past the last live row");
  }
  if ((count == 3 || count == 9 || count == 17 || count == 33) && tile == ops::TrellisTile::Matrix) {
    const test::BufferExtent extents[] = {{0, count * k * 2, 2, "trellis input"},
                                          {1, count * stride * 2, 2, "trellis output"},
                                          {2, count * stride * 2, 2, "trellis residual"},
                                          {3, ops::trellisPaddedRows(count) * k * 2, 2, "trellis rotated input"}};
    test::requireExtents(backend, extents, [&](CommandGraph &g, const auto &buffers) {
      ops::addTrellis(g, projection, buffers[0], {&segment, 1}, buffers[1], count, stride, ops::FloatOutput::BFloat16,
                      buffers[2], buffers[3]);
    });
  }
  for (uint32_t i = 0; i < count; ++i) {
    double magnitude[n / 128]{}, error2 = 0, norm2 = 0;
    const auto expected = project(w, &x[i * k], false, 0, magnitude);
    const bool staged = tile != ops::TrellisTile::Linear;
    const auto rounded = staged ? project(w, &x[i * k], true) : std::vector<float>{};
    for (uint32_t j = 0; j < stride; ++j) {
      const auto at = i * stride + j;
      const auto f = static_cast<const float *>(out.contents())[at];
      const auto b = static_cast<const uint16_t *>(bf.contents())[at];
      const auto r = static_cast<const uint16_t *>(added.contents())[at];
      if (j < offset || j >= offset + n) {
        require(std::bit_cast<uint32_t>(f) == 0xdadadada && b == 0xdada && r == 0xdada, "trellis output overrun");
      } else {
        const float y = expected[j - offset];
        const double error = double(f) - y;
        const double rounding = 7 * std::numeric_limits<float>::epsilon() * magnitude[(j - offset) / 128];
        require(std::abs(error) <= 2e-6 * std::abs(y) + rounding, "trellis projection differs from reference");
        error2 += error * error;
        norm2 += double(y) * y;
        const float value = staged ? rounded[j - offset] : f;
        const float sum = value + bf16ToFloat(residual[at]);
        if (!staged) {
          require(b == floatToBf16(f) && r == floatToBf16(sum), "trellis epilogue mismatch");
        } else {
          // BF16 output rounding plus the FP32 tile sum error.
          const auto close = [&](uint16_t actual, float target) {
            return std::abs(bf16ToFloat(actual) - target) <= std::abs(target) / 256 + 2e-5f * (1 + std::abs(value));
          };
          require(close(b, value) && close(r, sum), "trellis prefill epilogue mismatch");
        }
      }
    }
    require(error2 <= 1e-12 * norm2, "trellis row relative L2 error exceeds 1e-6");
  }
}

// As in GDN, put two trellis projections and a short FP32 alpha/beta
// segment into one padded destination. Exercise the production planner.
void mixed(MetalBackend &backend, bool shared) {
  constexpr uint32_t k = 128, n = 128, tail = 16, stride = 320, rows = 513;
  Matrix a(backend, TrellisT4, k, n, k), b(backend, TrellisT6, k, n, k, 1, 0x78563412);
  std::copy_n(a.signs.begin(), k / 32, b.signs.begin());
  if (!shared) b.signs[k / 32 - 1] ^= 1u << 31;
  b.bits = upload(backend, b.signs);
  const auto tensor = [](const Matrix &m) {
    return ops::QuantizedSegment::trellis(m.code, m.rotation, 128, m.n, m.k, m.tiles, m.bits, m.rows);
  };
  auto second = tensor(b);
  second.columnOffset = n;
  std::vector<float> identity(k * tail);
  for (uint32_t i = 0; i < tail; ++i) identity[i * k + i] = 1;
  auto ab = ops::QuantizedSegment::floats(tail, k, upload(backend, identity));
  ab.columnOffset = 2 * n;
  ops::Projection p(stride, k, ops::BlockWeights{{tensor(a), second, ab}});
  std::vector<uint16_t> x(rows * k);
  for (uint32_t i = 0; i < x.size(); ++i) x[i] = floatToBf16((int(i % 67) - 33) / 64.f);
  const auto input = upload(backend, x);
  for (const auto step : {ops::StepKind::Decode, ops::StepKind::Prefill}) {
    const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, step);
    const uint32_t count = step == ops::StepKind::Decode ? 1 : rows;
    for (const auto destination : {ops::FloatOutput::Float32, ops::FloatOutput::BFloat16}) {
      p.destination = destination;
      const bool fp32 = destination == ops::FloatOutput::Float32;
      const auto output = sharedBuffer(backend, count * stride * ops::elementBytes(destination));
      require(linear.storageRows(count, p.shape()) == count, "trellis row padding");
      const auto bytes = linear.scratchSize(p.shape(), count).rotated;
      require(bytes == (fp32 ? 0u : std::max(count, 16u) * k * 2), "trellis scratch size");
      if (step == ops::StepKind::Prefill) {
        const auto full = linear.plan(p, SPLASH_PREFILL_TOKEN_BUDGET, ops::LinearEpilogue::None);
        require(full.storageRows() == SPLASH_PREFILL_TOKEN_BUDGET, "full prefill chunk plan");
      }
      CommandGraph graph;
      ops::LinearScratch scratch;
      if (bytes) scratch.rotated = sharedBuffer(backend, bytes);
      linear.addProjection(graph, input, p, output, count, scratch);
      const bool staged = !fp32 && ops::trellisTile(count, n, linear.calibration().projection) !=
                                        ops::TrellisTile::Linear;
      const auto rotations = std::ranges::count_if(graph.dispatches(), [](const auto &dispatch) {
        return dispatch.pipelineName == "trellis_rotate_bf16";
      });
      require(rotations == (staged ? (shared ? 1 : 2) : 0), "incorrect number of input rotations");
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      for (uint32_t r = 0; r < count; ++r) {
        const auto read = [&](uint32_t column) {
          const auto i = r * stride + column;
          return fp32 ? static_cast<const float *>(output.contents())[i]
                      : bf16ToFloat(static_cast<const uint16_t *>(output.contents())[i]);
        };
        const auto *in = x.data() + r * k;
        for (const auto *m : {&a, &b}) {
          const auto expected = project(*m, in, staged);
          for (uint32_t j = 0; j < n; ++j) {
            const float bound = 1e-4f + (fp32 ? 0.f : std::abs(expected[j]) / 256);
            require(std::abs(read((m == &a ? 0 : n) + j) - expected[j]) < bound, "mixed trellis projection");
          }
        }
        for (uint32_t j = 0; j < tail; ++j) require(read(2 * n + j) == bf16ToFloat(in[j]), "mixed float projection");
      }
    }
  }
}

// Reversed resident slots, a shared expert with different codes, an omitted
// middle row and two invalid entries after the last live route.
void routed(MetalBackend &backend, bool matrix) {
  constexpr uint32_t k = 128, n = 256, experts = 2, routes = 6, live = 4;
  const Matrix g(backend, TrellisT3p5, k, n, 128, experts, 1), u(backend, TrellisT4, k, n, 128, experts, 2),
      d(backend, TrellisT5, n, k, 256, experts, 3), sg(backend, TrellisT6, k, n, 64, 1, 4),
      su(backend, TrellisT3, k, n, 64, 1, 5), sd(backend, TrellisT6, n, k, 128, 1, 6);
  const std::vector<uint32_t> grouped{4, 0, 1, 5, UINT32_MAX, UINT32_MAX}, routeRows{1, 2, 0, 0, 0, 3},
      selected{1, 2, 0, 2, 0, 2}, slots{1, 0};
  const std::vector<float> factors{0.5f, 1.25f, 1.5f, 0.75f, 1.75f, 0.625f};
  std::vector<uint16_t> x(3 * k);
  for (uint32_t i = 0; i < x.size(); ++i) x[i] = floatToBf16((int(i * 37 % 113) - 56) / 32.f);
  const auto order = upload(backend, grouped), indices = upload(backend, routeRows), ids = upload(backend, selected),
             map = upload(backend, slots), scales = upload(backend, factors);
  const auto mid = sharedBuffer(backend, routes * n * 2), out = sharedBuffer(backend, routes * k * 2);
  std::memset(mid.contents(), 0xda, mid.sizeBytes());
  std::memset(out.contents(), 0xda, out.sizeBytes());
  const auto pair = [](const Matrix &a, const Matrix &b) {
    return TrellisMoeProjection{a.code, a.rotation, b.code, b.rotation};
  };
  CommandGraph graph;
  const auto inputRows = upload(backend, x);
  const auto chunks = std::make_shared<const std::vector<MetalBuffer>>(
      std::vector<MetalBuffer>{g.tiles, g.bits, g.rows, u.tiles, u.bits, u.rows, d.tiles, d.bits, d.rows});
  if (matrix) {
    // In grouped order the two routed experts take one row each, then
    // the shared expert takes two. Leave the other route ids poisoned.
    const auto tiles = upload<MoeTileDescriptor>(backend, {{0, 1, 0}, {1, 1, 1}, {2, 2, 2}});
    const auto rotated = sharedBuffer(backend, (routes + 15) * n * 2);
    const auto pass = [&](const Matrix &a, const Matrix &shared, uint32_t index) {
      const TrellisMoeStagedParams p{{a.k, a.n, experts, 2, routes, pair(a, shared), experts, experts}, index};
      graph.add("moe_trellis_rotate_bf16",
                {index == 2 ? mid : inputRows, order, indices, ids, map, shared.bits, rotated}, p,
                {a.k / std::min(a.rotation, shared.rotation), routes, 1}, {128, 1, 1});
      graph.addresses(chunks);
      graph.add("moe_trellis_matrix",
                {rotated, tiles, map, scales, shared.tiles, shared.bits, shared.rows, index == 2 ? out : mid},
                p, {a.n / 128, 3, 1}, {256, 1, 1});
      graph.addresses(chunks);
      ops::specializeTrellis(graph, a.code, shared.code, true, false);
    };
    pass(g, sg, 0);
    pass(u, su, 1);
    pass(d, sd, 2);
  } else {
    graph.add("moe_trellis_gate_up",
              {inputRows, order, indices, ids, map, scales, sg.tiles, sg.bits, sg.rows, su.tiles, su.bits, su.rows, mid},
              TrellisMoeGateUpParams{{k, n, experts, 2, routes, pair(g, sg), experts, experts}, pair(u, su)},
              {n / 128, routes, 1}, {128, 1, 1});
    graph.addresses(chunks);
    graph.add("moe_trellis_down",
              {mid, order, indices, ids, map, scales, sd.tiles, sd.bits, sd.rows, out},
              TrellisMoeParams{n, k, experts, 2, routes, pair(d, sd), experts, experts},
              {k / 128, routes, 1}, {128, 1, 1});
    graph.addresses(chunks);
  }
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *hidden = static_cast<const uint16_t *>(mid.contents());
  const auto *output = static_cast<const uint16_t *>(out.contents());
  for (uint32_t i = 0; i < live; ++i) {
    const uint32_t e = selected[grouped[i]];
    const bool shared = e == experts;
    const uint32_t slot = shared ? 0 : slots[e];
    const auto factor = [&](uint32_t p) { return shared ? 1.f : factors[experts * p + e]; };
    const auto *input = &x[grouped[i] / 2 * k];
    const auto gate = project(shared ? sg : g, input, matrix, slot);
    const auto up = project(shared ? su : u, input, matrix, slot);
    const auto down = project(shared ? sd : d, &hidden[i * n], matrix, slot);
    const auto round = [](float value) { return bf16ToFloat(floatToBf16(value)); };
    for (uint32_t j = 0; j < n; ++j) {
      const float a = round(gate[j] * factor(0)), b = round(up[j] * factor(1));
      const float expected = a / (1 + std::exp(-a)) * b;
      require(std::abs(bf16ToFloat(hidden[i * n + j]) - expected) < 2e-5f + 0.01f * std::abs(expected),
              "trellis gate/up route mismatch");
    }
    for (uint32_t j = 0; j < k; ++j) {
      const float expected = down[j] * factor(2);
      require(std::abs(bf16ToFloat(output[i * k + j]) - expected) < 2e-5f + 0.005f * std::abs(expected),
              "trellis down route mismatch");
    }
  }
  for (uint32_t i = live * n; i < routes * n; ++i) require(hidden[i] == 0xdada, "unused gate/up row written");
  for (uint32_t i = live * k; i < routes * k; ++i) require(output[i] == 0xdada, "unused down row written");
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: trellis <splash.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      for (const Vector &v : kTiles) {
        for (uint32_t rows : {1u, 2u, 3u, 4u, 7u}) dense<6144>(backend, v, rows);
        for (uint32_t rows : {8u, 9u, 15u, 16u}) dense<2048>(backend, v, rows);
        dense<128, 32, 32>(backend, v, 8);
        dense<128, 64, 64>(backend, v, 8);
        dense<128, 96, 32>(backend, v, 8);
        dense<128, 96, 32>(backend, v, 9);
        for (uint32_t rows : {17u, 31u, 32u, 33u}) dense<256>(backend, v, rows);
        dense<128, 96, 32>(backend, v, 17);
        dense<256>(backend, v, 257);
        dense<256, 96, 32>(backend, v, 257);
      }
      // Nine steps per lane leave a tail after the T3 correction loop's unroll.
      dense<128, 288, 32>(backend, kTiles[2], 17);
      dense<256, 288, 32>(backend, kTiles[2], 257);
      // The last prefill tile crosses the 16-row register boundary.
      for (uint32_t tail : {15u, 16u, 17u}) dense<256>(backend, kTiles[6], 256 + tail);
      dense<128, 2048, 2048>(backend, kTiles[6], 2);
      dense<128, 4096, 2048>(backend, kTiles[6], 3);
      dense<128, 4096, 4096>(backend, kTiles[6], 2);
      for (uint32_t rows : {24u, 25u, 49u, 64u, 65u, 127u, 128u, 129u}) dense<128>(backend, kTiles[6], rows);
      dense<128, 2048, 2048>(backend, kTiles[6], 17);
      dense<128, 2048, 2048>(backend, kTiles[6], 129);
      mixed(backend, false);
      mixed(backend, true);
      routed(backend, false);
      if (ops::KernelCalibration::of(backend.capabilities()).projection.matrixSplits) routed(backend, true);
      std::cout << "trellis: seven codes, dense epilogues and routed projections PASS\n";
    } catch (const std::exception &e) {
      std::cerr << "trellis: FAIL: " << e.what() << '\n';
      return 1;
    }
  }
  return 0;
}
