// oQh (FITQ trellis) projections through ops::Linear on the GGUF matrix tile: the input rotation
// (gguf_rotate_bits_b*), the trellis decode of each 64-input unit in the tile's registers, or in threadgroup memory
// where its strips stage their weights (Apple9), the K partitions and row groups of the GGUF plans, and the output
// transform of each 128-column block in the last arrival, against a double CPU reference of FITQ 1.0 sections 6 and 7
// with the rotated input rounded once to bf16. The reference decodes with OqhFixture.hpp's, apart from the kernels'
// trellis_bytes.
#include "LinearNumerics.hpp"
#include "OqhFixture.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/trellis.h"
#include "ops/KernelSelection.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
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

// A tensor in FITQ order for the reference, interleaved for the GPU as the image stores it (trellis_tile_stride),
// and its weights by the reference's decode (test::fitqWeights).
// Signs: k input bits, then n output bits; `inputSigns` replaces the input bits (segments of one projection).
struct Matrix {
  uint32_t code, k, n, rotation;
  std::vector<uint32_t> words, signs;
  std::vector<float> scales, values;
  MetalBuffer tiles, bits, rows;

  Matrix(MetalBackend &backend, uint32_t code, uint32_t k, uint32_t n, uint32_t seed,
         const std::vector<uint32_t> *inputSigns = nullptr)
      : code(code), k(k), n(n), rotation(std::min(TRELLIS_ROTATION_MAX, k & -k)), words(n * k / 256 * code),
        signs((n + k) / 32), scales(n) {
    for (auto &word : words) word = next(seed);
    for (auto &word : signs) word = next(seed);
    if (inputSigns) std::copy(inputSigns->begin(), inputSigns->begin() + k / 32, signs.begin());
    for (auto &scale : scales) scale = (8 + next(seed) % 32) / 16384.f;
    values = test::fitqWeights(words, code, n, k);
    if (k % 64 == 0) {
      tiles = sharedBuffer(backend, words.size() * sizeof(uint32_t));
      auto *dst = static_cast<uint32_t *>(tiles.contents());
      for (size_t base = 0; base < words.size(); base += 4 * code)
        for (uint32_t word = 0; word < code; ++word)
          for (uint32_t tile = 0; tile < 4; ++tile) *dst++ = words[base + tile * code + word];
    } else {
      tiles = upload(backend, words);
    }
    bits = upload(backend, signs);
    rows = upload(backend, scales);
  }
  float sign(uint32_t i) const { return (signs[i / 32] >> (i % 32)) & 1u ? -1.f : 1.f; }
  ops::QuantizedSegment segment(uint32_t offset) const {
    auto s = ops::QuantizedSegment::trellis(code, rotation, TRELLIS_OUTPUT_BLOCK, n, k, tiles, bits, rows);
    s.columnOffset = offset;
    return s;
  }
};

double h(uint32_t i, uint32_t j, uint32_t width) { return (std::popcount(i & j) % 2 ? -1.0 : 1.0) / std::sqrt(width); }

// y = S_out H128 diag(scale) W~ round_bf16(H (D x)) per FITQ, in double; also the sum of |terms| of each output,
// which bounds the fp32 accumulation error.
// The rotated rows rounded to bf16 (`rounded`) as a bf16 destination's plans store them; an fp32 destination's plans
// keep a bf16 low part beside them, some 16 bits of mantissa, which the reference takes as unrounded.
std::vector<double> reference(const Matrix &w, const uint16_t *input, std::vector<double> *magnitude, bool rounded) {
  std::vector<double> x(w.k), y(w.n), m(w.n);
  for (uint32_t i = 0; i < w.k; ++i) {
    const uint32_t base = i - i % w.rotation;
    double v = 0;
    for (uint32_t j = 0; j < w.rotation; ++j) v += h(i % w.rotation, j, w.rotation) * w.sign(base + j) * bf16ToFloat(input[base + j]);
    x[i] = rounded ? bf16ToFloat(floatToBf16(float(v))) : v;
  }
  for (uint32_t i = 0; i < w.n; ++i) {
    const float *row = w.values.data() + size_t{i} * w.k;
    for (uint32_t j = 0; j < w.k; ++j) {
      y[i] += x[j] * row[j];
      m[i] += std::abs(x[j] * row[j]);
    }
    y[i] *= w.scales[i];
    m[i] *= w.scales[i];
  }
  std::vector<double> out(w.n);
  for (uint32_t i = 0; i < w.n; ++i) {
    double total = 0, bound = 0;
    for (uint32_t j = 0; j < 128; ++j) {
      total += h(i % 128, j, 128) * y[i / 128 * 128 + j];
      bound += m[i / 128 * 128 + j] / std::sqrt(128.0);
    }
    out[i] = total * w.sign(w.k + i);
    if (magnitude) (*magnitude)[i] = bound;
  }
  return out;
}

struct Buffers {
  MetalBuffer input, output, residual, partials, counters, rotated;
};

// One projection of `parts`'s segments at `rows` rows on `config`, checked against the reference: fp32 outputs
// within the fp32 accumulation bound, bf16 outputs (and the residual epilogue) within a bf16 step of it.
void check(MetalBackend &backend, const ops::Linear &linear, const std::vector<const Matrix *> &parts, uint32_t rows,
           const ops::LinearConfig *forced, ops::FloatOutput destination, bool residual, Buffers &b,
           const std::string &label) {
  const uint32_t k = parts.front()->k;
  uint32_t n = 0;
  ops::BlockWeights weights;
  for (const Matrix *m : parts) {
    weights.segments.push_back(m->segment(n));
    n += m->n;
  }
  ops::Projection p(n, k, std::move(weights));
  p.destination = destination;
  require(p.rotation && p.rotation.bits && p.rotation.block == parts.front()->rotation, "trellis rotation of " + label);
  const ops::LinearEpilogue epilogue = residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None;
  const ops::LinearPlan plan = forced ? ops::Linear::plan({{n, k}, rows, epilogue}, *forced, p)
                                      : linear.plan(p, rows, epilogue);
  if (!forced)
    require(plan.configuration().tile ==
                (rows > ops::kMaximumDecodeTileRows ? ops::LinearTile::GgufPrefill : ops::LinearTile::GgufMatrix),
            "the matrix tile up to a decode tile's rows, the prefill tile past them, for " + label);
  uint32_t seed = 0x9e3779b9u ^ rows ^ (n << 8);
  auto *x = static_cast<uint16_t *>(b.input.contents());
  for (uint32_t i = 0; i < rows * k; ++i) x[i] = floatToBf16(float(int32_t(next(seed) % 2001) - 1000) / 250.f);
  auto *r = static_cast<uint16_t *>(b.residual.contents());
  for (uint32_t i = 0; i < rows * n; ++i) r[i] = floatToBf16(float(int32_t(next(seed) % 201) - 100) / 64.f);
  std::memset(b.output.contents(), 0xda, b.output.sizeBytes());
  CommandGraph graph;
  ops::LinearScratch scratch;
  scratch.partials = b.partials;
  scratch.counters = b.counters;
  scratch.rotated = b.rotated;
  static_cast<void>(linear.add(graph, {.input = b.input, .output = b.output, .residual = b.residual, .scratch = scratch},
                               p, plan));
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *counters = static_cast<const uint32_t *>(b.counters.contents());
  require(std::all_of(counters, counters + b.counters.sizeBytes() / 4, [](uint32_t c) { return c == 0; }),
          "trellis counters returned to zero after " + label);
  uint32_t offset = 0;
  for (const Matrix *m : parts) {
    for (uint32_t row = 0; row < rows; ++row) {
      std::vector<double> bound(m->n);
      const std::vector<double> expected =
          reference(*m, x + row * k, &bound, destination == ops::FloatOutput::BFloat16);
      for (uint32_t i = 0; i < m->n; ++i) {
        const uint64_t at = uint64_t{row} * n + offset + i;
        // fp32 sums of bf16 x half products: each partial sum rounds, about K / 2^24 of the magnitude.
        const double tolerance = 4e-6 * bound[i] * std::sqrt(double(k)) + 1e-30;
        if (destination == ops::FloatOutput::Float32) {
          const double got = static_cast<const float *>(b.output.contents())[at];
          require(std::abs(got - expected[i]) <= tolerance, label + " fp32 output differs from the reference");
        } else {
          const double want = expected[i] + (residual ? bf16ToFloat(r[at]) : 0.0);
          const double got = bf16ToFloat(static_cast<const uint16_t *>(b.output.contents())[at]);
          const double step = std::abs(want) / 128.0 + 1e-30;
          require(std::abs(got - want) <= tolerance + step, label + " bf16 output differs from the reference");
        }
      }
    }
    offset += m->n;
  }
  // Nothing past the rows' outputs.
  const uint64_t written = uint64_t{rows} * n * (destination == ops::FloatOutput::Float32 ? 4 : 2);
  const auto *bytes = static_cast<const uint8_t *>(b.output.contents());
  require(std::all_of(bytes + written, bytes + std::min<uint64_t>(written + 256, b.output.sizeBytes()),
                      [](uint8_t v) { return v == 0xda; }),
          label + " wrote past its rows");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: trellis-linear <metallib>\n";
      return 2;
    }
    MetalBackend backend(argv[1]);
    const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Decode);
    constexpr uint32_t kMostRows = 320, kMostN = 1024, kMostK = 4096, kMostSplits = 8;
    Buffers b{sharedBuffer(backend, kMostRows * kMostK * 2), sharedBuffer(backend, kMostRows * kMostN * 4 + 256),
              sharedBuffer(backend, kMostRows * kMostN * 2),
              sharedBuffer(backend, uint64_t{kMostSplits} * kMostRows * kMostN * 4),
              sharedBuffer(backend, 4 * (kMostN / TRELLIS_OUTPUT_BLOCK) * 4),
              sharedBuffer(backend, ops::trellisRotatedBytes(ops::trellisStorageRows(kMostRows, true), kMostK, 512, 4))};
    std::memset(b.counters.contents(), 0, b.counters.sizeBytes());
    uint32_t cases = 0;
    const uint32_t codes[] = {TrellisT2, TrellisT2p5, TrellisT3, TrellisT3p5, TrellisT4, TrellisT5, TrellisT6};
    const struct { uint32_t k, n; } shapes[] = {{512, 256}, {2048, 384}, {4096, 256}};
    for (const uint32_t code : codes)
      for (const auto shape : shapes) {
        const Matrix m(backend, code, shape.k, shape.n, 0x1234567u + code * 31 + shape.k);
        const std::string name = "T" + std::to_string(code) + " " + std::to_string(shape.n) + "x" + std::to_string(shape.k);
        for (const uint32_t rows : {1u, 2u, 3u, 16u, 17u, 33u, 64u}) {
          check(backend, linear, {&m}, rows, nullptr, ops::FloatOutput::Float32, false, b, name + " R" + std::to_string(rows));
          check(backend, linear, {&m}, rows, nullptr, ops::FloatOutput::BFloat16, rows % 2 == 1, b,
                name + " bf16 R" + std::to_string(rows));
          cases += 2;
        }
        // Prompt chunks on the prefill tile (gguf_prefill_trellis_*), 64 rows in two 32-row fragments: a second tile
        // of one row (65) or of 36, four in its second fragment (100), a third tile of one row (129), five tiles, the
        // last of 44 rows (300); fp32 rows add their low parts.
        for (const uint32_t rows : {65u, 100u, 129u, 300u}) {
          check(backend, linear, {&m}, rows, nullptr, ops::FloatOutput::BFloat16, rows % 2 == 1, b,
                name + " prefill R" + std::to_string(rows));
          ++cases;
        }
        for (const uint32_t rows : {65u, 300u}) {
          check(backend, linear, {&m}, rows, nullptr, ops::FloatOutput::Float32, false, b,
                name + " prefill fp32 R" + std::to_string(rows));
          ++cases;
        }
        // The K partition counts that leave each partition GGUF_COLUMN_SPLITS 32-input groups or more, the GGUF
        // matrix plan's rule: the law may pick any of them.
        for (uint32_t splits = 1; splits <= kMostSplits; splits *= 2) {
          if (shape.k / 32 < splits * GGUF_COLUMN_SPLITS) continue;
          const ops::LinearConfig config{.tile = ops::LinearTile::GgufMatrix, .splits = splits};
          for (const uint32_t rows : {5u, 48u}) {
            check(backend, linear, {&m}, rows, &config, ops::FloatOutput::Float32, false, b,
                  name + " S" + std::to_string(splits) + " R" + std::to_string(rows));
            ++cases;
          }
        }
      }
    // Segments of one input share its signs: q | k | v as the target fuses them.
    {
      const Matrix q(backend, TrellisT6, 2048, 512, 11);
      const Matrix key(backend, TrellisT4, 2048, 128, 12, &q.signs), value(backend, TrellisT3, 2048, 128, 13, &q.signs);
      for (const uint32_t rows : {1u, 8u, 40u, 65u, 200u}) {
        check(backend, linear, {&q, &key, &value}, rows, nullptr, ops::FloatOutput::BFloat16, true, b,
              "fused q|k|v R" + std::to_string(rows));
        ++cases;
      }
      for (uint32_t splits = 2; splits <= kMostSplits; splits *= 2) {
        const ops::LinearConfig config{.tile = ops::LinearTile::GgufMatrix, .splits = splits};
        check(backend, linear, {&q, &key, &value}, 5, &config, ops::FloatOutput::Float32, false, b,
              "fused q|k|v S" + std::to_string(splits) + " R5");
        ++cases;
      }
      bool refused = false;
      try {
        const Matrix other(backend, TrellisT6, 2048, 128, 14);
        ops::BlockWeights weights{{q.segment(0), other.segment(512)}};
        ops::Projection p(640, 2048, std::move(weights));
      } catch (const std::invalid_argument &) {
        refused = true;
      }
      require(refused, "segments of other input signs make no projection");
    }
    // The matrix tile takes a decode tile's rows, the prefill tile no K partitions.
    for (const auto &[rows, config] :
         {std::pair{65u, ops::LinearConfig{.tile = ops::LinearTile::GgufMatrix, .splits = 1}},
          std::pair{200u, ops::LinearConfig{.tile = ops::LinearTile::GgufPrefill, .splits = 2}}}) {
      const Matrix m(backend, TrellisT3, 2048, 256, 21);
      ops::Projection p(256, 2048, ops::BlockWeights{{m.segment(0)}});
      bool refused = false;
      try {
        static_cast<void>(ops::Linear::plan({{256, 2048}, rows, ops::LinearEpilogue::None}, config, p));
      } catch (const std::invalid_argument &) {
        refused = true;
      }
      require(refused, "an oQh plan of the matrix tile past a decode tile's rows, or of a split prefill tile");
    }
    std::cout << "trellis-linear: " << cases << " projections on the matrix and prefill tiles PASS\n";
  }
  return 0;
}
