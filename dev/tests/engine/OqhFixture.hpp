#pragma once

#include "GgufFixtures.hpp"
#include "TestCheckpoint.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <tuple>
#include <utility>

namespace splash::test {

// An ordinary MLX expert block followed by a trellis block. Ordinal
// words distinguish stripes, experts and slices of the fused projections.
inline auto oqhTarget(const std::filesystem::path &directory, uint32_t experts = 4, uint32_t variant = 0) {
  auto g = gguf_fixtures::smallTarget(true).geometry;
  g.layers = 2;
  g.experts = experts;
  g.packedGdnWidth = g.convolutionDimension + g.attentionWidth + 2 * g.gdnValueHeads;
  g.attentionNormMean = 1.5F;
  g.packedFullWidth = 2 * g.attentionWidth + 2 * g.attentionKvHeads * g.attentionHeadDimension;
  g.indexerHeads = 4;
  g.indexerHeadDimension = 128;
  auto shard = splash::test::mlxTargetTensors(g, [](const auto &) { return std::pair{4, 64}; });
  const std::string gdn = "language_model.model.layers.0.linear_attn.";
  const std::string layer = "language_model.model.layers.1.";
  const std::string mlp = layer + "mlp.", index = layer + "self_attn.indexer.";
  std::erase_if(shard, [&](const auto &t) {
    return t.name.starts_with(mlp + "switch_mlp.") || t.name.starts_with(mlp + "shared_expert.") ||
           t.name.starts_with(gdn + "in_proj_qkv.") || t.name.starts_with(gdn + "in_proj_z.");
  });
  model::OqhManifest manifest;
  const auto matrix = [&](const std::string &name, uint64_t count, uint64_t n, uint64_t k, TrellisCode code) {
    manifest.emplace(name, code);
    const auto part = [&](const std::string &suffix, std::vector<uint64_t> shape, bool shared = false) {
      if (count > 1 && !shared) shape.insert(shape.begin(), count);
      const uint64_t words = std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>{});
      const bool scales = suffix == "rscale";
      std::vector<uint8_t> data(words * 4);
      for (uint32_t word = 0; word < words; ++word) {
        const uint32_t value = scales ? std::bit_cast<uint32_t>(float(word + 1 + variant)) : word ^ variant;
        std::memcpy(data.data() + word * 4, &value, 4);
      }
      shard.push_back({name + ".tq_" + suffix, scales ? "F32" : "U32", std::move(shape), std::move(data)});
    };
    part("words", {n, k * code / 256});
    part("isign", {1, k / 32}, name.ends_with("gate_up_proj"));
    part("osign", {n / 128, 4});
    part("rscale", {n});
  };
  matrix(gdn + "in_proj_qkv", 1, 1024, 512, TrellisT6);
  matrix(gdn + "in_proj_z", 1, 512, 512, TrellisT6);
  matrix(mlp + "switch_mlp.gate_up_proj", experts, 512, 512, TrellisT3);
  matrix(mlp + "switch_mlp.down_proj", experts, 512, 256, TrellisT4);
  matrix(mlp + "shared_expert.gate_up_proj", 1, 512, 512, TrellisT6);
  matrix(mlp + "shared_expert.down_proj", 1, 512, 256, TrellisT6);
  matrix(index + "index_qk_proj", 1, 640, 512, TrellisT6);
  for (const char *norm : {"q_layernorm", "k_layernorm"})
    shard.push_back({index + norm + ".weight", "BF16", {128}});
  const auto root = directory / "oqh";
  splash::test::writeSyntheticShard(root / "model.safetensors", shard);
  return std::tuple{g, root, std::move(manifest)};
}

} // namespace splash::test
