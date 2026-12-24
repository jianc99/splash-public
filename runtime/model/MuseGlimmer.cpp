#include "model/MuseGlimmer.hpp"

#include "model/QwenTargetLoader.hpp"
#include "model/SparseRowStore.hpp"

#include <algorithm>

namespace splash::model {

// Reads each layer image in the order its GGUF plan lays it out (MuseGlimmerGguf.cpp).
MuseGlimmerWeights loadMuseGlimmerWeights(metal::MetalBackend &backend, MuseGlimmerLayout layout,
                                          const QwenTargetFiles &files) {
  return loadQwenTarget<MuseGlimmerWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        const uint32_t hidden = layout.hiddenSize;
        MuseGlimmerWeights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          MuseGlimmerLayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, hidden, "input-norm");
          layer.mixer = readQwenAttention(file, format, layout);
          // In bf16 the matrix and prefill tiles reduce K in different orders, which INT8 KV magnifies when a lane
          // joins a wider decode. The int8 tiles, whose products are exact, differ in fewer values and follow the rows.
          auto &qkv = layer.mixer.inputProjection;
          qkv.keepDecodeMatrix = std::ranges::any_of(qkv.blocks().segments, [](const auto &segment) {
            return segment.formatId == GGUF_FMT_Q4K;
          });
          layer.attentionPostNorm = format.norm(file, hidden, "attention-post-norm", layout.postNormEpsilon);
          layer.ffnNorm = format.norm(file, hidden, "ffn-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, hidden, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, hidden, "mlp-up");
          layer.downProjection = format.projection(file, hidden, layout.intermediateSize, "mlp-down");
          layer.ffnPostNorm = format.norm(file, hidden, "ffn-post-norm", layout.postNormEpsilon);
          file.finish();
          result.files.push_back(file.record());
        }
        readQwenTargetHead(result, layout, loader, format, [&](WeightFile &file) {
          result.tokenNorm = format.norm(file, hidden, "token-norm");
        });
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const MuseGlimmerLayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const MuseGlimmerLayerWeights &layer) noexcept { return layer.ffn(); }

SparseRowStoreOptions streamedTableRows(const MuseGlimmerLayout &) { return {}; }

} // namespace splash::model
