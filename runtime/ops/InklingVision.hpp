#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Vision.hpp"

#include <cstdint>

namespace splash::ops {

// Inkling 2's vision tower (kInklingVisionLayout), from an image's pixels
// padded right and bottom to whole 40-pixel merge units (the frontend's
// preparation, server/images.py) to bf16 language embeddings:
//  - patchify: 20-pixel RGB patches normalized x / 127.5 - 1, one row each;
//  - their embedding (no bias) plus the learned 32x32 position table
//    resampled to the grid (bilinear, half-pixel), and a class token, its
//    embedding plus its position, after them;
//  - a LayerNorm (epsilon 1e-5) that starts the fp32 residual stream;
//  - 23 pre-norm blocks: attention of 16 heads of 64 with an axial 2D RoPE
//    (interleaved pairs, columns then rows, theta 10000) and an exact-GELU
//    MLP of 4096, each output scaled per channel (LayerScale) before its
//    residual add;
//  - the patch rows without the class token's, four neighbours (2x2) to a
//    row of 4096, into the projector: 4096 -> GELU -> the text width.
// Every matrix is bf16, or Q8_0 as its mmproj gives it (DenseWeights::
// quantized), activations bf16 between fp32 epilogues, the residual fp32. Its
// own kernels are shared/inkling_vision.metal's; its projections, LayerNorms
// and attention are the shared dense operators, as Qwen's tower's.
class InklingVision final : public ImageEncoder {
public:
  [[nodiscard]] static ScratchSizes scratchSizes(const VisionLayout &layout, uint32_t maximumPatches);

  // Throws unless `model` holds every weight of the tower its layout names.
  InklingVision(metal::MetalBackend &backend, const VisionWeights &model, uint32_t maximumPatches);

  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const override;

private:
  const VisionWeights &model_;
  DenseLinear dense_;
};

} // namespace splash::ops
