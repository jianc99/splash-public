#pragma once

#include "ops/Vision.hpp"
#include "DFlashDraft.hpp"
#include "ExpertChunkLayout.hpp"
#include "GgufImage.hpp"
#include "ModelDescriptor.hpp"
#include "Qwen3_6Moe.hpp"
#include "Qwen3_8.hpp"
#include "VisionLoader.hpp"
#include "ops/PageStorage.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace splash::ops {
class AneFfn;
} // namespace splash::ops

namespace splash::model {

class KvBlockCache;
class KvHistoryStream;
class QwenStateStorage;
class SsdReaders;
class VisionLoader;

using TargetWeights = std::variant<Qwen3_8Weights, Qwen3_6MoeWeights, Qwen4ExpWeights, FlintWeights,
                                   Inkling2LoopWeights, MuseGlimmerWeights>;

// How a decode cycle chooses its rows (--verify-rows), within each lane's retention limit.
enum class VerifyRows : uint8_t {
  // By the step costs the start measures (StepCosts::choose).
  Auto,
  // Eight rows a lane, so that a greedy or seeded request repeats its output.
  All,
};

// How a model loads: a zero streamedTableBytes or expertMemoryBytes loads that part into memory; the expert store gives
// memory back down to expertFloorBytes, or where that is zero to kExpertFloorShare of its slots.
struct ModelLoadOptions final {
  uint64_t streamedTableBytes = 0;
  TableFileCache tableFileCache = TableFileCache::Auto;
  uint64_t expertMemoryBytes = 0;
  bool expertFileCache = false;
  uint64_t expertFloorBytes = 0;
  std::shared_ptr<SsdReaders> readers;
  gguf::Float16Weights weights = gguf::Float16Weights::Published;
  VerifyRows verifyRows = VerifyRows::Auto;
  uint32_t lanes = ExecutionLimits::defaultLanes;
};

struct LoadedModel final {
  ModelDescriptor descriptor;
  // The memory of every image the weights below are views of.
  std::shared_ptr<WeightImages> images;
  TargetWeights target;
  DFlashDraftWeights draft;
  VisionTowerWeights vision;
  std::string manifestFingerprintSha256;

  [[nodiscard]] const std::string &name() const noexcept {
    return descriptor.name;
  }
  [[nodiscard]] kv::Layout targetKvLayout(kv::Format format) const noexcept {
    auto layout = descriptor.targetKvLayout;
    layout.format = format;
    return layout;
  }
  [[nodiscard]] CompositeStateLayout stateLayout(ops::GdnStateFormat format, bool cachedCodes = true) const noexcept {
    auto layout = descriptor.stateLayout;
    layout.target.format = format;
    layout.target.cachedCodes = cachedCodes;
    return layout;
  }
  [[nodiscard]] uint32_t maximumContextTokens() const noexcept {
    return descriptor.capabilities.maximumContextTokens;
  }
  [[nodiscard]] uint64_t targetActualAllocatedBytes() const noexcept {
    return std::visit([](const auto &weights) {
      return weights.actualAllocatedBytes;
    }, target);
  }
  [[nodiscard]] const std::string &targetManifestFingerprint() const noexcept {
    return std::visit([](const auto &weights) -> const std::string & {
      return weights.manifestFingerprintSha256;
    }, target);
  }
  // Null unless the routed experts stream.
  [[nodiscard]] ExpertStore *expertStore() const noexcept {
    return std::visit([](const auto &weights) -> ExpertStore * { return weights.experts.get(); }, target);
  }
  [[nodiscard]] uint64_t unheldVisionBytes() const {
    if (!images || !images->deferredBytes()) return 0;
    return images->deferredBytes() - expertStore()->stats().loanBytes;
  }
  // Null unless a table streams.
  [[nodiscard]] SparseRowStore *streamedTable() const noexcept {
    return std::visit([](const auto &weights) -> SparseRowStore * { return weights.streamedTable.get(); }, target);
  }
  [[nodiscard]] std::span<const WeightFileRecord> targetFiles() const noexcept {
    return std::visit([](const auto &weights) ->
                          std::span<const WeightFileRecord> {
      return weights.files;
    }, target);
  }
};

struct RuntimeContext final {
  metal::MetalBackend &backend;
  const LoadedModel &model;
  kv::PageStorage &kvPages;
  QwenStateStorage &stateStorage;
  const ops::ExecutionPlans &operators;
  // The prefill FFN's Neural Engine split, if any.
  ops::AneFfn *aneFfn = nullptr;
  // Both or neither: what a spill-capable target's spilled K/V is read through.
  KvBlockCache *blockCache = nullptr;
  KvHistoryStream *historyStream = nullptr;
  VerifyRows verifyRows = VerifyRows::Auto;
  // The step costs remembered on this Mac by lane count (StepCosts::text); empty where every start measures them.
  std::function<std::optional<std::string>(uint32_t lanes)> recallStepCosts{};
  std::function<void(uint32_t lanes, std::string_view line)> rememberStepCosts{};
  std::function<void(uint32_t lanes)> forgetStepCosts{};
  uint32_t lanes = ExecutionLimits::defaultLanes;
  // Whether the context may reach sharded selection.
  bool shardedSelection = true;
  uint32_t loneRows = ExecutionLimits::prefillTokenBudget;
  // For the deferred weights, which the memory budget counts from the start; empty takes the state storage's.
  metal::AllocationAdmission admitDeferred{};
};

// The key measured step costs are kept under: all they depend on but the lane count.
[[nodiscard]] std::string stepCostsKey(const LoadedModel &model, const kv::PageStorage &kvPages,
                                       const QwenStateStorage &stateStorage, const ops::ExecutionPlans &operators,
                                       const metal::MetalBackend &backend, std::string_view buildId);

// Validates only the interface between target and draft; each architecture validates its own layout.
void requireCompatibleModel(const LoadedModel &model);

// These families have no table to stream; Qwen4Exp.hpp declares the others.
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Qwen3_8Layout &layout);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Qwen3_6MoeLayout &layout);
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const FlintLayout &layout);

// Null for a model without vision.
[[nodiscard]] std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root,
                                                             const ModelDescriptor &descriptor);
// Empty weights without a loader.
[[nodiscard]] VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                                   const VisionLoader *loader, bool deferred = false);

[[nodiscard]] LoadedModel
loadModel(metal::MetalBackend &backend,
                 const std::filesystem::path &root,
                 const ModelDescriptor &descriptor,
                 const ModelLoadOptions &options = {});
// The target's geometry as its files' headers give it, before any weight loads: its images are reserved, of no memory.
// A table past the largest buffer needs its row cache's streamedTableBytes.
[[nodiscard]] QwenTargetGeometry plannedTargetGeometry(metal::MetalBackend &backend,
                                                       const std::filesystem::path &root,
                                                       const ModelDescriptor &descriptor,
                                                       const ModelLoadOptions &options);

// The FFN layers of a target whose every layer's FFN is dense, else none.
[[nodiscard]] std::vector<ops::SwiGluProjections> aneFfnLayers(const LoadedModel &model);
// Runs `use` on a prefill arena allocated for the call: a full chunk's dense FFN buffers and the two hidden rows.
void withPrefillArena(
    metal::MetalBackend &backend, const LoadedModel &model, const ops::ExecutionPlans &operators, kv::Format format,
    const std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)> &use);
// What of a model streams from the SSD; tableRowBytes is zero where the table loads.
struct StreamedParts final {
  bool experts = false;
  uint64_t tableRowBytes = 0;
  bool kv = false;

  [[nodiscard]] static StreamedParts loaded(const LoadedModel &model, bool kv = false) noexcept;
};
// The lane state and arenas of `model` with `parts` streaming, whatever streams of it as it loaded.
[[nodiscard]] ModelMemoryPlan
plannedRuntimeMemory(const LoadedModel &model,
                     const ops::ExecutionPlans &operators,
                     kv::Format kvFormat, ops::GdnStateFormat stateFormat, StreamedParts parts,
                     uint32_t lanes = ExecutionLimits::defaultLanes, bool shardedSelection = true);
// The same before the model loads, from its plannedTargetGeometry.
[[nodiscard]] ModelMemoryPlan plannedRuntimeMemory(const ModelDescriptor &descriptor,
                                                   const QwenTargetGeometry &target,
                                                   const ops::ExecutionPlans &operators, kv::Format kvFormat,
                                                   ops::GdnStateFormat stateFormat, StreamedParts parts,
                                                   uint32_t lanes = ExecutionLimits::defaultLanes,
                                                   bool shardedSelection = true);
[[nodiscard]] std::unique_ptr<RuntimeModel>
createRuntime(RuntimeContext context);

} // namespace splash::model
