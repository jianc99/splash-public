#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/ModelDescriptor.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace splash::engine {

class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The serve-native command line; server/server.py `_native_command` writes it.
struct NativeArguments final {
  std::filesystem::path modelRoot;
  // As served for maxContext (model::servedFor), with YaRN past its native
  // window.
  model::ModelDescriptor model;
  // Zero for auto.
  uint32_t maxContext = 0;
  // The context the server's first engine served; zero for none.
  uint32_t relaunchContext = 0;
  uint64_t maxMemoryBytes = 0;
  CacheDiskQuota maxCacheDisk{.automatic = true};
  // The most the SSD cache writes a day on average; zero for none.
  uint64_t maxCacheDiskWritesBytes = 0;
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  bool persistentCache = false;
  // Empty for ~/Library/Caches/Splash/prefix-cache.
  std::filesystem::path cacheRoot;
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  bool exactCachedStates = false;
  double decodeShare = SchedulerConfig{}.decodeShare;
  // Whole, up to the loop-stall budget (supervision::kLoopStall).
  double decodeGapMilliseconds = kDefaultDecodeGapMilliseconds;
  uint32_t gpuSharePercent = 100;
  uint32_t maxImagePatches = ops::kMaximumImagePatches;
  // RGB bytes of the largest video of a request; 0 without a video tower.
  uint64_t maxVideoBytes = 0;
  // Infinite for off.
  double idleReleaseSeconds = RuntimeResourcesConfig{}.idleReleaseSeconds;
  bool preventIdleSleep = true;
  bool neuralEngine = true;
  bool recalibrateAne = false;
  StreamedSetting pleMemory, expertMemory;
  bool expertFileCache = false;
  model::TableFileCache pleFileCache = model::TableFileCache::Auto;
  // Nullopt for auto.
  std::optional<uint64_t> sparseKvMemory;
  bool kvSpillAlways = false;
  model::VerifyRows verifyRows = model::VerifyRows::Auto;
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  std::optional<ops::Int8Activations> int8Activations;
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
};

// Also inspects the model root. Throws UsageError or ModelRootError.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
