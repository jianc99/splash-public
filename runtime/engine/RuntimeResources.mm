#include "engine/RuntimeResources.hpp"
#include "engine/StreamedMemoryPlan.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "engine/DiskLabels.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "model/ExpertStore.hpp"
#include "model/ModelSizing.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfnMeasurement.hpp"
#include "ops/KvSlotFormat.hpp"

#import <Foundation/Foundation.h>

#include <array>
#include <chrono>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <utility>
#include <variant>

namespace splash::engine {
namespace {

uint8_t hexNibble(char value) {
  if (value >= '0' && value <= '9') {
    return static_cast<uint8_t>(value - '0');
  }
  if (value >= 'a' && value <= 'f') {
    return static_cast<uint8_t>(value - 'a' + 10);
  }
  if (value >= 'A' && value <= 'F') {
    return static_cast<uint8_t>(value - 'A' + 10);
  }
  throw std::invalid_argument("manifest SHA-256 is not hexadecimal");
}

uint64_t mebibytes(uint64_t bytes) noexcept { return bytes / kMiB; }

// Bump on a change to the files, their copies' layout or the block identities in the labels, or a fix to a kernel that
// wrote wrong values, so that no start takes back copies of the old format. Other rounding does not count.
constexpr uint32_t kPersistentCacheFormat = 3;
// Long enough for a process that is closing to finish its flush or be stopped.
constexpr std::chrono::seconds kCacheLockWait{20};
static_assert(kCacheLockWait > supervision::kStop);
// Every start removes the caches left unused for this long, even one that keeps no cache itself.
constexpr std::chrono::hours kStaleCache{24 * 14};
constexpr auto kProbation = supervision::kProbation;

// The cache changes with every write, so Time Machine would copy it again each time.
void excludeFromBackups(const std::filesystem::path &root) {
  NSURL *url = [NSURL fileURLWithPath:@(root.c_str()) isDirectory:YES];
  NSError *error = nil;
  if (![url setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:&error])
    logLine("Persistent cache root ", root.string(), " stays in Time Machine backups (",
            error.localizedDescription.UTF8String, ").");
}

struct KvFile final {
  uint64_t slotBytes = 0;
  model::SlotFile::Options options;
};

// Empty when another process holds the directory or it cannot be used: the tier then keeps temporary files.
PersistentCacheFiles openPersistentCache(const std::filesystem::path &root,
                                         const std::string &cacheNamespace,
                                         const std::vector<KvFile> &kvFiles, uint32_t kvLabelBytes,
                                         uint64_t stateSlotBytes, const model::SlotFile::Options &stateOptions,
                                         const std::shared_ptr<model::DiskBudget> &budget,
                                         const std::function<bool()> &cancelled) {
  try {
    if (root.empty())
      throw std::runtime_error("no home directory to keep it in");
    std::error_code ignored;
    const bool made = !std::filesystem::exists(root, ignored);
    PersistentCacheFiles files;
    files.directory = CacheDirectory::open(root, cacheNamespace, kCacheLockWait, cancelled);
    if (made && std::filesystem::exists(root, ignored))
      excludeFromBackups(root);
    if (!files.directory) {
      if (!cancelled || !cancelled())
        logLine("Persistent cache ", (root / cacheNamespace).string(),
                " is in use by another process; this one keeps a temporary cache.");
      return {};
    }
    const std::vector<std::byte> tag(reinterpret_cast<const std::byte *>(cacheNamespace.data()),
                                     reinterpret_cast<const std::byte *>(cacheNamespace.data()) +
                                         cacheNamespace.size());
    for (size_t part = 0; part < kvFiles.size(); ++part)
      files.kv.push_back(std::make_shared<model::SlotFile>(
          kvFiles[part].slotBytes, budget,
          model::SlotFile::Persistence{part ? files.directory->kvWindowSlots() : files.directory->kvSlots(),
                                       part ? files.directory->kvWindowRecords() : files.directory->kvRecords(),
                                       tag, kvLabelBytes},
          kvFiles[part].options));
    files.states = std::make_shared<model::SlotFile>(
        stateSlotBytes, budget,
        model::SlotFile::Persistence{files.directory->stateSlots(),
                                     files.directory->stateRecords(), tag, sizeof(StateLabel)},
        stateOptions);
    return files;
  } catch (const std::exception &error) {
    logLine("Persistent cache disabled (", error.what(), "); this process keeps a temporary cache.");
    return {};
  }
}

void reportDiskTier(const DiskSpace &space, const model::DiskBudget &budget, uint64_t writesPerDay,
                    std::string_view files, uint64_t kvSlotBytes, uint64_t stateBytes) {
  std::ostringstream line;
  line << "SSD cache: up to " << gibibytes(budget.limitBytes()) << " of " << files;
  if (space.othersBytes())
    line << " beside " << gibibytes(space.othersBytes()) << " of other caches there";
  const std::optional<DiskVolume> &volume = space.volume();
  line << " (";
  if (!space.followed()) {
    line << "its quota, on a volume whose free space it does not follow";
  } else {
    const uint64_t floor = diskFloorBytes(volume->sizeBytes);
    if (budget.limitBytes() < budget.capacityBytes())
      line << (space.automatic() ? "a quarter of the " : "the ")
           << gibibytes(diskRoomBytes(volume->availableBytes, space.heldBytes(), floor))
           << " its volume has";
    else
      line << (space.automatic() ? "its automatic quota" : "its quota") << ", while its volume has room";
    line << " beyond the " << gibibytes(floor) << " it keeps free";
  }
  line << ")";
  if (writesPerDay)
    line << "; a write budget of " << gibibytes(writesPerDay)
         << " a day, starting with a quarter of a day's; while it is spent the cache writes nothing and "
            "keeps to memory until it refills";
  line << "; ";
  if (kvSlotBytes)
    line << "KV pages of " << kvSlotBytes / 1024 << " KiB and ";
  line << "states of " << mebibytes(stateBytes) << " MiB, a state's write staging through "
       << mebibytes(stateBytes) << " MiB of the memory plan"
       << (writesPerDay ? ", given back while the write budget is spent" : "") << "; --max-cache-disk 0 turns it off.";
  logLine(line.str());
}

// All empty when the tier is off; only `kv` is empty when just the KV files could not be made.
struct DiskTier final {
  std::shared_ptr<model::DiskBudget> budget;
  std::shared_ptr<model::SlotFile> states;
  std::vector<std::shared_ptr<model::SlotFile>> kv;
  PersistentCacheFiles persistent;
  std::unique_ptr<DiskSpace> space;
  // Set when the tier is off although it had a quota.
  std::string offReason;
};

// The automatic tier opens files only on a volume with room for two states and 1 GiB of KV. A relaunch whose
// plan spills opens temporary files in any case: the context it keeps may rest on the tier's KV.
DiskTier openDiskTier(const RuntimeResourcesConfig &config, const std::string &cacheNamespace,
                      uint64_t quotaBytes, const std::vector<KvFile> &kvFiles, uint32_t kvLabelBytes,
                      uint64_t stateBytes, const model::SlotFile::Options &stateOptions, bool relaunchSpills,
                      const std::shared_ptr<model::SsdReaders> &readers) {
  DiskTier tier;
  // Room an automatic persistent tier may take. Listed before this start holds its own cache.
  const std::vector<CacheDirectory::Idle> rootCaches =
      config.cacheRoot.empty() ? std::vector<CacheDirectory::Idle>{} : CacheDirectory::idle(config.cacheRoot);
  const uint64_t stateSlotBytes = model::SlotFile::slotBytesFor(stateBytes);
  if (quotaBytes) {
    tier.budget = std::make_shared<model::DiskBudget>(quotaBytes);
    if (config.cacheDiskWritesPerDay)
      tier.budget->setWriteBudget(config.cacheDiskWritesPerDay);
    std::optional<std::string> rootRefusal, temporaryRefusal;
    if (config.cacheDisk.automatic) {
      const uint64_t minimumBytes = 2 * stateSlotBytes + (uint64_t{1} << 30);
      std::error_code ignored;
      temporaryRefusal = automaticDiskRefusal(
          config.diskVolume(std::filesystem::temp_directory_path(ignored)), 0, relaunchSpills ? 0 : minimumBytes);
      if (config.persistentCache && !config.cacheRoot.empty()) {
        uint64_t heldBytes = 0;
        for (const CacheDirectory::Idle &cache : rootCaches)
          heldBytes += cache.bytes;
        rootRefusal = automaticDiskRefusal(config.diskVolume(config.cacheRoot), heldBytes, minimumBytes);
      }
    }
    if (config.persistentCache && !rootRefusal) {
      tier.persistent = openPersistentCache(config.cacheRoot, cacheNamespace, kvFiles, kvLabelBytes,
                                            stateSlotBytes, stateOptions, tier.budget,
                                            config.cancelled);
      tier.states = tier.persistent.states;
    }
    if (!tier.states && temporaryRefusal) {
      if (rootRefusal)
        tier.offReason = "for its root, " + *rootRefusal + "; for temporary files, " + *temporaryRefusal;
      else
        tier.offReason = config.persistentCache ? "for temporary files, " + *temporaryRefusal : *temporaryRefusal;
    } else if (!tier.states) {
      if (rootRefusal)
        logLine("Persistent cache off: ", *rootRefusal, "; the SSD cache keeps temporary files.");
      try {
        tier.states = std::make_shared<model::SlotFile>(stateSlotBytes, tier.budget, stateOptions);
      } catch (const std::exception &error) {
        tier.offReason = error.what();
      }
    }
    if (!tier.offReason.empty()) {
      logLine("SSD cache off: ", tier.offReason, "; the state staging the plan set aside stays unused.");
      tier.budget.reset();
    }
  }
  // After the open: this start's own cache is held by now, and a held one stays.
  CacheDirectory::removeStale(rootCaches, kStaleCache);
  if (!tier.budget)
    return tier;
  tier.kv = tier.persistent.kv;
  try {
    for (size_t part = tier.kv.size(); part < kvFiles.size(); ++part)
      tier.kv.push_back(std::make_shared<model::SlotFile>(kvFiles[part].slotBytes, tier.budget, kvFiles[part].options));
  } catch (const std::exception &error) {
    // The persistent files are open: without the tier nothing would keep or replace their copies.
    if (tier.persistent.directory)
      throw;
    tier.kv.clear();
    logLine("SSD cache KV storage disabled; state storage remains enabled (", error.what(), ").");
  }
  // Links are resolved now, so that a measure after the folder went still reads the volume of the open files.
  std::vector<std::shared_ptr<model::SlotFile>> files{tier.states};
  files.insert(files.end(), tier.kv.begin(), tier.kv.end());
  const std::filesystem::path directory =
      tier.persistent.directory ? config.cacheRoot : std::filesystem::temp_directory_path();
  std::error_code unresolved;
  std::filesystem::path resolved = std::filesystem::canonical(directory, unresolved);
  if (unresolved)
    resolved = directory;
  tier.space = std::make_unique<DiskSpace>(
      tier.budget, config.cacheDisk.automatic, std::move(files),
      [diskVolume = config.diskVolume, resolved] { return diskVolume(resolved); }, readers,
      tier.persistent.directory ? resolved : std::filesystem::path{});
  reportDiskTier(*tier.space, *tier.budget, config.cacheDiskWritesPerDay,
                 tier.persistent.directory
                     ? "persistent files in " + tier.persistent.directory->path().string()
                     : "temporary files in " + directory.string(),
                 tier.kv.empty() ? 0 : std::accumulate(kvFiles.begin(), kvFiles.end(), uint64_t{0},
                                                       [](uint64_t bytes, const KvFile &file) {
                                                         return bytes + file.slotBytes;
                                                       }),
                 stateBytes);
  return tier;
}

RuntimeResourcesError planRefusal(const StreamedMemoryResult &result, uint64_t configuredLimitBytes,
                                  uint64_t hardBudgetBytes, const model::StreamableWeights &streamable,
                                  const model::ModelDescriptor &model, uint32_t lanes) {
  if (!result.requiredBytes)
    return RuntimeResourcesError(RuntimeResourceStage::Configuration, result.error);
  std::string floors = "model weights and their arenas" +
                       (lanes > model::ExecutionLimits::defaultLanes
                            ? " of " + std::to_string(lanes) + " lanes (--max-concurrent-requests; fewer take less)"
                            : std::string()) +
                       " with the runtime reserves, one lane's state, the KV runway";
  if (model.hasVision())
    floors += ", the vision tower (--language-only leaves it out)";
  if (streamable.expertBytes || streamable.tableBytes)
    floors += ", the streamed stores at their smallest or at the size --expert-memory or --ple-memory sets";
  if (model.capabilities.sparseKv)
    floors += ", the floors of KV on the SSD cache";
  return RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                               floors + " and any SSD cache state staging require " +
                                   std::to_string(result.requiredBytes) + " bytes but the Metal memory budget is " +
                                   std::to_string(hardBudgetBytes) + " bytes",
                               {}, RuntimeResourceFailure::EngineCapacity,
                               protocol::StartShortfall{.bound = memoryBound(configuredLimitBytes, hardBudgetBytes),
                                                        .requiredBytes = result.requiredBytes,
                                                        .budgetBytes = hardBudgetBytes});
}

// Logs an explicit size that changes nothing: there is nothing to stream, or the size holds all of it.
void reportIgnoredSetting(std::string_view option, const StreamedSetting &setting, uint64_t allBytes,
                          std::string_view modelName, std::string_view what, std::string_view loads) {
  if (setting.mode != StreamedSetting::Mode::Size)
    return;
  if (!allBytes)
    logLine(option, " ignored: ", modelName, " has no ", what, " to stream");
  else if (setting.bytes >= allBytes)
    logLine(option, " ignored: its ", setting.bytes / kMiB, " MiB hold all of the ", what, " (",
            allBytes / kMiB, " MiB), which ", loads);
}

// Names what `plan` streams and `other` loads whole, the routed experts first; empty for neither.
std::string_view streamedOnlyIn(const StreamedMemoryPlan &plan, const StreamedMemoryPlan &other) {
  if (plan.expertBytes && !other.expertBytes)
    return "routed experts, which load whole without it";
  if (plan.tableBytes && !other.tableBytes)
    return "PLE table, which loads whole without it";
  return {};
}

void reportStreamedStores(const model::LoadedModel &loaded, const model::StreamableWeights &streamable,
                          const StreamedSetting &experts, const StreamedSetting &table) {
  const auto automatic = [](const StreamedSetting &setting, std::string_view option, std::string_view beside) {
    return setting.mode == StreamedSetting::Mode::Auto
               ? std::string(", all that ") + std::string(option) + " auto leaves it beside " + std::string(beside)
               : std::string();
  };
  if (const model::SparseRowStore *store = loaded.streamedTable()) {
    const model::SparseRowStats stats = store->stats();
    logLine("Table ", stats.table, " streams from its file: ", stats.tableBytes / kMiB,
            " MiB stay on the SSD; row cache of ", stats.cacheCapacityRows, " rows in ",
            store->committedBytes() / kMiB, " MiB",
            table.mode == StreamedSetting::Mode::Auto && store->committedBytes() == streamable.tableShareBytes
                ? ", the most --ple-memory auto takes: the rows of every id a 128K-token prompt stages"
                : automatic(table, "--ple-memory", "the floors and the KV kept resident"),
            "; ", model::kSsdReaders, " readers.");
  } else if (streamable.tableBytes && table.mode == StreamedSetting::Mode::Auto) {
    logLine("The PLE table loads with the weights: memory holds its ", streamable.tableBytes / kMiB,
            " MiB (--ple-memory auto).");
  }
  if (const model::ExpertStore *store = loaded.expertStore()) {
    const model::ExpertStoreStats stats = store->stats();
    const bool sized = experts.mode == StreamedSetting::Mode::Size;
    // A set size is rounded to whole slots and chunks, and all of it is the store's floor.
    const std::string size =
        sized ? ", the " + std::to_string(experts.bytes / kMiB) + " MiB --expert-memory sets" +
                    ((stats.capBytes - stats.loanBytes) / kMiB != experts.bytes / kMiB ? " in whole slots and chunks"
                                                                                       : "")
              : automatic(experts, "--expert-memory", "the floors and the KV kept resident");
    const std::string floor = std::to_string(stats.floorBytes / kMiB) + " MiB";
    const std::string shrinks =
        stats.floorBytes < stats.capBytes
            ? std::string("; it starts at its floor and grows toward its cap as memory allows") +
                  (stats.lent ? ", into what the plan keeps for long requests while none needs it" : "") +
                  "; while memory is short it gives chunks back down to its floor, " + floor
            : "; it gives none back, its floor, " + floor + ", being all of it";
    const std::string loan =
        stats.loanBytes
            ? "; until an image comes " + std::to_string(stats.loanBytes / kMiB) + " MiB of them are the vision tower's"
            : "";
    logLine("Routed experts stream from their files: ", stats.slots, " slots for ", stats.experts, " experts (",
            stats.slots * 100 / std::max<uint64_t>(stats.experts, 1), "%) in ", stats.arenaBytes / kMiB,
            " MiB, a store of ", stats.capBytes / kMiB, " MiB in ", stats.capChunks, " chunks", size, shrinks, loan,
            ".");
  } else if (streamable.expertBytes && experts.mode == StreamedSetting::Mode::Auto) {
    logLine("Routed experts load with their layers: memory holds their ", streamable.expertBytes / kMiB,
            " MiB (--expert-memory auto).");
  }
}

void reportVerifyRows(model::VerifyRows rows, bool streamed) {
  if (rows == model::VerifyRows::All)
    logLine("Decode cycles verify up to eight rows a request (--verify-rows all).");
  else
    logLine("Decode cycles verify the rows ",
            streamed ? "their cost line's floor passes" : "of the step their measured costs choose",
            " (--verify-rows auto): greedy and seeded outputs can differ from run to run.");
}

// Only where memory runs fewer requests at once than there are lanes.
void reportConcurrentRequests(const EngineMemoryBreakdown &budget, uint32_t served, const model::ExpertStore *store,
                              const model::CompositeStateLayout &states) {
  const uint32_t lanes = budget.maximumBatchWidth, requests = budget.concurrentRequests;
  std::string typical, lighter;
  bool typicalFewer = false;
  for (size_t i = 0; i < kTypicalContextTokens.size(); ++i)
    if (const uint32_t fit = budget.typicalRequests[i]) {
      typical += (typical.empty() ? "" : ", ") + std::to_string(fit) + " at " +
                 std::to_string(kTypicalContextTokens[i] / 1024) + "K";
      typicalFewer |= fit < lanes;
    }
  if (requests >= lanes && !typicalFewer)
    return;
  if (!typical.empty())
    logLine("Memory runs requests at once by their context: ", typical, " tokens, of the ", lanes,
            " lanes (--max-concurrent-requests)", typicalFewer ? "; further requests wait for a lane's memory." : ".");
  if (states.target.layers && states.target.format == ops::GdnStateFormat::Float32) {
    model::CompositeStateLayout bf16 = states;
    bf16.target.format = ops::GdnStateFormat::BFloat16;
    lighter = "--state-format bf16 (a lane's state " + std::to_string(mebibytes(bf16.laneBytes())) + " MiB, not " +
              std::to_string(mebibytes(states.laneBytes())) + ")";
  }
  if (budget.visionWeightsBytes)
    lighter += (lighter.empty() ? "" : ", or ") + std::string("--language-only (the vision tower's ") +
               std::to_string(mebibytes(budget.visionWeightsBytes)) + " MiB)";
  if (!lighter.empty())
    logLine("States and KV take more of the memory with ", lighter, ".");
  if (requests >= lanes)
    return;
  std::vector<std::string> remedies;
  if (store) {
    const model::ExpertStoreStats stats = store->stats();
    const uint64_t cap = stats.floorBytes - stats.loanBytes + budget.hostHeldBackBytes;
    if (cap > budget.moreRequestsBytes)
      remedies.push_back("--expert-memory " + std::to_string((cap - budget.moreRequestsBytes) / kMiB) +
                         "M or less (its store holds " + std::to_string(cap / kMiB) + " MiB)");
  } else if (budget.configuredMemoryLimitBytes) {
    const uint64_t asked = budget.hardBudgetBytes + budget.moreRequestsBytes;
    if (EngineMemoryPolicy::hardBudgetBytes(budget.recommendedWorkingSetBytes, asked, budget.physicalMemoryBytes) ==
        asked)
      remedies.push_back("--max-memory " + std::to_string((asked + kMiB - 1) / kMiB) + "M or more");
  }
  if (budget.moreRequestsContextTokens)
    remedies.push_back("--max-context " + std::to_string(budget.moreRequestsContextTokens) + " or less");
  std::string more;
  for (size_t index = 0; index < remedies.size(); ++index)
    more += (index ? ", or " : "") + remedies[index];
  logLine("Beside one request of the whole ", served, "-token context, memory runs ", requests,
          requests == 1 ? " request at a time" : " requests at once", ": the plan's ",
          mebibytes(budget.dynamicBudgetBytes), " MiB for states and KV hold its KV and ", requests,
          requests == 1 ? " lane's state" : " lanes' states", " of ", mebibytes(budget.laneStateBytes),
          " MiB, and further requests wait for a lane's memory", more.empty() ? "" : "; " + std::to_string(requests + 1),
          more.empty() ? "" : " at once take " + more, ".");
}

std::string spillOffReason(const model::ModelDescriptor &model, const kv::Layout &layout,
                           const KvSpillPlan &spill, bool tierWritable) {
  if (spill.enabled)
    return {};
  if (!model.capabilities.sparseKv)
    return "its attention is dense";
  if (!layout.spillable())
    return "its KV layout cannot keep a page's index alone";
  if (!tierWritable)
    return "the SSD cache is off";
  return "the floors of KV on the SSD cache do not fit beside the model";
}

void reportSpill(const model::ModelDescriptor &model, const EngineMemoryBreakdown &budget,
                 std::string_view offReason, uint64_t activeLimitBytes) {
  if (!model.capabilities.sparseKv)
    return;
  const ContextBounds &bounds = budget.contextBounds;
  const KvSpillPlan &spill = budget.kvSpill;
  if (!spill.enabled) {
    logLine("Long requests keep their KV in memory, ", offReason, ": ", bounds.maximum(), " tokens of context.");
    return;
  }
  logLine("Long requests keep their KV on the SSD cache: ", bounds.maximum(), " tokens of context (bound: ",
          bounds.bound(), "; window ", bounds.window, ", resident ", bounds.resident, ", spilled ", bounds.spilled,
          ", disk ", bounds.disk, "); hot block cache ", spill.hotTargetBytes / kMiB, " MiB (floor ",
          spill.hotFloorBytes / kMiB, " MiB); history staging in ", spill.stagingBuffers,
          " buffers; SSD room for active KV ", gibibytes(activeLimitBytes), ".");
}

// Names the model: a missing or unreadable part fails the same way at every start, so it is never retried.
std::string weightRefusal(const model::ModelDescriptor &model, const model::WeightStoreError &error) {
  return model.name + " cannot load: " + error.what();
}

std::array<uint8_t, 32> parseSha256(std::string_view value) {
  if (value.size() != 64) {
    throw std::invalid_argument(
        "manifest SHA-256 must contain exactly 64 hex characters");
  }
  std::array<uint8_t, 32> result{};
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<uint8_t>((hexNibble(value[index * 2]) << 4) |
                                         hexNibble(value[index * 2 + 1]));
  }
  return result;
}

} // namespace

std::string startMemoryRefusal(std::string_view why) {
  return "not enough free memory to start (" + std::string(why) +
         "): close other applications for the best performance, or pass --max-memory to limit Splash's memory";
}

void requireLoadedModel(const model::LoadedModel &loaded) {
  if (!loaded.targetActualAllocatedBytes() ||
      !loaded.draft.actualAllocatedBytes ||
      (loaded.descriptor.hasVision() && !loaded.vision.actualAllocatedBytes) ||
      loaded.manifestFingerprintSha256.empty() ||
      loaded.targetManifestFingerprint().empty()) {
    throw std::invalid_argument(
        "loaded model has incomplete allocation accounting");
  }
}

std::string_view runtimeResourceStageName(RuntimeResourceStage stage) {
  switch (stage) {
  case RuntimeResourceStage::Configuration:
    return "configuration";
  case RuntimeResourceStage::BackendCreation:
    return "backend_creation";
  case RuntimeResourceStage::CapabilityValidation:
    return "capability_validation";
  case RuntimeResourceStage::ModelLoading:
    return "model_loading";
  case RuntimeResourceStage::MemoryPlanning:
    return "memory_planning";
  case RuntimeResourceStage::StorageAllocation:
    return "storage_allocation";
  }
  return "unknown";
}

RuntimeCacheIdentity makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                                              std::string_view targetManifestSha256, std::string_view buildId,
                                              kv::Layout targetKvLayout, model::RopeScaling ropeScaling) {
  if (buildId.empty()) {
    throw std::invalid_argument("runtime build id is required");
  }
  if (!targetKvLayout.valid()) {
    throw std::invalid_argument("runtime target KV layout is invalid");
  }
  // Parsing rejects a malformed digest before the KV pool and the cache are built.
  RuntimeCacheIdentity result;
  result.modelLayoutSha256 = model::digestHex(parseSha256(combinedManifestSha256));
  result.buildId = buildId;
  result.kvLayout = targetKvLayout;
  result.ropeScaling = ropeScaling;
  result.targetModelSha256 = model::digestHex(parseSha256(targetManifestSha256));
  return result;
}

std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                     const model::CompositeStateLayout &states) {
  const kv::Layout &kv = identity.kvLayout;
  const model::GdnStateLayout &gdn = states.target;
  const model::DraftStateLayout &draft = states.draft;
  std::ostringstream canonical;
  canonical << "splash-persistent-cache-v" << kPersistentCacheFormat << '\n'
            << identity.modelLayoutSha256 << '\n'
            << "kv " << kv::kPageTokens << ' ' << kv.attentionLayers << ' ' << kv.kvHeads << ' '
            << kv.headDimension << ' ' << kv::formatName(kv.format)
            // Dimension-major values are not named, so dense layouts keep the caches they wrote.
            << (kv.valuesTokenMajor ? " values-token-major" : "") << (kv.inBlocks() ? " in-blocks" : "");
  // Change this line when a block's key is pooled, normalized or rotated differently.
  if (kv.indexDimension)
    canonical << " index " << kv.indexDimension << " bf16 block " << SPLASH_ATTENTION_BLOCK_TOKENS;
  if (kv.windowedLayers)
    canonical << " window " << kv.windowTokens << " layers 0x" << std::hex << kv.windowedLayers << std::dec;
  canonical << KvPageTier::slotFormatToken(kv) << '\n'
            << "gdn " << gdn.layers << ' ' << gdn.convolutionHistory << ' '
            << gdn.convolutionChannels << ' ' << gdn.recurrentGroups << ' ' << gdn.recurrentRows
            << ' ' << gdn.recurrentColumns
            // Cached states hold codes whatever the running format, or that format itself (--cached-states exact).
            << (!gdn.layers        ? ""
                : gdn.cachedCodes ? " codes int8 block " + std::to_string(SPLASH_STATE_CODEC_BLOCK) + " bf16"
                                  : " exact " + std::string(ops::formatName(gdn.format)));
  // A model family's own state after its recurrent layers.
  if (gdn.auxiliaryBytes) canonical << " auxiliary " << gdn.auxiliaryBytes;
  canonical << '\n'
            << "draft " << draft.layers << ' ' << draft.kvHeads << ' ' << draft.headDimension << ' '
            << SPLASH_DRAFT_SLIDING_WINDOW << '\n'
            << "context " << draft.contextWidth << " q4 " << SPLASH_DRAFT_CONTEXT_GROUP << '\n';
  // Left out without YaRN, so existing caches stay valid. All digits, so that no two factors share a namespace.
  if (const model::RopeScaling &rope = identity.ropeScaling; rope.yarn())
    canonical << "rope yarn " << std::setprecision(std::numeric_limits<double>::max_digits10) << rope.factor
              << ' ' << rope.originalContextTokens << '\n';
  // Left out for auto, too. bf16 activations compute other pages and states.
  if (identity.activations == ops::Int8Activations::Off) canonical << "activations bf16\n";
  return model::weightDigest(canonical.str()).substr(0, CacheDirectory::kNamespaceDigits);
}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage,
                                             std::string message,
                                             std::string budgetDescription,
                                             RuntimeResourceFailure failure,
                                             std::optional<protocol::StartShortfall> shortfall)
    : std::runtime_error(std::move(message)), stage_(stage), failure_(failure),
      budgetDescription_(std::move(budgetDescription)),
      shortfall_(std::move(shortfall)) {}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage,
                                             const metal::MetalBackendError &error,
                                             std::string budgetDescription)
    : RuntimeResourcesError(stage, error.what(), std::move(budgetDescription)) {
  commandFailed_ = true;
  commandOutOfMemory_ = error.outOfMemory();
}

RuntimeResources::RuntimeResources(
    PersistentCacheFiles persistentCache,
    std::unique_ptr<metal::MetalBackend> backend, std::shared_ptr<model::SsdReaders> readers,
    model::LoadedModel model, ops::ExecutionPlans operators, EngineMemoryPlan memoryPlan,
    RuntimeCacheIdentity cacheIdentity,
    std::unique_ptr<MemoryGovernor> memoryGovernor, ClaimId startClaim,
    std::unique_ptr<MemoryGovernor::Scope> startScope,
    std::unique_ptr<kv::PageStorage> kvPages,
    std::unique_ptr<model::QwenStateStorage> stateStorage,
    std::unique_ptr<KvPageTier> kvTier, std::unique_ptr<DiskSpace> diskSpace,
    std::unique_ptr<KvPool> kvPool, std::unique_ptr<engine::Cache> cache,
    AneFfnStart aneFfn, kv::Format kvFormat, std::string buildId, std::function<bool()> cancelled,
    std::unique_ptr<model::KvBlockCache> blockCache,
    std::unique_ptr<model::KvHistoryStream> historyStream, bool spillAlways,
    model::VerifyRows verifyRows)
    : persistentCache_(std::move(persistentCache)),
      backend_(std::move(backend)), readers_(std::move(readers)), model_(std::move(model)),
      operators_(std::move(operators)),
      memoryPlan_(std::move(memoryPlan)),
      cacheIdentity_(std::move(cacheIdentity)),
      memoryGovernor_(std::move(memoryGovernor)), startClaim_(startClaim), startScope_(std::move(startScope)),
      kvPages_(std::move(kvPages)),
      stateStorage_(std::move(stateStorage)), kvTier_(std::move(kvTier)),
      diskSpace_(std::move(diskSpace)), kvPool_(std::move(kvPool)),
      cache_(std::move(cache)), aneFfn_(std::move(aneFfn.split)),
      blockCache_(std::move(blockCache)), historyStream_(std::move(historyStream)),
      releasableMemory_(model_.images.get(), model_.expertStore(),
                        ReleasableMemory::Split{[this] { return aneFfn_ && aneFfn_->release(); },
                                                [this] {
                                                  if (aneFfn_) aneFfn_->restore();
                                                }}),
      aneFfnOutcome_(aneFfn.outcome), kvFormat_(kvFormat), buildId_(std::move(buildId)),
      cancelled_(std::move(cancelled)), spillAlways_(spillAlways), verifyRows_(verifyRows) {
  memoryGovernor_->setUnheld([this] { return model_.unheldVisionBytes(); });
  if (aneFfn.outcome.kind == AneFfnOutcome::Kind::Pending) aneFfnPending_ = std::move(aneFfn);
}

void RuntimeResources::finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime) {
  if (!aneFfnPending_) throw std::logic_error("the Neural Engine split was not left to set up");
  AneFfnTiming timing;
  timing.cancelled = cancelled_;
  timing.buffers = [&runtime](const AneFfnTiming::Use &use) { runtime.withPrefillFfn(use); };
  AneFfnFinished finished =
      engine::finishAneFfn(aneFfnModel(*backend_, model_, operators_, kvFormat_, buildId_, std::move(timing)),
                           *aneFfnPending_, prefillMilliseconds, cancelled_);
  aneFfnPending_.reset();
  aneFfn_ = std::move(finished.split);
  aneFfnOutcome_ = std::move(finished.outcome);
  runtime.setAneFfn(aneFfn_.get());
}

std::unique_ptr<RuntimeResources>
RuntimeResources::create(const RuntimeResourcesConfig &config,
                         uint32_t requestedContextTokens) {
  if (config.metallibPath.empty() || config.modelRoot.empty() ||
      !kv::validFormat(config.kvFormat) || !ops::validFormat(config.stateFormat) ||
      !config.model.valid() || !config.hostMemory || !config.diskVolume ||
      config.buildId.empty() || !config.maximumImagePatches ||
      config.maximumImagePatches % 4 ||
      config.maximumImagePatches > ops::kMaximumImagePatches) {
    throw RuntimeResourcesError(
        RuntimeResourceStage::Configuration,
        "metallib path, model root, a valid model layout, KV and state format, "
        "host memory and volume probes, build id and a merge-aligned image "
        "patch limit no larger than the protocol's are required");
  }
  if (const std::optional<std::string> refusal = model::kvFormatRefusal(config.model, config.kvFormat))
    throw RuntimeResourcesError(RuntimeResourceStage::Configuration, *refusal);
  std::unique_ptr<metal::MetalBackend> backend;
  try {
    backend = std::make_unique<metal::MetalBackend>(config.metallibPath.string(),
                                                    config.idleReleaseSeconds);
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation,
                                error.what(), {},
                                resourceAllocationFailure(error.failure()));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation,
                                error.what());
  }

  const DeviceCapabilities &device = backend->capabilities();
  if (auto error = device.validationError()) {
    throw RuntimeResourcesError(RuntimeResourceStage::CapabilityValidation,
                                *error);
  }

  const uint64_t hostReserveBytes =
      EngineMemoryPolicy::hostAvailableReserveBytes(device.physicalMemoryBytes);
  const auto throwIfCancelled = [cancelled = config.cancelled] {
    if (cancelled && cancelled())
      throw metal::MetalBackendError("startup cancelled");
  };
  const auto currentPressure = [pressure = config.memoryPressure] {
    return pressure ? pressure() : MemoryPressure::Normal;
  };
  const auto admitMetalOperation = [throwIfCancelled, currentPressure,
                                    hostMemory = config.hostMemory, hostReserveBytes](uint64_t bytes = 0) {
    throwIfCancelled();
    if (const std::optional<std::string> why = hostShortfall(hostMemory(), hostReserveBytes, currentPressure(), bytes))
      throw metal::MetalAllocationError(startMemoryRefusal(*why), metal::AllocationFailure::HostPressure);
  };
  backend->setOperationGuard(admitMetalOperation);
  // Kept after startup: a synchronous command wait gives up when the process shuts down.
  backend->setWaitInterrupt(config.cancelled);
  // One disk quota serves KV pages and states; without room for a state, KV on disk restores no prefix, so the
  // tier stays off. Unless its KV can spill, a model's plan never depends on the disk: every start serves the same.
  model::CompositeStateLayout stateLayout = config.model.stateLayout;
  stateLayout.target.format = config.stateFormat;
  stateLayout.target.cachedCodes = !config.exactCachedStates;
  const uint64_t stateBytes = stateLayout.cachedBytes();
  const bool automaticDisk = config.cacheDisk.automatic;
  const uint64_t diskQuotaBytes = automaticDisk ? kAutomaticCacheDiskBytes : config.cacheDisk.bytes;
  const uint64_t cacheDiskBytes =
      diskQuotaBytes - (config.persistentCache ? std::min(diskQuotaBytes, CacheDirectory::kRepliesBytes) : 0);
  // One staging buffer for the tier's state writes, charged beside the weights and set aside before KV is sized.
  uint64_t stateStagingBytes = 0;
  std::string diskOffReason;
  const auto diskOff = [&](std::string_view reason) {
    logLine("SSD cache off: ", reason, "; no state staging is set aside.");
    diskOffReason = reason;
    stateStagingBytes = 0;
  };
  if (cacheDiskBytes >= model::SlotFile::slotBytesFor(stateBytes))
    stateStagingBytes = stateBytes;
  else if (diskQuotaBytes)
    diskOff("its quota holds no state of " + std::to_string(mebibytes(stateBytes)) + " MiB");
  // Declared before the model and the tier, which read on it, so that it is destroyed after them.
  auto readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);

  // The files give the formats, and so the arenas, before the weights load: they load once, with their stores.
  kv::Layout kvLayout = config.model.targetKvLayout;
  kvLayout.format = config.kvFormat;
  const kv::SlotFormat kvFormat(kvLayout);
  uint64_t kvSlotBytes = 0;
  for (const kv::Component part : kv::kAllComponents)
    if (kvLayout.components() & kv::componentBit(part))
      kvSlotBytes += model::SlotFile::slotBytesFor(kvFormat.payloadBytes(part));
  const uint64_t hardBudgetBytes = EngineMemoryPolicy::hardBudgetBytes(
      device.recommendedMaxWorkingSetBytes, config.maximumMemoryBytes, device.physicalMemoryBytes);
  if (config.maximumMemoryBytes > hardBudgetBytes)
    logLine("--max-memory capped: its ", gibibytes(config.maximumMemoryBytes), " exceed the most it can set on this Mac, ",
            gibibytes(hardBudgetBytes), ", Metal's recommended working set less its margin.");
  model::StreamableWeights streamable;
  // Both indexed [experts stream][table streams].
  const bool kvMaySpill = config.model.capabilities.sparseKv && kvLayout.spillable();
  std::array<std::array<uint64_t, 2>, 2> arenaBytes{}, spillArenaBytes{};
  // Narrowed for a moment below, to compare with a start of the default lanes.
  uint32_t lanes = config.lanes;
  model::QwenTargetGeometry plannedTarget;
  // Once the files open the room can only be lower, so the floors the stores were sized beside only shrink.
  uint64_t activeLimitBytes = cacheDiskBytes;
  if (kvMaySpill) {
    std::error_code ignored;
    const bool root = config.persistentCache && !config.cacheRoot.empty();
    uint64_t heldBytes = 0;
    if (root)
      for (const CacheDirectory::Idle &cache : CacheDirectory::idle(config.cacheRoot))
        heldBytes += cache.bytes;
    activeLimitBytes = volumeActiveLimitBytes(
        cacheDiskBytes,
        config.diskVolume(root ? config.cacheRoot : std::filesystem::temp_directory_path(ignored)), heldBytes);
  }
  bool kvFileOpen = true;
  // The expert store's chunks above the floor it starts at, but lent ones. The plan holds them all the same.
  uint64_t hostHeldBackBytes = 0;
  constexpr uint32_t groupPages =
      model::kPrefillGroupChunks * model::ExecutionLimits::prefillTokenBudget / kv::kPageTokens;
  const auto streamedPlan = [&](const StreamedSetting &experts, const StreamedSetting &table,
                                uint64_t stagingBytes, uint64_t aneFfnBytes) {
    return planStreamedMemory(
        {.hardBudgetBytes = hardBudgetBytes,
         .fixedBytes = streamable.loadedBytes + model::kPipelineReserveBytes + model::kRuntimeOverheadReserveBytes +
                       stagingBytes + aneFfnBytes,
         .arenaBytes = arenaBytes,
         .spillArenaBytes = spillArenaBytes,
         .laneStateBytes = stateLayout.laneBytes(),
         .kvLayout = kvLayout,
         .windowTokens = config.model.capabilities.maximumContextTokens,
         .requestedContextTokens = requestedContextTokens,
         .relaunchContextTokens = config.relaunchContext,
         .experts = {streamable.expertBytes, streamable.expertMinimumBytes, experts,
                     streamable.expertWholeStoreBytes},
         .table = {streamable.tableBytes, streamable.tableMinimumBytes, table},
         .tableShareBytes = streamable.tableShareBytes,
         .hotCacheBytes = config.sparseKvMemory,
         .sparseKv = config.model.capabilities.sparseKv,
         .tierWritable = stagingBytes && kvFileOpen,
         .kvSlotBytes = kvSlotBytes,
         .stateSlotBytes = model::SlotFile::slotBytesFor(stateBytes),
         .activeLimitBytes = activeLimitBytes,
         .cachedStateBytes = stateBytes,
         .groupPages = groupPages,
         .lanes = lanes});
  };
  const auto sizingPlan = [&](uint64_t stagingBytes) {
    return streamedPlan(config.expertMemory, config.pleMemory, stagingBytes, 0);
  };
  // The automatic tier gives its staging up where the model does not fit beside it, or where it would stream a
  // part that loads whole without it. A spilling plan needs the tier and keeps it.
  const auto storesPlan = [&] {
    StreamedMemoryResult planned = sizingPlan(stateStagingBytes);
    if (!stateStagingBytes || !automaticDisk || (planned.plan && planned.plan->spill.enabled))
      return planned;
    StreamedMemoryResult without = sizingPlan(0);
    if (!without.plan)
      return planned;
    std::string reason;
    if (!planned.plan && planned.requiredBytes)
      reason = "the memory budget has no room for its " + std::to_string(mebibytes(stateBytes)) +
               " MiB of state staging beside the model";
    else if (planned.plan)
      if (const std::string_view part = streamedOnlyIn(*planned.plan, *without.plan); !part.empty())
        reason = "its " + std::to_string(mebibytes(stateBytes)) + " MiB of state staging would stream the " +
                 std::string(part);
    if (reason.empty())
      return planned;
    diskOff(reason);
    return without;
  };
  ops::ExecutionPlans operators(device, config.model.activations(config.int8Activations));
  const bool sharded = model::ModelMemoryPlan::plannedWithShardedSelection(requestedContextTokens);
  const auto planArenas = [&](const model::QwenTargetGeometry &target) {
    try {
      const auto arenas = [&](model::StreamedParts parts) {
        const model::ModelMemoryPlan streamed = model::plannedRuntimeMemory(
            config.model, target, operators, config.kvFormat, config.stateFormat, parts, lanes, sharded);
        return streamed.sharedPrefillPlannedAllocatedBytes + streamed.sharedDecodePlannedAllocatedBytes;
      };
      for (const bool table : {false, true}) {
        const uint64_t tableRowBytes = table ? streamable.tableRowBytes : 0;
        for (const bool experts : {false, true}) {
          model::StreamedParts parts{.experts = experts && streamable.expertBytes, .tableRowBytes = tableRowBytes};
          arenaBytes[experts][table] = arenas(parts);
          parts.kv = true;
          if (kvMaySpill) spillArenaBytes[experts][table] = arenas(parts);
        }
      }
    } catch (const std::exception &error) {
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning,
          std::string("model allocated-size plan is invalid: ") + error.what());
    }
  };
  const auto storesOf = [&](const StreamedMemoryPlan &plan) {
    return model::ModelLoadOptions{.streamedTableBytes = plan.tableBytes,
                                   .tableFileCache = config.pleFileCache,
                                   .expertMemoryBytes = plan.expertCapBytes,
                                   .expertFileCache = config.expertFileCache,
                                   .expertFloorBytes = plan.expertFloorBytes,
                                   .readers = readers,
                                   .weights = config.weights,
                                   .verifyRows = config.verifyRows,
                                   .lanes = config.lanes};
  };
  model::ModelLoadOptions loadOptions;
  // What the plan charges the experts' store: its cap less what is lent to it.
  const auto chargedExperts = [&] {
    return loadOptions.expertFloorBytes ? loadOptions.expertFloorBytes : loadOptions.expertMemoryBytes;
  };
  uint64_t cachedStatesBytes = 0;
  try {
    // A table set off is among the images that load, so its streaming is never planned.
    streamable = model::streamableWeights(config.modelRoot, config.model,
                                          {.streamExperts = true,
                                           .streamTable = config.pleMemory.mode != StreamedSetting::Mode::Off,
                                           .weights = config.weights});
    if (!streamable.tableRefusal.empty()) {
      if (config.pleMemory.mode == StreamedSetting::Mode::Size)
        throw RuntimeResourcesError(RuntimeResourceStage::Configuration,
                                    "--ple-memory cannot stream the PLE table: " + streamable.tableRefusal);
      logLine("The PLE table loads with the weights: ", streamable.tableRefusal, " (--ple-memory auto).");
    }
    reportIgnoredSetting("--ple-memory", config.pleMemory, streamable.tableBytes, config.model.name, "PLE table",
                         "loads with the weights");
    reportIgnoredSetting("--expert-memory", config.expertMemory, streamable.expertBytes, config.model.name,
                         "routed experts", "load with their layers");
    // A table that may stream goes through its smallest row cache here.
    plannedTarget = model::plannedTargetGeometry(
        *backend, config.modelRoot, config.model,
        storesOf({.tableBytes = streamable.tableBytes ? streamable.tableMinimumBytes : 0}));
    planArenas(plannedTarget);
    // Refuse a model that cannot fit before loading its weights.
    const StreamedMemoryResult planned = storesPlan();
    if (!planned.plan)
      throw planRefusal(planned, config.maximumMemoryBytes, hardBudgetBytes, streamable, config.model, lanes);
    loadOptions = storesOf(*planned.plan);
    cachedStatesBytes = planned.plan->cachedStatesBytes;
    // Fail before loading when the machine has no headroom at all; the guard keeps checking as residency grows.
    admitMetalOperation();
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), {},
                                resourceAllocationFailure(error.failure()));
  } catch (const model::WeightStoreError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, weightRefusal(config.model, error));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what());
  }

  model::LoadedModel loaded;
  model::ModelMemoryPlan modelMemoryPlan, spillModelMemoryPlan;
  const auto planRuntime = [&] {
    modelMemoryPlan = model::plannedRuntimeMemory(loaded, operators, config.kvFormat, config.stateFormat,
                                                  model::StreamedParts::loaded(loaded), lanes, sharded);
    if (kvMaySpill)
      spillModelMemoryPlan = model::plannedRuntimeMemory(loaded, operators, config.kvFormat, config.stateFormat,
                                                         model::StreamedParts::loaded(loaded, true), lanes, sharded);
  };
  const auto load = [&] {
    try {
      const auto started = AwakeClock::now();
      backend->restartPeaks();
      loaded = model::loadModel(*backend, config.modelRoot, config.model, loadOptions);
      requireLoadedModel(loaded);
      const std::chrono::duration<double> loading = AwakeClock::now() - started;
      logLine("Weights loaded in ", std::fixed, std::setprecision(2), loading.count(), " s.");
    } catch (const metal::MetalAllocationError &error) {
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                  error.what(), {},
                                  resourceAllocationFailure(error.failure()));
    } catch (const metal::MetalBackendError &error) {
      // A command of the load: the expert store's fill.
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error);
    } catch (const model::WeightStoreError &error) {
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, weightRefusal(config.model, error));
    } catch (const std::exception &error) {
      throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                  error.what());
    }
    try {
      planRuntime();
    } catch (const std::exception &error) {
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning,
          std::string("model allocated-size plan is invalid: ") + error.what());
    }
    // The stores were sized beside the arenas planned from the files; the loaded model's must be the same.
    const auto requirePlanned = [&](uint64_t planned, const model::ModelMemoryPlan &as, const char *runtime) {
      const uint64_t loadedBytes = as.sharedPrefillPlannedAllocatedBytes + as.sharedDecodePlannedAllocatedBytes;
      if (planned != loadedBytes)
        throw RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                                    std::string("the arenas of ") + runtime + " that the model's files planned, " +
                                        std::to_string(planned) + " bytes, are not those of the model as it loaded, " +
                                        std::to_string(loadedBytes) + " bytes");
    };
    const bool expertsStream = loaded.expertStore() != nullptr, tableStreams = loaded.streamedTable() != nullptr;
    requirePlanned(arenaBytes[expertsStream][tableStreams], modelMemoryPlan, "a runtime whose K/V is in memory");
    if (kvMaySpill)
      requirePlanned(spillArenaBytes[expertsStream][tableStreams], spillModelMemoryPlan,
                     "a runtime whose K/V spills");
  };
  load();

  const uint32_t asked = config.relaunchContext ? config.relaunchContext : requestedContextTokens;
  AneFfnModel splitModel;
  const auto planWith = [&](uint64_t stagingBytes, uint64_t aneFfnBytes) -> EngineMemoryPlanResult {
    // The context and KV planned beside the stores never rest on what a store may give back.
    const auto asLoaded = [](uint64_t storeBytes) {
      return storeBytes ? StreamedSetting{StreamedSetting::Mode::Loaded, storeBytes}
                        : StreamedSetting{StreamedSetting::Mode::Off, 0};
    };
    const StreamedMemoryResult streamed = streamedPlan(
        asLoaded(chargedExperts()), asLoaded(loadOptions.streamedTableBytes),
        stagingBytes, aneFfnBytes);
    ModelMemoryFootprint footprint{
        loaded.targetActualAllocatedBytes(),
        loaded.draft.actualAllocatedBytes,
        loaded.vision.actualAllocatedBytes,
        streamed.plan && streamed.plan->spill.enabled ? spillModelMemoryPlan : modelMemoryPlan,
        stagingBytes,
        aneFfnBytes,
        loaded.streamedTable() ? loaded.streamedTable()->committedBytes() : 0,
        hostHeldBackBytes,
        cachedStatesBytes,
        stateBytes,
    };
    // A lane's prefill command writes a whole group of chunks where the experts stream. The profile takes
    // --max-context and not a relaunch's context, whose plan is compared with a first start's.
    const uint32_t commandPages = loadOptions.expertMemoryBytes ? groupPages : 0;
    ModelMemoryProfile modelProfile{
        loaded.name(), loaded.maximumContextTokens(), loaded.targetKvLayout(config.kvFormat), footprint,
        config.stateFormat, streamed.plan ? streamed.plan->spill : KvSpillPlan{}, commandPages, requestedContextTokens};
    EngineMemoryPlanResult result = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
    while (result.plan && modelProfile.footprint.runtime.holdShardedSelection(asked, result.plan->maximumContextTokens()))
      result = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
    // A dense target's two chunks pay beside the split alone, and take none of the context, which cannot spill.
    const bool dense = splitModel.dense;
    if (result.plan && (!dense || aneFfnBytes) &&
        modelProfile.footprint.runtime.joinChunks(result.plan->breakdown().dynamicBudgetBytes)) {
      modelProfile.commandPages = std::max<uint32_t>(commandPages, SPLASH_PREFILL_LONE_ROWS / kv::kPageTokens);
      if (dense) modelProfile.footprint.aneFfnBytes += splitModel.longCommandBytes;
      // A context asked for and the requests that run at once come first.
      const uint32_t held = result.plan->maximumContextTokens();
      if (EngineMemoryPlanResult joined = evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
          joined.plan && joined.plan->maximumContextTokens() >= (dense ? held : std::min(asked, held)) &&
          joined.plan->runsAsMany(*result.plan))
        result = std::move(joined);
    }
    if (streamed.plan || !result.plan)
      return result;
    BudgetValidationStatus &status = result.status;
    status.valid = false;
    status.code = BudgetErrorCode::KvPoolDoesNotFit;
    status.message = streamed.error;
    if (streamed.requiredBytes) {
      status.breakdown.minimumRequiredBytes = streamed.requiredBytes;
      status.breakdown.deficitBytes = streamed.requiredBytes - status.breakdown.hardBudgetBytes;
    }
    return {std::nullopt, std::move(status)};
  };
  const auto planMemory = [&](uint64_t aneFfnBytes) { return planWith(stateStagingBytes, aneFfnBytes); };

  // Now, so that the host checks of the start and of the expert store's growth see it whole.
  const auto ready = [&] {
    if (const model::ExpertStore *store = loaded.expertStore()) {
      const model::ExpertStoreStats stats = store->stats();
      hostHeldBackBytes = stats.lent ? 0 : stats.capBytes - stats.liveBytes;
    }
    if (model::SparseRowStore *table = loaded.streamedTable())
      table->commit();
    splitModel = aneFfnModel(*backend, loaded, operators, config.kvFormat, config.buildId, {config.cancelled, {}});
  };

  ready();
  reportVerifyRows(config.verifyRows, loaded.expertStore() != nullptr);

  // The automatic tier gives its staging up for the model, the Neural Engine split or the requested context; a spilling
  // plan only for one it holds without the tier. A relaunch must decide as the first start did, so ignore its context.
  if (stateStagingBytes && automaticDisk) {
    const auto withoutStaging = [&](uint64_t aneFfnBytes) { return planWith(0, aneFfnBytes); };
    const auto holdsContext = [&](const EngineMemoryPlanResult &result) {
      return result.plan && result.plan->maximumContextTokens() >= std::max<uint32_t>(1, requestedContextTokens);
    };
    const EngineMemoryPlanResult planResult = planMemory(0);
    if (!planResult.plan)
      diskOff("the memory plan cannot hold the model beside its state staging");
    else if (!holdsContext(planResult) &&
             (!planResult.plan->breakdown().kvSpill.enabled || holdsContext(withoutStaging(0))))
      diskOff(requestedContextTokens
                  ? "the memory plan cannot hold a " + std::to_string(requestedContextTokens) +
                        "-token context beside its state staging"
                  : std::string("the memory plan cannot hold the model beside its state staging"));
    else if (aneFfnRefused(splitModel, config.aneFfn, requestedContextTokens, planMemory) &&
             !aneFfnRefused(splitModel, config.aneFfn, requestedContextTokens, withoutStaging))
      diskOff(requestedContextTokens
                  ? "the memory plan cannot hold the Neural Engine FFN split and a " +
                        std::to_string(requestedContextTokens) +
                        "-token context beside its state staging"
                  : std::string("the memory plan cannot hold the Neural Engine FFN split and half of the "
                                "context beside its state staging"));
  }

  const auto requirePlan = [&] {
    EngineMemoryPlanResult planResult = planMemory(0);
    if (!planResult.plan) {
      const EngineMemoryBreakdown &breakdown = planResult.status.breakdown;
      if (planResult.status.code != BudgetErrorCode::KvPoolDoesNotFit)
        throw RuntimeResourcesError(RuntimeResourceStage::MemoryPlanning,
                                    planResult.status.message,
                                    planResult.status.describe());
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning, planResult.status.message,
          planResult.status.describe(), RuntimeResourceFailure::EngineCapacity,
          protocol::StartShortfall{
              .bound = memoryBound(breakdown.configuredMemoryLimitBytes, breakdown.hardBudgetBytes),
              .requiredBytes = breakdown.minimumRequiredBytes,
              .budgetBytes = breakdown.hardBudgetBytes});
    }
    return std::move(*planResult.plan);
  };
  EngineMemoryPlan memoryPlan = requirePlan();

  RuntimeCacheIdentity cacheIdentity;
  const model::CompositeStateLayout states = loaded.stateLayout(config.stateFormat, !config.exactCachedStates);
  try {
    cacheIdentity = makeRuntimeCacheIdentity(loaded.manifestFingerprintSha256, loaded.targetManifestFingerprint(),
                                             config.buildId, loaded.targetKvLayout(config.kvFormat),
                                             loaded.descriptor.ropeScaling);
    cacheIdentity.cachedStates = !states.target.layers ? "none" : states.target.cachedCodes ? "int8" : "exact";
    cacheIdentity.activations = operators.linear().int8Activations();
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading, error.what(), memoryPlan.breakdown().describe());
  }

  try {
    // A plan that spills is made again with the room the opened files have: its floors can only shrink. A
    // relaunch opens them whatever the room, as the context it keeps may rest on them.
    const std::string cacheNamespace = persistentCacheNamespace(cacheIdentity, states);
    std::vector<KvFile> kvFiles;
    for (const kv::Component part : kv::kAllComponents)
      if (kvLayout.components() & kv::componentBit(part))
        kvFiles.push_back({model::SlotFile::slotBytesFor(kvFormat.payloadBytes(part)),
                           {.segments = kvFormat.segments(part), .deferWrites = readers->criticalBusyProbe()}});
    const model::SlotFile::Options stateFileOptions{.deferWrites = readers->criticalBusyProbe()};
    DiskTier disk = openDiskTier(config, cacheNamespace, stateStagingBytes ? cacheDiskBytes : 0, kvFiles,
                                 kvSlotLabelBytes(kvFiles.size() > 1), stateBytes,
                                 stateFileOptions, config.relaunchContext && memoryPlan.breakdown().kvSpill.enabled,
                                 readers);
    if (memoryPlan.breakdown().kvSpill.enabled) {
      kvFileOpen = !disk.kv.empty();
      if (disk.budget)
        activeLimitBytes = std::min(activeLimitBytes, disk.budget->activeLimitBytes());
      memoryPlan = requirePlan();
    }
    reportStreamedStores(loaded, streamable, config.expertMemory, config.pleMemory);

    // The streamed table took its memory after the load's last allocation.
    admitMetalOperation();
    // The reserves cover pipelines and driver allocations, so the governor charges other memory only beyond them.
    auto memoryGovernor = std::make_unique<MemoryGovernor>(*backend, memoryPlan.breakdown(), config.hostMemory);
    if (config.memoryPressure)
      memoryGovernor->setPressure(config.memoryPressure());
    // Open until serving begins: what the start allocates needs only the reserve that keeps macOS short of
    // critical pressure. The host's margin and macOS's warning hold back only what serving adds.
    const ClaimId startClaim = memoryGovernor->ledger().open({.cls = ClaimClass::Floor});
    auto startScope = std::make_unique<MemoryGovernor::Scope>(*memoryGovernor, startClaim);
    if (const model::RopeScaling &rope = config.model.ropeScaling; rope.yarn())
      logLine("YaRN is on: the target's RoPE is scaled by ", rope.factor, " for ",
              config.model.capabilities.maximumContextTokens, " tokens of context, past the native window of ",
              rope.originalContextTokens, ". Static YaRN changes answers at every length, so pass a --max-context "
              "above ", rope.originalContextTokens, " only when a request needs it.");
    const RequestedContext splitContext =
        requestedContextTokens ? RequestedContext{.tokens = requestedContextTokens}
                               : RequestedContext{.tokens = config.relaunchContext,
                                                  .relaunch = config.relaunchContext != 0};
    AneFfnStart aneFfn = startAneFfn(splitModel, config.aneFfn, splitContext, planMemory, config.cancelled);
    if (aneFfn.plan)
      memoryPlan = std::move(*aneFfn.plan);
    const uint32_t served = asked ? std::min(asked, memoryPlan.maximumContextTokens()) : aneFfn.outcome.context;
    // Reports what lanes past the default cost: larger or streamed stores, else a shorter context.
    if (lanes > model::ExecutionLimits::defaultLanes) {
      const uint64_t staging = memoryPlan.breakdown().stateStagingBytes;
      const uint64_t split =
          requestedContextTokens ? memoryPlan.breakdown().aneFfnBytes : aneFfn.outcome.contextSplitBytes;
      const auto planLanes = [&](uint32_t count) {
        lanes = count;
        planArenas(plannedTarget);
        planRuntime();
        return std::pair(sizingPlan(staging).plan, planWith(staging, split).plan);
      };
      const auto [fewerStores, fewer] = planLanes(model::ExecutionLimits::defaultLanes);
      const std::optional<StreamedMemoryPlan> stores = planLanes(config.lanes).first;
      const auto storeCosts = [&](const char *part, uint64_t StreamedMemoryPlan::*bytes) {
        const uint64_t these = (*stores).*bytes, fewerBytes = (*fewerStores).*bytes;
        if (these != fewerBytes)
          logLine("A concurrency limit of ", config.lanes, " (--max-concurrent-requests) streams the ", part, " through ",
                  gibibytes(these), "; ", model::ExecutionLimits::defaultLanes, " would ",
                  fewerBytes ? "stream it through " + gibibytes(fewerBytes) : std::string("load it whole"), ".");
        return these != fewerBytes;
      };
      const bool expertsCost = stores && fewerStores && storeCosts("routed experts", &StreamedMemoryPlan::expertBytes);
      const bool tableCosts = stores && fewerStores && storeCosts("PLE table", &StreamedMemoryPlan::tableBytes);
      if (!expertsCost && !tableCosts && fewer)
        if (const uint32_t more = memoryPlan.compareDefaultLanes(*fewer, served))
          logLine("A concurrency limit of ", config.lanes, " (--max-concurrent-requests) leaves ", served,
                  " tokens of context; ", model::ExecutionLimits::defaultLanes, " would leave ", more, ".");
    }
    memoryPlan.noteConcurrentRequests(served);
    reportConcurrentRequests(memoryPlan.breakdown(), served, loaded.expertStore(), states);
    const EngineMemoryBreakdown &budget = memoryPlan.breakdown();
    const KvSpillPlan &spill = budget.kvSpill;
    const std::string spillOff = spillOffReason(config.model, kvLayout, spill, stateStagingBytes && kvFileOpen);
    reportSpill(config.model, budget, spillOff, activeLimitBytes);
    if (!spill.enabled) {
      if (config.kvSpillAlways)
        logLine("--kv-spill always ignored: ", config.model.name, " keeps its KV in memory, ", spillOff, ".");
      if (config.sparseKvMemory)
        logLine("--sparse-kv-memory ignored: ", config.model.name, " keeps its KV in memory, ", spillOff, ".");
    }

    // For every extent the hard budget could hold, of the smallest pages: the governor limits the pool, not the ids.
    const uint64_t idExtentBytes =
        spill.enabled ? uint64_t{budget.kvExtentPages} * budget.kvIndexPageBytes : budget.kvExtentBytes;
    const uint64_t poolExtents = std::min<uint64_t>(
        (budget.hardBudgetBytes + idExtentBytes - 1) / idExtentBytes,
        std::numeric_limits<uint32_t>::max() / budget.kvExtentPages);
    auto kvPages = std::make_unique<kv::PageStorage>(
        *backend, memoryGovernor->allocationAdmission(), kvLayout,
        static_cast<uint32_t>(poolExtents * budget.kvExtentPages), budget.kvExtentPages);
    auto kvPool = std::make_unique<KvPool>(
        *kvPages,
        model::ExecutionLimits::runwayPages(budget.kvExtentPages, budget.maximumBatchWidth, kvLayout.blockPages()));
    auto stateStorage = std::make_unique<model::QwenStateStorage>(
        *backend, memoryGovernor->allocationAdmission(),
        loaded.stateLayout(config.stateFormat, !config.exactCachedStates), disk.states);
    std::unique_ptr<KvPageTier> kvTier;
    if (!disk.kv.empty())
      kvTier = std::make_unique<KvPageTier>(*kvPages, kvFormat, disk.kv, readers);
    std::optional<CacheSpillPolicy> spillPolicy;
    if (spill.enabled)
      spillPolicy = CacheSpillPolicy{
          .densePages = spill.densePages, .windowPages = spill.windowPages, .always = config.kvSpillAlways};
    std::optional<CacheWindowPolicy> windowPolicy;
    if (kvLayout.windowedLayers)
      windowPolicy = CacheWindowPolicy{.windowPages = kvLayout.windowPages(), .unitPages = kvLayout.windowUnitPages()};
    auto cache = std::make_unique<engine::Cache>(*kvPool, kvTier.get(), disk.budget, spillPolicy, windowPolicy);
    cache->sparseHistory(config.cacheHistorySpacingTokens);
    if (DiskSpace *space = disk.space.get())
      cache->setDiskMeasure([space] { space->measure(); }, [space] { return space->fullReportWaits(); });
    if (!disk.budget && diskQuotaBytes)
      cache->setDiskOff(disk.offReason.empty() ? diskOffReason : disk.offReason);
    // A lane's first conversion at the memory wall lands there. No claim and no idle release takes it.
    if (spill.enabled)
      if (const metal::AllocationResult runway = kvPool->fillRunway(kv::PageForm::Index); !runway)
        throw metal::MetalAllocationError("the KV pool's Index runway was refused", runway.failure);
    MemoryLedger &ledger = memoryGovernor->ledger();
    ledger.addAccount("kv", [pages = kvPages.get()] { return pages->actualAllocatedBytes(); });
    ledger.addAccount("states", [states = stateStorage.get()] { return states->actualAllocatedBytes(); });
    std::unique_ptr<model::KvBlockCache> blockCache;
    std::unique_ptr<model::KvHistoryStream> historyStream;
    if (spill.enabled) {
      blockCache = std::make_unique<model::KvBlockCache>(
          *backend, memoryGovernor->allocationAdmission(), kvLayout, budget.kvExtentPages,
          model::KvBlockCacheOptions{.shape = *config.model.capabilities.sparseKv,
                                     .targetBytes = spill.hotTargetBytes,
                                     .readers = readers,
                                     .format = kvFormat,
                                     .lanes = budget.maximumBatchWidth});
      historyStream = std::make_unique<model::KvHistoryStream>(
          *backend, memoryGovernor->allocationAdmission(), kvLayout, budget.kvExtentPages, readers, kvFormat,
          spill.stagingBuffers);
    }

    if (stateStorage->actualAllocatedBytes() != 0) {
      throw std::runtime_error("lane state was allocated eagerly");
    }
    metal::MetalMemoryStats memory = backend->memoryStats();
    if (!backend->healthy()) {
      throw std::runtime_error(
          "Metal backend became unhealthy during resource allocation: " +
          backend->unhealthyReason());
    }
    if (memory.allocatedBytes > budget.hardBudgetBytes ||
        memory.deviceCurrentAllocatedBytes > budget.hardBudgetBytes) {
      throw std::runtime_error(
          "base Metal allocation exceeds immutable hard budget");
    }

    auto result = std::unique_ptr<RuntimeResources>(new RuntimeResources(
        std::move(disk.persistent), std::move(backend), std::move(readers), std::move(loaded),
        std::move(operators), std::move(memoryPlan), std::move(cacheIdentity),
        std::move(memoryGovernor), startClaim, std::move(startScope), std::move(kvPages), std::move(stateStorage),
        std::move(kvTier), std::move(disk.space), std::move(kvPool), std::move(cache),
        std::move(aneFfn), config.kvFormat, config.buildId, config.cancelled, std::move(blockCache),
        std::move(historyStream), config.kvSpillAlways, config.verifyRows));
    result->adoptPersistentCache();
    return result;
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation,
                                error.what(),
                                memoryPlan.breakdown().describe(),
                                resourceAllocationFailure(error.failure()));
  } catch (const metal::MetalBackendError &error) {
    // A command before any warmup: the Neural Engine split's setup and calibration.
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation, error,
                                memoryPlan.breakdown().describe());
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation,
                                error.what(),
                                memoryPlan.breakdown().describe());
  }
}

RuntimeResources::~RuntimeResources() {
  stopProbation();
  if (persistentCache_.directory) {
    for (const auto &file : persistentCache_.kv)
      file->seal();
    persistentCache_.states->seal();
  }
}

void RuntimeResources::adoptPersistentCache() {
  if (!persistentCache_.directory)
    return;
  CacheDirectory &directory = *persistentCache_.directory;
  if (!directory.coldReason().empty())
    logLine("Persistent cache emptied: ", directory.coldReason(), ".");
  std::vector<PersistedKv> blocks;
  for (size_t index = 0; index < persistentCache_.kv.size(); ++index) {
    const kv::Component part = kv::kAllComponents[index];
    for (const model::SlotRecord &record : persistentCache_.kv[index]->records())
      blocks.push_back({record.label,
                        [this, record, part](std::shared_ptr<KvDiskSlot> into) {
                          return kvTier_->adopt(record, part, std::move(into));
                        },
                        part});
  }
  // Counts the points past the end of a file cut short, too; finishAdoption() lets go of the records.
  const std::optional<model::SlotFile::CutShort> &statesCut = persistentCache_.states->cutShort();
  const size_t points = persistentCache_.states->records().size() + (statesCut ? statesCut->cut : 0);
  std::vector<PersistedState> states;
  for (const model::SlotRecord &record : persistentCache_.states->records())
    states.push_back({record.label, [this, record](uint32_t tokens) {
                        return stateStorage_->adopt(record, tokens);
                      }});
  const CacheAdoption adoption = cache_->adopt(std::move(blocks), std::move(states));
  for (const auto &file : persistentCache_.kv)
    file->finishAdoption();
  persistentCache_.states->finishAdoption();
  logLine("Persistent cache ", directory.path().string(), ": took back ", adoption.states,
          " restore points over ", adoption.blocks, " KV blocks (", adoption.bytes / kMiB,
          " MiB); left ", adoption.dropped, " copies behind.",
          directory.uncleanExit() ? " The last process did not stop cleanly." : "");
  std::vector<const model::SlotFile *> files{persistentCache_.states.get()};
  for (const auto &file : persistentCache_.kv)
    files.push_back(file.get());
  for (const model::SlotFile *file : files)
    if (const std::optional<model::SlotFile::CutShort> &cut = file->cutShort())
      logLine("Persistent cache file ", cut->path, " is cut short: it ends at ", cut->fileBytes / kMiB,
              " MiB, and its records reach ", cut->reachBytes / kMiB, " MiB; ", cut->cut, " of its ", cut->records,
              " copies lay past its end and were left behind. The start took back ", adoption.states, " of the ",
              points, " restore points the records describe; requests recompute what the others held.");
}

void RuntimeResources::beginServing() {
  startScope_.reset();
  memoryGovernor_->ledger().close(startClaim_);
  CacheDirectory *directory = persistentCache_.directory.get();
  if (!directory)
    return;
  try {
    directory->beginServing();
  } catch (const std::exception &error) {
    logLine("Persistent cache cannot mark this process serving (", error.what(),
            "); the next start will not know how it ended.");
    return;
  }
  probation_ = std::thread([this, directory] {
    std::unique_lock lock(probationMutex_);
    if (probationWake_.wait_until(lock, AwakeClock::now() + kProbation,
                                  [this] { return probationStopped_; }))
      return;
    try {
      directory->endProbation();
    } catch (const std::exception &error) {
      logLine("Persistent cache probation did not end (", error.what(), ").");
    }
  });
}

void RuntimeResources::engineFailed() noexcept {
  CacheDirectory *directory = persistentCache_.directory.get();
  if (!directory)
    return;
  stopProbation();
  try {
    directory->engineFailed();
  } catch (const std::exception &error) {
    logLine("Persistent cache cannot record the engine's failure (", error.what(), ").");
  }
}

void RuntimeResources::stopProbation() noexcept {
  {
    std::lock_guard lock(probationMutex_);
    probationStopped_ = true;
  }
  probationWake_.notify_all();
  if (probation_.joinable())
    probation_.join();
}

bool RuntimeResources::closePersistentCache() {
  if (!persistentCache_.directory)
    return true;
  stopProbation();
  // A freed slot's punch clears its record, so each file runs it first. Nothing starts past kDrain.
  const auto drainEnd = AwakeClock::now() + supervision::kDrain;
  cache_->closePersistentTier(drainEnd);
  std::vector<std::shared_ptr<model::SlotFile::Operation>> kv;
  for (const auto &file : persistentCache_.kv) {
    file->seal(drainEnd);
    kv.push_back(file->synchronize({}));
  }
  const auto states = persistentCache_.states->synchronize({});
  bool kvSynchronized = true;
  for (const auto &operation : kv)
    kvSynchronized = operation->wait() && kvSynchronized;
  if (!states->wait() || !kvSynchronized)
    return false;
  try {
    persistentCache_.directory->close();
  } catch (const std::exception &) {
    return false;
  }
  return true;
}

model::RuntimeContext RuntimeResources::modelContext() {
  const std::string key =
      model::stepCostsKey(model_, *kvPages_, *stateStorage_, operators_, *backend_, cacheIdentity_.buildId);
  return {*backend_, model_, *kvPages_, *stateStorage_, operators_, aneFfn_.get(), blockCache_.get(),
          historyStream_.get(), verifyRows_, [key](uint32_t lanes) { return ane::recall(key + std::to_string(lanes)); },
          [key](uint32_t lanes, std::string_view line) { ane::remember(key + std::to_string(lanes), line); },
          [key](uint32_t lanes) { ane::forget(key + std::to_string(lanes)); },
          memoryPlan_.breakdown().maximumBatchWidth, memoryPlan_.model().footprint.runtime.shardedSelection,
          memoryPlan_.model().footprint.runtime.loneRows,
          [this](uint64_t bytes) { memoryGovernor_->fund(bytes); }};
}

EngineSpillConfig RuntimeResources::spillConfig() const noexcept {
  const KvSpillPlan &spill = memoryPlan_.breakdown().kvSpill;
  return {.capable = spill.enabled,
          .always = spillAlways_,
          .denseTokens = spill.densePages * kv::kPageTokens,
          .geometry = memoryPlan_.spillGeometry()};
}

std::optional<KvSpillSnapshot> RuntimeResources::kvSpillSnapshot() const {
  if (!memoryPlan_.breakdown().kvSpill.enabled)
    return std::nullopt;
  return cache_->spillSnapshot();
}

std::optional<model::KvBlockCacheStats> RuntimeResources::kvBlockCacheStats() const {
  if (blockCache_) return blockCache_->stats();
  return std::nullopt;
}

std::optional<model::KvHistoryStreamStats> RuntimeResources::kvHistoryStreamStats() const {
  if (historyStream_) return historyStream_->stats();
  return std::nullopt;
}

std::optional<model::SparseRowStats> RuntimeResources::streamedTableStats() const {
  if (const model::SparseRowStore *table = model_.streamedTable()) return table->stats();
  return std::nullopt;
}

std::optional<model::ExpertStoreStats> RuntimeResources::streamedExpertStats() const {
  if (const model::ExpertStore *experts = model_.expertStore()) return experts->stats();
  return std::nullopt;
}

AneFfnSnapshot RuntimeResources::aneFfnSnapshot() const {
  if (!aneFfn_)
    return {.reason = aneFfnOutcome_.reason};
  const bool stopped = aneFfn_->retired();
  const ops::AneFfn::Served &served = aneFfn_->served();
  return {stopped ? AneFfnSnapshot::State::Stopped : AneFfnSnapshot::State::Split,
          stopped ? aneFfn_->reason() : aneFfnOutcome_.reason,
          aneFfnShare(),
          aneFfn_->minimumRows(),
          served.commands,
          served.evaluations,
          served.milliseconds};
}

ActualMemoryReport RuntimeResources::actualMemoryReport(
    const model::ModelMemoryActual &modelMemory) const {
  ActualMemoryReport report;
  report.targetWeightsBytes = model_.targetActualAllocatedBytes();
  report.draftWeightsBytes = model_.draft.actualAllocatedBytes;
  report.visionWeightsBytes = model_.vision.actualAllocatedBytes - model_.unheldVisionBytes();
  report.stateAllocatedBytes = modelMemory.stateActualAllocatedBytes;
  report.sharedPrefillBytes = modelMemory.sharedPrefillActualAllocatedBytes;
  report.sharedDecodeBytes = modelMemory.sharedDecodeActualAllocatedBytes;
  if (kvPool_->allocatedBytes() != kvPages_->actualAllocatedBytes()) {
    throw std::logic_error("the KV pool and its storage disagree on allocated extents");
  }
  report.kvAllocatedBytes = kvPool_->allocatedBytes();
  if (blockCache_) {
    const model::KvBlockCacheStats hot = blockCache_->stats();
    report.spilledKvHotBytes = hot.bytes;
    report.spilledKvTableBytes += hot.tableBytes;
  }
  if (historyStream_) {
    const model::KvHistoryStreamStats staging = historyStream_->stats();
    report.spilledKvStagingBytes = staging.stagingBytes;
    report.spilledKvTableBytes += staging.tableBytes;
  }
  report.stateStagingBytes = modelMemory.stateStagingBytes;
  report.aneFfnBytes = aneFfn_ ? aneFfn_->allocatedBytes() : 0;
  if (const auto table = streamedTableStats()) report.streamedTableBytes = table->cacheBytes;
  // An optional warmup may end with a rolled-back allocation and no command after it, so refresh the counts.
  metal::MetalMemoryStats memory = backend_->refreshMemoryStats();
  report.backendAllocatedBytes = memory.allocatedBytes;
  report.deviceCurrentAllocatedBytes = memory.deviceCurrentAllocatedBytes;
  report.devicePeakAllocatedBytes = memory.devicePeakAllocatedBytes;
  // Keeps the peak of a warmup whose partial allocation was rolled back.
  report.backendPeakAllocatedBytes = memory.peakAllocatedBytes;
  return report;
}

AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                        const ops::ExecutionPlans &operators, kv::Format format, std::string_view buildId,
                        AneFfnTiming timing) {
  auto layers = std::make_shared<const std::vector<ops::SwiGluProjections>>(model::aneFfnLayers(loaded));
  AneFfnModel model;
  model.dense = !layers->empty();
  if (!model.dense) return model;
  if (const char *reason = ops::AneFfn::unsupported(*layers)) {
    model.unsupported = reason;
    return model;
  }
  model.unavailable = [] { return ane::unavailable(); };
  model.units = ops::AneFfn::units(*layers);
  model.layers = static_cast<uint32_t>(layers->size());
  const ops::AneFfn::End end =
      std::visit([](const auto &layout) { return layout.ffnEndsOnResidual; }, loaded.descriptor.target)
          ? ops::AneFfn::End::Residual
          : ops::AneFfn::End::PostNorm;
  model.plannedBytes = [layers, end](uint32_t aneUnits) {
    // Commands of one step alone hold twice the rows a step, of one step's surfaces.
    return std::max(ops::AneFfn::plannedBytes(*layers, {aneUnits, aneUnits}, end),
                    ops::AneFfn::plannedBytes(*layers, {aneUnits, 0}, end));
  };
  model.longCommandBytes = ops::AneFfn::plannedBytes(*layers, {1, 1}, end, SPLASH_PREFILL_LONE_ROWS) -
                           ops::AneFfn::plannedBytes(*layers, {1, 1}, end);
  const auto on = [&backend, &loaded, &operators, format, buffers = timing.buffers](const AneFfnTiming::Use &use) {
    if (buffers)
      buffers(use);
    else
      model::withPrefillArena(backend, loaded, operators, format, use);
  };
  const ops::Linear &linear = operators.linear();
  const std::function<bool()> cancelled = timing.cancelled;
  const auto measured = [&backend, &linear, layers, cancelled, on](const auto &measure) {
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      ops::ane_ffn::Measurement measurement(backend, linear, *layers, ffn, hidden, cancelled);
      measure(measurement);
    });
  };
  model.time = [measured](uint32_t most) {
    ops::ane_ffn::Timings timings;
    measured([&](ops::ane_ffn::Measurement &measurement) { timings = measurement.timeWithin(most); });
    return timings;
  };
  model.timeAt = [measured](uint32_t aneUnits) {
    ops::ane_ffn::Timing timing;
    measured([&](ops::ane_ffn::Measurement &measurement) { timing = measurement.time(aneUnits); });
    return timing;
  };
  model.prepare = [&backend, &linear, layers, cancelled, on, end](ops::AneFfn::Shares shares, ops::AneFfn::Rows rows,
                                                                  bool timeChunks) {
    AneFfnPrepared prepared;
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      // Timed on a split of its own before this one is made, so that no two splits are held at once.
      if (timeChunks)
        prepared.chunks =
            ops::ane_ffn::Measurement(backend, linear, *layers, ffn, hidden, cancelled).chunks(shares, rows.most);
      prepared.split =
          std::make_unique<ops::AneFfn>(backend, linear, *layers, shares, rows, cancelled, std::nullopt, end);
      prepared.error = prepared.split->verify(*layers, ffn, hidden);
    });
    return prepared;
  };
  const std::string key = ops::AneFfn::calibrationKey(*layers, linear) + " device " +
                          backend.capabilities().deviceName + " macos " +
                          [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String + " build " +
                          std::string(buildId) + " most ";
  model.recall = [key](uint32_t maxAneUnits) -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key + std::to_string(maxAneUnits));
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key + std::to_string(maxAneUnits), calibration.text());
  };
  model.healthy = [&backend] { return backend.healthy(); };
  return model;
}

} // namespace splash::engine
