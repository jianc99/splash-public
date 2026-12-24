#pragma once

// Sizes the stores of streamed weights before the model loads. EngineMemoryPlan then starts from what was loaded.

#include "engine/MemoryPlan.hpp"
#include "model/ExpertChunkLayout.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace splash::engine {

struct StreamedMemoryInputs final {
  uint64_t hardBudgetBytes = 0;
  // All that the plan holds besides streamed parts, arenas, lane state and KV.
  uint64_t fixedBytes = 0;
  // By what streams, [experts][table]. Streaming only makes the arenas larger.
  std::array<std::array<uint64_t, 2>, 2> arenaBytes{};
  // The same for a runtime whose K/V spills; never less than arenaBytes.
  std::array<std::array<uint64_t, 2>, 2> spillArenaBytes{};
  uint64_t laneStateBytes = 0;
  kv::Layout kvLayout;
  // Zero in requestedContextTokens: automatic. Zero in relaunchContextTokens: a first start.
  uint32_t windowTokens = 0;
  uint32_t requestedContextTokens = 0;
  uint32_t relaunchContextTokens = 0;
  StreamedPart experts;
  StreamedPart table;
  // The most an automatic table's row cache takes.
  uint64_t tableShareBytes = 0;
  // The hot block cache's target, never below its floor; none: at its floor.
  std::optional<uint64_t> hotCacheBytes;
  // Only a block-sparse target has one.
  std::optional<model::SparseKvShape> sparseKv;
  // The SSD cache; activeLimitBytes is what the KV of running requests may take of it.
  bool tierWritable = false;
  uint64_t kvSlotBytes = 0;
  uint64_t stateSlotBytes = 0;
  uint64_t activeLimitBytes = 0;
  // In memory.
  uint64_t cachedStateBytes = 0;
  // The pages of a prefill group's rows.
  uint32_t groupPages = 0;
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
};

// Zero for a part that loads whole or that the model does not have. The expert store starts at its floor, or where that
// is zero at kExpertFloorShare of expertBytes, and may grow to expertCapBytes, which holds the idle spill floors too.
struct StreamedMemoryPlan final {
  uint64_t expertBytes = 0;
  uint64_t expertFloorBytes = 0;
  uint64_t expertCapBytes = 0;
  uint64_t tableBytes = 0;
  // Kept from the K/V capacity for cached states.
  uint64_t cachedStatesBytes = 0;
  KvSpillPlan spill{};
};

struct StreamedMemoryResult final {
  std::optional<StreamedMemoryPlan> plan;
  // Why nothing was planned.
  std::string error;
  // Set when the floors exceed the budget.
  uint64_t requiredBytes = 0;
};

// The floors come first, then the KV of a minimum context, then the experts and last the table. The result follows from
// the engine's limit alone, never from the host. Refuses sizes that do not fit.
[[nodiscard]] StreamedMemoryResult planStreamedMemory(const StreamedMemoryInputs &inputs);

} // namespace splash::engine
