#pragma once

#include "engine/Cache.hpp"
#include "engine/CacheRecency.hpp"

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <unordered_set>
#include <vector>

namespace splash::engine {

struct WriteBehindSnapshot final {
  // Points not yet copied, including the one being written.
  uint32_t waiting = 0;
  // Points whose copies are all on disk.
  uint64_t durable = 0;
  // Points gone or superseded before they fell due.
  uint64_t unneeded = 0;
  uint64_t refused = 0;
};

// Copies restore points to the disk tier while they are still in RAM, so that a reclaim can free their memory at once
// and a persistent tier's next process can take them back. Copies one point at a time, in publication order.
class WriteBehind final {
public:
  // A temporary tier's points wait this long, so that one its conversation soon goes on from costs no write.
  static constexpr double kDelayMilliseconds = 10'000.0;
  // A shorter point is recomputed faster than its state is written.
  static constexpr uint32_t kMinimumTokens = 2048;

  explicit WriteBehind(Cache &cache);
  WriteBehind(const WriteBehind &) = delete;
  WriteBehind &operator=(const WriteBehind &) = delete;

  // A point published or reused at this block. `head`: a prompt's head, which a persistent tier copies even after its
  // conversation has gone on, as new ones start there.
  void published(uint64_t block, uint32_t tokens, double now, bool head = false);
  // Copies the points that are due, unless a claim waits; a temporary tier copies only for `demandBytes` that reclaims
  // cannot free at once. True when a point was settled.
  [[nodiscard]] bool run(double now, uint64_t demandBytes, bool claimWaiting);
  // Call at a clean stop: copies every waiting point of a persistent tier; true once none is left. A temporary tier's
  // copies end with the process, so there it returns true at once.
  [[nodiscard]] bool flush();
  // When run() next has work that no landing write will wake it for.
  [[nodiscard]] std::optional<double> nextWakeup() const;
  [[nodiscard]] WriteBehindSnapshot snapshot() const noexcept;

private:
  struct Point final {
    uint64_t block = 0;
    double due = 0.0;
    // The chain's deepest point on disk when last looked up, and the chain it stands on.
    uint64_t base = 0;
    std::vector<uint64_t> chain;
    bool head = false;
  };
  // A persistent tier's point falls due kMinimumTokens past the deepest point a restart would take back.
  [[nodiscard]] bool fallsDue(Point &point) const;
  // Counts a settled point; false while it is still in progress.
  bool settle(uint64_t block, PersistStatus status);
  static constexpr double kNever = std::numeric_limits<double>::infinity();
  // A temporary tier's point whose request has not ended.
  [[nodiscard]] bool inUse(uint64_t block) const noexcept;

  Cache &cache_;
  std::deque<Point> waiting_;
  std::unordered_set<uint64_t> queued_;
  // Maps the cache's recency order to the engine's clock.
  RecencyTimeline uses_;
  // Why the last step stopped early. Stalled: a transfer must land first, or the write budget is spent.
  enum class Stop : uint8_t { None, ClaimWaiting, Covered, Stalled };
  Stop stopped_ = Stop::None;
  // Always true on a persistent tier, else whether the last run had demand.
  bool copying_;
  WriteBehindSnapshot counters_;
};

} // namespace splash::engine
