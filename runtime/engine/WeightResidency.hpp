#pragma once

#include "metal/Allocation.hpp"
#include "model/WeightMemory.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>

namespace splash::engine {

struct WeightsSnapshot {
  // Infinite when only a release request frees the weights.
  double idleReleaseSeconds = 0.0;
  // Until the restore has written the last image back.
  bool released = false;
  bool restoring = false;
  uint64_t restores = 0;
  // Restores given up for want of memory, whose requests failed retryably.
  uint64_t restoreFailures = 0;
};

struct WeightResidencyConfig final {
  model::WeightMemory *weights = nullptr;
  metal::AllocationAdmission admit;
  double idleReleaseMilliseconds = std::numeric_limits<double>::infinity();
};

// The weights' release and restore. A restore takes back a part per call, so
// the engine answers frames in between.
class WeightResidency final {
public:
  // Throws std::invalid_argument for an incomplete config.
  explicit WeightResidency(WeightResidencyConfig config);
  [[nodiscard]] bool held() const noexcept;
  [[nodiscard]] bool restoring() const noexcept { return restoringSince_.has_value(); }
  [[nodiscard]] bool writing() const noexcept { return config_.weights->writing(); }
  // The notifier runs on a part's thread as its write ends.
  void setCompletionNotifier(const std::function<void()> &notifier) {
    config_.weights->setCompletionNotifier(notifier);
  }
  struct Step final {
    enum class Kind : uint8_t { Progress, Restored, Refused } kind;
    metal::AllocationFailure failure = metal::AllocationFailure::None;
  };
  // Requires !writing(). Progress: parts remain or are still being written;
  // Refused: the part stays released, those before it stay back.
  [[nodiscard]] Step restore(double nowMilliseconds);
  void waiterFailed() noexcept;
  // Gives back the parts restored so far; the next restore starts over.
  void abandon();
  // idleOnly releases only after idleReleaseMilliseconds without a request;
  // true when it released.
  [[nodiscard]] bool release(double nowMilliseconds, bool engineIdle, bool idleOnly);
  void idleFrom(double nowMilliseconds) noexcept;
  [[nodiscard]] WeightsSnapshot snapshot() const noexcept;

private:
  WeightResidencyConfig config_;
  double idleSince_ = 0.0;
  std::optional<double> restoringSince_;
  // Since the first refusal after the last part that came back.
  std::optional<double> refusedSince_;
  bool waiterFailed_ = false;
  uint64_t restores_ = 0, failures_ = 0;
};

} // namespace splash::engine
