#pragma once

#include "engine/MemoryPlan.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneFfnCalibration.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace splash::engine {

// Whether the prefill FFN's Neural Engine split may run, and the split a dev tool gives instead of calibrating one.
struct AneFfnSetting final {
  // The ANE takes the channel units nearest `share`, over chunks of `minimumRows` rows or more.
  struct Given final {
    double share = 0.0;
    uint32_t minimumRows = ops::AneFfn::kMinimumRows;
  };
  bool enabled = true;
  std::optional<Given> given;
  // Ignores this Mac's record of the split and calibrates anew.
  bool recalibrate = false;

  // Throws for least rows without a share; a share of 0 runs the GPU alone.
  [[nodiscard]] static AneFfnSetting fromGiven(std::optional<double> share, std::optional<uint32_t> minimumRows);
};

// `error` is what AneFfn::verify returned.
struct AneFfnPrepared final {
  std::unique_ptr<ops::AneFfn> split;
  ops::ane_ffn::ChunkTimings chunks;
  double error = 0.0;
};

// The model's side of the split, as functions so that a test can stand in for it.
struct AneFfnModel final {
  bool dense = false;
  // Why the split does not take the model's FFN layers; empty when it does.
  std::string unsupported;
  // Why this Mac cannot run the split; none when it can.
  std::function<std::optional<std::string>()> unavailable;
  // The channel units of the split, and its FFN layers.
  uint32_t units = 0, layers = 0;
  std::function<uint64_t(uint32_t aneUnits)> plannedBytes;
  uint64_t longCommandBytes = 0;
  std::function<ops::ane_ffn::Timings(uint32_t most)> time;
  std::function<ops::ane_ffn::Timing(uint32_t aneUnits)> timeAt;
  std::function<AneFfnPrepared(ops::AneFfn::Shares shares, ops::AneFfn::Rows rows, bool timeChunks)> prepare;
  // This Mac's calibration of the split within `maxAneUnits` units; remember() is true once it is kept.
  std::function<std::optional<ops::ane_ffn::Calibration>(uint32_t maxAneUnits)> recall;
  std::function<bool(uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration)> remember;
  std::function<bool()> healthy;
};

// The context a start asks the split to leave: the user's, or the one a relaunched engine served. 0 tokens: none.
struct RequestedContext final {
  uint32_t tokens = 0;
  bool relaunch = false;
};

// How a start's split came out and why. Pending: finishAneFfn sets it up after the runtime's first full chunk.
struct AneFfnOutcome final {
  enum class Kind : uint8_t { Off, Unsupported, Refused, NoGain, Unavailable, Split, Pending };
  Kind kind = Kind::Off;
  std::string reason;
  // The context served when none is asked for, the one the plan holds without the split, and the split's bytes in the
  // plan of the first. For a split refused a requested context, `context` is the most a split leaves.
  uint32_t context = 0, contextWithout = 0;
  uint64_t contextSplitBytes = 0;
};

struct AneFfnSnapshot {
  // Stopped: the split stopped while serving, and the GPU runs alone until the engine restarts.
  enum class State : uint8_t { Off, Split, Stopped };
  State state = State::Off;
  std::string reason;
  double share = 0.0;
  uint32_t minimumRows = 0;
  uint64_t commands = 0, evaluations = 0;
  double aneMilliseconds = 0.0;
};

// The split and its memory plan, both none without one. A Pending start's plan holds `maxAneUnits` units.
struct AneFfnStart final {
  std::unique_ptr<ops::AneFfn> split;
  std::optional<EngineMemoryPlan> plan;
  AneFfnOutcome outcome;
  uint32_t maxAneUnits = 0;
  // The most rows of a command the plan has room for.
  uint32_t commandRows = ops::AneFfn::kMaximumRows;
  std::optional<ops::ane_ffn::Calibration> calibration;
  RequestedContext requested;
};

// Plans the split's memory, and sets up a given split; any other is left Pending for finishAneFfn. A failure leaves
// the GPU alone unless cancelled or the backend stopped serving. Throws std::invalid_argument for a bad given split.
[[nodiscard]] AneFfnStart
startAneFfn(const AneFfnModel &model, const AneFfnSetting &setting, RequestedContext requested,
            const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory,
            const std::function<bool()> &cancelled);

// Sets up a Pending split from the recalled calibration, or a new one where that was taken on a busier Mac.
// `prefillMilliseconds` is the GPU time of a full chunk on the GPU alone. Fails as startAneFfn does.
struct AneFfnFinished final {
  std::unique_ptr<ops::AneFfn> split;
  AneFfnOutcome outcome;
};
[[nodiscard]] AneFfnFinished finishAneFfn(const AneFfnModel &model, const AneFfnStart &start,
                                          double prefillMilliseconds, const std::function<bool()> &cancelled);

// Whether startAneFfn would find the split refused by the memory plan; times, sets up and logs nothing.
[[nodiscard]] bool aneFfnRefused(const AneFfnModel &model, const AneFfnSetting &setting,
                                 uint32_t requestedContextTokens,
                                 const std::function<EngineMemoryPlanResult(uint64_t aneFfnBytes)> &planMemory);

} // namespace splash::engine
