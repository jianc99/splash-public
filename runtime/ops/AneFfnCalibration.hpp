#pragma once

#include "AwakeClock.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Decides from timings how the prefill FFN's Neural Engine split runs; nothing here touches Metal or the ANE.
namespace splash::ops::ane_ffn {

// A full chunk's milliseconds a layer at `share`: the GPU's part, the split layer, and the GPU alone right before it.
struct Timing final {
  double share = 0.0, gpu = 0.0, split = 0.0, alone = 0.0;
};
// `highHalf` is the high share's evaluation of half a chunk's rows, `mixer` the rest of the GPU alone's layer.
struct Timings final {
  Timing low, high;
  double gpuAlone = 0.0, highHalf = 0.0, mixer = 0.0;
};

// In the order time() reads them; `split` returns the layer less `standIn`, `evaluation` the Neural Engine's own time.
struct Readers final {
  std::function<void(uint32_t aneUnits, bool half)> load;
  std::function<double()> gpuPart;
  std::function<double(uint32_t rows)> alone;
  std::function<double(uint32_t rows, double standIn)> split;
  std::function<double(uint32_t rows)> evaluation;
};
// Times the split at the two unit counts nearest its shares, the high one at most `limited`; `rows` are a full chunk's.
// The GPU's pace moves as the ANE's programs compile, so the GPU alone is read right before each split layer.
[[nodiscard]] Timings time(uint32_t units, uint32_t rows, const Readers &read, uint32_t limited);
// The same of a split of `aneUnits` alone.
[[nodiscard]] Timing time(uint32_t aneUnits, uint32_t units, uint32_t rows, const Readers &read);

// Throws unless `milliseconds` is finite and positive.
[[nodiscard]] double usable(double milliseconds);

// From one to all but one of `units`; throws for a share outside (0, 1) or fewer than two units.
[[nodiscard]] uint32_t nearestUnits(double share, uint32_t units);

struct Line final {
  double at0 = 0.0, slope = 0.0;
  [[nodiscard]] double operator()(double share) const noexcept { return at0 + slope * share; }
};
// One step at share s takes max(A(s), G(s) + u A(s)), u A(s) being the bandwidth the ANE takes from the GPU;
// two pipelined steps take max(H(s), M + G(s) + u H(s)), H the ANE's two halves and M the mixer.
struct Model final {
  Line gpu, ane, halves;
  double u = 0.0, mixer = 0.0;
  [[nodiscard]] double operator()(double share) const noexcept;
};
// Throws unless the low share is the lower.
[[nodiscard]] Model fit(const Timing &low, const Timing &high);
// `oneStep` as two steps; throws for a negative mixer.
[[nodiscard]] Model twoSteps(Model oneStep, const Timings &timings);
// Fits u to `split`, a layer timed at `share`, where the GPU's part takes the longer there.
[[nodiscard]] Model refit(Model model, double share, double split);

// The ANE's channel units at which T is least; none if the model predicts no gain worth the split.
[[nodiscard]] std::optional<uint32_t> choose(const Model &model, double gpuAlone, uint32_t units,
                                             uint32_t maxAneUnits);

// A chunk's FFN layer in milliseconds; the split's functions run from the most rows down.
struct ChunkTimings final {
  struct Gpu final {
    uint32_t rows = 0;
    double milliseconds = 0.0;
  };
  // `edge` is the layer at `least` rows, timed where the split of `rows` does not gain there.
  struct Edge final {
    double split = 0.0, alone = 0.0;
  };
  struct Function final {
    uint32_t least = 0, rows = 0;
    double split = 0.0;
    std::optional<Edge> edge{};
  };
  std::array<Gpu, 2> gpu{};
  std::vector<Function> functions;
};
// The GPU alone's milliseconds by a chunk's rows: the line through its two timings.
[[nodiscard]] Line gpuAlone(const std::array<ChunkTimings::Gpu, 2> &gpu);
// The least rows from which chunks split: those that gain the most in all, none slower beyond the timings' noise.
[[nodiscard]] std::optional<uint32_t> minimumRows(const ChunkTimings &timings);
// Whether `candidate` splits every chunk `incumbent` does, none slower beyond the timings' noise.
[[nodiscard]] bool slowerNowhere(const ChunkTimings &candidate, const ChunkTimings &incumbent);

// The split a calibration found, which later starts take again; units of zero where one or two steps do not gain.
// `refusals` counts starts in a row whose split the Neural Engine refused; kRefusals leave the GPU alone.
struct Calibration final {
  static constexpr uint32_t kRefusals = 2;
  uint32_t aneUnits = 0, minimumRows = 0;
  std::array<ChunkTimings::Gpu, 2> gpu{};
  uint32_t refusals = 0;
  uint32_t twoStepUnits = 0;
  double mixer = 0.0;

  [[nodiscard]] static std::string nextStart(const std::optional<Calibration> &record);
  [[nodiscard]] std::string withoutSplit() const;
  // One line of text, and back; none for text that is not such a line.
  [[nodiscard]] std::string text() const;
  [[nodiscard]] static std::optional<Calibration> parse(std::string_view text);
};
// The record once the Neural Engine refused a split: `kept` with the refusal counted, and no split at kRefusals.
[[nodiscard]] Calibration refused(const std::optional<Calibration> &recalled, Calibration kept = {});

// Tells when a split that serves loses to the GPU alone.
class Breaker final {
public:
  // Never trips: for a split whose GPU alone was not timed.
  Breaker() = default;
  // `gpu` at the least and the most rows; throws unless rows ascend and times are usable.
  explicit Breaker(const std::array<ChunkTimings::Gpu, 2> &gpu, double mixer);

  // The GPU alone's milliseconds over a command's layers; none for a breaker that never trips.
  [[nodiscard]] std::optional<double> alone(uint32_t rows, uint32_t layers, bool pipelined) const;
  // Why the split lost on a command that took the Neural Engine `milliseconds`; empty otherwise.
  [[nodiscard]] std::string judge(uint32_t rows, uint32_t layers, bool pipelined, double milliseconds) const;
  // The layers a split command starts with on the GPU alone, while a Neural Engine powered off after `idle` wakes.
  [[nodiscard]] uint32_t lead(uint32_t rows, AwakeClock::duration idle) const;

private:
  std::optional<Line> gpu_;
  double mixer_ = 0.0;
  uint32_t mostRows_ = 0;
};

// A loss pauses the split for kLength; the next split command probes, and a losing probe stops it for good.
class Pause final {
public:
  enum class Verdict : uint8_t { Kept, Paused, Stopped };
  static constexpr AwakeClock::duration kLength = std::chrono::minutes(5);

  explicit Pause(AwakeClock::duration length = kLength) noexcept : length_(length) {}
  [[nodiscard]] bool paused() const noexcept { return until_.has_value(); }
  // Only while paused().
  [[nodiscard]] AwakeClock::time_point until() const { return until_.value(); }
  Verdict finished(AwakeClock::time_point now, bool split, bool losing);

private:
  std::optional<AwakeClock::time_point> until_;
  AwakeClock::duration length_;
  bool probing_ = false;
};

// Who was late where the longest buffer took over 1 s and ten times the median; none otherwise.
enum class Late : uint8_t { NeuralEngine, Gpu };
[[nodiscard]] std::optional<Late> late(double longestBuffer, double medianBuffer, double longestEvaluation) noexcept;

// Whether another process shared the GPU: its time less the image encodes was three times the GPU alone's or more.
[[nodiscard]] bool shared(double gpuMilliseconds, double encodeMilliseconds, double aloneMilliseconds) noexcept;

} // namespace splash::ops::ane_ffn
