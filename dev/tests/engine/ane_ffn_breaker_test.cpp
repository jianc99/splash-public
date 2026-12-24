// When the Neural Engine split pauses and stops for losing to the GPU alone (ops/AneFfnCalibration.cpp).

#include "TestChecks.hpp"
#include "ops/AneFfnCalibration.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using namespace splash::ops::ane_ffn;
using splash::AwakeClock;
using splash::test::require;
using std::chrono::minutes;
using std::chrono::seconds;
using Verdict = Pause::Verdict;

// Milliseconds a layer of the GPU alone by rows, and of the rest of the layer, as an M5 Pro and an M6 timed them.
const Breaker kM5Pro({{{512, 6.06275}, {2048, 23.5735625}}}, 13.4039438);
const Breaker kM6({{{512, 16.3128333}, {2048, 63.4825522}}}, 32.7093027);
// The 27B's last layer runs on the GPU alone.
constexpr uint32_t kLayers = 63;

// A command loses when its evaluations take as long as the GPU alone takes its layers.
void testCommands() {
  for (const double milliseconds : {2330.0, 3341.1, 4133.1, 20060.3, 29472.2})
    require(!kM5Pro.judge(2048, kLayers, true, milliseconds).empty(),
            std::to_string(milliseconds) + " ms of the Neural Engine over a command did not lose on its own");
  require(kM5Pro.judge(2048, kLayers, true, 4133.1) ==
              "losing to the GPU alone (41.8 ms on the Neural Engine per 2048-row layer against 23.6 ms on the GPU "
              "alone)",
          "a losing command's reason is not the Neural Engine's time against the GPU alone's");
  for (const double milliseconds : {1545.0, 1565.8, 2329.0})
    require(kM5Pro.judge(2048, kLayers, true, milliseconds).empty(),
            std::to_string(milliseconds) + " ms of the Neural Engine over a command lost to the GPU alone");
}

// A loss pauses the split; the first split command after the pause probes: a win resumes it, a loss stops it.
void testPause() {
  const AwakeClock::time_point start = AwakeClock::now();
  const auto at = [&](AwakeClock::duration since) { return start + since; };
  Pause pause;
  require(pause.finished(at(seconds(0)), true, false) == Verdict::Kept && !pause.paused(),
          "a command that won paused the split");
  require(pause.finished(at(seconds(10)), true, true) == Verdict::Paused && pause.paused() &&
              pause.until() == at(seconds(10) + minutes(5)),
          "a command that lost did not pause the split for five minutes");
  for (const AwakeClock::duration since : {minutes(1), minutes(5)})
    require(pause.finished(at(since), false, false) == Verdict::Kept && pause.paused(),
            "a command on the GPU alone ended the pause before its end");
  require(pause.finished(at(seconds(10) + minutes(5)), false, false) == Verdict::Kept && !pause.paused(),
          "the first command to finish at the pause's end did not end it");
  require(pause.finished(at(minutes(6)), true, false) == Verdict::Kept && !pause.paused(),
          "a probe that won did not resume the split");
  require(pause.finished(at(minutes(30)), true, true) == Verdict::Paused && pause.until() == at(minutes(35)),
          "a loss after a probe that won did not pause the split for five minutes again");
  require(pause.finished(at(minutes(36)), false, false) == Verdict::Kept && !pause.paused() &&
              pause.finished(at(minutes(37)), false, false) == Verdict::Kept,
          "commands on the GPU alone after the pause's end changed the split");
  require(pause.finished(at(minutes(38)), true, true) == Verdict::Stopped, "a probe that lost did not stop the split");

  // A pause after a probe that won is never longer than the first.
  Pause days;
  AwakeClock::duration since = seconds(0);
  for (int loss = 0; loss < 100; ++loss, since += std::chrono::hours(1))
    require(days.finished(at(since), true, true) == Verdict::Paused && days.until() == at(since + minutes(5)) &&
                days.finished(at(since + minutes(5)), false, false) == Verdict::Kept &&
                days.finished(at(since + minutes(6)), true, false) == Verdict::Kept,
            "a pause after " + std::to_string(loss) + " others was not five minutes");
}

// The slowest command each Mac's healthy split ran in minutes of prefill does not trip, nor one 5.3% slower.
void testWarm() {
  struct Command {
    const char *mac;
    const Breaker &breaker;
    uint32_t rows;
    bool pipelined;
    double milliseconds;
  };
  const Command slowest[] = {{"the M5 Pro's two steps", kM5Pro, 2048, true, 1565.8},
                             {"the M5 Pro's two steps, a slow half minute", kM5Pro, 2048, true, 1841.1},
                             {"the M5 Pro's one step at its least rows", kM5Pro, 640, false, 387.6},
                             {"the M5 Pro's hottest one step", kM5Pro, 2048, false, kLayers * 21.2},
                             {"the M6's two steps", kM6, 2048, true, 2499.0}};
  Pause pause;
  AwakeClock::time_point now = AwakeClock::now();
  for (const Command &command : slowest)
    for (const double slower : {1.0, 1.053}) {
      const std::string losing =
          command.breaker.judge(command.rows, kLayers, command.pipelined, slower * command.milliseconds);
      now += seconds(3);
      require(losing.empty() && pause.finished(now, true, false) == Verdict::Kept,
              std::string(command.mac) + ", warm, tripped the breaker: " + losing);
    }
}

// Late: the longest evaluation took half or more of a stall's excess over the median, else the GPU was.
void testLate() {
  require(late(1.52, 0.017, 1.51) == Late::NeuralEngine, "a late evaluation's buffer did not name the Neural Engine");
  require(late(1.83, 0.017, 0.040) == Late::Gpu && late(13.6, 0.017, 0.0124) == Late::Gpu,
          "a buffer whose evaluations were on time did not name the GPU");
  require(!late(0.9, 0.017, 0.9) && !late(1.9, 0.2, 0.7) && !late(0.0, 0.0, 0.0),
          "a buffer under 1 s or under ten times the median stalled");
}

// Shared: the GPU took three times as long as the GPU alone takes the command's layers.
void testShared() {
  const double twoSteps = *kM5Pro.alone(2048, kLayers, true), oneStep = *kM5Pro.alone(640, kLayers, false);
  require(!shared(2906.0, 0.0, twoSteps) && !shared(641.0, 0.0, oneStep),
          "a command of minutes of cold prompts shared the GPU");
  require(shared(25187.0, 0.0, twoSteps) && shared(10194.0, 0.0, oneStep),
          "a command beside another process's work did not share the GPU");
  require(shared(3.0 * twoSteps, 0.0, twoSteps) && !shared(2.99 * twoSteps, 0.0, twoSteps) &&
              !Breaker().alone(2048, kLayers, true),
          "the line was not three times the GPU alone's, or a breaker never given the GPU alone had a time for it");
  require(!shared(2906.0 + 8000.0, 8000.0, twoSteps) && shared(25187.0 + 8000.0, 8000.0, twoSteps),
          "a command's image encodes counted in the line, or hid another process's work");
}

} // namespace

int main() {
  try {
    testCommands();
    testPause();
    testWarm();
    testLate();
    testShared();
    std::cout << "ane ffn breaker tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "ane ffn breaker tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
