// The memory ledger's rules as the engine applies them: who a claim may take memory from, what a waiting claim
// holds, and what is no claim at all.

#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "FakeElasticPool.hpp"
#include "GovernedHost.hpp"
#include "LandingUnit.hpp"
#include "MemoryPasses.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
#include "engine/Engine.hpp"
#include "engine/WriteBehind.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

using namespace splash;
using namespace splash::engine;
using splash::test::Events;
using splash::test::Executor;
using splash::test::HarnessOptions;
using splash::test::guardReleases;
using splash::test::idle;
using splash::test::LandingUnit;
using splash::test::request;
using splash::test::runUntilIdle;
using splash::test::Spilling;

namespace {

using splash::test::require;

// Whether the engine lists the request with its KV in `mode`.
bool listedAs(const Engine &engine, uint64_t id, KvMode mode) {
  for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
    if (active.id == id)
      return active.kvMode == mode;
  return false;
}

// A Foreground request of `prompt` whose two tokens each wait for a token
// mask: once its prompt has run it waits for its first, in service beside
// the lanes of a lower priority, which run meanwhile.
EngineRequest maskedForeground(uint64_t id, std::vector<uint32_t> prompt) {
  EngineRequest result = request(id, prompt);
  result.priority = RequestPriority::Foreground;
  result.constraint = ConstraintMode::TokenMask;
  result.maxNewTokens = 2;
  result.deadlineMilliseconds = 1e9;
  return result;
}

// Answers every mask the request asks for until it ends.
void answerMasks(Events &events, Engine &engine, uint64_t id, const std::function<void()> &tick) {
  const std::array<uint32_t, 1> mask{1};
  size_t answered = 0;
  for (uint32_t step = 0; step < 2000 && !events.usage.contains(id); ++step) {
    for (; answered < events.maskRequests.size(); ++answered)
      if (events.maskRequests[answered].first == id)
        engine.provideMask(id, mask, {});
    tick();
  }
  require(events.usage.contains(id), "the masked request did not finish");
}

// A claim takes nothing a higher-priority lane needs: no conversion of that lane and no pool unit while it serves;
// the lower lane gives way itself.
void testALowerPriorityClaimTakesNothingAHigherPriorityLaneNeeds() {
  {
    // The store holds four units above its floor; beside it the limit
    // leaves the KV eight extents. The two lanes start with thirteen pages
    // each; the Background lane's twentieth would take a ninth extent.
    constexpr uint64_t kUnit = 16 * 4096;
    test::EngineHarness harness(
        {.pages = 128, .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = 5 * kUnit + 32 * 4096 + 4096}});
    test::FakeElasticPool experts("experts", *harness.memory, kUnit, 1, 5, 8, 5);
    harness.model.experts = &experts;
    static_cast<void>(harness.governor->ledger().addPool(experts));
    harness.model.decodeFinishes = false;
    EngineRequest background = harness.request(1, std::vector<uint32_t>(400, 1));
    background.priority = RequestPriority::Background;
    background.maxNewTokens = 400;
    background.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(background));
    harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the Background lane did not decode");
    harness.engine.submit(maskedForeground(2, std::vector<uint32_t>(400, 2)));
    harness.runUntil([&] { return harness.engine.snapshot().resourceSuspensions != 0 || experts.shrinks != 0; },
                     "the Background lane's growth was not refused beside the waiting Foreground lane");
    require(experts.shrinks == 0 && !harness.events.outputs.contains(2) && harness.events.maskRequests.size() == 1,
            "a Background lane's growth took a unit of the expert store beside a Foreground lane in service: "
            "store units " + std::to_string(experts.units()));
    answerMasks(harness.events, harness.engine, 2, [&] {
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
    });
    harness.runUntilIdle();
    require(harness.events.completedCount == 2 && harness.events.failedCount == 0 &&
                harness.events.outputs[1].size() == 400 && experts.shrinks == 0,
            "the Background request did not finish in the room the Foreground one left: completed " +
                std::to_string(harness.events.completedCount) + ", failed " + std::to_string(harness.events.failedCount) +
                ", outputs " + std::to_string(harness.events.outputs[1].size()) + ", store shrinks " +
                std::to_string(experts.shrinks) +
                (harness.events.failureDetails.empty() ? "" : " (" + harness.events.failureDetails.front().first + ")"));
  }
  {
    // A Background lane of two pages decodes; the Foreground lane of 22
    // pages waits for its mask beside it, and no extent is allocated past
    // what the two hold.
    Spilling spill(1024, false);
    EngineRequest background = request(1, std::vector<uint32_t>(64, 1));
    background.priority = RequestPriority::Background;
    background.maxNewTokens = 400;
    background.deadlineMilliseconds = 1e9;
    spill.engine.submit(std::move(background));
    spill.runUntil([&] { return spill.events.outputs.contains(1); }, "the Background lane did not decode");
    spill.engine.submit(maskedForeground(2, std::vector<uint32_t>(680, 2)));
    spill.runUntil([&] { return spill.events.maskRequests.size() == 1; },
                   "the Foreground lane did not wait for its mask");
    require(listedAs(spill.engine, 2, KvMode::Resident), "the Foreground lane is not Resident");
    spill.storage.budgetPages = static_cast<uint32_t>(spill.storage.allocatedBytes() / 100);
    spill.runUntil(
        [&] {
          return spill.engine.snapshot().resourceSuspensions != 0 || listedAs(spill.engine, 1, KvMode::Spill) ||
                 listedAs(spill.engine, 2, KvMode::Spill);
        },
        "the Background lane's growth was not refused beside the waiting Foreground lane");
    require(listedAs(spill.engine, 2, KvMode::Resident) && spill.events.failedCount == 0,
            "a Background lane's growth converted the Foreground lane beside it to Spill");
    spill.storage.budgetPages = std::numeric_limits<uint32_t>::max();
    answerMasks(spill.events, spill.engine, 2, [&] {
      static_cast<void>(spill.engine.tick(spill.now++));
      spill.tier.complete();
    });
    spill.runUntilIdle();
    require(spill.events.completedCount == 2 && spill.events.failedCount == 0,
            "the Background request did not finish after the Foreground one");
  }
}

// An engine whose prompts run in passes (test::commandShape), its `pages`
// KV pages of 16 bytes and the model's states of 64 allocated through
// FakeMemory under a governor of `limitBytes` (GovernedHost); the prefill
// commands' first lane and pass, in order.
struct PassesUnderALimit {
  explicit PassesUnderALimit(uint64_t limitBytes, uint32_t pages = 512)
      : host({.limitBytes = limitBytes}), storage(pages, 16, 4) {
    model.memory = &host.memory;
    model.admission = host.governor.allocationAdmission();
    model.decodeFinishes = false;
    guardReleases(storage, engine);
    model.time(test::passingTarget());
    model.commandTimes = [this](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      if (plan.kind == WorkKind::Prefill)
        prefills.emplace_back(plan.items.front().requestId, plan.pass);
      return test::CommandTimes{};
    };
  }
  void submit(uint64_t id, uint32_t tokens, RequestPriority priority) {
    EngineRequest value = request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.priority = priority;
    value.deadlineMilliseconds = 1e9;
    engine.submit(std::move(value));
  }
  void runUntil(const std::function<bool()> &done, const char *message) {
    test::tickUntil(engine, now, done, message);
  }

  test::GovernedHost host;
  test::TestKvStorage storage;
  KvPool pool{(host.through(storage), storage), 0};
  engine::Cache cache{pool, nullptr, nullptr};
  Executor model;
  bool shaped = (test::commandShape(4 * model::ExecutionLimits::prefillTokenBudget, 6, true)(model), true);
  Events events;
  engine::Engine engine{host.connect({}), cache, model, events};
  std::vector<std::pair<uint64_t, uint32_t>> prefills;
  double now = 1;
};

// The Index pages a Spill lane's landed copies move into are claimed at that lane's priority, so beside a
// higher-priority lane they take no pool unit.
void testASpillLanesIndexPagesAreClaimedAtItsPriority() {
  Spilling spill(1024);
  std::vector<RequestPriority> claimed;
  spill.storage.growthAllowed = [&](uint32_t) {
    for (const auto &[_, state] : spill.host.governor.ledger().claims())
      if (!state.spec.requestId && state.spec.cls == ClaimClass::InService &&
          state.spec.timing == NeedTiming::Immediate)
        claimed.push_back(state.spec.priority);
    return true;
  };
  EngineRequest background = Spilling::prompt(1, 1, 20, 8);
  background.priority = RequestPriority::Background;
  spill.engine.submit(std::move(background));
  spill.runUntilIdle();
  require(spill.events.completedCount == 1 && spill.cache.spillSnapshot().spilledPages != 0,
          "the Background Spill prompt did not run and spill");
  require(!claimed.empty() && std::ranges::all_of(claimed, [](RequestPriority priority) {
            return priority == RequestPriority::Background;
          }),
          "the Index pages of a Background Spill lane were claimed at another priority: " +
              std::to_string(std::ranges::count(claimed, RequestPriority::Foreground)) + " of " +
              std::to_string(claimed.size()) + " allocations at Foreground");
}

// A prompt whose work supersedes the command between its passes takes that command's state buffers rather than
// suspend a lane; a lane of it that ended meanwhile is settled after the take.
void testSupersedingClaimTakesThePassCommand() {
  for (const bool ended : {false, true}) {
    // Two Background prompts of five pages share a command in passes: their
    // KV takes three extents (192 bytes) and their replay points two states
    // (128). The Foreground prompt's first extent passes the limit beside
    // them; without the states, its KV and its replay point fit.
    PassesUnderALimit passes(352);
    passes.submit(1, 129, RequestPriority::Background);
    passes.submit(2, 129, RequestPriority::Background);
    passes.runUntil([&] { return !passes.prefills.empty() && !passes.engine.commandInFlight(); },
                    "the Background prompts did not run a pass");
    require(passes.prefills.back().second == 0 && passes.model.heldStateBytes == 128,
            "the Background prompts' command did not hold its states between passes");
    if (ended)
      passes.engine.cancel(2, 0.0);
    passes.submit(3, 129, RequestPriority::Foreground);
    passes.runUntil([&] { return passes.events.usage.contains(3); }, "the Foreground prompt did not finish");
    passes.runUntil([&] { return idle(passes.engine); }, "the requests did not end");
    const EngineSnapshot counts = passes.engine.snapshot();
    require(counts.resourceSuspensions == 0 && counts.prioritySuspensions == 0 && counts.cancelled == ended &&
                passes.events.completedCount == 3 && passes.events.failedCount == 0,
            std::string("a superseding prompt did not take the memory of the command between its passes") +
                (ended ? " with a lane that ended between them" : "") + ": suspensions " +
                std::to_string(counts.resourceSuspensions) + "+" + std::to_string(counts.prioritySuspensions) +
                ", cancelled " + std::to_string(counts.cancelled) + ", completed " +
                std::to_string(passes.events.completedCount) + ", failed " +
                std::to_string(passes.events.failedCount));
  }
}

// A claim that takes the command between its passes outside any plan's preparation, as any claim of in-service
// work may, takes no lane with it: the lane of it that was cancelled ends once, at the next tick, and gives back
// its claim and its KV.
void testALaneOfACommandTakenOutsidePreparationEndsAtTheNextTick() {
  PassesUnderALimit passes(uint64_t{1} << 30);
  passes.submit(1, 129, RequestPriority::Background);
  passes.submit(2, 129, RequestPriority::Background);
  passes.runUntil([&] { return !passes.prefills.empty() && !passes.engine.commandInFlight(); },
                  "the Background prompts did not run a pass");
  require(passes.prefills.back().second == 0 && passes.model.heldStateBytes == 128,
          "the Background prompts' command is not between its passes");
  passes.engine.cancel(2, 0.0);
  require(!passes.events.usage.contains(2), "the lane cancelled between passes ended before its command did");
  const uint64_t abandoned = passes.engine.snapshot().scheduler.abandonedPassCommands;
  const size_t lanePages = passes.cache.pageTable(2).pages.size();
  const uint32_t freePages = passes.pool.freePageCount(kv::PageForm::Full);
  MemoryLedger &ledger = passes.host.governor.ledger();
  const ClaimId claim = ledger.open({.cls = ClaimClass::InService, .supersedes = true});
  const FreeResult freed = passes.host.governor.free(claim, {.stateBuffers = 2});
  ledger.close(claim);
  require(freed.outcome == FreeOutcome::Met &&
              passes.engine.snapshot().scheduler.abandonedPassCommands == abandoned + 1,
          "the claim did not take the command between its passes");
  require(!passes.events.usage.contains(2), "the claim's take ended the lane inside the ledger's free");
  static_cast<void>(passes.engine.tick(passes.now++));
  const auto holdsClaim = [&](uint64_t id) {
    return std::ranges::any_of(ledger.claims(), [&](const auto &entry) { return entry.second.spec.requestId == id; });
  };
  require(passes.events.usage.contains(2) && passes.engine.snapshot().cancelled == 1 && !holdsClaim(2) &&
              lanePages != 0 && passes.pool.freePageCount(kv::PageForm::Full) >= freePages + lanePages,
          "the lane cancelled in the command a claim took did not end at the next tick with its claim and KV");
  passes.runUntil([&] { return idle(passes.engine); }, "the requests did not end");
  const EngineSnapshot counts = passes.engine.snapshot();
  require(counts.cancelled == 1 && passes.events.completedCount == 2 && passes.events.failedCount == 0 &&
              counts.scheduler.abandonedPassCommands == abandoned + 1,
          "the cancelled lane did not end exactly once beside the other prompt's completion: cancelled " +
              std::to_string(counts.cancelled) + ", completed " + std::to_string(passes.events.completedCount) +
              ", abandoned " + std::to_string(counts.scheduler.abandonedPassCommands - abandoned));
}

// A lane cancelled between its command's passes ends at once though a higher-priority decode holds the command off;
// the command gives way whole to the decode.
void testACancelBetweenPassesEndsBesideAHigherPrioritysDecode() {
  PassesUnderALimit passes(uint64_t{1} << 30);
  EngineRequest foreground = request(3, std::vector<uint32_t>(64, 3));
  foreground.priority = RequestPriority::Foreground;
  foreground.constraint = ConstraintMode::TokenMask;
  foreground.maxNewTokens = 1000;
  foreground.deadlineMilliseconds = 1e9;
  passes.engine.submit(std::move(foreground));
  passes.runUntil([&] { return !passes.events.maskRequests.empty(); },
                  "the Foreground lane did not ask for its first mask");
  passes.submit(1, 129, RequestPriority::Background);
  passes.submit(2, 129, RequestPriority::Background);
  passes.runUntil(
      [&] {
        return std::ranges::any_of(passes.prefills, [](const auto &prefill) { return prefill.first != 3; }) &&
               !passes.engine.commandInFlight();
      },
      "the Background prompts did not run a pass");
  require(passes.prefills.back().second == 0 && passes.prefills.back().first != 3,
          "the Background prompts' command is not between its passes");
  const std::array<uint32_t, 1> mask{1};
  size_t answered = 0;
  const auto answer = [&] {
    for (; answered < passes.events.maskRequests.size(); ++answered)
      if (passes.events.maskRequests[answered].first == 3)
        passes.engine.provideMask(3, mask, {});
  };
  answer();
  passes.engine.cancel(2, 0.0);
  for (uint32_t step = 0; step < 50 && !passes.events.usage.contains(2); ++step) {
    answer();
    static_cast<void>(passes.engine.tick(passes.now++));
  }
  require(passes.events.usage.contains(2) && !passes.events.usage.contains(3),
          "the cancelled lane did not end while the Foreground lane decoded");
}

// Beside a decode of the command's own priority, a lane cancelled between passes ends at the command's last pass
// and the other lanes keep the passes they ran.
void testACancelBetweenPassesBesideItsOwnPrioritysDecodeKeepsThePasses() {
  PassesUnderALimit passes(uint64_t{1} << 30);
  // Each prefill pass's lanes, pass and passes.
  struct Pass final {
    std::vector<uint64_t> lanes;
    uint32_t pass = 0;
    uint32_t passes = 0;
  };
  std::vector<Pass> ran;
  passes.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
    if (plan.kind == WorkKind::Prefill) {
      passes.prefills.emplace_back(plan.items.front().requestId, plan.pass);
      Pass &unit = ran.emplace_back(Pass{.pass = plan.pass, .passes = plan.passes});
      for (const BatchItem &item : plan.items)
        unit.lanes.push_back(item.requestId);
    }
    return test::CommandTimes{};
  };
  const auto holds = [](const Pass &unit, uint64_t id) {
    return std::ranges::find(unit.lanes, id) != unit.lanes.end();
  };
  const auto passesOf = [&](uint64_t id) {
    std::string result;
    for (const Pass &unit : ran)
      if (holds(unit, id))
        result += (result.empty() ? "" : ",") + std::to_string(unit.pass);
    return result;
  };
  EngineRequest decoder = request(3, std::vector<uint32_t>(64, 3));
  decoder.maxNewTokens = 1000;
  decoder.deadlineMilliseconds = 1e9;
  passes.engine.submit(std::move(decoder));
  passes.runUntil([&] { return passes.events.outputs.contains(3); }, "the Normal lane did not decode");
  passes.submit(1, 129, RequestPriority::Normal);
  passes.submit(2, 129, RequestPriority::Normal);
  passes.runUntil(
      [&] {
        return std::ranges::any_of(ran, [&](const Pass &unit) { return !holds(unit, 3); }) &&
               !passes.engine.commandInFlight();
      },
      "the Normal prompts did not run a pass");
  require(ran.back().pass == 0 && ran.back().passes > 1 && holds(ran.back(), 1) && holds(ran.back(), 2),
          "the Normal prompts do not share a command between its passes");
  const uint32_t commandPasses = ran.back().passes;
  passes.engine.cancel(2, 0.0);
  for (uint32_t step = 0; step < 200 && !passes.events.usage.contains(2); ++step)
    static_cast<void>(passes.engine.tick(passes.now++));
  const Pass ending = ran.back();
  const uint64_t abandonedAtEnd = passes.engine.snapshot().scheduler.abandonedPassCommands;
  passes.runUntil([&] { return passes.events.outputs.contains(1); }, "the prompt left did not decode");
  std::string expected;
  for (uint32_t pass = 0; pass < commandPasses; ++pass)
    expected += (pass ? "," : "") + std::to_string(pass);
  require(passes.events.usage.contains(2) && passes.events.outputs.contains(3) && abandonedAtEnd == 0 &&
              ending.pass + 1 == commandPasses && holds(ending, 2) && passesOf(1) == expected &&
              passes.engine.snapshot().scheduler.abandonedPassCommands == 0,
          "a lane cancelled between the passes beside a decode of its command's priority did not end at the "
          "command's last pass, its other lane keeping its passes: abandoned commands " +
              std::to_string(passes.engine.snapshot().scheduler.abandonedPassCommands) +
              ", the cancelled lane ended after pass " + std::to_string(ending.pass) + " of " +
              std::to_string(ending.passes) + (holds(ending, 2) ? " holding it" : " without it") +
              ", the other lane ran passes " + passesOf(1) + " (expected " + expected + ")");
}

// A start the host refused beside a resident lane is freed for by the host's passes, from a rebuild-only pool and
// never the expert store, and then runs.
void testAHostRefusedStartIsFreedForByThePass() {
  test::EngineHarness harness({.pages = 64, .memory = test::FakeMemory::Config{}});
  test::FakeElasticPool pool("vision_arena", *harness.memory, 64 * 1024, 1, 3, 4, 3);
  pool.rebuildOnly = true;
  static_cast<void>(harness.governor->ledger().addPool(pool));
  harness.model.laneFootprintBytes = 64 * 1024;
  harness.engine.submit(harness.request(1, std::vector<uint32_t>(513, 1)));
  harness.runUntilIdle();
  harness.engine.submit(maskedForeground(2, std::vector<uint32_t>(64, 2)));
  harness.runUntil([&] { return harness.events.maskRequests.size() == 1; },
                   "the Foreground lane did not wait for its mask");
  test::FakeMemory &memory = *harness.memory;
  memory.setHost(memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                     kHostMarginBytes - 48 * 1024,
                 MemoryPressure::Normal);
  harness.engine.submit(harness.request(3, std::vector<uint32_t>(64, 3)));
  double pass = harness.now();
  for (const double end = harness.now() + 3000.0; harness.now() < end && !harness.events.outputs.contains(3);) {
    if (harness.now() >= pass) {
      static_cast<void>(harness.governor->controlPass(harness.now()));
      pass += 500.0;
    }
    if (!harness.tick())
      harness.advanceTo(harness.now() + 1.0);
  }
  const MemoryGovernorSnapshot governor = harness.governor->snapshot();
  require(harness.events.outputs.contains(3),
          "a start the host refused beside a resident lane was never freed for by the host's passes: begins " +
              std::to_string(harness.model.beginAttempts) + ", host headroom " +
              std::to_string(governor.hostHeadroomBytes) + ", waiting claims " +
              std::to_string(governor.claims.waiting) + ", states " + std::to_string(memory.held("states")) +
              ", kv " + std::to_string(memory.held("kv")) + ", host refused " +
              std::to_string(harness.governor->ledger().hostRefusedWaitingBytes()));
}

// A lane's end leaves a start the host refused to retry before its refusal counts again: a control pass meanwhile
// takes nothing for a start the lane's memory may serve, and so not the chain of the conversation just ended, whose
// next turn comes a moment later (#1155: on the 24 GB M6's replay under pressure such a pass took that chain in 6 of
// 13 runs, 1.8.0's 3 of 3 among them, its next turn prefilling from the head). The start then runs.
void testALaneEndingBesideARefusedStartKeepsItsConversation() {
  test::EngineHarness harness({.pages = 64, .memory = test::FakeMemory::Config{}});
  harness.model.laneFootprintBytes = 64 * 1024;
  harness.model.decodeFinishes = false;
  std::vector<uint32_t> first(640);
  std::iota(first.begin(), first.end(), 1000);
  EngineRequest turn = harness.request(1, first);
  turn.maxNewTokens = 40;
  harness.engine.submit(std::move(turn));
  harness.runUntil([&] { return !harness.events.tokenTimes[1].empty(); }, "the turn did not decode");
  test::FakeMemory &memory = *harness.memory;
  memory.setHost(memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                     kHostMarginBytes - 48 * 1024,
                 MemoryPressure::Normal);
  std::vector<uint32_t> other(64);
  std::iota(other.begin(), other.end(), 5000);
  harness.engine.submit(harness.request(3, other));
  MemoryLedger &ledger = harness.governor->ledger();
  harness.runUntil([&] { return ledger.hostRefusedWaitingBytes() != 0; }, "the host did not refuse the start");
  harness.runUntil([&] { return harness.events.usage.contains(1); }, "the turn did not end");
  // The native loop's control pass at the command-free point before its next tick, short of the host's margin.
  static_cast<void>(harness.governor->controlPass(harness.now()));
  std::vector<uint32_t> next = first;
  next.insert(next.end(), harness.events.outputs[1].begin(), harness.events.outputs[1].end());
  next.insert(next.end(), 20, 7);
  harness.engine.submit(harness.request(2, next));
  harness.runUntil([&] { return std::ranges::find(harness.events.startIds, 2) != harness.events.startIds.end(); },
                   "the next turn did not start");
  const size_t at = std::ranges::find(harness.events.startIds, 2) - harness.events.startIds.begin();
  require(harness.events.starts[at] >= first.size(),
          "the conversation's next turn found " + std::to_string(harness.events.starts[at]) + " of its " +
              std::to_string(first.size() + harness.events.outputs[1].size()) + " tokens cached");
  harness.runUntilIdle();
  require(harness.events.completedCount == 3 && harness.events.failedCount == 0, "the start did not run");
}

// A start the pool's limit leaves no page beside a lane in service takes a queued request's chain: written to the
// SSD cache first, from which that request later restores it without its prefill, or, with no tier, dropped and
// prefilled again. The lane in service keeps its KV.
void testAStartTakesAQueuedChainItsRequestRestoresLater() {
  for (const bool tiered : {true, false}) {
    test::TestKvStorage storage(64, 4096, 4);
    KvPool pool(storage, 0);
    test::TestKvTier tier;
    tier.capacity = 256;
    tier.transferLimit = 8;
    engine::Cache cache(pool, tiered ? &tier : nullptr, tiered ? test::ampleDiskBudget() : nullptr);
    Executor executor;
    if (tiered) {
      executor.keptTier = std::make_shared<test::OffloadControl>();
      executor.keptTier->ready = true;
    }
    Events events;
    engine::Engine engine(test::engineConfig(), cache, executor, events);
    guardReleases(storage, engine);
    double now = 1;
    // Ticks, with the control pass's landings between commands: they mark the chains queued requests restore
    // (Cache::setWantedChains).
    const auto step = [&] {
      if (!engine.commandInFlight())
        engine.collectLandings(now);
      static_cast<void>(engine.tick(now++));
      tier.complete();
      if (executor.restoreControl)
        executor.restoreControl->ready = true;
    };
    const auto run = [&](const std::function<bool()> &done, const char *what) {
      for (int each = 0; each < 20'000 && !done(); ++each)
        step();
      require(done(), what);
    };
    // The chain the queued request restores: 32 pages, its replay point at 512.
    const std::vector<uint32_t> chain(513, 5);
    engine.submit(request(10, chain));
    run([&] { return idle(engine); }, "the chain's request did not finish");
    // The lane in service, resident while it waits for its mask; then the pool's limit at what it holds.
    engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    run([&] { return events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    // A newer resume point, a page, which a start took before: the chain is the queued request's alone.
    engine.submit(request(11, std::vector<uint32_t>(17, 7)));
    run([&] { return events.usage.contains(11); }, "the newer resume point's request did not finish");
    storage.budgetPages = static_cast<uint32_t>(storage.allocatedBytes() / 4096);
    // A start the limit holds only without the chain, and the request whose chain it is, queued below the
    // Foreground lanes.
    EngineRequest start = request(3, std::vector<uint32_t>(129, 3));
    start.priority = RequestPriority::Foreground;
    start.deadlineMilliseconds = 1e9;
    engine.submit(std::move(start));
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest queued = request(2, next);
    queued.priority = RequestPriority::Background;
    queued.deadlineMilliseconds = 1e9;
    engine.submit(std::move(queued));
    for (int each = 0; each < 5'000 && !events.outputs.contains(3); ++each)
      step();
    require(events.outputs.contains(3) && !events.usage.contains(1) && executor.suspensions == 0,
            std::string(tiered ? "with" : "without") +
                " the SSD cache, a start beside a lane in service did not take a queued chain, or took the lane's KV");
    require(!tiered || !tier.writes.empty(), "the chain was not written to the SSD cache before it went");
    // The lane ends and the limit lifts: the queued request starts.
    storage.budgetPages = std::numeric_limits<uint32_t>::max();
    engine.cancel(1, 0.0);
    run([&] { return idle(engine); }, "the requests did not finish");
    const auto at = std::ranges::find(events.startIds, 2);
    require(at != events.startIds.end() &&
                events.starts[static_cast<size_t>(at - events.startIds.begin())] == (tiered ? 512u : 0u),
            std::string("the queued request ") +
                (tiered ? "did not restore its chain from the SSD cache" : "did not prefill its dropped chain again"));
  }
}

// #758's start: beside a lane in service, the host at its margin refuses it, and nothing in memory gives the host
// room but a queued request's chain. The host's passes take that chain, written to the SSD cache first, from which
// its request later restores it without its prefill, or, with no tier, dropped and prefilled again; the start
// begins while the lane is in service. Under 1.7.0's rows the passes kept queued chains short of critical pressure,
// and the start waited for the lane to end.
void testAHostRefusedStartBesideALaneTakesAQueuedChain() {
  for (const bool tiered : {true, false}) {
    HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{}};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    // Ticks, with the control pass's landings between commands, which mark the chains queued requests restore
    // (Cache::setWantedChains), and its host pass every 500 ms.
    double pass = harness.now();
    const auto step = [&] {
      if (!harness.engine.commandInFlight())
        harness.engine.collectLandings(harness.now());
      if (harness.now() >= pass) {
        static_cast<void>(harness.governor->controlPass(harness.now()));
        pass = harness.now() + 500.0;
      }
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
      if (harness.tier)
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
    };
    // The chain the queued request restores, its replay point at 1,024, and the lane in service, resident while it
    // waits for its mask.
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(10, chain));
    harness.runUntilIdle();
    harness.engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    harness.runUntil([&] { return harness.events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    // The host's other memory leaves it 48 KiB past its margin, less than the start needs: the start it refuses, and
    // the request whose chain it is, queued below it.
    test::FakeMemory &memory = *harness.memory;
    const uint64_t other = memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes;
    memory.setHost(other - kHostMarginBytes - 48 * 1024, MemoryPressure::Normal);
    EngineRequest start = harness.request(3, std::vector<uint32_t>(129, 3));
    start.priority = RequestPriority::Foreground;
    start.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(start));
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest queued = harness.request(2, next);
    queued.priority = RequestPriority::Background;
    queued.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(queued));
    bool refused = false;
    for (const double end = harness.now() + 3000.0; harness.now() < end && !harness.events.outputs.contains(3);) {
      step();
      refused = refused || harness.governor->ledger().hostRefusedWaitingBytes() != 0;
    }
    require(refused, "the host did not refuse the start");
    const MemoryGovernorSnapshot governor = harness.governor->snapshot();
    require(harness.events.outputs.contains(3) && !harness.events.usage.contains(1) && harness.model.suspensions == 0,
            std::string(tiered ? "with" : "without") +
                " the SSD cache, a start the host refused beside a lane in service was not met by its passes taking a "
                "queued chain: host headroom " +
                std::to_string(governor.hostHeadroomBytes) + ", waiting claims " +
                std::to_string(governor.claims.waiting) + ", kv " + std::to_string(memory.held("kv")) +
                ", host refused " + std::to_string(harness.governor->ledger().hostRefusedWaitingBytes()));
    require(!tiered || !harness.tier->writes.empty(), "the chain was not written to the SSD cache before it went");
    const uint32_t restores = harness.tier ? harness.tier->restores : 0;
    // The lane ends and the host's other memory leaves: the queued request starts.
    memory.setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
    harness.engine.cancel(1, 0.0);
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine), "the requests did not finish");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    require(at != harness.events.startIds.end() &&
                harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())] ==
                    (tiered ? 1024u : 0u) &&
                (!tiered || harness.tier->restores > restores),
            std::string("the queued request ") +
                (tiered ? "did not restore its chain from the SSD cache" : "did not prefill its dropped chain again"));
  }
}

// A start the host refused beside a lane in service, whose conversation's chain is all the host could take, keeps it:
// the host's passes make room for the start, not of what it restores (vLLM's and SGLang's admissions keep a request's
// own hits). Before, they took it, so the start prefilled its chain again, or with the SSD cache read it back, in
// memory its replay point then took past the host (#1155's band: 20.6K tokens a run). It waits for the lane instead.
void testAHostPassForAWaitingStartKeepsItsChain() {
  for (const bool tiered : {true, false}) {
    HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{}};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    double pass = harness.now();
    const auto step = [&] {
      if (!harness.engine.commandInFlight())
        harness.engine.collectLandings(harness.now());
      if (harness.now() >= pass) {
        static_cast<void>(harness.governor->controlPass(harness.now()));
        pass = harness.now() + 500.0;
      }
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
      if (harness.tier)
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
    };
    // The conversation's first turn, its replay point at 1,024, and the lane in service, resident while it waits for
    // its mask.
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(10, chain));
    harness.runUntilIdle();
    harness.engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    harness.runUntil([&] { return harness.events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    // The host's other memory leaves it 48 KiB past its margin: the conversation's next turn it refuses.
    test::FakeMemory &memory = *harness.memory;
    const uint64_t other = memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes;
    memory.setHost(other - kHostMarginBytes - 48 * 1024, MemoryPressure::Normal);
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest start = harness.request(2, next);
    start.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(start));
    bool refused = false;
    for (const double end = harness.now() + 3000.0; harness.now() < end && !harness.events.outputs.contains(2);) {
      step();
      refused = refused || harness.governor->ledger().hostRefusedWaitingBytes() != 0;
    }
    require(refused, "the host did not refuse the start");
    // The lane ends and the host's other memory leaves: the start begins.
    memory.setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
    harness.engine.cancel(1, 0.0);
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine), "the requests did not finish");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    const uint32_t from =
        at == harness.events.startIds.end() ? 0 : harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())];
    require(from == 1024 && (!tiered || (harness.tier->writes.empty() && harness.tier->restores == 0)),
            std::string(tiered ? "with" : "without") +
                " the SSD cache, the host's passes for a start took its own chain: it started at " +
                std::to_string(from) + ", writes " + std::to_string(harness.tier ? harness.tier->writes.size() : 0) +
                ", restores " + std::to_string(harness.tier ? harness.tier->restores : 0));
  }
}

// The host's pass for its margin alone, as other applications grow, with no start it refused waiting, keeps certain
// reuse, here a queued request's chain, with the SSD cache or without: the queued request finds it in RAM. Only a
// waiting start the host refused, or critical pressure, lets the pass take it.
void testAHostPassForItsMarginAloneKeepsCertainReuse() {
  for (const bool tiered : {true, false}) {
    HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{},
                           .shape = [](Executor &shape) { shape.maximumLanes = 1; }};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    double pass = harness.now();
    bool refused = false;
    const auto step = [&] {
      if (!harness.engine.commandInFlight())
        harness.engine.collectLandings(harness.now());
      if (harness.now() >= pass) {
        static_cast<void>(harness.governor->controlPass(harness.now()));
        pass = harness.now() + 500.0;
      }
      if (!harness.tick())
        harness.advanceTo(harness.now() + 1.0);
      if (harness.tier)
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
      refused = refused || harness.governor->ledger().hostRefusedWaitingBytes() != 0;
    };
    // The chain a queued request restores, its replay point at 1,024; the lane in service holds the model's one
    // lane, which the queued request waits for, not memory.
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(10, chain));
    harness.runUntilIdle();
    harness.engine.submit(maskedForeground(1, std::vector<uint32_t>(64, 1)));
    harness.runUntil([&] { return harness.events.maskRequests.size() == 1; }, "the lane did not wait for its mask");
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    EngineRequest queued = harness.request(2, next);
    queued.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(queued));
    // Other applications leave the host 1 MiB short of its margin.
    test::FakeMemory &memory = *harness.memory;
    const uint64_t other = memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes;
    memory.setHost(other - kHostMarginBytes + (1ULL << 20), MemoryPressure::Normal);
    for (const double end = harness.now() + 3000.0; harness.now() < end;)
      step();
    require(!refused, "the host refused a start");
    // The lane ends and the host's other memory leaves: the queued request starts.
    memory.setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
    harness.engine.cancel(1, 0.0);
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine), "the requests did not finish");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    const uint32_t start =
        at == harness.events.startIds.end() ? 0 : harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())];
    require(start == 1024 && (!tiered || (harness.tier->writes.empty() && harness.tier->restores == 0)),
            std::string(tiered ? "with" : "without") +
                " the SSD cache, the host's pass for its margin alone took a queued chain: its request started at " +
                std::to_string(start) + ", writes " + std::to_string(harness.tier ? harness.tier->writes.size() : 0) +
                ", restores " + std::to_string(harness.tier ? harness.tier->restores : 0));
  }
}

// An engine whose weights are released owes the host its cache: its control passes take the cached chain, certain
// reuse too, which with the SSD cache is written there first, until the cache holds next to nothing; the next turn
// restores the chain from the SSD cache once its weights are back, and without it prefills the chain again. While
// the weights are held the same passes keep the chain (testAHostPassForItsMarginAloneKeepsCertainReuse).
void testAReleasedEngineGivesBackItsCache() {
  for (const bool tiered : {true, false}) {
    test::Weights weights;
    HarnessOptions options{.pages = 256, .memory = test::FakeMemory::Config{}};
    options.engine.weights = WeightResidencyConfig{
        .weights = &weights, .admit = [](uint64_t, const std::function<void()> &allocate) -> metal::AllocationResult {
          allocate();
          return {};
        }};
    if (tiered)
      options.tier = test::TierOptions{.capacity = 256, .transferLimit = 8};
    test::EngineHarness harness(std::move(options));
    harness.model.laneFootprintBytes = 64 * 1024;
    if (tiered) {
      harness.model.keptTier = std::make_shared<test::OffloadControl>();
      harness.model.keptTier->ready = true;
    }
    // The control pass as the transport runs it, at a command-free point (MemoryControl::run).
    const auto step = [&] {
      if (!harness.engine.commandInFlight()) {
        harness.engine.collectLandings(harness.now());
        static_cast<void>(harness.governor->controlPass(harness.now()));
      }
      // A tick that writes back a part of the weights changes nothing the harness's progress check reads: the
      // clock moves after every tick.
      static_cast<void>(harness.tick());
      harness.advanceTo(harness.now() + 1.0);
      if (harness.tier)
        harness.tier->complete();
      harness.model.restoreControl->ready = true;
    };
    test::FakeMemory &memory = *harness.memory;
    const std::vector<uint32_t> chain(1025, 5);
    harness.engine.submit(harness.request(1, chain));
    harness.runUntilIdle();
    for (const double end = harness.now() + 3000.0; harness.now() < end;)
      step();
    const uint32_t kept = harness.pool.snapshot().pagesPrefix;
    const uint64_t keptKv = memory.held("kv");
    require(kept != 0 && (!tiered || harness.tier->writes.empty()),
            "with its weights held, the idle engine's passes did not keep its cache in RAM: " +
                std::to_string(kept) + " pages cached");
    require(harness.engine.releaseWeights(harness.now()), "the idle engine's weights were not released");
    for (const double end = harness.now() + 3000.0; harness.now() < end;)
      step();
    // What stays is no cache: the empty extent the next request starts from, and the model's pooled lane buffers.
    const KvPoolSnapshot pool = harness.pool.snapshot();
    require(pool.pagesPrefix == 0 && memory.held("kv") <= 4 * 4096 && (!tiered || !harness.tier->writes.empty()),
            std::string(tiered ? "with" : "without") + " the SSD cache, the released engine kept its cache: " +
                std::to_string(pool.pagesPrefix) + " cached pages, kv " + std::to_string(memory.held("kv")) + " of " +
                std::to_string(keptKv) + " bytes, writes " +
                std::to_string(harness.tier ? harness.tier->writes.size() : 0));
    std::vector<uint32_t> next = chain;
    next.push_back(6);
    harness.engine.submit(harness.request(2, next));
    for (int each = 0; each < 20'000 && !idle(harness.engine); ++each)
      step();
    require(idle(harness.engine) && !weights.released(), "the next turn did not finish on restored weights");
    const auto at = std::ranges::find(harness.events.startIds, 2);
    const uint32_t start =
        at == harness.events.startIds.end() ? 0 : harness.events.starts[static_cast<size_t>(at - harness.events.startIds.begin())];
    require(start == (tiered ? 1024u : 0u) && (!tiered || harness.tier->restores != 0),
            std::string(tiered ? "with" : "without") + " the SSD cache, the next turn started at " +
                std::to_string(start) + ", restores " + std::to_string(harness.tier ? harness.tier->restores : 0));
  }
}

// A conversation's turns on the real governor over FakeMemory, the host's control pass before every tick a settled
// second apart, so that each finds whatever it may take, and the host short of its margin by half of it at will
// (#1155). Each next turn renders the reply before it back and 41 tokens of its own, as an agent client sends it.
// Its states see no SSD tier, one that writes them as they leave RAM, or one whose write budget is spent.
enum class Tier { None, Writes, Spent };
struct ReplyBand final {
  explicit ReplyBand(Tier tier = Tier::None, uint32_t lanes = model::ExecutionLimits::defaultLanes)
      : h{{.pages = 1024, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
           .shape = [lanes](Executor &shape) { shape.maximumLanes = shape.lanes = lanes; }}} {
    if (tier != Tier::None) {
      h.model.offloadTier = std::make_shared<test::OffloadControl>();
      h.model.offloadTier->ready = true;
      h.model.offloadTier->spent = tier == Tier::Spent;
    }
    h.model.restoreControl->ready = true;
    h.model.decodeFinishes = false;
  }
  // Other applications leave the host half its margin short, or hold what they held at the start.
  void shortHost(bool on) {
    test::FakeMemory &memory = *h.memory;
    memory.setHost(on ? memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                            kHostMarginBytes / 2
                      : test::FakeMemory::Config{}.otherBytes,
                   memory.pressure());
  }
  void setPressure(MemoryPressure pressure) {
    h.memory->setHost(h.memory->otherBytes(), pressure);
    h.governor->setPressure(pressure);
  }
  // The control pass at a command-free point, as the transport runs it.
  void pass() {
    if (h.engine.commandInFlight())
      return;
    h.engine.collectLandings(h.now());
    static_cast<void>(h.governor->controlPass(h.now()));
  }
  // The control pass, a tick, then a settled second.
  void step() {
    pass();
    static_cast<void>(h.tick());
    h.advanceTo(h.now() + kHostSettleMilliseconds);
  }
  void runUntil(const std::function<bool()> &done, const std::string &what) {
    for (uint32_t each = 0; each < 20'000 && !done(); ++each)
      step();
    require(done(), what);
  }
  void submit(uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
    EngineRequest turn = request(id, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = output;
    turn.deadlineMilliseconds = 1e12;
    h.engine.submit(std::move(turn));
  }
  // Turn `id`'s reply of `output` tokens to `prompt`, decoded short of the host's margin from its first token on
  // with `short_`; returns its prompt and its reply.
  std::vector<uint32_t> converse(uint64_t id, std::vector<uint32_t> prompt, uint32_t output, bool short_ = false) {
    submit(id, prompt, output);
    if (short_) {
      runUntil([&] { return h.events.outputs.contains(id); }, "the turn did not decode");
      shortHost(true);
    }
    runUntil([&] { return h.events.usage.contains(id); }, "the turn did not complete");
    shortHost(false);
    prompt.resize(prompt.size() + output, 42);
    return prompt;
  }
  // The tokens turn `id` resumed from.
  [[nodiscard]] uint32_t start(uint64_t id) const {
    const auto at = std::ranges::find(h.events.startIds, id);
    require(at != h.events.startIds.end(), "the turn did not start");
    return h.events.starts[static_cast<size_t>(at - h.events.startIds.begin())];
  }
  // The pages the decode of request `id`, of a 60-token prompt, captured, from its `from`th capture on.
  [[nodiscard]] std::vector<uint32_t> captured(uint64_t id, size_t from = 0) const {
    std::vector<uint32_t> pages;
    for (const Executor::Capture &capture : h.model.captures)
      if (capture.requestId == id && capture.end > 60)
        pages.push_back(capture.tokens);
    pages.erase(pages.begin(), pages.begin() + static_cast<std::ptrdiff_t>(std::min(from, pages.size())));
    return pages;
  }

  test::EngineHarness h;
};

// The prompt of the turn after `prompt` and its reply: the line feed after the reply and 40 tokens of its own.
std::vector<uint32_t> renderedBack(std::vector<uint32_t> prompt) {
  prompt.push_back(198);
  prompt.resize(prompt.size() + 40, 500);
  return prompt;
}

// `count` tokens from `first` on.
std::vector<uint32_t> tokensFrom(uint32_t first, uint32_t count = 60) {
  std::vector<uint32_t> tokens(count);
  std::iota(tokens.begin(), tokens.end(), first);
  return tokens;
}

// #1155: a decoding lane's state is its own. Short of the host's margin, the host's passes take every cached state but
// a lane's latest reply state, and a capture, which the host refuses there as optional growth, takes that state's
// buffers in the cycle sure to reach its page, one token short of it (each cycle keeps a row at least). With a token a
// cycle the lane captures every page, with three each page such a cycle reaches; the states' buffers never grow, and
// the next turn resumes at the reply's last page captured. With no SSD tier, one that writes, and one whose write
// budget is spent. Under 1.8.0 the host's passes gave back the idle buffers a capture would take, and a capture, its
// lane's latest state pinned, found nothing in place: the reply captured no page short of the margin.
void testAReplyKeepsItsStateThroughTheHostsPasses() {
  for (const Tier tier : {Tier::None, Tier::Writes, Tier::Spent})
    for (const uint32_t perCycle : {1U, 3U}) {
      ReplyBand band(tier);
      test::EngineHarness &h = band.h;
      h.model.decodeTokens = perCycle;
      const std::string label = std::string(tier == Tier::None     ? "no tier, "
                                            : tier == Tier::Writes ? "a tier, "
                                                                   : "its writes spent, ") +
                                std::to_string(perCycle) + " tokens a cycle: ";
      band.submit(1, tokensFrom(1), 300);
      band.runUntil([&] { return band.captured(1).size() >= 2 && !h.engine.commandInFlight(); },
                    label + "the reply captured no two states");
      const uint32_t head = band.captured(1).back();
      const size_t before = band.captured(1).size();
      // The lane's position: the prompt and the tokens it decoded.
      const uint32_t held = 60 + static_cast<uint32_t>(h.events.outputs[1].size());
      const uint64_t uncapturedBefore = h.engine.snapshot().replyPagesUncaptured;
      band.shortHost(true);
      band.pass();
      require(h.cache.stateResident(h.cache.blockAt(1, head)),
              label + "the host's pass short of its margin took the decoding lane's latest reply state");
      const uint64_t states = h.memory->held("states");
      uint64_t most = states;
      band.runUntil(
          [&] {
            most = std::max(most, h.memory->held("states"));
            return h.events.usage.contains(1);
          },
          label + "the reply did not complete");
      band.shortHost(false);
      // The pages a cycle reached from one token short of them: its position is 60 and a multiple of perCycle on.
      std::vector<uint32_t> sure;
      for (uint32_t position = held; position < 360; position += perCycle)
        if ((position + 1) % engine::KvCache::pageTokens == 0)
          sure.push_back(position + 1);
      const std::vector<uint32_t> pages = band.captured(1, before);
      std::string seen;
      for (const uint32_t page : pages)
        seen += " " + std::to_string(page);
      require(pages == sure, label + "short of the margin the reply captured pages" + seen + " where " +
                                 std::to_string(sure.size()) + " cycles were sure to reach theirs");
      require(most <= states, label + "a capture short of the margin booked state buffers: " + std::to_string(most) +
                                  " bytes held, " + std::to_string(states) + " before");
      // /status counts the pages the reply's decode stored with no state published there
      // (cache.reply_pages_uncaptured): short of the margin, those no cycle one token short of them reached.
      const uint64_t uncaptured = h.engine.snapshot().replyPagesUncaptured - uncapturedBefore;
      const uint64_t reached = 360 / 32 - held / 32;
      require(uncaptured == reached - sure.size(), label + "/status counted " + std::to_string(uncaptured) +
                                                       " pages uncaptured of " + std::to_string(reached) +
                                                       " the reply reached short of the margin, " +
                                                       std::to_string(sure.size()) + " captured");
      std::vector<uint32_t> prompt = tokensFrom(1);
      prompt.resize(360, 42);
      static_cast<void>(band.converse(2, renderedBack(prompt), 1));
      require(band.start(2) == sure.back(), label + "the next turn resumed at " + std::to_string(band.start(2)) +
                                                ", not at the reply's last page captured, " +
                                                std::to_string(sure.back()));
    }
}

// #1155: a turn that renders its reply back starts its reply's chain short of the host's margin from the state its
// prompt resumed from, its seed, which the host's passes leave to it: turn 2 renders turn 1 back and decodes short of
// the margin, its first capture in a cycle sure to reach its page takes the seed's buffers, and its chain runs to its
// last page (672), where turn 3 resumes; turn 3's seed is turn 2's last state, ordinary as its conversation renders
// replies back, and turn 4 resumes at 1024. Turn 1 ends with room to spare, at its reply's last page (352), or short
// of the margin, where its chain, with no seed, never starts: turn 2 then resumes at turn 1's replay point (32), its
// seed, which is no reply's state. With an SSD tier and without one. Under 1.8.0 the host's first pass took the
// seed, and each next turn resumed at its prompt's replay point.
void testATurnRenderingItsReplyBackStartsItsChainShortOfTheMargin() {
  for (const Tier tier : {Tier::None, Tier::Writes})
    for (const bool firstShort : {false, true}) {
      ReplyBand band(tier);
      const std::string label = std::string(tier == Tier::Writes ? "with an SSD tier, " : "without one, ") +
                                (firstShort ? "turn 1 short of the margin: " : "turn 1 with room: ");
      std::vector<uint32_t> prompt = band.converse(1, tokensFrom(1), 300, firstShort);
      for (const auto &[id, resumes] : {std::pair{2U, firstShort ? 32U : 352U}, {3U, 672U}, {4U, 1024U}}) {
        prompt = band.converse(id, renderedBack(prompt), 300, id != 4);
        require(band.start(id) == resumes, label + "turn " + std::to_string(id) + " resumed at " +
                                               std::to_string(band.start(id)) + ", not at " + std::to_string(resumes));
      }
    }
}

// #1155: a conversation's first turn, whose prompt renders no reply back, starts its reply's chain short of the host's
// margin from the checkpoint its replay point keeps, which its lane holds as its seed until the reply's first state
// (Engine::publishStateBoundary), as llama.cpp keeps a checkpoint short of a prompt's end: a new prompt of 6,400
// tokens, its prefill's checkpoint at 4,096, decodes 300 tokens short of the margin from its first token on; its chain
// runs to its last page (6,688), where turn 2 resumes. With an SSD tier and without one. Before, the host's passes took
// that checkpoint, the reply's captures found nothing in place, and turn 2 resumed at turn 1's replay point (6,368).
void testAFirstTurnStartsItsChainShortOfTheMargin() {
  for (const Tier tier : {Tier::None, Tier::Writes}) {
    ReplyBand band(tier);
    const std::string label = tier == Tier::Writes ? "with an SSD tier: " : "without one: ";
    const std::vector<uint32_t> prompt = band.converse(1, tokensFrom(1, 6400), 300, true);
    static_cast<void>(band.converse(2, renderedBack(prompt), 1));
    require(band.start(2) == 6688, label + "turn 2 resumed at " + std::to_string(band.start(2)) +
                                       ", not at turn 1's last page, 6,688");
  }
}

// #1155: a lane of a model that captures no state in decode holds its prefill's recovery point too, its latest
// checkpoint (4,096 of a 6,400-token prompt), which a cancelled, failed or suspended command goes back to: the host's
// pass short of its margin leaves it. Before, the cache's recovery points went by use, a pass for the host's margin took
// it once nothing else was left, and a suspension then prefilled the turn's whole prompt again.
void testANonCapturingLanesCheckpointIsItsState() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  h.model.decodeStateCaptures = false;
  // An idle conversation's newest state, the resume point a pass for the host's margin keeps.
  static_cast<void>(band.converse(9, tokensFrom(50'001), 1));
  const std::vector<uint32_t> prompt = tokensFrom(1, 6400);
  band.submit(1, prompt, 300);
  band.runUntil([&] { return test::stateAt(h.cache, prompt, 4096) != 0 && !h.engine.commandInFlight(); },
                "the lane published no checkpoint at 4,096");
  const uint64_t checkpoint = test::stateAt(h.cache, prompt, 4096);
  band.shortHost(true);
  band.pass();
  require(h.cache.stateResident(checkpoint), "the host's pass short of its margin took a prefilling lane's checkpoint");
  band.shortHost(false);
  band.runUntil([&] { return h.events.usage.contains(1); }, "the turn did not complete");
}

// #1155: once its conversation renders replies back, a turn leaves its next turn its reply's last state through the
// host's passes short of its margin: the newest conversation whose request ended holds its prompt's replay point and
// that state (Engine::passOn), which the host's pass for its margin keeps, while an older conversation's states go.
// Turn 3, rendering turn 2's reply back, resumes at its last page (672). A first turn, which no client tells renders
// its reply back, leaves its reply's last state opportunistic, as 1.8.0 did, the first state the host's passes take:
// held for its conversation, chats that render no reply back lost their replay points to it at the wall (Engine::finish).
void testATurnsReplyStateOutlivesTheHostsPassesOnceItsConversationRendersRepliesBack() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  const std::vector<uint32_t> older = band.converse(9, tokensFrom(50'001), 300);
  const std::vector<uint32_t> first = band.converse(1, tokensFrom(1), 300);
  const std::vector<uint32_t> second = band.converse(2, renderedBack(first), 300);
  require(band.start(2) == 352, "fixture: turn 2 resumed at " + std::to_string(band.start(2)));
  band.shortHost(true);
  for (uint32_t each = 0; each < 8; ++each)
    band.step();
  band.shortHost(false);
  require(!h.cache.stateResident(test::stateAt(h.cache, older, 352)),
          "fixture: the host's passes left the older conversation's reply state");
  require(!h.cache.stateResident(test::stateAt(h.cache, first, 352)),
          "the host's passes left turn 1's reply state, which no prompt had rendered back");
  static_cast<void>(band.converse(3, renderedBack(second), 1));
  require(band.start(3) == 672, "turn 3 resumed at " + std::to_string(band.start(3)) +
                                    ", not at turn 2's reply's last page, 672");
}

// #1155: a start that waits beside lanes in service, short of the host's margin, has the first lane that ends, before
// the start sent after it and the other lane's end: the lanes keep their states from the host's passes for the start,
// as SGLang admits a request only where its state fits and vLLM preempts no running request for a waiting one, so a
// start waits at most for the first lane to end.
void testAWaitingStartHasTheFirstLaneThatEnds() {
  ReplyBand band(Tier::None, 2);
  test::EngineHarness &h = band.h;
  band.submit(1, tokensFrom(1), 200);
  band.submit(2, tokensFrom(701), 900);
  band.runUntil([&] { return h.events.outputs.contains(1) && h.events.outputs.contains(2); },
                "the lanes did not decode");
  band.shortHost(true);
  band.submit(3, tokensFrom(1'401), 20);
  band.submit(4, tokensFrom(2'101), 20);
  const auto started = [&](uint64_t id) {
    return std::ranges::find(h.events.startIds, id) != h.events.startIds.end();
  };
  band.runUntil([&] { return started(3) || h.events.usage.contains(2); }, "neither the start nor the lane went on");
  band.shortHost(false);
  require(started(3) && h.events.usage.contains(1) && !h.events.usage.contains(2) && !started(4),
          "the waiting start did not have the first lane that ended");
  band.runUntil([&] { return h.events.usage.size() == 4; }, "the requests did not all complete");
}

// #1155: a lane's state is the state it goes back to, ordinary or not. A chat whose client renders no reply back
// starts its turn 2 from turn 1's replay point (32), an ordinary state, and prefills 3,000 tokens of its own short of
// the host's margin: the host's passes leave that point, the lane's to resume from should it be suspended, as they
// leave a prefill's checkpoint, until the lane publishes a state past it (its replay point, 3,072). Only the lane's
// latest checkpoint was its state: the host's first pass took the point, and 1.8.0 kept it only from the tails.
void testAChatsTurnKeepsTheOrdinaryStateItResumedFrom() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  const std::vector<uint32_t> first = band.converse(1, tokensFrom(1), 300);
  std::vector<uint32_t> prompt = tokensFrom(1);
  prompt.resize(first.size(), 43);
  prompt.resize(prompt.size() + 2'760, 500);
  const uint64_t point = test::stateAt(h.cache, first, 32);
  require(point && !h.cache.checkpointState(point), "fixture: turn 1's replay point is no ordinary state");
  band.submit(2, prompt, 1);
  band.runUntil([&] { return std::ranges::find(h.events.startIds, uint64_t{2}) != h.events.startIds.end(); },
                "turn 2 did not start");
  require(band.start(2) == 32, "fixture: turn 2 resumed at " + std::to_string(band.start(2)));
  band.shortHost(true);
  uint32_t passes = 0;
  for (; passes < 200 && h.engine.snapshot().replayStatePublications < 2; ++passes) {
    require(h.cache.stateResident(point),
            "the host's pass " + std::to_string(passes) + " took the state turn 2 resumed from, its lane's");
    band.step();
  }
  require(h.cache.laneState(2) != point, "turn 2's lane still holds the point it published a state past");
  band.shortHost(false);
  require(passes > 1, "fixture: turn 2's prefill took " + std::to_string(passes) + " passes");
  band.runUntil([&] { return h.events.usage.contains(2); }, "turn 2 did not complete");
}

// #1155: an idle conversation whose states went holds its chain's KV no more. A conversation's turn 2 renders turn
// 1's reply back, so its replay point (384) and its reply's last state (672) are its idle conversation's; once both
// leave, before any request ends or starts, optional work, which takes no idle conversation's chain, takes the KV of
// the chain, which no state restores through, as it takes any such KV. Counted as the idle conversation's still,
// it stayed out of every optional claim's reach, and the newest one's out of the host's own passes', until the next
// request ended or started.
void testAnIdleConversationsKvGoesOnceItsStatesLeft() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  const std::vector<uint32_t> second = band.converse(2, renderedBack(band.converse(1, tokensFrom(1), 300)), 300);
  for (const uint32_t at : {384U, 672U}) {
    const uint64_t state = test::stateAt(h.cache, second, at);
    require(state, "fixture: the conversation holds no state at " + std::to_string(at));
    h.cache.invalidateState(state);
  }
  band.pass();
  const FreeResult freed =
      test::freeFromCache(h.cache, {.cls = ClaimClass::Optional, .requestId = 99, .timing = NeedTiming::Immediate},
                          {.pages = 1});
  require(freed.gave(), "optional work took no KV of an idle conversation whose states left");
}

// #1155: two replies decoding side by side short of the host's margin each keep their own state: neither's capture
// takes the other's, and each next turn resumes at its reply's last page (352).
void testTwoRepliesKeepTheirStatesFromEachOtherShortOfTheMargin() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  for (const uint32_t first : {1U, 701U})
    band.submit(first, tokensFrom(first), 300);
  band.runUntil([&] { return band.captured(1).size() >= 2 && band.captured(701).size() >= 2; },
                "the replies captured no two states each");
  band.shortHost(true);
  band.runUntil([&] { return h.events.usage.contains(1) && h.events.usage.contains(701); },
                "the replies did not complete");
  band.shortHost(false);
  for (const uint32_t first : {1U, 701U}) {
    std::vector<uint32_t> prompt = tokensFrom(first);
    prompt.resize(360, 42);
    static_cast<void>(band.converse(first + 1, renderedBack(prompt), 1));
    require(band.start(first + 1) == 352, "a reply's next turn resumed at " + std::to_string(band.start(first + 1)));
  }
}

// #1155 over seeded agent conversations: two conversations side by side, five turns each of a 400- to 800-token reply
// that the next turn renders back with a tool output, every turn after the first decoding short of the host's
// margin, the tokens a cycle keeps drawn from 1 to 8 each cycle as DFlash2's vary. The two replies of a turn are as
// long and keep as many tokens a cycle, so that both lanes stay in service while the host's passes run (an ended
// one's cache, KV and all, would go to them before its next turn), at positions 10 tokens apart. Each next turn
// resumes within a few pages of the reply before it, the pages after its last cycle one token short of a page, about
// one cycle in the tokens a cycle keeps; 1.8.0 resumed at the turn's replay point, a whole reply short. Every count
// that covered its claim freed what it counted.
void testAgentTurnsShortOfTheMarginResumeNearTheirReplies() {
  for (const uint64_t seed : {1U, 2U, 3U}) {
    ReplyBand band;
    test::EngineHarness &h = band.h;
    std::mt19937_64 random(seed);
    std::uniform_int_distribution<uint32_t> kept(1, 8), replies(400, 800);
    std::array<std::vector<uint32_t>, 2> prompts{tokensFrom(1), tokensFrom(5001, 70)};
    uint64_t recomputed = 0, resumes = 0, worst = 0;
    for (uint32_t turn = 1; turn <= 6; ++turn) {
      const uint32_t output = turn == 6 ? 1 : replies(random);
      const auto id = [&](uint32_t each) { return uint64_t{each * 100 + turn}; };
      for (uint32_t each = 0; each < 2; ++each)
        band.submit(id(each), prompts[each], output);
      const auto done = [&] { return h.events.usage.contains(id(0)) && h.events.usage.contains(id(1)); };
      for (uint32_t step = 0; step < 20'000 && !done(); ++step) {
        const auto out = h.events.outputs.find(id(0));
        if (turn > 1 && turn < 6 && out != h.events.outputs.end() && h.events.outputs.contains(id(1)))
          band.shortHost(true);
        const uint32_t left =
            output - (out == h.events.outputs.end() ? 0 : static_cast<uint32_t>(out->second.size()));
        h.model.decodeTokens = std::min(kept(random), std::max(left, 1U));
        band.step();
      }
      require(done(), "seed " + std::to_string(seed) + ": turn " + std::to_string(turn) + " did not complete");
      band.shortHost(false);
      for (uint32_t each = 0; each < 2; ++each) {
        if (turn >= 3) {
          // The tokens past the state it resumed from, the tool output's 41 aside.
          const uint64_t end = prompts[each].size() - 41;
          const uint64_t lost = end - std::min<uint64_t>(end, band.start(id(each)));
          recomputed += lost;
          worst = std::max(worst, lost);
          ++resumes;
        }
        prompts[each].resize(prompts[each].size() + output, 42);
        prompts[each] = renderedBack(prompts[each]);
      }
    }
    const MemoryLedger::CountChecks checks = h.governor->snapshot().countChecks;
    const std::string numbers = "seed " + std::to_string(seed) + ": " + std::to_string(recomputed / resumes) +
                                " tokens a turn past its last state, at most " + std::to_string(worst) + ", over " +
                                std::to_string(resumes) + " turns; counts covered " +
                                std::to_string(checks.coveredRuns) + ", overcounted " +
                                std::to_string(checks.overcountedRuns) + ", short releases " +
                                std::to_string(checks.shortReleases);
    std::printf("agent turns short of the margin, %s\n", numbers.c_str());
    require(recomputed / resumes < 6 * 32 && worst < 24 * 32 && !checks.overcountedRuns && !checks.shortReleases,
            numbers);
  }
}

// #1155 on a windowed layout, whose states restore through their tails' window units (Qwen4's): short of the host's
// margin a reply captures each page in its own latest state's buffers, each state it publishes holding its tail,
// and the next turn resumes at the reply's last page.
void testAWindowedReplyKeepsItsStateShortOfTheMargin() {
  test::GovernedHost host;
  test::TestKvStorage storage(1536, 4096, 4);
  host.through(storage);
  KvPool pool(storage, 0);
  engine::Cache cache(pool, nullptr, nullptr, std::nullopt, CacheWindowPolicy{2, 2});
  // The fake marks no decoded rows in its pages (Executor::kv), so it checks no window a next turn reads past
  // its prompt; the cache checks its own between commands.
  Executor model;
  model.windowPages = 2;
  model.unitPages = 2;
  model.decodeFinishes = false;
  host.bookStates(model);
  Events events;
  engine::Engine engine(host.connect({}), cache, model, events);
  guardReleases(storage, engine);
  double now = 1;
  const auto run = [&](const std::function<bool()> &done, const char *what) {
    for (uint32_t each = 0; each < 20'000 && !done(); ++each) {
      if (!engine.commandInFlight()) {
        engine.collectLandings(now);
        static_cast<void>(host.governor.controlPass(now));
      }
      static_cast<void>(engine.tick(now));
      if (!engine.commandInFlight())
        cache.checkInvariants();
      now += kHostSettleMilliseconds;
    }
    require(done(), what);
  };
  const auto submit = [&](uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
    EngineRequest turn = request(id, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = output;
    turn.deadlineMilliseconds = 1e12;
    engine.submit(std::move(turn));
  };
  const auto captured = [&] {
    return std::ranges::count_if(model.captures, [](const Executor::Capture &each) {
      return each.requestId == 1 && each.end > 60;
    });
  };
  std::vector<uint32_t> prompt = tokensFrom(1);
  submit(1, prompt, 300);
  run([&] { return captured() >= 2; }, "the reply captured no two states");
  host.pause(true);
  run([&] { return events.usage.contains(1); }, "the reply did not complete");
  host.pause(false);
  prompt.resize(360, 42);
  submit(2, renderedBack(prompt), 1);
  run([&] { return events.usage.contains(2); }, "the next turn did not complete");
  require(events.starts.back() == 352,
          "a windowed reply's next turn resumed at " + std::to_string(events.starts.back()));
}

// macOS's critical pressure takes a decoding lane's state as it did before #1155's change, by the host and work not
// optional: an optional claim there, another lane's capture or prefill state's, keeps it, and the host's pass then
// gives the host the lane's latest reply state with the rest. With room again the chain starts over, and the next
// turn resumes at the reply's last page. Under 1.8.0 every optional claim but a capture took it there.
void testCriticalPressureTakesAReplysStateAsBefore() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  band.submit(1, tokensFrom(1), 300);
  band.runUntil([&] { return band.captured(1).size() >= 2 && !h.engine.commandInFlight(); },
                "the reply captured no two states");
  const uint32_t head = band.captured(1).back();
  band.setPressure(MemoryPressure::Critical);
  MemoryLedger &ledger = h.governor->ledger();
  const ClaimId optional = ledger.open({.cls = ClaimClass::Optional, .requestId = 2});
  static_cast<void>(ledger.free(optional, {.hostRefused = true, .stateBuffers = 1}, 0, MemoryPressure::Critical));
  ledger.close(optional);
  require(h.cache.stateResident(h.cache.blockAt(1, head)),
          "optional work under critical pressure took the decoding lane's latest reply state");
  band.pass();
  require(!h.cache.stateResident(h.cache.blockAt(1, head)),
          "the host's pass under critical pressure kept the decoding lane's latest reply state");
  band.setPressure(MemoryPressure::Normal);
  band.runUntil([&] { return h.events.usage.contains(1); }, "the reply did not complete");
  std::vector<uint32_t> prompt = tokensFrom(1);
  prompt.resize(360, 42);
  static_cast<void>(band.converse(2, renderedBack(prompt), 1));
  require(band.start(2) == 352, "after critical pressure the next turn resumed at " + std::to_string(band.start(2)));
}

// #1155 in the host's band above its margin, where the host refuses optional work but admits work in service, with the
// engine at its own limit: work in service there, a lane's KV growth, takes the idle conversations' states before a
// decoding lane's latest reply state, with no SSD tier and one whose write budget is spent, and the chain goes on,
// capturing each page to its last, where the next turn resumes. 1.8.0 took the reply's state first there: a lane's
// recovery point went before what else was lost. Where a tier writes the idle states, what frees with no write goes
// first in each claim's order (ReclaimPhase), the reply's state among it, as before.
void aReplyAboveTheMarginKeepsItsChain(Tier tier) {
  test::EngineHarness h({.pages = 1024, .pageBytes = 16, .extentPages = 4, .memory = test::FakeMemory::Config{},
                         .limits = {.limitBytes = 1280}});
  const std::string label = tier == Tier::None ? "no tier: " : tier == Tier::Writes ? "a tier: " : "its writes spent: ";
  if (tier != Tier::None) {
    h.model.offloadTier = std::make_shared<test::OffloadControl>();
    h.model.offloadTier->ready = true;
    h.model.offloadTier->spent = tier == Tier::Spent;
  }
  h.model.restoreControl->ready = true;
  h.model.decodeFinishes = false;
  const auto converse = [&](uint64_t id, const std::vector<uint32_t> &prompt, uint32_t output) {
    EngineRequest turn = request(id, prompt);
    turn.generationPromptTokens = 7;
    turn.maxNewTokens = output;
    turn.deadlineMilliseconds = 1e12;
    h.engine.submit(std::move(turn));
    h.runUntil([&] { return h.events.usage.contains(id); }, "a turn did not complete");
  };
  // An empty store that would grow a unit, so the band lasts to the margin and a unit past it, and the replay points
  // of 20 idle conversations in the limit, as AtTheWall's.
  test::FakeElasticPool experts("experts", *h.memory, 4096, 0, 1, 1, 0);
  static_cast<void>(h.governor->ledger().addPool(experts));
  for (uint64_t id = 100; id < 120; ++id)
    converse(id, std::vector<uint32_t>(72, static_cast<uint32_t>(900 + id)), 1);
  require(h.governor->snapshot().headroomBytes < 64, "fixture: the room still holds a state");
  const auto idle = [&] {
    uint32_t resident = 0;
    for (uint64_t id = 100; id < 120; ++id)
      resident += h.cache.stateResident(
          test::stateAt(h.cache, std::vector<uint32_t>(72, static_cast<uint32_t>(900 + id)), 64));
    return resident;
  };
  experts.regrows = true;
  test::FakeMemory &memory = *h.memory;
  const auto leave = [&](int64_t past) {
    memory.setHost(memory.hostBytes() - memory.total() - test::GovernorLimits{}.hostSpareReserveBytes -
                       static_cast<uint64_t>(static_cast<int64_t>(kHostMarginBytes) + past),
                   MemoryPressure::Normal);
    static_cast<void>(h.governor->evaluate());
  };
  leave(-16);
  leave(192);
  require(!h.governor->snapshot().hostGrowthAllowed, "fixture: the host is not in its band");
  EngineRequest turn = request(1, tokensFrom(1));
  turn.generationPromptTokens = 7;
  turn.maxNewTokens = 300;
  turn.deadlineMilliseconds = 1e12;
  h.engine.submit(std::move(turn));
  const auto pages = [&] {
    std::vector<uint32_t> captured;
    for (const Executor::Capture &capture : h.model.captures)
      if (capture.requestId == 1 && capture.end > 60)
        captured.push_back(capture.tokens);
    return captured;
  };
  h.runUntil([&] { return pages().size() >= 3 && !h.engine.commandInFlight(); }, "the reply captured no three states");
  // Work in service, which the host admits, takes what the limit lacks a state's bytes at a time.
  const uint64_t head = h.cache.blockAt(1, pages().back());
  const uint32_t before = idle();
  MemoryLedger &ledger = h.governor->ledger();
  const ClaimId growth = ledger.open({.cls = ClaimClass::InService, .requestId = 1});
  for (uint32_t each = 0; each < 4 && h.cache.stateResident(head); ++each)
    static_cast<void>(ledger.free(growth, {.bytes = 64, .kv = true}, 0, MemoryPressure::Normal));
  ledger.close(growth);
  require(h.cache.stateResident(head) && idle() < before,
          label + "work in service took " + std::to_string(before - idle()) + " idle conversations' states and " +
              (h.cache.stateResident(head) ? "left" : "took") + " the decoding lane's latest reply state");
  h.runUntil([&] { return h.events.usage.contains(1); }, label + "the reply did not complete");
  require(!h.governor->snapshot().hostGrowthAllowed && h.governor->snapshot().hostHeadroomBytes >= kHostMarginBytes,
          "fixture: the host left its band above the margin");
  const std::vector<uint32_t> captured = pages();
  require(captured.back() == 352, label + "after work in service took its latest state the reply's last capture was at " +
                                      std::to_string(captured.back()) + ", not its last page, 352");
  std::vector<uint32_t> prompt = tokensFrom(1);
  prompt.resize(360, 42);
  converse(2, renderedBack(prompt), 1);
  require(h.events.starts.back() == 352, label + "the next turn resumed at " + std::to_string(h.events.starts.back()));
}

void testAReplyAboveTheMarginKeepsItsChainWhileIdleStatesLast() {
  for (const Tier tier : {Tier::None, Tier::Spent})
    aReplyAboveTheMarginKeepsItsChain(tier);
}

// #1155: a seed that is a checkpoint, the opportunistic last state of a turn 1 that ended with room to spare, stays
// its lane's through turn 2's prefill short of the host's margin, from its start on: the replay point the host
// refuses passes the host on its in-service exemption rather than take it, and a prefill checkpoint (6,000 tokens of
// tool output past turn 1's reply, one at 4,096) does not retire it, as it is never the lane's latest checkpoint. Turn
// 2's chain starts from it at its first capture in a cycle sure to reach its page, and turn 3 resumes at turn 2's last
// page. Under 1.8.0 the replay point took it, and turn 3 resumed at turn 2's replay point.
void testASeedThatIsACheckpointOutlivesItsPrefillShortOfTheMargin() {
  for (const uint32_t tool : {40U, 6'000U}) {
    ReplyBand band;
    test::EngineHarness &h = band.h;
    const std::string label = std::to_string(tool) + " tokens of tool output: ";
    std::vector<uint32_t> prompt = band.converse(1, tokensFrom(1), 300);
    const uint64_t seed = test::stateAt(h.cache, prompt, 352);
    require(seed && h.cache.checkpointState(seed), label + "fixture: turn 1's last state is no checkpoint");
    prompt.push_back(198);
    prompt.resize(prompt.size() + tool, 500);
    bool seeded = true;
    h.model.beginObserver = [&] {
      if (h.model.lastBeginId == 2)
        band.shortHost(true);
    };
    band.submit(2, prompt, 300);
    band.runUntil(
        [&] {
          if (band.captured(2).empty() && h.events.outputs.contains(2))
            seeded = seeded && h.cache.stateResident(seed);
          return h.events.usage.contains(2);
        },
        label + "turn 2 did not complete");
    band.shortHost(false);
    h.model.beginObserver = nullptr;
    require(band.start(2) == 352, label + "fixture: turn 2 resumed at " + std::to_string(band.start(2)));
    require(seeded, label + "turn 2's seed went before its reply's first capture");
    prompt.resize(prompt.size() + 300, 42);
    const uint32_t last = static_cast<uint32_t>(prompt.size()) / 32 * 32;
    static_cast<void>(band.converse(3, renderedBack(prompt), 1));
    require(band.start(3) == last, label + "turn 3 resumed at " + std::to_string(band.start(3)) +
                                       ", not at turn 2's last page, " + std::to_string(last));
  }
}

// #1155: a lane keeps the reply state it resumed from through its replay short of the host's margin. Alone in the
// model's one lane, it decodes a reply with room to spare, its captures refused past 2,112, until a Foreground request
// takes its lane past 4,560: it keeps its reply's newest state (Cache::keepReply). Once the arrival ends it resumes
// from that state, and from its resume on the host is short of its margin: the host's passes leave that state, its
// lane's, until its replay publishes the next from its buffers, and its decode there goes on from that one's, so the
// next turn resumes at the reply's last page. Under 1.8.0 the host's pass took the state the lane resumed from, and
// the next turn resumed at the replay's end (4,544).
void testAResumedReplyKeepsItsStateThroughItsReplayShortOfTheMargin() {
  ReplyBand band(Tier::None, 1);
  test::EngineHarness &h = band.h;
  const auto held = [&] { return static_cast<uint32_t>(60 + h.events.outputs[1].size()); };
  h.model.decodeTokens = 16;
  h.model.reservationRoom = [&] { return held() < 2112; };
  band.submit(1, tokensFrom(1), 6000);
  band.runUntil([&] { return held() >= 4560 && !h.engine.commandInFlight(); }, "the reply did not reach 4,560");
  h.model.reservationRoom = nullptr;
  h.model.decodeTokens = 1;
  EngineRequest arriving = request(5, std::vector<uint32_t>(9, 5));
  arriving.priority = RequestPriority::Foreground;
  arriving.deadlineMilliseconds = 1e12;
  h.engine.submit(std::move(arriving));
  band.runUntil([&] { return h.model.suspensions == 1 && !h.engine.commandInFlight(); },
                "the arrival did not take the reply's lane");
  std::vector<uint32_t> reply = tokensFrom(1);
  reply.resize(6060, 42);
  const uint64_t kept = test::stateAt(h.cache, reply, 2112);
  require(kept, "fixture: the suspended lane kept no state at 2,112");
  bool shorted = false, replayed = false;
  uint32_t passesInReplay = 0;
  uint64_t publications = 0;
  band.runUntil(
      [&] {
        if (h.model.resumptions == 1 && !shorted) {
          band.shortHost(true);
          shorted = true;
          publications = h.cache.snapshot().stateCache.publications;
        }
        // Until its replay publishes a state, which retires it.
        const std::vector<ActiveRequestSnapshot> active = h.engine.snapshot().activeRequests;
        const auto lane = std::ranges::find(active, 1, &ActiveRequestSnapshot::id);
        if (shorted && lane != active.end() && lane->phase == Phase::Prefill &&
            h.cache.snapshot().stateCache.publications == publications) {
          require(h.cache.stateResident(kept), "a host's pass short of the margin took the state the lane resumed "
                                               "from during its replay");
          ++passesInReplay;
        }
        replayed = replayed || (shorted && lane != active.end() && lane->phase == Phase::Decode);
        return h.events.usage.contains(1);
      },
      "the reply did not complete");
  band.shortHost(false);
  require(passesInReplay >= 1, "fixture: the host ran " + std::to_string(passesInReplay) +
                                  " passes in the replay before its state");
  require(replayed && h.model.resumptions == 1, "fixture: the lane did not resume and decode once");
  static_cast<void>(band.converse(2, renderedBack(reply), 1));
  require(band.start(2) == 6048, "the next turn resumed at " + std::to_string(band.start(2)) +
                                     ", not at the reply's last page, 6,048");
}

// #1155: a reply short of the host's margin stopped while a cycle is in flight. Stopped in a cycle short of its page,
// its chain head stays through the drain, and the next turn resumes there, at the page before (224). Stopped in the
// cycle sure to reach its page, whose capture took the chain head's buffers, the capture goes with the drain and the
// turn ends with no reply state: the next turn resumes at its prompt's replay point (32), where 1.8.0 resumed at the
// last state captured with room to spare. Under 1.8.0 a reply short of the margin captured no page.
void testAStopInFlightShortOfTheMargin() {
  for (const bool sure : {false, true}) {
    ReplyBand band;
    test::EngineHarness &h = band.h;
    const std::string label = sure ? "stopped in the cycle sure to reach its page: "
                                   : "stopped in a cycle short of its page: ";
    const auto held = [&] { return static_cast<uint32_t>(60 + h.events.outputs[1].size()); };
    band.submit(1, tokensFrom(1), 300);
    band.runUntil([&] { return band.captured(1).size() >= 2 && !h.engine.commandInFlight(); },
                  label + "the reply captured no two states");
    band.shortHost(true);
    band.runUntil([&] { return held() == (sure ? 255U : 244U) && !h.engine.commandInFlight(); },
                  label + "the reply did not reach its stop");
    h.model.holdDecodeUntil = std::make_shared<std::atomic<bool>>(false);
    band.step();
    require(h.engine.commandInFlight(), label + "fixture: the cycle was not held in flight");
    h.engine.stop(1);
    *h.model.holdDecodeUntil = true;
    for (uint32_t each = 0; each < 100 && !h.events.usage.contains(1); ++each)
      if (!h.tick())
        h.advanceTo(h.now() + 1);
    require(h.events.usage.contains(1), label + "the reply did not end");
    band.shortHost(false);
    std::vector<uint32_t> prompt = tokensFrom(1);
    prompt.resize(held(), 42);
    static_cast<void>(band.converse(2, renderedBack(prompt), 1));
    require(band.start(2) == (sure ? 32U : 224U), label + "the next turn resumed at " + std::to_string(band.start(2)));
  }
}

// #1155: a seed may be a junction another conversation shares. Conversations X and Y share 3,008 tokens, where Y's
// start leaves a junction; the states past it of both are gone (invalidated), so X's next turn, rendering X's reply
// back, resumes at the junction, its seed, short of the host's margin through its prefill. The host's passes leave
// it to X, whose decode then has room, and Y's next turn resumes there. Under 1.8.0 the host's passes took it, and
// Y's next turn resumed at 0: a junction seed leaves the other conversation no less than 1.8.0 did.
void testAJunctionSeedLeavesTheOtherConversationItsReuse() {
  ReplyBand band;
  test::EngineHarness &h = band.h;
  constexpr uint32_t kShared = 3008;
  std::vector<uint32_t> x = tokensFrom(1, kShared), y = tokensFrom(1, kShared);
  for (uint32_t each = 0; each < 40; ++each)
    x.push_back(100'001 + each), y.push_back(200'001 + each);
  x = band.converse(1, x, 100);
  y = band.converse(2, y, 50);
  const uint64_t junction = test::stateAt(h.cache, x, kShared);
  require(junction && test::stateAt(h.cache, y, kShared) == junction,
          "fixture: Y's start left no junction at " + std::to_string(kShared));
  for (const std::vector<uint32_t> *tokens : {&x, &y})
    for (uint32_t boundary = kShared + 32; boundary <= tokens->size(); boundary += engine::KvCache::pageTokens)
      if (const uint64_t state = test::stateAt(h.cache, *tokens, boundary))
        h.cache.invalidateState(state);
  h.model.beginObserver = [&] {
    if (h.model.lastBeginId == 3)
      band.shortHost(true);
  };
  band.submit(3, renderedBack(x), 100);
  band.runUntil([&] { return h.events.outputs.contains(3); }, "X's next turn did not decode");
  band.shortHost(false);
  h.model.beginObserver = nullptr;
  band.runUntil([&] { return h.events.usage.contains(3); }, "X's next turn did not complete");
  require(band.start(3) == kShared, "fixture: X's next turn resumed at " + std::to_string(band.start(3)));
  static_cast<void>(band.converse(4, renderedBack(y), 1));
  require(band.start(4) == kShared,
          "Y's next turn resumed at " + std::to_string(band.start(4)) + ", not at the junction");
}

// #1155's seed is a conversation's that renders its replies back, on a model that captures states in its decode: a
// turn that renders the reply before it otherwise (a client that drops reasoning), or one on a model that captures
// none, holds no state as its lane's through its prefill short of the host's margin, and the state it resumed from,
// turn 1's replay point, goes before its decode, as under 1.8.0. A turn that renders it back keeps it.
void testATurnHoldsASeedOnlyWhereItRendersItsReplyBack() {
  enum class Turn { RendersBack, RendersOtherwise, CapturesNone };
  for (const Turn turn : {Turn::RendersBack, Turn::RendersOtherwise, Turn::CapturesNone}) {
    ReplyBand band;
    test::EngineHarness &h = band.h;
    const std::string label = turn == Turn::RendersBack        ? "rendered back: "
                              : turn == Turn::RendersOtherwise ? "rendered otherwise: "
                                                               : "no capture in decode: ";
    h.model.decodeStateCaptures = turn != Turn::CapturesNone;
    std::vector<uint32_t> prompt = renderedBack(band.converse(1, tokensFrom(1), 300));
    if (turn == Turn::RendersOtherwise)
      std::fill_n(prompt.begin() + 60, 300, 43);
    const uint32_t resumes = turn == Turn::RendersBack ? 352 : 32;
    const uint64_t resumed = test::stateAt(h.cache, prompt, resumes);
    require(resumed, label + "fixture: no state at " + std::to_string(resumes));
    h.model.beginObserver = [&] {
      if (h.model.lastBeginId == 2)
        band.shortHost(true);
    };
    band.submit(2, prompt, 300);
    band.runUntil([&] { return h.events.outputs.contains(2); }, label + "turn 2 did not decode");
    require(band.start(2) == resumes, label + "fixture: turn 2 resumed at " + std::to_string(band.start(2)));
    require(turn != Turn::RendersBack || h.cache.stateResident(resumed), label + "the seed went before its reply's decode");
    band.runUntil([&] { return h.events.usage.contains(2); }, label + "turn 2 did not complete");
    // A model that captures no state in decode has no claim of its decode take it; until the next control pass
    // the state is a queued chain's, which a need the host refused leaves.
    require(turn != Turn::RendersOtherwise || !h.cache.stateResident(resumed),
            label + "the state it resumed from stayed through its turn");
    band.shortHost(false);
    h.model.beginObserver = nullptr;
  }
}

// A request that has not started ranks by the work its start restores: a cold start neither outranks a lane in
// prefill of its priority nor holds room that lane waits for.
void testAStartRanksByTheWorkItHolds() {
  test::EngineHarness harness({.pages = 256, .memory = test::FakeMemory::Config{}});
  EngineRequest lane = request(1, std::vector<uint32_t>(4000, 1));
  lane.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(lane));
  harness.runUntil(
      [&] {
        const EngineSnapshot counts = harness.engine.snapshot();
        return !counts.activeRequests.empty() && counts.activeRequests.front().promptProcessed != 0 &&
               !harness.engine.commandInFlight();
      },
      "the long prompt did not run its first command");
  const auto rank = [&](uint64_t id) -> std::optional<ClaimRank> {
    for (const auto &[_, state] : harness.governor->ledger().claims())
      if (state.spec.requestId == id)
        return state.spec.rank;
    return std::nullopt;
  };
  std::optional<ClaimRank> started;
  harness.model.beginObserver = [&] {
    if (harness.model.lastBeginId == 2 && !started)
      started = rank(2);
  };
  EngineRequest start = request(2, std::vector<uint32_t>(3000, 2));
  start.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(start));
  harness.runUntil([&] { return started.has_value(); }, "the start was never attempted");
  require(started->completedTokens == 0,
          "a cold start's claim counted " + std::to_string(started->completedTokens) +
              " tokens of its prompt as completed work");
}

// Five cached one-page blocks under states on disk in a pool the budget
// holds to two extents, three pages free: evicting a block starts a
// demotion whose page comes back once its copy lands (tier.complete()).
struct LandingPages {
  LandingPages() {
    storage.budgetPages = 8;
    tier.transferLimit = 8;
    model.decodeFinishes = false;
    guardReleases(storage, engine);
    test::cacheBlocksUnderDiskStates(cache, 5);
    require(pool.freePageCount() == 3 && tier.demotions == 0, "the fixture's pages are off");
  }
  // A decoding lane of two pages whose fourth page waits for a demotion,
  // its claim holding the page that lands.
  void waitingDecoder(uint64_t id) {
    EngineRequest waiter = request(id, std::vector<uint32_t>(64, static_cast<uint32_t>(id)));
    waiter.maxNewTokens = 64;
    waiter.deadlineMilliseconds = 1e9;
    engine.submit(std::move(waiter));
    test::tickUntil(engine, now, [&] { return tier.demotions != 0 && !engine.commandInFlight(); },
                    "the decoding lane's growth did not wait for a demotion");
    require(pool.freePageCount() == 0 && governor().ledger().claimWaiting() && events.outputs[id].size() < 64,
            "the decoding lane does not wait on its claim for the page landing");
  }
  [[nodiscard]] MemoryGovernor &governor() const { return *config.governor; }
  // The KV pages the request holds, none before its lane begins.
  [[nodiscard]] size_t pages(uint64_t id) const {
    for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
      if (active.id == id && active.phase != Phase::Queued && active.phase != Phase::WaitingResources)
        return cache.pageTable(id).pages.size();
    return 0;
  }
  // Whether the request is listed as waiting for resources (suspended).
  [[nodiscard]] bool suspended(uint64_t id) const {
    for (const ActiveRequestSnapshot &active : engine.snapshot().activeRequests)
      if (active.id == id)
        return active.phase == Phase::WaitingResources;
    return false;
  }

  test::TestKvStorage storage{16, 4096, 4};
  KvPool pool{storage, 0};
  test::TestKvTier tier;
  engine::Cache cache{pool, &tier, test::ampleDiskBudget()};
  Executor model;
  Events events;
  const EngineConfig config = test::engineConfig({.maxContext = 102400});
  engine::Engine engine{config, cache, model, events};
  double now = 1;
};

// Memory on its way to a waiting claim lands for it: a claim ranked below cannot take it while it waits, one ranked
// above can, so prefills cannot starve waiting decoders.
void testLandingPaysItsOwnerFirst() {
  {
    // A prefill ranks below a decoding lane of its priority: arriving while
    // the decoder waits for its landing, it takes none of it, and the
    // decoder never gives way.
    LandingPages landing;
    landing.waitingDecoder(1);
    landing.engine.submit(request(2, std::vector<uint32_t>(31, 2)));
    bool decoderSuspended = false;
    for (uint32_t step = 0; step < 400 && !idle(landing.engine); ++step) {
      static_cast<void>(landing.engine.tick(landing.now++));
      landing.tier.complete();
      decoderSuspended = decoderSuspended || landing.suspended(1);
      require(landing.pages(2) == 0 || landing.pages(1) >= 4 || landing.pool.freePageCount() != 0,
              "a prefill ranked below the waiting decoder took the page that landed for it");
    }
    require(idle(landing.engine) && !decoderSuspended && landing.events.failedCount == 0 &&
                landing.events.outputs[1].size() == 64 && landing.events.usage.contains(2),
            "the waiting decoder gave way to a prefill ranked below it, or the requests did not end");
  }
  {
    // A Foreground prompt ranks above a Normal decoder that waits: the room
    // the decoder's claim holds does not hold it back, and it runs first.
    LandingPages landing;
    landing.waitingDecoder(1);
    const size_t decoded = landing.events.outputs[1].size();
    EngineRequest foreground = request(2, std::vector<uint32_t>(31, 2));
    foreground.priority = RequestPriority::Foreground;
    foreground.deadlineMilliseconds = 1e9;
    landing.engine.submit(std::move(foreground));
    for (uint32_t step = 0; step < 400 && !landing.events.usage.contains(2); ++step) {
      static_cast<void>(landing.engine.tick(landing.now++));
      landing.tier.complete();
    }
    require(landing.events.usage.contains(2) && landing.events.outputs[1].size() == decoded,
            "a Foreground prompt waited behind the room a Normal decoder's claim holds");
    for (uint32_t step = 0; step < 400 && !idle(landing.engine); ++step) {
      static_cast<void>(landing.engine.tick(landing.now++));
      landing.tier.complete();
    }
    require(idle(landing.engine) && landing.events.failedCount == 0 && landing.events.outputs[1].size() == 64,
            "the decoder did not finish after the Foreground prompt");
  }
}

// A start that waits for the SSD cache's quota is no memory claim: nothing holds room for it, and the expert store
// regrows after the quiet period.
void testQuotaWaitIsNotAMemoryClaim() {
  Spilling spill(10);
  test::FakeElasticPool experts("experts", spill.host.memory, 4096, 1, 4, 8, 3);
  spill.model.experts = &experts;
  static_cast<void>(spill.host.governor.ledger().addPool(experts));
  // The first request commits 8 of the 10 slots; the second needs 4 for its
  // prompt and a page of output, and waits for them.
  spill.engine.submit(Spilling::prompt(1, 1, 2, 191));
  spill.runUntil([&] { return spill.events.outputs.contains(1); }, "the first request did not decode");
  spill.engine.submit(Spilling::prompt(2, 2, 3, 200));
  spill.runUntil([&] { return spill.engine.resourceWaitSnapshot(spill.now).diskQuota == 1; },
                 "the second request did not wait for the quota");
  for (int step = 0; step < 8; ++step) {
    static_cast<void>(spill.engine.tick(spill.now++));
    spill.tier.complete();
    const MemoryGovernorSnapshot memory = spill.host.governor.snapshot();
    require(spill.engine.resourceWaitSnapshot(spill.now).diskQuota == 1 &&
                !spill.host.governor.ledger().claimWaiting() && memory.claims.waiting == 0,
            "a start waiting for the SSD cache's quota waits for memory");
    if (!spill.engine.commandInFlight())
      static_cast<void>(spill.host.governor.controlPass(spill.now));
  }
  static_cast<void>(spill.host.governor.controlPass(spill.now + 1000.0 * kRegrowQuietSeconds));
  require(experts.shrinks == 0 && experts.units() == 4,
          "the expert store did not grow back while only the quota kept a start waiting: units " +
              std::to_string(experts.units()));
  spill.runUntilIdle();
  require(spill.events.completedCount == 2 && spill.events.failedCount == 0,
          "the start did not run once the quota it waited for came back");
}

// A state only on disk at `prompt`'s 64 tokens, over KV the cache holds in
// memory, built in a start's Floor claim as a start that adopts a
// persistent cache builds it.
void cacheDiskState(test::EngineHarness &harness, const std::vector<uint32_t> &prompt) {
  const test::ClaimScope start(*harness.governor, ClaimClass::Floor);
  harness.cache.beginRequest(999);
  require(harness.cache.ensureTokens(999, 64).granted(), "the disk state's KV was not allocated");
  test::demoteState(harness.cache, test::publishBlocks(harness.cache, 999, prompt, 64));
  harness.cache.endRequest(999);
}

// A state restored from disk takes its RAM copy in an Optional claim of its request, between commands, so the next
// request on the prompt reads no disk.
void testARestoredStateIsPromotedInAClaim() {
  const std::vector<uint32_t> prompt(65, 17);
  {
    test::EngineHarness harness({.memory = test::FakeMemory::Config{}});
    cacheDiskState(harness, prompt);
    harness.model.restoreControl->ready = true;
    harness.engine.submit(harness.request(1, prompt));
    harness.runUntilIdle();
    harness.engine.submit(harness.request(2, prompt));
    harness.runUntilIdle();
    const StateCacheSnapshot states = harness.cache.snapshot().stateCache;
    require(harness.model.diskReads == 1 && states.promotions == 1 && harness.model.heldStateBytes == 64 &&
                harness.events.completedCount == 2 && harness.events.failedCount == 0,
            "a restored state was not promoted into memory its claim was admitted: disk reads " +
                std::to_string(harness.model.diskReads) + ", promotions " + std::to_string(states.promotions) +
                ", state bytes " + std::to_string(harness.model.heldStateBytes));
  }
  {
    test::EngineHarness harness({.memory = test::FakeMemory::Config{}});
    cacheDiskState(harness, prompt);
    const std::shared_ptr<std::atomic<bool>> release = harness.model.holdCommands();
    harness.engine.submit(harness.request(1, prompt));
    harness.engine.submit(harness.request(2, std::vector<uint32_t>(31, 2)));
    harness.runUntil([&] { return harness.engine.commandInFlight() && harness.model.diskReads == 1; },
                     "the restore did not start beside a command in flight", 100);
    harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
    harness.model.restoreControl->ready = true;
    static_cast<void>(harness.tick());
    const StateCacheSnapshot landed = harness.cache.snapshot().stateCache;
    require(harness.engine.commandInFlight() && landed.promotions == 0 && landed.promotionsSkipped == 0,
            "a restore that landed beside a command in flight gave up its copy before the command ended");
    harness.memory->release("limit", harness.memory->held("limit"));
    *release = true;
    harness.runUntilIdle();
    const StateCacheSnapshot states = harness.cache.snapshot().stateCache;
    require(harness.events.completedCount == 2 && harness.events.failedCount == 0 && states.promotions == 1 &&
                states.promotionsSkipped == 0,
            "a restore that landed beside a command in flight was not promoted once the command ended");
  }
}

// A lane below a waiting claim, refused an extent by the host, takes in place the pages it lacks beyond those held
// for the claim, and keeps its lane.
void testALaneBelowAWaitingClaimTakesWhatItLacksBeyondTheHeldPages() {
  test::EngineHarness harness({.memory = test::FakeMemory::Config{}});
  constexpr uint32_t page = KvCache::pageTokens;
  harness.engine.submit(harness.request(1, std::vector<uint32_t>(8 * page + 1, 7)));
  harness.runUntilIdle();
  harness.model.decodeFinishes = false;
  EngineRequest lane = harness.request(2, std::vector<uint32_t>(page + 1, 3));
  lane.maxNewTokens = 4 * page;
  harness.engine.submit(std::move(lane));
  harness.runUntil([&] { return harness.events.outputs.contains(2) && !harness.engine.commandInFlight(); },
                   "the lane did not decode");
  // The claim takes the landing alone: the cached chain, which costs
  // nothing at the harness's rates, is set aside meanwhile.
  MemoryLedger &ledger = harness.governor->ledger();
  LandingUnit landing(8 * harness.cache.bytesPerPage(kv::PageForm::Full));
  ledger.removeSource(harness.cache);
  ledger.addSource(landing);
  const ClaimId waiter = ledger.open({.cls = ClaimClass::InService, .rank = {.priority = 2}});
  const ClaimId below = ledger.open({.cls = ClaimClass::InService, .rank = {.priority = 1}});
  require(ledger.free(waiter, {.bytes = 8 * harness.cache.bytesPerPage(kv::PageForm::Full)}, 0, MemoryPressure::Normal)
                  .outcome == FreeOutcome::Pending &&
              ledger.claim(waiter).waiting && ledger.heldPages(below, 0)[0] == 8,
          "the Foreground claim did not wait for 8 pages' bytes");
  ledger.close(below);
  ledger.removeSource(landing);
  ledger.addSource(harness.cache);
  harness.memory->setHost(harness.memory->hostBytes() - (2ULL << 30) - kHostMarginBytes / 2, MemoryPressure::Normal);
  harness.runUntil(
      [&] {
        return harness.events.outputs.at(2).size() >= 2 * page || harness.engine.snapshot().resourceSuspensions;
      },
      "the lane neither decoded past its next page nor was suspended");
  const uint64_t suspensions = harness.engine.snapshot().resourceSuspensions;
  const uint32_t free = harness.pool.freePageCount(kv::PageForm::Full);
  require(suspensions == 0 && free >= 8,
          "a lane below a waiting claim refused an extent by the host did not take what it lacked beyond the held "
          "pages, or took them: " +
              std::to_string(suspensions) + " suspensions, " + std::to_string(free) + " free pages");
  ledger.close(waiter);
  harness.memory->setHost(test::FakeMemory::Config{}.otherBytes, MemoryPressure::Normal);
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0, "the lane did not finish");
}

// A command that captures a checkpoint and the prompt's replay point reserves both in the replay point's claim, and
// takes the checkpoint's buffers only when refused.
void testAReplayPointBesideACheckpointIsReservedInAClaim() {
  PassesUnderALimit passes(1ULL << 30);
  passes.submit(1, 6145, RequestPriority::Normal);
  passes.runUntil([&] { return idle(passes.engine); }, "the prompt did not finish");
  const EngineSnapshot counts = passes.engine.snapshot();
  require(test::capturedStates(passes.model, 1) ==
                  std::vector<std::pair<uint32_t, uint64_t>>{{4096, 6145}, {6144, 6145}} &&
              counts.checkpointPublications == 1 && counts.replayStatePublications == 1 &&
              passes.model.heldStateBytes == 128 && passes.events.usage.contains(1) &&
              passes.events.failedCount == 0,
          "the command did not capture the checkpoint and the replay point in buffers of their own: "
          "checkpoints " + std::to_string(counts.checkpointPublications) + ", replay points " +
              std::to_string(counts.replayStatePublications) + ", state bytes " +
              std::to_string(passes.model.heldStateBytes));
}

// Engines on one governor offer a shared cache to the ledger once, and an engine that ended leaves nothing of its
// own.
void testEnginesOnOneGovernorOfferTheCacheOnce() {
  test::GovernedHost host;
  test::TestKvStorage storage{64, 100, 4};
  KvPool pool{storage, 0};
  engine::Cache cache{pool, nullptr, nullptr};
  Executor model;
  Events events;
  // A cached chain of two extents, one of which the host's claim may take.
  const std::vector<uint32_t> prompt(8 * KvCache::pageTokens, 9);
  cache.beginRequest(900);
  require(cache.ensureTokens(900, prompt.size()).granted(), "the cached chain's KV was not allocated");
  static_cast<void>(test::publishBlocks(cache, 900, prompt, static_cast<uint32_t>(prompt.size())));
  cache.endRequest(900);
  const ClaimSpec spec{.cls = ClaimClass::Host};
  const auto found = [&] { return host.governor.available(spec, {.bytes = std::numeric_limits<uint64_t>::max()}); };
  engine::Engine first{host.connect({}), cache, model, events};
  const uint64_t once = found();
  require(once != 0, "the cache offered the host nothing");
  {
    engine::Engine second{host.connect({}), cache, model, events};
    require(found() == once, "a second engine over the cache made its units count twice: " + std::to_string(found()) +
                                 " bytes for " + std::to_string(once));
  }
  require(found() == once, "an engine that ended left what it registered with the ledger");
}

// A request's TTFT splits into the commands that held it, each interval once by precedence; the parts are what
// those commands ran and never exceed the TTFT.
void testTtftPartsSumToTtft() {
  test::EngineHarness harness({.pages = 256, .timing = &test::kM6FlashNextQ2});
  harness.model.decodeFinishes = false;
  EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
  decoder.maxNewTokens = 64;
  decoder.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoder));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the decoder did not decode");
  const double arrived = harness.now();
  for (const uint64_t id : {2, 3}) {
    EngineRequest prompt = harness.request(id, std::vector<uint32_t>(3000, static_cast<uint32_t>(id)));
    prompt.maxNewTokens = 2;
    prompt.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(prompt));
  }
  harness.runUntil([&] { return harness.events.tokenTimes.contains(2) && harness.events.tokenTimes.contains(3); },
                   "the prompts did not answer");
  for (const uint64_t id : {2, 3}) {
    const double first = harness.events.tokenTimes.at(id).front();
    TtftParts expected{};
    for (const test::EngineHarness::Command &command : harness.commands()) {
      const double from = std::max(command.startMilliseconds, arrived);
      const double to = std::min(command.startMilliseconds + command.wallMilliseconds, first);
      if (to <= from)
        continue;
      const bool own = std::ranges::find(command.lanes, id) != command.lanes.end();
      const TtftPart part = command.kind == WorkKind::Decode ? TtftPart::Decode
                            : own                            ? TtftPart::OwnPrefill
                                                             : TtftPart::OtherPrefill;
      expected[static_cast<size_t>(part)] += to - from;
    }
    const TtftParts &parts = harness.events.ttftParts.at(id);
    double counted = 0.0;
    for (size_t part = 0; part < kTtftParts; ++part) {
      require(std::abs(parts[part] - expected[part]) < 1e-6,
              "request " + std::to_string(id) + "'s TTFT part " + std::to_string(part) + " was " +
                  std::to_string(parts[part]) + " ms, not the " + std::to_string(expected[part]) +
                  " ms its commands ran");
      counted += parts[part];
    }
    require(parts[static_cast<size_t>(TtftPart::OwnPrefill)] > 0.0 &&
                parts[static_cast<size_t>(TtftPart::Decode)] > 0.0 && counted <= first - arrived + 1e-6,
            "the TTFT parts did not cover the commands that held the prompt within its TTFT");
  }
}

// Two prompts whose claims wait for `landing`: the first runs a command, then the second, of fewer rows than the first
// has left, leads, its plans leaving the first out.
struct LeftOutLane final {
  test::EngineHarness harness{{.pages = 256, .memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2}};
  MemoryLedger &ledger = harness.governor->ledger();
  LandingUnit landing{1ULL << 30};

  LeftOutLane() {
    EngineRequest first = harness.request(1, std::vector<uint32_t>(5048, 1));
    first.maxNewTokens = 2;
    first.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(first));
    harness.runUntil([&] { return harness.commands().size() == 1 && !harness.engine.commandInFlight(); },
                     "the first prompt did not run its first command");
    harness.model.beginObserver = [this] {
      harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
      ledger.addSource(landing);
    };
    EngineRequest second = harness.request(2, std::vector<uint32_t>(2900, 2));
    second.maxNewTokens = 2;
    second.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(second));
    harness.runUntil([&] { return waiting(1) && waiting(2); }, "the claims did not wait for the landing");
  }
  ~LeftOutLane() { ledger.removeSource(landing); }
  LeftOutLane(const LeftOutLane &) = delete;
  LeftOutLane &operator=(const LeftOutLane &) = delete;

  [[nodiscard]] bool waiting(uint64_t id) const {
    return std::ranges::any_of(ledger.claims(), [&](const auto &entry) {
      return entry.second.spec.requestId == id && entry.second.waiting;
    });
  }
};

// A lane a prefill command leaves out while it is ready to retry waits for that command, not on its claim: its claim
// holds no room the command's lanes must take for it, and its TTFT counts the command as another's prefill.
void testALaneAPlanLeavesOutWaitsForItsCommandNotOnItsClaim() {
  LeftOutLane lanes;
  test::EngineHarness &harness = lanes.harness;
  bool heldWhileLeftOut = false;
  harness.model.submitObserver = [&] { heldWhileLeftOut = heldWhileLeftOut || lanes.waiting(1); };
  harness.memory->release("limit", harness.memory->held("limit"));
  lanes.landing.landed = true;
  const size_t before = harness.commands().size();
  harness.runUntil([&] { return harness.events.tokenTimes.contains(1); }, "the first prompt did not answer");
  harness.model.submitObserver = nullptr;
  const test::EngineHarness::Command &leftOut = harness.commands().at(before);
  require(leftOut.lanes == std::vector<uint64_t>{2}, "the second prompt's command did not leave the first out");
  const TtftParts &parts = harness.events.ttftParts.at(1);
  require(!heldWhileLeftOut && parts[static_cast<size_t>(TtftPart::OtherPrefill)] >= leftOut.wallMilliseconds &&
              parts[static_cast<size_t>(TtftPart::ClaimWait)] < leftOut.wallMilliseconds,
          "a lane the command left out waited on its claim: claim wait " +
              std::to_string(parts[static_cast<size_t>(TtftPart::ClaimWait)]) + " ms, other prefill " +
              std::to_string(parts[static_cast<size_t>(TtftPart::OtherPrefill)]) + " ms, the command " +
              std::to_string(leftOut.wallMilliseconds) + " ms");
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0, "the prompts did not finish");
}

// A lane each retry's plan leaves out before it retries it in turn holds room for the resource wait's limit from its
// first refusal that waited, not from its latest.
void testALeftOutLaneHoldsRoomForTheLimitFromItsFirstWait() {
  LeftOutLane lanes;
  test::EngineHarness &harness = lanes.harness;
  const double waited = harness.now();
  double lastHeld = waited;
  harness.runUntil(
      [&] {
        if (lanes.waiting(1))
          lastHeld = harness.now();
        return harness.now() >= waited + 2 * kResourceWaitTimeoutMilliseconds || harness.events.failedCount == 2;
      },
      "the waits did not end", 10'000'000);
  require(lastHeld < waited + kResourceWaitTimeoutMilliseconds + kResourceRetryBackoffMilliseconds,
          "the left-out lane's claim held room " + std::to_string(lastHeld - waited) + " ms after it first waited");
}

// A lane alone in service grows into the pooled buffers a lane starts from once nothing else meets its KV: the memory
// plan gives one lane the whole context beside its own state, not beside a second lane's.
void testALoneLaneGrowsIntoThePooledLaneBuffers() {
  constexpr uint64_t kPageBytes = 4096, kLane = 64 * 1024;
  constexpr uint32_t kPages = 256;
  test::EngineHarness harness(
      {.pages = kPages, .memory = test::FakeMemory::Config{}, .limits = {.limitBytes = kLane + kPages * kPageBytes}});
  harness.model.laneFootprintBytes = kLane;
  // Request 1 runs beside request 2's first command and ends, leaving its
  // lane's buffers in the pool; request 2's KV then needs them.
  bool beside = false;
  harness.model.beginObserver = [&] {
    beside = beside || (harness.model.lastBeginId == 2 && harness.model.requests.contains(1));
  };
  for (const auto &[id, tokens] : {std::pair<uint64_t, uint32_t>{1, 40}, {2, 7800}}) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(value));
  }
  harness.runUntilIdle();
  require(beside, "request 2 did not start beside request 1");
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0,
          "a lone lane whose context fits beside its own state failed: " +
              std::to_string(harness.events.failedCount) + " failed, " +
              std::to_string(harness.model.pooledLaneBytes) + " bytes of a lane's buffers kept in the pool");
}

// The budget of one lane and the whole KV, as the memory plan sizes it, and the page ids of that KV: a lane alone
// at the whole context leaves its pages cached, with every extent allocated and the budget not reached. The next
// request's pages are refused as the budget refuses them, and take those cached pages: both complete.
void testTheRequestAfterAWholeContextLaneTakesItsCachedPages() {
  constexpr uint64_t kPageBytes = 4096, kLane = 64 * 1024;
  constexpr uint32_t kPages = 256, kExtentPages = 32;
  test::EngineHarness harness({.pages = kPages,
                               .extentPages = kExtentPages,
                               .engine = {.maxContext = kPages * kv::kPageTokens - 7},
                               .memory = test::FakeMemory::Config{},
                               .limits = {.limitBytes = kLane + kPages * kPageBytes}});
  harness.model.laneFootprintBytes = kLane;
  uint64_t completed = 0;
  for (const auto &[id, tokens] : {std::pair<uint64_t, uint32_t>{1, 8100}, {2, 2000}}) {
    EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
    value.deadlineMilliseconds = 1e12;
    harness.engine.submit(std::move(value));
    harness.runUntilIdle();
    require(harness.events.completedCount == ++completed && harness.events.failedCount == 0,
            "request " + std::to_string(id) + " did not complete: " + std::to_string(harness.events.failedCount) +
                " failed");
  }
}

// Eight requests near the whole context that share a prefix arrive at once under the budget of one lane and the
// whole KV: each fits alone, so each completes, whatever extent and lane sizes and prefix.
void testRequestsNearTheWholeContextOnASharedPrefixAllComplete() {
  constexpr uint64_t kPageBytes = 4096;
  constexpr uint32_t kPages = 256;
  struct Shape final {
    uint32_t extentPages;
    uint64_t laneBytes;
    uint32_t prefix;
  };
  for (const Shape shape : {Shape{32, 64 * 1024, 1024}, Shape{32, 300 * 1024, 2048}, Shape{4, 96 * 1024, 0},
                            Shape{32, 0, 1024}}) {
    test::EngineHarness harness({.pages = kPages,
                                 .extentPages = shape.extentPages,
                                 .engine = {.maxContext = kPages * kv::kPageTokens - 7},
                                 .memory = test::FakeMemory::Config{},
                                 .limits = {.limitBytes = shape.laneBytes + kPages * kPageBytes}});
    harness.model.laneFootprintBytes = shape.laneBytes;
    uint64_t id = 1;
    for (const uint32_t tokens : {7800U, 3000U, 6000U, 8100U, 2000U, 7000U, 5000U, 7900U}) {
      std::vector<uint32_t> prompt(tokens, 7);
      for (uint32_t index = shape.prefix; index < tokens; ++index)
        prompt[index] = static_cast<uint32_t>(1000 + id * 13 + index % 11);
      EngineRequest value = harness.request(id++, std::move(prompt));
      value.deadlineMilliseconds = 1e12;
      harness.engine.submit(std::move(value));
    }
    harness.runUntilIdle();
    require(harness.events.completedCount == 8 && harness.events.failedCount == 0,
            "of eight requests that each fit alone (extents of " + std::to_string(shape.extentPages) +
                " pages, a lane of " + std::to_string(shape.laneBytes) + " bytes, a prefix of " +
                std::to_string(shape.prefix) + " tokens), " + std::to_string(harness.events.failedCount) +
                " failed");
  }
}

// A unit at no cost, offered once armed to one request's claims alone, whose take reports bytes it does not free: a
// count that finds room the attempt then does not, as the 48g's go-back met its 202.1 MiB with nothing taken and was
// refused again.
class PhantomRoom final : public VictimSource {
public:
  PhantomRoom(uint64_t target, uint64_t bytes) : target(target), bytes_(bytes) {}
  [[nodiscard]] std::string_view name() const noexcept override { return "phantom"; }
  [[nodiscard]] std::optional<Victim> peek(const VictimQuery &query, const Victim *after) const override {
    if (!armed || after || query.requestId != target)
      return std::nullopt;
    return Victim{.key = 1, .bytes = bytes_, .sized = false};
  }
  FreeResult take(const VictimQuery &, const Victim &) override {
    armed = false;
    ++taken;
    return {FreeOutcome::Met, bytes_};
  }
  uint64_t target;
  bool armed = false;
  uint32_t taken = 0;

private:
  uint64_t bytes_;
};

// The limit of the wait tests: 512 pages of 4 KiB and a page for the states, 16,384 tokens of KV.
constexpr uint64_t kWaitLimitBytes = 513 * 4096;

// A harness of 1,024 pages under kWaitLimitBytes whose decodes go on to their output limit, its commands taking an
// M6's times if `timed`.
std::unique_ptr<test::EngineHarness> waitHarness(bool timed = false) {
  auto harness = std::make_unique<test::EngineHarness>(HarnessOptions{.pages = 1024,
                                                                      .memory = test::FakeMemory::Config{},
                                                                      .limits = {.limitBytes = kWaitLimitBytes},
                                                                      .timing = timed ? &test::kM6FlashNextQ2 : nullptr});
  harness->model.decodeFinishes = false;
  return harness;
}

// A request of `tokens` tokens of `value`, then `suffix` tokens of value + 1000, for `output` tokens, with no deadline
// of its own.
EngineRequest waitRequest(uint64_t id, uint32_t tokens, uint32_t value, uint32_t output, uint32_t suffix = 0) {
  std::vector<uint32_t> prompt(tokens, value);
  for (uint32_t index = 0; index < suffix; ++index)
    prompt.push_back(value + 1000 + index);
  EngineRequest result = request(id, prompt);
  result.maxNewTokens = output;
  result.deadlineMilliseconds = 1e12;
  return result;
}

bool live(const Engine &engine, uint64_t id) {
  return std::ranges::any_of(engine.snapshot().activeRequests,
                             [&](const ActiveRequestSnapshot &active) { return active.id == id; });
}

// The times each request's running lane yielded its memory to others: suspended in prefill or decode, not a resume
// whose attempt was refused and gave its lane back.
class Yields final {
public:
  explicit Yields(test::EngineHarness &harness) {
    harness.model.laneReleased = [this, &harness] {
      if (harness.model.suspendedIds.size() == seen_)
        return;
      seen_ = harness.model.suspendedIds.size();
      const uint64_t id = harness.model.suspendedIds.back();
      for (const ActiveRequestSnapshot &active : harness.engine.snapshot().activeRequests)
        if (active.id == id && (active.phase == Phase::Prefill || active.phase == Phase::Decode ||
                                active.phase == Phase::WaitingMask))
          ++counts_[id];
    };
  }
  [[nodiscard]] uint32_t of(uint64_t id) const {
    const auto found = counts_.find(id);
    return found == counts_.end() ? 0 : found->second;
  }

private:
  size_t seen_ = 0;
  std::map<uint64_t, uint32_t> counts_;
};

// The 48g's go-back (request 237): a cold request is admitted while another conversation sits between its turns,
// whose turns then arrive back to back, each nearly all cached. Short beside one of them, the go-back yields; it
// resumes alone, and its count meets its need with nothing taken while its attempt is refused again. It waits and
// counts again, takes the other conversation's cached prefix it needs, and is served; the turns after it wait
// behind it, and it yields to none of them. Failed at that count, it ended with capacity_exhausted, its message saying
// every cached prefix was evicted while the other conversation's was still in memory.
void testAGoBackShortBesideAConversationWaitsAndIsServed() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  const Yields yields(harness);
  constexpr uint64_t kGoBack = 100;
  PhantomRoom phantom(kGoBack, 64 * 4096);
  harness.governor->ledger().addSource(phantom);
  // Conversation 0's first turn: 8,000 tokens, cached once it ends.
  harness.engine.submit(waitRequest(1, 8000, 5, 8));
  harness.runUntilIdle();
  harness.engine.submit(waitRequest(kGoBack, 10000, 9, 4));
  // Its turns 2 to 9, each sent once the one before has ended, each 40 tokens past the one before.
  uint64_t turn = 1;
  bool armedOnce = false;
  const auto feed = [&] {
    if (turn < 9 && !live(harness.engine, turn) && std::ranges::count(harness.events.startIds, kGoBack)) {
      ++turn;
      harness.engine.submit(waitRequest(turn, 8000, 5, 8, static_cast<uint32_t>(turn) * 40));
    }
    if (!armedOnce && yields.of(kGoBack)) {
      armedOnce = true;
      phantom.armed = true;
    }
  };
  harness.runUntil(
      [&] {
        feed();
        return turn == 9 && idle(harness.engine);
      },
      "the requests did not end");
  const std::string message = harness.events.failureDetails.empty() ? "" : harness.events.failureDetails.front().first;
  require(armedOnce && phantom.taken == 1,
          "the go-back never yielded and resumed alone with a count met in error: suspensions " +
              std::to_string(yields.of(kGoBack)) + ", phantom taken " +
              std::to_string(phantom.taken) + ", failed " + std::to_string(harness.events.failedCount) + " (" +
              message + ")");
  require(harness.events.failedCount == 0 && harness.events.usage.contains(kGoBack) &&
              harness.events.completedCount == 10,
          "a go-back that fits alone was failed after its count met in error: " +
              std::to_string(harness.events.failedCount) + " failed (" + message + ")");
  require(yields.of(kGoBack) == 1,
          "the go-back yielded " + std::to_string(yields.of(kGoBack)) +
              " times: after it waited it yielded to turns sent after it");
}

// A request that has waited for memory yields to none sent after it. Beside a long reply the cold prompt yields once,
// as the rank chooses (decoding first); it resumes alone, and the reply's conversation's next turn, sent after it,
// starts beside it on its cached prefix: once the two do not fit, the turn yields, not the prompt that waited. Ranked
// by its completed work alone, the prompt yielded again, to every decode sent after it.
void testARequestThatWaitedYieldsToNoneSentAfterIt() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  const Yields yields(harness);
  harness.engine.submit(waitRequest(1, 8000, 5, 600));
  harness.runUntil([&] { return harness.events.outputs[1].size() >= 8; }, "the reply did not decode");
  harness.engine.submit(waitRequest(2, 12000, 9, 64));
  bool later = false;
  harness.runUntil(
      [&] {
        const auto prompt = harness.model.requests.find(2);
        if (!later && !live(harness.engine, 1) && yields.of(2) == 1 &&
            prompt != harness.model.requests.end() && prompt->second.resident) {
          later = true;
          harness.engine.submit(waitRequest(3, 8000, 5, 600, 100));
        }
        return later && idle(harness.engine);
      },
      "the requests did not end");
  require(harness.events.failedCount == 0 && harness.events.completedCount == 3,
          std::to_string(harness.events.failedCount) + " of three requests that each fit alone failed");
  require(yields.of(2) == 1 && yields.of(3) >= 1,
          "the prompt that waited yielded " + std::to_string(yields.of(2)) +
              " times, the turn sent after it " + std::to_string(yields.of(3)));
}

// Runs the requests submitted to their ends, arming `phantom` for the one left alone once another has ended: its
// next count meets its need in error once. True when it was armed.
bool runArmingTheOneLeftAlone(test::EngineHarness &harness, PhantomRoom &phantom) {
  bool armed = false;
  harness.runUntil(
      [&] {
        const std::vector<ActiveRequestSnapshot> active = harness.engine.snapshot().activeRequests;
        if (!armed && harness.events.completedCount && active.size() == 1) {
          armed = true;
          phantom.target = active.front().id;
          phantom.armed = true;
        }
        return idle(harness.engine);
      },
      "the requests did not end");
  return armed;
}

// Two requests that each fit alone and not together, in each order of arrival: the one short beside the other waits,
// and once the other has ended it is served alone though its count meets its need in error once; neither yields
// twice. Failed at that count, the one that waited ended with capacity_exhausted.
void testTwoRequestsThatDoNotFitTogetherBothComplete() {
  for (const bool longFirst : {true, false}) {
    auto owned = waitHarness();
    test::EngineHarness &harness = *owned;
    const Yields yields(harness);
    PhantomRoom phantom(0, 64 * 4096);
    harness.governor->ledger().addSource(phantom);
    harness.engine.submit(waitRequest(1, longFirst ? 10000 : 7000, 5, 16));
    harness.engine.submit(waitRequest(2, longFirst ? 7000 : 10000, 9, 16));
    const bool armed = runArmingTheOneLeftAlone(harness, phantom);
    const std::string order = longFirst ? "the longer first" : "the shorter first";
    require(armed && phantom.taken == 1, order + ": the request left alone counted no need");
    require(harness.events.failedCount == 0 && harness.events.completedCount == 2,
            order + ": " + std::to_string(harness.events.failedCount) + " of two requests that each fit alone failed" +
                (harness.events.failureDetails.empty() ? "" : " (" + harness.events.failureDetails.front().first + ")"));
    require(yields.of(1) <= 1 && yields.of(2) <= 1,
            order + ": a request yielded more than once");
  }
}

// Three requests of which no two fit together: all are served, the last left alone though its count meets its need
// in error once, and none yields twice.
void testThreeRequestsOfWhichNoTwoFitAllComplete() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  const Yields yields(harness);
  PhantomRoom phantom(0, 64 * 4096);
  harness.governor->ledger().addSource(phantom);
  for (uint64_t id = 1; id <= 3; ++id)
    harness.engine.submit(waitRequest(id, 9000, static_cast<uint32_t>(id * 10), 64));
  const bool armed = runArmingTheOneLeftAlone(harness, phantom);
  require(armed && phantom.taken == 1, "the request left alone counted no need");
  require(harness.events.failedCount == 0 && harness.events.completedCount == 3,
          std::to_string(harness.events.failedCount) + " of three requests that each fit alone failed" +
              (harness.events.failureDetails.empty() ? "" : " (" + harness.events.failureDetails.front().first + ")"));
  for (uint64_t id = 1; id <= 3; ++id)
    require(yields.of(id) <= 1,
            "request " + std::to_string(id) + " yielded " + std::to_string(yields.of(id)) +
                " times");
}

// A request that cannot fit even alone, with every cached unit it may take taken, fails at once with
// capacity_exhausted, the only one of these requests that fails. Its message says every cached prefix was evicted
// where the cache holds none, the conversation's next turn finding none of its prefix; where a lookup holds that
// prefix, the message names the cached pages that stay and why it could not take them. It lacked memory, and
// says the prompt tokens memory holds it: fewer than its own, within the 512 pages of the limit.
void testARequestThatCannotFitAloneFailsAtOnceWithATrueMessage() {
  for (const bool held : {false, true}) {
    auto owned = waitHarness();
    test::EngineHarness &harness = *owned;
    harness.engine.submit(waitRequest(1, 8000, 5, 8));
    harness.runUntilIdle();
    std::vector<CacheLookup> lease;
    if (held)
      lease.push_back(harness.cache.lookup(std::vector<uint32_t>(8000, 5), {}));
    const double submitted = harness.now();
    harness.engine.submit(waitRequest(2, 17000, 9, 8));
    harness.runUntilIdle();
    const std::string what = held ? "with the prefix held: " : "with nothing held: ";
    require(harness.events.failures == std::vector<std::string>{"capacity_exhausted"},
            what + "a request of 532 pages under a limit of 512 did not fail with capacity_exhausted");
    require(harness.now() - submitted < kResourceWaitTimeoutMilliseconds,
            what + "a request that cannot fit alone waited " + std::to_string(harness.now() - submitted) +
                " ms to fail");
    const std::string &message = harness.events.failureDetails.front().first;
    const CapacityShortfall capacity = harness.events.capacities.front();
    require(capacity.limit == CapacityLimit::Memory && capacity.fitsTokens > 0 &&
                capacity.fitsTokens < std::min(17000U, 512U * KvCache::pageTokens),
            what + "the failure does not say the prompt tokens memory holds it: " +
                std::to_string(capacity.fitsTokens));
    if (held) {
      // The pages that stay are the held prefix's 250, or as many as its chain keeps of them.
      const std::string before = ", even after every cached prefix its claim may take was evicted and any store of "
                                 "streamed experts shrank to its floor (cached_prefix_pages=";
      const std::string after = " stay in memory, which it could not take: its own restored prefix, or prefixes "
                                "held for a lookup or not offered to it)";
      const size_t at = message.find(before);
      const size_t end = message.rfind(after);
      const uint64_t stay = at == std::string::npos || end == std::string::npos || end <= at + before.size()
                                ? 0
                                : std::stoull(message.substr(at + before.size(), end - at - before.size()));
      require(stay > 0 && stay <= 250 && message.ends_with(after),
              what + "the failure's message does not name the cached pages that stay: " + message);
    } else {
      require(message.ends_with(", even after every cached prefix was evicted and any store of streamed experts "
                                "shrank to its floor"),
              what + "the failure's message does not say every cached prefix was evicted: " + message);
    }
    lease.clear();
    // The first turn's conversation again: what it finds of its prefix is what the failed request left of it.
    harness.engine.submit(waitRequest(3, 8000, 5, 8, 40));
    harness.runUntilIdle();
    require((harness.events.starts.back() == 0) == !held,
            what + "the conversation's next turn found " + std::to_string(harness.events.starts.back()) +
                " tokens of its prefix");
  }
}

// An image whose vision memory and prompt's KV cannot fit together in what a lone request may take is refused at
// once, before its start takes anything: no lane, no claim, no cached prefix evicted. It lacked memory beside its
// images, and says the tokens of KV that fit beside them and the 99 prompt tokens they hold with a token of output; a
// smaller image is served.
void testAnImageThatCannotFitIsRefusedBeforeItTakesAnything() {
  HarnessOptions options{.pages = 64};
  // The plan's lone request holds 1,000 tokens beside 4 KiB of images, 100 beside more.
  options.engine.residentTokensBeside = [](uint64_t bytes) { return bytes > 4096 ? uint64_t{100} : 1000; };
  test::EngineHarness harness(std::move(options));
  harness.engine.submit(waitRequest(1, 300, 5, 8));
  harness.runUntilIdle();
  const auto withImage = [&](uint64_t id, uint32_t tokens) {
    EngineRequest value = waitRequest(id, tokens, 7, 8);
    value.images = {{0, 16, 8, 8, id, id}};
    value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    return value;
  };
  harness.model.imageBytes = 600 * 1024;
  const double submitted = harness.now();
  harness.engine.submit(withImage(2, 300));
  harness.runUntilIdle();
  require(harness.events.failures == std::vector<std::string>{"capacity_exhausted"},
          "an image whose vision memory and prompt do not fit alone did not fail with capacity_exhausted");
  require(harness.now() == submitted && !harness.model.requests.contains(2),
          "the image that cannot fit began a lane before it was refused");
  const std::string &message = harness.events.failureDetails.front().first;
  require(message.find("holds the KV of 100 tokens, fewer than the 300 of its tokens that take KV beside them") !=
                  std::string::npos &&
              harness.events.capacities.front() == CapacityShortfall{CapacityLimit::ImageMemory, 99},
          "the image's refusal does not name what fits beside its images: " + message);
  // The conversation cached before it lost nothing.
  harness.engine.submit(waitRequest(3, 300, 5, 8, 40));
  harness.runUntilIdle();
  require(harness.events.starts.back() > 0, "the image's refusal evicted the cached conversation");
  harness.model.imageBytes = 1024;
  harness.engine.submit(withImage(4, 300));
  harness.runUntilIdle();
  require(harness.events.failedCount == 1 && harness.events.completedCount == 3,
          "an image that fits beside its prompt was not served");
}

// An image's memory is reclaimable once the command that writes its last rows completes, so a prompt takes KV
// beside it only for its tokens through that command: one of 4,000 tokens whose image comes first is served where
// 3,000 fit beside the image, and the same prompt with its image last is refused before it takes anything.
void testAPromptTakesKvBesideItsImagesOnlyThroughTheirCommand() {
  HarnessOptions options{.pages = 256};
  // The plan's lone request holds 10,000 tokens beside 4 KiB of images, 3,000 beside more.
  options.engine.residentTokensBeside = [](uint64_t bytes) { return bytes > 4096 ? uint64_t{3000} : 10'000; };
  test::EngineHarness harness(std::move(options));
  harness.model.imageBytes = 600 * 1024;
  const auto withImage = [&](uint64_t id, uint32_t at) {
    EngineRequest value = waitRequest(id, 4000, 7 + static_cast<uint32_t>(id), 8);
    value.images = {{at, 16, 8, 8, id, id}};
    value.imagePixels.assign(value.images.front().pixelBytes(splash::ops::kImagePatchPixels), 1);
    return value;
  };
  harness.engine.submit(withImage(1, 0));
  harness.runUntilIdle();
  require(harness.events.failedCount == 0 && harness.events.completedCount == 1,
          "a prompt of 4,000 tokens whose image comes first was not served beside 3,000 tokens' room past its image");
  harness.engine.submit(withImage(2, 3984));
  harness.runUntilIdle();
  require(harness.events.failures == std::vector<std::string>{"capacity_exhausted"} &&
              !harness.model.requests.contains(2) &&
              harness.events.capacities.front() == CapacityShortfall{CapacityLimit::ImageMemory, 2999},
          "a prompt of 4,000 tokens whose image comes last was not refused before it took anything");
}

// A lone request whose every count meets its need in error, so that its attempts are refused again at each try,
// retries once a backoff until the resource wait's limit and ends there with resource_timeout, its text true:
// memory did not become available. Failed at its first refusal, it ended with capacity_exhausted at once.
void testALoneRetryOnACountThatNeverHoldsEndsAtTheResourceWait() {
  auto owned = waitHarness();
  test::EngineHarness &harness = *owned;
  PhantomRoom phantom(2, 64 * 4096);
  harness.governor->ledger().addSource(phantom);
  harness.engine.submit(waitRequest(1, 8000, 5, 8));
  harness.runUntilIdle();
  harness.engine.submit(waitRequest(2, 10000, 9, 8));
  const double submitted = harness.now();
  // Armed again before every tick: each count meets the need in error.
  harness.runUntil(
      [&] {
        phantom.armed = true;
        return idle(harness.engine);
      },
      "the lone request did not end");
  require(harness.events.failures == std::vector<std::string>{"resource_timeout"} &&
              harness.events.failureDetails.front().first.starts_with(
                  "memory did not become available within the resource wait limit") &&
              phantom.taken > 2,
          "a lone request refused at each try after a met count did not retry until the resource wait: " +
              std::to_string(phantom.taken) + " counts, " +
              (harness.events.failures.empty() ? std::string("no failure") : harness.events.failures.front()));
  // Its tries are paced by the resource backoff, not run back to back: one count a backoff, 300 in the 30 s.
  require(phantom.taken <= kResourceWaitTimeoutMilliseconds / kResourceRetryBackoffMilliseconds + 2,
          "a lone request refused at each try counted " + std::to_string(phantom.taken) +
              " times in the resource wait: its tries were not paced by the backoff");
  const double waited = harness.now() - submitted;
  require(waited >= kResourceWaitTimeoutMilliseconds &&
              waited <= kResourceWaitTimeoutMilliseconds + 2 * kResourceRetryBackoffMilliseconds,
          "the retries ended after " + std::to_string(waited) + " ms, not at the resource wait's limit");
}

// A request waiting behind another for memory ends at its client's deadline, as deadline_exceeded, and the request
// ahead of it is served.
void testAWaitEndsAtTheClientsDeadline() {
  auto owned = waitHarness(true);
  test::EngineHarness &harness = *owned;
  harness.engine.submit(waitRequest(1, 10000, 5, 600));
  harness.runUntil([&] { return harness.events.outputs[1].size() >= 8; }, "the first request did not decode");
  EngineRequest waiting = waitRequest(2, 10000, 9, 16);
  waiting.deadlineMilliseconds = harness.now() + 2000.0;
  harness.engine.submit(std::move(waiting));
  harness.runUntilIdle();
  require(harness.events.failures == std::vector<std::string>{"deadline_exceeded"} &&
              harness.events.usage.contains(1) && harness.events.outputs[1].size() == 600,
          "a request waiting for memory did not end at its deadline beside the request ahead of it");
}

// One conversation whose turns grow toward the limit runs under it as with memory to spare: the same commands at
// the same times, nothing suspended, nothing waited for.
void testALoneConversationRunsAsWithMemoryToSpare() {
  const auto run = [](bool limited) {
    auto harness = std::make_unique<test::EngineHarness>(
        HarnessOptions{.pages = 1024,
                       .memory = test::FakeMemory::Config{},
                       .limits = {.limitBytes = limited ? kWaitLimitBytes : test::GovernorLimits{}.limitBytes},
                       .timing = &test::kM6FlashNextQ2});
    harness->model.decodeFinishes = false;
    for (uint32_t turn = 1; turn <= 4; ++turn) {
      harness->engine.submit(waitRequest(turn, 4000 * turn - 200, 5, 64));
      harness->runUntilIdle();
    }
    return harness;
  };
  const auto limited = run(true);
  const auto spare = run(false);
  const auto shape = [](const test::EngineHarness &harness) {
    std::vector<std::tuple<WorkKind, std::vector<uint32_t>, double>> commands;
    for (const test::EngineHarness::Command &command : harness.commands())
      commands.emplace_back(command.kind, command.rows, command.startMilliseconds);
    return commands;
  };
  require(limited->events.failedCount == 0 && limited->events.completedCount == 4 && limited->model.suspensions == 0,
          "a lone conversation under the limit failed or yielded");
  require(shape(*limited) == shape(*spare),
          "a lone conversation under the limit ran other commands, or at other times, than with memory to spare: " +
              std::to_string(limited->commands().size()) + " commands against " +
              std::to_string(spare->commands().size()));
}

// A start refused memory that lands later holds no room on its claim from the pass in which the scheduler declines
// it, while a prompt that leads it prefills. Wanted and refused again, its claim waits again, its wait's age kept from
// its first refusal, within the resource wait limit from its first wait only.
void testADeclinedRefusalHoldsNoClaimRoom() {
  for (const bool pastLimit : {false, true}) {
    LandingUnit landing{1ULL << 30};
    landing.landed = true;
    test::EngineHarness harness({.pages = 4096, .memory = test::FakeMemory::Config{}});
    MemoryLedger &ledger = harness.governor->ledger();
    ledger.addSource(landing);
    harness.model.laneFootprintBytes = 64 << 10;
    // Each start of request 2 finds memory short of its state until the
    // landing lands.
    bool refuses = true;
    harness.model.beginObserver = [&] {
      if (refuses && harness.model.lastBeginId == 2 && !harness.memory->held("limit")) {
        harness.memory->hold("limit", harness.governor->snapshot().headroomBytes - 32);
        landing.landed = false;
      }
    };
    const auto land = [&] {
      harness.memory->release("limit", harness.memory->held("limit"));
      landing.landed = true;
    };
    const auto waiting = [&] {
      return std::ranges::any_of(ledger.claims(), [](const auto &entry) {
        return entry.second.spec.requestId == 2 && entry.second.waiting;
      });
    };
    const auto submit = [&](uint64_t id, uint32_t tokens) {
      EngineRequest value = harness.request(id, std::vector<uint32_t>(tokens, static_cast<uint32_t>(id)));
      value.deadlineMilliseconds = 1e9;
      harness.engine.submit(std::move(value));
    };
    // Request 1 finds no free lane at its first attempt, so request 2,
    // submitted after it, is tried alone.
    harness.model.maximumLanes = 0;
    submit(1, 8193);
    static_cast<void>(harness.tick());
    harness.model.maximumLanes = model::ExecutionLimits::defaultLanes;
    submit(2, 16385);
    static_cast<void>(harness.tick());
    require(waiting() && harness.engine.resourceWaitSnapshot(harness.now()).memory == 1,
            "the start was not refused memory that lands later");
    const double refused = harness.now();
    land();
    // Request 1 starts at its retry and leads request 2.
    harness.runUntil([&] { return harness.model.requests.contains(1); }, "the first request did not start");
    require(!waiting() && harness.engine.resourceWaitSnapshot(harness.now()).memory == 0,
            "a start the scheduler declined held room on its claim");
    if (pastLimit)
      harness.advanceTo(refused + kResourceWaitTimeoutMilliseconds);
    // Request 1's last command wants request 2 again, which is refused again.
    harness.runUntil([&] { return harness.engine.resourceWaitSnapshot(harness.now()).memory == 1; },
                     "the declined start was not tried again");
    require(waiting() == !pastLimit &&
                harness.engine.resourceWaitSnapshot(harness.now()).oldestWaitMilliseconds >= harness.now() - refused,
            pastLimit ? "a declined start's claim held room again past the limit from its first wait"
                      : "a declined start's claim did not wait again once wanted, or its wait's age restarted");
    refuses = false;
    land();
    harness.runUntilIdle();
    require(harness.events.completedCount == 2 && harness.events.failedCount == 0, "the prompts did not finish");
  }
}

// The time a start waits for the host to admit it counts as its claim's wait, not as the decode commands' that ran
// beside it.
void testAHostRefusedStartWaitsOnItsClaim() {
  test::EngineHarness harness({.pages = 256, .memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2});
  harness.model.decodeFinishes = false;
  harness.model.laneFootprintBytes = 64 << 10;
  EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
  decoder.maxNewTokens = 100'000;
  decoder.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoder));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the decoder did not decode");
  const test::GovernorLimits limits;
  const uint64_t other = harness.memory->hostBytes() - limits.hostSpareReserveBytes - harness.memory->total();
  harness.memory->setHost(other - kHostMarginBytes + (1ULL << 20), MemoryPressure::Normal);
  const double arrived = harness.now();
  EngineRequest prompt = harness.request(2, std::vector<uint32_t>(300, 2));
  prompt.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(prompt));
  harness.runUntil([&] { return harness.now() >= arrived + 2000.0; }, "the clock did not move");
  require(!harness.events.tokenTimes.contains(2), "the host admitted a start short of its margin");
  harness.memory->setHost(other - 4 * kHostMarginBytes, MemoryPressure::Normal);
  const double released = harness.now();
  harness.runUntil([&] { return harness.events.tokenTimes.contains(2); }, "the prompt did not answer");
  const TtftParts &parts = harness.events.ttftParts.at(2);
  require(parts[static_cast<size_t>(TtftPart::ClaimWait)] > 0.5 * (released - arrived),
          "a start the host refused waited " + std::to_string(released - arrived) + " ms, of which " +
              std::to_string(parts[static_cast<size_t>(TtftPart::ClaimWait)]) + " ms counted as its claim's wait and " +
              std::to_string(parts[static_cast<size_t>(TtftPart::Decode)]) + " ms as decode commands'");
}

// A start beside a decoding lane gives back an idle rebuild-only arena it does not hold, but not the expert store
// the decode reads.
void testAStartReleasesAnIdleArenaBesideADecodingLane() {
  constexpr uint64_t kExtent = 4 * 4096, kState = 64 * 1024, kChunk = 64 * 1024, kArena = 256 * 1024;
  test::EngineHarness harness(
      {.pages = 64,
       .memory = test::FakeMemory::Config{},
       .limits = {.limitBytes = 3 * kChunk + kArena + kState + 2 * kExtent + kExtent}});
  // The store: three units, one its floor, of the four that would hold every
  // expert, which nothing misses. The arena: one unit, which the next image's
  // start builds again.
  test::FakeElasticPool experts("experts", *harness.memory, kChunk, 1, 3, 4, 3);
  test::FakeElasticPool arena("vision_arena", *harness.memory, kArena, 0, 1, 1, 1);
  arena.rebuildOnly = true;
  static_cast<void>(harness.governor->ledger().addPool(experts));
  static_cast<void>(harness.governor->ledger().addPool(arena));
  harness.model.laneFootprintBytes = kState;
  harness.model.decodeFinishes = false;
  EngineRequest text = harness.request(1, std::vector<uint32_t>(40, 1));
  text.maxNewTokens = 30;
  text.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(text));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the text request did not decode");
  EngineRequest second = harness.request(2, std::vector<uint32_t>(16, 2));
  second.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(second));
  harness.runUntil([&] { return harness.events.outputs.contains(2); }, "the second request did not answer");
  require(!harness.events.usage.contains(1) && arena.shrinks == 1,
          "the second request started once the text request's decode ended (" +
              std::to_string(harness.events.outputs[1].size()) + " of its 30 tokens), not by giving back the "
              "idle arena (" + std::to_string(arena.shrinks) + " units)");
  require(experts.shrinks == 0, "a start took a unit of the store");
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0 && experts.shrinks == 0,
          "the text request did not finish beside the second request");
}

// An image start beside a decode keeps the encoder arena its image fits and gives back the idle embedding rows; the
// expert store keeps its units.
void testAnImageStartKeepsItsArenaAndGivesBackIdleRows() {
  constexpr uint64_t kExtent = 4 * 4096, kState = 64 * 1024, kChunk = 64 * 1024, kCache = 256 * 1024;
  test::EngineHarness harness(
      {.pages = 64,
       .memory = test::FakeMemory::Config{},
       .limits = {.limitBytes = 3 * kChunk + 2 * kCache + kState + 2 * kExtent + kExtent}});
  // The store as testAStartReleasesAnIdleArenaBesideADecodingLane's. The
  // arena and the rows: one unit each, built again by an image's start and
  // encode.
  test::FakeElasticPool experts("experts", *harness.memory, kChunk, 1, 3, 4, 3);
  test::FakeElasticPool arena("vision_arena", *harness.memory, kCache, 0, 1, 1, 1);
  test::FakeElasticPool rows("embeddings", *harness.memory, kCache, 0, 1, 1, 1);
  arena.rebuildOnly = rows.rebuildOnly = true;
  static_cast<void>(harness.governor->ledger().addPool(experts));
  static_cast<void>(harness.governor->ledger().addPool(arena));
  static_cast<void>(harness.governor->ledger().addPool(rows));
  harness.model.laneFootprintBytes = kState;
  harness.model.decodeFinishes = false;
  // The image request's activation holds the arena from its first attempt.
  harness.model.beginObserver = [&] {
    if (harness.model.lastBeginId == 2) arena.hold(1);
  };
  EngineRequest text = harness.request(1, std::vector<uint32_t>(40, 1));
  text.maxNewTokens = 30;
  text.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(text));
  harness.runUntil([&] { return harness.events.outputs.contains(1); }, "the text request did not decode");
  EngineRequest image = harness.request(2, std::vector<uint32_t>(16, 2));
  image.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(image));
  harness.runUntil([&] { return harness.events.outputs.contains(2); }, "the image request did not answer");
  require(!harness.events.usage.contains(1) && rows.shrinks == 1,
          "the image request started once the text request's decode ended (" +
              std::to_string(harness.events.outputs[1].size()) + " of its 30 tokens), not by giving back the "
              "embedding rows nothing holds (" + std::to_string(rows.shrinks) + " units)");
  require(arena.shrinks == 0 && experts.shrinks == 0, "a start took the arena its image holds or a unit of the store");
  harness.runUntilIdle();
  require(harness.events.completedCount == 2 && harness.events.failedCount == 0 && experts.shrinks == 0,
          "the text request did not finish beside the image request");
}

// A decode gap past the scheduler's bound counts once, under the first cause that held in it; a gap within the
// bound counts nowhere.
void testADecodeGapNamesItsCause() {
  test::EngineHarness harness({.pages = 1024, .timing = &test::kM6FlashNextQ2});
  harness.model.decodeFinishes = false;
  EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
  decoder.maxNewTokens = 4000;
  decoder.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(decoder));
  harness.runUntil([&] { return harness.events.outputs[1].size() > 8; }, "the decoder did not decode");
  const auto causes = [&] { return harness.engine.snapshot().decodeGapCauses; };
  require(causes().gaps == std::array<uint64_t, kGapCauses>{} &&
              causes().milliseconds == std::array<double, kGapCauses>{},
          "a decode gap within the bound counted under a cause");
  EngineRequest prompt = harness.request(2, std::vector<uint32_t>(16384, 2));
  prompt.maxNewTokens = 1;
  prompt.deadlineMilliseconds = 1e9;
  harness.engine.submit(std::move(prompt));
  harness.runUntil([&] { return harness.events.tokenTimes.contains(2); }, "the prompt did not answer");
  const DecodeGapCausesSnapshot counted = causes();
  const auto at = [](GapCause cause) { return static_cast<size_t>(cause); };
  const double target = harness.engine.snapshot().scheduler.decodeGapTargetMilliseconds;
  require(counted.gaps[at(GapCause::PrefillUnit)] > 0 &&
              counted.milliseconds[at(GapCause::PrefillUnit)] > target * counted.gaps[at(GapCause::PrefillUnit)] &&
              counted.prefillMilliseconds > 0.0,
          "the decode gaps the prompt's prefill units made past the bound did not count under a prefill unit: " +
              std::to_string(counted.gaps[at(GapCause::PrefillUnit)]) + " gaps");
  for (const GapCause cause : {GapCause::ClaimWait, GapCause::SsdRead, GapCause::PoolRelease, GapCause::Replan,
                               GapCause::Other})
    require(!counted.gaps[at(cause)], "a decode gap counted under a cause that did not hold in it");
}

// A decode gap ended by a command that reads experts the store missed counts as an SSD wait, for every lane of the
// command.
void testADecodeGapOnExpertReadsIsAnSsdWait() {
  test::EngineHarness harness({.pages = 1024, .memory = test::FakeMemory::Config{}, .timing = &test::kM6FlashNextQ2});
  test::FakeElasticPool experts("experts", *harness.memory, 1ULL << 20, 1, 1, 32, 1);
  harness.model.experts = &experts;
  harness.model.time(test::kM6FlashNextQ2);
  harness.model.decodeFinishes = false;
  for (uint64_t id = 1; id <= 4; ++id) {
    EngineRequest decoder = harness.request(id, std::vector<uint32_t>(40, static_cast<uint32_t>(id)));
    decoder.maxNewTokens = 64;
    decoder.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(decoder));
  }
  harness.runUntilIdle();
  const EngineSnapshot snapshot = harness.engine.snapshot();
  const DecodeGapCausesSnapshot &counted = snapshot.decodeGapCauses;
  const auto at = [](GapCause cause) { return static_cast<size_t>(cause); };
  const double bound = snapshot.scheduler.decodeGapTargetMilliseconds;
  require(harness.longestDecodeGap() > bound && snapshot.scheduler.decodeBatchesByWidth[3] > 1,
          "four lanes did not decode in commands longer than the bound, " + std::to_string(bound) + " ms");
  require(counted.gaps[at(GapCause::SsdRead)] > 0 && !counted.gaps[at(GapCause::Other)] &&
              !counted.gaps[at(GapCause::Replan)] && !counted.gaps[at(GapCause::PoolRelease)],
          "decode gaps past the bound that commands reading missed experts ended counted " +
              std::to_string(counted.gaps[at(GapCause::SsdRead)]) + " times as an SSD wait, " +
              std::to_string(counted.gaps[at(GapCause::PoolRelease)]) + " as a pool release, " +
              std::to_string(counted.gaps[at(GapCause::Replan)]) + " as a replan and " +
              std::to_string(counted.gaps[at(GapCause::Other)]) + " under no cause");
}

// A decode gap ended by a command that read spilled K/V from the SSD, hot blocks its lane missed, counts as an SSD
// wait; one ended by a command whose lane found every hot block in memory counts as none, however long the
// command took.
void testADecodeGapIsAnSsdWaitOnlyWhenItsHotBlocksMissed() {
  for (const bool missed : {false, true}) {
    test::EngineHarness harness({.pages = 1024, .timing = &test::kM6FlashNextQ2});
    harness.model.decodeFinishes = false;
    const double bound = harness.engine.snapshot().scheduler.decodeGapTargetMilliseconds;
    harness.model.commandTimes = [&](const BatchPlan &plan, std::span<const ModelBatchItem>) {
      test::CommandTimes times;
      if (plan.kind == WorkKind::Decode) {
        times.wallMilliseconds = 2.0 * bound;
        times.sample.work.spilledKvReadBytes = missed ? 1ULL << 20 : 0;
      }
      return times;
    };
    EngineRequest decoder = harness.request(1, std::vector<uint32_t>(40, 1));
    decoder.maxNewTokens = 4000;
    decoder.deadlineMilliseconds = 1e9;
    harness.engine.submit(std::move(decoder));
    harness.runUntil([&] { return harness.events.tokenTimes[1].size() > 8; }, "the decoder did not decode");
    const DecodeGapCausesSnapshot counted = harness.engine.snapshot().decodeGapCauses;
    const auto at = [](GapCause cause) { return static_cast<size_t>(cause); };
    const uint64_t gaps = std::accumulate(counted.gaps.begin(), counted.gaps.end(), uint64_t{0});
    require(harness.longestDecodeGap() > bound && gaps > 0 &&
                counted.gaps[at(missed ? GapCause::SsdRead : GapCause::Other)] == gaps,
            std::string("decode gaps past the bound whose commands read ") + (missed ? "missed" : "no") +
                " hot blocks counted " + std::to_string(counted.gaps[at(GapCause::SsdRead)]) +
                " times as an SSD wait and " + std::to_string(counted.gaps[at(GapCause::Other)]) +
                " under no cause, of " + std::to_string(gaps));
  }
}

// Copies ahead for a pool's regrowth stay within about the unit the try lacked (one 16-page batch past it at most),
// and stop once the store is at its cap.
void testCopiesAheadForRegrowthStayWithinAUnit() {
  constexpr uint64_t pageBytes = 4096;
  constexpr uint32_t unitPages = 64;
  for (const bool atCap : {false, true}) {
    test::TestKvStorage storage(1024, pageBytes, 4);
    KvPool pool(storage, 0);
    test::TestKvTier tier(false);
    tier.transferLimit = 256;
    tier.capacity = 1024;
    engine::Cache cache(pool, &tier, test::ampleDiskBudget());
    Executor executor;
    executor.keptTier = std::make_shared<test::OffloadControl>();
    executor.keptTier->ready = true;
    Events events;
    test::GovernedHost host;
    engine::Engine engine{host.connect({.maxContext = 102400}), cache, executor, events};
    guardReleases(storage, engine);
    test::FakeElasticPool experts("experts", host.memory, unitPages * pageBytes, 1, 2, 3, atCap ? 2 : 1);
    static_cast<void>(host.governor.ledger().addPool(experts));
    double now = 1;
    for (uint64_t id = 1; id <= 4; ++id) {
      engine.submit(request(id, std::vector<uint32_t>(2060, static_cast<uint32_t>(id))));
      test::tickUntil(engine, now, [&] { return idle(engine); }, "a conversation did not finish");
    }
    require(!tier.demotions, "a temporary tier copied before anything asked for copies");
    host.leaveRoom(0);
    now += 2 * WriteBehind::kDelayMilliseconds;
    static_cast<void>(host.governor.controlPass(1000.0 * (kRegrowQuietSeconds + 1.0)));
    require(experts.units() == (atCap ? 2u : 1u) &&
                host.governor.ledger().growthLackBytes() == (atCap ? 0 : unitPages * pageBytes),
            "the regrowth try did not lack its unit from uncopied cache");
    // An Immediate claim reached uncopied cache: copies ahead pay
    // (MemoryLedger::copyDemand), the lanes asking for none.
    MemoryLedger &ledger = host.governor.ledger();
    const ClaimId reached =
        ledger.open({.cls = ClaimClass::Optional, .requestId = 1, .timing = NeedTiming::Immediate, .laneNeeds = true});
    static_cast<void>(ledger.free(reached, {.pages = 1}, 0, MemoryPressure::Normal));
    ledger.close(reached);
    require(host.governor.copyDemand() && !tier.demotions, "no claim reached uncopied cache");
    for (uint32_t step = 0; step < 32; ++step) {
      tier.complete();
      static_cast<void>(cache.pollTransfers());
      static_cast<void>(engine.tick(++now));
    }
    if (atCap)
      require(!tier.demotions, "write-behind copied ahead with the store at its cap");
    else
      require(tier.demotions >= unitPages && tier.demotions <= unitPages + 16,
              "write-behind copied " + std::to_string(tier.demotions) + " pages ahead for a " +
                  std::to_string(unitPages) + "-page unit");
  }
}

} // namespace

std::span<const test::TestCase> rulesTests() {
  static constexpr test::TestCase kTests[] = {
      {"testALowerPriorityClaimTakesNothingAHigherPriorityLaneNeeds",
       testALowerPriorityClaimTakesNothingAHigherPriorityLaneNeeds},
      {"testASpillLanesIndexPagesAreClaimedAtItsPriority", testASpillLanesIndexPagesAreClaimedAtItsPriority},
      {"testSupersedingClaimTakesThePassCommand", testSupersedingClaimTakesThePassCommand},
      {"testALaneOfACommandTakenOutsidePreparationEndsAtTheNextTick",
       testALaneOfACommandTakenOutsidePreparationEndsAtTheNextTick},
      {"testLandingPaysItsOwnerFirst", testLandingPaysItsOwnerFirst},
      {"testQuotaWaitIsNotAMemoryClaim", testQuotaWaitIsNotAMemoryClaim},
      {"testALaneBelowAWaitingClaimTakesWhatItLacksBeyondTheHeldPages",
       testALaneBelowAWaitingClaimTakesWhatItLacksBeyondTheHeldPages},
      {"testARestoredStateIsPromotedInAClaim", testARestoredStateIsPromotedInAClaim},
      {"testAReplayPointBesideACheckpointIsReservedInAClaim", testAReplayPointBesideACheckpointIsReservedInAClaim},
      {"testEnginesOnOneGovernorOfferTheCacheOnce", testEnginesOnOneGovernorOfferTheCacheOnce},
      {"testTtftPartsSumToTtft", testTtftPartsSumToTtft},
      {"testAHostRefusedStartWaitsOnItsClaim", testAHostRefusedStartWaitsOnItsClaim},
      {"testAStartReleasesAnIdleArenaBesideADecodingLane", testAStartReleasesAnIdleArenaBesideADecodingLane},
      {"testAnImageStartKeepsItsArenaAndGivesBackIdleRows", testAnImageStartKeepsItsArenaAndGivesBackIdleRows},
      {"testADecodeGapNamesItsCause", testADecodeGapNamesItsCause},
      {"testADecodeGapOnExpertReadsIsAnSsdWait", testADecodeGapOnExpertReadsIsAnSsdWait},
      {"testADecodeGapIsAnSsdWaitOnlyWhenItsHotBlocksMissed", testADecodeGapIsAnSsdWaitOnlyWhenItsHotBlocksMissed},
      {"testACancelBetweenPassesEndsBesideAHigherPrioritysDecode",
       testACancelBetweenPassesEndsBesideAHigherPrioritysDecode},
      {"testACancelBetweenPassesBesideItsOwnPrioritysDecodeKeepsThePasses",
       testACancelBetweenPassesBesideItsOwnPrioritysDecodeKeepsThePasses},
      {"testAHostRefusedStartIsFreedForByThePass", testAHostRefusedStartIsFreedForByThePass},
      {"testALaneEndingBesideARefusedStartKeepsItsConversation", testALaneEndingBesideARefusedStartKeepsItsConversation},
      {"testAStartTakesAQueuedChainItsRequestRestoresLater", testAStartTakesAQueuedChainItsRequestRestoresLater},
      {"testAHostRefusedStartBesideALaneTakesAQueuedChain", testAHostRefusedStartBesideALaneTakesAQueuedChain},
      {"testAHostPassForItsMarginAloneKeepsCertainReuse", testAHostPassForItsMarginAloneKeepsCertainReuse},
      {"testAHostPassForAWaitingStartKeepsItsChain", testAHostPassForAWaitingStartKeepsItsChain},
      {"testAReleasedEngineGivesBackItsCache", testAReleasedEngineGivesBackItsCache},
      {"testAReplyKeepsItsStateThroughTheHostsPasses", testAReplyKeepsItsStateThroughTheHostsPasses},
      {"testATurnRenderingItsReplyBackStartsItsChainShortOfTheMargin",
       testATurnRenderingItsReplyBackStartsItsChainShortOfTheMargin},
      {"testTwoRepliesKeepTheirStatesFromEachOtherShortOfTheMargin",
       testTwoRepliesKeepTheirStatesFromEachOtherShortOfTheMargin},
      {"testAgentTurnsShortOfTheMarginResumeNearTheirReplies", testAgentTurnsShortOfTheMarginResumeNearTheirReplies},
      {"testAWindowedReplyKeepsItsStateShortOfTheMargin", testAWindowedReplyKeepsItsStateShortOfTheMargin},
      {"testCriticalPressureTakesAReplysStateAsBefore", testCriticalPressureTakesAReplysStateAsBefore},
      {"testAReplyAboveTheMarginKeepsItsChainWhileIdleStatesLast", testAReplyAboveTheMarginKeepsItsChainWhileIdleStatesLast},
      {"testAFirstTurnStartsItsChainShortOfTheMargin", testAFirstTurnStartsItsChainShortOfTheMargin},
      {"testANonCapturingLanesCheckpointIsItsState", testANonCapturingLanesCheckpointIsItsState},
      {"testATurnsReplyStateOutlivesTheHostsPassesOnceItsConversationRendersRepliesBack",
       testATurnsReplyStateOutlivesTheHostsPassesOnceItsConversationRendersRepliesBack},
      {"testAnIdleConversationsKvGoesOnceItsStatesLeft", testAnIdleConversationsKvGoesOnceItsStatesLeft},
      {"testAChatsTurnKeepsTheOrdinaryStateItResumedFrom", testAChatsTurnKeepsTheOrdinaryStateItResumedFrom},
      {"testAWaitingStartHasTheFirstLaneThatEnds", testAWaitingStartHasTheFirstLaneThatEnds},
      {"testASeedThatIsACheckpointOutlivesItsPrefillShortOfTheMargin",
       testASeedThatIsACheckpointOutlivesItsPrefillShortOfTheMargin},
      {"testAResumedReplyKeepsItsStateThroughItsReplayShortOfTheMargin",
       testAResumedReplyKeepsItsStateThroughItsReplayShortOfTheMargin},
      {"testAStopInFlightShortOfTheMargin", testAStopInFlightShortOfTheMargin},
      {"testATurnHoldsASeedOnlyWhereItRendersItsReplyBack", testATurnHoldsASeedOnlyWhereItRendersItsReplyBack},
      {"testAJunctionSeedLeavesTheOtherConversationItsReuse", testAJunctionSeedLeavesTheOtherConversationItsReuse},
      {"testAStartRanksByTheWorkItHolds", testAStartRanksByTheWorkItHolds},
      {"testCopiesAheadForRegrowthStayWithinAUnit", testCopiesAheadForRegrowthStayWithinAUnit},
      {"testALaneAPlanLeavesOutWaitsForItsCommandNotOnItsClaim",
       testALaneAPlanLeavesOutWaitsForItsCommandNotOnItsClaim},
      {"testALeftOutLaneHoldsRoomForTheLimitFromItsFirstWait", testALeftOutLaneHoldsRoomForTheLimitFromItsFirstWait},
      {"testADeclinedRefusalHoldsNoClaimRoom", testADeclinedRefusalHoldsNoClaimRoom},
      {"testALoneLaneGrowsIntoThePooledLaneBuffers", testALoneLaneGrowsIntoThePooledLaneBuffers},
      {"testTheRequestAfterAWholeContextLaneTakesItsCachedPages",
       testTheRequestAfterAWholeContextLaneTakesItsCachedPages},
      {"testRequestsNearTheWholeContextOnASharedPrefixAllComplete",
       testRequestsNearTheWholeContextOnASharedPrefixAllComplete},
      {"testAGoBackShortBesideAConversationWaitsAndIsServed", testAGoBackShortBesideAConversationWaitsAndIsServed},
      {"testARequestThatWaitedYieldsToNoneSentAfterIt", testARequestThatWaitedYieldsToNoneSentAfterIt},
      {"testTwoRequestsThatDoNotFitTogetherBothComplete", testTwoRequestsThatDoNotFitTogetherBothComplete},
      {"testThreeRequestsOfWhichNoTwoFitAllComplete", testThreeRequestsOfWhichNoTwoFitAllComplete},
      {"testARequestThatCannotFitAloneFailsAtOnceWithATrueMessage",
       testARequestThatCannotFitAloneFailsAtOnceWithATrueMessage},
      {"testAnImageThatCannotFitIsRefusedBeforeItTakesAnything",
       testAnImageThatCannotFitIsRefusedBeforeItTakesAnything},
      {"testAPromptTakesKvBesideItsImagesOnlyThroughTheirCommand",
       testAPromptTakesKvBesideItsImagesOnlyThroughTheirCommand},
      {"testALoneRetryOnACountThatNeverHoldsEndsAtTheResourceWait",
       testALoneRetryOnACountThatNeverHoldsEndsAtTheResourceWait},
      {"testAWaitEndsAtTheClientsDeadline", testAWaitEndsAtTheClientsDeadline},
      {"testALoneConversationRunsAsWithMemoryToSpare", testALoneConversationRunsAsWithMemoryToSpare},
  };
  return kTests;
}
