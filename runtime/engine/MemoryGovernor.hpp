#pragma once

#include "engine/MemoryLedger.hpp"
#include "engine/ReclaimClass.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

struct task_vm_info;
struct vm_statistics64;

namespace splash::engine {

struct EngineConfig;
struct EngineMemoryBreakdown;

struct HostMemoryPages {
  // Includes the speculative pages.
  uint64_t free = 0;
  uint64_t speculative = 0;
  uint64_t fileBacked = 0;
  uint64_t purgeable = 0;
  // `compressor` counts the pages the compressor uses, `compressed` the pages stored in them.
  uint64_t anonymous = 0;
  uint64_t compressor = 0;
  uint64_t compressed = 0;
};

// What macOS can hand out without swapping: `available` for memory a request needs, `spare` for the cache, which
// counts less of what compressing other applications would free. Swapping frees up to `swappable` beyond `available`;
// the rest is wired.
struct HostMemory final {
  uint64_t available = 0;
  uint64_t spare = 0;
  uint64_t swappable = 0;
};
[[nodiscard]] HostMemory estimateHostMemory(const HostMemoryPages &pages,
                                            uint64_t pageSize,
                                            bool compression) noexcept;
// Counts compression except under critical pressure, or none reported, so that a Mac that compresses as designed
// keeps serving. None if macOS does not answer.
[[nodiscard]] std::optional<HostMemory> queryHostMemory() noexcept;

// For /status only; no rule may act on it. compressedBytes is the compressed part of physFootprintBytes.
struct HostTelemetry final {
  uint64_t physFootprintBytes = 0;
  uint64_t compressedBytes = 0;
  uint64_t fileBackedBytes = 0;
  uint64_t inactiveBytes = 0;
  uint64_t fileCacheMinimumBytes = 0;
};
[[nodiscard]] HostTelemetry hostTelemetryOf(const task_vm_info &task, const vm_statistics64 &pages,
                                            uint64_t fileCacheMinimumPages, uint64_t pageSize) noexcept;
// None when macOS does not report every part of it.
[[nodiscard]] std::optional<HostTelemetry> queryHostTelemetry() noexcept;

[[nodiscard]] inline const char *
memoryPressureName(MemoryPressure pressure) noexcept {
  switch (pressure) {
  case MemoryPressure::Normal:
    return "normal";
  case MemoryPressure::Warning:
    return "warning";
  case MemoryPressure::Critical:
    return "critical";
  }
  return "critical";
}

[[nodiscard]] std::optional<MemoryPressure> querySystemMemoryPressure() noexcept;

// Why the host has no memory left for a start or a tool that loads a model, or for its next allocation of `bytes`; or
// none. Deliberately independent of the model's size.
[[nodiscard]] std::optional<std::string> hostShortfall(const std::optional<HostMemory> &host, uint64_t reserveBytes,
                                                       MemoryPressure pressure, uint64_t bytes = 0);

// One consumer the ledger moves between its floor and its cap. The name is for status only; nothing may branch on it.
struct MemoryAccountSnapshot final {
  std::string name;
  uint64_t floorBytes = 0;
  uint64_t currentBytes = 0;
  uint64_t capBytes = 0;
  uint64_t unitBytes = 0;
  // Units taken and given back since the engine started.
  uint64_t grows = 0;
  uint64_t shrinks = 0;
};

// What transfers will free when they land, and the part of it that waiting claims need.
struct OwedBytesSnapshot final {
  uint32_t transfers = 0;
  uint64_t bytes = 0;
  uint64_t toClaimsBytes = 0;
  double oldestMilliseconds = 0.0;
};

// Requests that wait for memory, and the bytes they lack; waiting for disk quota does not count.
struct MemoryClaimsSnapshot final {
  uint32_t waiting = 0;
  uint64_t bytes = 0;
  double oldestMilliseconds = 0.0;
};

struct MemoryGovernorSnapshot {
  uint64_t limitBytes = 0;
  // The larger of the backend's buffers plus the untracked reserve, and the device's own count.
  uint64_t chargedBytes = 0;
  uint64_t headroomBytes = 0;
  // At least Warning while the host is short of its margin or unmeasured, whatever macOS reports.
  MemoryPressure pressure = MemoryPressure::Normal;
  // Counts retries of the same request too.
  uint64_t deniedReservations = 0;
  bool hostMeasurementValid = false;
  uint64_t hostAvailableBytes = 0;
  uint64_t hostReserveBytes = 0;
  uint64_t hostSpareBytes = 0;
  uint64_t hostSpareReserveBytes = 0;
  // The spare memory above the spare reserve, beside what is reserved.
  uint64_t hostHeadroomBytes = 0;
  MemoryPressure systemPressure = MemoryPressure::Normal;
  // A summary; a claim that is refused is told its own cause.
  bool hostGrowthAllowed = true;
  std::optional<HostTelemetry> hostTelemetry{};
  std::vector<MemoryAccountSnapshot> accounts{};
  OwedBytesSnapshot owed{};
  MemoryClaimsSnapshot claims{};
  MemoryLedger::CountChecks countChecks{};
};

// The only admission of memory: it hands out short-lived byte reservations and never allocates, evicts or schedules.
// Not synchronized: use it on the native loop thread only.
class MemoryGovernor final {
public:
  using HostMemoryProvider = std::function<std::optional<HostMemory>()>;

  // Metal memory outside the backend's buffers is charged only beyond untrackedReserveBytes. The two host reserves are
  // left to macOS and to other applications. hostHeldBytes is host memory held outside Metal.
  MemoryGovernor(metal::MetalBackend &backend, uint64_t limitBytes,
                 uint64_t hostReserveBytes, uint64_t hostSpareReserveBytes,
                 HostMemoryProvider hostMemory, uint64_t untrackedReserveBytes, uint64_t hostHeldBytes = 0);
  // For an engine that runs by the plan `budget`.
  MemoryGovernor(metal::MetalBackend &backend, const EngineMemoryBreakdown &budget, HostMemoryProvider hostMemory);

  // Call only inside a Scope: std::logic_error otherwise. A refusal is HostPressure if the host refuses, even when the
  // limit does too, and EngineBudget only when the limit alone does; it is recorded for need().
  [[nodiscard]] metal::AllocationAdmission allocationAdmission() noexcept;
  void setPressure(MemoryPressure pressure) noexcept;
  // Set at each pass while the weights are released and no request runs: the cache then goes back to the host.
  void setReleased(bool released) noexcept { released_ = released; }
  // Counts in the charge what `bytes` returns: planned memory that waits for its use with nothing in it.
  void setUnheld(std::function<uint64_t()> bytes) { unheld_ = std::move(bytes); }
  // Takes a fresh sample but does not move the host rule's state, so /status cannot change admission.
  [[nodiscard]] MemoryGovernorSnapshot snapshot() const noexcept;
  // The same, but moves the host rule's state to its sample.
  MemoryGovernorSnapshot evaluate() noexcept;
  // Metal memory in this process outside the backend's buffers, as the device last counted it.
  [[nodiscard]] uint64_t untrackedBytes() const noexcept;

  [[nodiscard]] MemoryLedger &ledger() noexcept { return ledger_; }
  [[nodiscard]] const MemoryLedger &ledger() const noexcept { return ledger_; }
  // While it lives, admissions are for `claim`; scopes nest.
  class Scope final {
  public:
    Scope(MemoryGovernor &governor, ClaimId claim) noexcept;
    ~Scope();
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

  private:
    MemoryGovernor &governor_;
    ClaimId previousClaim_;
    uint64_t previousFunded_ = 0, previousExchange_ = 0;
  };
  // Tells the current scope that its work released `bytes`: allocations up to that many bytes then pass every rule, as
  // the net change never raises the charge. std::logic_error outside a scope.
  void fund(uint64_t bytes);
  // For a reply that exchanges a cell of the lane it ends. Call the returned function once, with the bytes the cell
  // released, before reserving the cached cell in the same scope.
  [[nodiscard]] std::function<void(uint64_t)> returningLane();
  // What the claim's refusals lacked; `inPlace` is the part the caller can meet with what is allocated already.
  [[nodiscard]] Need need(ClaimId claim, const std::optional<Need> &inPlace = {}) const;
  // The pages of each form that claims ahead of this one hold. Reads the host now, as pages go out between samples.
  [[nodiscard]] std::array<uint32_t, kv::kPageForms> heldPages(ClaimId claim) const;
  // Frees what the claim lacks. If the host refused it, first from what is already allocated; if that fails, only a
  // claim in service or one its lane needs, or one an immediate exchange covers, may still grow.
  [[nodiscard]] FreeResult free(ClaimId claim, const Need &need, const StartExchange *exchange = nullptr);
  // False unless immediate releases cover the start's whole projection; it may then start writes that will help later.
  [[nodiscard]] bool exchangeFitsElseWritesAhead(const ClaimSpec &spec, const StartExchange &exchange,
                                                 uint64_t bytes = 0, ClaimId claim = {}) {
    return exchangePrepayment(spec, exchange, bytes, claim).has_value();
  }
  // What free() would find, up to `enough`; takes nothing. `kept` chains are left out.
  [[nodiscard]] uint64_t available(const ClaimSpec &spec, const Need &need, const RestoredChains *kept = nullptr) const;
  // For a claim of no bytes, by the host's last sample; only tryReserve() weighs a Floor claim against wired memory.
  [[nodiscard]] bool admits(ClaimClass cls) const noexcept;
  // Whether copies written ahead of need pay off.
  [[nodiscard]] bool copyDemand() const noexcept;
  // Whether a claim waits for memory on its way back; do not start copies ahead then.
  [[nodiscard]] bool claimWaiting() const noexcept;
  // False also when the host cannot be measured.
  [[nodiscard]] bool canKeepIdleReply(uint64_t bytes) const noexcept;
  // Call between commands: reclaims for the host if it is short, else grows the pools. True while that reclaim waits
  // for memory on its way back; run it again at the next point without a command.
  [[nodiscard]] bool controlPass(double nowMilliseconds);
  void growToTargets(double nowMilliseconds, MemoryPressure pressure);

private:
  // The bytes that must remain free after the allocation, any host deficit with them; none: no exchange.
  [[nodiscard]] std::optional<uint64_t> exchangePrepayment(const ClaimSpec &spec, const StartExchange &exchange,
                                                           uint64_t bytes, ClaimId claim);

  // Decides which claims the host admits. The host is in its band (constrained) once the headroom falls below the
  // margin or cannot be measured, until it clears the margin by hysteresisBytes, so that the rule does not flap.
  class HostRule final {
  public:
    void sample(uint64_t headroom, std::optional<int64_t> lacking, MemoryPressure system, uint64_t hysteresisBytes,
                uint64_t refusedWaitingBytes, bool reclaimShort) noexcept;
    [[nodiscard]] bool admits(ClaimClass cls, uint64_t bytes, bool hostExempt) const noexcept;
    // What the host lacks of its margin and for the claims it refused, beyond what lands; 0 where nothing is measured.
    [[nodiscard]] uint64_t deficitBytes(uint64_t refusedWaitingBytes, uint64_t returningBytes) const noexcept;
    [[nodiscard]] bool constrained() const noexcept { return constrained_; }
    [[nodiscard]] MemoryPressure level() const noexcept { return system_; }

  private:
    uint64_t headroom_ = 0;
    // The margin less the headroom; may be negative.
    std::optional<int64_t> lacking_;
    MemoryPressure system_ = MemoryPressure::Normal;
    bool constrained_ = true;
  };
  // Reclaims up to `target` for the host; with `takesReuse` also what is certain to be used again.
  [[nodiscard]] FreeResult hostPass(uint64_t target, bool takesReuse);
  // Under the limit, beside what is charged and reserved.
  [[nodiscard]] uint64_t roomBytes() const noexcept;
  void beginPass(double nowMilliseconds);
  void sample(HostRule &rule, const std::optional<HostMemory> &host) const noexcept;
  void sampleHostRule(const std::optional<HostMemory> &host) noexcept;
  // The bytes the host's rule weighs: a pool's growth must also leave what the running lanes will grow into, optional
  // work what the host refused waiting requests.
  [[nodiscard]] uint64_t hostBytes(ClaimClass cls, uint64_t bytes) const noexcept;
  [[nodiscard]] GrowthHost growthHost(bool paced);
  [[nodiscard]] bool tryReserve(uint64_t bytes, metal::AllocationFailure &failure);
  [[nodiscard]] uint64_t
  chargedBytes(bool refreshDevice = false) const noexcept;
  [[nodiscard]] std::optional<HostMemory> sampleHost() const noexcept;
  [[nodiscard]] uint64_t hostHeadroomBytes(const std::optional<HostMemory> &host) const noexcept;
  // Remembered until the host's counters show it, so that a retry does not free the same bytes again.
  FreeResult payHost(ClaimId claim, const Need &need, FreeMode mode);
  // A change that the host's counters may not show yet: the charge and spare memory before it, and when they will.
  struct Settling {
    uint64_t charge = 0, spare = 0;
    double until = 0.0;
  };
  [[nodiscard]] Settling settlingFrom(const std::optional<HostMemory> &host) const noexcept;
  // How much of our recent changes the reading does not show yet: positive grown, negative given back.
  [[nodiscard]] int64_t unseenBytes(const std::optional<HostMemory> &host) const noexcept;
  [[nodiscard]] MemoryGovernorSnapshot
  snapshot(const std::optional<HostMemory> &hostMemory, const HostRule &rule) const noexcept;

  metal::MetalBackend &backend_;
  uint64_t limitBytes_ = 0;
  uint64_t hostReserveBytes_ = 0;
  uint64_t hostSpareReserveBytes_ = 0;
  HostMemoryProvider hostMemory_;
  uint64_t untrackedReserveBytes_ = 0;
  uint64_t hostHeldBytes_ = 0;
  std::function<uint64_t()> unheld_;
  uint64_t reservedBytes_ = 0;
  uint64_t deniedReservations_ = 0;
  MemoryPressure systemPressure_ = MemoryPressure::Normal;
  MemoryLedger ledger_;
  // The innermost Scope's claim, and the released bytes its allocations have not taken back.
  ClaimId scope_;
  uint64_t fundedBytes_ = 0;
  // The most the charge may reach after an exchange. Unlike fund(), it never overrides critical pressure or the limit.
  uint64_t exchangeLimit_ = 0;
  HostRule hostRule_;
  // The largest unit a pool grows by. Kept, so that an admission inside a pool's growth does not read the pool.
  uint64_t growthUnitBytes_ = 0;
  // When the host will have settled from the last pass. bandWaived_: the last pass for a constrained host found
  // nothing to take.
  double nextHostPassMilliseconds_ = 0.0;
  bool bandWaived_ = false;
  // The last pass found less than the first request the host refused lacks, so optional work delays it by nothing.
  bool refusedUnmet_ = false;
  bool released_ = false;
  // What was still on its way back after the released engine's last pass.
  uint64_t releasedLanding_ = 0;
  // The time of the latest pass, and of the last that found the host short.
  double clockMilliseconds_ = 0.0;
  double shortMilliseconds_ = -std::numeric_limits<double>::infinity();
  // Oldest first.
  std::vector<Settling> settling_;
};

// Every engine that runs against a governor must be connected with this.
void connectToGovernor(EngineConfig &config, MemoryGovernor &governor);

} // namespace splash::engine
