#include "engine/MemoryGovernor.hpp"

#include "Checked.hpp"
#include "HostPages.hpp"
#include "engine/Engine.hpp"
#include "engine/MemoryPlan.hpp"

#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace splash::engine {

namespace {

// What the compressor keeps of a page is estimated from its ratio so far; at most half of the pages count as freed.
uint64_t compressionSavings(const HostMemoryPages &pages) noexcept {
  if (!pages.compressor || pages.compressed / 2 >= pages.compressor) return pages.anonymous / 2;
  if (pages.compressed <= pages.compressor) return 0;
  return pages.anonymous -
         static_cast<uint64_t>(static_cast<unsigned __int128>(pages.anonymous) * pages.compressor / pages.compressed);
}

// False when macOS does not report them.
bool sampleHostPages(vm_statistics64_data_t &pages, vm_size_t &pageSize) noexcept {
  mach_port_t host = mach_host_self();
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const kern_return_t pageResult = host_page_size(host, &pageSize);
  const kern_return_t pagesResult =
      pageResult == KERN_SUCCESS
          ? host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&pages), &count)
          : pageResult;
  mach_port_deallocate(mach_task_self(), host);
  return pagesResult == KERN_SUCCESS && pageSize;
}

// The host judges memory that a lane in service needs in any case as that lane's growth.
ClaimClass hostClass(const ClaimSpec &spec) noexcept { return spec.laneNeeds ? ClaimClass::InService : spec.cls; }

} // namespace

HostMemory estimateHostMemory(const HostMemoryPages &statistics, uint64_t pageSize,
                              bool compression) noexcept {
  // free_count includes the speculative pages, which external_page_count counts again.
  if (!pageSize || statistics.speculative > statistics.free) return {};
  uint64_t pages = statistics.free - statistics.speculative;
  for (uint64_t reclaimable : {statistics.fileBacked, statistics.purgeable})
    if (!checkedAdd(pages, reclaimable, pages)) return {};
  const uint64_t credit = compression ? compressionSavings(statistics) : 0;
  uint64_t available = 0, swappable = 0;
  if (!checkedAdd(pages, credit, available) || !checkedMultiply(available, pageSize, available) ||
      !checkedAdd(statistics.anonymous - credit, statistics.compressor, swappable) ||
      !checkedMultiply(swappable, pageSize, swappable))
    return {};
  return {available, (pages + credit / 2) * pageSize, swappable};
}

std::optional<HostMemory> queryHostMemory() noexcept {
  vm_size_t pageSize = 0;
  vm_statistics64_data_t statistics{};
  if (!sampleHostPages(statistics, pageSize)) return std::nullopt;
  HostMemoryPages pages{.free = statistics.free_count,
                        .speculative = statistics.speculative_count,
                        .fileBacked = statistics.external_page_count,
                        .purgeable = statistics.purgeable_count,
                        .anonymous = statistics.internal_page_count,
                        .compressor = statistics.compressor_page_count,
                        .compressed = statistics.total_uncompressed_pages_in_compressor};
  const auto free = liveHostPages("vm.page_free_count"), fileBacked = liveHostPages("vm.page_pageable_external_count"),
             purgeable = liveHostPages("vm.page_purgeable_count"),
             anonymous = liveHostPages("vm.page_pageable_internal_count");
  if (free && fileBacked && purgeable && anonymous) {
    pages.free = *free;
    pages.speculative = 0;
    pages.fileBacked = *fileBacked;
    pages.purgeable = *purgeable;
    pages.anonymous = *anonymous;
  }
  return estimateHostMemory(
      pages, pageSize, querySystemMemoryPressure().value_or(MemoryPressure::Critical) != MemoryPressure::Critical);
}

HostTelemetry hostTelemetryOf(const task_vm_info &task, const vm_statistics64 &pages, uint64_t fileCacheMinimumPages,
                              uint64_t pageSize) noexcept {
  return {.physFootprintBytes = task.phys_footprint,
          .compressedBytes = task.compressed,
          .fileBackedBytes = uint64_t{pages.external_page_count} * pageSize,
          .inactiveBytes = (uint64_t{pages.inactive_count} + pages.speculative_count) * pageSize,
          .fileCacheMinimumBytes = fileCacheMinimumPages * pageSize};
}

std::optional<HostTelemetry> queryHostTelemetry() noexcept {
  task_vm_info_data_t task{};
  mach_msg_type_number_t taskCount = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&task), &taskCount) != KERN_SUCCESS)
    return std::nullopt;
  vm_size_t pageSize = 0;
  vm_statistics64_data_t pages{};
  uint32_t fileCacheMinimum = 0;
  size_t size = sizeof(fileCacheMinimum);
  if (!sampleHostPages(pages, pageSize) ||
      sysctlbyname("vm.vm_page_filecache_min", &fileCacheMinimum, &size, nullptr, 0) != 0 ||
      size != sizeof(fileCacheMinimum))
    return std::nullopt;
  return hostTelemetryOf(task, pages, fileCacheMinimum, pageSize);
}

std::optional<MemoryPressure> querySystemMemoryPressure() noexcept {
  uint32_t level = 0;
  size_t size = sizeof(level);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size,
                   nullptr, 0) != 0 || size != sizeof(level))
    return std::nullopt;
  switch (level) {
  case DISPATCH_MEMORYPRESSURE_NORMAL: return MemoryPressure::Normal;
  case DISPATCH_MEMORYPRESSURE_WARN: return MemoryPressure::Warning;
  case DISPATCH_MEMORYPRESSURE_CRITICAL: return MemoryPressure::Critical;
  default: return std::nullopt;
  }
}

std::optional<std::string> hostShortfall(const std::optional<HostMemory> &host, uint64_t reserveBytes,
                                         MemoryPressure pressure, uint64_t bytes) {
  if (!host)
    return "reclaimable host memory cannot be measured";
  if (host->available > reserveBytes + bytes && pressure != MemoryPressure::Critical)
    return std::nullopt;
  return std::to_string(host->available / kMiB) + " MiB reclaimable, " +
         (bytes ? std::to_string((bytes + kMiB - 1) / kMiB) + " MiB needed next, " : "") +
         std::to_string(reserveBytes / kMiB) + " MiB protected for macOS, system pressure " +
         memoryPressureName(pressure);
}

MemoryGovernor::MemoryGovernor(metal::MetalBackend &backend, uint64_t limitBytes,
                               uint64_t hostReserveBytes, uint64_t hostSpareReserveBytes,
                               HostMemoryProvider hostMemory, uint64_t untrackedReserveBytes, uint64_t hostHeldBytes)
    : backend_(backend), limitBytes_(limitBytes), hostReserveBytes_(hostReserveBytes),
      hostSpareReserveBytes_(hostSpareReserveBytes), hostMemory_(std::move(hostMemory)),
      untrackedReserveBytes_(untrackedReserveBytes), hostHeldBytes_(hostHeldBytes) {
  if (!limitBytes_) {
    throw std::invalid_argument("memory governor limit must be positive");
  }
  if (!hostReserveBytes_) {
    throw std::invalid_argument("host memory reserve must be positive");
  }
  if (!hostMemory_) {
    throw std::invalid_argument("host memory provider must be present");
  }
  if (chargedBytes(true) > limitBytes_) {
    throw metal::MetalAllocationError(
        "existing Metal allocations exceed memory governor limit",
        metal::AllocationFailure::EngineBudget);
  }
  const std::optional<HostMemory> host = hostMemory_();
  if (!host || host->available <= hostReserveBytes_) {
    throw metal::MetalAllocationError(
        "host available memory does not satisfy the system reserve",
        metal::AllocationFailure::HostPressure);
  }
}

MemoryGovernor::MemoryGovernor(metal::MetalBackend &backend, const EngineMemoryBreakdown &budget,
                               HostMemoryProvider hostMemory)
    : MemoryGovernor(backend, budget.hardBudgetBytes,
                     EngineMemoryPolicy::hostAvailableReserveBytes(budget.physicalMemoryBytes),
                     EngineMemoryPolicy::hostSpareReserveBytes(budget.physicalMemoryBytes), std::move(hostMemory),
                     budget.pipelineReserveBytes + budget.runtimeOverheadReserveBytes, budget.streamedTableBytes) {}

uint64_t
MemoryGovernor::chargedBytes(bool refreshDevice) const noexcept {
  metal::MetalMemoryStats memory = refreshDevice
      ? backend_.refreshMemoryStats()
      : backend_.memoryStats();
  // The rest of the device's footprint is charged only where it exceeds the untracked reserve.
  const uint64_t accounted = saturatingAdd(memory.allocatedBytes, untrackedReserveBytes_);
  return saturatingAdd(std::max(accounted, memory.deviceCurrentAllocatedBytes),
                       hostHeldBytes_ + (unheld_ ? unheld_() : 0));
}

std::optional<HostMemory> MemoryGovernor::sampleHost() const noexcept {
  try {
    return hostMemory_();
  } catch (...) {
    return std::nullopt;
  }
}

uint64_t MemoryGovernor::hostHeadroomBytes(const std::optional<HostMemory> &host) const noexcept {
  const uint64_t taken = hostSpareReserveBytes_ + reservedBytes_ + std::max<int64_t>(unseenBytes(host), 0);
  return host ? saturatingSubtract(host->spare, taken) : 0;
}

int64_t MemoryGovernor::unseenBytes(const std::optional<HostMemory> &host) const noexcept {
  if (!host || settling_.empty())
    return 0;
  const auto grown = static_cast<int64_t>(chargedBytes() - settling_.front().charge);
  const auto shown = static_cast<int64_t>(settling_.front().spare - host->spare);
  return std::clamp(grown - shown, std::min<int64_t>(grown, 0), std::max<int64_t>(grown, 0));
}

MemoryGovernor::Settling MemoryGovernor::settlingFrom(const std::optional<HostMemory> &host) const noexcept {
  return {chargedBytes(true), (host ? host->spare : 0) - unseenBytes(host),
          clockMilliseconds_ + kHostSettleMilliseconds};
}

bool MemoryGovernor::tryReserve(uint64_t bytes, metal::AllocationFailure &failure) {
  if (!bytes) {
    throw std::invalid_argument("memory reservation must be positive");
  }
  if (!scope_)
    throw std::logic_error("memory was allocated outside a claim's scope");
  const uint64_t observed = chargedBytes(true);
  uint64_t requested = 0;
  const bool overflows = !checkedAdd(reservedBytes_, bytes, requested);
  const std::optional<HostMemory> host = sampleHost();
  sampleHostRule(host);
  const bool engineFits = !overflows && observed <= limitBytes_ && requested <= limitBytes_ - observed;
  // Room held by claims ranked above the scope's is not available to it.
  const ClaimState &claim = ledger_.claim(scope_);
  const bool fits = engineFits && ledger_.heldBytes(scope_) <= limitBytes_ - observed - requested;
  const ClaimClass cls = hostClass(claim.spec);
  // A finishing lane's one reservation can only lower the charge, even short of the margin.
  const bool ending = claim.spec.finishingLane && !claim.spec.requestId;
  const uint64_t ceiling = std::exchange(exchangeLimit_, 0);
  const bool exchanged = !overflows && observed < ceiling && requested <= ceiling - observed && host &&
                         hostRule_.level() != MemoryPressure::Critical &&
                         (ending || !hostRule_.deficitBytes(ledger_.hostRefusedWaitingBytes(scope_) + bytes, 0));
  // Swapping makes room for what serving needs at all, but not beside what other programs hold wired.
  const bool swapFits = cls != ClaimClass::Floor || !host ||
                        saturatingAdd(host->available, host->swappable) > saturatingAdd(hostReserveBytes_, bytes);
  const bool hostAdmits =
      exchanged || (!ending && swapFits && hostRule_.admits(cls, hostBytes(cls, bytes), claim.hostExempt));
  // Memory that the scope's own work released pays for an allocation of no more than that, under critical pressure
  // too, since the net charge does not rise.
  const bool funded = !ending && !overflows && bytes <= fundedBytes_;
  if (!funded && (!fits || !hostAdmits)) {
    // One that both refuse counts as the host's, whose refusal lifts with its pressure.
    failure = hostAdmits ? metal::AllocationFailure::EngineBudget : metal::AllocationFailure::HostPressure;
    if (deniedReservations_ != std::numeric_limits<uint64_t>::max())
      ++deniedReservations_;
    ledger_.refused(scope_, {.bytes = bytes, .hostRefused = !hostAdmits});
    ledger_.allocationRefused();
    return false;
  }
  // A pool's growth reaches the host's counters only as it fills.
  if (claim.spec.cls == ClaimClass::Growth)
    settling_.push_back(settlingFrom(host));
  reservedBytes_ = requested;
  return true;
}

metal::AllocationAdmission MemoryGovernor::allocationAdmission() noexcept {
  return [this](uint64_t bytes, const std::function<void()> &allocate) -> metal::AllocationResult {
    const struct Reservation {
      uint64_t &reserved;
      const uint64_t before = reserved;
      ~Reservation() { reserved = before; }
    } reservation{reservedBytes_};
    metal::AllocationFailure failure;
    if (!tryReserve(bytes, failure))
      return failure;
    try {
      allocate();
    } catch (const metal::MetalAllocationError &error) {
      // Host headroom is an estimate; the driver can still deny the allocation.
      ledger_.allocationRefused();
      return error.failure();
    }
    // A refusal, the driver's too, uses up none of what the scope's work released.
    fundedBytes_ = saturatingSubtract(fundedBytes_, bytes);
    return {};
  };
}

void MemoryGovernor::setPressure(MemoryPressure pressure) noexcept {
  systemPressure_ = pressure;
}

MemoryGovernorSnapshot MemoryGovernor::snapshot() const noexcept {
  const std::optional<HostMemory> host = sampleHost();
  // A copy, so that a snapshot does not move the governor's own rule.
  HostRule rule = hostRule_;
  sample(rule, host);
  MemoryGovernorSnapshot result = snapshot(host, rule);
  result.hostTelemetry = queryHostTelemetry();
  return result;
}

MemoryGovernorSnapshot MemoryGovernor::evaluate() noexcept {
  const std::optional<HostMemory> host = sampleHost();
  growthUnitBytes_ = ledger_.largestGrowthUnit();
  sampleHostRule(host);
  return snapshot(host, hostRule_);
}

uint64_t MemoryGovernor::untrackedBytes() const noexcept {
  const metal::MetalMemoryStats memory = backend_.memoryStats();
  return saturatingSubtract(memory.deviceCurrentAllocatedBytes, memory.allocatedBytes);
}

MemoryGovernorSnapshot
MemoryGovernor::snapshot(const std::optional<HostMemory> &hostMemory,
                         const HostRule &rule) const noexcept {
  const uint64_t observed = chargedBytes();
  const uint64_t used = saturatingAdd(observed, reservedBytes_);
  const MemoryPressure pressure = rule.level() == MemoryPressure::Critical ? MemoryPressure::Critical
                                  : rule.constrained()                     ? MemoryPressure::Warning
                                                                           : rule.level();
  const bool hostGrowthAllowed = rule.admits(ClaimClass::Growth, 0, false);
  MemoryGovernorSnapshot snapshot{
      limitBytes_,
      observed,
      saturatingSubtract(limitBytes_, used),
      pressure,
      deniedReservations_,
      hostMemory.has_value(),
      hostMemory ? hostMemory->available : 0,
      hostReserveBytes_,
      hostMemory ? hostMemory->spare : 0,
      hostSpareReserveBytes_,
      hostHeadroomBytes(hostMemory),
      systemPressure_,
      hostGrowthAllowed,
  };
  ledger_.fill(snapshot, observed);
  return snapshot;
}

MemoryGovernor::Scope::Scope(MemoryGovernor &governor, ClaimId claim) noexcept
    : governor_(governor), previousClaim_(std::exchange(governor.scope_, claim)),
      previousFunded_(std::exchange(governor.fundedBytes_, 0)),
      previousExchange_(std::exchange(governor.exchangeLimit_, 0)) {}

MemoryGovernor::Scope::~Scope() {
  governor_.scope_ = previousClaim_;
  governor_.fundedBytes_ = previousFunded_;
  governor_.exchangeLimit_ = previousExchange_;
}

std::function<void(uint64_t)> MemoryGovernor::returningLane() {
  const auto &spec = ledger_.claim(scope_).spec;
  if (spec.cls != ClaimClass::Optional || !spec.finishingLane || spec.requestId)
    throw std::logic_error("a lane returned outside its finishing claim");
  return [this, claim = scope_, before = chargedBytes(true)](uint64_t released) {
    if (scope_.value != claim.value)
      throw std::logic_error("a lane returned in another claim");
    exchangeLimit_ = std::min(before, saturatingAdd(chargedBytes(true), released));
  };
}

void MemoryGovernor::fund(uint64_t bytes) {
  if (!scope_)
    throw std::logic_error("memory was released for an allocation outside a claim's scope");
  fundedBytes_ = saturatingAdd(fundedBytes_, bytes);
}

void MemoryGovernor::HostRule::sample(uint64_t headroom, std::optional<int64_t> lacking, MemoryPressure system,
                                      uint64_t hysteresisBytes, uint64_t refusedWaitingBytes,
                                      bool reclaimShort) noexcept {
  headroom_ = headroom;
  lacking_ = lacking;
  system_ = system;
  const uint64_t reach = refusedWaitingBytes ? std::min(hysteresisBytes, refusedWaitingBytes) : hysteresisBytes;
  if (headroom_ < kHostMarginBytes)
    constrained_ = true;
  else if (reclaimShort || headroom_ - kHostMarginBytes >= reach)
    constrained_ = false;
}

bool MemoryGovernor::HostRule::admits(ClaimClass cls, uint64_t bytes, bool hostExempt) const noexcept {
  if (system_ == MemoryPressure::Critical)
    return false;
  if (cls == ClaimClass::Floor || ((cls == ClaimClass::InService || cls == ClaimClass::Growth) && hostExempt))
    return true;
  const bool keepsMargin = headroom_ >= bytes && headroom_ - bytes >= kHostMarginBytes;
  if (cls == ClaimClass::InService)
    return keepsMargin && system_ == MemoryPressure::Normal;
  return keepsMargin && system_ == MemoryPressure::Normal && !constrained_;
}

uint64_t MemoryGovernor::HostRule::deficitBytes(uint64_t refusedWaitingBytes, uint64_t returningBytes) const noexcept {
  // Missing telemetry holds elective work back but is no evidence that
  // memory must be given back.
  if (!lacking_)
    return 0;
  return static_cast<uint64_t>(std::max<int64_t>(*lacking_ + refusedWaitingBytes - returningBytes, 0));
}

void MemoryGovernor::sample(HostRule &rule, const std::optional<HostMemory> &host) const noexcept {
  const int64_t taken = kHostMarginBytes + hostSpareReserveBytes_ + reservedBytes_ + unseenBytes(host);
  rule.sample(hostHeadroomBytes(host), host ? std::optional<int64_t>(taken - host->spare) : std::nullopt,
              systemPressure_, growthUnitBytes_, ledger_.hostRefusedWaitingBytes(), bandWaived_);
}

void MemoryGovernor::sampleHostRule(const std::optional<HostMemory> &host) noexcept {
  sample(hostRule_, host);
  // A waiver ends with the band it was given in.
  if (!hostRule_.constrained())
    bandWaived_ = false;
}

uint64_t MemoryGovernor::roomBytes() const noexcept {
  return saturatingSubtract(saturatingSubtract(limitBytes_, chargedBytes()), reservedBytes_);
}

Need MemoryGovernor::need(ClaimId claim, const std::optional<Need> &inPlace) const {
  // A refusal records only the bytes and whether the host refused them.
  const Need &refused = ledger_.claim(claim).refusal;
  Need need = inPlace.value_or(Need{});
  need.bytes = refused.bytes;
  need.hostRefused = refused.hostRefused;
  return need;
}

std::array<uint32_t, kv::kPageForms> MemoryGovernor::heldPages(ClaimId claim) const {
  const std::optional<HostMemory> host = sampleHost();
  const uint64_t hostRoom =
      systemPressure_ == MemoryPressure::Normal ? saturatingSubtract(hostHeadroomBytes(host), kHostMarginBytes) : 0;
  return ledger_.heldPages(claim, std::min(roomBytes(), hostRoom));
}

std::optional<uint64_t> MemoryGovernor::exchangePrepayment(const ClaimSpec &spec, const StartExchange &exchange,
                                                          uint64_t bytes, ClaimId claim) {
  const auto host = sampleHost();
  sampleHostRule(host);
  if (!host || hostRule_.level() == MemoryPressure::Critical)
    return std::nullopt;
  if (!bytes && exchange.pooled == StartExchange::Reuse::FullProjection)
    return 0;
  const uint64_t deficit = hostRule_.deficitBytes(ledger_.hostRefusedWaitingBytes(claim), 0);
  if (!bytes && deficit)
    return std::nullopt;
  if (!bytes && exchange.pooled == StartExchange::Reuse::RestoredPrompt)
    return 0;
  Need projected = exchange.projected;
  projected.bytes = saturatingAdd(projected.bytes, saturatingAdd(bytes, deficit));
  ClaimSpec immediate = spec;
  immediate.timing = NeedTiming::Immediate;
  const uint64_t offer = ledger_.available(immediate, projected, 0, hostRule_.level());
  if (offer == projected.bytes)
    return saturatingAdd(exchange.prepayBytes, deficit);
  // Cache that would pay once written is written first, not dropped.
  if (!deficit)
    ledger_.writeAhead(immediate, projected, projected.bytes - offer, hostRule_.level());
  return std::nullopt;
}

FreeResult MemoryGovernor::payHost(ClaimId claim, const Need &need, FreeMode mode) {
  const Settling before = settlingFrom(sampleHost());
  const Scope scope(*this, claim);
  const FreeResult result = ledger_.free(claim, need, 0, hostRule_.level(), mode);
  if (result.gave())
    settling_.push_back(before);
  return result;
}

FreeResult MemoryGovernor::free(ClaimId claim, const Need &need, const StartExchange *exchange) {
  const ClaimState &state = ledger_.claim(claim);
  const Need refusal = state.refusal;
  // First its allocation, the room for its growth and any host deficit must be free. The retry samples the host again.
  const auto prepay = exchange && scope_ == claim ? exchangePrepayment(state.spec, *exchange, need.bytes, claim)
                                                  : std::nullopt;
  const uint64_t before = prepay ? chargedBytes(true) : 0;
  FreeResult result;
  if (prepay) {
    Need take = need;
    take.hostRefused = false;
    take.bytes = saturatingAdd(take.bytes, *prepay);
    take.afterStart = exchange->projected.afterStart;
    take.keptPages = exchange->projected.keptPages;
    result = payHost(claim, take, FreeMode::ImmediateExchange);
  } else {
    const Scope scope(*this, claim);
    result = ledger_.free(claim, need, roomBytes(), hostRule_.level(),
                          hostClass(state.spec) == ClaimClass::InService ? FreeMode::AllowHostExemption
                                                                         : FreeMode::Normal);
  }
  // Put back what the claim lacks: a refusal of what its own takes allocate says nothing of it.
  ledger_.refused(claim, refusal);
  if (prepay && result.outcome == FreeOutcome::Met && !result.laterBytes && result.nowBytes)
    exchangeLimit_ = std::min(saturatingSubtract(before, *prepay),
                              saturatingAdd(chargedBytes(true), result.nowBytes));
  return result;
}

uint64_t MemoryGovernor::available(const ClaimSpec &spec, const Need &need, const RestoredChains *kept) const {
  return ledger_.available(spec, need, roomBytes(), hostRule_.level(), kept);
}

bool MemoryGovernor::admits(ClaimClass cls) const noexcept { return hostRule_.admits(cls, 0, false); }

bool MemoryGovernor::copyDemand() const noexcept { return ledger_.copyDemand(); }

bool MemoryGovernor::claimWaiting() const noexcept { return ledger_.claimWaiting(); }

bool MemoryGovernor::canKeepIdleReply(uint64_t bytes) const noexcept {
  if (systemPressure_ == MemoryPressure::Critical || bytes > kHostMarginBytes)
    return false;
  const auto host = sampleHost();
  return host && hostHeadroomBytes(host) >= bytes;
}

// Takes up to `target` for the host at once, net of what already lands. Pending while memory lands and the claim may
// wait for writes; Short when it found nothing to take.
FreeResult MemoryGovernor::hostPass(uint64_t target, bool takesReuse) {
  const ClaimSpec spec{.cls = ClaimClass::Host, .takesReuse = takesReuse};
  const Need need{.bytes = target};
  const MemoryPressure pressure = hostRule_.level();
  const uint64_t found = ledger_.available(spec, need, 0, pressure);
  const ClaimId claim = ledger_.open(spec);
  FreeResult result = payHost(claim, {.bytes = std::min(target, found)}, FreeMode::Normal);
  ledger_.close(claim);
  const bool waits = takeRights(spec, need, pressure, std::nullopt).waitsForWrites;
  if (result.outcome == FreeOutcome::Met && !result.nowBytes && !result.laterBytes)
    result.outcome = waits && ledger_.returning().landingBytes ? FreeOutcome::Pending : FreeOutcome::Short;
  return result;
}

uint64_t MemoryGovernor::hostBytes(ClaimClass cls, uint64_t bytes) const noexcept {
  if (cls == ClaimClass::Growth)
    return saturatingAdd(bytes, ledger_.laneDemandBytes());
  return cls == ClaimClass::Optional && !refusedUnmet_ ? saturatingAdd(bytes, ledger_.hostRefusedWaitingBytes(scope_))
                                                       : bytes;
}

GrowthHost MemoryGovernor::growthHost(bool paced) {
  // Sampled anew for each unit, to count those grown before it.
  return {.admits =
              [this](uint64_t bytes, uint64_t funded) {
                sampleHostRule(sampleHost());
                // A unit that the cache funds whole leaves the host as it is.
                if (funded >= bytes)
                  return hostRule_.level() != MemoryPressure::Critical &&
                         !hostRule_.deficitBytes(ledger_.hostRefusedWaitingBytes(), ledger_.returning().landingBytes);
                return hostRule_.admits(ClaimClass::Growth, hostBytes(ClaimClass::Growth, bytes - funded), false);
              },
          .paced = paced,
          .growsLent = clockMilliseconds_ - shortMilliseconds_ >= 1000.0 * kLendQuietSeconds,
          .grow = [this](ClaimId claim, model::ElasticPool &pool) {
            // The pass admitted the unit on its net change, so its allocation passes the host.
            ledger_.setHostExempt(claim, true);
            const Scope scope(*this, claim);
            return pool.grow(allocationAdmission());
          }};
}

void MemoryGovernor::beginPass(double nowMilliseconds) {
  clockMilliseconds_ = nowMilliseconds;
  ledger_.setNow(nowMilliseconds / 1000.0);
  std::erase_if(settling_, [&](const Settling &before) { return before.until <= nowMilliseconds; });
  growthUnitBytes_ = ledger_.largestGrowthUnit();
  sampleHostRule(sampleHost());
}

bool MemoryGovernor::controlPass(double nowMilliseconds) {
  beginPass(nowMilliseconds);
  const bool critical = hostRule_.level() == MemoryPressure::Critical;
  std::optional<FreeResult> pass;
  if (nowMilliseconds >= nextHostPassMilliseconds_) {
    const uint64_t refused = ledger_.hostRefusedWaitingBytes();
    if (critical) {
      // One sized claim per settled second while critical pressure lasts.
      pass = hostPass(kHostMarginBytes + refused, refused != 0);
      nextHostPassMilliseconds_ = nowMilliseconds + kHostSettleMilliseconds;
    } else {
      // As for any claim, cache goes for the first request the host refused only where it covers all of its need.
      const uint64_t landing = ledger_.returning().landingBytes;
      const uint64_t whole = hostRule_.deficitBytes(ledger_.firstHostRefusedBytes(), landing);
      refusedUnmet_ = refused && ledger_.available({.cls = ClaimClass::Host, .takesReuse = true}, {.bytes = whole}, 0,
                                                   hostRule_.level()) < whole;
      const bool serves = refused && !refusedUnmet_;
      if (const uint64_t deficit = serves ? whole : hostRule_.deficitBytes(0, landing); deficit || refusedUnmet_)
        pass = hostPass(std::min(kHostMarginBytes, deficit), serves);
    }
  }
  if (pass)
    shortMilliseconds_ = nowMilliseconds;
  // It gives its whole cache, certain reuse too, and passes again as soon as what lands changes.
  if (const uint64_t landing = ledger_.returning().landingBytes;
      !pass && released_ && (nowMilliseconds >= nextHostPassMilliseconds_ || landing != releasedLanding_)) {
    pass = hostPass(std::numeric_limits<uint64_t>::max(), true);
    releasedLanding_ = ledger_.returning().landingBytes;
  }
  // After the host's claim, so that growth never competes with what the host takes.
  if (!critical)
    ledger_.grow(roomBytes(), growthHost(true));
  if (pass) {
    // Only a pass that found nothing to take waives the band: then only other applications could return the rest.
    if (hostRule_.constrained())
      bandWaived_ = pass->outcome == FreeOutcome::Short;
    // One that waits for landings is also judged again only once the host has settled, not at every loop iteration.
    if (pass->nowBytes || pass->laterBytes || pass->outcome == FreeOutcome::Pending)
      nextHostPassMilliseconds_ = nowMilliseconds + kHostSettleMilliseconds;
  }
  return pass && pass->outcome == FreeOutcome::Pending;
}

void MemoryGovernor::growToTargets(double nowMilliseconds, MemoryPressure pressure) {
  systemPressure_ = pressure;
  beginPass(nowMilliseconds);
  ledger_.grow(roomBytes(), growthHost(false));
}

void connectToGovernor(EngineConfig &config, MemoryGovernor &governor) { config.governor = &governor; }

} // namespace splash::engine
