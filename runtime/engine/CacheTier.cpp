#include "engine/Cache.hpp"

#include "engine/DiskLabels.hpp"
#include "StderrLine.hpp"

#include <chrono>
#include <functional>
#include <stdexcept>
#include <utility>

namespace splash::engine {

// Disk tier: restores and demotions in flight, the quota they draw on, and
// states promoted back into RAM.

TokenAdmission Cache::restoreRequest(uint64_t requestId, const CacheLookup &lookup,
                                     std::array<uint32_t, kv::kPageForms> held) {
  Request &active = request(requestId);
  if (!active.pages.empty() || !active.cachedBlocks.empty()) {
    throw std::logic_error("restore target already owns KV pages");
  }
  if (!lookup.state)
    return {};
  KvCache::Chain chain = kv_.chain(lookup.state->kvBlock());
  const bool spills = active.mode == KvMode::Spill;
  const uint32_t densePages = spill_ ? spill_->densePages : 0;
  // Resident blocks are a rooted prefix of the chain. A disk-only block
  // comes back whole, and past a Spill request's dense history as its index
  // alone. A spilled block comes back whole for a Resident request that
  // would be its only holder, once no transfer moves it: no other request
  // can read its page while its bytes land.
  const auto restoredForm = [&](uint32_t position) {
    return spills && position >= densePages ? kv::PageForm::Index : kv::PageForm::Full;
  };
  // The lane's window reads the units of the resumed state's tail: the
  // first windowPages blocks before its end, and no unit before them.
  const auto restoredBlocks = static_cast<uint32_t>(chain.blocks.size());
  const uint32_t windowFrom = window_ ? restoredBlocks - std::min(restoredBlocks, window_->windowPages) : 0;
  // The pages taken by form (kv::PageForm): each disk-only block's base
  // page, and in the window each block's unit where it holds none: a
  // disk-only block's, which it holds while its restore fills it, or the
  // lane's own, into which a resident block's window part is read.
  const auto restoredPages = [&](uint32_t position) {
    const uint64_t block = chain.blocks[position];
    return (chain.pages[position] == KvCache::noPage ? 1 : 0) +
           (position >= windowFrom && !kv_.holdsUnit(block) ? kv_.unitPages() : 0);
  };
  std::array<uint32_t, kv::kPageForms> restored{};
  std::array<std::vector<uint32_t>, kv::kPageForms> taken;
  std::vector<uint32_t> unspilled;
  for (uint32_t position = 0; position < chain.blocks.size(); ++position) {
    const uint32_t page = chain.pages[position];
    const uint64_t block = chain.blocks[position];
    restored[static_cast<size_t>(restoredForm(position))] += restoredPages(position);
    if (page != KvCache::noPage && !spills && pool_.form(page) == kv::PageForm::Index && !kv_.held(block) &&
             kv_.transfer(block) == KvCache::Transfer::None)
      unspilled.push_back(page);
  }
  if (std::ranges::any_of(restored, [](uint32_t pages) { return pages != 0; }) && !tier_)
    throw std::logic_error("disk-only KV block without a disk tier");
  // All or nothing: pages one admission took go back when the next fails,
  // and the refusal names the free pages of every form the attempt takes
  // (beyond those held), which the room made for it keeps: their extents,
  // emptied, would go, and the retry would allocate them again.
  const auto refused = [&](TokenAdmission admission) {
    for (const std::vector<uint32_t> &pages : taken)
      for (uint32_t page : pages)
        pool_.releasePage(page, false);
    for (size_t each = 0; each < restored.size(); ++each) {
      const uint64_t takes = restored[each] + (each == static_cast<size_t>(kv::PageForm::Full) ? unspilled.size() : 0);
      if (takes)
        admission.keptPages[each] = static_cast<uint32_t>(
            std::min<uint64_t>(takes + held[each], std::numeric_limits<uint32_t>::max()));
    }
    return admission;
  };
  for (const kv::PageForm form : kv::kAllPageForms) {
    const auto each = static_cast<size_t>(form);
    if (!restored[each])
      continue;
    if (const TokenAdmission admission = admitPages(restored[each], taken[each], form, held[each]);
        !admission.granted())
      return refused(admission);
  }
  if (!unspilled.empty()) {
    const KvPageMoveResult moved =
        pool_.movePages(unspilled, kv::PageForm::Full, held[static_cast<size_t>(kv::PageForm::Full)]);
    if (!moved.granted())
      return refused({TokenAdmissionFailure::Denied, static_cast<uint32_t>(unspilled.size()),
                      pool_.freePageCount(), moved.failure});
    followMoves(moved.moves);
    spilled_.unspills += unspilled.size();
  }
  kv_.refreshCopies(chain.blocks);
  // Its state copies too: one order of copies by the conversation's use.
  for (const uint64_t block : chain.blocks)
    states_.refreshCopy(block);
  kv_.retainActive(chain.blocks.back());
  active.windowFrom = windowFrom;
  std::array<size_t, kv::kPageForms> next{};
  for (uint32_t position = 0; position < chain.blocks.size(); ++position) {
    const uint64_t block = chain.blocks[position];
    uint32_t &page = chain.pages[position];
    const auto form = static_cast<size_t>(restoredForm(position));
    if (page == KvCache::noPage) {
      // Root first, so every restored block finds its parent resident. The
      // admission's reference is the request's.
      // In the window it takes its unit too while the restore fills it,
      // which reads its window part with its base part.
      page = taken[form][next[form]++];
      const size_t unit = position >= windowFrom ? kv_.unitPages() : 0;
      kv_.adoptPage(block, page, std::span(taken[form]).subspan(next[form], unit));
      next[form] += unit;
      startRestore(block);
    } else {
      // A spilled block moved back to a Full page is restored whole.
      const bool moved = kv_.page(block) != page;
      page = kv_.page(block);
      kv_.holdPage(page);
      if (position >= active.windowFrom)
        for (const uint32_t each : kv_.window(block))
          pool_.retainPage(each, false);
      if (moved)
        startRestore(block);
    }
    const bool reads = position >= active.windowFrom;
    // A tail block without its unit in memory has its window part on the
    // SSD (KvCache::needsUnit): it is read into the lane's own unit pages.
    std::vector<uint32_t> window(kv_.window(block).begin(), kv_.window(block).end());
    if (reads && kv_.unitPages() && window.empty()) {
      window.assign(taken[form].begin() + static_cast<std::ptrdiff_t>(next[form]),
                    taken[form].begin() + static_cast<std::ptrdiff_t>(next[form] + kv_.unitPages()));
      next[form] += kv_.unitPages();
      startUnitRead(block, window, requestId);
      ++active.pendingRestores;
    }
    for (uint32_t table = 0; table < active.windows.size(); ++table)
      active.windows[table].push_back(reads ? window[table] : KvCache::noPage);
    active.indexPages += pool_.form(page) == kv::PageForm::Index;
    if (auto restore = restores_.find(block); restore != restores_.end()) {
      restore->second.waiters.push_back(requestId);
      ++active.pendingRestores;
    }
  }
  active.pages = std::move(chain.pages);
  if (!active.cachedBlocks.empty())
    kv_.historyChanged(active.cachedBlocks.back());
  active.cachedBlocks = std::move(chain.blocks);
  if (!active.cachedBlocks.empty())
    kv_.historyChanged(active.cachedBlocks.back());
  if (spill_)
    for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index)
      active.heldCopies += holdsCopy(active, index);
  pagesChanged(active, 0);
  // A Spill request's commitment holds a slot for each page without a copy
  // (chainCopies). A reclaim may have written copies for blocks of the
  // chain since it committed, as allocate() runs one around this restore:
  // their pages are written already, and their copies count as held now.
  if (spills) {
    const auto copied = static_cast<uint32_t>(
        std::ranges::count_if(active.cachedBlocks, [&](uint64_t block) { return kv_.kvCopied(block); }));
    if (copied > active.committedCopies)
      returnCommitment(active, copied - active.committedCopies);
    oweCopies(active, active.cachedBlocks);
  }
  if (tier_)
    tier_->submitRestores();
  return {};
}

KvRestoreStatus Cache::kvRestoreStatus(uint64_t requestId) const {
  const Request &active = request(requestId);
  if (active.restoreFailed)
    return KvRestoreStatus::Failed;
  return active.pendingRestores ? KvRestoreStatus::Pending : KvRestoreStatus::None;
}

void Cache::startUnitRead(uint64_t block, std::span<const uint32_t> pages, uint64_t requestId) {
  if (!kv_.windowCopied(block))
    throw std::logic_error("a tail block holds its window K/V neither in memory nor on the SSD");
  UnitRead read{block, {kv_.page(block)}, nullptr, {requestId}};
  read.pages.insert(read.pages.end(), pages.begin(), pages.end());
  // The read holds the unit pages it fills until it lands, whoever lets
  // them go first. The base page, whose extent the tier reads too, stays
  // the block's, which the request it reads for holds; no compaction moves
  // either (pagesInTransfer). Holding the base page itself would make it
  // active with no request on it, which the count and the take judge
  // apart.
  for (const uint32_t page : pages)
    pool_.retainPage(page, false);
  if (tier_->canRestore())
    read.transfer = tier_->restore(kv_.slot(block), kv::componentBit(kv::Component::Window), read.pages,
                                   completionNotifier_);
  unitReads_.push_back(std::move(read));
}

void Cache::startRestore(uint64_t block) {
  kv_.setTransfer(block, KvCache::Transfer::Filling);
  Restore &restore = restores_[block];
  restore.started = AwakeClock::now();
  if (tier_->canRestore())
    restore.transfer =
        tier_->restore(kv_.slot(block), kv_.heldParts(block) & parts_, kv_.pages(block), completionNotifier_);
}

void Cache::promoteState(const CacheLookup &lookup,
                         const std::function<std::shared_ptr<const CompositeState>()> &copy,
                         std::optional<uint64_t> lane) {
  if (!lookup.state) return;
  const auto block = lookup.state->kvBlock();
  const auto *source = lookup.state->state().get();
  if (!states_.promotable(block, source)) return;
  // A RAM copy's tail holds its units in memory: the lane's, which read its
  // window parts back, taken once the copy is made. The copy only saves a
  // later read, its room what its claim frees (Engine::promotedCopy): that
  // claim may take a state whose tail shared blocks, and their units.
  auto state = tailUnits(block, lane) ? copy() : nullptr;
  const std::optional<KvCache::TailUnits> units =
      state && states_.promotable(block, source) ? tailUnits(block, lane) : std::nullopt;
  if (!units) {
    states_.promotionSkipped();
    return;
  }
  const KvCache::DeferredReleases scope{kv_};
  states_.promote(block, source, std::move(state), *units);
}

Cache::LeafReclaim Cache::demoteKv(const Walk &walk, uint64_t block) {
  if (!takesCacheWrites())
    return LeafReclaim::Impossible;
  // A demotion that cannot start waits while a transfer in flight returns
  // something to the walk (transfersInFlight(walk)): a reclaim write, which
  // frees room in the tier or the quota, or a copy ahead whose block the
  // walk then frees through it, which frees memory though no quota: with
  // the quota full the walk waits for such a copy too. A copy ahead the walk
  // cannot free through is not waited for; the tier's share keeps Reclaim
  // writes in flight whenever its slots are full, so a full tier is always
  // waited out. With nothing in flight for the walk, the leaf goes without
  // a copy.
  const auto room = [&] { return transfersInFlight(walk) ? LeafReclaim::Pending : LeafReclaim::Impossible; };
  // Do not discard a disk copy for a transfer that cannot start yet.
  if (!tier_->canDemote(WriteClass::Reclaim)) {
    ++kvTier_.demotionsRefused;
    return room();
  }
  const auto [parts, into] = copyParts(block);
  const KvCache::PassOver ownCopy{kv_, block};
  std::shared_ptr<KvDiskSlot> slot =
      acquireDiskSlot(parts, model::DiskBudget::Draw::Cache, kvNeededByStateInUse(block), false, into,
                      {.lastUse = kv_.lastUsed(block)});
  // Making room may have taken the states the leaf was kept for, slot or
  // not; it then goes like any leaf nothing needs.
  if (!kvNeededByState(block)) {
    giveSlotBack(slot, parts, into != nullptr);
    return LeafReclaim::Impossible;
  }
  // A quota that refused the write leaves the leaf to go without a copy.
  if (!slot && quotaRefused_) {
    ++kvTier_.demotionsRefused;
    return LeafReclaim::Impossible;
  }
  if (!slot)
    return room();
  if (!startKvWrite(block, std::move(slot), parts, into != nullptr, WriteClass::Reclaim)) {
    ++kvTier_.demotionsRefused;
    return room();
  }
  return LeafReclaim::Started;
}

void Cache::giveSlotBack(const std::shared_ptr<KvDiskSlot> &slot, kv::Components parts, bool into) {
  // A new copy's slot goes back as its last holder lets it go.
  if (slot && into)
    tier_->giveUp(slot, parts);
}

bool Cache::startKvWrite(uint64_t block, std::shared_ptr<KvDiskSlot> slot, kv::Components parts, bool into,
                         WriteClass write, bool unit) {
  ++diskCalls_;
  auto transfer = tier_->demote(kv_.pages(block), slot, parts, write, completionNotifier_);
  if (!transfer) {
    giveSlotBack(slot, parts, into);
    return false;
  }
  labelKv(block, slot, parts);
  kv_.setSlot(block, std::move(slot));
  kv_.setTransfer(block, KvCache::Transfer::Draining);
  writes_.push_back({block, write, std::move(transfer), parts, AwakeClock::now(), unit});
  return true;
}

Cache::CopyParts Cache::copyParts(uint64_t block, kv::Components want) const {
  const kv::Components held = kv_.heldParts(block) & parts_ & want;
  const std::shared_ptr<KvDiskSlot> slot = kv_.slot(block);
  // Beside its own copy, the parts it lacks; beside one of another
  // command's K/V, which no part of its own joins, all of them anew.
  if (slot && kv_.ownCopy(block))
    return {static_cast<kv::Components>(held & ~slot->parts()), slot};
  return {held, nullptr};
}

void Cache::labelKv(uint64_t block, const std::shared_ptr<KvDiskSlot> &slot, kv::Components parts) {
  if (!persistent_)
    return;
  // A copy's parts carry one serial, a part added later its copy's.
  if (parts & kv::componentBit(kv::Component::Base))
    kv_.setCopySerial(block, ++copySerial_);
  const KvCache::Key key = kv_.key(block);
  KvSlotLabel label{{block, key.parent, kv_.lastUsed(block), key.identity.lo, key.identity.hi, {}},
                    kv_.copySerial(block)};
  std::copy(key.tokens.begin(), key.tokens.end(), label.block.tokens.begin());
  tier_->label(slot, parts, encodeKvSlotLabel(label, parts_ != kv::componentBit(kv::Component::Base)));
}

std::shared_ptr<KvDiskSlot> Cache::acquireDiskSlot(kv::Components parts, model::DiskBudget::Draw draw, bool inUse,
                                                   bool ahead, const std::shared_ptr<KvDiskSlot> &into, Worth worth) {
  quotaRefused_ = false;
  // Making room is no use while the limit cannot hold the slot.
  if (diskBudget_ &&
      (draw == model::DiskBudget::Draw::Commitment ? diskBudget_->activeLimitBytes()
                                                   : diskBudget_->limitBytes()) < tier_->slotBytes(parts))
    return {};
  // A committed page is a request's KV, which comes before any cached copy:
  // once nothing else is left, it takes the spilled chain of a state in RAM
  // too, the state first. Only write-through draws on a commitment, and it
  // holds no state.
  const bool committed = draw == model::DiskBudget::Draw::Commitment;
  for (;;) {
    if (auto slot = tier_->acquireSlot(parts, draw, into)) {
      quotaFullAhead_ = quotaFullAhead_ && !ahead;
      return slot;
    }
    if (!freeDiskSpace(inUse, committed, ahead, committed ? Worth{} : worth) &&
        !(committed && evictStateOnDiskLeaf()))
      return {};
  }
}

bool Cache::evictStateOnDiskLeaf() {
  for (auto leaf = kv_.diskCandidate(false); leaf; leaf = kv_.diskCandidate(false, leaf->id)) {
    if (states_.stateResident(leaf->id) && !kvNeededByStateInUse(leaf->id)) {
      static_cast<void>(releaseState(leaf->id, true, false));
      return true;
    }
  }
  return false;
}

bool Cache::freeDiskSpace(bool inUse, bool active, bool ahead, Worth worth) {
  ++diskCalls_;
  const auto [next, refused] = nextDiskReplacement(inUse, active, ahead, worth);
  quotaRefused_ = refused;
  // Once a copy ahead first finds a full quota holding nothing it may take,
  // until one finds room again: the conversations in memory keep older
  // points a restart takes back, or none.
  if (!next && ahead && !std::exchange(quotaFullAhead_, true))
    logLine("Persistent cache: the SSD cache is full; new restore points of the conversations in memory are not "
            "written until it has room, and a crash loses what lies past each one's last point on the SSD (a larger "
            "--max-cache-disk gives room).");
  if (!next)
    return false;
  const uint64_t id = next->at.id;
  ++kvTier_.quotaGivenUp[static_cast<size_t>(next->kind)];
  switch (next->kind) {
  case DiskVictim::WindowPart:
    // A copy keeps its base part; one of a window part alone goes whole.
    if (kv_.slot(id)->parts() == kv::componentBit(kv::Component::Window)) {
      kv_.setSlot(id, nullptr);
    } else {
      tier_->giveUp(kv_.slot(id), kv::componentBit(kv::Component::Window));
      kv_.partGivenUp(id);
    }
    break;
  case DiskVictim::KvCopy:
    // The copy of a block whose page holds its K/V is redundant; a spilled
    // or disk-only leaf's copy no state needs is its only K/V, and it goes
    // with the block.
    if (const uint32_t page = kv_.page(id); page != KvCache::noPage && pool_.form(page) != kv::PageForm::Index) {
      // In a persistent tier a point supersedes the state above it only while
      // its chain has landed (superseded): a copy under a state may leave
      // history as a state given up does, and a restart takes back no point
      // below it (stillTakenBack).
      const bool underState = copyUnderState(id);
      quotaGaveUpState_ = quotaGaveUpState_ || underState;
      if (underState)
        brokenCopies_.push_back(id);
      kv_.setSlot(id, nullptr);
      if (copiesGivenUp_.insert(id).second && copiesGivenUp_.size() > 2 * uint64_t{pool_.pageCount()})
        std::erase_if(copiesGivenUp_, [&](uint64_t block) { return !kv_.contains(block); });
    } else
      kv_.erase(id);
    break;
  case DiskVictim::StateCopy:
  case DiskVictim::StateOnly:
  case DiskVictim::StateInUse:
    quotaGaveUpState_ = true;
    if (states_.stateResident(id))
      states_.dropDisk(id);
    else
      static_cast<void>(releaseState(id, true, false));
    break;
  }
  return true;
}

Cache::DiskChoice Cache::nextDiskReplacement(bool inUse, bool active, bool ahead, Worth worth) const {
  // The table is freeDiskSpace's (Cache.hpp).
  const auto pick = [](DiskVictim kind, const std::optional<CacheEvictionCandidate> &at) {
    return at ? std::optional<DiskReplacement>(DiskReplacement{kind, *at}) : std::nullopt;
  };
  // Rank 0.
  if (const std::optional<CacheEvictionCandidate> part = unneededWindow())
    return {pick(DiskVictim::WindowPart, part)};
  if (const auto unneeded = kv_.unneededCopy())
    return {pick(DiskVictim::KvCopy, unneeded)};
  // The oldest only copy of a state that is history (rank 1), and the
  // oldest of a point (rank 2), past what a request restores from: that
  // stays but for a Spill lane's active KV, as a running lane beats a
  // queued one. A point's K/V on the SSD goes with its state, as copies no
  // state needs.
  std::optional<CacheEvictionCandidate> history, point;
  for (auto each = states_.diskCandidate(false); each && !history; each = states_.diskCandidate(false, each)) {
    ++searchVisits_;
    if (!active && certainReuse(each->id))
      continue;
    if (diskHistory(each->id))
      history = each;
    else if (!point)
      point = each;
  }
  // Rank 1, one order, the oldest first: history and the copies of what
  // memory holds, of which a copy ahead, itself one, takes none, and a
  // write of rank 1 only those used before it.
  const bool forHistory = worth.rank < 2;
  std::optional<DiskReplacement> next;
  const auto consider = [&](DiskVictim kind, const std::optional<CacheEvictionCandidate> &at) {
    if (at && (!forHistory || at->lastUsed < worth.lastUse) && (!next || at->lastUsed < next->at.lastUsed))
      next = DiskReplacement{kind, *at};
  };
  consider(DiskVictim::StateOnly, history);
  if (!ahead) {
    consider(DiskVictim::StateCopy, states_.diskCandidate(true));
    consider(DiskVictim::KvCopy, kv_.diskCandidate(true));
  }
  if (next || ahead)
    return {next};
  if (forHistory)
    return {.refused = true};
  // Rank 2: the point used longest ago, only for a write of one used later.
  if (point)
    return point->lastUsed < worth.lastUse ? DiskChoice{pick(DiskVictim::StateOnly, point)}
                                           : DiskChoice{.refused = true};
  // Rank 3, only for a copy in use.
  return {pick(DiskVictim::StateInUse, inUse ? states_.inUseDiskCandidate() : std::nullopt)};
}

bool Cache::diskHistory(uint64_t block) const {
  if (!superseded(block))
    return false;
  // The nearest states below it on each branch: one with an SSD copy
  // supersedes it there; one without passes the search on below it.
  for (std::vector<uint64_t> pending = kv_.children(block); !pending.empty();) {
    const uint64_t at = pending.back();
    pending.pop_back();
    ++searchVisits_;
    if (states_.onDisk(at))
      return true;
    if (kv_.stateBelow(at))
      for (const uint64_t child : kv_.children(at))
        pending.push_back(child);
  }
  return false;
}

std::optional<CacheEvictionCandidate> Cache::unneededWindow() const {
  std::optional<CacheEvictionCandidate> part = kv_.unneededWindowCandidate(0);
  while (part && std::ranges::any_of(unitReads_, [&](const UnitRead &read) { return read.block == part->id; }))
    part = kv_.unneededWindowCandidate(part->id);
  return part;
}

uint32_t Cache::fitDiskLimit() {
  if (!diskBudget_)
    return 0;
  // Active KV first, the copies of the KV requests hold and the commitments:
  // a commitment goes while they exceed their limit, the newest Spill
  // request's first, and the request runs on with what it has.
  while (diskBudget_->committedBytes() &&
         heldSlotBytes() + diskBudget_->committedBytes() > diskBudget_->activeLimitBytes()) {
    Request *newest = nullptr;
    for (auto &[_, active] : requests_)
      if (active.committedPages && (!newest || active.spillOrder > newest->spillOrder))
        newest = &active;
    if (!newest)
      throw std::logic_error("quota is committed to no request");
    returnCommitment(*newest, newest->committedPages);
    ++spilled_.revokedCommitments;
  }
  // Then cached copies, within what active KV leaves of the limit.
  const auto cachedPastLimit = [&] {
    const uint64_t held = heldSlotBytes(), used = diskBudget_->usedBytes();
    const uint64_t active = held + diskBudget_->committedBytes(), limit = diskBudget_->limitBytes();
    return used - std::min(used, held) > (limit > active ? limit - active : 0);
  };
  uint32_t dropped = 0;
  while (cachedPastLimit() && freeDiskSpace(false, false))
    ++dropped;
  return dropped;
}

void Cache::keepDiskLimit() {
  if (diskMeasure_)
    diskMeasure_();
  static_cast<void>(fitDiskLimit());
}

bool Cache::pollTransfers() {
  bool progressed = states_.pollOffload();
  if (tier_ && pollTierTransfers())
    progressed = true;
  if (window_ && !windowsAhead_.empty())
    writeWindowsAhead();
  if (tier_ && progressed)
    dropPoisoned();
  // A write that found the volume full has the volume measured at once,
  // once the writes that landed or failed are collected: what the tier holds
  // then counts no failed write.
  if (diskMeasure_ && diskBudget_->fullReported())
    keepDiskLimit();
  return progressed;
}

bool Cache::pollTierTransfers() {
  bool progressed = false;
  tier_->poll();
  // Waiting restores start in block order and stop at the first the tier
  // refuses: started ones stay a prefix of each chain, and a full tier is
  // asked once per poll, not once per waiting block. Those started go out
  // together after the pass.
  bool refused = false;
  for (auto entry = restores_.begin(); entry != restores_.end();) {
    auto &[block, restore] = *entry;
    if (!restore.transfer && !refused) {
      if (tier_->canRestore())
        restore.transfer =
            tier_->restore(kv_.slot(block), kv_.heldParts(block) & parts_, kv_.pages(block), completionNotifier_);
      refused = !restore.transfer;
    }
    if (!restore.transfer || !restore.transfer->ready()) {
      ++entry;
      continue;
    }
    const bool restored = restore.transfer->finish();
    kv_.setTransfer(block, KvCache::Transfer::None);
    if (restored) {
      ++kvTier_.restores;
      ++(pool_.form(kv_.page(block)) == kv::PageForm::Index ? spilled_.indexRestores
                                                             : spilled_.wholeRestores);
      restoreLatency_.add(static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(AwakeClock::now() - restore.started)
              .count()));
    } else {
      ++kvTier_.restoreFailures;
    }
    for (uint64_t requestId : restore.waiters) {
      auto waiter = requests_.find(requestId);
      if (waiter == requests_.end())
        continue;
      --waiter->second.pendingRestores;
      if (!restored)
        waiter->second.restoreFailed = true;
    }
    if (!restored) {
      // The block leaves with its last user; so does any state it held, and
      // what lies below it, which no lookup reaches any more.
      states_.invalidate(block);
      kv_.poison(block);
      poisoned_.push_back(block);
    }
    entry = restores_.erase(entry);
    progressed = true;
  }
  // The window parts read into lanes' units: started in turn while the tier
  // has room, each holding its pages until it lands. One that has not
  // started when a read of its block failed fails with it, as a restore's
  // waiters do: the poisoned block's copy is gone (KvCache::poison).
  for (auto read = unitReads_.begin(); read != unitReads_.end();) {
    const bool lost = !read->transfer && !kv_.matchable(read->block);
    if (!read->transfer && !refused && !lost) {
      if (tier_->canRestore())
        read->transfer = tier_->restore(kv_.slot(read->block), kv::componentBit(kv::Component::Window), read->pages,
                                        completionNotifier_);
      refused = !read->transfer;
    }
    if (!lost && (!read->transfer || !read->transfer->ready())) {
      ++read;
      continue;
    }
    const bool restored = !lost && read->transfer->finish();
    if (!lost)
      ++(restored ? kvTier_.restores : kvTier_.restoreFailures);
    for (const uint32_t page : std::span(read->pages).subspan(1))
      pool_.releasePage(page, false);
    for (uint64_t requestId : read->waiters) {
      auto waiter = requests_.find(requestId);
      if (waiter == requests_.end())
        continue;
      --waiter->second.pendingRestores;
      if (!restored)
        waiter->second.restoreFailed = true;
    }
    // A copy that cannot be read leaves with its block, as a restore's.
    if (!restored && kv_.matchable(read->block)) {
      states_.invalidate(read->block);
      kv_.poison(read->block);
      poisoned_.push_back(read->block);
    }
    read = unitReads_.erase(read);
    progressed = true;
  }
  tier_->submitRestores();
  // A demotion whose page frees once its children's demotions land waits
  // for them: it lands after them, here or at a later poll, so that it
  // frees its page too. The tier finishes writes in the order they started,
  // but a child's may finish after this loop passed it and before it
  // reaches the parent's.
  const std::unordered_set<uint64_t> freeing = freeingDemotions();
  for (auto entry = writes_.begin(); entry != writes_.end();) {
    if (!entry->transfer->ready() || (freeing.contains(entry->block) && !kv_.residentLeaf(entry->block))) {
      ++entry;
      continue;
    }
    const uint64_t block = entry->block;
    const WriteClass write = entry->write;
    const bool unit = entry->unit;
    const kv::Components parts = entry->parts;
    const bool written = entry->transfer->finish();
    entry = writes_.erase(entry);
    // A failed write's parts go before the transfer ends, so that a block
    // whose unit waited for its window part keeps the unit; the parts of its
    // copy that landed before stay, a point on the SSD may need them. A
    // point below that counted the base part in flight as its chain's is
    // taken back no more (stillTakenBack).
    if (const std::shared_ptr<KvDiskSlot> slot = kv_.slot(block); !written && slot) {
      if ((parts & kv::componentBit(kv::Component::Base)) && copyUnderState(block))
        brokenCopies_.push_back(block);
      if (slot->parts() & ~parts) {
        tier_->giveUp(slot, parts);
        kv_.partGivenUp(block);
      } else {
        kv_.setSlot(block, nullptr);
      }
    }
    kv_.setTransfer(block, KvCache::Transfer::None);
    progressed = true;
    if (const std::shared_ptr<KvDiskSlot> slot = kv_.slot(block); written && slot && write != WriteClass::Spill) {
      // The parts it wrote, of a copy that may have held others before.
      uint64_t bytes = 0;
      for (const kv::Component part : kv::kAllComponents)
        bytes += parts & kv::componentBit(part) ? slot->bytes(part) : 0;
      (write == WriteClass::Reclaim ? kvTier_.demotedBytes : kvTier_.copiedBytes) += bytes;
      kvTier_.windowPartBytes += parts & kv::componentBit(kv::Component::Window) ? slot->bytes(kv::Component::Window) : 0;
      if (copiesGivenUp_.erase(block)) {
        ++kvTier_.rewrites;
        kvTier_.rewrittenBytes += bytes;
      }
    }
    // A write that failed leaves its page as it was, without a copy. Whatever
    // the write was for, each Spill request that holds the block on its page
    // owes the copy again, first: it took the copy in flight as landed, or
    // drew the slot on its commitment. It commits a slot for it once more,
    // which the copy it writes draws or the copy another writes returns, as
    // when it published the block; one that still owes it keeps the slot it
    // committed. A release takes its page once that copy lands. A writer
    // that kept a page of its own beside the block never spills that page,
    // and owes nothing.
    if (!written) {
      const uint32_t index = kv_.chainLength(block) - 1;
      for (auto &[_, holder] : requests_) {
        if (holder.mode != KvMode::Spill || index >= holder.cachedBlocks.size() ||
            holder.cachedBlocks[index] != block || holder.pages[index] != kv_.page(block) ||
            std::ranges::find(holder.owedCopies, block) != holder.owedCopies.end())
          continue;
        recommit(holder);
        holder.owedCopies.push_front(block);
      }
    }
    switch (write) {
    case WriteClass::Reclaim:
      ++(written ? kvTier_.demotions : kvTier_.demotionFailures);
      // A request that matched the block meanwhile keeps its page, and so
      // does a state published on it in RAM; the copy makes the next reclaim
      // of the leaf free.
      if (written && !unit && kv_.residentLeaf(block) && !states_.stateResident(block))
        kv_.dropPage(block);
      break;
    case WriteClass::Persist:
      // The page stays: a reclaim then frees it through the copy, and a
      // persistent tier's next process takes the copy back.
      ++(written ? kvTier_.copies : kvTier_.copyFailures);
      break;
    case WriteClass::Spill:
      // The page stays Full until spillWritten moves it.
      if (written) {
        ++spilled_.writeThroughPages;
        spilled_.writeThroughBytes += spillSlotBytes();
        break;
      }
      ++spilled_.writeThroughFailures;
      // A volume that filled holds write-through back until it has room; a
      // file that stopped taking writes stops it for good.
      writeThroughPaused_ = kvTierWritable();
      break;
    }
  }
  return progressed;
}

PersistStatus Cache::persist(uint64_t block) {
  // A point's copies land over many calls: its chain is taken once, and
  // each call goes on from the first block whose copy has not landed, so
  // that a call costs what is left to copy rather than the chain's depth
  // (4000 blocks at 128K tokens).
  const auto settled = [this](PersistStatus status) {
    if (status != PersistStatus::Started && status != PersistStatus::Busy && persisting_.block) {
      // A restart takes the point back no more (stillTakenBack).
      kv_.historyChanged(persisting_.block);
      persisting_ = {};
    }
    return status;
  };
  if (persistent_ ? !kv_.contains(block) || !states_.ordinary(block) : !newestPoint(block))
    return settled(PersistStatus::Unneeded);
  if (!kvTierWritable())
    return settled(PersistStatus::Refused);
  // A spent write budget holds the whole point back until it refills.
  if (!takesCacheWrites())
    return settled(PersistStatus::Busy);
  if (persisting_.block != block) {
    if (persisting_.block && kv_.contains(persisting_.block))
      kv_.historyChanged(persisting_.block);
    kv_.historyChanged(block);
    persisting_ = {block, kv_.chain(block).blocks, 0, 0};
    for (size_t index = 0; index < persisting_.blocks.size(); ++index)
      persisting_.bytes += copyBytes(persisting_.blocks[index], pointParts(index, persisting_.blocks.size()));
  }
  // Waiting for room would hold back the points after this one.
  if (!pointFits(persisting_))
    return settled(PersistStatus::Refused);
  // Nothing starts while the tier serves what is needed now: a restore that
  // waits, a reclaim's demotion and a Spill request's write through go
  // first.
  const bool yields =
      !restores_.empty() || !unitReads_.empty() || writes(WriteClass::Reclaim) || writes(WriteClass::Spill);
  if (yields && !states_.onDisk(block))
    return settled(PersistStatus::Busy);
  // The chain goes first, the state once every copy of it is under way, so
  // that a point refused for room leaves no state copy behind, only copies
  // of what memory holds that its next stride goes on from. Only a
  // persistent tier makes room for either.
  bool inFlight = false;
  const std::vector<uint64_t> &blocks = persisting_.blocks;
  // A temporary tier may give up a copy below the frontier meanwhile, so a
  // call that finds nothing in flight walks the whole chain once more.
  for (size_t from = persisting_.landed;; from = 0) {
    for (size_t index = from; index < blocks.size(); ++index) {
      const uint64_t id = blocks[index];
      // A copy, of whatever K/V, that holds the parts the point needs of
      // what the block's pages hold.
      const kv::Components want = pointParts(index, blocks.size()), needed = kv_.heldParts(id) & parts_ & want;
      if (kv_.slot(id) && (kv_.slot(id)->parts() & needed) == needed) {
        if (kv_.transfer(id) != KvCache::Transfer::None)
          inFlight = true;
        else if (index == persisting_.landed)
          ++persisting_.landed;
        continue;
      }
      persisting_.landed = std::min(persisting_.landed, index);
      // Only a resident block lacks a disk copy. One whose restore failed
      // holds nothing to write, and no lookup reaches the point past it.
      if (!kv_.matchable(id))
        return settled(PersistStatus::Unneeded);
      if (yields || !tier_->canDemote(WriteClass::Persist) || !takesCacheWrites())
        return settled(inFlight ? PersistStatus::Started : PersistStatus::Busy);
      // A copy holds what its block holds: the parts its pages hold that
      // it lacks.
      if (kv_.transfer(id) != KvCache::Transfer::None) {
        inFlight = true;
        continue;
      }
      const auto [parts, into] = copyParts(id, want);
      std::shared_ptr<KvDiskSlot> slot =
          persistent_ ? acquireDiskSlot(parts, model::DiskBudget::Draw::Cache, false, true, into)
                      : tier_->acquireSlot(parts, model::DiskBudget::Draw::Cache, into);
      if (!slot)
        return settled(PersistStatus::Refused);
      if (!startKvWrite(id, std::move(slot), parts, into != nullptr, WriteClass::Persist))
        return settled(inFlight ? PersistStatus::Started : PersistStatus::Busy);
      inFlight = true;
    }
    if (inFlight || !from)
      break;
  }
  const PersistStatus state = states_.persist(block, persistent_);
  if (state != PersistStatus::Durable && state != PersistStatus::Started)
    return settled(state);
  return settled(inFlight || state == PersistStatus::Started ? PersistStatus::Started : PersistStatus::Durable);
}

uint64_t Cache::copyBytes(uint64_t block, kv::Components want) const {
  const std::shared_ptr<KvDiskSlot> slot = kv_.slot(block);
  if (kv_.page(block) == KvCache::noPage)
    return slot ? slot->bytes() : 0;
  // What it has and the parts a write gives it.
  const auto [parts, into] = copyParts(block, want);
  return (into ? slot->bytes() : 0) + (parts ? tier_->slotBytes(parts) : 0);
}

kv::Components Cache::pointParts(size_t index, size_t blocks) const noexcept {
  const bool tail = window_ && index + window_->windowPages >= blocks;
  return static_cast<kv::Components>(kv::componentBit(kv::Component::Base) |
                                     (persistent_ && tail ? kv::componentBit(kv::Component::Window) : 0));
}

bool Cache::pointFits(const PersistCursor &point) const {
  if (!diskBudget_)
    return true;
  const uint64_t limit = diskBudget_->limitBytes();
  if (persistent_)
    return point.bytes + states_.bytes(point.block) <= limit;
  uint64_t lacking = states_.onDisk(point.block) ? 0 : states_.bytes(point.block);
  // The parts each block's copy lacks.
  for (size_t index = 0; index < point.blocks.size(); ++index) {
    const uint64_t id = point.blocks[index];
    const kv::Components needed = kv_.heldParts(id) & parts_ & pointParts(index, point.blocks.size());
    const CopyParts lacks = copyParts(id, pointParts(index, point.blocks.size()));
    if (!kv_.slot(id) || (kv_.slot(id)->parts() & needed) != needed)
      lacking += copyBytes(id, pointParts(index, point.blocks.size())) - (lacks.into ? kv_.slot(id)->bytes() : 0);
  }
  const uint64_t taken = diskBudget_->usedBytes() + diskBudget_->committedBytes();
  return taken <= limit && lacking <= limit - taken;
}

} // namespace splash::engine
