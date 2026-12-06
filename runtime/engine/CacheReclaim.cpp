#include "engine/Cache.hpp"

#include <functional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace splash::engine {

// Landing: what the transfers in flight and the copies Spill requests owe
// free as they land, the pages by form and the extents they complete.

Returning Cache::returning() const { return returningOf(std::nullopt); }

Returning Cache::returningFor(std::span<const uint64_t> requestIds) const { return returningOf(requestIds); }

Returning Cache::returningOf(std::optional<std::span<const uint64_t>> requestIds) const {
  Returning result;
  std::vector<const Request *> holders;
  if (requestIds)
    for (const uint64_t id : *requestIds)
      if (const auto found = requests_.find(id); found != requests_.end())
        holders.push_back(&found->second);
  // The requests' own pages: the blocks of their page tables on their pages.
  const auto own = [&](uint64_t block) {
    if (!requestIds)
      return true;
    const uint32_t index = kv_.chainLength(block) - 1;
    return std::ranges::any_of(holders, [&](const Request *active) {
      return index < active->cachedBlocks.size() && active->cachedBlocks[index] == block &&
             active->pages[index] == kv_.page(block);
    });
  };
  uint32_t spilling = 0;
  const std::unordered_set<uint64_t> freeing = freeingDemotions();
  for (const Write &write : writes_) {
    if (!own(write.block))
      continue;
    // A demotion lands a page only where its page frees as it lands; every
    // one counts as a transfer in flight.
    if (write.write == WriteClass::Reclaim)
      result.landingPages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] +=
          write.unit || freeing.contains(write.block) ? writePages(write) : 0;
    else if (spill_ && spillsOnLanding(write))
      ++spilling;
    else
      continue;
    ++result.transfers;
    result.oldestMilliseconds = std::max(result.oldestMilliseconds, millisecondsSince(write.started));
  }
  constexpr auto full = static_cast<size_t>(kv::PageForm::Full);
  result.landingPages[full] += std::min(spilling, pool_.freePageCount(kv::PageForm::Index));
  if (spill_ && spill_->always && writes(WriteClass::Spill)) {
    // Requests on one prefix owe its blocks each; a block another request's
    // write drains already lands among the transfers.
    std::unordered_set<uint64_t> owed;
    for (const auto &[_, holder] : requests_)
      if (holder.mode == KvMode::Spill && (!requestIds || std::ranges::find(holders, &holder) != holders.end()))
        for (const uint64_t block : holder.owedCopies)
          if (kv_.transfer(block) == KvCache::Transfer::None && spillEligibility(block) == Eligibility::Eligible)
            owed.insert(block);
    result.owedPages[full] = static_cast<uint32_t>(owed.size());
  }
  for (const kv::PageForm form : kv::kAllPageForms)
    result.landingBytes += extentsCompleted(form, result.landingPages[static_cast<size_t>(form)]);
  // The owed pages complete extents beside every landing, the free pages
  // counted once.
  const uint32_t landing = requestIds ? returningOf(std::nullopt).landingPages[full] : result.landingPages[full];
  result.owedBytes = extentsCompleted(kv::PageForm::Full, result.owedPages[full], landing);
  return result;
}

bool Cache::freesOnLanding(uint64_t block, const std::unordered_set<uint64_t> &freeing) const {
  return kv_.leafOnceChildrenLeave(block) && !states_.stateResident(block) && !pool_.pageActive(kv_.page(block)) &&
         (kv_.residentLeaf(block) || std::ranges::all_of(kv_.children(block), [&](uint64_t child) {
            return kv_.page(child) == KvCache::noPage || freeing.contains(child);
          }));
}

std::unordered_set<uint64_t> Cache::freeingDemotions() const {
  std::unordered_set<uint64_t> freeing;
  for (const Write &write : writes_)
    if (write.write == WriteClass::Reclaim && !write.unit && freesOnLanding(write.block, freeing))
      freeing.insert(write.block);
  return freeing;
}

uint32_t Cache::writePages(const Write &write) const {
  // A unit write's unit, while no point in memory has come to hold it.
  if (write.unit)
    return kv_.unitLeaving(write.block) ? kv_.unitPages() : 0;
  return kv_.pagesHeld(write.block);
}

std::array<uint32_t, kv::kPageForms> Cache::demotedPages() const {
  std::array<uint32_t, kv::kPageForms> pages{};
  const std::unordered_set<uint64_t> freeing = freeingDemotions();
  for (const Write &write : writes_)
    if (write.write == WriteClass::Reclaim && (write.unit || freeing.contains(write.block)))
      pages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] += writePages(write);
  return pages;
}

std::array<uint32_t, kv::kPageForms> Cache::demotionPages() const noexcept {
  std::array<uint32_t, kv::kPageForms> pages{};
  for (const Write &write : writes_)
    if (write.write == WriteClass::Reclaim)
      pages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] += write.unit ? kv_.unitPages()
                                                                                  : kv_.pagesHeld(write.block);
  return pages;
}

uint64_t Cache::extentsCompleted(kv::PageForm form, uint32_t pages, uint32_t beside, bool keepRunway) const noexcept {
  const uint32_t extent = pool_.extentPages();
  return uint64_t{completedExtents(pool_.freePageCount(form) + beside, pages, extent, keepRunway)} * extent *
         pool_.bytesPerPage(form);
}

// The walk: the cache as a source of the units the memory ledger takes,
// over the orders its reclaim steps take from.

Cache::Walk Cache::walkFor(const VictimQuery &query) const {
  using Reuse = TakeRights::CertainReuse;
  using Reserves = TakeRights::Reserves;
  const TakeRights &rights = query.rights;
  const Need &need = query.need;
  Walk walk;
  // The walk leaves out what the claim may not take (takeRights): a device
  // or a page need's reclaims take many victims, so nothing is marked. Every
  // walk keeps the chain a start's placement reuses (VictimQuery::kept), and
  // the Index runway (Walk::keeps), where landed pages move without an
  // allocation (moveLandedPages), a lane's release among them.
  walk.scope.upTo = rights.inUse ? ReclaimClass::InUse : ReclaimClass::Ordinary;
  walk.keepResumePoint = rights.certainReuse == Reuse::None;
  walk.restored = rights.certainReuse == Reuse::All ? nullptr : &wanted_;
  walk.reused = query.kept;
  walk.timing = rights.waitsForWrites ? ReclaimTiming::CanWait : ReclaimTiming::Immediate;
  walk.keepRunway = rights.reserves == Reserves::None;
  walk.hostRefused = need.hostRefused;
  // A state that goes ends a unit for a need of its buffers, and of bytes,
  // which its buffers meet once they leave the model's pool.
  walk.statesAreUnits = need.lacksStateBuffers() || (need.bytes && !need.hostRefused);
  if (need.bytes && !need.hostRefused) {
    // Memory the engine's limit refused, whatever pages it was for: an
    // extent released covers it.
    walk.device = true;
    walk.inPlace = need.pages != 0;
    walk.bytes = need.bytes;
    walk.inPlacePages = need.pages;
    walk.refused = Shortfall{pool_.extentPages(), kv::PageForm::Full};
    // A KV need takes the free pages of its form first, and those of the
    // other forms its attempt takes: releasing their extent would give it
    // bytes for an extent it then allocates again. Any need keeps too those
    // the other sources' units, or the claimant's own next page, move pages
    // into (VictimQuery::movedInto), which they count on.
    const auto some = [](uint32_t each) { return each != 0; };
    if (need.pages || std::ranges::any_of(need.keptPages, some) || std::ranges::any_of(query.movedInto, some)) {
      walk.form = need.form;
      for (const kv::PageForm form : kv::kAllPageForms) {
        const auto each = static_cast<size_t>(form);
        const uint64_t takes =
            uint64_t{form == need.form && need.pages ? pool_.freePageCount(form) : need.keptPages[each]} +
            query.movedInto[each];
        walk.keptPages[each] = static_cast<uint32_t>(std::min<uint64_t>(pool_.freePageCount(form), takes));
      }
    }
  } else if (need.pages) {
    // Pages in place; a host that refuses growth takes them in a page scan,
    // which takes a state only on the leaf it goes before, where a state's
    // release frees no page: a windowed layout's frees the window units of
    // its tail, and its page need walks as any.
    walk.pages = need.pages;
    walk.form = need.form;
    walk.scope.pagesOnly = need.hostRefused && !(window_ && kv_.unitPages());
    walk.refused = Shortfall{need.pages, need.form};
  } else if (need.lacksStateBuffers() || need.hostRefused) {
    walk.scope.statesOnly = true;
    walk.refused = Shortfall{};
  }
  return walk;
}

std::optional<Cache::WalkUnit> Cache::nextUnit(const Walk &walk, WalkCursor &cursor) const {
  if (checkKept_)
    checkKept();
  using Phase = WalkCursor::Phase;
  const WalkScope &scope = walk.scope;
  const auto give = [&](Unit unit, CacheEvictionCandidate candidate) {
    cursor.last = unit;
    cursor.lastCandidate = candidate;
    return WalkUnit{unit, candidate};
  };
  const auto moveOn = [&](Phase next) {
    cursor = WalkCursor{.phase = next};
  };
  for (;; ++searchVisits_) {
    // The order of the unit given last moves past it now, as a scan moves on
    // once it has tried a candidate.
    const std::optional<Unit> last = std::exchange(cursor.last, std::nullopt);
    switch (cursor.phase) {
    case Phase::Checkpoints: {
      // The checkpoints no running lane recovers from, oldest first: they
      // save the least. A lane's recovery point leaves by use.
      if (scope.pagesOnly) {
        moveOn(phaseAfter(walk, Phase::Checkpoints));
        continue;
      }
      if (!cursor.started) {
        cursor.state = states_.checkpointCandidate();
        cursor.started = true;
      } else if (last == Unit::Checkpoint) {
        cursor.state = states_.checkpointCandidate(cursor.lastCandidate);
      }
      while (cursor.state && recoveryPoint(cursor.state->id))
        cursor.state = states_.checkpointCandidate(cursor.state);
      if (cursor.state)
        return give(Unit::Checkpoint, *cursor.state);
      moveOn(phaseAfter(walk, Phase::Checkpoints));
      continue;
    }
    case Phase::DeadLeaves:
      // The leaves no state restores through: they save no prefill, and
      // free their page with no IO.
      if (!cursor.started) {
        cursor.leaf = kv_.leafCandidate({.dead = true}, 0);
        cursor.started = true;
      } else if (last == Unit::DeadLeaf) {
        cursor.leaf = kv_.leafCandidate({.dead = true}, cursor.lastCandidate.id);
      }
      if (cursor.leaf)
        return give(Unit::DeadLeaf, *cursor.leaf);
      moveOn(phaseAfter(walk, Phase::DeadLeaves));
      continue;
    case Phase::Tails: {
      // The releases of states for their tails' units, stage by stage, each
      // stage's states oldest first as their releases free units
      // (tailReleases), judged again at each step.
      if (!cursor.started) {
        cursor.started = true;
        cursor.state.reset();
      }
      if (const std::optional<CacheEvictionCandidate> next =
              nextTailRelease(walk, cursor.tails, cursor.state, {}, {}, {})) {
        cursor.state = *next;
        return give(Unit::Tail, *next);
      }
      if (cursor.tails == TailRelease::History) {
        cursor = WalkCursor{.phase = Phase::Tails, .tails = TailRelease::BehindLanes};
        continue;
      }
      moveOn(phaseAfter(walk, Phase::Tails));
      continue;
    }
    case Phase::Unwritten:
      // The units held for points on the SSD alone, oldest first, which
      // leave as their window parts are written: for a walk that writes and
      // waits.
      if (!walk.writes || walk.timing != ReclaimTiming::CanWait || !takesCacheWrites()) {
        moveOn(phaseAfter(walk, Phase::Unwritten));
        continue;
      }
      if (!cursor.started) {
        cursor.leaf = kv_.unwrittenUnitCandidate(0);
        cursor.started = true;
      } else if (last == Unit::Unwritten) {
        cursor.leaf = kv_.contains(cursor.lastCandidate.id) ? kv_.unwrittenUnitCandidate(cursor.lastCandidate.id)
                                                            : kv_.unwrittenUnitCandidate(0);
      }
      // Not one a chain the walk keeps holds, or that a point the walk
      // keeps needs (unitTakes).
      while (cursor.leaf &&
             ((kv_.keeps(cursor.leaf->id) & keptChains(walk, scope.upTo)) || !unitTakes(walk, cursor.leaf->id)))
        cursor.leaf = kv_.unwrittenUnitCandidate(cursor.leaf->id);
      if (cursor.leaf)
        return give(Unit::Unwritten, *cursor.leaf);
      moveOn(phaseAfter(walk, Phase::Unwritten));
      continue;
    case Phase::History:
    case Phase::ByUse:
    case Phase::InUse: {
      const bool inUse = cursor.phase == Phase::InUse, history = cursor.phase == Phase::History;
      if (inUse && scope.upTo == ReclaimClass::Ordinary) {
        moveOn(Phase::Done);
        continue;
      }
      const Unit state = inUse ? Unit::UsedState : Unit::State;
      const Unit leaf = inUse ? Unit::UsedLeaf : Unit::Leaf;
      const Unit leafState = inUse ? Unit::UsedLeafState : Unit::LeafState;
      // History that leaves with no write goes in a phase of its own, before
      // any state nothing superseded. A phase by use goes over its items by
      // what their leaving costs (WalkCursor::Pass), each pass by recency.
      using Pass = WalkCursor::Pass;
      const bool split = !history;
      const Pass pass = cursor.pass;
      const auto stateAfter = [&](std::optional<CacheEvictionCandidate> after) {
        if (pass == Pass::Recovery) {
          auto checkpoint = states_.checkpointCandidate(after);
          while (checkpoint && !recoveryPoint(checkpoint->id))
            checkpoint = states_.checkpointCandidate(checkpoint);
          return checkpoint;
        }
        const auto next = [&](std::optional<CacheEvictionCandidate> each) {
          return inUse ? states_.inUseCandidate(each) : states_.ordinaryCandidate(each);
        };
        auto state = next(after);
        while (state && ((!inUse && !ordinaryTakes(walk, state->id, history)) ||
                         (split && lostOnLeaving(state->id) != (pass == Pass::Lost))))
          state = next(state);
        return state;
      };
      // The leaves of the class a state restores through, those with the
      // state in RAM in a page scan alone (the others take the state first):
      // at no loss those with a copy, and those a demotion writes where the
      // tier takes writes and the walk can wait for one (reclaimKvLeaf); lost
      // the others where the tier takes none. A dead leaf goes, or stays,
      // with the dead leaves.
      const bool demotes = takesCacheWrites() && walk.timing == ReclaimTiming::CanWait && !cursor.demotionsHeld;
      const KvCache::LeafWalk leaves{
          .inUse = inUse, .withStateInRam = scope.pagesOnly, .copiedOnly = pass == Pass::NoLoss && !demotes};
      const auto leafFrom = [&](uint64_t after) -> std::optional<CacheEvictionCandidate> {
        if (pass == Pass::Recovery || (pass == Pass::Lost && takesCacheWrites()))
          return std::nullopt;
        std::optional<CacheEvictionCandidate> each = kv_.leafCandidate(leaves, after);
        while (each && pass == Pass::Lost && kv_.copyHoldsPages(each->id))
          each = kv_.leafCandidate(leaves, each->id);
        return each;
      };
      const Unit stateUnit = pass == Pass::Recovery ? Unit::Checkpoint : state;
      if (!cursor.started) {
        // A page scan takes a state only where it sits on the leaf that goes
        // next.
        if (!scope.pagesOnly)
          cursor.state = stateAfter(std::nullopt);
        if (!scope.statesOnly && !history)
          cursor.leaf = leafFrom(0);
        cursor.started = true;
      } else if (last == stateUnit) {
        cursor.state = stateAfter(cursor.lastCandidate);
      } else if (last == leaf || last == leafState) {
        cursor.leaf = leafFrom(cursor.lastCandidate.id);
      }
      if (cursor.restartLeaves) {
        cursor.restartLeaves = false;
        cursor.leaf = scope.statesOnly || history ? std::nullopt : leafFrom(0);
      }
      if (cursor.statesHeld)
        cursor.state.reset();
      if (cursor.state && (!cursor.leaf || cursor.state->lastUsed <= cursor.leaf->lastUsed))
        return give(stateUnit, *cursor.state);
      if (cursor.leaf)
        return give(scope.pagesOnly && states_.stateResident(cursor.leaf->id) ? leafState : leaf, *cursor.leaf);
      // What a unit of the phase waits for holds back the rest of it.
      if (split && pass != Pass::Lost)
        cursor = WalkCursor{.phase = cursor.phase,
                            .pass = pass == Pass::NoLoss && !inUse ? Pass::Recovery : Pass::Lost,
                            .statesHeld = cursor.statesHeld,
                            .demotionsHeld = cursor.demotionsHeld};
      else
        moveOn(phaseAfter(walk, cursor.phase));
      continue;
    }
    case Phase::Done:
      return std::nullopt;
    }
  }
}

std::optional<Cache::WalkUnit> Cache::nextStepUnit(const Walk &walk, WalkCursor &cursor) const {
  // The cache does not change while the walk looks for its next unit: its
  // questions of history and of the lanes' points are asked once.
  const MemoScope scope{*this};
  for (std::optional<WalkUnit> unit; (unit = nextUnit(walk, cursor));) {
    ++searchVisits_;
    if (!kept(*unit, walk))
      return unit;
  }
  return std::nullopt;
}

Cache::WalkCursor Cache::cursorAfter(Unit unit, uint64_t block) const {
  using Phase = WalkCursor::Phase;
  const bool known = unit == Unit::Checkpoint || unit == Unit::State || unit == Unit::UsedState;
  if (!known || !states_.contains(block))
    return WalkCursor{.phase = Phase::Done};
  const Phase phase = unit == Unit::State       ? (freeHistory(block) ? Phase::History : Phase::ByUse)
                      : unit == Unit::UsedState ? Phase::InUse
                      : recoveryPoint(block)    ? Phase::ByUse
                                                : Phase::Checkpoints;
  using Pass = WalkCursor::Pass;
  return WalkCursor{.phase = phase,
                    .pass = phase != Phase::ByUse && phase != Phase::InUse ? Pass::NoLoss
                            : unit == Unit::Checkpoint                     ? Pass::Recovery
                            : lostOnLeaving(block)                         ? Pass::Lost
                                                                           : Pass::NoLoss,
                    .started = true,
                    .last = unit,
                    .lastCandidate = {block, states_.lastUsed(block)}};
}

void Cache::holdAfter(const Walk &walk, WalkCursor &cursor, uint64_t staged) const {
  using Phase = WalkCursor::Phase;
  const auto waits = [&](uint64_t block) {
    return stateReclaim(walk, block, staged).when == StateReclaim::When::Later;
  };
  if (cursor.phase == Phase::Checkpoints && cursor.last == Unit::Checkpoint && waits(cursor.lastCandidate.id)) {
    cursor = WalkCursor{.phase = phaseAfter(walk, cursor.phase)};
    return;
  }
  if (cursor.phase != Phase::ByUse && cursor.phase != Phase::InUse)
    return;
  // The states of the phase up to the unit, as a step reached them: its
  // passes in order (WalkCursor::Pass), each by recency.
  using Pass = WalkCursor::Pass;
  const bool inUse = cursor.phase == Phase::InUse;
  const CacheEvictionCandidate at = cursor.lastCandidate;
  const bool atState = cursor.last == Unit::State || cursor.last == Unit::UsedState;
  for (std::optional<CacheEvictionCandidate> state = inUse ? states_.inUseCandidate() : states_.ordinaryCandidate();
       state; state = inUse ? states_.inUseCandidate(state) : states_.ordinaryCandidate(state)) {
    const Pass pass = lostOnLeaving(state->id) ? Pass::Lost : Pass::NoLoss;
    const bool before =
        pass < cursor.pass ||
        (pass == cursor.pass &&
         (state->lastUsed < at.lastUsed || (state->lastUsed == at.lastUsed && (!atState || state->id <= at.id))));
    if (before && !kept({inUse ? Unit::UsedState : Unit::State, *state}, walk) && (inUse || !freeHistory(state->id)) &&
        waits(state->id)) {
      cursor.statesHeld = true;
      cursor.state.reset();
      return;
    }
  }
}

bool Cache::kept(const WalkUnit &unit, const Walk &walk) const {
  const uint64_t block = unit.candidate.id;
  const bool resumePoint = walk.keepResumePoint && block == states_.resumePoint();
  switch (unit.unit) {
  case Unit::Checkpoint:
  case Unit::State:
    return resumePoint || walk.keepsState(block);
  case Unit::LeafState:
  case Unit::UsedLeafState:
    return resumePoint || walk.keepsBlock(block);
  case Unit::Tail:
    return resumePoint || walk.keepsState(block);
  case Unit::Leaf:
  case Unit::UsedLeaf:
    return walk.keepsBlock(block);
  default:
    return false;
  }
}

bool Cache::lostOnLeaving(uint64_t block) const {
  return !states_.onDisk(block) && !states_.reclaimWrites(block);
}

bool Cache::ordinaryTakes(const Walk &walk, uint64_t block, bool history, const std::unordered_set<uint64_t> &released,
                          const KvCache::Gone &gone, const std::unordered_set<uint64_t> &evicted) const {
  // History, or any state with another in RAM below it on its path, whose
  // chain keeps the blocks, goes only where it frees what the need lacks: a
  // state's buffers, or for a need of pages those its tail holds and, on a
  // leaf, the leaf's page, which the count frees with it (reach) and which
  // no other phase offers while the state sits on it. Elsewhere on a layout
  // without windows it holds none, and a page need that took it would cost
  // a conversation the state it falls back to for no page: history, or the
  // point before a newest one no request went on from.
  // Of a count, its releases taken: the pins they took off (`gone`), the
  // RAM copies they took (`released`).
  const auto left = gone.find(block);
  const bool serves = walk.statesAreUnits ||
                      kv_.windowPins(block) > (left == gone.end() ? 0 : left->second.first) ||
                      (!walk.scope.statesOnly && kv_.residentLeaf(block));
  // A state in RAM below the block, which keeps its chain's pages.
  const auto keptBelow = [&] {
    if (!kv_.stateBelow(block))
      return false;
    for (std::vector<uint64_t> pending = kv_.children(block); !pending.empty();) {
      const uint64_t at = pending.back();
      pending.pop_back();
      ++searchVisits_;
      if (states_.stateResident(at) && !released.contains(at))
        return true;
      if (kv_.stateBelow(at))
        for (const uint64_t child : kv_.children(at))
          pending.push_back(child);
    }
    return false;
  };
  return (serves || (!history && !keptBelow())) && freeHistory(block, evicted) == history;
}

bool Cache::freeHistory(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return superseded(block, gone) && !releaseMode(block, gone).writes;
}

bool Cache::recoveryPoint(uint64_t block) const {
  return pool_.pageActive(kv_.page(block)) && !states_.onDisk(block) && !states_.reclaimWrites(block) &&
         !superseded(block);
}

Cache::WalkCursor::Phase Cache::phaseAfter(const Walk &walk, WalkCursor::Phase phase) const {
  using Phase = WalkCursor::Phase;
  // The order of giving up, one table for the walk and its count: the
  // checkpoints no lane recovers from, the dead leaves, the history that
  // leaves with no write, the tails' units, the units of points on the SSD
  // alone, then by use (what leaves at no loss before what is lost), then
  // what is in use.
  constexpr std::array order{Phase::Checkpoints, Phase::DeadLeaves, Phase::History, Phase::Tails,
                             Phase::Unwritten,   Phase::ByUse,      Phase::InUse,   Phase::Done};
  // A walk for states' buffers takes no leaf, no tail and no window unit:
  // a release frees units. Without window units there are none.
  const auto applies = [&](Phase each) {
    const bool units = each == Phase::Tails || each == Phase::Unwritten;
    return (each != Phase::DeadLeaves && !units) ||
           (!walk.scope.statesOnly && (!units || (window_ && kv_.unitPages())));
  };
  auto at = std::ranges::find(order, phase);
  if (at == order.end() || *at == Phase::Done)
    return Phase::Done;
  while (!applies(*++at)) {
  }
  return *at;
}

bool Cache::certainReuse(uint64_t block) const {
  return block == states_.resumePoint() || std::ranges::find(wanted_.states(), block) != wanted_.states().end();
}

Cache::StateReclaim Cache::stateReclaim(const Walk &walk, uint64_t block, uint64_t staged,
                                        const std::unordered_set<uint64_t> &gone) const {
  using When = StateReclaim::When;
  // The staging buffer writes it where it leaves through its write, not
  // unwritten (releaseMode).
  const bool evict = releaseMode(block, gone).evict;
  const bool write = states_.reclaimWrites(block) && !evict;
  const bool busy = states_.writing() || (staged && staged != block);
  if (write && (!walk.writes || (walk.timing == ReclaimTiming::Immediate && busy)))
    return {When::PassedOver, true};
  // As reclaim() goes: a write waits for the staging buffer, a copy ahead
  // keeps its state until it lands; one that leaves unwritten waits for no
  // write but its own copy ahead.
  const bool later = write ? busy : evict ? states_.writing(block) : states_.reclaimOutcome(block).pending;
  return {later ? When::Later : When::Now, write || later};
}

std::vector<uint64_t> Cache::keptStates(const Walk &walk) const {
  std::vector<uint64_t> kept;
  if (const uint64_t point = walk.keepResumePoint ? states_.resumePoint() : 0)
    kept.push_back(point);
  for (const RestoredChains *chains : {walk.restored, walk.reused})
    if (chains)
      kept.insert(kept.end(), chains->states().begin(), chains->states().end());
  return kept;
}

KvCache::Keeps Cache::keptChains(const Walk &walk, ReclaimClass upTo) noexcept {
  using Keep = KvCache::Keep;
  KvCache::Keeps chains = 0;
  if (upTo != ReclaimClass::InUse)
    chains |= KvCache::keepBit(Keep::Used);
  if (walk.restored)
    chains |= KvCache::keepBit(Keep::Wanted);
  if (walk.keepResumePoint)
    chains |= KvCache::keepBit(Keep::ResumePoint);
  return chains;
}

uint64_t Cache::stagedState(const Walk &walk) const {
  return states_.reclaims(walk.scope.upTo == ReclaimClass::InUse, keptStates(walk)).staged;
}

StateEviction Cache::reclaimState(const Walk &walk, uint64_t block) {
  if (stateReclaim(walk, block).when == StateReclaim::When::PassedOver)
    return {};
  return releaseState(block, releaseMode(block).evict);
}

KvCache::PinRelease Cache::pinRelease(uint64_t block, bool evict) const {
  const bool ram = states_.stateResident(block) && !countDemoted(block), disk = states_.onDisk(block);
  if (evict)
    return {.ram = ram, .disk = disk};
  return {.ram = ram, .written = ram && !disk && states_.reclaimWrites(block)};
}

Cache::Worth Cache::writeWorth(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return {.rank = static_cast<uint8_t>(!states_.inUse(block) && superseded(block, gone) ? 1 : 2),
          .lastUse = kv_.lastUsed(block)};
}

Cache::ReleaseMode Cache::releaseMode(uint64_t block, const std::unordered_set<uint64_t> &gone,
                                      const uint64_t *below) const {
  if (!states_.stateResident(block) || countDemoted(block))
    return {.evict = true};
  KvCache::Gone pins;
  const KvCache::PinRelease release = pinRelease(block, false);
  // Its state's write (the staging buffer's, where the state tier takes it)
  // and its tail's window parts' (the KV tier's).
  const bool writes = release.written || !kv_.freedBy(block, pins, release).written.empty();
  if (!keptLeaving(block, gone, writes, below))
    return {.evict = true, .worth = writeWorth(block, gone)};
  return {.evict = false, .writes = writes, .worth = writeWorth(block, gone)};
}

bool Cache::keptLeaving(uint64_t block, const std::unordered_set<uint64_t> &gone, bool writes,
                        const uint64_t *below) const {
  // A copy whose parts landed stays in every mode (it writes nothing), so a
  // persistent tier's landed point is never lost. Where the KV tier takes no
  // writes no window part is written. History no request uses is written
  // only where sparse history keeps it, its tail's window parts ahead of
  // any walk (writeWindowsAhead): its release in RAM queues them, and on the
  // SSD alone it holds its units only while they are queued or in flight,
  // else it goes for them, its copy with it (the tails), so that no point
  // sparse history keeps holds units past its write's latency.
  // What its copy lacks: its tail's window parts not landed, asked of its
  // own copy alone, in RAM as on the SSD alone, which only a landing changes;
  // asked once a point within a scope.
  std::optional<bool> lacks;
  const auto lacking = [&] {
    if (!lacks) {
      if (!window_ || !kv_.unitPages()) {
        lacks = false;
      } else if (supersededMemo_) {
        const auto [at, added] = supersededMemo_->tailLanded.try_emplace(block);
        if (added)
          at->second = tailLanded(block);
        lacks = !at->second;
      } else {
        lacks = !tailLanded(block);
      }
    }
    return *lacks;
  };
  if (!takesCacheWrites() && lacking())
    return false;
  if (writeWorth(block, gone).rank != 1)
    return true;
  if (!writes && !lacking())
    return true;
  // Queued, its parts are being written: it stays until they land, whatever
  // was written below it since (a write a walk starts on its chain may make
  // a point below it no history on a persistent tier, Cache::superseded).
  if (windowsAhead_.contains(block))
    return true;
  if (!historyWritten(block, gone, below))
    return false;
  // In RAM its release queues them, which a count's demotion of it stands
  // for too.
  return states_.stateResident(block) || !lacking();
}

bool Cache::copyStays(uint64_t block, const std::unordered_set<uint64_t> &gone, const uint64_t *below) const {
  if (states_.stateResident(block) && !countDemoted(block)) {
    const ReleaseMode mode = releaseMode(block, gone, below);
    return !mode.evict && (states_.onDisk(block) || mode.writes);
  }
  // On the SSD alone its state's copy stands: what it lacks is its window
  // parts (keptLeaving).
  return states_.onDisk(block) && keptLeaving(block, gone, false, below);
}

bool Cache::historyWritten(uint64_t block, const std::unordered_set<uint64_t> &gone, const uint64_t *below) const {
  // A chain's first point is written, and then one past the spacing from
  // the nearest copy below it.
  const uint64_t from = below ? *below : copiedBelow(block, gone);
  return !from || uint64_t{kv_.chainLength(block) - kv_.chainLength(from)} * KvCache::pageTokens >
                      sparseHistoryTokens_;
}

uint64_t Cache::copiedBelow(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  // Asked once a block within a peek or a step's search, where nothing
  // changes (MemoScope), but within a count of releases, against the states
  // it evicted (`gone`).
  const bool memo = supersededMemo_ && (gone.empty() ? !supersededMemo_->gone : supersededMemo_->gone == &gone);
  if (memo)
    if (const auto found = supersededMemo_->copied.find(block); found != supersededMemo_->copied.end())
      return found->second;
  // Up its chain to the nearest point, as far as sparse history's spacing,
  // whose copy on the SSD stays as it leaves memory (copyStays); past one
  // that leaves without a copy, the point it leaves for. How a point leaves
  // asks for the point below it: asked once, and that point's answer is the
  // one past it.
  uint64_t copied = 0;
  uint64_t id = kv_.key(block).parent;
  for (uint32_t blocks = 1; id && blocks * KvCache::pageTokens <= sparseHistoryTokens_;
       ++blocks, id = kv_.key(id).parent, ++searchVisits_) {
    if (!states_.contains(id) || gone.contains(id))
      continue;
    const uint64_t under = copiedBelow(id, gone);
    copied = copyStays(id, gone, &under) ? id : under;
    break;
  }
  if (memo)
    supersededMemo_->copied.emplace(block, copied);
  return copied;
}

StateEviction Cache::releaseState(uint64_t block, bool evict, bool counted) {
  KvCache::Gone gone;
  const KvCache::Freed freed = kv_.freedBy(block, gone, pinRelease(block, evict));
  // A point sparse history keeps queues the window parts it leaves held for
  // a write ahead of any walk (keptLeaving).
  const bool ahead = !evict && writeWorth(block).rank == 1 && window_ && kv_.unitPages() && !tailLanded(block);
  const uint64_t before = kv_.unitsFreed();
  // A write makes room in the quota as the quota gives copies up, whatever
  // that frees (keepQuota's way).
  const bool writes = !evict && states_.reclaimWrites(block);
  StateEviction eviction{.evicted = true};
  if (evict)
    states_.evict(block);
  else
    eviction = states_.reclaim(block);
  // Count and take are one predicate: a release frees what freedBy names
  // (checkReleases, under test).
  const uint64_t took = kv_.unitsFreed() - before;
  if (!writes && counted && !quotaGaveUpState_)
    unitsReleased_ += took;
  if (checkReleases_ && !writes && eviction.evicted && took != freed.now.size())
    throw std::logic_error("a state's release freed " + std::to_string(took) +
                           " window units where its count names " + std::to_string(freed.now.size()));
  if (ahead && eviction.evicted)
    windowsAhead_.insert(block);
  return eviction;
}

void Cache::writeWindowsAhead() {
  // A walk that writes and waits, as far as a unit's write asks.
  const Walk ahead{.scope = {.upTo = ReclaimClass::InUse}};
  for (auto point = windowsAhead_.begin(); point != windowsAhead_.end();) {
    // Gone, back in RAM, or its window parts landed: nothing left to write.
    if (!states_.contains(*point) || states_.stateResident(*point) || tailLanded(*point)) {
      point = windowsAhead_.erase(point);
      continue;
    }
    // Each unit of its tail not yet under way; one the tier cannot take
    // ends the point's wait, and the tails take it for its units.
    bool kept = true;
    uint64_t id = *point;
    for (uint32_t index = 0; kept && id && index < window_->windowPages;
         ++index, id = kv_.key(id).parent, ++searchVisits_)
      if (kv_.contains(id) && kv_.unwrittenUnit(id))
        kept = writeUnit(ahead, id) != LeafReclaim::Impossible;
    point = kept ? std::next(point) : windowsAhead_.erase(point);
  }
}

std::optional<CacheEvictionCandidate> Cache::nextTailRelease(const Walk &walk, TailRelease stage,
                                                             const std::optional<CacheEvictionCandidate> &after,
                                                             const std::unordered_set<uint64_t> &released,
                                                             const std::unordered_set<uint64_t> &evicted,
                                                             const KvCache::Gone &gone) const {
  // A release that writes, the state's or its units' window parts, only for
  // a walk that writes and waits.
  const bool writes = walk.writes && walk.timing == ReclaimTiming::CanWait;
  // Of the releases a count made before (`released`), those that evicted
  // their states (`evicted`): a demoted point stays a state, on the SSD.
  // Behind the lanes, of each running lane's chain its newest state, of
  // those the releases before it leave, which the lane resumes from should
  // it be preempted.
  std::unordered_set<uint64_t> laneKept;
  if (stage == TailRelease::BehindLanes)
    for (const auto &[_, active] : requests_) {
      const std::vector<uint64_t> &chain = active.cachedBlocks;
      const auto holds = [&](uint64_t block) {
        ++searchVisits_;
        return states_.contains(block) && !evicted.contains(block);
      };
      if (const auto newest = std::find_if(chain.rbegin(), chain.rend(), holds); newest != chain.rend())
        laneKept.insert(*newest);
    }
  // The resume point once the releases before have gone: the newest
  // ordinary state in RAM left, else the newest checkpoint
  // (StateCache::resumePoint), found from the newest down.
  uint64_t resumePoint = 0;
  for (const bool checkpoint : {false, true})
    for (auto state = states_.newestCandidate(checkpoint); state && !resumePoint && walk.keepResumePoint;
         state = states_.newestCandidate(checkpoint, state)) {
      ++searchVisits_;
      resumePoint = released.contains(state->id) ? 0 : state->id;
    }
  // A point only on the SSD holds units only while their window parts are
  // not written, which a reclaim writes (Unit::Unwritten): it leaves for
  // them, with its copy, where its copy does not stay (copyStays). The
  // points the count's releases left on the SSD alone are offered as such.
  const bool countDemotes = supersededMemo_ && supersededMemo_->gone == &evicted;
  // Whether a state is a candidate of the stage: of the checkpoints, the
  // ordinary states and the only copies on the SSD, none in use, pinned,
  // kept by the walk (the certain reuse its claim may not take) or
  // `released` already; at History the superseded ones, behind the lanes
  // all but those the stage keeps of each running lane's chain; and how its
  // release takes it, which writes only for a walk that writes and waits.
  // Each judged once a call: nothing changes within it.
  std::unordered_map<uint64_t, std::optional<ReleaseMode>> judged;
  const auto candidate = [&](uint64_t id) -> std::optional<ReleaseMode> {
    const auto [at, added] = judged.try_emplace(id);
    if (!added)
      return at->second;
    ++searchVisits_;
    const StateCache::Order order = states_.orderOf(id);
    bool onlyOnDisk = false;
    if (order == StateCache::Order::None)
      return std::nullopt;
    if (order == StateCache::Order::DiskOnly) {
      if (copyStays(id, evicted))
        return std::nullopt;
    } else if (countDemotes && supersededMemo_->demoted.contains(id) && !evicted.contains(id)) {
      onlyOnDisk = !copyStays(id, evicted);
    }
    if ((released.contains(id) && !onlyOnDisk) || laneKept.contains(id) || walk.keepsState(id) ||
        (walk.keepResumePoint && id == resumePoint) || (stage == TailRelease::History && !superseded(id, evicted)))
      return std::nullopt;
    const ReleaseMode mode = releaseMode(id, evicted);
    if (!writes && mode.writes)
      return std::nullopt;
    return judged[id] = mode;
  };
  const uint32_t windowPages = window_->windowPages;
  // A block whose unit the candidates' releases free together, or leave to
  // a write of its window part: every pin on it, beside those `gone`, a
  // candidate's, the candidates whose tails hold it being the states within
  // a window below it (unitPoints), whose releases take `memory` RAM pins
  // off it and change its disk pins by `disk`.
  const auto heldBlock = [&](uint64_t block) {
    const std::span<const uint32_t> window = kv_.window(block);
    return window.empty() || kv_.transfer(block) != KvCache::Transfer::None ||
           std::ranges::any_of(window, [&](uint32_t page) { return pool_.pageActive(page); }) ||
           (stage != TailRelease::History && !pool_.pageActive(kv_.page(block)));
  };
  const auto pinsOf = [&](uint64_t id) {
    const std::optional<ReleaseMode> mode = candidate(id);
    if (!mode)
      return std::pair<uint32_t, int32_t>{};
    const KvCache::PinRelease release = pinRelease(id, mode->evict);
    return std::pair<uint32_t, int32_t>{release.ram ? 1 : 0, (release.written ? 1 : 0) - (release.disk ? 1 : 0)};
  };
  const auto freesWith = [&](uint64_t block, uint32_t memory, int32_t disk) {
    const auto left = gone.find(block);
    const auto [goneMemory, goneDisk] = left == gone.end() ? std::pair<uint32_t, int32_t>{} : left->second;
    const int64_t disks = static_cast<int64_t>(kv_.copyPins(block)) + goneDisk + disk;
    return kv_.windowPins(block) - goneMemory == memory && (writes || disks <= 0 || kv_.windowCopied(block));
  };
  // Under test, the block judged by its points walked afresh (checkTails).
  const auto freeable = [&](uint64_t block) {
    if (heldBlock(block))
      return false;
    uint32_t memory = 0;
    int32_t disk = 0;
    for (const uint64_t id : unitPoints(block)) {
      const auto [ram, disks] = pinsOf(id);
      memory += ram;
      disk += disks;
    }
    return freesWith(block, memory, disk);
  };
  // Whether the state's tail holds a block it frees, going up from the state
  // a block at a time. The states within a window below each block are those
  // below the block before it, a block nearer, those of its other children's
  // subtrees within the window and the block itself: kept as the walk goes
  // up, each visited once, rather than walked afresh at each block, so a
  // tail costs its window and the branches beside it, not a window of
  // windows. A subtree is gathered, and a point's candidacy judged, only
  // once the walk asks a block of them, within the window of that block, as
  // a walk afresh would.
  struct Point final {
    uint64_t id = 0;
    int64_t depth = 0;
    bool judged = false;
    bool live = true;
    uint32_t memory = 0;
    int32_t disk = 0;
  };
  std::vector<Point> points;
  std::vector<size_t> deepest, unjudged;
  std::vector<std::pair<uint64_t, int64_t>> ungathered;
  const auto tailFrees = [&](uint64_t state) {
    points.clear();
    deepest.clear();
    unjudged.clear();
    ungathered.clear();
    uint32_t memory = 0;
    int32_t disk = 0;
    const auto byDepth = [&](size_t a, size_t b) { return points[a].depth < points[b].depth; };
    // The states of the subtree at `from` (`depth` below the state) within
    // `room` blocks of it.
    const auto gather = [&](uint64_t from, int64_t depth, int64_t room) {
      for (std::vector<std::pair<uint64_t, uint32_t>> pending{{from, 0}}; !pending.empty();) {
        const auto [id, below] = pending.back();
        pending.pop_back();
        ++searchVisits_;
        if (states_.contains(id)) {
          points.push_back({.id = id, .depth = depth + below});
          deepest.push_back(points.size() - 1);
          std::ranges::push_heap(deepest, byDepth);
          unjudged.push_back(points.size() - 1);
        }
        if (below + 1 < room)
          for (const uint64_t child : kv_.children(id))
            pending.emplace_back(child, below + 1);
      }
    };
    uint64_t block = state, came = 0;
    for (uint32_t index = 0; block && index < windowPages; ++index, ++searchVisits_) {
      if (!came) {
        ungathered.emplace_back(block, 0);
      } else {
        if (states_.contains(block)) {
          points.push_back({.id = block, .depth = -int64_t{index}});
          deepest.push_back(points.size() - 1);
          std::ranges::push_heap(deepest, byDepth);
          unjudged.push_back(points.size() - 1);
        }
        for (const uint64_t child : kv_.children(block))
          if (child != came)
            ungathered.emplace_back(child, 1 - int64_t{index});
        // Those a window from this block no longer reaches.
        while (!deepest.empty() && points[deepest.front()].depth + index >= windowPages) {
          Point &out = points[deepest.front()];
          out.live = false;
          memory -= out.memory;
          disk -= out.disk;
          std::ranges::pop_heap(deepest, byDepth);
          deepest.pop_back();
        }
      }
      bool frees = false;
      if (!heldBlock(block)) {
        // Within a window of this block: `depth` + below + index < window.
        for (const auto &[from, depth] : ungathered)
          if (const int64_t room = int64_t{windowPages} - index - depth; room > 0)
            gather(from, depth, room);
        ungathered.clear();
        for (const size_t at : unjudged)
          if (Point &each = points[at]; each.live && !each.judged) {
            each.judged = true;
            std::tie(each.memory, each.disk) = pinsOf(each.id);
            memory += each.memory;
            disk += each.disk;
          }
        unjudged.clear();
        frees = freesWith(block, memory, disk);
      }
      if (checkTails_) {
        const uint64_t visits = searchVisits_;
        const bool afresh = freeable(block);
        searchVisits_ = visits;
        if (afresh != frees)
          throw std::logic_error("a tail release's search judged a block other than its points walked afresh do");
      }
      if (frees)
        return true;
      came = block;
      block = kv_.key(block).parent;
    }
    return false;
  };
  // The candidates oldest first past `after`, the checkpoints, the ordinary
  // states and the only copies on the SSD in one order, to the first whose
  // tail holds a block it frees.
  for (std::optional<CacheEvictionCandidate> next = after;;) {
    std::optional<CacheEvictionCandidate> oldest;
    for (const std::optional<CacheEvictionCandidate> &each :
         {states_.checkpointCandidate(next), states_.ordinaryCandidate(next), states_.diskCandidate(false, next)})
      if (each && (!oldest || std::pair{each->lastUsed, each->id} < std::pair{oldest->lastUsed, oldest->id}))
        oldest = each;
    if (!oldest)
      return std::nullopt;
    next = oldest;
    if (candidate(oldest->id) && tailFrees(oldest->id))
      return oldest;
  }
}

Cache::ReleasedUnits Cache::releasedUnits(const Walk &walk, ReclaimClass upTo, uint64_t staged,
                                          const std::function<bool(const ReleasedUnits &)> &enough) const {
  ReleasedUnits units;
  if (!window_ || !kv_.unitPages())
    return units;
  const Walk now = phaseWalk(walk, upTo == ReclaimClass::InUse ? ReclaimPhase::UsedNow : ReclaimPhase::Now);
  KvCache::Gone gone;
  std::unordered_set<uint64_t> released, evicted;
  // What the releases so far free, each unit once, whichever releases left
  // it to a write (a release with no write and a later one may both), and
  // none a later release frees now.
  const auto counted = [&](ReleasedUnits each) {
    each.states = released;
    std::unordered_set<uint64_t> once(each.now.begin(), each.now.end());
    searchVisits_ += each.now.size() + each.written.size();
    std::erase_if(each.written, [&](uint64_t block) { return !once.insert(block).second; });
    return each;
  };
  // A count stops once what it has counted covers the need (Cache::reach),
  // asked before the first release and after the 1st, 4th, 16th ...: the
  // prefix it counted is exact, and asking costs what was counted so far.
  if (enough && enough(units))
    return units;
  size_t releases = 0, nextAsk = 1;
  bool stop = false;
  // A count's own answers against what it evicts; those against nothing
  // gone, of chains landed and of lanes' deepest points stay with the peek.
  const MemoScope scope{*this};
  SupersededMemo &memo = *supersededMemo_;
  memo.gone = &evicted;
  memo.seen.clear();
  memo.answers.clear();
  memo.walked.clear();
  memo.passed.clear();
  memo.demoted.clear();
  memo.copied.clear();
  struct GoneEnd final {
    SupersededMemo &memo;
    ~GoneEnd() {
      memo.gone = nullptr;
      memo.copied.clear();
    }
  } const goneEnd{memo};
  // Its units with no write free now; those a write in flight moves free as
  // it lands, which a walk reaches whatever keeps their base pages.
  const auto release = [&](uint64_t block, bool evict) {
    released.insert(block);
    // A release with no write keeps the state only through its disk copy,
    // a point only on the SSD from then on; a release of such a point
    // evicts it.
    evict = evict || countDemoted(block);
    const KvCache::Freed freed = kv_.freedBy(block, gone, pinRelease(block, evict));
    // The point each block spaces its writes from (copiedBelow) passes over
    // the points that leave without a copy, as far down its chain as they
    // go: an eviction may change it for a block however far up (the history
    // it leaves below it, Cache::superseded), so none of those found before
    // stands. A demotion changes none: whether a point's copy stays is the
    // same before and after its release (copyStays).
    if (evict || !states_.onDisk(block)) {
      evicted.insert(block);
      memo.copied.clear();
    } else if (states_.stateResident(block)) {
      memo.demoted.insert(block);
    }
    units.now.insert(units.now.end(), freed.now.begin(), freed.now.end());
    units.written.insert(units.written.end(), freed.landing.begin(), freed.landing.end());
    // The units it leaves held for its disk copy alone, which a walk that
    // writes and waits writes (Unit::Tail, Unit::Unwritten).
    if (walk.writes && walk.timing == ReclaimTiming::CanWait && takesCacheWrites())
      units.written.insert(units.written.end(), freed.written.begin(), freed.written.end());
    if (enough && ++releases == nextAsk) {
      nextAsk *= 4;
      stop = enough(counted(units));
    }
  };
  // A state a reclaim of the walk takes with no write, as reclaimState
  // goes: one that leaves now and is history, which goes with its copy
  // where keeping it would wait for a write, or has none, which its reclaim
  // drops (StateCache::reclaim).
  const auto drops = [&](uint64_t block) {
    const StateReclaim reclaim = stateReclaim(now, block, 0, evicted);
    return reclaim.when == StateReclaim::When::Now && !reclaim.write;
  };
  const auto evicts = [&](uint64_t block) {
    return releaseMode(block, evicted).evict || !states_.onDisk(block);
  };
  const auto leftOver = [&](uint64_t block) { return !released.contains(block); };
  // The checkpoints no lane recovers from.
  const auto checkpoints = [&] {
    for (auto state = states_.checkpointCandidate(); state && !stop;
         state = states_.checkpointCandidate(state), ++searchVisits_)
      if (leftOver(state->id) && drops(state->id) && !kept({Unit::Checkpoint, *state}, now) &&
          !recoveryPoint(state->id))
        release(state->id, evicts(state->id));
  };
  // A phase of states by use, as the walk goes over it (ordinaryTakes): the
  // history that serves the need; the states by use, those whose leaving
  // loses nothing first (WalkCursor::lost), the running lanes' recovery
  // points among the lost; and what is in use.
  const auto byUse = [&](bool inUse, bool history) {
    const auto next = [&](std::optional<CacheEvictionCandidate> each) {
      return inUse ? states_.inUseCandidate(each) : states_.ordinaryCandidate(each);
    };
    for (const bool lost : {false, true}) {
      if (lost && history)
        return;
      if (lost && !inUse)
        for (auto state = states_.checkpointCandidate(); state && !stop;
             state = states_.checkpointCandidate(state), ++searchVisits_)
          if (leftOver(state->id) && recoveryPoint(state->id) && drops(state->id) &&
              !kept({Unit::Checkpoint, *state}, now))
            release(state->id, evicts(state->id));
      for (auto state = next(std::nullopt); state && !stop; state = next(state), ++searchVisits_)
        if (leftOver(state->id) && (history || lostOnLeaving(state->id) == lost) && drops(state->id) &&
            !kept({inUse ? Unit::UsedState : Unit::State, *state}, now) &&
            (inUse || ordinaryTakes(now, state->id, history, released, gone, evicted)))
          release(state->id, evicts(state->id));
    }
  };
  // The tails' releases a stage at a time, each past the one before in the
  // stage's order, judged on those before: one can make the next no
  // history, or free what the next was to.
  const auto stageReleases = [&](const Walk &stepWalk, TailRelease stage, const auto &take) {
    for (std::optional<CacheEvictionCandidate> last; !stop;) {
      last = nextTailRelease(stepWalk, stage, last, released, evicted, gone);
      if (!last)
        return;
      take(last->id);
    }
  };
  // The walk's phases in its order (phaseAfter), those of states.
  using Phase = WalkCursor::Phase;
  for (Phase phase = Phase::Checkpoints; phase != Phase::Done && !stop; phase = phaseAfter(now, phase))
    switch (phase) {
    case Phase::Checkpoints:
      checkpoints();
      break;
    case Phase::History:
    case Phase::ByUse:
      byUse(false, phase == Phase::History);
      break;
    case Phase::InUse:
      if (upTo == ReclaimClass::InUse)
        byUse(true, false);
      break;
    case Phase::Tails:
      for (const TailRelease stage : {TailRelease::History, TailRelease::BehindLanes})
        stageReleases(now, stage, [&](uint64_t block) { release(block, releaseMode(block, evicted).evict); });
      break;
    default:
      break;
    }
  // Stopped: the phases that write free past what covers the need.
  if (stop)
    return counted(std::move(units));
  units.states = released;
  // A release that writes: what it frees as it starts, and leaves to the
  // writes of window parts or to the landing of writes in flight.
  const auto writes = [&](uint64_t block) {
    released.insert(block);
    const KvCache::Freed freed = kv_.freedBy(block, gone, pinRelease(block, false));
    units.written.insert(units.written.end(), freed.written.begin(), freed.written.end());
    units.written.insert(units.written.end(), freed.landing.begin(), freed.landing.end());
    return freed;
  };
  // The staged state's write, whose units with their window parts free as
  // its RAM copy leaves; those still in flight land with the rest
  // (landingOnce).
  if (staged && !released.contains(staged))
    units.staged = writes(staged).now;
  // A walk that writes and waits: the tails' demotions, then the states that
  // wait for the staging buffer.
  if (walk.writes && walk.timing == ReclaimTiming::CanWait) {
    const auto later = [&](uint64_t block) {
      const KvCache::Freed freed = writes(block);
      units.written.insert(units.written.end(), freed.now.begin(), freed.now.end());
    };
    const Walk wait = phaseWalk(walk, upTo == ReclaimClass::InUse ? ReclaimPhase::UsedLater : ReclaimPhase::Later);
    stageReleases(wait, TailRelease::BehindLanes, later);
    const auto waits = [&](uint64_t block, Unit unit) {
      return !released.contains(block) && !kept({unit, {block, 0}}, wait) && states_.reclaimWrites(block);
    };
    for (auto state = states_.checkpointCandidate(); state; state = states_.checkpointCandidate(state), ++searchVisits_)
      if (waits(state->id, Unit::Checkpoint))
        later(state->id);
    for (auto state = states_.ordinaryCandidate(); state; state = states_.ordinaryCandidate(state), ++searchVisits_)
      if (waits(state->id, Unit::State))
        later(state->id);
    if (upTo == ReclaimClass::InUse)
      for (auto state = states_.inUseCandidate(); state; state = states_.inUseCandidate(state), ++searchVisits_)
        if (waits(state->id, Unit::UsedState))
          later(state->id);
  }
  // Each unit once, whichever releases left it to a write (a release with
  // no write and a later one may both), and none a later release frees now.
  std::unordered_set<uint64_t> once(units.now.begin(), units.now.end());
  std::erase_if(units.written, [&](uint64_t block) { return !once.insert(block).second; });
  return units;
}

std::vector<uint64_t> Cache::unitPoints(uint64_t block) const {
  std::vector<uint64_t> points;
  for (std::vector<std::pair<uint64_t, uint32_t>> pending{{block, 0}}; !pending.empty();) {
    const auto [id, depth] = pending.back();
    pending.pop_back();
    ++searchVisits_;
    if (states_.contains(id))
      points.push_back(id);
    if (depth + 1 < window_->windowPages)
      for (const uint64_t child : kv_.children(id))
        pending.emplace_back(child, depth + 1);
  }
  return points;
}

bool Cache::unitTakes(const Walk &walk, uint64_t block) const {
  return std::ranges::none_of(unitPoints(block), [&](uint64_t id) {
    return (states_.inUse(id) && walk.scope.upTo != ReclaimClass::InUse) || states_.pinned(id) ||
           kept({Unit::State, {id, 0}}, walk);
  });
}

std::vector<uint64_t> Cache::unitsKept(const Walk &walk) const {
  std::vector<uint64_t> blocks;
  if (!window_ || !kv_.unitPages() || !takesCacheWrites())
    return blocks;
  for (auto unit = kv_.unwrittenUnitCandidate(0); unit; unit = kv_.unwrittenUnitCandidate(unit->id))
    if (!unitTakes(walk, unit->id))
      blocks.push_back(unit->id);
  return blocks;
}

bool Cache::dropUnitPoints(const Walk &walk, uint64_t block) {
  if (walk.timing == ReclaimTiming::Immediate || !kv_.unwrittenUnit(block) || !unitTakes(walk, block))
    return false;
  // The states at the block and below it, within a window of it, whose
  // tails hold it: all on the SSD alone, as its unit is unwritten. They
  // leave through the one exit, as every state a reclaim gives up, given up
  // as the quota or the tier refused the write, which no count foresees.
  for (const uint64_t id : unitPoints(block))
    static_cast<void>(releaseState(id, true, false));
  return !kv_.holdsUnit(block);
}

Cache::LeafReclaim Cache::writeUnit(const Walk &walk, uint64_t block) {
  if (!takesCacheWrites() || walk.timing == ReclaimTiming::Immediate || !walk.writes)
    return LeafReclaim::Impossible;
  const auto room = [&] { return transfersInFlight(walk) ? LeafReclaim::Pending : LeafReclaim::Impossible; };
  if (!tier_->canDemote(WriteClass::Reclaim)) {
    ++kvTier_.demotionsRefused;
    return room();
  }
  // Its window part, with its base part where its copy lacks one: a
  // persistent tier pairs a window part with its base part.
  const auto [parts, into] = copyParts(block);
  const KvCache::PassOver ownCopy{kv_, block};
  // A unit only history needs is written at the worth of history
  // (writeWorth).
  const std::vector<uint64_t> points = unitPoints(block);
  const bool history = std::ranges::all_of(points, [&](uint64_t id) { return writeWorth(id).rank == 1; });
  std::shared_ptr<KvDiskSlot> slot =
      acquireDiskSlot(parts, model::DiskBudget::Draw::Cache, kvNeededByStateInUse(block), false, into,
                      {.rank = static_cast<uint8_t>(history ? 1 : 2), .lastUse = kv_.lastUsed(block)});
  // Making room may have taken the points the unit was kept for, and the
  // unit with them. (A slot acquired into the block's copy is its window
  // part already.)
  if (!kv_.holdsUnit(block) || !kv_.copyPins(block) || kv_.windowPins(block)) {
    giveSlotBack(slot, parts, into != nullptr);
    return kv_.holdsUnit(block) ? LeafReclaim::Impossible : LeafReclaim::Started;
  }
  // A quota that refused the write leaves the unit to go without a copy.
  if (!slot && quotaRefused_) {
    ++kvTier_.demotionsRefused;
    return LeafReclaim::Impossible;
  }
  if (!slot)
    return room();
  if (!startKvWrite(block, std::move(slot), parts, into != nullptr, WriteClass::Reclaim, true)) {
    ++kvTier_.demotionsRefused;
    return room();
  }
  return LeafReclaim::Started;
}

Cache::UnitTaken Cache::takeUnit(const Walk &walk, const WalkUnit &unit, ReclaimTiming timing) {
  const uint64_t block = unit.candidate.id;
  switch (unit.unit) {
  case Unit::Checkpoint:
  case Unit::State:
  case Unit::LeafState:
  case Unit::UsedState:
  case Unit::UsedLeafState: {
    const StateEviction eviction = reclaimState(walk, block);
    return {eviction.evicted, eviction.pending};
  }
  case Unit::Tail: {
    // A demotion writes the window parts of the units it leaves held for
    // the SSD alone, which the walk needs now.
    const ReleaseMode mode = releaseMode(block);
    KvCache::Gone gone;
    // An eviction leaves what other points still need to the walk's later
    // units (Unit::Unwritten).
    const std::vector<uint64_t> written =
        mode.evict ? std::vector<uint64_t>{} : kv_.freedBy(block, gone, pinRelease(block, false)).written;
    const StateEviction eviction = releaseState(block, mode.evict);
    bool pending = eviction.pending;
    for (const uint64_t each : written)
      if (eviction.evicted && kv_.contains(each) && kv_.unwrittenUnit(each))
        pending = writeUnit(walk, each) == LeafReclaim::Pending || pending;
    return {eviction.evicted, pending && !eviction.evicted};
  }
  case Unit::Unwritten:
    switch (writeUnit(walk, block)) {
    case LeafReclaim::Started:
      return {true, false};
    case LeafReclaim::Pending:
      return {false, true};
    case LeafReclaim::Impossible:
      // A unit the tier cannot take with nothing in flight goes with the
      // points on the SSD that need it, as a leaf that cannot be written
      // goes with what lies below it.
      return {dropUnitPoints(walk, block), false};
    }
    return {};
  case Unit::DeadLeaf:
  case Unit::Leaf:
  case Unit::UsedLeaf:
    switch (reclaimKvLeaf(walk, block, timing)) {
    case LeafReclaim::Started:
      return {true, false};
    case LeafReclaim::Pending:
      return {false, true};
    case LeafReclaim::Impossible:
      return {};
    }
    return {};
  default:
    return {};
  }
}

bool Cache::returns(const Walk &walk) const noexcept {
  if (walk.refused ? returnsInFlight(walk, *walk.refused) : transfersInFlight(walk))
    return true;
  // An extent's worth of free pages that compaction cannot gather while a
  // write in flight reads a page among them returns, for memory, as it
  // lands.
  return walk.device && std::ranges::any_of(writes_, [&](const Write &write) {
           return pool_.freePageCount(pool_.form(kv_.page(write.block))) >= pool_.extentPages();
         });
}

namespace {

// Victim::key: the unit above the block's id, or above the phase of a
// device or a page need's reclaims (ReclaimPhase).
constexpr unsigned kUnitShift = 56;

uint64_t unitKey(uint8_t unit, uint64_t block) noexcept { return uint64_t{unit} << kUnitShift | block; }
uint8_t unitOfKey(uint64_t key) noexcept { return static_cast<uint8_t>(key >> kUnitShift); }
uint64_t blockOfKey(uint64_t key) noexcept { return key & ((uint64_t{1} << kUnitShift) - 1); }

} // namespace

std::optional<engine::Victim> Cache::victimOf(const Walk &walk, const WalkUnit &unit, uint64_t staged) const {
  const uint64_t block = unit.candidate.id;
  const StateReclaim reclaim = stateReclaim(walk, block, staged);
  const bool now = reclaim.when == StateReclaim::When::Now;
  return engine::Victim{.key = unitKey(static_cast<uint8_t>(unit.unit), block),
                        .stateBuffers = now ? 1u : 0u,
                        .write = reclaim.write,
                        .later = !now,
                        .cls = unit.unit == Unit::UsedState ? ReclaimClass::InUse : ReclaimClass::Ordinary};
}

uint32_t Cache::landingExtents(const Walk &walk, kv::PageForm form, uint32_t landing) const noexcept {
  const uint32_t free = pool_.freePageCount(form);
  return completedExtents(free - std::min(free, walk.keptPages[static_cast<size_t>(form)]), landing,
                          pool_.extentPages(), walk.keeps(form));
}

uint64_t Cache::landingFill(const Walk &walk) const noexcept {
  if (walk.timing == ReclaimTiming::Immediate || keepsExtents_)
    return 0;
  const std::array<uint32_t, kv::kPageForms> landing = demotedPages();
  uint64_t bytes = 0;
  // A need in place keeps the pages of its form as they land (reach).
  for (const kv::PageForm form : kv::kAllPageForms)
    bytes += walk.inPlace && form == walk.form
                 ? 0
                 : uint64_t{landingExtents(walk, form, landing[static_cast<size_t>(form)])} * pool_.extentPages() *
                       pool_.bytesPerPage(form);
  return bytes;
}

const Cache::ReclaimReach::Amount &Cache::ReclaimReach::of(ReclaimPhase phase) const noexcept {
  switch (phase) {
  case ReclaimPhase::Now:
  case ReclaimPhase::UsedNow:
    return now;
  case ReclaimPhase::Written:
  case ReclaimPhase::UsedWritten:
    return written;
  case ReclaimPhase::Later:
  case ReclaimPhase::UsedLater:
    return later;
  }
  return later;
}

Cache::Walk Cache::phaseWalk(const Walk &walk, ReclaimPhase phase) const {
  using enum ReclaimPhase;
  Walk each = walk;
  if (phase < UsedNow)
    each.scope.upTo = ReclaimClass::Ordinary;
  each.timing = phase == Later || phase == UsedLater ? ReclaimTiming::CanWait : ReclaimTiming::Immediate;
  each.writes = phase != Now && phase != UsedNow;
  return each;
}

Cache::ReclaimReach Cache::reach(const Walk &walk, ReclaimClass upTo) const {
  using Keep = KvCache::Keep;
  const uint32_t extent = pool_.extentPages();
  const bool inUse = upTo == ReclaimClass::InUse;
  // The states the walk keeps beside those in use, which it passes over:
  // the resume point and the states the chains it keeps restore from.
  const std::vector<uint64_t> kept = keptStates(walk);
  // The states the walk takes free now when they need no write; the first
  // that needs one while no write holds the staging buffer frees at once
  // (written); the others wait for that buffer.
  const StateCache::Reclaims states = states_.reclaims(inUse, kept);
  ReclaimReach taken;
  taken.now.states = states.now;
  taken.written.states = states.staged ? 1 : 0;
  taken.later.states = states.later;
  // What holds a page and its chain above it in place, which frees later: a
  // block in use or in transfer, a page a request holds; a state that needs
  // a write, which stays in RAM until its write starts and needs its chain
  // on the SSD after; with a writable tier, a block without a copy that a
  // state that stays needs; and the chains the walk keeps, which the KV
  // cache counts as they change (keptChains), but for the chain a start
  // reuses, which it walks (KvCache::pageReach). Once the staged state's
  // write has started, its chain holds only its blocks without a copy.
  KvCache::Keeps mask = KvCache::keepBit(Keep::Busy) | KvCache::keepBit(Keep::Moving) | keptChains(walk, upTo);
  if (takesCacheWrites())
    mask |= KvCache::keepBit(Keep::Uncopied);
  if (states.writes)
    mask |= KvCache::keepBit(Keep::Writer);
  if (states.usedWrites)
    mask |= KvCache::keepBit(Keep::UsedWriter);
  if (walk.restored && walk.restored != &wanted_)
    throw std::logic_error("a walk restores chains the cache does not count");
  const std::span<const uint64_t> reused = walk.reused ? walk.reused->states() : std::span<const uint64_t>{};
  // A write in flight frees what it holds once it lands only where a take
  // waits for it (returns): a demotion, a copy whose block a reclaim of
  // the class then frees through it (copyAheadReturns), under --kv-spill
  // always a write through whose page spills as it lands. Above any other,
  // no reclaim reaches a page until it has landed. The extents that hold a
  // page a transfer reads or fills, which compaction does not move, empty
  // only then too.
  std::vector<uint64_t> unwaited;
  std::array<uint32_t, kv::kPageForms> pinned{};
  {
    std::unordered_set<uint32_t> extentsPinned;
    const auto pin = [&](uint64_t block) {
      if (kv_.page(block) == KvCache::noPage)
        return;
      for (const uint32_t page : kv_.pages(block))
        if (extentsPinned.insert(page / pool_.extentPages()).second)
          ++pinned[static_cast<size_t>(pool_.form(page))];
    };
    for (const Write &write : writes_) {
      pin(write.block);
      if (write.write != WriteClass::Reclaim && !copyAheadReturns(write, walk, upTo) &&
          !(spill_ && spillsOnLanding(write)))
        unwaited.push_back(write.block);
    }
    for (const auto &[block, _] : restores_)
      pin(block);
  }
  // The units the walk's releases of states free with no write, and those
  // its demotions free once they write.
  const std::vector<uint64_t> unitsKeptHere = unitsKept(phaseWalk(walk, inUse ? ReclaimPhase::UsedLater : ReclaimPhase::Later));
  // What the releases counted free, priced: the pages and extents of each
  // phase, with the states the walk takes.
  const auto price = [&](const ReleasedUnits &released) {
    ReclaimReach counted = taken;
    const KvCache::PageReach pages = kv_.pageReach(mask, reused, unwaited, states.staged, released.now, released.written,
                                                   takesCacheWrites(), released.staged, unitsKeptHere);
    // A page scan takes a state only where it sits on the leaf that goes next
    // (Cache::nextUnit): of those that free now, the RAM copies at a block that
    // frees now.
    if (walk.scope.pagesOnly)
      counted.now.states = std::min(counted.now.states, pages.candidates);
    // The pages landing as their demotions complete (demotedPages). A walk
    // that can wait counts what they free with the rest (Cache::take credits
    // it, landingFill): a demotion frees its page as it lands once nothing in
    // RAM holds the block (freesOnLanding), so a phase that takes the state
    // on such a block and what frees now below it lets it land too, each
    // demotion judged on those started before it, as freeingDemotions judges
    // them. Those of the first phase, then once the staged state's write has
    // started.
    const std::array<uint32_t, kv::kPageForms> landing = demotedPages();
    const auto landingOnce = [&](bool stagedGone) {
      std::array<uint32_t, kv::kPageForms> pages = landing;
      if (walk.timing != ReclaimTiming::CanWait)
        return pages;
      const std::unordered_set<uint64_t> already = freeingDemotions();
      std::unordered_set<uint64_t> freeing;
      const Walk first = phaseWalk(walk, inUse ? ReclaimPhase::UsedNow : ReclaimPhase::Now);
      const auto stateGoes = [&](uint64_t block) {
        return !states_.stateResident(block) || (stagedGone && block == states.staged) ||
               (states_.reclaimable(block) && (inUse || !states_.inUse(block)) &&
                std::ranges::find(kept, block) == kept.end() &&
                stateReclaim(first, block).when == StateReclaim::When::Now);
      };
      // A unit write's unit lands once every state in memory whose tail holds
      // it goes: those at its block and below it, within a window of it.
      const auto unitLands = [&](uint64_t block) {
        if (kv_.unitLeaving(block))
          return false;
        for (std::vector<std::pair<uint64_t, uint32_t>> pending{{block, 0}}; !pending.empty(); ++searchVisits_) {
          const auto [id, depth] = pending.back();
          pending.pop_back();
          if (states_.stateResident(id) && !stateGoes(id) && !released.states.contains(id))
            return false;
          if (depth + 1 < window_->windowPages)
            for (const uint64_t child : kv_.children(id))
              pending.emplace_back(child, depth + 1);
        }
        return true;
      };
      for (const Write &write : writes_)
        if (write.unit && unitLands(write.block))
          pages[static_cast<size_t>(pool_.form(kv_.page(write.block)))] += kv_.unitPages();
      for (const Write &write : writes_) {
        const uint64_t block = write.block;
        // Those freeing already, counted in demotedPages, in their place.
        if (write.write == WriteClass::Reclaim && !write.unit && already.contains(block)) {
          freeing.insert(block);
          continue;
        }
        if (write.write != WriteClass::Reclaim || write.unit ||
            !kv_.leafOnceChildrenLeave(block) ||
            pool_.pageActive(kv_.page(block)) || !stateGoes(block) ||
            !std::ranges::all_of(kv_.children(block), [&](uint64_t child) {
              return kv_.page(child) == KvCache::noPage || freeing.contains(child) || !(kv_.keeps(child) & mask);
            }))
          continue;
        freeing.insert(block);
        pages[static_cast<size_t>(pool_.form(kv_.page(block)))] += kv_.pagesHeld(block);
      }
      return pages;
    };
    const std::array<uint32_t, kv::kPageForms> landingNow = landingOnce(false);
    const std::array<uint32_t, kv::kPageForms> landingWritten = states.staged ? landingOnce(true) : landingNow;
    // Of each form, the pages a reclaim of the class reaches (the free ones
    // and those reachable), that free now (the free ones and those nothing
    // holds), once the staged state's write has started (the written ones
    // too) or later (the rest).
    std::array<uint32_t, kv::kPageForms> now{}, written{}, all{};
    for (const kv::PageForm form : kv::kAllPageForms) {
      const auto index = static_cast<size_t>(form);
      const uint32_t allocated = pool_.allocatedExtents(form) * extent;
      all[index] = std::min(allocated, pool_.freePageCount(form) + pages.reachable[index]);
      now[index] = std::min(all[index], pool_.freePageCount(form) + pages.now[index]);
      written[index] = std::min(all[index], pool_.freePageCount(form) + pages.now[index] + pages.written[index]);
      // Compaction gathers the pages that stay into the fewest extents, and
      // the rest empty, but for the free pages a KV need takes and the
      // runway the walk keeps. A need in place empties none of its form, nor
      // counts landing pages there as extents: it keeps every page of its
      // form it frees, landing or not (takeReclaim, releaseExtent,
      // landingFill), which its pages count.
      if (walk.inPlace && form == walk.form)
        continue;
      const uint64_t extentBytes = uint64_t{extent} * pool_.bytesPerPage(form);
      const auto extents = [&](uint32_t pages) {
        const uint32_t whole = (pages - std::min(pages, walk.keptPages[index])) / extent;
        return whole - std::min(whole, walk.keeps(form) ? 1u : 0u);
      };
      // Until its transfer lands, an extent that holds a pinned page stays.
      const auto atOnce = [&](uint32_t pages) {
        const uint32_t movable = pool_.allocatedExtents(form) - std::min(pool_.allocatedExtents(form), pinned[index]);
        return std::min(extents(pages), movable - std::min(movable, walk.keeps(form) ? 1u : 0u));
      };
      // The extents the landing pages complete beside the free ones count
      // already (returning, landingExtents). Through a phase, with those: the
      // extents its takes release, or for a walk that can wait, if more, the
      // extents its takes credit, released or completed by landing pages
      // beside the pages then free (Cache::take): those the free, freed and
      // landing pages fill together, but no more than its releases and one
      // per extent's worth of landing pages begun (a take's free pages may
      // complete one beside landing pages that the next releases).
      const uint32_t landed = landingExtents(walk, form, landing[index]);
      const auto through = [&](uint32_t pages, uint32_t lands) -> uint32_t {
        const uint32_t released = atOnce(pages) + landed;
        if (walk.timing != ReclaimTiming::CanWait)
          return released;
        return std::max(released, std::min(completedExtents(0, pages - std::min(pages, walk.keptPages[index]) + lands, extent, walk.keeps(form)),
                                           atOnce(pages) + (lands + extent - 1) / extent));
      };
      const uint32_t throughNow = through(now[index], landingNow[index]);
      const uint32_t throughWritten = std::max(throughNow, through(written[index], landingWritten[index]));
      counted.now.bytes += (throughNow - std::min(throughNow, landed)) * extentBytes;
      counted.written.bytes += (throughWritten - throughNow) * extentBytes;
      counted.later.bytes += (extents(all[index]) - std::min(extents(all[index]), throughWritten)) * extentBytes;
    }
    const auto need = static_cast<size_t>(walk.form);
    const uint32_t pagesNow = now[need], pagesWritten = written[need], pagesAll = all[need];
    const uint32_t free = pool_.freePageCount(walk.form);
    counted.now.pages = pagesNow - std::min(pagesNow, free);
    counted.written.pages = pagesWritten - std::min(pagesWritten, std::max(pagesNow, free));
    counted.later.pages = pagesAll - std::min(pagesAll, std::max(pagesWritten, free) + landing[need]);
    return counted;
  };
  // A count stops once its phase that frees now covers the need and the
  // most one step of a take frees past it: a take frees no more than the
  // units through it counted (VictimSource::peek), and takes steps until
  // they free what the claim lacks, no more than the need, the last of
  // them no more than one step's most (stepMost) past it. A step may free
  // the units of a release the count did not simulate, but no more than
  // its most, which the count covers. A count that covers neither runs to
  // the end as before; stopped, the units of the phases that write are
  // those of the releases counted.
  Walk pagesOf = walk;
  pagesOf.device = false;
  const uint64_t stepPages = stepMost(pagesOf), stepBytes = stepMost(walk);
  const auto covers = [&](const ReleasedUnits &units) {
    if (!walk.device && !walk.pages)
      return false;
    const ReclaimReach::Amount now = price(units).now;
    // A device need in place is met by pages of its form, whose extents
    // stay (MemoryLedger: a need met in place lacks no bytes).
    if (walk.device && walk.inPlace)
      return now.pages >= walk.inPlacePages + stepPages;
    if (walk.device)
      return now.bytes >= walk.bytes + stepBytes;
    return now.pages >= walk.pages + stepPages;
  };
  using Enough = std::function<bool(const ReleasedUnits &)>;
  return price(releasedUnits(walk, upTo, states.staged, countsBounded_ ? Enough{covers} : Enough{}));
}

std::optional<engine::Victim> Cache::reclaimUnit(const Walk &walk, ReclaimPhase phase, const ReclaimReach &ordinary,
                                                 const ReclaimReach *inUse) const {
  const bool used = phase >= ReclaimPhase::UsedNow;
  const Walk each = phaseWalk(walk, phase);
  ReclaimReach::Amount unit = ordinary.of(phase);
  if (used) {
    // The staging buffer writes an ordinary state before one in use.
    if (phase == ReclaimPhase::UsedWritten && unit.states)
      return std::nullopt;
    const ReclaimReach::Amount &all = inUse->of(phase);
    unit = {.bytes = all.bytes - std::min(all.bytes, unit.bytes),
            .pages = all.pages - std::min(all.pages, unit.pages),
            .states = all.states - std::min(all.states, unit.states)};
  }
  // A page need counts pages alone; a device need pages only in place,
  // where its take frees them; states only where they are units.
  if (!walk.device)
    unit.bytes = 0;
  if (walk.device && !walk.inPlace)
    unit.pages = 0;
  if (!walk.statesAreUnits)
    unit.states = 0;
  if (!unit.bytes && !unit.pages && !unit.states)
    return std::nullopt;
  return engine::Victim{.key = unitKey(static_cast<uint8_t>(Unit::Reclaim), static_cast<uint64_t>(phase)),
                        .bytes = unit.bytes,
                        .pages = unit.pages,
                        .form = walk.form,
                        .stateBuffers = unit.states,
                        .write = each.writes,
                        .later = each.timing == ReclaimTiming::CanWait,
                        .cls = used ? ReclaimClass::InUse : ReclaimClass::Ordinary};
}

std::optional<engine::Victim> Cache::peek(const VictimQuery &query, const engine::Victim *after) const {
  const MemoScope scope{*this};
  const Walk walk = walkFor(query);
  const Unit afterUnit = after ? static_cast<Unit>(unitOfKey(after->key)) : Unit{};
  if (walk.device || walk.pages) {
    // A page need's free pages first: the other forms' empty extents.
    if (walk.pages && !after && spill_) {
      // The empty extents of the other forms beyond the runway each keeps.
      uint64_t bytes = 0;
      for (const kv::PageForm other : kv::kAllPageForms)
        if (const uint32_t count = pool_.emptyExtents(other); other != walk.form && count > 1)
          bytes += uint64_t{count - 1} * pool_.extentPages() * pool_.bytesPerPage(other);
      if (bytes)
        return engine::Victim{.key = unitKey(static_cast<uint8_t>(Unit::Extent), 0), .bytes = bytes};
    }
    // Then the reclaims, phase by phase, of what the walk's reclaims reach,
    // counted once: of the ordinary class, and from the first phase of what
    // is in use, for a walk that takes it, of that class too.
    auto phase = static_cast<uint8_t>(ReclaimPhase::Now);
    if (after && afterUnit == Unit::Reclaim)
      phase = static_cast<uint8_t>(blockOfKey(after->key) + 1);
    std::optional<ReclaimReach> ordinary, inUse;
    for (; phase <= static_cast<uint8_t>(ReclaimPhase::UsedLater); ++phase) {
      const auto each = static_cast<ReclaimPhase>(phase);
      const bool used = each >= ReclaimPhase::UsedNow;
      if (used && walk.scope.upTo != ReclaimClass::InUse)
        break;
      if (!ordinary)
        ordinary = reach(walk, ReclaimClass::Ordinary);
      if (used && !inUse)
        inUse = reach(walk, ReclaimClass::InUse);
      if (std::optional<engine::Victim> unit = reclaimUnit(walk, each, *ordinary, used ? &*inUse : nullptr))
        return unit;
    }
    return std::nullopt;
  }
  // A state need's units, a state each, counted in the walk's order: the
  // staging buffer takes the first that needs a write.
  const uint64_t staged = stagedState(walk);
  WalkCursor cursor;
  if (after) {
    cursor = cursorAfter(afterUnit, blockOfKey(after->key));
    holdAfter(walk, cursor, staged);
  }
  for (std::optional<WalkUnit> unit; (unit = nextStepUnit(walk, cursor));)
    if (std::optional<engine::Victim> victim = victimOf(walk, *unit, staged))
      return victim;
  return std::nullopt;
}

FreeResult Cache::reclaimStep(const Walk &walk, ReclaimPhase phase) {
  // One reclaim of the unit's phase: the state the staging buffer writes
  // (recycleState), else a device need's memory reclaim (takeReclaim) or a
  // page need's eviction. What it freed now, the extents its demotions
  // complete as they land as peek counts them (landingFill), and the pages
  // of the need's form, free or landing; the take settles what lands over
  // all its steps (Cache::take).
  const bool written = phase == ReclaimPhase::Written || phase == ReclaimPhase::UsedWritten;
  const Walk each = phaseWalk(walk, phase);
  const auto form = static_cast<size_t>(walk.form);
  // The landing pages of the need's form, for a walk that can wait, and
  // the free ones with them.
  const auto landingPages = [&] {
    return each.timing == ReclaimTiming::CanWait ? demotedPages()[form] : 0u;
  };
  const auto pages = [&] { return pool_.freePageCount(walk.form) + landingPages(); };
  const uint32_t landing = landingPages();
  const uint32_t pagesBefore = pages();
  const uint64_t fillBefore = walk.device ? landingFill(walk) : 0;
  const ReclaimResult reclaimed =
      written       ? recycleState(each)
      : walk.device ? takeReclaim(each, demotionPages(), fillBefore)
                    : evictOne(each);
  if (!reclaimed.madeProgress && !reclaimed.evictedKv)
    return {reclaimed.pending ? FreeOutcome::Pending : FreeOutcome::Short};
  const uint32_t pagesAfter = pages();
  const uint64_t fillAfter = walk.device ? landingFill(walk) : 0;
  return {.outcome = fillAfter > fillBefore || landingPages() > landing ? FreeOutcome::Pending : FreeOutcome::Met,
          .nowBytes = reclaimed.reclaimedBytes,
          .laterBytes = fillAfter - std::min(fillAfter, fillBefore),
          .pages = pagesAfter - std::min(pagesAfter, pagesBefore),
          .stateBuffers = reclaimed.evictedState ? 1u : 0u};
}

uint64_t Cache::unitMost(const WalkUnit &unit) const {
  // Asked in the first phase only (Cache::take's budget), whose walk is
  // Immediate and writes nothing: a state's take there releases it with no
  // write, dropping its RAM copy or the state (reclaimState, releaseState),
  // which frees exactly the units freedBy names (releaseState checks it) and
  // erases no block: a leaf it leaves dead goes in a later step as a unit of
  // its own; no write starts, so no unit lands and no copy is given up for
  // room. The extents a device need's step releases are other forms' bytes,
  // no page of the need's form. A page scan's state on a leaf goes with the
  // leaf (LeafState): its page and unit.
  const uint64_t block = unit.candidate.id;
  const uint32_t unitPages = window_ ? kv_.unitPages() : 0;
  const uint64_t own = 1 + (unitPages && kv_.holdsUnit(block) ? unitPages : 0);
  if (unit.unit == Unit::DeadLeaf || unit.unit == Unit::Leaf || unit.unit == Unit::UsedLeaf)
    return own;
  uint64_t units = 0;
  if (unitPages)
    for (const bool evict : {false, true}) {
      KvCache::Gone gone;
      const KvCache::Freed freed = kv_.freedBy(block, gone, pinRelease(block, evict));
      units = std::max<uint64_t>(units, freed.now.size() + freed.written.size() + freed.landing.size());
    }
  return units * unitPages + (kv_.residentLeaf(block) ? own : 0);
}

uint64_t Cache::stepMost(const Walk &walk) const {
  // A leaf with its unit, or a state's tail of units (or units left to
  // writes that land), and for a device need the extents those pages fill
  // with the free ones and the one a run of leaves empties (takeReclaim).
  const uint64_t pages =
      window_ ? uint64_t{window_->windowPages + 1} * kv_.unitPages() + 1 : uint64_t{1} + kv_.unitPages();
  if (!walk.device)
    return pages;
  const uint64_t extent = pool_.extentPages();
  uint64_t pageBytes = 0;
  for (const kv::PageForm form : kv::kAllPageForms)
    pageBytes = std::max<uint64_t>(pageBytes, pool_.bytesPerPage(form));
  return ((pages + extent - 1) / extent + 2) * extent * pageBytes;
}

FreeResult Cache::take(const VictimQuery &query, const engine::Victim &victim) {
  quotaGaveUpState_ = false;
  // A walk resumes only within the take that walked before it.
  resume_.reset();
  struct ResumeEnd final {
    std::optional<WalkResume> &resume;
    ~ResumeEnd() { resume.reset(); }
  } const resumeEnd{resume_};
  const Walk walk = walkFor(query);
  const uint64_t block = blockOfKey(victim.key);
  const auto met = [](uint64_t nowBytes = 0) { return FreeResult{FreeOutcome::Met, nowBytes}; };
  switch (static_cast<Unit>(unitOfKey(victim.key))) {
  case Unit::Extent:
    if (const uint64_t released = releaseOtherForms(walk.form))
      return met(released);
    return {};
  case Unit::Reclaim: {
    // Reclaims of the unit's phase, one at a time, until they free what the
    // claim lacks or the next could pass what the unit counted (stepMost):
    // what they free stays within the count, and a claim counts once for
    // its unit rather than once a step. They go on only while the ledger
    // would choose the same unit again after each (MemoryLedger::take): in
    // the first phase, of the ledger's first stage, whatever a step frees
    // but the other forms' empty extents, which peek offers before it; in a
    // later phase while no step frees a state, whose buffers would give the
    // model's pools units of an earlier stage and whose leaves, gone dead,
    // the cache's first phase. A step that gives nothing ends it, as does
    // one that frees a state a need of buffers counts; one that gave and
    // waits for what it started to land goes on, as the ledger goes on. The
    // staging buffer's write (Written) is one state, one step.
    // A device need in place is counted by pages of its form (reach): its
    // steps go on by pages, until they free the pages or the bytes it lacks
    // (the extents the pages it frees beyond those it keeps fill, which the
    // ledger counts as meeting it too); a state's buffers meet none of it.
    const auto phase = static_cast<ReclaimPhase>(block);
    const bool bytes = walk.device && !walk.inPlace;
    const uint64_t lacking = bytes ? query.lackingBytes : query.lackingPages;
    const uint64_t counted = bytes ? victim.bytes : victim.pages;
    Walk pagesOf = walk;
    pagesOf.device = bytes;
    // Even a count that ran to its end bounds one step from the cache it
    // counted, not a run of steps: a step may take pins off a tail whose
    // release the next step frees (take forked seed 12632). So past the
    // first step, which the count covers with its margin (reach), each step
    // of the first phase by pages takes a unit only if what that unit frees
    // at most (unitMost, the take's own predicate: freedBy for a state, the
    // page and its unit for a leaf, asked as it is reached, after the steps
    // before) fits what is left of the count (stepBudget_); the others, and
    // a device need's bytes, keep one step's most as their margin.
    const uint64_t most = stepMost(pagesOf);
    const bool budgeted = phase == ReclaimPhase::Now && !bytes;
    struct BudgetEnd final {
      std::optional<uint64_t> &budget;
      bool &keeps;
      ~BudgetEnd() {
        budget.reset();
        keeps = false;
      }
    } const budgetEnd{stepBudget_, keepsExtents_};
    const auto extentsElsewhere = [&] {
      uint32_t extents = 0;
      for (const kv::PageForm other : kv::kAllPageForms)
        extents += other != walk.form && spill_ && walk.pages ? pool_.emptyExtents(other) : 0;
      return extents;
    };
    const auto goesOn = [&](const FreeResult &step) {
      return step.gave() && countsBounded_ && phase != ReclaimPhase::Written && phase != ReclaimPhase::UsedWritten &&
             (phase == ReclaimPhase::Now || !step.stateBuffers) &&
             !(step.stateBuffers && (query.need.lacksStateBuffers() || bytes));
    };
    const uint32_t extentsBefore = extentsElsewhere();
    // What lands is settled once, over all the steps: the extents the
    // landing pages complete beside the free ones (landingFill) at the
    // take's start and at its end. A step that releases free pages a
    // landing was to complete an extent with cancels that landing only as
    // far as the take as a whole does, a later step's frees completing it
    // again (take plain seed 101189), and the claim's credit drops only as
    // the ledger's count of what lands does over the take (returning).
    const uint64_t fillStart = walk.device ? landingFill(walk) : 0;
    const auto credited = [&] { return walk.device && query.rights.waitsForLandings ? returning().landingBytes : 0; };
    const uint64_t creditedStart = credited();
    FreeResult taken = reclaimStep(walk, phase);
    // Under test, the answers the cache keeps after each step (checkKept).
    if (checkKept_)
      checkKept();
    for (FreeResult step = taken; goesOn(step);) {
      const uint64_t freed = bytes ? taken.nowBytes + taken.laterBytes : taken.pages;
      if (freed >= lacking || (budgeted ? freed >= counted : freed + most > counted) ||
          extentsElsewhere() > extentsBefore ||
          (walk.inPlace && query.lackingBytes && taken.nowBytes + taken.laterBytes >= query.lackingBytes))
        break;
      if (budgeted)
        stepBudget_ = counted - freed;
      // In place, a step past the first releases no extent and credits no
      // landing: what its unit frees is counted in pages (unitMost), and the
      // bytes the extents of other forms would give past the first step no
      // count bounded (take plain seed 644947: a second step's landing
      // completed an extent the count had credited once).
      keepsExtents_ = budgeted && walk.inPlace;
      step = reclaimStep(walk, phase);
      keepsExtents_ = false;
      if (checkKept_)
        checkKept();
      if (!step.gave())
        break;
      taken.outcome = step.outcome == FreeOutcome::Pending ? FreeOutcome::Pending : taken.outcome;
      taken.nowBytes += step.nowBytes;
      taken.laterBytes += step.laterBytes;
      taken.pages += step.pages;
      taken.stateBuffers += step.stateBuffers;
    }
    if (walk.device && taken.gave()) {
      // An extent released of free pages that landing pages would complete
      // cancels that landing as far as the claim was credited it, which is
      // not counted again: by its own takes (VictimQuery::landingCredited)
      // and, waiting for landings, by the ledger as much as its count
      // dropped over the take, the claim's own credit first
      // (FreeResult::nettedCredited). The rest cancels nothing of the
      // claim's, and the release gives its bytes now: a release beside
      // writes through that still complete the extent as they land, or a
      // host's beside a landing it was never credited (plain seed 11843).
      const uint64_t fillEnd = landingFill(walk), creditedEnd = credited();
      const uint64_t cancelled =
          std::min(fillStart - std::min(fillStart, fillEnd),
                   query.landingCredited + (creditedStart - std::min(creditedStart, creditedEnd)));
      const uint64_t filled = taken.nowBytes + (fillEnd - std::min(fillEnd, fillStart));
      const uint64_t gave = filled - std::min(filled, cancelled);
      const uint64_t now = std::min(taken.nowBytes, gave);
      taken.outcome = gave > now ? FreeOutcome::Pending : taken.outcome;
      taken.nowBytes = now;
      taken.laterBytes = gave - now;
      taken.nettedBytes = filled - gave;
      taken.nettedCredited = std::min(filled - gave, query.landingCredited);
    }
    return taken;
  }
  case Unit::Checkpoint:
  case Unit::State:
  case Unit::UsedState:
    break;
  default:
    return {};
  }
  if (!states_.reclaimable(block))
    return {};
  const UnitTaken taken = takeUnit(walk, {static_cast<Unit>(unitOfKey(victim.key)), {block, 0}}, walk.timing);
  if (taken.taken)
    return {.outcome = FreeOutcome::Met, .stateBuffers = 1};
  return {taken.pending ? FreeOutcome::Pending : FreeOutcome::Short};
}

void Cache::demoteChainsAbove(const Walk &walk, size_t firstWrite, const std::function<bool()> &enough) {
  if (walk.timing == ReclaimTiming::Immediate)
    return;
  std::unordered_set<uint64_t> freeing = freeingDemotions();
  const size_t started = writes_.size();
  for (size_t index = firstWrite; index < started; ++index) {
    if (writes_[index].write != WriteClass::Reclaim || !freeing.contains(writes_[index].block))
      continue;
    for (uint64_t above = kv_.key(writes_[index].block).parent; above; above = kv_.key(above).parent, ++searchVisits_) {
      if (!kv_.contains(above) || kv_.transfer(above) != KvCache::Transfer::None || kv_.copyHoldsPages(above) ||
          !kvNeededByState(above) || walk.keepsBlock(above) ||
          (walk.scope.upTo == ReclaimClass::Ordinary && kvNeededByStateInUse(above)) ||
          !freesOnLanding(above, freeing))
        break;
      if (enough() || demoteKv(walk, above) != LeafReclaim::Started)
        return;
      freeing.insert(above);
    }
  }
}

void Cache::setWantedChains(std::vector<std::span<const uint64_t>> chains) {
  RestoredChains wanted;
  for (const std::span<const uint64_t> chain : chains)
    wanted.add(chain);
  // The KV cache counts the pages the chains keep: the chains that begin,
  // then those that end, so that a chain that stays changes nothing. A
  // block that left took its count with it.
  for (const uint64_t last : wanted.states())
    if (kv_.contains(last))
      kv_.countWanted(last, true);
  for (const uint64_t last : wanted_.states())
    if (kv_.contains(last))
      kv_.countWanted(last, false);
  wanted_ = std::move(wanted);
}

// Reclaim: memory returns as whole extents. Free pages go first, an empty
// extent as it is and the pages scattered over the others once they fill
// one; then one victim at a time: KV no state restores through, then the
// shared recency order, states and resident KV leaves alike. The steps
// below take the walk's units, as peek gives them and take takes them.

uint64_t Cache::releaseEmptyExtents(bool keepRunway) {
  return pool_.reclaimEmptyExtents(keepRunway, std::numeric_limits<uint32_t>::max());
}

Cache::ReclaimResult Cache::evictOne(const Walk &walk, std::optional<std::array<bool, kv::kPageForms>> reach) {
  bool waited = false;
  if (const std::optional<Victim> victim = takeOldest(walk, reach, waited))
    return {.madeProgress = true, .evictedState = !victim->kv};
  // Nothing to reclaim now. Transfers land only in pollTransfers(), so what
  // was in flight during the pass still is, and comes back: what a unit
  // waited for, a demotion the tier takes once a write lands among them.
  return {.pending = waited || returns(walk)};
}

std::optional<Cache::Victim> Cache::takeOldest(const Walk &walk,
                                               std::optional<std::array<bool, kv::kPageForms>> reach, bool &waited) {
  using Phase = WalkCursor::Phase;
  WalkCursor cursor;
  // Within one take, a walk after one whose first unit was a leaf it took in
  // a phase past the tails starts where that walk was, its leaves over: taking
  // a leaf with no state at or below it, and freeing no state, adds no unit
  // before it. Not a checkpoint or a recovery point (no state changed, and
  // a search of history visits only blocks with a state below); not a tail
  // release (a leaf's unit is pinned only by a state at it); not a unit held
  // for a point on the SSD (a leaf's going only removes one). A parent left
  // a leaf no state needs is a dead leaf, and one that holds a state may
  // make it serve history: then, or with a state gone, it walks from the
  // head. So it does after anything made room on the SSD or started a write
  // (diskCalls_): a copy or a part given up, or a block in transfer, changes
  // which tails a release frees (nextTailRelease's freeable).
  // No transfer lands within a take (pollTransfers). The phase's states are
  // where they were (a leaf's going changes no state, nor which a phase
  // passes over), its leaves start over: a parent left a leaf may come
  // before the leaf taken.
  // A state the walk passes over because it needs a write and the walk
  // writes none stays passed over while the walk takes leaves: no unit
  // given before the leaf.
  const auto passedOver = [&](const WalkUnit &each) {
    const bool state = each.unit == Unit::Checkpoint || each.unit == Unit::State || each.unit == Unit::LeafState ||
                       each.unit == Unit::UsedState || each.unit == Unit::UsedLeafState;
    return state && !walk.writes && states_.reclaimWrites(each.candidate.id);
  };
  const auto parentChanged = [&](uint64_t parent) {
    return parent && kv_.contains(parent) &&
           (states_.contains(parent) || (kv_.residentLeaf(parent) && !kvNeededByState(parent)));
  };
  if (resume_ && resume_->walk == walk && resume_->reach == reach && resume_->states == states_.entryCount() &&
      resume_->disk == diskCalls_ && !parentChanged(resume_->parent)) {
    cursor = resume_->cursor;
    cursor.last.reset();
    cursor.restartLeaves = true;
    if (checkResumes_) {
      WalkCursor head, resumed = cursor;
      const auto firstTaken = [&](WalkCursor &from) {
        std::optional<WalkUnit> each = nextStepUnit(walk, from);
        while (each && passedOver(*each))
          each = nextStepUnit(walk, from);
        return each;
      };
      const std::optional<WalkUnit> first = firstTaken(head), next = firstTaken(resumed);
      if (first.has_value() != next.has_value() ||
          (first && (first->unit != next->unit || first->candidate.id != next->candidate.id)))
        throw std::logic_error("a take's walk resumed at a unit other than a walk from the head gives");
    }
  }
  resume_.reset();
  uint32_t given = 0;
  while (const std::optional<WalkUnit> unit = nextStepUnit(walk, cursor)) {
    ++searchVisits_;
    const Phase phase = cursor.phase;
    given += passedOver(*unit) ? 0 : 1;
    const bool leaf = unit->unit == Unit::DeadLeaf || unit->unit == Unit::Leaf || unit->unit == Unit::UsedLeaf;
    if (leaf && reach && !leadsToReach(unit->candidate.id, *reach))
      continue;
    // The leaves of each class wait for the tier on their own: a new phase
    // starts with a fresh cursor.
    const uint64_t parent = kv_.key(unit->candidate.id).parent;
    const size_t states = states_.entryCount();
    const bool held = cursor.demotionsHeld || cursor.statesHeld;
    const WalkCursor at = cursor;
    const uint64_t disk = diskCalls_;
    // Within a take's budget (stepBudget_), a unit that could free more than
    // is left of the count ends the step: the ledger counts again.
    const uint64_t most = stepBudget_ ? unitMost(*unit) : 0;
    if (stepBudget_ && most > *stepBudget_)
      return std::nullopt;
    // A release of a point on the SSD alone frees KV, no buffer.
    const bool buffers = !leaf && states_.stateResident(unit->candidate.id);
    const UnitTaken taken =
        takeUnit(walk, *unit, cursor.demotionsHeld ? ReclaimTiming::Immediate : walk.timing);
    if (taken.taken) {
      if (stepBudget_)
        *stepBudget_ -= most;
      if (leaf && !held && given == 1 && states == states_.entryCount() && disk == diskCalls_ &&
          (phase == Phase::ByUse || phase == Phase::InUse))
        resume_ = WalkResume{walk, reach, at, parent, states, disk};
      return Victim{!buffers};
    }
    if (!taken.pending)
      continue;
    waited = true;
    switch (unit->unit) {
    case Unit::Checkpoint:
      // One whose write must wait for the one in flight ends the
      // checkpoints, holding back nothing else; a recovery point, a state
      // by use, holds back the newer states of its phase.
      if (phase == Phase::Checkpoints) {
        cursor = WalkCursor{.phase = phaseAfter(walk, cursor.phase)};
        break;
      }
      [[fallthrough]];
    case Unit::State:
    case Unit::UsedState:
      // The newer states of its class follow it once that write has landed.
      cursor.statesHeld = true;
      cursor.state.reset();
      break;
    case Unit::Leaf:
    case Unit::UsedLeaf:
      // The tier takes no demotion until a transfer lands: the leaves that
      // need one wait with this one, and those whose page frees now go.
      cursor.demotionsHeld = true;
      break;
    default:
      break;
    }
  }
  return std::nullopt;
}

uint64_t Cache::releaseOtherForms(kv::PageForm form) {
  if (!spill_)
    return 0;
  const uint32_t all = std::numeric_limits<uint32_t>::max();
  uint64_t released = 0;
  for (const kv::PageForm other : kv::kAllPageForms)
    if (other != form)
      released += pool_.reclaimEmptyExtents(true, all, other);
  if (!released && form == kv::PageForm::Index && compactExtent(kv::PageForm::Full))
    released = pool_.reclaimEmptyExtents(true, all, kv::PageForm::Full);
  return released;
}

Cache::ReclaimResult Cache::takeReclaim(const Walk &walk, const std::array<uint32_t, kv::kPageForms> &demotions,
                                      uint64_t fillBefore) {
  // Free pages first, as the extent they fill; one that empties the runway
  // kept gives nothing yet, and the next one does.
  for (ReclaimResult released; (released = releaseExtent(walk)).madeProgress;)
    if (released.reclaimedBytes)
      return released;
  // Then the walk's victims while some form is in reach (formsInReach), the
  // leaves that lead to such a form alone, until one is released, the free
  // and landing pages fill one more extent than when the take began
  // (landingFill), a need of pages (Walk::inPlace) has one more page of its
  // form, free or, for a walk that can wait, landing (as Cache::take counts
  // it), or a state goes; otherwise only a state. A leaf it demotes starts
  // the demotions of its chain above it (demoteChainsAbove) until then.
  // Whatever it returns says whether KV went.
  bool evictedKv = false;
  // A state that went frees the window units only it held, whose pages may
  // fill extents, which go with it.
  const auto outcome = [&](ReclaimResult result) {
    result.evictedKv = evictedKv;
    if (result.evictedState)
      for (ReclaimResult released; (released = releaseExtent(walk)).madeProgress;)
        result.reclaimedBytes += released.reclaimedBytes;
    return result;
  };
  const auto index = static_cast<size_t>(walk.form);
  const auto inPlacePages = [&] {
    return pool_.freePageCount(walk.form) + (walk.timing == ReclaimTiming::CanWait ? demotedPages()[index] : 0);
  };
  const uint32_t inPlaceBefore = inPlacePages();
  const auto enough = [&] {
    return landingFill(walk) > fillBefore || (walk.inPlace && inPlacePages() > inPlaceBefore);
  };
  for (;; ++searchVisits_) {
    const std::array<bool, kv::kPageForms> reach = formsInReach(walk, demotions);
    if (std::ranges::none_of(reach, std::identity{}))
      break;
    const size_t writes = writes_.size();
    const ReclaimResult evicted = evictOne(walk, reach);
    if (!evicted.madeProgress || evicted.evictedState)
      return outcome(evicted);
    evictedKv = true;
    demoteChainsAbove(walk, writes, enough);
    if (const ReclaimResult released = releaseExtent(walk); released.reclaimedBytes)
      return outcome(released);
    if (enough())
      return outcome({.madeProgress = true});
  }
  // No form in reach: the walk's states alone, every leaf passed over, a
  // tail's release among them.
  return outcome(evictOne(walk, std::array<bool, kv::kPageForms>{}));
}

uint32_t Cache::reusablePages(ReclaimClass upTo, kv::PageForm form) const {
  const uint32_t unheld = pool_.reusablePages(form);
  if (upTo == ReclaimClass::InUse)
    return unheld;
  return unheld - kv_.keptPages(KvCache::keepBit(KvCache::Keep::Used))[static_cast<size_t>(form)];
}

Cache::ReclaimResult Cache::recycleState(const Walk &walk) {
  // A Written take writes the state its count staged (stagedState), the
  // first the staging buffer takes, which frees at once through the idle
  // buffer: the count and the take name one state. The ledger then peeks
  // again.
  if (const uint64_t staged = stagedState(walk); staged && states_.reclaimable(staged)) {
    const StateEviction eviction = reclaimState(walk, staged);
    if (eviction.evicted || eviction.pending)
      return {.madeProgress = eviction.evicted, .pending = eviction.pending, .evictedState = eviction.evicted};
  }
  return {.pending = returns(walk)};
}

Cache::LeafReclaim Cache::reclaimKvLeaf(const Walk &walk, uint64_t block, ReclaimTiming timing) {
  // No state in RAM sits on the leaf (nextUnit): one went first, in the
  // order every victim goes in, or just before its leaf in a page scan. A
  // state already on disk costs nothing and stays while the leaf has a disk
  // copy of what its pages hold.
  if (kv_.copyHoldsPages(block)) {
    kv_.dropPage(block);
    return LeafReclaim::Started;
  }
  // The leaf is written for a state on it or below it, and disk copies below
  // that no state needs go with it. A tier taking cache writes means a
  // demotion, whose page returns only when the copy lands: the reclaim
  // reached a leaf a copy ahead would have let go at once. A demotion that
  // cannot start (demoteKv), with no slot and nothing in flight, or a spent
  // write budget, lets the leaf go as without a tier, with the disk subtree
  // that needs it: a take never stops at a leaf it can neither write nor drop.
  if (kvNeededByState(block)) {
    if (timing == ReclaimTiming::Immediate && takesCacheWrites())
      return LeafReclaim::Impossible;
    const LeafReclaim demotion = demoteKv(walk, block);
    if (demotion != LeafReclaim::Impossible)
      return demotion;
  }
  if (kv_.hasDiskChildren(block) && !dropDiskSubtree(block))
    return LeafReclaim::Impossible;
  if (states_.contains(block))
    static_cast<void>(releaseState(block, true));
  kv_.erase(block);
  return LeafReclaim::Started;
}

bool Cache::dropDiskSubtree(uint64_t block) {
  // A state's write in flight keeps its own block, not the others: the count
  // reaches a dead leaf's page whatever else is written (Cache::reach).
  const std::vector<uint64_t> subtree = kv_.subtree(block);
  if (subtree.empty() || std::ranges::any_of(subtree, [&](uint64_t below) { return states_.writing(below); }))
    return false;
  for (uint64_t below : subtree) {
    if (states_.contains(below))
      static_cast<void>(releaseState(below, true));
    kv_.erase(below);
  }
  return true;
}

void Cache::dropPoisoned() {
  std::erase_if(poisoned_, [&](uint64_t block) {
    if (!kv_.contains(block))
      return true;
    for (uint64_t below : kv_.subtree(block)) {
      if (states_.contains(below))
        static_cast<void>(releaseState(below, true, false));
      // A poisoned block below may have left with its last child.
      if (kv_.contains(below))
        kv_.erase(below);
    }
    kv_.erasePoisonedLeaf(block);
    return !kv_.contains(block);
  });
}

bool Cache::leadsToReach(uint64_t block, const std::array<bool, kv::kPageForms> &reach) const {
  for (; block; block = kv_.key(block).parent, ++searchVisits_)
    if (reach[static_cast<size_t>(pool_.form(kv_.page(block)))])
      return true;
  return false;
}

std::array<bool, kv::kPageForms> Cache::formsInReach(const Walk &walk,
                                                    const std::array<uint32_t, kv::kPageForms> &demoting) const {
  std::array<bool, kv::kPageForms> reach{};
  for (const kv::PageForm form : kv::kAllPageForms) {
    const auto index = static_cast<size_t>(form);
    const uint32_t reusable = reusablePages(walk.scope.upTo, form);
    reach[index] = walk.reaches(form, reusable, demoting[index], pool_.extentPages()) ||
                   (walk.inPlace && form == walk.form &&
                    reusable > pool_.freePageCount(form) + demotionPages()[index]);
  }
  return reach;
}

Cache::ReclaimResult Cache::releaseExtent(const Walk &walk) {
  if (keepsExtents_)
    return {};
  constexpr std::array kForms = kv::kAllPageForms;
  // A need in place keeps the pages of its form it frees (reach): its
  // attempt takes them free, where an extent released would be allocated
  // again (MemoryLedger's Need).
  const auto releases = [&](kv::PageForm form) {
    return !(walk.inPlace && form == walk.form) && walk.releases(form, pool_.freePageCount(form), pool_.extentPages());
  };
  for (const kv::PageForm form : kForms)
    if (releases(form))
      if (const uint64_t bytes = pool_.reclaimEmptyExtents(walk.keeps(form), 1, form))
        return {true, bytes};
  for (const kv::PageForm form : kForms)
    if (releases(form) && compactExtent(form))
      return {true, pool_.reclaimEmptyExtents(walk.keeps(form), 1, form)};
  return {};
}

bool Cache::compactExtent(std::optional<kv::PageForm> form) {
  const auto start = AwakeClock::now();
  const KvPageMoves moves = pool_.compactExtent(pagesInTransfer(), form);
  if (moves.empty())
    return false;
  followMoves(moves);
  extentCompactMaxMilliseconds_ =
      std::max(extentCompactMaxMilliseconds_, millisecondsSince(start));
  return true;
}

std::vector<uint32_t> Cache::pagesInTransfer() const {
  std::vector<uint32_t> pages;
  pages.reserve((writes_.size() + restores_.size()) * kv_.blockPages());
  for (const Write &write : writes_)
    for (const uint32_t page : kv_.pages(write.block))
      pages.push_back(page);
  for (const auto &[block, _] : restores_)
    for (const uint32_t page : kv_.pages(block))
      pages.push_back(page);
  for (const UnitRead &read : unitReads_)
    pages.insert(pages.end(), read.pages.begin(), read.pages.end());
  return pages;
}

void Cache::followMoves(const KvPageMoves &moves) {
  kv_.followPages(moves);
  for (auto &[_, active] : requests_) {
    const size_t pages = active.pages.size();
    size_t first = pages;
    for (size_t index = 0; index < pages; ++index) {
      uint32_t &page = active.pages[index];
      const uint32_t destination = moves.follow(page);
      if (destination == page)
        continue;
      active.indexPages += pool_.form(destination) == kv::PageForm::Index;
      active.indexPages -= pool_.form(page) == kv::PageForm::Index;
      page = destination;
      first = std::min(first, index);
    }
    // A window page moves on its own, and its table with it.
    for (std::vector<uint32_t> &table : active.windows)
      for (size_t index = 0; index < table.size(); ++index)
        if (const uint32_t destination = moves.follow(table[index]); destination != table[index]) {
          table[index] = destination;
          first = std::min(first, index);
        }
    if (first < pages)
      pagesChanged(active, static_cast<uint32_t>(first));
  }
}

bool Cache::transfersInFlight() const noexcept {
  // The walk of a reclaim that takes all it may: what is in use, no chain
  // kept.
  return transfersInFlight(Walk{.scope = {.upTo = ReclaimClass::InUse}});
}

bool Cache::unitsLanding() const noexcept {
  return std::ranges::any_of(writes_, [&](const Write &write) { return kv_.unitLeaving(write.block); });
}

bool Cache::writesInFlight() const noexcept { return !writes_.empty() || states_.writing(); }

bool Cache::transfersInFlight(const Walk &walk) const noexcept {
  // A write counts by what its landing frees: a page written through or
  // copied ahead returns something only where, under --kv-spill always, it
  // spills once its copy lands, or where the walk then frees its block
  // through the copy.
  return !restores_.empty() || !unitReads_.empty() || writes(WriteClass::Reclaim) || copyAheadReturns(walk) ||
         states_.writing() || spillingWrites() || unitsLanding();
}

bool Cache::returnsInFlight(const Walk &walk, const Shortfall &shortfall) const noexcept {
  if (!restores_.empty() || !unitReads_.empty() || writes(WriteClass::Reclaim) || copyAheadReturns(walk) ||
      states_.writing() || unitsLanding())
    return true;
  // With no demotion in flight, the pages of the form that transfers free
  // are those written through that will spill.
  const uint32_t freed = pendingPages(shortfall.form);
  return freed && shortfall.pages &&
         pool_.freePageCount(shortfall.form) + freed >= shortfall.pages;
}

uint32_t Cache::pendingPages(kv::PageForm form) const noexcept {
  // Only a Full page waits for its copy: an Index page's block has one
  // already, and its page frees at once.
  if (form != kv::PageForm::Full)
    return 0;
  uint32_t pages = spillingWrites();
  for (const Write &write : writes_)
    pages += write.write == WriteClass::Reclaim ? (write.unit ? kv_.unitPages() : kv_.pagesHeld(write.block)) : 0;
  return pages;
}

uint64_t Cache::copyingAheadBytes() const noexcept {
  uint64_t bytes = states_.persistingBytes();
  for (const Write &write : writes_)
    if (write.write == WriteClass::Persist)
      bytes += pool_.bytesPerPage(pool_.form(kv_.page(write.block))) * kv_.pagesHeld(write.block);
  return bytes;
}

uint32_t Cache::writes(WriteClass write) const noexcept {
  return static_cast<uint32_t>(
      std::ranges::count(writes_, write, [](const Write &each) { return each.write; }));
}

bool Cache::copyAheadReturns(const Write &write, const Walk &walk, ReclaimClass upTo) const noexcept {
  // Its block, idle once the copy lands, is in the walk's reach as
  // KvCache::pageReach counts an idle page.
  const KvCache::Keeps stays = KvCache::keepBit(KvCache::Keep::Busy) | keptChains(walk, upTo);
  return write.write != WriteClass::Reclaim && !(kv_.keeps(write.block) & stays) &&
         !(walk.reused && walk.reused->holds(write.block));
}

bool Cache::copyAheadReturns(const Walk &walk) const noexcept {
  return std::ranges::any_of(writes_,
                             [&](const Write &each) { return copyAheadReturns(each, walk, walk.scope.upTo); });
}

} // namespace splash::engine
