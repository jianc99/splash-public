#include "engine/Cache.hpp"

#include <functional>
#include <stdexcept>
#include <utility>

namespace splash::engine {

// Spilling: commitments of quota, write-through of Spill requests' pages,
// and their moves to the index form as a claim releases them, or under
// --kv-spill always once their copies landed.

uint32_t Cache::spillingWrites() const noexcept {
  // Under --kv-spill always a page a Spill request holds frees once its
  // copy lands, written through or copied ahead, when it may spill then and
  // an Index page is there to take its index.
  if (!spill_)
    return 0;
  const auto spillable = std::ranges::count_if(writes_, [&](const Write &write) { return spillsOnLanding(write); });
  return std::min(static_cast<uint32_t>(spillable), pool_.freePageCount(kv::PageForm::Index));
}

bool Cache::spillsOnLanding(const Write &write) const {
  // pendingPages counts every demotion already (writes(Reclaim)).
  return spill_->always && write.write != WriteClass::Reclaim &&
         spillEligibility(write.block) == Eligibility::Eligible;
}

uint64_t Cache::spillRoom() const noexcept {
  if (!spill_)
    return 0;
  const uint64_t active = heldSlotBytes() + diskBudget_->committedBytes();
  const uint64_t limit = diskBudget_->activeLimitBytes();
  return limit > active ? limit - active : 0;
}

bool Cache::commitSpill(uint64_t requestId, uint32_t pages, const ChainCopies &copies) {
  Request &active = request(requestId);
  if (active.mode != KvMode::Spill)
    throw std::logic_error("only a Spill request commits quota");
  if (!commit(active, pages, copies.unheld))
    return false;
  active.committedCopies = copies.copied;
  return true;
}

bool Cache::convertToSpill(uint64_t requestId, uint32_t pages) {
  Request &active = request(requestId);
  if (!spill_ || active.mode == KvMode::Spill || spillGate() != SpillGate::Open ||
      !commit(active, pages))
    return false;
  active.mode = KvMode::Spill;
  active.spillOrder = ++spillSequence_;
  oweCopies(active, active.cachedBlocks);
  // The blocks it shares with Spill requests may spill now, and its own
  // writes start at once: its claim releases its blocks whose copies landed
  // before, as a chain it restored or the copies written ahead have them,
  // at once, and its retries what lands.
  rescanSpills();
  static_cast<void>(writeThrough());
  return true;
}

bool Cache::takesQuota(uint64_t block) const { return kv_.kvCopied(block) && !kv_.held(block); }

bool Cache::holdsCopy(const Request &active, uint32_t index) const {
  const uint64_t block = active.cachedBlocks[index];
  return kv_.page(block) == active.pages[index] && kv_.kvCopied(block);
}

bool Cache::restoreTakesQuota(std::span<const uint64_t> chain) const {
  if (!spill_)
    return false;
  for (const uint64_t block : chain)
    if (takesQuota(block))
      return true;
  return false;
}

bool Cache::holdsActiveKvQuota(uint64_t requestId) const {
  const auto found = requests_.find(requestId);
  return found != requests_.end() && (found->second.committedPages || found->second.heldCopies);
}

Cache::ChainCopies Cache::chainCopies(uint64_t block) const {
  ChainCopies copies{};
  if (!block)
    return copies;
  for (const uint64_t id : kv_.chain(block).blocks) {
    copies.copied += kv_.kvCopied(id);
    copies.unheld += takesQuota(id);
  }
  return copies;
}

uint32_t Cache::diskOnlyTokens(uint64_t block) const {
  if (!block)
    return 0;
  const KvCache::Chain chain = kv_.chain(block);
  return static_cast<uint32_t>(std::ranges::count_if(chain.pages, [&](uint32_t page) {
           return page == KvCache::noPage || pool_.form(page) == kv::PageForm::Index;
         })) * KvCache::pageTokens;
}

bool Cache::commit(Request &active, uint32_t pages, uint32_t unheld) {
  if ((pages || unheld) && !diskBudget_->commit(uint64_t{pages} * spillSlotBytes(),
                                    heldSlotBytes() + uint64_t{unheld} * spillSlotBytes()))
    return false;
  active.committedPages += pages;
  return true;
}

void Cache::recommit(Request &active) {
  if (!commit(active, 1))
    ++spilled_.revokedCommitments;
}

void Cache::returnCommitment(Request &active, uint32_t pages) noexcept {
  pages = std::min(pages, active.committedPages);
  if (!pages)
    return;
  active.committedPages -= pages;
  diskBudget_->uncommit(uint64_t{pages} * spillSlotBytes());
}

void Cache::oweCopies(Request &active, std::span<const uint64_t> blocks) {
  for (uint64_t block : blocks)
    if (!kv_.kvCopied(block))
      active.owedCopies.push_back(block);
}

uint32_t Cache::writeThrough() {
  uint32_t started = 0;
  if (!spill_ || !kvTierWritable())
    return started;
  // After a write found the volume full, until the volume, measured again,
  // leaves the copies of the KV requests hold room for another slot. A write
  // draws its request's commitment, or commits its slot, within the active
  // limit, and gives up cached copies for it (acquireDiskSlot), which a
  // size's quota lets fill all of that room.
  if (writeThroughPaused_) {
    if (heldSlotBytes() + spillSlotBytes() > diskBudget_->activeLimitBytes())
      return started;
    writeThroughPaused_ = false;
  }
  // The requests that began to spill first write first.
  std::vector<Request *> spilling;
  for (auto &[_, active] : requests_)
    if (active.mode == KvMode::Spill && !active.owedCopies.empty())
      spilling.push_back(&active);
  std::sort(spilling.begin(), spilling.end(),
            [](const Request *left, const Request *right) { return left->spillOrder < right->spillOrder; });
  for (Request *active : spilling)
    if (!writeThrough(*active, started))
      break;
  return started;
}

bool Cache::writeThrough(Request &active, uint32_t &started) {
  while (!active.owedCopies.empty()) {
    const uint64_t block = active.owedCopies.front();
    // Another request's write, or a restore, gave it a copy meanwhile, or
    // its restore failed and its page holds nothing to write.
    if (kv_.kvCopied(block) || !kv_.matchable(block)) {
      active.owedCopies.pop_front();
      returnCommitment(active, 1);
      continue;
    }
    if (!tier_->canDemote(WriteClass::Spill))
      return false;
    // Past its commitment, as when its output outgrows the projection, a
    // page commits its slot itself: the copy of a block a request holds is
    // active KV, within the active limit beside what other requests
    // committed. Short of that room its page stays Full, and theirs are
    // still written.
    if (!active.committedPages && !commit(active, 1))
      return true;
    // A slot gives up cached copies, never the only copy of a state in use;
    // without one the volume holds no more active KV, for any request.
    std::shared_ptr<KvDiskSlot> slot =
        acquireDiskSlot(parts_, model::DiskBudget::Draw::Commitment, false);
    if (!slot)
      return false;
    --active.committedPages;
    auto transfer = tier_->demote(kv_.pages(block), slot, parts_, WriteClass::Spill, completionNotifier_);
    if (!transfer) {
      // A file that stopped taking writes took none: the slot goes back,
      // and the commitment it drew is the request's again.
      slot.reset();
      recommit(active);
      return false;
    }
    labelKv(block, slot, parts_);
    kv_.setSlot(block, std::move(slot));
    kv_.setTransfer(block, KvCache::Transfer::Draining);
    writes_.push_back({block, WriteClass::Spill, std::move(transfer), parts_});
    active.owedCopies.pop_front();
    ++started;
  }
  return true;
}

Cache::Eligibility Cache::spillEligibility(uint64_t block, const ReleaseRule &rule) const {
  const uint32_t index = kv_.chainLength(block) - 1;
  if (index < spill_->densePages)
    return Eligibility::KeptFull;
  bool held = false;
  for (const auto &[id, holder] : requests_) {
    if (holder.cachedBlocks.size() <= index || holder.cachedBlocks[index] != block)
      continue;
    if (holder.mode != KvMode::Spill)
      return Eligibility::KeptFull;
    if (index + spill_->windowPages >= holder.cachedBlocks.size() || (rule.takesFrom && !rule.takesFrom(id)))
      return Eligibility::Later;
    held = true;
  }
  // Nothing frees a page no request holds: it stays a cached Full page.
  if (!held)
    return Eligibility::KeptFull;
  return index < rule.kept.size() && rule.kept[index] == block ? Eligibility::Later : Eligibility::Eligible;
}

void Cache::rescanSpills() noexcept {
  for (auto &[_, active] : requests_)
    active.spillScan = 0;
}

TokenAdmission Cache::spillWritten(SpilledExtents extents, const std::function<void(uint64_t)> &funds) {
  if (!spill_)
    return {};
  // Under --kv-spill always the pages whose copies landed move now.
  // Otherwise a lane's pages stay Full until a claim releases them
  // (releasePages), and only the runway refills.
  return moveLandedPages([this] { return spill_->always ? landedPages() : std::vector<uint32_t>{}; }, extents,
                         funds);
}

void Cache::forReleasable(const Request &active, const ReleaseRule &rule, const ReleaseCount &count,
                          const std::function<bool(uint32_t, uint64_t, bool)> &each) const {
  if (!spill_ || active.mode != KvMode::Spill)
    return;
  const auto blocks = static_cast<uint32_t>(active.cachedBlocks.size());
  const uint32_t end = blocks > spill_->windowPages ? blocks - spill_->windowPages : 0;
  // A copy owed lands only while the SSD cache writes Spill requests'
  // copies: with none in flight the tier's share, the quota or the volume
  // holds it back.
  const bool writing = writes(WriteClass::Spill) != 0;
  for (uint32_t index = std::max(active.spillScan, spill_->densePages); index < end; ++index) {
    const uint32_t page = active.pages[index];
    const uint64_t block = active.cachedBlocks[index];
    if (pool_.form(page) != kv::PageForm::Full || kv_.page(block) != page || count.blocks.contains(block) ||
        spillEligibility(block, rule) != Eligibility::Eligible)
      continue;
    const KvCache::Transfer transfer = kv_.transfer(block);
    const bool clean = kv_.kvCopied(block) && transfer == KvCache::Transfer::None;
    if (!clean && transfer != KvCache::Transfer::Draining && !(writing && transfer == KvCache::Transfer::None))
      continue;
    if (!each(index, block, clean))
      return;
  }
}

std::vector<uint64_t> Cache::holdersAt(uint32_t index, uint64_t block) const {
  std::vector<uint64_t> holders;
  for (const auto &[id, holder] : requests_)
    if (holder.cachedBlocks.size() > index && holder.cachedBlocks[index] == block)
      holders.push_back(id);
  return holders;
}

Cache::ReleasablePages Cache::releasablePages(uint64_t requestId, const ReleaseRule &rule,
                                              const ReleaseCount &count) const {
  ReleasablePages result;
  forReleasable(request(requestId), rule, count, [&](uint32_t index, uint64_t block, bool clean) {
    if (!result.clean && !result.landing)
      for (const uint64_t holder : holdersAt(index, block))
        if (!count.holders.contains(holder))
          result.holders.push_back(holder);
    ++(clean ? result.clean : result.landing);
    return true;
  });
  return result;
}

void Cache::countRelease(uint64_t requestId, const ReleaseMoves &moves, bool landing, const ReleaseRule &rule,
                         ReleaseCount &count) const {
  uint32_t counted = 0;
  forReleasable(request(requestId), rule, count, [&](uint32_t index, uint64_t block, bool clean) {
    if (counted == moves.pages)
      return false;
    if (!clean && !landing)
      return true;
    if (!counted++)
      for (const uint64_t holder : holdersAt(index, block))
        count.holders.insert(holder);
    count.blocks.insert(block);
    return true;
  });
  // The pages its moves free lie beside the next release's moves.
  count.beside += moves.pages;
  count.extents += moves.extents;
}

uint32_t Cache::releaseBeside(const VictimQuery &query) const {
  constexpr kv::PageForm full = kv::PageForm::Full;
  if (!spill_ || spill_->always)
    return 0;
  const uint32_t extent = pool_.extentPages();
  const uint32_t empty = pool_.emptyExtents(full) * extent;
  const uint32_t reusable = pool_.reusablePages(full);
  if (reusable - std::min(reusable, empty) >= extent)
    return 0;
  const uint32_t free = pool_.freePageCount(full);
  const uint32_t scattered = free - std::min(free, empty);
  return scattered - std::min(scattered, walkFor(query).keptPages[static_cast<size_t>(full)]);
}

Cache::ReleaseMoves Cache::releaseMoves(uint32_t pages, bool landing, const ReleaseCount &count) const {
  const uint32_t extent = pool_.extentPages();
  // The extents they complete beside the free pages, as reclaims and landings
  // count them; no Full runway stays (SpilledExtents::Released).
  uint32_t extents = completedExtents(count.beside, pages, extent, false);
  if (!landing) {
    const uint32_t unpinned = pool_.unfixedExtents(pagesInTransfer(), kv::PageForm::Full);
    extents = std::min(extents, unpinned - std::min(unpinned, count.extents));
  }
  const uint32_t moves = std::min(pages, extents * extent);
  const uint32_t firstRunway = std::min(moves, pool_.freePageCount(kv::PageForm::Index));
  if (!moves || firstRunway + pool_.freePageCount(kv::PageForm::Full) < extent)
    return {};
  return {.pages = moves, .extents = extents};
}

uint32_t Cache::inPlaceIndexPages(uint32_t pages) const noexcept {
  const uint64_t besideRunway = uint64_t{pages} + pool_.extentPages();
  return pages && pool_.freePageCount(kv::PageForm::Index) >= besideRunway ? static_cast<uint32_t>(besideRunway) : 0;
}

uint32_t Cache::inPlaceMoves(uint32_t pages, uint32_t clean) const {
  const uint32_t extent = pool_.extentPages();
  if (!pages || pages > clean)
    return 0;
  if (inPlaceIndexPages(pages))
    return pages;
  return clean - pages >= extent && releaseMoves(extent, false).pages ? pages + extent : 0;
}

uint32_t Cache::releasePages(uint64_t requestId, uint32_t pages, bool inPlace, const ReleaseRule &rule,
                             const std::function<void(uint64_t)> &funds, uint32_t beside) {
  Request &active = request(requestId);
  if (!spill_ || active.mode != KvMode::Spill || !pages)
    return 0;
  // A need of bytes takes whole extents, which only the Full pages left
  // gathered in the fewest extents leave (SpilledExtents::Released), and
  // only those compaction can empty, whose bytes pay for the next runway:
  // past them the moves would cost the lane the reads of its blocks and
  // free nothing (releaseMoves). In place an extent more leaves so, past
  // the claim's pages (inPlaceMoves); alone they move only into the free
  // Index pages its reclaims kept (walkFor), gathering nothing it takes.
  const auto found =
      static_cast<uint32_t>(landedPages(active, pages + (inPlace ? pool_.extentPages() : 0), rule).size());
  const uint32_t wanted =
      inPlace ? inPlaceMoves(pages, found) : releaseMoves(found, false, {.beside = beside}).pages;
  if (!wanted)
    return 0;
  const uint32_t claimed = inPlace ? pool_.freePageCount(kv::PageForm::Full) + pages : 0;
  const uint64_t moves = spilled_.spillMoves;
  const uint64_t before = pool_.allocatedBytes();
  static_cast<void>(moveLandedPages(
      [&] { return landedPages(active, wanted - static_cast<uint32_t>(spilled_.spillMoves - moves), rule); },
      inPlace && wanted == pages ? std::nullopt : std::optional(SpilledExtents::Released), funds, claimed));
  const auto moved = static_cast<uint32_t>(spilled_.spillMoves - moves);
  // A release counts where it freed what it was for: Full pages in place,
  // or bytes.
  if (moved && (inPlace || pool_.allocatedBytes() < before)) {
    ++spilled_.releases;
    spilled_.releasedPages += moved;
  }
  return moved;
}

std::vector<uint32_t> Cache::landedPages() {
  std::vector<uint32_t> pages;
  for (auto &[_, active] : requests_)
    if (active.mode == KvMode::Spill) {
      const std::vector<uint32_t> landed = landedPages(active, std::numeric_limits<uint32_t>::max(), {});
      pages.insert(pages.end(), landed.begin(), landed.end());
    }
  // Requests on one prefix find its pages each.
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  return pages;
}

std::vector<uint32_t> Cache::landedPages(Request &active, uint32_t most, const ReleaseRule &rule) {
  std::vector<uint32_t> pages;
  const auto blocks = static_cast<uint32_t>(active.cachedBlocks.size());
  const uint32_t end = blocks > spill_->windowPages ? blocks - spill_->windowPages : 0;
  // The scan's mark passes what is spilled or kept Full, and stops at the
  // first page that may spill later. A page waits for its own copy to
  // land: one being written, or whose block has none of its own, as a
  // block recomputed over another conversation's copy (KvCache::insert)
  // until its rewrite lands. The pages past it whose copies landed, as a
  // chain's persisted points have them, are those a release, or under
  // --kv-spill always the landing, moves.
  bool settled = true;
  for (uint32_t index = std::max(active.spillScan, spill_->densePages); index < end && pages.size() < most;
       ++index) {
    const uint32_t page = active.pages[index];
    const uint64_t block = active.cachedBlocks[index];
    // A writer that kept a page of its own beside its block's restore
    // keeps it Full.
    Eligibility eligibility = Eligibility::KeptFull;
    if (pool_.form(page) == kv::PageForm::Full && kv_.page(block) == page)
      eligibility = kv_.kvCopied(block) && kv_.transfer(block) == KvCache::Transfer::None
                        ? spillEligibility(block, rule)
                        : Eligibility::Later;
    if (eligibility == Eligibility::Eligible)
      pages.push_back(page);
    settled = settled && eligibility == Eligibility::KeptFull;
    if (settled)
      active.spillScan = index + 1;
  }
  return pages;
}

TokenAdmission Cache::moveLandedPages(const std::function<std::vector<uint32_t>()> &landed,
                                      std::optional<SpilledExtents> extents,
                                      const std::function<void(uint64_t)> &funds, uint32_t claimed) {
  // Free Index pages take the landed pages first, the runway's among them,
  // so a spill never waits for an allocation; without `extents` the rest
  // stays Full. With them the pages move a runway at a time: the Full
  // extents each runway's moves empty leave as `extents` says (released,
  // the Full pages left first gather in the fewest extents), past the
  // `claimed` Full pages a claim takes in place, and their bytes pay for the
  // Index extent the runway refills with next (`funds`): where they cover
  // it, it passes the engine's limit and the host, under critical pressure
  // too, since on Qwen3.8-Flash-Next a Full extent returns 17 times an Index
  // one's bytes. The pages that wait are
  // found again for each runway, since gathering moves them. The runway then
  // stands for the next spill, at the memory wall too, where a lane's
  // release moves its pages through it.
  for (std::vector<uint32_t> pages = landed();; pages = landed()) {
    const size_t count = std::min<size_t>(pages.size(), pool_.freePageCount(kv::PageForm::Index));
    if (count) {
      followMoves(pool_.movePages(std::span<const uint32_t>(pages).first(count), kv::PageForm::Index).moves);
      spilled_.spillMoves += count;
    }
    if (!extents)
      return {};
    if (!pages.empty()) {
      if (*extents == SpilledExtents::Released)
        while (compactExtent(kv::PageForm::Full)) {
        }
      // The pages that wait free theirs too.
      const uint64_t freeing = uint64_t{pool_.freePageCount(kv::PageForm::Full)} + pages.size() - count;
      const auto past = static_cast<uint32_t>(freeing > claimed ? (freeing - claimed) / pool_.extentPages() : 0);
      const uint64_t released =
          pool_.reclaimEmptyExtents(*extents == SpilledExtents::KeepRunway, past, kv::PageForm::Full);
      if (released && funds)
        funds(released);
    }
    const bool waiting = count < pages.size();
    const uint32_t free = pool_.freePageCount(kv::PageForm::Index);
    if (!waiting && free >= pool_.extentPages())
      return {};
    if (const metal::AllocationResult runway = pool_.fillRunway(kv::PageForm::Index); !runway)
      return {TokenAdmissionFailure::Denied,
              waiting ? static_cast<uint32_t>(pages.size() - count) : pool_.extentPages() - free, free,
              runway.failure, kv::PageForm::Index};
  }
}

bool Cache::owesCopies(uint64_t requestId) const { return !request(requestId).owedCopies.empty(); }

uint32_t Cache::indexPages(uint64_t requestId) const { return request(requestId).indexPages; }

bool Cache::holdsIndexPages(uint64_t requestId) const { return indexPages(requestId) != 0; }

bool Cache::restoresIndexPages(std::span<const uint64_t> chain) const {
  if (!spill_)
    return false;
  for (uint32_t position = 0; position < chain.size(); ++position) {
    const uint32_t page = kv_.page(chain[position]);
    if (page == KvCache::noPage ? position >= spill_->densePages : pool_.form(page) == kv::PageForm::Index)
      return true;
  }
  return false;
}

void Cache::poisonCopy(uint64_t block) {
  // Lanes that read it in one command report it each.
  if (!kv_.matchable(block))
    return;
  // As a failed restore does: nothing below it matches any more.
  states_.invalidate(block);
  kv_.poison(block);
  poisoned_.push_back(block);
  dropPoisoned();
}

KvSpillSnapshot Cache::spillSnapshot() const {
  KvSpillSnapshot result = spilled_;
  result.spilledPages = kv_.indexBlocks();
  result.writeThroughInFlight = writes(WriteClass::Spill);
  result.writeThroughPaused = writeThroughPaused_;
  result.rewrites = kv_.rewrites();
  result.restore = restoreLatency_.snapshot();
  if (spill_) {
    result.spilledBytes = uint64_t{result.spilledPages} * spillSlotBytes();
    result.activeLimitBytes = diskBudget_->activeLimitBytes();
    result.heldBytes = heldSlotBytes();
    result.committedBytes = diskBudget_->committedBytes();
  }
  return result;
}

} // namespace splash::engine
