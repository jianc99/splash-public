#include "engine/Cache.hpp"

#include "engine/DiskLabels.hpp"

#include <algorithm>
#include <array>
#include <compare>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <vector>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace splash::engine {
namespace {

// The spans that can still overlap the block at blockBegin or a later one:
// sorted and disjoint, a span that ends before a block ends before every
// later block too.
std::span<const ImageSpan> spansFrom(std::span<const ImageSpan> images, uint64_t blockBegin) {
  const auto ended = [&](const ImageSpan &span) { return span.end() <= blockBegin; };
  return {std::partition_point(images.begin(), images.end(), ended), images.end()};
}

} // namespace

Cache::Cache(KvPool &pool, KvTier *kvTier, std::shared_ptr<model::DiskBudget> diskBudget,
             std::optional<CacheSpillPolicy> spill, std::optional<CacheWindowPolicy> window)
    : pool_(pool), tier_(kvTier), parts_(kvTier ? kvTier->components() : 0), spill_(spill),
      persistent_(kvTier && kvTier->persistent()),
      window_(window), diskBudget_(std::move(diskBudget)),
      kv_(pool, recency_, spill.has_value(), persistent_, window ? window->windowPages : 0,
          window ? window->unitPages : 0),
      states_(kv_, recency_, [this](uint64_t block, bool inUse, bool ahead, uint64_t pointsBefore) {
                // A state's write has its point's worth (writeWorth), as of
                // its last use.
                return freeDiskSpace(inUse, false, ahead, {.rank = writeWorth(block).rank, .lastUse = pointsBefore});
              },
              persistent_) {
  // Spilled K/V lives in the tier's copies, within its quota.
  if (spill_ && (!tier_ || !diskBudget_))
    throw std::invalid_argument("a cache whose requests spill needs a disk tier and its quota");
  // A spillable layout's slots hold block records of every layer, and a
  // spilled page no layer's K/V (kv::SlotFormat).
  if (window_ && (!window_->windowPages || spill_))
    throw std::invalid_argument("a windowed cache keeps a window of pages, and its requests do not spill");
  // A block's copy has a part for its base unit, and one for its window
  // unit where it has one.
  if (tier_ && parts_ != (kv::componentBit(kv::Component::Base) |
                          (window_ && window_->unitPages ? kv::componentBit(kv::Component::Window) : 0)))
    throw std::invalid_argument("a KV tier's components are not those of the cache's blocks");
  // A copy that lands, leaves or turns out another command's changes the
  // copies each request holding its block on that page counts
  // (Request::heldCopies). A block sits at its depth in each holder's chain;
  // a request's page and its block's move together (followMoves).
  if (spill_)
    kv_.onCopyChanged([this](uint64_t block, uint32_t depth, uint32_t page, bool copied) {
      for (auto &[_, holder] : requests_)
        if (depth <= holder.cachedBlocks.size() && holder.cachedBlocks[depth - 1] == block &&
            holder.pages[depth - 1] == page)
          copied ? ++holder.heldCopies : --holder.heldCopies;
    });
}

CacheAdoption Cache::adopt(std::vector<PersistedKv> blocks, std::vector<PersistedState> states) {
  if (!persistent_)
    throw std::logic_error("a cache takes back copies only from a persistent tier");
  if (!requests_.empty() || kv_.diskBlocks() || states_.snapshot().entries)
    throw std::logic_error("a cache takes back copies only before anything else is in it");
  CacheAdoption result;
  // Every block's label by id, from its base part's record, with its window
  // part's where copies have two. A parent's id is lower than its
  // children's, so a chain resolves in id order and a cycle cannot form.
  struct Recorded final {
    KvBlockLabel label;
    size_t index = 0;
    std::optional<size_t> window;
    // The copy's serial, which a part added later carries.
    uint64_t serial = 0;
    // Tokens up to and including the block; zero while its chain is broken.
    uint32_t tokens = 0;
    bool needed = false;
  };
  std::map<uint64_t, Recorded> recorded;
  // New ids and copy serials continue after every one a record names,
  // taken back or not: a record whose clearing a crash lost must never name
  // a block or a copy of this process.
  uint64_t highestId = 0;
  const bool paired = parts_ != kv::componentBit(kv::Component::Base);
  // A copy's window part by its block's id, identity and the copy's serial,
  // which pair it with its base part whatever else their labels hold.
  using PartKey = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>;
  const auto partKey = [](const KvSlotLabel &label) {
    return PartKey{label.block.id, label.block.identityLo, label.block.identityHi, label.copy};
  };
  std::map<PartKey, size_t> windows;
  std::vector<std::pair<KvSlotLabel, size_t>> bases;
  for (size_t index = 0; index < blocks.size(); ++index) {
    const auto label = decodeKvSlotLabel(blocks[index].label, paired);
    if (label) {
      highestId = std::max(highestId, label->block.id);
      copySerial_ = std::max(copySerial_, label->copy);
    }
    if (!label || !label->block.id || label->block.parent >= label->block.id ||
        !(parts_ & kv::componentBit(blocks[index].part)))
      ++result.dropped;
    else if (blocks[index].part == kv::Component::Base)
      bases.emplace_back(*label, index);
    else if (!windows.emplace(partKey(*label), index).second)
      ++result.dropped;
  }
  // A copy holds what its block held: its base part, and its window part
  // where it held its unit, paired with the base part. A window part alone
  // is what a crash before its base part landed leaves: no copy.
  for (const auto &[label, index] : bases) {
    std::optional<size_t> window;
    if (paired) {
      const auto found = windows.find(partKey(label));
      if (found != windows.end()) {
        window = found->second;
        windows.erase(found);
      }
    }
    if (!recorded.emplace(label.block.id, Recorded{label.block, index, window, label.copy}).second)
      ++result.dropped;
  }
  result.dropped += static_cast<uint32_t>(windows.size());
  for (auto &[id, block] : recorded) {
    if (!block.label.parent) {
      block.tokens = KvCache::pageTokens;
    } else if (auto parent = recorded.find(block.label.parent);
               parent != recorded.end() && parent->second.tokens) {
      block.tokens = parent->second.tokens + KvCache::pageTokens;
    }
  }
  // A state comes back with its whole chain, and the window parts of its
  // tail, which a resume reads; a block only for a state.
  const auto tailWhole = [&](std::map<uint64_t, Recorded>::const_iterator block) {
    for (uint32_t index = 0; window_ && block != recorded.end() && index < window_->windowPages;
         ++index, block = recorded.find(block->second.label.parent))
      if (paired && !block->second.window)
        return false;
    return true;
  };
  std::vector<std::pair<StateLabel, size_t>> kept;
  for (size_t index = 0; index < states.size(); ++index) {
    const auto label = decodeLabel<StateLabel>(states[index].label);
    if (label)
      highestId = std::max(highestId, label->block);
    const auto block = label ? recorded.find(label->block) : recorded.end();
    if (block == recorded.end() || !block->second.tokens ||
        block->second.tokens != label->tokens || !tailWhole(block)) {
      ++result.dropped;
      continue;
    }
    kept.emplace_back(*label, index);
    for (auto above = block; above != recorded.end() && !above->second.needed;
         above = recorded.find(above->second.label.parent))
      above->second.needed = true;
  }
  // A record its file refuses, or whose key another block took, stays
  // behind like a damaged one, and so does everything below it.
  uint64_t lastUsed = 0;
  std::unordered_set<uint64_t> adopted;
  for (auto &[id, block] : recorded) {
    std::shared_ptr<KvDiskSlot> slot;
    if (block.needed && (!block.label.parent || adopted.contains(block.label.parent))) {
      try {
        slot = blocks[block.index].adopt(nullptr);
        if (block.window)
          slot = blocks[*block.window].adopt(std::move(slot));
      } catch (const std::invalid_argument &) {
        slot.reset();
      }
    }
    if (!slot || !kv_.adoptDiskBlock(id, block.label.parent, block.label.tokens,
                                     {block.label.identityLo, block.label.identityHi},
                                     std::move(slot), block.label.lastUsed)) {
      ++result.dropped;
      continue;
    }
    kv_.setCopySerial(id, block.serial);
    adopted.insert(id);
    lastUsed = std::max(lastUsed, block.label.lastUsed);
  }
  // A block holds one state; a second record for it is a stale one.
  std::unordered_set<uint64_t> stated;
  for (const auto &[label, index] : kept) {
    std::shared_ptr<const CompositeState> state;
    if (adopted.contains(label.block) && stated.insert(label.block).second) {
      try {
        state = states[index].adopt(label.tokens);
      } catch (const std::invalid_argument &) {
      }
    }
    if (!state) {
      ++result.dropped;
      continue;
    }
    states_.adoptDisk(label.block, std::move(state), label.lastUsed, label.checkpoint != 0);
    lastUsed = std::max(lastUsed, label.lastUsed);
  }
  // A window part only a point not taken back needed goes.
  for (std::optional<CacheEvictionCandidate> part; (part = unneededWindow());) {
    tier_->giveUp(kv_.slot(part->id), kv::componentBit(kv::Component::Window));
    kv_.partGivenUp(part->id);
    ++result.dropped;
  }
  recency_.continueAfter(lastUsed);
  kv_.continueIdsAfter(highestId);
  // A lower limit than the earlier process had takes the oldest copies.
  result.dropped += fitDiskLimit();
  const StateCacheSnapshot held = states_.snapshot();
  result.states = held.entries;
  result.blocks = kv_.diskBlocks();
  result.bytes = held.diskBytes + kv_.diskBytes();
  adoption_ = result;
  return result;
}

void Cache::beginRequest(uint64_t requestId, KvMode mode) {
  if (!requestId)
    throw std::invalid_argument("invalid request id");
  if (mode == KvMode::Spill && !spill_)
    throw std::logic_error("only a cache with a spill policy takes requests that spill");
  auto [entry, inserted] = requests_.emplace(requestId, Request{});
  if (!inserted)
    throw std::invalid_argument("duplicate request id");
  entry->second.windows.resize(kv_.blockPages() - 1);
  entry->second.mode = mode;
  if (mode == KvMode::Spill)
    entry->second.spillOrder = ++spillSequence_;
}

void Cache::endRequest(uint64_t requestId) {
  auto found = requests_.find(requestId);
  if (found == requests_.end())
    return;
  Request &active = found->second;
  // Its last cut's copies go before its pages: a block nothing holds then
  // may leave with its copy.
  active.sources.reset();
  returnCommitment(active, active.committedPages);
  for (uint32_t page : active.pages)
    kv_.unholdPage(page);
  for (const std::vector<uint32_t> &table : active.windows)
    for (const uint32_t page : table)
      if (page != KvCache::noPage)
        pool_.releasePage(page, false);
  if (!active.cachedBlocks.empty()) {
    kv_.releaseActive(active.cachedBlocks.back());
    // Its chain's end ends no search any more (superseded).
    kv_.historyChanged(active.cachedBlocks.back());
  }
  if (active.pendingRestores) {
    for (auto &[_, restore] : restores_)
      std::erase(restore.waiters, requestId);
    // A read no one waits for that has not started holds no IO: its pages go.
    std::erase_if(unitReads_, [&](UnitRead &read) {
      std::erase(read.waiters, requestId);
      if (read.transfer || !read.waiters.empty())
        return false;
      for (const uint32_t page : std::span(read.pages).subspan(1))
        pool_.releasePage(page, false);
      return true;
    });
    // Unsubmitted reads have no IO to drain. Return their pages leaf first;
    // shared restores and already submitted transfers retain their ownership.
    // So does a block another request published a state in RAM on meanwhile:
    // a state in RAM sits on resident KV, so its read goes on.
    for (auto block = active.cachedBlocks.rbegin(); block != active.cachedBlocks.rend(); ++block) {
      const auto restore = restores_.find(*block);
      if (restore != restores_.end() && !restore->second.transfer &&
          restore->second.waiters.empty() && !states_.stateResident(*block) &&
          kv_.abandonRestore(*block))
        restores_.erase(restore);
    }
  }
  const bool keptFull = active.mode == KvMode::Resident;
  requests_.erase(found);
  // The Full pages it kept from spilling may spill now.
  if (spill_ && keptFull)
    rescanSpills();
  dropPoisoned();
}

size_t Cache::extendMatch(std::vector<uint64_t> &blocks, std::span<const uint32_t> prompt,
                          PromptIdentity identity) const {
  if (prompt.empty())
    return 0;
  // Leave one real input token to regenerate request-specific anchor logits.
  const size_t maximumBlocks = (prompt.size() - 1) / KvCache::pageTokens;
  blocks.reserve(maximumBlocks);
  size_t hashed = 0;
  for (size_t index = blocks.size(); index < maximumBlocks; ++index) {
    const size_t begin = index * KvCache::pageTokens;
    const uint64_t parent = blocks.empty() ? 0 : blocks.back();
    identity.images = spansFrom(identity.images, begin);
    ++hashed;
    auto match = kv_.find(parent, prompt.subspan(begin, KvCache::pageTokens),
                          blockIdentity(begin, KvCache::pageTokens, identity.images, identity.salt));
    if (!match)
      break;
    blocks.push_back(match->id);
  }
  return hashed;
}

uint32_t Cache::stateTokens(std::span<const uint64_t> blocks) const {
  for (size_t i = blocks.size(); i > 0; --i) {
    if (states_.contains(blocks[i - 1]))
      return static_cast<uint32_t>(i * KvCache::pageTokens);
  }
  return 0;
}

std::span<const uint64_t> CacheProbe::restoredChain() const noexcept {
  return matchableChain(std::span<const uint64_t>(blocks_).first(cachedTokens_ / KvCache::pageTokens));
}

std::span<const uint64_t> CacheProbe::matchableChain(std::span<const uint64_t> chain) const noexcept {
  if (kvGeneration_ == owner_->kv_.generation())
    return chain;
  const auto end = std::ranges::find_if(chain, [&](uint64_t block) { return !owner_->kv_.matchable(block); });
  return chain.first(static_cast<size_t>(end - chain.begin()));
}

CacheProbe Cache::probe(std::span<const uint32_t> prompt, PromptIdentity identity) {
  CacheProbe result;
  result.owner_ = this;
  result.kvGeneration_ = kv_.generation();
  lookup_.probeHashedBlocks += extendMatch(result.blocks_, prompt, identity);
  result.cachedTokens_ = stateTokens(result.blocks_);
  return result;
}

void Cache::refresh(CacheProbe &probe, std::span<const uint32_t> prompt,
                    PromptIdentity identity) {
  if (probe.owner_ != this)
    throw std::logic_error("a scheduling probe belongs to another cache");
  if (probe.kvGeneration_ != kv_.generation()) {
    // See KvCache's generation.
    probe.blocks_.resize(probe.matchableChain(probe.blocks_).size());
    lookup_.probeHashedBlocks += extendMatch(probe.blocks_, prompt, identity);
    probe.kvGeneration_ = kv_.generation();
  }
  // States come and go without a change of the KV graph.
  probe.cachedTokens_ = stateTokens(probe.blocks_);
}

CacheLookup Cache::lookup(std::span<const uint32_t> prompt,
                          PromptIdentity identity,
                          const CacheProbe *probe) {
  CacheLookup result;
  std::vector<uint64_t> fallback;
  std::span<const uint64_t> blocks;
  if (probe && probe->owner_ == this && probe->kvGeneration_ == kv_.generation()) {
    blocks = probe->blocks_;
  } else {
    extendMatch(fallback, prompt, identity);
    blocks = fallback;
  }
  if (!blocks.empty()) {
    kv_.touch(blocks.back());
    // A chain with a disk suffix keeps its resident boundary as warm as its
    // tip: a restore adopts the disk blocks below it.
    const auto resident =
        std::find_if(blocks.rbegin(), blocks.rend(), [&](uint64_t block) {
          return kv_.page(block) != KvCache::noPage;
        });
    if (resident != blocks.rbegin() && resident != blocks.rend())
      kv_.touch(*resident);
    result.kvBoundary = static_cast<uint32_t>(blocks.size() * KvCache::pageTokens);
    result.state = states_.acquireDeepest(blocks);
    if (result.kvBoundary > result.resumeBoundary() && kv_.stateBelow(blocks.back()))
      result.junctionBoundary = result.kvBoundary;
  }
  result.rendersReply = std::ranges::any_of(blocks, [&](uint64_t block) { return kv_.heldReply(block); });
  const uint64_t stateBlock = result.state ? result.state->kvBlock() : 0;
  for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
    if (*block == stateBlock) break;
    if (kv_.hadState(*block) && !states_.contains(*block)) {
      result.lostState = true;
      break;
    }
  }
  return result;
}

void Cache::recordLookup(const CacheLookup &result) {
  lookup_.kvHitTokens += result.kvBoundary;
  if (result.state && !result.state->state()->residentBytes())
    ++lookup_.stateDiskHits;
  if (result.junctionBoundary)
    ++lookup_.lazyJunctions;
  if (result.lostState)
    ++lookup_.lostStateMisses;
}

PageTableState Cache::pageTable(uint64_t requestId) const {
  const Request &active = request(requestId);
  if (active.dirtyFrom)
    return {active.pages, active.windows, active.revision + 1, *active.dirtyFrom};
  return {active.pages, active.windows, active.revision, active.firstChanged};
}

PageTableView Cache::cutPageTable(uint64_t requestId) {
  Request &active = request(requestId);
  // The units of the blocks the window passed leave the lane's tables, the
  // entry absent before the pages go: the pages are free once no other
  // lane, and no state's tail, holds them.
  if (window_)
    for (const uint32_t start = windowStart(active); active.windowFrom < start; ++active.windowFrom) {
      for (std::vector<uint32_t> &table : active.windows)
        if (const uint32_t page = std::exchange(table[active.windowFrom], KvCache::noPage); page != KvCache::noPage)
          pool_.releasePage(page, false);
      pagesChanged(active, active.windowFrom);
    }
  if (active.dirtyFrom) {
    ++active.revision;
    active.firstChanged = *active.dirtyFrom;
    active.dirtyFrom.reset();
    active.sources = cutSources(active);
  }
  return {active.pages, active.windows, active.sources, active.revision, active.firstChanged};
}

std::shared_ptr<const model::KvPageSources> Cache::cutSources(const Request &active) const {
  if (!active.indexPages)
    return nullptr;
  using Chunk = model::KvPageSources::Chunk;
  constexpr uint32_t chunkPages = model::KvPageSources::kChunkPages;
  const auto pages = static_cast<uint32_t>(active.pages.size());
  const uint32_t chunks = (pages + chunkPages - 1) / chunkPages;
  // The last cut's chunks before the first change hold what they held; a
  // list only grows, so each of them is whole.
  const uint32_t kept = active.sources ? std::min(active.firstChanged / chunkPages,
                                                   static_cast<uint32_t>(active.sources->chunks().size()))
                                       : 0;
  std::vector<std::shared_ptr<const Chunk>> result;
  result.reserve(chunks);
  if (kept)
    result.assign(active.sources->chunks().begin(), active.sources->chunks().begin() + kept);
  for (uint32_t chunk = kept; chunk < chunks; ++chunk) {
    auto cut = std::make_shared<Chunk>();
    const uint32_t end = std::min(pages, (chunk + 1) * chunkPages);
    for (uint32_t page = chunk * chunkPages; page < end; ++page) {
      model::KvPageSource &source = cut->pages[page % chunkPages];
      source = sourceOf(active.pages[page]);
      cut->indexPages += source.indexed();
    }
    result.push_back(std::move(cut));
  }
  return std::make_shared<const model::KvPageSources>(std::move(result), pages);
}

model::KvPageSource Cache::sourceOf(uint32_t page) const {
  if (pool_.form(page) != kv::PageForm::Index)
    return {};
  // A request reaches an Index page only through the spilled block on it,
  // whose copy holds its K/V.
  const uint64_t block = kv_.blockOn(page);
  if (!block || !kv_.slot(block))
    throw std::logic_error("a page of the index form holds no spilled block");
  return {block, tier_->copy(kv_.slot(block))};
}

void Cache::pagesChanged(Request &active, uint32_t first) noexcept {
  active.dirtyFrom = std::min(active.dirtyFrom.value_or(first), first);
}

uint32_t Cache::publishCommittedBlocks(uint64_t requestId,
                                       std::span<const uint32_t> exactTokens,
                                       uint32_t committedTokens,
                                       PromptIdentity identity) {
  Request &active = request(requestId);
  if (committedTokens > exactTokens.size()) {
    throw std::invalid_argument("committed KV exceeds exact token history");
  }
  const uint32_t fullBlocks = committedTokens / KvCache::pageTokens;
  const uint64_t requiredPages =
      (uint64_t{committedTokens} + KvCache::pageTokens - 1) / KvCache::pageTokens;
  if (requiredPages > active.pages.size()) {
    throw std::logic_error("committed KV has no physical request page");
  }
  if (fullBlocks < active.cachedBlocks.size())
    throw std::logic_error("committed KV history moved backwards");
  uint32_t swappedTokens = 0;
  while (active.cachedBlocks.size() < fullBlocks) {
    const uint32_t logical = static_cast<uint32_t>(active.cachedBlocks.size());
    const uint64_t parent = logical ? active.cachedBlocks.back() : 0;
    const uint32_t begin = logical * KvCache::pageTokens;
    identity.images = spansFrom(identity.images, begin);
    const std::vector<uint32_t> writerWindow = windowAt(active, logical);
    auto inserted =
        kv_.insert(parent, exactTokens.subspan(begin, KvCache::pageTokens), active.pages[logical],
                   blockIdentity(begin, KvCache::pageTokens, identity.images, identity.salt), writerWindow);
    const uint32_t writerPage = active.pages[logical];
    const bool replacePage = inserted.physicalPage != writerPage;
    if (replacePage)
      holdBlock(active, logical, inserted.id);
    kv_.retainActive(inserted.id);
    if (!active.cachedBlocks.empty())
      kv_.historyChanged(active.cachedBlocks.back());
    active.cachedBlocks.push_back(inserted.id);
    kv_.historyChanged(inserted.id);
    if (replacePage) {
      pagesChanged(active, logical);
      kv_.unholdPage(writerPage);
      for (const uint32_t page : writerWindow)
        if (page != KvCache::noPage)
          pool_.releasePage(page, false);
      active.indexPages += pool_.form(inserted.physicalPage) == kv::PageForm::Index;
      swappedTokens += KvCache::pageTokens;
    }
    if (spill_)
      active.heldCopies += holdsCopy(active, logical);
    if (parent)
      kv_.releaseActive(parent);
    // A Spill request's page draws its commitment when it is written, or
    // returns it when the block has a copy already.
    if (active.mode == KvMode::Spill) {
      if (kv_.kvCopied(inserted.id))
        returnCommitment(active, 1);
      else
        active.owedCopies.push_back(inserted.id);
    }
  }
  return swappedTokens;
}

uint64_t Cache::blockAt(uint64_t requestId, uint32_t boundary) const {
  if (!boundary || boundary % KvCache::pageTokens) {
    throw std::invalid_argument("state boundary is not a complete KV block");
  }
  const Request &active = request(requestId);
  const size_t index = boundary / KvCache::pageTokens - 1;
  if (index >= active.cachedBlocks.size()) {
    throw std::out_of_range("state boundary KV block is not published");
  }
  return active.cachedBlocks[index];
}

bool Cache::reuseCompositeState(uint64_t kvBlock, bool checkpoint) {
  return states_.reuseCompositeState(kvBlock, checkpoint);
}

bool Cache::reuseStoredState(uint64_t kvBlock, bool checkpoint) {
  return states_.reuseStoredState(kvBlock, checkpoint);
}

std::optional<KvCache::TailUnits> Cache::tailUnits(uint64_t kvBlock, std::optional<uint64_t> lane) const {
  KvCache::TailUnits units;
  if (!window_ || !kv_.unitPages())
    return units;
  const auto found = lane ? requests_.find(*lane) : requests_.end();
  // The lane that wrote a block's base page holds the unit of that command
  // with it: a base page and its unit are written and taken together.
  // Disk-only, a block holds no unit.
  for (uint64_t block = kvBlock, index = 0; block && index < window_->windowPages;
       ++index, block = kv_.key(block).parent) {
    if (kv_.page(block) == KvCache::noPage || kv_.holdsUnit(block))
      continue;
    const uint32_t at = kv_.chainLength(block) - 1;
    if (found == requests_.end())
      return std::nullopt;
    const Request &holder = found->second;
    if (at >= holder.cachedBlocks.size() || holder.cachedBlocks[at] != block || holder.pages[at] != kv_.page(block) ||
        holder.windows.front()[at] == KvCache::noPage)
      return std::nullopt;
    units.emplace_back(block, windowAt(holder, at));
  }
  return units;
}

bool Cache::stateTailPresent(uint64_t kvBlock, std::optional<uint64_t> lane) {
  if (tailUnits(kvBlock, lane))
    return true;
  ++refusedStates_;
  return false;
}

Cache::TailHold::TailHold(Cache &cache, uint64_t kvBlock, std::optional<uint64_t> lane) : cache_(cache) {
  const std::optional<KvCache::TailUnits> units = cache.tailUnits(kvBlock, lane);
  if (!units) {
    ++cache.refusedStates_;
    return;
  }
  cache.kv_.holdTail(kvBlock, true, *units);
  block_ = kvBlock;
}

Cache::TailHold::~TailHold() {
  if (block_)
    cache_.kv_.holdTail(block_, false);
}

void Cache::publishCompositeState(uint64_t kvBlock,
                                  std::shared_ptr<const CompositeState> state,
                                  bool checkpoint, std::optional<uint64_t> lane) {
  const std::optional<KvCache::TailUnits> units = tailUnits(kvBlock, lane);
  if (!units)
    throw std::logic_error("a state's tail holds a block without its window unit");
  const KvCache::DeferredReleases scope{kv_};
  states_.publishCompositeState(kvBlock, std::move(state), checkpoint, *units);
}

bool Cache::publishStateToDisk(uint64_t kvBlock, const StateWriter &write, bool checkpoint,
                               std::optional<uint64_t> lane) {
  const std::optional<KvCache::TailUnits> units = tailUnits(kvBlock, lane);
  if (!units)
    throw std::logic_error("a state's tail holds a block without its window unit");
  const KvCache::DeferredReleases scope{kv_};
  return states_.publishStateToDisk(kvBlock, write, checkpoint, *units);
}

StateCheckpoint Cache::checkpointState(uint64_t kvBlock) const noexcept {
  return states_.checkpointState(kvBlock);
}

bool Cache::stateResident(uint64_t kvBlock) const noexcept {
  return states_.stateResident(kvBlock);
}

bool Cache::retireCheckpointState(StateCheckpoint checkpoint) noexcept {
  return states_.retireCheckpointState(checkpoint);
}

// Page admission: pages come from the pool, which grows by an extent when
// the governor admits one. Making room is the caller's reclaim; a page that
// must be written first comes back when its copy lands.

TokenAdmission Cache::ensureTokens(uint64_t requestId, uint64_t tokenCount,
                                   uint64_t writtenTokens, std::array<uint32_t, kv::kPageForms> held) {
  Request &active = request(requestId);
  const uint64_t needed64 =
      (tokenCount + KvCache::pageTokens - 1) / KvCache::pageTokens;
  if (needed64 > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("KV target exceeds the page id range");
  const uint32_t needed = static_cast<uint32_t>(needed64);
  const auto previousSize = static_cast<uint32_t>(active.pages.size());
  if (needed <= previousSize)
    return {};
  // Each new block's pages, base page first, all or none.
  std::vector<uint32_t> acquired;
  const uint32_t count = needed - previousSize, kept = held[static_cast<size_t>(kv::PageForm::Full)];
  const uint32_t blockPages = kv_.blockPages();
  const TokenAdmission admission = admitPages(count * blockPages, acquired, kv::PageForm::Full, kept);
  if (!admission.granted())
    return admission;
  const uint64_t written = std::min(writtenTokens, tokenCount);
  for (uint32_t index = 0; index < acquired.size(); ++index)
    if (uint64_t{previousSize + index / blockPages + 1} * KvCache::pageTokens > written)
      pool_.clearPage(acquired[index]);
  for (uint32_t block = 0; block < count; ++block) {
    active.pages.push_back(acquired[block * blockPages]);
    for (uint32_t table = 0; table < active.windows.size(); ++table)
      active.windows[table].push_back(acquired[block * blockPages + 1 + table]);
  }
  pagesChanged(active, previousSize);
  return {};
}

std::vector<uint32_t> Cache::windowAt(const Request &active, uint32_t index) {
  std::vector<uint32_t> window;
  for (const std::vector<uint32_t> &table : active.windows)
    window.push_back(table[index]);
  return window;
}

uint32_t Cache::windowStart(const Request &active) const noexcept {
  const auto published = static_cast<uint32_t>(active.cachedBlocks.size());
  return published - std::min(published, window_->windowPages);
}

void Cache::holdBlock(Request &active, uint32_t index, uint64_t block) {
  active.pages[index] = kv_.page(block);
  kv_.holdPage(active.pages[index]);
  // With a window the writer keeps its page (KvCache::insert), so only a
  // layout without window tables comes here.
  const std::span<const uint32_t> window = kv_.window(block);
  for (uint32_t table = 0; table < active.windows.size(); ++table) {
    pool_.retainPage(window[table], false);
    active.windows[table][index] = window[table];
  }
}

TokenAdmission Cache::admitPages(uint32_t count, std::vector<uint32_t> &pages,
                                  kv::PageForm form, uint32_t held) {
  KvPageAcquisition acquired = pool_.acquirePages(count, form, held);
  if (!acquired.granted())
    return {TokenAdmissionFailure::Denied, count, pool_.freePageCount(form), acquired.failure, form};
  pages = std::move(acquired.pages);
  return {};
}

uint32_t Cache::convertiblePages(uint64_t requestId) const {
  if (!spill_)
    return 0;
  const Request &active = request(requestId);
  const auto blocks = static_cast<uint32_t>(active.cachedBlocks.size());
  const uint32_t end = blocks > spill_->windowPages ? blocks - spill_->windowPages : 0;
  uint32_t pages = 0;
  for (uint32_t index = spill_->densePages; index < end; ++index) {
    const uint64_t block = active.cachedBlocks[index];
    const uint32_t page = active.pages[index];
    if (pool_.form(page) != kv::PageForm::Full || kv_.page(block) != page)
      continue;
    // As spillEligibility: every other holder spills and has passed it.
    const bool kept = std::ranges::any_of(requests_, [&](const auto &entry) {
      const Request &holder = entry.second;
      return &holder != &active && holder.cachedBlocks.size() > index && holder.cachedBlocks[index] == block &&
             (holder.mode != KvMode::Spill || index + spill_->windowPages >= holder.cachedBlocks.size());
    });
    pages += kept ? 0 : 1;
  }
  return pages;
}

uint32_t Cache::residentChainPages(std::span<const uint64_t> chain) const {
  uint32_t pages = 0;
  for (const uint64_t block : chain) {
    const uint32_t page = kv_.page(block);
    pages += page != KvCache::noPage && pool_.form(page) != kv::PageForm::Index;
  }
  return pages;
}

Need Cache::growthNeed(uint32_t blocks) const {
  constexpr kv::PageForm full = kv::PageForm::Full;
  const uint32_t pages = blocks * kv_.blockPages();
  const uint64_t extent = pool_.extentPages();
  const uint32_t free = pool_.freePageCount(full);
  const uint64_t beyond = pages - std::min(pages, free);
  Need need{.bytes = (beyond + extent - 1) / extent * extent * pool_.bytesPerPage(full), .kv = true};
  need.keptPages[static_cast<size_t>(full)] = std::min(pages, free);
  return need;
}

uint64_t Cache::growthPages(uint64_t bytes) const {
  constexpr kv::PageForm full = kv::PageForm::Full;
  const uint64_t extent = pool_.extentPages();
  return (pool_.freePageCount(full) + bytes / (extent * pool_.bytesPerPage(full)) * extent) / kv_.blockPages();
}

void Cache::checkInvariants() const {
  const auto check = [](bool holds, const char *what) {
    if (!holds)
      throw std::logic_error(std::string("cache invariant broken: ") + what);
  };
  checkKept();
  // The KV cache counts what each block's state asks of its KV, the
  // waiting chains that end at it and the resume point, as they are.
  std::unordered_map<uint64_t, uint32_t> wanted;
  for (const uint64_t last : wanted_.states())
    ++wanted[last];
  const uint64_t point = states_.resumePoint();
  kv_.checkInvariants([this](uint64_t block) { return states_.onDisk(block); },
                      [&](uint64_t block) {
                        // A state in RAM sits on resident KV (KvCache::pageReach).
                        check(!states_.stateResident(block) || kv_.page(block) != KvCache::noPage,
                              "a state in RAM sits on a block with a page");
                        const auto chains = wanted.find(block);
                        return KvCache::Marks{.state = states_.marks(block),
                                              .stateInRam = states_.stateResident(block),
                                              .wanted = chains == wanted.end() ? 0 : chains->second,
                                              .resumePoint = block == point};
                      },
                      // A walk takes a resident leaf by what restores
                      // through it, in use or not, the state at it in RAM,
                      // its copy (nextUnit).
                      [this](uint64_t block) {
                        const bool needed = kvNeededByState(block);
                        return KvCache::LeafKind{.dead = !needed,
                                                 .inUse = needed && kvNeededByStateInUse(block),
                                                 .stateInRam = needed && states_.stateResident(block),
                                                 .copied = needed && kv_.copyHoldsPages(block)};
                      });
  uint64_t committed = 0;
  for (const auto &[_, active] : requests_) {
    check(active.cachedBlocks.size() <= active.pages.size(),
          "a request has a page for each of its blocks");
    // It holds every page of each block of its: on a block's pages, its
    // window unit's too; on its own, a window unit of its own.
    check(active.windows.size() + 1 == kv_.blockPages() &&
              std::ranges::all_of(active.windows,
                                  [&](const std::vector<uint32_t> &table) { return table.size() == active.pages.size(); }),
          "a request has a window table per page of a block's window unit");
    // It holds the units its window reads, from windowFrom on, and no
    // other: of a block on its pages the block's unit, or its own into which
    // it read the block's window part where the block held none
    // (startUnitRead), which the block may take since.
    check(active.windowFrom <= active.pages.size(), "a request's window starts within its pages");
    for (uint32_t index = 0; index < active.pages.size(); ++index)
      for (uint32_t table = 0; table < active.windows.size(); ++table) {
        const uint32_t page = active.windows[table][index];
        if (index < active.windowFrom) {
          check(page == KvCache::noPage, "a request holds no unit of a block its window passed");
          continue;
        }
        check(page != KvCache::noPage && pool_.pageActive(page),
              "a request holds the window unit of each block its window reads");
      }
    uint32_t indexPages = 0;
    for (uint32_t index = 0; index < active.pages.size(); ++index) {
      const uint32_t page = active.pages[index];
      check(pool_.pageActive(page), "a request holds its pages");
      if (pool_.form(page) != kv::PageForm::Index)
        continue;
      ++indexPages;
      // Rows that read the whole page table read only Full pages.
      check(index < active.cachedBlocks.size() && kv_.blockOn(page) == active.cachedBlocks[index],
            "an Index page holds the request's own block");
      check(!spill_ || index >= spill_->densePages, "no page of the dense history holds only its index");
    }
    check(indexPages == active.indexPages, "a request counts its Index pages");
    if (!active.dirtyFrom && active.revision) {
      // What the last cut said holds still.
      const model::KvPageSources *sources = active.sources.get();
      check((sources != nullptr) == (indexPages != 0),
            "a cut has sources exactly when a page is Index");
      for (uint32_t page = 0; sources && page < active.pages.size(); ++page)
        check((*sources)[page].block == sourceOf(active.pages[page]).block,
              "a cut's source names its page's block");
    }
    check(active.mode == KvMode::Spill || (!active.committedPages && active.owedCopies.empty()),
          "only a Spill request commits quota or owes copies");
    // Each block on its own page without a copy of its own is owed: a
    // release takes its page once that copy lands.
    if (active.mode == KvMode::Spill) {
      const std::unordered_set<uint64_t> owed(active.owedCopies.begin(), active.owedCopies.end());
      for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index) {
        const uint64_t block = active.cachedBlocks[index];
        check(kv_.page(block) != active.pages[index] || kv_.kvCopied(block) || owed.contains(block),
              "a Spill request owes the copy of each block on its pages without one");
        // A release takes the oldest pages from the scan's mark on
        // (landedPages): the mark passes only what is spilled or kept Full.
        check(index >= active.spillScan || index < spill_->densePages ||
                  pool_.form(active.pages[index]) != kv::PageForm::Full || kv_.page(block) != active.pages[index] ||
                  spillEligibility(block) != Eligibility::Eligible,
              "a Spill request's scan mark passed a page a release takes");
      }
    }
    committed += active.committedPages;
    if (spill_) {
      uint32_t heldCopies = 0;
      for (uint32_t index = 0; index < active.cachedBlocks.size(); ++index)
        heldCopies += holdsCopy(active, index);
      check(heldCopies == active.heldCopies, "a request counts the blocks on its pages with a copy");
    }
  }
  if (spill_)
    check(committed * spillSlotBytes() == diskBudget_->committedBytes(),
          "the commitments are the requests'");
  for (const Write &write : writes_)
    check(kv_.transfer(write.block) == KvCache::Transfer::Draining, "a page being written is Draining");
  for (const auto &[block, _] : restores_)
    check(kv_.transfer(block) == KvCache::Transfer::Filling, "a page being restored is Filling");
}

CacheSnapshot Cache::snapshot() const {
  KvTierSnapshot tier = kvTier_;
  tier.pendingPages = pendingPages(kv::PageForm::Full);
  tier.diskBlocks = kv_.diskBlocks();
  if (diskBudget_) {
    tier.capacityBytes = diskBudget_->capacityBytes();
    tier.limitBytes = diskBudget_->limitBytes();
    tier.usedBytes = diskBudget_->usedBytes();
    tier.fileBytes = diskBudget_->fileBytes();
    tier.volumeAvailableBytes = diskBudget_->volumeAvailableBytes();
    tier.writesGated = diskBudget_->writesStopped() ? DiskWritesGate::Closed
                       : !diskBudget_->admits()     ? DiskWritesGate::Budget
                                                    : DiskWritesGate::No;
    tier.writeBudgetBytes =
        static_cast<uint64_t>(std::max<int64_t>(0, diskBudget_->writeBudgetBytes()));
    tier.writesDeferredMicroseconds = diskBudget_->writesDeferredMicroseconds();
    tier.readBytes = diskBudget_->readBytes();
    tier.writtenBytes = diskBudget_->writtenBytes();
    tier.writeRate = diskBudget_->writeRate();
  }
  tier.diskBytes = kv_.diskBytes();
  std::optional<KvWindowSnapshot> window;
  if (window_)
    window = KvWindowSnapshot{.windowPages = window_->windowPages,
                              .pinnedBlocks = kv_.pinnedBlocks(),
                              .windowUnits = kv_.windowUnits(),
                              .upgrades = kv_.upgrades(),
                              .refusedStates = refusedStates_};
  return {pool_.snapshot(),
          states_.snapshot(),
          tier,
          lookup_,
          static_cast<uint32_t>(requests_.size()),
          extentCompactMaxMilliseconds_,
          persistent_,
          adoption_,
          window};
}

Cache::Request &Cache::request(uint64_t requestId) {
  auto found = requests_.find(requestId);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

const Cache::Request &Cache::request(uint64_t requestId) const {
  auto found = requests_.find(requestId);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

} // namespace splash::engine
