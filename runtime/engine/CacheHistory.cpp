#include "engine/Cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::engine {

// History: the points a restart takes back and whether they landed, and
// the states a later point supersedes, asked afresh or kept.

uint64_t Cache::deepestTakenBack(uint64_t block, bool landed) const {
  if (!kv_.contains(block))
    return 0;
  const std::vector<uint64_t> blocks = kv_.chain(block).blocks;
  uint64_t deepest = 0;
  bool whole = true;
  searchVisits_ += blocks.size();
  for (size_t index = 0; index + 1 < blocks.size(); ++index) {
    const uint64_t id = blocks[index];
    whole = whole && (landed ? copyLanded(id, false) : kv_.slot(id) != nullptr);
    // With every base part above it landed (`whole`), a point has landed
    // once its state's copy and its tail's window parts have
    // (pointLanded), which asks no walk of the chain again at each block.
    if (landed ? whole && copyLanded(id, true) && tailLanded(id)
               : (whole && states_.onDisk(id)) || id == persisting_.block)
      deepest = id;
  }
  return deepest;
}

bool Cache::copyLanded(uint64_t block, bool state) const {
  // The base part a chain needs of each block.
  const std::shared_ptr<KvDiskSlot> slot = kv_.slot(block);
  return state ? states_.onDisk(block) && !states_.writing(block)
               : slot && slot->presence(kv::Component::Base) == KvDiskSlot::Presence::Landed &&
                     kv_.transfer(block) == KvCache::Transfer::None;
}

bool Cache::pointLanded(uint64_t block) const {
  return copyLanded(block, true) && tailLanded(block) && chainLanded(block);
}

bool Cache::chainLanded(uint64_t block) const {
  if (!supersededMemo_) {
    for (uint64_t id = block; id; id = kv_.key(id).parent, ++searchVisits_)
      if (!copyLanded(id, false))
        return false;
    return true;
  }
  // Up to the nearest block whose answer the count has, then down again.
  std::unordered_map<uint64_t, bool> &known = supersededMemo_->chainLanded;
  std::vector<uint64_t> path;
  bool landed = true;
  for (uint64_t id = block; id; id = kv_.key(id).parent, ++searchVisits_) {
    if (const auto found = known.find(id); found != known.end()) {
      landed = found->second;
      break;
    }
    path.push_back(id);
  }
  for (auto id = path.rbegin(); id != path.rend(); ++id)
    known[*id] = landed = landed && copyLanded(*id, false);
  return landed;
}

bool Cache::tailLanded(uint64_t block) const {
  if (!window_ || !kv_.unitPages())
    return true;
  uint64_t id = block;
  for (uint32_t index = 0; id && index < window_->windowPages; ++index, id = kv_.key(id).parent, ++searchVisits_) {
    const std::shared_ptr<KvDiskSlot> slot = kv_.slot(id);
    if (!slot || slot->presence(kv::Component::Window) != KvDiskSlot::Presence::Landed)
      return false;
  }
  return true;
}

bool Cache::newestPoint(uint64_t block) const {
  return kv_.contains(block) && states_.ordinary(block) && !superseded(block);
}

void Cache::followGone(SupersededMemo &memo, const std::unordered_set<uint64_t> &gone) const {
  if (memo.seen.size() == gone.size())
    return;
  const auto takeBack = [&](uint64_t id) {
    if (!states_.contains(id))
      return;
    memo.passed.insert(id);
    memo.answers.erase(id);
  };
  for (const uint64_t each : gone) {
    ++searchVisits_;
    if (!memo.seen.insert(each).second || !kv_.contains(each))
      continue;
    takeBack(each);
    SupersededMemo::Walked walk;
    // To the second state that stops searches: whether a request went on
    // from the first (supersededNow's wentOn) reads the states below it.
    uint32_t stops = 0;
    for (uint64_t above = kv_.key(each).parent; above; ++searchVisits_) {
      // Through a state evicted before, from where its walk ended: past the
      // first state that stopped it, to the second. Of every state it
      // passed, gone or not: a count asks of a state it evicted too, and
      // that state's answer reads the states below it.
      if (const auto before = memo.walked.find(above); before != memo.walked.end()) {
        takeBack(above);
        walk.passed.push_back(above);
        for (const uint64_t state : before->second.passed) {
          takeBack(state);
          walk.passed.push_back(state);
        }
        above = before->second.stop;
        ++stops;
        continue;
      }
      takeBack(above);
      if (states_.contains(above))
        walk.passed.push_back(above);
      if (stopsSearch(above, gone) && ++stops >= 2) {
        walk.stop = above;
        break;
      }
      above = kv_.key(above).parent;
    }
    memo.walked.emplace(each, std::move(walk));
  }
}

bool Cache::superseded(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  if (unrenderedReply(block))
    return supersededNow(block, gone);
  if (gone.empty())
    return keptHistory(block);
  SupersededMemo *const memo = supersededMemo_;
  if (!memo || memo->gone != &gone)
    return supersededNow(block, gone);
  // A state gone changes the answers of those its walk up passed
  // (followGone), and of no other: a search from above them ends at the
  // state that ended the walk.
  followGone(*memo, gone);
  bool answer = false;
  if (!memo->passed.contains(block))
    answer = keptHistory(block);
  else if (const auto found = memo->answers.find(block); found != memo->answers.end())
    answer = found->second;
  else
    answer = memo->answers[block] = supersededNow(block, gone);
  // Under test, the overlay's answer is the one asked afresh of the cache as
  // the count's evictions leave it.
  if (checkKept_ && answer != supersededNow(block, gone))
    throw std::logic_error("cache invariant broken: a count's answer of history at block " + std::to_string(block) +
                           " is not the one a search finds against its evictions");
  return answer;
}

bool Cache::unrenderedReply(uint64_t block) const {
  return kv_.heldReply(block) && kv_.children(block).empty() &&
         std::ranges::none_of(requests_, [&](const auto &entry) {
           return !entry.second.cachedBlocks.empty() && entry.second.cachedBlocks.back() == block;
         });
}

bool Cache::keptHistory(uint64_t block) const {
  dropKept();
  ++searchVisits_;
  if (const auto found = history_.find(block); found != history_.end())
    return found->second;
  static const std::unordered_set<uint64_t> none;
  const bool answer = supersededNow(block, none);
  history_.emplace(block, answer);
  return answer;
}

void Cache::dropKept() const {
  using Change = KvCache::Change;
  if (kv_.historyUnchanged())
    return;
  bool overflow = false;
  const std::vector<KvCache::HistoryChange> changes = kv_.takeHistoryChanges(overflow);
  if (overflow) {
    history_.clear();
    return;
  }
  if (history_.empty())
    return;
  searchVisits_ += 2 * changes.size();
  // The answers of a block erased go with it.
  for (const auto &[block, change] : changes)
    if (!kv_.contains(block))
      history_.erase(block);
  if (history_.empty())
    return;
  static const std::unordered_set<uint64_t> none;
  // The answer of a state reads, of the cache, its own block and the blocks
  // its search reaches below it down to the states that end it (their
  // classes, copies, children, pages, the chain ends at them, the states
  // below them), and the blocks beside the paths of a reply's end it meets
  // (leftBehind), whose states are below a block it reaches. A change at a
  // block so changes the answers of the states up from it to the first
  // state above that ends every search through it (stopsSearch: an ordinary
  // state, with a persistent tier one whose point landed whole), that one
  // included, and no other. By event:
  // - a state added, erased, or its class, copies or write changing
  //   (StateCache::reindex, erase): its block;
  // - a block added or erased: its parent, whose children changed, and the
  //   erased block's own answer;
  // - a request's chain end moving (ends): the old end and the new;
  // - a block's page changing: its block. A page turning active or idle
  //   records nothing of its own: a search reads it only at a block with no
  //   state below (the last state's blocks down to a chain's end), and a
  //   request takes or leaves such a block's page only as it takes or
  //   leaves the chain through it (restoreRequest, publishCommittedBlocks,
  //   endRequest), which moves its chain's end, recorded at or below it;
  // - a head or a reply noted at a block (head, heldReply, replyStart): it;
  // - the point persist() copies changing (stillTakenBack): both blocks;
  // - a copy, or a part of it, landing or given up, a transfer ending, a
  //   copy turning foreign (copyLanded, stillTakenBack): its block, and in a
  //   persistent tier with a window each state within a window below it,
  //   whose tail's window parts (tailLanded) a search from above reads even
  //   where the block lies above the state that asks.
  std::vector<uint64_t> starts;
  for (const auto &[block, change] : changes) {
    if (!kv_.contains(block))
      continue;
    starts.push_back(block);
    if (change != Change::Copy || !persistent_ || !window_)
      continue;
    for (std::vector<std::pair<uint64_t, uint32_t>> pending{{block, 0}}; !pending.empty();) {
      const auto [id, depth] = pending.back();
      pending.pop_back();
      ++searchVisits_;
      if (id != block && states_.contains(id))
        starts.push_back(id);
      if (depth + 1 < window_->windowPages)
        for (const uint64_t child : kv_.children(id))
          pending.emplace_back(child, depth + 1);
    }
  }
  // The chains' landed base parts, asked once a block (chainLanded).
  const MemoScope scope{*this};
  // The blocks a walk went on up from: the next walk to meet one is done.
  std::unordered_set<uint64_t> through;
  // The first state that stops the walk may be the one a search from above
  // ends at, whether a request went on from it (supersededNow's wentOn)
  // reads the states below it: the walk goes on to the second, included.
  // Past a block a walk went on from, the walk before it went as far.
  for (const uint64_t start : starts) {
    uint32_t stops = 0;
    for (uint64_t id = start; id; id = kv_.key(id).parent) {
      ++searchVisits_;
      if (!stops && through.contains(id))
        break;
      history_.erase(id);
      if (id != start && stopsSearch(id, none) && ++stops == 2)
        break;
      if (!stops)
        through.insert(id);
    }
  }
}

void Cache::checkKept() const {
  // Each answer of history the cache keeps is the one a search finds now: a
  // stale one would release a state a conversation still resumes from, as
  // count and take alike.
  dropKept();
  static const std::unordered_set<uint64_t> none;
  for (const auto &[block, answer] : history_)
    if (supersededNow(block, none) != answer)
      throw std::logic_error("cache invariant broken: the kept answer of history at block " +
                             std::to_string(block) + " is " + (answer ? "superseded" : "not superseded") +
                             " where a search finds it otherwise");
}

bool Cache::stateBelow(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  const uint32_t all = kv_.statesBelow(block);
  // More states below than are gone: some stay.
  if (all > gone.size())
    return true;
  if (!all)
    return false;
  // Else down the blocks that hold or lead to a state, to the first that
  // stays: at most the blocks between the block and the states below it, all
  // of them where every one is gone. Asked only of a reply's sibling
  // (supersededNow's leftBehind); a search marks what stays below each block
  // it visits as it goes.
  // Else down the blocks that hold or lead to a state, to the first that
  // stays.
  for (std::vector<uint64_t> pending = kv_.children(block); !pending.empty();) {
    const uint64_t id = pending.back();
    pending.pop_back();
    ++searchVisits_;
    if (states_.contains(id) && !gone.contains(id))
      return true;
    if (kv_.stateBelow(id)) {
      const std::vector<uint64_t> children = kv_.children(id);
      pending.insert(pending.end(), children.begin(), children.end());
    }
  }
  return false;
}

bool Cache::stopsSearch(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  return states_.ordinary(block) && !gone.contains(block) && (!persistent_ || pointLanded(block));
}

bool Cache::supersededNow(uint64_t block, const std::unordered_set<uint64_t> &gone) const {
  const auto ends = [&](uint64_t id) {
    searchVisits_ += requests_.size();
    return std::ranges::any_of(requests_, [&](const auto &entry) {
      return !entry.second.cachedBlocks.empty() && entry.second.cachedBlocks.back() == id;
    });
  };
  // A reply's end state no prompt has rendered through, a leaf no request's
  // chain ends at, is history once a prompt left its reply another way: by
  // a block a prefill published, with a state at or below it, beside one of
  // the reply's own up to the nearest state above or the block the reply
  // shares with its prompt (replyStart), where only a block that holds the
  // prompt's tokens too left the reply and not the prompt. A sibling reply
  // shows nothing: two conversations from one prompt each go on from their
  // own.
  const auto unrendered = [&](uint64_t id) { return unrenderedReply(id); };
  const auto leftBehind = [&](uint64_t id) {
    for (uint64_t child = id, at = kv_.key(id).parent; at; at = kv_.key(child = at).parent) {
      const uint32_t shared = kv_.replyStart(child);
      if (!shared && !kv_.heldReply(child))
        break;
      const std::span<const uint32_t> prompt = kv_.key(child).tokens.first(shared);
      for (const uint64_t other : kv_.children(at))
        if (other != child && !kv_.heldReply(other) &&
            ((states_.contains(other) && !gone.contains(other)) || stateBelow(other, gone)) &&
            std::ranges::equal(kv_.key(other).tokens.first(shared), prompt))
          return true;
      if (shared || (states_.contains(at) && !gone.contains(at)))
        break;
    }
    return false;
  };
  if (unrendered(block))
    return leftBehind(block);
  // A request went on from the state at the block: an ordinary state lies
  // below it, not gone, that is no reply's end no prompt rendered through;
  // or a running request's chain reaches it, the request's own point. A
  // finished request's last point, with nothing but its unrendered reply's
  // end below it, supersedes nothing: it may be a side question, a retry or
  // an edit, whatever the length of its reply. A head keeps its own rule.
  const auto wentOn = [&](uint64_t id) {
    if (kv_.head(id))
      return true;
    const uint32_t depth = kv_.chainLength(id);
    if (std::ranges::any_of(requests_, [&](const auto &entry) {
          const std::vector<uint64_t> &chain = entry.second.cachedBlocks;
          return chain.size() >= depth && chain[depth - 1] == id;
        }))
      return true;
    for (std::vector<uint64_t> pending = kv_.children(id); !pending.empty();) {
      const uint64_t at = pending.back();
      pending.pop_back();
      ++searchVisits_;
      if (states_.ordinary(at) && !gone.contains(at) && !unrendered(at))
        return true;
      if (kv_.stateBelow(at))
        for (const uint64_t child : kv_.children(at))
          pending.push_back(child);
    }
    return false;
  };
  // What supersedes it: an ordinary state below it. In a persistent tier,
  // where a restart takes the block's state back, only one a restart takes
  // back too, its state and every block down to it copied and landed: a
  // crash then loses a stride, not the conversation.
  const bool takenBack = persistent_ && stillTakenBack(block);
  // A point still taken back stands for its chain (stillTakenBack): one
  // below it has landed once its own parts and the base parts down from it
  // have, which asks no walk of the whole chain at each state.
  const auto supersedes = [&](uint64_t id) {
    if (!takenBack)
      return true;
    if (!copyLanded(id, true) || !tailLanded(id))
      return false;
    for (uint64_t at = id; at && at != block; at = kv_.key(at).parent, ++searchVisits_)
      if (!copyLanded(at, false))
        return false;
    return true;
  };
  // The nearest such states below it, each down its own path: one alone
  // superseded it, and two are conversations that parted below it, however
  // many pages they share first. A reply's end no prompt has rendered
  // through supersedes nothing, and while it may still go on keeps the
  // block: a turn repeated or edited resumes at its prompt's replay point.
  // A running request that has reached none of them, its chain ending
  // before one or its pages on a path that holds none, still resumes from
  // the block. A prompt's head (noteHead) is superseded only by a deeper
  // head, a system message that grew: the next conversation on it resumes
  // there, whoever went on from it.
  //
  // The blocks below it down to the states that end the search, in one walk:
  // each in order after its parent, marked with whether a state stays below
  // it, one not among the states the releases counted before it (`gone`),
  // which hold nothing below a block once they go. The search reaches a
  // block whose parent it reached, holds a state that stays below, and does
  // not end it; one where none stays below goes no further. One walk of the
  // blocks that lead to a state, each once, whatever is gone.
  struct Node final {
    uint64_t id;
    int32_t parent;
    bool ends;
    bool stays;
  };
  std::vector<Node> nodes{{block, -1, false, false}};
  for (size_t at = 0; at < nodes.size(); ++at) {
    ++searchVisits_;
    const uint64_t id = nodes[at].id;
    if (id != block && states_.ordinary(id) && !gone.contains(id) && (unrendered(id) || supersedes(id))) {
      nodes[at].ends = true;
      continue;
    }
    if (kv_.stateBelow(id))
      for (const uint64_t child : kv_.children(id))
        nodes.push_back({child, static_cast<int32_t>(at), false, false});
  }
  // Children come after their parents: backwards, each tells its parent;
  // then forwards, from the block.
  searchVisits_ += 2 * nodes.size();
  for (size_t at = nodes.size(); at-- > 1;) {
    const Node &node = nodes[at];
    if (node.stays || (states_.contains(node.id) && !gone.contains(node.id)))
      nodes[static_cast<size_t>(node.parent)].stays = true;
  }
  if (!nodes.front().stays)
    return false;
  uint32_t nearest = 0;
  bool head = false;
  std::vector<bool> reached(nodes.size(), false);
  reached.front() = true;
  for (size_t at = 0; at < nodes.size(); ++at) {
    const Node &node = nodes[at];
    if (at && !reached[static_cast<size_t>(node.parent)])
      continue;
    const Node *parent = at ? &nodes[static_cast<size_t>(node.parent)] : nullptr;
    if (parent && (parent->ends || !parent->stays))
      continue;
    reached[at] = true;
    if (node.ends) {
      if (unrendered(node.id)) {
        if (!leftBehind(node.id))
          return false;
        continue;
      }
      // A prompt's replay point no later request went on from supersedes
      // nothing yet: its request may be a side question, a retry or an
      // edit, and the conversation's next request resumes above it. Its
      // path stops there. A head serves every conversation on it, each of
      // which counts from its first request.
      if (!kv_.head(block) && !wentOn(node.id))
        continue;
      if (++nearest > 1)
        return false;
      head = kv_.head(node.id);
      continue;
    }
    const uint32_t page = kv_.page(node.id);
    if (ends(node.id) || (!node.stays && page != KvCache::noPage && pool_.pageActive(page)))
      return false;
  }
  return nearest == 1 && (head || !kv_.head(block));
}

} // namespace splash::engine
