#pragma once

// ARC (Megiddo and Modha, FAST 2003) over a store's slots; a `chunk` load is a scan, which leaves no ghost.
// Not thread-safe: the store's mutex guards it.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace splash::model {

class SlotRecycler final {
public:
  explicit SlotRecycler(uint32_t slots);

  [[nodiscard]] std::optional<uint32_t> find(uint64_t key) const noexcept;
  void touch(uint32_t slot, uint64_t load, bool chunk);
  // A load never recycles a slot it touched or claimed.
  [[nodiscard]] bool pinned(uint32_t slot, uint64_t load) const noexcept { return lastLoad_[slot] == load; }
  // The slot for missing key `key`, whose key, if any, the caller evicts.
  // Throws std::runtime_error when every slot is pinned.
  [[nodiscard]] uint32_t claim(uint64_t key, uint64_t load, bool chunk);
  // For a slot a failed load claimed.
  void free(uint32_t slot);
  void reset();
  // Slots past `slots` go with their keys; ghosts stay, at most `slots`.
  void resize(uint32_t slots);
  // As resize(), but keeps the keys that fit, moving them below `slots`
  // (`moved`, from and to). No load may be under way.
  void compact(uint32_t slots, const std::function<void(uint32_t)> &evicted,
               const std::function<void(uint32_t, uint32_t)> &moved);

  [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(list_.size()); }
  // Claims, but a scan's, of a key given up lately.
  [[nodiscard]] uint64_t ghostHits() const noexcept { return ghostHits_; }
  // |B1| + |B2|.
  [[nodiscard]] uint32_t ghosts() const noexcept { return recentGhosts_.count + frequentGhosts_.count; }

private:
  enum List : uint8_t { Free, Recent, Frequent };
  // Open addressing with linear probing at most half full, deletion by backward
  // shift.
  class KeyIndex final {
  public:
    static constexpr uint32_t kAbsent = UINT32_MAX;
    void reserve(uint32_t keys);
    [[nodiscard]] uint32_t find(uint64_t key) const noexcept;
    // `key` must not be held.
    void insert(uint64_t key, uint32_t value) noexcept;
    void erase(uint64_t key) noexcept;
    void clear() noexcept;

  private:
    [[nodiscard]] size_t home(uint64_t key) const noexcept {
      return static_cast<size_t>((key * 0x9e3779b97f4a7c15ull) >> shift_);
    }
    [[nodiscard]] size_t next(size_t bucket) const noexcept { return (bucket + 1) & (keys_.size() - 1); }

    std::vector<uint64_t> keys_;
    std::vector<uint32_t> values_;
    uint32_t shift_ = 63;
  };
  // A list through `previous` and `next`, least recently used at its head.
  struct Order final {
    uint32_t head = UINT32_MAX, tail = UINT32_MAX, count = 0;
  };
  struct Links final {
    std::vector<uint32_t> previous, next;
    void unlink(Order &order, uint32_t at) noexcept;
    void append(Order &order, uint32_t at) noexcept;
    void prepend(Order &order, uint32_t at) noexcept;
    void replace(Order &order, uint32_t at, uint32_t by) noexcept;
  };

  [[nodiscard]] Order &slots(List list) noexcept { return list == Recent ? recent_ : frequent_; }
  [[nodiscard]] Order &ghosts(List list) noexcept { return list == Recent ? recentGhosts_ : frequentGhosts_; }
  void unlink(uint32_t slot);
  void append(uint32_t slot, List list);
  void prepend(uint32_t slot, List list);
  // Not one the load uses.
  [[nodiscard]] uint32_t oldest(List list, uint64_t load) const;
  // ARC's REPLACE; `frequentGhost` when a key of B2 claims the slot.
  [[nodiscard]] uint32_t replace(uint64_t load, bool frequentGhost);
  void evict(uint32_t slot, bool ghost);
  void addGhost(uint64_t key, List list);
  void dropGhost(uint32_t ghost);
  void forgetGhosts();
  // Before the arrays shrink: keeps ARC's bounds, |T1| + |B1| and |B1| + |B2|
  // at most `slots`.
  void keepGhosts(uint32_t slots);

  std::vector<uint8_t> list_, scan_;
  Links links_;
  std::vector<uint32_t> free_;
  std::vector<uint64_t> key_, lastLoad_;
  Order recent_, frequent_;
  KeyIndex slotOf_;
  std::vector<uint64_t> ghostKey_;
  std::vector<uint8_t> ghostList_;
  Links ghostLinks_;
  std::vector<uint32_t> freeGhosts_;
  Order recentGhosts_, frequentGhosts_;
  KeyIndex ghostOf_;
  // T1's target size.
  uint64_t target_ = 0;
  uint64_t ghostHits_ = 0;
};

} // namespace splash::model
