#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"
#include <metal_stdlib>

using namespace metal;

// The host knows only the cap of each lane's rows, so the device lists a decode step's splits. Every lane reads as many
// pages a split, so a lane's splits, and the order its partials combine in, depend on the step's other lanes.
constant uint MostSplits = SPLASH_ATTENTION_MAXIMUM_SPLITS;
static_assert(SPLASH_MAXIMUM_BATCH_WIDTH <= SPLASH_ATTENTION_MAXIMUM_SPLITS, "a thread reads each lane's rows");

inline uint attention_step_pages(uint pages, uint splits) {
  return (pages + splits - 1) / splits;
}

struct SplashStepScratch {
  uint parts[SPLASH_MAXIMUM_BATCH_WIDTH];  // of a lane that hold rows
  uint lists[SPLASH_MAXIMUM_BATCH_WIDTH][SPLASH_TARGET_VERIFY_ROWS / SPLASH_ATTENTION_LIST_ROWS];  // the pages of each
  uint pages[SPLASH_MAXIMUM_BATCH_WIDTH];  // of the lane's longest part
  uint counts[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint places[2 * MostSplits];  // the first of every part's split i, then of the shorter ones
  uint per;
  ulong times[MostSplits];
};

// `list_blocks` are the blocks of the lanes' lists, null where a lane's parts all read its pages. Trusts no input: rows
// past the cap or the command's count as none, and tiles past the workspace are left out, so that the list, the slots
// and the grid stay in their bounds.
inline void attention_step_list(device const SplashLaneRows *layout, device SplashAttentionSplits &splits,
                                constant SplashAttentionStepParams &step, device const uint *list_blocks,
                                threadgroup SplashStepScratch &t, uint thread_index) {
  const uint lanes = min(step.lanes, uint(SPLASH_MAXIMUM_BATCH_WIDTH));
  const uint tile_parts = list_blocks ? SPLASH_SPARSE_PARTS : clamp(step.parts, 1u, SPLASH_ATTENTION_LANE_PARTS(16u));
  const uint part_rows = SPLASH_ATTENTION_TILE_ROWS / tile_parts;
  const uint slots =
      min3(step.slots, SPLASH_ATTENTION_DISPATCH_SPLITS, SPLASH_ATTENTION_LISTED_SPLITS / tile_parts);
  const auto tiles = [&](uint lane) { return attention_step_pages(t.parts[lane], tile_parts); };
  const auto taken = [&](uint lane, uint per) { return min(attention_step_pages(t.pages[lane], per), MostSplits); };
  if (thread_index < lanes) {
    const uint lane = thread_index;
    const SplashLaneRows held = layout[lane];
    const uint cap = min(step.lane_cap, uint(SPLASH_TARGET_VERIFY_ROWS));
    t.parts[lane] = held.rows <= cap && ulong(held.first) + held.rows <= step.rows
                        ? attention_step_pages(held.rows, part_rows) : 0;
    uint longest = list_blocks ? 1 : max(step.pages[lane], 1u);
    for (uint part = 0; list_blocks && part < t.parts[lane]; ++part) {
      const uint blocks = list_blocks[lane * attention_step_pages(cap, part_rows) + part];
      t.lists[lane][part] = attention_step_pages(blocks, SPLASH_SPARSE_PARTITION_BLOCKS);
      longest = max(longest, t.lists[lane][part]);
    }
    t.pages[lane] = longest;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread times one count of the longest lane's splits.
  uint longest = 1;
  for (uint lane = 0; lane < lanes; ++lane)
    if (t.parts[lane])
      longest = max(longest, t.pages[lane]);
  const uint most = step.sparse ? splash_sparse_list_splits(longest * SPLASH_SPARSE_PARTITION_BLOCKS) : longest;
  const uint candidate = thread_index + 1, per = attention_step_pages(longest, candidate);
  ulong time = ULONG_MAX;
  if (candidate == 1 || (candidate <= most && per != attention_step_pages(longest, thread_index))) {
    uint held = 0, listed = 0;
    for (uint lane = 0; lane < lanes; ++lane) {
      held += tiles(lane) * taken(lane, per);
      listed += t.parts[lane] * taken(lane, per);
    }
    if (candidate == 1 || held <= slots)
      time = splash_attention_step_time(step.tile, step.kv_heads * listed, per);
  }
  t.times[thread_index] = time;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint best = 0;
    for (uint other = 1; other < MostSplits; ++other)
      best = t.times[other] < t.times[best] ? other : best;
    t.per = attention_step_pages(longest, best + 1);
    for (uint lane = 0, held = 0; lane < lanes; ++lane) {
      const uint own = tiles(lane);
      t.counts[lane] = own ? min(taken(lane, t.per), (slots - held) / own) : 0;
      splits.split_count[lane] = t.counts[lane];
      splits.first_slot[lane] = step.kv_heads * held;
      held += own * t.counts[lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread lists one split of every part that takes it, of the lists whose splits are shorter after all others.
  const auto shorter = [&](uint lane, uint part) {
    return list_blocks && attention_step_pages(t.lists[lane][part], t.counts[lane]) < t.per;
  };
  uint2 places = 0;
  for (uint lane = 0; lane < lanes; ++lane)
    for (uint part = 0; t.counts[lane] > thread_index && part < t.parts[lane]; ++part)
      ++places[shorter(lane, part)];
  t.places[thread_index] = places.x;
  t.places[MostSplits + thread_index] = places.y;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint listed = 0;
    for (uint split = 0; split < 2 * MostSplits; ++split) {
      const uint own = t.places[split];
      t.places[split] = listed;
      listed += own;
    }
    // A step of no rows runs one place of no splits, which reads nothing.
    if (!listed) {
      splits.part[0] = 0;
      splits.sequence[0] = splits.index[0] = 0;
      splits.split_count[0] = 0;
    }
    listed = max(listed, 1u);
    splits.threadgroups[0] = step.sparse ? step.kv_heads * listed : step.kv_heads;
    splits.threadgroups[1] = step.sparse ? 1 : listed;
    splits.threadgroups[2] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  places = uint2(t.places[thread_index], t.places[MostSplits + thread_index]);
  for (uint lane = 0; lane < lanes; ++lane)
    for (uint part = 0; t.counts[lane] > thread_index && part < t.parts[lane]; ++part) {
      const uint place = places[shorter(lane, part)]++;
      splits.part[place] = ushort(part);
      splits.sequence[place] = uchar(lane);
      splits.index[place] = uchar(thread_index);
    }
}

kernel void attention_step_splits(device const SplashLaneRows *layout [[buffer(0)]],
                                  device SplashAttentionSplits &splits [[buffer(1)]],
                                  constant SplashAttentionStepParams &step [[buffer(2)]],
                                  uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup SplashStepScratch scratch;
  attention_step_list(layout, splits, step, nullptr, scratch, thread_index);
}

kernel void attention_step_list_splits(device const SplashLaneRows *layout [[buffer(0)]],
                                       device SplashAttentionSplits &splits [[buffer(1)]],
                                       device const uint *list_blocks [[buffer(2)]],
                                       constant SplashAttentionStepParams &step [[buffer(3)]],
                                       uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup SplashStepScratch scratch;
  attention_step_list(layout, splits, step, list_blocks, scratch, thread_index);
}
