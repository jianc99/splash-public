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

// Trusts no input: rows past the cap or the command's count as none, and tiles past the workspace are left out, so that
// the list, the slots and the grid stay in their bounds.
kernel void attention_step_splits(
    device const SplashLaneRows *layout [[buffer(0)]],
    device SplashAttentionSplits &splits [[buffer(1)]],
    constant SplashAttentionStepParams &step [[buffer(2)]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  // A lane's parts that hold rows, 1 if the last is a row apart, the pages of each, its splits, and split i's places.
  threadgroup uint parts[SPLASH_MAXIMUM_BATCH_WIDTH];
  threadgroup uint apart[SPLASH_MAXIMUM_BATCH_WIDTH];
  threadgroup uint pages[SPLASH_MAXIMUM_BATCH_WIDTH];
  threadgroup uint counts[SPLASH_MAXIMUM_BATCH_WIDTH];
  threadgroup uint places[2 * MostSplits];
  threadgroup ulong times[MostSplits];
  const uint lanes = min(step.lanes, uint(SPLASH_MAXIMUM_BATCH_WIDTH));
  const uint tile_parts = clamp(step.parts, 1u, SPLASH_ATTENTION_LANE_PARTS(16u));
  const uint slots =
      min3(step.slots, SPLASH_ATTENTION_DISPATCH_SPLITS, SPLASH_ATTENTION_LISTED_SPLITS / tile_parts);
  const auto tiles = [&](uint lane) { return (parts[lane] + tile_parts - 1) / tile_parts; };
  const auto taken = [&](uint lane, uint per) { return min(attention_step_pages(pages[lane], per), MostSplits); };
  if (thread_index < lanes) {
    const SplashLaneRows held = layout[thread_index];
    const bool holds = held.rows <= min(step.lane_cap, uint(SPLASH_TARGET_VERIFY_ROWS)) &&
                       ulong(held.first) + held.rows <= step.rows;
    const uint part_rows = SPLASH_ATTENTION_TILE_ROWS / tile_parts;
    parts[thread_index] = holds ? (held.rows + part_rows - 1) / part_rows : 0;
    apart[thread_index] = step.row_blocks && parts[thread_index] > 1 && held.rows % part_rows == 1;
    const uint listed = step.row_blocks ? held.rows * step.row_blocks : ~0u;
    pages[thread_index] = max(min(step.pages[thread_index], listed), 1u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread times one count of the longest lane's splits.
  uint longest = 1;
  for (uint lane = 0; lane < lanes; ++lane)
    if (parts[lane])
      longest = max(longest, pages[lane]);
  const uint most = step.row_blocks ? splash_sparse_list_splits(longest) : longest;
  const uint candidate = thread_index + 1, per = attention_step_pages(longest, candidate);
  ulong time = ULONG_MAX;
  if (candidate == 1 || (candidate <= most && per != attention_step_pages(longest, thread_index))) {
    uint held = 0, listed = 0;
    for (uint lane = 0; lane < lanes; ++lane) {
      held += tiles(lane) * taken(lane, per);
      listed += parts[lane] * taken(lane, per);
    }
    if (candidate == 1 || held <= slots)
      time = splash_attention_step_time(step.tile, step.kv_heads * listed, per);
  }
  times[thread_index] = time;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint best = 0;
    for (uint other = 1; other < MostSplits; ++other)
      best = times[other] < times[best] ? other : best;
    const uint chosen = attention_step_pages(longest, best + 1);
    for (uint lane = 0, held = 0; lane < lanes; ++lane) {
      const uint own = tiles(lane);
      counts[lane] = own ? min(taken(lane, chosen), (slots - held) / own) : 0;
      splits.split_count[lane] = counts[lane];
      splits.first_slot[lane] = step.kv_heads * held;
      held += own * counts[lane];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each thread lists one split of every part that takes it, after them all a row apart's, whose list is shorter.
  uint2 places_here = 0;
  for (uint lane = 0; lane < lanes; ++lane)
    places_here += counts[lane] > thread_index ? uint2(parts[lane] - apart[lane], apart[lane]) : 0;
  places[thread_index] = places_here.x;
  places[MostSplits + thread_index] = places_here.y;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    uint listed = 0;
    for (uint split = 0; split < 2 * MostSplits; ++split) {
      const uint own = places[split];
      places[split] = listed;
      listed += own;
    }
    // A step of no rows runs one place of no splits, which reads nothing.
    if (!listed) {
      splits.part[0] = 0;
      splits.sequence[0] = splits.index[0] = 0;
      splits.split_count[0] = 0;
    }
    listed = max(listed, 1u);
    splits.threadgroups[0] = step.row_blocks ? step.kv_heads * listed : step.kv_heads;
    splits.threadgroups[1] = step.row_blocks ? 1 : listed;
    splits.threadgroups[2] = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 next(places[thread_index], places[MostSplits + thread_index]);
  for (uint lane = 0; lane < lanes; ++lane)
    for (uint part = 0; counts[lane] > thread_index && part < parts[lane]; ++part) {
      const uint place = part < parts[lane] - apart[lane] ? next.x++ : next.y++;
      splits.part[place] = ushort(part);
      splits.sequence[place] = uchar(lane);
      splits.index[place] = uchar(thread_index);
    }
}
