#pragma once

#include <cstdint>

namespace splash::engine {

// A state boundary a command captures (ModelBatchItem::stateCaptures).
struct LaneCapture final {
  uint32_t tokens = 0;
  // Room for the state's buffers came from reclaiming cached memory; its
  // publication counts as recycled (recycledStatePublications).
  bool recycled = false;
  // Its lane goes on from it: in a slot of the lane's, and once published
  // the lane's own (Engine::Request::laneState, laneReplay).
  bool lane = false;
};

} // namespace splash::engine
