#pragma once

#include <cstdint>

namespace splash::engine {

// A state boundary a command captures (ModelBatchItem::stateCaptures).
struct LaneCapture final {
  uint32_t tokens = 0;
  // Room for the state's buffers came from reclaiming cached memory; its
  // publication counts as recycled (recycledStatePublications).
  bool recycled = false;
  // Its lane goes on from it: under a claim of work in service
  // (Engine::stateClaim), and once published the lane's own
  // (Engine::Request::laneState).
  bool lane = false;
};

} // namespace splash::engine
