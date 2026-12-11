#pragma once

#include <cstdint>

namespace splash::engine {

// A state boundary a command captures (ModelBatchItem::stateCaptures), the
// one a prefill command ends at whose state apply takes from the lane after
// it (fromLane), or one it passes, refused (refused).
struct LaneCapture final {
  uint32_t tokens = 0;
  // Room for the state's buffers came from reclaiming cached memory; its
  // publication counts as recycled (recycledStatePublications).
  bool recycled = false;
  // Its buffers were refused before the command while the lane held a
  // checkpoint (reserveCapture): the command ends at it without capturing
  // it.
  bool fromLane = false;
  // Its buffers were refused and nothing keeps it after the command
  // (reserveCaptures): the command goes on past it.
  bool refused = false;
};

} // namespace splash::engine
