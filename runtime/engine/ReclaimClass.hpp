#pragma once

#include <cstdint>

namespace splash::engine {

// The highest class of cached memory a claim may free. Ordinary: what no request in service uses.
// InUse: also states and KV unfinished requests restore through, oldest first.
enum class ReclaimClass : uint8_t { Ordinary, InUse };

} // namespace splash::engine
