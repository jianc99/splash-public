#pragma once

#include <sys/sysctl.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace splash {

// One of macOS's live page counts, such as vm.page_free_count, which leaves out the speculative pages.
// host_statistics64 answers with a copy up to a second old, in which a load writes gigabytes.
inline std::optional<uint64_t> liveHostPages(const char *name) noexcept {
  uint64_t pages = 0;
  size_t size = sizeof(pages);
  if (sysctlbyname(name, &pages, &size, nullptr, 0) != 0) return std::nullopt;
  return pages;
}

} // namespace splash
