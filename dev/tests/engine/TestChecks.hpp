#pragma once

// Checks that throw a message naming what failed, and the measures they
// bound.

#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace splash::test {

// Whether shader validation is on. It compiles every kernel to other code, whose values can differ, and instruments
// their threadgroup memory.
[[nodiscard]] inline bool shaderValidation() {
  const char *value = std::getenv("MTL_SHADER_VALIDATION");
  return value && *value && std::string_view(value) != "0";
}

// Whether validation keeps the values of a prefill tile, or `int8`'s: it compiles some of Apple9's to sum columns
// wrong, affine and IQ4_NL ones, and Apple10's of looked-up codes too, so test-engine-metal runs those without it.
[[nodiscard]] inline bool validationKeeps(uint32_t appleGpuFamily, uint32_t format, uint32_t rows, bool int8 = false) {
  if (int8) return appleGpuFamily != 10 || !quant_prefill_int8_stage_format(format);
  return appleGpuFamily != 9 || !(quant_affine_format(format) || format == GGUF_FMT_IQ4NL) ||
         rows < 2 * GGUF_PREFILL_GROUP_ROWS;
}
// Whether this run judges them.
[[nodiscard]] inline bool judgesPrefill(uint32_t appleGpuFamily, uint32_t format, uint32_t rows, bool int8 = false) {
  return !shaderValidation() || validationKeeps(appleGpuFamily, format, rows, int8);
}

inline void require(bool value, std::string_view message) {
  if (!value) throw std::runtime_error(std::string(message));
}

// KL(reference || engine) of two rows of logits, in nats: the divergence of
// the softmax of `engine` from that of `reference`, each taken in double.
[[nodiscard]] inline double klDivergence(std::span<const float> reference, std::span<const float> engine) {
  const auto logSoftmax = [](std::span<const float> logits) {
    const double top = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float logit : logits) sum += std::exp(logit - top);
    std::vector<double> result(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) result[i] = logits[i] - top - std::log(sum);
    return result;
  };
  const std::vector<double> p = logSoftmax(reference), q = logSoftmax(engine);
  double kl = 0.0;
  for (size_t i = 0; i < p.size(); ++i) kl += std::exp(p[i]) * (p[i] - q[i]);
  return kl;
}

// How many times slower a sanitizer build runs than the tests' own, as measured on the cache's suites.
inline constexpr double kBuildSlowdown =
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
    30.0;
#elif __has_feature(address_sanitizer)
    5.0;
#else
    1.0;
#endif
#else
    1.0;
#endif

// A wall-clock bound of the tests' own build, as this build holds it.
inline constexpr double timeBound(double milliseconds) noexcept { return milliseconds * kBuildSlowdown; }

// run must fail with an error whose message contains expected, so that an
// unrelated failure does not count as the rejection.
template <class F> void rejects(F run, std::string_view expected, const std::string &message) {
  try {
    run();
  } catch (const std::exception &error) {
    if (std::string_view(error.what()).find(expected) != std::string_view::npos) return;
    throw std::runtime_error(message + ": failed with \"" + error.what() + "\", not \"" + std::string(expected) +
                             "\"");
  }
  throw std::runtime_error(message);
}

} // namespace splash::test
