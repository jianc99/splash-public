#pragma once

#include "metal/abi/Sampling.h"

// Whether `token` is one of a target's stop tokens (metal/abi/Sampling.h).
// SPLASH_NO_TOKEN, which pads them, is none, also where acceptance retains
// it as the selection of a row with no selectable logit.
inline bool stop_token(constant uint *stop_tokens, uint token) {
  bool stop = false;
  for (uint place = 0; place < SPLASH_STOP_TOKENS; ++place)
    stop |= token == stop_tokens[place];
  return stop && token != SPLASH_NO_TOKEN;
}
