#pragma once

#include "metal/abi/Trellis.h"

// Each projection has one packed matrix per resident expert, followed in
// the argument list by separate planes for a single shared expert. The
// shared projection can use its own quantization and input rotation.
struct TrellisMoeProjection {
  uint32_t code;
  uint32_t rot_in;
  uint32_t shared_code;
  uint32_t shared_rot_in;
};

struct TrellisMoeParams {
  uint32_t input_size;
  uint32_t output_size;
  uint32_t experts;
  uint32_t routes_per_row;
  uint32_t routes;
  TrellisMoeProjection projection;
};

struct TrellisMoeGateUpParams {
  TrellisMoeParams gate;
  TrellisMoeProjection up;
};

static_assert(sizeof(TrellisMoeParams) == 36);
static_assert(sizeof(TrellisMoeGateUpParams) == 52);

// Staged passes rotate the grouped inputs independently for gate, up and
// down. Down stores both rotated planes in the old grouped-input buffer.
struct TrellisMoeStagedParams {
  TrellisMoeParams p;
  uint32_t projection; // 0 gate, 1 up with gate, 2 down
};
static_assert(sizeof(TrellisMoeStagedParams) == 40);
