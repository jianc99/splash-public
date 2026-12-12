#pragma once

#include "metal/abi/MoE.h"

#include <metal_stdlib>
using namespace metal;

// A runtime LoRA adapter's update of a block's shared expert's gate and up (ops::MoeShape::sharedLora,
// MoeSharedLoraParams), which a shared tile adds to its bf16 up and gate values before their activation: the gate/up
// passes' _lora instances (kernels/shared/moe_gguf.metal) and the int8 up pass's (kernels/shared/moe_int8.metal)
// take one MoeSharedUpdate, the other passes none.
struct MoeSharedUpdate {
  device const bfloat *t;
  device const bfloat *gate_b;
  device const bfloat *up_b;
  MoeSharedLoraParams p;
};

// B t of one column: its row of `rank` values of B dotted with a row of t, in fp32. Out of line, as the gate/up pass's
// column and staged tiles are (moe_gate_up_column).
__attribute__((noinline)) static float moe_shared_lora_delta(device const bfloat *t, device const bfloat *b,
                                                            uint rank) {
  float sum = 0.0f;
  for (uint j = 0; j < rank; j += 4)
    sum += dot(float4(*reinterpret_cast<device const bfloat4 *>(b + j)),
               float4(*reinterpret_cast<device const bfloat4 *>(t + j)));
  return sum;
}

// A shared tile's bf16 up and gate values at `column` of token row `row` with the update added to each: B of the
// column times t of the row, in fp32.
struct MoeSharedValues {
  float up, gate;
};
inline MoeSharedValues moe_shared_update(float up, float gate, MoeSharedUpdate update, uint row, uint column) {
  device const bfloat *t = update.t + ulong(row) * update.p.t_stride;
  up += moe_shared_lora_delta(t + update.p.up_offset, update.up_b + ulong(column) * update.p.up_rank,
                              update.p.up_rank);
  gate += moe_shared_lora_delta(t + update.p.gate_offset, update.gate_b + ulong(column) * update.p.gate_rank,
                                update.p.gate_rank);
  return {up, gate};
}
