#include "metal/abi/TrellisMoe.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/trellis.h"

// A routed slot and the shared expert have the same plane layout. Only
// the routed planes are stacked, with a full pair of signs per slot.
inline ulong trellis_sign_offset(uint slot, constant TrellisMoeParams &p) {
  return ulong(slot) * (p.input_size / 32 + p.output_size / 32);
}

struct MoeTrellisSegment {
  device const uint *tiles;
  device const uint *signs;
  device const float *scales;
  uint code, rot_in;

  bfloat project(device const bfloat *input, uint k, uint first, uint tid, threadgroup float *scratch, float scale) const {
    return bfloat(trellis_project128(input, tiles, signs, scales, code, k, rot_in, first, tid, scratch) * scale);
  }
};

inline MoeTrellisSegment moe_trellis_segment(
    constant TrellisMoeParams &p, constant TrellisMoeProjection &projection, uint expert, device const uint *slots,
    device const uint *tiles, device const uint *signs, device const float *scales,
    device const uint *shared_tiles, device const uint *shared_signs, device const float *shared_scales) {
  if (expert == p.experts)
    return {shared_tiles, shared_signs, shared_scales, projection.shared_code, projection.shared_rot_in};
  const uint slot = slots[expert];
  const ulong row = ulong(slot) * p.output_size;
  const ulong offset = (row / 16) * (p.input_size / 16) * trellis_words(projection.code);
  return {tiles + offset, signs + trellis_sign_offset(slot, p), scales + row, projection.code, projection.rot_in};
}

// A verified grouping still writes all shared routes last. Its final
// shared route marks the end of the live prefix of grouped_routes.
kernel void moe_trellis_gate_up(
    device const bfloat *input [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
    device const uint *route_rows [[buffer(2)]], device const uint *selected [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
    device const uint *gate_tiles [[buffer(6)]], device const uint *gate_signs [[buffer(7)]],
    device const float *gate_scales [[buffer(8)]], device const uint *shared_gate_tiles [[buffer(9)]],
    device const uint *shared_gate_signs [[buffer(10)]], device const float *shared_gate_scales [[buffer(11)]],
    device const uint *up_tiles [[buffer(12)]], device const uint *up_signs [[buffer(13)]],
    device const float *up_scales [[buffer(14)]], device const uint *shared_up_tiles [[buffer(15)]],
    device const uint *shared_up_signs [[buffer(16)]], device const float *shared_up_scales [[buffer(17)]],
    device bfloat *output [[buffer(18)]], constant TrellisMoeGateUpParams &params [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constant TrellisMoeParams &p = params.gate;
  if (group.y > route_rows[p.routes - 1]) return;
  const uint route = grouped_routes[group.y];
  const uint expert = selected[route];
  const uint first = group.x * TRELLIS_THREADS;
  device const bfloat *x = input + ulong(route / p.routes_per_row) * p.input_size;
  threadgroup float scratch[TRELLIS_SCRATCH];
  const auto gate = moe_trellis_segment(p, p.projection, expert, slots, gate_tiles, gate_signs, gate_scales,
                                        shared_gate_tiles, shared_gate_signs, shared_gate_scales);
  const auto up = moe_trellis_segment(p, params.up, expert, slots, up_tiles, up_signs, up_scales,
                                      shared_up_tiles, shared_up_signs, shared_up_scales);
  // Match the resident SwiGLU pass's rounding before the activation.
  const bfloat g = gate.project(x, p.input_size, first, tid, scratch, moe_expert_scale(expert_scales, expert, p.experts, 0));
  const bfloat u = up.project(x, p.input_size, first, tid, scratch, moe_expert_scale(expert_scales, expert, p.experts, 1));
  output[ulong(group.y) * p.output_size + first + tid] = bfloat(splash_silu(float(g)) * float(u));
}

kernel void moe_trellis_down(
    device const bfloat *input [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
    device const uint *route_rows [[buffer(2)]], device const uint *selected [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const float *expert_scales [[buffer(5)]],
    device const uint *tiles [[buffer(6)]], device const uint *signs [[buffer(7)]],
    device const float *scales [[buffer(8)]], device const uint *shared_tiles [[buffer(9)]],
    device const uint *shared_signs [[buffer(10)]], device const float *shared_scales [[buffer(11)]],
    device bfloat *output [[buffer(12)]], constant TrellisMoeParams &p [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (group.y > route_rows[p.routes - 1]) return;
  const uint expert = selected[grouped_routes[group.y]];
  const uint first = group.x * TRELLIS_THREADS;
  threadgroup float scratch[TRELLIS_SCRATCH];
  const auto segment = moe_trellis_segment(p, p.projection, expert, slots, tiles, signs, scales,
                                           shared_tiles, shared_signs, shared_scales);
  const float scale = moe_expert_scale(expert_scales, expert, p.experts, 2);
  output[ulong(group.y) * p.output_size + first + tid] =
      segment.project(input + ulong(group.y) * p.input_size, p.input_size, first, tid, scratch, scale);
}

// Matrix and staged experts use the same grouped rows. Gate and up
// share the input transform if their input signs match.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/trellis_staged.h"

kernel void moe_trellis_rotate_bf16(
    device const bfloat *input [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
    device const uint *route_rows [[buffer(2)]], device const uint *selected [[buffer(3)]],
    device const uint *slots [[buffer(4)]], device const uint *signs [[buffer(5)]],
    device const uint *shared_signs [[buffer(6)]], device bfloat *rotated [[buffer(7)]],
    constant TrellisMoeStagedParams &params [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 threads [[threads_per_threadgroup]]) {
  // The shared expert's last route follows all valid verified routes.
  if (group.y > route_rows[params.p.routes - 1]) return;
  rotated += ulong(group.y) * params.p.input_size;
  threadgroup float scratch[TRELLIS_SCRATCH];
  constant TrellisMoeParams &p = params.p;
  const uint route = grouped_routes[group.y];
  const uint expert = selected[route];
  const bool shared = expert == p.experts;
  const uint size = shared ? p.projection.shared_rot_in : p.projection.rot_in;
  const uint base = group.x * size;
  if (base >= p.input_size) return;
  const uint row = params.projection == 2 ? group.y : route / p.routes_per_row;
  const auto bits = shared ? shared_signs : signs + trellis_sign_offset(slots[expert], p);
  trellis_rotate_row(input + ulong(row) * p.input_size, bits, rotated, base, size, tid, threads.x, scratch);
}

// Both passes read the same grouped input and write the same expert epilogue.
template <bool Matrix>
kernel void moe_trellis_project(
    device bfloat *rotated [[buffer(0)]], device const MoeTileDescriptor *descriptors [[buffer(1)]],
    device const uint *slots [[buffer(2)]], device const float *expert_scales [[buffer(3)]],
    device const uint *tiles [[buffer(4)]], device const uint *signs [[buffer(5)]],
    device const float *scales [[buffer(6)]], device const uint *shared_tiles [[buffer(7)]],
    device const uint *shared_signs [[buffer(8)]], device const float *shared_scales [[buffer(9)]],
    device bfloat *output [[buffer(10)]], constant TrellisMoeStagedParams &params [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constant TrellisMoeParams &p = params.p;
  const MoeTileDescriptor tile = descriptors[group.y];
  // Staged passes split a 64-row descriptor across two 32-row tiles.
  const uint columns = p.output_size / TRELLIS_THREADS;
  const uint offset = Matrix ? 0 : (group.x / columns) * TRELLIS_PREFILL_ROWS;
  if (!Matrix && offset >= tile.rows) return;
  const uint rows = Matrix ? tile.rows : min(tile.rows - offset, TRELLIS_PREFILL_ROWS);
  const uint first = (Matrix ? group.x : group.x % columns) * TRELLIS_THREADS;
  const uint row = tile.first_row + offset;
  const auto segment = moe_trellis_segment(p, p.projection, tile.expert, slots, tiles, signs, scales,
                                           shared_tiles, shared_signs, shared_scales);
  const float factor = moe_expert_scale(expert_scales, tile.expert, p.experts, params.projection);
  const auto store = [&](uint r, uint c, float value) {
    const ulong index = ulong(row + r) * p.output_size + first + c;
    const bfloat v = bfloat(value * factor);
    output[index] = params.projection == 1 ? bfloat(splash_silu(float(output[index])) * float(v)) : v;
  };
  const uint k = p.input_size;
  rotated += ulong(row) * k;
  if constexpr (Matrix) {
    // The gate and down output widths are each other's input widths.
    // Both fill 128-column tiles and therefore take 64-input steps.
    threadgroup float sums[kMatrixFragmentRows * TRELLIS_THREADS];
    trellis_matrix_sums<64, 1>(rotated, segment.tiles, k, segment.code, rows, first, tid, sums);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    trellis_finish<kMatrixFragmentRows, 1, TRELLIS_THREADS / TRELLIS_MATRIX_COLUMNS>(
        rotated, segment.signs, segment.scales, segment.code, k, first, rows, tid, sums, store);
  } else {
    threadgroup half stage[kTrellisStages];
    trellis_staged<TRELLIS_PREFILL_ROWS>(rotated, segment.tiles, segment.signs, segment.scales,
                                        segment.code, k, first, rows, tid, stage, store);
  }
}

using MoeTrellisKernel = decltype(moe_trellis_project<false>);
template [[host_name("moe_trellis_staged")]] kernel MoeTrellisKernel moe_trellis_project<false>;
template [[host_name("moe_trellis_matrix")]] kernel MoeTrellisKernel moe_trellis_project<true>;
