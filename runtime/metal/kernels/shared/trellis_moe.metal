#include "metal/abi/TrellisMoe.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/trellis.h"

// Tensor file offsets need not be word aligned.
struct StagedWords {
  device const packed_uchar4 *words;
  uint operator[](uint i) const { return as_type<uint>(uchar4(words[i])); }
};

// One thread reorders one raw oQh tile. The source stripes at most 32
// tiles within a row. Signs and row scales are already in slot order.
kernel void moe_trellis_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                              device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                              constant ulong *chunks [[buffer(4)]], uint3 pos [[thread_position_in_grid]]) {
  constant MoeExpertLoadProjection &q = p.projections[pos.z];
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[pos.y], pos.z);
  const ulong local = c.local;
  device const ulong *at = sources + (ulong(pos.y) * 3 + pos.z) * 3;
  const auto src = [&](uint plane) {
    return reinterpret_cast<device const packed_uchar4 *>(staging + at[plane]);
  };
  const uint i = pos.x;
  if (i < (q.rows + q.columns) / 32)
    reinterpret_cast<device packed_uchar4 *>(c.w1 + local * q.slot_bytes[1])[i] = src(1)[i];
  if (i < q.rows)
    reinterpret_cast<device packed_uchar4 *>(c.meta + local * q.slot_bytes[2])[i] = src(2)[i];
  const uint width = q.columns / 16;
  if (i >= q.rows / 16 * width) return;
  const uint atStripe = i % width % 32, first = i - atStripe;
  const uint count = min(32u, width - first % width);
  const uint code = q.trellis_code, stride = trellis_tile_stride(q.columns);
  auto dst = reinterpret_cast<device uint *>(c.w0 + local * q.slot_bytes[0]);
  trellis_unpack_tile(dst + (i - i % stride) * code + i % stride,
                      StagedWords{src(0) + first * code + 4 * atStripe}, code, 4 * count, stride);
}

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
    constant ulong *chunks, uint part,
    device const uint *shared_tiles, device const uint *shared_signs, device const float *shared_scales) {
  if (expert == p.experts)
    return {shared_tiles, shared_signs, shared_scales, projection.shared_code, projection.shared_rot_in};
  const auto c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[expert], part);
  const uint slot = c.local;
  const auto tiles = reinterpret_cast<device const uint *>(c.w0);
  const auto signs = reinterpret_cast<device const uint *>(c.w1);
  const auto scales = reinterpret_cast<device const float *>(c.meta);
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
    device const uint *shared_gate_tiles [[buffer(6)]], device const uint *shared_gate_signs [[buffer(7)]],
    device const float *shared_gate_scales [[buffer(8)]], device const uint *shared_up_tiles [[buffer(9)]],
    device const uint *shared_up_signs [[buffer(10)]], device const float *shared_up_scales [[buffer(11)]],
    device bfloat *output [[buffer(12)]], constant TrellisMoeGateUpParams &params [[buffer(13)]],
    constant ulong *chunks [[buffer(14)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constant TrellisMoeParams &p = params.gate;
  if (group.y > route_rows[p.routes - 1]) return;
  const uint route = grouped_routes[group.y];
  const uint expert = selected[route];
  const uint first = group.x * TRELLIS_THREADS;
  device const bfloat *x = input + ulong(route / p.routes_per_row) * p.input_size;
  threadgroup float scratch[TRELLIS_SCRATCH];
  const auto gate = moe_trellis_segment(p, p.projection, expert, slots, chunks, 0,
                                        shared_gate_tiles, shared_gate_signs, shared_gate_scales);
  const auto up = moe_trellis_segment(p, params.up, expert, slots, chunks, 1,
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
    device const uint *shared_tiles [[buffer(6)]], device const uint *shared_signs [[buffer(7)]],
    device const float *shared_scales [[buffer(8)]], device bfloat *output [[buffer(9)]],
    constant TrellisMoeParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  if (group.y > route_rows[p.routes - 1]) return;
  const uint expert = selected[grouped_routes[group.y]];
  const uint first = group.x * TRELLIS_THREADS;
  threadgroup float scratch[TRELLIS_SCRATCH];
  const auto segment = moe_trellis_segment(p, p.projection, expert, slots, chunks, 2,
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
    device const uint *slots [[buffer(4)]], device const uint *shared_signs [[buffer(5)]],
    device bfloat *rotated [[buffer(6)]], constant TrellisMoeStagedParams &params [[buffer(7)]],
    constant ulong *chunks [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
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
  device const uint *bits = shared_signs;
  if (!shared) {
    const auto c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[expert], params.projection);
    bits = reinterpret_cast<device const uint *>(c.w1) + trellis_sign_offset(c.local, p);
  }
  trellis_rotate_row(input + ulong(row) * p.input_size, bits, rotated, base, size, tid, threads.x, scratch);
}

// Both passes read the same grouped input and write the same expert epilogue.
template <bool Matrix>
kernel void moe_trellis_project(
    device bfloat *rotated [[buffer(0)]], device const MoeTileDescriptor *descriptors [[buffer(1)]],
    device const uint *slots [[buffer(2)]], device const float *expert_scales [[buffer(3)]],
    device const uint *shared_tiles [[buffer(4)]], device const uint *shared_signs [[buffer(5)]],
    device const float *shared_scales [[buffer(6)]], device bfloat *output [[buffer(7)]],
    constant TrellisMoeStagedParams &params [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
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
  const auto segment = moe_trellis_segment(p, p.projection, tile.expert, slots, chunks, params.projection,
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
    alignas(16) threadgroup half stage[kTrellisStages];
    trellis_staged<TRELLIS_PREFILL_ROWS>(rotated, segment.tiles, segment.signs, segment.scales,
                                        segment.code, k, first, rows, tid, stage, store);
  }
}

using MoeTrellisKernel = decltype(moe_trellis_project<false>);
template [[host_name("moe_trellis_staged")]] kernel MoeTrellisKernel moe_trellis_project<false>;
template [[host_name("moe_trellis_matrix")]] kernel MoeTrellisKernel moe_trellis_project<true>;
