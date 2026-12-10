// Decode projections of at most GGUF_COLUMN_ROWS live rows (ops::LinearTile::GgufColumn): a GEMV in registers on the
// column tile the MoE expert tiles of few rows run (kernels/common/gguf_column_tile.h), each lane one output column, in
// the format its tensor holds at run time. The staged tiles run a dequantize, barrier and matmul chain per 32-input
// step on padded 8-row MPP tiles, and the Apple9 register tile reads a table its producer must write, which bound a
// step of one or two live rows above DRAM: the column tile reads the live rows alone. A pipeline decodes its
// dispatch's formats alone (fused_formats, kernels/common/gguf_segments.h), which holds registers for those: against
// one pipeline of every format, Inkling-2-Mini's k (1024 x 2304) took 4-8% less time at one row in af4g64, af8g64,
// Q4_K, Q6_K and Q8_0 on a 16-core M5 Pro, its four projections in eight formats 1.4% less in all.
//
// One threadgroup: GGUF_COLUMN_SPLITS simdgroups over the same 32 columns of one of the plan's K partitions
// (ops::columnSplits, grid.y), simdgroup s summing its share [b + s P / S, b + (s + 1) P / S) of the partition's P
// groups from group b for every live row (column_dot), then simdgroup 0 adding the parts in simdgroup order, so a
// column's value depends on its K partitions alone, not on the other columns or rows. Unsplit, simdgroup 0 stores it
// as the tiles do (kernels/common/gguf_tile.h): bf16, or fp32 (the plain epilogue's logits), plus the residual, a
// one-pass gate/up's bf16(up) * silu(bf16(gate)), or a hyper-connection mix's low step of it (_l); split, it stores
// its fp32 partials and the last partition to arrive adds them in partition order (kernels/common/split_reduce.h) and
// stores the sum so.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_column {

// A tensor's planes, bound in slots (w0, w1, meta).
struct Planes {
  device uchar *w0, *w1, *meta;
};

// A threadgroup's memory: the codebook formats' pair table and each simdgroup's parts of the live rows' sums (a
// one-pass gate/up's of both tensors).
template <bool GateUp> struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][GateUp ? 2 : 1][GGUF_COLUMN_ROWS][32];
};

template <GgufEpilogue Ep, bool GateUp, class Out>
inline void project(device const bfloat *input, Planes planes, Planes up, device const bfloat *aux,
                    device Out *output, device coherent(device) float *partials, device atomic_uint *counters,
                    const GgufColumnParams p, uint tile, uint split, uint sg, uint lane,
                    threadgroup Shared<GateUp> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS, Tensors = GateUp ? 2 : 1;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  // The partition's groups, then the simdgroup's share of them.
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint first = begin + sg * (end - begin) / GGUF_COLUMN_SPLITS,
             last = begin + (sg + 1) * (end - begin) / GGUF_COLUMN_SPLITS;
  const uint column = tile * GGUF_COLUMN_COLUMNS + lane;
  float sums[Tensors][Rows];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table,
                        sums[0]);
    if constexpr (GateUp)
      column_dot<F, Rows>(input, p.rows, K, up.w0, up.w1, up.meta, column, first, last, shared.table, sums[1]);
  });
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) shared.parts[sg][t][r][lane] = sums[t][r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
#pragma unroll
  for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= p.rows) break;
      float total = 0.0f;
      for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][t][r][lane];
      sums[t][r] = total;
    }
  const uint destination = p.out_offset + column;
  if (p.splits > 1) {
    // Partials [split][row][column], a gate/up's the gate's columns then the up's at out_stride on; the last
    // partition to arrive adds them in split order (kernels/common/split_reduce.h).
    const uint width = Tensors * p.out_stride;
    const auto at = [&](uint s, uint t, uint r) { return (ulong(s) * p.rows + r) * width + t * p.out_stride + destination; };
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        partials[at(split, t, r)] = sums[t][r];
      }
    device atomic_uint *counter = counters + p.out_offset / GGUF_COLUMN_COLUMNS + tile;
    if (!split_arrive_last_simdgroup(counter, p.splits, lane)) return;
#pragma unroll
    for (ushort t = 0; t < Tensors; ++t)
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        if (r >= p.rows) break;
        sums[t][r] = split_sum(sums[t][r], split, p.splits, [&](uint s) { return partials[at(s, t, r)]; });
      }
    split_release(counter, lane);
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    const ulong at = ulong(r) * p.out_stride + destination;
    if constexpr (GateUp)
      output[at] = Out(float(bfloat(sums[1][r])) * splash_silu(float(bfloat(sums[0][r]))));
    else
      output[at] = gguf_epilogue<Ep, Out>(sums[0][r], aux, at);
  }
}

// Fused hyper-connection up projection + stream average (LinearEpilogue::HyperMix):
// all GGUF_COLUMN_SPLITS simdgroups walk K in parallel (matching gguf_column_a
// bit for bit) for each stream s = 0..3 over the tile's 32 output columns,
// accumulating normalized * sigmoid(bf16(gate)) into registers and writing the
// stream mean directly to `output` with zero gate DRAM traffic.
inline void project_hyper_mix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                              device bfloat *output, const GgufColumnParams p, uint tile, uint sg, uint lane,
                              threadgroup Shared<false> &shared) {
  constexpr ushort Rows = GGUF_COLUMN_ROWS;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint first = sg * groups / GGUF_COLUMN_SPLITS, last = (sg + 1) * groups / GGUF_COLUMN_SPLITS;
  const uint hidden = p.out_stride / HYPER_CONNECTION_MAXIMUM_STREAMS;
  const uint out_col = tile * GGUF_COLUMN_COLUMNS + lane;
  float mix_sum[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) mix_sum[r] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    for (uint stream = 0; stream < HYPER_CONNECTION_MAXIMUM_STREAMS; ++stream) {
      const uint column = stream * hidden + out_col;
      float sums[Rows];
      column_dot<F, Rows>(input, p.rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table,
                          sums);
      if (stream > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) shared.parts[sg][0][r][lane] = sums[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!sg) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          if (r >= p.rows) break;
          float total = 0.0f;
          for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][0][r][lane];
          const ulong norm_at = ulong(r) * p.out_stride + column;
          mix_sum[r] = hyper_mix_accum(mix_sum[r], float(normalized[norm_at]), float(bfloat(total)));
        }
      }
    }
  });
  if (sg) return;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r >= p.rows) break;
    output[ulong(r) * hidden + out_col] = hyper_mix_finish(mix_sum[r]);
  }
}

// A hyper-connection mix of decode's few rows whose norm runs inside its projections (GgufHyperColumnParams,
// ops::Linear::addHyperColumnMix), as hyper_connection_combine_norm, the down projection with the low step and the
// up projection with the mix compute it in three dispatches: the norm is linear in each stream's RMS inverse, so the
// down projection dots the unscaled bf16(x * norm) and its last partition to arrive scales each partition's sum by
// its stream's inverse, which it reads from the partitions' sums of squares; no threadgroup waits for the norm, and
// each reads its own partition of the streams once.
//
// Down (hyper_low): each threadgroup reads its K partition, which lies in one stream, of each row's fp32 streams, adds
// the block's output before the mix by the stream's injection weight where the mix combines, and stages bf16(x *
// norm) in threadgroup memory, two 4-input chunks a lane at a time with their loads first, for its simdgroups' dot.
// It stores its partition's sums of squares beside its partials (every tile the same bits), and column tile j below
// the streams its partition's part of injection dot j, so that the injection weights' reads spread over the grid.
// Tile 0's last arrival stores each row's stream scales.
// Up (hyper_mix_folded): simdgroup 0 loads its columns' streams, branch, injection weights, scales and norm first,
// recomputes their normalized values (bf16(x * scale * norm)) for the mix, and stores the combined streams last; tile
// 0's lane r * streams + j writes row r's injection weight j from the partitions' parts of its dot by their streams'
// scales. Every stream value is one up threadgroup's, which runs after the down projection: the streams combine in
// place, and the injection weights go to their own buffer, as the down projection reads those before the mix.
constant constexpr uint kHyperStreams = HYPER_CONNECTION_MAXIMUM_STREAMS;

struct HyperShared {
  bfloat stage[GGUF_COLUMN_ROWS][GGUF_HYPER_PARTITION];
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][1][GGUF_COLUMN_ROWS][32];
  float squares[GGUF_COLUMN_SPLITS][GGUF_COLUMN_ROWS];
  float dots[GGUF_COLUMN_SPLITS][GGUF_COLUMN_ROWS];
};

// column_dot_rows over the staged rows: group g of K at stage[r][(g - origin) * 32], which stage_rows() writes once
// the first group's weights are in flight.
template <class F, ushort Rows, class Stage>
inline void column_dot_staged(threadgroup const bfloat (*stage)[GGUF_HYPER_PARTITION], uint input_size,
                              device uchar *w0, device uchar *w1, device uchar *meta, uint column, uint g_begin,
                              uint g_end, uint origin, threadgroup half2 *tl, thread float (&sums)[Rows],
                              Stage stage_rows) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  typename F::Payload w =
      F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  stage_rows();
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];
    dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                          v[c] = lo;
                          v[4 + c] = hi;
                        });
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      threadgroup const uint4 *xr = reinterpret_cast<threadgroup const uint4 *>(&stage[r][(g - origin) * 32]);
      float sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      sums[r] += sum;
    }
  }
}

template <ushort Rows>
inline void hyper_low(device const float *streams, Planes planes, device bfloat *low,
                      device coherent(device) float *partials, device atomic_uint *counters, device const float *norm,
                      device const float *inject, device const float *weights_in, device const bfloat *branch,
                      device coherent(device) float *mix, const GgufHyperColumnParams hp, uint tile, uint split,
                      uint sg, uint lane, threadgroup HyperShared &shared) {
  constexpr uint S = kHyperStreams;
  const GgufColumnParams p = hp.column;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32, hidden = hp.hidden;
  const bool combines = hp.flags & GGUF_HYPER_COMBINES, injects = (hp.flags & GGUF_HYPER_INJECTS) && tile < S;
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint first = begin + sg * (end - begin) / GGUF_COLUMN_SPLITS,
             last = begin + (sg + 1) * (end - begin) / GGUF_COLUMN_SPLITS;
  const uint origin = begin * 32, stream = origin / hidden, k0 = first * 32, share = (last - first) * 32;
  const uint column = tile * GGUF_COLUMN_COLUMNS + lane;
  float squares[Rows], dots[Rows], w_in[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    squares[r] = dots[r] = 0.0f;
    w_in[r] = combines ? weights_in[r * S + stream] : 0.0f;
  }
  const auto stage_rows = [&]() __attribute__((always_inline)) {
    for (uint i = lane * 4; i < share; i += 256) {
      const bool two = i + 128 < share;
      const uint k = k0 + i;
      float4 n[2], inj[2], x[2][Rows];
#pragma unroll
      for (uint c = 0; c < 2; ++c) {
        if (c && !two) break;
        const uint kc = k + c * 128;
        n[c] = *reinterpret_cast<device const float4 *>(norm + kc);
        inj[c] = injects ? *reinterpret_cast<device const float4 *>(inject + ulong(tile) * K + kc) : float4(0.0f);
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          x[c][r] = *reinterpret_cast<device const float4 *>(streams + ulong(r) * K + kc);
          if (combines)
            x[c][r] += float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(r) * hidden +
                                                                         (kc - stream * hidden))) *
                       w_in[r];
        }
      }
#pragma unroll
      for (uint c = 0; c < 2; ++c) {
        if (c && !two) break;
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float4 xv = x[c][r], v = xv * n[c];
          squares[r] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
          *reinterpret_cast<threadgroup bfloat4 *>(&shared.stage[r][k + c * 128 - origin]) = bfloat4(v);
          dots[r] += inj[c].x * v.x + inj[c].y * v.y + inj[c].z * v.z + inj[c].w * v.w;
        }
      }
    }
  };
  float sums[Rows];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    column_dot_staged<F, Rows>(shared.stage, K, planes.w0, planes.w1, planes.meta, column, first, last, begin,
                               shared.table, sums, stage_rows);
  });
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    shared.parts[sg][0][r][lane] = sums[r];
    const float q = simd_sum(squares[r]), d = simd_sum(dots[r]);
    if (lane == 0) {
      shared.squares[sg][r] = q;
      shared.dots[sg][r] = d;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
  const uint destination = p.out_offset + column;
  const auto at = [&](uint s, uint r) { return (ulong(s) * p.rows + r) * p.out_stride + destination; };
  device coherent(device) float *sq_parts = mix + GGUF_HYPER_SQUARES + tile * GGUF_HYPER_SPLITS * GGUF_COLUMN_ROWS;
  device coherent(device) float *dot_parts = mix + GGUF_HYPER_DOTS + tile * GGUF_HYPER_SPLITS * GGUF_COLUMN_ROWS;
  float totals[Rows], sq[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    float d = 0.0f;
    totals[r] = sq[r] = 0.0f;
    for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) {
      totals[r] += shared.parts[s][0][r][lane];
      sq[r] += shared.squares[s][r];
      d += shared.dots[s][r];
    }
    partials[at(split, r)] = totals[r];
    if (lane == r) {
      sq_parts[split * GGUF_COLUMN_ROWS + r] = sq[r];
      if (injects) dot_parts[split * GGUF_COLUMN_ROWS + r] = d;
    }
  }
  device atomic_uint *counter = counters + p.out_offset / GGUF_COLUMN_COLUMNS + tile;
  if (!split_arrive_last_simdgroup(counter, p.splits, lane)) return;
  // Each stream's partitions are p.splits / S consecutive ones. Every load comes before any store: a store to the
  // coherent scratch orders the loads after it (8 us more a mix on a 12-core M6).
  const uint per_stream = p.splits / S;
  float q[S][Rows], t[S][Rows];
#pragma unroll
  for (uint s = 0; s < S; ++s)
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      q[s][r] = t[s][r] = 0.0f;
      for (uint u = 0; u < per_stream; ++u) {
        const uint part = s * per_stream + u;
        q[s][r] += part == split ? sq[r] : sq_parts[part * GGUF_COLUMN_ROWS + r];
        t[s][r] += part == split ? totals[r] : partials[at(part, r)];
      }
    }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    float v = 0.0f, scale_of_lane = 0.0f;
#pragma unroll
    for (uint s = 0; s < S; ++s) {
      const float scale = rsqrt(q[s][r] / hidden + kRmsEpsilon);
      v += scale * t[s][r];
      if (lane == r * S + s) scale_of_lane = scale;
    }
    low[ulong(r) * p.out_stride + destination] = gguf_epilogue<EpHyperLow, bfloat>(v, low, 0);
    if (tile == 0 && lane / S == r) mix[GGUF_HYPER_SCALES + lane] = scale_of_lane;
  }
  split_release(counter, lane);
}

template <ushort Rows>
inline void hyper_mix_folded(device const bfloat *input, Planes planes, device bfloat *output, device float *streams,
                             device const float *norm, device const float *weights_in, device const bfloat *branch,
                             device float *weights_out, device const float *mix, const GgufHyperColumnParams hp,
                             uint tile, uint sg, uint lane, threadgroup Shared<false> &shared) {
  constexpr uint S = kHyperStreams;
  const GgufColumnParams p = hp.column;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  const uint first = sg * groups / GGUF_COLUMN_SPLITS, last = (sg + 1) * groups / GGUF_COLUMN_SPLITS;
  const uint hidden = hp.hidden, width = S * hidden, out_col = tile * GGUF_COLUMN_COLUMNS + lane;
  const bool combines = hp.flags & GGUF_HYPER_COMBINES;
  const bool injects = tile == 0 && (hp.flags & GGUF_HYPER_INJECTS) && !sg && lane < Rows * S;
  // Loaded here, used only once the dots run: in flight beside the weights' loads.
  constexpr uint kPerStream = GGUF_HYPER_SPLITS / S;
  const uint per_stream = hp.down_splits / S, ir = lane / S, ij = lane % S;
  float xs[S][Rows], ws[S][Rows], scales[S][Rows], ns[S], bs[Rows], parts[S][kPerStream], part_scales[S];
  if (injects)
#pragma unroll
    for (uint s = 0; s < S; ++s) {
      part_scales[s] = mix[GGUF_HYPER_SCALES + ir * S + s];
#pragma unroll
      for (uint u = 0; u < kPerStream; ++u)
        parts[s][u] =
            u < per_stream ? mix[GGUF_HYPER_DOTS + (ij * GGUF_HYPER_SPLITS + s * per_stream + u) * GGUF_COLUMN_ROWS + ir]
                           : 0.0f;
    }
  if (!sg) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      bs[r] = combines ? float(branch[ulong(r) * hidden + out_col]) : 0.0f;
#pragma unroll
      for (uint s = 0; s < S; ++s) {
        xs[s][r] = streams[ulong(r) * width + s * hidden + out_col];
        ws[s][r] = combines ? weights_in[r * S + s] : 0.0f;
        scales[s][r] = mix[GGUF_HYPER_SCALES + r * S + s];
      }
    }
#pragma unroll
    for (uint s = 0; s < S; ++s) ns[s] = norm[s * hidden + out_col];
  }
  float mix_sum[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) mix_sum[r] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
#pragma unroll
    for (uint stream = 0; stream < S; ++stream) {
      const uint column = stream * hidden + out_col;
      float sums[Rows];
      column_dot<F, Rows>(input, Rows, K, planes.w0, planes.w1, planes.meta, column, first, last, shared.table, sums);
      if (stream > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) shared.parts[sg][0][r][lane] = sums[r];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!sg) {
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          float total = 0.0f;
          for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][0][r][lane];
          if (combines) xs[stream][r] = xs[stream][r] + bs[r] * ws[stream][r];
          const float normalized = float(bfloat(xs[stream][r] * scales[stream][r] * ns[stream]));
          mix_sum[r] = hyper_mix_accum(mix_sum[r], normalized, float(bfloat(total)));
        }
      }
    }
  });
  if (sg) return;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    output[ulong(r) * hidden + out_col] = hyper_mix_finish(mix_sum[r]);
    if (combines)
#pragma unroll
      for (uint s = 0; s < S; ++s) streams[ulong(r) * width + s * hidden + out_col] = xs[s][r];
  }
  if (!injects) return;
  float inject_dot = 0.0f;
#pragma unroll
  for (uint s = 0; s < S; ++s) {
    float e = 0.0f;
#pragma unroll
    for (uint u = 0; u < kPerStream; ++u) e += parts[s][u];
    inject_dot += part_scales[s] * e;
  }
  weights_out[lane] = 2.0f * splash_sigmoid(inject_dot / S);
}

} // namespace gguf_column

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS, K partitions), GGUF_COLUMN_THREADS threads. Bindings: input, the
// tensor's planes (w0, w1, meta), output; then the residual (_r), or a one-pass gate/up's up planes (_gate_up: the
// first are the gate's); then the split partials and counters (any buffer when unsplit) and GgufColumnParams.
#define GGUF_COLUMN_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_COLUMN_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_COLUMN_THREAD_ARGS                                                                                \
  uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_COLUMN_PLAIN(Name, Ep, Out)                                                                       \
  kernel void Name(GGUF_COLUMN_ARGS, device Out *output [[buffer(4)]], GGUF_COLUMN_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_COLUMN_THREAD_ARGS) {                      \
    threadgroup gguf_column::Shared<false> shared;                                                             \
    gguf_column::project<Ep, false, Out>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,       \
                                         counters, p, group.x, group.y, sg, lane, shared);                     \
  }
GGUF_COLUMN_PLAIN(gguf_column_a, EpNone, bfloat)
GGUF_COLUMN_PLAIN(gguf_column_a_f32, EpNone, float)
GGUF_COLUMN_PLAIN(gguf_column_l, EpHyperLow, bfloat)
kernel void gguf_column_gate_up(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                                device uchar *up_w0 [[buffer(5)]], device uchar *up_w1 [[buffer(6)]],
                                device uchar *up_meta [[buffer(7)]], GGUF_COLUMN_SPLIT_ARGS(8),
                                constant GgufColumnParams &p [[buffer(10)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<true> shared;
  gguf_column::project<EpNone, true, bfloat>(input, {w0, w1, meta}, {up_w0, up_w1, up_meta}, input, output, partials,
                                             counters, p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_r(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                          device const bfloat *residual [[buffer(5)]], GGUF_COLUMN_SPLIT_ARGS(6),
                          constant GgufColumnParams &p [[buffer(8)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  gguf_column::project<EpResidual, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, residual, output, partials,
                                                  counters, p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_u(GGUF_COLUMN_ARGS, device bfloat *output [[buffer(4)]],
                          device const bfloat *normalized [[buffer(5)]], GGUF_COLUMN_SPLIT_ARGS(6),
                          constant GgufColumnParams &p [[buffer(8)]], GGUF_COLUMN_THREAD_ARGS) {
  (void)partials;
  (void)counters;
  threadgroup gguf_column::Shared<false> shared;
  gguf_column::project_hyper_mix(input, {w0, w1, meta}, normalized, output, p, group.x, sg, lane, shared);
}
// A hyper-connection mix's down projection with its norm (gguf_column::hyper_low), grid (the rank's column tiles, K
// partitions), and its up projection with the mix from the streams (gguf_column::hyper_mix_folded), grid (hidden /
// GGUF_COLUMN_COLUMNS), each of GGUF_COLUMN_THREADS threads and compiled for one and two rows.
kernel void gguf_column_hl(device const float *streams [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                           device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                           device bfloat *low [[buffer(4)]], GGUF_COLUMN_SPLIT_ARGS(5),
                           device const float *norm [[buffer(7)]], device const float *inject [[buffer(8)]],
                           device const float *weights_in [[buffer(9)]], device const bfloat *branch [[buffer(10)]],
                           device coherent(device) float *mix [[buffer(11)]],
                           constant GgufHyperColumnParams &p [[buffer(12)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::HyperShared shared;
  if (p.column.rows == 1)
    gguf_column::hyper_low<1>(streams, {w0, w1, meta}, low, partials, counters, norm, inject, weights_in, branch, mix,
                              p, group.x, group.y, sg, lane, shared);
  else
    gguf_column::hyper_low<2>(streams, {w0, w1, meta}, low, partials, counters, norm, inject, weights_in, branch, mix,
                              p, group.x, group.y, sg, lane, shared);
}
kernel void gguf_column_hu(device const bfloat *low [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                           device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                           device bfloat *output [[buffer(4)]], device float *streams [[buffer(5)]],
                           device const float *norm [[buffer(6)]], device const float *weights_in [[buffer(7)]],
                           device const bfloat *branch [[buffer(8)]], device float *weights_out [[buffer(9)]],
                           device const float *mix [[buffer(10)]], constant GgufHyperColumnParams &p [[buffer(11)]],
                           GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  if (p.column.rows == 1)
    gguf_column::hyper_mix_folded<1>(low, {w0, w1, meta}, output, streams, norm, weights_in, branch, weights_out, mix,
                                     p, group.x, sg, lane, shared);
  else
    gguf_column::hyper_mix_folded<2>(low, {w0, w1, meta}, output, streams, norm, weights_in, branch, weights_out, mix,
                                     p, group.x, sg, lane, shared);
}
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), as gguf_decode_fused_m<rows> runs
// them on the staged tile: the threadgroup's columns pick their segment, whose planes and format they decode as the
// segment's own dispatch does, bit for bit. Grid (the segments' columns / GGUF_COLUMN_COLUMNS, K partitions).
// Bindings: input, the segments' planes, output, the split partials and counters; then GgufColumnFusedParams.
kernel void gguf_column_fused(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS,
                              device bfloat *output [[buffer(10)]], GGUF_COLUMN_SPLIT_ARGS(11),
                              constant GgufColumnFusedParams &p [[buffer(13)]], GGUF_COLUMN_THREAD_ARGS) {
  threadgroup gguf_column::Shared<false> shared;
  GGUF_SEGMENT_OF(group.x, p.cols, GGUF_COLUMN_COLUMNS);
  const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};
  gguf_column::project<EpNone, false, bfloat>(input, {w0, w1, meta}, {w0, w1, meta}, input, output, partials,
                                              counters, segment, local, group.y, sg, lane, shared);
}
#undef GGUF_COLUMN_PLAIN
#undef GGUF_COLUMN_THREAD_ARGS
#undef GGUF_COLUMN_SPLIT_ARGS
#undef GGUF_COLUMN_ARGS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
