#include "ops/KernelSelection.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Trellis.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <variant>

namespace splash::ops {
namespace {

static_assert(kMaximumRegisterRows / GGUF_TABLE16_ROWS == kRegisterTableTiles,
              "a register boundary names each count of table tiles the register tile holds");
static_assert(kMaximumPairRows <= kMaximumDecodeTileRows && kMaximumRegisterRows <= kMaximumDecodeTileRows &&
                  kMaximumInt8Rows <= kMaximumDecodeTileRows,
              "the decode tiles hold every plan the pair, the register tile and the int8 tiles run");

// decodeConfigurations and Linear::storageRows rely on it: FourBitsOrMore bounds the register plan of every class, and
// a mixed gate/up pair (UnderFourBits) registers wherever both its tensors do.
constexpr bool registerBoundsHold(const RegisterBoundary &boundary) noexcept {
  const auto &rows = boundary.belowQuarters;
  const auto &fourBits = rows[size_t(FormatClass::FourBitsOrMore)];
  const auto &underFourBits = rows[size_t(FormatClass::UnderFourBits)];
  for (size_t lane = 0; lane < fourBits.size(); ++lane) {
    for (const auto &row : rows)
      if (row[lane] > fourBits[lane]) return false;
    for (const FormatClass grid : {FormatClass::GridLookup, FormatClass::GridLookupOrQ2K})
      if (underFourBits[lane] < std::min(rows[size_t(grid)][lane], fourBits[lane])) return false;
  }
  return true;
}
static_assert(kApple9Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple9Projection.prefillDecodeTileRows <= kMaximumFineStagedRows &&
                  kApple10Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple10Projection.prefillDecodeTileRows <= kMaximumStagedRows &&
                  kApple10LargeProjection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple10LargeProjection.prefillDecodeTileRows <= kMaximumStagedRows &&
                  kApple11Projection.prefillDecodeTileRows >= kMaximumDecodeTileRows &&
                  kApple11Projection.prefillDecodeTileRows <= kMaximumStagedRows,
              "a prefill chunk's decode tiles hold one row group's rows at least and their row groups' at most");
static_assert(registerBoundsHold(kApple9Projection.decodeRegister) &&
                  registerBoundsHold(kApple10Projection.decodeRegister) &&
                  registerBoundsHold(kApple11Projection.decodeRegister),
              "a class registers a grid FourBitsOrMore stages, or a mixed pair stages where its tensors register");

constexpr uint32_t kMostWeightBits16 = [] {
  uint32_t most = 0;
  for (const QuantFormat &f : kQuantFormats) most = std::max(most, f.block_bytes * 128 / f.block_elements);
  return most;
}();

constexpr uint32_t kLeastWeightBits16 = [] {
  uint32_t least = UINT32_MAX;
  for (const QuantFormat &f : kQuantFormats) least = std::min(least, f.block_bytes * 128 / f.block_elements);
  return least;
}();

uint32_t tierSplits(uint64_t grid, uint32_t k, uint32_t cores, const TierLaw &law) {
  uint32_t splits = 1;
  const auto asks = [&](const SplitTier &t) {
    return splits < t.splits && grid * splits < uint64_t{t.threadgroupsPerCore} * cores &&
           k / (2 * splits) >= t.inputs;
  };
  while ((k / 32) % (2 * splits * law.partitionSteps) == 0 && std::ranges::any_of(law.tiers, asks)) splits *= 2;
  return splits;
}

// `bits16` of 0 is unknown and counts as the most a format stores.
uint32_t columnSplits(const ColumnLaw &law, uint32_t n, uint32_t k, uint32_t bits16, uint32_t cores) {
  const uint64_t grid = n / GGUF_COLUMN_COLUMNS, bits = bits16 ? bits16 : kMostWeightBits16;
  uint32_t splits = 1;
  while (splits < law.maximumSplits && grid * splits * bits < uint64_t{law.bits16PerCore} * cores &&
         k / (2 * splits) >= law.partitionInputs && (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

// Bytes a matrix tile's threadgroup keeps in flight: each thread reads chunks of eight weights of four columns.
constexpr uint64_t matrixBytesInFlight(uint32_t bits16) noexcept {
  return uint64_t{GGUF_COLUMN_THREADS} * 4 * 8 * bits16 / (16 * 8);
}

// The same for an oQh matrix tile, whose simdgroups each read a 64-input unit of a 16-column strip.
constexpr uint64_t trellisBytesInFlight(uint32_t bits16, bool staged) noexcept {
  return uint64_t{trellis_tile_threads(staged) / 32} * 16 * 64 * bits16 / (16 * 8);
}

// The fewest partitions of `k` inputs at which `have` a partition reaches `need`, or the most `law` allows.
uint32_t splitsFrom(const MatrixLaw &law, uint64_t have, uint64_t need, uint32_t k) {
  uint32_t splits = 1;
  while (splits < law.maximumSplits && have * splits < need && k / (2 * splits) >= law.partitionInputs &&
         (k / 32) % (2 * splits) == 0)
    splits *= 2;
  return splits;
}

// The split that keeps enough bytes in flight to cover the memory latency; `bytes` is the unsplit grid's.
uint32_t latencySplits(const MatrixLaw &law, uint64_t bytes, uint32_t k, uint64_t bytesPerSecond) {
  return splitsFrom(law, bytes, bytesPerSecond / 1'000'000 * law.latencyNanoseconds / 1'000, k);
}

// One row group splits by the bytes in flight; several, which their products bound, by the threadgroups a core gets.
uint32_t matrixSplits(const MatrixLaw &law, LinearWorkload w, uint32_t bits16, uint32_t cores, uint64_t bytesPerSecond) {
  const auto [n, k] = w.matrix;
  const uint32_t tiles = n / GGUF_COLUMN_COLUMNS, groups = matrixRowGroups(w.rows).groups;
  if (groups > 1) return splitsFrom(law, uint64_t{2} * tiles * groups, uint64_t{3} * cores, k);
  return latencySplits(law, tiles * matrixBytesInFlight(bits16 ? bits16 : kMostWeightBits16), k, bytesPerSecond);
}

// The waves of a dispatch whose cores each hold `resident` threadgroups at once.
uint64_t waves(uint64_t groups, uint32_t cores, uint32_t resident) {
  return ((groups + cores - 1) / cores + resident - 1) / resident;
}

// In bits a core streams at its share of DRAM, times the cores. The last wave has a least cost.
uint64_t stagedTime(uint64_t groups, uint32_t steps, uint32_t splits, uint32_t rows, uint32_t bits16,
                    uint32_t cores, StagedOccupancy tile) {
  const uint64_t count = waves(groups, cores, tile.resident), full = (count - 1) * tile.resident * cores,
                 floor = uint64_t{count > 1 ? tile.following : tile.saturating} * cores;
  const uint64_t stepBits = uint64_t{GGUF_TILE_COLUMNS} * 32 * bits16 / 16,
                 partialBits = splits > 1 ? 2 * uint64_t{rows} * GGUF_TILE_COLUMNS * 32 : 0;
  return steps * stepBits * (full + std::max(groups - full, floor)) + groups * partialBits;
}

// The split and passes of least time; ties keep fewer partitions, then one pass.
SplitChoice waveSplits(const WaveLaw &law, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16, uint32_t cores,
                       Passes passes) {
  const uint32_t tileRows = stagedTileRows(rows);
  SplitChoice best;
  uint64_t least = UINT64_MAX;
  for (uint32_t splits = 1; splits <= law.maximumSplits && stagedTakesSplits(k, splits) &&
                            (splits == 1 || k / splits >= law.partitionInputs);
       splits *= 2) {
    const uint32_t steps = k / 32 / splits;
    const uint64_t tiles = uint64_t{n / GGUF_TILE_COLUMNS} * splits;
    if (passes != Passes::Two) {
      const uint64_t time = stagedTime(2 * tiles, steps, splits, tileRows, bits16, cores, law.gateUpPair);
      if (time < least) least = time, best = {splits, true};
    }
    if (passes != Passes::One) {
      const uint64_t time =
          (passes == Passes::Either ? 2 : 1) * stagedTime(tiles, steps, splits, tileRows, bits16, cores, law.tile);
      if (time < least) least = time, best = {splits, false};
    }
  }
  return best;
}

bool registers(const RegisterBoundary &boundary, FormatClass formatClass, uint32_t tiles, uint64_t columnTiles,
               uint32_t cores) {
  return tiles <= kMaximumRegisterRows / GGUF_TABLE16_ROWS &&
         4 * columnTiles * tiles < uint64_t{boundary.belowQuarters[size_t(formatClass)][tiles - 1]} * cores;
}

// Several row groups split as one group over as many times the columns, since each group stores its own partials.
LinearConfig staged(const ProjectionCalibration &p, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16,
                    uint32_t cores, Passes passes) {
  const bool fine = p.fineStagedRows;
  const StagedRowGroups groups = stagedRowGroups(std::min(rows, fine ? kMaximumFineStagedRows : kMaximumStagedRows), fine);
  const SplitChoice choice = splitsFor(p.stagedSplits, groups.groups * n, k, groups.groups > 1 ? groups.rows : rows,
                                       bits16, cores, passes);
  return {.tile = LinearTile::GgufStaged, .splits = choice.splits, .oneGateUpPass = choice.onePass, .fineRows = fine};
}

// Zero bits means float segments alone or unknown formats: those never take the 16-row tile.
bool sixteenRowLane(const ProjectionCalibration &p, uint32_t bits16) {
  return bits16 && bits16 < p.sixteenRowBelowBits16;
}

// A gate/up pair takes the 16-row tile only where both its tensors' own plans do.
LinearConfig stagedProjection(const KernelCalibration &calibration, LinearWorkload w, const UnitFormats &unit,
                              std::span<const UnitFormats> pairTensors) {
  const auto [n, k] = w.matrix;
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores;
  const uint32_t tiles = tableTiles(w.rows);
  const bool gateUp = w.epilogue == LinearEpilogue::GateUp,
             onePass = gateUp && unit.oneFormat && unit.decodeInt8Takes() && cores >= p.onePassFromCores &&
                       w.rows <= kMaximumPairRows;
  const SegmentFormats &segments = unit.segments;
  if (segments.registerTakes &&
      registers(p.decodeRegister, segments.formatClass, tiles, (onePass ? 2 : 1) * uint64_t{n / GGUF_TILE_COLUMNS},
                cores))
    return {.tile = LinearTile::GgufRegister,
            .splits = splitsFor(p.registerSplits, n, k, w.rows, segments.weightBits16, cores).splits};
  LinearConfig config = staged(p, n, k, w.rows, segments.weightBits16, cores, onePass ? Passes::Either : Passes::Two);
  config.spread = cores >= p.spreadFromCores;
  config.sixteenRows =
      tiles == 1 && config.splits == 1 &&
      (gateUp ? w.rows > GGUF_COLUMN_ROWS && !pairTensors.empty() &&
                    std::all_of(pairTensors.begin(), pairTensors.end(),
                                [&](const UnitFormats &tensor) {
                                  return stagedProjection(calibration, {w.matrix, w.rows}, tensor, {}).sixteenRows;
                                })
              : sixteenRowLane(p, segments.weightBits16));
  return config;
}

// Units the int8 decode tiles take stay off the matrix tile, which has no int8 form of their codes.
bool runsMatrix(const KernelCalibration &calibration, uint32_t k, const UnitFormats &unit) noexcept {
  return calibration.matmulLanes == MatmulLanes::Quads && k / 32 >= GGUF_COLUMN_SPLITS && !unit.decodeInt8Takes();
}

// On Apple9 fused tensors past one staged tile go to the prefill tile: staged row groups take a dispatch per tensor.
LinearConfig bf16Projection(const KernelCalibration &calibration, StepKind step, LinearWorkload w,
                            const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  const auto [n, k] = w.matrix;
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores;
  const bool matrix = runsMatrix(calibration, k, unit);
  const bool keepMatrix = step == StepKind::Decode && unit.keepDecodeMatrix;
  if ((matrix ? !keepMatrix && prefillTakes(calibration, w.rows, w.matrix, unit)
              : w.rows > decodeTileRows(p, step)) ||
      (p.fineStagedRows && unit.fused && w.epilogue == LinearEpilogue::None && w.rows > kMostFineGroupRows))
    return {.tile = LinearTile::GgufPrefill};
  const bool gateUp = w.epilogue == LinearEpilogue::GateUp;
  // The column tile's only gate/up form is one format in one pass, and it reads no split planes.
  if (w.rows <= GGUF_COLUMN_ROWS && !unit.segments.split && w.epilogue != LinearEpilogue::UpWithGate &&
      (!gateUp || unit.oneFormat))
    return {.tile = LinearTile::GgufColumn,
            .splits = columnSplits(p.columnSplits, n, k, unit.segments.weightBits16, cores),
            .oneGateUpPass = gateUp};
  if (matrix)
    return {.tile = LinearTile::GgufMatrix,
            .splits = matrixSplits(p.matrixSplits, w, unit.segments.weightBits16, cores,
                                   calibration.memoryBytesPerSecond)};
  return stagedProjection(calibration, w, unit, pairTensors);
}

bool int8PrefillHolds(const KernelCalibration &calibration, LinearMatrix m, const SegmentFormats &formats) noexcept {
  return std::min(m.outputSize, m.inputSize) >= kPrefillInt8Side &&
         formats.prefillInt8Inputs >= calibration.projection.prefillInt8Inputs;
}
bool int8PrefillTakes(const KernelCalibration &calibration, LinearWorkload w, const SegmentFormats &formats) noexcept {
  const uint32_t rowTiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  return int8PrefillHolds(calibration, w.matrix, formats) &&
         (!formats.prefillLookups || uint64_t{w.matrix.outputSize / 32} * rowTiles >=
                                         uint64_t{kPrefillLookupTiles} * calibration.cores);
}

// A decode step takes the int8 tiles at every row count from decodeInt8FromRows, whatever lanes share it.
bool decodeInt8(const ProjectionCalibration &p, StepKind step, LinearWorkload w, const LinearConfig &config) noexcept {
  const uint32_t storage = stagedStorageRows(w.rows, config.sixteenRows);
  return config.tile == LinearTile::GgufStaged && decodeInt8TakesSplits(w.matrix.inputSize, config.splits) &&
         storage >= p.decodeInt8FromRows && (step == StepKind::Decode || storage <= kMaximumInt8Rows);
}

} // namespace

bool int8PrefillPaths(const KernelCalibration &calibration, Int8Activations int8Activations,
                      StepKind step) noexcept {
  return int8Activations != Int8Activations::Off && calibration.projection.prefillInt8Inputs != kNever &&
         step == StepKind::Prefill;
}

uint32_t decodeTileRows(const ProjectionCalibration &p, StepKind step) noexcept {
  return step == StepKind::Decode ? std::max(kMaximumStagedRows, p.prefillDecodeTileRows) : p.prefillDecodeTileRows;
}

// Decided by the last row count of the plan's class (decodeRowClasses), so that no class holds both tiles.
bool prefillTakes(const KernelCalibration &calibration, uint32_t rows, LinearMatrix matrix,
                  const UnitFormats &unit) noexcept {
  const MatrixLaw &law = calibration.projection.matrixSplits;
  const uint32_t most = rows <= kMaximumStagedRows ? stagedTileRows(rows) : (rows + 63) / 64 * 64;
  const bool deep = matrix.inputSize >= law.deepInputs;
  if (most <= std::max(kMatrixGroupRows, deep ? law.rowsPerByte * unit.segments.weightBits16 / 128 : 0)) return false;
  const uint32_t whole = gguf_prefill_most_whole_groups(most), groups = gguf_prefill_groups(most, whole);
  const bool light = deep && (unit.segments.lightDecode || !whole) && groups > 1;
  return uint64_t{matrix.outputSize / GGUF_TILE_COLUMNS} * groups >=
         uint64_t{light ? law.lightFromThreadgroups : law.prefillFromThreadgroups} * calibration.cores;
}

bool decodeInt8TakesSplits(uint32_t k, uint32_t splits) noexcept {
  return k % GGUF_ROTATION_BLOCK == 0 && splits && (k / 32) % (splits * kQuantFormats[GGUF_FMT_PQ20].meta_groups) == 0;
}

SegmentFormats segmentFormats(std::span<const Projection *const> projections) noexcept {
  SegmentFormats formats{.decodeInt8Takes = true, .prefillInt8Inputs = UINT32_MAX, .matrixInt8Takes = true,
                         .int8Teams = true};
  bool grid = true, q2k = false, fourBits = true;
  uint32_t bits16 = 0, count = 0, quantized = 0;
  for (const Projection *p : projections) {
    if (!p) continue;
    uint64_t weights = 0, bytes = 0;
    for (const QuantizedSegment &s : p->blocks().segments) {
      if (s.isFloat()) continue;
      const uint32_t format = s.formatId;
      grid &= gridLookup(format) || format == GGUF_FMT_Q2K;
      q2k |= format == GGUF_FMT_Q2K;
      fourBits &= quant_four_bits(format);
      formats.lightDecode &= lightDecode(format);
      formats.registerTakes &= quant_register_tensor(format, s.inputSize);
      formats.decodeInt8Takes &= quant_decode_int8_format(format);
      const bool lookups = quant_prefill_int8_stage_format(s.kernelFormat()),
                 wholeStages = s.inputSize % GGUF_PREFILL_INT8_STAGE_INPUTS == 0;
      formats.prefillInt8Inputs = std::min(
          formats.prefillInt8Inputs, lookups && !wholeStages ? 0 : quant_prefill_int8_inputs(s.kernelFormat()));
      formats.prefillLookups |= lookups;
      formats.matrixInt8Takes &= quant_prefill_int8_plane_format(s.kernelFormat());
      formats.int8Teams &= quant_prefill_int8_team_format(s.kernelFormat());
      formats.split |= s.codes == QuantizedSegment::Codes::Split || s.codes == QuantizedSegment::Codes::Leading;
      const uint64_t n = uint64_t{s.outputSize} * s.inputSize;
      weights += n;
      bytes += n * s.format().block_bytes / s.format().block_elements;
      ++quantized;
    }
    bits16 += weights ? uint32_t(128 * bytes / weights) : 0;
    ++count;
  }
  if (!quantized) return {};
  formats.formatClass = grid       ? (q2k ? FormatClass::GridLookupOrQ2K : FormatClass::GridLookup)
                        : fourBits ? FormatClass::FourBitsOrMore
                                   : FormatClass::UnderFourBits;
  formats.weightBits16 = bits16 / count;
  return formats;
}

UnitFormats unitFormats(std::span<const Projection *const> projections) noexcept {
  const Projection *up = projections[0], *gate = projections.size() == 2 ? projections[1] : nullptr;
  if (!up) return {};
  const std::vector<QuantizedSegment> &segments = up->blocks().segments;
  UnitFormats unit{.segments = segmentFormats(projections), .rotated = up->rotation && (!gate || gate->rotation)};
  if (gate) {
    const std::vector<QuantizedSegment> &gates = gate->blocks().segments;
    unit.oneFormat = segments.size() == 1 && gates.size() == 1 && !segments.front().isFloat() &&
                     segments.front().formatId == gates.front().formatId;
    return unit;
  }
  unit.fused = up->destination == FloatOutput::BFloat16 && !up->planOutputs() &&
               std::ranges::count_if(segments, [](const QuantizedSegment &s) { return !s.isFloat(); }) > 1;
  unit.keepDecodeMatrix = unit.fused && up->keepDecodeMatrix;
  return unit;
}

UnitFormats unitFormats(const ProjectionShape &shape) noexcept {
  return {.segments = shape.formats, .rotated = shape.rotated};
}

SplitChoice splitsFor(const SplitLaw &law, uint32_t n, uint32_t k, uint32_t rows, uint32_t bits16, uint32_t cores,
                      Passes passes) noexcept {
  if (const TierLaw *tiers = std::get_if<TierLaw>(&law))
    return {tierSplits(n / GGUF_TILE_COLUMNS, k, cores, *tiers), false};
  return waveSplits(std::get<WaveLaw>(law), n, k, rows, bits16 ? bits16 : kMostWeightBits16, cores, passes);
}

static bool int8AtAnyRows(const KernelCalibration &calibration, Int8Activations int8Activations, LinearWorkload w,
                          const SegmentFormats &formats) noexcept {
  return int8Activations == Int8Activations::EveryStep && formats.matrixInt8Takes &&
         int8PrefillHolds(calibration, w.matrix, formats);
}
static LinearConfig int8PrefillConfig(const KernelCalibration &calibration, LinearWorkload w,
                                      const SegmentFormats &formats) noexcept {
  const uint64_t tiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  // A pair in one pass is a team already.
  const bool teams =
      calibration.projection.int8Teams && formats.int8Teams && w.epilogue != LinearEpilogue::GateUp;
  return {.tile = LinearTile::GgufPrefillInt8,
          .splits = teams ? tierSplits(w.matrix.outputSize / 32 * tiles, w.matrix.inputSize, calibration.cores,
                                       {kInt8TeamTiers})
                          : 1};
}
static LinearConfig int8StepTile(const KernelCalibration &calibration, LinearWorkload w,
                                 const SegmentFormats &formats) noexcept {
  return w.rows <= kMatrixGroupRows ? LinearConfig{.tile = LinearTile::GgufMatrixInt8}
                                    : int8PrefillConfig(calibration, w, formats);
}

// Past the decode tiles' rows an int8 decode unit still stages, to keep int8 activations whatever lanes share the step.
LinearConfig selectProjection(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                              LinearWorkload w, const UnitFormats &unit, std::span<const UnitFormats> pairTensors) {
  if (int8AtAnyRows(calibration, int8Activations, w, unit.segments))
    return int8StepTile(calibration, w, unit.segments);
  const LinearConfig config = bf16Projection(calibration, step, w, unit, pairTensors);
  if (int8Activations == Int8Activations::Off) return config;
  const bool decodeTiles = w.rows <= decodeTileRows(calibration.projection, step);
  if (!decodeTiles && int8PrefillPaths(calibration, int8Activations, step) &&
      int8PrefillTakes(calibration, w, unit.segments))
    return int8PrefillConfig(calibration, w, unit.segments);
  if (!unit.decodeInt8Takes()) return config;
  LinearConfig int8 = decodeTiles ? config : stagedProjection(calibration, w, unit, pairTensors);
  int8.decodeInt8 = decodeInt8(calibration.projection, step, w, int8);
  return int8.decodeInt8 ? int8 : config;
}

// The matrix tile decodes weights itself; more rows go to the prefill tile, which decodes each weight once per tile.
LinearConfig trellisProjection(const KernelCalibration &calibration, LinearWorkload w, uint32_t bits16) noexcept {
  const ProjectionCalibration &p = calibration.projection;
  const auto [n, k] = w.matrix;
  if (w.rows > kMaximumDecodeTileRows) return {.tile = LinearTile::GgufPrefill, .splits = 1};
  return {.tile = LinearTile::GgufMatrix,
          .splits = latencySplits(p.matrixSplits,
                                  n / TRELLIS_OUTPUT_BLOCK * trellisBytesInFlight(bits16, trellisStaged(calibration)),
                                  k, calibration.memoryBytesPerSecond)};
}

// Unknown bits per weight count as the most a format stores, which gives the most splits in each pass mode.
std::vector<LinearConfig> decodeConfigurations(const KernelCalibration &calibration, Int8Activations int8Activations,
                                               StepKind step, LinearWorkload w, const UnitFormats &unit) {
  const ProjectionCalibration &p = calibration.projection;
  const uint32_t cores = calibration.cores, n = w.matrix.outputSize, k = w.matrix.inputSize;
  UnitFormats named = unit;
  named.segments.formatClass = FormatClass::FourBitsOrMore;
  named.segments.weightBits16 = 0;
  std::vector<LinearConfig> configurations{bf16Projection(calibration, step, w, named, {})};
  // Past the first row group the weights, which the shape does not tell, choose matrix or prefill tile: list both.
  if (runsMatrix(calibration, k, unit) && w.rows > kMatrixGroupRows)
    configurations = {{.tile = LinearTile::GgufMatrix}, {.tile = LinearTile::GgufPrefill}};
  if (int8Activations == Int8Activations::EveryStep && int8PrefillHolds(calibration, w.matrix, unit.segments))
    configurations.push_back(int8StepTile(calibration, w, unit.segments));
  if (configurations.front().tile == LinearTile::GgufColumn)
    configurations.front().splits = columnSplits(p.columnSplits, n, k, kLeastWeightBits16, cores);
  if (w.epilogue == LinearEpilogue::GateUp && w.rows <= GGUF_COLUMN_ROWS)
    configurations.push_back({.tile = LinearTile::GgufColumn,
                              .splits = columnSplits(p.columnSplits, n, k, kLeastWeightBits16, cores),
                              .oneGateUpPass = true});
  if (configurations.front().tile == LinearTile::GgufMatrix) {
    configurations.front().splits =
        matrixSplits(p.matrixSplits, w, kLeastWeightBits16, cores, calibration.memoryBytesPerSecond);
    return configurations;
  }
  if (registers(p.decodeRegister, FormatClass::FourBitsOrMore, tableTiles(w.rows), n / GGUF_TILE_COLUMNS, cores))
    configurations.push_back(staged(p, n, k, w.rows, 0, cores, Passes::Two));
  // One of several tensors may run the prefill tile where the shape's stages.
  named.fused = true;
  const LinearConfig fused = bf16Projection(calibration, step, w, named, {});
  if (fused.tile == LinearTile::GgufPrefill && fused != configurations.front()) configurations.push_back(fused);
  if (w.epilogue == LinearEpilogue::GateUp && unit.decodeInt8Takes() && cores >= p.onePassFromCores &&
      w.rows <= kMaximumPairRows)
    configurations.push_back(staged(p, n, k, w.rows, 0, cores, Passes::One));
  if (int8Activations != Int8Activations::Off && unit.decodeInt8Takes()) {
    const std::vector<LinearConfig> stagedForms =
        w.rows > decodeTileRows(p, step) ? std::vector{staged(p, n, k, w.rows, 0, cores, Passes::Two)} : configurations;
    for (LinearConfig config : stagedForms) {
      while (config.splits > 1 && !decodeInt8TakesSplits(k, config.splits)) config.splits /= 2;
      config.decodeInt8 = decodeInt8(p, step, w, config);
      if (config.decodeInt8) configurations.push_back(config);
    }
  }
  return configurations;
}

// Whole groups compute no padding rows; short ones give more threadgroups where whole ones would leave cores idle.
uint32_t prefillWholeGroups(const KernelCalibration &calibration, uint32_t rows, uint32_t columns) noexcept {
  const uint32_t whole = gguf_prefill_most_whole_groups(rows);
  const uint64_t threadgroups = uint64_t{columns / GGUF_TILE_COLUMNS} * gguf_prefill_groups(rows, whole);
  return threadgroups < uint64_t{kPrefillWholeFromThreadgroups} * calibration.cores ? 0 : whole;
}

namespace {

// The memory rate the matmuls need for these weights, in percent of what the device delivers; 0 if it reports none.
uint64_t prefillMemoryDemand(const KernelCalibration &calibration, uint32_t format) noexcept {
  if (!calibration.memoryBytesPerSecond) return 0;
  const uint64_t weightGroups = calibration.cores * calibration.projection.operationsPerSecond /
                                (uint64_t{2} * GGUF_PREFILL_GROUP_ROWS * 32);
  return 100 * weightGroups * quant_plane_bytes(format) / calibration.memoryBytesPerSecond;
}

} // namespace

uint32_t prefillWalk(const KernelCalibration &calibration, uint32_t format, uint32_t groups) noexcept {
  const uint64_t demand = prefillMemoryDemand(calibration, format);
  return groups <= (demand >= 200 ? 4U : demand >= 100 ? 3U : 2U) ? groups : 2;
}

// Worth it only for weights that outrun the memory. Formats under 8 bits have no shared-stage kernels.
bool prefillSharesStage(const KernelCalibration &calibration, uint32_t format, uint32_t rows, uint32_t columns,
                        uint32_t k) noexcept {
  const SharedStageLaw &law = calibration.projection.prefillSharedStage;
  const uint64_t demand = prefillMemoryDemand(calibration, format);
  const uint32_t groups = gguf_prefill_groups(rows, gguf_prefill_most_whole_groups(rows));
  const uint32_t tiles = (rows + GGUF_PREFILL_SHARED_ROWS - 1) / GGUF_PREFILL_SHARED_ROWS;
  const bool again = demand >= 200 ? groups > law.ownGroups
                                   : demand >= 100 && k / 32 * quant_plane_bytes(format) > law.cachedRowBytes &&
                                         groups > 2 * tiles;
  return again && quant_wide_format(format) &&
         uint64_t{tiles} * (columns / GGUF_TILE_COLUMNS) >= uint64_t{law.fromThreadgroups} * calibration.cores;
}

// Row tiles per column walk. A last block of 9 to 15 row tiles runs badly, so such a chunk keeps 8.
uint32_t int8PrefillWalk(const KernelCalibration &calibration, uint32_t rows, uint32_t k,
                         uint32_t kernelFormat) noexcept {
  if (quant_prefill_int8_byte_format(kernelFormat)) return 2 * GGUF_PREFILL_INT8_BYTE_TILES;
  if (k <= kShortWalkInputs) return 4;
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  if (calibration.projection.int8PairsRowTiles && quant_prefill_int8_plane_format(kernelFormat) &&
      (tiles % 32 <= 8 || tiles % 32 >= 16))
    return 32;
  return 8;
}

// Row tiles stacked in one threadgroup read their columns' weights from that core's cache.
uint32_t int8PrefillStack(const KernelCalibration &calibration, uint32_t rows, uint32_t columns, uint32_t k,
                          uint32_t kernelFormat) noexcept {
  const ProjectionCalibration &law = calibration.projection;
  const uint64_t cores = calibration.cores, weights = uint64_t{columns} * k,
                 across = columns / GGUF_TILE_COLUMNS * GGUF_PREFILL_INT8_SIMDGROUPS;
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  if (!quant_prefill_int8_plane_format(kernelFormat)) {
    const uint32_t most = quant_prefill_int8_byte_format(kernelFormat) ? GGUF_PREFILL_INT8_BYTE_TILES
                                                                       : GGUF_PREFILL_INT8_STAGE_TILES,
                   groups = (tiles + most - 1) / most;
    return (tiles + groups - 1) / groups;
  }
  const bool pays = across >= law.int8StackWaves * cores || weights >= law.int8WholeStackWeights * cores;
  if (pays && (tiles == 3 || tiles == 5 || tiles == 7)) return tiles;
  return law.int8PairsRowTiles && k > kShortWalkInputs && tiles % 2 == 0 ? 2 : 1;
}

Int8PrefillThreadgroup int8PrefillThreadgroup(const KernelCalibration &calibration, uint32_t rows, uint32_t columns,
                                              uint32_t k, uint32_t kernelFormat, uint32_t team) noexcept {
  if (team == 1) {
    const uint32_t stack = int8PrefillStack(calibration, rows, columns, k, kernelFormat);
    const bool strips = quant_prefill_int8_byte_format(kernelFormat) ||
                        (stack == 1 && quant_prefill_int8_plane_format(kernelFormat));
    return {stack, strips ? GGUF_PREFILL_INT8_SIMDGROUPS : 1};
  }
  // Two teams of two share weights, one above the other, but none beside a half tile's, which waits at another barrier.
  const uint32_t tiles = (rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
  const bool half = (rows - 1) % GGUF_PREFILL_INT8_ROWS < GGUF_FRAGMENT_ROWS;
  if (team == 2 && tiles % 2 == 0) return {half ? 1U : 2U, 1};
  return {1, team == 2 ? 2U : 1U};
}

bool int8PairTakes(const KernelCalibration &calibration, uint32_t rows, const Projection &gate,
                   const Projection &up) noexcept {
  constexpr uint32_t kMostRows = 512;
  const std::vector<QuantizedSegment> &g = gate.blocks().segments, &u = up.blocks().segments;
  return calibration.projection.int8Teams && rows <= kMostRows && g.size() == 1 && u.size() == 1 &&
         !g.front().isFloat() && g.front().kernelFormat() == u.front().kernelFormat() &&
         quant_prefill_int8_team_format(u.front().kernelFormat()) && !gate.rotation && !up.rotation &&
         !gate.planeInputs() && !up.planeInputs();
}

FloatPlan selectFloatPlan(const KernelCalibration &calibration, uint32_t rows, uint32_t outputSize, uint32_t formatId,
                          uint32_t inputSize) noexcept {
  const FloatTileCalibration &f = calibration.floatTile;
  const uint64_t tiles =
      uint64_t{floatTileRows(calibration, rows)} * ((outputSize + GGUF_FLOAT_NA_COLUMNS - 1) / GGUF_FLOAT_NA_COLUMNS);
  // The grid in half tiles per core.
  const uint32_t halves = formatId == GGUF_FMT_BF16                 ? f.bf16Halves
                          : formatId == QuantizedSegment::kFloat32 ? f.f32Halves
                                                                   : f.quantizedRowsHalves;
  const bool accelerator =
      tiles && 2 * tiles >= uint64_t{halves} * calibration.cores && floatAcceleratorRuns(rows, inputSize);
  return {accelerator ? FloatTile::NeuralAccelerator : FloatTile::Simdgroup,
          uint64_t{rows} * inputSize * sizeof(uint16_t) >= f.rowsFirstFromBytes};
}

uint32_t floatTileRows(const KernelCalibration &calibration, uint32_t rows) noexcept {
  const bool accelerators = calibration.matmulLanes == MatmulLanes::Quads;
  return accelerators && rows >= calibration.floatTile.minimumRows
             ? (rows + GGUF_FLOAT_NA_ROWS - 1) / GGUF_FLOAT_NA_ROWS
             : 0;
}

uint32_t moeRouterFormat(std::span<const BlockMoeWeights *const> blocks) noexcept {
  // Routers per format, F32 counted one past the GGUF formats.
  std::array<uint32_t, GGUF_FMT_COUNT + 1> routers{};
  for (const BlockMoeWeights *block : blocks) ++routers[std::min<uint32_t>(block->router.formatId, GGUF_FMT_COUNT)];
  const auto router = std::max_element(routers.begin(), routers.end());
  return *router && router < routers.end() - 1 ? uint32_t(router - routers.begin()) : QuantizedSegment::kFloat32;
}

uint32_t moeInt8Routes(std::span<const BlockMoeWeights *const> blocks) noexcept {
  if (std::ranges::none_of(blocks, [](const BlockMoeWeights *block) { return moeInt8GateUp(*block); })) return 0;
  return std::ranges::all_of(blocks, [](const BlockMoeWeights *block) { return moeInt8Down(*block); })
             ? kInt8PassRoutesPerExpert
             : kInt8GateUpRoutesPerExpert;
}

bool moeGridLookupExperts(std::span<const BlockMoeWeights *const> blocks) noexcept {
  size_t lookups = 0;
  for (const BlockMoeWeights *block : blocks)
    for (const BlockExpertProjection *projection : {&block->gate, &block->up, &block->down})
      lookups += gridLookup(projection->routed.formatId);
  return 2 * lookups > 3 * blocks.size();
}

// Staged experts take 8-row tiles while an expert averages at most one row; int8 passes need enough routes to pay.
MoeConfig selectMoe(const KernelCalibration &calibration, Int8Activations int8Activations, StepKind step,
                    const MoeShape &shape, uint32_t routerFormat, uint32_t rows) noexcept {
  const uint64_t routes = uint64_t{rows} * shape.expertsPerToken;
  MoeConfig config;
  config.router = selectFloatPlan(calibration, rows, shape.experts, routerFormat, shape.hiddenSize);
  if (calibration.matmulLanes == MatmulLanes::Quads && !shape.trellisExperts) {
    config.expertTile = MoeExpertTile::M32;
    config.matrixTile = true;
    config.int8Passes = shape.int8Routes && int8PrefillPaths(calibration, int8Activations, step) &&
                        rows > kMaximumDecodeTileRows && routes >= uint64_t{shape.int8Routes} * shape.experts;
    const uint32_t downColumns = shape.hiddenSize / GGUF_TILE_COLUMNS;
    config.chainedPasses = !config.int8Passes &&
                           rows <= (shape.gridLookupExperts ? calibration.moe.gridChainedRows
                                                            : calibration.moe.matrixChainedRows) &&
                           downColumns <= MOE_CHAINED_MAX_DOWN_COLUMNS;
    // A down threadgroup's walk of K is short against its start, so on a busy grid each runs several column tiles.
    const uint64_t downThreadgroups =
        uint64_t{rows} * shape.routesPerToken() / uint32_t(MoeExpertTile::M32) * downColumns;
    if (!config.chainedPasses && shape.expertIntermediateSize <= calibration.moe.wideDownInputs &&
        downThreadgroups >= uint64_t{calibration.moe.wideDownFromThreadgroups} * calibration.cores)
      config.downColumnTiles = kMoeDownColumnTiles;
    return config;
  }
  config.expertTile = routes <= shape.experts ? MoeExpertTile::M8 : MoeExpertTile::M32;
  // Beyond 32 rows on 8-row tiles separate passes are faster.
  config.chainedPasses = step == StepKind::Decode && rows <= kMaximumDecodeTileRows &&
                         (config.expertTile == MoeExpertTile::M32 || rows <= uint32_t(MoeExpertTile::M32)) &&
                         shape.hiddenSize / GGUF_TILE_COLUMNS <= MOE_CHAINED_MAX_DOWN_COLUMNS;
  // Trellis passes gather every step, unchained, on tiles of whole 16-row fragments.
  if (shape.trellisExperts) {
    config.trellisStaged = trellisStaged(calibration);
    config.chainedPasses = false;
    if (config.expertTile == MoeExpertTile::M8) config.expertTile = MoeExpertTile::M16;
    config.trellisWide = config.expertTile == MoeExpertTile::M32 && rows >= calibration.moe.trellisWideRows;
  }
  return config;
}

} // namespace splash::ops
