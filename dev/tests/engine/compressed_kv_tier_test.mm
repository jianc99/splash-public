// Unit tests + native Apple Silicon VideoToolbox Media Engine benchmarks for
// splash::kv::VideoToolboxKvCodec, splash::model::CompressedKvStore, and
// splash::engine::BasicCompressedKvTier<HostKvPages>.

#include "HostKvPages.hpp"
#include "TestChecks.hpp"
#include "engine/CompressedKvTier.hpp"
#include "engine/KvPageTier.hpp"
#include "model/CompressedKvStore.hpp"
#include "model/SlotFile.hpp"
#include "model/SsdReaders.hpp"
#include "ops/Q4KvCodec.hpp"
#include "ops/VideoToolboxKvCodec.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>
#include <thread>
#include <vector>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace splash;
using engine::BasicCompressedKvTier;
using engine::BasicKvPageTier;
using engine::KvTransfer;
using engine::WriteClass;
using kv::CompressedKvChunk;
using kv::KvBatchInput;
using kv::VideoToolboxKvCodec;
using kv::VideoToolboxKvConfig;
using model::CompressedKvStore;
using model::DiskBudget;
using model::SlotFile;
using splash::test::require;

namespace {

inline float bf16ToF32(uint16_t b) noexcept { return std::bit_cast<float>(uint32_t{b} << 16); }

inline uint16_t f32ToBf16(float f) noexcept {
  uint32_t u = std::bit_cast<uint32_t>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

KvBatchInput makeRealisticBatch(const kv::Layout &layout, uint32_t pageCount, bool preserveSinks, uint32_t seed = 42) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const uint32_t layers = layout.attentionLayers;
  const uint32_t rows = pageCount * kv::kPageTokens;
  const uint32_t cols = layout.kvHeads * layout.headDimension;

  KvBatchInput batch;
  batch.pageCount = pageCount;
  batch.preserveSinks = preserveSinks;
  batch.keys.resize(layers);
  batch.values.resize(layers);
  batch.kScales.resize(layers);
  batch.vScales.resize(layers);
  batch.index.resize(layers);

  for (uint32_t l = 0; l < layers; ++l) {
    std::vector<float> kChanScale(cols), vChanScale(cols);
    for (uint32_t c = 0; c < cols; ++c) {
      kChanScale[c] = (c % 37 == 0) ? 24.0f : ((c % 11 == 0) ? 4.5f : 0.8f);
      vChanScale[c] = (c % 53 == 0) ? 12.0f : 0.7f;
    }

    std::vector<float> kF32(static_cast<size_t>(rows) * cols);
    std::vector<float> vF32(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
      const float sinkBoost = (r < 4) ? 8.0f : 1.0f;
      for (uint32_t c = 0; c < cols; ++c) {
        const float freq = 0.005f * static_cast<float>((c % layout.headDimension) + 1);
        const float rope = std::sin(static_cast<float>(r) * freq + static_cast<float>(l) * 0.7f);
        kF32[static_cast<size_t>(r) * cols + c] =
            sinkBoost * kChanScale[c] * (0.72f * rope + 0.28f * norm(rng));
        vF32[static_cast<size_t>(r) * cols + c] =
            sinkBoost * vChanScale[c] *
            (0.55f * std::cos(static_cast<float>(r) * 0.015f + static_cast<float>(c) * 0.1f) + 0.45f * norm(rng));
      }
    }

    if (layout.format == kv::Format::BFloat16) {
      batch.keys[l].resize(static_cast<size_t>(rows) * cols * 2);
      batch.values[l].resize(static_cast<size_t>(rows) * cols * 2);
      auto *kd = reinterpret_cast<uint16_t *>(batch.keys[l].data());
      auto *vd = reinterpret_cast<uint16_t *>(batch.values[l].data());
      for (size_t i = 0; i < kF32.size(); ++i) {
        kd[i] = f32ToBf16(kF32[i]);
        vd[i] = f32ToBf16(vF32[i]);
      }
    } else {
      batch.keys[l].resize(static_cast<size_t>(rows) * cols);
      batch.values[l].resize(static_cast<size_t>(rows) * cols);
      batch.kScales[l].resize(static_cast<size_t>(rows) * layout.kvHeads * sizeof(float));
      batch.vScales[l].resize(static_cast<size_t>(rows) * layout.kvHeads * sizeof(float));
      auto *kd = reinterpret_cast<int8_t *>(batch.keys[l].data());
      auto *vd = reinterpret_cast<int8_t *>(batch.values[l].data());
      auto *ks = reinterpret_cast<float *>(batch.kScales[l].data());
      auto *vs = reinterpret_cast<float *>(batch.vScales[l].data());
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < layout.kvHeads; ++h) {
          float km = 1e-6f, vm = 1e-6f;
          const size_t base = static_cast<size_t>(r) * cols + h * layout.headDimension;
          for (uint32_t d = 0; d < layout.headDimension; ++d) {
            km = std::max(km, std::fabs(kF32[base + d]));
            vm = std::max(vm, std::fabs(vF32[base + d]));
          }
          ks[static_cast<size_t>(r) * layout.kvHeads + h] = km / 127.0f;
          vs[static_cast<size_t>(r) * layout.kvHeads + h] = vm / 127.0f;
          for (uint32_t d = 0; d < layout.headDimension; ++d) {
            kd[base + d] = static_cast<int8_t>(std::clamp(std::nearbyint(kF32[base + d] / km * 127.0f), -127.0f, 127.0f));
            vd[base + d] = static_cast<int8_t>(std::clamp(std::nearbyint(vF32[base + d] / vm * 127.0f), -127.0f, 127.0f));
          }
        }
      }
    }

    if (layout.indexDimension > 0) {
      const size_t idxBytes = static_cast<size_t>(pageCount) * layout.indexBytesPerLayerPage();
      batch.index[l].resize(idxBytes);
      for (size_t i = 0; i < idxBytes; ++i)
        batch.index[l][i] = static_cast<std::byte>((i * 31 + l * 7 + 13) & 0xff);
    }
  }
  return batch;
}

struct FidelityMetrics final {
  double rmse = 0.0;
  double cosine = 0.0;
};

FidelityMetrics measureFidelity(const kv::Layout &layout, const KvBatchInput &a, const KvBatchInput &b) {
  double sqErr = 0.0, dot = 0.0, normA = 0.0, normB = 0.0;
  uint64_t count = 0;
  auto accumPlane = [&](const std::vector<std::byte> &pa, const std::vector<std::byte> &pb) {
    if (layout.format == kv::Format::BFloat16) {
      const auto *ua = reinterpret_cast<const uint16_t *>(pa.data());
      const auto *ub = reinterpret_cast<const uint16_t *>(pb.data());
      const size_t n = pa.size() / 2;
      for (size_t i = 0; i < n; ++i) {
        const double va = bf16ToF32(ua[i]), vb = bf16ToF32(ub[i]), diff = va - vb;
        sqErr += diff * diff;
        dot += va * vb;
        normA += va * va;
        normB += vb * vb;
      }
      count += n;
    } else {
      const auto *ia = reinterpret_cast<const int8_t *>(pa.data());
      const auto *ib = reinterpret_cast<const int8_t *>(pb.data());
      const size_t n = pa.size();
      for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(ia[i]) / 127.0, vb = static_cast<double>(ib[i]) / 127.0, diff = va - vb;
        sqErr += diff * diff;
        dot += va * vb;
        normA += va * va;
        normB += vb * vb;
      }
      count += n;
    }
  };
  for (uint32_t l = 0; l < layout.attentionLayers; ++l) {
    accumPlane(a.keys[l], b.keys[l]);
    accumPlane(a.values[l], b.values[l]);
  }
  return {std::sqrt(sqErr / std::max<uint64_t>(1, count)),
          (normA > 0.0 && normB > 0.0) ? (dot / (std::sqrt(normA) * std::sqrt(normB))) : 1.0};
}

void testCodecBench(const std::string &name, const kv::Layout &layout, uint32_t pageCount, float quality, int iters = 8) {
  const KvBatchInput orig = makeRealisticBatch(layout, pageCount, /*preserveSinks=*/true);
  VideoToolboxKvCodec codec(layout, VideoToolboxKvConfig{.quality = quality, .sinkTokens = 4});

  // Warm up reusable hardware encoder & decoder sessions once
  const CompressedKvChunk warmChunk = codec.encode(orig);
  const std::vector<std::byte> warmWire = warmChunk.serialize();
  static_cast<void>(codec.decode(CompressedKvChunk::deserialize(warmWire)));

  double encTotalMs = 0.0, decTotalMs = 0.0;
  std::vector<std::byte> wire;
  KvBatchInput dec;
  for (int i = 0; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const CompressedKvChunk chunk = codec.encode(orig);
    const auto t1 = std::chrono::steady_clock::now();
    wire = chunk.serialize();
    const CompressedKvChunk wireChunk = CompressedKvChunk::deserialize(wire);
    const auto t2 = std::chrono::steady_clock::now();
    dec = codec.decode(wireChunk);
    const auto t3 = std::chrono::steady_clock::now();
    encTotalMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    decTotalMs += std::chrono::duration<double, std::milli>(t3 - t2).count();
  }

  const auto fastIdx = CompressedKvChunk::decodeIndexFromWire(wire, layout.attentionLayers);
  for (uint32_t l = 0; l < layout.attentionLayers; ++l) {
    require(dec.index[l] == orig.index[l], "indexSpan not bit-exact");
    require(fastIdx[l] == orig.index[l], "fast wire index decode not bit-exact");
    if (layout.format == kv::Format::Int8) {
      require(dec.kScales[l] == orig.kScales[l], "kScales not bit-exact");
      require(dec.vScales[l] == orig.vScales[l], "vScales not bit-exact");
    }
    const size_t elemBytes = layout.format == kv::Format::BFloat16 ? 2 : 1;
    const size_t sinkBytes = size_t{4} * layout.kvHeads * layout.headDimension * elemBytes;
    require(std::memcmp(dec.keys[l].data(), orig.keys[l].data(), sinkBytes) == 0, "K sink not bit-exact");
    require(std::memcmp(dec.values[l].data(), orig.values[l].data(), sinkBytes) == 0, "V sink not bit-exact");
  }

  const double encMs = encTotalMs / iters;
  const double decMs = decTotalMs / iters;
  const double rawMiB = static_cast<double>(warmChunk.rawBytes) / (1024.0 * 1024.0);
  const double compMiB = static_cast<double>(wire.size()) / (1024.0 * 1024.0);
  const FidelityMetrics fid = measureFidelity(layout, orig, dec);

  std::cout << std::left << std::setw(30) << name << " | q=" << std::fixed << std::setprecision(2) << quality
            << " | " << std::setw(5) << std::setprecision(2) << rawMiB << " -> " << std::setw(5) << compMiB << " MiB"
            << " (" << std::setprecision(2) << (rawMiB / std::max(1e-9, compMiB)) << "x)"
            << " | enc=" << std::setprecision(2) << encMs << " ms"
            << " | dec=" << std::setprecision(2) << decMs << " ms"
            << " | cos=" << std::setprecision(5) << fid.cosine << '\n';
  require(fid.cosine > 0.95, "cosine similarity unexpectedly low");
}

void runUntilReady(engine::KvTier &tier, std::span<const std::unique_ptr<KvTransfer>> transfers) {
  tier.submitRestores();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  for (;;) {
    tier.poll();
    bool ready = true;
    for (const auto &t : transfers)
      ready = ready && t->ready();
    if (ready)
      return;
    if (std::chrono::steady_clock::now() > deadline)
      throw std::runtime_error("KvTier transfer timeout");
    std::this_thread::yield();
  }
}

void fillHostPages(test::HostKvPages &pages, const kv::Layout &layout, const KvBatchInput &sample, uint32_t count) {
  for (uint32_t p = 0; p < count; ++p) {
    for (uint32_t l = 0; l < layout.attentionLayers; ++l) {
      auto sp = pages.layerSpans(p, l);
      const size_t db = layout.dataBytesPerLayerPage();
      std::memcpy(sp[SPLASH_KV_KEYS].data(), sample.keys[l].data() + p * db, db);
      std::memcpy(sp[SPLASH_KV_VALUES].data(), sample.values[l].data() + p * db, db);
      if (layout.format == kv::Format::Int8) {
        const size_t sb = layout.scaleBytesPerLayerPage();
        std::memcpy(sp[SPLASH_KV_KEY_SCALES].data(), sample.kScales[l].data() + p * sb, sb);
        std::memcpy(sp[SPLASH_KV_VALUE_SCALES].data(), sample.vScales[l].data() + p * sb, sb);
      }
    }
    if (layout.indexDimension > 0) {
      auto idx = pages.indexSpans(p);
      const size_t ib = layout.indexBytesPerLayerPage();
      for (uint32_t l = 0; l < layout.attentionLayers; ++l)
        std::memcpy(idx[l].data(), sample.index[l].data() + p * ib, ib);
    }
  }
}

const char *codecName(CompressedKvStore::Codec codec) {
  return codec == CompressedKvStore::Codec::Q4 ? "q4" : "hevc10";
}

void testPersistentAdoptionAndContract(const kv::Layout &layout, CompressedKvStore::Codec codec) {
  const auto readers = std::make_shared<model::SsdReaders>(4);
  const kv::SlotFormat format(layout);
  const uint64_t slotSz = SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Base));
  const uint64_t coldQuota = CompressedKvStore::slotQuotaFor(layout, codec, slotSz);
  const kv::Components all = layout.components();

  std::string dirTpl = (std::filesystem::temp_directory_path() / "splash-vt-persist-XXXXXX").string();
  require(::mkdtemp(dirTpl.data()) != nullptr, "mkdtemp failed");
  const std::filesystem::path dir = dirTpl;
  const std::vector<std::byte> tag{std::byte{'q'}, std::byte{'w'}, std::byte{'4'}};
  constexpr uint32_t kLabelBytes = 16;

  const KvBatchInput sample = makeRealisticBatch(layout, 3, false, 99);
  std::vector<std::byte> label1(kLabelBytes, std::byte{0xA1});
  std::vector<std::byte> label2(kLabelBytes, std::byte{0xB2});

  // Session 1: write Spill (Commitment -> raw), Persist (Cache -> HEVC), Reclaim (Cache -> HEVC), seal + synchronize!
  {
    test::HostKvPages pages(layout, 8);
    fillHostPages(pages, layout, sample, 3);
    auto budget = std::make_shared<DiskBudget>(16 * slotSz);
    std::vector<std::shared_ptr<SlotFile>> files{
        std::make_shared<SlotFile>(slotSz, budget, SlotFile::Options{.segments = format.segments(kv::Component::Base)})};
    BasicKvPageTier<test::HostKvPages> rawTier(pages, format, files, readers);
    auto store = std::make_shared<CompressedKvStore>(
        layout, VideoToolboxKvConfig{.quality = 0.75f}, coldQuota, budget,
        CompressedKvStore::Persistence{dir / "kv-cold.blob", dir / "kv-cold.records", tag, kLabelBytes}, codec);
    BasicCompressedKvTier<test::HostKvPages> tier(pages, rawTier, store);
    require(tier.persistent(), "persistent store must report persistent()=true");

    require(budget->commit(slotSz, 0), "commit for Spill failed");
    auto s0 = tier.acquireSlot(all, DiskBudget::Draw::Commitment, nullptr);
    auto s1 = tier.acquireSlot(all, DiskBudget::Draw::Cache, nullptr);
    auto s2 = tier.acquireSlot(all, DiskBudget::Draw::Cache, nullptr);
    require(s0 && s1 && s2, "acquireSlot failed");
    require(s1->bytes() == coldQuota, "cold slot bytes must be constant quotaBytes immediately");

    const uint32_t p0 = 0, p1 = 1, p2 = 2;
    std::vector<std::unique_ptr<KvTransfer>> writes;
    writes.push_back(tier.demote(std::span(&p0, 1), s0, all, WriteClass::Spill, {}));
    writes.push_back(tier.demote(std::span(&p1, 1), s1, all, WriteClass::Persist, {}));
    writes.push_back(tier.demote(std::span(&p2, 1), s2, all, WriteClass::Reclaim, {}));
    tier.label(s1, all, label1);
    tier.label(s2, all, label2);
    runUntilReady(tier, writes);
    for (const auto &w : writes)
      require(w->finish(), "demote failed");
    require(s0->landed(all) && s1->landed(all) && s2->landed(all), "slots did not land");

    // Verify Spill page 0 -> 3 is 100% bit-exact
    const uint32_t dst0 = 3;
    std::vector<std::unique_ptr<KvTransfer>> spRest;
    spRest.push_back(tier.restore(s0, all, std::span(&dst0, 1), {}));
    runUntilReady(tier, spRest);
    require(spRest[0]->finish(), "Spill restore failed");
    require(std::equal(pages.page(0).begin(), pages.page(0).end(), pages.page(3).begin()),
            "Spill restore was not bit-exact");

    tier.seal();
    require(tier.synchronize(), "synchronize failed");
  }

  // Session 2: reopen persistent store from disk, adopt BOTH records, restore Full & Index-only!
  {
    test::HostKvPages pages(layout, 8);
    auto budget = std::make_shared<DiskBudget>(16 * slotSz);
    std::vector<std::shared_ptr<SlotFile>> files{
        std::make_shared<SlotFile>(slotSz, budget, SlotFile::Options{.segments = format.segments(kv::Component::Base)})};
    BasicKvPageTier<test::HostKvPages> rawTier(pages, format, files, readers);
    auto store = std::make_shared<CompressedKvStore>(
        layout, VideoToolboxKvConfig{.quality = 0.75f}, coldQuota, budget,
        CompressedKvStore::Persistence{dir / "kv-cold.blob", dir / "kv-cold.records", tag, kLabelBytes}, codec);
    BasicCompressedKvTier<test::HostKvPages> tier(pages, rawTier, store);

    const auto recs = store->records();
    require(recs.size() == 2, "expected 2 persisted HEVC records across restart");
    // A q4 slot counts what its extent stores, so that --max-cache-disk holds.
    for (const auto &r : recs)
      require(codec != CompressedKvStore::Codec::Q4 ||
                  (r.compressedBytes == kv::Q4KvCodec::pageWireBytes(layout) && r.alignedBytes == coldQuota),
              "a q4 slot must count the extent it stores");
    std::shared_ptr<engine::KvDiskSlot> a1, a2;
    for (const auto &r : recs) {
      if (r.label == label1)
        a1 = tier.adopt(r, kv::Component::Base, nullptr);
      else if (r.label == label2)
        a2 = tier.adopt(r, kv::Component::Base, nullptr);
    }
    store->finishAdoption();
    require(a1 && a2 && a1->landed(all) && a2->landed(all), "adopted slots did not land");

    const uint32_t dst1 = 4, dst2 = 5;
    if (layout.spillable())
      pages.setForm(dst2, kv::PageForm::Index);
    std::vector<std::unique_ptr<KvTransfer>> restores;
    restores.push_back(tier.restore(a1, all, std::span(&dst1, 1), {}));
    restores.push_back(tier.restore(a2, all, std::span(&dst2, 1), {}));
    runUntilReady(tier, restores);
    for (const auto &r : restores)
      require(r->finish(), "adopted restore failed");

    if (layout.indexDimension > 0) {
      auto restIdx = pages.indexSpans(dst2);
      const size_t ib = layout.indexBytesPerLayerPage();
      for (uint32_t l = 0; l < layout.attentionLayers; ++l)
        require(std::memcmp(restIdx[l].data(), sample.index[l].data() + 2 * ib, ib) == 0,
                "adopted Index-only restore not bit-exact");
    }

    const auto st = store->stats();
    require(st.compressedRestores == (layout.spillable() ? 1u : 2u), "unexpected restored count");
    if (layout.spillable())
      require(st.indexOnlyRestores == 1u, "expected 1 index-only restore");

    tier.giveUp(a1, all);
    tier.giveUp(a2, all);
    require(budget->usedBytes() == 0, "DiskBudget leaked after giveUp");
  }

  std::filesystem::remove_all(dir);
  std::cout << "Persistent CompressedKvTier contract PASS (" << codecName(codec) << ", " << kv::formatName(layout.format)
            << ", spillable=" << layout.spillable() << ")\n";
}

// A persistent q4 tier over host pages, as one process opens it.
struct ColdSession final {
  static constexpr uint32_t kLabelBytes = 16;
  ColdSession(const kv::Layout &layout, const std::filesystem::path &dir)
      : pages(layout, 8), format(layout), readers(std::make_shared<model::SsdReaders>(2)) {
    const uint64_t slot = SlotFile::slotBytesFor(format.payloadBytes(kv::Component::Base));
    budget = std::make_shared<DiskBudget>(16 * slot);
    files = {std::make_shared<SlotFile>(slot, budget, SlotFile::Options{.segments = format.segments(kv::Component::Base)})};
    raw = std::make_unique<BasicKvPageTier<test::HostKvPages>>(pages, format, files, readers);
    store = std::make_shared<CompressedKvStore>(
        layout, VideoToolboxKvConfig{}, CompressedKvStore::slotQuotaFor(layout, CompressedKvStore::Codec::Q4, slot), budget,
        CompressedKvStore::Persistence{dir / "kv-cold.blob", dir / "kv-cold.records", {std::byte{'q'}}, kLabelBytes},
        CompressedKvStore::Codec::Q4);
    tier = std::make_unique<BasicCompressedKvTier<test::HostKvPages>>(pages, *raw, store);
  }
  std::shared_ptr<engine::KvDiskSlot> write(uint32_t page, std::byte label) {
    const kv::Components all = pages.layout().components();
    auto slot = tier->acquireSlot(all, DiskBudget::Draw::Cache, nullptr);
    require(slot != nullptr, "cold slot");
    std::vector<std::unique_ptr<KvTransfer>> writes;
    writes.push_back(tier->demote(std::span(&page, 1), slot, all, WriteClass::Persist, {}));
    tier->label(slot, all, std::vector<std::byte>(kLabelBytes, label));
    runUntilReady(*tier, writes);
    require(writes[0]->finish(), "cold write");
    return slot;
  }
  // Whether the slot's copy restores into page `into`.
  bool read(const std::shared_ptr<engine::KvDiskSlot> &slot, uint32_t into) {
    std::vector<std::unique_ptr<KvTransfer>> reads;
    reads.push_back(tier->restore(slot, pages.layout().components(), std::span(&into, 1), {}));
    runUntilReady(*tier, reads);
    return reads[0]->finish();
  }
  std::vector<std::byte> page(uint32_t index) const { return {pages.page(index).begin(), pages.page(index).end()}; }

  test::HostKvPages pages;
  kv::SlotFormat format;
  std::shared_ptr<model::SsdReaders> readers;
  std::shared_ptr<DiskBudget> budget;
  std::vector<std::shared_ptr<SlotFile>> files;
  std::unique_ptr<BasicKvPageTier<test::HostKvPages>> raw;
  std::shared_ptr<CompressedKvStore> store;
  std::unique_ptr<BasicCompressedKvTier<test::HostKvPages>> tier;
};

// A start frees and writes the blob's ranges again from the moment it reads
// the records the last clean close wrote. Here a second process adopts block
// A, lets it go, writes block B where A was and is killed: the next start
// must restore A's bytes under A's label or none, never B's.
void testUncleanEndRestoresNoOtherBlock(const kv::Layout &layout) {
  std::string dirTpl = (std::filesystem::temp_directory_path() / "splash-cold-unclean-XXXXXX").string();
  require(::mkdtemp(dirTpl.data()) != nullptr, "mkdtemp failed");
  const std::filesystem::path dir = dirTpl;
  const KvBatchInput sample = makeRealisticBatch(layout, 2, false, 7);
  const std::byte labelA{0xA1}, labelB{0xB2};
  std::vector<std::byte> blockA, blockB;
  {
    ColdSession first(layout, dir);
    fillHostPages(first.pages, layout, sample, 2);
    // What q4 makes of each block: what a restore of it gives.
    for (const uint32_t page : {0u, 1u}) {
      auto copy = first.write(page, std::byte{0});
      require(first.read(copy, 4 + page), "q4 round trip");
      first.tier->giveUp(copy, layout.components());
    }
    blockA = first.page(4);
    blockB = first.page(5);
    require(blockA != blockB, "the two blocks differ");
    auto kept = first.write(0, labelA);
    first.tier->seal();
    require(first.tier->synchronize(), "clean close");
  }
  const pid_t child = ::fork();
  require(child >= 0, "fork failed");
  if (child == 0) {
    ColdSession second(layout, dir);
    const auto records = second.store->records();
    if (records.size() != 1)
      ::_exit(3);
    auto adopted = second.tier->adopt(records[0], kv::Component::Base, nullptr);
    second.store->finishAdoption();
    second.tier->giveUp(adopted, layout.components());
    adopted.reset();
    fillHostPages(second.pages, layout, sample, 2);
    auto written = second.write(1, labelB);
    ::kill(::getpid(), SIGKILL);
    ::_exit(4);
  }
  int status = 0;
  require(::waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL,
          "the second process must end killed");
  {
    ColdSession third(layout, dir);
    for (const auto &record : third.store->records()) {
      auto adopted = third.tier->adopt(record, kv::Component::Base, nullptr);
      require(adopted != nullptr, "adoption");
      if (!third.read(adopted, 6))
        continue;
      require(record.label != std::vector<std::byte>(ColdSession::kLabelBytes, labelA) || third.page(6) == blockA,
              "an unclean end restored another block's KV under A's label");
    }
    third.store->finishAdoption();
  }
  std::filesystem::remove_all(dir);
  std::cout << "Unclean end restores no other block PASS (" << kv::formatName(layout.format) << ")\n";
}

// The codecs read int8 and bf16 pages alone: a store for another format, such
// as nvfp4's packed codes, would read past each plane it was given.
void testFormatsTheCodecsDoNotRead() {
  constexpr kv::Layout kNvfp4{10, 2, 256, kv::Format::Nvfp4, 128, true, 0, 0, kv::Reads::SelectedBlocks};
  static_assert(kNvfp4.valid());
  require(!CompressedKvStore::reads(kv::Format::Nvfp4), "no cold codec reads nvfp4");
  bool refused = false;
  try {
    CompressedKvStore store(kNvfp4, VideoToolboxKvConfig{}, 4096, nullptr, std::nullopt, CompressedKvStore::Codec::Q4);
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  require(refused, "a cold store for nvfp4 KV must be refused");
  std::cout << "Cold store refuses nvfp4 KV PASS\n";
}

} // namespace

int main(int argc, char **argv) {
  // --cpu: the q4 codec alone, which needs no Media Engine.
  const bool cpuOnly = argc > 1 && std::string_view(argv[1]) == "--cpu";
  try {
    constexpr kv::Layout kQwen4Bf16{10, 2, 256, kv::Format::BFloat16, 128, true, 0, 0, kv::Reads::SelectedBlocks};
    constexpr kv::Layout kQwen4Int8{10, 2, 256, kv::Format::Int8, 128, true, 0, 0, kv::Reads::SelectedBlocks};
    constexpr kv::Layout kDenseBf16{32, 8, 128, kv::Format::BFloat16, 0, false, 0, 0, kv::Reads::EveryPage};

    std::cout << "=== 1. Persistent CompressedKvTier Contract & Cross-Restart Adoption Tests ===\n";
    for (const CompressedKvStore::Codec codec : {CompressedKvStore::Codec::Q4, CompressedKvStore::Codec::Hevc10}) {
      if (cpuOnly && codec != CompressedKvStore::Codec::Q4)
        continue;
      testPersistentAdoptionAndContract(kQwen4Bf16, codec);
      testPersistentAdoptionAndContract(kQwen4Int8, codec);
      testPersistentAdoptionAndContract(kDenseBf16, codec);
    }
    testUncleanEndRestoresNoOtherBlock(kQwen4Int8);
    testUncleanEndRestoresNoOtherBlock(kQwen4Bf16);
    testFormatsTheCodecsDoNotRead();
    if (cpuOnly) {
      std::cout << "\nPERSISTENT COMPRESSED KV TIER TESTS PASSED (q4)\n";
      return 0;
    }

    std::cout << "\n=== 2. Reusable-Session Single-Frame VideoToolbox Benchmarks ===\n";
    testCodecBench("Qwen4 INT8 1-page (32 tok)", kQwen4Int8, 1, 0.75f);
    testCodecBench("Qwen4 INT8 1-page (32 tok)", kQwen4Int8, 1, 0.85f);
    testCodecBench("Qwen4 BF16 1-page (32 tok)", kQwen4Bf16, 1, 0.75f);
    testCodecBench("Qwen4 INT8 16-page (512 tok)", kQwen4Int8, 16, 0.75f);
    testCodecBench("Qwen4 BF16 16-page (512 tok)", kQwen4Bf16, 16, 0.75f);
    testCodecBench("Dense-32L BF16 1-page (32 tok)", kDenseBf16, 1, 0.75f);

    std::cout << "\nALL PERSISTENT COMPRESSED KV TIER TESTS & BENCHMARKS PASSED!\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
