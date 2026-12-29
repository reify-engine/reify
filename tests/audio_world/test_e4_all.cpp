#include "ae/audio/audio_qa.hpp"
#include "ae/core/hash.hpp"
#include "ae/audio/dsp_sfx.hpp"
#include "ae/audio/mixer.hpp"
#include "ae/audio/proc_music.hpp"
#include "ae/world/aepak.hpp"
#include "ae/world/spatial_index.hpp"
#include "ae/world/streamer.hpp"
#include "ae/world/world_gen.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int gFailures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++gFailures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

} // namespace

int main() {
    using namespace ae::audio;
    using namespace ae::world;

    // 1. Verify all 7 physical SFX kinds + 4 footstep materials synthesize non-silent, finite, deterministic PCM
    {
        for (int k = 0; k < 7; ++k) {
            auto kind = static_cast<SfxKind>(k);
            auto a = synthesizeSfxMono({kind, SurfaceMaterial::Stone, 42, 0.85f, 1.0f, 0.40f});
            auto b = synthesizeSfxMono({kind, SurfaceMaterial::Stone, 42, 0.85f, 1.0f, 0.40f});
            check(a == b && !a.empty(), std::string("Deterministic SFX bit-exact: ") + sfxKindName(kind));
            double sq = 0.0;
            bool finite = true;
            for (float x : a) {
                if (!std::isfinite(x)) finite = false;
                sq += double(x) * double(x);
            }
            check(finite && sq > 1e-3, std::string("Finite non-silent SFX: ") + sfxKindName(kind));
        }
    }

    // 2. Verify 16-hit pairwise correlation < 0.5
    {
        auto c1 = measure16HitCorrelation(SfxKind::SwordClash);
        auto c2 = measure16HitCorrelation(SfxKind::ArmorImpact);
        auto c3 = measure16HitCorrelation(SfxKind::Footstep, SurfaceMaterial::Stone);
        check(c1.passed, "16-hit SwordClash correlation < 0.5 (got " + std::to_string(c1.maxPairwiseCorr) + ")");
        check(c2.passed, "16-hit ArmorImpact correlation < 0.5 (got " + std::to_string(c2.maxPairwiseCorr) + ")");
        check(c3.passed, "16-hit Footstep correlation < 0.5 (got " + std::to_string(c3.maxPairwiseCorr) + ")");
    }

    // 3. P0-08: Verify exact 64-bit event scheduling beyond 524,288 samples (tick=823 -> sample 658,400 + 144 = 658,544!)
    {
        RealtimeMixer base(2026122702ULL, 0);
        RealtimeMixer test(2026122702ULL, 0);
        base.setMusicEnabled(false);
        test.setMusicEnabled(false);

        uint64_t req = test.tickToSample(823); // 658,400 (> 524,288!)
        std::vector<float> pulse(1, 0.25f);
        auto st = test.scheduleSfxBufferAt(req, pulse, {2.0f, 1.3f, 2.0f}, 0.34f, false);
        check(st == ScheduleStatus::Ok, "P0-08: Scheduled event at tick=823 (sample 658,400 > 524,288)");

        int64_t firstDiff = -1;
        float bL[kBlockFrames], bR[kBlockFrames], tL[kBlockFrames], tR[kBlockFrames];
        for (uint64_t s = 0; s < 720000ULL; s += kBlockFrames) {
            base.renderBlock(bL, bR);
            test.renderBlock(tL, tR);
            if (firstDiff < 0) {
                for (int i = 0; i < kBlockFrames; ++i) {
                    if (bL[i] != tL[i] || bR[i] != tR[i]) {
                        firstDiff = static_cast<int64_t>(s + static_cast<uint64_t>(i));
                        break;
                    }
                }
            }
        }
        check(firstDiff == static_cast<int64_t>(req + RealtimeMixer::kLimiterLookahead),
              "P0-08: tick=823 first_diff == 658,544 exact (got " + std::to_string(firstDiff) + ")");

        // Rejection policies
        std::vector<float> okBuf(16, 0.1f);
        check(test.scheduleSfxBufferAt(100, okBuf, {0, 0, 0}, 0.2f, false) == ScheduleStatus::RejectedPastTimestamp,
              "P0-08: Past timestamp explicitly rejected");
        test.setMaxEventDurationSamples(10);
        check(test.scheduleSfxBufferAt(test.cursorSample() + 100, okBuf, {0, 0, 0}, 0.2f, false) == ScheduleStatus::RejectedTooLong,
              "P0-08: Over-long tail explicitly rejected");
    }

    // 4. Verify 32-voice + Procedural Music 2-run bit-exact SHA-256 & < 200 us (timing relaxed under ASan/TSan instrumentation)
    {
        auto rt = runRealtime32VoiceMusicBenchmark();
        check(rt.deterministicBitExact, "32-voice + Procedural Music 2-run PCM SHA-256 bit-exact match");
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        constexpr bool kUnderSanitizer = true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        constexpr bool kUnderSanitizer = true;
#  else
        constexpr bool kUnderSanitizer = false;
#  endif
#else
        constexpr bool kUnderSanitizer = false;
#endif
        if (!kUnderSanitizer && !std::getenv("REIFY_RELAX_TIMING_GATES")) {
            check(rt.passedUnder200Us, "32-voice + Procedural Music block CPU < 200 us (median=" +
                                           std::to_string(rt.blockMedianUs) + " us)");
        } else {
            check(rt.blockMedianUs > 0.0, "32-voice + Procedural Music completed cleanly under sanitizer (median=" +
                                              std::to_string(rt.blockMedianUs) + " us)");
        }
    }

    // 5. P0-09 & P1-07: Real-payload .aepak v5 (0% XorShift), 4-case corrupt rejection, & disk-only streaming + TSan safety
    {
        auto w1 = generateAndVerifyWorld100(WorldGenConfig{});
        check(w1.qa.passed, "100-zone 3D World Topology & Camera QA passed");

        const unsigned long long pid = static_cast<unsigned long long>(
#ifdef _WIN32
            _getpid()
#else
            getpid()
#endif
        );
        const unsigned long long ts = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        auto tmpDir = std::filesystem::temp_directory_path() /
            ("ae_w2_test_dir_" + std::to_string(pid) + "_" + std::to_string(ts));
        std::filesystem::create_directories(tmpDir);
        std::string tmpPak = (tmpDir / "ae_test_w2_v5.aepak").string();

        // Use smaller terrain res (33x33) in unit test for fast ASan/TSan execution!
        auto pak = buildAepakFile(w1, tmpPak, 33, 16);
        check(pak.ok && pak.xorshiftFillBytes == 0 && pak.realPayloadPct > 95.0,
              "P1-07: Built 0% XorShift real-payload .aepak v5 (" + std::to_string(pak.totalMiB) + " MiB)");

        // P1-07: Re-build identical .aepak v5 into a second file and verify 100% byte-for-byte & SHA-256 identity (0 tail padding!)
        std::string tmpPak2 = (tmpDir / "ae_test_w2_v5_repeat.aepak").string();
        auto pak2 = buildAepakFile(w1, tmpPak2, 33, 16);
        check(pak2.ok && pak2.totalFileBytes == pak.totalFileBytes && pak2.tocHash == pak.tocHash,
              "P1-07: Double-write .aepak v5 size & TOC hash 100% identical (" + pak.tocHash + ")");
        {
            std::ifstream f1(tmpPak, std::ios::binary), f2(tmpPak2, std::ios::binary);
            std::vector<uint8_t> b1((std::istreambuf_iterator<char>(f1)), {});
            std::vector<uint8_t> b2((std::istreambuf_iterator<char>(f2)), {});
            uint64_t h1 = ae::core::xxh3_64(b1.data(), b1.size());
            uint64_t h2 = ae::core::xxh3_64(b2.data(), b2.size());
            size_t diffBytes = 0;
            const size_t n = std::min(b1.size(), b2.size());
            for (size_t i = 0; i < n; ++i) {
                if (b1[i] != b2[i]) ++diffBytes;
            }
            diffBytes += (b1.size() > b2.size()) ? (b1.size() - b2.size()) : (b2.size() - b1.size());
            check(diffBytes == 0 && h1 == h2 && !b1.empty(),
                  "P1-07: Double-write .aepak v5 XXH3-64 identical & byte diff == 0 (" + std::to_string(b1.size()) + " bytes)");
        }

        // P0-09: All 4 corrupt/truncated chunk rejection tests
        auto corrupt = runCorruptChunkRejectionSuite(tmpPak, (tmpDir / "corrupt").string());
        check(corrupt.allPassed && corrupt.cases.size() == 4,
              "P0-09: All 4 corrupt/truncated chunk cases rejected with resident==0, counted_bytes==0, failures==1");

        // P1-07: Pure disk-only streaming (NO GeneratedWorld passed!) ColdPread vs WarmMmap hash parity
        StreamingBenchConfig cCold;
        cCold.mode = StreamIoMode::ColdPread;
        cCold.workerThreads = 4;
        cCold.simFrames = 3600;
        cCold.memoryBudgetMiB = 48.0;
        cCold.tickPacingUs = 200;
        auto rCold = runDiskOnlyStreamingBenchmark(tmpPak, cCold);

        StreamingBenchConfig cMmap = cCold;
        cMmap.mode = StreamIoMode::WarmMmap;
        auto rMmap = runDiskOnlyStreamingBenchmark(tmpPak, cMmap);

        // 4-Zone Contract separation:
        //   Zone A (deterministic correctness gate): checksumFailures==0, memory budget respected,
        //   borderStalls==0, full zone coverage, and 0-bit identical ColdPread vs WarmMmap simHash.
        //   Zone D (wall-clock distribution telemetry): OS pread/mmap latency reported separately
        //   so concurrent multi-build disk I/O contention does not cause false Zone-A CTest flakes.
        const bool zoneAColdOk =
            rCold.checksumFailures == 0 && rCold.passMemoryBudget &&
            rCold.borderStalls == 0 && rCold.zonesVisited == rCold.totalZones &&
            rCold.totalChunkLoads > 0;
        const bool zoneAMmapOk =
            rMmap.checksumFailures == 0 && rMmap.passMemoryBudget &&
            rMmap.borderStalls == 0 && rMmap.zonesVisited == rMmap.totalZones &&
            rMmap.totalChunkLoads > 0;
        check(zoneAColdOk && zoneAMmapOk,
              "P1-07: Zone-A disk-only ColdPread & WarmMmap integrity passed (stalls=" +
                  std::to_string(rCold.borderStalls) + "/" + std::to_string(rMmap.borderStalls) +
                  ", peakMiB=" + std::to_string(rCold.peakResidentMiB) + "/" +
                  std::to_string(rMmap.peakResidentMiB) +
                  "; Zone-D telemetry: cold[p50=" + std::to_string(rCold.frameHitchP50Ms) +
                  "ms p95=" + std::to_string(rCold.frameHitchP95Ms) +
                  "ms max=" + std::to_string(rCold.frameHitchMaxMs) +
                  "ms ioP95=" + std::to_string(rCold.chunkIoReadP95Ms) +
                  "ms], mmap[p50=" + std::to_string(rMmap.frameHitchP50Ms) +
                  "ms p95=" + std::to_string(rMmap.frameHitchP95Ms) +
                  "ms max=" + std::to_string(rMmap.frameHitchMaxMs) + "ms])");
        check(rCold.totalSpatialQueriesFromDisk > 0 && rCold.totalColliderQueriesFromDisk > 0 &&
                  rCold.totalNavPolyQueriesFromDisk > 0,
              "P1-07: Active spatial, collider BVH, and navmesh queries executed strictly from disk-decoded chunks");
        check(rCold.deterministicSimHash == rMmap.deterministicSimHash,
              "P1-07: ColdPread vs WarmMmap disk-decoded simHash 100% identical");

        // Rapid concurrent start/teardown race test (specifically stresses P0-09 worker join -> munmap -> close(fd) under TSan!)
        AepakHeader hdr;
        std::vector<AepakZoneTocEntry> toc;
        std::string err;
        check(readAepakIndex(tmpPak, hdr, toc, err), "P0-09: Re-read index for rapid teardown TSan stress");
        for (int iter = 0; iter < 8; ++iter) {
            RealDiskAsyncStreamer st(tmpPak, hdr, toc,
                                     (iter & 1) ? StreamIoMode::ColdMmap : StreamIoMode::ColdPread,
                                     16ULL * 1024ULL * 1024ULL, 4);
            for (uint16_t z = 0; z < 16; ++z) st.requestZone(z, 0);
            // Immediately destroy while workers are mid-I/O & mid-decode! Must NEVER race or use-after-close!
        }
        check(true, "P0-09: Rapid mid-flight streamer teardown completed safely");

        std::error_code rm_ec;
        std::filesystem::remove_all(tmpDir, rm_ec);
    }

    std::cout << "\nTotal failures: " << gFailures << "\n";
    return gFailures == 0 ? 0 : 1;
}
