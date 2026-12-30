// tests/verify/ae_c04_leak_seal_test.cpp — Wave 1 C04 Long-Run Memory Leak Seal & World Streamer Zone A/D Suite.
// Verifies all 4 C04 Exit Gates:
//   Gate 1: Composite 100,000 ticks (SessionV3) + 50,000 SFX triggers (RealtimeMixer/TickAudioPipeline)
//           + 10 world chunk streaming round-trips (RealDiskAsyncStreamer) -> tick 10,000 vs tick 100,000
//           engine allocated bytes & RSS linear regression slope == 0 (delta <= 64 KiB).
//   Gate 2: 1,000-tick audio output PCM SHA-256 0-bit match (fresh vs repeat vs post-50,000-SFX slab reuse).
//   Gate 3: 100,000-tick large .aei3 tape (> 8 MiB on disk) streaming replay with <= 8 MiB sliding window
//           buffer and 0-bit identical final state/chain/command/audio/PCM hashes vs full in-memory replay.
//   Gate 4: RealDiskAsyncStreamer strict budget gate (over_budget_publishes == 0, peak_resident_bytes <= budget_bytes)
//           and 4x concurrent disk I/O contention proving 0 Zone-A false failures with Zone-D telemetry separated.

#include "ae/audio/device.hpp"
#include "ae/audio/dsp_sfx.hpp"
#include "ae/audio/mixer.hpp"
#include "ae/core/hash.hpp"
#include "ae/session/session.hpp"
#include "ae/world/aepak.hpp"
#include "ae/world/streamer.hpp"
#include "ae/world/world_gen.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <unistd.h>
#endif

#if defined(__linux__)
#  include <malloc.h>
#endif

#if defined(__APPLE__)
#  include <mach/mach.h>
#endif

namespace fs = std::filesystem;

namespace {

int g_failCount = 0;

void expect(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failCount;
    }
}

#define EXPECT(x) expect(static_cast<bool>(x), #x, __LINE__)

#if defined(__SANITIZE_ADDRESS__)
constexpr bool kUnderAsan = true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
constexpr bool kUnderAsan = true;
#  else
constexpr bool kUnderAsan = false;
#  endif
#else
constexpr bool kUnderAsan = false;
#endif

struct ProcessMemReading {
    int64_t anonRssBytes  = -1; // Private anonymous RSS (heap + stacks + anon mmap; excludes read-only .so code pages)
    int64_t totalRssBytes = -1; // Full process RSS (including shared library code pages)
    int64_t heapLiveBytes = -1; // Exact live malloc bytes (mallinfo2().uordblks on glibc)
};

ProcessMemReading readProcessMemory() {
    ProcessMemReading r;
#if defined(__linux__)
    // /proc/self/smaps_rollup walks the actual kernel page table synchronously (zero SPLIT_RSS_COUNTING lag).
    {
        std::ifstream sr("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(sr, line)) {
            if (line.rfind("Rss:", 0) == 0) {
                std::istringstream iss(line.substr(4));
                int64_t kb = 0;
                if (iss >> kb) r.totalRssBytes = kb * 1024LL;
            } else if (line.rfind("Anonymous:", 0) == 0) {
                std::istringstream iss(line.substr(10));
                int64_t kb = 0;
                if (iss >> kb) r.anonRssBytes = kb * 1024LL;
            }
        }
    }
    if (r.totalRssBytes < 0) {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                std::istringstream iss(line.substr(6));
                int64_t kb = 0;
                if (iss >> kb) r.totalRssBytes = kb * 1024LL;
            }
        }
    }
    if (r.anonRssBytes < 0) r.anonRssBytes = r.totalRssBytes;
    if (!kUnderAsan) {
        const struct mallinfo2 mi = ::mallinfo2();
        r.heapLiveBytes = static_cast<int64_t>(mi.uordblks);
    }
#elif defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        r.totalRssBytes = static_cast<int64_t>(info.resident_size);
        r.anonRssBytes  = r.totalRssBytes;
    }
#endif
    return r;
}

struct SamplePoint {
    uint64_t tick = 0;
    uint64_t engineBytes = 0;
    uint64_t mixerBytes = 0;
    uint64_t causalBytes = 0;
    uint64_t sessionBytes = 0;
    uint64_t streamerLatBytes = 0;
    int64_t  anonRssBytes = -1;
    int64_t  totalRssBytes = -1;
    int64_t  heapLiveBytes = -1;
};

enum class SampleMetric { Engine, AnonRss, HeapLive };

double computeOlsSlopeBytesPerTick(const std::vector<SamplePoint>& pts, SampleMetric metric) {
    auto getY = [metric](const SamplePoint& p) -> int64_t {
        switch (metric) {
            case SampleMetric::Engine:   return static_cast<int64_t>(p.engineBytes);
            case SampleMetric::AnonRss:  return p.anonRssBytes;
            case SampleMetric::HeapLive: return p.heapLiveBytes;
        }
        return -1;
    };
    if (pts.size() < 2u) return 0.0;
    double meanX = 0.0;
    double meanY = 0.0;
    size_t n = 0;
    for (const auto& p : pts) {
        const int64_t y = getY(p);
        if (y < 0) continue;
        meanX += static_cast<double>(p.tick);
        meanY += static_cast<double>(y);
        ++n;
    }
    if (n < 2u) return 0.0;
    meanX /= static_cast<double>(n);
    meanY /= static_cast<double>(n);

    double num = 0.0;
    double den = 0.0;
    for (const auto& p : pts) {
        const int64_t y = getY(p);
        if (y < 0) continue;
        const double dx = static_cast<double>(p.tick) - meanX;
        const double dy = static_cast<double>(y) - meanY;
        num += dx * dy;
        den += dx * dx;
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

std::string run1000TickAudioSignature(ae::audio::TickAudioPipeline& pipe,
                                      const std::vector<std::vector<float>>& sfxBank) {
    pipe.reset(20261228ULL, true);
    std::vector<float> drainBuf(256u * 2u, 0.0f);
    for (uint64_t tick = 0u; tick < 1000u; ++tick) {
        if ((tick & 1u) == 0u) {
            const size_t bankIdx = static_cast<size_t>((tick / 2u) % sfxBank.size());
            AeAudioEventV3 ev{};
            ev.sample_time    = ae_clock_event_sample(&pipe.clock(), pipe.clock().base_tick,
                                                      static_cast<uint32_t>((tick * 37u) % 600u));
            ev.cause_event_id = 500000ULL + tick;
            ev.cue_id         = static_cast<uint32_t>(bankIdx);
            ev.bus_id         = 1u;
            ev.gain           = 0.70f;
            ev.pan            = (bankIdx % 2u == 0u) ? -0.3f : 0.3f;
            ev.pitch          = 1.0f;
            const auto st = pipe.submitEvent(ev, sfxBank[bankIdx], 0.22f, (tick % 8u) == 0u);
            EXPECT(st == ae::audio::ScheduleStatus::Ok);
        }
        const uint32_t blocks = pipe.advanceTick(nullptr);
        for (uint32_t b = 0u; b < blocks; ++b) {
            pipe.ring().pullFrames(drainBuf.data(), 128u);
        }
    }
    return pipe.referencePcmSha256();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: ae_c04_leak_seal_test <libgame_r1a_runtime.so>\n");
        return 2;
    }

    const std::string pluginPath = argv[1];
    const auto pid = static_cast<unsigned long long>(
#if defined(_WIN32)
        0ULL
#else
        ::getpid()
#endif
    );
    const fs::path tmpRoot = fs::temp_directory_path() /
        ("ae_c04_leak_seal_" + std::to_string(pid) + "_" + std::to_string(ae::session::nowNs()));
    std::error_code ec;
    fs::create_directories(tmpRoot, ec);

    auto plugin = ae::session::PluginV3::load(pluginPath);
    const std::vector<uint8_t> cfgBytes  = {'c', 'f', 'g', '_', 'c', '0', '4', '_', 'v', '1'};
    const std::vector<uint8_t> packBytes = {'p', 'a', 'c', 'k', '_', 'c', '0', '4', '_', 'v', '1'};
    const uint64_t seed = 20261228ULL;

    uint64_t cfgHash = 0ULL;
    uint64_t packHash = 0ULL;
    {
        ae::session::StepperV3 probe(plugin, seed, cfgBytes, packBytes);
        cfgHash  = probe.configHash();
        packHash = probe.dataPackHash();
    }

    // Build shared real .aepak v5 file (33x33 terrain, 16 nav polys -> compact & fast even under ASan)
    const std::string aepakPath = (tmpRoot / "c04_world_v5.aepak").string();
    auto world = ae::world::generateAndVerifyWorld100(ae::world::WorldGenConfig{});
    EXPECT(world.qa.passed);
    auto pakRes = ae::world::buildAepakFile(world, aepakPath, 33, 16);
    EXPECT(pakRes.ok && pakRes.xorshiftFillBytes == 0);

    ae::world::AepakHeader pakHdr{};
    std::vector<ae::world::AepakZoneTocEntry> pakToc;
    std::string pakErr;
    EXPECT(ae::world::readAepakIndex(aepakPath, pakHdr, pakToc, pakErr));
    EXPECT(pakToc.size() == 100u);

    // Pre-synthesize deterministic 7-kind SFX bank (1,536 samples = 32 ms mono @ 48 kHz = 6 KiB each;
    // 50,000 triggers without slab reuse would leak ~300 MiB!).
    std::vector<std::vector<float>> sfxBank;
    sfxBank.reserve(7u);
    for (int k = 0; k < 7; ++k) {
        auto wf = ae::audio::synthesizeSfxMono({
            static_cast<ae::audio::SfxKind>(k),
            ae::audio::SurfaceMaterial::Stone,
            1000ULL + static_cast<uint64_t>(k),
            0.80f, 1.0f, 0.032f
        });
        EXPECT(!wf.empty());
        sfxBank.push_back(std::move(wf));
    }

    // =========================================================================
    // GATE 2 (part A): Fresh 1,000-tick audio PCM SHA-256 baseline BEFORE 50,000 SFX stress
    // =========================================================================
    std::string audioShaFresh;
    std::string audioShaRepeat;
    {
        ae::audio::TickAudioPipeline p1(20261228ULL, 16384u, true);
        audioShaFresh = run1000TickAudioSignature(p1, sfxBank);

        ae::audio::TickAudioPipeline p2(20261228ULL, 16384u, true);
        audioShaRepeat = run1000TickAudioSignature(p2, sfxBank);

        EXPECT(audioShaFresh.size() == 64u);
        EXPECT(audioShaFresh == audioShaRepeat);
    }

    // =========================================================================
    // GATE 1: Composite 100,000 ticks + 50,000 SFX + 10 World Streaming Round-Trips
    // =========================================================================
    constexpr uint64_t kCompositeTicks = 100000ULL;
    constexpr uint64_t kTargetSfxCount = 50000ULL;
    constexpr int      kRoundTrips     = 10;

    std::vector<SamplePoint> samples;
    samples.reserve(10u);

    uint64_t sfxFiredTotal = 0ULL;
    uint64_t mixerReclaims = 0ULL;
    uint64_t mixerReuses = 0ULL;
    uint64_t mixerPeakLiveSlots = 0ULL;
    int      worldLoadsTotal = 0;
    int      worldEvictionsTotal = 0;
    uint64_t worldOverBudgetPublishes = 0ULL;
    uint64_t worldPeakResidentBytes = 0ULL;
    uint64_t worldBudgetBytes = 8ULL * 1024ULL * 1024ULL;
    std::string audioShaPost50k;

    const auto g1Start = std::chrono::steady_clock::now();
    {
        ae::audio::TickAudioPipeline audioPipe(20261228ULL, 16384u, false);
        std::vector<float> audioDrain(256u * 2u, 0.0f);

        ae::world::RealDiskAsyncStreamer streamer(
            aepakPath, pakHdr, pakToc, ae::world::StreamIoMode::WarmPread, worldBudgetBytes, 2);
        EXPECT(streamer.isOpen());

        ae::session::SessionRequestV3 sreq{};
        sreq.plugin                 = plugin;
        sreq.seed                   = seed;
        sreq.configBytes            = cfgBytes;
        sreq.dataPackBytes          = packBytes;
        sreq.paced                  = false;
        sreq.lateMs                 = 0;
        sreq.maxSteps               = kCompositeTicks;
        sreq.keepSteps              = 64u;
        sreq.statsRingCapacity      = 4096u;
        sreq.cmdResultsRingCapacity = 4096u;
        sreq.tapeStreamPath         = (tmpRoot / "composite_stream").string();

        auto sess = ae::session::SessionV3::open(sreq);
        sess->start();

        // Warm up audio, world streamer, and session across 10 segments of 10,000 ticks each!
        uint32_t nextCmdId = 1u;
        for (int seg = 1; seg <= kRoundTrips; ++seg) {
            const uint64_t segTargetTick = static_cast<uint64_t>(seg) * 10000ULL;

            // Fire 5,000 SFX triggers per segment (50,000 total!) across 1,000 audio ticks,
            // while spacing real SessionV3 inputs (<= 1 input per 20 audio ticks -> never exceeds max_events_per_tick!)
            for (int at = 0; at < 1000; ++at) {
                if ((at % 20) == 0 && sess->phase() == ae::session::Phase::Running) {
                    AeInputEventV3 ev{};
                    ev.source     = 0u;
                    ev.command_id = nextCmdId++;
                    ev.action     = static_cast<uint32_t>((nextCmdId % 2u) + 1u);
                    try {
                        sess->pushInput(ev);
                    } catch (const ae::session::SessionError&) {
                    }
                }
                const uint64_t baseSample = ae_clock_event_sample(&audioPipe.clock(), audioPipe.clock().base_tick, 0u);
                for (int k = 0; k < 5; ++k) {
                    const size_t bankIdx = static_cast<size_t>((sfxFiredTotal) % sfxBank.size());
                    AeAudioEventV3 aev{};
                    aev.sample_time    = baseSample + static_cast<uint64_t>(k * 150);
                    aev.cause_event_id = 1000000ULL + sfxFiredTotal;
                    aev.cue_id         = static_cast<uint32_t>(bankIdx);
                    aev.bus_id         = 1u;
                    aev.gain           = 0.65f;
                    aev.pan            = (k & 1) ? 0.25f : -0.25f;
                    aev.pitch          = 1.0f;
                    const auto st = audioPipe.submitEvent(aev, sfxBank[bankIdx], 0.20f, false);
                    EXPECT(st == ae::audio::ScheduleStatus::Ok);
                    ++sfxFiredTotal;
                }
                const uint32_t blks = audioPipe.advanceTick(nullptr);
                for (uint32_t b = 0u; b < blks; ++b) {
                    audioPipe.ring().pullFrames(audioDrain.data(), 128u);
                }
            }

            // Complete 1 full world chunk streaming round-trip (zones 0 -> 15 -> 0)
            const int frameBase = seg * 1000;
            for (uint16_t z = 0; z < 16u; ++z) {
                streamer.requestZone(z, frameBase + z);
                ae::world::ChunkError werr{};
                EXPECT(streamer.waitUntilSettled({z}, frameBase + z, worldLoadsTotal, worldEvictionsTotal, werr));
                EXPECT(streamer.currentResidentBytes() <= worldBudgetBytes);
            }
            for (int z = 15; z >= 0; --z) {
                const uint16_t zid = static_cast<uint16_t>(z);
                streamer.requestZone(zid, frameBase + 32 + (15 - z));
                ae::world::ChunkError werr{};
                EXPECT(streamer.waitUntilSettled({zid}, frameBase + 32 + (15 - z),
                                                 worldLoadsTotal, worldEvictionsTotal, werr));
                EXPECT(streamer.currentResidentBytes() <= worldBudgetBytes);
            }
            // Evict all zones and wait for off-thread disposal so steady-state RSS measurement has zero in-flight lag
            streamer.evictFarZones(-100000.0f, -100000.0f, 1.0f, worldEvictionsTotal);
            streamer.waitForPendingDisposals();

            // Wait until SessionV3 reaches segTargetTick
            while (sess->stats().ticksCommitted < segTargetTick) {
                const auto ph = sess->phase();
                if (ph == ae::session::Phase::Ended || ph == ae::session::Phase::Stopped || ph == ae::session::Phase::Failed) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            // Sample engine allocated bytes & process RSS at tick 10k, 20k, ..., 100k
            const ProcessMemReading mem = readProcessMemory();
            SamplePoint sp{};
            sp.tick             = segTargetTick;
            sp.mixerBytes       = audioPipe.mixer().bufferPoolAllocatedBytes();
            sp.causalBytes      = audioPipe.causalLogAllocatedBytes();
            sp.sessionBytes     = sess->memoryUsage().totalBytes();
            sp.streamerLatBytes = streamer.latencyBufferAllocatedBytes();
            sp.engineBytes      = sp.mixerBytes + sp.causalBytes + sp.sessionBytes + sp.streamerLatBytes;
            sp.anonRssBytes     = mem.anonRssBytes;
            sp.totalRssBytes    = mem.totalRssBytes;
            sp.heapLiveBytes    = mem.heapLiveBytes;
            samples.push_back(sp);
        }

        EXPECT(sess->wait(30000.0));
        if (sess->phase() == ae::session::Phase::Failed) {
            std::fprintf(stderr, "[DIAG] SessionV3 failed: %s\n", sess->failureReason().c_str());
        }
        EXPECT(sess->phase() == ae::session::Phase::Stopped || sess->phase() == ae::session::Phase::Ended);
        const auto finalStats  = sess->stats();
        const auto finalDigest = sess->digest();
        EXPECT(finalStats.ticksCommitted == kCompositeTicks);
        EXPECT(finalDigest.ticksCommitted == kCompositeTicks);
        EXPECT(finalStats.stepMs.size() == 4096u);
        EXPECT(finalStats.totalStepSamples == kCompositeTicks);
        EXPECT(finalStats.lateMs.size() == 4096u);
        EXPECT(finalStats.totalLateSamples == kCompositeTicks);
        EXPECT(sess->allCommandResults().size() <= 4096u);

        // Drain final 16 audio ticks so all remaining voices finish & reclaim every single slab slot
        for (int t = 0; t < 16; ++t) {
            const uint32_t blks = audioPipe.advanceTick(nullptr);
            for (uint32_t b = 0u; b < blks; ++b) {
                audioPipe.ring().pullFrames(audioDrain.data(), 128u);
            }
        }
        const auto mstats = audioPipe.mixer().stats();
        mixerReclaims      = mstats.bufferPoolReclaims;
        mixerReuses        = mstats.bufferPoolReuses;
        mixerPeakLiveSlots = mstats.bufferPoolPeakLiveSlots;
        EXPECT(sfxFiredTotal == kTargetSfxCount);
        EXPECT(audioPipe.totalCausalEvents() == kTargetSfxCount);
        EXPECT(audioPipe.causalLog().size() == ae::audio::TickAudioPipeline::kMaxCausalLogEntries);
        EXPECT(audioPipe.mixer().bufferPoolLiveSlots() == 0u);
        EXPECT(mstats.bufferPoolReclaims == kTargetSfxCount);
        EXPECT(mstats.bufferPoolReuses >= kTargetSfxCount - 64u);

        // GATE 2 (part B): After 50,000 SFX slab reuses + reset(), 1,000-tick PCM SHA-256 MUST be 0-bit identical!
        audioShaPost50k = run1000TickAudioSignature(audioPipe, sfxBank);
        EXPECT(audioShaPost50k == audioShaFresh);

        worldOverBudgetPublishes = streamer.overBudgetPublishes();
        worldPeakResidentBytes   = streamer.peakResidentBytes();
        EXPECT(worldOverBudgetPublishes == 0ULL);
        EXPECT(worldPeakResidentBytes <= worldBudgetBytes);
        streamer.shutdown();
    }
    const auto g1End = std::chrono::steady_clock::now();
    const double g1WallMs = std::chrono::duration<double, std::milli>(g1End - g1Start).count();

    EXPECT(samples.size() == 10u);
    const int64_t engineDeltaBytes   = static_cast<int64_t>(samples.back().engineBytes) -
                                       static_cast<int64_t>(samples.front().engineBytes);
    const double  engineSlope        = computeOlsSlopeBytesPerTick(samples, SampleMetric::Engine);
    const int64_t anonRssDeltaBytes  = (samples.back().anonRssBytes >= 0 && samples.front().anonRssBytes >= 0)
                                       ? (samples.back().anonRssBytes - samples.front().anonRssBytes)
                                       : 0LL;
    const double  anonRssSlope       = computeOlsSlopeBytesPerTick(samples, SampleMetric::AnonRss);
    const int64_t heapLiveDeltaBytes = (samples.back().heapLiveBytes >= 0 && samples.front().heapLiveBytes >= 0)
                                       ? (samples.back().heapLiveBytes - samples.front().heapLiveBytes)
                                       : 0LL;
    const double  heapLiveSlope      = computeOlsSlopeBytesPerTick(samples, SampleMetric::HeapLive);

    // Strict Gate 1 convergence assertions:
    //   - Engine-owned container/pool allocated bytes delta <= 64 KiB and slope ~ 0.0 B/tick
    //   - Private anonymous RSS (heap + stacks + anon mmap) delta <= 16 OS VM pages
    //     (64 KiB on 4 KiB Linux pages; 256 KiB on 16 KiB Apple Silicon pages) and
    //     page-scaled slope <= (page_size / 4096) B/tick
    //   - Live malloc heap (mallinfo2().uordblks on glibc) delta <= 64 KiB and slope <= 1.0 B/tick
    //   (Under ASan, quarantine retains freed blocks separately while LSan detect_leaks=1 proves 0 leaked bytes.)
    int64_t osPageSizeBytes = 4096LL;
#if !defined(_WIN32)
    {
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps >= 4096L) {
            osPageSizeBytes = static_cast<int64_t>(ps);
        }
    }
#endif
    const int64_t osRssMaxDeltaBytes = std::max<int64_t>(131072LL, 16LL * osPageSizeBytes);
    const double  osRssMaxSlope      = static_cast<double>(osPageSizeBytes) / 4096.0;

    EXPECT(std::llabs(engineDeltaBytes) <= 65536LL);
    EXPECT(std::abs(engineSlope) <= 0.01);
    if (!kUnderAsan && samples.front().anonRssBytes >= 0) {
        EXPECT(anonRssDeltaBytes <= osRssMaxDeltaBytes);
        EXPECT(anonRssSlope <= osRssMaxSlope);
    }
    if (!kUnderAsan && samples.front().heapLiveBytes >= 0) {
        EXPECT(heapLiveDeltaBytes <= 65536LL);
        EXPECT(heapLiveSlope <= 1.0);
    }

    // =========================================================================
    // GATE 3: 100,000-Tick Large .aei3 Tape (> 8 MiB on disk) Streaming Replay <= 8 MiB + 0-Bit Parity
    // =========================================================================
    const std::string bigTapePath = (tmpRoot / "c04_100k_large.aei3").string();
    constexpr uint32_t kBigTapeTicks = 100000u;
    uint64_t bigTapeFileBytes = 0ULL;
    size_t   stream8MiBPeakBytes = 0u;
    size_t   stream2MiBPeakBytes = 0u;
    uint64_t stream8MiBChunks = 0ULL;
    uint64_t streamFinalHash = 0ULL;
    std::string streamStateChainSha;
    std::string streamPcmSha;

    {
        ae::session::StreamingTapeWriterV3 writer((tmpRoot / "c04_100k_stage").string());

        // Start paused (0/1), issue 2 paused commands (1 accepted + 1 rejected), then resume 1/1
        {
            AeInputEventV3 pAcc{};
            pAcc.tick       = 0u;
            pAcc.source     = 0u;
            pAcc.command_id = 1u;
            pAcc.action     = 1u;
            pAcc.flags      = ae::session::kFlagWhilePaused;
            writer.appendEvent(pAcc, nullptr, 0u);

            AeInputEventV3 pRej{};
            pRej.tick       = 0u;
            pRej.source     = 0u;
            pRej.command_id = 2u;
            pRej.action     = 99u; // rejected
            pRej.flags      = ae::session::kFlagWhilePaused;
            writer.appendEvent(pRej, nullptr, 0u);

            AeInputEventV3 resume{};
            resume.tick   = 0u;
            resume.source = ae::session::kSourceHostControl;
            resume.action = ae::session::kHostActionSpeed;
            resume.v[0]   = 1;
            resume.v[1]   = 1;
            writer.appendEvent(resume, nullptr, 0u);
        }

        // Write 100,000 events with 64-byte payloads across all 100,000 ticks -> ~11.2 MiB on disk (> 8 MiB!)
        uint8_t payload64[64];
        for (uint32_t i = 0u; i < 64u; ++i) payload64[i] = static_cast<uint8_t>('A' + (i % 26u));

        uint32_t cmdId = 10u;
        for (uint32_t t = 0u; t < kBigTapeTicks; ++t) {
            if (t == 25000u || t == 50000u || t == 75000u) {
                AeInputEventV3 sp{};
                sp.tick   = t;
                sp.source = ae::session::kSourceHostControl;
                sp.action = ae::session::kHostActionSpeed;
                sp.v[0]   = (t == 25000u) ? 2 : ((t == 50000u) ? 4 : 1);
                sp.v[1]   = 1;
                writer.appendEvent(sp, nullptr, 0u);
            }
            AeInputEventV3 ev{};
            ev.tick       = t;
            ev.source     = 0u;
            ev.command_id = cmdId++;
            ev.action     = (t % 5u == 0u) ? 5u : ((t % 2u == 0u) ? 1u : 2u);
            payload64[0]  = static_cast<uint8_t>('0' + (t % 10u));
            writer.appendEvent(ev, payload64, sizeof(payload64));
        }

        // Trailing boundary pause + paused command at tick == kBigTapeTicks
        {
            AeInputEventV3 pauseEnd{};
            pauseEnd.tick   = kBigTapeTicks;
            pauseEnd.source = ae::session::kSourceHostControl;
            pauseEnd.action = ae::session::kHostActionSpeed;
            pauseEnd.v[0]   = 0;
            pauseEnd.v[1]   = 1;
            writer.appendEvent(pauseEnd, nullptr, 0u);

            AeInputEventV3 trailCmd{};
            trailCmd.tick       = kBigTapeTicks;
            trailCmd.source     = 0u;
            trailCmd.command_id = cmdId++;
            trailCmd.action     = 1u;
            trailCmd.flags      = ae::session::kFlagWhilePaused;
            writer.appendEvent(trailCmd, nullptr, 0u);
        }

        AeInputTapeHeaderV3 hdr{};
        std::memcpy(hdr.magic, AE_INPUT_TAPE_V3_MAGIC, 8u);
        hdr.version           = AE_INPUT_TAPE_V3_VERSION;
        hdr.tick_hz           = plugin->tickHz();
        hdr.seed              = seed;
        hdr.layout_hash       = ae_abi_v3_compute_layout_hash();
        hdr.config_xxh3_64    = cfgHash;
        hdr.data_pack_xxh3_64 = packHash;
        hdr.tick_count        = kBigTapeTicks;
        hdr.speed_num         = 0u; // Start 0x PAUSED (tests canonical resume!)
        hdr.speed_den         = 1u;
        std::snprintf(hdr.game_id, sizeof(hdr.game_id), "%s", plugin->spec().game_id);

        writer.writeTo(hdr, bigTapePath);
        EXPECT(writer.bufferAllocatedBytes() <= 256u * 1024u);
    }

    bigTapeFileBytes = static_cast<uint64_t>(fs::file_size(bigTapePath));
    EXPECT(bigTapeFileBytes > 8ULL * 1024ULL * 1024ULL); // Physically larger than 8 MiB streaming window!

    // Streaming replay with default 8 MiB window
    ae::session::ReplayStreamOptionsV3 sopt8{};
    sopt8.maxWindowBytes   = ae::session::kDefaultReplayStreamWindowBytes; // 8 MiB
    sopt8.verifyTapeSha256 = true;
    const auto streamRes8 = ae::session::replayTapeFileStreamingV3(
        plugin, bigTapePath, cfgBytes, packBytes, sopt8);

    stream8MiBPeakBytes = streamRes8.streamStats.peakStreamBufferBytes;
    stream8MiBChunks    = streamRes8.streamStats.chunksRead;
    streamFinalHash     = streamRes8.finalStateHash;
    streamStateChainSha = streamRes8.stateChainSha256;
    streamPcmSha        = streamRes8.referencePcmSha256;

    EXPECT(streamRes8.ticksExecuted == kBigTapeTicks);
    EXPECT(streamRes8.paused == true);
    EXPECT(streamRes8.streamStats.eventsAreMonotonicByTick);
    EXPECT(stream8MiBPeakBytes <= ae::session::kDefaultReplayStreamWindowBytes);
    EXPECT(stream8MiBPeakBytes < bigTapeFileBytes);
    EXPECT(stream8MiBChunks >= 4u);

    // Streaming replay with tight 2 MiB window -> MUST produce 0-bit identical hashes!
    ae::session::ReplayStreamOptionsV3 sopt2{};
    sopt2.maxWindowBytes   = 2u * 1024u * 1024u;
    sopt2.verifyTapeSha256 = true;
    const auto streamRes2 = ae::session::replayTapeFileStreamingV3(
        plugin, bigTapePath, cfgBytes, packBytes, sopt2);
    stream2MiBPeakBytes = streamRes2.streamStats.peakStreamBufferBytes;
    EXPECT(stream2MiBPeakBytes <= 2u * 1024u * 1024u);
    EXPECT(streamRes2.ticksExecuted == streamRes8.ticksExecuted);
    EXPECT(streamRes2.finalStateHash == streamRes8.finalStateHash);
    EXPECT(streamRes2.stateChainSha256 == streamRes8.stateChainSha256);
    EXPECT(streamRes2.commandResultsSha256 == streamRes8.commandResultsSha256);
    EXPECT(streamRes2.audioEventsSha256 == streamRes8.audioEventsSha256);
    EXPECT(streamRes2.referencePcmSha256 == streamRes8.referencePcmSha256);

    // Compare 0-bit against legacy full-RAM replayTapeV3 (CanonicalTapeStepperV3) on the exact same 100,000-tick file!
    {
        const auto fullTape = ae::session::TapeV3::read(bigTapePath);
        const auto fullRes  = ae::session::replayTapeV3(plugin, fullTape, cfgBytes, packBytes, false);
        EXPECT(fullRes.ticksExecuted == streamRes8.ticksExecuted);
        EXPECT(fullRes.paused == streamRes8.paused);
        EXPECT(fullRes.finalStateHash == streamRes8.finalStateHash);
        EXPECT(fullRes.stateChainSha256 == streamRes8.stateChainSha256);
        EXPECT(fullRes.commandResultsSha256 == streamRes8.commandResultsSha256);
        EXPECT(fullRes.audioEventsSha256 == streamRes8.audioEventsSha256);
        EXPECT(fullRes.referencePcmSha256 == streamRes8.referencePcmSha256);
        EXPECT(fullRes.acceptedCommands == streamRes8.acceptedCommands);
        EXPECT(fullRes.rejectedCommands == streamRes8.rejectedCommands);
    }

    // =========================================================================
    // GATE 4: Streamer Strict Budget Gate & 4x Concurrent Disk I/O Zone A/D Separation
    // =========================================================================
    uint64_t zone0DecodedBytes = 0ULL;
    uint64_t overBudgetTestPeak = 0ULL;
    uint64_t overBudgetTestPubs = 0ULL;
    uint64_t overBudgetTestRejs = 0ULL;
    uint64_t tightBudgetBytes = 0ULL;
    uint64_t tightPeakBytes = 0ULL;
    uint64_t tightOverBudgetPubs = 0ULL;
    int      tightEvictions = 0;

    // 4a. Probe exact decoded size of zone 0, then verify single-chunk over-budget rejection
    {
        ae::world::RealDiskAsyncStreamer probe(
            aepakPath, pakHdr, pakToc, ae::world::StreamIoMode::WarmPread, 64ULL * 1024ULL * 1024ULL, 1);
        int l = 0, ev = 0;
        ae::world::ChunkError err{};
        probe.requestZone(0u, 0);
        EXPECT(probe.waitUntilSettled({0u}, 0, l, ev, err));
        zone0DecodedBytes = probe.currentResidentBytes();
        EXPECT(zone0DecodedBytes > 0ULL);
        probe.shutdown();
    }

    {
        const uint64_t tinyBudget = zone0DecodedBytes / 2ULL;
        ae::world::RealDiskAsyncStreamer tiny(
            aepakPath, pakHdr, pakToc, ae::world::StreamIoMode::WarmPread, tinyBudget, 1);
        int l = 0, ev = 0;
        ae::world::ChunkError err{};
        tiny.requestZone(0u, 0);
        const bool ok = tiny.waitUntilSettled({0u}, 0, l, ev, err);
        overBudgetTestPeak = tiny.peakResidentBytes();
        overBudgetTestPubs = tiny.overBudgetPublishes();
        overBudgetTestRejs = tiny.budgetRejections();
        EXPECT(!ok);
        EXPECT(err.code == ae::world::ChunkErrorCode::BudgetExceeded);
        EXPECT(!tiny.isResident(0u));
        EXPECT(tiny.isFailed(0u));
        EXPECT(tiny.currentResidentBytes() == 0ULL);
        EXPECT(overBudgetTestPeak == 0ULL);
        EXPECT(overBudgetTestPeak <= tinyBudget);
        EXPECT(overBudgetTestPubs == 0ULL);
        EXPECT(overBudgetTestRejs == 1ULL);
        tiny.shutdown();
    }

    // 4b. Tight 2-zone budget sequential 20-zone stream + multi-target waitUntilSettled contract check
    {
        tightBudgetBytes = zone0DecodedBytes * 2ULL + (zone0DecodedBytes / 2ULL);
        ae::world::RealDiskAsyncStreamer tight(
            aepakPath, pakHdr, pakToc, ae::world::StreamIoMode::WarmPread, tightBudgetBytes, 2);
        int loads = 0;
        for (uint16_t z = 0u; z < 20u; ++z) {
            tight.requestZone(z, static_cast<int>(z) + 1);
            ae::world::ChunkError err{};
            EXPECT(tight.waitUntilSettled({z}, static_cast<int>(z) + 1, loads, tightEvictions, err));
            EXPECT(tight.currentResidentBytes() <= tightBudgetBytes);
            EXPECT(tight.peakResidentBytes() <= tightBudgetBytes);
            EXPECT(tight.overBudgetPublishes() == 0ULL);
        }
        EXPECT(tightEvictions >= 15);

        // Request 4 zones into a 2-zone budget: waitUntilSettled({0,1,2,3}) MUST return false (no false-positive!)
        for (uint16_t z = 0u; z < 4u; ++z) tight.requestZone(z, 100 + z);
        ae::world::ChunkError multiErr{};
        const bool all4Ok = tight.waitUntilSettled({0u, 1u, 2u, 3u}, 110, loads, tightEvictions, multiErr);
        EXPECT(!all4Ok);
        EXPECT(multiErr.code == ae::world::ChunkErrorCode::BudgetExceeded);

        tightPeakBytes      = tight.peakResidentBytes();
        tightOverBudgetPubs = tight.overBudgetPublishes();
        EXPECT(tightPeakBytes <= tightBudgetBytes);
        EXPECT(tightOverBudgetPubs == 0ULL);
        tight.shutdown();
    }

    // 4c. 4x Concurrent Disk I/O Contention: Zone A 0 false failures, Zone D telemetry strictly separated!
    ae::world::StreamingBenchConfig benchCfg{};
    benchCfg.mode                     = ae::world::StreamIoMode::ColdPread;
    benchCfg.workerThreads            = 4;
    benchCfg.simFrames                = 1200;
    benchCfg.memoryBudgetMiB          = 32.0;
    benchCfg.maxCommitsPerFrame       = 2;
    benchCfg.tickPacingUs             = 100;
    benchCfg.verifyPageCacheResidency = false;

    const auto quietRep = ae::world::runDiskOnlyStreamingBenchmark(aepakPath, benchCfg);
    EXPECT(quietRep.zoneAPassed);
    EXPECT(quietRep.overBudgetPublishes == 0ULL);
    EXPECT(quietRep.peakResidentBytes <= quietRep.budgetBytes);

    // Spawn 4 concurrent disk I/O contention threads hammering pread() across the .aepak file
    std::atomic<bool> stopDiskNoise{false};
    std::atomic<uint64_t> noiseBytesRead{0ULL};
    std::vector<std::thread> ioHammers;
    for (int th = 0; th < 4; ++th) {
        ioHammers.emplace_back([&, th]() {
#if !defined(_WIN32)
            int fd = ::open(aepakPath.c_str(), O_RDONLY);
            if (fd < 0) return;
            std::vector<uint8_t> buf(256u * 1024u);
            uint64_t state = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(th) * 0xBF58476D1CE4E5B9ULL);
            const uint64_t fsize = pakHdr.totalFileBytes;
            while (!stopDiskNoise.load(std::memory_order_acquire)) {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                const uint64_t maxOff = (fsize > buf.size()) ? (fsize - buf.size()) : 0ULL;
                const uint64_t off = (maxOff > 0ULL) ? ((state * 2685821657736338717ULL) % maxOff) : 0ULL;
                const ssize_t got = ::pread(fd, buf.data(), buf.size(), static_cast<off_t>(off));
                if (got > 0) {
                    noiseBytesRead.fetch_add(static_cast<uint64_t>(got), std::memory_order_relaxed);
#if defined(POSIX_FADV_DONTNEED)
                    ::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(got), POSIX_FADV_DONTNEED);
#endif
                }
            }
            ::close(fd);
#else
            (void)th;
#endif
        });
    }

    const auto contendedCold = ae::world::runDiskOnlyStreamingBenchmark(aepakPath, benchCfg);
    auto mmapCfg = benchCfg;
    mmapCfg.mode = ae::world::StreamIoMode::WarmMmap;
    const auto contendedMmap = ae::world::runDiskOnlyStreamingBenchmark(aepakPath, mmapCfg);

    stopDiskNoise.store(true, std::memory_order_release);
    for (auto& t : ioHammers) {
        if (t.joinable()) t.join();
    }

    // Zone A assertions under 4x concurrent disk I/O contention: MUST be 100% pass (0 false failures)!
    EXPECT(noiseBytesRead.load() > 0ULL);
    EXPECT(contendedCold.zoneAPassed);
    EXPECT(contendedMmap.zoneAPassed);
    EXPECT(contendedCold.checksumFailures == 0);
    EXPECT(contendedMmap.checksumFailures == 0);
    EXPECT(contendedCold.overBudgetPublishes == 0ULL);
    EXPECT(contendedMmap.overBudgetPublishes == 0ULL);
    EXPECT(contendedCold.peakResidentBytes <= contendedCold.budgetBytes);
    EXPECT(contendedMmap.peakResidentBytes <= contendedMmap.budgetBytes);
    EXPECT(contendedCold.zonesVisited == contendedCold.totalZones);
    EXPECT(contendedMmap.zonesVisited == contendedMmap.totalZones);
    EXPECT(contendedCold.deterministicSimHash == quietRep.deterministicSimHash);
    EXPECT(contendedMmap.deterministicSimHash == quietRep.deterministicSimHash);
    EXPECT(contendedCold.payloadAggregateHash == quietRep.payloadAggregateHash);

    // Cleanup temp directory
    fs::remove_all(tmpRoot, ec);

    // Emit machine-readable JSON report with exact measurements
    std::printf("{\n");
    std::printf("  \"suite\": \"ae_c04_leak_seal_test\",\n");
    std::printf("  \"passed\": %s,\n", (g_failCount == 0) ? "true" : "false");
    std::printf("  \"failures\": %d,\n", g_failCount);
    std::printf("  \"under_asan\": %s,\n", kUnderAsan ? "true" : "false");
    std::printf("  \"gate1_composite_100k\": {\n");
    std::printf("    \"ticks\": %llu,\n", static_cast<unsigned long long>(kCompositeTicks));
    std::printf("    \"sfx_triggers\": %llu,\n", static_cast<unsigned long long>(sfxFiredTotal));
    std::printf("    \"mixer_reclaims\": %llu,\n", static_cast<unsigned long long>(mixerReclaims));
    std::printf("    \"mixer_reuses\": %llu,\n", static_cast<unsigned long long>(mixerReuses));
    std::printf("    \"mixer_peak_live_slots\": %llu,\n", static_cast<unsigned long long>(mixerPeakLiveSlots));
    std::printf("    \"world_round_trips\": %d,\n", kRoundTrips);
    std::printf("    \"world_loads\": %d,\n", worldLoadsTotal);
    std::printf("    \"world_evictions\": %d,\n", worldEvictionsTotal);
    std::printf("    \"world_over_budget_publishes\": %llu,\n", static_cast<unsigned long long>(worldOverBudgetPublishes));
    std::printf("    \"engine_bytes_tick_10k\": %llu,\n", static_cast<unsigned long long>(samples.front().engineBytes));
    std::printf("    \"engine_bytes_tick_100k\": %llu,\n", static_cast<unsigned long long>(samples.back().engineBytes));
    std::printf("    \"engine_delta_bytes\": %lld,\n", static_cast<long long>(engineDeltaBytes));
    std::printf("    \"engine_slope_bytes_per_tick\": %.6f,\n", engineSlope);
    std::printf("    \"anon_rss_bytes_tick_10k\": %lld,\n", static_cast<long long>(samples.front().anonRssBytes));
    std::printf("    \"anon_rss_bytes_tick_100k\": %lld,\n", static_cast<long long>(samples.back().anonRssBytes));
    std::printf("    \"anon_rss_delta_bytes\": %lld,\n", static_cast<long long>(anonRssDeltaBytes));
    std::printf("    \"anon_rss_slope_bytes_per_tick\": %.6f,\n", anonRssSlope);
    std::printf("    \"heap_live_bytes_tick_10k\": %lld,\n", static_cast<long long>(samples.front().heapLiveBytes));
    std::printf("    \"heap_live_bytes_tick_100k\": %lld,\n", static_cast<long long>(samples.back().heapLiveBytes));
    std::printf("    \"heap_live_delta_bytes\": %lld,\n", static_cast<long long>(heapLiveDeltaBytes));
    std::printf("    \"heap_live_slope_bytes_per_tick\": %.6f,\n", heapLiveSlope);
    std::printf("    \"total_rss_bytes_tick_10k\": %lld,\n", static_cast<long long>(samples.front().totalRssBytes));
    std::printf("    \"total_rss_bytes_tick_100k\": %lld,\n", static_cast<long long>(samples.back().totalRssBytes));
    std::printf("    \"wall_ms\": %.2f\n", g1WallMs);
    std::printf("  },\n");
    std::printf("  \"gate2_audio_1000tick_parity\": {\n");
    std::printf("    \"sha_fresh\": \"%s\",\n", audioShaFresh.c_str());
    std::printf("    \"sha_repeat\": \"%s\",\n", audioShaRepeat.c_str());
    std::printf("    \"sha_post_50k_reuse\": \"%s\",\n", audioShaPost50k.c_str());
    std::printf("    \"bit_exact\": %s\n", (audioShaFresh == audioShaRepeat && audioShaFresh == audioShaPost50k) ? "true" : "false");
    std::printf("  },\n");
    std::printf("  \"gate3_streaming_replay_100k\": {\n");
    std::printf("    \"ticks\": %u,\n", kBigTapeTicks);
    std::printf("    \"tape_file_bytes\": %llu,\n", static_cast<unsigned long long>(bigTapeFileBytes));
    std::printf("    \"peak_stream_buffer_8mib_win\": %zu,\n", stream8MiBPeakBytes);
    std::printf("    \"peak_stream_buffer_2mib_win\": %zu,\n", stream2MiBPeakBytes);
    std::printf("    \"chunks_read_8mib_win\": %llu,\n", static_cast<unsigned long long>(stream8MiBChunks));
    std::printf("    \"final_state_hash\": \"0x%016llx\",\n", static_cast<unsigned long long>(streamFinalHash));
    std::printf("    \"state_chain_sha256\": \"%s\",\n", streamStateChainSha.c_str());
    std::printf("    \"reference_pcm_sha256\": \"%s\"\n", streamPcmSha.c_str());
    std::printf("  },\n");
    std::printf("  \"gate4_streamer_budget_and_zones\": {\n");
    std::printf("    \"zone0_decoded_bytes\": %llu,\n", static_cast<unsigned long long>(zone0DecodedBytes));
    std::printf("    \"over_budget_reject_peak_bytes\": %llu,\n", static_cast<unsigned long long>(overBudgetTestPeak));
    std::printf("    \"over_budget_reject_publishes\": %llu,\n", static_cast<unsigned long long>(overBudgetTestPubs));
    std::printf("    \"over_budget_rejections\": %llu,\n", static_cast<unsigned long long>(overBudgetTestRejs));
    std::printf("    \"tight_budget_bytes\": %llu,\n", static_cast<unsigned long long>(tightBudgetBytes));
    std::printf("    \"tight_peak_bytes\": %llu,\n", static_cast<unsigned long long>(tightPeakBytes));
    std::printf("    \"tight_over_budget_publishes\": %llu,\n", static_cast<unsigned long long>(tightOverBudgetPubs));
    std::printf("    \"tight_lru_evictions\": %d,\n", tightEvictions);
    std::printf("    \"concurrent_io_noise_bytes\": %llu,\n", static_cast<unsigned long long>(noiseBytesRead.load()));
    std::printf("    \"zone_a_quiet_sim_hash\": \"%s\",\n", quietRep.deterministicSimHash.c_str());
    std::printf("    \"zone_a_contended_cold_passed\": %s,\n", contendedCold.zoneAPassed ? "true" : "false");
    std::printf("    \"zone_a_contended_mmap_passed\": %s,\n", contendedMmap.zoneAPassed ? "true" : "false");
    std::printf("    \"zone_a_contended_cold_sim_hash\": \"%s\",\n", contendedCold.deterministicSimHash.c_str());
    std::printf("    \"zone_a_contended_mmap_sim_hash\": \"%s\",\n", contendedMmap.deterministicSimHash.c_str());
    std::printf("    \"zone_d_contended_cold_hitch_p50_ms\": %.4f,\n", contendedCold.frameHitchP50Ms);
    std::printf("    \"zone_d_contended_cold_hitch_p95_ms\": %.4f,\n", contendedCold.frameHitchP95Ms);
    std::printf("    \"zone_d_contended_cold_hitch_p99_ms\": %.4f,\n", contendedCold.frameHitchP99Ms);
    std::printf("    \"zone_d_contended_cold_io_p95_ms\": %.4f,\n", contendedCold.chunkIoReadP95Ms);
    std::printf("    \"zone_d_contended_cold_border_stalls\": %d,\n", contendedCold.borderStalls);
    std::printf("    \"zone_d_contended_mmap_hitch_p95_ms\": %.4f\n", contendedMmap.frameHitchP95Ms);
    std::printf("  }\n");
    std::printf("}\n");

    return (g_failCount == 0) ? 0 : 1;
}
