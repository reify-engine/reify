// tests/verify/ae_c24_composite_endurance_test.cpp — Wave 5 C24 Composite Endurance & Showcase Suite
// Exercises all Reify 0.1.0 pillars in a single composite session (0% genre hardcoding, 0% human GUI):
//   1. Accelerated N-tick (default 2,000 CTest / 100,000 --endurance) 3,072-entity spatial+ORCA+DDA FoW
//      + StepperV3 + Jolt multi-layer physics + 32-bone MotionKernel + physical Acoustics (48kHz)
//      + ae::vfx + RealDiskAsyncStreamer -> 0 B/tick leak slope (50%->100%) + cross-compiler 0-bit hash.
//   2. Realtime GPU+Audio composite run (1920x1080 + 2560x1440) -> 256^3 DC + ae::surf + Fast BC7
//      + Skinned GLB DQS + 1,024 dynamic lights + Hangul UTF-8 HUD + VFX WBOIT + SubmissionLedger 0
//      + Vulkan Validation 0/0 + 2048x1152 `c24_composite_showcase.png` + SHA-256.

#include "c24_composite_gpu.hpp"
#include "ae/json.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <new>
#include <string>
#include <vector>

#if defined(__has_feature)
#  define AE_C24_HAS_ASAN __has_feature(address_sanitizer)
#  define AE_C24_HAS_TSAN __has_feature(thread_sanitizer)
#else
#  define AE_C24_HAS_ASAN 0
#  define AE_C24_HAS_TSAN 0
#endif

#if !defined(__SANITIZE_ADDRESS__) && !AE_C24_HAS_ASAN && !defined(__SANITIZE_THREAD__) && !AE_C24_HAS_TSAN
#  if defined(__GNUC__) || defined(__clang__)
#    define AE_C24_NOINLINE __attribute__((noinline))
#  else
#    define AE_C24_NOINLINE
#  endif
AE_C24_NOINLINE void* operator new(std::size_t sz) {
    if (ae::c24::gTrackAudioThreadAlloc) {
        ++ae::c24::gAudioThreadAllocCalls;
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
AE_C24_NOINLINE void* operator new[](std::size_t sz) { return ::operator new(sz); }
AE_C24_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
AE_C24_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
AE_C24_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
AE_C24_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

#if !defined(_WIN32)
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int g_fails = 0;
std::string g_firstFailMsg;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[C24][FAIL] %s\n", msg);
        if (g_firstFailMsg.empty() && msg) g_firstFailMsg = msg;
        ++g_fails;
    } else {
        std::printf("[C24][PASS] %s\n", msg);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: ae_c24_composite_endurance_test <libgame_r1a_runtime.so> "
                             "[--endurance] [--ticks N] [--frames1080 N] [--frames1440 N] "
                             "[--cpu-only] [--showcase-out path] [--report-out json]\n");
        return 2;
    }

    const std::string pluginPath = argv[1];
    uint64_t totalTicks  = 2000u;
    uint32_t frames1080  = 30u;
    uint32_t frames1440  = 8u;
    bool     cpuOnly     = false;
    std::string showcaseOut;
    std::string reportOut;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--endurance") {
            totalTicks = 100000u;
            frames1080 = 600u;
            frames1440 = 120u;
        } else if (a == "--cpu-only") {
            cpuOnly = true;
        } else if (a == "--ticks" && i + 1 < argc) {
            totalTicks = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--frames1080" && i + 1 < argc) {
            frames1080 = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--frames1440" && i + 1 < argc) {
            frames1440 = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--showcase-out" && i + 1 < argc) {
            showcaseOut = argv[++i];
        } else if (a == "--report-out" && i + 1 < argc) {
            reportOut = argv[++i];
        }
    }

    ae::physics::init_physics_runtime();

    const unsigned long long pid =
#if defined(_WIN32)
        0ULL;
#else
        static_cast<unsigned long long>(::getpid());
#endif
    fs::path tmpDir;
    std::error_code ec;
#if !defined(_WIN32)
    {
        const fs::path baseTmp = fs::temp_directory_path(ec);
        std::string tmpl = ((ec ? fs::path("/tmp") : baseTmp) /
                            ("ae_c24_composite_" + std::to_string(pid) + "_XXXXXX")).string();
        std::vector<char> tmplBuf(tmpl.begin(), tmpl.end());
        tmplBuf.push_back('\0');
        char* created = ::mkdtemp(tmplBuf.data());
        if (!created) {
            std::fprintf(stderr, "[C24][FAIL] mkdtemp failed for template: %s\n", tmpl.c_str());
            ae::physics::shutdown_physics_runtime();
            return 1;
        }
        tmpDir = fs::path(created);
    }
#else
    tmpDir = fs::temp_directory_path() / ("ae_c24_composite_" + std::to_string(pid));
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir, ec);
#endif
    struct TmpDirGuard {
        fs::path dir;
        ~TmpDirGuard() {
            if (!dir.empty()) {
                std::error_code rmEc;
                fs::remove_all(dir, rmEc);
            }
        }
    } tmpDirGuard{tmpDir};
    if (showcaseOut.empty()) showcaseOut = (tmpDir / "c24_composite_showcase.png").string();

    // 1. Prepare real .aepak v5 world & RealDiskAsyncStreamer (8 MiB strict budget)
    const std::string aepakPath = (tmpDir / "c24_world.aepak").string();
    auto worldGen = ae::world::generateAndVerifyWorld100(ae::world::WorldGenConfig{});
    check(worldGen.qa.passed, "World100 generation QA passed");
    auto pakRes = ae::world::buildAepakFile(worldGen, aepakPath, 33, 16);
    check(pakRes.ok && pakRes.xorshiftFillBytes == 0, "Real .aepak v5 built with 0 synthetic fill");
    ae::world::AepakHeader pakHdr{};
    std::vector<ae::world::AepakZoneTocEntry> pakToc;
    std::string pakErr;
    const bool pakIndexOk = pakRes.ok && ae::world::readAepakIndex(aepakPath, pakHdr, pakToc, pakErr);
    check(pakIndexOk && !pakToc.empty(), "readAepakIndex succeeded");
    if (!pakRes.ok || !pakIndexOk || pakToc.empty()) {
        std::fprintf(stderr, "[C24][FAIL] Aborting before tick loop: .aepak build/index failed (%s)\n",
                     pakErr.c_str());
        ae::physics::shutdown_physics_runtime();
        return 1;
    }

    const uint64_t worldBudget = 8ULL * 1024ULL * 1024ULL;
    ae::world::RealDiskAsyncStreamer streamer(
        aepakPath, pakHdr, pakToc, ae::world::StreamIoMode::WarmPread, worldBudget, 2);
    check(streamer.isOpen(), "RealDiskAsyncStreamer opened");
    if (!streamer.isOpen()) {
        std::fprintf(stderr, "[C24][FAIL] Aborting before tick loop: RealDiskAsyncStreamer failed to open %s\n",
                     aepakPath.c_str());
        streamer.shutdown();
        ae::physics::shutdown_physics_runtime();
        return 1;
    }

    // 2. Load ABI v3 plugin into StepperV3 alongside CompositeWorldState
    auto plugin = ae::session::PluginV3::load(pluginPath);
    const std::vector<uint8_t> cfgBytes{'c','2','4','_','c','f','g'};
    const std::vector<uint8_t> packBytes{'c','2','4','_','p','k'};
    const uint64_t masterSeed = 2026122824ULL;
    ae::session::StepperV3 stepper(plugin, masterSeed, cfgBytes, packBytes);

    ae::core::DeterministicThreadPool pool(ae::c24::kNumThreads);
    ae::c24::CompositeWorldState sim;
    sim.init(masterSeed);

    ae::c24::EnduranceSummary sum{};
    ae::Sha256 chainSha;
    // Pre-allocate AND pre-touch benchmark timing buffer before tick 1 so Linux demand-paging
    // of the harness timing array does not pollute steady-state Anonymous RSS slope measurement.
    std::vector<double> tickTimes(static_cast<size_t>(totalTicks), 0.0);
    double tickSumMs = 0.0;

    const uint64_t q1 = totalTicks / 4u;
    const uint64_t q2 = totalTicks / 2u;
    const uint64_t q3 = (totalTicks * 3u) / 4u;
    const uint64_t q4 = totalTicks;

    // Pre-allocate StepperV3 reusable vectors for 0-churn steady-state stepping
    std::vector<AeInputEventV3> stepEvs(1u);
    const std::vector<uint8_t>  emptyPayload;
    AeHostSpeedV3               hostSpeed{1u, 1u, 0u, 0u};
    ae::session::CommittedStepV3 stepOut;

    uint64_t lastHash = 0u;
    const auto* rawApi = plugin->api();
    const bool declaresCustomInvariants =
        ((plugin->spec().capability_flags & AE_CAP_BIT_CUSTOM_INVARIANTS) != 0u);
    const bool hasCheckInvariantsHook = (rawApi != nullptr && rawApi->check_invariants != nullptr);
    sum.declares_custom_invariants = declaresCustomInvariants;
    sum.has_check_invariants_hook  = hasCheckInvariantsHook;
    char invBuf[128]{};
    bool invariantAborted = false;
    ae::c24::GpuBenchStats g1080{}, g1440{};

    auto countSamples = [&](uint64_t minTick) -> size_t {
        size_t n = 0u;
        for (const auto& cp : sum.checkpoints) {
            if (cp.tick >= minTick) ++n;
        }
        return n;
    };

    auto writeReportJson = [&](bool ok, const std::string& failureReason) -> bool {
        if (reportOut.empty()) return true;
        const size_t lateSamples = countSamples(q2);
        const size_t fullSamples = countSamples(q1);
        const bool slopesValid = (lateSamples >= 3u && fullSamples >= 3u &&
                                  std::isfinite(sum.slope_engine_b_per_tick) &&
                                  std::isfinite(sum.slope_engine_fixed_b_per_tick));
        auto numOrNull = [](double v) -> ae::Json {
            return std::isfinite(v) ? ae::Json(v) : ae::Json(nullptr);
        };
        char hx[24];
        std::snprintf(hx, sizeof(hx), "0x%016llx", static_cast<unsigned long long>(sum.final_state_xxh3));
        ae::Json rep = ae::Json::object();
        rep["ok"] = ok;
        rep["failure_reason"] = failureReason.empty() ? ae::Json(nullptr) : ae::Json(failureReason);
        rep["ticks"] = static_cast<int64_t>(sum.ticks_executed);
        rep["entities"] = static_cast<int64_t>(sum.entity_count);
        rep["tick_mean_ms"] = sum.tick_mean_ms;
        rep["tick_p50_ms"] = sum.tick_p50_ms;
        rep["tick_p95_ms"] = sum.tick_p95_ms;
        rep["tick_p99_ms"] = sum.tick_p99_ms;
        rep["final_state_xxh3"] = std::string(hx);
        rep["chain_sha256"] = sum.chain_sha256;
        rep["total_physics_contacts"] = static_cast<int64_t>(sum.total_physics_contacts);
        rep["total_acoustic_events"] = static_cast<int64_t>(sum.total_acoustic_events);
        rep["total_audio_samples"] = static_cast<int64_t>(sum.total_audio_samples);
        rep["audio_peak_abs"] = static_cast<double>(sum.audio_peak_abs);
        rep["audio_nan_inf_count"] = static_cast<int64_t>(sum.audio_nan_inf_count);
        rep["audio_clip_count"] = static_cast<int64_t>(sum.audio_clip_count);
        rep["audio_heap_allocs"] = static_cast<int64_t>(sum.audio_heap_allocs);
        rep["declares_custom_invariants"] = sum.declares_custom_invariants;
        rep["has_check_invariants_hook"] = sum.has_check_invariants_hook;
        rep["invariant_checks_executed"] = static_cast<int64_t>(sum.invariant_checks_executed);
        rep["invariant_violations"] = static_cast<int64_t>(sum.invariant_violations);
        rep["first_invariant_violation"] = sum.first_invariant_violation.empty()
            ? ae::Json(nullptr) : ae::Json(sum.first_invariant_violation);
        rep["world_loads"] = static_cast<int64_t>(sum.world_loads);
        rep["world_evictions"] = static_cast<int64_t>(sum.world_evictions);
        rep["world_over_budget"] = static_cast<int64_t>(sum.world_over_budget);
        rep["world_peak_res_bytes"] = static_cast<int64_t>(sum.world_peak_res_bytes);
        rep["checkpoint_count"] = static_cast<int64_t>(sum.checkpoints.size());
        rep["slope_late_sample_count"] = static_cast<int64_t>(lateSamples);
        rep["slope_full_sample_count"] = static_cast<int64_t>(fullSamples);
        rep["slopes_valid"] = slopesValid;
        rep["slope_engine_b_per_tick"] = numOrNull(sum.slope_engine_b_per_tick);
        rep["slope_engine_fixed_b_per_tick"] = numOrNull(sum.slope_engine_fixed_b_per_tick);
        rep["slope_rss_b_per_tick"] = numOrNull(sum.slope_rss_b_per_tick);
        rep["slope_heap_b_per_tick"] = numOrNull(sum.slope_heap_b_per_tick);
        rep["slope_engine_full_b_per_tick"] = numOrNull(sum.slope_engine_full_b_per_tick);
        rep["slope_rss_full_b_per_tick"] = numOrNull(sum.slope_rss_full_b_per_tick);
        rep["slope_heap_full_b_per_tick"] = numOrNull(sum.slope_heap_full_b_per_tick);
        ae::Json cps = ae::Json::array();
        for (const auto& cp : sum.checkpoints) {
            ae::Json c = ae::Json::object();
            c["tick"] = static_cast<int64_t>(cp.tick);
            c["engine_bytes"] = static_cast<int64_t>(cp.engine_bytes);
            c["engine_fixed_bytes"] = static_cast<int64_t>(cp.engine_fixed_bytes);
            c["streamer_res_bytes"] = static_cast<int64_t>(cp.streamer_res_bytes);
            c["anon_rss_bytes"] = static_cast<int64_t>(cp.anon_rss_bytes);
            c["total_rss_bytes"] = static_cast<int64_t>(cp.total_rss_bytes);
            c["heap_live_bytes"] = static_cast<int64_t>(cp.heap_live_bytes);
            cps.push(std::move(c));
        }
        rep["checkpoints"] = std::move(cps);
        auto makeGpuJson = [](const ae::c24::GpuBenchStats& g) {
            ae::Json j = ae::Json::object();
            j["width"] = static_cast<int64_t>(g.width);
            j["height"] = static_cast<int64_t>(g.height);
            j["frames"] = static_cast<int64_t>(g.frames);
            j["gpu_sim_ticks"] = static_cast<int64_t>(g.gpu_sim_ticks);
            j["gpu_audio_samples"] = static_cast<int64_t>(g.gpu_audio_samples);
            j["gpu_physics_contacts"] = static_cast<int64_t>(g.gpu_physics_contacts);
            j["gpu_acoustic_events"] = static_cast<int64_t>(g.gpu_acoustic_events);
            j["gpu_name"] = g.gpu_name;
            j["cpu_submit_p50_ms"] = g.cpu_submit_p50_ms;
            j["cpu_submit_p95_ms"] = g.cpu_submit_p95_ms;
            j["cpu_submit_p99_ms"] = g.cpu_submit_p99_ms;
            j["gpu_total_p50_ms"] = g.gpu_total_p50_ms;
            j["gpu_total_p95_ms"] = g.gpu_total_p95_ms;
            j["gpu_total_p99_ms"] = g.gpu_total_p99_ms;
            j["ledger_violations"] = static_cast<int64_t>(g.ledger_violations);
            j["val_errors"] = static_cast<int64_t>(g.val_errors);
            j["val_warnings"] = static_cast<int64_t>(g.val_warnings);
            j["dc256_tris"] = static_cast<int64_t>(g.dc256_tris);
            j["dc256_meshlets"] = static_cast<int64_t>(g.dc256_meshlets);
            j["dc256_compile_ms"] = g.dc256_compile_ms;
            j["glb_skinned_verts"] = static_cast<int64_t>(g.glb_skinned_verts);
            j["light_count"] = static_cast<int64_t>(g.light_count);
            return j;
        };
        rep["gpu_1080p"] = makeGpuJson(g1080);
        rep["gpu_1440p"] = makeGpuJson(g1440);
        rep["showcase_path"] = g1080.showcase_path;
        rep["showcase_sha256"] = g1080.showcase_sha256;
        std::ofstream rf(reportOut, std::ios::binary | std::ios::trunc);
        if (!rf.is_open()) {
            std::fprintf(stderr, "[C24][FAIL] Failed to open --report-out for writing: %s\n", reportOut.c_str());
            return false;
        }
        rf << rep.dump(2) << "\n";
        rf.flush();
        const bool writeOk = rf.good();
        rf.close();
        if (!writeOk || rf.fail()) {
            std::fprintf(stderr, "[C24][FAIL] Failed while writing --report-out: %s\n", reportOut.c_str());
            return false;
        }
        return true;
    };

    // P0-A / P1-1: Fail closed if plugin declares AE_CAP_BIT_CUSTOM_INVARIANTS without check_invariants;
    // permit standard undeclared plugins (!declaresCustomInvariants && !hasCheckInvariantsHook).
    if (declaresCustomInvariants && !hasCheckInvariantsHook) {
        sum.invariant_violations = 1u;
        sum.first_invariant_violation = "MISSING_CUSTOM_INVARIANTS_HOOK";
        sum.slope_engine_b_per_tick       = std::numeric_limits<double>::quiet_NaN();
        sum.slope_engine_fixed_b_per_tick = std::numeric_limits<double>::quiet_NaN();
        sum.slope_rss_b_per_tick          = std::numeric_limits<double>::quiet_NaN();
        sum.slope_heap_b_per_tick         = std::numeric_limits<double>::quiet_NaN();
        sum.slope_engine_full_b_per_tick  = std::numeric_limits<double>::quiet_NaN();
        sum.slope_rss_full_b_per_tick     = std::numeric_limits<double>::quiet_NaN();
        sum.slope_heap_full_b_per_tick    = std::numeric_limits<double>::quiet_NaN();
        std::fprintf(stderr, "[C24][INVARIANT][FAIL] plugin declares AE_CAP_BIT_CUSTOM_INVARIANTS without AeGameV3::check_invariants (MISSING_CUSTOM_INVARIANTS_HOOK)\n");
        (void)writeReportJson(false, "MISSING_CUSTOM_INVARIANTS_HOOK");
        streamer.shutdown();
        ae::physics::shutdown_physics_runtime();
        std::fprintf(stderr, "=== C24 Composite Endurance Test FAILED (MISSING_CUSTOM_INVARIANTS_HOOK) ===\n");
        return 1;
    }

    for (uint64_t t = 1u; t <= totalTicks; ++t) {
        const auto t0 = std::chrono::steady_clock::now();

        // Step StepperV3 ABI v3 game plugin in lockstep (0-based pre-step tick = t - 1)
        const AeStepSummaryV3 prevPluginSummary = stepper.lastCommitted();
        AeInputEventV3& ev = stepEvs[0];
        ev = AeInputEventV3{};
        ev.tick = t - 1u; ev.source = 2u; ev.command_id = static_cast<uint32_t>(t);
        ev.action = static_cast<uint32_t>((t % 4u) + 1u);
        stepper.stepCommittedInto(stepEvs, emptyPayload, hostSpeed, stepOut);

        // P0-A: When check_invariants is present, execute it EVERY tick with canonical first-step prev=nullptr!
        if (hasCheckInvariantsHook) {
            invBuf[0] = '\0';
            const AeStepSummaryV3* prevPtr = (t == 1u) ? nullptr : &prevPluginSummary;
            ++sum.invariant_checks_executed;
            const int invRc = rawApi->check_invariants(
                stepper.liveState(), prevPtr, &stepOut.summary, invBuf, sizeof(invBuf));
            if (invRc != AE_V3_OK) {
                ++sum.invariant_violations;
                if (sum.first_invariant_violation.empty()) {
                    sum.first_invariant_violation = (invBuf[0] != '\0') ? std::string(invBuf) : "PLUGIN_INVARIANT_FAILED";
                }
                std::fprintf(stderr, "[C24][INVARIANT][FAIL] tick=%llu plugin check_invariants rc=%d violation=%s\n",
                             static_cast<unsigned long long>(t), invRc, sum.first_invariant_violation.c_str());
                invariantAborted = true;
                break;
            }
        }

        // Stream world zones periodically within 8 MiB strict budget
        if ((t % 200u) == 1u) {
            const uint16_t zid = static_cast<uint16_t>((t / 200u) % pakToc.size());
            streamer.requestZone(zid, static_cast<int>(t));
            int loads = 0, evicts = 0;
            streamer.commitStagedMainThread(static_cast<int>(t), 4, loads, evicts);
            sum.world_loads += loads;
            sum.world_evictions += evicts;
        }

        const uint64_t h = sim.stepOneTick(t, pool, sum, t <= 64u) ^ stepOut.summary.state_hash_64;
        lastHash = h;
        chainSha.update(&h, sizeof(h));

        // P0-4: Execute composite simulation invariant audit EVERY tick
        invBuf[0] = '\0';
        if (!sim.checkInvariants(invBuf, sizeof(invBuf))) {
            ++sum.invariant_violations;
            if (sum.first_invariant_violation.empty()) {
                sum.first_invariant_violation = (invBuf[0] != '\0') ? std::string(invBuf) : "SIM_INVARIANT_FAILED";
            }
            std::fprintf(stderr, "[C24][INVARIANT][FAIL] tick=%llu sim invariant violation=%s\n",
                         static_cast<unsigned long long>(t), sum.first_invariant_violation.c_str());
            invariantAborted = true;
            break;
        }

        const double dtMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        tickTimes[static_cast<size_t>(t - 1u)] = dtMs;
        tickSumMs += dtMs;

        if (t == q1 || t == q2 || t == q3 || t == q4) {
            streamer.waitForPendingDisposals();
            ae::c24::MemCheckpoint cp{};
            cp.tick = t;
            cp.streamer_res_bytes = streamer.currentResidentBytes();
            const uint64_t fixedBytes = streamer.latencyBufferAllocatedBytes() +
                                        sim.trackedMemoryBytes() +
                                        static_cast<uint64_t>(stepper.allocated_bytes());
            cp.engine_fixed_bytes = fixedBytes;
            cp.engine_bytes       = cp.streamer_res_bytes + fixedBytes;
            ae::c24::readProcessMem(cp.anon_rss_bytes, cp.total_rss_bytes, cp.heap_live_bytes);
            sum.checkpoints.push_back(cp);
            std::printf("[C24][MEM] tick=%llu engine=%lluB fixed=%lluB res=%lluB anonRSS=%lldB heapLive=%lldB\n",
                        static_cast<unsigned long long>(cp.tick),
                        static_cast<unsigned long long>(cp.engine_bytes),
                        static_cast<unsigned long long>(cp.engine_fixed_bytes),
                        static_cast<unsigned long long>(cp.streamer_res_bytes),
                        static_cast<long long>(cp.anon_rss_bytes),
                        static_cast<long long>(cp.heap_live_bytes));
        }
    }

    if (invariantAborted) {
        sum.slope_engine_b_per_tick       = std::numeric_limits<double>::quiet_NaN();
        sum.slope_engine_fixed_b_per_tick = std::numeric_limits<double>::quiet_NaN();
        sum.slope_rss_b_per_tick          = std::numeric_limits<double>::quiet_NaN();
        sum.slope_heap_b_per_tick         = std::numeric_limits<double>::quiet_NaN();
        sum.slope_engine_full_b_per_tick  = std::numeric_limits<double>::quiet_NaN();
        sum.slope_rss_full_b_per_tick     = std::numeric_limits<double>::quiet_NaN();
        sum.slope_heap_full_b_per_tick    = std::numeric_limits<double>::quiet_NaN();
        writeReportJson(false, sum.first_invariant_violation);
        streamer.shutdown();
        ae::physics::shutdown_physics_runtime();
        std::fprintf(stderr, "=== C24 Composite Endurance Test FAILED (invariant violation: %s) ===\n",
                     sum.first_invariant_violation.c_str());
        return 1;
    }

    sum.ticks_executed = totalTicks;
    sum.final_state_xxh3 = lastHash;
    auto cdig = chainSha.finalBytes();
    sum.chain_sha256 = ae::Sha256::toHex(cdig.data());
    sum.tick_mean_ms = tickSumMs / static_cast<double>(totalTicks);
    sum.tick_p50_ms  = ae::c24::percentileMs(tickTimes, 0.50);
    sum.tick_p95_ms  = ae::c24::percentileMs(tickTimes, 0.95);
    sum.tick_p99_ms  = ae::c24::percentileMs(tickTimes, 0.99);
    sum.world_over_budget    = streamer.overBudgetPublishes();
    sum.world_peak_res_bytes = streamer.peakResidentBytes();
    sum.slope_engine_b_per_tick       = ae::c24::olsSlope(sum.checkpoints, 0, q2);
    sum.slope_engine_fixed_b_per_tick = ae::c24::olsSlope(sum.checkpoints, 3, q2);
    sum.slope_rss_b_per_tick          = ae::c24::olsSlope(sum.checkpoints, 1, q2);
    sum.slope_heap_b_per_tick         = ae::c24::olsSlope(sum.checkpoints, 2, q2);
    sum.slope_engine_full_b_per_tick  = ae::c24::olsSlope(sum.checkpoints, 0, q1);
    sum.slope_rss_full_b_per_tick     = ae::c24::olsSlope(sum.checkpoints, 1, q1);
    sum.slope_heap_full_b_per_tick    = ae::c24::olsSlope(sum.checkpoints, 2, q1);
    streamer.shutdown();

    std::printf("[C24][CPU] ticks=%llu entities=%u mean=%.4fms p50=%.4fms p95=%.4fms p99=%.4fms "
                "invariants=%llu state_xxh3=0x%016llx chain_sha256=%s\n",
                static_cast<unsigned long long>(sum.ticks_executed), sum.entity_count,
                sum.tick_mean_ms, sum.tick_p50_ms, sum.tick_p95_ms, sum.tick_p99_ms,
                static_cast<unsigned long long>(sum.invariant_violations),
                static_cast<unsigned long long>(sum.final_state_xxh3), sum.chain_sha256.c_str());
    std::printf("[C24][AUDIO] samples=%llu contacts=%llu events=%llu peak=%.4f nan_inf=%llu clip=%llu heap_allocs=%llu\n",
                static_cast<unsigned long long>(sum.total_audio_samples),
                static_cast<unsigned long long>(sum.total_physics_contacts),
                static_cast<unsigned long long>(sum.total_acoustic_events),
                static_cast<double>(sum.audio_peak_abs),
                static_cast<unsigned long long>(sum.audio_nan_inf_count),
                static_cast<unsigned long long>(sum.audio_clip_count),
                static_cast<unsigned long long>(sum.audio_heap_allocs));
    std::printf("[C24][SLOPE 50%%->100%%] engine=%.4f fixed=%.4f anonRSS=%.4f heapLive=%.4f B/tick\n",
                sum.slope_engine_b_per_tick, sum.slope_engine_fixed_b_per_tick,
                sum.slope_rss_b_per_tick, sum.slope_heap_b_per_tick);
    std::printf("[C24][SLOPE 25%%->100%%] engine=%.4f anonRSS=%.4f heapLive=%.4f B/tick\n",
                sum.slope_engine_full_b_per_tick, sum.slope_rss_full_b_per_tick, sum.slope_heap_full_b_per_tick);

    if (declaresCustomInvariants || hasCheckInvariantsHook) {
        check(sum.has_check_invariants_hook && sum.invariant_checks_executed == totalTicks,
              "Plugin check_invariants hook present and executed on every tick");
    } else {
        check(sum.invariant_checks_executed == 0u,
              "Undeclared plugin without check_invariants permitted cleanly");
    }
    check(sum.invariant_violations == 0u, "Plugin check_invariants & composite sim invariants == 0 violations");
    check(sum.entity_count >= 3072u, "Active entity count >= 3,072");
    check(sum.world_over_budget == 0u && sum.world_peak_res_bytes <= worldBudget,
          "RealDiskAsyncStreamer over_budget_publishes == 0");
    check(sum.audio_nan_inf_count == 0u && sum.audio_clip_count == 0u && sum.audio_heap_allocs == 0u,
          "Physical Acoustics 0 NaN/Inf, 0 clipping, and 0 heap allocations");
    check(sum.total_physics_contacts > 0u && sum.total_acoustic_events > 0u,
          "Physics ContactEvents drove Acoustics events");
    check(sum.checkpoints.size() >= 4u && std::isfinite(sum.slope_engine_fixed_b_per_tick) &&
          std::fabs(sum.slope_engine_fixed_b_per_tick) <= 1.0,
          "Fixed engine/sim/session buffer slope (50%->100%, n>=3) <= 1 B/tick");
    if (totalTicks >= 50000u) {
        check(std::isfinite(sum.slope_engine_b_per_tick) && std::fabs(sum.slope_engine_b_per_tick) <= 1.0,
              "Total engine tracked memory slope including resident chunks (50k->100k) <= 1 B/tick");
#if defined(__linux__)
        check(std::isfinite(sum.slope_rss_b_per_tick) && std::fabs(sum.slope_rss_b_per_tick) <= 4.0,
              "Process Anonymous RSS slope (50k->100k) <= 4 B/tick");
#  if !defined(__SANITIZE_ADDRESS__)
        check(std::isfinite(sum.slope_heap_b_per_tick) && std::fabs(sum.slope_heap_b_per_tick) <= 4.0,
              "Process glibc mallinfo2 heapLive slope (50k->100k) <= 4 B/tick");
#  endif
#endif
    }

    // 3. Realtime GPU + Audio Composite Pass (1080p + 1440p) + Showcase PNG
    //    Runs on isolated per-resolution simulation instances so CPU 100k-tick summary remains 100% immutable!
#if defined(AE_VFX_HAS_VULKAN)
    if (!cpuOnly) {
        std::vector<uint8_t> hero1080, close1080, hero1440, audioPanel;
        uint32_t aw = 0u, ah = 0u;
        check(ae::c24::runCompositeGpuPass(masterSeed, pool, 1920u, 1080u, frames1080, tmpDir, showcaseOut,
                                           g1080, &hero1080, &close1080),
              "1920x1080 realtime composite GPU+Audio pass succeeded");
        check(ae::c24::runCompositeGpuPass(masterSeed, pool, 2560u, 1440u, frames1440, tmpDir, showcaseOut,
                                           g1440, &hero1440, nullptr),
              "2560x1440 realtime composite GPU+Audio pass succeeded");
        ae::c24::buildAcousticsPanelRgba8(audioPanel, aw, ah);

        std::array<ae::vfx::VfxRenderer::SheetPanel, 4> panels{{
            {&hero1080,  1920u, 1080u, "1. Composite 1080p Overview", "3072 Crowd + 256^3 DC/Surf/BC7 + 1024 Lights + Hangul HUD"},
            {&close1080, 1920u, 1080u, "2. Skinned GLB + Multi-Layer + VFX", "32-Bone DQS Motion + Bridge + Particles/Ribbons/Decals/WBOIT"},
            {&hero1440,  2560u, 1440u, "3. Composite 1440p High-Res", "Strict SubmissionLedger=0 | Vulkan Val 0/0"},
            {&audioPanel, aw, ah,      "4. Physical Acoustics 48kHz", "Hertz Modal + Friction + ER24 + 8ch Sabine FDN"},
        }};
        const std::string banner = "REIFY 0.1.0 C24 COMPOSITE ENDURANCE SHOWCASE | " + g1080.gpu_name +
                                   " | 3072 Entities | 1024 Lights | 48kHz Acoustics";
        check(ae::vfx::VfxRenderer::export_2x2_sheet_png(showcaseOut, banner, panels),
              "Exported 2048x1152 c24_composite_showcase.png");
        g1080.showcase_path = showcaseOut;
        {
            std::ifstream sf(showcaseOut, std::ios::binary);
            check(sf.is_open(), "Showcase PNG readable after export");
            if (sf.is_open()) {
                std::string sbytes((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
                check(!sbytes.empty(), "Showcase PNG non-empty");
                g1080.showcase_sha256 = ae::Sha256::hex(sbytes.data(), sbytes.size());
            }
        }
        std::printf("[C24][GPU 1080p] frames=%u cpu_p50=%.3fms p95=%.3fms p99=%.3fms gpu_p50=%.3fms p95=%.3fms p99=%.3fms ledger_v=%llu val=%u/%u\n",
                    g1080.frames, g1080.cpu_submit_p50_ms, g1080.cpu_submit_p95_ms, g1080.cpu_submit_p99_ms,
                    g1080.gpu_total_p50_ms, g1080.gpu_total_p95_ms, g1080.gpu_total_p99_ms,
                    static_cast<unsigned long long>(g1080.ledger_violations), g1080.val_errors, g1080.val_warnings);
        std::printf("[C24][GPU 1440p] frames=%u cpu_p50=%.3fms p95=%.3fms p99=%.3fms gpu_p50=%.3fms p95=%.3fms p99=%.3fms ledger_v=%llu val=%u/%u\n",
                    g1440.frames, g1440.cpu_submit_p50_ms, g1440.cpu_submit_p95_ms, g1440.cpu_submit_p99_ms,
                    g1440.gpu_total_p50_ms, g1440.gpu_total_p95_ms, g1440.gpu_total_p99_ms,
                    static_cast<unsigned long long>(g1440.ledger_violations), g1440.val_errors, g1440.val_warnings);
        std::printf("[C24][SHOWCASE] path=%s sha256=%s\n", g1080.showcase_path.c_str(), g1080.showcase_sha256.c_str());

        check(g1080.ledger_violations == 0u && g1440.ledger_violations == 0u, "SubmissionLedger 0 violations");
        check(g1080.val_errors == 0u && g1080.val_warnings == 0u &&
              g1440.val_errors == 0u && g1440.val_warnings == 0u, "Vulkan Validation 0 errors / 0 warnings");
    }
#else
    (void)frames1080;
    (void)frames1440;
    (void)cpuOnly;
#endif

    if (!writeReportJson(g_fails == 0, g_fails == 0 ? std::string() : g_firstFailMsg)) {
        ++g_fails;
        if (g_firstFailMsg.empty()) g_firstFailMsg = "REPORT_OUT_WRITE_FAILED";
    }

    ae::physics::shutdown_physics_runtime();
    if (g_fails != 0) {
        std::fprintf(stderr, "=== C24 Composite Endurance Test FAILED (%d failures) ===\n", g_fails);
        return 1;
    }
    std::printf("=== C24 Composite Endurance Test PASSED ===\n");
    return 0;
}
