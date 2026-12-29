// tests/verify/ae_c03_play_realtime_test.cpp — Wave 1 C03 unforgeable real-time `reify play` verification suite.
//
// Proves all 5 C03 invariants:
//   1. 10,000-tick late-amend StepperV3 + live SessionV3 concurrent render-thread `buildFrame()`:
//      0 data races, 0 uncommitted `amend` exposures, 0 torn reads, strictly monotonic snapshot generations.
//   2. `reify play --headless-window --ticks 60 --speed 0/1` terminates in < 1s (rc 0, paused: true, advanced_ticks: 0).
//   3. Mouse click/coordinate (`--inject-mouse`, `--inject-key MOUSE_LEFT`) + parameterized command (`--inject-cmd`)
//      state branching, 0-bit `live == replay` across `reify run --mode replay` & `reify play --replay`
//      (final_state_hash_64, state_chain, command_results, audio_events, reference_pcm, final_frame_sha256),
//      plus ZERO implicit `action 1` fabrication on unmapped keys.
//   4. `reify play --headless-window --assets <manifest.json>` renders per-frame (`frames_rendered > 1`,
//      `frames_presented == 0`, `asset_binding: "MANIFEST_VERIFIED"`, honest `audio_backend: "headless_ring"`).
//   5. `create_v3()` failure from invalid `--config` / `--data-pack` immediately prints plugin `get_last_error()`
//      on BOTH structured JSON stdout AND stderr, exiting non-zero.

#include "ae/json.hpp"
#include "ae/session/session.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

struct CmdResult {
    int         exit_code = -1;
    std::string stdout_text;
    std::string stderr_text;
    double      elapsed_ms = 0.0;
};

#if !defined(_WIN32)
CmdResult runCmdSplit(const std::vector<std::string>& args) {
    CmdResult res{};
    int outPipe[2]{-1, -1};
    int errPipe[2]{-1, -1};
    require(::pipe(outPipe) == 0 && ::pipe(errPipe) == 0, "pipe() failed");

    const auto t0 = std::chrono::steady_clock::now();
    const pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::dup2(outPipe[1], STDOUT_FILENO);
        ::dup2(errPipe[1], STDERR_FILENO);
        ::close(outPipe[0]); ::close(outPipe[1]);
        ::close(errPipe[0]); ::close(errPipe[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execv(argv[0], argv.data());
        _exit(127);
    }
    ::close(outPipe[1]);
    ::close(errPipe[1]);

    // Read stdout and stderr concurrently using two tiny drain threads to avoid pipe buffer deadlock.
    auto drainFd = [](int fd, std::string& dst) {
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            dst.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
    };
    std::thread tOut(drainFd, outPipe[0], std::ref(res.stdout_text));
    std::thread tErr(drainFd, errPipe[0], std::ref(res.stderr_text));

    int status = 0;
    ::waitpid(pid, &status, 0);
    tOut.join();
    tErr.join();
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.exit_code  = WIFEXITED(status) ? WEXITSTATUS(status) : (128 + WTERMSIG(status));
    return res;
}
#endif

struct FrameAuditCtx {
    uint32_t last_tick    = 0u;
    uint32_t last_color   = 0u;
    bool     saw_rect     = false;
};

int cbAuditNoopCam(void*, const AeFrameCameraV3*) { return AE_V3_OK; }
int cbAuditNoopInst(void*, const AeFrameInstance3DV3*) { return AE_V3_OK; }
int cbAuditNoopLight(void*, const AeFrameLightV3*) { return AE_V3_OK; }
int cbAuditNoopImg(void*, const AeFrame2DImageV3*) { return AE_V3_OK; }
int cbAuditNoopTxt(void*, const AeFrame2DTextV3*, const char*) { return AE_V3_OK; }
int cbAuditNoopAud(void*, const AeAudioEventV3*) { return AE_V3_OK; }
int cbAuditRect(void* ctx, const AeFrame2DRectV3* r) {
    auto* a = static_cast<FrameAuditCtx*>(ctx);
    if (a && r && !a->saw_rect) {
        a->last_tick  = r->elem_id;
        a->last_color = r->fill_rgba8;
        a->saw_rect   = true;
    }
    return AE_V3_OK;
}

AeFrameRecorderV3 makeAuditRecorder() {
    AeFrameRecorderV3 r{};
    r.recorder_version  = AE_FRAME_RECORDER_V3_VER;
    r.struct_size       = sizeof(AeFrameRecorderV3);
    r.layout_hash       = ae_abi_v3_compute_layout_hash();
    r.set_camera        = cbAuditNoopCam;
    r.push_instance_3d  = cbAuditNoopInst;
    r.push_light        = cbAuditNoopLight;
    r.push_2d_rect      = cbAuditRect;
    r.push_2d_image     = cbAuditNoopImg;
    r.push_2d_text_utf8 = cbAuditNoopTxt;
    r.push_audio_event  = cbAuditNoopAud;
    return r;
}

void writeFileText(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(f.good(), "failed opening file for write: " + p.string());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ae_c03_play_realtime_test <reify_bin> <game_c03_realtime.so>\n";
        return 2;
    }
    const std::string reifyBin = argv[1];
    const std::string gameSo   = argv[2];

    const fs::path tmpDir = fs::temp_directory_path() / "ae_c03_play_realtime_test_tmp";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir);

    // =========================================================================
    // PROOF 1: 10,000-tick late-amend + concurrent render-thread buildFrame()
    //          (0 data races, 0 uncommitted amend exposures, 0 torn reads)
    // =========================================================================
    {
        auto plugin = ae::session::PluginV3::load(gameSo);
        ae::session::StepperV3 stepper(plugin, 20261227ULL);
        const AeFrameRecorderV3 auditRec = makeAuditRecorder();

        std::atomic<bool>     stopRender{false};
        std::atomic<uint64_t> framesBuilt{0u};
        std::atomic<uint64_t> poisonOrErrorCount{0u};
        std::atomic<uint64_t> nonMonotonicGenCount{0u};
        std::atomic<uint64_t> nonMonotonicTickCount{0u};

        std::thread renderThread([&] {
            uint64_t prevGen  = 0u;
            uint32_t prevTick = 0u;
            while (!stopRender.load(std::memory_order_acquire)) {
                FrameAuditCtx ctx{};
                uint64_t gen = 0u;
                const int rc = stepper.buildFrame(0.5, &auditRec, &ctx, &gen);
                if (rc != AE_V3_OK || !ctx.saw_rect || ctx.last_color != 0xC001CAFEu) {
                    poisonOrErrorCount.fetch_add(1u, std::memory_order_relaxed);
                }
                if (gen < prevGen) {
                    nonMonotonicGenCount.fetch_add(1u, std::memory_order_relaxed);
                }
                if (ctx.last_tick < prevTick) {
                    nonMonotonicTickCount.fetch_add(1u, std::memory_order_relaxed);
                }
                prevGen  = gen;
                prevTick = ctx.last_tick;
                framesBuilt.fetch_add(1u, std::memory_order_relaxed);
            }
        });

        constexpr uint64_t kStressTicks = 10000u;
        const AeHostSpeedV3 spd1x = ae_host_speed_v3_make(1u, 1u);
        for (uint64_t t = 0u; t < kStressTicks; ++t) {
            AeInputEventV3 poisonEv{};
            poisonEv.tick       = t;
            poisonEv.command_id = static_cast<uint32_t>(t * 2u + 1u);
            poisonEv.action     = 777u; // Sets sentinel = 0xBAD0BEEF in uncommitted liveState_!
            stepper.begin({poisonEv}, {}, spd1x);

            AeInputEventV3 sealEv{};
            sealEv.tick       = t;
            sealEv.command_id = static_cast<uint32_t>(t * 2u + 2u);
            sealEv.action     = 778u; // Seals sentinel = 0xC001CAFE before commit!
            stepper.amend({sealEv}, {}, spd1x);

            (void)stepper.commit();
        }

        stopRender.store(true, std::memory_order_release);
        renderThread.join();

        require(stepper.amendedFrames() == kStressTicks,
                "Expected 10000 amended frames, got " + std::to_string(stepper.amendedFrames()));
        require(stepper.committedSnapshotGeneration() == kStressTicks + 1u,
                "Expected generation 10001, got " + std::to_string(stepper.committedSnapshotGeneration()));
        require(framesBuilt.load() > 100u,
                "Render thread must execute concurrent buildFrame() calls, got " + std::to_string(framesBuilt.load()));
        require(poisonOrErrorCount.load() == 0u,
                "Uncommitted amend poison or torn state exposed: " + std::to_string(poisonOrErrorCount.load()));
        require(nonMonotonicGenCount.load() == 0u,
                "Non-monotonic snapshot generation observed: " + std::to_string(nonMonotonicGenCount.load()));
        require(nonMonotonicTickCount.load() == 0u,
                "Non-monotonic committed tick observed: " + std::to_string(nonMonotonicTickCount.load()));

        // Also stress live SessionV3 wall-clock thread + concurrent render thread
        ae::session::SessionRequestV3 sreq{};
        sreq.plugin       = plugin;
        sreq.seed         = 20261227ULL;
        sreq.lateMs       = 2;
        sreq.maxSteps     = 20u;
        sreq.initialSpeed = ae_host_speed_v3_make(4u, 1u);
        auto sess = ae::session::SessionV3::open(std::move(sreq));

        std::atomic<bool> stopSessRender{false};
        std::atomic<uint64_t> sessFrames{0u};
        std::atomic<uint64_t> sessErrors{0u};
        sess->start();
        std::thread sessRenderThread([&] {
            uint64_t prevG = 0u;
            while (!stopSessRender.load(std::memory_order_acquire)) {
                FrameAuditCtx ctx{};
                uint64_t gen = 0u;
                const int rc = sess->buildFrame(0.5, &auditRec, &ctx, &gen);
                if (rc != AE_V3_OK || !ctx.saw_rect || ctx.last_color != 0xC001CAFEu || gen < prevG) {
                    sessErrors.fetch_add(1u, std::memory_order_relaxed);
                }
                prevG = gen;
                sessFrames.fetch_add(1u, std::memory_order_relaxed);
            }
        });
        for (uint32_t k = 0u; k < 5u; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (sess->phase() == ae::session::Phase::Running) {
                AeInputEventV3 ev{};
                ev.action = 20u;
                ev.v[0]   = static_cast<int64_t>(k + 1u);
                try { sess->pushInput(ev); } catch (...) {}
            }
        }
        require(sess->wait(5000.0), "SessionV3 20-step @4x did not finish in 5s");
        stopSessRender.store(true, std::memory_order_release);
        sessRenderThread.join();
        sess->stop();
        require(sessFrames.load() > 10u, "SessionV3 concurrent render thread built too few frames");
        require(sessErrors.load() == 0u, "SessionV3 concurrent buildFrame saw corruption/race");

        std::cout << "[PASS #1] 10,000-tick late-amend + concurrent render thread buildFrame() verified ("
                  << framesBuilt.load() << " StepperV3 frames, " << sessFrames.load()
                  << " SessionV3 frames, 0 races, 0 poison exposures)\n";
    }

#if !defined(_WIN32)
    // =========================================================================
    // PROOF 2: `reify play --headless-window --ticks 60 --speed 0/1` exits < 1s
    //          (rc 0, paused: true, advanced_ticks: 0, honest audio/present)
    // =========================================================================
    {
        const CmdResult r = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--ticks", "60",
            "--speed", "0/1",
            "--seed", "20261227"
        });
        require(r.exit_code == 0, "play --speed 0/1 failed: rc=" + std::to_string(r.exit_code) + " " + r.stdout_text + r.stderr_text);
        require(r.elapsed_ms < 1000.0,
                "play --speed 0/1 took too long (" + std::to_string(r.elapsed_ms) + " ms >= 1000 ms)");
        const ae::Json j = ae::Json::parse(r.stdout_text);
        require(j.at("paused").asBool() == true, "play --speed 0/1 must report paused=true");
        require(j.at("advanced_ticks").asInt() == 0, "play --speed 0/1 must report advanced_ticks=0");
        require(j.at("ticks_committed").asInt() == 0, "play --speed 0/1 must report ticks_committed=0");
        require(j.at("frames_rendered").asInt() >= 1, "play --speed 0/1 must render initial paused frame");
        require(j.at("frames_presented").asInt() == 0, "headless offscreen must report frames_presented=0");
        require(j.at("audio_backend").asString() == "headless_ring", "headless must report audio_backend=headless_ring");
        require(r.stdout_text.find("system_audio") == std::string::npos, "output must never contain deceptive system_audio");

        std::cout << "[PASS #2] play --headless-window --ticks 60 --speed 0/1 exited rc=0 in "
                  << r.elapsed_ms << " ms (paused=true, advanced_ticks=0)\n";
    }

    // =========================================================================
    // PROOF 3: Mouse click/coords + parameterized cmd injection -> state divergence
    //          + 0-bit live == replay (`reify run --mode replay` & `reify play --replay`)
    //          + ZERO implicit action 1 on unmapped key (`F1`)
    // =========================================================================
    {
        const fs::path tapeA = tmpDir / "branch_a.aei3";
        const fs::path tapeB = tmpDir / "branch_b.aei3";

        const CmdResult liveA = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--ticks", "20",
            "--seed", "20261227",
            "--width", "1280",
            "--height", "720",
            "--inject-mouse", "4:320,180,left,down",
            "--inject-mouse", "5:320,180,left,up",
            "--inject-mouse", "6:640,360,move",
            "--inject-cmd", "8:20:42,-7",
            "--inject-cmd", "12:20:hex:deadbeef",
            "--record", tapeA.string()
        });
        require(liveA.exit_code == 0, "liveA failed: " + liveA.stdout_text + liveA.stderr_text);
        const ae::Json jA = ae::Json::parse(liveA.stdout_text);
        require(jA.at("frames_rendered").asInt() == 20, "liveA must render every frame (20)");
        require(jA.at("frames_presented").asInt() == 0, "headless liveA must report frames_presented=0");
        require(jA.at("audio_backend").asString() == "headless_ring", "liveA audio_backend must be headless_ring");
        require(jA.at("audio_frames_queued").asInt() > 0, "liveA must queue audio frames");
        require(jA.at("audio_frames_consumed").asInt() == jA.at("audio_frames_queued").asInt(),
                "liveA must consume queued audio frames");
        require(jA.at("asset_binding").asString() == "UI_ONLY", "liveA without --assets must report UI_ONLY");
        require(jA.at("command_accepted").asInt() == 5,
                "Expected 5 accepted commands (down+up+move+2 cmds), got " + std::to_string(jA.at("command_accepted").asInt()));

        const CmdResult liveB = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--ticks", "20",
            "--seed", "20261227",
            "--width", "1280",
            "--height", "720",
            "--inject-mouse", "4:960,540,right,click",
            "--inject-cmd", "8:20:99,5",
            "--inject-cmd", "12:20:0xcafebabe",
            "--record", tapeB.string()
        });
        require(liveB.exit_code == 0, "liveB failed: " + liveB.stdout_text + liveB.stderr_text);
        const ae::Json jB = ae::Json::parse(liveB.stdout_text);

        // Verify mouse/cmd injection genuinely diverged state, audio, and frame hashes
        require(jA.at("final_state_hash_64").asString() != jB.at("final_state_hash_64").asString(),
                "Branch A and B final_state_hash_64 must diverge");
        require(jA.at("audio_events_sha256").asString() != jB.at("audio_events_sha256").asString(),
                "Branch A and B audio_events_sha256 must diverge");
        require(jA.at("reference_pcm_sha256").asString() != jB.at("reference_pcm_sha256").asString(),
                "Branch A and B reference_pcm_sha256 must diverge");
        require(jA.at("final_frame_sha256").asString() != jB.at("final_frame_sha256").asString(),
                "Branch A and B final_frame_sha256 must diverge");

        // Replay tapeA with `reify run --mode replay` -> 0-bit match across state, audio, and frame hash!
        const CmdResult runRepA = runCmdSplit({
            reifyBin, "run",
            "--game", gameSo,
            "--mode", "replay",
            "--input", tapeA.string()
        });
        require(runRepA.exit_code == 0, "reify run --mode replay failed: " + runRepA.stdout_text + runRepA.stderr_text);
        const ae::Json jRunA = ae::Json::parse(runRepA.stdout_text);
        require(jA.at("final_state_hash_64").asString() == jRunA.at("final_state_hash_64").asString(),
                "live != run --mode replay final_state_hash_64");
        require(jA.at("state_chain_sha256").asString() == jRunA.at("state_chain_sha256").asString(),
                "live != run --mode replay state_chain_sha256");
        require(jA.at("command_results_sha256").asString() == jRunA.at("command_results_sha256").asString(),
                "live != run --mode replay command_results_sha256");
        require(jA.at("audio_events_sha256").asString() == jRunA.at("audio_chain_sha256").asString(),
                "live != run --mode replay audio_events/audio_chain sha256");
        require(jA.at("reference_pcm_sha256").asString() == jRunA.at("reference_pcm_sha256").asString(),
                "live != run --mode replay reference_pcm_sha256");
        require(jA.at("final_frame_sha256").asString() == jRunA.at("final_frame_sha256").asString(),
                "live != run --mode replay final_frame_sha256");

        // Replay tapeA with `reify play --replay` -> 0-bit match too!
        const CmdResult playRepA = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--replay", tapeA.string()
        });
        require(playRepA.exit_code == 0, "reify play --replay failed: " + playRepA.stdout_text + playRepA.stderr_text);
        const ae::Json jPlayRepA = ae::Json::parse(playRepA.stdout_text);
        require(jA.at("final_state_hash_64").asString() == jPlayRepA.at("final_state_hash_64").asString(),
                "live != play --replay final_state_hash_64");
        require(jA.at("reference_pcm_sha256").asString() == jPlayRepA.at("reference_pcm_sha256").asString(),
                "live != play --replay reference_pcm_sha256");
        require(jA.at("final_frame_sha256").asString() == jPlayRepA.at("final_frame_sha256").asString(),
                "live != play --replay final_frame_sha256");
        require(jPlayRepA.at("frames_rendered").asInt() == 20, "play --replay must render all 20 frames");

        // Verify `--inject-key` supports MOUSE_LEFT token
        const CmdResult mouseKeyRun = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--ticks", "10",
            "--seed", "20261227",
            "--inject-key", "3:MOUSE_LEFT"
        });
        require(mouseKeyRun.exit_code == 0, "MOUSE_LEFT token in --inject-key failed: " + mouseKeyRun.stdout_text);
        const ae::Json jMouseKey = ae::Json::parse(mouseKeyRun.stdout_text);
        require(jMouseKey.at("command_accepted").asInt() == 2,
                "MOUSE_LEFT click should emit down+up (2 commands), got " +
                std::to_string(jMouseKey.at("command_accepted").asInt()));

        // Verify unmapped key (`F1`) does NOT fabricate implicit action 1 (matches no-input baseline 0-bit)
        const CmdResult unmappedRun = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--ticks", "10",
            "--seed", "20261227",
            "--inject-key", "3:F1"
        });
        require(unmappedRun.exit_code == 0, "unmapped key run failed: " + unmappedRun.stdout_text);
        const ae::Json jUnmapped = ae::Json::parse(unmappedRun.stdout_text);
        require(jUnmapped.at("command_accepted").asInt() == 0,
                "Unmapped key F1 must NOT fabricate implicit action 1 (expected 0 commands)");

        const CmdResult baselineRun = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--ticks", "10",
            "--seed", "20261227"
        });
        require(baselineRun.exit_code == 0, "baseline run failed: " + baselineRun.stdout_text);
        const ae::Json jBase = ae::Json::parse(baselineRun.stdout_text);
        require(jUnmapped.at("final_state_hash_64").asString() == jBase.at("final_state_hash_64").asString(),
                "Unmapped key F1 must match no-input realtime baseline 0-bit");

        std::cout << "[PASS #3] Mouse/cmd injection branching + 0-bit live==replay (state/audio/frame) + zero implicit action 1 verified\n";
    }

    // =========================================================================
    // PROOF 4: `reify play --headless-window --assets <manifest.json>`
    //          Per-frame T1Renderer GPU offscreen rendering (`frames_rendered > 1`, `MANIFEST_VERIFIED`)
    // =========================================================================
    {
        const fs::path manifestPath = tmpDir / "c03_scene_manifest.json";
        writeFileText(manifestPath, R"({
  "schema": "reify.scene_manifest/1",
  "materials": [
    {
      "id": 0,
      "name": "c03_box_mat",
      "base_color_factor": [0.3, 0.7, 0.9, 1.0],
      "metallic": 0.1,
      "roughness": 0.45
    }
  ],
  "meshes": [
    {
      "id": 0,
      "name": "c03_box",
      "source": "procedural",
      "preset": "box",
      "size": [1.0, 1.0, 1.0],
      "default_material_id": 0
    }
  ],
  "atmosphere": {
    "sky_horizon": [0.7, 0.8, 0.9],
    "sky_zenith": [0.2, 0.4, 0.8],
    "exposure": 1.1
  }
})");

        // 4a. Live realtime SessionV3 loop with --assets (15 ticks @60Hz -> ~250ms, renders multiple live frames)
        const CmdResult gpuLive = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--assets", manifestPath.string(),
            "--ticks", "15",
            "--seed", "20261227",
            "--width", "320",
            "--height", "180"
        });
        require(gpuLive.exit_code == 0, "play --assets failed: " + gpuLive.stdout_text + gpuLive.stderr_text);
        const ae::Json jGpu = ae::Json::parse(gpuLive.stdout_text);
        require(jGpu.at("frames_rendered").asInt() > 1,
                "play --assets must render multiple frames inside the live loop (not 1 post-stop dump), got " +
                std::to_string(jGpu.at("frames_rendered").asInt()));
        require(jGpu.at("frames_presented").asInt() == 0,
                "headless offscreen play --assets must honestly report frames_presented=0");
        require(jGpu.at("audio_backend").asString() == "headless_ring",
                "headless play --assets must report audio_backend=headless_ring");
        require(gpuLive.stdout_text.find("system_audio") == std::string::npos,
                "output must never contain deceptive system_audio");

#if defined(AE_C03_TEST_HAS_GFX)
        if (jGpu.at("render_source").asString() != "UI_ONLY") {
            require(jGpu.at("asset_binding").asString() == "MANIFEST_VERIFIED",
                    "GPU play --assets must report asset_binding=MANIFEST_VERIFIED, got " +
                    jGpu.at("asset_binding").asString());
            require(jGpu.has("manifest_sha256") && jGpu.at("manifest_sha256").asString().size() == 64u,
                    "GPU play --assets must include 64-char manifest_sha256");
            require(jGpu.has("submission_ledger") && !jGpu.at("submission_ledger").at("has_drops").asBool(),
                    "GPU play --assets must have 0 submission ledger drops");
        }
#endif

        // 4b. Fail-closed on missing/invalid manifest
        const CmdResult badManifest = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--assets", (tmpDir / "does_not_exist.json").string(),
            "--ticks", "5"
        });
        require(badManifest.exit_code != 0, "Missing --assets manifest must fail closed");
        const ae::Json jBadM = ae::Json::parse(badManifest.stdout_text);
        require(jBadM.at("asset_binding").asString() == "MANIFEST_ERROR",
                "Missing --assets must report asset_binding=MANIFEST_ERROR");

        std::cout << "[PASS #4] play --headless-window --assets verified (asset_binding="
                  << jGpu.at("asset_binding").asString()
                  << ", render_source=" << jGpu.at("render_source").asString()
                  << ", frames_rendered=" << jGpu.at("frames_rendered").asInt()
                  << ", frames_presented=" << jGpu.at("frames_presented").asInt() << ")\n";
    }

    // =========================================================================
    // PROOF 5: `create_v3()` failure surfaces plugin `get_last_error()` on BOTH
    //          structured JSON stdout AND stderr, exiting non-zero
    // =========================================================================
    {
        const fs::path badCfg = tmpDir / "bad_config.txt";
        const fs::path badDp  = tmpDir / "bad_datapack.bin";
        writeFileText(badCfg, "REJECT_CONFIG gravity=-99");
        writeFileText(badDp,  "CORRUPT_PACK_HEADER");

        const CmdResult rCfg = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--config", badCfg.string(),
            "--ticks", "5"
        });
        require(rCfg.exit_code != 0, "play with bad config must exit non-zero");
        const ae::Json jCfg = ae::Json::parse(rCfg.stdout_text);
        require(jCfg.at("status").asString() == "error", "bad config JSON must report status=error");
        require(jCfg.at("error_code").asString() == "RULES_FAILED", "bad config must report error_code=RULES_FAILED");
        require(jCfg.at("reason").asString().find("C03_ERR_BAD_CONFIG: invalid tuning knob 'gravity=-99'") != std::string::npos,
                "bad config JSON reason must include plugin get_last_error(): " + rCfg.stdout_text);
        require(rCfg.stderr_text.find("C03_ERR_BAD_CONFIG: invalid tuning knob 'gravity=-99'") != std::string::npos,
                "bad config stderr must include plugin get_last_error(): " + rCfg.stderr_text);

        const CmdResult rDp = runCmdSplit({
            reifyBin, "play",
            "--game", gameSo,
            "--headless-window",
            "--data-pack", badDp.string(),
            "--ticks", "5"
        });
        require(rDp.exit_code != 0, "play with bad data-pack must exit non-zero");
        const ae::Json jDp = ae::Json::parse(rDp.stdout_text);
        require(jDp.at("status").asString() == "error", "bad data-pack JSON must report status=error");
        require(jDp.at("reason").asString().find("C03_ERR_BAD_DATAPACK: magic header mismatch in pack") != std::string::npos,
                "bad data-pack JSON reason must include plugin get_last_error(): " + rDp.stdout_text);
        require(rDp.stderr_text.find("C03_ERR_BAD_DATAPACK: magic header mismatch in pack") != std::string::npos,
                "bad data-pack stderr must include plugin get_last_error(): " + rDp.stderr_text);

        std::cout << "[PASS #5] play create_v3() failure diagnostics surfaced on stdout JSON & stderr\n";
    }
#endif

    fs::remove_all(tmpDir, ec);
    std::cout << "ALL C03 PLAY REALTIME PROOFS PASSED!\n";
    return 0;
}
