// tests/verify/ae_purity_lane4b_test.cpp
// Reify Purity Remediation — Lane 4B Regression Suite:
//   1. ae/json.hpp: full uint64_t > INT64_MAX round-trip + UTF-16 surrogate pair 4-byte UTF-8 & invalid surrogate rejection
//   2. schemas.cpp: exclusiveMinimum / exclusiveMaximum strict boundary validation (direct + scene_manifest)
//   3. why-silent & why-ignored: canonical 0xAE000001 speed/pause tape timeline + strict CLI flag validation
//   4. vision-sheet & sweep: --tape canonical replay validation, missing/mismatched tape & out-of-range clamp rejection
//   5. scaffolder new-game: --engine-root rejection, paused speed_num==0 no-advance, span/capacity errors, complete stateHash
//   6. gate: atomic receipt failure rollback (never leaves promotion_authorized=true on disk when write fails)

#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/scaffolder.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[LANE4B][FAIL] " << msg << "\n";
        std::exit(1);
    }
}

struct ProcResult {
    int         exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

ProcResult runProcess(const std::vector<std::string>& args, uint64_t fsize_limit_bytes = 0) {
    ProcResult r{};
#if defined(_WIN32)
    (void)args;
    (void)fsize_limit_bytes;
    require(false, "POSIX process execution required");
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    require(pipe(out_pipe) == 0 && pipe(err_pipe) == 0, "pipe() failed");
    pid_t pid = fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        close(out_pipe[0]);
        close(err_pipe[0]);
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[1]);
        close(err_pipe[1]);
        if (fsize_limit_bytes > 0) {
            std::signal(SIGXFSZ, SIG_IGN);
            struct rlimit rl{};
            rl.rlim_cur = static_cast<rlim_t>(fsize_limit_bytes);
            rl.rlim_max = static_cast<rlim_t>(fsize_limit_bytes);
            (void)setrlimit(RLIMIT_FSIZE, &rl);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    close(out_pipe[1]);
    close(err_pipe[1]);
    auto readAll = [](int fd) -> std::string {
        std::string out;
        char buf[4096];
        for (;;) {
            ssize_t n = read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            out.append(buf, static_cast<size_t>(n));
        }
        close(fd);
        return out;
    };
    r.stdout_str = readAll(out_pipe[0]);
    r.stderr_str = readAll(err_pipe[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) r.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.exit_code = 128 + WTERMSIG(status);
#endif
    return r;
}

std::string readText(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "Failed to open file: " + p.string());
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

void writeText(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Failed to write file: " + p.string());
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    require(static_cast<bool>(f), "Failed to flush file: " + p.string());
}

// =========================================================================
// 1. ae/json.hpp: uint64_t > INT64_MAX & UTF-16 surrogate pairs
// =========================================================================
void testJsonPrecisionAndSurrogates() {
    const uint64_t vals[] = {
        0ULL,
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL,
        (1ULL << 63) + 42ULL,
        0xFFFFFFFFFFFFFFFEULL,
        0xFFFFFFFFFFFFFFFFULL,
    };
    for (uint64_t v : vals) {
        ae::Json obj = ae::Json::object();
        obj["u64"] = ae::Json(v);
        const std::string dumped = obj.dump();
        const ae::Json parsed = ae::Json::parse(dumped);
        require(parsed.at("u64").isInt(), "Parsed u64 must remain integer type (not double)");
        require(parsed.at("u64").asU64() == v, "u64 round-trip mismatch for " + std::to_string(v));
        if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            bool threw = false;
            try { (void)parsed.at("u64").asInt(); } catch (const std::exception&) { threw = true; }
            require(threw, "asInt() must throw for uint64_t > INT64_MAX");
        }
    }

    // Valid UTF-16 surrogate pairs -> 4-byte UTF-8
    {
        // U+1F600 GRINNING FACE: \uD83D\uDE00 -> F0 9F 98 80
        const ae::Json j = ae::Json::parse("\"\\uD83D\\uDE00\"");
        const std::string& s = j.asString();
        require(s.size() == 4 &&
                static_cast<uint8_t>(s[0]) == 0xF0u &&
                static_cast<uint8_t>(s[1]) == 0x9Fu &&
                static_cast<uint8_t>(s[2]) == 0x98u &&
                static_cast<uint8_t>(s[3]) == 0x80u,
                "UTF-16 surrogate pair \\uD83D\\uDE00 did not decode to 4-byte UTF-8 F0 9F 98 80");

        // U+1D11E MUSICAL SYMBOL G CLEF: \uD834\uDD1E -> F0 9D 84 9E
        const ae::Json j2 = ae::Json::parse("\"\\uD834\\uDD1E\"");
        const std::string& s2 = j2.asString();
        require(s2.size() == 4 &&
                static_cast<uint8_t>(s2[0]) == 0xF0u &&
                static_cast<uint8_t>(s2[1]) == 0x9Du &&
                static_cast<uint8_t>(s2[2]) == 0x84u &&
                static_cast<uint8_t>(s2[3]) == 0x9Eu,
                "UTF-16 surrogate pair \\uD834\\uDD1E did not decode to 4-byte UTF-8 F0 9D 84 9E");
    }

    // Invalid unpaired surrogates must fail closed
    const char* badSurrogates[] = {
        "\"\\uD800\"",
        "\"\\uDC00\"",
        "\"\\uD83Dabc\"",
        "\"\\uD83D\\u0041\"",
        "\"\\uDFFF\\uD800\"",
    };
    for (const char* bad : badSurrogates) {
        bool threw = false;
        try { (void)ae::Json::parse(bad); } catch (const std::exception&) { threw = true; }
        require(threw, std::string("Unpaired/invalid surrogate must fail parse: ") + bad);
    }
    std::cout << "[LANE4B][PASS] 1. ae/json.hpp uint64_t > INT64_MAX & UTF-16 surrogate pairs\n";
}

// =========================================================================
// 2. schemas.cpp: exclusiveMinimum / exclusiveMaximum
// =========================================================================
void testSchemaExclusiveBounds() {
    ae::Json schema = ae::Json::parse(R"({
        "type": "object",
        "additionalProperties": false,
        "required": ["rate"],
        "properties": {
            "rate": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 10
            }
        }
    })");

    auto checkRate = [&](double v, bool expectOk) {
        ae::Json doc = ae::Json::object();
        doc["rate"] = v;
        auto res = ae::validateJsonAgainstSchema(doc, schema, "test_bounds");
        require(res.ok == expectOk,
                "exclusiveMinimum/exclusiveMaximum mismatch for rate=" + std::to_string(v) +
                " expected=" + (expectOk ? "ok" : "reject"));
    };
    checkRate(0.0, false);
    checkRate(-1.0, false);
    checkRate(0.00005, true);
    checkRate(5.0, true);
    checkRate(9.9999, true);
    checkRate(10.0, false);
    checkRate(10.5, false);

    // Also verify built-in scene_manifest schema enforces exclusiveMinimum on clip_fps (> 0)
    ae::Json manifestZero = ae::Json::parse(R"({
        "schema": "reify.scene_manifest/1",
        "meshes": [
            {
                "id": 0,
                "source": "glb",
                "path": "hero.glb",
                "skinned": true,
                "clip_fps": 0.0
            }
        ]
    })");
    auto resZero = ae::validateDocumentBySchemaName(manifestZero, "scene_manifest");
    require(!resZero.ok, "scene_manifest clip_fps=0.0 must be rejected by exclusiveMinimum");

    ae::Json manifestTiny = ae::Json::parse(R"({
        "schema": "reify.scene_manifest/1",
        "meshes": [
            {
                "id": 0,
                "source": "glb",
                "path": "hero.glb",
                "skinned": true,
                "clip_fps": 0.00005
            }
        ]
    })");
    auto resTiny = ae::validateDocumentBySchemaName(manifestTiny, "scene_manifest");
    require(resTiny.ok, "scene_manifest clip_fps=0.00005 must pass exclusiveMinimum");

    std::cout << "[LANE4B][PASS] 2. schemas.cpp exclusiveMinimum & exclusiveMaximum\n";
}

// =========================================================================
// 3. why-silent & why-ignored with 0xAE000001 speed/pause tape events + CLI strictness
// =========================================================================
void testWhyCausalCanonicalTimeline(const std::string& reifyBin,
                                    const std::string& c13So,
                                    const fs::path& workDir) {
    // Load game spec to pin exact game_id & tick_hz in tape header
    ae::GamePlugin plugin;
    plugin.load(c13So);
    require(plugin.abiKind() == ae::PluginAbiKind::V3, "game_c13_why_causal must be ABI v3");
    const AeGameSpecV3& spc = plugin.v3Spec();
    const uint32_t tickHz = plugin.tickHz();

    // Build an .aei3 tape containing:
    //   - tick 1: 0xAE000001 host speed control -> pause (speed_num=0, speed_den=1)
    //   - tick 1: gameplay input command_id=101 while paused (kTapeFlagWhilePaused)
    //   - tick 1: 0xAE000001 host speed control -> resume (speed_num=1, speed_den=1)
    //   - tick 3: gameplay input command_id=202 (audible cue trigger)
    std::vector<AeInputEventV3> events;
    std::vector<uint8_t> payloadBytes;

    // Event 0: pause (0/1) at tick 1
    {
        AeInputEventV3 ev{};
        ev.tick = 1;
        ev.source = ae::core::kTapeSourceHostControl;
        ev.action = ae::core::kTapeHostActionSpeed;
        ev.command_id = 1;
        ev.v[0] = 0;
        ev.v[1] = 1;
        events.push_back(ev);
    }
    // Event 1: gameplay input queued while paused at tick 1
    {
        AeInputEventV3 ev{};
        ev.tick = 1;
        ev.source = 0;
        ev.action = 1;
        ev.flags = ae::core::kTapeFlagWhilePaused;
        ev.command_id = 101;
        events.push_back(ev);
    }
    // Event 2: resume (1/1) at tick 1
    {
        AeInputEventV3 ev{};
        ev.tick = 1;
        ev.source = ae::core::kTapeSourceHostControl;
        ev.action = ae::core::kTapeHostActionSpeed;
        ev.command_id = 2;
        ev.v[0] = 1;
        ev.v[1] = 1;
        events.push_back(ev);
    }
    // Event 3: normal gameplay input at tick 3
    {
        AeInputEventV3 ev{};
        ev.tick = 3;
        ev.source = 0;
        ev.action = 1;
        ev.command_id = 202;
        events.push_back(ev);
    }

    const fs::path tapePath = workDir / "canonical_pause.aei3";
    ae::writeInputTapeV3(tapePath.string(),
                         20261229ULL, tickHz, std::string(spc.game_id),
                         0ULL, 0ULL, 1u, 1u, 6u, events, payloadBytes);

    // 3a. why-ignored at tick 1 for command_id 101 must observe the 0xAE000001 pause record -> QUEUED_WHILE_PAUSED
    {
        ProcResult pr = runProcess({
            reifyBin, "why-ignored",
            "--game", c13So,
            "--tape", tapePath.string(),
            "--tick", "1",
            "--command-id", "101",
        });
        require(pr.exit_code == 0, "why-ignored on canonical pause tape failed: " + pr.stderr_str + "\n" + pr.stdout_str);
        const ae::Json j = ae::Json::parse(pr.stdout_str);
        require(j.at("schema").asString() == "reify.why_ignored/1", "Unexpected why-ignored schema");
        require(j.at("fate").asString() == "QUEUED_WHILE_PAUSED",
                "Expected QUEUED_WHILE_PAUSED for paused command 101, got: " + j.at("fate").asString());
    }

    // 3b. why-silent on the same canonical 0xAE000001 pause+resume tape must replay cleanly & emit valid schema
    {
        ProcResult pr = runProcess({
            reifyBin, "why-silent",
            "--game", c13So,
            "--tape", tapePath.string(),
            "--tick", "4",
        });
        require(pr.exit_code == 0, "why-silent on canonical pause tape failed: " + pr.stderr_str + "\n" + pr.stdout_str);
        const ae::Json j = ae::Json::parse(pr.stdout_str);
        require(j.at("schema").asString() == "reify.why_silent/1", "Unexpected why-silent schema");
        require(j.has("reason") && !j.at("reason").asString().empty(), "why-silent missing reason");
    }

    // 3c. Strict CLI validation: duplicate singleton flag & malformed integer must return exit 2
    {
        ProcResult dup = runProcess({reifyBin, "run", "--game", c13So, "--game", c13So, "--mode", "bot", "--ticks", "5"});
        require(dup.exit_code == 2, "Duplicate --game flag must fail with exit 2, got " + std::to_string(dup.exit_code));
        ProcResult badInt = runProcess({reifyBin, "run", "--game", c13So, "--mode", "bot", "--ticks", "10abc"});
        require(badInt.exit_code == 2, "Non-full-token --ticks 10abc must fail with exit 2, got " + std::to_string(badInt.exit_code));
    }

    std::cout << "[LANE4B][PASS] 3. why-silent & why-ignored canonical 0xAE000001 timeline + CLI strictness\n";
}

// =========================================================================
// 4. vision-sheet & sweep: --tape canonical replay & strict parameter checks
// =========================================================================
void testVisionSheetAndSweepTape(const std::string& reifyBin,
                                 const std::string& v3So,
                                 const fs::path& workDir) {
    // 4a. Build a tape with mismatched game_id to verify fail-closed header validation
    const fs::path foreignTapePath = workDir / "foreign.aei3";
    ae::writeInputTapeV3(foreignTapePath.string(),
                         42ULL, 60u, "wrong_game_id",
                         0ULL, 0ULL, 1u, 1u, 4u, {}, {});

    // 4b. sweep --tape without --game must fail closed
    {
        const fs::path specPath = workDir / "sweep_spec.json";
        writeText(specPath, R"({
            "schema": "reify.sweep_spec/1",
            "candidates": [
                {"label": "a", "camera_yaw_deg": 0.0}
            ]
        })");
        ProcResult pr = runProcess({
            reifyBin, "sweep",
            "--spec", specPath.string(),
            "--tape", foreignTapePath.string(),
            "--out", (workDir / "sweep_nogame").string(),
        });
        require(pr.exit_code != 0, "sweep --tape without --game must fail closed");
    }

    // 4c. sweep with out-of-range camera_distance_scale must reject without silent clamp
    {
        const fs::path badSpec = workDir / "sweep_bad_cam.json";
        writeText(badSpec, R"({
            "schema": "reify.sweep_spec/1",
            "candidates": [
                {"label": "bad", "camera_distance_scale": 0.01}
            ]
        })");
        ProcResult pr = runProcess({
            reifyBin, "sweep",
            "--game", v3So,
            "--spec", badSpec.string(),
            "--out", (workDir / "sweep_bad_cam_out").string(),
        });
        require(pr.exit_code != 0, "sweep camera_distance_scale=0.01 must fail closed without silent clamp");
    }

    // 4d. vision-sheet motion-strip with --samples 99 (out of [2..8]) must reject without silent clamp
    {
        ProcResult pr = runProcess({
            reifyBin, "inspect",
            "--game", v3So,
            "--sheet", "motion-strip",
            "--ticks", "1..5",
            "--samples", "99",
            "--out", (workDir / "vs_bad_samples").string(),
        });
        require(pr.exit_code != 0, "vision-sheet --samples 99 must fail closed without silent clamp");
    }

    // 4e. vision-sheet & sweep with foreign-game tape must reject fail-closed
    {
        ProcResult prVs = runProcess({
            reifyBin, "inspect",
            "--game", v3So,
            "--tape", foreignTapePath.string(),
            "--sheet", "turntable",
            "--tick", "2",
            "--out", (workDir / "vs_foreign_tape").string(),
        });
        require(prVs.exit_code != 0, "vision-sheet with foreign game_id tape must fail closed");

        const fs::path specPath = workDir / "sweep_spec_ok.json";
        writeText(specPath, R"({
            "schema": "reify.sweep_spec/1",
            "candidates": [
                {"label": "c0", "camera_yaw_deg": 15.0}
            ]
        })");
        ProcResult prSw = runProcess({
            reifyBin, "sweep",
            "--game", v3So,
            "--tape", foreignTapePath.string(),
            "--spec", specPath.string(),
            "--out", (workDir / "sweep_foreign_tape").string(),
        });
        require(prSw.exit_code != 0, "sweep with foreign game_id tape must fail closed");
    }

    std::cout << "[LANE4B][PASS] 4. vision-sheet & sweep canonical tape & strict bounds validation\n";
}

// =========================================================================
// 5. scaffolder new-game: --engine-root rejection, paused step, span/cap errors & stateHash
// =========================================================================
void testScaffolderNewGame(const std::string& reifyBin,
                           const std::string& repoRoot,
                           const std::string& cxxCompiler,
                           const std::string& aeCoreLib,
                           const fs::path& workDir) {
    // 5a. Deprecated --engine-root must be rejected explicitly by CLI
    {
        ProcResult pr = runProcess({
            reifyBin, "new-game",
            "--name", "bad_root",
            "--out", (workDir / "bad_root_proj").string(),
            "--engine-root", "/tmp/nonexistent_engine_root",
        });
        require(pr.exit_code != 0, "new-game --engine-root must fail closed");
    }

    // 5b. Generate valid scaffold project
    const fs::path projDir = workDir / "p4b_game";
    {
        ProcResult pr = runProcess({
            reifyBin, "new-game",
            "--name", "p4b_game",
            "--out", projDir.string(),
            "--modules", "core;sim;ui;audio",
        });
        require(pr.exit_code == 0, "reify new-game failed: " + pr.stderr_str + "\n" + pr.stdout_str);
    }

    // 5c. Compile generated src/game_v3.cpp into a real shared library & test ABI v3 invariants directly
    const fs::path pluginSo = workDir / "libp4b_game.so";
    const fs::path coreInc = fs::path(repoRoot) / "engine" / "modules" / "core" / "include";
    {
        ProcResult comp = runProcess({
            cxxCompiler, "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC",
            "-I" + coreInc.string(),
            (projDir / "src" / "game_v3.cpp").string(),
            aeCoreLib,
            "-o", pluginSo.string(),
        });
        require(comp.exit_code == 0, "Compiling scaffolded game_v3.cpp failed:\n" + comp.stderr_str);
    }

    ae::GamePlugin plugin;
    plugin.load(pluginSo.string());
    require(plugin.abiKind() == ae::PluginAbiKind::V3, "Scaffolded plugin must expose ABI v3");
    const AeGameV3* api = plugin.v3Api();

    ae::AlignedStateBuffer stateBuf(plugin.stateBytes(), plugin.stateAlign());
    void* state = stateBuf.data();

    require(api->create_v3(777ULL, nullptr, 0, nullptr, 0, state) == AE_V3_OK, "create_v3 failed");

    // Step 1: normal advancing step (1/1)
    AeHostSpeedV3 spdNormal{1u, 1u, 0u, 0u};
    AeHostSpeedV3 spdPaused{0u, 1u, 0u, 0u};
    AeStepSummaryV3 s1{};
    AeInputEventV3 evMove{};
    evMove.tick = 0;
    evMove.action = 1; // move right
    evMove.command_id = 1;
    AeCommandResultV3 cmdRes{};
    uint32_t cmdCap = 1;
    require(api->step_v3(state, &evMove, 1, nullptr, 0, &spdNormal, &s1, &cmdRes, &cmdCap) == AE_V3_OK,
            "Advancing step 1 failed");
    require(s1.tick == 1 && s1.exec_state == AE_EXEC_RUNNING, "Expected tick=1 RUNNING after step 1");

    // Step 2: paused step (speed_num == 0) must NOT advance tick, clock, or stateHash!
    AeStepSummaryV3 sPaused{};
    cmdCap = 0;
    require(api->step_v3(state, nullptr, 0, nullptr, 0, &spdPaused, &sPaused, nullptr, &cmdCap) == AE_V3_OK,
            "Paused step (speed_num=0) must return AE_V3_OK");
    require(sPaused.exec_state == AE_EXEC_PAUSED, "Paused step must set exec_state=AE_EXEC_PAUSED");
    require(sPaused.tick == s1.tick, "Paused step must NOT advance tick");
    require(sPaused.state_hash_64 == s1.state_hash_64, "Paused step must NOT mutate state_hash_64");
    require(sPaused.elapsed_ms == s1.elapsed_ms && sPaused.audio_sample_cursor == s1.audio_sample_cursor,
            "Paused step must NOT advance elapsed_ms or audio_sample_cursor");

    // Step 3: invalid payload span in step_v3 must fail closed atomically without mutating state
    AeInputEventV3 badEv{};
    badEv.tick = 1;
    badEv.action = 1;
    badEv.payload_offset = 4;
    badEv.payload_len = 8; // payload_len_total == 0 -> OOB!
    AeStepSummaryV3 sBad{};
    cmdCap = 1;
    const int rcBad = api->step_v3(state, &badEv, 1, nullptr, 0, &spdNormal, &sBad, &cmdRes, &cmdCap);
    require(rcBad != AE_V3_OK, "Out-of-bounds payload span must fail closed");

    // Verify state unchanged after rejected call by stepping paused again
    AeStepSummaryV3 sCheck{};
    cmdCap = 0;
    require(api->step_v3(state, nullptr, 0, nullptr, 0, &spdPaused, &sCheck, nullptr, &cmdCap) == AE_V3_OK,
            "Post-reject paused check failed");
    require(sCheck.tick == s1.tick && sCheck.state_hash_64 == s1.state_hash_64,
            "Rejected step_v3 mutated state");

    // Step 4: too-small extraction buffers must return explicit capacity/truncation error
    if (api->extract_entities) {
        AeEntityObsHeader hdr{};
        const int rcCap = api->extract_entities(state, &hdr, nullptr, 0);
        require(rcCap == AE_V3_ERR_TRUNCATION || rcCap == AE_V3_ERR_BUFFER_TOO_SMALL,
                "extract_entities(cap=0) must return capacity/truncation error, got " + std::to_string(rcCap));
    }

    // Step 5: next advancing step changes state_hash_64 (even with no input, clock advances)
    AeStepSummaryV3 s2{};
    cmdCap = 0;
    require(api->step_v3(state, nullptr, 0, nullptr, 0, &spdNormal, &s2, nullptr, &cmdCap) == AE_V3_OK,
            "Advancing step 2 failed");
    require(s2.tick == 2 && s2.state_hash_64 != s1.state_hash_64,
            "state_hash_64 must reflect advancing tick/clock/state");

    if (api->destroy) api->destroy(state);
    std::cout << "[LANE4B][PASS] 5. scaffolder new-game (--engine-root, paused step, span/cap checks, stateHash)\n";
}

// =========================================================================
// 6. gate atomic receipt failure rollback
// =========================================================================
void testGateAtomicReceiptRollback(const std::string& reifyBin,
                                   const std::string& v3So,
                                   const fs::path& workDir) {
    const fs::path bundleDir = workDir / "gate_bundle";
    const fs::path botDir = bundleDir / "bot";
    const fs::path repDir = bundleDir / "replay";
    const fs::path fuzzDir = bundleDir / "fuzz";
    fs::create_directories(bundleDir);

    const fs::path tapePath = bundleDir / "input.aei3";
    ProcResult prBot = runProcess({
        reifyBin, "run", "--game", v3So, "--mode", "bot",
        "--seed", "20261229", "--ticks", "60",
        "--record", tapePath.string(),
        "--out", botDir.string(),
    });
    require(prBot.exit_code == 0, "gate prep bot run failed: " + prBot.stderr_str);
    const ae::Json botJ = ae::Json::parse(prBot.stdout_str);

    ProcResult prRep = runProcess({
        reifyBin, "run", "--game", v3So, "--mode", "replay",
        "--input", tapePath.string(),
        "--out", repDir.string(),
    });
    require(prRep.exit_code == 0, "gate prep replay failed: " + prRep.stderr_str);
    const ae::Json repJ = ae::Json::parse(prRep.stdout_str);
    require(botJ.at("state_chain_sha256").asString() == repJ.at("state_chain_sha256").asString(),
            "gate prep bot != replay");

    ProcResult prFuzz = runProcess({
        reifyBin, "fuzz", "--game", v3So,
        "--seed", "20261229", "--ticks", "200",
        "--out", fuzzDir.string(),
    });
    require(prFuzz.exit_code == 0, "gate prep fuzz failed: " + prFuzz.stderr_str);
    const ae::Json fuzzJ = ae::Json::parse(prFuzz.stdout_str);

    ProcResult prAbi = runProcess({reifyBin, "abi"});
    require(prAbi.exit_code == 0, "reify abi failed");
    const ae::Json abiJ = ae::Json::parse(prAbi.stdout_str);

    fs::copy_file(v3So, bundleDir / "plugin.so", fs::copy_options::overwrite_existing);

    ae::GamePlugin plugin;
    plugin.load(v3So);
    const AeGameSpecV3& spc = plugin.v3Spec();

    ae::Json evidence = ae::Json::object();
    evidence["run_id"] = "lane4b-atomic-receipt-test";
    ae::Json g1 = ae::Json::object();
    g1["fuzz_ticks"] = fuzzJ.at("ticks_executed");
    g1["violations_total"] = 0;
    g1["snapshot_checks"] = fuzzJ.at("snapshot_checks");
    g1["snapshot_mismatches"] = fuzzJ.at("snapshot_mismatches");
    g1["live_equals_replay"] = true;
    g1["state_chain_sha256"] = botJ.at("state_chain_sha256");
    g1["l3_event_mask"] = botJ.at("l3_event_mask");
    g1["l3_coverage"] = fuzzJ.at("l3_matrix").at("hits");
    evidence["G1"] = g1;
    writeText(bundleDir / "evidence.json", evidence.dump(2) + "\n");

    auto artEntry = [&](const std::string& name) -> ae::Json {
        const fs::path p = bundleDir / name;
        ae::Json e = ae::Json::object();
        e["path"] = name;
        e["sha256"] = ae::Sha256::fileHex(p.string());
        e["bytes"] = static_cast<uint64_t>(fs::file_size(p));
        return e;
    };

    ae::Json arts = ae::Json::object();
    arts["evidence_json"] = artEntry("evidence.json");
    arts["input_tape"] = artEntry("input.aei3");
    arts["plugin_so"] = artEntry("plugin.so");

    ae::Json bundle = ae::Json::object();
    bundle["version"] = "ae.bundle/3";
    bundle["game_id"] = std::string(spc.game_id);
    bundle["run_id"] = "lane4b-atomic-receipt-test";
    bundle["abi_version"] = 3;
    bundle["abi_layout_hash"] = abiJ.at("abi_v3_layout_hash");
    bundle["plugin_sha256"] = arts.at("plugin_so").at("sha256");
    bundle["input_tape_sha256"] = arts.at("input_tape").at("sha256");
    const int64_t actualBotTicks = botJ.at("ticks").asInt();
    bundle["tick_count"] = actualBotTicks;
    bundle["sample_rate"] = 48000;
    bundle["audio_frames"] = actualBotTicks * 800;
    ae::Json caps = ae::Json::array();
    caps.asArray().push_back("custom_invariants");
    bundle["artifacts"] = arts;
    const fs::path bundleJsonPath = bundleDir / "bundle.json";
    writeText(bundleJsonPath, bundle.dump(2) + "\n");

    ae::Json policy = ae::Json::object();
    policy["version"] = "ae.policy/2";
    policy["capabilities"] = caps;
    ae::Json pg1 = ae::Json::object();
    pg1["min_ticks"] = 100;
    pg1["independent_fuzz_ticks"] = 50;
    pg1["require_all_l3_cells"] = false;
    policy["G1"] = pg1;
    const fs::path policyPath = workDir / "policy.json";
    writeText(policyPath, policy.dump(2) + "\n");
    const std::string policySha = ae::Sha256::fileHex(policyPath.string());

    // 6a. Positive control: normal gate passes with promotion_authorized=true & receipt.sha256 written
    const fs::path okOut = workDir / "gate_ok";
    {
        ProcResult prOk = runProcess({
            reifyBin, "gate",
            "--policy", policyPath.string(),
            "--policy-sha", policySha,
            "--bundle", bundleJsonPath.string(),
            "--out", okOut.string(),
            "--timeout-ms", "15000",
        });
        require(prOk.exit_code == 0, "Positive control gate failed: " + prOk.stderr_str + "\n" + prOk.stdout_str);
        const ae::Json jOk = ae::Json::parse(prOk.stdout_str);
        require(jOk.at("promotion_authorized").asBool() && jOk.at("receipt_written").asBool(),
                "Positive control gate did not authorize promotion + write receipt");
        require(fs::is_regular_file(okOut / "receipt.sha256") && fs::is_regular_file(okOut / "report.json"),
                "Positive control missing receipt.sha256 or report.json");
    }

    // 6b. Rollback test: enforce RLIMIT_FSIZE=256 bytes (smaller than report.json) so atomic write fails
    //     on an otherwise promotion-eligible gate run; must return exit 2, promotion_authorized=false,
    //     receipt_written=false, NO receipt.sha256, and NO report.json with promotion_authorized=true!
    const fs::path failOut = workDir / "gate_fsize_rollback";
    {
        ProcResult prFail = runProcess({
            reifyBin, "gate",
            "--policy", policyPath.string(),
            "--policy-sha", policySha,
            "--bundle", bundleJsonPath.string(),
            "--out", failOut.string(),
            "--timeout-ms", "15000",
        }, /*fsize_limit_bytes=*/256u);
        require(prFail.exit_code == 2,
                "Gate with receipt/report write failure must exit 2, got " + std::to_string(prFail.exit_code) +
                "\nSTDOUT:\n" + prFail.stdout_str + "\nSTDERR:\n" + prFail.stderr_str);
        const ae::Json jFail = ae::Json::parse(prFail.stdout_str);
        require(!jFail.at("promotion_authorized").asBool(),
                "Rollback gate must report promotion_authorized=false");
        require(!jFail.at("receipt_written").asBool(),
                "Rollback gate must report receipt_written=false");
        require(!fs::exists(failOut / "receipt.sha256"),
                "Rollback gate must NOT leave receipt.sha256 on disk");
        if (fs::is_regular_file(failOut / "report.json")) {
            const ae::Json diskRep = ae::Json::parse(readText(failOut / "report.json"));
            require(!diskRep.at("promotion_authorized").asBool(),
                    "Rollback gate MUST NOT leave report.json with promotion_authorized=true on disk");
        }
    }

    std::cout << "[LANE4B][PASS] 6. gate atomic receipt failure rollback\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "Usage: " << argv[0]
                  << " <reify_bin> <game_v3_full.so> <game_c13_why_causal.so> <repo_root> <cxx_compiler> <libae_core.a>\n";
        return 2;
    }
    const std::string reifyBin = argv[1];
    const std::string v3So = argv[2];
    const std::string c13So = argv[3];
    const std::string repoRoot = argv[4];
    const std::string cxxCompiler = argv[5];
    const std::string aeCoreLib = argv[6];

    const fs::path workDir = fs::temp_directory_path() / ("ae_purity_lane4b_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(workDir, ec);
    fs::create_directories(workDir);

    testJsonPrecisionAndSurrogates();
    testSchemaExclusiveBounds();
    testWhyCausalCanonicalTimeline(reifyBin, c13So, workDir);
    testVisionSheetAndSweepTape(reifyBin, v3So, workDir);
    testScaffolderNewGame(reifyBin, repoRoot, cxxCompiler, aeCoreLib, workDir);
    testGateAtomicReceiptRollback(reifyBin, v3So, workDir);

    fs::remove_all(workDir, ec);
    std::cout << "[LANE4B][ALL PASS] 6/6 Lane 4B purity regression suites passed.\n";
    return 0;
}
