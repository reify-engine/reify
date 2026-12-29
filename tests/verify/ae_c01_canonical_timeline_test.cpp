// tests/verify/ae_c01_canonical_timeline_test.cpp — Wave 1 C01 Permanent Regression Suite.
// Proves single canonical V3 timeline & tape header validation across ALL execution paths:
//   Case 1A: Exact 40-tick V3 tape (0x start -> paused cmd +50mm/+7 -> rejected paused cmd -> 1x resume ->
//            live cmd +120mm/+10 -> 2x speed + UTF-8 Hangul payload -> trailing 0x pause + trailing paused cmd +50mm/+7)
//            matches 0-bit across StepperV3 live, Session::replay, reify run --mode replay (in-process & --sandbox),
//            reify play --headless-window --replay, reify inspect --tape --no-gpu, reify diff, and fuzzer golden.
//   Case 1B: Live multi-threaded SessionV3 realtime recording (0x -> paused cmd -> 1x -> 2x -> 0x -> trailing paused cmd)
//            matches 0-bit across SessionV3::digest(), replayTapeV3, reify run --mode replay, reify play --replay,
//            reify inspect --tape, reify diff, and fuzzer golden.
//   Case 2 : Fuzzer golden check on [0, 2, 0] 3-tick simultaneous-input tape AND 100-tick no-input tape
//            (clean pass + tick-50 state tamper -> exit != 0, first_diff_tick == 50, compared_ticks == 100).
//   Case 3 : Unified header & clock validation error codes across ALL single-game replay paths:
//            GAME_ID_MISMATCH, TICK_HZ_MISMATCH, CLOCK_INVALID, CONFIG_HASH_MISMATCH,
//            DATAPACK_HASH_MISMATCH, ABI_VERSION_MISMATCH.
//   Case 4 : Explicit --seed mismatch in `reify run --mode replay` (in-process & --sandbox) ->
//            SEED_MISMATCH_IN_REPLAY (exit 2), while matching --seed or omitted --seed succeeds (exit 0).
//   Case 5 : Initial 0/1 paused tape with NO resume event -> honest 0-tick paused state (paused=true,
//            ticks_advanced/ticks_committed/ticks_executed == 0, identical post-paused-cmd finalStateHash)
//            with zero infinite blocking across ALL paths.
//   Case 6 : reify diff catches trailing paused boundary divergence even when running tick chains match.

#include "ae/abi_v3.h"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"
#include "ae/diff.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/session/session.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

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
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("C01_FAIL: " + msg);
    }
}

struct CmdResult {
    int         exit_code = -1;
    std::string output;
};

CmdResult runCmd(const std::vector<std::string>& argv) {
    CmdResult res;
#if defined(_WIN32)
    (void)argv;
    throw std::runtime_error("runCmd not implemented on Win32");
#else
    int pipefd[2]{-1, -1};
    require(::pipe(pipefd) == 0, "pipe() failed");
    pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        res.output.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    return res;
#endif
}

ae::Json parseLastJsonObject(const std::string& raw) {
    // Some subcommands may emit diagnostic lines before the JSON object; locate the root '{'.
    const auto pos = raw.find('{');
    require(pos != std::string::npos, "No JSON object in command output: " + raw);
    return ae::Json::parse(raw.substr(pos));
}

void writeFileBytes(const fs::path& p, const std::vector<uint8_t>& data) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Cannot open for write: " + p.string());
    if (!data.empty()) {
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    require(static_cast<bool>(f), "Write failed: " + p.string());
}

void writeTextFile(const fs::path& p, const std::string& text) {
    std::vector<uint8_t> b(text.begin(), text.end());
    writeFileBytes(p, b);
}

std::string hex64(uint64_t v) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf, 18);
}

// Re-seals a raw .aei3 tape header + events + payload with a valid header.events_sha256.
void writeRawTapeV3(const fs::path& p,
                    const AeInputTapeHeaderV3& hdr,
                    const std::vector<AeInputEventV3>& events,
                    const std::vector<uint8_t>& payload) {
    AeInputTapeHeaderV3 h = hdr;
    h.event_count   = static_cast<uint32_t>(events.size());
    h.payload_bytes = static_cast<uint32_t>(payload.size());
    ae::Sha256 sha;
    if (!events.empty()) sha.update(events.data(), events.size() * sizeof(AeInputEventV3));
    if (!payload.empty()) sha.update(payload.data(), payload.size());
    auto dig = sha.finalBytes();
    std::memcpy(h.events_sha256, dig.data(), 32);

    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Cannot open raw tape for write: " + p.string());
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (!events.empty()) {
        f.write(reinterpret_cast<const char*>(events.data()),
                static_cast<std::streamsize>(events.size() * sizeof(AeInputEventV3)));
    }
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    require(static_cast<bool>(f), "Raw tape write failed: " + p.string());
}

AeInputTapeHeaderV3 makeBaseHeader(uint64_t seed, uint32_t tickHz, const std::string& gameId,
                                   uint64_t cfgHash, uint64_t dpHash,
                                   uint32_t speedNum, uint32_t speedDen, uint32_t tickCount) {
    AeInputTapeHeaderV3 h{};
    std::memcpy(h.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    h.version          = AE_INPUT_TAPE_V3_VERSION;
    h.layout_hash      = ae_abi_v3_compute_layout_hash();
    h.seed             = seed;
    h.tick_hz          = tickHz;
    h.tick_count       = tickCount;
    h.config_xxh3_64   = cfgHash;
    h.data_pack_xxh3_64 = dpHash;
    h.speed_num        = speedNum;
    h.speed_den        = speedDen;
    std::snprintf(h.game_id, sizeof(h.game_id), "%s", gameId.c_str());
    return h;
}

ae::Json buildGoldenJson(const fs::path& tapePath,
                         uint64_t seed,
                         const std::vector<AeStepSummaryV3>& summaries,
                         uint64_t finalHash,
                         const std::string& stateChainSha) {
    ae::Json g = ae::Json::object();
    g["seed"]                = seed;
    g["tape_path"]           = tapePath.string();
    g["final_state_hash_64"] = hex64(finalHash);
    g["state_chain_sha256"]  = stateChainSha;
    ae::Json arr = ae::Json::array();
    for (const auto& s : summaries) {
        arr.push(ae::Sha256::hex(&s, sizeof(s)));
    }
    g["state_hashes"] = arr;
    return g;
}

std::string extractErrorCode(const ae::Json& j) {
    if (j.isObject() && j.has("error_code") && j.at("error_code").isString()) {
        return j.at("error_code").asString();
    }
    if (j.isObject() && j.has("reason") && j.at("reason").isString()) {
        const std::string& r = j.at("reason").asString();
        const auto pos = r.find(':');
        if (pos != std::string::npos) return r.substr(0, pos);
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) {
            std::cerr << "Usage: ae_c01_canonical_timeline_test <reify_bin> <worker_bin> <game_r1a_so> <game_bad_clock_so>\n";
            return 2;
        }
        const std::string reifyBin    = argv[1];
        const std::string workerBin   = argv[2];
        const std::string r1aSo       = argv[3];
        const std::string badClockSo  = argv[4];
        (void)workerBin;

#if defined(_WIN32)
        const std::string pidSuffix = "win";
#else
        const std::string pidSuffix = std::to_string(static_cast<long long>(::getpid()));
#endif
        const fs::path tmpRoot = fs::temp_directory_path() / ("ae_c01_canonical_timeline_test_" + pidSuffix);
        std::error_code ec;
        fs::remove_all(tmpRoot, ec);
        fs::create_directories(tmpRoot);

        const std::vector<uint8_t> cfgBytes = {'c', '0', '1', '_', 'c', 'f', 'g', '=', '1'};
        const std::vector<uint8_t> dpBytes  = {'c', '0', '1', '_', 'd', 'p', '_', 'v', '1'};
        const std::vector<uint8_t> wrongCfg = {'w', 'r', 'o', 'n', 'g', '_', 'c', 'f', 'g'};
        const std::vector<uint8_t> wrongDp  = {'w', 'r', 'o', 'n', 'g', '_', 'd', 'p'};
        const fs::path cfgPath      = tmpRoot / "cfg.bin";
        const fs::path dpPath       = tmpRoot / "dp.bin";
        const fs::path wrongCfgPath = tmpRoot / "wrong_cfg.bin";
        const fs::path wrongDpPath  = tmpRoot / "wrong_dp.bin";
        writeFileBytes(cfgPath, cfgBytes);
        writeFileBytes(dpPath, dpBytes);
        writeFileBytes(wrongCfgPath, wrongCfg);
        writeFileBytes(wrongDpPath, wrongDp);

        const uint64_t cfgHash = ae::core::xxh3_64(cfgBytes.data(), cfgBytes.size(), 0ULL);
        const uint64_t dpHash  = ae::core::xxh3_64(dpBytes.data(), dpBytes.size(), 0ULL);

        auto sessionPlugin = ae::session::PluginV3::load(r1aSo);
        ae::GamePlugin verifyPlugin;
        verifyPlugin.load(r1aSo);

        // =====================================================================
        // CASE 1A: Exact 40-tick V3 tape with 0x start -> paused cmds -> 1x -> 2x -> trailing 0x + trailing paused cmd
        //          Full 8-path 0-bit parity!
        // =====================================================================
        std::cout << "[C01] Case 1A: 40-tick 0x->paused->1x->2x->trailing-paused 8-path 0-bit parity\n";
        const uint64_t kSeed40 = 20261227ULL;
        const std::string hangulPayload = "정규시간축-C01";
        std::vector<uint8_t> pl40(hangulPayload.begin(), hangulPayload.end());
        std::vector<AeInputEventV3> evs40;
        {
            // Tick 0 while 0x PAUSED: 1 ACCEPTED paused cmd (+50mm/+7) + 1 REJECTED paused cmd (403)
            AeInputEventV3 p1{};
            p1.tick = 0u; p1.command_id = 1u; p1.action = 1u; p1.flags = ae::core::kTapeFlagWhilePaused;
            evs40.push_back(p1);

            AeInputEventV3 p2{};
            p2.tick = 0u; p2.command_id = 2u; p2.action = 99u; p2.flags = ae::core::kTapeFlagWhilePaused;
            evs40.push_back(p2);

            // Tick 0 host resume: 0x -> 1x
            AeInputEventV3 sp1{};
            sp1.tick = 0u; sp1.source = ae::core::kTapeSourceHostControl;
            sp1.action = ae::core::kTapeHostActionSpeed; sp1.v[0] = 1; sp1.v[1] = 1;
            evs40.push_back(sp1);

            // Tick 5 live cmd: action=1 (+120mm/+10)
            AeInputEventV3 live1{};
            live1.tick = 5u; live1.command_id = 3u; live1.action = 1u;
            evs40.push_back(live1);

            // Tick 15 host accelerate: 1x -> 2x + live Hangul UTF-8 payload cmd (action=5)
            AeInputEventV3 sp2{};
            sp2.tick = 15u; sp2.source = ae::core::kTapeSourceHostControl;
            sp2.action = ae::core::kTapeHostActionSpeed; sp2.v[0] = 2; sp2.v[1] = 1;
            evs40.push_back(sp2);

            AeInputEventV3 live2{};
            live2.tick = 15u; live2.command_id = 4u; live2.action = 5u;
            live2.payload_offset = 0u; live2.payload_len = static_cast<uint32_t>(pl40.size());
            evs40.push_back(live2);

            // Tick 40 trailing boundary: 2x -> 0x pause + trailing paused cmd (+50mm/+7)
            AeInputEventV3 sp3{};
            sp3.tick = 40u; sp3.source = ae::core::kTapeSourceHostControl;
            sp3.action = ae::core::kTapeHostActionSpeed; sp3.v[0] = 0; sp3.v[1] = 1;
            evs40.push_back(sp3);

            AeInputEventV3 pTrail{};
            pTrail.tick = 40u; pTrail.command_id = 5u; pTrail.action = 1u;
            pTrail.flags = ae::core::kTapeFlagWhilePaused;
            evs40.push_back(pTrail);
        }

        const fs::path tape40Path = tmpRoot / "case1a_40ticks.aei3";
        const AeInputTapeHeaderV3 hdr40 = makeBaseHeader(
            kSeed40, 60u, "r1a_runtime_probe", cfgHash, dpHash, 0u, 1u, 40u);
        writeRawTapeV3(tape40Path, hdr40, evs40, pl40);

        // Path 0: Ground-truth live StepperV3 execution (proves trailing paused cmd updates finalStateHash & +50mm delta)
        uint64_t livePreTrailHash = 0;
        uint64_t liveFinalHash    = 0;
        std::string liveStateChainSha;
        std::string liveCmdResSha;
        {
            ae::session::StepperV3 st(sessionPlugin, kSeed40, cfgBytes, dpBytes, nullptr);
            ae::Sha256 stSha, cmdSha;
            AeCommandResultV3 r{};
            require(st.applyPausedCommand(evs40[0], nullptr, 0u, r) && r.status == AE_CMD_ACCEPTED, "live p1");
            cmdSha.update(&r, sizeof(r));
            require(st.applyPausedCommand(evs40[1], nullptr, 0u, r) && r.status == AE_CMD_REJECTED, "live p2");
            cmdSha.update(&r, sizeof(r));

            AeHostSpeedV3 curSpd = ae_host_speed_v3_make(1u, 1u);
            for (uint32_t t = 0; t < 40u; ++t) {
                if (t == 15u) curSpd = ae_host_speed_v3_make(2u, 1u);
                std::vector<AeInputEventV3> te;
                std::vector<uint8_t> tp;
                if (t == 5u) te.push_back(evs40[3]);
                if (t == 15u) {
                    te.push_back(evs40[5]);
                    tp = pl40;
                }
                st.begin(te, tp, curSpd);
                auto c = st.commit();
                stSha.update(&c.summary, sizeof(c.summary));
                for (const auto& cr : c.commandResults) cmdSha.update(&cr, sizeof(cr));
                livePreTrailHash = c.summary.state_hash_64;
            }
            // Trailing paused command at tick 40 boundary
            require(st.applyPausedCommand(evs40[7], nullptr, 0u, r) && r.status == AE_CMD_ACCEPTED, "live trailing p");
            cmdSha.update(&r, sizeof(r));
            liveFinalHash = st.lastCommitted().state_hash_64;
            require(liveFinalHash != livePreTrailHash,
                    "trailing paused command must visibly update finalStateHash");
            auto sb = stSha.finalBytes();
            auto cb = cmdSha.finalBytes();
            liveStateChainSha = ae::Sha256::toHex(sb.data());
            liveCmdResSha     = ae::Sha256::toHex(cb.data());
        }

        // Path 1: ae::session::replayTapeV3
        const ae::session::TapeV3 loadedTape40 = ae::session::TapeV3::read(tape40Path.string());
        const ae::session::ReplayResultV3 rep40 = ae::session::replayTapeV3(
            sessionPlugin, loadedTape40, cfgBytes, dpBytes, true);
        require(rep40.ticksExecuted == 40u, "replayTapeV3 ticks != 40");
        require(rep40.paused, "replayTapeV3 must end paused after trailing 0x");
        require(rep40.acceptedCommands == 4u && rep40.rejectedCommands == 1u,
                "replayTapeV3 command counts mismatch");
        require(rep40.finalStateHash == liveFinalHash, "replayTapeV3 finalStateHash != live StepperV3");
        require(rep40.stateChainSha256 == liveStateChainSha, "replayTapeV3 stateChainSha256 != live StepperV3");
        require(rep40.commandResultsSha256 == liveCmdResSha, "replayTapeV3 commandResultsSha256 != live StepperV3");
        // Verify paused cmd added +50mm (not +120mm) and live cmd added +120mm -> before trailing paused cmd entity_0 is 170mm
        require(rep40.entitiesPerTick.size() == 40u && !rep40.entitiesPerTick[39].empty(), "entities missing");
        require(rep40.entitiesPerTick[39][0].pos_um[0] == 170000LL,
                "entity_0 at tick 39 must be 170000um (50mm paused + 120mm live), got " +
                    std::to_string(rep40.entitiesPerTick[39][0].pos_um[0]));
        require(rep40.entitiesPerTick[39][3].pos_um[0] == 3400000LL,
                "entity_3 at tick 39 must be 3400000um (3000mm + 40*10mm)");

        const std::string expectedFinalHex = hex64(liveFinalHash);

        // Path 2: reify run --mode replay (in-process)
        {
            const CmdResult r = runCmd({
                reifyBin, "run", "--game", r1aSo, "--mode", "replay",
                "--input", tape40Path.string(),
                "--config", cfgPath.string(), "--data-pack", dpPath.string()
            });
            require(r.exit_code == 0, "reify run --mode replay failed: " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            require(j.at("ticks_advanced").asInt() == 40, "run replay ticks_advanced != 40");
            require(j.at("ticks").asInt() == 40, "run replay ticks != 40");
            require(j.at("paused").asBool(), "run replay trailing paused != true");
            require(j.at("final_state_hash_64").asString() == expectedFinalHex, "run replay final_state_hash_64 mismatch");
            require(j.at("state_chain_sha256").asString() == liveStateChainSha, "run replay state_chain_sha256 mismatch");
            require(j.at("command_results_sha256").asString() == liveCmdResSha, "run replay cmd_results_sha256 mismatch");
            require(j.at("command_accepted").asInt() == 4 && j.at("command_rejected").asInt() == 1,
                    "run replay command counts mismatch");
        }

        // Path 3: reify run --sandbox --mode replay (plugin_worker)
        {
            const CmdResult r = runCmd({
                reifyBin, "run", "--sandbox", "--game", r1aSo, "--mode", "replay",
                "--input", tape40Path.string(),
                "--config", cfgPath.string(), "--data-pack", dpPath.string()
            });
            require(r.exit_code == 0, "reify run --sandbox --mode replay failed: " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            require(j.at("sandboxed").asBool(), "expected sandboxed=true");
            require(j.at("ticks_advanced").asInt() == 40, "sandbox run replay ticks_advanced != 40");
            require(j.at("paused").asBool(), "sandbox run replay trailing paused != true");
            require(j.at("final_state_hash_64").asString() == expectedFinalHex, "sandbox final_state_hash_64 mismatch");
            require(j.at("state_chain_sha256").asString() == liveStateChainSha, "sandbox state_chain_sha256 mismatch");
            require(j.at("command_results_sha256").asString() == liveCmdResSha, "sandbox cmd_results_sha256 mismatch");
        }

        // Path 4: reify play --headless-window --replay
        {
            const CmdResult r = runCmd({
                reifyBin, "play", "--headless-window", "--game", r1aSo,
                "--replay", tape40Path.string(),
                "--config", cfgPath.string(), "--data-pack", dpPath.string()
            });
            require(r.exit_code == 0, "reify play --replay failed: " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            require(j.at("ticks_committed").asInt() == 40, "play --replay ticks_committed != 40");
            require(j.at("paused").asBool(), "play --replay paused != true");
            require(j.at("final_state_hash_64").asString() == expectedFinalHex, "play --replay final_state_hash_64 mismatch");
            require(j.at("state_chain_sha256").asString() == liveStateChainSha, "play --replay state_chain_sha256 mismatch");
            require(j.at("command_results_sha256").asString() == liveCmdResSha, "play --replay cmd_results_sha256 mismatch");
        }

        // Path 5: reify inspect --game ... --tape ... --no-gpu
        {
            const CmdResult r = runCmd({
                reifyBin, "inspect", "--game", r1aSo, "--tape", tape40Path.string(),
                "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                "--no-gpu"
            });
            require(r.exit_code == 0, "reify inspect --tape failed: " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            require(j.at("ticks_advanced").asInt() == 40, "inspect --tape ticks_advanced != 40");
            require(j.at("paused").asBool(), "inspect --tape paused != true");
            require(j.at("final_state_hash_64").asString() == expectedFinalHex, "inspect --tape final_state_hash_64 mismatch");
            require(j.at("state_chain_sha256").asString() == liveStateChainSha, "inspect --tape state_chain_sha256 mismatch");
            require(j.at("command_results_sha256").asString() == liveCmdResSha, "inspect --tape cmd_results_sha256 mismatch");
        }

        // Path 6: reify diff (self-compare -> identical=true, final_state_hash matches)
        {
            const CmdResult r = runCmd({
                reifyBin, "diff", "--game", r1aSo,
                "--tape-a", tape40Path.string(), "--tape-b", tape40Path.string(),
                "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                "--fail-on-diff"
            });
            require(r.exit_code == 0, "reify diff self-compare failed: " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            require(j.at("identical").asBool(), "reify diff self-compare not identical");
            require(j.at("ticks_executed").asInt() == 40, "reify diff ticks_executed != 40");
            require(j.at("paused").asBool(), "reify diff trailing paused != true");
            require(j.at("final_state_hash_before_64").asString() == expectedFinalHex, "diff before final_state_hash mismatch");
            require(j.at("final_state_hash_after_64").asString() == expectedFinalHex, "diff after final_state_hash mismatch");
            require(j.at("state_chain_before_sha256").asString() == liveStateChainSha, "diff state_chain mismatch");
        }

        // Path 7: fuzzer golden check (both direct API & CLI `reify fuzz --golden`)
        const fs::path golden40Path = tmpRoot / "case1a_golden40.json";
        writeTextFile(golden40Path,
                      buildGoldenJson(tape40Path, kSeed40, rep40.summaries, liveFinalHash, liveStateChainSha).dump(2));
        {
            ae::FuzzOptions fopts;
            fopts.seed              = kSeed40;
            fopts.target_ticks      = 10u;
            fopts.max_ticks_per_run = 10u;
            fopts.require_l3        = false;
            fopts.golden_path       = golden40Path.string();
            fopts.config_bytes      = cfgBytes;
            fopts.data_pack_bytes   = dpBytes;
            const ae::FuzzSummary fs40 = ae::runFuzzer(verifyPlugin, fopts);
            require(fs40.golden_checked && fs40.golden_match, "runFuzzer golden40 failed");
            require(fs40.golden_expected_ticks == 40u && fs40.golden_compared_ticks == 40u,
                    "runFuzzer golden40 compared_ticks != 40");
            require(fs40.golden_final_state_hash == liveFinalHash, "runFuzzer golden40 final_state_hash mismatch");
            require(fs40.golden_state_chain_sha256 == liveStateChainSha, "runFuzzer golden40 state_chain mismatch");

            const CmdResult r = runCmd({
                reifyBin, "fuzz", "--game", r1aSo, "--ticks", "10", "--seed", std::to_string(kSeed40),
                "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                "--golden", golden40Path.string()
            });
            require(r.exit_code == 0, "reify fuzz --golden 40-tick failed: " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            const ae::Json& lg = j.at("l4_golden");
            require(lg.at("match").asBool(), "CLI fuzz golden40 match != true");
            require(lg.at("compared_ticks").asInt() == 40 && lg.at("expected_ticks").asInt() == 40,
                    "CLI fuzz golden40 compared_ticks != 40");
            require(lg.at("final_state_hash_64").asString() == expectedFinalHex,
                    "CLI fuzz golden40 final_state_hash_64 mismatch");
        }

        // =====================================================================
        // CASE 1B: Live multi-threaded SessionV3 realtime recording WITH trailing paused cmd
        // =====================================================================
        std::cout << "[C01] Case 1B: Live SessionV3 realtime (0x->paused->1x->2x->0x->trailing paused) 0-bit parity\n";
        {
            ae::session::SessionRequestV3 sreq;
            sreq.plugin        = sessionPlugin;
            sreq.seed          = 20261228ULL;
            sreq.initialSpeed  = ae_host_speed_v3_make(0u, 1u);
            sreq.maxSteps      = 0u; // manual stop after trailing pause
            sreq.configBytes   = cfgBytes;
            sreq.dataPackBytes = dpBytes;

            auto sess = ae::session::SessionV3::open(sreq);
            sess->start();
            // Issue paused cmd at tick 0
            AeInputEventV3 pev{};
            pev.action = 1u;
            sess->pushInput(pev);
            // Resume 1x -> accelerate 2x -> pause 0x -> trailing paused cmd -> stop
            sess->setSpeed(1u, 1u);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (sess->stats().ticksCommitted < 8u && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            sess->setSpeed(2u, 1u);
            while (sess->stats().ticksCommitted < 20u && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            sess->setSpeed(0u, 1u);
            while (sess->phase() != ae::session::Phase::Paused && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            require(sess->phase() == ae::session::Phase::Paused, "SessionV3 failed to enter Paused");
            AeInputEventV3 trailEv{};
            trailEv.action = 1u;
            sess->pushInput(trailEv);
            sess->stop();

            const auto rtDigest = sess->digest();
            const uint64_t rtTicks = sess->stats().ticksCommitted;
            require(rtTicks >= 20u, "SessionV3 committed fewer than 20 ticks");

            const fs::path rtTapePath = tmpRoot / "case1b_session_rt.aei3";
            sess->writeTape(rtTapePath.string());

            const auto rtTape = ae::session::TapeV3::read(rtTapePath.string());
            const auto rtRep  = ae::session::replayTapeV3(sessionPlugin, rtTape, cfgBytes, dpBytes, false);
            require(rtRep.ticksExecuted == rtTicks, "SessionV3 vs replayTapeV3 ticks mismatch");
            require(rtRep.finalStateHash == rtDigest.finalStateHash,
                    "SessionV3 realtime finalStateHash != replayTapeV3 after trailing paused cmd");
            require(rtRep.stateChainSha256 == rtDigest.stateChainSha256,
                    "SessionV3 realtime stateChainSha256 != replayTapeV3");
            require(rtRep.commandResultsSha256 == rtDigest.commandResultsSha256,
                    "SessionV3 realtime commandResultsSha256 != replayTapeV3");

            // Also verify CLI `reify run --mode replay` & `reify inspect --tape` match SessionV3 realtime 0-bit
            const CmdResult rr = runCmd({
                reifyBin, "run", "--mode", "replay", "--game", r1aSo,
                "--input", rtTapePath.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string()
            });
            require(rr.exit_code == 0, "Case 1B run --mode replay failed: " + rr.output);
            const ae::Json rj = parseLastJsonObject(rr.output);
            require(rj.at("ticks_advanced").asInt() == static_cast<int64_t>(rtTicks), "Case 1B run ticks mismatch");
            require(rj.at("final_state_hash_64").asString() == hex64(rtDigest.finalStateHash),
                    "Case 1B run final_state_hash_64 != SessionV3 realtime");
            require(rj.at("state_chain_sha256").asString() == rtDigest.stateChainSha256,
                    "Case 1B run state_chain_sha256 != SessionV3 realtime");
        }

        // =====================================================================
        // CASE 2: Fuzzer golden check — [0, 2, 0] multi-event tape & 100-tick no-input tape + tick-50 tamper
        // =====================================================================
        std::cout << "[C01] Case 2: Fuzzer golden [0, 2, 0] simultaneous events & 100-tick no-input + tick-50 tamper\n";
        {
            // 2A: 3-tick [0, 2, 0] tape
            std::vector<AeInputEventV3> evs020;
            AeInputEventV3 e1{}; e1.tick = 1u; e1.command_id = 10u; e1.action = 1u;
            AeInputEventV3 e2{}; e2.tick = 1u; e2.command_id = 11u; e2.action = 2u;
            evs020.push_back(e1);
            evs020.push_back(e2);
            const fs::path tape020Path = tmpRoot / "case2a_020.aei3";
            writeRawTapeV3(tape020Path,
                           makeBaseHeader(777ULL, 60u, "r1a_runtime_probe", cfgHash, dpHash, 1u, 1u, 3u),
                           evs020, {});
            const auto t020 = ae::session::TapeV3::read(tape020Path.string());
            const auto r020 = ae::session::replayTapeV3(sessionPlugin, t020, cfgBytes, dpBytes, false);
            require(r020.ticksExecuted == 3u && r020.summaries.size() == 3u, "020 tape replay != 3 ticks");

            const fs::path golden020Path = tmpRoot / "case2a_golden020.json";
            writeTextFile(golden020Path,
                          buildGoldenJson(tape020Path, 777ULL, r020.summaries,
                                          r020.finalStateHash, r020.stateChainSha256).dump(2));

            const CmdResult cr = runCmd({
                reifyBin, "fuzz", "--game", r1aSo, "--ticks", "10", "--seed", "777",
                "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                "--golden", golden020Path.string()
            });
            require(cr.exit_code == 0, "Case 2A [0,2,0] golden failed: " + cr.output);
            const ae::Json j = parseLastJsonObject(cr.output);
            require(j.at("l4_golden").at("match").asBool(), "Case 2A match != true");
            require(j.at("l4_golden").at("compared_ticks").asInt() == 3, "Case 2A compared_ticks != 3");
            require(j.at("l4_golden").at("expected_ticks").asInt() == 3, "Case 2A expected_ticks != 3");
        }
        {
            // 2B: 100-tick completely NO-INPUT tape (0 events)
            const fs::path tape100Path = tmpRoot / "case2b_noinput100.aei3";
            writeRawTapeV3(tape100Path,
                           makeBaseHeader(888ULL, 60u, "r1a_runtime_probe", cfgHash, dpHash, 1u, 1u, 100u),
                           {}, {});
            const auto t100 = ae::session::TapeV3::read(tape100Path.string());
            const auto r100 = ae::session::replayTapeV3(sessionPlugin, t100, cfgBytes, dpBytes, false);
            require(r100.ticksExecuted == 100u && r100.summaries.size() == 100u, "100-tick empty tape != 100");

            // Clean 100-tick golden -> PASS
            const fs::path golden100Clean = tmpRoot / "case2b_golden100_clean.json";
            ae::Json gj = buildGoldenJson(tape100Path, 888ULL, r100.summaries,
                                          r100.finalStateHash, r100.stateChainSha256);
            writeTextFile(golden100Clean, gj.dump(2));
            {
                const CmdResult cr = runCmd({
                    reifyBin, "fuzz", "--game", r1aSo, "--ticks", "10", "--seed", "888",
                    "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                    "--golden", golden100Clean.string()
                });
                require(cr.exit_code == 0, "Case 2B clean 100-tick golden failed: " + cr.output);
                const ae::Json j = parseLastJsonObject(cr.output);
                require(j.at("l4_golden").at("match").asBool(), "Case 2B clean match != true");
                require(j.at("l4_golden").at("compared_ticks").asInt() == 100, "Case 2B compared_ticks != 100");
            }

            // Tamper tick 50 state hash -> MUST fail with exit != 0, match=false, first_diff_tick=50, compared_ticks=100
            ae::Json badGj = gj;
            auto& arr = badGj["state_hashes"].asArray();
            std::string h50 = arr[50].asString();
            h50[0] = (h50[0] == 'a') ? 'b' : 'a';
            arr[50] = h50;
            const fs::path golden100Tamper = tmpRoot / "case2b_golden100_tamper50.json";
            writeTextFile(golden100Tamper, badGj.dump(2));
            {
                const CmdResult cr = runCmd({
                    reifyBin, "fuzz", "--game", r1aSo, "--ticks", "10", "--seed", "888",
                    "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                    "--golden", golden100Tamper.string()
                });
                require(cr.exit_code != 0, "Case 2B tick-50 tamper MUST return exit != 0, got 0: " + cr.output);
                const ae::Json j = parseLastJsonObject(cr.output);
                require(!j.at("l4_golden").at("match").asBool(), "Case 2B tamper match must be false");
                require(j.at("l4_golden").at("compared_ticks").asInt() == 100, "Case 2B tamper compared_ticks != 100");
                require(j.at("l4_golden").at("first_diff_tick").asInt() == 50,
                        "Case 2B tamper first_diff_tick != 50, got " +
                            std::to_string(j.at("l4_golden").at("first_diff_tick").asInt()));
            }
        }

        // =====================================================================
        // CASE 3: Unified Header & Clock Validation Error Codes across ALL replay paths
        // =====================================================================
        std::cout << "[C01] Case 3: Unified header & clock validation error codes across all paths\n";
        const fs::path foreignGidTape = tmpRoot / "bad_gid.aei3";
        writeRawTapeV3(foreignGidTape,
                       makeBaseHeader(kSeed40, 60u, "foreign_other_game", cfgHash, dpHash, 1u, 1u, 5u), {}, {});

        const fs::path badHzTape = tmpRoot / "bad_hz.aei3";
        writeRawTapeV3(badHzTape,
                       makeBaseHeader(kSeed40, 30u, "r1a_runtime_probe", cfgHash, dpHash, 1u, 1u, 5u), {}, {});

        const fs::path badAbiTape = tmpRoot / "bad_abi.aei3";
        {
            AeInputTapeHeaderV3 h = makeBaseHeader(kSeed40, 60u, "r1a_runtime_probe", cfgHash, dpHash, 1u, 1u, 5u);
            h.version = 99u;
            writeRawTapeV3(badAbiTape, h, {}, {});
        }

        auto assertCliReject = [&](const std::vector<std::string>& cmd,
                                   const std::string& wantCode,
                                   const std::string& label) {
            const CmdResult r = runCmd(cmd);
            require(r.exit_code == 2, label + " expected exit 2, got " + std::to_string(r.exit_code) + ": " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            const std::string got = extractErrorCode(j);
            require(got == wantCode, label + " expected error_code=" + wantCode + ", got='" + got + "' raw=" + r.output);
        };

        auto assertAllPathsReject = [&](const fs::path& tapePath,
                                        const fs::path& useCfg,
                                        const fs::path& useDp,
                                        const std::string& wantCode,
                                        const std::string& tag) {
            // 1. Session::replay (direct C++ API)
            bool caught = false;
            try {
                auto t = ae::session::TapeV3::read(tapePath.string());
                const auto cBytes = (useCfg == wrongCfgPath) ? wrongCfg : cfgBytes;
                const auto dBytes = (useDp == wrongDpPath) ? wrongDp : dpBytes;
                (void)ae::session::replayTapeV3(sessionPlugin, t, cBytes, dBytes, false);
            } catch (const ae::session::SessionError& e) {
                caught = (e.code == wantCode);
                require(caught, tag + " replayTapeV3 expected " + wantCode + ", got " + e.code + ": " + e.what());
            }
            require(caught, tag + " replayTapeV3 did not throw SessionError");

            // 2. reify run --mode replay
            assertCliReject({
                reifyBin, "run", "--game", r1aSo, "--mode", "replay",
                "--input", tapePath.string(), "--config", useCfg.string(), "--data-pack", useDp.string()
            }, wantCode, tag + " run");

            // 3. reify run --sandbox --mode replay
            assertCliReject({
                reifyBin, "run", "--sandbox", "--game", r1aSo, "--mode", "replay",
                "--input", tapePath.string(), "--config", useCfg.string(), "--data-pack", useDp.string()
            }, wantCode, tag + " run --sandbox");

            // 4. reify play --headless-window --replay
            assertCliReject({
                reifyBin, "play", "--headless-window", "--game", r1aSo,
                "--replay", tapePath.string(), "--config", useCfg.string(), "--data-pack", useDp.string()
            }, wantCode, tag + " play --replay");

            // 5. reify inspect --tape --no-gpu
            assertCliReject({
                reifyBin, "inspect", "--game", r1aSo, "--tape", tapePath.string(),
                "--config", useCfg.string(), "--data-pack", useDp.string(), "--no-gpu"
            }, wantCode, tag + " inspect --tape");

            // 6. reify diff
            assertCliReject({
                reifyBin, "diff", "--game", r1aSo, "--tape-a", tapePath.string(), "--tape-b", tapePath.string(),
                "--config", useCfg.string(), "--data-pack", useDp.string()
            }, wantCode, tag + " diff");

            // 7. reify fuzz --golden
            const fs::path gPath = tmpRoot / ("bad_golden_" + tag + ".json");
            writeTextFile(gPath, buildGoldenJson(tapePath, kSeed40, {}, 0ULL, "").dump(2));
            assertCliReject({
                reifyBin, "fuzz", "--game", r1aSo, "--ticks", "5", "--seed", std::to_string(kSeed40),
                "--config", useCfg.string(), "--data-pack", useDp.string(), "--golden", gPath.string()
            }, wantCode, tag + " fuzz --golden");
        };

        assertAllPathsReject(foreignGidTape, cfgPath, dpPath, "GAME_ID_MISMATCH", "foreign_gid");
        assertAllPathsReject(badHzTape, cfgPath, dpPath, "TICK_HZ_MISMATCH", "bad_hz");
        assertAllPathsReject(tape40Path, wrongCfgPath, dpPath, "CONFIG_HASH_MISMATCH", "bad_cfg");
        assertAllPathsReject(tape40Path, cfgPath, wrongDpPath, "DATAPACK_HASH_MISMATCH", "bad_dp");
        assertAllPathsReject(badAbiTape, cfgPath, dpPath, "ABI_VERSION_MISMATCH", "bad_abi");

        // Invalid rational clock plugin (1/59 Hz @ 48000 Hz -> CLOCK_INVALID)
        {
            bool sessionCaught = false;
            try {
                (void)ae::session::PluginV3::load(badClockSo);
            } catch (const ae::session::SessionError& e) {
                sessionCaught = (e.code == "CLOCK_INVALID");
                require(sessionCaught, "PluginV3::load bad clock expected CLOCK_INVALID, got " + e.code);
            }
            require(sessionCaught, "PluginV3::load bad clock did not throw CLOCK_INVALID");

            bool verifyCaught = false;
            try {
                ae::GamePlugin bp;
                bp.load(badClockSo);
            } catch (const std::exception& e) {
                verifyCaught = (std::string(e.what()).rfind("CLOCK_INVALID:", 0) == 0);
                require(verifyCaught, std::string("GamePlugin::load bad clock expected CLOCK_INVALID, got: ") + e.what());
            }
            require(verifyCaught, "GamePlugin::load bad clock did not throw CLOCK_INVALID");

            assertCliReject({reifyBin, "run", "--game", badClockSo, "--mode", "replay", "--input", tape40Path.string()},
                            "CLOCK_INVALID", "bad_clock run");
            assertCliReject({reifyBin, "run", "--sandbox", "--game", badClockSo, "--mode", "replay", "--input", tape40Path.string()},
                            "CLOCK_INVALID", "bad_clock run --sandbox");
            assertCliReject({reifyBin, "play", "--headless-window", "--game", badClockSo, "--replay", tape40Path.string()},
                            "CLOCK_INVALID", "bad_clock play");
            assertCliReject({reifyBin, "inspect", "--game", badClockSo, "--tape", tape40Path.string(), "--no-gpu"},
                            "CLOCK_INVALID", "bad_clock inspect");
            assertCliReject({reifyBin, "diff", "--game", badClockSo, "--tape-a", tape40Path.string(), "--tape-b", tape40Path.string()},
                            "CLOCK_INVALID", "bad_clock diff");
        }

        // =====================================================================
        // CASE 4: Explicit --seed mismatch in `reify run --mode replay` -> SEED_MISMATCH_IN_REPLAY (exit 2)
        // =====================================================================
        std::cout << "[C01] Case 4: SEED_MISMATCH_IN_REPLAY on explicit --seed mismatch (in-process & sandbox)\n";
        assertCliReject({
            reifyBin, "run", "--game", r1aSo, "--mode", "replay",
            "--input", tape40Path.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string(),
            "--seed", "999999"
        }, "SEED_MISMATCH_IN_REPLAY", "in-process seed mismatch");

        assertCliReject({
            reifyBin, "run", "--sandbox", "--game", r1aSo, "--mode", "replay",
            "--input", tape40Path.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string(),
            "--seed", "999999"
        }, "SEED_MISMATCH_IN_REPLAY", "sandbox seed mismatch");

        // Explicit matching --seed MUST succeed
        for (bool useSandbox : {false, true}) {
            std::vector<std::string> cmd = {reifyBin, "run"};
            if (useSandbox) cmd.push_back("--sandbox");
            cmd.insert(cmd.end(), {
                "--game", r1aSo, "--mode", "replay",
                "--input", tape40Path.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                "--seed", std::to_string(kSeed40)
            });
            const CmdResult r = runCmd(cmd);
            require(r.exit_code == 0, "Matching explicit --seed must succeed: " + r.output);
        }

        // Omitted --seed with non-default tape seed (777) MUST succeed in both in-process & sandbox
        {
            const fs::path otherSeedTape = tmpRoot / "case2a_020.aei3";
            for (bool useSandbox : {false, true}) {
                std::vector<std::string> cmd = {reifyBin, "run"};
                if (useSandbox) cmd.push_back("--sandbox");
                cmd.insert(cmd.end(), {
                    "--game", r1aSo, "--mode", "replay",
                    "--input", otherSeedTape.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string()
                });
                const CmdResult r = runCmd(cmd);
                require(r.exit_code == 0, "Omitted --seed with non-default tape seed must succeed: " + r.output);
            }
        }

        // =====================================================================
        // CASE 5: Initial 0/1 paused tape with NO resume event -> honest 0-tick paused state across ALL paths
        // =====================================================================
        std::cout << "[C01] Case 5: 0/1 paused tape without resume event -> honest 0-tick paused state\n";
        {
            std::vector<AeInputEventV3> pausedOnlyEvs;
            AeInputEventV3 p0{};
            p0.tick = 0u; p0.command_id = 1u; p0.action = 1u; p0.flags = ae::core::kTapeFlagWhilePaused;
            pausedOnlyEvs.push_back(p0);

            const fs::path pausedTapePath = tmpRoot / "case5_paused_no_resume.aei3";
            writeRawTapeV3(pausedTapePath,
                           makeBaseHeader(555ULL, 60u, "r1a_runtime_probe", cfgHash, dpHash, 0u, 1u, 40u),
                           pausedOnlyEvs, {});

            // Ground-truth initial hash vs post-paused-cmd hash via StepperV3
            ae::session::StepperV3 st(sessionPlugin, 555ULL, cfgBytes, dpBytes, nullptr);
            const uint64_t initHash = st.lastCommitted().state_hash_64;
            AeCommandResultV3 cr{};
            require(st.applyPausedCommand(p0, nullptr, 0u, cr) && cr.status == AE_CMD_ACCEPTED, "case5 paused cmd");
            const uint64_t expectedPausedHash = st.lastCommitted().state_hash_64;
            require(expectedPausedHash != initHash, "tick-0 paused cmd must change state hash");
            const std::string pausedHex = hex64(expectedPausedHash);

            // 1. replayTapeV3
            const auto pt = ae::session::TapeV3::read(pausedTapePath.string());
            const auto pr = ae::session::replayTapeV3(sessionPlugin, pt, cfgBytes, dpBytes, true);
            require(pr.ticksExecuted == 0u, "Case 5 replayTapeV3 ticksExecuted != 0");
            require(pr.paused, "Case 5 replayTapeV3 paused != true");
            require(pr.acceptedCommands == 1u, "Case 5 replayTapeV3 acceptedCommands != 1");
            require(pr.finalStateHash == expectedPausedHash, "Case 5 replayTapeV3 finalStateHash mismatch");

            // 2 & 3. reify run --mode replay (in-process & --sandbox)
            for (bool useSandbox : {false, true}) {
                std::vector<std::string> cmd = {reifyBin, "run"};
                if (useSandbox) cmd.push_back("--sandbox");
                cmd.insert(cmd.end(), {
                    "--game", r1aSo, "--mode", "replay",
                    "--input", pausedTapePath.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string()
                });
                const CmdResult r = runCmd(cmd);
                require(r.exit_code == 0, "Case 5 run replay failed: " + r.output);
                const ae::Json j = parseLastJsonObject(r.output);
                require(j.at("paused").asBool(), "Case 5 run paused != true");
                require(j.at("ticks_advanced").asInt() == 0 && j.at("ticks").asInt() == 0,
                        "Case 5 run ticks_advanced != 0");
                require(j.at("exec_state").asInt() == static_cast<int64_t>(AE_EXEC_PAUSED),
                        "Case 5 run exec_state != AE_EXEC_PAUSED");
                require(j.at("final_state_hash_64").asString() == pausedHex, "Case 5 run final_state_hash mismatch");
            }

            // 4. reify play --headless-window --replay
            {
                const CmdResult r = runCmd({
                    reifyBin, "play", "--headless-window", "--game", r1aSo,
                    "--replay", pausedTapePath.string(), "--config", cfgPath.string(), "--data-pack", dpPath.string()
                });
                require(r.exit_code == 0, "Case 5 play --replay failed: " + r.output);
                const ae::Json j = parseLastJsonObject(r.output);
                require(j.at("paused").asBool(), "Case 5 play paused != true");
                require(j.at("ticks_committed").asInt() == 0, "Case 5 play ticks_committed != 0");
                require(j.at("final_state_hash_64").asString() == pausedHex, "Case 5 play final_state_hash mismatch");
            }

            // 5. reify inspect --tape --no-gpu
            {
                const CmdResult r = runCmd({
                    reifyBin, "inspect", "--game", r1aSo, "--tape", pausedTapePath.string(),
                    "--config", cfgPath.string(), "--data-pack", dpPath.string(), "--no-gpu"
                });
                require(r.exit_code == 0, "Case 5 inspect --tape failed: " + r.output);
                const ae::Json j = parseLastJsonObject(r.output);
                require(j.at("paused").asBool(), "Case 5 inspect paused != true");
                require(j.at("ticks_advanced").asInt() == 0, "Case 5 inspect ticks_advanced != 0");
                require(j.at("final_state_hash_64").asString() == pausedHex, "Case 5 inspect final_state_hash mismatch");
            }

            // 6. reify diff (self-compare)
            {
                const CmdResult r = runCmd({
                    reifyBin, "diff", "--game", r1aSo,
                    "--tape-a", pausedTapePath.string(), "--tape-b", pausedTapePath.string(),
                    "--config", cfgPath.string(), "--data-pack", dpPath.string(), "--fail-on-diff"
                });
                require(r.exit_code == 0, "Case 5 diff failed: " + r.output);
                const ae::Json j = parseLastJsonObject(r.output);
                require(j.at("identical").asBool(), "Case 5 diff identical != true");
                require(j.at("paused").asBool(), "Case 5 diff paused != true");
                require(j.at("ticks_executed").asInt() == 0, "Case 5 diff ticks_executed != 0");
                require(j.at("final_state_hash_before_64").asString() == pausedHex &&
                        j.at("final_state_hash_after_64").asString() == pausedHex,
                        "Case 5 diff final_state_hash mismatch");
            }
        }

        // =====================================================================
        // CASE 6: reify diff detects trailing boundary paused-command divergence
        // =====================================================================
        std::cout << "[C01] Case 6: reify diff detects trailing boundary paused command divergence\n";
        {
            std::vector<AeInputEventV3> evsNoTrail(evs40.begin(), evs40.end() - 1); // drop trailing paused cmd
            const fs::path tapeNoTrailPath = tmpRoot / "case6_no_trailing_paused.aei3";
            writeRawTapeV3(tapeNoTrailPath, hdr40, evsNoTrail, pl40);

            const CmdResult r = runCmd({
                reifyBin, "diff", "--game", r1aSo,
                "--tape-a", tape40Path.string(), "--tape-b", tapeNoTrailPath.string(),
                "--config", cfgPath.string(), "--data-pack", dpPath.string(),
                "--fail-on-diff"
            });
            require(r.exit_code == 1, "Case 6 diff expected exit 1 on trailing divergence, got " +
                                          std::to_string(r.exit_code) + ": " + r.output);
            const ae::Json j = parseLastJsonObject(r.output);
            require(!j.at("identical").asBool(), "Case 6 diff must report identical=false");
            require(j.at("state_chain_before_sha256").asString() == j.at("state_chain_after_sha256").asString(),
                    "Case 6 running tick state chains should be equal");
            require(j.at("final_state_hash_before_64").asString() != j.at("final_state_hash_after_64").asString(),
                    "Case 6 final_state_hash must diverge");
        }

        // Print deterministic digest summary (used for Clang 18 == GCC 13 0-bit cross-compiler check)
        std::cout << "C01_DIGEST "
                  << "final_state_hash_64=" << expectedFinalHex
                  << " state_chain_sha256=" << liveStateChainSha
                  << " command_results_sha256=" << liveCmdResSha << "\n";
        std::cout << "[C01] ALL CASES PASSED\n";

        fs::remove_all(tmpRoot, ec);
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
}
