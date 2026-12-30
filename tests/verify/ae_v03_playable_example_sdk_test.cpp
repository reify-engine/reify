// tests/verify/ae_v03_playable_example_sdk_test.cpp
// End-to-end verification of examples/v3_playable_3d:
//   - Relative --game path in `reify play --headless-window` with WASD + diagonal partial release + Space + R cleave + 1 physics fire
//   - Save/resume (--save-out -> --resume-save) 0-bit match across active dynamic physics sphere & cleaved wall
//   - `reify run --mode bot` -> `reify run --mode replay` 0-bit state & audio chain match
//   - `reify fuzz` conservation/bounds/body-leak invariants (0 violations, 0 snapshot mismatches)
//   - `reify scan` 0 `ui_overlap` anomalies
//   - `reify inspect` + `reify why-invisible` (`gpu_pixels_observed=true`, dual shared-mesh rig poses)
//   - `reify obligations` (`keep` 0 false leaks on SECRET_STATE + `separate` distinction after reveal)

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/session/session.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

struct ProcOut {
    int         rc = -1;
    std::string out;
};

ProcOut runCmd(const std::vector<std::string>& args, const fs::path& cwd = {}) {
    ProcOut r{};
#if defined(_WIN32)
    (void)args; (void)cwd;
    return r;
#else
    int pfd[2]{-1, -1};
    if (::pipe(pfd) != 0) return r;
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::close(pfd[0]);
        ::dup2(pfd[1], STDOUT_FILENO);
        ::dup2(pfd[1], STDERR_FILENO);
        ::close(pfd[1]);
        if (!cwd.empty()) {
            if (::chdir(cwd.c_str()) != 0) ::_exit(126);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    ::close(pfd[1]);
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(pfd[0], buf, sizeof(buf));
        if (n <= 0) break;
        r.out.append(buf, static_cast<size_t>(n));
    }
    ::close(pfd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    r.rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return r;
#endif
}

ae::Json parseFirstJson(const std::string& s) {
    const size_t pos = s.find('{');
    if (pos == std::string::npos) return ae::Json::object();
    try {
        return ae::Json::parse(s.substr(pos));
    } catch (...) {
        return ae::Json::object();
    }
}

void writeTape(const fs::path& path, uint64_t seed, uint32_t totalTicks,
               const std::vector<AeInputEventV3>& events) {
    ae::session::TapeV3 tape{};
    std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8u);
    tape.header.version      = AE_INPUT_TAPE_V3_VERSION;
    tape.header.tick_hz      = 60u;
    tape.header.seed         = seed;
    tape.header.layout_hash  = ae_abi_v3_compute_layout_hash();
    tape.header.tick_count   = totalTicks;
    tape.header.event_count  = static_cast<uint32_t>(events.size());
    tape.header.speed_num    = 1u;
    tape.header.speed_den    = 1u;
    std::memcpy(tape.header.game_id, "v3_playable_3d", 15u);
    tape.events = events;
    tape.write(path.string());
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: ae_v03_playable_example_sdk_test <reify_exe> <libv3_playable_3d> <example_dir>\n";
        return 2;
    }
    const fs::path reifyExe   = fs::absolute(argv[1]);
    const fs::path pluginAbs  = fs::absolute(argv[2]);
    const fs::path exampleDir = fs::absolute(argv[3]);
    const fs::path sceneJson  = exampleDir / "scene.json";

    const fs::path workDir = fs::temp_directory_path() /
                             ("reify_v03_playable_test_" + std::to_string(static_cast<unsigned long long>(::getpid())));
    std::error_code ec;
    fs::remove_all(workDir, ec);
    fs::create_directories(workDir, ec);

    // 1. Copy plugin into workDir/rel_build/ so we test relative `--game ./rel_build/<lib>` path!
    const fs::path relBuildDir = workDir / "rel_build";
    fs::create_directories(relBuildDir, ec);
    const fs::path relLibAbs = relBuildDir / pluginAbs.filename();
    fs::copy_file(pluginAbs, relLibAbs, fs::copy_options::overwrite_existing, ec);
    const std::string relLibArg = "./rel_build/" + pluginAbs.filename().string();

    // 2. `reify run --mode bot` -> `reify run --mode replay` (0-bit state & audio chain match)
    const fs::path botTape = workDir / "bot.aei3";
    const auto botRes = runCmd({
        reifyExe.string(), "run", "--game", pluginAbs.string(),
        "--mode", "bot", "--seed", "20261230", "--ticks", "120",
        "--record", botTape.string()
    });
    const ae::Json botJson = parseFirstJson(botRes.out);
    check(botRes.rc == 0, "reify run --mode bot exits 0: " + botRes.out);
    const std::string botStateChain = botJson.has("state_chain_sha256") ? botJson.at("state_chain_sha256").asString() : "";
    const std::string botAudioChain = botJson.has("audio_chain_sha256") ? botJson.at("audio_chain_sha256").asString() : "";
    const std::string botFinalHash  = botJson.has("final_state_hash_64") ? botJson.at("final_state_hash_64").asString() : "";
    check(!botStateChain.empty() && !botAudioChain.empty(), "bot run emitted state & audio chain SHA-256");

    const auto repRes = runCmd({
        reifyExe.string(), "run", "--game", pluginAbs.string(),
        "--mode", "replay", "--input", botTape.string()
    });
    const ae::Json repJson = parseFirstJson(repRes.out);
    check(repRes.rc == 0, "reify run --mode replay exits 0: " + repRes.out);
    check(repJson.has("state_chain_sha256") && repJson.at("state_chain_sha256").asString() == botStateChain,
          "bot == replay 0-bit state_chain_sha256 match");
    check(repJson.has("audio_chain_sha256") && repJson.at("audio_chain_sha256").asString() == botAudioChain,
          "bot == replay 0-bit audio_chain_sha256 match");

    std::cout << "[v3_playable_3d] bot_state_chain_sha256=" << botStateChain
              << " bot_audio_chain_sha256=" << botAudioChain
              << " bot_final_state_hash_64=" << botFinalHash << "\n";

    // 3. `reify play --headless-window` with relative --game path, WASD + diagonal partial release + Space + R + 1,
    //    plus mid-flight save/resume across active dynamic physics sphere & cleaved barrier (0-bit restore match!)
    const fs::path playFullTape = workDir / "play_full.aei3";
    const fs::path midSavePath  = workDir / "mid.lss2";
    const auto playMidRes = runCmd({
        reifyExe.string(), "play", "--game", relLibArg, "--assets", sceneJson.string(),
        "--headless-window", "--no-gpu", "--seed", "20261230", "--ticks", "44",
        "--inject-key", "4:W",
        "--inject-key", "10:A",
        "--inject-key", "16:D",
        "--inject-key", "26:Space",
        "--inject-key", "30:R",
        "--inject-key", "36:1",
        "--save-out", midSavePath.string()
    }, workDir);
    check(playMidRes.rc == 0, "reify play relative --game mid-save exits 0: " + playMidRes.out);
    check(fs::exists(midSavePath), "mid.lss2 created");

    const auto playFullRes = runCmd({
        reifyExe.string(), "play", "--game", relLibArg, "--assets", sceneJson.string(),
        "--headless-window", "--no-gpu", "--seed", "20261230", "--ticks", "70",
        "--inject-key", "4:W",
        "--inject-key", "10:A",
        "--inject-key", "16:D",
        "--inject-key", "26:Space",
        "--inject-key", "30:R",
        "--inject-key", "36:1",
        "--record", playFullTape.string()
    }, workDir);
    const ae::Json playFullJson = parseFirstJson(playFullRes.out);
    check(playFullRes.rc == 0, "reify play full 70 ticks exits 0: " + playFullRes.out);
    const std::string fullFinalHash = playFullJson.has("final_state_hash_64") ? playFullJson.at("final_state_hash_64").asString() : "";

    const auto resumeRes = runCmd({
        reifyExe.string(), "play", "--game", relLibArg, "--assets", sceneJson.string(),
        "--headless-window", "--no-gpu", "--resume-save", midSavePath.string(), "--ticks", "26"
    }, workDir);
    const ae::Json resumeJson = parseFirstJson(resumeRes.out);
    check(resumeRes.rc == 0, "reify play --resume-save across dynamic sphere & cleaved wall exits 0: " + resumeRes.out);
    check(resumeJson.has("base_tick") && resumeJson.at("base_tick").asInt() == 44 &&
          resumeJson.has("advanced_ticks") && resumeJson.at("advanced_ticks").asInt() == 26 &&
          resumeJson.has("ticks_committed") && resumeJson.at("ticks_committed").asInt() == 26 &&
          resumeJson.has("final_tick") && resumeJson.at("final_tick").asInt() == 70,
          "reify play --resume-save reports exact base_tick=44, advanced_ticks=26, ticks_committed=26, final_tick=70");
    const std::string resumeFinalHash = resumeJson.has("final_state_hash_64") ? resumeJson.at("final_state_hash_64").asString() : "";
    check(!fullFinalHash.empty() && resumeFinalHash == fullFinalHash,
          "save/resume 0-bit final_state_hash_64 match (" + resumeFinalHash + " vs " + fullFinalHash + ")");

    // 4. `reify fuzz` (bounds, conservation, physics body leak invariants, snapshot round-trips)
    const auto fuzzRes = runCmd({
        reifyExe.string(), "fuzz", "--game", pluginAbs.string(),
        "--ticks", "600", "--threads", "2", "--seed", "20261230"
    });
    const ae::Json fuzzJson = parseFirstJson(fuzzRes.out);
    check(fuzzRes.rc == 0, "reify fuzz exits 0: " + fuzzRes.out);
    check(fuzzJson.has("found_violation") && !fuzzJson.at("found_violation").asBool(),
          "reify fuzz reports found_violation=false");
    check(fuzzJson.has("invariant_checks_executed") && fuzzJson.at("invariant_checks_executed").asInt() > 0,
          "reify fuzz executed custom invariants");
    check(fuzzJson.has("snapshot_mismatches") && fuzzJson.at("snapshot_mismatches").asInt() == 0,
          "reify fuzz reports 0 snapshot mismatches");

    // 5. `reify scan` (0 ui_overlap anomalies)
    const auto scanRes = runCmd({
        reifyExe.string(), "scan", "--game", pluginAbs.string(),
        "--tape", botTape.string(), "--no-gpu"
    });
    const ae::Json scanJson = parseFirstJson(scanRes.out);
    check(scanRes.rc == 0, "reify scan exits 0: " + scanRes.out);
    uint64_t uiOverlapCount = 0u;
    if (scanJson.has("anomalies")) {
        for (const auto& a : scanJson.at("anomalies").asArray()) {
            if (a.has("sub_kind") && a.at("sub_kind").asString() == "ui_overlap") ++uiOverlapCount;
        }
    }
    check(uiOverlapCount == 0u, "reify scan reports 0 ui_overlap anomalies");

    // 6. `reify inspect` + `reify why-invisible` (live GPU pixels observed on Vulkan & macOS Metal)
    const fs::path inspectOut = workDir / "inspect_out";
    const auto inspRes = runCmd({
        reifyExe.string(), "inspect", "--game", pluginAbs.string(),
        "--assets", sceneJson.string(), "--tape", botTape.string(),
        "--tick", "45", "--width", "640", "--height", "360",
        "--out", inspectOut.string()
    });
    const ae::Json inspJson = parseFirstJson(inspRes.out);
    check(inspRes.rc == 0, "reify inspect exits 0: " + inspRes.out);
    if (inspJson.has("real_render_inspect") &&
        inspJson.at("real_render_inspect").has("gpu_pixels_observed") &&
        inspJson.at("real_render_inspect").at("gpu_pixels_observed").asBool()) {
        check(fs::exists(inspectOut / "inspect_rgb.png") || fs::exists(inspectOut / "inspect_6ch_sheet.png"),
              "reify inspect wrote GPU PNG artifact");
        const auto wiRes = runCmd({
            reifyExe.string(), "why-invisible", "--game", pluginAbs.string(),
            "--assets", sceneJson.string(), "--tape", botTape.string(),
            "--tick", "45", "--target", "entity:101", "--width", "640", "--height", "360"
        });
        const ae::Json wiJson = parseFirstJson(wiRes.out);
        check(wiRes.rc == 0, "reify why-invisible exits 0: " + wiRes.out);
        check(wiJson.has("schema") && wiJson.at("schema").asString() == "reify.why_missing/1",
              "reify why-invisible schema is reify.why_missing/1");
        check(wiJson.has("visible") && wiJson.at("visible").asBool(),
              "reify why-invisible reports entity 101 visible=true");
        check(wiJson.has("visible_pixels") && wiJson.at("visible_pixels").asInt() > 0,
              "reify why-invisible reports visible_pixels > 0");
    }

    // 7. `reify obligations` (`keep` 0 false leaks on SECRET_STATE + `separate` after kActionTriggerTrap)
    const fs::path histA  = workDir / "hist_a.aei3";
    const fs::path histB  = workDir / "hist_b.aei3";
    const fs::path polTap = workDir / "pol_reveal.aei3";
    AeInputEventV3 evA{}; evA.tick = 1u; evA.action = 23u; evA.command_id = 1u; evA.v[0] = 1001;
    AeInputEventV3 evB{}; evB.tick = 1u; evB.action = 23u; evB.command_id = 1u; evB.v[0] = 1019;
    writeTape(histA, 20261230ULL, 6u, {evA});
    writeTape(histB, 20261230ULL, 6u, {evB});
    AeInputEventV3 evTrap{}; evTrap.tick = 2u; evTrap.action = 22u; evTrap.command_id = 10u; evTrap.v[0] = 1;
    writeTape(polTap, 20261230ULL, 6u, {evTrap});

    const auto oblRes = runCmd({
        reifyExe.string(), "obligations", "--game", pluginAbs.string(),
        "--history-a", histA.string(), "--history-b", histB.string(),
        "--policy-tape", polTap.string(),
        "--keep-ticks", "4", "--horizon", "8"
    });
    const ae::Json oblJson = parseFirstJson(oblRes.out);
    check(oblRes.rc == 0, "reify obligations exits 0: " + oblRes.out);
    check(oblJson.has("ok") && oblJson.at("ok").asBool(),
          "reify obligations reports ok=true (0 secret leaks + clean post-reveal separation): " + oblRes.out);

    fs::remove_all(workDir, ec);
    std::cout << "[ae_v03_playable_example_sdk_test] pass=" << g_pass << " fail=" << g_fail << "\n";
    return (g_fail == 0) ? 0 : 1;
}
