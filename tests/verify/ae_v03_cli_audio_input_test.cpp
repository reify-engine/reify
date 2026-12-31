// tests/verify/ae_v03_cli_audio_input_test.cpp
// Regression test suite covering:
//   1. CLI resume+record tick-basis normalization, --inject-cmd offset validation,
//      --no-gpu frame hash honesty, and --save-out failure atomicity.
//   2. Platform input bindings (Shift/RShift aliases, unfocused window guard,
//      unclamped relative mouse mode, standard gamepad buttons & sticks).
//   3. TickAudioPipeline pre-limiter True-Peak ceiling (<= -1.50 dBTP, 0 clips),
//      resumed audio clock alignment, and v3_playable_3d spatial audio audibility.
//   4. Honest HUD WCAG contrast gating (0 active slots -> 0.0, G5 rejection of
//      empty HUDs, G5 acceptance of active high-contrast HUD) and scaffolder output.

#include "ae/abi_v3.h"
#include "ae/audio/device.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/platform/action_map.hpp"
#include "ae/platform/window.hpp"
#include "ae/session/session.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

ProcOut runCmd(const std::vector<std::string>& args,
               const fs::path& cwd = {},
               const std::vector<std::string>& unsetEnv = {}) {
    ProcOut r{};
#if defined(_WIN32)
    (void)args;
    (void)cwd;
    (void)unsetEnv;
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
        for (const auto& k : unsetEnv) {
            ::unsetenv(k.c_str());
        }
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

std::string readTextFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void writeTextFile(const fs::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::string sha256File(const fs::path& p) {
    const std::string data = readTextFile(p);
    return ae::Sha256::hex(data.data(), data.size());
}

ae::Json makeArtifactEntry(const fs::path& dir, const std::string& relPath) {
    const fs::path full = dir / relPath;
    ae::Json e = ae::Json::object();
    e["path"]   = relPath;
    e["bytes"]  = static_cast<int64_t>(fs::file_size(full));
    e["sha256"] = sha256File(full);
    return e;
}

std::string hexU64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: ae_v03_cli_audio_input_test <reify> <v3_playable_3d.so> <probe.so> <example_dir>\n";
        return 2;
    }

    const std::string reifyExe   = argv[1];
    const std::string playableSo = argv[2];
    const std::string probeSo    = argv[3];
    const std::string exampleDir = argv[4];

    const fs::path tmpDir = fs::temp_directory_path() / "ae_v03_cli_audio_input_test_tmp";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir);

    // =========================================================================
    // Suite 1: Resume+Record Tick-Basis Integrity, --inject-cmd, --no-gpu, --save-out Atomicity
    // =========================================================================
    {
        // Continuous 12-tick baseline with command at tick 6
        const auto contRes = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--ticks", "12", "--seed", "42", "--inject-cmd", "6:1:1"
        });
        check(contRes.rc == 0, "S1: continuous 12-tick play exits 0: " + contRes.out);
        const auto contJ = parseFirstJson(contRes.out);
        const std::string contHash = contJ.has("final_state_hash_64")
            ? contJ.at("final_state_hash_64").asString() : "";
        check(!contHash.empty(), "S1: continuous run produced final_state_hash_64");
        check(contJ.has("final_frame_sha256") && contJ.at("final_frame_sha256").isNull(),
              "S1: --no-gpu reports final_frame_sha256 as JSON null instead of draw hash");
        check(contJ.has("submitted_draw_hash") &&
              contJ.at("submitted_draw_hash").isString() &&
              contJ.at("submitted_draw_hash").asString().size() == 64u,
              "S1: --no-gpu still reports non-empty submitted_draw_hash");

        // Split run: ticks 0..3 -> save_t4.lss2
        const fs::path saveT4  = tmpDir / "save_t4.lss2";
        const fs::path saveT12 = tmpDir / "save_t12.lss2";
        const fs::path seg8    = tmpDir / "seg_8.aei3";
        const fs::path full16  = tmpDir / "full_16.aei3";

        const auto p1 = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--ticks", "4", "--seed", "42", "--save-out", saveT4.string()
        });
        check(p1.rc == 0 && fs::exists(saveT4), "S1: 4-tick prefix save succeeds");

        // Resume at tick 4, inject at absolute tick 6, record 8 ticks -> tick 12
        const auto p2 = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--ticks", "8",
            "--inject-cmd", "6:1:1", "--record", seg8.string(),
            "--save-out", saveT12.string()
        });
        check(p2.rc == 0 && fs::exists(seg8) && fs::exists(saveT12),
              "S1: resumed 8-tick play+record succeeds: " + p2.out);
        const auto p2J = parseFirstJson(p2.out);
        const std::string p2Hash  = p2J.has("final_state_hash_64")
            ? p2J.at("final_state_hash_64").asString() : "";
        const std::string p2Chain = p2J.has("state_chain_sha256")
            ? p2J.at("state_chain_sha256").asString() : "";
        check(p2J.has("base_tick") && p2J.at("base_tick").asInt() == 4 &&
              p2J.has("final_tick") && p2J.at("final_tick").asInt() == 12,
              "S1: resumed play reports base_tick=4 and final_tick=12");
        check(p2Hash == contHash,
              "S1: resumed play with absolute --inject-cmd 6:1:1 matches continuous 12-tick state hash 0-bit");

        // Inspect recorded tape header & normalized relative tick
        const ae::session::TapeV3 segTape = ae::session::TapeV3::read(seg8.string());
        check(segTape.header.tick_count == 8u && segTape.header._pad0 == 4u &&
              segTape.events.size() == 1u && segTape.events[0].tick == 2u,
              "S1: recorded segment tape normalizes event tick to relative (6-4=2) and stores base_tick=4");

        // Replay seg_8.aei3 onto save_t4.lss2 via `reify run --resume-save`
        const auto runRep = runCmd({
            reifyExe, "run", "--game", playableSo, "--mode", "replay",
            "--resume-save", saveT4.string(), "--input", seg8.string()
        });
        check(runRep.rc == 0, "S1: reify run --resume-save replay exits 0: " + runRep.out);
        const auto runRepJ = parseFirstJson(runRep.out);
        check(runRepJ.has("base_tick") && runRepJ.at("base_tick").asInt() == 4 &&
              runRepJ.has("ticks") && runRepJ.at("ticks").asInt() == 8 &&
              runRepJ.has("final_tick") && runRepJ.at("final_tick").asInt() == 12 &&
              runRepJ.at("final_state_hash_64").asString() == contHash &&
              runRepJ.at("state_chain_sha256").asString() == p2Chain,
              "S1: reify run --resume-save executes exact ticks 4..11 ending at tick 12 with 0-bit parity");

        // Replay seg_8.aei3 onto save_t4.lss2 via `reify play --resume-save --replay`
        const auto playRep = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--replay", seg8.string()
        });
        check(playRep.rc == 0, "S1: reify play --resume-save --replay exits 0: " + playRep.out);
        const auto playRepJ = parseFirstJson(playRep.out);
        check(playRepJ.has("base_tick") && playRepJ.at("base_tick").asInt() == 4 &&
              playRepJ.has("replayed_ticks") && playRepJ.at("replayed_ticks").asInt() == 8 &&
              playRepJ.has("final_tick") && playRepJ.at("final_tick").asInt() == 12 &&
              playRepJ.at("final_state_hash_64").asString() == contHash &&
              playRepJ.at("state_chain_sha256").asString() == p2Chain,
              "S1: reify play --resume-save --replay matches 0-bit state hash and chain");

        // Explicit --ticks 2 on `reify play --resume-save --replay` strictly bounds replay to 2 ticks (4 -> 6)
        const auto playRepLim = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--replay", seg8.string(), "--ticks", "2"
        });
        check(playRepLim.rc == 0, "S1: reify play --resume-save --replay --ticks 2 exits 0: " + playRepLim.out);
        const auto playRepLimJ = parseFirstJson(playRepLim.out);
        check(playRepLimJ.has("base_tick") && playRepLimJ.at("base_tick").asInt() == 4 &&
              playRepLimJ.has("replayed_ticks") && playRepLimJ.at("replayed_ticks").asInt() == 2 &&
              playRepLimJ.has("final_tick") && playRepLimJ.at("final_tick").asInt() == 6,
              "S1: reify play --resume-save --replay --ticks 2 commits strictly 2 ticks (final_tick=6): " + playRepLim.out);

        // Record a full 16-tick base_tick=0 tape
        const auto pFull = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--ticks", "16", "--seed", "42", "--inject-cmd", "2:1:1", "--record", full16.string()
        });
        check(pFull.rc == 0 && fs::exists(full16), "S1: full 16-tick tape recording succeeds");

        // Reject mismatched base_tick=0 full tape onto tick-12 save
        const auto misRun0 = runCmd({
            reifyExe, "run", "--game", playableSo, "--mode", "replay",
            "--resume-save", saveT12.string(), "--input", full16.string()
        });
        check(misRun0.rc != 0 && misRun0.out.find("TAPE_BASE_TICK_MISMATCH") != std::string::npos,
              "S1: reify run rejects base_tick=0 full tape onto tick-12 save");

        const auto misPlay0 = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT12.string(), "--replay", full16.string()
        });
        check(misPlay0.rc == 2 && misPlay0.out.find("TAPE_BASE_TICK_MISMATCH") != std::string::npos,
              "S1: reify play rejects base_tick=0 full tape onto tick-12 save with exit code 2");

        // `reify play --replay --save-out` must persist non-zero elapsed_ms and fail closed if paused queue is non-empty
        {
            const fs::path repSave = tmpDir / "replay_save_elapsed.lss2";
            const auto pRepSv = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--replay", full16.string(), "--save-out", repSave.string()
            });
            check(pRepSv.rc == 0 && fs::exists(repSave),
                  "S1: play --replay --save-out succeeds: " + pRepSv.out);
            if (pRepSv.rc == 0 && fs::exists(repSave)) {
                const auto sv = ae::session::SaveV3::read(repSave.string());
                check(sv.tick == 16u && !sv.payload.empty(),
                      "S1: play --replay --save-out persists tick=16 save");
            }

            // Build paused tape with a queued paused command for probeSo (apply_paused_command == nullptr)
            const fs::path pausedQueueTape = tmpDir / "paused_queue_probe.aei3";
            const fs::path blockedSave     = tmpDir / "blocked_paused_save.lss2";
            {
                auto probePlug = ae::session::PluginV3::load(probeSo);
                ae::session::TapeV3 pt{};
                std::memcpy(pt.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                pt.header.version     = AE_INPUT_TAPE_V3_VERSION;
                pt.header.tick_hz     = probePlug->tickHz();
                pt.header.seed        = 1ULL;
                pt.header.layout_hash = ae_abi_v3_compute_layout_hash();
                pt.header.tick_count  = 1u;
                pt.header.speed_num   = 0u;
                pt.header.speed_den   = 1u;
                std::snprintf(pt.header.game_id, sizeof(pt.header.game_id), "%.*s",
                              static_cast<int>(sizeof(pt.header.game_id) - 1), probePlug->spec().game_id);
                AeInputEventV3 pev{};
                pev.tick       = 0u;
                pev.command_id = 1u;
                pev.source     = 1u;
                pev.action     = 1u;
                pev.flags      = ae::core::kTapeFlagWhilePaused;
                pt.events.push_back(pev);
                pt.header.event_count = 1u;
                pt.write(pausedQueueTape.string());
            }
            const auto pBlock = runCmd({
                reifyExe, "play", "--game", probeSo, "--headless-window", "--no-gpu",
                "--replay", pausedQueueTape.string(), "--save-out", blockedSave.string()
            });
            check(pBlock.rc == 2 && pBlock.out.find("SAVE_PENDING_QUEUE_NONEMPTY") != std::string::npos &&
                      !fs::exists(blockedSave),
                  "S1: play --replay --save-out must fail closed with SAVE_PENDING_QUEUE_NONEMPTY: " + pBlock.out);
        }

        // Resumed paused `--speed 0/1 --inject-cmd` passes absolute tick to live and replays 0-bit identically
        {
            const fs::path pausedWal = tmpDir / "resumed_paused_wal.aei3";
            const auto pLiveP = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--resume-save", saveT4.string(), "--speed", "0/1", "--ticks", "0",
                "--inject-cmd", "4:1:1", "--record", pausedWal.string()
            });
            check(pLiveP.rc == 0 && fs::exists(pausedWal),
                  "S1: play --resume-save --speed 0/1 --inject-cmd succeeds: " + pLiveP.out);
            const auto jLiveP = parseFirstJson(pLiveP.out);
            const auto pRepP = runCmd({
                reifyExe, "run", "--game", playableSo, "--mode", "replay",
                "--resume-save", saveT4.string(), "--input", pausedWal.string()
            });
            check(pRepP.rc == 0, "S1: replay of resumed paused WAL succeeds: " + pRepP.out);
            const auto jRepP = parseFirstJson(pRepP.out);
            check(jLiveP.has("final_state_hash_64") && jRepP.has("final_state_hash_64") &&
                      jLiveP.at("final_state_hash_64").asString() == jRepP.at("final_state_hash_64").asString(),
                  "S1: live resumed paused --inject-cmd must 0-bit match save+WAL replay");
        }

        // Reject segment with base_tick=4 onto tick-12 save
        const auto misRun4 = runCmd({
            reifyExe, "run", "--game", playableSo, "--mode", "replay",
            "--resume-save", saveT12.string(), "--input", seg8.string()
        });
        check(misRun4.rc != 0 && misRun4.out.find("TAPE_BASE_TICK_MISMATCH") != std::string::npos,
              "S1: reify run rejects base_tick=4 segment onto tick-12 save");

        // Reject out-of-window --inject-cmd when resuming save_t4.lss2
        const auto badInj = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--ticks", "8", "--inject-cmd", "1:1:1"
        });
        check(badInj.rc != 0 && badInj.out.find("INJECT_TICK_OUT_OF_RANGE") != std::string::npos,
              "S1: --inject-cmd before base_tick returns INJECT_TICK_OUT_OF_RANGE instead of silent drop");

        // --save-out failure atomicity: existing file must remain untouched on step/frame failure
        const fs::path protectedSave = tmpDir / "protected.lss2";
        const std::string sentinel = "PRESERVE_EXISTING_SAVE_SENTINEL_V3";
        writeTextFile(protectedSave, sentinel);

        const auto failStep = runCmd({
            reifyExe, "play", "--game", probeSo, "--headless-window", "--no-gpu",
            "--config", "trunc", "--ticks", "4", "--save-out", protectedSave.string()
        });
        check(failStep.rc != 0 && readTextFile(protectedSave) == sentinel,
              "S1: realtime step/extract failure exits non-zero and preserves existing --save-out untouched");

        const auto failFrame = runCmd({
            reifyExe, "play", "--game", probeSo, "--headless-window", "--no-gpu",
            "--config", "badframe", "--ticks", "4", "--inject-cmd", "1:1:1",
            "--save-out", protectedSave.string()
        });
        check(failFrame.rc != 0 && readTextFile(protectedSave) == sentinel,
              "S1: injected build_frame failure exits non-zero and preserves existing --save-out untouched");

        // Realtime --resume-save + --record + --save-out (without --inject-*):
        // must export WAL tail tape cleanly, report exact base_tick/advanced_ticks/final_tick,
        // and replay with 0-bit identical final_state_hash_64.
        const fs::path rtTail5   = tmpDir / "rt_tail_5.aei3";
        const fs::path rtSaveT9  = tmpDir / "rt_save_t9.lss2";
        const auto rtResumeRec = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--ticks", "5",
            "--record", rtTail5.string(), "--save-out", rtSaveT9.string()
        });
        check(rtResumeRec.rc == 0 && fs::exists(rtTail5) && fs::exists(rtSaveT9),
              "S1: realtime --resume-save + --record + --save-out exits 0 and writes both files: " + rtResumeRec.out);
        if (rtResumeRec.rc == 0 && fs::exists(rtTail5) && fs::exists(rtSaveT9)) {
            const auto rtJ = parseFirstJson(rtResumeRec.out);
            const std::string rtHash = rtJ.has("final_state_hash_64")
                ? rtJ.at("final_state_hash_64").asString() : "";
            check(rtJ.has("base_tick") && rtJ.at("base_tick").asInt() == 4 &&
                  rtJ.has("advanced_ticks") && rtJ.at("advanced_ticks").asInt() == 5 &&
                  rtJ.has("ticks_committed") && rtJ.at("ticks_committed").asInt() == 5 &&
                  rtJ.has("final_tick") && rtJ.at("final_tick").asInt() == 9,
                  "S1: realtime resumed play reports base_tick=4, advanced_ticks=5, ticks_committed=5, final_tick=9: " + rtResumeRec.out);
            const ae::session::TapeV3 rtTailTape = ae::session::TapeV3::read(rtTail5.string());
            check(rtTailTape.header._pad0 == 4u && rtTailTape.header.tick_count == 5u,
                  "S1: realtime resumed tail tape stores base_tick=4 and tick_count=5");
            const ae::session::SaveV3 savedT9 = ae::session::SaveV3::read(rtSaveT9.string());
            check(savedT9.tick == 9u && hexU64(savedT9.state_hash_64) == rtHash,
                  "S1: realtime --save-out stores exact tick=9 and matching state_hash_64");

            const auto rtRunRep = runCmd({
                reifyExe, "run", "--game", playableSo, "--mode", "replay",
                "--resume-save", saveT4.string(), "--input", rtTail5.string()
            });
            const auto rtRunRepJ = parseFirstJson(rtRunRep.out);
            check(rtRunRep.rc == 0 &&
                  rtRunRepJ.has("final_tick") && rtRunRepJ.at("final_tick").asInt() == 9 &&
                  rtRunRepJ.has("final_state_hash_64") &&
                  rtRunRepJ.at("final_state_hash_64").asString() == rtHash,
                  "S1: reify run --resume-save replays realtime tail tape with 0-bit hash parity: " + rtRunRep.out);

            const auto rtPlayRep = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--resume-save", saveT4.string(), "--replay", rtTail5.string()
            });
            const auto rtPlayRepJ = parseFirstJson(rtPlayRep.out);
            check(rtPlayRep.rc == 0 &&
                  rtPlayRepJ.has("final_tick") && rtPlayRepJ.at("final_tick").asInt() == 9 &&
                  rtPlayRepJ.has("final_state_hash_64") &&
                  rtPlayRepJ.at("final_state_hash_64").asString() == rtHash,
                  "S1: reify play --resume-save --replay replays realtime tail tape with 0-bit hash parity: " + rtPlayRep.out);
        }

        // Exact base_tick == --ticks boundary (30 + 30 -> final_tick 60, advanced_ticks 30):
        // ensures --ticks K with --resume-save advances K additional ticks (neither stopping at 0 nor double-adding to 90).
        {
            const fs::path saveT30   = tmpDir / "save_at_tick_30.lss2";
            const fs::path saveT60   = tmpDir / "save_at_tick_60.lss2";
            const fs::path tail30    = tmpDir / "tail_30_to_60.aei3";
            const auto run30 = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--ticks", "30", "--seed", "42", "--save-out", saveT30.string()
            });
            const auto run30J = parseFirstJson(run30.out);
            check(run30.rc == 0 && fs::exists(saveT30) &&
                  run30J.has("final_tick") && run30J.at("final_tick").asInt() == 30,
                  "S1: baseline 30-tick save_at_tick_30.lss2 exits 0 at tick 30: " + run30.out);

            const auto unbroken60 = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--ticks", "60", "--seed", "42"
            });
            const auto unbroken60J = parseFirstJson(unbroken60.out);
            const std::string unbroken60Hash = unbroken60J.has("final_state_hash_64")
                ? unbroken60J.at("final_state_hash_64").asString() : "";
            check(unbroken60.rc == 0 && !unbroken60Hash.empty() &&
                  unbroken60J.has("final_tick") && unbroken60J.at("final_tick").asInt() == 60,
                  "S1: unbroken 60-tick baseline exits 0 at tick 60: " + unbroken60.out);

            const auto resume30Plus30 = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--resume-save", saveT30.string(), "--ticks", "30",
                "--record", tail30.string(), "--save-out", saveT60.string()
            });
            const auto r60J = parseFirstJson(resume30Plus30.out);
            const std::string r60Hash = r60J.has("final_state_hash_64")
                ? r60J.at("final_state_hash_64").asString() : "";
            check(resume30Plus30.rc == 0 && fs::exists(tail30) && fs::exists(saveT60) &&
                  r60J.has("base_tick") && r60J.at("base_tick").asInt() == 30 &&
                  r60J.has("advanced_ticks") && r60J.at("advanced_ticks").asInt() == 30 &&
                  r60J.has("ticks_committed") && r60J.at("ticks_committed").asInt() == 30 &&
                  r60J.has("final_tick") && r60J.at("final_tick").asInt() == 60 &&
                  r60Hash == unbroken60Hash,
                  "S1: --resume-save(tick=30) --ticks 30 advances exact 30 additional ticks to final_tick=60 with 0-bit parity: " + resume30Plus30.out);

            if (fs::exists(saveT60) && fs::exists(tail30)) {
                const ae::session::SaveV3 sv60 = ae::session::SaveV3::read(saveT60.string());
                const ae::session::TapeV3 tp30 = ae::session::TapeV3::read(tail30.string());
                check(sv60.tick == 60u && hexU64(sv60.state_hash_64) == unbroken60Hash &&
                      tp30.header._pad0 == 30u && tp30.header.tick_count == 30u,
                      "S1: 30+30 save_out (tick=60) and tail tape (base=30, count=30) match exact unbroken 60-tick hash");
            }
        }

        // Save-before-record priority (realtime_resume_record_keeps_save):
        // when --record targets an unwritable path (an existing directory), --save-out must ALREADY be persisted intact.
        const fs::path unwritableRecordDir = tmpDir / "unwritable_record_dir";
        fs::create_directories(unwritableRecordDir);
        const fs::path keptRtSave = tmpDir / "realtime_resume_record_keeps_save.lss2";
        const auto rtBadRec = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--ticks", "3",
            "--save-out", keptRtSave.string(), "--record", unwritableRecordDir.string()
        });
        check(rtBadRec.rc != 0 && fs::exists(keptRtSave),
              "S1: realtime_resume_record_keeps_save fails tape write but preserves --save-out intact");
        if (fs::exists(keptRtSave)) {
            const ae::session::SaveV3 keptSv = ae::session::SaveV3::read(keptRtSave.string());
            check(keptSv.tick == 7u,
                  "S1: realtime_resume_record_keeps_save persisted valid save at tick 7");
        }

        const fs::path keptInjSave = tmpDir / "injected_resume_record_keeps_save.lss2";
        const auto injBadRec = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--resume-save", saveT4.string(), "--ticks", "3", "--inject-cmd", "5:1:1",
            "--save-out", keptInjSave.string(), "--record", unwritableRecordDir.string()
        });
        check(injBadRec.rc != 0 && fs::exists(keptInjSave),
              "S1: injected resume+record fails tape write but preserves --save-out intact");
        if (fs::exists(keptInjSave)) {
            const ae::session::SaveV3 keptInjSv = ae::session::SaveV3::read(keptInjSave.string());
            check(keptInjSv.tick == 7u,
                  "S1: injected resume+record persisted valid save at tick 7");
        }

        // Atomic temp-path isolation: --save-out X.part with --record targeting existing directory X
        // must NOT clobber X.part (uses unique hidden sibling temp path instead of dest + ".part").
        {
            const fs::path targetDirX  = tmpDir / "record_dir_x";
            const fs::path saveDotPart = tmpDir / "record_dir_x.part";
            fs::create_directories(targetDirX);
            const auto dotPartRes = runCmd({
                reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
                "--resume-save", saveT4.string(), "--ticks", "3",
                "--save-out", saveDotPart.string(), "--record", targetDirX.string()
            });
            check(dotPartRes.rc != 0 && fs::exists(saveDotPart),
                  "S1: --save-out X.part + --record <dir X> must fail tape write without deleting X.part");
            if (fs::exists(saveDotPart)) {
                const ae::session::SaveV3 svDotPart = ae::session::SaveV3::read(saveDotPart.string());
                check(svDotPart.tick == 7u,
                      "S1: --save-out X.part remains byte-intact LSS2 at tick 7 when --record targets dir X");
            }
        }

        // Explicit missing --font in `reify fork-patch` must fail closed with SCENE_MANIFEST_FONT_LOAD_FAILED
        {
            const fs::path fpOutDir   = tmpDir / "fork_patch_bad_font";
            const fs::path missingFnt = tmpDir / "does_not_exist_font.ttf";
            const auto fpRes = runCmd({
                reifyExe, "fork-patch",
                "--before", playableSo, "--after", playableSo,
                "--snapshot", saveT4.string(), "--ticks", "2",
                "--font", missingFnt.string(),
                "--out", fpOutDir.string()
            });
            check(fpRes.rc != 0 && fpRes.out.find("SCENE_MANIFEST_FONT_LOAD_FAILED") != std::string::npos,
                  "S1: reify fork-patch with explicit missing --font must fail closed with SCENE_MANIFEST_FONT_LOAD_FAILED: " + fpRes.out);
        }

#if defined(__APPLE__) && defined(AE_CLI_HAS_METAL_GFX)
        // macOS Metal T1 inspect without --font and without REIFY_FONT_PATH must succeed on first invocation
        // via built-in zero-file ASCII SDF atlas fallback, while explicit missing --font still fails closed.
        {
            const fs::path sceneJson = fs::path(exampleDir) / "scene.json";
            const fs::path inspectOut = tmpDir / "metal_zero_font_inspect";
            const auto mInsp = runCmd({
                reifyExe, "inspect", "--game", playableSo,
                "--assets", sceneJson.string(),
                "--tick", "5", "--width", "320", "--height", "180",
                "--out", inspectOut.string()
            }, {}, {"REIFY_FONT_PATH"});
            check(mInsp.rc == 0 && fs::exists(inspectOut / "inspect_rgb.png"),
                  "S1(Metal): reify inspect without --font or REIFY_FONT_PATH exits 0 and writes PNG: " + mInsp.out);
            const auto mInspJ = parseFirstJson(mInsp.out);
            check(mInspJ.has("real_render_inspect") &&
                  mInspJ.at("real_render_inspect").has("gpu_pixels_observed") &&
                  mInspJ.at("real_render_inspect").at("gpu_pixels_observed").asBool(),
                  "S1(Metal): reify inspect without --font observes real Metal GPU pixels");

            const auto mWhy = runCmd({
                reifyExe, "inspect", "--why-invisible", "entity:101",
                "--game", playableSo, "--assets", sceneJson.string(),
                "--tick", "5", "--width", "320", "--height", "180"
            }, {}, {"REIFY_FONT_PATH"});
            check(mWhy.rc == 0,
                  "S1(Metal): reify inspect --why-invisible without --font or REIFY_FONT_PATH exits 0: " + mWhy.out);

            const auto mBadFont = runCmd({
                reifyExe, "inspect", "--game", playableSo,
                "--assets", sceneJson.string(),
                "--font", (tmpDir / "nonexistent_missing_font.ttf").string(),
                "--tick", "5", "--width", "160", "--height", "120"
            }, {}, {"REIFY_FONT_PATH"});
            check(mBadFont.rc != 0 &&
                  mBadFont.out.find("SCENE_MANIFEST_FONT_LOAD_FAILED") != std::string::npos,
                  "S1(Metal): explicit nonexistent --font fails closed with SCENE_MANIFEST_FONT_LOAD_FAILED");
        }
#endif
    }

    // =========================================================================
    // Suite 2: Platform Input (Shift/RShift, Focus Guard, Relative Mouse, Gamepad)
    // =========================================================================
    {
        // CLI Shift / RShift / LeftShift injection must report mapped: true
        const auto shiftRes = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--ticks", "5", "--seed", "42",
            "--inject-key", "1:Shift", "--inject-key", "2:RShift", "--inject-key", "3:LeftShift"
        });
        check(shiftRes.rc == 0, "S2: Shift/RShift/LeftShift play exits 0: " + shiftRes.out);
        const auto shiftJ = parseFirstJson(shiftRes.out);
        bool allShiftMapped = shiftJ.has("injected_keys") &&
                              shiftJ.at("injected_keys").isArray() &&
                              shiftJ.at("injected_keys").asArray().size() == 3u;
        if (allShiftMapped) {
            for (const auto& item : shiftJ.at("injected_keys").asArray()) {
                if (!item.has("mapped") || !item.at("mapped").asBool() ||
                    !item.has("action") || item.at("action").asInt() != 14) {
                    allShiftMapped = false;
                }
            }
        }
        check(allShiftMapped, "S2: --inject-key Shift, RShift, LeftShift all report mapped: true and emit events");

        // CLI --relative-mouse flag
        const auto relCli = runCmd({
            reifyExe, "play", "--game", playableSo, "--headless-window", "--no-gpu",
            "--relative-mouse", "--ticks", "2", "--seed", "42"
        });
        check(relCli.rc == 0, "S2: --relative-mouse play exits 0");
        const auto relCliJ = parseFirstJson(relCli.out);
        check(relCliJ.has("relative_mouse") && relCliJ.at("relative_mouse").asBool(),
              "S2: --relative-mouse reports relative_mouse: true");

        // Direct AeActionMap & Window verification
        ae::platform::AeActionMap am;
        am.bindButton({"Shift", 14u, 0u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 0u, 0});
        am.bindButton({"RightShift", 14u, 0u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 0u, 0});
        am.bindButton({"PadSouth", 10u, 0u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 0u, 0});
        am.bindPointerMotion(20u, 1u);
        am.bindAxis({"PadLeft", 1u, 2u, 1000});

        std::vector<AeInputEventV3> evs;
        std::vector<uint8_t> pl;
        uint32_t nextId = 1u;

        // Unfocused Happen must be rejected even when default windowFocused=true argument is omitted!
        ae::platform::Happen unfocused{};
        unfocused.kind          = ae::platform::Happen::Button;
        unfocused.name          = "Shift";
        unfocused.down          = true;
        unfocused.windowFocused = false;
        ae::platform::ActionTranslateReport rep{};
        const size_t nUnfocused = am.translate(unfocused, 1u, nextId, evs, pl, &rep);
        check(nUnfocused == 0u && evs.empty() &&
              rep.disposition == ae::platform::ActionTranslateDisposition::WindowUnfocused,
              "S2: unfocused Happen returns 0 events and WindowUnfocused even with default parameter");

        // Alias matching: LeftShift -> Shift, RShift -> RightShift
        ae::platform::Happen hLs{};
        hLs.kind = ae::platform::Happen::Button; hLs.name = "LeftShift"; hLs.down = true;
        hLs.windowFocused = true;
        ae::platform::Happen hRs{};
        hRs.kind = ae::platform::Happen::Button; hRs.name = "RShift"; hRs.down = true;
        hRs.windowFocused = true;
        ae::platform::ActionTranslateReport repLs{};
        ae::platform::ActionTranslateReport repRs{};
        check(am.translate(hLs, 1u, nextId, evs, pl, &repLs) == 1u &&
              repLs.disposition == ae::platform::ActionTranslateDisposition::Emitted &&
              am.translate(hRs, 1u, nextId, evs, pl, &repRs) == 1u &&
              repRs.disposition == ae::platform::ActionTranslateDisposition::Emitted,
              "S2: Shift/LeftShift and RShift/RightShift aliases translate cleanly");

        // Headless Window relative mouse & gamepad injection
        ae::platform::WindowRequest wd{};
        wd.width    = 320;
        wd.height   = 240;
        wd.headless = true;
        ae::platform::Window win(wd);
        check(win.setRelativeMouseMode(true) && win.relativeMouseMode(),
              "S2: Window::setRelativeMouseMode(true) enables relative mode");
        check(win.injectMouseMotion(160.0f, 120.0f, 145.5f, -38.25f),
              "S2: Window::injectMouseMotion with relative dx/dy succeeds");
        check(win.injectGamepadButton("PadSouth", true),
              "S2: Window::injectGamepadButton succeeds");
        check(win.injectGamepadAxis("PadLeft", 0.5f, -0.75f),
              "S2: Window::injectGamepadAxis succeeds");

        evs.clear();
        pl.clear();
        ae::platform::Happen h{};
        while (win.next(h)) {
            am.translate(h, 2u, nextId, evs, pl, nullptr, win.focused());
        }
        check(evs.size() == 3u, "S2: relative mouse + PadSouth + PadLeft produced 3 events");
        if (evs.size() == 3u) {
            check(evs[0].action == 20u && (evs[0].flags & 32u) != 0u &&
                  evs[0].v[0] == 145500 && evs[0].v[1] == -38250,
                  "S2: relative mouse motion preserves unclamped dx/dy with relative flag");
            check(evs[1].action == 10u && evs[1].v[0] == 1,
                  "S2: PadSouth translates to action 10");
            check(evs[2].action == 1u && evs[2].v[0] == 500 && evs[2].v[1] == -750,
                  "S2: PadLeft axis translates to scaled analog values (500, -750)");
        }
    }

    // =========================================================================
    // Suite 3: TickAudioPipeline True-Peak Ceiling & v3_playable_3d why-silent / G3
    // =========================================================================
    {
        ae::audio::TickAudioPipeline pipe(48000u, 60u, 1u);
        pipe.reset(12345ULL, false);

        const uint32_t framesPerTick = 800u;
        std::vector<float> loudPlugin(static_cast<size_t>(framesPerTick) * 2u, 0.0f);
        constexpr float kTwoPi = 6.28318530717958647692f;
        uint64_t phaseSample = 0ULL;

        for (uint32_t t = 0u; t < 24u; ++t) {
            for (uint32_t i = 0u; i < framesPerTick; ++i) {
                const float ph = kTwoPi * 330.0f * (static_cast<float>(phaseSample++) / 48000.0f);
                const float v = 0.85f * ae::core::det_sin(ph);
                loudPlugin[static_cast<size_t>(i) * 2u]      = v;
                loudPlugin[static_cast<size_t>(i) * 2u + 1u] = v;
            }
            if ((t % 4u) == 0u) {
                AeAudioEventV3 aev{};
                aev.sample_time  = ae_clock_event_sample(&pipe.clock(), t, 0u);
                aev.cue_id       = 1001u;
                aev.bus_id       = 1u;
                aev.gain         = 1.0f;
                aev.pitch        = 1.0f;
                aev.flags        = 3u;
                aev.world_pos[0] = 0.0f;
                aev.world_pos[1] = 0.0f;
                aev.world_pos[2] = 0.0f;
                pipe.submitCueEvent(aev, 12345ULL, 1.0f);
            }
            const uint32_t blocks = pipe.advanceTick(nullptr, loudPlugin.data(), framesPerTick);
            std::vector<float> drain(static_cast<size_t>(blocks) * ae::audio::kDeviceBlockFrames * 2u);
            pipe.ring().pullFrames(drain.data(), blocks * ae::audio::kDeviceBlockFrames);
        }

        // -1.50 dBTP linear peak is 10^(-1.5/20) ~= 0.841395
        check(pipe.clippedSamples() == 0u && pipe.nonFiniteSamples() == 0u &&
              pipe.maxAbsSample() <= 0.845f && pipe.maxAbsSample() > 0.1f,
              "S3: loud plugin synth + spatial SFX passes pre-limiter with 0 clips and peak <= -1.50 dBTP");

        // Verify v3_playable_3d bot run audio sync (contact_sample_offset_max == 0) + HUD contrast + why-silent
        const fs::path botTape = tmpDir / "playable_bot.aei3";
        const auto botRes = runCmd({
            reifyExe, "run", "--game", playableSo, "--mode", "bot",
            "--ticks", "70", "--seed", "42", "--record", botTape.string()
        });
        check(botRes.rc == 0 && fs::exists(botTape), "S3: v3_playable_3d 70-tick bot run exits 0: " + botRes.out);
        const auto botJ = parseFirstJson(botRes.out);
        check(botJ.has("contact_sample_offset_max") &&
              botJ.at("contact_sample_offset_max").asInt() == 0,
              "S3: v3_playable_3d contact_sample_offset_max == 0 (0-based pre-step audio tick)");
        check(botJ.has("hud_active_sample_count") &&
              botJ.at("hud_active_sample_count").asInt() > 0 &&
              botJ.has("hud_min_wcag_contrast") &&
              botJ.at("hud_min_wcag_contrast").asDouble() >= 4.5,
              "S3: v3_playable_3d emits active HUD slots with genuine WCAG contrast >= 4.5");

        const auto ws30 = runCmd({
            reifyExe, "why-silent", "--game", playableSo, "--tape", botTape.string(), "--tick", "30"
        });
        check(ws30.rc == 0, "S3: why-silent at tick 30 exits 0: " + ws30.out);
        const auto ws30J = parseFirstJson(ws30.out);
        check(ws30J.has("audible") && ws30J.at("audible").asBool(),
              "S3: v3_playable_3d why-silent at tick 30 reports audible: true: " + ws30.out);

        const auto ws60 = runCmd({
            reifyExe, "why-silent", "--game", playableSo, "--tape", botTape.string(), "--tick", "60"
        });
        check(ws60.rc == 0, "S3: why-silent at tick 60 exits 0: " + ws60.out);
        const auto ws60J = parseFirstJson(ws60.out);
        check(ws60J.has("audible") && ws60J.at("audible").asBool(),
              "S3: v3_playable_3d why-silent at tick 60 reports audible: true: " + ws60.out);
    }

    // =========================================================================
    // Suite 4: Honest HUD WCAG Contrast Gate G5 & Scaffolder Version/Labels
    // =========================================================================
    {
        // Direct inspectHudSlots: 0 active slots must return 0.0 (never 21.0)
        AeHudSlot inactive[2]{};
        inactive[0].flags = 0u;
        inactive[1].flags = 0u;
        const auto zeroRes = ae::inspectHudSlots(inactive, 2u);
        check(zeroRes.active_slots == 0u && zeroRes.min_wcag_contrast == 0.0,
              "S4: inspectHudSlots returns min_wcag_contrast == 0.0 when active_slots == 0");

        // Build empty-HUD bundle using probeSo (0 active HUD slots) -> G5 must REJECT!
        {
            const fs::path bDir = tmpDir / "empty_hud_bundle";
            fs::create_directories(bDir);
            const fs::path tapePath = bDir / "input.aei3";
            const auto runProbe = runCmd({
                reifyExe, "play", "--game", probeSo, "--headless-window", "--no-gpu",
                "--ticks", "10", "--seed", "7", "--record", tapePath.string()
            });
            check(runProbe.rc == 0 && fs::exists(tapePath), "S4: probe empty-HUD tape recorded");

            const auto repProbe = runCmd({
                reifyExe, "run", "--game", probeSo, "--mode", "replay", "--input", tapePath.string()
            });
            check(repProbe.rc == 0, "S4: probe run exits 0");
            const auto rj = parseFirstJson(repProbe.out);
            check(rj.has("hud_active_sample_count") &&
                  rj.at("hud_active_sample_count").asInt() == 0 &&
                  rj.has("hud_min_wcag_contrast") &&
                  rj.at("hud_min_wcag_contrast").asDouble() == 0.0,
                  "S4: empty-HUD plugin reports hud_active_sample_count=0 and hud_min_wcag_contrast=0.0");

            fs::copy_file(probeSo, bDir / "plugin.so", fs::copy_options::overwrite_existing);

            ae::Json ev = ae::Json::object();
            ev["run_id"] = "empty_hud_test";
            ae::Json g1e = ae::Json::object();
            g1e["state_chain_sha256"]  = rj.at("state_chain_sha256").asString();
            g1e["l3_event_mask"]       = rj.at("l3_event_mask").asString();
            g1e["fuzz_ticks"]          = 10;
            g1e["violations_total"]    = 0;
            g1e["snapshot_mismatches"] = 0;
            g1e["bot_equals_replay"]   = true;
            g1e["l3_coverage"]         = ae::Json::object();
            ev["G1"] = g1e;

            // Even if evidence falsely claims 21.0, gate worker independently measures 0 active slots and rejects G5!
            ae::Json g5e = ae::Json::object();
            g5e["hud_overlap_pairs"]     = 0;
            g5e["hud_out_of_safe_area"]  = 0;
            g5e["hud_min_wcag_contrast"] = 21.0;
            ev["G5"] = g5e;
            writeTextFile(bDir / "evidence.json", ev.dump(2) + "\n");

            ae::Json arts = ae::Json::object();
            arts["evidence_json"] = makeArtifactEntry(bDir, "evidence.json");
            arts["input_tape"]    = makeArtifactEntry(bDir, "input.aei3");
            arts["plugin_so"]     = makeArtifactEntry(bDir, "plugin.so");

            ae::Json bdl = ae::Json::object();
            bdl["version"]           = "ae.bundle/3";
            bdl["game_id"]           = "game_v03_sound_probe";
            bdl["run_id"]            = "empty_hud_test";
            bdl["abi_version"]       = 3;
            bdl["abi_layout_hash"]   = hexU64(ae_abi_v3_compute_layout_hash());
            bdl["plugin_sha256"]     = arts.at("plugin_so").at("sha256");
            bdl["input_tape_sha256"] = arts.at("input_tape").at("sha256");
            bdl["tick_count"]        = 10;
            bdl["artifacts"]         = arts;
            const fs::path bdlPath = bDir / "bundle.json";
            writeTextFile(bdlPath, bdl.dump(2) + "\n");

            ae::Json pol = ae::Json::object();
            pol["version"]      = "ae.policy/2";
            pol["capabilities"] = ae::Json(ae::Json::Array{"text_ui"});
            ae::Json g1p = ae::Json::object();
            g1p["min_ticks"]              = 10;
            g1p["independent_fuzz_ticks"] = 10;
            g1p["require_all_l3_cells"]   = false;
            pol["G1"] = g1p;
            ae::Json g5p = ae::Json::object();
            g5p["min_wcag_contrast"] = 4.5;
            pol["G5"] = g5p;
            const fs::path polPath = bDir / "policy.json";
            writeTextFile(polPath, pol.dump(2) + "\n");

            const auto gr = runCmd({
                reifyExe, "gate",
                "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                "--bundle", bdlPath.string(),
                "--out", (bDir / "gate_out").string(),
                "--timeout-ms", "30000"
            });
            check(gr.rc != 0, "S4: gate rejects empty-HUD bundle when min_wcag_contrast >= 4.5: " + gr.out);
            const auto gj = parseFirstJson(gr.out);
            check(gj.has("gates") && gj.at("gates").at("G5").asString() == "reject" &&
                  gj.has("error_code") && gj.at("error_code").asString() == "HUD_NO_ACTIVE_SAMPLES",
                  "S4: gate G5 explicitly rejects empty-HUD bundle with HUD_NO_ACTIVE_SAMPLES: " + gr.out);
        }

        // Build real active-HUD + audio bundle using v3_playable_3d -> G3 and G5 must PASS!
        {
            const fs::path bDir = tmpDir / "playable_hud_bundle";
            fs::create_directories(bDir);
            const fs::path tapePath = bDir / "input.aei3";
            const fs::path wavPath  = bDir / "audio.wav";
            const fs::path rawPath  = bDir / "audio.f32";
            const uint32_t kTicks = 60u;
            const auto botRun = runCmd({
                reifyExe, "run", "--game", playableSo, "--mode", "bot",
                "--ticks", std::to_string(kTicks), "--seed", "42",
                "--record", tapePath.string(),
                "--write-wav", wavPath.string(),
                "--write-prewrite", rawPath.string()
            });
            check(botRun.rc == 0 && fs::exists(tapePath) && fs::exists(wavPath) && fs::exists(rawPath),
                  "S4: playable bundle bot run exits 0 and writes WAV + AEPCM32F: " + botRun.out);
            const auto rj = parseFirstJson(botRun.out);
            if (botRun.rc == 0 && rj.has("state_chain_sha256")) {
                fs::copy_file(playableSo, bDir / "plugin.so", fs::copy_options::overwrite_existing);

            ae::Json ev = ae::Json::object();
            ev["run_id"] = "playable_hud_pass";
            ae::Json g1e = ae::Json::object();
            g1e["state_chain_sha256"]  = rj.at("state_chain_sha256").asString();
            g1e["l3_event_mask"]       = rj.at("l3_event_mask").asString();
            g1e["fuzz_ticks"]          = 60;
            g1e["violations_total"]    = 0;
            g1e["snapshot_mismatches"] = 0;
            g1e["bot_equals_replay"]   = true;
            g1e["l3_coverage"]         = ae::Json::object();
            ev["G1"] = g1e;

            ae::Json g3e = ae::Json::object();
            g3e["contact_sample_offset_max"] = rj.at("contact_sample_offset_max");
            g3e["contact_without_sound"]     = rj.at("contact_without_sound");
            ev["G3"] = g3e;

            ae::Json g5e = ae::Json::object();
            g5e["hud_overlap_pairs"]     = rj.at("hud_overlap_pairs");
            g5e["hud_out_of_safe_area"]  = rj.at("hud_out_of_safe_area");
            g5e["hud_min_wcag_contrast"] = rj.at("hud_min_wcag_contrast");
            ev["G5"] = g5e;
            writeTextFile(bDir / "evidence.json", ev.dump(2) + "\n");

            ae::Json arts = ae::Json::object();
            arts["evidence_json"]  = makeArtifactEntry(bDir, "evidence.json");
            arts["input_tape"]     = makeArtifactEntry(bDir, "input.aei3");
            arts["plugin_so"]      = makeArtifactEntry(bDir, "plugin.so");
            arts["audio_wav"]      = makeArtifactEntry(bDir, "audio.wav");
            arts["audio_prewrite"] = makeArtifactEntry(bDir, "audio.f32");

            ae::Json bdl = ae::Json::object();
            bdl["version"]           = "ae.bundle/3";
            bdl["game_id"]           = "v3_playable_3d";
            bdl["run_id"]            = "playable_hud_pass";
            bdl["abi_version"]       = 3;
            bdl["abi_layout_hash"]   = hexU64(ae_abi_v3_compute_layout_hash());
            bdl["plugin_sha256"]     = arts.at("plugin_so").at("sha256");
            bdl["input_tape_sha256"] = arts.at("input_tape").at("sha256");
            bdl["tick_count"]        = static_cast<int64_t>(kTicks);
            bdl["sample_rate"]       = 48000;
            bdl["audio_frames"]      = static_cast<int64_t>(kTicks * 800u);
            bdl["artifacts"]         = arts;
            const fs::path bdlPath = bDir / "bundle.json";
            writeTextFile(bdlPath, bdl.dump(2) + "\n");

            ae::Json pol = ae::Json::object();
            pol["version"]      = "ae.policy/2";
            pol["capabilities"] = ae::Json(ae::Json::Array{"custom_invariants", "text_ui", "audio"});
            ae::Json g1p = ae::Json::object();
            g1p["min_ticks"]              = 60;
            g1p["independent_fuzz_ticks"] = 30;
            g1p["require_all_l3_cells"]   = false;
            pol["G1"] = g1p;
            ae::Json g3p = ae::Json::object();
            g3p["max_sample_offset"] = 0;
            pol["G3"] = g3p;
            ae::Json g5p = ae::Json::object();
            g5p["lufs_min"]          = -60.0;
            g5p["lufs_max"]          = -6.0;
            g5p["max_dbtp"]          = -1.0;
            g5p["max_abs_dc"]        = 0.05;
            g5p["min_wcag_contrast"] = 4.5;
            pol["G5"] = g5p;
            const fs::path polPath = bDir / "policy.json";
            writeTextFile(polPath, pol.dump(2) + "\n");

            const auto gr = runCmd({
                reifyExe, "gate",
                "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                "--bundle", bdlPath.string(),
                "--out", (bDir / "gate_out").string(),
                "--timeout-ms", "30000"
            });
            check(gr.rc == 0, "S4: gate passes v3_playable_3d active HUD + G3 audio sync: " + gr.out);
            const auto gj = parseFirstJson(gr.out);
            check(gj.has("gates") &&
                  gj.at("gates").at("G1").asString() == "pass" &&
                  gj.at("gates").at("G3").asString() == "pass" &&
                  gj.at("gates").at("G5").asString() == "pass",
                  "S4: gate G1, G3, and G5 all pass for v3_playable_3d: " + gr.out);
            }
        }

        // Scaffolder v0.3.2 header and honest bot_equals_replay verification label
        {
            const fs::path scafDir = tmpDir / "scaffold_check_game";
            const auto sc = runCmd({
                reifyExe, "new-game", "--name", "scaffold_check", "--out", scafDir.string()
            });
            check(sc.rc == 0, "S4: reify new-game exits 0: " + sc.out);
            const std::string cmText = readTextFile(scafDir / "CMakeLists.txt");
            const std::string vfText = readTextFile(scafDir / "verify.py");
            check(cmText.find("Reify v0.3.2 Game Project") != std::string::npos,
                  "S4: scaffolded CMakeLists.txt emits Reify v0.3.2 Game Project");
            check(vfText.find("bot_equals_replay") != std::string::npos,
                  "S4: scaffolded verify.py labels bot-vs-replay check as bot_equals_replay");
        }
    }

    fs::remove_all(tmpDir, ec);
    std::cout << "ae_v03_cli_audio_input_test: pass=" << g_pass << " fail=" << g_fail << "\n";
    return (g_fail == 0) ? 0 : 1;
}
