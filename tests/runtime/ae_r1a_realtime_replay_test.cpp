// tests/runtime/ae_r1a_realtime_replay_test.cpp — Track R1-A Comprehensive Real-Time Runtime Test Suite.
// Verifies:
//   1. Two-input branch causality proof (rule state, entities, Hangul UI text, 48kHz audio PCM first diff).
//   2. Real-time SessionV3 (0x PAUSED -> 2 paused cmds [1 ACCEPTED + 1 REJECTED] -> 1x -> 4x -> 2x)
//      with lateMs amend() vs headless replayTapeV3() 0-bit match.
//   3. tail.log WAL abnormal crash recovery (recoverV3 + corrupt last.ses -> start.ses fallback).
//   4. ae::platform (SDL3 dummy window) + AeActionMap + ae::ui direct wiring:
//      focus-lost held key release, resize, Korean IME compose/commit/backspace & shortcut suppression,
//      pointer click hit-test, Tab focus traversal, and ABI v3 build_frame 2D draw command bridge.
//   5. End-to-end `reify play --game <plugin> --headless-window --record / --replay` 0-bit verification.

#include "ae/platform/action_map.hpp"
#include "ae/platform/ui_bridge.hpp"
#include "ae/platform/window.hpp"
#include "ae/session/session.hpp"
#include "ae/ui/frame_bridge.hpp"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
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

struct CliExecResult {
    int         exitCode = -1;
    std::string stdoutText;
};

#if !defined(_WIN32)
CliExecResult runBinary(const std::vector<std::string>& argv) {
    CliExecResult res{};
    int pipefd[2];
    if (::pipe(pipefd) != 0) return res;
    pid_t pid = ::fork();
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execv(argv[0].c_str(), cargs.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        res.stdoutText.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exitCode = WEXITSTATUS(status);
    return res;
}
#endif

std::string extractJsonString(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\": \"";
    const size_t pos = json.find(pat);
    if (pos == std::string::npos) return {};
    const size_t start = pos + pat.size();
    const size_t end = json.find('"', start);
    if (end == std::string::npos) return {};
    return json.substr(start, end - start);
}

ae::session::TapeV3 makeBranchTape(const ae::session::PluginV3& plugin,
                                   uint64_t seed,
                                   uint64_t cfgHash,
                                   uint64_t packHash,
                                   uint64_t totalTicks,
                                   uint64_t divergeTick,
                                   uint32_t branchAction) {
    ae::session::TapeV3 tape{};
    std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    tape.header.version           = AE_INPUT_TAPE_V3_VERSION;
    tape.header.tick_hz           = plugin.tickHz();
    tape.header.seed              = seed;
    tape.header.layout_hash       = ae_abi_v3_compute_layout_hash();
    tape.header.config_xxh3_64    = cfgHash;
    tape.header.data_pack_xxh3_64 = packHash;
    tape.header.tick_count        = static_cast<uint32_t>(totalTicks);
    tape.header.speed_num         = 1u;
    tape.header.speed_den         = 1u;
    std::snprintf(tape.header.game_id, sizeof(tape.header.game_id), "%s", plugin.spec().game_id);

    // Identical prefix events before divergeTick
    AeInputEventV3 pre{};
    pre.tick       = 3u;
    pre.source     = 0u;
    pre.command_id = 1u;
    pre.action     = 1u;
    tape.events.push_back(pre);

    // Diverging real gameplay action at divergeTick
    AeInputEventV3 div{};
    div.tick       = divergeTick;
    div.source     = 0u;
    div.command_id = 2u;
    div.action     = branchAction;
    tape.events.push_back(div);

    tape.header.event_count   = static_cast<uint32_t>(tape.events.size());
    tape.header.payload_bytes = 0u;
    return tape;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: ae_r1a_realtime_replay_test <libgame_r1a_runtime.so> [reify_cli]\n");
        return 2;
    }

    const std::string pluginPath = argv[1];
    const std::string reifyPath  = (argc >= 3) ? argv[2] : "";

    const fs::path tmpRoot = fs::temp_directory_path() / ("ae_r1a_test_" + std::to_string(ae::session::nowNs()));
    std::error_code ec;
    fs::create_directories(tmpRoot, ec);

    auto plugin = ae::session::PluginV3::load(pluginPath);
    const std::vector<uint8_t> cfgBytes  = {'c', 'f', 'g', '_', 'r', '1', 'a', '_', 'v', '1'};
    const std::vector<uint8_t> packBytes = {'p', 'a', 'c', 'k', '_', 'r', '1', 'a', '_', 'v', '1'};
    const uint64_t seed = 20261227ULL;

    // Derive config/data_pack hashes via a short StepperV3 instance
    uint64_t cfgHash = 0;
    uint64_t packHash = 0;
    {
        ae::session::StepperV3 probe(plugin, seed, cfgBytes, packBytes);
        cfgHash  = probe.configHash();
        packHash = probe.dataPackHash();
    }

    // =========================================================================
    // TEST 1: Two-Input Branch Causality Proof (State, Entity, Hangul UI, Audio PCM)
    // =========================================================================
    const uint64_t kDivergeTick = 10u;
    const auto tapeA = makeBranchTape(*plugin, seed, cfgHash, packHash, 24u, kDivergeTick, 1u);
    const auto tapeB = makeBranchTape(*plugin, seed, cfgHash, packHash, 24u, kDivergeTick, 2u);

    const auto branchRes = ae::session::proveBranchCausality(plugin, tapeA, tapeB, kDivergeTick, cfgBytes, packBytes);
    EXPECT(branchRes.ok);
    EXPECT(branchRes.prefixBitExact);
    EXPECT(branchRes.firstStateDiffTick == static_cast<int64_t>(kDivergeTick));
    EXPECT(branchRes.firstEntityDiffTick == static_cast<int64_t>(kDivergeTick));
    EXPECT(branchRes.firstUiTextDiffTick == static_cast<int64_t>(kDivergeTick));
    EXPECT(branchRes.firstAudioDiffTick == static_cast<int64_t>(kDivergeTick));
    EXPECT(branchRes.uiTextA != branchRes.uiTextB);
    EXPECT(branchRes.uiTextA.find("전진") != std::string::npos);
    EXPECT(branchRes.uiTextB.find("측면이동") != std::string::npos);

    // Negative causality check: identical tapes must NOT spuriously diverge
    const auto identicalRes = ae::session::proveBranchCausality(plugin, tapeA, tapeA, kDivergeTick, cfgBytes, packBytes);
    EXPECT(!identicalRes.ok);
    EXPECT(identicalRes.prefixBitExact);
    EXPECT(identicalRes.firstStateDiffTick == -1);

    // =========================================================================
    // TEST 2A: Deterministic StepperV3 amend() 0-bit equivalence proof
    // =========================================================================
    {
        ae::session::StepperV3 sAmend(plugin, seed, cfgBytes, packBytes);
        ae::session::StepperV3 sClean(plugin, seed, cfgBytes, packBytes);

        AeInputEventV3 e1{}; e1.command_id = 10u; e1.action = 1u;
        AeInputEventV3 e2{}; e2.command_id = 11u; e2.action = 2u;
        const AeHostSpeedV3 spd1 = ae_host_speed_v3_make(1u, 1u);

        sAmend.begin({e1}, {}, spd1);
        sAmend.amend({e2}, {}, spd1);
        const auto stepA = sAmend.commit();

        sClean.begin({e1, e2}, {}, spd1);
        const auto stepC = sClean.commit();

        EXPECT(stepA.revision == 1);
        EXPECT(sAmend.amendedFrames() == 1u);
        EXPECT(stepA.summary.state_hash_64 == stepC.summary.state_hash_64);
        EXPECT(stepA.commandResults.size() == stepC.commandResults.size());
        EXPECT(stepA.audioPcm == stepC.audioPcm);
    }

    // =========================================================================
    // TEST 2B: Real-Time SessionV3 (0x -> 2 paused cmds -> 1x -> 4x -> 2x) vs Headless Replay 0-bit
    // =========================================================================
    const fs::path rtDir = tmpRoot / "rt_session";
    const fs::path tapePath = tmpRoot / "rt_session.aei3";

    ae::session::SessionRequestV3 req{};
    req.plugin        = plugin;
    req.seed          = seed;
    req.configBytes   = cfgBytes;
    req.dataPackBytes = packBytes;
    req.recordDir     = rtDir.string();
    req.lateMs        = 8;
    req.maxSteps      = 40u;
    req.initialSpeed  = ae_host_speed_v3_make(0u, 1u); // Start at 0x PAUSED

    auto sess = ae::session::SessionV3::open(req);
    sess->start();

    // Give thread a moment to settle into Paused
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT(sess->phase() == ae::session::Phase::Paused);

    // Issue 2 paused commands while 0x PAUSED: 1 ACCEPTED + 1 REJECTED
    {
        AeInputEventV3 pAcc{};
        pAcc.source     = 0u;
        pAcc.command_id = 101u;
        pAcc.action     = 1u; // ACCEPTED
        sess->pushInput(pAcc);

        AeInputEventV3 pRej{};
        pRej.source     = 0u;
        pRej.command_id = 102u;
        pRej.action     = 99u; // REJECTED (403)
        sess->pushInput(pRej);
    }

    // Resume at 1x, inject inputs spaced inside tick windows to trigger lateMs amend()
    sess->setSpeed(1u, 1u);
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    {
        AeInputEventV3 ev{};
        ev.source     = 0u;
        ev.command_id = 201u;
        ev.action     = 1u;
        sess->pushInput(ev);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    {
        AeInputEventV3 ev{};
        ev.source     = 0u;
        ev.command_id = 202u;
        ev.action     = 2u;
        sess->pushInput(ev);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(35));

    // Switch to 4x speed and send UTF-8 Hangul payload command
    sess->setSpeed(4u, 1u);
    {
        const std::string hangulPayload = "실시간배속입력";
        AeInputEventV3 ev{};
        ev.source     = 0u;
        ev.command_id = 301u;
        ev.action     = 5u;
        sess->pushInput(ev, std::vector<uint8_t>(hangulPayload.begin(), hangulPayload.end()));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(35));

    // Switch to 2x speed and finish remaining ticks
    sess->setSpeed(2u, 1u);
    EXPECT(sess->wait(5000.0));
    EXPECT(sess->phase() == ae::session::Phase::Stopped || sess->phase() == ae::session::Phase::Ended);

    const auto rtDigest = sess->digest();
    const auto rtStats  = sess->stats();
    sess->writeTape(tapePath.string());

    // Headless replay of the exact .aei3 tape written by SessionV3
    const auto loadedTape = ae::session::TapeV3::read(tapePath.string());
    const auto replayRes  = ae::session::replayTapeV3(plugin, loadedTape, cfgBytes, packBytes, true);

    EXPECT(rtDigest.ticksCommitted == 40u);
    EXPECT(replayRes.ticksExecuted == 40u);
    EXPECT(rtDigest.finalStateHash == replayRes.finalStateHash);
    EXPECT(rtDigest.stateChainSha256 == replayRes.stateChainSha256);
    EXPECT(rtDigest.commandResultsSha256 == replayRes.commandResultsSha256);
    EXPECT(rtDigest.audioEventsSha256 == replayRes.audioEventsSha256);
    EXPECT(rtDigest.referencePcmSha256 == replayRes.referencePcmSha256);
    EXPECT(rtDigest.acceptedCommands == replayRes.acceptedCommands);
    EXPECT(rtDigest.rejectedCommands == replayRes.rejectedCommands);
    EXPECT(rtDigest.acceptedCommands >= 4u);
    EXPECT(rtDigest.rejectedCommands >= 1u);
    EXPECT(rtStats.pausedCommands == 2u);

    // =========================================================================
    // TEST 3: tail.log WAL Abnormal Crash Recovery (recoverV3)
    // =========================================================================
    const fs::path crashDir = tmpRoot / "crash_wal";
    uint64_t expectedCrashTick12Hash = 0;
    {
        ae::session::StepperV3 st(plugin, seed, cfgBytes, packBytes);
        const auto startSave = st.save();
        ae::session::RecorderV3 rec(crashDir.string(), "realtime", *plugin, startSave, startSave.state_hash_64);
        const AeHostSpeedV3 spd1 = ae_host_speed_v3_make(1u, 1u);

        for (uint64_t t = 0; t < 12u; ++t) {
            std::vector<AeInputEventV3> evs;
            if (t == 2u || t == 8u) {
                AeInputEventV3 ev{};
                ev.command_id = static_cast<uint32_t>(500u + t);
                ev.action     = (t == 2u) ? 1u : 2u;
                evs.push_back(ev);
            }
            if (!evs.empty()) rec.recordInputs(t, evs, {}, false);
            st.begin(evs, {}, spd1);
            const auto committed = st.commit();
            rec.recordStep(committed);
            if (t == 5u) {
                rec.keepSave(st.save());
                std::this_thread::sleep_for(std::chrono::milliseconds(15)); // let background writer persist last.ses
            }
            expectedCrashTick12Hash = committed.summary.state_hash_64;
        }
        // Simulate abrupt crash without calling rec.end()!
        rec.abortForCrashTest();
    }

    const auto rec1 = ae::session::recoverV3(crashDir.string(), plugin, cfgBytes, packBytes);
    EXPECT(!rec1.closed);
    EXPECT(rec1.baseUsed == "last.ses");
    EXPECT(rec1.save.tick == 12u);
    EXPECT(rec1.save.state_hash_64 == expectedCrashTick12Hash);

    // Now corrupt last.ses and verify automatic fallback to start.ses + full WAL replay
    {
        std::ofstream corrupt((crashDir / "last.ses").string(), std::ios::binary | std::ios::trunc);
        const char junk[] = "CORRUPTED_SAVE_PAYLOAD";
        corrupt.write(junk, sizeof(junk));
    }
    const auto rec2 = ae::session::recoverV3(crashDir.string(), plugin, cfgBytes, packBytes);
    EXPECT(!rec2.closed);
    EXPECT(rec2.baseUsed == "start.ses");
    EXPECT(!rec2.corruptReason.empty());
    EXPECT(rec2.save.tick == 12u);
    EXPECT(rec2.save.state_hash_64 == expectedCrashTick12Hash);

    // =========================================================================
    // TEST 4: ae::platform (SDL3 dummy) + AeActionMap + ae::ui Direct Wiring
    // =========================================================================
    std::string uiDrawListSha;
    {
        ae::platform::WindowRequest wreq{};
        wreq.title    = "R1A-Headless";
        wreq.width    = 1280;
        wreq.height   = 720;
        wreq.headless = true;
        ae::platform::Window win(wreq);

        // Build deterministic FontAtlas (fallback glyphs covering ASCII + Hangul sample)
        ae::ui::FontAtlas atlas;
        std::vector<uint32_t> cps;
        for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) cps.push_back(c);
        // Add Hangul codepoints used in HUD
        const uint32_t hangulCps[] = {0xD55C, 0xAE00, 0xC0C1, 0xD0DC, 0xBAA8, 0xB4DC, 0xC804, 0xC9C4};
        for (uint32_t c : hangulCps) cps.push_back(c);
        ae::ui::FontAtlasConfig fcfg{};
        fcfg.atlas_width  = 512u;
        fcfg.atlas_height = 512u;
        fcfg.em_size_px   = 24.0f;
        atlas.build_fallback_only(cps, fcfg);

        // Build UI tree with 2 focusable/clickable buttons
        ae::ui::UiTree tree;
        {
            ae::ui::UiNode root{};
            root.id          = 1u;
            root.parent_id   = 0u;
            root.dir         = ae::ui::LayoutDir::ROW;
            root.width_mode  = ae::ui::SizeMode::FIXED;
            root.height_mode = ae::ui::SizeMode::FIXED;
            root.width       = 1280.0f;
            root.height      = 720.0f;
            root.padding     = ae::ui::EdgeInsets::all(20.0f);
            root.gap         = 20.0f;
            tree.add_node(root);

            ae::ui::UiNode btn1{};
            btn1.id          = 10u;
            btn1.parent_id   = 1u;
            btn1.tab_index   = 1;
            btn1.width_mode  = ae::ui::SizeMode::FIXED;
            btn1.height_mode = ae::ui::SizeMode::FIXED;
            btn1.width       = 200.0f;
            btn1.height      = 60.0f;
            btn1.clickable   = true;
            btn1.focusable   = true;
            btn1.bg_rgba8    = ae::ui::rgba8_pack(40, 80, 140, 255);
            btn1.text_utf8   = "한글버튼1";
            tree.add_node(btn1);

            ae::ui::UiNode btn2{};
            btn2.id          = 20u;
            btn2.parent_id   = 1u;
            btn2.tab_index   = 2;
            btn2.width_mode  = ae::ui::SizeMode::FIXED;
            btn2.height_mode = ae::ui::SizeMode::FIXED;
            btn2.width       = 200.0f;
            btn2.height      = 60.0f;
            btn2.clickable   = true;
            btn2.focusable   = true;
            btn2.bg_rgba8    = ae::ui::rgba8_pack(50, 90, 150, 255);
            btn2.text_utf8   = "한글버튼2";
            tree.add_node(btn2);
        }
        const auto layout = tree.solve_and_build(atlas, 1280u, 720u, 1.0f);

        ae::platform::PlatformUiBridgeState bridgeState{};
        ae::ui::UiInputState uiState;
        ae::ui::ImeTextBuffer imeBuf;
        ae::ui::ActionMapper uiActions;
        uiActions.bind({1u, ae::ui::InputDevice::KEYBOARD, static_cast<uint32_t>(ae::ui::KeyCode::KEY_W), ae::ui::AE_MOD_NONE});
        uiActions.bind({2u, ae::ui::InputDevice::KEYBOARD, static_cast<uint32_t>(ae::ui::KeyCode::SPACE), ae::ui::AE_MOD_NONE});

        ae::platform::AeActionMap actionMap;
        actionMap.bindButton({"W", 1u, 0u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false});
        actionMap.bindButton({"Space", 2u, 0u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false});
        actionMap.bindTextCommit(5u, 0u);

        std::vector<ae::ui::UiEvent> uiEvents;
        std::vector<ae::ui::AeUiActionEvent> actEvents;
        std::vector<AeInputEventV3> v3Inputs;
        std::vector<uint8_t> v3Payload;
        uint32_t nextCmdId = 1u;

        auto drainAll = [&]() {
            ae::platform::Happen h{};
            while (win.next(h)) {
                ae::platform::dispatchHappenToUi(h, layout, bridgeState, uiState, imeBuf, uiActions, uiEvents, actEvents);
                actionMap.translate(h, 0u, nextCmdId, v3Inputs, v3Payload);
            }
        };

        // 4a. Focus-lost synthetic release of all held keys
        EXPECT(win.injectKey("W", true));
        EXPECT(win.injectKey("Space", true));
        drainAll();
        EXPECT(win.heldButtons().size() == 2u);
        EXPECT(uiActions.is_action_active(1u));
        EXPECT(uiActions.is_action_active(2u));

        EXPECT(win.injectFocusLost());
        drainAll();
        EXPECT(win.heldButtons().empty());
        EXPECT(uiActions.active_physical_count() == 0u);
        EXPECT(!uiActions.is_action_active(1u));
        EXPECT(!uiActions.is_action_active(2u));

        EXPECT(win.injectFocusGained());
        drainAll();
        EXPECT(win.focused());

        // 4b. Resize event propagation
        EXPECT(win.injectResize(1600, 900));
        drainAll();
        EXPECT(bridgeState.viewportW == 1600u);
        EXPECT(bridgeState.viewportH == 900u);

        // Restore logical viewport to match solved 1280x720 layout for click hit-test
        EXPECT(win.injectResize(1280, 720));
        drainAll();
        EXPECT(bridgeState.viewportW == 1280u);
        EXPECT(bridgeState.viewportH == 720u);

        // 4c. Korean IME composition, commit, backspace & game shortcut guard
        win.startTextInput(20, 100, 300, 40, 0);
        EXPECT(win.textInputActive());
        const size_t beforeImeCount = v3Inputs.size();
        EXPECT(win.injectKey("W", true));
        drainAll();
        // While IME is active, pressing "W" MUST NOT fire game shortcut in AeActionMap or ActionMapper
        EXPECT(v3Inputs.size() == beforeImeCount);
        EXPECT(!uiActions.is_action_active(1u));
        EXPECT(win.injectKey("W", false));
        drainAll();

        EXPECT(win.injectTextEditing("ㅎ", 0, 1));
        drainAll();
        EXPECT(imeBuf.is_composing());
        EXPECT(imeBuf.composition() == "ㅎ");

        EXPECT(win.injectTextEditing("하", 0, 1));
        drainAll();
        EXPECT(imeBuf.composition() == "하");

        EXPECT(win.injectTextInput("한글"));
        drainAll();
        EXPECT(!imeBuf.is_composing());
        EXPECT(imeBuf.committed() == "한글");
        // Verify AeActionMap text commit emitted action 5 with UTF-8 payload
        EXPECT(!v3Inputs.empty() && v3Inputs.back().action == 5u && v3Inputs.back().payload_len == 6u);

        EXPECT(win.injectKey("Backspace", true));
        EXPECT(win.injectKey("Backspace", false));
        drainAll();
        EXPECT(imeBuf.committed() == "한");

        win.stopTextInput();
        EXPECT(!win.textInputActive());

        // 4d. Pointer hover + click hit-test + Tab focus movement
        uiEvents.clear();
        const auto* n10 = layout.find_node(10u);
        EXPECT(n10 != nullptr);
        const float cx = n10 ? (n10->rect_px.x + n10->rect_px.w * 0.5f) : 100.0f;
        const float cy = n10 ? (n10->rect_px.y + n10->rect_px.h * 0.5f) : 45.0f;

        EXPECT(win.injectMouseMotion(cx, cy));
        EXPECT(win.injectMouseButton("MouseLeft", true, cx, cy));
        EXPECT(win.injectMouseButton("MouseLeft", false, cx, cy));
        drainAll();

        bool sawHover = false, sawDown = false, sawClick = false;
        for (const auto& ue : uiEvents) {
            if (ue.kind == ae::ui::UiEventKind::HOVER_ENTER && ue.node_id == 10u) sawHover = true;
            if (ue.kind == ae::ui::UiEventKind::POINTER_DOWN && ue.node_id == 10u) sawDown = true;
            if (ue.kind == ae::ui::UiEventKind::CLICK && ue.node_id == 10u) sawClick = true;
        }
        EXPECT(sawHover);
        EXPECT(sawDown);
        EXPECT(sawClick);
        EXPECT(uiState.focused_node() == 10u);

        // Tab moves focus deterministically from node 10 -> node 20
        EXPECT(win.injectKey("Tab", true));
        EXPECT(win.injectKey("Tab", false));
        drainAll();
        EXPECT(uiState.focused_node() == 20u);

        // 4e. ABI v3 build_frame -> UiFrameRecorderBridge 2D draw command bridge
        ae::session::StepperV3 st(plugin, seed, cfgBytes, packBytes);
        AeInputEventV3 stepEv{}; stepEv.command_id = 1u; stepEv.action = 1u;
        st.begin({stepEv}, {}, ae_host_speed_v3_make(1u, 1u));
        (void)st.commit();

        ae::ui::UiFrameRecorderBridge frameBridge;
        frameBridge.reset(1280u, 720u, 1.0f, &atlas);
        const AeFrameRecorderV3 v3Rec = frameBridge.makeV3Recorder();
        EXPECT(st.buildFrame(0.5, &v3Rec, &frameBridge) == AE_V3_OK);
        EXPECT(ae::ui::emitLayoutToV3Recorder(tree, layout, &v3Rec, &frameBridge) == AE_V3_OK);

        const auto& recFrame = frameBridge.frame();
        EXPECT(recFrame.has_camera);
        EXPECT(recFrame.instances_3d.size() == 4u);
        EXPECT(!recFrame.rects_2d.empty());
        EXPECT(!recFrame.texts_2d.empty());
        EXPECT(recFrame.texts_2d[0].utf8.find("전진") != std::string::npos);
        EXPECT(!recFrame.audio_events.empty() && recFrame.audio_events[0].cause_event_id != 0u);
        EXPECT(!recFrame.draw_list.commands.empty());
        uiDrawListSha = recFrame.draw_list.compute_sha256();
        EXPECT(uiDrawListSha.size() == 64u);
    }

    // =========================================================================
    // TEST 5: End-to-End `reify play --record / --replay` CLI Verification
    // =========================================================================
    std::string cliPlayStateSha;
    std::string cliReplayStateSha;
    std::string cliPlayPcmSha;
    std::string cliReplayPcmSha;
#if !defined(_WIN32)
    if (!reifyPath.empty() && fs::exists(reifyPath)) {
        const fs::path cliTape = tmpRoot / "cli_play.aei3";
        const auto playRun = runBinary({
            reifyPath, "play",
            "--game", pluginPath,
            "--headless-window",
            "--ticks", "20",
            "--seed", "20261227",
            "--record", cliTape.string()
        });
        EXPECT(playRun.exitCode == 0);
        EXPECT(playRun.stdoutText.find("\"reify-play/v1\"") != std::string::npos);
        cliPlayStateSha = extractJsonString(playRun.stdoutText, "state_chain_sha256");
        cliPlayPcmSha   = extractJsonString(playRun.stdoutText, "reference_pcm_sha256");

        const auto replayRun = runBinary({
            reifyPath, "play",
            "--game", pluginPath,
            "--headless-window",
            "--replay", cliTape.string()
        });
        EXPECT(replayRun.exitCode == 0);
        EXPECT(replayRun.stdoutText.find("\"reify-play/v1\"") != std::string::npos);
        cliReplayStateSha = extractJsonString(replayRun.stdoutText, "state_chain_sha256");
        cliReplayPcmSha   = extractJsonString(replayRun.stdoutText, "reference_pcm_sha256");

        EXPECT(cliPlayStateSha.size() == 64u);
        EXPECT(cliPlayStateSha == cliReplayStateSha);
        EXPECT(cliPlayPcmSha.size() == 64u);
        EXPECT(cliPlayPcmSha == cliReplayPcmSha);

        // TEST 5B: Repeatable `--inject-key '<tick>:<key>'` CLI branch causality + 0-bit replay
        const fs::path tapeInjA = tmpRoot / "cli_inject_A.aei3";
        const fs::path tapeInjD = tmpRoot / "cli_inject_D.aei3";
        const auto injARun = runBinary({
            reifyPath, "play",
            "--game", pluginPath,
            "--headless-window",
            "--ticks", "24",
            "--seed", "20261227",
            "--inject-key", "8:A",
            "--record", tapeInjA.string()
        });
        EXPECT(injARun.exitCode == 0);
        EXPECT(injARun.stdoutText.find("\"platform_window_injected\"") != std::string::npos);
        EXPECT(injARun.stdoutText.find("\"command_accepted\": 2") != std::string::npos);

        const auto injAReplay = runBinary({
            reifyPath, "play",
            "--game", pluginPath,
            "--headless-window",
            "--replay", tapeInjA.string()
        });
        EXPECT(injAReplay.exitCode == 0);
        EXPECT(extractJsonString(injARun.stdoutText, "state_chain_sha256") ==
               extractJsonString(injAReplay.stdoutText, "state_chain_sha256"));
        EXPECT(extractJsonString(injARun.stdoutText, "command_results_sha256") ==
               extractJsonString(injAReplay.stdoutText, "command_results_sha256"));
        EXPECT(extractJsonString(injARun.stdoutText, "audio_events_sha256") ==
               extractJsonString(injAReplay.stdoutText, "audio_events_sha256"));
        EXPECT(extractJsonString(injARun.stdoutText, "reference_pcm_sha256") ==
               extractJsonString(injAReplay.stdoutText, "reference_pcm_sha256"));
        EXPECT(extractJsonString(injARun.stdoutText, "audio_ring_pcm_sha256") ==
               extractJsonString(injAReplay.stdoutText, "audio_ring_pcm_sha256"));

        const auto injDRun = runBinary({
            reifyPath, "play",
            "--game", pluginPath,
            "--headless-window",
            "--ticks", "24",
            "--seed", "20261227",
            "--inject-key", "8:D",
            "--record", tapeInjD.string()
        });
        EXPECT(injDRun.exitCode == 0);
        EXPECT(injDRun.stdoutText.find("\"command_accepted\": 2") != std::string::npos);
        EXPECT(extractJsonString(injARun.stdoutText, "state_chain_sha256") !=
               extractJsonString(injDRun.stdoutText, "state_chain_sha256"));
        EXPECT(extractJsonString(injARun.stdoutText, "reference_pcm_sha256") !=
               extractJsonString(injDRun.stdoutText, "reference_pcm_sha256"));

        const auto tapeA = ae::session::TapeV3::read(tapeInjA.string());
        const auto tapeD = ae::session::TapeV3::read(tapeInjD.string());
        const auto cliBr = proveBranchCausality(plugin, tapeA, tapeD, 8u, {}, {});
        EXPECT(cliBr.ok);
        EXPECT(cliBr.firstStateDiffTick == 8); // 0-based step index 8 => AeStepSummaryV3.tick == 9
        const auto rrA = replayTapeV3(plugin, tapeA, {}, {}, false);
        EXPECT(rrA.summaries.size() > 8u && rrA.summaries[8].tick == 9u);

        // TEST 5C: `reify inspect --game <plugin> --no-gpu` clean CPU-only structured diagnostic JSON
        const auto inspCpuRun = runBinary({
            reifyPath, "inspect",
            "--game", pluginPath,
            "--tick", "4",
            "--pixel", "64,32",
            "--no-gpu"
        });
        EXPECT(inspCpuRun.exitCode == 0);
        EXPECT(inspCpuRun.stdoutText.find("\"reify.inspect_render/1\"") != std::string::npos);
        EXPECT(inspCpuRun.stdoutText.find("\"gpu_unavailable\"") != std::string::npos);
        EXPECT(inspCpuRun.stdoutText.find("\"reify.diagnostics/1\"") != std::string::npos);
    }
#endif

    // =========================================================================
    // TEST 6: Declarative ae.action_map.v1 JSON, Rebind Held-Action Safety,
    //         Binding-Independent .aei3 Tape Bytes & 4-State Relative Mouse Machine
    // =========================================================================
    {
        using namespace ae::platform;

        const std::string kMapJsonA = R"JSON({
            "schema": "ae.action_map.v1",
            "defaults": {
                "gamepad_radial_deadzone": 0.15,
                "gamepad_outer_threshold": 0.95,
                "mouse_sensitivity_x": 0.5,
                "mouse_sensitivity_y": 0.5,
                "mouse_invert_y": true,
                "unlock_key": "Escape"
            },
            "actions": [
                {
                    "name": "move_2d",
                    "action_id": 1,
                    "source_id": 0,
                    "kind": "axis2d",
                    "scale": 1000,
                    "bindings": [
                        { "device": "keyboard_dpad", "up": "W", "down": "S", "left": "A", "right": "D", "normalize_diag": true },
                        { "device": "gamepad_stick", "stick": "left", "deadzone_mode": "scaled_radial", "deadzone_inner": 0.2, "deadzone_outer": 0.9 }
                    ]
                },
                {
                    "name": "look_delta",
                    "action_id": 2,
                    "source_id": 0,
                    "kind": "delta2d",
                    "scale": 1000,
                    "bindings": [
                        { "device": "mouse_relative", "axes": ["mouse_dx", "mouse_dy"], "require_locked": true, "sensitivity_x": 0.5, "sensitivity_y": 0.5, "invert_y": true }
                    ]
                },
                {
                    "name": "jump",
                    "action_id": 7,
                    "source_id": 0,
                    "kind": "digital",
                    "bindings": [
                        { "device": "keyboard", "key": "Space" },
                        { "device": "gamepad_button", "button": "South" }
                    ]
                },
                {
                    "name": "sprint_dash",
                    "action_id": 10,
                    "source_id": 0,
                    "kind": "digital",
                    "bindings": [
                        { "device": "keyboard_chord", "modifiers": ["Shift"], "key": "Space" },
                        { "device": "mouse_button", "button": "Right" }
                    ]
                },
                {
                    "name": "fire",
                    "action_id": 11,
                    "source_id": 0,
                    "kind": "digital",
                    "bindings": [
                        { "device": "mouse_button", "button": "Left" }
                    ]
                }
            ]
        })JSON";

        // Completely different physical keybindings for the exact same logical actions.
        const std::string kMapJsonB = R"JSON({
            "schema": "ae.action_map.v1",
            "defaults": {
                "gamepad_radial_deadzone": 0.15,
                "gamepad_outer_threshold": 0.95,
                "unlock_key": "Escape"
            },
            "actions": [
                {
                    "name": "move_2d",
                    "action_id": 1,
                    "source_id": 0,
                    "kind": "axis2d",
                    "scale": 1000,
                    "bindings": [
                        { "device": "keyboard_dpad", "up": "Up", "down": "Down", "left": "Left", "right": "Right", "normalize_diag": true }
                    ]
                },
                {
                    "name": "jump",
                    "action_id": 7,
                    "source_id": 0,
                    "kind": "digital",
                    "bindings": [
                        { "device": "keyboard", "key": "Enter" }
                    ]
                },
                {
                    "name": "sprint_dash",
                    "action_id": 10,
                    "source_id": 0,
                    "kind": "digital",
                    "bindings": [
                        { "device": "keyboard_chord", "modifiers": ["Ctrl"], "key": "Q" }
                    ]
                },
                {
                    "name": "fire",
                    "action_id": 11,
                    "source_id": 0,
                    "kind": "digital",
                    "bindings": [
                        { "device": "gamepad_button", "button": "East" }
                    ]
                }
            ]
        })JSON";

        AeActionMap mapA;
        std::string err;
        EXPECT(mapA.loadFromJson(kMapJsonA, &err));
        EXPECT(err.empty());

        // Roundtrip toJson() -> loadFromJson()
        const std::string serialized = mapA.toJson();
        AeActionMap mapRoundtrip;
        EXPECT(mapRoundtrip.loadFromJson(serialized, &err));
        EXPECT(err.empty());
        EXPECT(mapRoundtrip.buttonBindings().size() == mapA.buttonBindings().size());
        EXPECT(mapRoundtrip.axisBindings().size() == mapA.axisBindings().size());
        EXPECT(mapRoundtrip.relativeMouseBindings().size() == mapA.relativeMouseBindings().size());

        // Fail-closed validation checks (and verify atomic preservation of mapA on failure)
        const size_t savedButtons = mapA.buttonBindings().size();
        EXPECT(!mapA.loadFromJson(R"({"schema":"ae.action_map.v99","actions":[]})", &err) && !err.empty());
        EXPECT(!mapA.loadFromJson(R"({"schema":"ae.action_map.v1","actions":[{"name":"x","action_id":1,"kind":"digital","bindings":[{"device":"keyboard","key":"UnknownFooKey"}]}]})", &err) && !err.empty());
        EXPECT(!mapA.loadFromJson(R"({"schema":"ae.action_map.v1","actions":[{"name":"x","action_id":1,"kind":"axis2d","bindings":[{"device":"gamepad_stick","stick":"left","deadzone_inner":-0.1}]}]})", &err) && !err.empty());
        EXPECT(!mapA.loadFromJson(R"({"schema":"ae.action_map.v1","actions":[{"name":"x","action_id":1,"kind":"axis2d","bindings":[{"device":"gamepad_stick","stick":"left","deadzone_inner":1.0}]}]})", &err) && !err.empty());
        EXPECT(!mapA.loadFromJson(R"({"schema":"ae.action_map.v1","actions":[{"name":"a","action_id":1,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]},{"name":"b","action_id":2,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})", &err) && !err.empty());
        EXPECT(mapA.buttonBindings().size() == savedButtons);

        // Zero-libm scaled-radial deadzone verification (inner=0.2, outer=0.9, scale=1000)
        {
            std::vector<AeInputEventV3> evs;
            std::vector<uint8_t> pl;
            uint32_t cmd = 1u;
            Happen stickIn{};
            stickIn.kind = Happen::Stick; stickIn.name = "PadLeft"; stickIn.x = 0.1f; stickIn.y = 0.1f;
            EXPECT(mapA.translate(stickIn, 1u, cmd, evs, pl) == 1u);
            EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 0);

            Happen stickMid{};
            stickMid.kind = Happen::Stick; stickMid.name = "PadLeft"; stickMid.x = 0.55f; stickMid.y = 0.0f;
            EXPECT(mapA.translate(stickMid, 2u, cmd, evs, pl) == 1u);
            // (0.55 - 0.2) / (0.9 - 0.2) = 0.5 -> 500
            EXPECT(evs.back().v[0] == 500 && evs.back().v[1] == 0);

            Happen stickOut{};
            stickOut.kind = Happen::Stick; stickOut.name = "PadLeft"; stickOut.x = 0.95f; stickOut.y = 0.0f;
            EXPECT(mapA.translate(stickOut, 3u, cmd, evs, pl) == 1u);
            EXPECT(evs.back().v[0] == 1000 && evs.back().v[1] == 0);

            // Non-finite (NaN / Inf) stick inputs and NaN deadzones fail safely to 0
            Happen stickNan{};
            stickNan.kind = Happen::Stick; stickNan.name = "PadLeft";
            stickNan.x = std::numeric_limits<float>::quiet_NaN();
            stickNan.y = std::numeric_limits<float>::infinity();
            EXPECT(mapA.translate(stickNan, 4u, cmd, evs, pl) == 1u);
            EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 0);

            AeActionMap nanDzMap;
            AeAxisBinding badDz{};
            badDz.stickName      = "PadLeft";
            badDz.actionId       = 99u;
            badDz.scale          = 1000;
            badDz.deadzoneInner  = std::numeric_limits<float>::quiet_NaN();
            badDz.deadzoneOuter  = 1.0f;
            badDz.radialDeadzone = true;
            nanDzMap.bindAxis(badDz);
            EXPECT(nanDzMap.translate(stickOut, 5u, cmd, evs, pl) == 1u);
            EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 0);

            Happen mouseNan{};
            mouseNan.kind = Happen::Point; mouseNan.relativeMouse = true;
            mouseNan.relX = std::numeric_limits<float>::quiet_NaN();
            mouseNan.relY = -std::numeric_limits<float>::infinity();
            EXPECT(mapA.translate(mouseNan, 6u, cmd, evs, pl) == 1u);
            EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 0);
        }

        // 6B. two_bindings_same_event_bytes: identical logical action sequence under 2 completely different bindings
        {
            AeActionMap mA, mB;
            EXPECT(mA.loadFromJson(kMapJsonA, &err));
            EXPECT(mB.loadFromJson(kMapJsonB, &err));

            std::vector<AeInputEventV3> evA, evB;
            std::vector<uint8_t> plA, plB;
            uint32_t cmdA = 1u, cmdB = 1u;

            auto sendBtn = [](AeActionMap& m, const char* name, bool down, uint64_t tick,
                              uint32_t& cmd, std::vector<AeInputEventV3>& evs, std::vector<uint8_t>& pl,
                              float x = -1.0f, float y = -1.0f) {
                Happen h{};
                h.kind = Happen::Button;
                h.name = name;
                h.down = down;
                h.x    = x;
                h.y    = y;
                m.translate(h, tick, cmd, evs, pl);
            };

            // Map A physical sequence: W down, D down (diag), W up, D up, Space down/up, Shift+Space down/up, MouseLeft down/up
            sendBtn(mA, "W",         true,  1u, cmdA, evA, plA);
            sendBtn(mA, "D",         true,  2u, cmdA, evA, plA);
            sendBtn(mA, "W",         false, 3u, cmdA, evA, plA);
            sendBtn(mA, "D",         false, 4u, cmdA, evA, plA);
            sendBtn(mA, "Space",     true,  5u, cmdA, evA, plA);
            sendBtn(mA, "Space",     false, 6u, cmdA, evA, plA);
            sendBtn(mA, "Shift",     true,  7u, cmdA, evA, plA);
            sendBtn(mA, "Space",     true,  7u, cmdA, evA, plA);
            sendBtn(mA, "Space",     false, 8u, cmdA, evA, plA);
            sendBtn(mA, "Shift",     false, 8u, cmdA, evA, plA);
            sendBtn(mA, "MouseLeft", true,  9u, cmdA, evA, plA, 0.25f, 0.75f);
            sendBtn(mA, "MouseLeft", false, 10u, cmdA, evA, plA, 0.25f, 0.75f);

            // Map B physical sequence: Up down, Right down, Up up, Right up, Enter down/up, Ctrl+Q down/up, PadEast down/up
            sendBtn(mB, "Up",      true,  1u, cmdB, evB, plB);
            sendBtn(mB, "Right",   true,  2u, cmdB, evB, plB);
            sendBtn(mB, "Up",      false, 3u, cmdB, evB, plB);
            sendBtn(mB, "Right",   false, 4u, cmdB, evB, plB);
            sendBtn(mB, "Enter",   true,  5u, cmdB, evB, plB);
            sendBtn(mB, "Enter",   false, 6u, cmdB, evB, plB);
            sendBtn(mB, "Ctrl",    true,  7u, cmdB, evB, plB);
            sendBtn(mB, "Q",       true,  7u, cmdB, evB, plB);
            sendBtn(mB, "Q",       false, 8u, cmdB, evB, plB);
            sendBtn(mB, "Ctrl",    false, 8u, cmdB, evB, plB);
            sendBtn(mB, "PadEast", true,  9u, cmdB, evB, plB);
            sendBtn(mB, "PadEast", false, 10u, cmdB, evB, plB);

            EXPECT(evA.size() == 10u && evA.size() == evB.size());
            EXPECT(evA.size() == evB.size() &&
                   std::memcmp(evA.data(), evB.data(), evA.size() * sizeof(AeInputEventV3)) == 0);
            // Diagonal move W+D == Up+Right == (707, 707) using ae::core::det_sqrt(2)
            EXPECT(evA[1].action == 1u && evA[1].v[0] == 707 && evA[1].v[1] == 707);
            // Chord Shift+Space == Ctrl+Q == action 10 (not plain Space action 7!)
            EXPECT(evA[6].action == 10u && evA[6].flags == 1u);
            EXPECT(evA[7].action == 10u && evA[7].flags == 0u);

            // Releasing the modifier BEFORE the main key must cleanly release the chord
            // and emit 0 ghost release events when the main key is later released.
            const size_t beforeModRel = evA.size();
            sendBtn(mA, "Shift", true,  11u, cmdA, evA, plA);
            sendBtn(mA, "Space", true,  11u, cmdA, evA, plA); // chord action 10 press
            sendBtn(mA, "Shift", false, 12u, cmdA, evA, plA); // chord action 10 release
            sendBtn(mA, "Space", false, 13u, cmdA, evA, plA); // no ghost action 7 release!
            EXPECT(evA.size() == beforeModRel + 2u);
            EXPECT(evA[beforeModRel].action == 10u && evA[beforeModRel].flags == 1u);
            EXPECT(evA[beforeModRel + 1u].action == 10u && evA[beforeModRel + 1u].flags == 0u);
        }

        // 6C. rebinding_releases_held_actions: rebinding while actions are held synthesizes deterministic releases
        {
            AeActionMap mRebind;
            EXPECT(mRebind.loadFromJson(kMapJsonA, &err));
            std::vector<AeInputEventV3> evs;
            std::vector<uint8_t> pl;
            uint32_t cmd = 1u;

            Happen h{};
            h.kind = Happen::Button; h.down = true;
            h.name = "W";     mRebind.translate(h, 1u, cmd, evs, pl);
            h.name = "Shift"; mRebind.translate(h, 1u, cmd, evs, pl);
            h.name = "Space"; mRebind.translate(h, 1u, cmd, evs, pl); // chord action 10 held!
            EXPECT(mRebind.heldActionIds().size() == 2u); // actions 1 and 10 held

            std::vector<AeInputEventV3> synthesizedReleases;
            EXPECT(mRebind.rebindFromJson(kMapJsonB, 2u, cmd, synthesizedReleases, &err));
            EXPECT(synthesizedReleases.size() == 2u);
            EXPECT(synthesizedReleases[0].action == 1u && synthesizedReleases[0].v[0] == 0 && synthesizedReleases[0].v[1] == 0);
            EXPECT(synthesizedReleases[1].action == 10u && synthesizedReleases[1].flags == 0u && synthesizedReleases[1].v[0] == 0);
            EXPECT(mRebind.heldActionIds().empty());

            // Also verify rebindButton releases currently held action
            h.name = "Enter"; mRebind.translate(h, 3u, cmd, evs, pl); // action 7 held
            EXPECT(mRebind.heldActionIds().size() == 1u && mRebind.heldActionIds()[0] == 7u);
            synthesizedReleases.clear();
            EXPECT(mRebind.rebindButton(7u, "K", 4u, cmd, synthesizedReleases, &err));
            EXPECT(synthesizedReleases.size() == 1u && synthesizedReleases[0].action == 7u &&
                   synthesizedReleases[0].flags == 0u);
            EXPECT(mRebind.heldActionIds().empty());
        }

        // 6D. 4-State Relative-Mouse Cursor Lock State Machine (Unlocked/Locked/PausedByEscape/SuspendedByFocusLoss)
        {
            WindowRequest wreq{};
            wreq.title    = "RelMouse-FSM";
            wreq.width    = 800;
            wreq.height   = 600;
            wreq.headless = true;
            Window win(wreq);
            Happen h{};
            while (win.next(h)) {} // Drain initial SDL window lifecycle events

            EXPECT(win.relativeMouseState() == RelativeMouseState::Unlocked);
            EXPECT(!win.relativeMouseMode() && !win.relativeMouseRequested());

            // Request relative mouse while focused -> Locked
            EXPECT(win.setRelativeMouseRequested(true));
            EXPECT(win.relativeMouseState() == RelativeMouseState::Locked);
            EXPECT(win.relativeMouseMode() && win.relativeMouseRequested());

            // First-frame warp spike delta is flushed to (0, 0)
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 350.0f, -240.0f));
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 20.0f, -10.0f));
            std::vector<Happen> drained;
            while (win.next(h)) drained.push_back(h);
            EXPECT(drained.size() == 2u);
            if (drained.size() == 2u) {
                EXPECT(drained[0].relativeMouse && drained[0].relX == 0.0f && drained[0].relY == 0.0f);
                EXPECT(drained[1].relativeMouse && drained[1].relX == 20.0f && drained[1].relY == -10.0f);

                // Verify declarative mouse_relative sensitivity + invert_y translation on real delta
                std::vector<AeInputEventV3> lookEvs;
                std::vector<uint8_t> lookPl;
                uint32_t lookCmd = 1u;
                EXPECT(mapA.translate(drained[1], 1u, lookCmd, lookEvs, lookPl) == 1u);
                // sensitivity_x=0.5, sensitivity_y=0.5, invert_y=true, scale=1000:
                // dx = 20 * 0.5 = 10.0 -> 10000; dy = -10 * 0.5 * -1 = +5.0 -> 5000
                EXPECT(lookEvs[0].action == 2u && lookEvs[0].v[0] == 10000 && lookEvs[0].v[1] == 5000);
            }

            // Pressing Escape transitions Locked -> PausedByEscape (releases capture & zeroes relative motion)
            EXPECT(win.injectKey("Escape", true));
            EXPECT(win.injectKey("Escape", false));
            EXPECT(win.injectMouseMotion(410.0f, 310.0f, 88.0f, -44.0f));
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(win.relativeMouseState() == RelativeMouseState::PausedByEscape);
            EXPECT(!win.relativeMouseMode());
            bool sawZeroedPausedMotion = false;
            for (const auto& ev : drained) {
                if (ev.kind == Happen::Point) {
                    sawZeroedPausedMotion = (!ev.relativeMouse && ev.relX == 0.0f && ev.relY == 0.0f);
                }
            }
            EXPECT(sawZeroedPausedMotion);

            // Clicking inside focused window transitions PausedByEscape -> Locked (consuming click + flushing warp spike)
            EXPECT(win.injectMouseButton("MouseLeft", true, 400.0f, 300.0f));
            EXPECT(win.injectMouseButton("MouseLeft", false, 400.0f, 300.0f));
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 999.0f, -999.0f));
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 6.0f, 4.0f));
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(win.relativeMouseState() == RelativeMouseState::Locked);
            EXPECT(win.relativeMouseMode());
            // Re-lock click press & release consumed, leaving only the 2 motion events (1st flushed, 2nd exact)
            EXPECT(drained.size() == 2u);
            if (drained.size() == 2u) {
                EXPECT(drained[0].kind == Happen::Point && drained[0].relX == 0.0f && drained[0].relY == 0.0f);
                EXPECT(drained[1].kind == Happen::Point && drained[1].relX == 6.0f && drained[1].relY == 4.0f);
            }

            // Focus loss transitions Locked -> SuspendedByFocusLoss, releases capture, and synthesizes held key release
            EXPECT(win.injectKey("W", true));
            while (win.next(h)) {}
            EXPECT(win.heldButtons().size() == 1u);

            EXPECT(win.injectFocusLost());
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(win.relativeMouseState() == RelativeMouseState::SuspendedByFocusLoss);
            EXPECT(!win.relativeMouseMode());
            EXPECT(win.heldButtons().empty());
            bool sawWRelease = false;
            for (const auto& ev : drained) {
                if (ev.kind == Happen::Button && ev.name == "W" && !ev.down) sawWRelease = true;
            }
            EXPECT(sawWRelease);

            // Clicking while unfocused MUST NOT lock
            EXPECT(win.injectMouseButton("MouseLeft", true, 400.0f, 300.0f));
            EXPECT(win.injectMouseButton("MouseLeft", false, 400.0f, 300.0f));
            while (win.next(h)) {}
            EXPECT(win.relativeMouseState() == RelativeMouseState::SuspendedByFocusLoss);

            // Focus gained restores focus WITHOUT auto-stealing cursor; subsequent focused click re-locks cleanly
            EXPECT(win.injectFocusGained());
            while (win.next(h)) {}
            EXPECT(win.focused());
            EXPECT(win.relativeMouseState() == RelativeMouseState::SuspendedByFocusLoss);

            EXPECT(win.injectMouseButton("MouseLeft", true, 400.0f, 300.0f));
            EXPECT(win.injectMouseButton("MouseLeft", false, 400.0f, 300.0f));
            while (win.next(h)) {}
            EXPECT(win.relativeMouseState() == RelativeMouseState::Locked);
            EXPECT(win.relativeMouseMode());

            // Disabling request returns to Unlocked
            EXPECT(win.setRelativeMouseRequested(false));
            EXPECT(win.relativeMouseState() == RelativeMouseState::Unlocked);
            EXPECT(!win.relativeMouseMode() && !win.relativeMouseRequested());

            // Regression: repeated setRelativeMouseRequested(true, true) while already Locked must NOT drop motion
            EXPECT(win.setRelativeMouseRequested(true, true));
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 123.0f, -45.0f)); // initial warp flushed
            while (win.next(h)) {}
            EXPECT(win.setRelativeMouseRequested(true, true)); // idempotent when already Locked
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 15.0f, -7.0f));
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(drained.size() == 1u && drained[0].relX == 15.0f && drained[0].relY == -7.0f);

            // Regression: click re-lock honors stored flushWarpSpikeOnLock=false option
            EXPECT(win.setRelativeMouseRequested(false));
            EXPECT(win.setRelativeMouseRequested(true, /*flushWarpSpikeOnLock=*/false));
            EXPECT(win.injectKey("Escape", true));
            EXPECT(win.injectKey("Escape", false));
            while (win.next(h)) {}
            EXPECT(win.relativeMouseState() == RelativeMouseState::PausedByEscape);
            EXPECT(win.injectMouseButton("MouseLeft", true, 400.0f, 300.0f));
            EXPECT(win.injectMouseButton("MouseLeft", false, 400.0f, 300.0f));
            EXPECT(win.injectMouseMotion(400.0f, 300.0f, 12.0f, -8.0f));
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(win.relativeMouseState() == RelativeMouseState::Locked);
            EXPECT(drained.size() == 1u && drained[0].kind == Happen::Point &&
                   drained[0].relX == 12.0f && drained[0].relY == -8.0f);

            // Regression: setRelativeMouseRequested(false) while re-lock click is held must still swallow mouse-up
            EXPECT(win.injectKey("Escape", true));
            EXPECT(win.injectKey("Escape", false));
            while (win.next(h)) {}
            EXPECT(win.relativeMouseState() == RelativeMouseState::PausedByEscape);
            EXPECT(win.injectMouseButton("MouseLeft", true, 400.0f, 300.0f));
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(drained.empty() && win.relativeMouseState() == RelativeMouseState::Locked);
            EXPECT(win.setRelativeMouseRequested(false));
            EXPECT(win.relativeMouseState() == RelativeMouseState::Unlocked);
            EXPECT(win.injectMouseButton("MouseLeft", false, 400.0f, 300.0f));
            drained.clear();
            while (win.next(h)) drained.push_back(h);
            EXPECT(drained.empty()); // orphan mouse-up swallowed cleanly!
        }

        // 6E. ActionMap edge-case regressions (Y-sign, rebind all bindings, multi-binding digital/axis2d,
        //     shared axis group, chord-consumed dpad, blur stale chord, overlapping chord ties, digital_edge,
        //     UTF-16 surrogate pairs, control escaping, float range/precision, fractional IDs, lossless toJson,
        //     and short deadzone span)
        {
            auto sendBtn = [](AeActionMap& m, const char* name, bool down, uint64_t tick,
                              uint32_t& cmd, std::vector<AeInputEventV3>& evs, std::vector<uint8_t>& pl,
                              ActionTranslateReport* rep = nullptr) -> uint32_t {
                Happen h{};
                h.kind = Happen::Button;
                h.name = name;
                h.down = down;
                return m.translate(h, tick, cmd, evs, pl, rep);
            };

            // (1) Gamepad stick Y-sign aligned with keyboard_dpad (SDL3 up = -1.0f -> +1000 matching W)
            {
                AeActionMap m;
                EXPECT(m.loadFromJson(kMapJsonA, &err));
                std::vector<AeInputEventV3> evK, evS;
                std::vector<uint8_t> pl;
                uint32_t c1 = 1u, c2 = 1u;
                sendBtn(m, "W", true, 1u, c1, evK, pl);
                sendBtn(m, "W", false, 2u, c1, evK, pl);

                Happen stUp{};
                stUp.kind = Happen::Stick; stUp.name = "PadLeft"; stUp.x = 0.0f; stUp.y = -1.0f;
                EXPECT(m.translate(stUp, 1u, c2, evS, pl) == 1u);
                EXPECT(evS[0].v[0] == 0 && evS[0].v[1] == 1000);
                EXPECT(std::memcmp(&evK[0], &evS[0], sizeof(AeInputEventV3)) == 0);

                // Stick held -> rebindFromJson synthesizes neutral (0, 0) release event
                EXPECT(m.heldActionIds().size() == 1u && m.heldActionIds()[0] == 1u);
                std::vector<AeInputEventV3> stickRel;
                EXPECT(m.rebindFromJson(kMapJsonB, 2u, c2, stickRel, &err));
                EXPECT(stickRel.size() == 1u && stickRel[0].action == 1u &&
                       stickRel[0].flags == 2u && stickRel[0].v[0] == 0 && stickRel[0].v[1] == 0);
                EXPECT(m.heldActionIds().empty());
            }

            // (2) rebindButton replaces ALL digital bindings for actionId and never self-conflicts
            {
                AeActionMap m;
                EXPECT(m.loadFromJson(kMapJsonA, &err)); // action 7 bound to Space + PadSouth
                std::vector<AeInputEventV3> rel, evs;
                std::vector<uint8_t> pl;
                uint32_t cmd = 1u;
                EXPECT(m.rebindButton(7u, "PadSouth", 1u, cmd, rel, &err)); // no self-conflict!
                EXPECT(sendBtn(m, "Space", true, 2u, cmd, evs, pl) == 0u);
                EXPECT(sendBtn(m, "PadSouth", true, 3u, cmd, evs, pl) == 1u && evs.back().action == 7u);

                EXPECT(m.loadFromJson(kMapJsonA, &err));
                EXPECT(m.rebindButton(7u, "K", 4u, cmd, rel, &err));
                EXPECT(sendBtn(m, "Space", true, 5u, cmd, evs, pl) == 0u);
                EXPECT(sendBtn(m, "PadSouth", true, 6u, cmd, evs, pl) == 0u);
                EXPECT(sendBtn(m, "K", true, 7u, cmd, evs, pl) == 1u && evs.back().action == 7u);
            }

            // (3) Shared axisGroupId with distinct actions & multi-binding digital early-release guard
            {
                AeActionMap legacy;
                legacy.bindButton({"A", 1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 1u, 'A'});
                legacy.bindButton({"D", 2u, 0u, {1, 0, 0, 0},  {0, 0, 0, 0}, true, false, 1u, 'D'});
                std::vector<AeInputEventV3> evs, rel;
                std::vector<uint8_t> pl;
                uint32_t cmd = 1u;
                sendBtn(legacy, "A", true, 1u, cmd, evs, pl);
                sendBtn(legacy, "D", true, 2u, cmd, evs, pl);
                auto heldBoth = legacy.heldActionIds();
                EXPECT(heldBoth.size() == 2u && heldBoth[0] == 1u && heldBoth[1] == 2u);
                sendBtn(legacy, "A", false, 3u, cmd, evs, pl);
                auto heldAfterA = legacy.heldActionIds();
                EXPECT(heldAfterA.size() == 1u && heldAfterA[0] == 2u);
                EXPECT(legacy.releaseHeldActions(4u, cmd, rel) == 1u);
                EXPECT(rel[0].action == 2u && rel[0].v[2] == 'D');

                // Multi-binding digital action 7 (Space + PadSouth): release only on LAST binding up
                AeActionMap m;
                EXPECT(m.loadFromJson(kMapJsonA, &err));
                evs.clear();
                ActionTranslateReport rep{};
                EXPECT(sendBtn(m, "Space", true, 1u, cmd, evs, pl) == 1u);
                EXPECT(sendBtn(m, "PadSouth", true, 2u, cmd, evs, pl) == 1u);
                EXPECT(sendBtn(m, "Space", false, 3u, cmd, evs, pl, &rep) == 0u);
                EXPECT(rep.disposition == ActionTranslateDisposition::ReleaseFiltered);
                EXPECT(m.heldActionIds().size() == 1u && m.heldActionIds()[0] == 7u);
                EXPECT(sendBtn(m, "PadSouth", false, 4u, cmd, evs, pl, &rep) == 1u);
                EXPECT(evs.back().action == 7u && evs.back().flags == 0u);
                EXPECT(m.heldActionIds().empty());
            }

            // (4) Multi-binding axis2d (WASD + Arrows + PadLeft) never cancels held bindings
            {
                const std::string kMultiAxis = R"JSON({
                    "schema": "ae.action_map.v1",
                    "actions": [
                        {
                            "name": "move",
                            "action_id": 1,
                            "kind": "axis2d",
                            "scale": 1000,
                            "bindings": [
                                { "device": "keyboard_dpad", "up": "W", "down": "S", "left": "A", "right": "D", "normalize_diag": true },
                                { "device": "keyboard_dpad", "up": "Up", "down": "Down", "left": "Left", "right": "Right", "normalize_diag": true },
                                { "device": "gamepad_stick", "stick": "left", "deadzone_inner": 0.2, "deadzone_outer": 0.9 }
                            ]
                        }
                    ]
                })JSON";
                AeActionMap m;
                EXPECT(m.loadFromJson(kMultiAxis, &err));
                std::vector<AeInputEventV3> evs;
                std::vector<uint8_t> pl;
                uint32_t cmd = 1u;
                sendBtn(m, "W", true, 1u, cmd, evs, pl);
                EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 1000);
                sendBtn(m, "Up", true, 2u, cmd, evs, pl);
                EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 1000);
                sendBtn(m, "W", false, 3u, cmd, evs, pl);
                EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 1000); // Up still held!
                Happen jitter{};
                jitter.kind = Happen::Stick; jitter.name = "PadLeft"; jitter.x = 0.05f; jitter.y = 0.05f;
                EXPECT(m.translate(jitter, 4u, cmd, evs, pl) == 1u);
                EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 1000); // resting stick does not cancel Up!
                sendBtn(m, "Up", false, 5u, cmd, evs, pl);
                EXPECT(evs.back().v[0] == 0 && evs.back().v[1] == 0);
            }

            // (5) Chord-consumed d-pad key never leaks into diagonal or axis release + Blur clears stale chords
            {
                const std::string kChordDpad = R"JSON({
                    "schema": "ae.action_map.v1",
                    "actions": [
                        {
                            "name": "move",
                            "action_id": 1,
                            "kind": "axis2d",
                            "scale": 1000,
                            "bindings": [
                                { "device": "keyboard_dpad", "up": "W", "down": "S", "left": "A", "right": "D", "normalize_diag": true }
                            ]
                        },
                        {
                            "name": "dash_up",
                            "action_id": 10,
                            "kind": "digital",
                            "bindings": [
                                { "device": "keyboard_chord", "modifiers": ["Shift"], "key": "W" }
                            ]
                        },
                        {
                            "name": "edge_act",
                            "action_id": 20,
                            "kind": "digital_edge",
                            "bindings": [
                                { "device": "keyboard", "key": "K" }
                            ]
                        },
                        {
                            "name": "edge_chord",
                            "action_id": 21,
                            "kind": "digital_edge",
                            "bindings": [
                                { "device": "keyboard_chord", "modifiers": ["Shift"], "key": "K" }
                            ]
                        }
                    ]
                })JSON";
                AeActionMap m;
                EXPECT(m.loadFromJson(kChordDpad, &err));
                std::vector<AeInputEventV3> evs;
                std::vector<uint8_t> pl;
                uint32_t cmd = 1u;

                sendBtn(m, "Shift", true, 1u, cmd, evs, pl);
                sendBtn(m, "W", true, 1u, cmd, evs, pl); // fires action 10, consumes W
                EXPECT(evs.size() == 1u && evs.back().action == 10u);
                sendBtn(m, "D", true, 2u, cmd, evs, pl); // pure right (1000, 0), NOT diagonal (707, 707)!
                EXPECT(evs.size() == 2u && evs.back().action == 1u && evs.back().v[0] == 1000 && evs.back().v[1] == 0);
                sendBtn(m, "W", false, 3u, cmd, evs, pl); // releases ONLY action 10, zero ghost axis release!
                EXPECT(evs.size() == 3u && evs.back().action == 10u && evs.back().flags == 0u);
                sendBtn(m, "D", false, 4u, cmd, evs, pl); // releases action 1 to (0, 0)
                EXPECT(evs.size() == 4u && evs.back().action == 1u && evs.back().v[0] == 0 && evs.back().v[1] == 0);
                sendBtn(m, "Shift", false, 5u, cmd, evs, pl);

                // Blur clears stale active chords so refocus + unrelated key never fires delayed release
                evs.clear();
                sendBtn(m, "Shift", true, 6u, cmd, evs, pl);
                sendBtn(m, "W", true, 6u, cmd, evs, pl);
                EXPECT(m.heldActionIds().size() == 1u && m.heldActionIds()[0] == 10u);
                Happen blur{}; blur.kind = Happen::Blur;
                EXPECT(m.translate(blur, 7u, cmd, evs, pl) == 0u);
                EXPECT(m.heldActionIds().empty());
                const size_t afterBlur = evs.size();
                sendBtn(m, "Q", true, 8u, cmd, evs, pl);
                sendBtn(m, "Q", false, 9u, cmd, evs, pl);
                EXPECT(evs.size() == afterBlur);

                // digital_edge disposition reports ReleaseFiltered (not UnboundInput) for both plain & chord
                ActionTranslateReport rep{};
                EXPECT(sendBtn(m, "K", true, 10u, cmd, evs, pl, &rep) == 1u &&
                       rep.disposition == ActionTranslateDisposition::Emitted);
                EXPECT(sendBtn(m, "K", false, 11u, cmd, evs, pl, &rep) == 0u &&
                       rep.disposition == ActionTranslateDisposition::ReleaseFiltered &&
                       rep.matchedActionId == 20u);
                sendBtn(m, "Shift", true, 12u, cmd, evs, pl);
                EXPECT(sendBtn(m, "K", true, 12u, cmd, evs, pl, &rep) == 1u &&
                       rep.matchedActionId == 21u);
                EXPECT(sendBtn(m, "K", false, 13u, cmd, evs, pl, &rep) == 0u &&
                       rep.disposition == ActionTranslateDisposition::ReleaseFiltered &&
                       rep.matchedActionId == 21u);
                sendBtn(m, "Shift", false, 14u, cmd, evs, pl);
            }

            // (6) Overlapping chord tie, surrogate pairs, control chars, float range/precision, fractional IDs
            {
                AeActionMap m;
                // Overlapping same-specificity chords Shift+K vs Ctrl+K rejected
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"a","action_id":1,"kind":"digital","bindings":[{"device":"keyboard_chord","modifiers":["Shift"],"key":"K"}]},{"name":"b","action_id":2,"kind":"digital","bindings":[{"device":"keyboard_chord","modifiers":["Ctrl"],"key":"K"}]}]})",
                    &err));
                // Redundant Shift + LShift rejected
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"a","action_id":1,"kind":"digital","bindings":[{"device":"keyboard_chord","modifiers":["Shift","LShift"],"key":"K"}]}]})",
                    &err));
                // Surrogate pair decoded to valid 4-byte UTF-8; lone surrogates rejected
                EXPECT(m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"rocket_\uD83D\uDE80_ctrl\u0001\b\f\u001f","action_id":1,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})",
                    &err));
                const std::string rt = m.toJson();
                EXPECT(rt.find("\xF0\x9F\x9A\x80") != std::string::npos);
                EXPECT(rt.find("\\u0001") != std::string::npos && rt.find("\\u001f") != std::string::npos);
                AeActionMap mRt;
                EXPECT(mRt.loadFromJson(rt, &err));
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"bad_\uD83D","action_id":1,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})",
                    &err));
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"bad_\uDE80","action_id":1,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})",
                    &err));
                // Float range overflow (1e300 narrows to +inf) and float-narrowing deadzone (0.999999999 -> 1.0f)
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","defaults":{"mouse_sensitivity_x":1e300},"actions":[{"name":"a","action_id":1,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})",
                    &err));
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"l","action_id":1,"kind":"delta2d","bindings":[{"device":"mouse_relative","sensitivity_x":1e300}]}]})",
                    &err));
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"m","action_id":1,"kind":"axis2d","bindings":[{"device":"gamepad_stick","stick":"left","deadzone_inner":0.999999999}]}]})",
                    &err));
                // Fractional IDs rejected without double rounding
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"a","action_id":7.00000000000000001,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})",
                    &err));
                EXPECT(!m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","actions":[{"name":"a","action_id":7,"source_id":1.0,"kind":"digital","bindings":[{"device":"keyboard","key":"K"}]}]})",
                    &err));
                // Exact float precision & LC_NUMERIC locale-independence round-trip via std::to_chars
                const float preciseSens = 0.12345679f;
                EXPECT(m.loadFromJson(
                    R"({"schema":"ae.action_map.v1","defaults":{"mouse_sensitivity_x":0.12345679},"actions":[{"name":"l","action_id":1,"kind":"delta2d","bindings":[{"device":"mouse_relative","sensitivity_x":0.12345679}]}]})",
                    &err));
                const char* prevLocale = std::setlocale(LC_NUMERIC, nullptr);
                const std::string savedLocale = prevLocale ? prevLocale : "C";
                (void)(std::setlocale(LC_NUMERIC, "de_DE.UTF-8") ||
                       std::setlocale(LC_NUMERIC, "fr_FR.UTF-8"));
                const std::string jPrecise = m.toJson();
                (void)std::setlocale(LC_NUMERIC, savedLocale.c_str());
                AeActionMap mPrecise;
                EXPECT(mPrecise.loadFromJson(jPrecise, &err));
                EXPECT(mPrecise.defaults().mouseSensitivityX == preciseSens &&
                       mPrecise.relativeMouseBindings()[0].sensitivityX == preciseSens);
            }

            // (7) Lossless reloadable toJson(): gamepad_button modifiers, mixed programmatic+JSON bindings,
            //     distinct sourceIds on same actionId, and partial legacy d-pad groups
            {
                AeActionMap mixed;
                EXPECT(mixed.loadFromJson(kMapJsonA, &err));
                // Add programmatic bindings after loadFromJson: new action 50 (source 3) & extra source 2 on action 7
                mixed.bindButton({"F1", 50u, 3u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 0u, 0, kActionModNone, 1, false, true});
                mixed.bindButton({"PadWest", 7u, 2u, {1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 0u, 0, kActionModAnyShift, 1, false, true});

                const std::string mixedJson = mixed.toJson();
                AeActionMap mixedRt;
                EXPECT(mixedRt.loadFromJson(mixedJson, &err));

                std::vector<AeInputEventV3> eOrig, eRt;
                std::vector<uint8_t> pl;
                uint32_t cO = 1u, cR = 1u;
                sendBtn(mixed,   "F1",      true,  1u, cO, eOrig, pl);
                sendBtn(mixedRt, "F1",      true,  1u, cR, eRt,   pl);
                sendBtn(mixed,   "PadWest", true,  2u, cO, eOrig, pl); // Shift not held -> 0 events
                sendBtn(mixedRt, "PadWest", true,  2u, cR, eRt,   pl);
                sendBtn(mixed,   "Shift",   true,  3u, cO, eOrig, pl);
                sendBtn(mixedRt, "Shift",   true,  3u, cR, eRt,   pl);
                sendBtn(mixed,   "PadWest", true,  3u, cO, eOrig, pl); // Shift+PadWest -> action 7, source 2!
                sendBtn(mixedRt, "PadWest", true,  3u, cR, eRt,   pl);
                EXPECT(eOrig.size() == 2u && eOrig.size() == eRt.size());
                EXPECT(eOrig[0].action == 50u && eOrig[0].source == 3u);
                EXPECT(eOrig[1].action == 7u  && eOrig[1].source == 2u);
                EXPECT(std::memcmp(eOrig.data(), eRt.data(), eOrig.size() * sizeof(AeInputEventV3)) == 0);

                // Partial d-pad legacy play map round-trips losslessly with zero empty keys
                AeActionMap legacy;
                legacy.bindButton({"A",        1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 1u, 'A'});
                legacy.bindButton({"D",        2u, 0u, {1, 0, 0, 0},  {0, 0, 0, 0}, true, false, 1u, 'D'});
                legacy.bindButton({"Space",    7u, 0u, {1, 0, 0, 0},  {0, 0, 0, 0}, true, false});
                legacy.bindButton({"PadSouth", 7u, 2u, {1, 0, 0, 0},  {0, 0, 0, 0}, true, false});
                const std::string legJson = legacy.toJson();
                EXPECT(legJson.find("\"\"") == std::string::npos);
                AeActionMap legRt;
                EXPECT(legRt.loadFromJson(legJson, &err));
                eOrig.clear(); eRt.clear(); cO = 1u; cR = 1u;
                sendBtn(legacy, "A",        true,  1u, cO, eOrig, pl);
                sendBtn(legRt,  "A",        true,  1u, cR, eRt,   pl);
                sendBtn(legacy, "D",        true,  2u, cO, eOrig, pl);
                sendBtn(legRt,  "D",        true,  2u, cR, eRt,   pl);
                sendBtn(legacy, "Space",    true,  3u, cO, eOrig, pl);
                sendBtn(legRt,  "Space",    true,  3u, cR, eRt,   pl);
                sendBtn(legacy, "PadSouth", true,  4u, cO, eOrig, pl);
                sendBtn(legRt,  "PadSouth", true,  4u, cR, eRt,   pl);
                EXPECT(eOrig.size() == 4u && eOrig.size() == eRt.size());
                EXPECT(eOrig[2].source == 0u && eOrig[3].source == 2u);
                EXPECT(std::memcmp(eOrig.data(), eRt.data(), eOrig.size() * sizeof(AeInputEventV3)) == 0);
            }

            // (8) Short deadzone span (inner=0, outer=2^-20, r=2^-21 -> exact midpoint 500)
            {
                AeActionMap m;
                AeAxisBinding ax{};
                ax.stickName      = "PadLeft";
                ax.actionId       = 1u;
                ax.sourceId       = 0u;
                ax.scale          = 1000;
                ax.deadzoneInner  = 0.0f;
                ax.deadzoneOuter  = 1.0f / 1048576.0f; // 2^-20 < 1e-6f
                ax.radialDeadzone = true;
                m.bindAxis(ax);

                std::vector<AeInputEventV3> evs;
                std::vector<uint8_t> pl;
                uint32_t cmd = 1u;
                Happen h{};
                h.kind = Happen::Stick; h.name = "PadLeft";
                h.x = 1.0f / 2097152.0f; // 2^-21 (exact midpoint)
                h.y = 0.0f;
                EXPECT(m.translate(h, 1u, cmd, evs, pl) == 1u);
                EXPECT(evs.back().v[0] == 500 && evs.back().v[1] == 0);

                // Also test axial deadzone short span
                AeActionMap mAx;
                ax.radialDeadzone = false;
                mAx.bindAxis(ax);
                evs.clear();
                EXPECT(mAx.translate(h, 1u, cmd, evs, pl) == 1u);
                EXPECT(evs.back().v[0] == 500 && evs.back().v[1] == 0);
            }
        }
    }

    // Cleanup temp files
    fs::remove_all(tmpRoot, ec);

    // Emit machine-readable JSON summary for GCC 13 vs Clang 18 0-bit cross-check
    std::printf("{\n");
    std::printf("  \"suite\": \"ae_r1a_realtime_replay_test\",\n");
    std::printf("  \"passed\": %s,\n", (g_failCount == 0) ? "true" : "false");
    std::printf("  \"failures\": %d,\n", g_failCount);
    std::printf("  \"branch_causality\": {\n");
    std::printf("    \"first_state_diff_tick\": %lld,\n", static_cast<long long>(branchRes.firstStateDiffTick));
    std::printf("    \"first_entity_diff_tick\": %lld,\n", static_cast<long long>(branchRes.firstEntityDiffTick));
    std::printf("    \"first_ui_text_diff_tick\": %lld,\n", static_cast<long long>(branchRes.firstUiTextDiffTick));
    std::printf("    \"first_audio_diff_tick\": %lld\n", static_cast<long long>(branchRes.firstAudioDiffTick));
    std::printf("  },\n");
    std::printf("  \"realtime_vs_replay\": {\n");
    std::printf("    \"ticks\": %llu,\n", static_cast<unsigned long long>(rtDigest.ticksCommitted));
    std::printf("    \"amended_frames\": %llu,\n", static_cast<unsigned long long>(rtDigest.amendedFrames));
    std::printf("    \"paused_commands\": %llu,\n", static_cast<unsigned long long>(rtStats.pausedCommands));
    std::printf("    \"accepted_commands\": %llu,\n", static_cast<unsigned long long>(rtDigest.acceptedCommands));
    std::printf("    \"rejected_commands\": %llu,\n", static_cast<unsigned long long>(rtDigest.rejectedCommands));
    std::printf("    \"state_chain_sha256\": \"%s\",\n", rtDigest.stateChainSha256.c_str());
    std::printf("    \"command_results_sha256\": \"%s\",\n", rtDigest.commandResultsSha256.c_str());
    std::printf("    \"audio_events_sha256\": \"%s\",\n", rtDigest.audioEventsSha256.c_str());
    std::printf("    \"reference_pcm_sha256\": \"%s\"\n", rtDigest.referencePcmSha256.c_str());
    std::printf("  },\n");
    std::printf("  \"ui_draw_list_sha256\": \"%s\",\n", uiDrawListSha.c_str());
    std::printf("  \"cli_play_state_sha256\": \"%s\",\n", cliPlayStateSha.c_str());
    std::printf("  \"cli_play_pcm_sha256\": \"%s\"\n", cliPlayPcmSha.c_str());
    std::printf("}\n");

    return (g_failCount == 0) ? 0 : 1;
}
