// tests/e5_verify/ae_r0_abi_v3_test.cpp — R0-Core Native ABI v3 Lossless Roundtrip Suite.
// Verifies every item in Checklist #3:
//   1. create_v3 config_bytes + data_pack_bytes XXH3-64 pinning in tape & summary
//   2. EXEC_RUNNING/PAUSED/FINISHED/ERROR + 9 outcome_ids (5 win + 4 loss) separated from P0/P1/DRAW
//   3. 1,024 entities lossless roundtrip + 64-bit coordinates > 3 km (±2.14 km exceeded!)
//   4. Multi-event per tick (ACCEPTED + REJECTED + payload_bytes), truncation HARD ERROR, 0-bit replay match
//   5. PAUSED commands (direct callback & NULL resume-tick FIFO queue) + 0x/1x/2x/4x speed 0-bit replay match
//   6. migrate v1 -> v2 upgrade + corrupt-input atomic preservation (0 bytes overwritten)
//   7. build_frame 3D + 2D + UTF-8 text + cause_event_id audio event roundtrip
//   8. CLI truthfulness (--mode live rejected, --mode bot emits input_source & visual_quality=not_measured)
//   9. Unobserved renderer contract (no fake Depth=1.0 / ObjectID=1)

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ae;

namespace {

struct ProcOut {
    int exit_code = -1;
    std::string stdout_str;
};

ProcOut runCmd(const std::vector<std::string>& argv) {
    int p[2];
    if (pipe(p) != 0) throw std::runtime_error("pipe() failed");
    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork() failed");
    if (pid == 0) {
        dup2(p[1], STDOUT_FILENO);
        close(p[0]);
        close(p[1]);
        std::vector<char*> cargs;
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        execvp(cargs[0], cargs.data());
        _exit(127);
    }
    close(p[1]);
    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(p[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
    close(p[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return {WIFEXITED(st) ? WEXITSTATUS(st) : -1, std::move(out)};
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

struct alignas(8) LegacyStateV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  counter;
    uint64_t checksum;
};

struct RecordedFrame {
    bool has_camera = false;
    AeFrameCameraV3 cam{};
    std::vector<AeFrameInstance3DV3> instances;
    std::vector<AeFrameLightV3> lights;
    std::vector<AeFrame2DRectV3> rects;
    std::vector<AeFrame2DImageV3> images;
    std::vector<AeFrame2DTextV3> texts;
    std::vector<std::string> text_strings;
    std::vector<AeAudioEventV3> audio_events;
};

int recSetCamera(void* ctx, const AeFrameCameraV3* cam) {
    auto* f = static_cast<RecordedFrame*>(ctx);
    f->has_camera = true;
    f->cam = *cam;
    return AE_V3_OK;
}
int recPushInst(void* ctx, const AeFrameInstance3DV3* inst) {
    static_cast<RecordedFrame*>(ctx)->instances.push_back(*inst);
    return AE_V3_OK;
}
int recPushLight(void* ctx, const AeFrameLightV3* l) {
    static_cast<RecordedFrame*>(ctx)->lights.push_back(*l);
    return AE_V3_OK;
}
int recPushRect(void* ctx, const AeFrame2DRectV3* r) {
    static_cast<RecordedFrame*>(ctx)->rects.push_back(*r);
    return AE_V3_OK;
}
int recPushImg(void* ctx, const AeFrame2DImageV3* im) {
    static_cast<RecordedFrame*>(ctx)->images.push_back(*im);
    return AE_V3_OK;
}
int recPushText(void* ctx, const AeFrame2DTextV3* t, const char* utf8) {
    auto* f = static_cast<RecordedFrame*>(ctx);
    f->texts.push_back(*t);
    f->text_strings.emplace_back(utf8, t->text_byte_len);
    return AE_V3_OK;
}
int recPushAudio(void* ctx, const AeAudioEventV3* a) {
    static_cast<RecordedFrame*>(ctx)->audio_events.push_back(*a);
    return AE_V3_OK;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path exe_dir = fs::absolute(argv[0]).parent_path();
        const std::string reify_bin = (argc >= 2) ? argv[1] : (exe_dir / "reify").string();
        const std::string full_so   = (argc >= 3) ? argv[2] : (exe_dir / "libgame_v3_full.so").string();
        const std::string pqueue_so = (argc >= 4) ? argv[3] : (exe_dir / "libgame_v3_paused_queue.so").string();

        const fs::path tmp_dir = fs::temp_directory_path() / ("ae_r0_abi_v3_test_" + std::to_string(getpid()));
        fs::remove_all(tmp_dir);
        fs::create_directories(tmp_dir);

        GamePlugin plugin;
        plugin.load(full_so);
        require(plugin.abiVersion() == AE_ABI_VERSION_3, "full plugin must load as native ABI v3");
        require(plugin.abiKind() == PluginAbiKind::V3, "abiKind must be V3");

        // =====================================================================
        // 1. create_v3 config_bytes & data_pack_bytes XXH3-64 pinning
        // =====================================================================
        {
            const std::vector<uint8_t> cfg1 = {0xAA, 0x00, 0x01, 0x02};
            const std::vector<uint8_t> cfg2 = {0xAA, 0x00, 0x01, 0x03};
            const std::vector<uint8_t> dp1  = {0xBB, 0x05, 0x10, 0x20};
            const std::vector<uint8_t> dp2  = {0xBB, 0x05, 0x10, 0x21};

            AlignedStateBuffer s1(plugin.stateBytes(), plugin.stateAlign());
            AlignedStateBuffer s2(plugin.stateBytes(), plugin.stateAlign());
            uint64_t ch1 = 0, dh1 = 0, ch2 = 0, dh2 = 0;
            require(plugin.createV3(42ULL, cfg1.data(), static_cast<uint32_t>(cfg1.size()),
                                    dp1.data(), static_cast<uint32_t>(dp1.size()), s1.data(), &ch1, &dh1) == AE_V3_OK,
                    "createV3 #1");
            require(plugin.createV3(42ULL, cfg2.data(), static_cast<uint32_t>(cfg2.size()),
                                    dp2.data(), static_cast<uint32_t>(dp2.size()), s2.data(), &ch2, &dh2) == AE_V3_OK,
                    "createV3 #2");
            require(ch1 != 0 && dh1 != 0 && ch1 != ch2 && dh1 != dh2,
                    "config & data_pack XXH3-64 hashes must be distinct & non-zero");

            AeStepSummaryV3 sum1{}, sum2{};
            AeHostSpeedV3 sp = ae_host_speed_v3_make(1u, 1u);
            uint32_t rc1 = 0, rc2 = 0;
            require(plugin.stepV3(s1.data(), nullptr, 0, nullptr, 0, &sp, &sum1, nullptr, &rc1) == AE_V3_OK, "step1");
            require(plugin.stepV3(s2.data(), nullptr, 0, nullptr, 0, &sp, &sum2, nullptr, &rc2) == AE_V3_OK, "step2");
            require(sum1.config_xxh3_64 == ch1 && sum1.data_pack_xxh3_64 == dh1,
                    "summary must carry pinned config/data_pack XXH3-64 hashes");
            require(sum1.state_hash_64 != sum2.state_hash_64,
                    "different config/data_pack must yield different state hashes");

            const fs::path tape_path = tmp_dir / "pinned.aei3";
            AeInputEventV3 ev{};
            ev.tick = 0; ev.source = 0u; ev.command_id = 1; ev.action = 1; ev.v[0] = 5;
            writeInputTapeV3(tape_path.string(), 42ULL, 60u, plugin.v3Spec().game_id,
                             ch1, dh1, 1u, 1u, 1u, {ev}, {});
            InputTapeV3Data loaded;
            readInputTapeV3(tape_path.string(), loaded);
            require(loaded.header.config_xxh3_64 == ch1 && loaded.header.data_pack_xxh3_64 == dh1,
                    ".aei3 tape header must pin config_xxh3_64 & data_pack_xxh3_64");

            plugin.destroyV3(s1.data());
            plugin.destroyV3(s2.data());
            std::cout << "[PASS] 1. create_v3 config/data_pack XXH3-64 pinning\n";
        }

        // =====================================================================
        // 2. EXEC_RUNNING/PAUSED/FINISHED/ERROR + 9 outcome_ids (5 win + 4 loss)
        // =====================================================================
        {
            SelfPlaySummary sp = runSelfPlay(plugin, 1000ULL, 90, 64);
            require(sp.games == 90 && sp.exec_finished == 90 && sp.unfinished == 0 && sp.deadlocks == 0,
                    "all 90 multi-outcome selfplay runs must finish cleanly");
            require(sp.p0_wins == 0 && sp.p1_wins == 0 && sp.draws == 0,
                    "V3 non-versus game outcomes must NOT be misread as P0_WIN/P1_WIN/DRAW");
            require(sp.outcome_counts.size() == 9, "must separate all 9 outcomes (5 win + 4 loss)");
            const std::array<std::string, 9> expected_names = {
                "win_economic", "win_diplomatic", "win_science", "win_cultural", "win_domination",
                "loss_bankrupt", "loss_revolt", "loss_timeout", "loss_collapse"
            };
            for (uint32_t oid = 1; oid <= 9; ++oid) {
                require(sp.outcome_counts.at(oid) == 10, "each outcome_id 1..9 must occur 10 times");
                require(sp.outcome_names.at(oid) == expected_names[oid - 1],
                        "get_outcome_name mismatch for outcome_id=" + std::to_string(oid));
            }

            AlignedStateBuffer se(plugin.stateBytes(), plugin.stateAlign());
            require(plugin.createV3(7ULL, nullptr, 0, nullptr, 0, se.data()) == AE_V3_OK, "create error test");
            AeInputEventV3 err_ev{};
            err_ev.tick = 0; err_ev.command_id = 1; err_ev.action = 6u;
            AeCommandResultV3 res{};
            AeStepSummaryV3 sum{};
            uint32_t rcnt = 1u;
            AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
            require(plugin.stepV3(se.data(), &err_ev, 1, nullptr, 0, &sp1, &sum, &res, &rcnt) == AE_V3_OK, "step error");
            require(sum.exec_state == AE_EXEC_ERROR && sum.outcome_id == 0u,
                    "AE_EXEC_ERROR must be distinct from outcome_id");
            plugin.destroyV3(se.data());
            std::cout << "[PASS] 2. EXEC states & 9 outcomes (5 win + 4 loss) separated cleanly\n";
        }

        // =====================================================================
        // 3. 1,024 entities lossless roundtrip + 64-bit coords > 3 km (±2.14 km exceeded!)
        // =====================================================================
        {
            AlignedStateBuffer sb(plugin.stateBytes(), plugin.stateAlign());
            require(plugin.createV3(99ULL, nullptr, 0, nullptr, 0, sb.data()) == AE_V3_OK, "create entities");
            AeEntityObsHeader hdr{};
            std::vector<AeEntityObsRecord> recs(1024);
            require(plugin.extractEntitiesV3(sb.data(), &hdr, recs.data(), 1024u) == AE_V3_OK, "extract 1024 entities");
            require(hdr.entity_count == 1024u, "entity_count must be 1024");
            require(recs[0].pos_um[0] == 5000000000LL, "entity 0 X must be 5 km (5e9 um, > INT32_MAX)");
            require(recs[0].pos_um[1] == -3500000000LL, "entity 0 Y must be -3.5 km (-3.5e9 um)");
            require(recs[0].pos_um[2] == 4200000000LL, "entity 0 Z must be +4.2 km (4.2e9 um)");
            require(recs[1023].pos_um[0] == 5000000000LL + 1023LL * 1000000LL,
                    "entity 1023 X must be 6.023 km without 32-bit truncation");
            plugin.destroyV3(sb.data());
            std::cout << "[PASS] 3. 1,024 entities & 64-bit coordinates (> 3 km, up to 6.023 km)\n";
        }

        // =====================================================================
        // 4. Multi-event per tick (ACCEPTED + REJECTED + payload), truncation HARD ERROR, 0-bit replay
        // =====================================================================
        {
            const std::string pay_str = "cmd-payload-alpha|cmd-payload-beta";
            std::vector<uint8_t> payload(pay_str.begin(), pay_str.end());
            std::vector<AeInputEventV3> tick_events(4);
            tick_events[0] = {0, 2u, 101, 1, 0, {10, 0, 0, 0}, 0, 17};
            tick_events[1] = {0, 2u, 102, 99, 0, {0, 0, 0, 0}, 0, 0};
            tick_events[2] = {0, 2u, 103, 5, 0, {2, 3, 0, 0}, 18, 16};
            tick_events[3] = {0, 2u, 104, 99, 0, {0, 0, 0, 0}, 0, 0};

            AlignedStateBuffer s_a(plugin.stateBytes(), plugin.stateAlign());
            AlignedStateBuffer s_b(plugin.stateBytes(), plugin.stateAlign());
            require(plugin.createV3(1234ULL, nullptr, 0, nullptr, 0, s_a.data()) == AE_V3_OK, "create A");
            require(plugin.createV3(1234ULL, nullptr, 0, nullptr, 0, s_b.data()) == AE_V3_OK, "create B");

            // Silent truncation MUST fail with AE_V3_ERR_TRUNCATION!
            AeCommandResultV3 small_res[2]{};
            AeStepSummaryV3 sum_trunc{};
            uint32_t rc_trunc = 2u;
            AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
            int trunc_rc = plugin.stepV3(s_a.data(), tick_events.data(), 4,
                                         payload.data(), static_cast<uint32_t>(payload.size()),
                                         &sp1, &sum_trunc, small_res, &rc_trunc);
            require(trunc_rc == AE_V3_ERR_TRUNCATION, "silent truncation MUST return AE_V3_ERR_TRUNCATION");

            // Full lossless 4-event tick
            AeCommandResultV3 res_a[4]{}, res_b[4]{};
            AeStepSummaryV3 sum_a{}, sum_b{};
            uint32_t cnt_a = 4u, cnt_b = 4u;
            require(plugin.stepV3(s_a.data(), tick_events.data(), 4,
                                  payload.data(), static_cast<uint32_t>(payload.size()),
                                  &sp1, &sum_a, res_a, &cnt_a) == AE_V3_OK, "step A");
            require(cnt_a == 4u, "must return 4 command results");
            require(res_a[0].command_id == 101 && res_a[0].status == AE_CMD_ACCEPTED, "cmd 101 ACCEPTED");
            require(res_a[1].command_id == 102 && res_a[1].status == AE_CMD_REJECTED &&
                    res_a[1].reject_code == 403 && std::string(res_a[1].diag_field) == "action" &&
                    std::string(res_a[1].diag_msg) == "forbidden_action_code", "cmd 102 REJECTED w/ diag");
            require(res_a[2].command_id == 103 && res_a[2].status == AE_CMD_ACCEPTED, "cmd 103 ACCEPTED");
            require(res_a[3].command_id == 104 && res_a[3].status == AE_CMD_REJECTED &&
                    res_a[3].reject_code == 403, "cmd 104 REJECTED");

            const fs::path multi_tape = tmp_dir / "multi_events.aei3";
            writeInputTapeV3(multi_tape.string(), 1234ULL, 60u, plugin.v3Spec().game_id,
                             0ULL, 0ULL, 1u, 1u, 1u, tick_events, payload);
            InputTapeV3Data reloaded;
            readInputTapeV3(multi_tape.string(), reloaded);
            require(plugin.stepV3(s_b.data(), reloaded.events.data(), static_cast<uint32_t>(reloaded.events.size()),
                                  reloaded.payload_bytes.data(), static_cast<uint32_t>(reloaded.payload_bytes.size()),
                                  &sp1, &sum_b, res_b, &cnt_b) == AE_V3_OK, "replay B");
            require(sum_a.state_hash_64 == sum_b.state_hash_64 &&
                    std::memcmp(res_a, res_b, sizeof(res_a)) == 0,
                    "multi-event ACCEPTED+REJECTED replay must be 0-bit identical");

            plugin.destroyV3(s_a.data());
            plugin.destroyV3(s_b.data());
            std::cout << "[PASS] 4. Multi-event per tick (ACCEPTED+REJECTED), truncation error, 0-bit replay\n";
        }

        // =====================================================================
        // 5. PAUSED commands (callback & NULL FIFO queue) + 0x/1x/2x/4x speed 0-bit replay
        // =====================================================================
        {
            auto runWithSpeed = [&](const AeHostSpeedV3& sp_run, bool do_pause_cmd) -> uint64_t {
                AlignedStateBuffer st(plugin.stateBytes(), plugin.stateAlign());
                require(plugin.createV3(555ULL, nullptr, 0, nullptr, 0, st.data()) == AE_V3_OK, "create speed");
                PausedCommandQueue pq;
                AeCommandResultV3 res[4]{};
                AeStepSummaryV3 sum{};
                uint32_t rcnt = 4u;

                AeInputEventV3 ev_pause = {0, 2u, 1, 2, 0, {0,0,0,0}, 0, 0};
                require(plugin.stepV3(st.data(), &ev_pause, 1, nullptr, 0, &sp_run, &sum, res, &rcnt) == AE_V3_OK, "pause");
                require(sum.exec_state == AE_EXEC_PAUSED, "state must enter AE_EXEC_PAUSED");

                if (do_pause_cmd) {
                    AeInputEventV3 pev1 = {1, 2u, 2, 5, 0, {11, 2, 0, 0}, 0, 0};
                    AeInputEventV3 pev2 = {1, 2u, 3, 99, 0, {0, 0, 0, 0}, 0, 0};
                    AeCommandResultV3 pr1{}, pr2{};
                    require(plugin.submitPausedCommand(st.data(), pev1, nullptr, 0, pq, &pr1) == AE_V3_OK, "paused cmd 1");
                    require(pr1.status == AE_CMD_ACCEPTED, "paused cmd 1 accepted");
                    require(plugin.submitPausedCommand(st.data(), pev2, nullptr, 0, pq, &pr2) == AE_V3_OK, "paused cmd 2");
                    require(pr2.status == AE_CMD_REJECTED && pr2.reject_code == 403, "paused cmd 2 rejected");
                }

                AeInputEventV3 ev_resume = {1, 2u, 4, 3, 0, {0,0,0,0}, 0, 0};
                rcnt = 4u;
                require(plugin.stepV3(st.data(), &ev_resume, 1, nullptr, 0, &sp_run, &sum, res, &rcnt) == AE_V3_OK, "resume");
                require(sum.exec_state == AE_EXEC_RUNNING, "state must resume AE_EXEC_RUNNING");
                for (uint64_t t = 2; t < 7; ++t) {
                    AeInputEventV3 ev_go = {t, 2u, static_cast<uint32_t>(t + 10), 1, 0, {3,0,0,0}, 0, 0};
                    rcnt = 4u;
                    require(plugin.stepV3(st.data(), &ev_go, 1, nullptr, 0, &sp_run, &sum, res, &rcnt) == AE_V3_OK, "step");
                }
                const uint64_t final_hash = sum.state_hash_64;
                plugin.destroyV3(st.data());
                return final_hash;
            };

            const uint64_t h_1x = runWithSpeed(ae_host_speed_v3_make(1u, 1u), true);
            const uint64_t h_2x = runWithSpeed(ae_host_speed_v3_make(2u, 1u), true);
            const uint64_t h_4x = runWithSpeed(ae_host_speed_v3_make(4u, 1u), true);
            const uint64_t h_0x = runWithSpeed(ae_host_speed_v3_make(0u, 1u), true);
            require(h_1x == h_2x && h_1x == h_4x && h_1x == h_0x,
                    "0x/1x/2x/4x host speeds MUST produce 0-bit identical sim state hashes");

            // 5b. NULL apply_paused_command -> deterministic resume-tick FIFO queue
            GamePlugin pq_plugin;
            pq_plugin.load(pqueue_so);
            require(pq_plugin.v3Api()->apply_paused_command == nullptr, "pq_plugin must have nullptr apply_paused_command");

            auto runQueued = [&]() -> uint64_t {
                AlignedStateBuffer st(pq_plugin.stateBytes(), pq_plugin.stateAlign());
                require(pq_plugin.createV3(777ULL, nullptr, 0, nullptr, 0, st.data()) == AE_V3_OK, "create pq");
                PausedCommandQueue pq;
                AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
                std::vector<AeCommandResultV3> res_vec;
                AeStepSummaryV3 sum{};

                AeInputEventV3 ev_pause = {0, 2u, 1, 2, 0, {0,0,0,0}, 0, 0};
                require(pq_plugin.stepWithPausedQueue(st.data(), &ev_pause, 1, nullptr, 0, sp1, pq, &sum, res_vec) == AE_V3_OK, "pq pause");
                require(sum.exec_state == AE_EXEC_PAUSED, "pq entered PAUSED");

                AeInputEventV3 q1 = {1, 2u, 10, 5, 0, {7, 0, 0, 0}, 0, 0};
                AeInputEventV3 q2 = {1, 2u, 11, 5, 0, {13, 0, 0, 0}, 0, 0};
                AeCommandResultV3 qr1{}, qr2{};
                require(pq_plugin.submitPausedCommand(st.data(), q1, nullptr, 0, pq, &qr1) == AE_V3_OK, "queue 1");
                require(pq_plugin.submitPausedCommand(st.data(), q2, nullptr, 0, pq, &qr2) == AE_V3_OK, "queue 2");
                require(pq.size() == 2u, "2 commands queued while paused");

                AeInputEventV3 ev_res = {1, 2u, 12, 3, 0, {0,0,0,0}, 0, 0};
                require(pq_plugin.stepWithPausedQueue(st.data(), &ev_res, 1, nullptr, 0, sp1, pq, &sum, res_vec) == AE_V3_OK, "pq resume");
                require(pq.empty(), "queue flushed on resume tick");
                require(res_vec.size() == 3u && res_vec[0].command_id == 10 &&
                        res_vec[1].command_id == 11 && res_vec[2].command_id == 12,
                        "queued paused commands must apply in strict FIFO order at resume tick boundary");
                const uint64_t h = sum.state_hash_64;
                pq_plugin.destroyV3(st.data());
                return h;
            };
            const uint64_t pq_h1 = runQueued();
            const uint64_t pq_h2 = runQueued();
            require(pq_h1 == pq_h2 && pq_h1 != 0, "NULL paused-callback FIFO queue must be 0-bit deterministic");

            // 9. Unobserved renderer contract (pq_plugin has render_cpu_frame == nullptr)
            {
                AlignedStateBuffer st(pq_plugin.stateBytes(), pq_plugin.stateAlign());
                require(pq_plugin.createV3(1ULL, nullptr, 0, nullptr, 0, st.data()) == AE_V3_OK, "create unobs");
                std::vector<uint8_t> rgb(16 * 16 * 3, 0xCC);
                std::vector<float> depth(16 * 16, -99.0f);
                std::vector<uint16_t> ids(16 * 16, 0xBEEFu);
                AeRenderTelemetry tel{};
                AeRenderSourceKind rsrc = pq_plugin.renderCpuFrameV3(st.data(), 16, 16, rgb, &depth, &ids, &tel);
                require(rsrc == AE_RENDER_SOURCE_UNOBSERVED,
                        "missing renderer MUST report AE_RENDER_SOURCE_UNOBSERVED");
                require(depth[0] == -99.0f && ids[0] == 0xBEEFu,
                        "missing renderer MUST NOT overwrite Depth=1.0 / ObjectID=1!");
                pq_plugin.destroyV3(st.data());
            }
            std::cout << "[PASS] 5. PAUSED commands (callback + NULL FIFO queue), 0x/1x/2x/4x speed, UNOBSERVED render\n";
        }

        // =====================================================================
        // 6. Versioned save / migrate (v1 -> v2) + corrupt input 0-byte preservation
        // =====================================================================
        {
            AlignedStateBuffer live(plugin.stateBytes(), plugin.stateAlign());
            require(plugin.createV3(888ULL, nullptr, 0, nullptr, 0, live.data()) == AE_V3_OK, "create live");
            AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
            AeCommandResultV3 res{};
            AeStepSummaryV3 sum{};
            uint32_t rcnt = 1u;
            AeInputEventV3 ev = {0, 0u, 1, 1, 0, {42, 0, 0, 0}, 0, 0};
            require(plugin.stepV3(live.data(), &ev, 1, nullptr, 0, &sp1, &sum, &res, &rcnt) == AE_V3_OK, "step live");

            std::vector<uint8_t> live_before(live.data(), live.data() + live.size());

            // 6a. Corrupt payload MUST fail and preserve live state 100% (0 bytes touched!)
            std::vector<uint8_t> corrupt(live.size(), 0xDE);
            int bad_rc = plugin.loadOrMigrateV3Atomic(live.data(), 2u, corrupt.data(), static_cast<uint32_t>(corrupt.size()));
            require(bad_rc != AE_V3_OK, "corrupt state load must fail");
            require(std::memcmp(live.data(), live_before.data(), live_before.size()) == 0,
                    "failed load/migrate MUST NOT overwrite 1 byte of existing state!");

            // 6b. Unknown schema version MUST fail and preserve live state 100%
            int bad_ver_rc = plugin.loadOrMigrateV3Atomic(live.data(), 99u, live_before.data(), static_cast<uint32_t>(live_before.size()));
            require(bad_ver_rc == AE_V3_ERR_UNSUPPORTED_VER, "unsupported schema version must fail with AE_V3_ERR_UNSUPPORTED_VER");
            require(std::memcmp(live.data(), live_before.data(), live_before.size()) == 0,
                    "failed migration MUST preserve 100% of existing state bytes!");

            // 6c. Valid V1 -> V2 migration MUST succeed and upgrade fields accurately!
            LegacyStateV1 v1{};
            v1.magic = 0x56335331u;
            v1.schema_version = 1u;
            v1.seed = 9001ULL;
            v1.tick = 15ULL;
            v1.counter = 7777;
            v1.checksum = ae::core::xxh3_64(&v1, offsetof(LegacyStateV1, checksum), 0x5245494659563346ULL ^ 0x2468ACE0ULL);

            int mig_rc = plugin.loadOrMigrateV3Atomic(live.data(), 1u,
                                                      reinterpret_cast<const uint8_t*>(&v1),
                                                      static_cast<uint32_t>(sizeof(v1)));
            require(mig_rc == AE_V3_OK, "v1 -> v2 migration must succeed");

            AeStepSummaryV3 post_sum{};
            rcnt = 0u;
            require(plugin.stepV3(live.data(), nullptr, 0, nullptr, 0, &sp1, &post_sum, nullptr, &rcnt) == AE_V3_OK, "step post-mig");
            require(post_sum.tick == 16ULL && post_sum.state_schema_version == 2u,
                    "post-migration tick must be 16 and schema_version must be 2");
            AeEntityObsHeader hdr{};
            AeEntityObsRecord rec0{};
            require(plugin.extractEntitiesV3(live.data(), &hdr, &rec0, 1u) == AE_V3_OK, "extract post-mig");
            require(rec0.pos_um[0] == 5000000000LL + 7777LL, "migrated counter must be preserved");

            plugin.destroyV3(live.data());
            std::cout << "[PASS] 6. Versioned save / v1->v2 migrate + 0-byte corrupt preservation\n";
        }

        // =====================================================================
        // 7. Unified build_frame (3D + 2D + UTF-8 text + cause_event_id audio)
        // =====================================================================
        {
            AlignedStateBuffer st(plugin.stateBytes(), plugin.stateAlign());
            require(plugin.createV3(314ULL, nullptr, 0, nullptr, 0, st.data()) == AE_V3_OK, "create bf");
            AeStepSummaryV3 sum{};
            AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
            uint32_t rcnt = 0u;
            require(plugin.stepV3(st.data(), nullptr, 0, nullptr, 0, &sp1, &sum, nullptr, &rcnt) == AE_V3_OK, "step bf");

            AeFrameRecorderV3 rec{};
            rec.recorder_version  = AE_FRAME_RECORDER_V3_VER;
            rec.struct_size       = sizeof(AeFrameRecorderV3);
            rec.layout_hash       = ae_abi_v3_compute_layout_hash();
            rec.set_camera        = recSetCamera;
            rec.push_instance_3d  = recPushInst;
            rec.push_light        = recPushLight;
            rec.push_2d_rect      = recPushRect;
            rec.push_2d_image     = recPushImg;
            rec.push_2d_text_utf8 = recPushText;
            rec.push_audio_event  = recPushAudio;

            RecordedFrame rf;
            require(plugin.buildFrameV3(st.data(), st.data(), 0.5, &rec, &rf) == AE_V3_OK, "buildFrameV3");
            require(rf.has_camera && rf.cam.width == 320u && rf.cam.height == 180u, "camera recorded");
            require(rf.instances.size() == 2u && rf.instances[0].mesh_id == 100u && rf.instances[1].material_id == 2u,
                    "2x 3D instances recorded");
            require(rf.lights.size() == 1u && rf.rects.size() == 1u && rf.images.size() == 1u,
                    "light + 2D rect + 2D image recorded");
            require(rf.texts.size() == 1u && rf.texts[0].focus_id == 3u && rf.texts[0].clip_id == 2u &&
                    rf.text_strings[0] == "Reify V3 \xE2\x9C\x93",
                    "UTF-8 2D text with focus/clip IDs recorded");
            require(rf.audio_events.size() == 1u && rf.audio_events[0].cause_event_id == (0xCAFE0000ULL + 1ULL),
                    "audio event with explicit cause_event_id recorded");

            plugin.destroyV3(st.data());
            std::cout << "[PASS] 7. Unified build_frame 3D + 2D + UTF-8 text + cause_event_id audio\n";
        }

        // =====================================================================
        // 8. CLI truthfulness: --mode live rejected, --mode bot emits input_source & visual_quality
        // =====================================================================
        {
            ProcOut r_live = runCmd({reify_bin, "run", "--game", full_so, "--mode", "live", "--ticks", "10"});
            require(r_live.exit_code == 2, "--mode live MUST be rejected with exit 2");
            Json jl = Json::parse(r_live.stdout_str);
            require(jl.at("status").asString() == "error" &&
                    jl.at("reason").asString().find("--mode bot") != std::string::npos,
                    "--mode live error must direct user to --mode bot");

            const fs::path bot_tape = tmp_dir / "cli_bot.aei3";
            ProcOut r_bot = runCmd({reify_bin, "run", "--game", full_so, "--mode", "bot", "--sandbox",
                                    "--seed", "42", "--ticks", "25", "--record", bot_tape.string()});
            require(r_bot.exit_code == 0, "--mode bot must succeed: " + r_bot.stdout_str);
            Json jb = Json::parse(r_bot.stdout_str);
            require(jb.at("input_source").asString() == "bot_policy", "bot run must record input_source=bot_policy");
            require(jb.at("visual_quality").asString() == "not_measured", "must emit visual_quality=not_measured");

            ProcOut r_rep = runCmd({reify_bin, "run", "--game", full_so, "--mode", "replay", "--sandbox",
                                    "--input", bot_tape.string()});
            require(r_rep.exit_code == 0, "--mode replay must succeed: " + r_rep.stdout_str);
            Json jr = Json::parse(r_rep.stdout_str);
            require(jr.at("input_source").asString() == "recorded_tape", "replay must record input_source=recorded_tape");
            require(jr.at("state_chain_sha256").asString() == jb.at("state_chain_sha256").asString(),
                    "CLI --mode bot vs --mode replay must be 0-bit identical");

            ProcOut r_abi = runCmd({reify_bin, "abi"});
            require(r_abi.exit_code == 0, "reify abi must succeed");
            Json jabi = Json::parse(r_abi.stdout_str);
            require(jabi.at("abi_version").asInt() == 3 &&
                    jabi.at("abi_v3_layout_hash").asString() == hexU64(ae_abi_v3_compute_layout_hash()) &&
                    jabi.at("v3_structs").asObject().size() == 15,
                    "reify abi must report ABI v3 layout_hash & all 15 v3_structs");

            std::cout << "[PASS] 8. CLI --mode live rejected, --mode bot/replay input_source & reify abi v3\n";
        }

        fs::remove_all(tmp_dir);
        std::cout << "ALL ae_r0_abi_v3_test CHECKS PASSED (8/8)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
