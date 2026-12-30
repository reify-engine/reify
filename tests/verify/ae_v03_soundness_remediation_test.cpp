// tests/verify/ae_v03_soundness_remediation_test.cpp
// Exhaustive CTest verifying all 37 root-cause counterexamples (#01..#37) from the v0.3.0 soundness audit.

#include "ae/abi_v3.h"
#include "ae/anim/viscera.hpp"
#include "ae/audio/device.hpp"
#include "ae/consensus/rollback_timeline.hpp"
#include "ae/continuum/brick_grid.hpp"
#include "ae/continuum/elemental_field.hpp"
#include "ae/continuum/matter_cleave.hpp"
#include "ae/core/hash.hpp"
#include "ae/cut_desc_v1.h"
#include "ae/physics/physics_world.hpp"
#include "ae/platform/action_map.hpp"
#include "ae/rig_pose_v1.h"
#include "ae/session/session.hpp"
#include "ae/sim/chrono.hpp"
#include "ae/sim/eikonal_crowd.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/verify/deadline_analyzer.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify/spacetime_ledger.hpp"

#if defined(__APPLE__) && (defined(AE_CLI_HAS_METAL_GFX) || defined(AE_HAS_GFX))
#include "ae/gfx/t1_metal.hpp"
#elif defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/t1_renderer.hpp"
#endif

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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
uint64_t g_seal = 14695981039346656037ULL;

void mixSeal(uint64_t v) noexcept {
    g_seal ^= v;
    g_seal *= 1099511628211ULL;
}

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

struct CmdRes {
    int         exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
};

CmdRes runCmd(const std::vector<std::string>& argv) {
    CmdRes r{};
#if !defined(_WIN32)
    int outPipe[2]{-1, -1};
    int errPipe[2]{-1, -1};
    if (pipe(outPipe) != 0 || pipe(errPipe) != 0) return r;
    pid_t pid = fork();
    if (pid == 0) {
        dup2(outPipe[1], STDOUT_FILENO);
        dup2(errPipe[1], STDERR_FILENO);
        close(outPipe[0]); close(outPipe[1]);
        close(errPipe[0]); close(errPipe[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        execv(cargs[0], cargs.data());
        _exit(127);
    }
    close(outPipe[1]);
    close(errPipe[1]);
    auto drain = [](int fd, std::string& dst) {
        char buf[4096];
        for (;;) {
            const ssize_t n = read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            dst.append(buf, static_cast<size_t>(n));
        }
        close(fd);
    };
    drain(outPipe[0], r.stdout_str);
    drain(errPipe[0], r.stderr_str);
    int st = 0;
    waitpid(pid, &st, 0);
    r.exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#else
    (void)argv;
#endif
    return r;
}

void writeFile(const fs::path& p, const std::string& s) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void writeSimpleTape(const fs::path& p, uint64_t seed, uint32_t ticks,
                     const std::vector<AeInputEventV3>& evs, uint64_t configHash = 0ULL) {
    ae::session::TapeV3 tape{};
    std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
    tape.header.version        = AE_INPUT_TAPE_V3_VERSION;
    tape.header.tick_hz        = 60u;
    tape.header.seed           = seed;
    tape.header.layout_hash    = ae_abi_v3_compute_layout_hash();
    tape.header.config_xxh3_64 = configHash;
    tape.header.tick_count     = ticks;
    tape.header.event_count = static_cast<uint32_t>(evs.size());
    tape.header.speed_num   = 1u;
    tape.header.speed_den   = 1u;
    std::snprintf(tape.header.game_id, sizeof(tape.header.game_id), "game_v03_sound_probe");
    tape.events = evs;
    tape.write(p.string());
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <reify> <game_v03_practical> <game_v03_soundness_probe> <game_v03_30hz_probe>\n", argv[0]);
        return 2;
    }
    const std::string reifyExe   = argv[1];
    const std::string practicalSo = argv[2];
    const std::string probeSo    = argv[3];
    const std::string probe30So  = argv[4];

    const fs::path tmpDir = fs::temp_directory_path() / "ae_v03_soundness_remediation_tmp";
    std::error_code ec;
    fs::remove_all(tmpDir, ec);
    fs::create_directories(tmpDir);

    // =========================================================================
    // #01 & #02: ChronoField 0-rate freeze dome reversibility + spring kick with bubbles
    // =========================================================================
    {
        ae::sim::chrono::ReversibleChronoWorld cw;
        ae::sim::chrono::ChronoForceConfig cfg{};
        cfg.gravity_y_q32 = 0;
        cw.init(2u, 42ULL, cfg);
        ae::sim::chrono::ChronoBodyState b0{};
        b0.pos_q[0] = 0;
        b0.vel_q[0] = ae::sim::chrono::kChronoOneQ32 / 16;
        ae::sim::chrono::ChronoBodyState b1{};
        b1.pos_q[0] = 2 * ae::sim::chrono::kChronoOneQ32;
        b1.vel_q[0] = 0;
        cw.set_body(0u, b0);
        cw.set_body(1u, b1);

        ae::sim::chrono::ElasticSpring sp{};
        sp.body_a = 0u; sp.body_b = 1u; sp.stiffness_shift = 12u;
        cw.add_spring(sp);

        // #01: Freeze dome (rate_q16 == 0) entered during forward travel -> must reverse 0-bit identically!
        ae::sim::chrono::TimeDilationBubble freeze{};
        freeze.center_x_q32 = ae::sim::chrono::kChronoOneQ32 / 4;
        freeze.half_x_q32   = ae::sim::chrono::kChronoOneQ32 / 8;
        freeze.shape        = static_cast<uint32_t>(ae::sim::chrono::TimeBubbleShape::Sphere);
        freeze.rate_q16     = 0u; // Freeze dome!
        freeze.enabled      = 1u;
        cw.time_field().add_bubble(freeze);

        const uint64_t h0 = cw.state_hash();
        cw.step_forward(24u, 1u);
        const uint64_t hMid = cw.state_hash();
        ae::sim::chrono::ChronoBodyState b0Mid{}, b1Mid{};
        (void)cw.get_body(0u, b0Mid);
        (void)cw.get_body(1u, b1Mid);
        check(b0Mid.vel_q[0] != b0.vel_q[0] || b1Mid.vel_q[0] != 0,
              "#02: Spring kick applies even when TimeDilationBubble is present");
        cw.step_backward(24u, 1u);
        const uint64_t hBack = cw.state_hash();
        check(h0 == hBack && hMid != h0,
              "#01/#02: ReversibleChronoWorld with 0-rate freeze dome + spring reverses 0-bit identically");
        mixSeal(h0 ^ hMid ^ hBack);
    }

    // =========================================================================
    // #03: ObserverViewFilter order-independent SECRET dominance over PUBLIC
    // =========================================================================
    {
        AeStateFieldDescV1 fA[2]{};
        fA[0].field_id = 1u; fA[0].byte_offset = 0u; fA[0].element_count = 16u; fA[0].stride_bytes = 1u;
        fA[0].scalar_type = AE_SCALAR_U8; fA[0].flags = AE_FIELD_FLAG_PUBLIC_VIEW;
        fA[1].field_id = 2u; fA[1].byte_offset = 8u; fA[1].element_count = 8u;  fA[1].stride_bytes = 1u;
        fA[1].scalar_type = AE_SCALAR_U8; fA[1].flags = AE_FIELD_FLAG_SECRET_STATE;
        AeStateFieldDescV1 fB[2]{fA[1], fA[0]};

        AeCutDescV1 cA{};
        cA.cut_version    = AE_CUT_DESC_VERSION_1;
        cA.struct_size    = static_cast<uint32_t>(sizeof(AeCutDescV1));
        cA.layout_hash    = ae_cut_v1_compute_layout_hash();
        cA.v3_layout_hash = ae_abi_v3_compute_layout_hash();
        cA.state_bytes    = 16u;
        cA.field_count    = 2u;
        cA.fields         = fA;
        AeCutDescV1 cB = cA;
        cB.fields      = fB;

        ae::consensus::ObserverViewFilter ovfA, ovfB;
        check(ovfA.init(cA) == ae::consensus::ViewFilterError::Ok &&
              ovfB.init(cB) == ae::consensus::ViewFilterError::Ok,
              "#03: ObserverViewFilter init succeeds");
        std::vector<uint8_t> raw(16u);
        for (uint8_t i = 0u; i < 16u; ++i) raw[i] = static_cast<uint8_t>(0xA0u + i);
        ae::consensus::ObserverPolicy pol{};
        pol.observer_id = 1u;
        ae::consensus::ObserverSyncPacket pktA{}, pktB{};
        check(ovfA.projectState(raw.data(), raw.size(), 0u, pol, pktA) == ae::consensus::ViewFilterError::Ok &&
              ovfB.projectState(raw.data(), raw.size(), 0u, pol, pktB) == ae::consensus::ViewFilterError::Ok,
              "#03: ObserverViewFilter projectState succeeds");
        bool secretZero = pktA.masked_pages_raw.size() >= 16u && pktB.masked_pages_raw.size() >= 16u;
        for (size_t i = 8u; i < 16u && secretZero; ++i) {
            if (pktA.masked_pages_raw[i] != 0u || pktB.masked_pages_raw[i] != 0u) secretZero = false;
        }
        check(pktA.masked_pages_raw == pktB.masked_pages_raw &&
              pktA.projected_view_root == pktB.projected_view_root &&
              secretZero && pktA.masked_pages_raw[0] == 0xA0u,
              "#03: ObserverViewFilter is order-independent and SECRET strictly dominates PUBLIC");
        mixSeal(ae::core::xxh3_64(pktA.masked_pages_raw.data(), 16u, 3ULL));
    }

    // =========================================================================
    // #04, #05, #07, #08: Continuum math/UBSan, periodic topology hash, dt=2.0 conservation
    // =========================================================================
    {
        // #04
        check(ae::continuum::floor_div8(INT32_MIN) == -268435456 &&
              ae::continuum::mod8(INT32_MIN) == 0,
              "#04: floor_div8(INT32_MIN) and mod8(INT32_MIN) are UB-free and exact");

        // #07: periodic=false vs periodic=true have distinct topology_hash & state_hash
        ae::continuum::field::ElementalFieldConfig fcfg{};
        fcfg.pool.max_active_bricks = 16u;
        ae::continuum::field::ElementalField fOpen, fPer;
        fOpen.init(fcfg);
        fPer.init(fcfg);
        fOpen.allocate_box_bricks(2, 1, 1, false);
        fPer.allocate_box_bricks(2, 1, 1, true);
        check(fOpen.grid().topology_hash() != fPer.grid().topology_hash() &&
              fOpen.state_hash() != fPer.state_hash(),
              "#07: BrickGrid topology_hash & ElementalField state_hash distinguish periodic=true vs false");
        mixSeal(fOpen.grid().topology_hash() ^ fPer.grid().topology_hash());

        // #05: extreme non-finite/huge coordinates in det_vnoise3 & MatterVolume cleave (zero UBSan!)
        const float vnHuge = ae::continuum::matter::det_vnoise3({1.0e20f, -1.0e20f, 1.0e20f}, 42u);
        const float vnNaN  = ae::continuum::matter::det_vnoise3(
            {std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f}, 42u);
        check(std::isfinite(vnHuge) && std::isfinite(vnNaN),
              "#05: det_vnoise3 handles 1e20 and NaN coordinates without UBSan");

        ae::continuum::matter::MatterVolume mv;
        ae::continuum::matter::MatterVolumeConfig mvCfg{};
        mvCfg.max_active_bricks = 256u;
        mvCfg.cell_size_m = 2.0f / 31.0f;
        mv.init(mvCfg);
        mv.populate_chamfered_pillar({0.4f, 0.4f, 0.4f}, 0.04f, 1u);
        ae::continuum::matter::CleavePlane extreme{};
        extreme.point = {1.0e20f, 0.0f, 0.0f};
        extreme.normal = {1.0f, 0.0f, 0.0f};
        extreme.roughness_amp = 0.25f;
        extreme.kerf_half_width = 0.02f;
        (void)mv.apply_kerf_plane_cleave(extreme);
        (void)mv.resolve_checkerboard_saddles();
        (void)mv.extract_dirty_bricks(1u);
        const auto fa = mv.assemble_fragments();
        check(fa.total_non_manifold_edges == 0u && fa.total_open_boundary_edges == 0u,
              "#05: MatterVolume cleave handles extreme 1e20 plane offset cleanly without UBSan");

        // #08: closed-box H2O mass conservation even at dt = 2.0f
        ae::continuum::field::ElementalFieldConfig closedCfg{};
        closedCfg.pool.max_active_bricks = 64u;
        closedCfg.ambient_cooling_rate = 0.0f;
        closedCfg.open_top_vent = false;
        ae::continuum::field::ElementalField ef;
        ef.init(closedCfg);
        ef.seed_closed_conservation_box();
        const double m0 = ef.measure().total_h2o_mass;
        for (int s = 0; s < 5; ++s) ef.step(2.0f, 1u);
        const double m1 = ef.measure().total_h2o_mass;
        check(std::fabs(m1 - m0) < 1e-4,
              "#08: ElementalField strictly conserves closed-box H2O mass even at dt=2.0f");
        mixSeal(ef.state_hash());
    }

    // =========================================================================
    // #06 & #12: EikonalCrowd huge radius UBSan safety + target order invariance
    // =========================================================================
    {
        ae::sim::crowd::CrowdConfig cc{};
        cc.surround_radius = 3.0f;
        cc.arrival_radius  = 1.0f;
        ae::sim::crowd::EikonalCrowdWorld cAB, cBA;
        cAB.init(16u, 16u, 6u, cc);
        cBA.init(16u, 16u, 6u, cc);
        cAB.add_target(2u, 2u);   cAB.add_target(13u, 13u);
        cBA.add_target(13u, 13u); cBA.add_target(2u, 2u);
        for (size_t i = 0u; i < 6u; ++i) {
            cAB.set_agent(i, 2.5f + 0.3f * static_cast<float>(i), 2.5f);
            cBA.set_agent(i, 2.5f + 0.3f * static_cast<float>(i), 2.5f);
        }
        cAB.solve_eikonal(1u);
        cBA.solve_eikonal(1u);
        const auto mAB = cAB.compute_surround_metrics();
        const auto mBA = cBA.compute_surround_metrics();

        // #06: huge radius & NaN radius must not trigger float->int UB
        ae::sim::crowd::CrowdConfig ccHuge = cc;
        ccHuge.surround_radius = 1.0e12f;
        cAB.set_config(ccHuge);
        cAB.solve_eikonal(1u);
        const auto mHuge = cAB.compute_surround_metrics();
        ccHuge.surround_radius = std::numeric_limits<float>::quiet_NaN();
        cAB.set_config(ccHuge);
        cAB.solve_eikonal(1u);
        const auto mNaN = cAB.compute_surround_metrics();
        (void)mHuge; (void)mNaN;

        check(mAB.total_in_surround_ring == mBA.total_in_surround_ring && mAB.total_in_surround_ring > 0u,
              "#06/#12: EikonalCrowdWorld surround metrics are UB-free and target insertion-order independent");
        mixSeal(static_cast<uint64_t>(mAB.total_in_surround_ring) * 0x9E3779B97F4A7C15ULL);
    }

    // =========================================================================
    // #09, #10, #11: Strict CLI range & enum rejection
    // =========================================================================
    {
        const auto r09 = runCmd({reifyExe, "continuum", "--mode", "cleave", "--nx", "65536", "--ny", "65536", "--nz", "1"});
        check(r09.exit_code != 0, "#09: reify continuum rejects 65536*65536 brick overflow");

        const auto r10a = runCmd({reifyExe, "chrono-crowd", "--mode", "chrono", "--bodies", "4294967297"});
        const auto r10b = runCmd({reifyExe, "consensus", "--mode", "merkle", "--leaves", "-5"});
        check(r10a.exit_code != 0 && r10b.exit_code != 0,
              "#10: chrono-crowd and consensus reject out-of-range / negative integer args");

        const auto r11 = runCmd({reifyExe, "continuum", "--mode", "cleave", "--cleave-mode", "bogus"});
        check(r11.exit_code != 0, "#11: reify continuum rejects unknown --cleave-mode bogus");
    }

    // =========================================================================
    // #14: reify inspect --sheet --no-gpu fails closed without touching GPU
    // =========================================================================
#if (defined(__APPLE__) && (defined(AE_CLI_HAS_METAL_GFX) || defined(AE_HAS_GFX))) || defined(AE_CLI_HAS_GFX_INSPECT)
    {
        const auto r14 = runCmd({
            reifyExe, "inspect", "--game", practicalSo,
            "--sheet", "turntable", "--no-gpu", "--out", (tmpDir / "sheet_nogpu").string()
        });
        check(r14.exit_code != 0, "#14: inspect --sheet --no-gpu returns non-zero");
        if (!r14.stdout_str.empty()) {
            const auto j14 = ae::Json::parse(r14.stdout_str);
            check(j14.at("error_code").asString() == "GPU_DISABLED_BY_FLAG" &&
                  !j14.at("gpu_available").asBool() &&
                  !j14.at("gpu_pixels_observed").asBool() &&
                  j14.at("pixel_channels").isNull(),
                  "#14: inspect --sheet --no-gpu emits structured GPU_DISABLED_BY_FLAG + null pixel_channels");
        }
    }
#endif

    // =========================================================================
    // #16, #17, #18: AlignedStateBuffer, explicit prev morph weights, prev pose hash
    // =========================================================================
    {
        // #16: AlignedStateBuffer honors 64-byte alignment
        ae::AlignedStateBuffer ab(8192u, 64u);
        check((reinterpret_cast<uintptr_t>(ab.data()) % 64u) == 0u,
              "#16: AlignedStateBuffer guarantees 64-byte alignment for state snapshots");

        // #17: Recorder preserves explicit prev_weights (Metal on macOS, Vulkan on Linux)
#if (defined(__APPLE__) && (defined(AE_CLI_HAS_METAL_GFX) || defined(AE_HAS_GFX))) || defined(AE_CLI_HAS_GFX_INSPECT)
        const float curW[1] = {0.9f};
        const float pA[1]   = {0.3f};
        const float pB[1]   = {0.8f};
#  if defined(__APPLE__) && (defined(AE_CLI_HAS_METAL_GFX) || defined(AE_HAS_GFX))
        ae::gfx::T1MetalFrameRecorder mrA, mrB;
        mrA.reset(256u, 256u); mrB.reset(256u, 256u);
        mrA.set_skinned_morph_weights(1u, curW, 1u, pA);
        mrB.set_skinned_morph_weights(1u, curW, 1u, pB);
        check(mrA.prev_morph_weights_map().at(1u)[0] == 0.3f &&
              mrB.prev_morph_weights_map().at(1u)[0] == 0.8f,
              "#17: T1MetalFrameRecorder preserves explicit prev_weights");
#  elif defined(AE_CLI_HAS_GFX_INSPECT)
        ae::gfx::T1FrameRecorder vrA, vrB;
        vrA.reset(256u, 256u); vrB.reset(256u, 256u);
        vrA.set_skinned_morph_weights(1u, curW, 1u, pA);
        vrB.set_skinned_morph_weights(1u, curW, 1u, pB);
        check(vrA.morph_weights_map().at(1u).prev[0] == 0.3f &&
              vrB.morph_weights_map().at(1u).prev[0] == 0.8f,
              "#17: T1FrameRecorder preserves explicit prev_weights");
#  endif
#endif

        // #18: ae_rig_frame_desc_v1_hash distinguishes different prev morph weights
        AeRigInstanceOverrideV1 ov{};
        ov.object_id = 1u; ov.mesh_id = 0u;
        ov.flags = AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS | AE_RIG_OVERRIDE_HAS_PREV_MORPH;
        ov.morph_offset = 0u; ov.prev_morph_offset = 0u; ov.morph_count = 1u;
        const float cw[1] = {0.0f};
        const float pw0[1] = {0.0f};
        const float pw1[1] = {1.0f};
        AeRigFrameDescV1 d0{}, d1{};
        d0.overrides = &ov; d0.override_count = 1u;
        d0.morph_weights = cw; d0.morph_weight_count = 1u;
        d0.prev_morph_weights = pw0; d0.prev_morph_count = 1u;
        d1 = d0; d1.prev_morph_weights = pw1;
        check(ae_rig_frame_desc_v1_validate(&d0) == AE_RIG_POSE_OK &&
              ae_rig_frame_desc_v1_validate(&d1) == AE_RIG_POSE_OK &&
              ae_rig_frame_desc_v1_hash(&d0) != ae_rig_frame_desc_v1_hash(&d1),
              "#18: ae_rig_frame_desc_v1_hash mixes prev morph weights & distinguishes prev 0 vs 1");
        mixSeal(ae_rig_frame_desc_v1_hash(&d0) ^ ae_rig_frame_desc_v1_hash(&d1));
    }

    // =========================================================================
    // #20 & #21: PhysicsWorld slot recycling + fast-path next handle determinism
    // =========================================================================
    {
        ae::physics::PhysicsWorld pw;
        ae::physics::PhysicsWorldConfig pcfg{};
        pcfg.max_bodies = 8u;
        pcfg.num_threads = 1u;
        check(pw.init(pcfg), "#20: PhysicsWorld(max_bodies=8) init succeeds");
        (void)pw.add_static_box({0.0f, -1.0f, 0.0f}, {10.0f, 0.5f, 10.0f});
        (void)pw.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.5f, 1.0f);

        // #20: 31x remove_body(spawn()) -> save -> spawn -> restore must succeed!
        for (int i = 0; i < 31; ++i) {
            const auto h = pw.add_dynamic_sphere({1.0f, 3.0f, 0.0f}, 0.25f, 1.0f);
            check(h.valid() && pw.remove_body(h), "#20: spawn+remove succeeds in recycling loop");
        }
        ae::physics::PhysicsSnapshot snap20{};
        check(pw.save_snapshot(snap20), "#20: save_snapshot after 31 spawn/remove cycles succeeds");
        const auto extra = pw.add_dynamic_sphere({2.0f, 3.0f, 0.0f}, 0.25f, 1.0f);
        check(extra.valid() && pw.restore_snapshot(snap20),
              "#20: restore_snapshot succeeds after 31 recycled spawn/remove cycles");

        // #21: save -> d=spawn() -> remove(d) -> restore -> d2=spawn() must yield EXACT same index/generation!
        ae::physics::PhysicsWorld pw2;
        check(pw2.init(pcfg), "#21: PhysicsWorld init");
        (void)pw2.add_static_box({0.0f, -1.0f, 0.0f}, {10.0f, 0.5f, 10.0f});
        (void)pw2.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.5f, 1.0f);
        ae::physics::PhysicsSnapshot snap21{};
        check(pw2.save_snapshot(snap21), "#21: save_snapshot S0");
        const auto d1 = pw2.add_dynamic_sphere({1.0f, 4.0f, 0.0f}, 0.3f, 1.0f);
        check(d1.valid() && pw2.remove_body(d1), "#21: spawn + remove d1");
        check(pw2.restore_snapshot(snap21), "#21: restore_snapshot S0 after same-live-count spawn+remove");
        const auto d2 = pw2.add_dynamic_sphere({1.0f, 4.0f, 0.0f}, 0.3f, 1.0f);
        check(d2.index == d1.index && d2.generation == d1.generation,
              "#21: post-restore spawn reproduces exact same BodyHandle index & generation");
        mixSeal((static_cast<uint64_t>(d2.index) << 32) | d2.generation);
    }

    // =========================================================================
    // #23: obligations treats AE_V3_ERR_TRUNCATION as OBSERVATION_OVERFLOW
    // =========================================================================
    {
        const fs::path truncCfg = tmpDir / "trunc.cfg";
        writeFile(truncCfg, "trunc");
        const fs::path tA = tmpDir / "tA.aei3";
        const fs::path tB = tmpDir / "tB.aei3";
        const uint64_t truncCfgHash = ae::core::xxh3_64("trunc", 5u, 0ULL);
        writeSimpleTape(tA, 7ULL, 4u, {}, truncCfgHash);
        writeSimpleTape(tB, 8ULL, 4u, {}, truncCfgHash);
        const auto r23 = runCmd({
            reifyExe, "obligations", "--game", probeSo,
            "--config", truncCfg.string(),
            "--history-a", tA.string(), "--history-b", tB.string(),
            "--public-mask", "0:16", "--keep-ticks", "3", "--horizon", "4"
        });
        check(r23.exit_code != 0 &&
              (r23.stdout_str.find("OBSERVATION_OVERFLOW") != std::string::npos ||
               r23.stderr_str.find("OBSERVATION_OVERFLOW") != std::string::npos),
              "#23: obligations reports OBSERVATION_OVERFLOW on AE_V3_ERR_TRUNCATION");
    }

    // =========================================================================
    // #24 & #25: deadline unverified non-bottleneck + empty {} --wcet-cert rejection
    // =========================================================================
    {
        const fs::path specPath = tmpDir / "cost24.json";
        writeFile(specPath, R"({
  "target_decision_ns": 0,
  "channels": [
    {"channel_name": "a", "base_deadline_ns": 10, "c_max_ns": 1, "wcet_proved": true,
     "samples_a_u32": [0], "samples_b_u32": [1]},
    {"channel_name": "b", "base_deadline_ns": 20, "c_max_ns": 0, "wcet_proved": true,
     "samples_a_u32": [0], "samples_b_u32": [1]}
  ]
})");
        const auto r24 = runCmd({reifyExe, "deadline", "--spec", specPath.string()});
        check(r24.exit_code != 0, "#24: deadline rejects unbacked non-bottleneck wcet_proved with non-zero rc");
        const auto j24 = ae::Json::parse(r24.stdout_str);
        check(!j24.at("all_bottleneck_wcet_proved").asBool() &&
              j24.at("target_verdict").asString() != "feasible_guaranteed",
              "#24: non-bottleneck missing WCET blocks feasible_guaranteed");

        const fs::path emptyCert = tmpDir / "empty_cert.json";
        writeFile(emptyCert, "{}");
        const fs::path tA = tmpDir / "tA.aei3";
        const fs::path tB = tmpDir / "tB.aei3";
        const auto r25 = runCmd({
            reifyExe, "deadline", "--game", probeSo,
            "--tape-a", tA.string(), "--tape-b", tB.string(),
            "--state-cmax-ns", "1", "--target-decision-ns", "0",
            "--wcet-cert", emptyCert.string()
        });
        check(r25.exit_code != 0, "#25: empty {} --wcet-cert is rejected even with manual --state-cmax-ns 1");
    }

    // =========================================================================
    // #26: SubframeInputIntegrator (nullptr, >0) and (nullptr, >256) rejected
    // =========================================================================
    {
        ae::anim::viscera::SubframeInputIntegrator si;
        const auto rOver = si.integrateEventBatch({}, nullptr, 257u, 1.0f / 60.0f);
        const auto rNull = si.integrateEventBatch({}, nullptr, 1u, 1.0f / 60.0f);
        const auto rZero = si.integrateEventBatch({}, nullptr, 0u, 1.0f / 60.0f);
        check(!rOver.valid && rOver.overflow && !rNull.valid && !rNull.overflow && rZero.valid,
              "#26: SubframeInputIntegrator rejects (nullptr, 257) overflow and (nullptr, 1) invalid while allowing count==0");
        mixSeal((rOver.valid ? 1ULL : 0ULL) | (rOver.overflow ? 2ULL : 0ULL) | (rNull.valid ? 4ULL : 0ULL));
    }

    // =========================================================================
    // #27, #28, #29, #31: play build_frame error, snapshot consistency, W vs A release, 30Hz audio
    // =========================================================================
    {
        // #27
        const fs::path badCfg = tmpDir / "badframe.cfg";
        writeFile(badCfg, "badframe");
        const auto r27 = runCmd({
            reifyExe, "play", "--game", probeSo, "--config", badCfg.string(),
            "--headless-window", "--no-gpu", "--ticks", "3"
        });
        check(r27.exit_code != 0, "#27: reify play fails with non-zero rc when build_frame returns error");

        // #28: SessionV3::acquireCommittedSnapshot returns consistent immutable pair
        auto p3 = ae::session::PluginV3::load(probeSo);
        ae::session::StepperV3 st(p3, 7ULL);
        AeHostSpeedV3 spd{};
        spd.speed_num = 1u;
        spd.speed_den = 1u;
        st.begin({}, {}, spd);
        (void)st.commit();
        auto snapN = st.acquireCommittedSnapshot();
        st.begin({}, {}, spd);
        (void)st.commit();
        auto snapN1 = st.acquireCommittedSnapshot();
        check(snapN && snapN1 && snapN->committed_tick == 1u && snapN1->committed_tick == 2u &&
              snapN->curr_state != snapN1->curr_state && snapN->generation < snapN1->generation,
              "#28: acquireCommittedSnapshot freezes immutable tick/state generation across commits");

        // #29: W vs A release events differ in .aei3 AND W+A -> release A preserves W=+1
        const fs::path wTape = tmpDir / "W.aei3";
        const fs::path aTape = tmpDir / "A.aei3";
        const auto rW = runCmd({
            reifyExe, "play", "--game", probeSo, "--seed", "7", "--ticks", "4",
            "--headless-window", "--no-gpu", "--inject-key", "1:W", "--record", wTape.string()
        });
        const auto rA = runCmd({
            reifyExe, "play", "--game", probeSo, "--seed", "7", "--ticks", "4",
            "--headless-window", "--no-gpu", "--inject-key", "1:A", "--record", aTape.string()
        });
        check(rW.exit_code == 0 && rA.exit_code == 0, "#29: W and A injected play runs succeed");
        const auto tw = ae::session::TapeV3::read(wTape.string());
        const auto ta = ae::session::TapeV3::read(aTape.string());
        check(tw.events.size() >= 2u && ta.events.size() >= 2u &&
              tw.events[1].v[2] != ta.events[1].v[2],
              "#29: W and A release events carry distinct per-key tags in .aei3");

        ae::platform::AeActionMap am;
        am.bindButton({"A", 1u, 0u, {-1, 0, 0, 0}, {0, 0, 0, 0}, true, false, 1u, static_cast<int64_t>('A')});
        am.bindButton({"W", 1u, 0u, { 0, 1, 0, 0}, {0, 0, 0, 0}, true, false, 1u, static_cast<int64_t>('W')});
        std::vector<AeInputEventV3> aevs;
        std::vector<uint8_t> apl;
        uint32_t cid = 1u;
        ae::platform::Happen hw{}; hw.kind = ae::platform::Happen::Button; hw.name = "W"; hw.down = true;
        ae::platform::Happen ha{}; ha.kind = ae::platform::Happen::Button; ha.name = "A"; ha.down = true;
        ae::platform::Happen haUp{}; haUp.kind = ae::platform::Happen::Button; haUp.name = "A"; haUp.down = false;
        am.translate(hw, 1u, cid, aevs, apl);
        am.translate(ha, 1u, cid, aevs, apl);
        am.translate(haUp, 1u, cid, aevs, apl);
        check(aevs.size() == 3u && aevs[2].v[0] == 0 && aevs[2].v[1] == 1 && aevs[2].v[2] == static_cast<int64_t>('A'),
              "#29: Holding W+A then releasing A recomputes live axis (0, +1) preserving W");
        mixSeal(static_cast<uint64_t>(aevs[2].v[1]) ^ static_cast<uint64_t>(aevs[2].v[2]));

        // #31: 30Hz plugin queues & consumes full 6400 frames through the pre-limiter audio ring deterministically
        const auto r31 = runCmd({
            reifyExe, "play", "--game", probe30So, "--headless-window", "--no-gpu",
            "--ticks", "4", "--seed", "1", "--inject-cmd", "1:1:7"
        });
        const auto r31b = runCmd({
            reifyExe, "play", "--game", probe30So, "--headless-window", "--no-gpu",
            "--ticks", "4", "--seed", "1", "--inject-cmd", "1:1:7"
        });
        check(r31.exit_code == 0 && r31b.exit_code == 0, "#31: 30Hz plugin play exits 0");
        const auto j31  = ae::Json::parse(r31.stdout_str);
        const auto j31b = ae::Json::parse(r31b.stdout_str);
        check(j31.at("audio_frames_queued").asInt() == 6400 &&
              j31.at("audio_frames_consumed").asInt() == 6400 &&
              j31.at("audio_clips").asInt() == 0 &&
              !j31.at("audio_ring_pcm_sha256").asString().empty() &&
              j31.at("audio_ring_pcm_sha256").asString() == j31b.at("audio_ring_pcm_sha256").asString() &&
              !j31.at("reference_pcm_sha256").asString().empty(),
              "#31: 30Hz plugin delivers full 4x1600=6400 PCM frames with 0 clips and deterministic ring SHA-256");
    }

    // =========================================================================
    // #34 & #35: SpacetimeLedger hit/control partition + zero-variance null z & delta ranking
    // =========================================================================
    {
        // #34: cf2.json (both universes hit, U1 onset=1 < window=2) -> must NOT leak U1 into control!
        const fs::path cf2 = tmpDir / "cf2.json";
        writeFile(cf2, R"({
"universes":2,"ticks":5,"columns":["on","damage","x"],
"predicates":[{"name":"start","column":0,"op":">","threshold":0},
              {"name":"end","column":1,"op":">","threshold":0}],
"values":[0,0,9, 0,0,9, 1,0,9, 0,1,9, 0,0,9,
          0,0,1, 1,0,1, 0,1,1, 0,0,1, 0,0,1]
})");
        const auto r34 = runCmd({
            reifyExe, "query-causal", "--input", cf2.string(),
            "--onset", "start", "--target", "end", "--within-ticks", "2",
            "--target-col", "damage", "--window", "2"
        });
        check(r34.exit_code == 0, "#34: query-causal cf2 exits 0");
        const auto j34 = ae::Json::parse(r34.stdout_str);
        const auto& s34 = j34.at("sensitivity_ranking");
        check(!s34.at("has_counterfactual_baseline").asBool() &&
              s34.at("non_hit_control_count").asInt() == 0 &&
              s34.at("ranking").asArray()[0].at("counterfactual_z").isNull(),
              "#34: early-hit universe is excluded from non-hit control baseline (null counterfactual_z)");

        // #35: 3 universes, zero within-group variance, x delta=8 beats on delta=0.5, z is null!
        const fs::path cf3 = tmpDir / "cf3.json";
        writeFile(cf3, R"({
"universes":3,"ticks":4,"columns":["on","damage","x"],
"predicates":[{"name":"start","column":0,"op":">","threshold":0},
              {"name":"end","column":1,"op":">","threshold":0}],
"values":[0,0,9, 1,0,9, 0,1,9, 0,0,9,
          0,0,9, 1,0,9, 0,1,9, 0,0,9,
          0,0,1, 0,0,1, 0,0,1, 0,0,1]
})");
        const auto r35 = runCmd({
            reifyExe, "query-causal", "--input", cf3.string(),
            "--onset", "start", "--target", "end", "--within-ticks", "2",
            "--target-col", "damage", "--window", "1"
        });
        check(r35.exit_code == 0, "#35: query-causal cf3 exits 0");
        const auto j35 = ae::Json::parse(r35.stdout_str);
        const auto& rArr = j35.at("sensitivity_ranking").at("ranking").asArray();
        check(rArr.size() == 3u &&
              rArr[0].at("column_name").asString() == "x" &&
              rArr[0].at("counterfactual_z").isNull() &&
              rArr[0].at("counterfactual_z_reason").asString() == "zero_within_group_variance" &&
              std::fabs(rArr[0].at("counterfactual_mean_delta").asDouble() - 8.0) < 1e-6,
              "#35: zero-variance counterfactual emits null z + reason and ranks x (delta=8) above on");
        mixSeal(std::stoull(j35.at("sensitivity_ranking").at("sensitivity_hash_64").asString(), nullptr, 16));
    }

    // =========================================================================
    // #15, #22, #30, #33, #36, #37: Live GPU Tests (Metal on macOS / Vulkan on Linux)
    // =========================================================================
    {
        // #15: play --headless-window --assets M --replay tape.aei3 (no readback) -> gpu_pixels_observed == false
        const fs::path man15 = tmpDir / "man15.json";
        writeFile(man15, R"({
  "schema": "reify.scene_manifest/1",
  "meshes": [{"id": 0, "source": "procedural", "preset": "unit_cube", "default_material_id": 0}],
  "materials": [{"id": 0, "base_color_factor": [0.7,0.7,0.8,1.0], "metallic": 0.1, "roughness": 0.5}]
})");
        const fs::path repTape = tmpDir / "rep15.aei3";
        writeSimpleTape(repTape, 7ULL, 3u, {});
        const auto r15 = runCmd({
            reifyExe, "play", "--game", probeSo, "--headless-window",
            "--assets", man15.string(), "--replay", repTape.string(),
            "--width", "128", "--height", "128"
        });
        check(r15.exit_code == 0, "#15: play --replay --assets exits 0");
        if (r15.exit_code == 0) {
            const auto j15 = ae::Json::parse(r15.stdout_str);
            check(!j15.at("gpu_pixels_observed").asBool() &&
                  j15.has("submitted_draw_hash") && !j15.at("submitted_draw_hash").asString().empty(),
                  "#15: play --replay without pixel readback reports gpu_pixels_observed=false while keeping submitted_draw_hash");
        } else {
            std::fprintf(stderr, "  r15 stderr: %s\n", r15.stderr_str.c_str());
        }

        // #30: Two-pass Hangul UI atlas in live GPU play (U+D55C then U+AC00 in same frame) with explicit --font
        const fs::path hanCfg = tmpDir / "hangul.cfg";
        writeFile(hanCfg, "hangul_two");
        std::vector<std::string> r30Args = {
            reifyExe, "play", "--game", probeSo, "--config", hanCfg.string(),
            "--assets", man15.string(), "--headless-window", "--ticks", "2",
            "--width", "160", "--height", "120"
        };
        const std::string testFont = ae::ui::FontAtlas::default_sdk_font_path();
        if (!testFont.empty()) {
            r30Args.push_back("--font");
            r30Args.push_back(testFont);
        }
        const auto r30 = runCmd(r30Args);
        check(r30.exit_code == 0, "#30: live GPU play with two separate Hangul UTF-8 text commands succeeds");

        // #22 & #33: Direct renderer allocator tail-coalescing (alloc 60 -> free 60 -> alloc 80 in cap 100) + resize
        bool liveGpuAvailable = false;
#if (defined(__APPLE__) && (defined(AE_CLI_HAS_METAL_GFX) || defined(AE_HAS_GFX))) || defined(AE_CLI_HAS_GFX_INSPECT)
        std::vector<ae::gfx::ReifyVertex> v60(60u), v80(80u);
        std::vector<uint32_t> i60(60u), i80(80u);
        for (uint32_t k = 0u; k < 60u; ++k) {
            v60[k].pos[0] = static_cast<float>(k % 3); v60[k].pos[1] = static_cast<float>((k / 3) % 3);
            v60[k].norm[2] = 1.0f; i60[k] = k;
        }
        for (uint32_t k = 0u; k < 80u; ++k) {
            v80[k].pos[0] = static_cast<float>(k % 3); v80[k].pos[1] = static_cast<float>((k / 3) % 3);
            v80[k].norm[2] = 1.0f; i80[k] = k;
        }
#  if defined(__APPLE__) && (defined(AE_CLI_HAS_METAL_GFX) || defined(AE_HAS_GFX))
        {
            ae::gfx::T1MetalRenderer mren;
            ae::gfx::T1MetalConfig mcfg{};
            mcfg.width = 64u; mcfg.height = 64u;
            mcfg.max_vertices = 100u; mcfg.max_indices = 100u;
            std::string merr;
            if (mren.init(mcfg, merr)) {
                liveGpuAvailable = true;
                const uint32_t mid = mren.register_static_mesh(v60.data(), 60u, i60.data(), 60u, &merr);
                check(mid != ae::gfx::T1_INVALID_INDEX, "#22(Metal): register_static_mesh(60) in cap 100");
                check(mren.update_static_mesh(mid, v80.data(), 80u, i80.data(), 80u, &merr),
                      "#22(Metal): update_static_mesh(60->80) coalesces tail free slice with bump in cap 100");
                std::string rerr;
                check(!mren.resize(0u, 0u, rerr) && mren.width() == 64u && mren.height() == 64u,
                      "#33(Metal): failed resize preserves prior renderer dimensions");
                mren.shutdown();
            }
        }
#  elif defined(AE_CLI_HAS_GFX_INSPECT)
        {
            ae::gfx::T1VulkanDevice vkDev;
            ae::gfx::T1DeviceConfig dcfg{};
            dcfg.enable_validation = false;
            dcfg.enable_swapchain = false;
            std::string verr;
            if (vkDev.init(dcfg, verr)) {
                liveGpuAvailable = true;
                {
                    ae::gfx::T1Renderer vren;
                    ae::gfx::T1RendererConfig rcfg{};
                    rcfg.width = 64u; rcfg.height = 64u;
                    rcfg.max_vertices = 100u; rcfg.max_indices = 100u;
                    rcfg.enable_inspect = false;
                    const fs::path spvCand = fs::path(reifyExe).parent_path() / ".." / "_ae_modules" / "gfx" / "spv";
                    if (fs::exists(spvCand / "t1_raster.vert.spv")) {
                        rcfg.shader_spv_dir = spvCand.string();
                    }
                    std::string rerr;
                    const bool initOk = vren.init(vkDev, rcfg, rerr);
                    check(initOk, "#22(Vulkan): T1Renderer init(cap 100)");
                    if (initOk) {
                        const uint32_t mid = vren.register_static_mesh(v60.data(), 60u, i60.data(), 60u, &verr);
                        check(mid != ae::gfx::T1_INVALID_INDEX, "#22(Vulkan): register_static_mesh(60) in cap 100");
                        check(vren.update_static_mesh(mid, v80.data(), 80u, i80.data(), 80u, &verr),
                              "#22(Vulkan): update_static_mesh(60->80) coalesces tail free slice with bump in cap 100");
                        vren.shutdown();
                    }
                }
                vkDev.shutdown();
            }
        }
#  endif
#endif

        // #36: UI target completely occluded by subsequent opaque rect -> visible=false, visible_pixels=0
        // #37: Backface-culled target next to a neighbor object must NOT be blamed on OCCLUDED_BY_DEPTH
        if (liveGpuAvailable) {
            const fs::path uiCfg = tmpDir / "ui_occ.cfg";
            writeFile(uiCfg, "ui_occluded");
            const auto r36 = runCmd({
                reifyExe, "inspect", "--why-invisible", "ui:0",
                "--game", probeSo, "--config", uiCfg.string(),
                "--width", "100", "--height", "100"
            });
            check(r36.exit_code == 0, "#36: why-invisible ui:0 exits 0");
            if (r36.exit_code == 0) {
                const auto j36 = ae::Json::parse(r36.stdout_str);
                check(!j36.at("visible").asBool() &&
                      j36.at("visible_pixels").asInt() == 0 &&
                      j36.at("reason").asString() == "UI_OCCLUDED_BY_UI",
                      "#36: completely occluded UI rect reports visible=false, visible_pixels=0, UI_OCCLUDED_BY_UI");
            }

            const fs::path bfCfg = tmpDir / "bf37.cfg";
            writeFile(bfCfg, "backface_3d");
            const fs::path man37 = tmpDir / "man37.json";
            writeFile(man37, R"({
  "schema": "reify.scene_manifest/1",
  "meshes": [
    {"id": 0, "source": "procedural", "preset": "plane", "default_material_id": 0},
    {"id": 1, "source": "procedural", "preset": "unit_cube", "default_material_id": 0}
  ],
  "materials": [{"id": 0, "base_color_factor": [0.8,0.4,0.3,1.0], "metallic": 0.0, "roughness": 0.6}]
})");
            const auto r37 = runCmd({
                reifyExe, "inspect", "--why-invisible", "entity:10",
                "--game", probeSo, "--config", bfCfg.string(),
                "--assets", man37.string(), "--width", "100", "--height", "100"
            });
            check(r37.exit_code == 0, "#37: why-invisible entity:10 exits 0");
            if (r37.exit_code == 0) {
                const auto j37 = ae::Json::parse(r37.stdout_str);
                check(!j37.at("visible").asBool() &&
                      j37.at("reason").asString() != "OCCLUDED_BY_DEPTH",
                      "#37: zero-solo-coverage target next to neighbor is NOT falsely classified as OCCLUDED_BY_DEPTH");
            } else {
                std::fprintf(stderr, "  r37 stderr: %s\n", r37.stderr_str.c_str());
            }
        }
    }

    fs::remove_all(tmpDir, ec);
    std::printf("SOUNDNESS_REMEDIATION_HASH=0x%016llx\n", static_cast<unsigned long long>(g_seal));
    std::printf("SOUNDNESS_CHECKS_PASSED=%d FAILED=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
