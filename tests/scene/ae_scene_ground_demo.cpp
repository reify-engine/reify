// tests/scene/ae_scene_ground_demo.cpp — Unified ae::scene 180-frame (3s @ 60Hz) Runtime Determinism & IK Integration Demo
// Exercises:
//   - ae::geo high-density watertight 3D humanoid (>= 20,000 tris, nm=0/open=0/deg=0/invN=0)
//   - fastgltf 32-bone GLB round-trip export & load
//   - ae::anim 32-bone DQS skinning + closed-loop 2-Bone Foot-Lock IK across flat/slope/stairs/grate/snow
//   - ae::scene::SceneFramePacket binary serialization + XXH3-64 integrity verification
//   - Dual renderer bridges: ae::gfx (meshlets + 32-bone DQS) & engine/rt_gfx (RTGI vertices/lights)
//   - Deterministic offscreen ground-contact RGB8 observation frame (PNG)
//   - 1T == 8T bit-exact verification and 4 fault-injection modes (float, slip, lowpoly, noshadow)

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/scene/frame_packet.hpp"
#include "ae/scene/ground_field.hpp"
#include "ae/scene/renderer_bridge.hpp"
#include "ae/scene/skinned_actor.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

enum class FaultMode {
    None = 0,
    Float80mm,
    SlipNoIk,
    LowDetail400,
    NoContactShadow
};

struct DemoRunResult {
    bool ok = false;
    uint32_t frames = 0;
    uint32_t actor_tris = 0;
    uint32_t actor_verts = 0;
    uint32_t actor_bones = 0;
    bool watertight = false;
    int nm = 0, open = 0, deg = 0, inv_n = 0;

    float max_abs_vertical_err_mm = 0.0f;
    float max_float_mm = -1e9f;
    float min_sink_mm = 1e9f;
    float max_stance_slip_mm = 0.0f;
    float min_contact_attenuation = 1.0f;

    uint32_t gfx_meshlet_count = 0;
    uint64_t gfx_bridge_xxh3 = 0;
    uint64_t rt_bridge_xxh3 = 0;
    uint64_t stream_xxh3_64 = 0;
    uint64_t obs_rgb_xxh3_64 = 0;
    double elapsed_ms = 0.0;

    std::vector<uint8_t> packet_stream;
    ae::scene::GroundContactObservationFrame final_obs;
    std::vector<ae::scene::FootShadowPixelRoi> final_rois;
    uint32_t final_stance_mask = 0;
};

std::string toHex64(uint64_t v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

// Deterministic 180-frame (3s @ 60Hz) locomotion + tactical crouch-cover schedule
// Traverses flat -> slope -> stairs -> metal grate -> packed snow field (z from 0.2 m to 7.2 m)
ae::scene::ActorLocomotionCmd buildFrameCommand(uint32_t frame, FaultMode fault) {
    ae::scene::ActorLocomotionCmd cmd{};
    const float t = static_cast<float>(frame) / 60.0f;

    // 0.0s..2.3s (frames 0..137): steady tactical advance across flat, slope, stairs, grate, into snow (z = 0.25..4.95m)
    // 2.3s..3.0s (frames 138..179): crouched tactical cover posture in snow field
    const float walk_end_t = 2.30f;
    const float v_max = 2.25f; // realistic brisk tactical advance (~4.73m total travel)
    float z = 0.25f;
    float speed = 0.0f;
    float crouch = 0.0f;
    float phase = 0.0f;

    if (t <= walk_end_t) {
        if (t < 0.20f) {
            const float u = t / 0.20f;
            speed = v_max * u;
            z = 0.25f + 0.5f * v_max * t * u;
        } else if (t < 2.10f) {
            speed = v_max;
            z = 0.25f + 0.5f * v_max * 0.20f + v_max * (t - 0.20f);
        } else {
            const float dt_dec = t - 2.10f;
            const float u = dt_dec / 0.20f;
            speed = v_max * (1.0f - u);
            z = 0.25f + 0.5f * v_max * 0.20f + v_max * 1.90f +
                v_max * dt_dec - 0.5f * v_max * dt_dec * u;
        }
        cmd.root_x = 0.14f * ae::core::det_sin(t * 1.4f);
        cmd.root_yaw_rad = 0.05f * ae::core::det_cos(t * 1.4f);
        // Cadence: 3.6 cycles/sec -> ~0.14s single-foot stance -> ~0.31m horizontal span (well inside 0.80m leg reach!)
        const float gait_cycles = t * 3.60f;
        phase = gait_cycles - ae::core::det_floor(gait_cycles);
        crouch = (t > 1.95f) ? std::clamp((t - 1.95f) / 0.35f, 0.0f, 1.0f) : 0.0f;
    } else {
        // Crouched behind cover in packed snow zone (z ~= 4.97 m), both feet firmly planted!
        z = 0.25f + 0.5f * v_max * 0.20f + v_max * 1.90f + 0.5f * v_max * 0.20f;
        cmd.root_x = 0.14f * ae::core::det_sin(walk_end_t * 1.4f);
        cmd.root_yaw_rad = 0.05f * ae::core::det_cos(walk_end_t * 1.4f);
        speed = 0.0f;
        crouch = 1.0f;
        phase = 0.0f;
    }

    cmd.root_z = z;
    cmd.speed_mps = speed;
    cmd.crouch_weight = crouch;
    cmd.walk_phase = phase;

    if (speed < 0.10f) {
        // Double-support cover stance (both feet locked on snow!)
        cmd.lock_left = true;
        cmd.lock_right = true;
    } else {
        // Alternating crisp stance/swing gait with brief double-support handover:
        // Left stance: phase in [0.00, 0.54], Right stance: phase in [0.50, 1.00] | [0.00, 0.04]
        cmd.lock_left  = (phase <= 0.54f);
        cmd.lock_right = (phase >= 0.50f || phase <= 0.04f);
    }

    if (fault == FaultMode::Float80mm) {
        cmd.inject_float_offset_m = 0.08f; // Fault 1: forced +80 mm floating
    } else if (fault == FaultMode::SlipNoIk) {
        cmd.disable_foot_lock_ik = true;   // Fault 2: disable 2-Bone Foot-Lock IK (skating slip!)
    }
    return cmd;
}

DemoRunResult runSimulation(
    ae::scene::SkinnedActorInstance& actor,
    const ae::scene::GroundField& ground,
    uint32_t total_frames,
    int num_threads,
    FaultMode fault) {

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    actor.resetIkState();

    DemoRunResult res{};
    res.frames = total_frames;
    res.actor_tris = actor.topology().triangle_count;
    res.actor_verts = actor.topology().vertex_count;
    res.actor_bones = actor.topology().active_bone_count;
    res.watertight = actor.topology().watertight;
    res.nm = actor.topology().non_manifold_edges;
    res.open = actor.topology().open_edges;
    res.deg = actor.topology().degenerate_tris;
    res.inv_n = actor.topology().inverted_normal_tris;

    const float dt = 1.0f / 60.0f;
    const bool enable_shadow = (fault != FaultMode::NoContactShadow);

    // Track visited surface kinds across 180 frames
    std::string ser_err;
    ae::scene::SceneFramePacket pkt;
    ae::scene::GfxBridgePacket gfx_pkt;
    ae::scene::RtGfxBridgePacket rt_pkt;
    ae::scene::GroundContactObservationFrame obs;

    for (uint32_t f = 0; f < total_frames; ++f) {
        const auto cmd = buildFrameCommand(f, fault);
        AeFootContactTelemetry ft{};
        actor.stepAndSkin(f, ground, cmd, dt, num_threads, ft);

        AeSceneCamera cam{};
        cam.position[0] = cmd.root_x + 3.2f;
        cam.position[1] = actor.rootPos().y + 2.4f;
        cam.position[2] = cmd.root_z - 3.6f;
        cam.fov_y_deg = 36.0f;
        cam.target[0] = cmd.root_x;
        cam.target[1] = actor.rootPos().y + 0.9f;
        cam.target[2] = cmd.root_z;
        cam.z_near = 0.1f;
        cam.z_far = 120.0f;
        cam.up[0] = 0.0f; cam.up[1] = 1.0f; cam.up[2] = 0.0f;
        cam.width = 1280u;
        cam.height = 720u;
        cam.aspect = 1280.0f / 720.0f;
        cam.exposure = 1.15f;

        pkt.beginFrame(f, f, static_cast<float>(f) * dt, dt, cam);

        AeSceneLight sun{};
        sun.position[0] = 8.0f; sun.position[1] = 16.0f; sun.position[2] = 6.0f;
        sun.radius = 0.5f;
        sun.direction[0] = -0.35f; sun.direction[1] = -0.88f; sun.direction[2] = -0.32f;
        sun.range = 80.0f;
        sun.color[0] = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.90f;
        sun.intensity = 3.2f;
        sun.light_type = AE_SCENE_LIGHT_DIRECTIONAL;
        sun.cos_inner = 0.9f; sun.cos_outer = 0.8f; sun.volumetric = 0.0f;
        pkt.addLight(sun);

        pkt.addSkinnedActor(actor, ft);

        // Render deterministic offscreen ground-contact observation frame on key frames (and update shadow telemetry)
        // Compute analytic/observed shadow telemetry every frame via lightweight 64x64 pass and full 256x256 on final frame!
        const bool is_final = (f + 1u == total_frames);
        const uint32_t obs_dim = is_final ? 256u : 64u;
        ae::scene::renderGroundContactObservation(pkt, ground, enable_shadow, obs_dim, obs_dim, obs, &pkt.foot_telemetry);

        const auto& updated_ft = pkt.foot_telemetry[0];
        auto accumFoot = [&](bool stance, float raw_err, float slip, float atten) {
            if (!stance) return;
            if (raw_err > res.max_float_mm) res.max_float_mm = raw_err;
            if (raw_err < res.min_sink_mm) res.min_sink_mm = raw_err;
            if (std::fabs(raw_err) > res.max_abs_vertical_err_mm) {
                res.max_abs_vertical_err_mm = std::fabs(raw_err);
            }
            if (slip > res.max_stance_slip_mm) res.max_stance_slip_mm = slip;
            if (atten < res.min_contact_attenuation) res.min_contact_attenuation = atten;
        };
        accumFoot((updated_ft.stance_mask & AE_STANCE_LEFT) != 0u,
                  updated_ft.foot_l_vertical_err_mm,
                  updated_ft.foot_l_stance_slip_mm,
                  updated_ft.foot_l_contact_attenuation);
        accumFoot((updated_ft.stance_mask & AE_STANCE_RIGHT) != 0u,
                  updated_ft.foot_r_vertical_err_mm,
                  updated_ft.foot_r_stance_slip_mm,
                  updated_ft.foot_r_contact_attenuation);

        if (!ae::scene::SceneFramePacket::appendToStream(res.packet_stream, pkt, ser_err)) {
            std::cerr << "ERROR serializing frame " << f << ": " << ser_err << "\n";
            return res;
        }

        if (is_final) {
            // Verify packet deserialize round-trip & dual renderer bridges (ae::gfx + engine/rt_gfx)
            std::vector<uint8_t> one_bytes;
            ae::scene::SceneFramePacket roundtrip;
            if (!pkt.serialize(one_bytes, ser_err) ||
                !ae::scene::SceneFramePacket::deserialize(one_bytes.data(), one_bytes.size(), roundtrip, ser_err)) {
                std::cerr << "ERROR roundtrip verifying final SceneFramePacket: " << ser_err << "\n";
                return res;
            }
            ae::scene::exportToGfxBridge(roundtrip, gfx_pkt);
            ae::scene::exportToRtGfxBridge(roundtrip, rt_pkt);
            res.gfx_meshlet_count = static_cast<uint32_t>(gfx_pkt.meshlets.size());
            res.gfx_bridge_xxh3 = gfx_pkt.bridge_xxh3_64;
            res.rt_bridge_xxh3 = rt_pkt.bridge_xxh3_64;
            res.final_obs = obs;
            res.final_rois = obs.foot_rois;
            res.final_stance_mask = updated_ft.stance_mask;
            res.obs_rgb_xxh3_64 = obs.rgb_xxh3_64;
        }
    }

    res.stream_xxh3_64 = ae::core::xxh3_64(res.packet_stream.data(), res.packet_stream.size(),
                                           ae::scene::kScenePacketXxh3Seed);
    res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    res.ok = true;
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_dir;
    std::string load_glb_path;
    std::string fault_str = "none";
    int num_threads = 8;
    uint32_t frames = 180;
    bool check_1t_8t = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--load-glb" && i + 1 < argc) load_glb_path = argv[++i];
        else if (a == "--fault" && i + 1 < argc) fault_str = argv[++i];
        else if (a == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
        else if (a == "--frames" && i + 1 < argc) frames = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--check-1t-8t") check_1t_8t = true;
    }

    FaultMode fault = FaultMode::None;
    if (fault_str == "none") fault = FaultMode::None;
    else if (fault_str == "float") fault = FaultMode::Float80mm;
    else if (fault_str == "slip") fault = FaultMode::SlipNoIk;
    else if (fault_str == "lowpoly") fault = FaultMode::LowDetail400;
    else if (fault_str == "noshadow") fault = FaultMode::NoContactShadow;
    else {
        std::cerr << "Unknown --fault mode: " << fault_str << "\n";
        return 2;
    }

    const auto ground = ae::scene::GroundField::makeStandardCourse();
    ae::scene::SkinnedActorInstance actor;
    std::string err;

    if (fault == FaultMode::LowDetail400) {
        auto low_rig = ae::scene::SkinnedActorInstance::buildLowDetailFaultMannequin();
        ae::scene::ActorValidationPolicy allow_fault{};
        allow_fault.allow_fault_injection = true;
        if (!ae::scene::SkinnedActorInstance::createFromRiggedCharacter(1u, low_rig, actor, err, allow_fault)) {
            std::cerr << "ERROR building Fault 3 low-detail actor: " << err << "\n";
            return 1;
        }
    } else if (!load_glb_path.empty()) {
        if (!ae::scene::SkinnedActorInstance::createFromGlb(1u, load_glb_path, actor, err)) {
            std::cerr << "ERROR loading GLB actor: " << err << "\n";
            return 1;
        }
    } else {
        auto rig = ae::scene::SkinnedActorInstance::buildStandardHighDetailHumanoid(168, 24000, num_threads);
        if (!ae::scene::SkinnedActorInstance::createFromRiggedCharacter(1u, rig, actor, err)) {
            std::cerr << "ERROR creating high-detail actor: " << err << "\n";
            return 1;
        }
    }

    // Verify SkinnedActorInstance rejects low-detail mannequin when strict policy is active
    {
        auto bad_rig = ae::scene::SkinnedActorInstance::buildLowDetailFaultMannequin();
        ae::scene::SkinnedActorInstance bad_actor;
        std::string bad_err;
        if (ae::scene::SkinnedActorInstance::createFromRiggedCharacter(99u, bad_rig, bad_actor, bad_err)) {
            std::cerr << "ERROR: SkinnedActorInstance failed to reject 400-tri mannequin under default policy!\n";
            return 1;
        }
    }

    const DemoRunResult run = runSimulation(actor, ground, frames, num_threads, fault);
    if (!run.ok) return 1;

    bool det_1t_8t_match = true;
    uint64_t hash_1t = run.stream_xxh3_64;
    uint64_t hash_8t = run.stream_xxh3_64;
    if (check_1t_8t) {
        const DemoRunResult r1 = runSimulation(actor, ground, frames, 1, fault);
        const DemoRunResult r8 = runSimulation(actor, ground, frames, 8, fault);
        hash_1t = r1.stream_xxh3_64;
        hash_8t = r8.stream_xxh3_64;
        det_1t_8t_match = (r1.ok && r8.ok &&
                           r1.stream_xxh3_64 == r8.stream_xxh3_64 &&
                           r1.packet_stream == r8.packet_stream &&
                           r1.obs_rgb_xxh3_64 == r8.obs_rgb_xxh3_64);
    }

    // Write pure ae::scene runtime determinism & IK solver artifacts if --out specified
    if (!out_dir.empty()) {
        fs::create_directories(out_dir);

        // 1. Export real skinned GLB & verify fastgltf round-trip for normal runs
        const fs::path glb_path = fs::path(out_dir) / "actor_mesh.glb";
        if (!actor.exportSkinnedGlb(glb_path.string(), err)) {
            std::cerr << "ERROR exporting actor GLB: " << err << "\n";
            return 1;
        }
        if (fault == FaultMode::None && load_glb_path.empty()) {
            ae::scene::SkinnedActorInstance reloaded;
            if (!ae::scene::SkinnedActorInstance::createFromGlb(1u, glb_path.string(), reloaded, err)) {
                std::cerr << "ERROR fastgltf GLB round-trip reload failed: " << err << "\n";
                return 1;
            }
        }

        // 2. Write binary SceneFramePacket stream
        {
            std::ofstream pf(fs::path(out_dir) / "scene_packets.bin", std::ios::binary);
            pf.write(reinterpret_cast<const char*>(run.packet_stream.data()),
                     static_cast<std::streamsize>(run.packet_stream.size()));
        }

        // 3. Write CPU terrain reference observation PNG
        ae::writePngRgb24((fs::path(out_dir) / "scene_obs_frame.png").string(),
                          run.final_obs.width, run.final_obs.height, run.final_obs.rgb8.data());
    }

    ae::Json out = ae::Json::object();
    out["fault_mode"] = fault_str;
    out["frames"] = static_cast<int64_t>(run.frames);
    out["threads"] = num_threads;
    out["actor_tris"] = static_cast<int64_t>(run.actor_tris);
    out["actor_verts"] = static_cast<int64_t>(run.actor_verts);
    out["actor_bones"] = static_cast<int64_t>(run.actor_bones);
    out["watertight"] = run.watertight;
    out["non_manifold_edges"] = run.nm;
    out["open_edges"] = run.open;
    out["degenerate_tris"] = run.deg;
    out["inverted_normal_tris"] = run.inv_n;
    out["max_abs_vertical_err_mm"] = static_cast<double>(run.max_abs_vertical_err_mm);
    out["max_float_mm"] = static_cast<double>(run.max_float_mm);
    out["min_sink_mm"] = static_cast<double>(run.min_sink_mm);
    out["max_stance_slip_mm"] = static_cast<double>(run.max_stance_slip_mm);
    out["min_contact_attenuation"] = static_cast<double>(run.min_contact_attenuation);
    out["gfx_meshlet_count"] = static_cast<int64_t>(run.gfx_meshlet_count);
    out["gfx_bridge_xxh3_64"] = toHex64(run.gfx_bridge_xxh3);
    out["rt_bridge_xxh3_64"] = toHex64(run.rt_bridge_xxh3);
    out["stream_xxh3_64"] = toHex64(run.stream_xxh3_64);
    out["obs_rgb_xxh3_64"] = toHex64(run.obs_rgb_xxh3_64);
    out["elapsed_ms"] = run.elapsed_ms;
    if (check_1t_8t) {
        out["hash_1t"] = toHex64(hash_1t);
        out["hash_8t"] = toHex64(hash_8t);
        out["det_1t_equals_8t"] = det_1t_8t_match;
    }

    std::cout << out.dump(2) << "\n";
    if (check_1t_8t && !det_1t_8t_match) return 1;
    return 0;
}
