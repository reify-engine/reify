// Comprehensive P0-05 verification:
//   - Jolt v5.7.0 1T == 4T == 8T bit-exact determinism
//   - desired_vel 1-bit mutation immediately changes compute_layer_a_hash()
//   - Atomic failure preservation on EVERY mismatch:
//       1) saved_chars=1 -> target_chars=0 (Astra exact repro!)
//       2) saved_chars=1 -> target_chars=2
//       3) body topology mismatch
//       4) truncated snapshot (-1 byte)
//       5) trailing extra byte (+1 byte)
//       6) payload bit flip
//   - Unified Physics + dtCrowd Nav 600-tick rollback with nav ON -> 100% bit-exact match!

#include "ae/core/det_math.hpp"
#include "ae/physics/nav_world.hpp"
#include "ae/physics/physics_world.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace ae::core;
using namespace ae::physics;

namespace {

u64 run_jolt_sim(u32 num_threads, f64& out_ms) {
    PhysicsWorld pw;
    PhysicsWorldConfig cfg{};
    cfg.num_threads = num_threads;
    if (!pw.init(cfg)) return 0;

    pw.build_perimeter_walls(16.0f, 6.0f);
    const CharHandle ch = pw.add_character({0.0f, 1.1f, -4.0f}, 0.45f, 0.65f, 80.0f);
    const BodyHandle kin = pw.add_kinematic_box({0.0f, 1.5f, 0.0f}, {1.0f, 1.5f, 1.0f});
    std::vector<BodyHandle> dyn;
    for (int i = 0; i < 16; ++i) {
        const f32 ang = static_cast<f32>(i) * (kTwoPi / 16.0f);
        f32 s = 0.0f, c = 1.0f;
        det_sincos(ang, s, c);
        dyn.push_back(pw.add_dynamic_box({c * 3.5f, 1.0f + (i % 3) * 0.6f, s * 3.5f},
                                         {0.4f, 0.4f, 0.4f}, 25.0f, false));
    }
    pw.optimize_broad_phase();

    const auto t0 = std::chrono::steady_clock::now();
    constexpr f32 kDt = 1.0f / 60.0f;
    for (u32 t = 0; t < 240; ++t) {
        f32 s = 0.0f, c = 1.0f;
        det_sincos(static_cast<f32>(t) * 0.05f, s, c);
        pw.set_character_velocity(ch, {c * 4.0f, 0.0f, s * 4.0f});
        if (t % 30 == 0) {
            (void)pw.apply_impulse(kin, {500.0f, 0.0f, 0.0f}); // must be no-op
            (void)pw.apply_impulse(dyn[t % dyn.size()], {80.0f, 40.0f, -60.0f});
        }
        pw.step(kDt);
    }
    const auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    return pw.compute_layer_a_hash();
}

} // namespace

int main() {
    bool all_ok = true;

    // -------------------------------------------------------------------------
    // 1. Jolt 1T == 4T == 8T bit-exact parity
    // -------------------------------------------------------------------------
    f64 ms_1t = 0.0, ms_4t = 0.0, ms_8t = 0.0;
    const u64 h1 = run_jolt_sim(1, ms_1t);
    const u64 h4 = run_jolt_sim(4, ms_4t);
    const u64 h8 = run_jolt_sim(8, ms_8t);
    const bool mt_parity = (h1 != 0ULL) && (h1 == h4) && (h1 == h8);
    if (!mt_parity) all_ok = false;

    // -------------------------------------------------------------------------
    // 2. desired_vel 1-bit mutation MUST change compute_layer_a_hash()
    // -------------------------------------------------------------------------
    PhysicsWorld pw_src;
    (void)pw_src.init({});
    pw_src.build_perimeter_walls(12.0f, 4.0f);
    const CharHandle ch_src = pw_src.add_character({0.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    pw_src.optimize_broad_phase();
    pw_src.set_character_velocity(ch_src, {1.5f, 0.0f, -0.5f});
    pw_src.step(1.0f / 60.0f);

    const u64 hash_before_dv = pw_src.compute_layer_a_hash();
    const f32 dv_mut = bits_to_f32(f32_to_bits(1.5f) ^ 1u); // 1-bit ULP flip
    pw_src.set_character_velocity(ch_src, {dv_mut, 0.0f, -0.5f});
    const u64 hash_after_dv = pw_src.compute_layer_a_hash();
    const bool desired_vel_sensitive = (hash_before_dv != hash_after_dv);
    if (!desired_vel_sensitive) all_ok = false;

    PhysicsSnapshot snap_1char{};
    const bool save_1char_ok = pw_src.save_snapshot(snap_1char);
    if (!save_1char_ok) all_ok = false;

    // -------------------------------------------------------------------------
    // 3. Astra P0-05 Atomic Failure Preservation Matrix
    // -------------------------------------------------------------------------
    // Case A: saved_chars=1 -> target_chars=0 (strict rejects atomically; default U3 rebuilds 0-bit identically!)
    PhysicsWorld pw_0char;
    (void)pw_0char.init({});
    pw_0char.build_perimeter_walls(12.0f, 4.0f);
    pw_0char.optimize_broad_phase();
    pw_0char.step(1.0f / 60.0f);
    const u64 h_0char_before = pw_0char.compute_layer_a_hash();
    const bool reject_0char = (!pw_0char.restore_snapshot(snap_1char, nullptr, false)) &&
                              (pw_0char.compute_layer_a_hash() == h_0char_before) &&
                              pw_0char.restore_snapshot(snap_1char) &&
                              (pw_0char.compute_layer_a_hash() == hash_after_dv);

    // Case B: saved_chars=1 -> target_chars=2 (strict rejects atomically; default U3 rebuilds 0-bit identically!)
    PhysicsWorld pw_2char;
    (void)pw_2char.init({});
    pw_2char.build_perimeter_walls(12.0f, 4.0f);
    (void)pw_2char.add_character({0.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    (void)pw_2char.add_character({2.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    pw_2char.optimize_broad_phase();
    pw_2char.step(1.0f / 60.0f);
    const u64 h_2char_before = pw_2char.compute_layer_a_hash();
    const bool reject_2char = (!pw_2char.restore_snapshot(snap_1char, nullptr, false)) &&
                              (pw_2char.compute_layer_a_hash() == h_2char_before) &&
                              pw_2char.restore_snapshot(snap_1char) &&
                              (pw_2char.compute_layer_a_hash() == hash_after_dv);

    // Case C: body topology mismatch (extra dynamic box in target world)
    PhysicsWorld pw_topo;
    (void)pw_topo.init({});
    pw_topo.build_perimeter_walls(12.0f, 4.0f);
    (void)pw_topo.add_character({0.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    (void)pw_topo.add_dynamic_box({3.0f, 2.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 10.0f, false);
    pw_topo.optimize_broad_phase();
    pw_topo.step(1.0f / 60.0f);
    const u64 h_topo_before = pw_topo.compute_layer_a_hash();
    const bool reject_topo = (!pw_topo.restore_snapshot(snap_1char, nullptr, false)) &&
                             (pw_topo.compute_layer_a_hash() == h_topo_before) &&
                             pw_topo.restore_snapshot(snap_1char) &&
                             (pw_topo.compute_layer_a_hash() == hash_after_dv);

    // Case D: truncated snapshot (-1 byte) on matching world -> atomic preservation
    pw_src.step(1.0f / 60.0f);
    const u64 h_src_advanced = pw_src.compute_layer_a_hash();
    PhysicsSnapshot snap_trunc = snap_1char;
    snap_trunc.bytes.pop_back();
    const bool reject_trunc = (!pw_src.restore_snapshot(snap_trunc)) &&
                              (pw_src.compute_layer_a_hash() == h_src_advanced);

    // Case E: trailing extra byte (+1 byte) on matching world -> atomic preservation
    PhysicsSnapshot snap_extra = snap_1char;
    snap_extra.bytes.push_back(0x42u);
    const bool reject_extra = (!pw_src.restore_snapshot(snap_extra)) &&
                              (pw_src.compute_layer_a_hash() == h_src_advanced);

    // Case F: single-bit payload flip -> atomic preservation
    PhysicsSnapshot snap_flip = snap_1char;
    snap_flip.bytes[snap_flip.bytes.size() - 5] ^= 0x01u;
    const bool reject_flip = (!pw_src.restore_snapshot(snap_flip)) &&
                             (pw_src.compute_layer_a_hash() == h_src_advanced);

    // Astra P0-05 Shape / Dimension / Character Capsule Mismatch Matrix (Cases G, H, I -> total 9/9!)
    // Source world with 1 dynamic box (half-extents 1x1x1, mass 20) + 1 character (r=0.45, hh=0.65)
    PhysicsWorld pw_shape_src;
    (void)pw_shape_src.init({});
    pw_shape_src.build_perimeter_walls(12.0f, 4.0f);
    (void)pw_shape_src.add_dynamic_box({0.0f, 2.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 20.0f, false);
    (void)pw_shape_src.add_character({2.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    pw_shape_src.optimize_broad_phase();
    pw_shape_src.step(1.0f / 60.0f);
    PhysicsSnapshot snap_shape{};
    if (!pw_shape_src.save_snapshot(snap_shape)) all_ok = false;

    const u64 h_shape_src = pw_shape_src.compute_layer_a_hash();
    auto verify_zero_bit_mutation = [&](PhysicsWorld& target) -> bool {
        PhysicsSnapshot before_snap{}, after_snap{};
        if (!target.save_snapshot(before_snap)) return false;
        const u64 h_before = target.compute_layer_a_hash();
        // Strict mode must reject topology mismatch with 0-bit mutation
        const bool strict_restored = target.restore_snapshot(snap_shape, nullptr, false);
        if (strict_restored) return false;
        if (!target.save_snapshot(after_snap)) return false;
        const u64 h_after = target.compute_layer_a_hash();
        if ((h_before != h_after) || (before_snap.bytes != after_snap.bytes)) return false;
        // Default U3 mode must deterministically rebuild topology & restore 0-bit identical Layer A hash!
        if (!target.restore_snapshot(snap_shape)) return false;
        return target.compute_layer_a_hash() == h_shape_src;
    };

    // Case G: Same body ID order, Box -> Sphere
    PhysicsWorld pw_sphere;
    (void)pw_sphere.init({});
    pw_sphere.build_perimeter_walls(12.0f, 4.0f);
    (void)pw_sphere.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 1.0f, 20.0f, false);
    (void)pw_sphere.add_character({2.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    pw_sphere.optimize_broad_phase();
    pw_sphere.step(1.0f / 60.0f);
    const bool reject_box_to_sphere = verify_zero_bit_mutation(pw_sphere);

    // Case H: Same body ID order, Box halfHeight 1.0 -> 2.0
    PhysicsWorld pw_tall_box;
    (void)pw_tall_box.init({});
    pw_tall_box.build_perimeter_walls(12.0f, 4.0f);
    (void)pw_tall_box.add_dynamic_box({0.0f, 2.0f, 0.0f}, {1.0f, 2.0f, 1.0f}, 20.0f, false);
    (void)pw_tall_box.add_character({2.0f, 1.1f, 0.0f}, 0.45f, 0.65f, 80.0f);
    pw_tall_box.optimize_broad_phase();
    pw_tall_box.step(1.0f / 60.0f);
    const bool reject_box_halfheight = verify_zero_bit_mutation(pw_tall_box);

    // Case I: Same body/char ID order, Character capsule radius 0.45 -> 0.25
    PhysicsWorld pw_thin_char;
    (void)pw_thin_char.init({});
    pw_thin_char.build_perimeter_walls(12.0f, 4.0f);
    (void)pw_thin_char.add_dynamic_box({0.0f, 2.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 20.0f, false);
    (void)pw_thin_char.add_character({2.0f, 1.1f, 0.0f}, 0.25f, 0.65f, 80.0f);
    pw_thin_char.optimize_broad_phase();
    pw_thin_char.step(1.0f / 60.0f);
    const bool reject_char_radius = verify_zero_bit_mutation(pw_thin_char);

    const bool atomic_matrix_ok = reject_0char && reject_2char && reject_topo &&
                                  reject_trunc && reject_extra && reject_flip &&
                                  reject_box_to_sphere && reject_box_halfheight && reject_char_radius;
    if (!atomic_matrix_ok) all_ok = false;

    // -------------------------------------------------------------------------
    // 4. Unified Physics + dtCrowd Nav 600-tick rollback with nav ON
    // -------------------------------------------------------------------------
    PhysicsWorld pw_u;
    (void)pw_u.init({});
    const f32 half_ext = 20.0f;
    pw_u.build_perimeter_walls(half_ext, 6.0f);
    const CharHandle u_ch = pw_u.add_character({0.0f, 1.1f, -5.0f}, 0.45f, 0.65f, 80.0f);
    const BodyHandle u_dyn = pw_u.add_dynamic_box({2.0f, 1.0f, 2.0f}, {0.5f, 0.5f, 0.5f}, 30.0f, false);
    pw_u.optimize_broad_phase();

    NavWorld nav_u;
    const ObstacleFieldMesh mesh = generate_obstacle_field_mesh(half_ext, 4);
    const NavBakeStats bstats = nav_u.bake_from_mesh(mesh.verts.data(), mesh.verts.size() / 3,
                                                     mesh.tris.data(), mesh.tris.size() / 3);
    if (!bstats.ok || !nav_u.init_crowd(32, 0.6f)) all_ok = false;

    std::vector<i32> nav_ids;
    for (int i = 0; i < 12; ++i) {
        const f32 ang = static_cast<f32>(i) * (kTwoPi / 12.0f);
        f32 s = 0.0f, c = 1.0f;
        det_sincos(ang, s, c);
        nav_ids.push_back(nav_u.add_agent({c * 6.0f, 0.0f, s * 6.0f}, 0.45f, 1.8f, 4.2f, 10.0f));
    }

    PhysicsSnapshot unified_snap{};
    constexpr u32 kTotalTicks = 600;
    constexpr u32 kSnapTick   = 300;
    constexpr f32 kDt         = 1.0f / 60.0f;

    auto step_unified = [&](u32 t) {
        f32 s = 0.0f, c = 1.0f;
        det_sincos(static_cast<f32>(t) * 0.04f, s, c);
        pw_u.set_character_velocity(u_ch, {c * 5.0f, 0.0f, s * 5.0f});
        if (t % 25 == 0) {
            (void)pw_u.apply_impulse(u_dyn, {c * 90.0f, 50.0f, s * 90.0f});
        }
        if (t % 30 == 0) {
            const Vec3 tgt = pw_u.get_character_position(u_ch);
            for (i32 aid : nav_ids) {
                if (aid >= 0) (void)nav_u.set_agent_target(aid, tgt);
            }
        }
        nav_u.step_crowd(kDt);
        pw_u.step(kDt);
    };

    for (u32 t = 0; t < kTotalTicks; ++t) {
        if (t == kSnapTick) {
            if (!pw_u.save_snapshot(unified_snap, &nav_u)) all_ok = false;
        }
        step_unified(t);
    }

    const u64 cont_phys_h = pw_u.compute_layer_a_hash();
    const u64 cont_nav_h  = nav_u.compute_crowd_hash();

    const bool unified_restore_ok = pw_u.restore_snapshot(unified_snap, &nav_u);
    if (!unified_restore_ok) all_ok = false;
    for (u32 t = kSnapTick; t < kTotalTicks; ++t) {
        step_unified(t);
    }
    const u64 rb_phys_h = pw_u.compute_layer_a_hash();
    const u64 rb_nav_h  = nav_u.compute_crowd_hash();

    const bool unified_rb_match = unified_restore_ok && (cont_phys_h == rb_phys_h) && (cont_nav_h == rb_nav_h);
    if (!unified_rb_match) all_ok = false;

    std::printf(
        "{\"test\":\"test_physics_jolt_recast\","
        "\"jolt_1t_4t_8t_match\":%s,"
        "\"jolt_ms\":{\"1T\":%.3f,\"4T\":%.3f,\"8T\":%.3f},"
        "\"desired_vel_1bit_sensitive\":%s,"
        "\"atomic_reject\":{\"char_1_to_0\":%s,\"char_1_to_2\":%s,\"topo_mismatch\":%s,"
        "\"truncated\":%s,\"trailing_byte\":%s,\"bit_flip\":%s,"
        "\"box_to_sphere\":%s,\"box_halfheight_1_to_2\":%s,\"char_radius_045_to_025\":%s},"
        "\"unified_600t_rollback_ok\":%s,"
        "\"cont_phys_hash\":\"0x%016llx\",\"rb_phys_hash\":\"0x%016llx\","
        "\"cont_nav_hash\":\"0x%016llx\",\"rb_nav_hash\":\"0x%016llx\","
        "\"ok\":%s}\n",
        mt_parity ? "true" : "false",
        ms_1t, ms_4t, ms_8t,
        desired_vel_sensitive ? "true" : "false",
        reject_0char ? "true" : "false",
        reject_2char ? "true" : "false",
        reject_topo ? "true" : "false",
        reject_trunc ? "true" : "false",
        reject_extra ? "true" : "false",
        reject_flip ? "true" : "false",
        reject_box_to_sphere ? "true" : "false",
        reject_box_halfheight ? "true" : "false",
        reject_char_radius ? "true" : "false",
        unified_rb_match ? "true" : "false",
        static_cast<unsigned long long>(cont_phys_h),
        static_cast<unsigned long long>(rb_phys_h),
        static_cast<unsigned long long>(cont_nav_h),
        static_cast<unsigned long long>(rb_nav_h),
        all_ok ? "true" : "false"
    );
    return all_ok ? 0 : 1;
}
