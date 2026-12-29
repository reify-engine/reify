// Separated Game A: 3D Action Physics Arena (`games/det_arena_3d/`, MODULES: core sim physics).
// P1-01: Game-specific rules (hero, boss, minions, slash) live strictly under games/, NEVER in engine/.
// P0-05: 600-tick rollback runs WITH dtCrowd pathfinding ON and verifies ALL 3 hashes (Layer A + Physics + Nav)!

#include "ae/core/arena.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/fixed_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/physics/nav_world.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/sim/snapshot.hpp"
#include "ae/sim/world_view.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

using namespace ae::core;
using namespace ae::sim;
using namespace ae::physics;

class ArenaTelemetryObserver final : public ILayerBObserver {
public:
    u64 observed_ticks = 0;
    u64 last_hash      = 0;
    void observe(const WorldView& view) noexcept override {
        ++observed_ticks;
        last_hash = view.chain_hash();
    }
};

struct ArenaRunResult {
    u64 final_layer_hash   = 0;
    u64 final_physics_hash = 0;
    u64 final_nav_hash     = 0;
    u64 rb_layer_hash      = 0;
    u64 rb_physics_hash    = 0;
    u64 rb_nav_hash        = 0;
    u32 boss_hits          = 0;
    u32 minion_hits        = 0;
    u32 boss_kb_violations = 0;
    f64 elapsed_ms         = 0.0;
    bool rollback_3of3_ok  = false;
};

ArenaRunResult run_arena_sim(u64 seed, u32 ticks, u32 num_threads,
                             bool spawn_visual_debris, bool test_rollback) {
    const auto t0 = std::chrono::steady_clock::now();

    PhysicsWorld phys;
    PhysicsWorldConfig pcfg{};
    pcfg.num_threads = num_threads;
    if (!phys.init(pcfg)) std::exit(2);

    const f32 half_ext = 20.0f;
    phys.build_perimeter_walls(half_ext, 6.0f);
    phys.add_static_box({-8.0f, 2.0f, -8.0f}, {1.2f, 2.0f, 1.2f});
    phys.add_static_box({ 8.0f, 2.0f, -8.0f}, {1.2f, 2.0f, 1.2f});
    phys.add_static_box({-8.0f, 2.0f,  8.0f}, {1.2f, 2.0f, 1.2f});
    phys.add_static_box({ 8.0f, 2.0f,  8.0f}, {1.2f, 2.0f, 1.2f});

    NavWorld nav;
    const ObstacleFieldMesh mesh = generate_obstacle_field_mesh(half_ext, 4);
    const NavBakeStats bstats = nav.bake_from_mesh(
        mesh.verts.data(), mesh.verts.size() / 3,
        mesh.tris.data(), mesh.tris.size() / 3
    );
    if (!bstats.ok || !nav.init_crowd(32, 0.6f)) std::exit(3);

    const CharHandle hero_ch = phys.add_character({0.0f, 1.1f, -6.0f}, 0.45f, 0.65f, 80.0f);
    const BodyHandle boss_body = phys.add_kinematic_box({0.0f, 1.5f, 0.0f}, {1.2f, 1.5f, 1.2f});

    constexpr usize kMinions = 12;
    BodyHandle minion_bodies[kMinions]{};
    i32        minion_nav_ids[kMinions]{};

    for (usize i = 0; i < kMinions; ++i) {
        const f32 ang = (static_cast<f32>(i) / static_cast<f32>(kMinions)) * kTwoPi;
        f32 s = 0.0f, c = 1.0f;
        det_sincos(ang, s, c);
        const Vec3 p{c * 3.0f, 0.8f, s * 3.0f};
        minion_bodies[i] = phys.add_dynamic_box(p, {0.45f, 0.6f, 0.45f}, 45.0f, false);
        minion_nav_ids[i] = nav.add_agent({p.x, 0.0f, p.z}, 0.45f, 1.8f, 4.2f, 10.0f);
    }

    if (spawn_visual_debris) {
        for (int i = 0; i < 16; ++i) {
            const f32 x = -4.0f + static_cast<f32>(i % 4) * 2.5f;
            const f32 z = -4.0f + static_cast<f32>(i / 4) * 2.5f;
            (void)phys.add_dynamic_box({x, 3.0f + static_cast<f32>(i) * 0.25f, z},
                                       {0.2f, 0.2f, 0.2f}, 2.0f, true);
        }
    }

    phys.optimize_broad_phase();

    LayerAWorld layer_a{};
    layer_a.reset(seed, half_ext);
    layer_a.entity_count = static_cast<u32>(2 + kMinions);
    layer_a.entities[0] = EntityStateA{0, 1, 0, 0, {0, 1100, -6000}, {}, 200.0f, 200.0f, 0.0f, 0.0f, 0, 1, 0};
    layer_a.entities[1] = EntityStateA{1, 1, 0, 1, {0, 1500, 0}, {}, 1000.0f, 1000.0f, 0.0f, 0.0f, 1, 1, 0};
    for (usize i = 0; i < kMinions; ++i) {
        layer_a.entities[2 + i] = EntityStateA{static_cast<u32>(2 + i), 1, 0, 1, {}, {}, 120.0f, 120.0f, 0.0f, 0.0f, 0, 1, 0};
    }

    ArenaTelemetryObserver observer;
    FrameArena frame_arena(65536);

    LayerASnapshot  saved_layer_a{};
    PhysicsSnapshot saved_unified{};
    const u32 snap_tick = ticks / 2;

    u32 boss_hits = 0;
    u32 minion_hits = 0;
    constexpr f32 kDt = 1.0f / 60.0f;

    auto step_one_tick = [&](u32 t) noexcept {
        frame_arena.reset();
        const f32 orbit_ang = static_cast<f32>(t) * 0.035f;
        f32 s = 0.0f, c = 1.0f;
        det_sincos(orbit_ang, s, c);

        const Vec3 hero_pos = phys.get_character_position(hero_ch);
        const Vec3 desired_target{c * 3.8f, 0.0f, s * 3.8f};
        const Vec3 move_dir = normalize_safe({desired_target.x - hero_pos.x, 0.0f, desired_target.z - hero_pos.z});
        phys.set_character_velocity(hero_ch, move_dir * 6.0f);

        if ((t % 15u) == 0u) {
            const Vec3 boss_before = phys.get_body_transform(boss_body).pos;
            const Vec3 slash_dir = normalize_safe({boss_before.x - hero_pos.x, 0.0f, boss_before.z - hero_pos.z});
            auto* hits = frame_arena.alloc<SweepHit>(16);
            const usize nhits = phys.cast_capsule_sweep(
                {hero_pos.x, 1.0f, hero_pos.z}, slash_dir * 5.0f, 0.75f, 0.5f, hits, 16
            );

            for (usize hi = 0; hi < nhits; ++hi) {
                if (hits[hi].body.index == boss_body.index) {
                    ++boss_hits;
                    layer_a.entities[1].attr0 -= 25.0f;
                    layer_a.entities[1].timer1 += 1.0f;
                    if (phys.apply_impulse(boss_body, slash_dir * 900.0f)) {
                        ++layer_a.invariant_violations;
                    }
                } else {
                    for (usize m = 0; m < kMinions; ++m) {
                        if (hits[hi].body.index == minion_bodies[m].index) {
                            ++minion_hits;
                            layer_a.entities[2 + m].attr0 -= 25.0f;
                            (void)phys.apply_impulse(minion_bodies[m], {slash_dir.x * 380.0f, 120.0f, slash_dir.z * 380.0f});
                            break;
                        }
                    }
                }
            }
        }

        // dtCrowd pathfinding ALWAYS ON (both continuous AND rollback replay!)
        if ((t % 30u) == 0u) {
            for (usize m = 0; m < kMinions; ++m) {
                if (minion_nav_ids[m] >= 0) (void)nav.set_agent_target(minion_nav_ids[m], hero_pos);
            }
        }
        nav.step_crowd(kDt);

        const Vec3 boss_pre = phys.get_body_transform(boss_body).pos;
        phys.step(kDt);
        const Vec3 boss_post = phys.get_body_transform(boss_body).pos;
        if (boss_post.x != boss_pre.x || boss_post.y != boss_pre.y || boss_post.z != boss_pre.z) {
            ++layer_a.invariant_violations;
        }

        const Vec3 hp = phys.get_character_position(hero_ch);
        layer_a.entities[0].pos_mm = {meters_to_mm(hp.x), meters_to_mm(hp.y), meters_to_mm(hp.z)};
        layer_a.entities[1].pos_mm = {meters_to_mm(boss_post.x), meters_to_mm(boss_post.y), meters_to_mm(boss_post.z)};
        for (usize m = 0; m < kMinions; ++m) {
            const Vec3 mp = phys.get_body_transform(minion_bodies[m]).pos;
            layer_a.entities[2 + m].pos_mm = {meters_to_mm(mp.x), meters_to_mm(mp.y), meters_to_mm(mp.z)};
        }

        layer_a.tick = t + 1;
        (void)layer_a.commit_tick_hash();
        const WorldView view(layer_a);
        observer.observe(view);
    };

    for (u32 t = 0; t < ticks; ++t) {
        if (test_rollback && t == snap_tick) {
            saved_layer_a.save_verified(layer_a, t);
            if (!phys.save_snapshot(saved_unified, &nav)) std::exit(4);
        }
        step_one_tick(t);
    }

    ArenaRunResult res{};
    res.final_layer_hash   = layer_a.hash_chain.chain_hash;
    res.final_physics_hash = phys.compute_layer_a_hash();
    res.final_nav_hash     = nav.compute_crowd_hash();
    res.boss_hits          = boss_hits;
    res.minion_hits        = minion_hits;
    res.boss_kb_violations = layer_a.invariant_violations;

    if (test_rollback) {
        bool rb_ok = saved_layer_a.restore_verified(layer_a) &&
                     phys.restore_snapshot(saved_unified, &nav);
        // Replay ticks [snap_tick, ticks) WITH nav ON!
        for (u32 t = snap_tick; t < ticks; ++t) {
            step_one_tick(t);
        }
        res.rb_layer_hash   = layer_a.hash_chain.chain_hash;
        res.rb_physics_hash = phys.compute_layer_a_hash();
        res.rb_nav_hash     = nav.compute_crowd_hash();
        res.rollback_3of3_ok = rb_ok &&
                               (res.rb_layer_hash == res.final_layer_hash) &&
                               (res.rb_physics_hash == res.final_physics_hash) &&
                               (res.rb_nav_hash == res.final_nav_hash);
    } else {
        res.rollback_3of3_ok = true;
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    return res;
}

} // namespace

int main(int argc, char** argv) {
    u64 seed = 20261227ULL;
    u32 ticks = 600;
    u32 threads = 4;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ticks") == 0 && i + 1 < argc) ticks = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
    }

    const ArenaRunResult clean = run_arena_sim(seed, ticks, threads, false, true);
    const ArenaRunResult with_debris = run_arena_sim(seed, ticks, threads, true, false);

    const bool debris_isolated =
        (clean.final_layer_hash == with_debris.final_layer_hash) &&
        (clean.final_physics_hash == with_debris.final_physics_hash) &&
        (clean.final_nav_hash == with_debris.final_nav_hash);
    const bool ok = clean.rollback_3of3_ok && debris_isolated && (clean.boss_kb_violations == 0);

    std::printf(
        "{\"game\":\"det_arena_3d\",\"modules\":[\"core\",\"sim\",\"physics\"],"
        "\"ticks\":%u,\"threads\":%u,\"elapsed_ms\":%.3f,"
        "\"boss_hits\":%u,\"minion_hits\":%u,\"boss_kb_violations\":%u,"
        "\"debris_isolated\":%s,\"rollback_with_nav_on_3of3_ok\":%s,"
        "\"layer_a_hash\":\"0x%016llx\",\"rb_layer_a_hash\":\"0x%016llx\","
        "\"physics_hash\":\"0x%016llx\",\"rb_physics_hash\":\"0x%016llx\","
        "\"nav_hash\":\"0x%016llx\",\"rb_nav_hash\":\"0x%016llx\","
        "\"ok\":%s}\n",
        ticks, threads, clean.elapsed_ms,
        clean.boss_hits, clean.minion_hits, clean.boss_kb_violations,
        debris_isolated ? "true" : "false",
        clean.rollback_3of3_ok ? "true" : "false",
        static_cast<unsigned long long>(clean.final_layer_hash),
        static_cast<unsigned long long>(clean.rb_layer_hash),
        static_cast<unsigned long long>(clean.final_physics_hash),
        static_cast<unsigned long long>(clean.rb_physics_hash),
        static_cast<unsigned long long>(clean.final_nav_hash),
        static_cast<unsigned long long>(clean.rb_nav_hash),
        ok ? "true" : "false"
    );
    return ok ? 0 : 1;
}
