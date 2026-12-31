// tests/r2_runtime/ae_r2a_physics_session_determinism_test.cpp
// Regression test suite for:
//   1. PhysicsWorld post-topology-rebuild spawn determinism (0-bit parity vs un-restored oracle)
//   2. PhysicsWorld init() temp_allocator_bytes safety, add_character() validation, remove_body() Separate
//   3. StepperV3 failed amend() atomicity, paused payload slice exposure, restored summary consistency
//   4. StepperV3 repeated hotReload() zero-leak lifecycle & SessionV3 concurrent hotReload() thread safety
//   5. StateSpaceExplorer worker scratch buffer destroy() hygiene

#include "ae/core/le_codec.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/session/session.hpp"
#include "ae/sim/state_explorer.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

// =============================================================================
// 1. PhysicsWorld Post-Rebuild Spawn Determinism & Runtime Refcount Lifecycle
// =============================================================================
void testPhysicsPostRebuildSpawnDeterminism() {
    using namespace ae::physics;
    using ae::core::Vec3;

    PhysicsWorldConfig cfg{};
    cfg.num_threads = 1u;

    PhysicsWorld oracle;
    require(oracle.init(cfg), "oracle PhysicsWorld::init failed");
    require(oracle.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f}).valid(),
            "oracle static floor failed");

    std::vector<BodyHandle> initial;
    for (int i = 0; i < 10; ++i) {
        const float x = -4.0f + static_cast<float>(i) * 0.9f;
        const float y = 2.0f + static_cast<float>(i % 3) * 0.8f;
        BodyHandle h = (i % 2 == 0)
            ? oracle.add_dynamic_box({x, y, 0.0f}, {0.35f, 0.35f, 0.35f}, 2.0f)
            : oracle.add_dynamic_sphere({x, y, 0.5f}, 0.32f, 1.5f);
        require(h.valid(), "initial dynamic body creation failed");
        initial.push_back(h);
    }
    for (int t = 0; t < 15; ++t) {
        require(oracle.try_step(1.0f / 60.0f), "oracle pre-remove step failed");
    }

    // Remove non-contiguous subset to populate both wrapper and Jolt BodyID free lists with sequence increments
    require(oracle.remove_body(initial[1]), "remove initial[1] failed");
    require(oracle.remove_body(initial[4]), "remove initial[4] failed");
    require(oracle.remove_body(initial[7]), "remove initial[7] failed");
    require(oracle.remove_body(initial[2]), "remove initial[2] failed");

    // Spawn 2 replacements and remove 1 again so sequence numbers advance beyond 2
    const BodyHandle rep0 = oracle.add_dynamic_sphere({0.0f, 4.0f, -1.0f}, 0.30f, 1.2f);
    const BodyHandle rep1 = oracle.add_dynamic_box({1.0f, 4.5f, -1.0f}, {0.30f, 0.30f, 0.30f}, 1.8f);
    require(rep0.valid() && rep1.valid(), "replacement spawn failed");
    require(oracle.remove_body(rep0), "remove rep0 failed");

    for (int t = 0; t < 15; ++t) {
        require(oracle.try_step(1.0f / 60.0f), "oracle pre-snapshot step failed");
    }

    PhysicsSnapshot snap{};
    require(oracle.save_snapshot(snap), "oracle save_snapshot failed");

    // Restore into a brand-new world (forces full topology rebuild!)
    PhysicsWorld restored;
    require(restored.init(cfg), "restored PhysicsWorld::init failed");
    require(restored.restore_snapshot(snap, nullptr, true),
            "restored PhysicsWorld::restore_snapshot(allow_topology_rebuild=true) failed");
    require(restored.compute_layer_a_hash() == oracle.compute_layer_a_hash(),
            "post-rebuild immediate layer_a_hash mismatch");

    // Spawn 30 new dynamic spheres/boxes on BOTH worlds and step 60 ticks
    for (int i = 0; i < 30; ++i) {
        const float x = -5.0f + static_cast<float>(i % 10) * 1.1f;
        const float y = 3.0f + static_cast<float>(i / 10) * 1.4f;
        const float z = -2.0f + static_cast<float>(i % 5) * 0.9f;
        BodyHandle ho{}, hr{};
        if (i % 2 == 0) {
            ho = oracle.add_dynamic_sphere({x, y, z}, 0.28f, 1.25f);
            hr = restored.add_dynamic_sphere({x, y, z}, 0.28f, 1.25f);
        } else {
            ho = oracle.add_dynamic_box({x, y, z}, {0.30f, 0.28f, 0.32f}, 2.1f);
            hr = restored.add_dynamic_box({x, y, z}, {0.30f, 0.28f, 0.32f}, 2.1f);
        }
        require(ho.valid() && hr.valid(), "post-rebuild dynamic spawn failed");
        require(ho.index == hr.index && ho.generation == hr.generation,
                "post-rebuild BodyHandle diverged at spawn #" + std::to_string(i));
    }

    for (int t = 0; t < 60; ++t) {
        require(oracle.try_step(1.0f / 60.0f), "oracle post-spawn step failed");
        require(restored.try_step(1.0f / 60.0f), "restored post-spawn step failed");
        if (t == 29 || t == 59) {
            require(oracle.compute_layer_a_hash() == restored.compute_layer_a_hash(),
                    "layer_a_hash diverged after topology rebuild at tick offset " + std::to_string(t));
            require(oracle.compute_contact_events_hash() == restored.compute_contact_events_hash(),
                    "contacts_hash diverged after topology rebuild at tick offset " + std::to_string(t));
            PhysicsSnapshot so{}, sr{};
            require(oracle.save_snapshot(so) && restored.save_snapshot(sr), "post-spawn save_snapshot failed");
            require(so.bytes == sr.bytes,
                    "save_snapshot() bytes diverged after topology rebuild at tick offset " + std::to_string(t));
        }
    }

    // Exercise PhysicsWorld destructor & move-assignment refcount balance
    for (int i = 0; i < 4; ++i) {
        PhysicsWorld a, b;
        require(a.init(cfg) && b.init(cfg), "lifecycle refcount init failed");
        a = std::move(b);
        require(a.add_static_box({0.0f, -1.0f, 0.0f}, {5.0f, 0.5f, 5.0f}).valid(),
                "moved-to PhysicsWorld add_static_box failed");
    }

    std::printf("[PASS] PhysicsWorld post-rebuild spawn determinism (30 spawns + 60 ticks, 0-bit identical)\n");
}

// =============================================================================
// 2. PhysicsWorld init() Safety, add_character() Validation, remove_body() Separate
// =============================================================================
void testPhysicsSafetyAndContactSeparation() {
    using namespace ae::physics;

    // 2A. Under-provisioned temp_allocator_bytes (4 MiB with 16384 pairs/constraints) returns false cleanly
    {
        PhysicsWorldConfig tiny{};
        tiny.temp_allocator_bytes    = 4u * 1024u * 1024u;
        tiny.max_bodies              = 4096u;
        tiny.max_body_pairs          = 16384u;
        tiny.max_contact_constraints = 16384u;
        PhysicsWorld pw;
        require(!pw.init(tiny), "init() must reject 4 MiB temp allocator for 16384 pairs/constraints");

        PhysicsWorldConfig badZero = PhysicsWorldConfig{};
        badZero.max_bodies = 0u;
        require(!pw.init(badZero), "init() must reject max_bodies == 0");

        PhysicsWorldConfig badGrav = PhysicsWorldConfig{};
        badGrav.gravity.y = std::numeric_limits<float>::quiet_NaN();
        require(!pw.init(badGrav), "init() must reject NaN gravity");
    }

    // 2B. add_character() rejects uninitialized world and invalid/non-finite parameters
    {
        PhysicsWorld uninit;
        require(!uninit.add_character({0.0f, 1.0f, 0.0f}, 0.4f, 0.6f, 80.0f).valid(),
                "add_character() must fail on uninitialized world");

        PhysicsWorld pw;
        require(pw.init(PhysicsWorldConfig{}), "PhysicsWorld::init failed");
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf  = std::numeric_limits<float>::infinity();
        require(!pw.add_character({qnan, 1.0f, 0.0f}, 0.4f, 0.6f, 80.0f).valid(), "NaN pos must be rejected");
        require(!pw.add_character({0.0f, inf, 0.0f}, 0.4f, 0.6f, 80.0f).valid(), "Inf pos must be rejected");
        require(!pw.add_character({0.0f, 1.0f, 0.0f}, 0.0f, 0.6f, 80.0f).valid(), "radius <= 0 must be rejected");
        require(!pw.add_character({0.0f, 1.0f, 0.0f}, -0.2f, 0.6f, 80.0f).valid(), "neg radius must be rejected");
        require(!pw.add_character({0.0f, 1.0f, 0.0f}, 0.4f, 0.0f, 80.0f).valid(), "half_height <= 0 must be rejected");
        require(!pw.add_character({0.0f, 1.0f, 0.0f}, 0.4f, 0.6f, 0.0f).valid(), "mass <= 0 must be rejected");
        require(!pw.add_character({0.0f, 1.0f, 0.0f}, 0.4f, 0.6f, -5.0f).valid(), "neg mass must be rejected");
        require(pw.add_character({0.0f, 1.0f, 0.0f}, 0.4f, 0.6f, 80.0f).valid(), "valid add_character must succeed");
    }

    // 2C. remove_body() emits deterministic Separate for active persistent contacts
    {
        PhysicsWorld pw;
        require(pw.init(PhysicsWorldConfig{}), "PhysicsWorld::init failed");
        const BodyHandle floor = pw.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f});
        const BodyHandle box   = pw.add_dynamic_box({0.0f, 0.52f, 0.0f}, {0.5f, 0.5f, 0.5f}, 2.0f);
        require(floor.valid() && box.valid(), "floor/box creation failed");

        bool sawActiveContact = false;
        for (int t = 0; t < 20; ++t) {
            require(pw.try_step(1.0f / 60.0f), "contact setup step failed");
            for (const auto& ev : pw.contact_events()) {
                if ((ev.body_a == floor.index && ev.body_b == box.index) ||
                    (ev.body_a == box.index && ev.body_b == floor.index)) {
                    if (ev.kind != static_cast<ae::core::u8>(ContactKind::Separate)) {
                        sawActiveContact = true;
                    }
                }
            }
        }
        require(sawActiveContact, "expected active persistent contact between floor and box");

        // Drain existing events, then remove box and verify immediate Separate event
        PhysicsContactEvent drained[64]{};
        (void)pw.poll_contact_events(drained, 64u);
        require(pw.remove_body(box), "remove_body(box) failed");

        const ae::core::usize nSep = pw.poll_contact_events(drained, 64u);
        bool sawSeparate = false;
        for (ae::core::usize i = 0u; i < nSep; ++i) {
            if (drained[i].kind == static_cast<ae::core::u8>(ContactKind::Separate) &&
                ((drained[i].body_a == floor.index && drained[i].body_b == box.index) ||
                 (drained[i].body_a == box.index && drained[i].body_b == floor.index))) {
                sawSeparate = true;
            }
        }
        require(sawSeparate, "remove_body() did not emit ContactKind::Separate for active contact");

        // Stepping afterward must NOT emit a duplicate Separate for the already-consumed removal
        require(pw.try_step(1.0f / 60.0f), "post-remove step failed");
        for (const auto& ev : pw.contact_events()) {
            require(!(ev.body_a == box.index || ev.body_b == box.index),
                    "stale contact event emitted after removed body Separate was already consumed");
        }
    }

    std::printf("[PASS] PhysicsWorld init() bounds, add_character() validation, remove_body() Separate\n");
}

// =============================================================================
// 2D. Layer-A vs Layer-B Complete Isolation, Rollback Metadata, Separate Events,
//     Legacy v4 Compatibility, and Fresh-Process Rollback Determinism
// =============================================================================
uint32_t decodeFirstLiveLayerAJoltId(const ae::physics::PhysicsSnapshot& snap) {
    require(snap.bytes.size() >= 88u, "snapshot smaller than v4 header");
    ae::core::LeReader hr(snap.bytes.data(), snap.bytes.size());
    uint32_t magic = 0, ver = 0, la_cnt = 0, ch_cnt = 0, nav_inc = 0, nav_ag = 0;
    uint64_t tick = 0, topo_hash = 0;
    uint32_t jolt_len = 0, char_len = 0, nav_len = 0, topo_len = 0;
    require(hr.read_u32(magic) && hr.read_u32(ver) && hr.read_u64(tick) &&
            hr.read_u32(la_cnt) && hr.read_u32(ch_cnt) &&
            hr.read_u32(nav_inc) && hr.read_u32(nav_ag) &&
            hr.read_u64(topo_hash) &&
            hr.read_u32(jolt_len) && hr.read_u32(char_len) &&
            hr.read_u32(nav_len) && hr.read_u32(topo_len),
            "failed reading v4 header");
    require(ver == ae::physics::kPhysicsSnapVersion, "unexpected snapshot version");
    require(topo_len <= snap.bytes.size() - 88u, "invalid topo_len");

    ae::core::LeReader tr(snap.bytes.data() + snap.bytes.size() - topo_len, topo_len);
    uint32_t next_gen = 0, next_jolt = 0;
    require(tr.read_u32(next_gen) && tr.read_u32(next_jolt), "failed reading topo header");
    auto skip_u32_vec = [&]() {
        uint32_t n = 0;
        require(tr.read_u32(n), "failed reading u32 count");
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t v = 0;
            require(tr.read_u32(v), "failed skipping u32 vec");
        }
    };
    auto skip_u8_vec = [&]() {
        uint32_t n = 0;
        require(tr.read_u32(n), "failed reading u8 count");
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t v = 0;
            require(tr.read_u8(v), "failed skipping u8 vec");
        }
    };
    skip_u32_vec(); // jolt_free_indices
    skip_u8_vec();  // jolt_seq_numbers
    skip_u32_vec(); // free_body_slots
    skip_u32_vec(); // free_char_slots

    uint32_t body_slots = 0;
    require(tr.read_u32(body_slots), "failed reading body_slots");
    for (uint32_t i = 0; i < body_slots; ++i) {
        uint8_t alive = 0;
        uint32_t gen = 0;
        require(tr.read_u8(alive) && tr.read_u32(gen), "failed reading body slot header");
        if (alive != 0u) {
            uint32_t jolt_id_raw = 0;
            require(tr.read_u32(jolt_id_raw), "failed reading jolt_id_raw");
            return jolt_id_raw;
        }
    }
    require(false, "no live Layer-A body found in snapshot");
    return 0u;
}

void testPhysicsLayerABCompleteIsolation() {
    using namespace ae::physics;

    struct ScheduleOutcome {
        BodyHandle floor{};
        BodyHandle sphere{};
        BodyHandle box{};
        uint32_t   first_jolt_id = 0u;
        uint64_t   layer_a_hash  = 0u;
        uint64_t   topo_hash     = 0u;
        uint64_t   contacts_hash = 0u;
        std::vector<uint8_t> snap_bytes;
    };

    auto run_schedule = [&](int mode) -> ScheduleOutcome {
        PhysicsWorld w;
        require(w.init(), "Layer A/B schedule init failed");

        auto spawn_visual = [&](float x) -> BodyHandle {
            BodyHandle b = w.add_dynamic_box({x, 4.0f, 10.0f}, {0.5f, 0.5f, 0.5f}, 1.0f, /*visual_layer_b=*/true);
            require(b.valid() && b.is_visual_layer_b(), "Layer-B handle must carry Layer-B domain flag");
            uint16_t layer = 0u;
            require(w.try_get_body_layer(b, layer) && layer == ObjectLayers::kVisualOnly,
                    "Layer-B body must report kVisualOnly");
            return b;
        };

        std::vector<BodyHandle> vis;
        if (mode == 1) { // B -> A
            vis.push_back(spawn_visual(10.0f));
        } else if (mode == 2) { // B -> remove(B) -> A
            BodyHandle b = spawn_visual(12.0f);
            require(w.remove_body(b), "remove Layer-B before A failed");
        }

        const BodyHandle floor = w.add_static_box({0.0f, -0.5f, 0.0f}, {15.0f, 0.5f, 15.0f});
        require(floor.valid() && !floor.is_visual_layer_b(), "Layer-A floor handle must not carry Layer-B flag");
        if (mode == 3) { // query topology hash between A and B creation
            (void)w.compute_topology_hash();
            vis.push_back(spawn_visual(14.0f));
        }

        const BodyHandle sphere = w.add_dynamic_sphere({0.0f, 1.2f, 0.0f}, 0.5f, 2.0f, false);
        const BodyHandle box    = w.add_dynamic_box({1.5f, 1.5f, 0.0f}, {0.4f, 0.4f, 0.4f}, 3.0f, false);
        require(sphere.valid() && box.valid(), "Layer-A dynamic creation failed");
        require(w.try_set_body_entity_material(sphere, 101u, 7u), "set Layer-A material failed");

        if (mode == 4) { // A -> topology hash -> B -> queries/mutations on B -> remove B -> more B
            (void)w.compute_topology_hash();
            BodyHandle b1 = spawn_visual(16.0f);
            BodyHandle b2 = w.add_dynamic_sphere({18.0f, 3.0f, 10.0f}, 0.4f, 1.5f, true);
            require(b2.valid() && b2.is_visual_layer_b(), "Layer-B sphere creation failed");
            require(w.try_set_body_linear_velocity(b1, {1.0f, 0.0f, 0.0f}), "set Layer-B vel failed");
            require(w.try_set_body_entity_material(b1, 999u, 55u), "set Layer-B material failed");
            require(!w.apply_impulse(b1, {10.0f, 0.0f, 0.0f}), "apply_impulse must reject Layer-B");
            vis.push_back(b1);
            vis.push_back(b2);
        }

        for (int t = 0; t < 20; ++t) {
            if (mode == 4 && t == 5) {
                require(w.remove_body(vis.front()), "mid-sim Layer-B remove failed");
                vis.erase(vis.begin());
                vis.push_back(spawn_visual(20.0f));
            }
            require(w.try_step(1.0f / 60.0f), "schedule step failed");
        }

        if (!vis.empty()) {
            BodyTransform btr{};
            require(w.try_get_body_transform(vis.back(), btr), "Layer-B transform query failed");
            require(btr.pos.y < 4.0f, "Layer-B body must actively simulate under gravity");
        }

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "schedule save_snapshot failed");

        // Fresh-world snapshot restoration MUST succeed even after visual body & cached topology hash
        PhysicsWorld fresh;
        require(fresh.init(), "fresh world init failed");
        require(fresh.restore_snapshot(snap, nullptr, true),
                "restore_in_new_world_after_visual_body failed for mode " + std::to_string(mode));
        require(fresh.compute_layer_a_hash() == w.compute_layer_a_hash(),
                "fresh restored Layer-A hash mismatch for mode " + std::to_string(mode));

        ScheduleOutcome out{};
        out.floor         = floor;
        out.sphere        = sphere;
        out.box           = box;
        out.first_jolt_id = decodeFirstLiveLayerAJoltId(snap);
        out.layer_a_hash  = w.compute_layer_a_hash();
        out.topo_hash     = w.compute_topology_hash();
        out.contacts_hash = w.compute_contact_events_hash();
        out.snap_bytes    = std::move(snap.bytes);
        return out;
    };

    const ScheduleOutcome oracle = run_schedule(0);
    for (int mode = 1; mode <= 4; ++mode) {
        const ScheduleOutcome cur = run_schedule(mode);
        require(cur.floor.index == oracle.floor.index && cur.floor.generation == oracle.floor.generation &&
                cur.sphere.index == oracle.sphere.index && cur.sphere.generation == oracle.sphere.generation &&
                cur.box.index == oracle.box.index && cur.box.generation == oracle.box.generation,
                "Layer-B shifted Layer-A BodyHandles in mode " + std::to_string(mode));
        require(cur.first_jolt_id == oracle.first_jolt_id,
                "Layer-B perturbed Layer-A Jolt BodyID in mode " + std::to_string(mode));
        require(cur.layer_a_hash == oracle.layer_a_hash,
                "Layer-B altered compute_layer_a_hash() in mode " + std::to_string(mode));
        require(cur.topo_hash == oracle.topo_hash,
                "Layer-B altered compute_topology_hash() in mode " + std::to_string(mode));
        require(cur.contacts_hash == oracle.contacts_hash,
                "Layer-B altered contact events hash in mode " + std::to_string(mode));
        require(cur.snap_bytes == oracle.snap_bytes,
                "Layer-B altered serialized Layer-A snapshot bytes in mode " + std::to_string(mode));
    }

    // Layer-B capacity exhaustion must NEVER consume Layer-A capacity
    {
        PhysicsWorld w;
        PhysicsWorldConfig cfg{};
        cfg.max_bodies = 4u;
        require(w.init(cfg), "small max_bodies init failed");

        std::vector<BodyHandle> b_handles;
        for (int i = 0; i < 4; ++i) {
            BodyHandle b = w.add_dynamic_sphere({static_cast<float>(i) * 3.0f, 10.0f, 0.0f}, 0.5f, 1.0f, true);
            require(b.valid() && b.is_visual_layer_b(), "Layer-B spawn within cap failed");
            b_handles.push_back(b);
        }
        // 5th Layer-B hits Layer-B cap cleanly
        require(!w.add_dynamic_sphere({20.0f, 10.0f, 0.0f}, 0.5f, 1.0f, true).valid(),
                "Layer-B must respect its dedicated capacity cap");

        // All 4 Layer-A bodies must STILL succeed with canonical handles 0/1..3/4!
        for (uint32_t i = 0; i < 4u; ++i) {
            BodyHandle a = w.add_dynamic_sphere({static_cast<float>(i) * 3.0f, 1.0f, 0.0f}, 0.5f, 1.0f, false);
            require(a.valid() && !a.is_visual_layer_b(), "Layer-A body failed despite dedicated capacity");
            require(a.index == i && a.generation == i + 1u, "Layer-A handle shifted under Layer-B exhaustion");
        }
        // 5th Layer-A hits Layer-A cap cleanly
        require(!w.add_dynamic_sphere({20.0f, 1.0f, 0.0f}, 0.5f, 1.0f, false).valid(),
                "Layer-A must respect its max_bodies cap");

        // Removing a Layer-B frees a Layer-B slot with incremented generation and rejects stale handle
        const BodyHandle old_b0 = b_handles[0];
        require(w.remove_body(old_b0), "remove Layer-B slot 0 failed");
        BodyTransform dummy{};
        require(!w.try_get_body_transform(old_b0, dummy), "removed Layer-B handle must be rejected");
        const BodyHandle new_b = w.add_dynamic_sphere({0.0f, 12.0f, 0.0f}, 0.5f, 1.0f, true);
        require(new_b.valid() && new_b.index == old_b0.index && new_b.generation > old_b0.generation,
                "reused Layer-B slot must increment generation monotonically");

        // Cross-layer forged handles & zero-generation handles must be rejected cleanly
        const BodyHandle forged_b_from_a{0u | kLayerBHandleFlag, 1u};
        const BodyHandle forged_a_from_b{new_b.index & ~kLayerBHandleFlag, new_b.generation};
        const BodyHandle zero_gen{0u, 0u};
        const BodyHandle bad_sentinel{0xFFFFFFFFu, 1u};
        const uint64_t ops_before = w.invalid_handle_op_count();
        require(!w.try_get_body_transform(forged_b_from_a, dummy), "forged Layer-B handle must be rejected");
        require(!w.try_get_body_transform(forged_a_from_b, dummy), "forged Layer-A handle must be rejected");
        require(!w.try_get_body_transform(zero_gen, dummy), "zero-gen handle must be rejected");
        require(!w.try_get_body_transform(bad_sentinel, dummy), "sentinel handle must be rejected");
        require(!w.remove_body(forged_b_from_a), "remove_body must reject forged handle");
        require(w.invalid_handle_op_count() == ops_before + 5u,
                "invalid_handle_op_count did not track rejected forged/invalid handles");
    }

    std::printf("[PASS] Layer-A / Layer-B complete isolation (hash=0x%016llx, topo=0x%016llx)\n",
                static_cast<unsigned long long>(oracle.layer_a_hash),
                static_cast<unsigned long long>(oracle.topo_hash));
}

void testPhysicsSameTopologyRollbackMetadata() {
    using namespace ae::physics;

    PhysicsWorld w, fresh;
    require(w.init() && fresh.init(), "metadata rollback init failed");
    const BodyHandle floor  = w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f});
    const BodyHandle sphere = w.add_dynamic_sphere({0.0f, 0.52f, 0.0f}, 0.5f, 2.0f, false);
    require(floor.valid() && sphere.valid(), "metadata rollback body creation failed");
    require(w.try_set_body_entity_material(floor, 10u, 3u), "set floor material failed");
    require(w.try_set_body_entity_material(sphere, 1u, 7u), "set sphere material=7 failed");
    require(w.try_step(1.0f / 60.0f), "metadata pre-save step failed");

    PhysicsSnapshot snap{};
    require(w.save_snapshot(snap), "metadata save_snapshot failed");

    // Mutate material & entity on same topology
    require(w.try_set_body_entity_material(sphere, 2u, 9u), "mutate sphere material=9 failed");
    require(w.get_body_material(sphere) == 9u, "expected mutated material 9");
    require(snap.topology_hash == w.compute_topology_hash(), "metadata mutation should remain same topology");

    // 1. Strict same-topology fast path (allow_topology_rebuild = false)
    require(w.restore_snapshot(snap, nullptr, false), "strict same-topology restore failed");
    require(w.get_body_material(sphere) == 7u, "same-topology strict restore failed to restore material_id=7");
    PhysicsSnapshot resaved{};
    require(w.save_snapshot(resaved) && resaved.bytes == snap.bytes,
            "resaved snapshot after same-topology restore must match original 0-bit");

    // 2. Legacy backup restore path
    require(w.try_set_body_entity_material(sphere, 3u, 11u), "second mutate material=11 failed");
    require(w.restore_snapshot_legacy_backup(snap), "legacy backup restore failed");
    require(w.get_body_material(sphere) == 7u, "legacy backup restore failed to restore material_id=7");

    // 3. Fresh-world full-rebuild restore
    require(fresh.restore_snapshot(snap, nullptr, true), "fresh-world restore failed");
    require(fresh.get_body_material(sphere) == 7u, "fresh-world restore failed to restore material_id=7");

    // 4. Subsequent contact events must carry restored entity_id=1, material_id=7 identically on both worlds
    require(w.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f), "post-restore contact step failed");
    require(!w.contact_events().empty(), "expected active contact events after restore step");
    bool verified_mat = false;
    for (const auto& ev : w.contact_events()) {
        if (ev.body_a == sphere.index) {
            require(ev.entity_a == 1u && ev.material_a == 7u, "contact event carried stale entity/material on body_a");
            verified_mat = true;
        } else if (ev.body_b == sphere.index) {
            require(ev.entity_b == 1u && ev.material_b == 7u, "contact event carried stale entity/material on body_b");
            verified_mat = true;
        }
    }
    require(verified_mat, "expected contact event involving sphere");
    require(w.compute_contact_events_hash() == fresh.compute_contact_events_hash(),
            "same-topology vs fresh-world contact events hash diverged after material rollback");

    std::printf("[PASS] Same-topology rollback metadata restoration (material=7, contacts=0x%016llx)\n",
                static_cast<unsigned long long>(w.compute_contact_events_hash()));
}

void testPhysicsSeparateEventAfterRestore() {
    using namespace ae::physics;

    auto count_separate = [](const PhysicsWorld& world) -> int {
        int n = 0;
        for (const auto& ev : world.contact_events()) {
            if (ev.kind == static_cast<uint8_t>(ContactKind::Separate)) ++n;
        }
        return n;
    };

    // Scenario A: Immediate remove_body() right after fresh-world restore AND after same-topology rollback
    {
        PhysicsWorld oracle, fresh, inplace;
        require(oracle.init() && fresh.init() && inplace.init(), "separate test init failed");
        require(oracle.add_static_box({0.0f, -1.0f, 0.0f}, {3.0f, 1.0f, 3.0f}).valid(), "oracle floor failed");
        const BodyHandle sphere = oracle.add_dynamic_sphere({0.0f, 0.97f, 0.0f}, 1.0f, 1.0f, false);
        require(sphere.valid(), "oracle sphere failed");
        require(oracle.try_set_body_entity_material(sphere, 42u, 7u), "set sphere metadata failed");
        require(oracle.try_step(1.0f / 60.0f), "oracle contact step failed");
        require(!oracle.contact_events().empty(), "expected contact at save tick");

        PhysicsSnapshot snap{};
        require(oracle.save_snapshot(snap), "separate save_snapshot failed");
        require(fresh.restore_snapshot(snap, nullptr, true), "fresh restore failed");
        require(inplace.restore_snapshot(snap, nullptr, true), "inplace initial restore failed");

        // Advance inplace world so sphere separates cleanly (clearing active_contacts), then rollback same-topology!
        require(inplace.try_set_body_linear_velocity(sphere, {0.0f, 15.0f, 0.0f}), "launch inplace sphere failed");
        for (int t = 0; t < 10; ++t) {
            require(inplace.try_step(1.0f / 60.0f), "inplace separation step failed");
        }
        require(inplace.restore_snapshot(snap, nullptr, false), "inplace same-topology rollback failed");

        require(oracle.remove_body(sphere) && fresh.remove_body(sphere) && inplace.remove_body(sphere),
                "remove_body after restore failed");
        require(count_separate(oracle) == 1 && count_separate(fresh) == 1 && count_separate(inplace) == 1,
                "separate_event_after_restore immediate Separate count mismatch");

        require(oracle.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f) && inplace.try_step(1.0f / 60.0f),
                "post-remove step failed");
        require(count_separate(oracle) == 1 && count_separate(fresh) == 1 && count_separate(inplace) == 1,
                "separate_event_after_restore next-tick Separate count mismatch");
        require(oracle.compute_contact_events_hash() == fresh.compute_contact_events_hash() &&
                oracle.compute_contact_events_hash() == inplace.compute_contact_events_hash(),
                "separate_event_after_restore contact hash diverged");
    }

    // Scenario B: Natural separation on subsequent step after restore
    {
        PhysicsWorld oracle, fresh, inplace;
        require(oracle.init() && fresh.init() && inplace.init(), "natural separate init failed");
        require(oracle.add_static_box({0.0f, -1.0f, 0.0f}, {3.0f, 1.0f, 3.0f}).valid(), "floor failed");
        const BodyHandle sphere = oracle.add_dynamic_sphere({0.0f, 0.97f, 0.0f}, 1.0f, 1.0f, false);
        require(sphere.valid() && oracle.try_set_body_entity_material(sphere, 77u, 5u), "sphere setup failed");
        require(oracle.try_step(1.0f / 60.0f), "contact step failed");

        PhysicsSnapshot snap{};
        require(oracle.save_snapshot(snap), "save failed");
        require(fresh.restore_snapshot(snap, nullptr, true), "fresh restore failed");
        require(inplace.restore_snapshot(snap, nullptr, true), "inplace setup restore failed");
        require(inplace.try_set_body_entity_material(sphere, 88u, 99u), "mutate inplace metadata failed");
        require(inplace.restore_snapshot(snap, nullptr, false), "inplace rollback failed");

        require(oracle.try_set_body_linear_velocity(sphere, {0.0f, 12.0f, 0.0f}) &&
                fresh.try_set_body_linear_velocity(sphere, {0.0f, 12.0f, 0.0f}) &&
                inplace.try_set_body_linear_velocity(sphere, {0.0f, 12.0f, 0.0f}),
                "set upward velocity failed");
        bool saw_sep = false;
        for (int t = 0; t < 5; ++t) {
            require(oracle.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f) && inplace.try_step(1.0f / 60.0f),
                    "natural separation step failed");
            require(oracle.compute_contact_events_hash() == fresh.compute_contact_events_hash() &&
                    oracle.compute_contact_events_hash() == inplace.compute_contact_events_hash(),
                    "natural separation contact hash diverged at step " + std::to_string(t));
            if (count_separate(oracle) > 0) saw_sep = true;
        }
        require(saw_sep, "expected natural Separate contact event");
    }

    std::printf("[PASS] Separate contact event restoration after fresh and same-topology restore\n");
}

void testPhysicsLegacyV4SnapshotCompatibility() {
    using namespace ae::physics;

    PhysicsWorld w;
    require(w.init(), "legacy v4 init failed");
    require(w.add_static_box({0.0f, -1.0f, 0.0f}, {3.0f, 1.0f, 3.0f}).valid(), "floor failed");
    const BodyHandle sphere = w.add_dynamic_sphere({0.0f, 0.97f, 0.0f}, 1.0f, 1.0f, false);
    require(sphere.valid() && w.try_set_body_entity_material(sphere, 12u, 7u), "sphere setup failed");
    require(w.try_step(1.0f / 60.0f), "step failed");

    PhysicsSnapshot modern{};
    require(w.save_snapshot(modern), "modern save failed");

    // Strip the optional AECT contact trailer to produce an exact v0.3.0 v4 snapshot wire image
    const uint8_t aect_le[4] = {0x54u, 0x43u, 0x45u, 0x41u}; // 0x41454354 LE
    size_t trailer_pos = modern.bytes.size();
    for (size_t p = 88u; p + 4u <= modern.bytes.size(); ++p) {
        if (std::memcmp(modern.bytes.data() + p, aect_le, 4u) == 0) {
            trailer_pos = p;
            break;
        }
    }
    require(trailer_pos < modern.bytes.size(), "expected AECT contact trailer in active-contact snapshot");

    auto rebuild_v4_header = [](PhysicsSnapshot& s, uint32_t new_topo_len) {
        const size_t payload_len = s.bytes.size() - 88u;
        const uint8_t* payload   = s.bytes.data() + 88u;
        const uint64_t xxh3      = ae::core::xxh3_64(payload, payload_len, s.tick ^ s.topology_hash ^ s.navmesh_hash_64);
        const uint64_t fnv       = ae::core::xxh3_64(
            payload, payload_len, 0x9E3779B97F4A7C15ULL ^ xxh3 ^ (s.tick * 0xBF58476D1CE4E5B9ULL));
        auto patch_u32 = [&](size_t off, uint32_t v) {
            s.bytes[off + 0] = static_cast<uint8_t>(v & 0xFFu);
            s.bytes[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            s.bytes[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            s.bytes[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        };
        auto patch_u64 = [&](size_t off, uint64_t v) {
            for (size_t i = 0; i < 8u; ++i) s.bytes[off + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
        };
        patch_u32(52u, new_topo_len);
        patch_u64(56u, static_cast<uint64_t>(s.bytes.size()));
        patch_u64(64u, xxh3);
        patch_u64(72u, fnv);
        s.xxh3_hash  = xxh3;
        s.fnv1a_hash = fnv;
    };

    uint32_t orig_topo_len = 0u;
    ae::core::LeReader hr(modern.bytes.data() + 52u, 4u);
    require(hr.read_u32(orig_topo_len), "read orig topo_len failed");
    const size_t stripped_bytes = modern.bytes.size() - trailer_pos;

    PhysicsSnapshot legacy_v4 = modern;
    legacy_v4.bytes.resize(trailer_pos);
    rebuild_v4_header(legacy_v4, orig_topo_len - static_cast<uint32_t>(stripped_bytes));

    // Legacy v4 snapshot must open cleanly on BOTH fresh-world rebuild and same-topology fast path
    PhysicsWorld fresh;
    require(fresh.init(), "fresh init failed");
    require(fresh.restore_snapshot(legacy_v4, nullptr, true), "v4_snapshot_still_opens (fresh rebuild) failed");
    require(fresh.compute_layer_a_hash() == w.compute_layer_a_hash(), "legacy v4 Layer-A hash mismatch");
    require(fresh.get_body_material(sphere) == 7u, "legacy v4 material_id mismatch");

    require(fresh.try_set_body_entity_material(sphere, 99u, 13u), "mutate material before legacy v4 fast restore failed");
    require(fresh.restore_snapshot(legacy_v4, nullptr, false), "v4_snapshot_still_opens (same-topology) failed");
    require(fresh.get_body_material(sphere) == 7u, "legacy v4 same-topology material restore failed");

    // Corrupt trailer (valid header checksums, invalid trailer magic) MUST be rejected atomically with 0-bit mutation
    PhysicsSnapshot bad_trailer = legacy_v4;
    bad_trailer.bytes.push_back(0xDEu);
    bad_trailer.bytes.push_back(0xADu);
    bad_trailer.bytes.push_back(0xBEu);
    bad_trailer.bytes.push_back(0xEFu);
    rebuild_v4_header(bad_trailer, orig_topo_len - static_cast<uint32_t>(stripped_bytes) + 4u);

    const uint64_t pre_bad_hash = fresh.compute_layer_a_hash();
    require(!fresh.restore_snapshot(bad_trailer, nullptr, false), "corrupt trailer must fail same-topology restore");
    require(fresh.compute_layer_a_hash() == pre_bad_hash, "failed corrupt-trailer restore mutated state");
    PhysicsWorld fresh2;
    require(fresh2.init(), "fresh2 init failed");
    require(!fresh2.restore_snapshot(bad_trailer, nullptr, true), "corrupt trailer must fail rebuild restore");

    std::printf("[PASS] Legacy v4 snapshot backward compatibility & corrupt-trailer rejection\n");
}

void testPhysicsRollbackFreshProcessDeterminism() {
    using namespace ae::physics;

    PhysicsWorld live;
    require(live.init(), "rollback determinism init failed");
    require(live.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f}).valid(), "floor failed");
    const BodyHandle b0 = live.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.4f, 1.5f, false);
    const BodyHandle b1 = live.add_dynamic_box({1.2f, 2.5f, 0.0f}, {0.35f, 0.35f, 0.35f}, 2.0f, false);
    require(b0.valid() && b1.valid(), "initial bodies failed");
    for (int t = 0; t < 10; ++t) {
        require(live.try_step(1.0f / 60.0f), "pre-snapshot step failed");
    }

    PhysicsSnapshot s_t{};
    require(live.save_snapshot(s_t), "save S_t failed");

    // Advance discarded branch t+k with many spawns & removals so next_gen advances far ahead
    std::vector<BodyHandle> discarded;
    for (int i = 0; i < 8; ++i) {
        BodyHandle d = live.add_dynamic_sphere({static_cast<float>(i) * 0.8f - 3.0f, 4.0f, 2.0f}, 0.3f, 1.0f, false);
        require(d.valid(), "discarded branch spawn failed");
        discarded.push_back(d);
    }
    require(live.try_step(1.0f / 60.0f), "discarded branch step failed");
    for (int i = 0; i < 4; ++i) {
        require(live.remove_body(discarded[static_cast<size_t>(i)]), "discarded branch remove failed");
    }
    require(live.try_step(1.0f / 60.0f), "discarded branch step 2 failed");

    // Rollback in-memory vs brand-new process/world restore of S_t
    require(live.restore_snapshot(s_t, nullptr, true), "in-memory rollback to S_t failed");
    PhysicsWorld fresh;
    require(fresh.init(), "fresh world init failed");
    require(fresh.restore_snapshot(s_t, nullptr, true), "fresh world restore of S_t failed");

    // Subsequent spawns, removals, stepping, and S_{t+1} bytes MUST be 0-bit identical (no leaked next_gen)
    const BodyHandle l_a = live.add_dynamic_sphere({-1.5f, 3.0f, 0.5f}, 0.32f, 1.2f, false);
    const BodyHandle f_a = fresh.add_dynamic_sphere({-1.5f, 3.0f, 0.5f}, 0.32f, 1.2f, false);
    require(l_a.valid() && f_a.valid() && l_a.index == f_a.index && l_a.generation == f_a.generation,
            "in-memory rollback BodyHandle diverged from fresh-world restore");

    // Within a single timeline: freeing a slot and respawning MUST strictly increment generation (no aliasing)
    require(live.remove_body(l_a) && fresh.remove_body(f_a), "remove newly spawned body failed");
    BodyTransform dummy{};
    require(!live.try_get_body_transform(l_a, dummy), "freed handle must be rejected on same timeline");

    const BodyHandle l_b = live.add_dynamic_box({-1.5f, 3.2f, 0.5f}, {0.3f, 0.3f, 0.3f}, 1.8f, false);
    const BodyHandle f_b = fresh.add_dynamic_box({-1.5f, 3.2f, 0.5f}, {0.3f, 0.3f, 0.3f}, 1.8f, false);
    require(l_b.valid() && f_b.valid() && l_b.index == l_a.index && l_b.generation > l_a.generation,
            "reused slot must increment generation monotonically on timeline");
    require(l_b.index == f_b.index && l_b.generation == f_b.generation,
            "post-reuse handle diverged between in-memory rollback and fresh-world restore");
    require(!live.try_get_body_transform(l_a, dummy),
            "freed handle must not alias newly spawned body in reused slot");

    for (int t = 0; t < 15; ++t) {
        require(live.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f), "post-rollback step failed");
    }

    require(live.compute_layer_a_hash() == fresh.compute_layer_a_hash(),
            "post-rollback Layer-A hash diverged from fresh-world restore");
    require(live.compute_contact_events_hash() == fresh.compute_contact_events_hash(),
            "post-rollback contact hash diverged from fresh-world restore");

    PhysicsSnapshot s_live_next{}, s_fresh_next{};
    require(live.save_snapshot(s_live_next) && fresh.save_snapshot(s_fresh_next), "save S_{t+1} failed");
    require(s_live_next.bytes == s_fresh_next.bytes,
            "S_{t+1} snapshot bytes diverged between in-memory rollback and fresh-world restore");

    std::printf("[PASS] In-memory rollback == fresh-world determinism (hash=0x%016llx, snap_xxh3=0x%016llx)\n",
                static_cast<unsigned long long>(live.compute_layer_a_hash()),
                static_cast<unsigned long long>(s_live_next.xxh3_hash));
}

void testPhysicsSnapshotAndLayerBSoundness() {
    using namespace ae::physics;

    auto reseal_snapshot = [](PhysicsSnapshot& s, uint32_t new_jolt_len, uint32_t new_topo_len) {
        const size_t payload_len = s.bytes.size() - 88u;
        const uint8_t* payload   = s.bytes.data() + 88u;
        const uint64_t xxh3      = ae::core::xxh3_64(payload, payload_len, s.tick ^ s.topology_hash ^ s.navmesh_hash_64);
        const uint64_t fnv       = ae::core::xxh3_64(
            payload, payload_len, 0x9E3779B97F4A7C15ULL ^ xxh3 ^ (s.tick * 0xBF58476D1CE4E5B9ULL));
        auto patch_u32 = [&](size_t off, uint32_t v) {
            s.bytes[off + 0] = static_cast<uint8_t>(v & 0xFFu);
            s.bytes[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            s.bytes[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            s.bytes[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        };
        auto patch_u64 = [&](size_t off, uint64_t v) {
            for (size_t i = 0; i < 8u; ++i) s.bytes[off + i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
        };
        patch_u32(40u, new_jolt_len);
        patch_u32(52u, new_topo_len);
        patch_u64(56u, static_cast<uint64_t>(s.bytes.size()));
        patch_u64(64u, xxh3);
        patch_u64(72u, fnv);
        s.xxh3_hash  = xxh3;
        s.fnv1a_hash = fnv;
    };

    // (A) Full-rebuild restore must NOT reset Layer-B visual pool generations to 1 (no stale handle aliasing)
    {
        PhysicsWorld w;
        require(w.init(), "layer-B gen test init failed");
        require(w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f}).valid(), "floor failed");
        const BodyHandle a0 = w.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.5f, 1.0f, false);
        require(a0.valid() && w.try_step(1.0f / 60.0f), "a0 step failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "save_snapshot failed");

        // Trigger topology divergence so restore executes full-rebuild path
        const BodyHandle extraA = w.add_dynamic_box({2.0f, 2.0f, 0.0f}, {0.4f, 0.4f, 0.4f}, 1.0f, false);
        require(extraA.valid(), "extraA spawn failed");

        // Spawn Layer-B visual body before full-rebuild restore
        const BodyHandle staleB = w.add_dynamic_sphere({-2.0f, 3.0f, 0.0f}, 0.25f, 0.5f, true);
        require(staleB.valid() && staleB.is_visual_layer_b(), "staleB spawn failed");

        // Full-rebuild restore clears Layer-B visual world while advancing Layer-B generation monotonically
        require(w.restore_snapshot(snap, nullptr, true), "full-rebuild restore failed");
        BodyTransform dummy{};
        require(!w.try_get_body_transform(staleB, dummy), "staleB must be invalid after full-rebuild restore");

        // Spawn new Layer-B visual body in slot 0: MUST receive a strictly newer generation than staleB!
        const BodyHandle freshB = w.add_dynamic_sphere({-2.0f, 4.0f, 0.0f}, 0.25f, 0.5f, true);
        require(freshB.valid() && freshB.is_visual_layer_b(), "freshB spawn failed");
        require(freshB.generation != staleB.generation,
                "Layer-B generation reset to stale value across full-rebuild restore");
        require(!w.remove_body(staleB), "staleB handle must be rejected and never alias freshB");
        require(w.try_get_body_transform(freshB, dummy), "freshB must remain alive after staleB removal attempt");
    }

    // (B) Trailing byte in Jolt snapshot section fails restore AND leaves live physics world 0-bit unchanged
    {
        PhysicsWorld w;
        require(w.init(), "trailing-jolt init failed");
        require(w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f}).valid(), "floor failed");
        const BodyHandle s = w.add_dynamic_sphere({0.0f, 3.0f, 0.0f}, 0.5f, 1.0f, false);
        require(s.valid() && w.try_step(1.0f / 60.0f), "initial step failed");

        PhysicsSnapshot snap_t1{};
        require(w.save_snapshot(snap_t1), "save snap_t1 failed");

        // Advance world so live state differs markedly from snap_t1
        for (int t = 0; t < 15; ++t) {
            require(w.try_step(1.0f / 60.0f), "advance step failed");
        }
        const uint64_t live_hash_before = w.compute_layer_a_hash();
        require(live_hash_before != 0u, "live hash must be non-zero");

        // Inject 1 trailing byte at the end of the Jolt section and reseal header checksums
        uint32_t jolt_len = 0u, topo_len = 0u;
        ae::core::LeReader rj(snap_t1.bytes.data() + 40u, 4u);
        ae::core::LeReader rt(snap_t1.bytes.data() + 52u, 4u);
        require(rj.read_u32(jolt_len) && rt.read_u32(topo_len), "read section lengths failed");

        PhysicsSnapshot bad_jolt = snap_t1;
        bad_jolt.bytes.insert(bad_jolt.bytes.begin() + static_cast<std::ptrdiff_t>(88u + jolt_len), 0x7Fu);
        reseal_snapshot(bad_jolt, jolt_len + 1u, topo_len);

        require(!w.restore_snapshot(bad_jolt, nullptr, false),
                "trailing byte in Jolt section must fail same-topology restore");
        require(w.compute_layer_a_hash() == live_hash_before,
                "failed Jolt restore with trailing byte corrupted live physics world state");
    }

    // (C) Same-topology restore rejects tampered friction with stale topo_hash identically to full-rebuild
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "tampered-friction init failed");
        require(w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f}).valid(), "floor failed");
        BodyMaterialOptions mat{};
        mat.friction = 0.4375f; // distinct exact float pattern
        const BodyHandle s = w.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.5f, 1.0f, false, mat);
        require(s.valid() && w.try_step(1.0f / 60.0f), "step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "save failed");
        uint32_t jolt_len = 0u, char_len = 0u, nav_len = 0u, topo_len = 0u;
        ae::core::LeReader hr(snap.bytes.data() + 40u, 16u);
        require(hr.read_u32(jolt_len) && hr.read_u32(char_len) && hr.read_u32(nav_len) && hr.read_u32(topo_len),
                "read header section lengths failed");

        const size_t topo_start = 88u + jolt_len + char_len + nav_len;
        const uint32_t orig_bits = ae::core::f32_to_bits(0.4375f);
        const uint32_t new_bits  = ae::core::f32_to_bits(0.9375f);
        uint8_t needle[4]{
            static_cast<uint8_t>(orig_bits & 0xFFu),
            static_cast<uint8_t>((orig_bits >> 8) & 0xFFu),
            static_cast<uint8_t>((orig_bits >> 16) & 0xFFu),
            static_cast<uint8_t>((orig_bits >> 24) & 0xFFu),
        };
        size_t found_pos = snap.bytes.size();
        for (size_t p = topo_start; p + 4u <= snap.bytes.size(); ++p) {
            if (std::memcmp(snap.bytes.data() + p, needle, 4u) == 0) {
                found_pos = p;
                break;
            }
        }
        require(found_pos < snap.bytes.size(), "expected serialized friction 0.4375f in topology section");

        PhysicsSnapshot tampered = snap;
        tampered.bytes[found_pos + 0] = static_cast<uint8_t>(new_bits & 0xFFu);
        tampered.bytes[found_pos + 1] = static_cast<uint8_t>((new_bits >> 8) & 0xFFu);
        tampered.bytes[found_pos + 2] = static_cast<uint8_t>((new_bits >> 16) & 0xFFu);
        tampered.bytes[found_pos + 3] = static_cast<uint8_t>((new_bits >> 24) & 0xFFu);
        reseal_snapshot(tampered, jolt_len, topo_len); // keep stale topo_hash!

        const bool same_ok  = w.restore_snapshot(tampered, nullptr, false);
        const bool build_ok = fresh.restore_snapshot(tampered, nullptr, true);
        require(!same_ok && !build_ok,
                "tampered friction with stale topo_hash must be rejected by BOTH same-topology and full-rebuild");
    }

    // (D) Corrupt AECT trailer with body_a == body_b must be rejected by restore_snapshot
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "self-contact AECT init failed");
        require(w.add_static_box({0.0f, -1.0f, 0.0f}, {3.0f, 1.0f, 3.0f}).valid(), "floor failed");
        const BodyHandle s = w.add_dynamic_sphere({0.0f, 0.97f, 0.0f}, 1.0f, 1.0f, false);
        require(s.valid() && w.try_step(1.0f / 60.0f), "contact step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "save failed");
        uint32_t jolt_len = 0u, topo_len = 0u;
        ae::core::LeReader rj(snap.bytes.data() + 40u, 4u);
        ae::core::LeReader rt(snap.bytes.data() + 52u, 4u);
        require(rj.read_u32(jolt_len) && rt.read_u32(topo_len), "read lengths failed");

        const uint8_t aect_le[4] = {0x54u, 0x43u, 0x45u, 0x41u}; // 0x41454354 LE
        size_t aect_pos = snap.bytes.size();
        for (size_t p = 88u; p + 20u <= snap.bytes.size(); ++p) {
            if (std::memcmp(snap.bytes.data() + p, aect_le, 4u) == 0) {
                aect_pos = p;
                break;
            }
        }
        require(aect_pos < snap.bytes.size(), "expected AECT trailer in contact snapshot");

        // Layout after AECT magic(4): version(4), active_cnt(4), first entry: sub_shape_key(8), body_a(4), body_b(4)
        PhysicsSnapshot self_contact = snap;
        const size_t first_body_a = aect_pos + 20u;
        const size_t first_body_b = aect_pos + 24u;
        std::memcpy(self_contact.bytes.data() + first_body_b,
                    self_contact.bytes.data() + first_body_a, 4u);
        reseal_snapshot(self_contact, jolt_len, topo_len);

        require(!w.restore_snapshot(self_contact, nullptr, false),
                "AECT trailer with body_a == body_b must fail same-topology restore");
        require(!fresh.restore_snapshot(self_contact, nullptr, true),
                "AECT trailer with body_a == body_b must fail full-rebuild restore");
    }

    // (E) Cross-world restore with matching topo_hash but differing dead-slot generations / next_gen succeeds
    {
        PhysicsWorld wA, wB;
        require(wA.init() && wB.init(), "cross-world topo init failed");
        // World A: spawn & remove a dummy box before spawning final box + char
        const BodyHandle dummy = wA.add_dynamic_box({5.0f, 5.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 1.0f, false);
        require(dummy.valid() && wA.remove_body(dummy), "wA dummy spawn/remove failed");
        const BodyHandle boxA  = wA.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 1.0f, false);
        const CharHandle chA   = wA.add_character({2.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        require(boxA.valid() && chA.valid() && wA.try_step(1.0f / 60.0f), "wA step failed");

        // World B: same live box + char, but different dead-slot/next_gen history (dummy char instead of dummy box)
        const CharHandle dummyC = wB.add_character({-5.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        require(dummyC.valid() && wB.remove_character(dummyC), "wB dummy char spawn/remove failed");
        const BodyHandle boxB   = wB.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 1.0f, false);
        const CharHandle chB    = wB.add_character({2.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        require(boxB.valid() && chB.valid() && wB.try_step(1.0f / 60.0f), "wB step failed");

        PhysicsSnapshot snapA{};
        require(wA.save_snapshot(snapA), "wA save failed");
        require(wB.restore_snapshot(snapA, nullptr, true),
                "restore_snapshot must succeed across worlds with matching topo_hash and differing dead-slot metadata");
        require(wB.compute_layer_a_hash() == wA.compute_layer_a_hash(),
                "cross-world restored Layer-A hash must match 0-bit");
    }

    // (F) Duplicate character slot index in snapshot must be rejected with 0-bit live world mutation
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "dup-char init failed");
        require(w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f}).valid(), "floor failed");
        const CharHandle c0 = w.add_character({-1.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        const CharHandle c1 = w.add_character({ 1.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        require(c0.valid() && c1.valid() && w.try_step(1.0f / 60.0f), "dup-char step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "dup-char save failed");
        const uint64_t live_before = w.compute_layer_a_hash();

        uint32_t jolt_len = 0u, char_len = 0u, nav_len = 0u, topo_len = 0u;
        ae::core::LeReader hr(snap.bytes.data() + 40u, 16u);
        require(hr.read_u32(jolt_len) && hr.read_u32(char_len) && hr.read_u32(nav_len) && hr.read_u32(topo_len),
                "read header lengths failed");

        // Parse first char record and duplicate it as record 1 (omitting slot 1)
        const size_t char_start = 88u + jolt_len;
        ae::core::LeReader cr(snap.bytes.data() + char_start, char_len);
        uint32_t idx0 = 0u, gen0 = 0u, cv0_len = 0u;
        float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
        require(cr.read_u32(idx0) && cr.read_u32(gen0) &&
                cr.read_f32(dvx) && cr.read_f32(dvy) && cr.read_f32(dvz) && cr.read_u32(cv0_len),
                "parse char 0 failed");
        const size_t rec0_bytes = cr.pos() + cv0_len;
        std::vector<uint8_t> dup_chars;
        dup_chars.insert(dup_chars.end(), snap.bytes.data() + char_start, snap.bytes.data() + char_start + rec0_bytes);
        dup_chars.insert(dup_chars.end(), snap.bytes.data() + char_start, snap.bytes.data() + char_start + rec0_bytes);

        PhysicsSnapshot dup_snap = snap;
        dup_snap.bytes.erase(dup_snap.bytes.begin() + static_cast<std::ptrdiff_t>(char_start),
                             dup_snap.bytes.begin() + static_cast<std::ptrdiff_t>(char_start + char_len));
        dup_snap.bytes.insert(dup_snap.bytes.begin() + static_cast<std::ptrdiff_t>(char_start),
                              dup_chars.begin(), dup_chars.end());
        // Patch char_len at offset 44, then reseal total_len + xxh3 + secondary hash
        const uint32_t new_char_len = static_cast<uint32_t>(dup_chars.size());
        dup_snap.bytes[44] = static_cast<uint8_t>(new_char_len & 0xFFu);
        dup_snap.bytes[45] = static_cast<uint8_t>((new_char_len >> 8) & 0xFFu);
        dup_snap.bytes[46] = static_cast<uint8_t>((new_char_len >> 16) & 0xFFu);
        dup_snap.bytes[47] = static_cast<uint8_t>((new_char_len >> 24) & 0xFFu);
        reseal_snapshot(dup_snap, jolt_len, topo_len);

        require(!w.restore_snapshot(dup_snap, nullptr, false),
                "duplicate char slot snapshot must fail same-topology restore");
        require(w.compute_layer_a_hash() == live_before,
                "failed duplicate char slot restore must leave live world 0-bit unchanged");
        require(!fresh.restore_snapshot(dup_snap, nullptr, true),
                "duplicate char slot snapshot must fail full-rebuild restore");
    }

    // (G) Tampered Mesh vertex coordinate with stale shape_hash must fail BOTH same-topology & full-rebuild
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "tampered-mesh init failed");
        const ae::core::Vec3 verts[3] = {{-4.0f, 0.0f, -4.0f}, {4.0f, 0.0f, -4.0f}, {0.0f, 0.0f, 4.0f}};
        const uint32_t indices[3]     = {0u, 1u, 2u};
        const BodyHandle mh = w.add_static_triangle_mesh(verts, 3u, indices, 3u, StaticTransform{}, 11ULL);
        require(mh.valid() && w.try_step(1.0f / 60.0f), "mesh setup failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "mesh save failed");
        uint32_t jolt_len = 0u, char_len = 0u, nav_len = 0u, topo_len = 0u;
        ae::core::LeReader hr(snap.bytes.data() + 40u, 16u);
        require(hr.read_u32(jolt_len) && hr.read_u32(char_len) && hr.read_u32(nav_len) && hr.read_u32(topo_len),
                "read mesh header failed");

        const size_t topo_start = 88u + jolt_len + char_len + nav_len;
        const uint32_t needle_bits = ae::core::f32_to_bits(-4.0f);
        uint8_t needle[4]{
            static_cast<uint8_t>(needle_bits & 0xFFu),
            static_cast<uint8_t>((needle_bits >> 8) & 0xFFu),
            static_cast<uint8_t>((needle_bits >> 16) & 0xFFu),
            static_cast<uint8_t>((needle_bits >> 24) & 0xFFu),
        };
        size_t pos = snap.bytes.size();
        for (size_t p = topo_start; p + 4u <= snap.bytes.size(); ++p) {
            if (std::memcmp(snap.bytes.data() + p, needle, 4u) == 0) {
                pos = p;
                break;
            }
        }
        require(pos < snap.bytes.size(), "expected serialized mesh vertex -4.0f in topology section");

        PhysicsSnapshot bad_mesh = snap;
        const uint32_t tampered_bits = ae::core::f32_to_bits(-9.5f);
        bad_mesh.bytes[pos + 0] = static_cast<uint8_t>(tampered_bits & 0xFFu);
        bad_mesh.bytes[pos + 1] = static_cast<uint8_t>((tampered_bits >> 8) & 0xFFu);
        bad_mesh.bytes[pos + 2] = static_cast<uint8_t>((tampered_bits >> 16) & 0xFFu);
        bad_mesh.bytes[pos + 3] = static_cast<uint8_t>((tampered_bits >> 24) & 0xFFu);
        reseal_snapshot(bad_mesh, jolt_len, topo_len);

        require(!w.restore_snapshot(bad_mesh, nullptr, false),
                "tampered mesh vertex with stale shape_hash must fail same-topology restore");
        require(!fresh.restore_snapshot(bad_mesh, nullptr, true),
                "tampered mesh vertex with stale shape_hash must fail full-rebuild restore");
    }

    // (H) Contact ring-buffer + pending_remove_separations restore parity (poll once + step matches uninterrupted 0-bit)
    {
        PhysicsWorld orig, restored;
        require(orig.init() && restored.init(), "contact-ring parity init failed");
        require(orig.add_static_box({0.0f, -1.0f, 0.0f}, {3.0f, 1.0f, 3.0f}).valid(), "floor failed");
        const BodyHandle s = orig.add_dynamic_sphere({0.0f, 0.97f, 0.0f}, 1.0f, 1.0f, false);
        require(s.valid() && orig.try_step(1.0f / 60.0f), "contact step failed");
        require(orig.remove_body(s), "remove contacting sphere failed"); // queues Separate in ring + pending_remove_separations

        PhysicsSnapshot snap{};
        require(orig.save_snapshot(snap), "save contact-ring snap failed");
        require(restored.restore_snapshot(snap, nullptr, true), "restore contact-ring snap failed");
        require(restored.compute_contact_events_hash() == orig.compute_contact_events_hash(),
                "unpolled contact ring must match 0-bit immediately after restore");

        PhysicsContactEvent evOrig[16]{}, evRest[16]{};
        const size_t nOrig = orig.poll_contact_events(evOrig, 16u);
        const size_t nRest = restored.poll_contact_events(evRest, 16u);
        require(nOrig > 0u && nOrig == nRest, "poll_contact_events count must match after restore");
        require(orig.try_step(1.0f / 60.0f) && restored.try_step(1.0f / 60.0f), "post-poll step failed");
        require(restored.compute_contact_events_hash() == orig.compute_contact_events_hash() &&
                restored.compute_layer_a_hash() == orig.compute_layer_a_hash(),
                "post-poll step contact events & Layer-A hash must match uninterrupted world 0-bit");
    }

    // (I) Virtual-character slot cap (2 * max_bodies): add_character() enforces cap matching restore_snapshot()
    {
        PhysicsWorldConfig cfg{};
        cfg.max_bodies = 4u;
        PhysicsWorld w, fresh;
        require(w.init(cfg) && fresh.init(cfg), "char-cap init failed");
        std::vector<CharHandle> handles;
        for (int i = 0; i < 8; ++i) {
            const CharHandle ch = w.add_character({3.0f * static_cast<float>(i), 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
            require(ch.valid(), "add_character within 2 * max_bodies cap must succeed");
            handles.push_back(ch);
        }
        require(w.character_count() == 8u, "expected 8 virtual characters");
        const uint64_t hash_before_cap = w.compute_layer_a_hash();
        const CharHandle ninth = w.add_character({27.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        require(!ninth.valid(), "9th add_character must fail closed at 2 * max_bodies cap");
        require(w.character_count() == 8u && w.compute_layer_a_hash() == hash_before_cap,
                "rejected 9th add_character must leave world 0-bit unchanged");

        require(w.try_step(1.0f / 60.0f), "8-char step failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "8-char save_snapshot failed");
        require(fresh.restore_snapshot(snap, nullptr, true),
                "8-char snapshot must round-trip into fresh world with identical max_bodies and rebuild=true");
        require(fresh.character_count() == 8u && fresh.compute_layer_a_hash() == w.compute_layer_a_hash(),
                "8-char restored world must match 0-bit");

        // Removing a character frees its slot for deterministic reuse within cap
        require(w.remove_character(handles[3]), "remove_character failed");
        require(w.character_count() == 7u, "character_count after remove must be 7");
        const CharHandle reused = w.add_character({9.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f);
        require(reused.valid() && w.character_count() == 8u, "freed virtual-character slot must be reusable");
        require(!w.add_character({30.0f, 1.0f, 0.0f}, 0.3f, 0.5f, 70.0f).valid(),
                "cap must still reject once freed slot is refilled");
    }

    std::printf("[PASS] Layer-B monotonic generation, Jolt trailing-byte rollback, friction/mesh/char/contact-ring parity\n");
}

// =============================================================================
// 2B. Snapshot v4 Byte Identity, Sensors, Angular Velocity,
//     Dynamic Capsule / Canonical ConvexHull & 4 Fundamental Joints
// =============================================================================
void testPhysicsOldWorldSnapshotBytesUnchanged() {
    using namespace ae::physics;

    // 1. Pinned golden compatibility check against merge-base pure-v4 snapshot bytes
    //    (exact floor + box + sphere + kinematic + character scene stepped 20 ticks).
    {
        PhysicsWorld w_base, fresh_base;
        require(w_base.init() && fresh_base.init(), "golden v4 init failed");
        const BodyHandle floor = w_base.add_static_box({0.0f, -0.5f, 0.0f}, {12.0f, 0.5f, 12.0f});
        const BodyHandle box   = w_base.add_dynamic_box({-1.0f, 1.5f, 0.0f}, {0.4f, 0.4f, 0.4f}, 2.0f, false);
        const BodyHandle sph   = w_base.add_dynamic_sphere({1.0f, 1.0f, 0.0f}, 0.45f, 1.5f, false);
        const BodyHandle kin   = w_base.add_kinematic_box({0.0f, 3.0f, 0.0f}, {0.5f, 0.25f, 0.5f});
        const CharHandle ch    = w_base.add_character({0.0f, 1.0f, 3.0f}, 0.35f, 0.5f, 70.0f);
        require(floor.valid() && box.valid() && sph.valid() && kin.valid() && ch.valid(),
                "golden v4 body/char creation failed");

        for (int t = 0; t < 20; ++t) {
            require(w_base.try_step(1.0f / 60.0f), "golden v4 step failed");
        }

        PhysicsSnapshot golden{};
        require(w_base.save_snapshot(golden), "golden v4 save failed");
        constexpr size_t   kGoldenV4Bytes      = 1207u;
        constexpr uint64_t kGoldenV4PayloadXxh = 0xb9aa978248972128ULL;
        constexpr uint64_t kGoldenV4WireXxh    = 0x799a3b7c4249f532ULL;
        constexpr uint64_t kGoldenV4TopoHash   = 0xcdd232f2486f2106ULL;
        constexpr uint64_t kGoldenV4LayerAHash = 0xad8093295ca0ba54ULL;
        const uint64_t wire_xxh = ae::core::xxh3_64(golden.bytes.data(), golden.bytes.size(), 0ULL);

        require(golden.schema_version == kPhysicsSnapVersion, "golden v4 schema_version must be 4");
        require(golden.bytes.size() == kGoldenV4Bytes,
                "golden v4 byte length drifted: got " + std::to_string(golden.bytes.size()));
        require(golden.xxh3_hash == kGoldenV4PayloadXxh, "golden v4 payload XXH3 digest drifted");
        require(wire_xxh == kGoldenV4WireXxh, "golden v4 full wire XXH3 digest drifted");
        require(w_base.compute_topology_hash() == kGoldenV4TopoHash, "golden v4 topology hash drifted");
        require(w_base.compute_layer_a_hash() == kGoldenV4LayerAHash, "golden v4 Layer-A hash drifted");

        require(fresh_base.restore_snapshot(golden, nullptr, true), "golden v4 fresh rebuild failed");
        PhysicsSnapshot golden_resave{};
        require(fresh_base.save_snapshot(golden_resave) && golden_resave.bytes == golden.bytes,
                "golden v4 rebuild re-save bytes drifted");
    }

    // 2. Runtime angular velocity on v4 bodies MUST remain pure v4 (zero AEP5 trailer)
    PhysicsWorld w, fresh;
    require(w.init() && fresh.init(), "old_world_snapshot init failed");
    const BodyHandle floor = w.add_static_box({0.0f, -0.5f, 0.0f}, {12.0f, 0.5f, 12.0f});
    const BodyHandle box   = w.add_dynamic_box({-1.0f, 1.5f, 0.0f}, {0.4f, 0.4f, 0.4f}, 2.0f, false);
    const BodyHandle sph   = w.add_dynamic_sphere({1.0f, 1.0f, 0.0f}, 0.45f, 1.5f, false);
    const BodyHandle kin   = w.add_kinematic_box({0.0f, 3.0f, 0.0f}, {0.5f, 0.25f, 0.5f});
    const CharHandle ch    = w.add_character({0.0f, 1.0f, 3.0f}, 0.35f, 0.5f, 70.0f);
    require(floor.valid() && box.valid() && sph.valid() && kin.valid() && ch.valid(),
            "old_world_snapshot body/char creation failed");

    require(w.try_set_angular_velocity(box, {1.25f, -2.5f, 0.75f}), "v4 set_angular_velocity on dynamic failed");
    require(w.try_set_angular_velocity(kin, {0.0f, 1.5f, 0.0f}), "v4 set_angular_velocity on kinematic failed");

    for (int t = 0; t < 20; ++t) {
        require(w.try_step(1.0f / 60.0f), "old_world_snapshot step failed");
    }

    PhysicsSnapshot snap{};
    require(w.save_snapshot(snap), "old_world_snapshot save failed");
    require(snap.schema_version == kPhysicsSnapVersion,
            "old_world_snapshot_bytes_unchanged must emit pure v4 schema_version");

    // Verify wire header version == 4 and zero AEP5 magic bytes anywhere in snapshot
    uint32_t wire_ver = 0u;
    ae::core::LeReader vr(snap.bytes.data() + 4u, 4u);
    require(vr.read_u32(wire_ver) && wire_ver == kPhysicsSnapVersion, "wire header version must be 4");
    const uint8_t aep5_le[4] = {0x35u, 0x50u, 0x45u, 0x41u}; // 0x41455035 LE
    for (size_t p = 88u; p + 4u <= snap.bytes.size(); ++p) {
        require(std::memcmp(snap.bytes.data() + p, aep5_le, 4u) != 0,
                "pure v4 snapshot must not contain AEP5 extension");
    }

    // Same-topology restore and fresh-world rebuild MUST re-emit 0-bit identical v4 bytes
    require(fresh.restore_snapshot(snap, nullptr, true), "fresh v4 rebuild restore failed");
    PhysicsSnapshot fresh_snap{};
    require(fresh.save_snapshot(fresh_snap) && fresh_snap.bytes == snap.bytes,
            "fresh v4 re-save bytes diverged");

    require(w.try_step(1.0f / 60.0f), "advance w before same-topology v4 restore failed");
    require(w.restore_snapshot(snap, nullptr, false), "same-topology v4 restore failed");
    PhysicsSnapshot same_snap{};
    require(w.save_snapshot(same_snap) && same_snap.bytes == snap.bytes,
            "same-topology v4 re-save bytes diverged");

    for (int t = 0; t < 20; ++t) {
        require(w.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f), "post-v4-restore step failed");
    }
    require(w.compute_layer_a_hash() == fresh.compute_layer_a_hash(),
            "post-v4-restore Layer-A hash diverged");

    std::printf("[PASS] old_world_snapshot_bytes_unchanged (v4 bytes=%zu, xxh3=0x%016llx)\n",
                snap.bytes.size(), static_cast<unsigned long long>(snap.xxh3_hash));
}

void testPhysicsSensorTriggersAndRestoreExit() {
    using namespace ae::physics;

    const std::array<ae::core::Vec3, 5> pyramid_pts{{
        {-0.6f, -0.5f, -0.6f},
        { 0.6f, -0.5f, -0.6f},
        { 0.6f, -0.5f,  0.6f},
        {-0.6f, -0.5f,  0.6f},
        { 0.0f,  0.7f,  0.0f},
    }};

    // 1. Verify ZERO physical impulse from sensors (compare sphere flying through 4 sensor shapes vs no-sensor world)
    {
        PhysicsWorld with_sensors, without_sensors;
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        require(with_sensors.init(cfg) && without_sensors.init(cfg), "sensor no-impulse init failed");

        const BodyHandle s_box = with_sensors.add_sensor_box({0.0f, 0.0f, 0.0f}, {0.6f, 0.6f, 0.6f},
                                                             {0.0f, 0.0f, 0.0f, 1.0f}, 101u);
        const BodyHandle s_sph = with_sensors.add_sensor_sphere({1.2f, 0.0f, 0.0f}, 0.55f, 102u);
        BodyDesc cap_sens_desc{};
        cap_sens_desc.position    = {2.4f, 0.0f, 0.0f};
        cap_sens_desc.radius      = 0.45f;
        cap_sens_desc.half_height = 0.5f;
        cap_sens_desc.shape_kind  = BodyShapeKind::Capsule;
        cap_sens_desc.motion_type = BodyMotionType::Kinematic;
        cap_sens_desc.is_sensor   = 1u;
        cap_sens_desc.user_id     = 103u;
        cap_sens_desc.entity_id   = 103u;
        const BodyHandle s_cap = with_sensors.add_body(cap_sens_desc);
        const BodyHandle s_hul = with_sensors.add_sensor_convex_hull({3.6f, 0.0f, 0.0f}, pyramid_pts.data(),
                                                                     pyramid_pts.size(),
                                                                     {0.0f, 0.0f, 0.0f, 1.0f}, 104u);
        require(s_box.valid() && s_sph.valid() && s_cap.valid() && s_hul.valid(),
                "sensor creation across all 4 shapes failed");
        require(with_sensors.is_body_sensor(s_box) && with_sensors.is_body_sensor(s_sph) &&
                with_sensors.is_body_sensor(s_cap) && with_sensors.is_body_sensor(s_hul),
                "is_body_sensor must return true for all sensors");

        const BodyHandle mover_a = with_sensors.add_dynamic_sphere({-1.5f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        const BodyHandle mover_b = without_sensors.add_dynamic_sphere({-1.5f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(mover_a.valid() && mover_b.valid() && !with_sensors.is_body_sensor(mover_a), "mover init failed");
        require(with_sensors.try_set_body_linear_velocity(mover_a, {6.0f, 0.0f, 0.0f}) &&
                without_sensors.try_set_body_linear_velocity(mover_b, {6.0f, 0.0f, 0.0f}),
                "mover velocity init failed");

        // Layer-B visual body inside sensor MUST NEVER emit Layer-A sensor events
        const BodyHandle visual_b = with_sensors.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.3f, 1.0f, true);
        require(visual_b.valid(), "visual Layer-B body failed");

        int enter_cnt = 0, stay_cnt = 0, exit_cnt = 0;
        for (int t = 0; t < 75; ++t) {
            require(with_sensors.try_step(1.0f / 60.0f) && without_sensors.try_step(1.0f / 60.0f),
                    "sensor flythrough step failed");

            // Verify zero physical impulse: mover trajectory must match no-sensor world 0-bit
            BodyTransform ta{}, tb{};
            ae::core::Vec3 wa{}, wb{};
            require(with_sensors.try_get_body_transform(mover_a, ta) &&
                    without_sensors.try_get_body_transform(mover_b, tb), "transform read failed");
            require(with_sensors.try_get_angular_velocity(mover_a, wa) &&
                    without_sensors.try_get_angular_velocity(mover_b, wb), "vel read failed");
            require(ae::core::f32_to_bits(ta.pos.x) == ae::core::f32_to_bits(tb.pos.x) &&
                    ae::core::f32_to_bits(ta.pos.y) == ae::core::f32_to_bits(tb.pos.y) &&
                    ae::core::f32_to_bits(ta.pos.z) == ae::core::f32_to_bits(tb.pos.z) &&
                    ae::core::f32_to_bits(ta.lin_vel.x) == ae::core::f32_to_bits(tb.lin_vel.x) &&
                    ae::core::f32_to_bits(ta.lin_vel.y) == ae::core::f32_to_bits(tb.lin_vel.y) &&
                    ae::core::f32_to_bits(ta.lin_vel.z) == ae::core::f32_to_bits(tb.lin_vel.z) &&
                    ae::core::f32_to_bits(wa.x) == ae::core::f32_to_bits(wb.x),
                    "Layer-A sensor imparted physical impulse to dynamic body!");

            // Verify sensors emit zero physical contact events
            require(with_sensors.contact_events().empty(), "sensor must not emit physical contact events");

            // Verify sensor events are sorted by (sensor, other) and never reference Layer-B
            const auto evs = with_sensors.sensor_events();
            for (size_t i = 0; i < evs.size(); ++i) {
                require(!evs[i].other.is_visual_layer_b() && !evs[i].sensor.is_visual_layer_b(),
                        "Layer-B body leaked into Layer-A sensor events");
                if (i > 0u) {
                    const auto& p = evs[i - 1u];
                    const auto& c = evs[i];
                    require(p.sensor.index < c.sensor.index ||
                            (p.sensor.index == c.sensor.index && p.other.index <= c.other.index),
                            "sensor events must be sorted by (sensor_handle, other_handle)");
                }
                if (evs[i].kind == SensorEventKind::Enter) ++enter_cnt;
                else if (evs[i].kind == SensorEventKind::Stay) ++stay_cnt;
                else if (evs[i].kind == SensorEventKind::Exit) ++exit_cnt;
            }
        }
        require(enter_cnt == 4 && stay_cnt > 0 && exit_cnt == 4,
                "expected 4 Enter, >0 Stay, 4 Exit across 4 sensor shapes, got " +
                    std::to_string(enter_cnt) + "/" + std::to_string(stay_cnt) + "/" + std::to_string(exit_cnt));
    }

    // 2. sensor_exit_after_restore: save while INSIDE sensor, restore in fresh & same-topology worlds,
    //    verify Exit fires 100% identically both on stepping out AND on immediate remove_body()!
    {
        auto count_exit = [](const PhysicsWorld& w) -> int {
            int n = 0;
            for (const auto& e : w.sensor_events()) {
                if (e.kind == SensorEventKind::Exit) ++n;
            }
            return n;
        };

        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        PhysicsWorld oracle, fresh, inplace;
        require(oracle.init(cfg) && fresh.init(cfg) && inplace.init(cfg), "sensor restore init failed");

        const BodyHandle sens  = oracle.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f},
                                                       {0.0f, 0.0f, 0.0f, 1.0f}, 700u);
        const BodyHandle mover = oracle.add_dynamic_sphere({-0.2f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(sens.valid() && mover.valid(), "sensor restore setup failed");
        require(oracle.try_set_body_linear_velocity(mover, {6.0f, 0.0f, 0.0f}), "set mover vel failed");

        // Step 2 ticks so mover is firmly inside sensor (Enter on tick 1, Stay on tick 2)
        require(oracle.try_step(1.0f / 60.0f), "sensor enter step failed");
        require(oracle.sensor_events().size() == 1u && oracle.sensor_events()[0].kind == SensorEventKind::Enter,
                "expected Enter on tick 1");
        require(oracle.try_step(1.0f / 60.0f), "sensor stay step failed");
        require(oracle.sensor_events().size() == 1u && oracle.sensor_events()[0].kind == SensorEventKind::Stay,
                "expected Stay on tick 2");

        PhysicsSnapshot inside_snap{};
        require(oracle.save_snapshot(inside_snap), "save inside_snap failed");
        require(inside_snap.schema_version == kPhysicsSnapVersionV5, "sensor world must emit v5 snapshot");

        // Restore into fresh world (full rebuild) and into inplace world (after advancing out and rolling back)
        require(fresh.restore_snapshot(inside_snap, nullptr, true), "fresh sensor restore failed");
        require(inplace.restore_snapshot(inside_snap, nullptr, true), "inplace initial sensor restore failed");
        for (int t = 0; t < 25; ++t) {
            require(inplace.try_step(1.0f / 60.0f), "inplace advance out of sensor failed");
        }
        require(inplace.restore_snapshot(inside_snap, nullptr, false), "inplace same-topology sensor rollback failed");

        // Branch A: natural step-out Exit parity
        PhysicsWorld oracle_rm, fresh_rm, inplace_rm;
        require(oracle_rm.init(cfg) && fresh_rm.init(cfg) && inplace_rm.init(cfg), "sensor rm init failed");
        require(oracle_rm.restore_snapshot(inside_snap, nullptr, true) &&
                fresh_rm.restore_snapshot(inside_snap, nullptr, true) &&
                inplace_rm.restore_snapshot(inside_snap, nullptr, true), "sensor rm restore failed");

        bool saw_exit = false;
        for (int t = 0; t < 25; ++t) {
            require(oracle.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f) && inplace.try_step(1.0f / 60.0f),
                    "sensor step-out failed");
            require(oracle.compute_sensor_events_hash() == fresh.compute_sensor_events_hash() &&
                    oracle.compute_sensor_events_hash() == inplace.compute_sensor_events_hash(),
                    "sensor_exit_after_restore step-out sensor hash diverged at step " + std::to_string(t));
            require(oracle.compute_layer_a_hash() == fresh.compute_layer_a_hash() &&
                    oracle.compute_layer_a_hash() == inplace.compute_layer_a_hash(),
                    "sensor_exit_after_restore Layer-A hash diverged at step " + std::to_string(t));
            if (count_exit(oracle) > 0) saw_exit = true;
        }
        require(saw_exit, "expected Exit event when body stepped out of sensor after restore");

        // Branch B: immediate remove_body(mover) after restore fires Exit identically
        require(oracle_rm.remove_body(mover) && fresh_rm.remove_body(mover) && inplace_rm.remove_body(mover),
                "remove mover inside sensor failed");
        require(oracle_rm.try_step(1.0f / 60.0f) && fresh_rm.try_step(1.0f / 60.0f) && inplace_rm.try_step(1.0f / 60.0f),
                "post-remove mover step failed");
        require(count_exit(oracle_rm) == 1 && count_exit(fresh_rm) == 1 && count_exit(inplace_rm) == 1,
                "expected 1 Exit after removing body inside sensor");
        require(oracle_rm.compute_sensor_events_hash() == fresh_rm.compute_sensor_events_hash() &&
                oracle_rm.compute_sensor_events_hash() == inplace_rm.compute_sensor_events_hash(),
                "post-remove mover sensor Exit hash diverged");

        // Branch C: immediate remove_body(sens) after restore fires Exit identically
        PhysicsWorld srm_a, srm_b;
        require(srm_a.init(cfg) && srm_b.init(cfg), "sensor remove-sensor init failed");
        require(srm_a.restore_snapshot(inside_snap, nullptr, true) &&
                srm_b.restore_snapshot(inside_snap, nullptr, true), "sensor remove-sensor restore failed");
        require(srm_a.remove_body(sens) && srm_b.remove_body(sens), "remove sensor failed");
        require(srm_a.try_step(1.0f / 60.0f) && srm_b.try_step(1.0f / 60.0f), "post-remove sensor step failed");
        require(count_exit(srm_a) == 1 && count_exit(srm_b) == 1 &&
                srm_a.compute_sensor_events_hash() == srm_b.compute_sensor_events_hash(),
                "expected 0-bit identical Exit when removing sensor body");
    }

    std::printf("[PASS] Sensor triggers (4 shapes, zero impulse, Layer-B isolated, sensor_exit_after_restore)\n");
}

void testPhysicsAngularVelocityAndOffcenterCom() {
    using namespace ae::physics;

    PhysicsWorldConfig cfg{};
    cfg.gravity = {0.0f, 0.0f, 0.0f};
    PhysicsWorld w, fresh;
    require(w.init(cfg) && fresh.init(cfg), "angvel init failed");

    const BodyHandle stat = w.add_static_box({0.0f, -5.0f, 0.0f}, {5.0f, 0.5f, 5.0f});
    require(stat.valid(), "static box failed");

    // Off-center asymmetric ConvexHull (local COM is far from local origin (0, 0, 0))
    const std::array<ae::core::Vec3, 5> offcenter_pts{{
        {2.0f, 0.5f, -0.3f},
        {3.2f, 0.5f, -0.3f},
        {2.6f, 0.5f,  0.9f},
        {2.4f, 1.8f,  0.2f},
        {2.9f, 1.1f,  0.4f},
    }};
    BodyDesc d{};
    d.position         = {1.5f, 2.0f, -0.75f};
    d.angular_velocity = {0.5f, 3.0f, -1.25f};
    d.mass             = 2.5f;
    d.material         = BodyMaterialOptions{0.5f, 0.1f, 0.0f, 0.0f};
    d.shape_kind       = BodyShapeKind::ConvexHull;
    d.motion_type      = BodyMotionType::Dynamic;
    d.hull_points      = offcenter_pts.data();
    d.hull_point_count = offcenter_pts.size();

    const BodyHandle hull = w.add_body(d);
    require(hull.valid(), "off-center convex hull creation failed");

    // Verify GetPosition() reference-origin semantics are preserved when COM != local origin
    BodyTransform tr0{};
    require(w.try_get_body_transform(hull, tr0), "get off-center hull transform failed");
    require(std::fabs(tr0.pos.x - d.position.x) < 1e-5f &&
            std::fabs(tr0.pos.y - d.position.y) < 1e-5f &&
            std::fabs(tr0.pos.z - d.position.z) < 1e-5f,
            "off-center ConvexHull GetPosition() must preserve reference origin, not COM");

    ae::core::Vec3 av0{};
    require(w.try_get_angular_velocity(hull, av0), "get initial angular velocity failed");
    require(std::fabs(av0.x - 0.5f) < 1e-5f &&
            std::fabs(av0.y - 3.0f) < 1e-5f &&
            std::fabs(av0.z - (-1.25f)) < 1e-5f,
            "initial angular_velocity in BodyDesc was not applied");

    // Reject NaN/Inf/static/invalid cleanly without mutating velocity
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    require(!w.try_set_angular_velocity(hull, {nan_v, 0.0f, 0.0f}), "NaN angular velocity must be rejected");
    require(!w.try_set_angular_velocity(hull, {0.0f, inf_v, 0.0f}), "Inf angular velocity must be rejected");
    require(!w.try_set_angular_velocity(stat, {1.0f, 0.0f, 0.0f}), "static angular velocity must be rejected");
    require(!w.try_set_angular_velocity(BodyHandle{}, {1.0f, 0.0f, 0.0f}), "invalid handle must be rejected");

    // Runtime set_angular_velocity on dynamic & kinematic
    const BodyHandle kin = w.add_kinematic_box({-3.0f, 1.0f, 0.0f}, {0.5f, 0.25f, 0.25f});
    require(kin.valid(), "kinematic box failed");
    require(w.try_set_angular_velocity(kin, {0.0f, 2.0f, 0.0f}), "kinematic set_angular_velocity failed");
    require(w.try_set_angular_velocity(hull, {-1.5f, 2.25f, 0.75f}), "dynamic set_angular_velocity failed");

    for (int t = 0; t < 30; ++t) require(w.try_step(1.0f / 60.0f), "angvel pre-save step failed");
    PhysicsSnapshot snap{};
    require(w.save_snapshot(snap) && fresh.restore_snapshot(snap, nullptr, true), "angvel save/restore failed");

    for (int t = 0; t < 60; ++t) {
        require(w.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f), "angvel post-restore step failed");
    }
    require(w.compute_layer_a_hash() == fresh.compute_layer_a_hash(),
            "angular velocity + off-center COM save/restore diverged");
    BodyTransform tr1{};
    require(w.try_get_body_transform(hull, tr1), "get rotated hull transform failed");
    require(std::fabs(tr1.rot.w) < 0.99f, "off-center hull did not rotate under angular velocity");

    std::printf("[PASS] Angular velocity (BodyDesc + runtime + NaN/static guards + off-center COM reference origin)\n");
}

void testPhysicsDynamicCapsuleAndCanonicalConvexHull600t() {
    using namespace ae::physics;

    // 1. Reject invalid / degenerate / coplanar point clouds cleanly
    {
        PhysicsWorld w;
        require(w.init(), "hull reject init failed");
        const std::array<ae::core::Vec3, 3> too_few{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
        const std::array<ae::core::Vec3, 4> flat_coplanar{{{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}}};
        const std::array<ae::core::Vec3, 4> tilted_coplanar{{{0, 0, 0}, {1, 1, 0}, {1, 1, 2}, {0, 0, 2}}};
        const std::array<ae::core::Vec3, 4> dup_collapsed{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0}}};
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const std::array<ae::core::Vec3, 4> with_nan{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, nan_v}}};

        require(!w.add_dynamic_convex_hull({0, 2, 0}, nullptr, 4u, 1.0f).valid(), "nullptr hull must fail");
        require(!w.add_dynamic_convex_hull({0, 2, 0}, too_few.data(), too_few.size(), 1.0f).valid(), "<4 pts must fail");
        require(!w.add_dynamic_convex_hull({0, 2, 0}, flat_coplanar.data(), flat_coplanar.size(), 1.0f).valid(),
                "flat coplanar hull must fail");
        require(!w.add_dynamic_convex_hull({0, 2, 0}, tilted_coplanar.data(), tilted_coplanar.size(), 1.0f).valid(),
                "tilted coplanar hull must fail");
        require(!w.add_dynamic_convex_hull({0, 2, 0}, dup_collapsed.data(), dup_collapsed.size(), 1.0f).valid(),
                "duplicate-collapsed <4 unique pts hull must fail");
        require(!w.add_dynamic_convex_hull({0, 2, 0}, with_nan.data(), with_nan.size(), 1.0f).valid(),
                "NaN point hull must fail");
    }

    // 2. Canonical vertex permutation invariance + dynamic capsule + 600-tick parity + snapshot restore
    const std::vector<ae::core::Vec3> base_pts{
        {-0.45f, -0.35f,  0.0f},
        { 0.55f, -0.35f, -0.25f},
        { 0.30f, -0.35f,  0.50f},
        {-0.35f, -0.35f,  0.40f},
        {-0.20f,  0.55f, -0.30f},
        { 0.40f,  0.60f,  0.0f},
        { 0.0f,   0.75f,  0.35f},
        {-0.40f,  0.25f, -0.45f},
    };
    // Reversed + (-0.0f) for every 0.0f + duplicate vertices
    std::vector<ae::core::Vec3> rev_negzero_dup;
    for (auto it = base_pts.rbegin(); it != base_pts.rend(); ++it) {
        ae::core::Vec3 p = *it;
        if (p.x == 0.0f) p.x = -0.0f;
        if (p.y == 0.0f) p.y = -0.0f;
        if (p.z == 0.0f) p.z = -0.0f;
        rev_negzero_dup.push_back(p);
    }
    rev_negzero_dup.push_back(base_pts[2]);
    rev_negzero_dup.push_back(base_pts[6]);

    // Deterministic permutation
    const std::vector<ae::core::Vec3> perm_pts{
        base_pts[5], base_pts[1], base_pts[7], base_pts[3],
        base_pts[0], base_pts[6], base_pts[2], base_pts[4],
    };

    auto make_world = [](const std::vector<ae::core::Vec3>& pts) -> PhysicsWorld {
        PhysicsWorld w;
        require(w.init(), "hull 600t world init failed");
        require(w.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f}).valid(), "floor failed");
        const BodyHandle hull = w.add_dynamic_convex_hull(
            {0.0f, 3.0f, 0.0f}, pts.data(), pts.size(), 2.2f,
            BodyMaterialOptions::dynamic_box_default(),
            {1.5f, 0.0f, -0.8f}, {2.0f, -1.5f, 3.2f});
        const BodyHandle cap = w.add_dynamic_capsule(
            {0.4f, 5.0f, 0.1f}, 0.3f, 0.45f, 1.8f, false,
            BodyMaterialOptions::dynamic_box_default(),
            {-0.7f, 0.0f, 0.4f}, {1.0f, 2.5f, -0.5f});
        require(hull.valid() && cap.valid(), "dynamic hull + capsule creation failed");
        return w;
    };

    PhysicsWorld wA = make_world(base_pts);
    PhysicsWorld wB = make_world(rev_negzero_dup);
    PhysicsWorld wC = make_world(perm_pts);

    require(wA.compute_topology_hash() == wB.compute_topology_hash() &&
            wA.compute_topology_hash() == wC.compute_topology_hash(),
            "permuted / -0.0f / duplicate ConvexHull vertices produced different topology_hash");
    require(wA.compute_layer_a_hash() == wB.compute_layer_a_hash() &&
            wA.compute_layer_a_hash() == wC.compute_layer_a_hash(),
            "permuted ConvexHull initial Layer-A hash diverged");

    PhysicsSnapshot snap120{};
    PhysicsWorld wRestored;
    require(wRestored.init(), "wRestored init failed");

    for (int t = 1; t <= 600; ++t) {
        require(wA.try_step(1.0f / 60.0f) && wB.try_step(1.0f / 60.0f) && wC.try_step(1.0f / 60.0f),
                "hull 600t step failed");
        if (t == 120) {
            require(wA.save_snapshot(snap120), "save hull snap120 failed");
            require(wRestored.restore_snapshot(snap120, nullptr, true), "restore hull snap120 failed");
        } else if (t > 120) {
            require(wRestored.try_step(1.0f / 60.0f), "wRestored hull step failed");
        }
        if (t == 1 || t == 120 || t == 300 || t == 600) {
            const uint64_t hA = wA.compute_layer_a_hash();
            require(hA == wB.compute_layer_a_hash() && hA == wC.compute_layer_a_hash(),
                    "canonical ConvexHull 600t permutation parity diverged at tick " + std::to_string(t));
            if (t >= 120) {
                require(hA == wRestored.compute_layer_a_hash(),
                        "dynamic_hull_600_ticks_parity restore diverged at tick " + std::to_string(t));
            }
        }
    }

    std::printf("[PASS] Dynamic Capsule & canonical ConvexHull 600-tick parity (hash=0x%016llx)\n",
                static_cast<unsigned long long>(wA.compute_layer_a_hash()));
}

void testPhysicsFourJointsAndRestoreOrder() {
    using namespace ae::physics;

    PhysicsWorld oracle;
    require(oracle.init(), "joints oracle init failed");
    const BodyHandle ground = oracle.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f});
    const BodyHandle post   = oracle.add_static_box({0.0f, 4.0f, 0.0f}, {0.25f, 0.25f, 0.25f});
    const BodyHandle b_fix  = oracle.add_dynamic_box({-4.0f, 3.0f, 0.0f}, {0.35f, 0.35f, 0.35f}, 1.5f, false);
    const BodyHandle b_hng  = oracle.add_dynamic_box({ 0.0f, 3.0f, 0.0f}, {0.6f, 0.15f, 0.15f}, 2.0f, false);
    const BodyHandle b_sld  = oracle.add_dynamic_box({ 3.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.8f, false);
    const BodyHandle b_dst  = oracle.add_dynamic_sphere({6.0f, 2.5f, 0.0f}, 0.35f, 1.4f, false);
    const BodyHandle b_dst2 = oracle.add_dynamic_sphere({6.0f, 1.2f, 0.0f}, 0.35f, 1.4f, false);
    const BodyHandle sens   = oracle.add_sensor_box({0.0f, 1.0f, 0.0f}, {0.5f, 0.5f, 0.5f});
    const BodyHandle vis_b  = oracle.add_dynamic_sphere({0.0f, 5.0f, 0.0f}, 0.2f, 1.0f, true);
    require(ground.valid() && post.valid() && b_fix.valid() && b_hng.valid() &&
            b_sld.valid() && b_dst.valid() && b_dst2.valid() && sens.valid() && vis_b.valid(),
            "joints bodies creation failed");

    // 1. Invalid joint rejections
    require(!oracle.add_joint(JointDesc::make_fixed(b_fix, b_fix)).valid(), "self-joint must fail");
    require(!oracle.add_joint(JointDesc::make_fixed(ground, post)).valid(), "static+static joint must fail");
    require(!oracle.add_joint(JointDesc::make_fixed(sens, b_fix)).valid(), "sensor joint must fail");
    require(!oracle.add_joint(JointDesc::make_fixed(vis_b, b_fix)).valid(), "Layer-B joint must fail");
    require(!oracle.add_joint(JointDesc::make_fixed(BodyHandle{}, b_fix)).valid(), "invalid handle joint must fail");
    {
        JointDesc bad_axis = JointDesc::make_hinge(post, b_hng, {0.0f, 3.5f, 0.0f},
                                                   {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f});
        require(!oracle.add_joint(bad_axis).valid(), "zero-length hinge axis must fail");
    }

    // 2. Add all 4 fundamental joints + test middle joint removal + slot reuse (joint_restore_order)
    const JointHandle j_fix = oracle.add_joint(JointDesc::make_fixed(post, b_fix));
    JointDesc hd = JointDesc::make_hinge(post, b_hng, {0.0f, 3.5f, 0.0f},
                                         {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
                                         -1.2f, 1.2f, true);
    hd.motor.mode            = JointMotorMode::Velocity;
    hd.motor.target_velocity = 2.0f;
    hd.motor.min_torque_limit = -25.0f;
    hd.motor.max_torque_limit =  25.0f;
    const JointHandle j_hng = oracle.add_joint(hd);

    JointDesc sd = JointDesc::make_slider(post, b_sld, {3.0f, 3.0f, 0.0f},
                                          {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                                          -1.0f, 1.0f, true);
    sd.motor.mode            = JointMotorMode::Position;
    sd.motor.target_position = 0.6f;
    sd.motor.spring.mode     = JointSpringMode::FrequencyAndDamping;
    sd.motor.spring.frequency_or_stiffness = 4.0f;
    sd.motor.spring.damping  = 0.8f;
    sd.motor.min_force_limit = -40.0f;
    sd.motor.max_force_limit =  40.0f;
    const JointHandle j_sld = oracle.add_joint(sd);

    JointDesc dd = JointDesc::make_distance(post, b_dst, {6.0f, 4.0f, 0.0f}, {6.0f, 2.5f, 0.0f}, 1.0f, 2.2f);
    dd.limits_spring.mode = JointSpringMode::FrequencyAndDamping;
    dd.limits_spring.frequency_or_stiffness = 3.0f;
    dd.limits_spring.damping = 0.5f;
    const JointHandle j_dst = oracle.add_joint(dd);

    require(j_fix.valid() && j_hng.valid() && j_sld.valid() && j_dst.valid(), "4 joints creation failed");
    require(oracle.joint_count() == 4u, "expected 4 live joints");

    // Step 20 ticks, remove FIRST joint j_fix (exercises order-preserving ConstraintManager removal),
    // then add a 5th joint j_dst2 (reuses slot 0 with higher generation & higher creation_seq!)
    for (int t = 0; t < 20; ++t) require(oracle.try_step(1.0f / 60.0f), "joints pre-remove step failed");
    require(oracle.remove_joint(j_fix), "remove first joint failed");
    require(!oracle.remove_joint(j_fix), "double remove_joint must fail");
    require(oracle.joint_count() == 3u, "expected 3 live joints after removing j_fix");

    const JointHandle j_dst2 = oracle.add_joint(
        JointDesc::make_distance(b_dst, b_dst2, {6.0f, 2.5f, 0.0f}, {6.0f, 1.2f, 0.0f}, 1.1f, 1.5f));
    require(j_dst2.valid() && j_dst2.index == j_fix.index && j_dst2.generation > j_fix.generation,
            "reused joint slot must increment generation monotonically");

    // Advance to tick 60, save snap60
    for (int t = 20; t < 60; ++t) require(oracle.try_step(1.0f / 60.0f), "joints step to 60 failed");
    PhysicsSnapshot snap60{};
    require(oracle.save_snapshot(snap60), "save joints snap60 failed");
    require(snap60.schema_version == kPhysicsSnapVersionV5, "joint world must emit v5 snapshot");

    // Restore snap60 into fresh world + dirty world (with unrelated bodies/joints) + same-topology motor rollback
    PhysicsWorld fresh, dirty, inplace;
    require(fresh.init() && dirty.init() && inplace.init(), "joint restore worlds init failed");
    {
        const BodyHandle d1 = dirty.add_static_box({0.0f, -2.0f, 0.0f}, {2.0f, 0.5f, 2.0f});
        const BodyHandle d2 = dirty.add_dynamic_box({0.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        require(dirty.add_joint(JointDesc::make_fixed(d1, d2)).valid(), "dirty setup joint failed");
    }
    require(fresh.restore_snapshot(snap60, nullptr, true), "fresh joint rebuild restore failed");
    require(dirty.restore_snapshot(snap60, nullptr, true), "dirty joint rebuild restore failed");
    require(inplace.restore_snapshot(snap60, nullptr, true), "inplace initial joint restore failed");

    // Same-topology motor mutation + strict fast-path rollback verified BEFORE legacy backup rollback
    require(inplace.try_set_joint_motor(j_hng, JointMotorMode::Velocity, -7.0f, 0.0f), "mutate hinge motor failed");
    for (int t = 0; t < 15; ++t) require(inplace.try_step(1.0f / 60.0f), "inplace mutated motor step failed");
    require(inplace.restore_snapshot(snap60, nullptr, false), "strict same-topology joint motor rollback failed");
    require(inplace.compute_layer_a_hash() == oracle.compute_layer_a_hash(),
            "strict same-topology motor rollback failed to restore Layer-A/motor hash");
    {
        PhysicsSnapshot strict_resave{};
        require(inplace.save_snapshot(strict_resave) && strict_resave.bytes == snap60.bytes,
                "strict same-topology motor rollback re-save bytes diverged from snap60");
    }
    require(inplace.try_set_joint_motor(j_sld, JointMotorMode::Off, 0.0f, 0.0f), "mutate slider motor failed");
    require(inplace.compute_layer_a_hash() != oracle.compute_layer_a_hash(),
            "mutating slider motor must change Layer-A hash");
    require(inplace.restore_snapshot_legacy_backup(snap60), "legacy backup joint motor rollback failed");
    require(inplace.compute_layer_a_hash() == oracle.compute_layer_a_hash(),
            "legacy backup motor rollback failed to restore Layer-A/motor hash");
    {
        PhysicsSnapshot legacy_resave{};
        require(inplace.save_snapshot(legacy_resave) && legacy_resave.bytes == snap60.bytes,
                "legacy backup motor rollback re-save bytes diverged from snap60");
    }

    // Step 120 ticks to tick 180 on all 4 worlds and assert 0-bit parity!
    for (int t = 60; t < 180; ++t) {
        require(oracle.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f) &&
                dirty.try_step(1.0f / 60.0f) && inplace.try_step(1.0f / 60.0f),
                "joints post-restore step failed at tick " + std::to_string(t));
        const uint64_t h = oracle.compute_layer_a_hash();
        require(h == fresh.compute_layer_a_hash() && h == dirty.compute_layer_a_hash() &&
                h == inplace.compute_layer_a_hash(),
                "joint_restore_order 0-bit parity diverged at tick " + std::to_string(t));
    }

    float ang_o = 0.0f, ang_f = 0.0f, pos_o = 0.0f, pos_f = 0.0f, len_o = 0.0f, len_f = 0.0f;
    require(oracle.try_get_hinge_angle(j_hng, ang_o) && fresh.try_get_hinge_angle(j_hng, ang_f) &&
            ae::core::f32_to_bits(ang_o) == ae::core::f32_to_bits(ang_f), "hinge angle parity mismatch");
    require(oracle.try_get_slider_position(j_sld, pos_o) && fresh.try_get_slider_position(j_sld, pos_f) &&
            ae::core::f32_to_bits(pos_o) == ae::core::f32_to_bits(pos_f), "slider pos parity mismatch");
    require(oracle.try_get_distance_length(j_dst, len_o) && fresh.try_get_distance_length(j_dst, len_f) &&
            ae::core::f32_to_bits(len_o) == ae::core::f32_to_bits(len_f), "distance length parity mismatch");
    require(std::fabs(ang_o) > 0.05f && std::fabs(pos_o) > 0.05f && len_o > 0.5f,
            "joints did not actively articulate during 180 ticks");

    // 3. Automatic joint detachment in remove_body() (no dangling UAF!)
    require(oracle.joint_count() == 4u, "expected 4 joints before removing jointed body");
    require(oracle.remove_body(b_dst), "remove_body on body with 2 attached joints failed");
    require(oracle.joint_count() == 2u, "remove_body must auto-detach both incident distance joints");
    require(!oracle.remove_joint(j_dst) && !oracle.remove_joint(j_dst2),
            "auto-detached joints must reject subsequent remove_joint");
    require(!oracle.try_get_distance_length(j_dst, len_o), "auto-detached joint query must fail");
    for (int t = 0; t < 30; ++t) require(oracle.try_step(1.0f / 60.0f), "post-detach step failed");

    std::printf("[PASS] 4 fundamental joints + restore order + motor rollback + remove_body auto-detach (hash=0x%016llx)\n",
                static_cast<unsigned long long>(fresh.compute_layer_a_hash()));
}

void testPhysicsCombined1Tvs4TFullParity() {
    using namespace ae::physics;

    const std::array<ae::core::Vec3, 8> hull_pts{{
        {-0.4f, -0.3f, -0.2f},
        { 0.5f, -0.3f, -0.2f},
        { 0.4f, -0.3f,  0.45f},
        {-0.3f, -0.3f,  0.35f},
        {-0.2f,  0.5f, -0.25f},
        { 0.35f, 0.55f, 0.0f},
        { 0.0f,  0.7f,  0.3f},
        {-0.35f, 0.2f, -0.4f},
    }};

    struct SceneHandles {
        BodyHandle  hull{};
        BodyHandle  cap{};
        BodyHandle  b_dst{};
        JointHandle j_fix{};
        JointHandle j_hng{};
    };

    auto build_scene = [&](PhysicsWorld& w, uint32_t threads) -> SceneHandles {
        PhysicsWorldConfig cfg{};
        cfg.num_threads = threads;
        require(w.init(cfg), "combined parity init failed");
        const BodyHandle floor = w.add_static_box({0.0f, -0.5f, 0.0f}, {20.0f, 0.5f, 20.0f});
        const BodyHandle anchor = w.add_static_box({0.0f, 4.5f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle sens_a = w.add_sensor_box({0.0f, 1.0f, 0.0f}, {1.8f, 1.2f, 1.8f},
                                                   {0.0f, 0.0f, 0.0f, 1.0f}, 501u);
        BodyDesc sens_k_desc{};
        sens_k_desc.position    = {2.5f, 1.5f, 0.0f};
        sens_k_desc.radius      = 1.1f;
        sens_k_desc.shape_kind  = BodyShapeKind::Sphere;
        sens_k_desc.motion_type = BodyMotionType::Kinematic;
        sens_k_desc.is_sensor   = 1u;
        sens_k_desc.user_id     = 502u;
        sens_k_desc.entity_id   = 502u;
        const BodyHandle sens_k = w.add_body(sens_k_desc);

        const BodyHandle hull = w.add_dynamic_convex_hull(
            {-0.5f, 2.8f, 0.0f}, hull_pts.data(), hull_pts.size(), 2.0f,
            BodyMaterialOptions::dynamic_box_default(),
            {0.8f, 0.0f, -0.3f}, {1.5f, -2.0f, 1.0f});
        const BodyHandle cap = w.add_dynamic_capsule(
            {2.0f, 3.2f, 0.0f}, 0.28f, 0.45f, 1.6f, false,
            BodyMaterialOptions::dynamic_box_default(),
            {0.3f, 0.0f, 0.2f}, {-1.0f, 1.2f, 0.8f});
        const BodyHandle b_fix = w.add_dynamic_box({-3.0f, 3.5f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.2f, false);
        const BodyHandle b_hng = w.add_dynamic_box({ 0.0f, 3.5f, 0.0f}, {0.5f, 0.15f, 0.15f}, 1.5f, false);
        const BodyHandle b_sld = w.add_dynamic_box({ 3.0f, 3.5f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.4f, false);
        const BodyHandle b_dst = w.add_dynamic_sphere({5.0f, 2.6f, 0.0f}, 0.3f, 1.3f, false);
        require(floor.valid() && anchor.valid() && sens_a.valid() && sens_k.valid() &&
                hull.valid() && cap.valid() && b_fix.valid() && b_hng.valid() &&
                b_sld.valid() && b_dst.valid(), "combined scene body creation failed");

        const JointHandle j_fix = w.add_joint(JointDesc::make_fixed(anchor, b_fix));
        JointDesc hd = JointDesc::make_hinge(anchor, b_hng, {0.0f, 4.0f, 0.0f},
                                             {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
                                             -1.0f, 1.0f, true);
        hd.motor.mode = JointMotorMode::Velocity;
        hd.motor.target_velocity = 1.8f;
        hd.motor.min_torque_limit = -20.0f;
        hd.motor.max_torque_limit =  20.0f;
        const JointHandle j_hng = w.add_joint(hd);

        JointDesc sd = JointDesc::make_slider(anchor, b_sld, {3.0f, 3.5f, 0.0f},
                                              {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
                                              -0.8f, 0.8f, true);
        sd.motor.mode = JointMotorMode::Position;
        sd.motor.target_position = 0.5f;
        sd.motor.min_force_limit = -30.0f;
        sd.motor.max_force_limit =  30.0f;
        const JointHandle j_sld = w.add_joint(sd);

        const JointHandle j_dst = w.add_joint(
            JointDesc::make_distance(anchor, b_dst, {5.0f, 4.2f, 0.0f}, {5.0f, 2.6f, 0.0f}, 1.0f, 2.0f));
        require(j_fix.valid() && j_hng.valid() && j_sld.valid() && j_dst.valid(),
                "combined scene joint creation failed");
        return SceneHandles{hull, cap, b_dst, j_fix, j_hng};
    };

    PhysicsWorld w1t, w4t, restored_1t, restored_4t;
    const SceneHandles h1 = build_scene(w1t, 1u);
    const SceneHandles h4 = build_scene(w4t, 4u);
    {
        PhysicsWorldConfig c1{}; c1.num_threads = 1u;
        PhysicsWorldConfig c4{}; c4.num_threads = 4u;
        require(restored_1t.init(c1) && restored_4t.init(c4), "combined restored worlds init failed");
    }

    PhysicsSnapshot snap60{};
    uint64_t combined_digest = 0xCBF29CE484222325ULL;
    auto mix = [&](uint64_t v) {
        combined_digest = ae::core::xxh3_64(&v, sizeof(v), combined_digest);
    };

    for (int t = 1; t <= 180; ++t) {
        if (t == 25) {
            require(w1t.remove_joint(h1.j_fix) && w4t.remove_joint(h4.j_fix), "mid-run remove_joint failed");
            require(w1t.try_set_angular_velocity(h1.hull, {-2.2f, 1.4f, 3.1f}) &&
                    w4t.try_set_angular_velocity(h4.hull, {-2.2f, 1.4f, 3.1f}), "mid-run set_angvel failed");
        }
        if (t == 120) {
            require(w1t.remove_body(h1.b_dst) && w4t.remove_body(h4.b_dst) &&
                    restored_1t.remove_body(h1.b_dst) && restored_4t.remove_body(h1.b_dst),
                    "mid-run remove jointed body failed");
        }

        require(w1t.try_step(1.0f / 60.0f) && w4t.try_step(1.0f / 60.0f), "combined unbroken step failed");
        if (t == 60) {
            require(w1t.save_snapshot(snap60), "combined save snap60 failed");
            require(restored_1t.restore_snapshot(snap60, nullptr, true) &&
                    restored_4t.restore_snapshot(snap60, nullptr, true),
                    "combined restore snap60 failed");
        } else if (t > 60) {
            require(restored_1t.try_step(1.0f / 60.0f) && restored_4t.try_step(1.0f / 60.0f),
                    "combined restored step failed");
        }

        const uint64_t sh1 = w1t.compute_layer_a_hash();
        const uint64_t ch1 = w1t.compute_contact_events_hash();
        const uint64_t eh1 = w1t.compute_sensor_events_hash();
        require(sh1 == w4t.compute_layer_a_hash() &&
                ch1 == w4t.compute_contact_events_hash() &&
                eh1 == w4t.compute_sensor_events_hash(),
                "1T vs 4T unbroken parity diverged at tick " + std::to_string(t));
        if (t >= 60) {
            require(sh1 == restored_1t.compute_layer_a_hash() &&
                    sh1 == restored_4t.compute_layer_a_hash(),
                    "1T/4T restored state hash diverged at tick " + std::to_string(t));
            if (t > 60) {
                require(ch1 == restored_1t.compute_contact_events_hash() &&
                        ch1 == restored_4t.compute_contact_events_hash() &&
                        eh1 == restored_1t.compute_sensor_events_hash() &&
                        eh1 == restored_4t.compute_sensor_events_hash(),
                        "1T/4T restored contact/sensor hash diverged at tick " + std::to_string(t));
            }
        }
        mix(sh1);
        mix(ch1);
        mix(eh1);
    }

    std::printf("[PASS] Combined sensor+capsule+convex+4-joints 1T==4T==restore 0-bit parity\n");
    std::printf("[PARITY_V032_PHYS] final_state=0x%016llx snap60_xxh3=0x%016llx digest180=0x%016llx\n",
                static_cast<unsigned long long>(w1t.compute_layer_a_hash()),
                static_cast<unsigned long long>(snap60.xxh3_hash),
                static_cast<unsigned long long>(combined_digest));
}

void testPhysicsV5SnapshotCorruptionAndLayerBIsolation() {
    using namespace ae::physics;

    auto reseal_v5 = [](PhysicsSnapshot& s, uint32_t new_topo_len) {
        const uint64_t total_len = s.bytes.size();
        uint64_t snap_tick = 0ULL, topo_hash = 0ULL, nav_hash = 0ULL;
        {
            ae::core::LeReader r1(s.bytes.data() + 8u, 8u);
            ae::core::LeReader r2(s.bytes.data() + 32u, 8u);
            ae::core::LeReader r3(s.bytes.data() + 80u, 8u);
            require(r1.read_u64(snap_tick) && r2.read_u64(topo_hash) && r3.read_u64(nav_hash),
                    "reseal_v5 header read failed");
        }
        auto patch_u32 = [&](size_t off, uint32_t v) {
            s.bytes[off + 0] = static_cast<uint8_t>(v & 0xFFu);
            s.bytes[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            s.bytes[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            s.bytes[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        };
        auto patch_u64 = [&](size_t off, uint64_t v) {
            for (size_t b = 0; b < 8; ++b) s.bytes[off + b] = static_cast<uint8_t>((v >> (b * 8u)) & 0xFFu);
        };
        patch_u32(52u, new_topo_len);
        patch_u64(56u, total_len);
        const uint8_t* payload = s.bytes.data() + 88u;
        const size_t payload_len = s.bytes.size() - 88u;
        const uint64_t xxh = ae::core::xxh3_64(payload, payload_len, snap_tick ^ topo_hash ^ nav_hash);
        const uint64_t sec = ae::core::xxh3_64(
            payload, payload_len,
            0x9E3779B97F4A7C15ULL ^ xxh ^ (snap_tick * 0xBF58476D1CE4E5B9ULL));
        patch_u64(64u, xxh);
        patch_u64(72u, sec);
    };

    // (1) Corrupt / truncated AEP5 trailer & tampered dynamic ConvexHull vertex fail closed with 0-bit mutation
    {
        const std::array<ae::core::Vec3, 5> hull_pts{{
            {-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f},
            { 0.5f, -0.5f,  0.5f}, {-0.5f, -0.5f, 0.5f},
            { 0.0f,  0.75f, 0.0f},
        }};
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "v5 corrupt init failed");
        const BodyHandle anchor = w.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle hull   = w.add_dynamic_convex_hull({0.0f, 2.0f, 0.0f}, hull_pts.data(), hull_pts.size(), 1.5f);
        const BodyHandle sens   = w.add_sensor_box({0.0f, 2.0f, 0.0f}, {1.2f, 1.2f, 1.2f});
        const JointHandle jh    = w.add_joint(JointDesc::make_fixed(anchor, hull));
        require(anchor.valid() && hull.valid() && sens.valid() && jh.valid(), "v5 corrupt setup failed");
        for (int t = 0; t < 10; ++t) require(w.try_step(1.0f / 60.0f), "v5 corrupt step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "v5 corrupt save failed");
        require(snap.schema_version == kPhysicsSnapVersionV5, "expected v5 snapshot");
        const uint64_t live_before = w.compute_layer_a_hash();

        uint32_t jolt_len = 0u, char_len = 0u, nav_len = 0u, topo_len = 0u;
        ae::core::LeReader hr(snap.bytes.data() + 40u, 16u);
        require(hr.read_u32(jolt_len) && hr.read_u32(char_len) && hr.read_u32(nav_len) && hr.read_u32(topo_len),
                "v5 header read failed");
        const size_t topo_start = 88u + jolt_len + char_len + nav_len;

        const uint8_t aep5_le[4] = {0x35u, 0x50u, 0x45u, 0x41u}; // 0x41455035 "AEP5" LE
        size_t aep5_pos = snap.bytes.size();
        for (size_t p = topo_start; p + 8u <= snap.bytes.size(); ++p) {
            if (std::memcmp(snap.bytes.data() + p, aep5_le, 4u) == 0) {
                aep5_pos = p;
                break;
            }
        }
        require(aep5_pos < snap.bytes.size(), "expected AEP5 trailer in v5 snapshot");

        // (1a) Truncated AEP5 trailer
        {
            PhysicsSnapshot trunc = snap;
            const size_t cut = 12u;
            trunc.bytes.resize(snap.bytes.size() - cut);
            reseal_v5(trunc, topo_len - static_cast<uint32_t>(cut));
            require(!w.restore_snapshot(trunc, nullptr, false), "truncated AEP5 must fail same-topo restore");
            require(w.compute_layer_a_hash() == live_before, "truncated AEP5 mutated live world");
            require(!fresh.restore_snapshot(trunc, nullptr, true), "truncated AEP5 must fail rebuild restore");
        }
        // (1b) Bad AEP5 version
        {
            PhysicsSnapshot bad_ver = snap;
            bad_ver.bytes[aep5_pos + 4u] = 99u;
            reseal_v5(bad_ver, topo_len);
            require(!w.restore_snapshot(bad_ver, nullptr, false), "bad AEP5 version must fail same-topo");
            require(w.compute_layer_a_hash() == live_before, "bad AEP5 version mutated live world");
            require(!fresh.restore_snapshot(bad_ver, nullptr, true), "bad AEP5 version must fail rebuild");
        }
        // (1c) Tampered dynamic ConvexHull vertex inside topology bytes (shape_hash mismatch)
        {
            const uint32_t needle_bits = ae::core::f32_to_bits(0.75f);
            const uint8_t needle[4]{
                static_cast<uint8_t>(needle_bits & 0xFFu),
                static_cast<uint8_t>((needle_bits >> 8) & 0xFFu),
                static_cast<uint8_t>((needle_bits >> 16) & 0xFFu),
                static_cast<uint8_t>((needle_bits >> 24) & 0xFFu),
            };
            size_t vpos = aep5_pos;
            for (size_t p = topo_start; p + 4u <= aep5_pos; ++p) {
                if (std::memcmp(snap.bytes.data() + p, needle, 4u) == 0) {
                    vpos = p;
                    break;
                }
            }
            require(vpos < aep5_pos, "expected dynamic hull vertex 0.75f in topology bytes");
            PhysicsSnapshot bad_hull = snap;
            const uint32_t tampered = ae::core::f32_to_bits(1.25f);
            bad_hull.bytes[vpos + 0] = static_cast<uint8_t>(tampered & 0xFFu);
            bad_hull.bytes[vpos + 1] = static_cast<uint8_t>((tampered >> 8) & 0xFFu);
            bad_hull.bytes[vpos + 2] = static_cast<uint8_t>((tampered >> 16) & 0xFFu);
            bad_hull.bytes[vpos + 3] = static_cast<uint8_t>((tampered >> 24) & 0xFFu);
            reseal_v5(bad_hull, topo_len);
            require(!w.restore_snapshot(bad_hull, nullptr, false), "tampered v5 hull vertex must fail same-topo");
            require(w.compute_layer_a_hash() == live_before, "tampered v5 hull vertex mutated live world");
            require(!fresh.restore_snapshot(bad_hull, nullptr, true), "tampered v5 hull vertex must fail rebuild");
        }
    }

    // (2) Rollback after joint/sensor add+remove matches fresh-world next_gen & next_joint_seq 0-bit
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "v5 rollback next_gen init failed");
        const BodyHandle anchor = w.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle b1     = w.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        const BodyHandle s1     = w.add_sensor_box({0.0f, 2.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const JointHandle j1    = w.add_joint(JointDesc::make_fixed(anchor, b1));
        require(anchor.valid() && b1.valid() && s1.valid() && j1.valid(), "v5 rollback setup failed");
        require(w.try_step(1.0f / 60.0f), "v5 rollback step 1 failed");
        require(w.remove_joint(j1) && w.remove_body(s1), "v5 rollback initial remove failed");
        const JointHandle j2    = w.add_joint(JointDesc::make_distance(anchor, b1, {0, 3, 0}, {0, 2, 0}, 0.5f, 1.5f));
        require(j2.valid() && w.try_step(1.0f / 60.0f), "v5 rollback step 2 failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "v5 rollback save failed");

        // Mutate live world heavily (more bodies, sensors, joints, removals, steps)
        const BodyHandle tmp_b = w.add_dynamic_sphere({3.0f, 3.0f, 0.0f}, 0.3f, 1.0f, false);
        const BodyHandle tmp_s = w.add_sensor_box({3.0f, 3.0f, 0.0f}, {0.8f, 0.8f, 0.8f});
        const JointHandle tmp_j = w.add_joint(JointDesc::make_fixed(anchor, tmp_b));
        require(tmp_b.valid() && tmp_s.valid() && tmp_j.valid(), "v5 rollback mutation failed");
        for (int t = 0; t < 10; ++t) require(w.try_step(1.0f / 60.0f), "v5 mutation step failed");

        // Restore snap onto BOTH mutated w and fresh world
        require(w.restore_snapshot(snap, nullptr, true) && fresh.restore_snapshot(snap, nullptr, true),
                "v5 rollback restore onto mutated & fresh failed");

        const BodyHandle nb_w  = w.add_dynamic_box({1.5f, 2.0f, 0.0f}, {0.25f, 0.25f, 0.25f}, 1.0f, false);
        const BodyHandle nb_f  = fresh.add_dynamic_box({1.5f, 2.0f, 0.0f}, {0.25f, 0.25f, 0.25f}, 1.0f, false);
        const JointHandle nj_w = w.add_joint(JointDesc::make_fixed(anchor, nb_w));
        const JointHandle nj_f = fresh.add_joint(JointDesc::make_fixed(anchor, nb_f));
        require(nb_w.index == nb_f.index && nb_w.generation == nb_f.generation,
                "post-rollback BodyHandle (index, gen) diverged from fresh process");
        require(nj_w.index == nj_f.index && nj_w.generation == nj_f.generation,
                "post-rollback JointHandle (index, gen) diverged from fresh process");
        for (int t = 0; t < 15; ++t) {
            require(w.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f), "post-rollback step failed");
        }
        require(w.compute_topology_hash() == fresh.compute_topology_hash() &&
                w.compute_layer_a_hash() == fresh.compute_layer_a_hash(),
                "post-rollback mutated vs fresh world diverged");
    }

    // (3) Layer-A / Layer-B isolation with sensors & joints + monotonic next_visual_gen_b across v5 rebuild
    {
        PhysicsWorld w_pure, w_vis;
        require(w_pure.init() && w_vis.init(), "v5 layer-b isolation init failed");
        auto setup_a = [](PhysicsWorld& w) {
            const BodyHandle fl = w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f});
            const BodyHandle an = w.add_static_box({0.0f, 3.5f, 0.0f}, {0.25f, 0.25f, 0.25f});
            const BodyHandle dy = w.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.2f, false);
            const BodyHandle sn = w.add_sensor_box({0.0f, 1.8f, 0.0f}, {1.0f, 1.0f, 1.0f});
            const JointHandle j = w.add_joint(JointDesc::make_distance(an, dy, {0, 3.5f, 0}, {0, 2.0f, 0}, 0.5f, 2.0f));
            require(fl.valid() && an.valid() && dy.valid() && sn.valid() && j.valid(), "layer-a v5 setup failed");
        };
        setup_a(w_pure);
        setup_a(w_vis);

        // Layer-B sensor creation must be rejected fail-closed
        BodyDesc bad_vis_sensor{};
        bad_vis_sensor.position       = {0.0f, 2.0f, 0.0f};
        bad_vis_sensor.half_extents   = {0.5f, 0.5f, 0.5f};
        bad_vis_sensor.is_sensor      = 1u;
        bad_vis_sensor.visual_layer_b = 1u;
        require(!w_vis.add_body(bad_vis_sensor).valid(), "Layer-B sensor must be rejected fail-closed");

        const BodyHandle vb_old = w_vis.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.25f, 1.0f, true);
        require(vb_old.valid(), "Layer-B dynamic sphere failed");
        for (int t = 0; t < 20; ++t) {
            require(w_pure.try_step(1.0f / 60.0f) && w_vis.try_step(1.0f / 60.0f), "layer-b isolation step failed");
        }
        PhysicsSnapshot s_pure{}, s_vis{};
        require(w_pure.save_snapshot(s_pure) && w_vis.save_snapshot(s_vis), "layer-b isolation save failed");
        require(s_pure.bytes == s_vis.bytes &&
                w_pure.compute_layer_a_hash() == w_vis.compute_layer_a_hash() &&
                w_pure.compute_sensor_events_hash() == w_vis.compute_sensor_events_hash(),
                "Layer-B visual body polluted v5 Layer-A snapshot/sensor state");

        // Trigger a v5 full topology rebuild on w_vis and verify vb_old stays permanently invalidated
        require(w_vis.add_dynamic_box({4.0f, 2.0f, 0.0f}, {0.2f, 0.2f, 0.2f}, 1.0f, false).valid(),
                "extra body for rebuild trigger failed");
        require(w_vis.restore_snapshot(s_vis, nullptr, true), "v5 rebuild restore failed");
        BodyTransform tr_old{};
        require(!w_vis.try_get_body_transform(vb_old, tr_old), "pre-rebuild Layer-B handle must remain invalid");
        const BodyHandle vb_new = w_vis.add_dynamic_sphere({0.0f, 2.0f, 0.0f}, 0.25f, 1.0f, true);
        require(vb_new.valid() && vb_new.generation > vb_old.generation,
                "post-v5-rebuild Layer-B generation must advance monotonically");
        require(!w_vis.try_get_body_transform(vb_old, tr_old), "old Layer-B handle must not alias new handle");
    }

    // (4) Static non-sensor ConvexHull created via add_body emits pure v4 and restores cleanly
    {
        const std::array<ae::core::Vec3, 5> hull_pts{{
            {-1.0f, 0.0f, -1.0f}, {1.0f, 0.0f, -1.0f},
            { 1.0f, 0.0f,  1.0f}, {-1.0f, 0.0f, 1.0f},
            { 0.0f, 1.0f,  0.0f},
        }};
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "static v4 add_body hull init failed");
        BodyDesc hd{};
        hd.position         = {0.0f, 0.0f, 0.0f};
        hd.shape_kind       = BodyShapeKind::ConvexHull;
        hd.motion_type      = BodyMotionType::Static;
        hd.hull_points      = hull_pts.data();
        hd.hull_point_count = hull_pts.size();
        const BodyHandle sh = w.add_body(hd);
        const BodyHandle dy = w.add_dynamic_sphere({0.0f, 3.0f, 0.0f}, 0.3f, 1.0f, false);
        require(sh.valid() && dy.valid(), "static v4 add_body hull setup failed");
        for (int t = 0; t < 20; ++t) require(w.try_step(1.0f / 60.0f), "static v4 hull step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "static v4 hull save failed");
        require(snap.schema_version == kPhysicsSnapVersion, "static non-sensor ConvexHull via add_body must stay v4");
        require(w.restore_snapshot(snap, nullptr, false), "static v4 hull same-topo restore failed");
        require(fresh.restore_snapshot(snap, nullptr, true), "static v4 hull full-rebuild restore failed");
        require(fresh.compute_layer_a_hash() == w.compute_layer_a_hash(), "static v4 hull hash mismatch");
    }

    std::printf("[PASS] v5 AEP5 corruption fail-closed, rollback next_gen/joint_seq, Layer-B isolation, static v4 hull\n");
}

void testPhysicsJointBodyMutexBucketCollisionAndSingleThreadParity() {
    using namespace ae::physics;

    // Jolt allocates clamp(pow2(2 * hardware_concurrency()), 1, 64) body mutexes when inNumBodyMutexes == 0.
    // Creating >= 70 bodies and joining pairs colliding modulo 8, 16, 32, and 64 guarantees same-bucket
    // BodyLockMultiWrite coverage on every host CPU count (1-core, 4-core CI runners, 48-core workstations).
    const std::array<ae::core::Vec3, 5> hull_pts{{
        {-0.35f, -0.35f, -0.35f}, { 0.35f, -0.35f, -0.35f},
        { 0.35f, -0.35f,  0.35f}, {-0.35f, -0.35f,  0.35f},
        { 0.0f,   0.55f,  0.0f},
    }};

    struct BucketScene {
        std::vector<BodyHandle> bodies;
        BodyHandle              sensor{};
        JointHandle             j_mod64_a{};
        JointHandle             j_mod8{};
        JointHandle             j_mod64_b{};
        JointHandle             j_mod32{};
        JointHandle             j_mod16{};
    };

    auto build_scene = [&](PhysicsWorld& w, uint32_t threads) -> BucketScene {
        PhysicsWorldConfig cfg{};
        cfg.num_threads = threads;
        require(w.init(cfg), "bucket collision world init failed");
        BucketScene sc{};
        sc.bodies.reserve(72u);
        for (uint32_t i = 0u; i < 72u; ++i) {
            const float x = static_cast<float>(i % 12u) * 2.5f;
            const float z = static_cast<float>(i / 12u) * 2.5f;
            BodyHandle bh{};
            if (i < 4u) {
                bh = w.add_static_box({x, 5.0f, z}, {0.3f, 0.3f, 0.3f});
            } else if (i == 64u) {
                bh = w.add_dynamic_convex_hull({0.0f, 3.6f, 0.0f}, hull_pts.data(), hull_pts.size(),
                                               1.4f, BodyMaterialOptions::dynamic_box_default(),
                                               {0.2f, 0.0f, 0.0f}, {0.0f, 2.0f, -1.0f});
            } else if (i == 65u) {
                bh = w.add_dynamic_capsule({2.5f, 3.6f, 0.0f}, 0.25f, 0.35f, 1.2f, false,
                                           BodyMaterialOptions::dynamic_box_default(),
                                           {0.0f, 0.0f, 0.1f}, {1.5f, 0.0f, 0.5f});
            } else if (i == 9u) {
                bh = w.add_dynamic_box({2.5f, 3.2f, 1.2f}, {0.25f, 0.25f, 0.25f}, 1.0f, false);
            } else if (i == 18u) {
                bh = w.add_dynamic_box({5.0f, 3.6f, 0.0f}, {0.25f, 0.25f, 0.25f}, 1.1f, false);
            } else if (i == 35u) {
                bh = w.add_dynamic_box({7.5f, 3.6f, 0.0f}, {0.25f, 0.25f, 0.25f}, 1.3f, false);
            } else {
                bh = w.add_static_box({x, -4.0f, z}, {0.4f, 0.4f, 0.4f});
            }
            require(bh.valid(), "bucket collision body creation failed at index " + std::to_string(i));
            sc.bodies.push_back(bh);
        }
        sc.sensor = w.add_sensor_box({0.0f, 3.6f, 0.0f}, {1.5f, 1.5f, 1.5f}, {0, 0, 0, 1}, 9001u);
        require(sc.sensor.valid(), "bucket collision sensor creation failed");

        // Pairs colliding mod 64 (0 & 64, 1 & 65), mod 8 (1 & 9), mod 16 (2 & 18), mod 32 (3 & 35)
        sc.j_mod64_a = w.add_joint(JointDesc::make_distance(
            sc.bodies[0], sc.bodies[64], {0.0f, 5.0f, 0.0f}, {0.0f, 3.6f, 0.0f}, 0.8f, 1.6f));
        sc.j_mod8 = w.add_joint(JointDesc::make_hinge(
            sc.bodies[1], sc.bodies[9], {2.5f, 4.1f, 0.6f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}));
        sc.j_mod64_b = w.add_joint(JointDesc::make_slider(
            sc.bodies[1], sc.bodies[65], {2.5f, 3.6f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
            -0.8f, 0.8f, true));
        sc.j_mod16 = w.add_joint(JointDesc::make_fixed(sc.bodies[2], sc.bodies[18]));
        sc.j_mod32 = w.add_joint(JointDesc::make_distance(
            sc.bodies[3], sc.bodies[35], {7.5f, 5.0f, 0.0f}, {7.5f, 3.6f, 0.0f}, 0.7f, 1.8f));
        require(sc.j_mod64_a.valid() && sc.j_mod8.valid() && sc.j_mod64_b.valid() &&
                sc.j_mod16.valid() && sc.j_mod32.valid(),
                "same-bucket BodyMutex joint creation failed");
        return sc;
    };

    PhysicsWorld w1t, w4t, r1t, r4t;
    const BucketScene s1 = build_scene(w1t, 1u);
    const BucketScene s4 = build_scene(w4t, 4u);
    {
        PhysicsWorldConfig c1{}, c4{};
        c1.num_threads = 1u;
        c4.num_threads = 4u;
        require(r1t.init(c1) && r4t.init(c4), "bucket collision restored world init failed");
    }

    PhysicsSnapshot snap20{};
    bool saw_enter = false;
    bool saw_exit  = false;
    for (int t = 1; t <= 50; ++t) {
        if (t == 15) {
            require(w1t.try_set_angular_velocity(s1.bodies[64], {-1.5f, 2.5f, 1.0f}) &&
                    w4t.try_set_angular_velocity(s4.bodies[64], {-1.5f, 2.5f, 1.0f}),
                    "bucket collision set_angular_velocity failed");
        }
        if (t == 35) {
            // Removing body 64 exercises auto-detach on a colliding-bucket joint AND sensor Exit.
            require(w1t.remove_body(s1.bodies[64]) && w4t.remove_body(s4.bodies[64]) &&
                    r1t.remove_body(s1.bodies[64]) && r4t.remove_body(s4.bodies[64]),
                    "bucket collision remove_body failed");
        }
        require(w1t.try_step(1.0f / 60.0f) && w4t.try_step(1.0f / 60.0f),
                "bucket collision unbroken step failed");
        for (const auto& ev : w1t.sensor_events()) {
            if (ev.sensor.index == s1.sensor.index && ev.other.index == s1.bodies[64].index) {
                if (ev.kind == SensorEventKind::Enter) saw_enter = true;
                if (ev.kind == SensorEventKind::Exit)  saw_exit  = true;
            }
        }
        if (t == 20) {
            require(w1t.save_snapshot(snap20), "bucket collision save_snapshot failed");
            require(r1t.restore_snapshot(snap20, nullptr, true) &&
                    r4t.restore_snapshot(snap20, nullptr, true),
                    "bucket collision restore_snapshot failed");
        } else if (t > 20) {
            require(r1t.try_step(1.0f / 60.0f) && r4t.try_step(1.0f / 60.0f),
                    "bucket collision restored step failed");
        }

        const uint64_t sh = w1t.compute_layer_a_hash();
        const uint64_t eh = w1t.compute_sensor_events_hash();
        require(sh == w4t.compute_layer_a_hash() && eh == w4t.compute_sensor_events_hash(),
                "bucket collision 1T vs 4T diverged at tick " + std::to_string(t));
        if (t >= 20) {
            require(sh == r1t.compute_layer_a_hash() && sh == r4t.compute_layer_a_hash(),
                    "bucket collision restored 1T/4T state hash diverged at tick " + std::to_string(t));
            if (t > 20) {
                require(eh == r1t.compute_sensor_events_hash() && eh == r4t.compute_sensor_events_hash(),
                        "bucket collision restored 1T/4T sensor hash diverged at tick " + std::to_string(t));
            }
        }
    }
    require(saw_enter && saw_exit, "bucket collision sensor Enter/Exit not observed");
    std::printf("[PASS] Joint same-bucket BodyMutex collision (mod 8/16/32/64) & 1T==4T==restore 0-bit parity\n");
}

void testPhysicsV5IntegrityAndDeterminismEdgeCases() {
    using namespace ae::physics;

    auto read_u32_le = [](const std::vector<uint8_t>& b, size_t off) -> uint32_t {
        uint32_t v = 0u;
        ae::core::LeReader r(b.data() + off, 4u);
        require(r.read_u32(v), "read_u32_le out of bounds");
        return v;
    };
    auto read_f32_le = [](const std::vector<uint8_t>& b, size_t off) -> float {
        float v = 0.0f;
        ae::core::LeReader r(b.data() + off, 4u);
        require(r.read_f32(v), "read_f32_le out of bounds");
        return v;
    };
    auto patch_u32_le = [](std::vector<uint8_t>& b, size_t off, uint32_t v) {
        b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
        b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        b[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        b[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    auto patch_u64_le = [](std::vector<uint8_t>& b, size_t off, uint64_t v) {
        for (size_t k = 0; k < 8u; ++k) b[off + k] = static_cast<uint8_t>((v >> (k * 8u)) & 0xFFu);
    };
    auto patch_f32_le = [&](std::vector<uint8_t>& b, size_t off, float v) {
        patch_u32_le(b, off, ae::core::f32_to_bits(v));
    };
    auto reseal_snap = [&](PhysicsSnapshot& s, uint32_t new_jolt_len, uint32_t new_topo_len) {
        uint64_t snap_tick = 0ULL, topo_hash = 0ULL, nav_hash = 0ULL;
        {
            ae::core::LeReader r1(s.bytes.data() + 8u, 8u);
            ae::core::LeReader r2(s.bytes.data() + 32u, 8u);
            ae::core::LeReader r3(s.bytes.data() + 80u, 8u);
            require(r1.read_u64(snap_tick) && r2.read_u64(topo_hash) && r3.read_u64(nav_hash),
                    "reseal_snap header read failed");
        }
        patch_u32_le(s.bytes, 40u, new_jolt_len);
        patch_u32_le(s.bytes, 52u, new_topo_len);
        patch_u64_le(s.bytes, 56u, static_cast<uint64_t>(s.bytes.size()));
        const uint8_t* payload = s.bytes.data() + 88u;
        const size_t payload_len = s.bytes.size() - 88u;
        const uint64_t xxh = ae::core::xxh3_64(payload, payload_len, snap_tick ^ topo_hash ^ nav_hash);
        const uint64_t sec = ae::core::xxh3_64(
            payload, payload_len,
            0x9E3779B97F4A7C15ULL ^ xxh ^ (snap_tick * 0xBF58476D1CE4E5B9ULL));
        patch_u64_le(s.bytes, 64u, xxh);
        patch_u64_le(s.bytes, 72u, sec);
    };
    auto find_magic_in_topo = [&](const PhysicsSnapshot& s, const uint8_t magic_le[4]) -> size_t {
        const uint32_t jolt_len = read_u32_le(s.bytes, 40u);
        const uint32_t char_len = read_u32_le(s.bytes, 44u);
        const uint32_t nav_len  = read_u32_le(s.bytes, 48u);
        const size_t topo_start = 88u + jolt_len + char_len + nav_len;
        for (size_t p = topo_start; p + 8u <= s.bytes.size(); ++p) {
            if (std::memcmp(s.bytes.data() + p, magic_le, 4u) == 0) return p;
        }
        return s.bytes.size();
    };
    const uint8_t kAep5Le[4] = {0x35u, 0x50u, 0x45u, 0x41u}; // "AEP5" LE
    const uint8_t kAectLe[4] = {0x54u, 0x43u, 0x45u, 0x41u}; // "AECT" LE

    // Locate AEP5 sub-section offsets cleanly by walking the serialized AEP5 layout
    struct Aep5Offsets {
        size_t first_live_joint = 0u;
        size_t active_sensors   = 0u;
        size_t pending_exits    = 0u;
        size_t step_events      = 0u;
    };
    auto parse_aep5_offsets = [&](const PhysicsSnapshot& s) -> Aep5Offsets {
        const size_t aep5 = find_magic_in_topo(s, kAep5Le);
        require(aep5 < s.bytes.size(), "parse_aep5_offsets: AEP5 magic not found");
        Aep5Offsets off{};
        size_t p = aep5 + 8u; // magic + ver
        const uint32_t v5_body_cnt = read_u32_le(s.bytes, p); p += 4u;
        p += static_cast<size_t>(v5_body_cnt) * 9u;
        p += 8u; // next_joint_seq
        const uint32_t free_j_cnt = read_u32_le(s.bytes, p); p += 4u;
        p += static_cast<size_t>(free_j_cnt) * 4u;
        const uint32_t j_slot_cnt = read_u32_le(s.bytes, p); p += 4u;
        p += static_cast<size_t>(j_slot_cnt) * 5u;
        const uint32_t live_j_cnt = read_u32_le(s.bytes, p); p += 4u;
        off.first_live_joint = p;
        // Each live joint record: jslot(4) + seq(8) + slotA(4) + slotB(4) + poseA(28) + poseB(28) + JointDesc(147) = 223B
        p += static_cast<size_t>(live_j_cnt) * 223u;
        off.active_sensors = p;
        const uint32_t as_cnt = read_u32_le(s.bytes, p); p += 4u;
        p += static_cast<size_t>(as_cnt) * 33u;
        off.pending_exits = p;
        const uint32_t pse_cnt = read_u32_le(s.bytes, p); p += 4u;
        p += static_cast<size_t>(pse_cnt) * 33u;
        off.step_events = p;
        return off;
    };

    // (1) Non-identity join rotation must not be re-normalized on topology rebuild (Distance + Fixed/Hinge/Slider)
    {
        PhysicsWorld orig, fresh;
        require(orig.init() && fresh.init(), "join-rot rebuild init failed");
        const BodyHandle a = orig.add_static_box({3.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        BodyDesc bd{};
        bd.position     = {0.0f, 0.0f, 0.0f};
        bd.rotation     = {1.0f, 2.0f, 3.0f, 0.0f};
        bd.half_extents = {0.4f, 0.3f, 0.2f};
        bd.mass         = 1.5f;
        bd.shape_kind   = BodyShapeKind::Box;
        bd.motion_type  = BodyMotionType::Dynamic;
        const BodyHandle b_dist  = orig.add_body(bd);
        bd.position              = {0.0f, 2.0f, 0.0f};
        const BodyHandle b_fix   = orig.add_body(bd);
        bd.position              = {0.0f, 4.0f, 0.0f};
        const BodyHandle b_hinge = orig.add_body(bd);
        bd.position              = {0.0f, 6.0f, 0.0f};
        const BodyHandle b_slide = orig.add_body(bd);
        require(a.valid() && b_dist.valid() && b_fix.valid() && b_hinge.valid() && b_slide.valid(),
                "join-rot body creation failed");

        const JointHandle jd = orig.add_joint(JointDesc::make_distance(a, b_dist, {2.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 0.5f, 1.5f));
        const JointHandle jf = orig.add_joint(JointDesc::make_fixed(a, b_fix));
        const JointHandle jh = orig.add_joint(JointDesc::make_hinge(a, b_hinge, {1.5f, 2.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}));
        const JointHandle js = orig.add_joint(JointDesc::make_slider(a, b_slide, {1.5f, 3.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}));
        require(jd.valid() && jf.valid() && jh.valid() && js.valid(), "join-rot joint creation failed");

        PhysicsSnapshot snap{};
        require(orig.save_snapshot(snap), "join-rot save failed");
        require(fresh.restore_snapshot(snap, nullptr, true), "join-rot fresh rebuild failed");

        float len_orig = 0.0f, len_fresh = 0.0f;
        require(orig.try_get_distance_length(jd, len_orig) && fresh.try_get_distance_length(jd, len_fresh),
                "join-rot distance query failed");
        require(ae::core::f32_to_bits(len_orig) == ae::core::f32_to_bits(len_fresh),
                "join-rot rebuild drifted distance anchor length by ULP");
        require(orig.compute_layer_a_hash() == fresh.compute_layer_a_hash(),
                "join-rot rebuild immediate Layer-A hash diverged");
        for (int t = 0; t < 15; ++t) {
            require(orig.try_step(1.0f / 60.0f) && fresh.try_step(1.0f / 60.0f), "join-rot step failed");
            require(orig.compute_layer_a_hash() == fresh.compute_layer_a_hash(),
                    "join-rot post-rebuild trajectory diverged at step " + std::to_string(t));
        }
    }

    // (2) poll_sensor_events draining final pending_sensor_exits invalidates topology_dirty cleanly
    {
        PhysicsWorld w, fresh1, fresh2;
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        require(w.init(cfg) && fresh1.init(cfg) && fresh2.init(cfg), "poll-sensor-dirty init failed");
        const BodyHandle s = w.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d = w.add_dynamic_box({0.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        require(s.valid() && d.valid() && w.try_step(1.0f / 60.0f), "poll-sensor-dirty overlap failed");
        require(w.remove_body(s), "poll-sensor-dirty remove sensor failed");

        PhysicsSnapshot snap_before_poll{};
        require(w.save_snapshot(snap_before_poll), "save before poll failed");
        require(snap_before_poll.schema_version == kPhysicsSnapVersionV5,
                "snapshot with unpolled removal Exit must be v5");
        require(fresh1.restore_snapshot(snap_before_poll, nullptr, true),
                "restore before poll must succeed");

        SensorEvent evs[8]{};
        const size_t polled = w.poll_sensor_events(evs, 8u);
        require(polled >= 1u, "expected Exit event from poll_sensor_events");

        PhysicsSnapshot snap_after_poll{};
        require(w.save_snapshot(snap_after_poll), "save after poll failed");
        require(snap_after_poll.schema_version == kPhysicsSnapVersion,
                "snapshot after draining last sensor & Exit must downgrade cleanly to pure v4");
        require(fresh2.restore_snapshot(snap_after_poll, nullptr, true),
                "restore after poll_sensor_events must succeed (stale topology hash regression)");
    }

    // (3) & (4) Unpolled step_sensor_events preserved across save & all 3 restore paths (Enter & remove-Exit)
    {
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};

        // (3a) Unpolled Enter preserved across rebuild, strict, and legacy restore
        PhysicsWorld oracle, rb, st, lg;
        require(oracle.init(cfg) && rb.init(cfg) && st.init(cfg) && lg.init(cfg), "unpolled-enter init failed");
        const BodyHandle s = oracle.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0, 0, 0, 1}, 41u);
        const BodyHandle d = oracle.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s.valid() && d.valid() && oracle.try_step(1.0f / 60.0f), "unpolled-enter step failed");
        require(oracle.sensor_events().size() == 1u && oracle.sensor_events()[0].kind == SensorEventKind::Enter,
                "expected 1 unpolled Enter");

        PhysicsSnapshot s_enter{};
        require(oracle.save_snapshot(s_enter), "save unpolled Enter failed");
        require(rb.restore_snapshot(s_enter, nullptr, true), "rebuild restore unpolled Enter failed");
        require(st.restore_snapshot(s_enter, nullptr, true) && lg.restore_snapshot(s_enter, nullptr, true),
                "seed st/lg unpolled Enter failed");
        SensorEvent drain_tmp[4]{};
        require(st.poll_sensor_events(drain_tmp, 4u) == 1u && lg.poll_sensor_events(drain_tmp, 4u) == 1u,
                "drain st/lg before rollback failed");
        require(st.restore_snapshot(s_enter, nullptr, false), "strict restore unpolled Enter failed");
        require(lg.restore_snapshot_legacy_backup(s_enter), "legacy restore unpolled Enter failed");

        const uint64_t sh_o = oracle.compute_sensor_events_hash();
        const uint64_t lh_o = oracle.compute_layer_a_hash();
        require(sh_o == rb.compute_sensor_events_hash() && sh_o == st.compute_sensor_events_hash() &&
                sh_o == lg.compute_sensor_events_hash(),
                "unpolled Enter sensor_events_hash lost on restore");
        require(lh_o == rb.compute_layer_a_hash() && lh_o == st.compute_layer_a_hash() &&
                lh_o == lg.compute_layer_a_hash(),
                "unpolled Enter Layer-A hash lost on restore");
        SensorEvent eo[4]{}, erb[4]{}, est[4]{}, elg[4]{};
        require(oracle.poll_sensor_events(eo, 4u) == 1u && rb.poll_sensor_events(erb, 4u) == 1u &&
                st.poll_sensor_events(est, 4u) == 1u && lg.poll_sensor_events(elg, 4u) == 1u,
                "poll_sensor_events after restore did not yield Enter");
        require(eo[0].kind == SensorEventKind::Enter && erb[0].kind == SensorEventKind::Enter &&
                est[0].kind == SensorEventKind::Enter && elg[0].kind == SensorEventKind::Enter &&
                erb[0].sensor_entity == eo[0].sensor_entity && est[0].sensor_entity == eo[0].sensor_entity &&
                elg[0].sensor_entity == eo[0].sensor_entity,
                "polled Enter event payload mismatched after restore");

        // (3b) Drain Enter -> remove_body(d) -> save BEFORE poll -> verify ALL 3 restore paths
        // against TWO genuine unbroken oracle worlds (no rebuild self-comparison!)
        PhysicsWorld oracle_step;
        require(oracle_step.init(cfg), "unpolled-exit unbroken oracle_step init failed");
        const BodyHandle s_os = oracle_step.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0, 0, 0, 1}, 41u);
        const BodyHandle d_os = oracle_step.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s_os.valid() && d_os.valid() && oracle_step.try_step(1.0f / 60.0f), "oracle_step Enter failed");
        SensorEvent drain_os[4]{};
        require(oracle_step.poll_sensor_events(drain_os, 4u) == 1u && drain_os[0].kind == SensorEventKind::Enter,
                "oracle_step drain Enter failed");
        require(oracle.remove_body(d) && oracle_step.remove_body(d_os), "remove_body(d) for unpolled Exit failed");
        PhysicsSnapshot s_exit{};
        require(oracle.save_snapshot(s_exit), "save unpolled remove-Exit failed");

        PhysicsWorld rb_poll, st_poll, lg_poll, rb_step, st_step, lg_step;
        require(rb_poll.init(cfg) && st_poll.init(cfg) && lg_poll.init(cfg) &&
                rb_step.init(cfg) && st_step.init(cfg) && lg_step.init(cfg),
                "unpolled-exit worlds init failed");
        require(rb_poll.restore_snapshot(s_exit, nullptr, true) &&
                st_poll.restore_snapshot(s_exit, nullptr, true) &&
                lg_poll.restore_snapshot(s_exit, nullptr, true) &&
                rb_step.restore_snapshot(s_exit, nullptr, true) &&
                st_step.restore_snapshot(s_exit, nullptr, true) &&
                lg_step.restore_snapshot(s_exit, nullptr, true),
                "unpolled-exit seed restore failed");
        // Drain Exit on strict/legacy targets so rollback must genuinely restore the queued & pending Exit
        require(st_poll.poll_sensor_events(drain_tmp, 4u) == 1u && lg_poll.poll_sensor_events(drain_tmp, 4u) == 1u &&
                st_step.poll_sensor_events(drain_tmp, 4u) == 1u && lg_step.poll_sensor_events(drain_tmp, 4u) == 1u,
                "drain strict/legacy Exit before rollback failed");
        require(st_poll.restore_snapshot(s_exit, nullptr, false) &&
                lg_poll.restore_snapshot_legacy_backup(s_exit) &&
                st_step.restore_snapshot(s_exit, nullptr, false) &&
                lg_step.restore_snapshot_legacy_backup(s_exit),
                "strict/legacy restore of unpolled remove-Exit failed");

        const uint64_t sh_ex = oracle.compute_sensor_events_hash();
        const uint64_t lh_ex = oracle.compute_layer_a_hash();
        require(sh_ex == rb_poll.compute_sensor_events_hash() &&
                sh_ex == st_poll.compute_sensor_events_hash() &&
                sh_ex == lg_poll.compute_sensor_events_hash() &&
                lh_ex == rb_poll.compute_layer_a_hash() &&
                lh_ex == st_poll.compute_layer_a_hash() &&
                lh_ex == lg_poll.compute_layer_a_hash(),
                "unpolled remove-Exit hash diverged immediately after restore");
        SensorEvent exo[4]{}, exr[4]{}, exs[4]{}, exl[4]{};
        require(oracle.poll_sensor_events(exo, 4u) == 1u && rb_poll.poll_sensor_events(exr, 4u) == 1u &&
                st_poll.poll_sensor_events(exs, 4u) == 1u && lg_poll.poll_sensor_events(exl, 4u) == 1u,
                "unpolled remove-Exit poll count diverged");
        auto check_exit_eq = [&](const SensorEvent& got, const SensorEvent& ref) {
            require(got.kind == SensorEventKind::Exit &&
                    got.sensor.index == ref.sensor.index && got.sensor.generation == ref.sensor.generation &&
                    got.other.index == ref.other.index && got.other.generation == ref.other.generation &&
                    got.sensor_entity == ref.sensor_entity && got.other_entity == ref.other_entity &&
                    got.sub_shape_key == ref.sub_shape_key,
                    "unpolled remove-Exit payload mismatched unbroken oracle");
        };
        require(exo[0].kind == SensorEventKind::Exit && exo[0].sensor.index == s.index &&
                exo[0].other.index == d.index && exo[0].sensor_entity == 41u,
                "unbroken oracle remove-Exit payload invalid");
        check_exit_eq(exr[0], exo[0]);
        check_exit_eq(exs[0], exo[0]);
        check_exit_eq(exl[0], exo[0]);

        require(oracle.try_step(1.0f / 60.0f) && rb_poll.try_step(1.0f / 60.0f) &&
                st_poll.try_step(1.0f / 60.0f) && lg_poll.try_step(1.0f / 60.0f),
                "post-poll Exit step failed");
        require(oracle.compute_sensor_events_hash() == rb_poll.compute_sensor_events_hash() &&
                oracle.compute_sensor_events_hash() == st_poll.compute_sensor_events_hash() &&
                oracle.compute_sensor_events_hash() == lg_poll.compute_sensor_events_hash() &&
                oracle.compute_layer_a_hash() == rb_poll.compute_layer_a_hash() &&
                oracle.compute_layer_a_hash() == st_poll.compute_layer_a_hash() &&
                oracle.compute_layer_a_hash() == lg_poll.compute_layer_a_hash(),
                "post-poll Exit next step diverged across restore paths");

        // Without polling, next step on all 3 restored worlds must match the TRUE unbroken oracle_step
        require(oracle_step.try_step(1.0f / 60.0f) && rb_step.try_step(1.0f / 60.0f) &&
                st_step.try_step(1.0f / 60.0f) && lg_step.try_step(1.0f / 60.0f),
                "unpolled Exit step failed");
        require(oracle_step.sensor_events().size() == 1u &&
                oracle_step.sensor_events()[0].kind == SensorEventKind::Exit &&
                oracle_step.sensor_events()[0].sensor.index == s_os.index &&
                oracle_step.sensor_events()[0].other.index == d_os.index &&
                oracle_step.sensor_events()[0].sensor_entity == 41u,
                "unbroken oracle_step unpolled Exit payload invalid");
        const uint64_t sh_os = oracle_step.compute_sensor_events_hash();
        const uint64_t lh_os = oracle_step.compute_layer_a_hash();
        require(sh_os == rb_step.compute_sensor_events_hash() &&
                sh_os == st_step.compute_sensor_events_hash() &&
                sh_os == lg_step.compute_sensor_events_hash() &&
                lh_os == rb_step.compute_layer_a_hash() &&
                lh_os == st_step.compute_layer_a_hash() &&
                lh_os == lg_step.compute_layer_a_hash(),
                "unpolled Exit step parity diverged vs unbroken oracle_step");
        check_exit_eq(rb_step.sensor_events()[0], oracle_step.sensor_events()[0]);
        check_exit_eq(st_step.sensor_events()[0], oracle_step.sensor_events()[0]);
        check_exit_eq(lg_step.sensor_events()[0], oracle_step.sensor_events()[0]);
    }

    // (5) -0.0f in JointDesc anchor and BodyMaterialOptions canonicalized so strict rollback succeeds
    {
        PhysicsWorld w;
        require(w.init(), "neg-zero init failed");
        BodyMaterialOptions nz_mat = BodyMaterialOptions::dynamic_box_default();
        nz_mat.friction = -0.0f;
        const BodyHandle a = w.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle b = w.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false, nz_mat);
        require(a.valid() && b.valid(), "neg-zero bodies failed");
        const JointHandle jf = w.add_joint(JointDesc::make_fixed(a, b, {-0.0f, 0.0f, 0.0f}, false));
        require(jf.valid(), "neg-zero fixed joint failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "neg-zero save failed");
        for (int t = 0; t < 5; ++t) require(w.try_step(1.0f / 60.0f), "neg-zero step failed");
        require(w.restore_snapshot(snap, nullptr, false),
                "strict rollback with -0.0f JointDesc anchor must succeed");
        PhysicsSnapshot resave{};
        require(w.save_snapshot(resave) && resave.bytes == snap.bytes, "neg-zero re-save drifted");
    }

    // (6) Dynamic body creation pose must not leak across strict rollback between differently-initialized worlds
    {
        PhysicsWorld wa, wb;
        require(wa.init() && wb.init(), "dyn-pose rollback init failed");
        require(wa.add_dynamic_capsule({1.0f, 0.0f, 0.0f}, 0.3f, 0.5f, 1.0f).valid(), "wa capsule failed");
        require(wb.add_dynamic_capsule({9.0f, 0.0f, 0.0f}, 0.3f, 0.5f, 1.0f).valid(), "wb capsule failed");
        PhysicsSnapshot snapA{}, snapB{};
        require(wa.save_snapshot(snapA), "save snapA failed");
        require(wb.restore_snapshot(snapA, nullptr, false), "strict restore snapA into wb failed");
        require(wb.save_snapshot(snapB), "save snapB failed");
        require(snapA.bytes == snapB.bytes,
                "dynamic capsule creation pose survived strict rollback (snapA != snapB)");
    }

    // (7) Tampering body_b_join_pos.x in AEP5 must be rejected by topology_hash verification on rebuild
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "join-frame tamper init failed");
        const BodyHandle a = w.add_static_box({0.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle b = w.add_dynamic_box({2.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        require(a.valid() && b.valid(), "join-frame tamper bodies failed");
        require(w.add_joint(JointDesc::make_distance(a, b, {0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, 0.5f, 3.0f)).valid(),
                "join-frame tamper joint failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "join-frame tamper save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const Aep5Offsets off = parse_aep5_offsets(snap);
        const size_t body_b_join_pos_x = off.first_live_joint + 48u;
        require(ae::core::f32_to_bits(read_f32_le(snap.bytes, body_b_join_pos_x)) == ae::core::f32_to_bits(2.0f),
                "expected body_b_join_pos.x == 2.0f at parsed AEP5 offset");
        PhysicsSnapshot tampered = snap;
        patch_f32_le(tampered.bytes, body_b_join_pos_x, 3.0f);
        reseal_snap(tampered, jolt_len, topo_len);
        require(!fresh.restore_snapshot(tampered, nullptr, true),
                "tampered body_b_join_pos in AEP5 must be rejected by rebuild");
    }

    // (8) & (9) Jolt constraint stream missing/truncated constraints & conflicting Hinge motor target fail closed
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "jolt-constraint tamper init failed");
        const BodyHandle a = w.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle b = w.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.5f, 0.15f, 0.15f}, 1.5f, false);
        require(a.valid() && b.valid(), "jolt-constraint tamper bodies failed");
        JointDesc hd = JointDesc::make_hinge(a, b, {0.0f, 2.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
                                             -1.2f, 1.2f, true);
        hd.motor.mode             = JointMotorMode::Velocity;
        hd.motor.target_velocity  = 2.0f;
        hd.motor.min_torque_limit = -25.0f;
        hd.motor.max_torque_limit =  25.0f;
        require(w.add_joint(hd).valid(), "jolt-constraint tamper hinge failed");
        require(w.try_step(1.0f / 60.0f), "jolt-constraint tamper step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "jolt-constraint tamper save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const uint64_t live_before = w.compute_layer_a_hash();

        // 1 Hinge constraint occupies exactly 49 bytes at the end of the Jolt state stream:
        // num_constraints(4) + cidx(4) + mEnabled(1) + parts(28) + mMotorState(4) + mTargetAngVel(4) + mTargetAngle(4)
        constexpr size_t kSingleHingeSectionBytes = 49u;
        const size_t csec_off = 88u + static_cast<size_t>(jolt_len) - kSingleHingeSectionBytes;
        require(read_u32_le(snap.bytes, csec_off) == 1u &&
                read_u32_le(snap.bytes, csec_off + 4u) == 0u &&
                snap.bytes[csec_off + 8u] == 1u &&
                ae::core::f32_to_bits(read_f32_le(snap.bytes, csec_off + 41u)) == ae::core::f32_to_bits(2.0f),
                "unexpected Jolt Hinge constraint section layout");

        // (8a) Replace constraint section with num_constraints = 0
        {
            PhysicsSnapshot missing = snap;
            missing.bytes.erase(missing.bytes.begin() + static_cast<std::ptrdiff_t>(csec_off + 4u),
                                missing.bytes.begin() + static_cast<std::ptrdiff_t>(csec_off + kSingleHingeSectionBytes));
            patch_u32_le(missing.bytes, csec_off, 0u);
            reseal_snap(missing, jolt_len - static_cast<uint32_t>(kSingleHingeSectionBytes - 4u), topo_len);
            require(!w.restore_snapshot(missing, nullptr, false), "missing Jolt constraints must fail strict restore");
            require(!w.restore_snapshot_legacy_backup(missing), "missing Jolt constraints must fail legacy restore");
            require(!fresh.restore_snapshot(missing, nullptr, true), "missing Jolt constraints must fail rebuild");
            require(w.compute_layer_a_hash() == live_before, "missing Jolt constraints mutated live world");
        }
        // (8b) Truncated constraint section ending right after num_constraints = 1
        {
            PhysicsSnapshot trunc = snap;
            trunc.bytes.erase(trunc.bytes.begin() + static_cast<std::ptrdiff_t>(csec_off + 4u),
                              trunc.bytes.begin() + static_cast<std::ptrdiff_t>(csec_off + kSingleHingeSectionBytes));
            reseal_snap(trunc, jolt_len - static_cast<uint32_t>(kSingleHingeSectionBytes - 4u), topo_len);
            require(!w.restore_snapshot(trunc, nullptr, false), "truncated Jolt constraint stream must fail strict");
            require(!w.restore_snapshot_legacy_backup(trunc), "truncated Jolt constraint stream must fail legacy");
            require(!fresh.restore_snapshot(trunc, nullptr, true), "truncated Jolt constraint stream must fail rebuild");
            require(w.compute_layer_a_hash() == live_before, "truncated Jolt constraint stream mutated live world");
        }
        // (9) Conflicting Hinge target velocity in Jolt stream (-7.0f) vs AEP5 (+2.0f)
        {
            PhysicsSnapshot conflict = snap;
            patch_f32_le(conflict.bytes, csec_off + 41u, -7.0f);
            reseal_snap(conflict, jolt_len, topo_len);
            require(!w.restore_snapshot(conflict, nullptr, false), "conflicting motor target must fail strict");
            require(!w.restore_snapshot_legacy_backup(conflict), "conflicting motor target must fail legacy");
            require(!fresh.restore_snapshot(conflict, nullptr, true), "conflicting motor target must fail rebuild");
            require(w.compute_layer_a_hash() == live_before, "conflicting motor target mutated live world");
        }
    }

    // (10) Non-boolean mEnabled byte (2) on Fixed joint fails closed before Jolt StreamIn (zero UBSan bool UB)
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "invalid-enabled init failed");
        const BodyHandle a = w.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle b = w.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        require(a.valid() && b.valid() && w.add_joint(JointDesc::make_fixed(a, b)).valid(), "fixed joint setup failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "fixed joint save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const uint64_t live_before = w.compute_layer_a_hash();

        // 1 Fixed constraint occupies 33 bytes at the end of Jolt state stream:
        // num_constraints(4) + cidx(4) + mEnabled(1) + RotationPart(12) + PointPart(12)
        constexpr size_t kSingleFixedSectionBytes = 33u;
        const size_t csec_off = 88u + static_cast<size_t>(jolt_len) - kSingleFixedSectionBytes;
        require(read_u32_le(snap.bytes, csec_off) == 1u &&
                read_u32_le(snap.bytes, csec_off + 4u) == 0u &&
                snap.bytes[csec_off + 8u] == 1u,
                "unexpected Jolt Fixed constraint section layout");
        PhysicsSnapshot bad_bool = snap;
        bad_bool.bytes[csec_off + 8u] = 2u;
        reseal_snap(bad_bool, jolt_len, topo_len);
        require(!w.restore_snapshot(bad_bool, nullptr, false), "mEnabled=2 must fail strict restore");
        require(!w.restore_snapshot_legacy_backup(bad_bool), "mEnabled=2 must fail legacy restore");
        require(!fresh.restore_snapshot(bad_bool, nullptr, true), "mEnabled=2 must fail rebuild restore");
        require(w.compute_layer_a_hash() == live_before, "mEnabled=2 mutated live world");
    }

    // (11) Zero generation in pending_sensor_exits fails closed
    {
        PhysicsWorld w, fresh;
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        require(w.init(cfg) && fresh.init(cfg), "zero-gen-exit init failed");
        const BodyHandle s = w.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d = w.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s.valid() && d.valid() && w.try_step(1.0f / 60.0f), "zero-gen-exit step failed");
        require(w.remove_body(d), "zero-gen-exit remove failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "zero-gen-exit save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const Aep5Offsets off = parse_aep5_offsets(snap);
        require(read_u32_le(snap.bytes, off.pending_exits) == 1u &&
                read_u32_le(snap.bytes, off.pending_exits + 8u) == s.generation,
                "expected 1 pending_sensor_exits entry with s.generation");
        PhysicsSnapshot bad = snap;
        patch_u32_le(bad.bytes, off.pending_exits + 8u, 0u);
        reseal_snap(bad, jolt_len, topo_len);
        require(!w.restore_snapshot(bad, nullptr, false), "zero-gen pending_sensor_exits must fail strict");
        require(!fresh.restore_snapshot(bad, nullptr, true), "zero-gen pending_sensor_exits must fail rebuild");
    }

    // (12) Sensor-vs-sensor pair tampered into active_sensors fails closed
    {
        PhysicsWorld w, fresh;
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        require(w.init(cfg) && fresh.init(cfg), "sensor-pair-roles init failed");
        const BodyHandle s0 = w.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle s1 = w.add_sensor_box({4.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d  = w.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s0.valid() && s1.valid() && d.valid() && w.try_step(1.0f / 60.0f), "sensor-pair-roles step failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "sensor-pair-roles save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const Aep5Offsets off = parse_aep5_offsets(snap);
        require(read_u32_le(snap.bytes, off.active_sensors) == 1u &&
                read_u32_le(snap.bytes, off.active_sensors + 12u) == d.index &&
                read_u32_le(snap.bytes, off.active_sensors + 16u) == d.generation,
                "expected 1 active_sensors entry referencing d");
        PhysicsSnapshot bad = snap;
        patch_u32_le(bad.bytes, off.active_sensors + 12u, s1.index);
        patch_u32_le(bad.bytes, off.active_sensors + 16u, s1.generation);
        reseal_snap(bad, jolt_len, topo_len);
        require(!w.restore_snapshot(bad, nullptr, false), "sensor-vs-sensor active overlap must fail strict");
        require(!fresh.restore_snapshot(bad, nullptr, true), "sensor-vs-sensor active overlap must fail rebuild");
    }

    // (13) Sensor tampered into AECT active physical contact fails closed
    {
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "sensor-in-contact init failed");
        const BodyHandle floor = w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f});
        const BodyHandle box   = w.add_dynamic_box({0.0f, 0.3f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        const BodyHandle sens  = w.add_sensor_box({5.0f, 2.0f, 0.0f}, {0.5f, 0.5f, 0.5f});
        require(floor.valid() && box.valid() && sens.valid(), "sensor-in-contact bodies failed");
        for (int t = 0; t < 5; ++t) require(w.try_step(1.0f / 60.0f), "sensor-in-contact step failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "sensor-in-contact save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const size_t aect = find_magic_in_topo(snap, kAectLe);
        require(aect < snap.bytes.size() && read_u32_le(snap.bytes, aect + 8u) >= 1u,
                "expected active AECT physical contact");
        // active_contacts[0] starts at aect + 12: sub_shape_key(8) + body_a(4) + body_b(4)
        require(read_u32_le(snap.bytes, aect + 20u) == floor.index &&
                read_u32_le(snap.bytes, aect + 24u) == box.index,
                "expected (floor, box) in AECT active_contacts[0]");
        PhysicsSnapshot bad = snap;
        patch_u32_le(bad.bytes, aect + 24u, sens.index);
        reseal_snap(bad, jolt_len, topo_len);
        require(!w.restore_snapshot(bad, nullptr, false), "sensor in AECT active contact must fail strict");
        require(!fresh.restore_snapshot(bad, nullptr, true), "sensor in AECT active contact must fail rebuild");
    }

    // (14) Latent sensor_entity/other_entity inside active_sensors must be reflected in compute_layer_a_hash
    {
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        PhysicsWorld w1, w2;
        require(w1.init(cfg) && w2.init(cfg), "sensor-entity-hash init failed");
        const BodyHandle s1 = w1.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d1 = w1.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        const BodyHandle s2 = w2.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d2 = w2.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s1.valid() && d1.valid() && s2.valid() && d2.valid(), "sensor-entity-hash bodies failed");
        require(w1.try_set_body_entity_material(d1, 10u, 0u) &&
                w2.try_set_body_entity_material(d2, 20u, 0u), "set distinct pre-Enter entity failed");
        require(w1.try_step(1.0f / 60.0f) && w2.try_step(1.0f / 60.0f), "sensor-entity-hash Enter step failed");
        SensorEvent ev1[4]{}, ev2[4]{};
        require(w1.poll_sensor_events(ev1, 4u) == 1u && w2.poll_sensor_events(ev2, 4u) == 1u,
                "drain Enter failed");
        require(w1.try_set_body_entity_material(d1, 30u, 0u) &&
                w2.try_set_body_entity_material(d2, 30u, 0u), "converge live entity failed");
        require(w1.compute_layer_a_hash() != w2.compute_layer_a_hash(),
                "compute_layer_a_hash must distinguish latent active_sensors entity IDs");
    }

    // (15) Queue-only v5 snapshot (drained sensor Exit): strict & legacy rollback preserve Layer-B,
    //      and empty tampered v5 trailer fails closed on all 3 restore paths
    {
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        PhysicsWorld w, fresh;
        require(w.init(cfg) && fresh.init(cfg), "queue-only-v5 init failed");
        const BodyHandle s = w.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0, 0, 0, 1}, 55u);
        const BodyHandle d = w.add_dynamic_box({0.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        require(s.valid() && d.valid() && w.try_step(1.0f / 60.0f), "queue-only-v5 Enter step failed");
        SensorEvent drain[4]{};
        require(w.poll_sensor_events(drain, 4u) == 1u, "queue-only-v5 drain Enter failed");
        require(w.remove_body(s), "queue-only-v5 remove sensor failed");
        require(w.try_step(1.0f / 60.0f), "queue-only-v5 step delivering Exit failed");
        require(w.sensor_events().size() == 1u && w.sensor_events()[0].kind == SensorEventKind::Exit,
                "expected 1 queued Exit after remove_body(s) + step");

        PhysicsSnapshot snapA{};
        require(w.save_snapshot(snapA), "queue-only-v5 save A failed");
        require(snapA.schema_version == kPhysicsSnapVersionV5, "queue-only Exit snapshot must be v5");
        const uint64_t expected_sh = w.compute_sensor_events_hash();
        const uint64_t expected_lh = w.compute_layer_a_hash();

        // Add a Layer-B visual body, drain Exit via poll, then strictly restore snapA (must preserve Layer-B!)
        const BodyHandle vb = w.add_dynamic_sphere({8.0f, 2.0f, 0.0f}, 0.25f, 1.0f, true);
        require(vb.valid() && vb.is_visual_layer_b(), "queue-only-v5 Layer-B spawn failed");
        require(w.poll_sensor_events(drain, 4u) == 1u && w.sensor_events().empty(), "drain Exit failed");
        require(w.restore_snapshot(snapA, nullptr, false),
                "strict rollback to queue-only v5 snapshot after poll must succeed");
        BodyTransform vb_xf{};
        require(w.try_get_body_transform(vb, vb_xf),
                "strict rollback to queue-only v5 must preserve Layer-B body");
        require(w.compute_sensor_events_hash() == expected_sh && w.compute_layer_a_hash() == expected_lh,
                "strict rollback to queue-only v5 lost Exit event");

        // Advance one tick (draining Exit via step), then legacy rollback must also succeed & preserve Layer-B
        require(w.try_step(1.0f / 60.0f) && w.sensor_events().empty(), "step-drain Exit failed");
        require(w.restore_snapshot_legacy_backup(snapA),
                "legacy rollback to queue-only v5 snapshot after step must succeed");
        require(w.try_get_body_transform(vb, vb_xf),
                "legacy rollback to queue-only v5 must preserve Layer-B body");
        require(w.compute_sensor_events_hash() == expected_sh && w.compute_layer_a_hash() == expected_lh,
                "legacy rollback to queue-only v5 lost Exit event");

        // Tamper queue-only v5 snapshot to step_events_count = 0 (empty AEP5) -> must fail closed on all 3 paths
        const uint32_t jolt_len = read_u32_le(snapA.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snapA.bytes, 52u);
        const Aep5Offsets off = parse_aep5_offsets(snapA);
        require(read_u32_le(snapA.bytes, off.step_events) == 1u, "expected 1 step_sensor_events entry");
        PhysicsSnapshot empty_v5 = snapA;
        patch_u32_le(empty_v5.bytes, off.step_events, 0u);
        empty_v5.bytes.erase(empty_v5.bytes.begin() + static_cast<std::ptrdiff_t>(off.step_events + 4u),
                             empty_v5.bytes.begin() + static_cast<std::ptrdiff_t>(off.step_events + 37u));
        reseal_snap(empty_v5, jolt_len, topo_len - 33u);
        require(!w.restore_snapshot(empty_v5, nullptr, false), "empty v5 trailer must fail strict restore");
        require(!w.restore_snapshot_legacy_backup(empty_v5), "empty v5 trailer must fail legacy restore");
        require(!fresh.restore_snapshot(empty_v5, nullptr, true), "empty v5 trailer must fail rebuild");
    }

    // (16) Joint creation-frame -0.0f canonicalization (from_axis_angle + tampered AEP5) & pure v4 -0.0f friction parity
    {
        // (16a) Real -0.0f quaternion components from Quat::from_axis_angle({0,0,1}, -0.5f)
        PhysicsWorld w;
        require(w.init(), "joint-frame-neg0 init failed");
        const BodyHandle a = w.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        BodyDesc bd{};
        bd.position     = {0.0f, 2.0f, 0.0f};
        bd.rotation     = ae::core::Quat::from_axis_angle({0.0f, 0.0f, 1.0f}, -0.5f);
        bd.half_extents = {0.3f, 0.3f, 0.3f};
        bd.mass         = 1.0f;
        bd.shape_kind   = BodyShapeKind::Box;
        bd.motion_type  = BodyMotionType::Dynamic;
        const BodyHandle b = w.add_body(bd);
        require(a.valid() && b.valid() && w.add_joint(JointDesc::make_fixed(a, b)).valid(),
                "joint-frame-neg0 setup failed");
        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "joint-frame-neg0 save failed");
        require(w.restore_snapshot(snap, nullptr, false), "strict rollback with -0.0f join rot failed");
        require(w.restore_snapshot_legacy_backup(snap), "legacy rollback with -0.0f join rot failed");

        // (16b) Tamper AEP5 body_b_join_rot.x to -0.0f -> rebuild -> re-save -> strict & legacy restore must succeed
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const Aep5Offsets off = parse_aep5_offsets(snap);
        PhysicsSnapshot nz_frame = snap;
        // live joint record: jslot(4)+seq(8)+slotA(4)+slotB(4)+posA(12)+rotA(16)+posB(12) = +60 -> rotB.x
        patch_f32_le(nz_frame.bytes, off.first_live_joint + 60u, -0.0f);
        reseal_snap(nz_frame, jolt_len, topo_len);
        PhysicsWorld rebuilt;
        require(rebuilt.init() && rebuilt.restore_snapshot(nz_frame, nullptr, true),
                "rebuild with -0.0f AEP5 join rot failed");
        PhysicsSnapshot resaved{};
        require(rebuilt.save_snapshot(resaved), "re-save after -0.0f join rot rebuild failed");
        require(rebuilt.restore_snapshot(resaved, nullptr, false),
                "strict restore of unmodified re-save after -0.0f join rot rebuild failed");
        require(rebuilt.restore_snapshot_legacy_backup(resaved),
                "legacy restore of unmodified re-save after -0.0f join rot rebuild failed");

        // (16c) Legacy v4 add_dynamic_box with friction=-0.0f preserves v4 topology hash & strict rollback
        PhysicsWorld w_neg, w_pos;
        require(w_neg.init() && w_pos.init(), "v4-neg0-mat init failed");
        BodyMaterialOptions m_neg = BodyMaterialOptions::dynamic_box_default();
        BodyMaterialOptions m_pos = BodyMaterialOptions::dynamic_box_default();
        m_neg.friction = -0.0f;
        m_pos.friction = +0.0f;
        require(w_neg.add_dynamic_box({0.0f, 1.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false, m_neg).valid() &&
                w_pos.add_dynamic_box({0.0f, 1.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false, m_pos).valid(),
                "v4-neg0-mat boxes failed");
        PhysicsSnapshot s_neg{}, s_pos{};
        require(w_neg.save_snapshot(s_neg) && w_pos.save_snapshot(s_pos), "v4-neg0-mat save failed");
        require(s_neg.schema_version == kPhysicsSnapVersion &&
                s_neg.topology_hash != s_pos.topology_hash,
                "legacy v4 -0.0f friction must preserve raw v4 topology hash compatibility");
        require(w_neg.try_step(1.0f / 60.0f), "v4-neg0-mat step failed");
        require(w_neg.restore_snapshot(s_neg, nullptr, false), "v4-neg0-mat strict rollback failed");
    }

    // (17) preflight_jolt_state_stream cannot be bypassed via >4 contact points or excess CCD counts
    {
        // (17a/b/c) Resting box manifold + Hinge(+2) -> splice num_contact_points=5 (+28B) combined with
        // mEnabled=2, conflicting motor target -7, and num_constraints=0 -> all rejected on all 3 paths
        PhysicsWorld w, fresh;
        require(w.init() && fresh.init(), "preflight-bypass-5pt init failed");
        const BodyHandle floor = w.add_static_box({0.0f, -0.5f, 0.0f}, {10.0f, 0.5f, 10.0f});
        const BodyHandle box   = w.add_dynamic_box({0.0f, 0.29f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
        const BodyHandle anch  = w.add_static_box({4.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
        const BodyHandle arm   = w.add_dynamic_box({4.0f, 2.0f, 0.0f}, {0.4f, 0.15f, 0.15f}, 1.2f, false);
        require(floor.valid() && box.valid() && anch.valid() && arm.valid(), "preflight-5pt bodies failed");
        JointDesc hd = JointDesc::make_hinge(anch, arm, {4.0f, 2.5f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
                                             -1.2f, 1.2f, true);
        hd.motor.mode             = JointMotorMode::Velocity;
        hd.motor.target_velocity  = 2.0f;
        hd.motor.min_torque_limit = -25.0f;
        hd.motor.max_torque_limit =  25.0f;
        const JointHandle jh = w.add_joint(hd);
        require(jh.valid(), "preflight-5pt hinge failed");
        for (int t = 0; t < 4; ++t) require(w.try_step(1.0f / 60.0f), "preflight-5pt step failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "preflight-5pt save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        constexpr size_t kSingleHingeBytes = 49u;
        const size_t csec_off = 88u + static_cast<size_t>(jolt_len) - kSingleHingeBytes;
        require(read_u32_le(snap.bytes, csec_off) == 1u &&
                snap.bytes[csec_off + 8u] == 1u &&
                read_u32_le(snap.bytes, csec_off - 4u) == 0u,
                "unexpected Jolt Hinge+CCD layout in preflight-5pt");

        // Locate the resting box manifold's u16 num_contact_points right before num_ccd
        size_t num_cp_off = 0u;
        uint16_t orig_cp  = 0u;
        for (uint16_t k = 1u; k <= 4u; ++k) {
            const size_t cand = csec_off - 4u - static_cast<size_t>(k) * 28u - 24u - 2u;
            uint16_t v = 0u;
            std::memcpy(&v, snap.bytes.data() + cand, 2u);
            if (v == k && read_u32_le(snap.bytes, cand - 20u) == 1u) {
                num_cp_off = cand;
                orig_cp    = k;
                break;
            }
        }
        require(num_cp_off != 0u && orig_cp >= 1u && orig_cp <= 4u, "failed to locate manifold num_contact_points");

        auto make_5pt_manifold = [&](const PhysicsSnapshot& src, uint32_t& out_jolt_len, size_t& out_csec_off) {
            PhysicsSnapshot dst = src;
            const size_t extra_pts = static_cast<size_t>(5u - orig_cp);
            const size_t extra_bytes = extra_pts * 28u;
            const uint16_t five = 5u;
            std::memcpy(dst.bytes.data() + num_cp_off, &five, 2u);
            const size_t first_cp_off = num_cp_off + 2u + 24u;
            std::vector<uint8_t> pad(extra_bytes, 0u);
            for (size_t p = 0u; p < extra_pts; ++p) {
                std::memcpy(pad.data() + p * 28u, src.bytes.data() + first_cp_off, 28u);
            }
            const size_t insert_at = csec_off - 4u;
            dst.bytes.insert(dst.bytes.begin() + static_cast<std::ptrdiff_t>(insert_at), pad.begin(), pad.end());
            out_jolt_len = jolt_len + static_cast<uint32_t>(extra_bytes);
            out_csec_off = csec_off + extra_bytes;
            return dst;
        };

        // (17a) 5-point manifold + mEnabled=2
        {
            uint32_t nj = 0u; size_t nc = 0u;
            PhysicsSnapshot bad = make_5pt_manifold(snap, nj, nc);
            bad.bytes[nc + 8u] = 2u;
            reseal_snap(bad, nj, topo_len);
            const uint64_t before = w.compute_layer_a_hash();
            require(!w.restore_snapshot(bad, nullptr, false), "5pt + mEnabled=2 must fail strict");
            require(!w.restore_snapshot_legacy_backup(bad), "5pt + mEnabled=2 must fail legacy");
            require(!fresh.restore_snapshot(bad, nullptr, true), "5pt + mEnabled=2 must fail rebuild");
            require(w.compute_layer_a_hash() == before, "5pt + mEnabled=2 mutated live world");
        }
        // (17b) 5-point manifold + conflicting hinge velocity -7 vs AEP5 +2
        {
            uint32_t nj = 0u; size_t nc = 0u;
            PhysicsSnapshot bad = make_5pt_manifold(snap, nj, nc);
            patch_f32_le(bad.bytes, nc + 41u, -7.0f);
            reseal_snap(bad, nj, topo_len);
            const uint64_t before = w.compute_layer_a_hash();
            require(!w.restore_snapshot(bad, nullptr, false), "5pt + vel=-7 must fail strict");
            require(!w.restore_snapshot_legacy_backup(bad), "5pt + vel=-7 must fail legacy");
            require(!fresh.restore_snapshot(bad, nullptr, true), "5pt + vel=-7 must fail rebuild");
            require(w.compute_layer_a_hash() == before, "5pt + vel=-7 mutated live world");
        }
        // (17c) 5-point manifold + num_constraints=0 while live motor is -7
        {
            uint32_t nj = 0u; size_t nc = 0u;
            PhysicsSnapshot bad = make_5pt_manifold(snap, nj, nc);
            bad.bytes.erase(bad.bytes.begin() + static_cast<std::ptrdiff_t>(nc + 4u),
                            bad.bytes.begin() + static_cast<std::ptrdiff_t>(nc + kSingleHingeBytes));
            patch_u32_le(bad.bytes, nc, 0u);
            reseal_snap(bad, nj - static_cast<uint32_t>(kSingleHingeBytes - 4u), topo_len);
            require(w.try_set_joint_motor(jh, JointMotorMode::Velocity, -7.0f, 0.0f), "set live motor -7 failed");
            const uint64_t before = w.compute_layer_a_hash();
            require(!w.restore_snapshot(bad, nullptr, false), "5pt + count=0 must fail strict");
            require(!w.restore_snapshot_legacy_backup(bad), "5pt + count=0 must fail legacy");
            require(!fresh.restore_snapshot(bad, nullptr, true), "5pt + count=0 must fail rebuild");
            require(w.compute_layer_a_hash() == before, "5pt + count=0 mutated live world");
        }

        // (17d) num_ccd > limit + deleted constraint section must reject BEFORE mutating live character velocity
        {
            PhysicsWorld wc, fresh_c;
            require(wc.init() && fresh_c.init(), "preflight-ccd-char init failed");
            const BodyHandle a = wc.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
            const BodyHandle b = wc.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
            const CharHandle ch = wc.add_character({20.0f, 2.0f, 0.0f}, 0.3f, 0.6f, 70.0f);
            require(a.valid() && b.valid() && ch.valid() && wc.add_joint(JointDesc::make_fixed(a, b)).valid(),
                    "preflight-ccd-char setup failed");
            PhysicsSnapshot sc{};
            require(wc.save_snapshot(sc), "preflight-ccd-char save failed");
            require(wc.try_set_character_velocity(ch, {1.0f, 0.0f, 0.0f}), "set live char vel (1,0,0) failed");
            const uint64_t live_hash_with_vel = wc.compute_layer_a_hash();

            const uint32_t cj = read_u32_le(sc.bytes, 40u);
            const uint32_t ct = read_u32_le(sc.bytes, 52u);
            constexpr size_t kFixedBytes = 33u;
            const size_t c_off = 88u + static_cast<size_t>(cj) - kFixedBytes;
            require(read_u32_le(sc.bytes, c_off - 4u) == 0u && read_u32_le(sc.bytes, c_off) == 1u,
                    "unexpected Fixed+CCD layout");
            PhysicsSnapshot bad_ccd = sc;
            patch_u32_le(bad_ccd.bytes, c_off - 4u, 16385u);
            bad_ccd.bytes.erase(bad_ccd.bytes.begin() + static_cast<std::ptrdiff_t>(c_off),
                                bad_ccd.bytes.begin() + static_cast<std::ptrdiff_t>(c_off + kFixedBytes));
            reseal_snap(bad_ccd, cj - static_cast<uint32_t>(kFixedBytes), ct);
            require(!wc.restore_snapshot(bad_ccd, nullptr, false), "num_ccd>limit + missing constraint must fail strict");
            require(!wc.restore_snapshot_legacy_backup(bad_ccd), "num_ccd>limit + missing constraint must fail legacy");
            require(!fresh_c.restore_snapshot(bad_ccd, nullptr, true), "num_ccd>limit + missing constraint must fail rebuild");
            require(wc.compute_layer_a_hash() == live_hash_with_vel,
                    "rejected num_ccd>limit snapshot mutated live character velocity");
        }

        // (17e) max_contact_constraints=1 + num_ccd=2 with 2 SubShapeIDPairs + mEnabled=2 or mEnabled=0
        {
            PhysicsWorldConfig small_cfg{};
            small_cfg.max_contact_constraints = 1u;
            PhysicsWorld ws, fresh_s;
            require(ws.init(small_cfg) && fresh_s.init(small_cfg), "preflight-ccd2 init failed");
            const BodyHandle a = ws.add_static_box({0.0f, 3.0f, 0.0f}, {0.3f, 0.3f, 0.3f});
            const BodyHandle b = ws.add_dynamic_box({0.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
            const BodyHandle c = ws.add_dynamic_box({10.0f, 2.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false);
            require(a.valid() && b.valid() && c.valid() && ws.add_joint(JointDesc::make_fixed(a, b)).valid(),
                    "preflight-ccd2 setup failed");
            PhysicsSnapshot ss{};
            require(ws.save_snapshot(ss), "preflight-ccd2 save failed");
            const uint32_t sj = read_u32_le(ss.bytes, 40u);
            const uint32_t st = read_u32_le(ss.bytes, 52u);
            constexpr size_t kFixedBytes = 33u;
            const size_t c_off = 88u + static_cast<size_t>(sj) - kFixedBytes;

            for (uint8_t bad_en : {uint8_t{2u}, uint8_t{0u}}) {
                PhysicsSnapshot bad = ss;
                patch_u32_le(bad.bytes, c_off - 4u, 2u);
                std::vector<uint8_t> two_pairs(32u, 0u);
                two_pairs[0] = 0u; two_pairs[4] = 1u;
                two_pairs[16] = 0u; two_pairs[20] = 2u;
                bad.bytes.insert(bad.bytes.begin() + static_cast<std::ptrdiff_t>(c_off),
                                 two_pairs.begin(), two_pairs.end());
                bad.bytes[c_off + 32u + 8u] = bad_en;
                reseal_snap(bad, sj + 32u, st);
                require(!ws.restore_snapshot(bad, nullptr, false), "ccd=2 + bad mEnabled must fail strict");
                require(!ws.restore_snapshot_legacy_backup(bad), "ccd=2 + bad mEnabled must fail legacy");
                require(!fresh_s.restore_snapshot(bad, nullptr, true), "ccd=2 + bad mEnabled must fail rebuild");
            }
        }
    }

    // (18) Dynamic creation pose from legacy v4 snapshot (static_pos.x=9) zero-canonicalized on rebuild & rollback
    {
        PhysicsWorld wa, wb, wf;
        require(wa.init() && wb.init() && wf.init(), "legacy-dyn-pose init failed");
        require(wa.add_dynamic_box({1.0f, 0.0f, 0.0f}, {0.3f, 0.3f, 0.3f}, 1.0f, false).valid(), "wa box failed");
        PhysicsSnapshot snapA{};
        require(wa.save_snapshot(snapA), "save snapA failed");

        const uint32_t jolt_len = read_u32_le(snapA.bytes, 40u);
        const uint32_t char_len = read_u32_le(snapA.bytes, 44u);
        const uint32_t nav_len  = read_u32_le(snapA.bytes, 48u);
        const uint32_t topo_len = read_u32_le(snapA.bytes, 52u);
        const size_t topo_start = 88u + jolt_len + char_len + nav_len;
        // Single-body v4 topology header before body[0]:
        // next_gen(4) + next_jolt_idx(4) + jolt_free_cnt(4) + jolt_seq_cnt(4) + seq[1](1) +
        // free_b(4) + free_c(4) + body_slots(4) = 29B; body[0]: alive(1)+gen(4)+... -> static_pos.x at +72 from alive
        const size_t body0_off = topo_start + 29u;
        const size_t static_pos_x_off = body0_off + 72u;
        require(snapA.bytes[body0_off] == 1u &&
                ae::core::f32_to_bits(read_f32_le(snapA.bytes, static_pos_x_off)) == ae::core::f32_to_bits(0.0f),
                "expected dynamic box static_pos.x == 0 in HEAD v4 snapshot");

        PhysicsSnapshot legacy_pose9 = snapA;
        patch_f32_le(legacy_pose9.bytes, static_pos_x_off, 9.0f);
        reseal_snap(legacy_pose9, jolt_len, topo_len);
        require(wb.restore_snapshot(legacy_pose9, nullptr, true), "rebuild legacy v4 pose9 into wb failed");
        require(wb.restore_snapshot(snapA, nullptr, false), "strict restore snapA into wb failed");
        require(wf.restore_snapshot(snapA, nullptr, true), "fresh rebuild snapA into wf failed");

        PhysicsSnapshot snapB{}, snapF{};
        require(wb.save_snapshot(snapB) && wf.save_snapshot(snapF), "re-save wb/wf failed");
        require(snapB.bytes == snapF.bytes && snapB.bytes == snapA.bytes,
                "dynamic static_pos=9 survived rebuild/rollback into wb (snapB != snapF)");
    }

    // (19) pending_sensor_exits without matching queued Exit in step_sensor_events fails closed
    {
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        PhysicsWorld w, fresh;
        require(w.init(cfg) && fresh.init(cfg), "pending-exit-conflict init failed");
        const BodyHandle s = w.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d = w.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s.valid() && d.valid() && w.try_step(1.0f / 60.0f), "pending-exit-conflict step failed");
        SensorEvent drain[4]{};
        require(w.poll_sensor_events(drain, 4u) == 1u && w.remove_body(d), "pending-exit-conflict remove failed");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "pending-exit-conflict save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const Aep5Offsets off = parse_aep5_offsets(snap);
        require(read_u32_le(snap.bytes, off.pending_exits) == 1u &&
                read_u32_le(snap.bytes, off.step_events) == 1u &&
                snap.bytes[off.step_events + 4u + 32u] == static_cast<uint8_t>(SensorEventKind::Exit),
                "expected 1 pending Exit and 1 queued Exit");

        PhysicsSnapshot bad = snap;
        bad.bytes[off.step_events + 4u + 32u] = static_cast<uint8_t>(SensorEventKind::Stay);
        reseal_snap(bad, jolt_len, topo_len);
        require(!w.restore_snapshot(bad, nullptr, false), "pending-exit/step-stay conflict must fail strict");
        require(!w.restore_snapshot_legacy_backup(bad), "pending-exit/step-stay conflict must fail legacy");
        require(!fresh.restore_snapshot(bad, nullptr, true), "pending-exit/step-stay conflict must fail rebuild");
    }

    // (20) Wrapped 32-bit next_gen (UINT32_MAX -> 1 -> 2) with live sensor event (other.gen == 2 >= next_gen)
    {
        PhysicsWorldConfig cfg{};
        cfg.gravity = {0.0f, 0.0f, 0.0f};
        PhysicsWorld w, wrapped_w;
        require(w.init(cfg) && wrapped_w.init(cfg), "wrapped-gen init failed");
        const BodyHandle s = w.add_sensor_box({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});
        const BodyHandle d = w.add_dynamic_sphere({0.0f, 0.0f, 0.0f}, 0.25f, 1.0f, false);
        require(s.valid() && d.valid() && s.generation == 1u && d.generation == 2u,
                "expected s.gen==1 and d.gen==2");
        require(w.try_step(1.0f / 60.0f), "wrapped-gen Enter step failed");
        require(w.sensor_events().size() == 1u && w.sensor_events()[0].kind == SensorEventKind::Enter,
                "expected unpolled Enter in wrapped-gen");

        PhysicsSnapshot snap{};
        require(w.save_snapshot(snap), "wrapped-gen save failed");
        const uint32_t jolt_len = read_u32_le(snap.bytes, 40u);
        const uint32_t char_len = read_u32_le(snap.bytes, 44u);
        const uint32_t nav_len  = read_u32_le(snap.bytes, 48u);
        const uint32_t topo_len = read_u32_le(snap.bytes, 52u);
        const size_t topo_start = 88u + jolt_len + char_len + nav_len;
        require(read_u32_le(snap.bytes, topo_start) == 3u, "expected initial next_gen == 3");

        // Recompute exact topology hash for this 2-body scene given next_gen; verify 0-bit match at next_gen=3 first
        auto build_2body_topo_hash = [&](uint32_t ng) -> uint64_t {
            std::vector<uint8_t> hb;
            ae::core::LeWriter hw(hb);
            // Read live jolt_ids and seq bytes straight from snap's topology section
            const uint32_t jolt_id_0 = read_u32_le(snap.bytes, topo_start + 35u);
            const uint32_t jolt_id_1 = read_u32_le(snap.bytes, topo_start + 35u + 100u);
            hw.write_u32(kPhysicsSnapVersion);
            hw.write_u32(ng);
            hw.write_u32(2u); // next_jolt_body_index
            hw.write_u32(0u); // jolt_free_indices
            hw.write_u32(2u); // jolt_seq_numbers size
            hw.write_u8(snap.bytes[topo_start + 16u]);
            hw.write_u8(snap.bytes[topo_start + 17u]);
            hw.write_u32(2u); // bodies.size()
            hw.write_u32(0u); // free_body_slots
            hw.write_u32(0u); // chars.size()
            hw.write_u32(0u); // free_char_slots
            hw.write_u32(2u); // la_body_cnt
            hw.write_u32(0u); // char_cnt
            // Body 0: static sensor box at origin, half_extents={1,1,1}, static_box_default mat
            const BodyMaterialOptions smat = BodyMaterialOptions::static_box_default();
            hw.write_u32(0u); hw.write_u32(jolt_id_0); hw.write_u32(1u);
            hw.write_u16(ObjectLayers::kGameplaySensor); hw.write_u8(0u); hw.write_u8(1u); hw.write_u8(1u);
            hw.write_u32(ae::core::f32_to_bits(1.0f)); hw.write_u32(ae::core::f32_to_bits(1.0f)); hw.write_u32(ae::core::f32_to_bits(1.0f));
            hw.write_u32(ae::core::f32_to_bits(0.0f));
            hw.write_u32(0u); hw.write_u32(0u); hw.write_u32(0u);
            hw.write_u32(ae::core::f32_to_bits(smat.friction)); hw.write_u32(ae::core::f32_to_bits(smat.restitution));
            hw.write_u32(0u); hw.write_u32(0u);
            hw.write_u64(0u); hw.write_u64(0u);
            hw.write_f32(0.0f); hw.write_f32(0.0f); hw.write_f32(0.0f);
            hw.write_f32(0.0f); hw.write_f32(0.0f); hw.write_f32(0.0f); hw.write_f32(1.0f);
            // Body 1: dynamic sphere r=0.25, m=1.0, I = 0.4 * 1 * 0.25^2 = 0.025 -> inv_I = 40.0f
            const BodyMaterialOptions dmat = BodyMaterialOptions::dynamic_sphere_default();
            hw.write_u32(1u); hw.write_u32(jolt_id_1); hw.write_u32(2u);
            hw.write_u16(ObjectLayers::kGameplayDynamic); hw.write_u8(0u); hw.write_u8(0u); hw.write_u8(2u);
            hw.write_u32(ae::core::f32_to_bits(0.25f)); hw.write_u32(0u); hw.write_u32(0u);
            hw.write_u32(ae::core::f32_to_bits(1.0f));
            hw.write_u32(ae::core::f32_to_bits(40.0f)); hw.write_u32(ae::core::f32_to_bits(40.0f)); hw.write_u32(ae::core::f32_to_bits(40.0f));
            hw.write_u32(ae::core::f32_to_bits(dmat.friction)); hw.write_u32(ae::core::f32_to_bits(dmat.restitution));
            hw.write_u32(ae::core::f32_to_bits(dmat.linear_damping)); hw.write_u32(ae::core::f32_to_bits(dmat.angular_damping));
            hw.write_u64(0u); hw.write_u64(0u);
            // Structural v5 block (body 0 is sensor, 0 joints)
            hw.write_u32(0x41455035u);
            hw.write_u32(kPhysicsSnapVersionV5);
            hw.write_u32(0u); hw.write_u8(1u); hw.write_u32(0u);
            hw.write_u64(1u); hw.write_u32(0u); hw.write_u32(0u);
            return ae::core::xxh3_64(hb.data(), hb.size(), 0x50485953544F5033ULL);
        };
        require(build_2body_topo_hash(3u) == snap.topology_hash,
                "wrapped-gen topology hash helper must match snap.topology_hash at next_gen=3");

        PhysicsSnapshot wrapped = snap;
        patch_u32_le(wrapped.bytes, topo_start, 2u);
        patch_u64_le(wrapped.bytes, 32u, build_2body_topo_hash(2u));
        reseal_snap(wrapped, jolt_len, topo_len);

        require(wrapped_w.restore_snapshot(wrapped, nullptr, true),
                "wrapped next_gen=2 with live other.gen=2 Enter must rebuild cleanly");
        require(wrapped_w.sensor_events().size() == 1u &&
                wrapped_w.sensor_events()[0].kind == SensorEventKind::Enter &&
                wrapped_w.sensor_events()[0].other.generation == 2u,
                "wrapped next_gen rebuild lost live Enter event");
        PhysicsSnapshot wrapped_resave{};
        require(wrapped_w.save_snapshot(wrapped_resave), "wrapped-gen re-save failed");
        SensorEvent drain[4]{};
        require(wrapped_w.poll_sensor_events(drain, 4u) == 1u, "wrapped-gen drain failed");
        require(wrapped_w.restore_snapshot(wrapped_resave, nullptr, false),
                "wrapped next_gen strict rollback failed");
        require(wrapped_w.poll_sensor_events(drain, 4u) == 1u, "wrapped-gen second drain failed");
        require(wrapped_w.restore_snapshot_legacy_backup(wrapped_resave),
                "wrapped next_gen legacy rollback failed");
        require(wrapped_w.sensor_events().size() == 1u &&
                wrapped_w.sensor_events()[0].other.generation == 2u,
                "wrapped next_gen legacy rollback lost Enter event");
    }

    std::printf("[PASS] v5 integrity, join-frame/motor preflight, sensor event persistence & entity hash edge cases\n");
}

// =============================================================================
// 3. StepperV3 Amend Atomicity, Paused Payload Exposure, Summary Consistency, Hot-Reload
// =============================================================================
void testStepperAndSessionLifecycle(const std::string& pluginPath) {
    using namespace ae::session;
    const AeHostSpeedV3 spd1x = ae_host_speed_v3_make(1u, 1u);

    // 3A. Failed amend() atomicity: begin -> failed amend -> commit preserves exact begin state
    {
        auto plug = PluginV3::loadVersioned(pluginPath);
        StepperV3 stepper(plug, 1001ULL, {'c', 'f', 'g'}, {'d', 'p'});

        AeInputEventV3 okEv{};
        okEv.command_id = 1u;
        okEv.action     = 1u;
        okEv.v[0]       = 10;
        const AeStepSummaryV3 beginSum = stepper.begin({okEv}, {}, spd1x);
        require(beginSum.tick == 1u && stepper.isOpen(), "begin() must open tick 1");

        AeInputEventV3 badEv{};
        badEv.command_id = 2u;
        badEv.action     = 99u; // forces step_v3 failure
        bool amendThrew  = false;
        try {
            (void)stepper.amend({badEv}, {}, spd1x);
        } catch (const SessionError&) {
            amendThrew = true;
        }
        require(amendThrew, "failing amend() must throw SessionError");
        require(stepper.isOpen() && stepper.openRevision() == 0,
                "failed amend() must preserve open step and revision");

        const CommittedStepV3 committed = stepper.commit();
        require(committed.summary.tick == 1u && committed.summary.state_hash_64 == beginSum.state_hash_64,
                "commit() after failed amend() must publish exact begin() summary");

        AeEntityObsHeader hdr{};
        std::vector<AeEntityObsRecord> recs;
        require(stepper.extractEntities(hdr, recs) == AE_V3_OK && recs.size() == 1u,
                "extractEntities after commit failed");
        require(hdr.tick == 1u && hdr.state_hash_64 == committed.summary.state_hash_64 && recs[0].pos_um[0] == 10,
                "observed state after failed amend() diverged from begin() candidate");
    }

    // 3B. Paused queued 1-byte payload exposes full payload on execution + pendingInputCount()
    {
        auto plug = PluginV3::loadVersioned(pluginPath);
        StepperV3 stepper(plug, 2002ULL);

        AeInputEventV3 pev{};
        pev.command_id = 42u;
        pev.action     = 7u;
        const uint8_t payloadByte = 0x5Au;
        AeCommandResultV3 cr{};
        require(!stepper.applyPausedCommand(pev, &payloadByte, 1u, cr),
                "applyPausedCommand without plugin callback must queue");
        require(stepper.pendingInputCount() == 1u && stepper.pendingPausedCount() == 1u,
                "pendingInputCount() must reflect queued paused command");

        const CommittedStepV3 c = stepper.stepCommitted({}, {}, spd1x);
        require(stepper.pendingInputCount() == 0u, "paused queue must drain on resume tick");
        require(c.executedEvents.size() == 1u, "expected 1 executed event");
        require(c.executedEvents[0].payload_offset == 0u && c.executedEvents[0].payload_len == 1u,
                "executedEvents payload slice must reference the queued 1-byte payload");
        require(c.payload.size() == 1u && c.payload[0] == payloadByte,
                "CommittedStepV3::payload must expose drained paused payload bytes");

        AeEntityObsHeader hdr{};
        std::vector<AeEntityObsRecord> recs;
        require(stepper.extractEntities(hdr, recs) == AE_V3_OK && recs.size() == 1u,
                "extractEntities failed after paused payload execution");
        require(recs[0].pos_um[1] == static_cast<int64_t>(payloadByte) && recs[0].pos_um[2] == 1,
                "plugin did not observe queued 1-byte paused payload");
    }

    // 3C. Restored summary consistency: save immediately after loadSaveAtomic / resume matches 0-bit
    {
        auto plug = PluginV3::loadVersioned(pluginPath);
        const std::vector<uint8_t> cfg{'A', 'B'};
        const std::vector<uint8_t> dp{'C', 'D'};
        StepperV3 orig(plug, 3003ULL, cfg, dp);
        for (uint32_t t = 0u; t < 5u; ++t) {
            AeInputEventV3 ev{};
            ev.command_id = t + 1u;
            ev.action     = 1u;
            ev.v[0]       = 3;
            (void)orig.stepCommitted({ev}, {}, spd1x);
        }
        const SaveV3 sOrig = orig.save();
        const auto encOrig = sOrig.encode();

        StepperV3 loaded(plug, 9999ULL, cfg, dp);
        const SaveLoadResult lr = loaded.loadSaveAtomic(encOrig.data(), encOrig.size(), "roundtrip");
        require(lr.ok, "loadSaveAtomic failed: " + lr.message);
        const SaveV3 sLoaded = loaded.save();
        require(sLoaded.state_hash_64 == sOrig.state_hash_64 && sLoaded.encode() == encOrig,
                "immediate save() after loadSaveAtomic() diverged from original save");

        StepperV3 resumed(plug, 9999ULL, cfg, dp, &sOrig);
        const SaveV3 sResumed = resumed.save();
        require(sResumed.state_hash_64 == sOrig.state_hash_64 && sResumed.encode() == encOrig,
                "immediate save() after resume constructor diverged from original save");
    }

    // 3D. StepperV3 hotReload() 10x leaks 0 plugin instances (verified via live counter + ASan/LSan)
    {
        using LiveCountFn = int64_t (*)(void);
        auto plug = PluginV3::loadVersioned(pluginPath);
        StepperV3 stepper(plug, 4004ULL, {'h', 'r'}, {'1'});
        for (int t = 0; t < 5; ++t) {
            AeInputEventV3 ev{};
            ev.command_id = static_cast<uint32_t>(t + 1);
            ev.action     = 1u;
            ev.v[0]       = 4;
            (void)stepper.stepCommitted({ev}, {}, spd1x);
        }
        for (int r = 0; r < 10; ++r) {
            const HotReloadResultV3 hr = stepper.hotReload(pluginPath);
            require(hr.ok && hr.config_preserved && hr.data_pack_preserved,
                    "StepperV3::hotReload #" + std::to_string(r) + " failed: " + hr.error_message);
            auto* countAfterReload =
                reinterpret_cast<LiveCountFn>(stepper.plugin().lookupSymbol("ae_probe_live_instance_count"));
            require(countAfterReload != nullptr && countAfterReload() == 1,
                    "expected exactly 1 live plugin slot immediately after hotReload #" + std::to_string(r));
            AeInputEventV3 ev{};
            ev.command_id = static_cast<uint32_t>(100 + r);
            ev.action     = 1u;
            ev.v[0]       = 2;
            const auto c = stepper.stepCommitted({ev}, {}, spd1x);
            require(c.summary.tick == static_cast<uint64_t>(6 + r), "tick continuity broken across hotReload");
        }
        auto* countFn = reinterpret_cast<LiveCountFn>(stepper.plugin().lookupSymbol("ae_probe_live_instance_count"));
        require(countFn != nullptr, "ae_probe_live_instance_count symbol missing");
        const int64_t liveAfterSteps = countFn();
        require(liveAfterSteps >= 1 && liveAfterSteps <= 3,
                "expected bounded rotating slot pool (1..3) after 10x hotReload, got " +
                    std::to_string(liveAfterSteps));
    }

    // 3E. SessionV3 concurrent hotReload() thread safety while worker loop is actively stepping
    {
        SessionRequestV3 req{};
        req.plugin        = PluginV3::loadVersioned(pluginPath);
        req.seed          = 5005ULL;
        req.configBytes   = {'s', 'e', 's'};
        req.dataPackBytes = {'m', 't'};
        req.paced         = true;
        req.lateMs        = 4;
        req.maxSteps      = 0u;
        auto sess = SessionV3::open(std::move(req));
        sess->start();

        for (int r = 0; r < 5; ++r) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            AeInputEventV3 ev{};
            ev.action = 1u;
            ev.v[0]   = 1;
            (void)sess->pushInput(ev);
            const HotReloadResultV3 hr = sess->hotReload(pluginPath);
            require(hr.ok, "concurrent SessionV3::hotReload #" + std::to_string(r) + " failed: " + hr.error_message);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        sess->stop();
        require(sess->phase() == Phase::Stopped,
                "SessionV3 failed during concurrent hotReload: " + sess->failureReason());
        require(sess->stats().ticksCommitted >= 3u, "SessionV3 did not commit ticks around hotReload");
    }

    std::printf("[PASS] StepperV3 amend atomicity, paused payload, summary consistency, 10x hotReload, SessionV3 thread safety\n");
}

// =============================================================================
// 4. StateSpaceExplorer Worker Scratch Buffer destroy() Hygiene
// =============================================================================
struct ExplorerProbeState {
    uint64_t tick;
    int64_t  pos;
};

std::mutex        g_explorer_mu;
std::set<void*>   g_explorer_live_bufs;

void exp_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 1ULL;
    out->state_bytes          = sizeof(ExplorerProbeState);
    out->state_align          = 64u;
    out->state_schema_version = 1u;
    out->max_entities         = 4u;
    out->max_hud_slots        = 1u;
    out->max_events_per_tick  = 4u;
    out->render_width         = 64u;
    out->render_height        = 64u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "exp_destroy_probe");
    std::snprintf(out->version, sizeof(out->version), "1.0.0");
}

int exp_create(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* out_state) {
    auto* s = static_cast<ExplorerProbeState*>(out_state);
    s->tick = 0u;
    s->pos  = 0;
    std::lock_guard<std::mutex> lk(g_explorer_mu);
    g_explorer_live_bufs.insert(out_state);
    return AE_V3_OK;
}

void exp_destroy(void* state_buf) {
    std::lock_guard<std::mutex> lk(g_explorer_mu);
    g_explorer_live_bufs.erase(state_buf);
}

int exp_step(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t*, uint32_t,
             const AeHostSpeedV3*,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_res,
             uint32_t* io_res_count) {
    {
        std::lock_guard<std::mutex> lk(g_explorer_mu);
        g_explorer_live_bufs.insert(state_buf);
    }
    auto* s = static_cast<ExplorerProbeState*>(state_buf);
    ++s->tick;
    if (events && event_count > 0u) {
        s->pos += (events[0].action == 1u) ? 1 : -1;
        if (out_res && io_res_count && *io_res_count >= 1u) {
            out_res[0].command_id = events[0].command_id;
            out_res[0].status     = AE_CMD_ACCEPTED;
            *io_res_count         = 1u;
        }
    } else if (io_res_count) {
        *io_res_count = 0u;
    }
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick          = s->tick;
    out_sum->state_hash_64 = ae::core::xxh3_64(s, sizeof(*s), 0ULL);
    out_sum->exec_state    = AE_EXEC_RUNNING;
    return AE_V3_OK;
}

int exp_extract_entities(const void* st, AeEntityObsHeader* hdr, AeEntityObsRecord*, uint32_t cap) {
    if (!st || !hdr) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const ExplorerProbeState*>(st);
    std::memset(hdr, 0, sizeof(*hdr));
    hdr->magic           = AE_ENTITY_OBS_MAGIC;
    hdr->version         = AE_ENTITY_OBS_VERSION;
    hdr->record_stride   = sizeof(AeEntityObsRecord);
    hdr->entity_capacity = cap;
    hdr->tick            = s->tick;
    hdr->total_byte_len  = sizeof(AeEntityObsHeader);
    hdr->state_hash_64   = ae::core::xxh3_64(s, sizeof(*s), 0ULL);
    return AE_V3_OK;
}

int exp_save(const void* st, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    *out_len = sizeof(ExplorerProbeState);
    if (!dst || cap < sizeof(ExplorerProbeState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, st, sizeof(ExplorerProbeState));
    return AE_V3_OK;
}

int exp_load(void* st, const uint8_t* src, uint32_t len) {
    if (len != sizeof(ExplorerProbeState)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(st, src, sizeof(ExplorerProbeState));
    return AE_V3_OK;
}

const char* exp_outcome(uint32_t) { return "none"; }
const char* exp_l3(uint32_t) { return "step"; }
uint64_t    exp_l3_mask(void) { return 1ULL; }

void testStateSpaceExplorerScratchDestroy() {
    g_explorer_live_bufs.clear();

    AeGameV3 tbl{};
    tbl.abi_version          = AE_ABI_VERSION_3;
    tbl.struct_size          = sizeof(AeGameV3);
    tbl.layout_hash          = ae_abi_v3_compute_layout_hash();
    tbl.state_bytes          = sizeof(ExplorerProbeState);
    tbl.state_align          = 64u;
    tbl.state_schema_version = 1u;
    tbl.max_entities         = 4u;
    tbl.max_events_per_tick  = 4u;
    tbl.l3_cell_count        = 1u;
    tbl.get_spec             = exp_get_spec;
    tbl.create_v3            = exp_create;
    tbl.destroy              = exp_destroy;
    tbl.step_v3              = exp_step;
    tbl.extract_entities     = exp_extract_entities;
    tbl.save_state           = exp_save;
    tbl.load_state           = exp_load;
    tbl.get_outcome_name     = exp_outcome;
    tbl.get_l3_cell_name     = exp_l3;
    tbl.get_l3_required_mask = exp_l3_mask;

    ae::sim::StateExploreOptions opts{};
    opts.seed              = 1u;
    opts.max_depth         = 4u;
    opts.max_unique_states = 64u;
    opts.num_threads       = 2u;
    opts.action_space = ae::sim::StateSpaceExplorer::buildDefaultActionSpace(2u, false);

    const ae::sim::StateExploreResult res = ae::sim::StateSpaceExplorer::explore(&tbl, opts);
    require(res.ok && res.unique_states_visited > 1u,
            "StateSpaceExplorer::explore failed: " + res.error_message);
    require(g_explorer_live_bufs.empty(),
            "StateSpaceExplorer left " + std::to_string(g_explorer_live_bufs.size()) +
                " state buffers without destroy()");
    std::printf("[PASS] StateSpaceExplorer scratch buffer destroy() hygiene (0 leaked buffers)\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string pluginPath;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--plugin") {
            pluginPath = argv[i + 1];
        }
    }
    if (pluginPath.empty()) {
        std::fprintf(stderr, "Usage: %s --plugin <path-to-libgame_r2a_lifecycle_probe.so>\n", argv[0]);
        return 2;
    }

    try {
        testPhysicsPostRebuildSpawnDeterminism();
        testPhysicsSafetyAndContactSeparation();
        testPhysicsLayerABCompleteIsolation();
        testPhysicsSameTopologyRollbackMetadata();
        testPhysicsSeparateEventAfterRestore();
        testPhysicsLegacyV4SnapshotCompatibility();
        testPhysicsRollbackFreshProcessDeterminism();
        testPhysicsSnapshotAndLayerBSoundness();
        testPhysicsOldWorldSnapshotBytesUnchanged();
        testPhysicsSensorTriggersAndRestoreExit();
        testPhysicsAngularVelocityAndOffcenterCom();
        testPhysicsDynamicCapsuleAndCanonicalConvexHull600t();
        testPhysicsFourJointsAndRestoreOrder();
        testPhysicsCombined1Tvs4TFullParity();
        testPhysicsV5SnapshotCorruptionAndLayerBIsolation();
        testPhysicsJointBodyMutexBucketCollisionAndSingleThreadParity();
        testPhysicsV5IntegrityAndDeterminismEdgeCases();
        testStepperAndSessionLifecycle(pluginPath);
        testStateSpaceExplorerScratchDestroy();
        std::printf("[PASS] ae_r2a_physics_session_determinism_test: ALL CHECKS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
}
