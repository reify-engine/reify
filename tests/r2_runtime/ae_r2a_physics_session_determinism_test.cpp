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

#include <atomic>
#include <chrono>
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
        testStepperAndSessionLifecycle(pluginPath);
        testStateSpaceExplorerScratchDestroy();
        std::printf("[PASS] ae_r2a_physics_session_determinism_test: ALL CHECKS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
}
