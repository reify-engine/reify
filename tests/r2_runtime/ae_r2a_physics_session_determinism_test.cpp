// tests/r2_runtime/ae_r2a_physics_session_determinism_test.cpp
// Regression test suite for:
//   1. PhysicsWorld post-topology-rebuild spawn determinism (0-bit parity vs un-restored oracle)
//   2. PhysicsWorld init() temp_allocator_bytes safety, add_character() validation, remove_body() Separate
//   3. StepperV3 failed amend() atomicity, paused payload slice exposure, restored summary consistency
//   4. StepperV3 repeated hotReload() zero-leak lifecycle & SessionV3 concurrent hotReload() thread safety
//   5. StateSpaceExplorer worker scratch buffer destroy() hygiene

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
        testStepperAndSessionLifecycle(pluginPath);
        testStateSpaceExplorerScratchDestroy();
        std::printf("[PASS] ae_r2a_physics_session_determinism_test: ALL CHECKS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
}
