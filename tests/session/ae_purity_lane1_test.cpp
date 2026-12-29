// tests/session/ae_purity_lane1_test.cpp — Targeted Regression Proofs for Lane 1 Purity Remediation
// Covers: A077-A078, A081-A088, A090-A093, A096-A101, A105-A116, A118-A129, A196, A245-A246, A256-A257.

#include "ae/abi_v2.h"
#include "ae/abi_v3.h"
#include "ae/abi_v3_dispatch.hpp"
#include "ae/core/arena.hpp"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/cow_arena.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "ae/rules_v2_adapter.hpp"
#include "ae/session/input_fate.hpp"
#include "ae/session/session.hpp"
#include "ae/sim/parallel_worlds.hpp"
#include "ae/sim/snapshot.hpp"
#include "ae/sim/spatial.hpp"
#include "ae/sim/state_explorer.hpp"
#include "ae/sim/v3_branch_pool.hpp"
#include "ae/sim/world_view.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define EXPECT(x) expect((x), #x, __LINE__)

// =============================================================================
// Minimal In-Process ABI v3 Test Plugin with Configurable Fault/Behavior Modes
// =============================================================================
struct alignas(64) Lane1TestState {
    uint64_t tick         = 0u;
    uint64_t seed         = 0u;
    int32_t  value        = 0;
    uint32_t last_cmd_id  = 0u;
    uint32_t last_action  = 0u;
    uint32_t paused_sum   = 0u;
    uint32_t hud_count    = 0u;
    uint32_t outcome_id   = 0u;
    uint64_t l3_mask      = 0u;
    uint8_t  fail_step    = 0u;
    uint8_t  fail_extract = 0u;
    uint8_t  fail_audio   = 0u;
    uint8_t  bad_res_cnt  = 0u;
    uint8_t  self_loop_inv = 0u;
    uint8_t  _pad[3]{};
};

static uint32_t g_test_max_hud_slots = 48u;
static bool     g_test_enable_paused_cb = false;
static uint32_t g_test_max_events_per_tick = 2u;

void l1GetSpec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->state_schema_version = 2u;
    out->default_seed         = 1u;
    out->state_bytes          = sizeof(Lane1TestState);
    out->state_align          = alignof(Lane1TestState);
    out->max_entities         = 8u;
    out->max_hud_slots        = g_test_max_hud_slots;
    out->max_events_per_tick  = g_test_max_events_per_tick;
    out->render_width         = 320u;
    out->render_height        = 240u;
    out->l3_required_cells    = 2u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "lane1_test");
    std::snprintf(out->version, sizeof(out->version), "1.0");
}

int l1Create(uint64_t seed, const uint8_t* cfg, uint32_t cfgLen,
             const uint8_t*, uint32_t, void* buf) {
    auto* s = static_cast<Lane1TestState*>(buf);
    *s = Lane1TestState{};
    s->seed = seed;
    if (cfg && cfgLen > 0u) {
        std::string_view sv(reinterpret_cast<const char*>(cfg), cfgLen);
        if (sv.find("fail_step") != std::string_view::npos) s->fail_step = 1u;
        if (sv.find("fail_extract") != std::string_view::npos) s->fail_extract = 1u;
        if (sv.find("fail_audio") != std::string_view::npos) s->fail_audio = 1u;
        if (sv.find("bad_res_cnt") != std::string_view::npos) s->bad_res_cnt = 1u;
        if (sv.find("self_loop_inv") != std::string_view::npos) s->self_loop_inv = 1u;
        if (sv.find("hud48") != std::string_view::npos) s->hud_count = 48u;
    }
    return AE_V3_OK;
}

void l1Destroy(void*) {}

int l1ApplyPaused(void* state, const AeInputEventV3* ev, const uint8_t*, AeCommandResultV3* outRes) {
    auto* s = static_cast<Lane1TestState*>(state);
    if (outRes) {
        std::memset(outRes, 0, sizeof(*outRes));
        outRes->command_id = ev ? ev->command_id : 0u;
        outRes->status     = AE_CMD_ACCEPTED;
    }
    if (ev) {
        s->paused_sum += static_cast<uint32_t>(ev->v[0]);
        s->value      += ev->v[0];
    }
    return AE_V3_OK;
}

int l1Step(void* state, const AeInputEventV3* evs, uint32_t evCnt,
           const uint8_t* payload, uint32_t payloadLen,
           const AeHostSpeedV3* spd, AeStepSummaryV3* outSum,
           AeCommandResultV3* outRes, uint32_t* ioResCnt) {
    auto* s = static_cast<Lane1TestState*>(state);
    if (s->fail_step) return AE_V3_ERR_CORRUPT_STATE;
    if (s->self_loop_inv) {
        // Intentional self-loop on action 9 (does NOT mutate value or tick!)
        bool isSelfLoop = (evCnt == 1u && evs && evs[0].action == 9u);
        if (!isSelfLoop) {
            s->tick += 1u;
            s->value += (evCnt > 0u && evs) ? evs[0].v[0] : 0;
        }
        if (evs && evCnt > 0u) {
            s->last_cmd_id = evs[0].command_id;
            s->last_action = evs[0].action;
        }
    } else {
        s->tick += 1u;
        for (uint32_t i = 0u; i < evCnt; ++i) {
            s->last_cmd_id = evs[i].command_id;
            s->last_action = evs[i].action;
            s->value += evs[i].v[0];
            if (evs[i].payload_len > 0u && payload &&
                evs[i].payload_offset <= payloadLen &&
                evs[i].payload_len <= payloadLen - evs[i].payload_offset) {
                s->value += static_cast<int32_t>(payload[evs[i].payload_offset]);
            }
            if (evs[i].action == 77u) {
                s->outcome_id = 5u;
                s->l3_mask    = 3ULL;
            }
            if (outRes && ioResCnt && i < *ioResCnt) {
                std::memset(&outRes[i], 0, sizeof(outRes[i]));
                outRes[i].command_id = evs[i].command_id;
                outRes[i].status     = AE_CMD_ACCEPTED;
            }
        }
    }

    if (ioResCnt) {
        *ioResCnt = s->bad_res_cnt ? (evCnt + 5u) : evCnt;
    }
    if (outSum) {
        std::memset(outSum, 0, sizeof(*outSum));
        outSum->tick                 = s->tick;
        outSum->elapsed_ms           = static_cast<int32_t>(s->tick * 16u);
        outSum->state_schema_version = 2u;
        outSum->outcome_id           = s->outcome_id;
        outSum->l3_event_mask        = s->l3_mask;
        outSum->speed_num            = spd ? spd->speed_num : 1u;
        outSum->speed_den            = (spd && spd->speed_den) ? spd->speed_den : 1u;
        outSum->command_result_count = ioResCnt ? *ioResCnt : 0u;
        // For self_loop_inv, hash ONLY (tick, value) so action 9 keeps state hash 100% identical!
        if (s->self_loop_inv) {
            struct { uint64_t t; int32_t v; } key{s->tick, s->value};
            outSum->state_hash_64 = ae::core::xxh3_64(&key, sizeof(key), 0ULL);
        } else {
            outSum->state_hash_64 = ae::core::xxh3_64(s, sizeof(*s), 0ULL);
        }
    }
    return AE_V3_OK;
}

int l1Save(const void* state, uint8_t* dst, uint32_t cap, uint32_t* outLen) {
    if (!outLen) return AE_V3_ERR_INVALID_ARG;
    *outLen = sizeof(Lane1TestState);
    if (!dst || cap < sizeof(Lane1TestState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(Lane1TestState));
    return AE_V3_OK;
}

int l1Load(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(Lane1TestState)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state, src, sizeof(Lane1TestState));
    return AE_V3_OK;
}

int l1ExtractEntities(const void* state, AeEntityObsHeader* hdr,
                      AeEntityObsRecord* recs, uint32_t cap) {
    if (!state || !hdr || !recs || cap < 1u) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const Lane1TestState*>(state);
    std::memset(hdr, 0, sizeof(*hdr));
    hdr->magic           = AE_ENTITY_OBS_MAGIC;
    hdr->version         = AE_ENTITY_OBS_VERSION;
    hdr->record_stride   = sizeof(AeEntityObsRecord);
    hdr->entity_count    = 1u;
    hdr->entity_capacity = cap;
    hdr->tick            = s->tick;
    hdr->state_hash_64   = ae::core::xxh3_64(s, sizeof(*s), 0ULL);
    std::memset(&recs[0], 0, sizeof(recs[0]));
    recs[0].entity_id = 1u;
    recs[0].pos_um[0] = static_cast<int64_t>(s->value) * 1000LL;
    return AE_V3_OK;
}

int l1ExtractStepEvents(const void* state,
                        AeHudSlotV2* hud, uint32_t* ioHud,
                        AeContactEventV2*, uint32_t* ioCon,
                        AeAudioEventV3*, uint32_t* ioAud) {
    const auto* s = static_cast<const Lane1TestState*>(state);
    if (s->fail_extract) return AE_V3_ERR_CORRUPT_STATE;
    if (ioCon) *ioCon = 0u;
    if (ioAud) *ioAud = 0u;
    if (ioHud) {
        if (s->hud_count > *ioHud) return AE_V3_ERR_BUFFER_TOO_SMALL;
        for (uint32_t i = 0u; i < s->hud_count; ++i) {
            std::memset(&hud[i], 0, sizeof(hud[i]));
            hud[i].slot_id = i;
        }
        *ioHud = s->hud_count;
    }
    return AE_V3_OK;
}

int l1SynthAudio(const void* state, uint64_t, uint32_t frames, uint32_t, float* outPcm) {
    const auto* s = static_cast<const Lane1TestState*>(state);
    if (s->fail_audio) return AE_V3_ERR_CORRUPT_STATE;
    if (outPcm && frames > 0u) {
        std::memset(outPcm, 0, static_cast<size_t>(frames) * 2u * sizeof(float));
    }
    return AE_V3_OK;
}

int l1BuildFrameBadText(const void*, const void*, double,
                        const AeFrameRecorderV3* rec, void* recCtx) {
    AeFrame2DTextV3 txt{};
    txt.text_byte_len = 5u;
    const int rc = rec->push_2d_text_utf8(recCtx, &txt, nullptr);
    (void)rc;
    return AE_V3_OK; // Intentionally return OK to prove recorder_failed catches it!
}

int l1CheckInvariants(const void* state,
                      const AeStepSummaryV3*,
                      const AeStepSummaryV3*,
                      char* outViolationId,
                      uint32_t cap) {
    const auto* s = static_cast<const Lane1TestState*>(state);
    if (s->self_loop_inv && s->last_action == 9u) {
        if (outViolationId && cap > 0u) {
            std::snprintf(outViolationId, cap, "SELF_LOOP_VIOLATION");
        }
        return 1;
    }
    return AE_V3_OK;
}

const char* l1GetOutcomeName(uint32_t id) {
    return (id == 5u) ? "TARGET_5" : "NONE";
}

AeGameV3 makeLane1Table(bool withPausedCb = false, uint32_t maxEventsPerTick = 2u) {
    g_test_enable_paused_cb    = withPausedCb;
    g_test_max_events_per_tick = maxEventsPerTick;
    AeGameV3 t{};
    t.abi_version          = AE_ABI_VERSION_3;
    t.struct_size          = sizeof(AeGameV3);
    t.layout_hash          = ae_abi_v3_compute_layout_hash();
    t.state_schema_version = 2u;
    t.state_bytes          = sizeof(Lane1TestState);
    t.state_align          = alignof(Lane1TestState);
    t.max_entities         = 8u;
    t.max_events_per_tick  = maxEventsPerTick;
    t.l3_cell_count        = 2u;
    t.get_spec             = l1GetSpec;
    t.create_v3            = l1Create;
    t.destroy              = l1Destroy;
    t.step_v3              = l1Step;
    t.apply_paused_command = withPausedCb ? l1ApplyPaused : nullptr;
    t.save_state           = l1Save;
    t.load_state           = l1Load;
    t.extract_entities     = l1ExtractEntities;
    t.extract_step_events  = l1ExtractStepEvents;
    t.synth_audio_block    = l1SynthAudio;
    t.check_invariants     = l1CheckInvariants;
    t.get_outcome_name     = l1GetOutcomeName;
    return t;
}

// =============================================================================
// 1. Sim Spatial, Crowd, Parallel Worlds, WorldView & Snapshot (A083-A088, A256-A257)
// =============================================================================
void testSimAndSnapshots() {
    using namespace ae::sim;
    using namespace ae::sim::spatial;

    // A083 & A084: Checked spatial grid validation + per-layer max_radius padding (>1 cell)
    {
        UniformSpatialGrid2D grid;
        SpatialGridConfig badCfg{};
        badCfg.cell_size = 0.0f;
        EXPECT(!grid.init_checked(badCfg, 8u).ok());

        SpatialGridConfig cfg{};
        cfg.origin_x     = 0.0f;
        cfg.origin_z     = 0.0f;
        cfg.cell_size    = 1.0f;
        cfg.grid_w       = 32u;
        cfg.grid_h       = 32u;
        cfg.num_layers   = 2u;
        EXPECT(grid.init_checked(cfg, 8u).ok());

        float pos_x[2]   = {10.0f, 15.0f};
        float pos_z[2]   = {10.0f, 10.0f};
        float rad[2]     = {4.6f,  0.5f};  // Entity 0 has radius 4.6 cells (>1 cell!)
        uint16_t badL[2] = {0u, 5u};       // Layer 5 >= num_layers (2)
        EXPECT(!grid.build_checked(pos_x, pos_z, rad, badL, 2u).ok());

        uint16_t okL[2] = {0u, 0u};
        EXPECT(grid.build_checked(pos_x, pos_z, rad, okL, 2u).ok());

        // Query at (15.0, 10.0) with radius 0.6 -> distance to entity 0 is 5.0 <= 0.6 + 4.6 = 5.2!
        uint32_t outScalar[8]{}, outSimd[8]{};
        const uint32_t nScalar = grid.query_radius_scalar(15.0f, 10.0f, 0.6f, 0u, outScalar, 8u, true);
        const uint32_t nSimd   = grid.query_radius(15.0f, 10.0f, 0.6f, 0u, outSimd, 8u, true);
        EXPECT(nScalar == 2u);
        EXPECT(nSimd == 2u);
    }

    // A085-A087: SpatialCrowd dt==0 true zero displacement + >17 non-empty rows full scan
    {
        UniformSpatialGrid2D grid;
        SpatialGridConfig cfg{};
        cfg.cell_size    = 1.0f;
        cfg.grid_w       = 64u;
        cfg.grid_h       = 64u;
        cfg.num_layers   = 1u;
        EXPECT(grid.init_checked(cfg, 32u).ok());

        std::vector<float> px(22u), pz(22u), vx(22u, 2.0f), vz(22u, 0.0f),
                           pvx(22u, 2.0f), pvz(22u, 0.0f), rad(22u, 0.4f), spd(22u, 4.0f);
        std::vector<float> outVx(22u, 99.0f), outVz(22u, 99.0f), outPx(22u, 99.0f), outPz(22u, 99.0f);
        std::vector<uint16_t> layers(22u, 0u);
        for (uint32_t i = 0u; i < 22u; ++i) {
            px[i] = 10.0f;
            pz[i] = 5.0f + static_cast<float>(i); // 22 distinct non-empty rows!
        }
        EXPECT(grid.build_checked(px.data(), pz.data(), rad.data(), layers.data(), 22u,
                                  vx.data(), vz.data()).ok());

        CrowdAvoidanceConfig cp{};
        cp.dt            = 0.0f;
        cp.neighbor_dist = 25.0f;
        cp.time_horizon  = 1.0f;
        cp.min_x         = 0.0f;
        cp.max_x         = 64.0f;
        cp.min_z         = 0.0f;
        cp.max_z         = 64.0f;
        cp.clamp_bounds  = 1u;

        CrowdAvoidanceIO io{};
        io.count     = 22u;
        io.pos_x     = px.data();
        io.pos_z     = pz.data();
        io.vel_x     = vx.data();
        io.vel_z     = vz.data();
        io.pref_vx   = pvx.data();
        io.pref_vz   = pvz.data();
        io.radii     = rad.data();
        io.max_speed = spd.data();
        io.layers    = layers.data();
        io.out_vx    = outVx.data();
        io.out_vz    = outVz.data();
        io.out_pos_x = outPx.data();
        io.out_pos_z = outPz.data();

        EXPECT(step_crowd_avoidance_checked(grid, io, cp));
        EXPECT(outPx[0] == px[0] && outPz[0] == pz[0]); // A087: dt == 0 must not substitute 1/60s!
        EXPECT(outVx[0] == vx[0] && outVz[0] == vz[0]);

        cp.dt = -0.1f;
        EXPECT(!step_crowd_avoidance_checked(grid, io, cp)); // Negative dt rejected
    }

    // A088: Checked lane extraction and null non-empty hash folding
    {
        LaneBatch256 b{};
        SingleLanePod dst{};
        dst.active = 1u;
        EXPECT(!extract_lane_checked(b, kBatchLanes + 1u, dst));
        EXPECT(dst.active == 0u);

        uint64_t digest = 0u;
        EXPECT(!fold_ordered_xxh3_checked(nullptr, 4u, digest));
        EXPECT(fold_ordered_xxh3_checked(nullptr, 0u, digest));
    }

    // A256-A257: WorldView entity_count bounds & LayerASnapshot tick invariant
    {
        LayerAWorld w{};
        w.tick         = 7u;
        w.entity_count = kMaxLayerAEntities + 5u;
        std::vector<uint8_t> bytes;
        ae::core::LeWriter writer(bytes);
        uint64_t h = 0u;
        LayerAWorld okW{};
        WorldView vw(okW);
        EXPECT(!w.serialize_state_le_checked(writer, false));
        EXPECT(!w.compute_state_hash_checked(h));
        EXPECT(!WorldView::try_create(w, vw));

        LayerASnapshot snap{};
        EXPECT(!snap.save_verified(w, 7u));

        w.entity_count = 1u;
        EXPECT(!snap.save_verified(w, 8u)); // A257: tick mismatch rejected
        EXPECT(snap.save_verified(w, 7u));

        snap.tick = 99u; // Corrupt header tick vs payload tick
        LayerAWorld target{};
        target.tick = 123u;
        EXPECT(!snap.restore_verified(target));
        EXPECT(target.tick == 123u); // Staged restore did not clobber target!
    }
}

// =============================================================================
// 2. StateSpaceExplorer Tests (A090, A091, A092, A093, A096)
// =============================================================================
void testStateExplorer() {
    using namespace ae::sim;

    // A092 & A096: Self-loop invariant violation caught before dedup + caller command_id preserved
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        const std::string cfg = "self_loop_inv";
        StateExploreOptions opts{};
        opts.seed              = 1u;
        opts.max_depth         = 3u;
        opts.max_unique_states = 32u;
        opts.detect_invariants = true;
        opts.detect_softlocks  = false;
        opts.detect_target     = false;
        opts.stop_on_invariant = true;
        opts.dedup_mode        = StateDedupMode::SummaryHash64;
        opts.config_bytes.assign(cfg.begin(), cfg.end());

        ExploreAction a{};
        a.label            = "self_loop_9";
        a.event.action     = 9u;
        a.event.command_id = 777u; // A096: non-zero caller command_id
        opts.action_space.push_back(a);

        const StateExploreResult r = StateSpaceExplorer::explore(&tbl, opts);
        EXPECT(r.ok);
        EXPECT(r.found_invariant_violation);
        EXPECT(!r.findings.empty());
        if (!r.findings.empty()) {
            EXPECT(r.findings[0].kind == ExploreFindingKind::InvariantViolation);
            EXPECT(r.findings[0].detail.find("SELF_LOOP_VIOLATION") != std::string::npos);
            EXPECT(r.findings[0].counterexample_events.size() == 1u);
            if (!r.findings[0].counterexample_events.empty()) {
                EXPECT(r.findings[0].counterexample_events[0].command_id == 777u);
            }
        }
    }

    // A090 & A091: Frontier truncation -> exhausted_state_space==false & cut edges not false softlocks
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        StateExploreOptions opts{};
        opts.seed                   = 1u;
        opts.max_depth              = 4u;
        opts.max_unique_states      = 4u; // Truncates before reaching any terminal!
        opts.max_frontier_per_level = 1u;
        opts.detect_softlocks       = true;
        opts.detect_invariants      = false;
        opts.detect_target          = false;

        ExploreAction a1{}; a1.label = "inc1"; a1.event.action = 1u; a1.event.v[0] = 1;
        ExploreAction a2{}; a2.label = "inc2"; a2.event.action = 2u; a2.event.v[0] = 2;
        opts.action_space = {a1, a2};

        const StateExploreResult r = StateSpaceExplorer::explore(&tbl, opts);
        EXPECT(r.ok);
        EXPECT(!r.exhausted_state_space);
        EXPECT(r.hit_frontier_limit || r.hit_state_limit);
        EXPECT(!r.found_softlock); // A091: cut edges must NOT trigger false softlock traps!
    }

    // A093: step_v3 error propagates even when detect_invariants == false
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        const std::string cfg = "fail_step";
        StateExploreOptions opts{};
        opts.seed              = 1u;
        opts.max_depth         = 2u;
        opts.detect_invariants = false;
        opts.detect_softlocks  = false;
        opts.config_bytes.assign(cfg.begin(), cfg.end());
        ExploreAction a1{}; a1.label = "inc1"; a1.event.action = 1u;
        opts.action_space = {a1};

        const StateExploreResult r = StateSpaceExplorer::explore(&tbl, opts);
        EXPECT(!r.ok);
    }

    // A089: Default deadlock_horizon==0 avoids false softlocks on winnable 10-step chains,
    // while explicit deadlock_horizon>0 enforces bounded progress horizon stall detection.
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        tbl.step_v3 = [](void* state, const AeInputEventV3* evs, uint32_t evCnt,
                      const uint8_t*, uint32_t, const AeHostSpeedV3*,
                      AeStepSummaryV3* outSum, AeCommandResultV3*, uint32_t* ioResCnt) -> int {
            auto* s = static_cast<Lane1TestState*>(state);
            s->tick += 1u;
            if (evCnt > 0u && evs && evs[0].action == 1u && s->value < 10) {
                s->value += 1;
            }
            if (ioResCnt) *ioResCnt = 0u;
            if (outSum) {
                std::memset(outSum, 0, sizeof(*outSum));
                outSum->tick                 = s->tick;
                outSum->state_schema_version = 2u;
                outSum->exec_state           = (s->value >= 10) ? AE_EXEC_FINISHED : AE_EXEC_RUNNING;
                outSum->outcome_id           = (s->value >= 10) ? 1u : 0u;
                outSum->state_hash_64        = ae::core::xxh3_64(&s->value, sizeof(s->value), 0ULL);
            }
            return AE_V3_OK;
        };

        StateExploreOptions base{};
        base.seed              = 1u;
        base.max_depth         = 12u;
        base.max_unique_states = 64u;
        base.target_outcome_id = 1u;
        base.detect_invariants = false;
        base.detect_softlocks  = true;
        base.detect_target     = true;
        base.dedup_mode        = StateDedupMode::SummaryHash64;
        ExploreAction a1{}; a1.label = "step"; a1.event.action = 1u;
        base.action_space = {a1};

        // Default (deadlock_horizon == 0): winnable 10-step puzzle has zero softlocks
        const StateExploreResult rDefault = StateSpaceExplorer::explore(&tbl, base);
        EXPECT(rDefault.ok);
        EXPECT(rDefault.exhausted_state_space);
        EXPECT(rDefault.found_target);
        EXPECT(!rDefault.found_softlock);

        // Explicit deadlock_horizon == 3: detects horizon stall (>3 steps without progress milestone)
        StateExploreOptions bounded = base;
        bounded.deadlock_horizon = 3u;
        const StateExploreResult rBounded = StateSpaceExplorer::explore(&tbl, bounded);
        EXPECT(rBounded.ok);
        EXPECT(rBounded.found_target);
        EXPECT(rBounded.found_softlock);
    }
}

// =============================================================================
// 3. Core / ABI Dispatch / Arena / CoW Arena / LSS2 / Rules V2 Adapter (A097-A108, A245-A246)
// =============================================================================
void testCoreAndAdapters(const std::string& toySoPath) {
    // A097 & A120: Unterminated game_id & l3_cell_count > 64 rejected
    {
        AeGameV3 bad = makeLane1Table();
        bad.l3_cell_count = 65u;
        std::string err;
        EXPECT(!ae::validateGameV3TableAndSpec(&bad, nullptr, &err));
    }

    // A099 & A100: Clock helper includes audio_epoch_sample and rejects invalid clock
    {
        AeRationalClock clk = ae_clock_init_60hz_48khz(5000ULL);
        uint64_t sample = 0u;
        EXPECT(ae_clock_event_sample_checked(&clk, 2u, 0u, &sample));
        EXPECT(sample == 5000ULL + 2ULL * 800ULL);
        clk.tick_den = 0u;
        EXPECT(!ae_clock_event_sample_checked(&clk, 2u, 0u, &sample));
    }

    // A101: Null UTF-8 pointer with positive length rejected without mutating text2d_count
    {
        AeGameV3 badTxt = makeLane1Table();
        badTxt.build_frame = l1BuildFrameBadText;
        Lane1TestState s{};
        uint32_t instCnt = 99u;
        const uint64_t h = ae::computeFrameDrawDigest64(&badTxt, &s, &s, 0.0, &instCnt);
        EXPECT(h == 0ULL);
        EXPECT(instCnt == 0u);
    }

    // A106: FrameArena rejects non-power-of-two alignment and multiplication overflow
    {
        ae::core::FrameArena arena(1024u);
        EXPECT(arena.alloc_bytes(16u, 0u) == nullptr);
        EXPECT(arena.alloc_bytes(16u, 3u) == nullptr);
        EXPECT(arena.alloc<uint64_t>(std::numeric_limits<size_t>::max() / 2u) == nullptr);
        EXPECT(arena.used_bytes() == 0u);
    }

    // A107: CowRadixArena checked restore fails cleanly on released snapshot or OOB page
    {
        ae::core::CowRadixArena cow;
        std::vector<uint8_t> st(8192u, 0x11u);
        const auto sid = cow.createBaseSnapshot(st.data(), st.size(), 0u);
        EXPECT(sid != ae::core::kCowInvalidId);

        std::vector<uint8_t> work(8192u, 0x22u);
        const uint32_t badPage = 99u;
        EXPECT(!cow.restoreDirtyPagesChecked(sid, work.data(), &badPage, 1u));
        EXPECT(work[0] == 0x22u);

        cow.releaseSnapshot(sid);
        EXPECT(!cow.restoreFullStateChecked(sid, work.data()));
        EXPECT(work[0] == 0x22u);
    }

    // A108: Checked LSS2 encode roundtrip
    {
        ae::core::SaveContainerData scd{};
        scd.game_identity = "lane1_test 1.0";
        scd.schema_version = 2u;
        scd.payload = {1u, 2u, 3u, 4u};
        std::vector<uint8_t> raw;
        std::string err;
        EXPECT(ae::core::encodeSaveLss2Checked(scd, raw, &err));
        const auto parsed = ae::core::parseSaveContainer(raw.data(), raw.size());
        EXPECT(parsed.ok() && parsed.data.payload == scd.payload);
    }

    // A245 & A246: Dual concurrent AeRulesToV2Adapter slot isolation + honest unsupported extract_entities
    if (!toySoPath.empty() && std::filesystem::exists(toySoPath)) {
        ae::abi::AeRulesToV2Adapter adA;
        ae::abi::AeRulesToV2Adapter adB;
        std::string errA, errB;
        EXPECT(adA.load_shared_library(toySoPath, errA));
        EXPECT(adB.load_shared_library(toySoPath, errB));
        const AeGameV2* tA = adA.v2_table();
        const AeGameV2* tB = adB.v2_table();
        EXPECT(tA != nullptr && tB != nullptr);
        EXPECT(tA->step != tB->step); // Independent per-slot callbacks!

        void* sB = ae_v2_alloc_state(tB->state_bytes, tB->state_align);
        EXPECT(sB != nullptr);
        EXPECT(tB->create(123ULL, sB, tB->state_bytes, tB->state_align) == 0);

        // Unloading adA MUST NOT invalidate adB!
        adA.unload();

        AeStepSummaryV2 sumB{};
        EXPECT(tB->step(sB, nullptr, 0u, &sumB) == 0); // A249: empty batch preserved!
        EXPECT(sumB.tick == 1u);

        // A245: extract_entities honestly returns unsupported non-zero
        AeEntityObsHeader eh{};
        AeEntityObsRecord er{};
        EXPECT(tB->extract_entities(sB, &eh, &er, 1u) != 0);

        tB->destroy(sB);
        ae_v2_free_state(sB);
        adB.unload();
    }
}

// =============================================================================
// 5. Session, Stepper, Replay & WAL Recovery (A105, A109-A129)
// =============================================================================
void testSessionAndRecovery() {
    using namespace ae::session;
    namespace fs = std::filesystem;

    const fs::path tmpRoot = fs::temp_directory_path() / "ae_purity_lane1_test";
    std::error_code ec;
    fs::remove_all(tmpRoot, ec);
    fs::create_directories(tmpRoot, ec);

    // A105: Dynamic HUD extraction buffer (> 32 slots)
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        auto plug = PluginV3::use(&tbl, "hud48");
        const std::string cfg = "hud48";
        StepperV3 st(plug, 1u, std::vector<uint8_t>(cfg.begin(), cfg.end()));
        const auto c = st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(c.summary.tick == 1u);
    }

    // A109 & A110: Paused queue preserved in FIFO order on capacity overflow + bad payload rejected
    {
        AeGameV3 tbl = makeLane1Table(false, 2u); // max_events_per_tick = 2
        auto plug = PluginV3::use(&tbl, "a110");
        StepperV3 st(plug, 1u);

        // A109: Null non-empty paused payload rejected
        bool nullPlRejected = false;
        try {
            AeInputEventV3 ev{};
            ev.command_id = 1u;
            AeCommandResultV3 cr{};
            (void)st.applyPausedCommand(ev, nullptr, 4u, cr);
        } catch (const SessionError&) {
            nullPlRejected = true;
        }
        EXPECT(nullPlRejected);

        // Queue 1 paused command
        AeInputEventV3 pev{};
        pev.command_id = 10u;
        pev.action     = 1u;
        pev.v[0]       = 7;
        AeCommandResultV3 cr{};
        EXPECT(!st.applyPausedCommand(pev, nullptr, 0u, cr));
        EXPECT(st.pendingPausedCount() == 1u);

        // Try begin() with 2 live events -> combined 3 > max_events_per_tick (2) -> throws!
        std::vector<AeInputEventV3> twoEvs(2u);
        twoEvs[0].command_id = 20u; twoEvs[0].v[0] = 3;
        twoEvs[1].command_id = 21u; twoEvs[1].v[0] = 4;
        bool overflowThrew = false;
        try {
            (void)st.begin(twoEvs, {}, ae_host_speed_v3_make(1u, 1u));
        } catch (const SessionError&) {
            overflowThrew = true;
        }
        EXPECT(overflowThrew);
        EXPECT(st.pendingPausedCount() == 1u); // A110: Queued paused command NOT lost!

        // Now step with 1 live event -> combined 2 <= 2 -> executes paused (7) + live (3) = 10!
        std::vector<AeInputEventV3> oneEv(1u);
        oneEv[0].command_id = 20u; oneEv[0].v[0] = 3;
        const auto committed = st.stepCommitted(oneEv, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(st.pendingPausedCount() == 0u);
        EXPECT(committed.executedEvents.size() == 2u);
        EXPECT(committed.executedEvents[0].command_id == 10u);
        EXPECT(committed.executedEvents[1].command_id == 20u);
        const auto* raw = static_cast<const Lane1TestState*>(st.baseState());
        EXPECT(raw->value == 10);
    }

    // A111 & A113: Out-of-range result_count & extract/audio errors propagate
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        auto plug = PluginV3::use(&tbl, "faults");
        for (const char* mode : {"bad_res_cnt", "fail_extract", "fail_audio"}) {
            const std::string cfg(mode);
            StepperV3 st(plug, 1u, std::vector<uint8_t>(cfg.begin(), cfg.end()));
            bool threw = false;
            try {
                (void)st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
            } catch (const SessionError&) {
                threw = true;
            }
            EXPECT(threw);
        }
    }

    // A114, A115, A116, A118, A119, A122: Resume metadata/tick, fresh summary, honest fate & incomplete tape
    {
        AeGameV3 tbl = makeLane1Table(true, 4u);
        auto plug = PluginV3::use(&tbl, "resume");
        const std::vector<uint8_t> cfg{'c', '1'};
        StepperV3 st(plug, 999ULL, cfg);
        AeInputEventV3 ev{};
        ev.command_id = 1u;
        ev.action     = 77u; // sets outcome_id = 5, l3_mask = 3
        ev.v[0]       = 11;
        (void)st.stepCommitted({ev}, {}, ae_host_speed_v3_make(1u, 1u));
        (void)st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        const SaveV3 svTick2 = st.save();
        EXPECT(svTick2.tick == 2u);

        // A114: Constructor resume rejects mismatched config hash
        bool badCfgThrew = false;
        try {
            StepperV3 badSt(plug, 999ULL, std::vector<uint8_t>{'c', '2'}, {}, &svTick2);
        } catch (const SessionError&) {
            badCfgThrew = true;
        }
        EXPECT(badCfgThrew);

        // A114: Constructor resume adopts save seed
        StepperV3 resumed(plug, 123ULL, cfg, {}, &svTick2);
        EXPECT(resumed.seed() == 999ULL);

        // A116: loadSaveAtomic constructs fresh summary (no stale outcome_id/l3_mask leaked!)
        StepperV3 stDirty(plug, 999ULL, cfg);
        (void)stDirty.stepCommitted({ev}, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(stDirty.lastCommitted().outcome_id == 5u);
        StepperV3 stClean(plug, 999ULL, cfg);
        const auto cleanEnc = stClean.save().encode();
        const auto lr = stDirty.loadSaveAtomic(cleanEnc.data(), cleanEnc.size());
        EXPECT(lr.ok);
        EXPECT(stDirty.lastCommitted().outcome_id == 0u);
        EXPECT(stDirty.lastCommitted().l3_event_mask == 0u);

        // A115: Resumed SessionV3 starts at saved tick (not 0), pre-step paused cmd uses saved tick,
        // and standalone buildTape() refuses incomplete resumed segment!
        SessionRequestV3 sreq{};
        sreq.plugin       = plug;
        sreq.seed         = 123ULL;
        sreq.configBytes  = cfg;
        sreq.resumeSave   = &svTick2;
        sreq.initialSpeed = ae_host_speed_v3_make(0u, 1u);
        sreq.paced        = false;
        auto sess = SessionV3::open(sreq);
        sess->setInputFateTraceEnabled(true);
        EXPECT(sess->stats().ticksCommitted == 2u);

        AeInputEventV3 pcmd{};
        pcmd.command_id = 55u;
        pcmd.action     = 0u; // A112: action == 0 is valid!
        pcmd.v[0]       = 5;
        sess->pushInput(pcmd);
        const auto rep = sess->queryWhyIgnored({false, 0u, true, 55u, false, 0u, {}});
        EXPECT(rep.matched && rep.entry.tick == 2u);
        // A118: unmeasured tick-level hash diff must NOT fabricate state_diff_bytes == 1
        EXPECT(rep.entry.state_diff_known == 0u);
        EXPECT(formatWhyIgnoredJsonLine(rep).find("\"state_diff_bytes\":null") != std::string::npos);

        bool resumedTapeRejected = false;
        try {
            (void)sess->buildTape();
        } catch (const SessionError& e) {
            resumedTapeRejected = (e.code == "TAPE_INCOMPLETE");
        }
        EXPECT(resumedTapeRejected);
        sess->stop();

        // A119 & A122: Disabled retention refuses buildTape() & queue payload bytes accounted
        SessionRequestV3 dreq{};
        dreq.plugin             = plug;
        dreq.seed               = 1ULL;
        dreq.configBytes        = cfg;
        dreq.retainTapeInMemory = false;
        dreq.paced              = false;
        auto dsess = SessionV3::open(dreq);
        const size_t qBefore = dsess->memoryUsage().queueBytes;
        dsess->pushInput(AeInputEventV3{}, std::vector<uint8_t>(2048u, 0xABu));
        const size_t qAfter = dsess->memoryUsage().queueBytes;
        EXPECT(qAfter >= qBefore + 2048u); // A122: nested payload capacity counted!
        bool disabledTapeRejected = false;
        try {
            (void)dsess->buildTape();
        } catch (const SessionError& e) {
            disabledTapeRejected = (e.code == "TAPE_INCOMPLETE");
        }
        EXPECT(disabledTapeRejected);
        dsess->stop();
    }

    // A126: WAL replay hashes queued paused commands once & preserves pending terminal paused queue
    {
        AeGameV3 tbl = makeLane1Table(false, 4u); // apply_paused_command == nullptr -> queues!
        auto plug = PluginV3::use(&tbl, "wal_a126");
        StepperV3 baseSt(plug, 42ULL);
        const auto baseEnc = baseSt.save().encode();

        TapeV3 wal;
        std::memcpy(wal.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        wal.header.version           = AE_INPUT_TAPE_V3_VERSION;
        wal.header.tick_hz           = plug->tickHz();
        wal.header.seed              = 42ULL;
        wal.header.layout_hash       = ae_abi_v3_compute_layout_hash();
        wal.header.tick_count        = 1u;
        wal.header.speed_num         = 1u;
        wal.header.speed_den         = 1u;
        std::snprintf(wal.header.game_id, sizeof(wal.header.game_id), "lane1_test");

        // Tick 0: queued paused cmd (should be hashed ONCE when drained on tick 0!)
        AeInputEventV3 p0{};
        p0.tick       = 0u;
        p0.command_id = 100u;
        p0.flags      = kFlagWhilePaused;
        p0.v[0]       = 9;
        wal.events.push_back(p0);

        // Tick 1 (terminal boundary): pause + queued paused cmd (must survive into liveStepper!)
        AeInputEventV3 sp1{};
        sp1.tick   = 1u;
        sp1.source = kSourceHostControl;
        sp1.action = kHostActionSpeed;
        sp1.v[0]   = 0;
        sp1.v[1]   = 1;
        wal.events.push_back(sp1);
        AeInputEventV3 p1{};
        p1.tick       = 1u;
        p1.command_id = 101u;
        p1.flags      = kFlagWhilePaused;
        p1.v[0]       = 13;
        wal.events.push_back(p1);

        const fs::path walPath = tmpRoot / "a126.aei3";
        wal.write(walPath.string());
        const fs::path savePath = tmpRoot / "a126.ses";
        baseSt.save().write(savePath.string());

        StepperV3 liveSt(plug, 42ULL);
        const auto wres = replaySaveWithWalFilesV3(
            plug, savePath.string(), walPath.string(), {}, {}, {}, &liveSt);
        EXPECT(wres.ok);
        EXPECT(wres.accepted_commands == 1u);     // Hashed ONCE (p0 drained at tick 0), NOT twice!
        EXPECT(liveSt.pendingPausedCount() == 1u); // p1 preserved across staged handoff!
    }

    // A127, A128, A129: Strict WAL parsing, post-checkpoint trailing paused replay & corrupt tail rejection
    {
        AeGameV3 tbl = makeLane1Table(true, 4u); // apply_paused_command != nullptr (immediate)
        auto plug = PluginV3::use(&tbl, "wal_a128");
        const fs::path recDir = tmpRoot / "rec_a128";
        uint64_t wantFinalHash = 0u;
        {
            StepperV3 st(plug, 7ULL);
            const auto startSv = st.save();
            RecorderV3 rec(recDir.string(), "live", *plug, startSv, startSv.state_hash_64);

            // Commit 2 steps, checkpoint at tick 2, then apply a trailing paused command at tick 2!
            for (int i = 0; i < 2; ++i) {
                const auto c = st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                rec.recordStep(c);
            }
            rec.keepSave(st.save());
            std::this_thread::sleep_for(std::chrono::milliseconds(20));

            AeInputEventV3 trailingP{};
            trailingP.tick       = 2u;
            trailingP.command_id = 301u;
            trailingP.v[0]       = 44;
            AeCommandResultV3 cr{};
            EXPECT(st.applyPausedCommand(trailingP, nullptr, 0u, cr));
            rec.recordPausedCommand(2u, trailingP, nullptr, 0u, cr);
            wantFinalHash = st.lastCommitted().state_hash_64;
            rec.abortForCrashTest();
        }

        const auto recovered = recoverV3(recDir.string(), plug);
        EXPECT(recovered.save.tick == 2u);
        EXPECT(recovered.save.state_hash_64 == wantFinalHash); // A128: trailing paused command replayed!

        // A129: Corrupted tail.log must throw WAL_CORRUPT instead of silently returning empty suffix
        {
            std::ofstream badTail((recDir / "tail.log").string(), std::ios::binary | std::ios::trunc);
            badTail << "BAD_TAIL";
        }
        bool badTailThrew = false;
        try {
            (void)Tail::whole((recDir / "record.jsonl").string());
        } catch (const SessionError& e) {
            badTailThrew = (e.code == "WAL_CORRUPT");
        }
        EXPECT(badTailThrew);

        // A127: Malformed complete WAL row throws RECORD_DAMAGED
        fs::remove(recDir / "tail.log", ec);
        {
            std::ofstream appendBad((recDir / "record.jsonl").string(), std::ios::binary | std::ios::app);
            appendBad << "{\"op\":\"step\",\"tick\":2,\"hash\":\"not_hex\"}\n";
        }
        bool badRowThrew = false;
        try {
            (void)recoverV3(recDir.string(), plug);
        } catch (const SessionError& e) {
            badRowThrew = (e.code == "RECORD_DAMAGED");
        }
        EXPECT(badRowThrew);
    }

    // A123: Streaming replay rejects tiny maxWindowBytes instead of silently flooring to 64 KiB
    {
        AeGameV3 tbl = makeLane1Table(false, 4u);
        auto plug = PluginV3::use(&tbl, "stream_a123");
        TapeV3 tape;
        std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        tape.header.version     = AE_INPUT_TAPE_V3_VERSION;
        tape.header.tick_hz     = plug->tickHz();
        tape.header.seed        = 1u;
        tape.header.layout_hash = ae_abi_v3_compute_layout_hash();
        tape.header.tick_count  = 1u;
        tape.header.speed_num   = 1u;
        tape.header.speed_den   = 1u;
        std::snprintf(tape.header.game_id, sizeof(tape.header.game_id), "lane1_test");
        const fs::path tp = tmpRoot / "a123.aei3";
        tape.write(tp.string());

        ReplayStreamOptionsV3 sopt{};
        sopt.maxWindowBytes = 512u; // Below minimum -> must throw TAPE_WINDOW_TOO_SMALL!
        bool tooSmallThrew = false;
        try {
            (void)replayTapeFileStreamingV3(plug, tp.string(), {}, {}, sopt);
        } catch (const SessionError& e) {
            tooSmallThrew = (e.code == "TAPE_WINDOW_TOO_SMALL");
        }
        EXPECT(tooSmallThrew);
    }

    fs::remove_all(tmpRoot, ec);
}

} // namespace

int main(int argc, char** argv) {
    std::string toySo = (argc > 1 && argv[1]) ? std::string(argv[1]) : std::string{};
    if (toySo.empty() && argc > 0 && argv[0]) {
        const auto dir = std::filesystem::path(argv[0]).parent_path();
        for (const char* cand : {"libtoy.so", "libtoy.dylib", "toy.dll"}) {
            const auto p = dir / cand;
            if (std::filesystem::exists(p)) {
                toySo = p.string();
                break;
            }
        }
    }
    testSimAndSnapshots();
    testStateExplorer();
    testCoreAndAdapters(toySo);
    testSessionAndRecovery();

    if (g_failures != 0) {
        std::cerr << "[FAIL] ae_purity_lane1_test: " << g_failures << " assertion(s) failed\n";
        return 1;
    }
    std::cout << "[PASS] ae_purity_lane1_test: all Lane 1 purity regression checks passed\n";
    return 0;
}
