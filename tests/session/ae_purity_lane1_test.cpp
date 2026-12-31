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

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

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

    // A108: Checked LSS2 encode roundtrip + v2 vs v3 wire format evolution
    {
        ae::core::SaveContainerData scd{};
        scd.game_identity = "lane1_test 1.0";
        scd.schema_version = 2u;
        scd.payload = {1u, 2u, 3u, 4u};
        std::vector<uint8_t> raw;
        std::string err;
        EXPECT(ae::core::encodeSaveLss2Checked(scd, raw, &err));
        EXPECT(raw.size() >= ae::core::kSaveLss2Header);
        // Unbound AE_EXEC_RUNNING saves MUST emit LSS2 format_version == 2 with flags == 0
        EXPECT(ae::core::detail::getLeU32(raw.data() + 4) == ae::core::kSaveLss2Version);
        EXPECT(ae::core::detail::getLeU32(raw.data() + 76) == 0u);
        const auto parsed = ae::core::parseSaveContainer(raw.data(), raw.size());
        EXPECT(parsed.ok() && parsed.data.payload == scd.payload &&
               parsed.data.exec_state == 0u && parsed.data.host_checkpoint_binding_hash == 0ULL);

        // Finished saves MUST emit format_version == 3 with ExecFinished flag and roundtrip cleanly
        ae::core::SaveContainerData finScd = scd;
        finScd.exec_state = 2u;
        std::vector<uint8_t> rawFin;
        EXPECT(ae::core::encodeSaveLss2Checked(finScd, rawFin, &err));
        EXPECT(ae::core::detail::getLeU32(rawFin.data() + 4) == ae::core::kSaveLss2VersionV3);
        EXPECT(ae::core::detail::getLeU32(rawFin.data() + 76) == ae::core::kSaveLss2FlagExecFinished);
        const auto parsedFin = ae::core::parseSaveContainer(rawFin.data(), rawFin.size());
        EXPECT(parsedFin.ok() && parsedFin.data.exec_state == 2u);

        // Companion-bound saves MUST emit format_version == 3 with HostCheckpoint flag and roundtrip cleanly
        ae::core::SaveContainerData boundScd = scd;
        boundScd.host_checkpoint_binding_hash = 0x123456789ABCDEF0ULL;
        std::vector<uint8_t> rawBound;
        EXPECT(ae::core::encodeSaveLss2Checked(boundScd, rawBound, &err));
        EXPECT(ae::core::detail::getLeU32(rawBound.data() + 4) == ae::core::kSaveLss2VersionV3);
        EXPECT(ae::core::detail::getLeU32(rawBound.data() + 76) == ae::core::kSaveLss2FlagHostCheckpoint);
        const auto parsedBound = ae::core::parseSaveContainer(rawBound.data(), rawBound.size());
        EXPECT(parsedBound.ok() &&
               parsedBound.data.host_checkpoint_binding_hash == 0x123456789ABCDEF0ULL);

        // Forged format_version == 2 with non-zero flags MUST fail closed with UnsupportedFormat
        std::vector<uint8_t> forgedV2 = rawFin;
        forgedV2[4] = 2u;
        forgedV2[5] = 0u;
        forgedV2[6] = 0u;
        forgedV2[7] = 0u;
        const auto parsedForged = ae::core::parseSaveContainer(forgedV2.data(), forgedV2.size());
        EXPECT(!parsedForged.ok() && parsedForged.error == ae::core::SaveParseError::UnsupportedFormat);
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

#if defined(__linux__) || defined(__APPLE__)
std::string findCoreIncludeDir(const char* argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto checkRoot = [&](const fs::path& root) -> std::string {
        fs::path cand = root / "engine" / "modules" / "core" / "include";
        if (fs::exists(cand / "ae" / "abi_v3.h", ec)) {
            return cand.string();
        }
        return {};
    };
    auto checkCache = [&](const fs::path& buildDir) -> std::string {
        std::ifstream ifs(buildDir / "CMakeCache.txt");
        if (!ifs) return {};
        std::string line;
        const std::string key = "CMAKE_HOME_DIRECTORY:INTERNAL=";
        while (std::getline(ifs, line)) {
            if (line.rfind(key, 0) == 0) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const std::string found = checkRoot(fs::path(line.substr(key.size())));
                if (!found.empty()) return found;
            }
        }
        return {};
    };
    std::vector<fs::path> starts = {fs::path(__FILE__), fs::current_path(ec)};
    if (argv0 && *argv0) {
        starts.push_back(fs::absolute(fs::path(argv0), ec).parent_path());
    }
    for (fs::path cur : starts) {
        for (int i = 0; i < 8; ++i) {
            if (const auto s = checkRoot(cur); !s.empty()) return s;
            if (const auto s = checkRoot(cur / "src"); !s.empty()) return s;
            if (const auto s = checkCache(cur); !s.empty()) return s;
            if (!cur.has_parent_path() || cur == cur.parent_path()) break;
            cur = cur.parent_path();
        }
    }
    return {};
}

bool runCompilerCmd(const std::vector<std::string>& args, std::string& outLog) {
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) return false;
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1u);
        for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    char buf[2048];
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        outLog.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

bool compileTempPluginSo(const std::filesystem::path& srcPath,
                         const std::filesystem::path& soPath,
                         const std::string& coreIncludeDir,
                         std::string& errLog) {
    std::vector<std::string> compilers;
#if defined(__clang__)
    compilers = {"clang++-18", "clang++", "c++"};
#else
    compilers = {"g++-13", "g++", "c++"};
#endif
    for (const auto& cxx : compilers) {
        std::vector<std::string> cmd = {
            cxx, "-std=c++23", "-shared", "-fPIC", "-O2",
            "-I" + coreIncludeDir,
            srcPath.string(),
            "-o", soPath.string()
        };
#if defined(__SANITIZE_THREAD__)
        cmd.push_back("-fsanitize=thread");
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
        cmd.push_back("-fsanitize=thread");
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
        cmd.push_back("-fsanitize=address");
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
        cmd.push_back("-fsanitize=address");
#endif
#endif
        std::string log;
        if (runCompilerCmd(cmd, log)) {
            return true;
        }
        errLog += "[" + cxx + "] " + log + "\n";
    }
    return false;
}
#endif

// Fault-injectable & finishable in-process ABI v3 plugin for fencing, queue, and replay planner tests
struct alignas(64) FenceTestState {
    uint64_t tick       = 0u;
    uint64_t seed       = 0u;
    int32_t  score      = 0;
    uint32_t cmd_count  = 0u;
    uint8_t  finished   = 0u;
    uint8_t  _pad[3]{};
};

void ftGetSpec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->state_schema_version = 2u;
    out->default_seed         = 1u;
    out->state_bytes          = sizeof(FenceTestState);
    out->state_align          = alignof(FenceTestState);
    out->max_entities         = 4u;
    out->max_hud_slots        = 8u;
    out->max_events_per_tick  = 8u;
    out->render_width         = 320u;
    out->render_height        = 240u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "fence_planner_test");
    std::snprintf(out->version, sizeof(out->version), "1.0");
}

static std::atomic<uint64_t> g_ftCreateCount{0u};

int ftCreate(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* buf) {
    g_ftCreateCount.fetch_add(1u, std::memory_order_relaxed);
    auto* s = static_cast<FenceTestState*>(buf);
    *s = FenceTestState{};
    s->seed = seed;
    return AE_V3_OK;
}

void ftDestroy(void*) {}

int ftStep(void* state, const AeInputEventV3* evs, uint32_t evCnt,
           const uint8_t* payload, uint32_t payloadLen,
           const AeHostSpeedV3* spd, AeStepSummaryV3* outSum,
           AeCommandResultV3* outRes, uint32_t* ioResCnt) {
    auto* s = static_cast<FenceTestState*>(state);
    // Simulate a plugin that mutates state BEFORE failing on action 99!
    for (uint32_t i = 0u; i < evCnt; ++i) {
        if (evs[i].action == 99u) {
            s->tick  += 1u;
            s->score  = 777777;
            return AE_V3_ERR_CORRUPT_STATE;
        }
    }
    s->tick += 1u;
    bool hitFinish = false;
    for (uint32_t i = 0u; i < evCnt; ++i) {
        s->score += evs[i].v[0];
        s->cmd_count += 1u;
        if (evs[i].payload_len > 0u && payload &&
            evs[i].payload_offset <= payloadLen &&
            evs[i].payload_len <= payloadLen - evs[i].payload_offset) {
            s->score += static_cast<int32_t>(payload[evs[i].payload_offset]);
        }
        if (evs[i].action == 88u) {
            s->finished = 1u;
            hitFinish = true;
        }
        if (outRes && ioResCnt && i < *ioResCnt) {
            std::memset(&outRes[i], 0, sizeof(outRes[i]));
            outRes[i].command_id = evs[i].command_id;
            outRes[i].status     = AE_CMD_ACCEPTED;
        }
    }
    if (ioResCnt) *ioResCnt = evCnt;
    if (outSum) {
        std::memset(outSum, 0, sizeof(*outSum));
        outSum->tick                 = s->tick;
        outSum->elapsed_ms           = static_cast<int32_t>(s->tick * 16u);
        outSum->state_schema_version = 2u;
        outSum->exec_state           = (hitFinish || s->finished) ? AE_EXEC_FINISHED : AE_EXEC_RUNNING;
        outSum->outcome_id           = (hitFinish || s->finished) ? 1u : 0u;
        outSum->speed_num            = spd ? spd->speed_num : 1u;
        outSum->speed_den            = (spd && spd->speed_den) ? spd->speed_den : 1u;
        outSum->command_result_count = ioResCnt ? *ioResCnt : 0u;
        outSum->state_hash_64        = ae::core::xxh3_64(s, sizeof(*s), 0ULL);
    }
    return AE_V3_OK;
}

int ftSave(const void* state, uint8_t* dst, uint32_t cap, uint32_t* outLen) {
    if (!outLen) return AE_V3_ERR_INVALID_ARG;
    *outLen = sizeof(FenceTestState);
    if (!dst || cap < sizeof(FenceTestState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(FenceTestState));
    return AE_V3_OK;
}

int ftLoad(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(FenceTestState)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state, src, sizeof(FenceTestState));
    return AE_V3_OK;
}

int ftExtractEntities(const void* state, AeEntityObsHeader* hdr,
                      AeEntityObsRecord* recs, uint32_t cap) {
    if (!state || !hdr || !recs || cap < 1u) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const FenceTestState*>(state);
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
    recs[0].pos_um[0] = static_cast<int64_t>(s->score) * 1000LL;
    return AE_V3_OK;
}

int ftBuildFrame(const void* curr, const void* prev, double,
                 const AeFrameRecorderV3* rec, void* recCtx) {
    if (!curr || !prev || !rec || !rec->push_2d_rect) return AE_V3_ERR_INVALID_ARG;
    const auto* c = static_cast<const FenceTestState*>(curr);
    const auto* p = static_cast<const FenceTestState*>(prev);
    AeFrame2DRectV3 r{};
    r.x = static_cast<float>(c->score);
    r.y = static_cast<float>(p->score);
    r.w = static_cast<float>(c->tick);
    r.h = static_cast<float>(p->tick);
    return rec->push_2d_rect(recCtx, &r);
}

int ftExtractStepEvents(const void*,
                        AeHudSlotV2*, uint32_t* ioHud,
                        AeContactEventV2*, uint32_t* ioCon,
                        AeAudioEventV3*, uint32_t* ioAud) {
    if (ioHud) *ioHud = 0u;
    if (ioCon) *ioCon = 0u;
    if (ioAud) *ioAud = 0u;
    return AE_V3_OK;
}

int ftSynthAudio(const void*, uint64_t, uint32_t frames, uint32_t, float* outPcm) {
    if (outPcm && frames > 0u) {
        std::memset(outPcm, 0, static_cast<size_t>(frames) * 2u * sizeof(float));
    }
    return AE_V3_OK;
}

const char* ftGetOutcomeName(uint32_t id) {
    return (id == 1u) ? "FINISHED" : "NONE";
}

AeGameV3 makeFencePluginTable() {
    AeGameV3 g{};
    g.abi_version          = AE_ABI_VERSION_3;
    g.struct_size          = sizeof(AeGameV3);
    g.layout_hash          = ae_abi_v3_compute_layout_hash();
    g.state_schema_version = 2u;
    g.state_bytes          = sizeof(FenceTestState);
    g.state_align          = alignof(FenceTestState);
    g.max_entities         = 4u;
    g.max_events_per_tick  = 8u;
    g.l3_cell_count        = 1u;
    g.get_spec             = ftGetSpec;
    g.create_v3            = ftCreate;
    g.destroy              = ftDestroy;
    g.step_v3              = ftStep;
    g.save_state           = ftSave;
    g.load_state           = ftLoad;
    g.extract_entities     = ftExtractEntities;
    g.extract_step_events  = ftExtractStepEvents;
    g.synth_audio_block    = ftSynthAudio;
    g.build_frame          = ftBuildFrame;
    g.get_outcome_name     = ftGetOutcomeName;
    g.apply_paused_command = nullptr; // Queues paused commands in host queue
    return g;
}

struct CaptureRectCtx {
    int   count = 0;
    float lastX = 0.0f;
    float lastY = 0.0f;
    float lastW = 0.0f;
    float lastH = 0.0f;
};

int capturePushRect(void* ctx, const AeFrame2DRectV3* r) {
    auto* c = static_cast<CaptureRectCtx*>(ctx);
    if (!c || !r) return AE_V3_ERR_INVALID_ARG;
    c->count += 1;
    c->lastX = r->x;
    c->lastY = r->y;
    c->lastW = r->w;
    c->lastH = r->h;
    return AE_V3_OK;
}

void testSessionFencingQueueReloadAndPlanner(const char* argv0) {
    using namespace ae::session;
    namespace fs = std::filesystem;

    const fs::path tmpRoot =
        fs::temp_directory_path() /
        ("ae_session_v031_reg_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmpRoot, ec);

    AeGameV3 ftTbl = makeFencePluginTable();
    auto ftPlug = PluginV3::use(&ftTbl, "fence_planner_test");
    auto replayBytes = [&](const std::vector<uint8_t>& sv,
                           const std::vector<uint8_t>& wl,
                           const SaveWalReplayOptions& opts = {},
                           StepperV3* live = nullptr) -> SaveWalReplayResult {
        return replaySaveWithWalBytesV3(ftPlug, sv.data(), sv.size(), wl.data(), wl.size(), {}, {}, opts, live);
    };
    auto encodeTape = [&](const TapeV3& t, const std::string& name) -> std::vector<uint8_t> {
        const fs::path p = tmpRoot / name;
        t.write(p.string());
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        const std::streamsize sz = ifs.tellg();
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        if (sz > 0) ifs.read(reinterpret_cast<char*>(buf.data()), sz);
        return buf;
    };

    // -------------------------------------------------------------------------
    // 1. In-Place Step Failure State Fencing (0-reader poison + 1-reader atomic)
    // -------------------------------------------------------------------------
    {
        StepperV3 st(ftPlug, 101ULL);
        AeInputEventV3 e0{};
        e0.tick = 0u; e0.command_id = 1u; e0.v[0] = 10;
        st.stepCommitted({e0}, {}, ae_host_speed_v3_make(1u, 1u));
        AeInputEventV3 e1{};
        e1.tick = 1u; e1.command_id = 2u; e1.v[0] = 20;
        st.stepCommitted({e1}, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(st.stateCopyCount() == 0u); // Zero-copy headless fast path preserved
        const SaveV3 goodSave = st.save();
        const auto goodEncoded = goodSave.encode();
        EXPECT(goodSave.tick == 2u);

        // Trigger mutating failure in-place (0 active snapshot readers)
        AeInputEventV3 badEv{};
        badEv.tick = 2u; badEv.command_id = 3u; badEv.action = 99u;
        bool stepFailed = false;
        try {
            (void)st.stepCommitted({badEv}, {}, ae_host_speed_v3_make(1u, 1u));
        } catch (const SessionError& e) {
            stepFailed = (e.code == "RULES_FAILED");
        }
        EXPECT(stepFailed);
        EXPECT(st.isStatePoisoned());
        EXPECT(!st.statePoisonReason().empty());

        auto expectPoisoned = [&](auto&& fn) {
            bool caught = false;
            try {
                fn();
            } catch (const SessionError& e) {
                caught = (e.code == "STATE_POISONED");
            }
            EXPECT(caught);
        };
        expectPoisoned([&] { (void)st.save(); });
        expectPoisoned([&] { (void)st.saveFromSnapshot(); });
        expectPoisoned([&] { (void)st.saveHostCheckpoint(); });
        expectPoisoned([&] { (void)st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u)); });
        expectPoisoned([&] { (void)st.begin({}, {}, ae_host_speed_v3_make(1u, 1u)); });
        expectPoisoned([&] {
            AeCommandResultV3 cr{};
            AeInputEventV3 pe{};
            pe.command_id = 4u; pe.v[0] = 1;
            (void)st.applyPausedCommand(pe, nullptr, 0u, cr);
        });
        EXPECT(st.acquireCommittedSnapshot() == nullptr);
        AeFrameRecorderV3 rec{};
        rec.push_2d_rect = capturePushRect;
        CaptureRectCtx rctx{};
        EXPECT(st.buildFrame(0.5, &rec, &rctx) == AE_V3_ERR_CORRUPT_STATE);
        AeEntityObsHeader eh{};
        std::vector<AeEntityObsRecord> erecs;
        EXPECT(st.extractEntities(eh, erecs) == AE_V3_ERR_CORRUPT_STATE);
        const auto hrPoison = st.hotReload((tmpRoot / "unused.so").string());
        EXPECT(!hrPoison.ok && hrPoison.error_code == "STATE_POISONED");

        // Atomic recovery from valid save clears poison and restores exact committed state
        const auto restored = st.loadSaveAtomic(goodEncoded.data(), goodEncoded.size(), "good.lss2");
        EXPECT(restored.ok);
        EXPECT(!st.isStatePoisoned());
        EXPECT(st.lastCommitted().tick == 2u);
        EXPECT(st.save().state_hash_64 == goodSave.state_hash_64);
        const auto cAfter = st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(cAfter.summary.tick == 3u);

        // With an active snapshot reader, failed step uses candidate slot: prior committed state stays untouched & unpoisoned
        const auto snapHeld = st.acquireCommittedSnapshot();
        EXPECT(snapHeld != nullptr);
        const uint64_t hashBeforeFail = st.save().state_hash_64;
        bool readerStepFailed = false;
        try {
            (void)st.stepCommitted({badEv}, {}, ae_host_speed_v3_make(1u, 1u));
        } catch (const SessionError& e) {
            readerStepFailed = (e.code == "RULES_FAILED");
        }
        EXPECT(readerStepFailed);
        EXPECT(!st.isStatePoisoned());
        EXPECT(st.lastCommitted().tick == 3u);
        EXPECT(st.save().state_hash_64 == hashBeforeFail);
        EXPECT(snapHeld->committed_tick == 3u);
        EXPECT(snapHeld->state_hash_64 == hashBeforeFail);
        const auto c4 = st.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(c4.summary.tick == 4u);
    }

    // -------------------------------------------------------------------------
    // 2. Paused Pending Input Queue Save Integrity (Refuse LSS2 + HostCheckpointV3)
    // -------------------------------------------------------------------------
    {
        StepperV3 liveSt(ftPlug, 202ULL);
        liveSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        liveSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));

        AeInputEventV3 pq1{};
        pq1.tick = 2u; pq1.command_id = 501u; pq1.v[0] = 17;
        const uint8_t p1Bytes[1] = {5u};
        AeCommandResultV3 cr1{};
        EXPECT(!liveSt.applyPausedCommand(pq1, p1Bytes, 1u, cr1)); // false = queued for resume tick
        EXPECT(cr1.status == AE_CMD_ACCEPTED);

        AeInputEventV3 pq2{};
        pq2.tick = 2u; pq2.command_id = 502u; pq2.v[0] = 29;
        const uint8_t p2Bytes[1] = {11u};
        AeCommandResultV3 cr2{};
        EXPECT(!liveSt.applyPausedCommand(pq2, p2Bytes, 1u, cr2)); // false = queued for resume tick
        EXPECT(cr2.status == AE_CMD_ACCEPTED);
        EXPECT(liveSt.pendingPausedCount() == 2u);

        // Standalone save & saveFromSnapshot MUST refuse with SAVE_PENDING_QUEUE_NONEMPTY
        bool saveRefused = false;
        try { (void)liveSt.save(); } catch (const SessionError& e) {
            saveRefused = (e.code == "SAVE_PENDING_QUEUE_NONEMPTY");
        }
        EXPECT(saveRefused);
        bool snapSaveRefused = false;
        try { (void)liveSt.saveFromSnapshot(); } catch (const SessionError& e) {
            snapSaveRefused = (e.code == "SAVE_PENDING_QUEUE_NONEMPTY");
        }
        EXPECT(snapSaveRefused);

        // Write companion host checkpoint to disk and resume in a fresh StepperV3
        const fs::path cpSavePath = tmpRoot / "paused_queue.lss2";
        const fs::path cpSidecarPath = HostCheckpointV3::defaultCompanionPath(cpSavePath.string());
        const HostCheckpointV3 cpOut = liveSt.saveHostCheckpoint();
        EXPECT(cpOut.pending_paused.size() == 2u);
        cpOut.write(cpSavePath.string());
        EXPECT(fs::exists(cpSavePath));
        EXPECT(fs::exists(cpSidecarPath));

        // Bound LSS2 saves MUST fail closed on standalone loaders (loadSaveFileAtomic, loadSaveAtomic,
        // resume constructor, WAL replay) — even when .hostcp is absent — and only load via HostCheckpointV3!
        {
            StepperV3 rejectSt(ftPlug, 202ULL);
            const auto rFile = rejectSt.loadSaveFileAtomic(cpSavePath.string());
            EXPECT(!rFile.ok && rFile.error_code == SaveLoadErrorCode::HostCheckpointRequired);

            const fs::path orphanLss2 = tmpRoot / "paused_queue_orphan.lss2";
            fs::copy_file(cpSavePath, orphanLss2, fs::copy_options::overwrite_existing);
            const auto rOrphan = rejectSt.loadSaveFileAtomic(orphanLss2.string());
            EXPECT(!rOrphan.ok && rOrphan.error_code == SaveLoadErrorCode::HostCheckpointRequired);

            const SaveV3 parsedBound = SaveV3::read(cpSavePath.string());
            EXPECT(parsedBound.host_checkpoint_binding_hash != 0ULL);
            const auto boundBytes = parsedBound.encode();
            const auto rMem = rejectSt.loadSaveAtomic(boundBytes.data(), boundBytes.size(), "bound_mem");
            EXPECT(!rMem.ok && rMem.error_code == SaveLoadErrorCode::HostCheckpointRequired);

            bool ctorRejected = false;
            try {
                StepperV3 ctorSt(ftPlug, 202ULL, {}, {}, &parsedBound);
                (void)ctorSt;
            } catch (const SessionError& e) {
                ctorRejected = (e.code == "CHECKPOINT_REQUIRED");
            }
            EXPECT(ctorRejected);

            TapeV3 emptyWal{};
            std::memcpy(emptyWal.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            emptyWal.header.version     = AE_INPUT_TAPE_V3_VERSION;
            emptyWal.header.tick_hz     = ftPlug->tickHz();
            emptyWal.header.seed        = 202ULL;
            emptyWal.header.layout_hash = ae_abi_v3_compute_layout_hash();
            emptyWal.header.tick_count  = 1u;
            emptyWal.header.speed_num   = 1u;
            emptyWal.header.speed_den   = 1u;
            std::snprintf(emptyWal.header.game_id, sizeof(emptyWal.header.game_id), "%.*s",
                          static_cast<int>(sizeof(emptyWal.header.game_id) - 1), ftPlug->spec().game_id);
            const fs::path emptyWalPath = tmpRoot / "bound_reject_wal.aei3";
            emptyWal.write(emptyWalPath.string());
            const auto walReject = replaySaveWithWalFilesV3(
                ftPlug, cpSavePath.string(), emptyWalPath.string());
            EXPECT(!walReject.ok && walReject.error_code == "CHECKPOINT_REQUIRED");
        }

        // Snapshot consumer active across queued paused command -> stepCommitted / begin+commit / SessionV3::save:
        // publishCommittedSnapshot MUST observe cleared queue (pending_paused_count == 0) so saveFromSnapshot succeeds!
        {
            StepperV3 snapSt1(ftPlug, 205ULL);
            EXPECT(snapSt1.acquireCommittedSnapshot() != nullptr);
            AeCommandResultV3 qRes{};
            EXPECT(!snapSt1.applyPausedCommand(pq1, p1Bytes, 1u, qRes));
            EXPECT(snapSt1.pendingPausedCount() == 1u);
            (void)snapSt1.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(snapSt1.pendingPausedCount() == 0u);
            const SaveV3 s1 = snapSt1.saveFromSnapshot();
            EXPECT(s1.tick == 1u);

            StepperV3 snapSt2(ftPlug, 206ULL);
            EXPECT(snapSt2.acquireCommittedSnapshot() != nullptr);
            EXPECT(!snapSt2.applyPausedCommand(pq1, p1Bytes, 1u, qRes));
            EXPECT(snapSt2.pendingPausedCount() == 1u);
            (void)snapSt2.begin({}, {}, ae_host_speed_v3_make(1u, 1u));
            (void)snapSt2.commit();
            EXPECT(snapSt2.pendingPausedCount() == 0u);
            const SaveV3 s2 = snapSt2.saveFromSnapshot();
            EXPECT(s2.tick == 1u);

            SessionRequestV3 sreq{};
            sreq.plugin       = ftPlug;
            sreq.seed         = 207ULL;
            sreq.paced        = false;
            sreq.maxSteps     = 1u;
            sreq.initialSpeed = ae_host_speed_v3_make(0u, 1u);
            auto sess = SessionV3::open(sreq);
            EXPECT(sess->acquireCommittedSnapshot() != nullptr);
            sess->start();
            (void)sess->pushInput(pq1, std::vector<uint8_t>(p1Bytes, p1Bytes + 1));
            const fs::path refusedPath = tmpRoot / "sess_refused.lss2";
            bool refused = false;
            try { sess->save(refusedPath.string()); } catch (const SessionError& e) {
                refused = (e.code == "SAVE_PENDING_QUEUE_NONEMPTY");
            }
            EXPECT(refused);
            sess->setSpeed(1u, 1u);
            EXPECT(sess->wait(5000.0));
            const fs::path okPath = tmpRoot / "sess_resumed_ok.lss2";
            sess->save(okPath.string());
            EXPECT(fs::exists(okPath));
            sess->stop();
        }

        // Standalone save()/loadSaveAtomic() and resume constructor MUST persist AE_EXEC_FINISHED!
        {
            StepperV3 finSt(ftPlug, 208ULL);
            AeInputEventV3 finEv{};
            finEv.tick = 0u; finEv.command_id = 88u; finEv.action = 88u;
            const auto finStep = finSt.stepCommitted({finEv}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(finStep.summary.exec_state == AE_EXEC_FINISHED);
            const SaveV3 finSave = finSt.save();
            EXPECT(finSave.exec_state == AE_EXEC_FINISHED);
            const auto finEnc = finSave.encode();

            StepperV3 loadedFin(ftPlug, 208ULL);
            const auto lr = loadedFin.loadSaveAtomic(finEnc.data(), finEnc.size(), "fin_standalone");
            EXPECT(lr.ok && loadedFin.lastCommitted().exec_state == AE_EXEC_FINISHED);
            AeInputEventV3 nextEv{};
            nextEv.tick = 1u; nextEv.command_id = 89u; nextEv.action = 1u; nextEv.v[0] = 7;
            bool loadedRejected = false;
            try {
                (void)loadedFin.stepCommitted({nextEv}, {}, ae_host_speed_v3_make(1u, 1u));
            } catch (const SessionError& e) {
                loadedRejected = (e.code == "INPUT_AFTER_FINISH");
            }
            EXPECT(loadedRejected);

            StepperV3 ctorFin(ftPlug, 208ULL, {}, {}, &finSave);
            EXPECT(ctorFin.lastCommitted().exec_state == AE_EXEC_FINISHED);
            bool ctorRejected = false;
            try {
                (void)ctorFin.stepCommitted({nextEv}, {}, ae_host_speed_v3_make(1u, 1u));
            } catch (const SessionError& e) {
                ctorRejected = (e.code == "INPUT_AFTER_FINISH");
            }
            EXPECT(ctorRejected);
        }

        // TSan concurrent pendingInputCount() polling across paced 0/1 -> pushInput -> setSpeed(1,1) (no race, never > 1)
        {
            SessionRequestV3 preq{};
            preq.plugin       = ftPlug;
            preq.seed         = 209ULL;
            preq.paced        = true;
            preq.lateMs       = 4.0;
            preq.maxSteps     = 2u;
            preq.initialSpeed = ae_host_speed_v3_make(0u, 1u);
            auto psess = SessionV3::open(preq);
            psess->start();
            (void)psess->pushInput(pq1, std::vector<uint8_t>(p1Bytes, p1Bytes + 1));
            EXPECT(psess->pendingInputCount() == 1u);
            std::atomic<bool> stopPoll{false};
            std::atomic<size_t> maxSeen{0u};
            std::thread poller([&]() {
                while (!stopPoll.load(std::memory_order_acquire)) {
                    const size_t n = psess->pendingInputCount();
                    size_t prev = maxSeen.load(std::memory_order_relaxed);
                    while (n > prev && !maxSeen.compare_exchange_weak(prev, n, std::memory_order_relaxed)) {}
                }
            });
            psess->setSpeed(1u, 1u);
            EXPECT(psess->wait(5000.0));
            stopPoll.store(true, std::memory_order_release);
            poller.join();
            EXPECT(maxSeen.load() <= 1u);
            EXPECT(psess->pendingInputCount() == 0u);
            psess->stop();
        }

        const HostCheckpointV3 cpIn = HostCheckpointV3::read(cpSavePath.string());
        EXPECT(cpIn.pending_paused.size() == 2u);
        StepperV3 diskSt(ftPlug, 202ULL);
        const auto loadCpRes = diskSt.loadHostCheckpointAtomic(cpIn);
        EXPECT(loadCpRes.ok);
        EXPECT(diskSt.pendingPausedCount() == 2u);

        // Resume both steppers and verify 0-bit parity across the disk checkpoint boundary
        const auto liveNext = liveSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        const auto diskNext = diskSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
        EXPECT(liveNext.summary.tick == 3u && diskNext.summary.tick == 3u);
        EXPECT(liveNext.summary.state_hash_64 == diskNext.summary.state_hash_64);
        EXPECT(liveSt.pendingPausedCount() == 0u && diskSt.pendingPausedCount() == 0u);
        // Verify exact score: (17 + 5) + (29 + 11) = 62
        AeEntityObsHeader eh{};
        std::vector<AeEntityObsRecord> er;
        EXPECT(diskSt.extractEntities(eh, er) == AE_V3_OK && er.size() == 1u);
        EXPECT(er[0].pos_um[0] == 62000LL);

        // Tampered and truncated companion checkpoint files must fail closed
        {
            std::ifstream ifs(cpSidecarPath, std::ios::binary);
            std::vector<uint8_t> tampered((std::istreambuf_iterator<char>(ifs)),
                                          std::istreambuf_iterator<char>());
            EXPECT(!tampered.empty());
            tampered.back() ^= 0xFFu;
            std::ofstream ofs(cpSidecarPath, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(tampered.data()),
                      static_cast<std::streamsize>(tampered.size()));
        }
        bool tamperedCpThrew = false;
        try { (void)HostCheckpointV3::read(cpSavePath.string()); } catch (const SessionError& e) {
            tamperedCpThrew = (e.code == "CHECKPOINT_TAMPERED");
        }
        EXPECT(tamperedCpThrew);
        {
            std::ofstream badCp(cpSidecarPath, std::ios::binary | std::ios::trunc);
            badCp << "SHORT_CP";
        }
        bool truncCpThrew = false;
        try { (void)HostCheckpointV3::read(cpSavePath.string()); } catch (const SessionError& e) {
            truncCpThrew = (e.code == "CHECKPOINT_CUT");
        }
        EXPECT(truncCpThrew);

        // Explicit clearPendingPaused() permits standard v0.3.0-compatible LSS2 save
        EXPECT(!diskSt.applyPausedCommand(pq1, p1Bytes, 1u, cr1)); // queued
        EXPECT(diskSt.pendingPausedCount() == 1u);
        diskSt.clearPendingPaused();
        EXPECT(diskSt.pendingPausedCount() == 0u);
        const SaveV3 plainSave = diskSt.save();
        EXPECT(plainSave.tick == 3u);
        StepperV3 checkPlain(ftPlug, 202ULL, {}, {}, &plainSave);
        EXPECT(checkPlain.lastCommitted().state_hash_64 == plainSave.state_hash_64);

        // Empty-queue HostCheckpointV3::write(path, custom) MUST keep custom companion and roundtrip cleanly;
        // missing or mismatched tick/hash companion MUST fail closed!
        {
            const fs::path emptyCpSave   = tmpRoot / "empty_cp.lss2";
            const fs::path emptyCpCustom = tmpRoot / "empty_cp_custom.sidecar";
            const HostCheckpointV3 emptyCp = checkPlain.saveHostCheckpoint();
            EXPECT(emptyCp.pending_paused.empty());
            emptyCp.write(emptyCpSave.string(), emptyCpCustom.string());
            EXPECT(fs::exists(emptyCpSave) && fs::exists(emptyCpCustom));
            const HostCheckpointV3 emptyRead = HostCheckpointV3::read(emptyCpSave.string(), emptyCpCustom.string());
            EXPECT(emptyRead.pending_paused.empty() &&
                   emptyRead.save.tick == emptyCp.save.tick &&
                   emptyRead.save.state_hash_64 == emptyCp.save.state_hash_64);

            // Deleting companion must fail closed (never silently load empty queue!)
            fs::remove(emptyCpCustom, ec);
            bool missingCpThrew = false;
            try { (void)HostCheckpointV3::read(emptyCpSave.string(), emptyCpCustom.string()); }
            catch (const SessionError& e) { missingCpThrew = (e.code == "CHECKPOINT_MISSING"); }
            EXPECT(missingCpThrew);

            // Stale companion from a different save tick/hash must fail closed with CHECKPOINT_MISMATCH
            const fs::path otherSave = tmpRoot / "other_t0.lss2";
            const fs::path otherComp = tmpRoot / "other_t0.sidecar";
            StepperV3 t0St(ftPlug, 202ULL);
            t0St.saveHostCheckpoint().write(otherSave.string(), otherComp.string());
            bool mismatchCpThrew = false;
            try { (void)HostCheckpointV3::read(emptyCpSave.string(), otherComp.string()); }
            catch (const SessionError& e) { mismatchCpThrew = (e.code == "CHECKPOINT_MISMATCH"); }
            EXPECT(mismatchCpThrew);
        }

        // saveHostCheckpoint() called between begin() and commit() MUST preserve the drained paused command!
        {
            StepperV3 inflightSt(ftPlug, 202ULL);
            AeInputEventV3 iq{};
            iq.command_id = 777u; iq.v[0] = 55;
            AeCommandResultV3 icr{};
            EXPECT(!inflightSt.applyPausedCommand(iq, p1Bytes, 1u, icr));
            EXPECT(inflightSt.pendingPausedCount() == 1u);

            // begin() drains pausedQueue_ into openDrainedPaused_, NOT yet committed
            (void)inflightSt.begin({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(inflightSt.pendingPausedCount() == 1u);
            const HostCheckpointV3 midCp = inflightSt.saveHostCheckpoint();
            EXPECT(midCp.save.tick == 0u && midCp.pending_paused.size() == 1u &&
                   midCp.pending_paused[0].event.command_id == 777u &&
                   midCp.pending_paused[0].payload == std::vector<uint8_t>{5u});

            const auto committedLive = inflightSt.commit();
            StepperV3 restoredMid(ftPlug, 202ULL);
            EXPECT(restoredMid.loadHostCheckpointAtomic(midCp).ok);
            const auto committedRestored = restoredMid.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(committedRestored.summary.tick == committedLive.summary.tick &&
                   committedRestored.summary.state_hash_64 == committedLive.summary.state_hash_64);
        }

        // StepperV3::amend() speed transitions (0/1->1/1, 1/1->0/1, failed amend rollback) preserve paused FIFO
        {
            AeInputEventV3 aq{};
            aq.command_id = 881u; aq.v[0] = 77;
            AeCommandResultV3 acr{};

            // Baseline: direct begin(1/1) -> commit()
            StepperV3 refSt(ftPlug, 202ULL);
            EXPECT(!refSt.applyPausedCommand(aq, p1Bytes, 1u, acr));
            (void)refSt.begin({}, {}, ae_host_speed_v3_make(1u, 1u));
            const auto refC = refSt.commit();
            EXPECT(refSt.pendingPausedCount() == 0u);

            // (a) begin(0/1) -> amend(1/1) -> commit() MUST deliver queued paused command bit-identically
            StepperV3 amUp(ftPlug, 202ULL);
            EXPECT(!amUp.applyPausedCommand(aq, p1Bytes, 1u, acr));
            (void)amUp.begin({}, {}, ae_host_speed_v3_make(0u, 1u));
            EXPECT(amUp.pendingPausedCount() == 1u);
            // Invalid amend must leave pausedQueue_ untouched
            bool badAmendThrew = false;
            try {
                AeInputEventV3 badSlice{};
                badSlice.command_id = 882u; badSlice.payload_offset = 10u; badSlice.payload_len = 4u;
                (void)amUp.amend({badSlice}, {}, ae_host_speed_v3_make(1u, 1u));
            } catch (const SessionError& e) {
                badAmendThrew = (e.code == "INPUT_INVALID");
            }
            EXPECT(badAmendThrew);
            EXPECT(amUp.pendingPausedCount() == 1u);
            (void)amUp.amend({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(amUp.pendingPausedCount() == 1u);
            const auto amUpC = amUp.commit();
            EXPECT(amUp.pendingPausedCount() == 0u);
            EXPECT(amUpC.summary.state_hash_64 == refC.summary.state_hash_64);

            // (b) begin(1/1) -> amend(0/1) -> commit() MUST restore queued command in FIFO order
            StepperV3 amDown(ftPlug, 202ULL);
            EXPECT(!amDown.applyPausedCommand(aq, p1Bytes, 1u, acr));
            (void)amDown.begin({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(amDown.pendingPausedCount() == 1u);
            (void)amDown.amend({}, {}, ae_host_speed_v3_make(0u, 1u));
            EXPECT(amDown.pendingPausedCount() == 1u);
            (void)amDown.commit();
            EXPECT(amDown.pendingPausedCount() == 1u);
            const auto amDownResume = amDown.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(amDown.pendingPausedCount() == 0u);
            // Both ticks ran (paused tick 0 + running tick 1); queued command was delivered on resume tick
            const auto amDownSave = amDown.save();
            StepperV3 amDownRef(ftPlug, 202ULL);
            EXPECT(!amDownRef.applyPausedCommand(aq, p1Bytes, 1u, acr));
            (void)amDownRef.stepCommitted({}, {}, ae_host_speed_v3_make(0u, 1u));
            const auto amDownRefResume = amDownRef.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
            EXPECT(amDownResume.summary.state_hash_64 == amDownRefResume.summary.state_hash_64 &&
                   amDownSave.state_hash_64 == amDownRef.save().state_hash_64);
        }

        // Concurrent SessionV3::save() TSan stress across 0/1 -> pushInput -> setSpeed(1,1) with lateMs > 0
        // (both without and with a prior snapshot consumer) MUST NEVER emit a pre-step tick-0 standalone save!
        for (int withObs = 0; withObs < 2; ++withObs) {
            for (int iter = 0; iter < 10; ++iter) {
                SessionRequestV3 sreq{};
                sreq.plugin       = ftPlug;
                sreq.seed         = 202ULL;
                sreq.initialSpeed = ae_host_speed_v3_make(0u, 1u);
                sreq.paced        = true;
                sreq.lateMs       = 1;
                sreq.maxSteps     = 3u;
                auto sess = SessionV3::open(sreq);
                if (withObs == 1) {
                    EXPECT(sess->acquireCommittedSnapshot() != nullptr);
                }
                sess->start();
                sess->pushInput(pq1, {5u});

                const fs::path raceSave =
                    tmpRoot / ("race_save_" + std::to_string(withObs) + "_" + std::to_string(iter) + ".lss2");
                std::atomic<bool> stopHammer{false};
                std::atomic<int>  tearErrs{0};
                std::atomic<int>  savedOk{0};
                std::thread hammer([&]() {
                    while (!stopHammer.load(std::memory_order_acquire)) {
                        try {
                            sess->save(raceSave.string());
                            const auto loaded = SaveV3::read(raceSave.string());
                            if (loaded.tick == 0u) {
                                // A tick-0 standalone save dropped the queued paused command!
                                tearErrs.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                            savedOk.fetch_add(1, std::memory_order_relaxed);
                        } catch (const SessionError& e) {
                            if (e.code != "SAVE_PENDING_QUEUE_NONEMPTY") {
                                tearErrs.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        } catch (...) {
                            tearErrs.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                    }
                });
                sess->setSpeed(1u, 1u);
                EXPECT(sess->wait(5000.0));
                stopHammer.store(true, std::memory_order_release);
                hammer.join();
                EXPECT(tearErrs.load() == 0);
                // Final post-step save must succeed with tick >= 1
                sess->save(raceSave.string());
                EXPECT(SaveV3::read(raceSave.string()).tick >= 1u);
                sess->stop();
            }
        }

        // SessionV3 standalone save refuses when paused queue is non-empty, saveHostCheckpoint succeeds
        {
            SessionRequestV3 sreq{};
            sreq.plugin       = ftPlug;
            sreq.seed         = 202ULL;
            sreq.initialSpeed = ae_host_speed_v3_make(0u, 1u);
            sreq.paced        = false;
            auto sess = SessionV3::open(sreq);
            sess->start();
            sess->pushInput(pq1, {5u});
            bool sessSaveRefused = false;
            try { sess->save((tmpRoot / "sess_refused.lss2").string()); } catch (const SessionError& e) {
                sessSaveRefused = (e.code == "SAVE_PENDING_QUEUE_NONEMPTY");
            }
            EXPECT(sessSaveRefused);
            const fs::path sessCpPath = tmpRoot / "sess_cp.lss2";
            sess->saveHostCheckpoint(sessCpPath.string());
            const auto sessCpIn = HostCheckpointV3::read(sessCpPath.string());
            EXPECT(sessCpIn.pending_paused.size() == 1u);
            sess->stop();
        }

        // replaySaveWithWalBytesV3 refuses standalone (liveStepper == nullptr) when terminal paused queue is non-empty
        {
            StepperV3 bSt(ftPlug, 202ULL);
            const auto bEnc = bSt.save().encode();
            TapeV3 wal{};
            std::memcpy(wal.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            wal.header.version     = AE_INPUT_TAPE_V3_VERSION;
            wal.header.tick_hz     = ftPlug->tickHz();
            wal.header.seed        = 202ULL;
            wal.header.layout_hash = ae_abi_v3_compute_layout_hash();
            wal.header.tick_count  = 1u;
            wal.header.speed_num   = 1u;
            wal.header.speed_den   = 1u;
            std::snprintf(wal.header.game_id, sizeof(wal.header.game_id), "fence_planner_test");
            AeInputEventV3 pauseEv{};
            pauseEv.tick = 1u; pauseEv.source = kSourceHostControl;
            pauseEv.action = kHostActionSpeed; pauseEv.v[0] = 0; pauseEv.v[1] = 1;
            wal.events.push_back(pauseEv);
            AeInputEventV3 tailP{};
            tailP.tick = 1u; tailP.command_id = 601u; tailP.flags = kFlagWhilePaused; tailP.v[0] = 33;
            wal.events.push_back(tailP);
            const auto walEnc = encodeTape(wal, "wal_paused_tail.aei3");

            const auto standaloneRes = replayBytes(bEnc, walEnc);
            EXPECT(!standaloneRes.ok);
            EXPECT(standaloneRes.error_code == "SAVE_PENDING_QUEUE_NONEMPTY");
            EXPECT(standaloneRes.pending_paused_count == 1u);

            SaveWalReplayOptions allowOpts{};
            allowOpts.allow_unconsumed_paused_queue = true;
            const auto allowedRes = replayBytes(bEnc, walEnc, allowOpts, nullptr);
            EXPECT(allowedRes.ok);
            EXPECT(allowedRes.pending_paused_count == 1u);
            EXPECT(allowedRes.pending_paused.size() == 1u);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Unified Canonical Replay Planner, Tail-Tape base_tick, AE_EXEC_FINISHED & writeWalTail
    // -------------------------------------------------------------------------
    {
        // Build continuous 9-tick reference run (ticks 0..8 -> final tick 9)
        StepperV3 refSt(ftPlug, 303ULL);
        SaveV3 save3{};
        SaveV3 save2{};
        for (uint64_t t = 0u; t < 9u; ++t) {
            std::vector<AeInputEventV3> evs;
            if (t == 1u || t == 3u || t == 5u || t == 8u) {
                AeInputEventV3 ev{};
                ev.tick       = t;
                ev.command_id = static_cast<uint32_t>(100u + t);
                ev.v[0]       = static_cast<int32_t>(t * 10u + 1u);
                evs.push_back(ev);
            }
            refSt.stepCommitted(evs, {}, ae_host_speed_v3_make(1u, 1u));
            if (t == 1u) save2 = refSt.save(); // tick 2
            if (t == 2u) save3 = refSt.save(); // tick 3
        }
        const uint64_t refHash9 = refSt.lastCommitted().state_hash_64;
        const auto save3Enc = save3.encode();
        const auto save2Enc = save2.encode();

        // Build relative tail tape: _pad0 = 3 (base_tick), tick_count = 6 (replays ticks 3..8 -> tick 9)
        TapeV3 tailTape{};
        std::memcpy(tailTape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
        tailTape.header.version     = AE_INPUT_TAPE_V3_VERSION;
        tailTape.header.tick_hz     = ftPlug->tickHz();
        tailTape.header.seed        = 303ULL;
        tailTape.header.layout_hash = ae_abi_v3_compute_layout_hash();
        tailTape.header.tick_count  = 6u;
        tailTape.header._pad0       = 3u; // Declared base_tick = 3
        tailTape.header.speed_num   = 1u;
        tailTape.header.speed_den   = 1u;
        std::snprintf(tailTape.header.game_id, sizeof(tailTape.header.game_id), "fence_planner_test");
        for (uint64_t absT : {3ULL, 5ULL, 8ULL}) {
            AeInputEventV3 ev{};
            ev.tick       = absT - 3u; // Relative: 0, 2, 5
            ev.command_id = static_cast<uint32_t>(100u + absT);
            ev.v[0]       = static_cast<int32_t>(absT * 10u + 1u);
            tailTape.events.push_back(ev);
        }
        const auto tailEnc = encodeTape(tailTape, "tail_b3_n6.aei3");
        const fs::path tailPath = tmpRoot / "tail_b3_n6.aei3";
        tailTape = TapeV3::read(tailPath.string());

        // Auto mode MUST honor _pad0 == B == 3 as Relative and reach tick 9 (not 6!)
        SaveWalReplayOptions autoOpts{};
        autoOpts.tick_mode = WalTickMode::Auto;
        const auto autoRes = replayBytes(save3Enc, tailEnc, autoOpts);
        EXPECT(autoRes.ok);
        EXPECT(autoRes.final_tick == 9u);
        EXPECT(autoRes.replayed_ticks == 6u);
        EXPECT(autoRes.final_state_hash == refHash9);

        // Relative mode matches identically
        SaveWalReplayOptions relOpts{};
        relOpts.tick_mode = WalTickMode::Relative;
        const auto relRes = replayBytes(save3Enc, tailEnc, relOpts);
        EXPECT(relRes.ok && relRes.final_tick == 9u && relRes.final_state_hash == refHash9);

        // LSS2 format_version == 3 with flags == 0 MUST fail closed with UnsupportedFormat
        {
            std::vector<uint8_t> v3Zero = save3Enc;
            EXPECT(v3Zero.size() >= ae::core::kSaveLss2Header + 8u);
            // Overwrite format_version [4..8) from 2 -> 3
            v3Zero[4] = 3u; v3Zero[5] = 0u; v3Zero[6] = 0u; v3Zero[7] = 0u;
            // Recompute header XXH3 checksum over header[0..88) + identity section
            const uint32_t idLen = static_cast<uint32_t>(v3Zero[96]) |
                                   (static_cast<uint32_t>(v3Zero[97]) << 8u) |
                                   (static_cast<uint32_t>(v3Zero[98]) << 16u) |
                                   (static_cast<uint32_t>(v3Zero[99]) << 24u);
            const size_t idSecLen = 4u + static_cast<size_t>(idLen) + 4u;
            std::vector<uint8_t> hdrChk;
            hdrChk.insert(hdrChk.end(), v3Zero.begin(), v3Zero.begin() + 88);
            hdrChk.insert(hdrChk.end(),
                          v3Zero.begin() + static_cast<std::ptrdiff_t>(ae::core::kSaveLss2Header),
                          v3Zero.begin() + static_cast<std::ptrdiff_t>(ae::core::kSaveLss2Header + idSecLen));
            const uint64_t newHdrHash = ae::core::xxh3_64(hdrChk.data(), hdrChk.size(), ae::core::kSaveLss2HeaderSeed);
            for (int b = 0; b < 8; ++b) {
                v3Zero[88 + b] = static_cast<uint8_t>((newHdrHash >> (b * 8)) & 0xFFu);
            }
            const auto parsedV3Zero = ae::core::parseSaveContainer(v3Zero.data(), v3Zero.size(), "v3_zero_flags");
            EXPECT(parsedV3Zero.error == ae::core::SaveParseError::UnsupportedFormat);
        }

        // capture_recorded_tail baseTick > UINT32_MAX MUST fail BEFORE mutating liveStepper
        {
            StepperV3 seedSt(ftPlug, 303ULL);
            SaveV3 highSave = seedSt.save();
            const uint64_t hugeTick = (1ULL << 32);
            highSave.tick = hugeTick;
            EXPECT(highSave.payload.size() == sizeof(FenceTestState));
            FenceTestState fts{};
            std::memcpy(&fts, highSave.payload.data(), sizeof(fts));
            fts.tick = hugeTick;
            std::memcpy(highSave.payload.data(), &fts, sizeof(fts));
            highSave.state_hash_64 = ae::core::xxh3_64(&fts, sizeof(fts), 0ULL);
            const auto highEnc = highSave.encode();

            TapeV3 emptyRel{};
            std::memcpy(emptyRel.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            emptyRel.header.version     = AE_INPUT_TAPE_V3_VERSION;
            emptyRel.header.tick_hz     = ftPlug->tickHz();
            emptyRel.header.seed        = 303ULL;
            emptyRel.header.layout_hash = ae_abi_v3_compute_layout_hash();
            emptyRel.header.tick_count  = 0u;
            emptyRel.header._pad0       = 0u;
            emptyRel.header.speed_num   = 1u;
            emptyRel.header.speed_den   = 1u;
            std::snprintf(emptyRel.header.game_id, sizeof(emptyRel.header.game_id), "fence_planner_test");
            const auto emptyRelEnc = encodeTape(emptyRel, "empty_rel_huge_base.aei3");

            StepperV3 liveUntouched(ftPlug, 303ULL);
            EXPECT(liveUntouched.lastCommitted().tick == 0u);
            SaveWalReplayOptions capOpts{};
            capOpts.tick_mode             = WalTickMode::Relative;
            capOpts.capture_recorded_tail = true;
            const auto capRes = replayBytes(highEnc, emptyRelEnc, capOpts, &liveUntouched);
            EXPECT(!capRes.ok && capRes.error_code == "TAPE_DAMAGED");
            EXPECT(liveUntouched.lastCommitted().tick == 0u);
        }

        // Absolute mode MUST fail closed with TAPE_BASE_TICK_MISMATCH
        SaveWalReplayOptions absOpts{};
        absOpts.tick_mode = WalTickMode::Absolute;
        const auto absRes = replayBytes(save3Enc, tailEnc, absOpts);
        EXPECT(!absRes.ok && absRes.error_code == "TAPE_BASE_TICK_MISMATCH");

        // Wrong save base tick (B = 2 != _pad0 = 3) MUST fail closed with TAPE_BASE_TICK_MISMATCH
        const auto badBaseRes = replayBytes(save2Enc, tailEnc, autoOpts);
        EXPECT(!badBaseRes.ok && badBaseRes.error_code == "TAPE_BASE_TICK_MISMATCH");

        // Tail tape WITHOUT a resume save MUST fail closed across planReplay, CanonicalTapeStepperV3,
        // replayTapeV3, and replayTapeFileStreamingV3
        {
            ae::core::ReplayPlanRequest req{};
            req.header          = tailTape.header;
            req.events          = tailTape.events.data();
            req.event_count     = tailTape.events.size();
            req.has_resume_save = false;
            ae::core::ReplayPlan plan{};
            const auto planErr = ae::core::planReplay(req, plan);
            EXPECT(!planErr.ok && planErr.code == "TAPE_BASE_TICK_MISMATCH");

            ae::core::CanonicalTapeStepperV3 cs;
            ae::core::CanonicalTapeViewV3 tv{};
            tv.header        = tailTape.header;
            tv.events        = tailTape.events.data();
            tv.event_count   = tailTape.events.size();
            tv.payload_bytes = tailTape.payload_bytes.data();
            tv.payload_size  = tailTape.payload_bytes.size();
            const auto csErr = cs.init(ftPlug->api(), ftPlug->spec(), tv, nullptr, 0u, nullptr, 0u);
            EXPECT(!csErr.ok && csErr.code == "TAPE_BASE_TICK_MISMATCH");

            bool replayMemThrew = false;
            try {
                (void)replayTapeV3(ftPlug, tailTape);
            } catch (const SessionError& e) {
                replayMemThrew = (e.code == "TAPE_BASE_TICK_MISMATCH");
            }
            EXPECT(replayMemThrew);

            bool replayStreamThrew = false;
            try {
                (void)replayTapeFileStreamingV3(ftPlug, tailPath.string());
            } catch (const SessionError& e) {
                replayStreamThrew = (e.code == "TAPE_BASE_TICK_MISMATCH");
            }
            EXPECT(replayStreamThrew);
        }

        // Empty tail tape (_pad0 = 3, tick_count = 0) on save3 succeeds at tick 3
        {
            TapeV3 emptyTail = tailTape;
            emptyTail.header.tick_count = 0u;
            emptyTail.events.clear();
            const auto emptyRes = replayBytes(save3Enc, encodeTape(emptyTail, "empty_tail.aei3"), autoOpts);
            EXPECT(emptyRes.ok && emptyRes.final_tick == 3u && emptyRes.replayed_ticks == 0u);
            EXPECT(emptyRes.final_state_hash == save3.state_hash_64);
        }

        // AE_EXEC_FINISHED enforcement in save.cpp:
        // Case A: finishes at tick 2 (after 3 steps -> tick 3) with zero executable inputs after -> ok & finished
        {
            StepperV3 bSt(ftPlug, 404ULL);
            const auto bEnc = bSt.save().encode();
            TapeV3 finTape{};
            std::memcpy(finTape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            finTape.header.version     = AE_INPUT_TAPE_V3_VERSION;
            finTape.header.tick_hz     = ftPlug->tickHz();
            finTape.header.seed        = 404ULL;
            finTape.header.layout_hash = ae_abi_v3_compute_layout_hash();
            finTape.header.tick_count  = 6u;
            finTape.header.speed_num   = 1u;
            finTape.header.speed_den   = 1u;
            std::snprintf(finTape.header.game_id, sizeof(finTape.header.game_id), "fence_planner_test");
            AeInputEventV3 finEv{};
            finEv.tick = 2u; finEv.command_id = 701u; finEv.action = 88u; finEv.v[0] = 5;
            finTape.events.push_back(finEv);

            const auto okFin = replayBytes(bEnc, encodeTape(finTape, "fin_ok.aei3"));
            EXPECT(okFin.ok);
            EXPECT(okFin.finished);
            EXPECT(okFin.stopped_reason == "finished");
            EXPECT(okFin.final_tick == 3u);
            EXPECT(okFin.replayed_ticks == 3u);

            // Case B: executable input remains after finished tick -> fails closed with INPUT_AFTER_FINISH
            AeInputEventV3 lateEv{};
            lateEv.tick = 4u; lateEv.command_id = 702u; lateEv.v[0] = 9;
            finTape.events.push_back(lateEv);
            const auto badFin = replayBytes(bEnc, encodeTape(finTape, "fin_bad.aei3"));
            EXPECT(!badFin.ok);
            EXPECT(badFin.error_code == "INPUT_AFTER_FINISH");
            EXPECT(badFin.finished);
            EXPECT(badFin.final_tick == 3u);
        }

        // SessionV3::writeWalTail (both in-memory and streaming tapeStreamPath) while preserving writeTape full-from-0 invariant
        for (int mode = 0; mode < 2; ++mode) {
            const bool streaming = (mode == 1);
            const fs::path streamFile = tmpRoot / "resumed_stream.aei3";
            const fs::path outTailFile = tmpRoot / (streaming ? "sess_tail_stream.aei3" : "sess_tail_mem.aei3");
            const fs::path save3File = tmpRoot / "save3_base.lss2";
            save3.write(save3File.string());

            SessionRequestV3 sreq{};
            sreq.plugin         = ftPlug;
            sreq.seed           = save3.seed;
            sreq.resumeSave     = &save3;
            sreq.paced          = false;
            sreq.maxSteps       = 4u;
            if (streaming) sreq.tapeStreamPath = streamFile.string();

            auto sess = SessionV3::open(sreq);
            EXPECT(sess->baseTick() == 3u);
            AeInputEventV3 pushEv{};
            pushEv.command_id = 801u;
            pushEv.v[0]       = 42;
            sess->pushInput(pushEv);
            sess->start();
            EXPECT(sess->wait(5000.0));
            EXPECT(sess->advancedTicks() == 4u);
            const uint64_t sessFinalHash = sess->digest().finalStateHash;

            // writeTape MUST still reject resumed session with TAPE_INCOMPLETE
            bool writeTapeRejected = false;
            try {
                sess->writeTape((tmpRoot / "must_not_exist.aei3").string());
            } catch (const SessionError& e) {
                writeTapeRejected = (e.code == "TAPE_INCOMPLETE");
            }
            EXPECT(writeTapeRejected);

            // writeWalTail exports valid relative tail tape with _pad0 == 3, tick_count == 4
            sess->writeWalTail(outTailFile.string());
            const TapeV3 exported = TapeV3::read(outTailFile.string());
            EXPECT(exported.header._pad0 == 3u);
            EXPECT(exported.header.tick_count == 4u);
            const auto replayTailRes = replaySaveWithWalFilesV3(
                ftPlug, save3File.string(), outTailFile.string(), {}, {}, autoOpts);
            EXPECT(replayTailRes.ok);
            EXPECT(replayTailRes.final_tick == 7u);
            EXPECT(replayTailRes.final_state_hash == sessFinalHash);
            sess->stop();
        }

        // replaySaveWithWalBytesV3 must validate planReplay BEFORE invoking plugin->create_v3!
        {
            const auto save3Enc = save3.encode();
            TapeV3 wrongBase{};
            std::memcpy(wrongBase.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            wrongBase.header.version     = AE_INPUT_TAPE_V3_VERSION;
            wrongBase.header.tick_hz     = ftPlug->tickHz();
            wrongBase.header.seed        = save3.seed;
            wrongBase.header.layout_hash = ae_abi_v3_compute_layout_hash();
            wrongBase.header._pad0       = 99u; // mismatched base_tick vs save3.tick == 3
            wrongBase.header.tick_count  = 2u;
            wrongBase.header.speed_num   = 1u;
            wrongBase.header.speed_den   = 1u;
            std::snprintf(wrongBase.header.game_id, sizeof(wrongBase.header.game_id), "fence_planner_test");
            const auto badBaseEnc = encodeTape(wrongBase, "wrong_base_no_create.aei3");

            const uint64_t createsBefore = g_ftCreateCount.load(std::memory_order_relaxed);
            const auto misRes = replayBytes(save3Enc, badBaseEnc);
            const uint64_t createsAfter  = g_ftCreateCount.load(std::memory_order_relaxed);
            EXPECT(!misRes.ok && misRes.error_code == "TAPE_BASE_TICK_MISMATCH");
            EXPECT(createsAfter == createsBefore);
        }

        // setSpeed() called on a resumed session before/during step 0 must never emit out-of-range WAL ticks
        {
            const fs::path save3File   = tmpRoot / "save3_speed_base.lss2";
            const fs::path spdTailFile = tmpRoot / "save3_speed_tail.aei3";
            save3.write(save3File.string());
            SessionRequestV3 sreq{};
            sreq.plugin       = ftPlug;
            sreq.seed         = save3.seed;
            sreq.resumeSave   = &save3;
            sreq.initialSpeed = ae_host_speed_v3_make(0u, 1u);
            sreq.paced        = false;
            auto sess = SessionV3::open(sreq);
            sess->start();
            sess->setSpeed(2u, 1u);
            sess->writeWalTail(spdTailFile.string());
            sess->stop();
            const auto spdRep = replaySaveWithWalFilesV3(
                ftPlug, save3File.string(), spdTailFile.string(), {}, {}, autoOpts);
            EXPECT(spdRep.ok);
        }

        // Concurrent buildHostCheckpoint() + stop() during active stepping (TSan soundness)
        {
            SessionRequestV3 sreq{};
            sreq.plugin   = ftPlug;
            sreq.seed     = 404ULL;
            sreq.paced    = false;
            sreq.maxSteps = 0u;
            auto sess = SessionV3::open(sreq);
            sess->start();
            std::atomic<bool> stopCp{false};
            std::atomic<int>  cpErrs{0};
            std::thread cpThread([&]() {
                while (!stopCp.load(std::memory_order_acquire)) {
                    try {
                        const auto cp = sess->buildHostCheckpoint();
                        if (cp.save.payload.empty()) cpErrs.fetch_add(1, std::memory_order_relaxed);
                    } catch (...) {
                        cpErrs.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            sess->stop();
            stopCp.store(true, std::memory_order_release);
            cpThread.join();
            EXPECT(cpErrs.load() == 0);
        }
    }

    // -------------------------------------------------------------------------
    // 4. hotReload Clock/Layout Validation, Immutable Snapshot Preservation,
    //    Sub-Tick Clock Metadata & Concurrent TSan Stress
    // -------------------------------------------------------------------------
#if defined(__linux__) || defined(__APPLE__)
    {
        const std::string coreInc = findCoreIncludeDir(argv0);
        EXPECT(!coreInc.empty());
        if (!coreInc.empty()) {
            auto writePluginSrc = [&](const fs::path& p, int tickHz, int extraStateBytes, int reloadBonus,
                                      bool emitReloadHook = true, bool emitPausedHook = false) {
                std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
                ofs << "#include \"ae/abi_v3.h\"\n"
                    << "#include <cstdint>\n"
                    << "#include <cstdio>\n"
                    << "#include <cstring>\n"
                    << "struct alignas(64) HrState {\n"
                    << "    uint64_t tick;\n"
                    << "    int32_t  score;\n"
                    << "    uint32_t reload_gen;\n"
                    << (extraStateBytes > 0 ? ("    uint8_t extra[" + std::to_string(extraStateBytes) + "];\n") : "")
                    << "};\n"
                    << "static uint64_t fnv64(const void* data, size_t n) {\n"
                    << "    const auto* b = static_cast<const uint8_t*>(data);\n"
                    << "    uint64_t h = 1469598103934665603ULL;\n"
                    << "    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }\n"
                    << "    return h;\n"
                    << "}\n"
                    << "static void get_spec(AeGameSpecV3* out) {\n"
                    << "    std::memset(out, 0, sizeof(*out));\n"
                    << "    out->abi_version          = AE_ABI_VERSION_3;\n"
                    << "    out->struct_size          = sizeof(AeGameSpecV3);\n"
                    << "    out->layout_hash          = ae_abi_v3_compute_layout_hash();\n"
                    << "    out->state_schema_version = 2u;\n"
                    << "    out->default_seed         = 1u;\n"
                    << "    out->state_bytes          = sizeof(HrState);\n"
                    << "    out->state_align          = alignof(HrState);\n"
                    << "    out->max_entities         = 4u;\n"
                    << "    out->max_hud_slots        = 4u;\n"
                    << "    out->max_events_per_tick  = 4u;\n"
                    << "    out->render_width         = 320u;\n"
                    << "    out->render_height        = 240u;\n"
                    << "    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;\n"
                    << "    out->endianness           = AE_ENDIAN_LITTLE;\n"
                    << "    out->coords               = ae_coord_contract_default();\n"
                    << "    out->clock                = ae_clock_init_60hz_48khz(0ULL);\n"
                    << "    out->clock.tick_num       = 1u;\n"
                    << "    out->clock.tick_den       = " << tickHz << "u;\n"
                    << "    std::snprintf(out->game_id, sizeof(out->game_id), \"hr_immutable_test\");\n"
                    << "    std::snprintf(out->version, sizeof(out->version), \"1.0\");\n"
                    << "}\n"
                    << "static int create_v3(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* buf) {\n"
                    << "    std::memset(buf, 0, sizeof(HrState));\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static void destroy_v3(void*) {}\n"
                    << "static int step_v3(void* state, const AeInputEventV3* evs, uint32_t evCnt,\n"
                    << "                   const uint8_t*, uint32_t, const AeHostSpeedV3* spd,\n"
                    << "                   AeStepSummaryV3* outSum, AeCommandResultV3* outRes, uint32_t* ioResCnt) {\n"
                    << "    auto* s = static_cast<HrState*>(state);\n"
                    << "    s->tick += 1u;\n"
                    << "    bool finished = false;\n"
                    << "    for (uint32_t i = 0u; i < evCnt; ++i) {\n"
                    << "        if (evs[i].action == 4u) finished = true;\n"
                    << "        if (outRes && ioResCnt && i < *ioResCnt) {\n"
                    << "            std::memset(&outRes[i], 0, sizeof(outRes[i]));\n"
                    << "            outRes[i].command_id = evs[i].command_id;\n"
                    << "            outRes[i].status     = AE_CMD_ACCEPTED;\n"
                    << "        }\n"
                    << "    }\n"
                    << "    if (ioResCnt) *ioResCnt = evCnt;\n"
                    << "    if (outSum) {\n"
                    << "        std::memset(outSum, 0, sizeof(*outSum));\n"
                    << "        outSum->tick                 = s->tick;\n"
                    << "        outSum->elapsed_ms           = static_cast<int32_t>(s->tick * 16u);\n"
                    << "        outSum->state_schema_version = 2u;\n"
                    << "        outSum->exec_state           = finished ? AE_EXEC_FINISHED : AE_EXEC_RUNNING;\n"
                    << "        outSum->outcome_id           = finished ? 1u : 0u;\n"
                    << "        outSum->speed_num            = spd ? spd->speed_num : 1u;\n"
                    << "        outSum->speed_den            = (spd && spd->speed_den) ? spd->speed_den : 1u;\n"
                    << "        outSum->command_result_count = ioResCnt ? *ioResCnt : 0u;\n"
                    << "        outSum->state_hash_64        = fnv64(s, sizeof(*s));\n"
                    << "    }\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int apply_paused_cmd(void* state, const AeInputEventV3* ev,\n"
                    << "                            const uint8_t*, AeCommandResultV3* outRes) {\n"
                    << "    auto* s = static_cast<HrState*>(state);\n"
                    << "    if (!s || !ev || !outRes) return AE_V3_ERR_INVALID_ARG;\n"
                    << "    std::memset(outRes, 0, sizeof(*outRes));\n"
                    << "    outRes->command_id = ev->command_id;\n"
                    << "    if (ev->action == 7u) {\n"
                    << "        s->score += 13;\n"
                    << "        outRes->status = AE_CMD_REJECTED;\n"
                    << "        return AE_V3_OK;\n"
                    << "    }\n"
                    << "    s->score += static_cast<int32_t>(ev->tick) + ev->v[0];\n"
                    << "    outRes->status = AE_CMD_ACCEPTED;\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int save_state(const void* st, uint8_t* dst, uint32_t cap, uint32_t* outLen) {\n"
                    << "    if (!outLen) return AE_V3_ERR_INVALID_ARG;\n"
                    << "    *outLen = sizeof(HrState);\n"
                    << "    if (!dst || cap < sizeof(HrState)) return AE_V3_ERR_BUFFER_TOO_SMALL;\n"
                    << "    std::memcpy(dst, st, sizeof(HrState));\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int load_state(void* st, const uint8_t* src, uint32_t len) {\n"
                    << "    if (!st || !src || len != sizeof(HrState)) return AE_V3_ERR_CORRUPT_STATE;\n"
                    << "    std::memcpy(st, src, sizeof(HrState));\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int extract_entities(const void* st, AeEntityObsHeader* hdr,\n"
                    << "                            AeEntityObsRecord* recs, uint32_t cap) {\n"
                    << "    if (!st || !hdr || !recs || cap < 1u) return AE_V3_ERR_INVALID_ARG;\n"
                    << "    const auto* s = static_cast<const HrState*>(st);\n"
                    << "    std::memset(hdr, 0, sizeof(*hdr));\n"
                    << "    hdr->magic           = AE_ENTITY_OBS_MAGIC;\n"
                    << "    hdr->version         = AE_ENTITY_OBS_VERSION;\n"
                    << "    hdr->record_stride   = sizeof(AeEntityObsRecord);\n"
                    << "    hdr->entity_count    = 1u;\n"
                    << "    hdr->entity_capacity = cap;\n"
                    << "    hdr->tick            = s->tick;\n"
                    << "    hdr->state_hash_64   = fnv64(s, sizeof(*s));\n"
                    << "    std::memset(&recs[0], 0, sizeof(recs[0]));\n"
                    << "    recs[0].entity_id = 1u;\n"
                    << "    recs[0].pos_um[0] = static_cast<int64_t>(s->score) * 1000LL;\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int extract_step_events(const void*, AeHudSlotV2*, uint32_t* ioHud,\n"
                    << "                               AeContactEventV2*, uint32_t* ioCon,\n"
                    << "                               AeAudioEventV3*, uint32_t* ioAud) {\n"
                    << "    if (ioHud) *ioHud = 0u;\n"
                    << "    if (ioCon) *ioCon = 0u;\n"
                    << "    if (ioAud) *ioAud = 0u;\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int synth_audio_block(const void*, uint64_t, uint32_t frames, uint32_t, float* outPcm) {\n"
                    << "    if (outPcm && frames > 0u) std::memset(outPcm, 0, static_cast<size_t>(frames) * 2u * sizeof(float));\n"
                    << "    return AE_V3_OK;\n"
                    << "}\n"
                    << "static int build_frame(const void* curr, const void* prev, double,\n"
                    << "                       const AeFrameRecorderV3* rec, void* recCtx) {\n"
                    << "    const auto* c = static_cast<const HrState*>(curr);\n"
                    << "    const auto* p = static_cast<const HrState*>(prev);\n"
                    << "    AeFrame2DRectV3 r{};\n"
                    << "    r.x = static_cast<float>(c->score);\n"
                    << "    r.y = static_cast<float>(p->score);\n"
                    << "    r.w = static_cast<float>(c->tick);\n"
                    << "    r.h = static_cast<float>(c->reload_gen);\n"
                    << "    return rec->push_2d_rect(recCtx, &r);\n"
                    << "}\n"
                    << "static const char* get_outcome_name(uint32_t) { return \"NONE\"; }\n"
                    << "static AeGameV3 g_api{};\n"
                    << "extern \"C\" const AeGameV3* ae_game_v3_entry(void) {\n"
                    << "    if (g_api.abi_version == 0u) {\n"
                    << "        g_api.abi_version          = AE_ABI_VERSION_3;\n"
                    << "        g_api.struct_size          = sizeof(AeGameV3);\n"
                    << "        g_api.layout_hash          = ae_abi_v3_compute_layout_hash();\n"
                    << "        g_api.state_schema_version = 2u;\n"
                    << "        g_api.state_bytes          = sizeof(HrState);\n"
                    << "        g_api.state_align          = alignof(HrState);\n"
                    << "        g_api.max_entities         = 4u;\n"
                    << "        g_api.max_events_per_tick  = 4u;\n"
                    << "        g_api.get_spec             = get_spec;\n"
                    << "        g_api.create_v3            = create_v3;\n"
                    << "        g_api.destroy              = destroy_v3;\n"
                    << "        g_api.step_v3              = step_v3;\n"
                    << (emitPausedHook ? "        g_api.apply_paused_command = apply_paused_cmd;\n" : "")
                    << "        g_api.save_state           = save_state;\n"
                    << "        g_api.load_state           = load_state;\n"
                    << "        g_api.extract_entities     = extract_entities;\n"
                    << "        g_api.extract_step_events  = extract_step_events;\n"
                    << "        g_api.synth_audio_block    = synth_audio_block;\n"
                    << "        g_api.build_frame          = build_frame;\n"
                    << "        g_api.get_outcome_name     = get_outcome_name;\n"
                    << "    }\n"
                    << "    return &g_api;\n"
                    << "}\n";
                if (emitReloadHook) {
                    ofs << "extern \"C\" int ae_game_v3_on_hot_reload(void* st, const uint8_t*, uint32_t, const uint8_t*, uint32_t) {\n"
                        << "    auto* s = static_cast<HrState*>(st);\n"
                        << "    s->score += " << reloadBonus << ";\n"
                        << "    s->reload_gen += 1u;\n"
                        << "    return AE_V3_OK;\n"
                        << "}\n";
                }
            };

            const fs::path baseSrc      = tmpRoot / "hr_base.cpp";
            const fs::path v2Src        = tmpRoot / "hr_v2.cpp";
            const fs::path noHookSrc    = tmpRoot / "hr_nohook.cpp";
            const fs::path bad30Src     = tmpRoot / "hr_bad30.cpp";
            const fs::path badLayoutSrc = tmpRoot / "hr_badlayout.cpp";
            const fs::path baseSo       = tmpRoot / "libhr_base.so";
            const fs::path v2So         = tmpRoot / "libhr_v2.so";
            const fs::path noHookSo     = tmpRoot / "libhr_nohook.so";
            const fs::path bad30So      = tmpRoot / "libhr_bad30.so";
            const fs::path badLayoutSo  = tmpRoot / "libhr_badlayout.so";

            writePluginSrc(baseSrc,      60,  0, 2000, true);
            writePluginSrc(v2Src,        60,  0, 2000, true);
            writePluginSrc(noHookSrc,    60,  0, 0,    false);
            writePluginSrc(bad30Src,     30,  0, 2000, true);
            writePluginSrc(badLayoutSrc, 60, 64, 2000, true);

            std::string compLog;
            const bool cOk =
                compileTempPluginSo(baseSrc,      baseSo,      coreInc, compLog) &&
                compileTempPluginSo(v2Src,        v2So,        coreInc, compLog) &&
                compileTempPluginSo(noHookSrc,    noHookSo,    coreInc, compLog) &&
                compileTempPluginSo(bad30Src,     bad30So,     coreInc, compLog) &&
                compileTempPluginSo(badLayoutSrc, badLayoutSo, coreInc, compLog);
            if (!cOk) {
                std::cerr << "[FAIL] temp plugin compile failed:\n" << compLog << "\n";
            }
            EXPECT(cOk);

            if (cOk) {
                auto basePlug = PluginV3::load(baseSo.string());

                // Verify late-attached reader sees prev_is_rebased == true after headless steps,
                // false on consecutive step with reader attached, and true after loadSaveAtomic
                {
                    StepperV3 headlessSt(basePlug, 77ULL);
                    headlessSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    headlessSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    const auto lateSnap = headlessSt.acquireCommittedSnapshot();
                    EXPECT(lateSnap != nullptr);
                    EXPECT(lateSnap->prev_is_rebased);
                    EXPECT(lateSnap->commit_wall_ns > 0);
                    EXPECT(lateSnap->tick_period_ns == 16666666);

                    headlessSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    const auto consecSnap = headlessSt.acquireCommittedSnapshot();
                    EXPECT(consecSnap != nullptr);
                    EXPECT(!consecSnap->prev_is_rebased);
                    EXPECT(consecSnap->prev_state != consecSnap->curr_state);
                    EXPECT(consecSnap->commit_wall_ns >= lateSnap->commit_wall_ns);

                    const auto svEnc = headlessSt.save().encode();
                    EXPECT(headlessSt.loadSaveAtomic(svEnc.data(), svEnc.size(), "rebased.lss2").ok);
                    const auto postLoadSnap = headlessSt.acquireCommittedSnapshot();
                    EXPECT(postLoadSnap != nullptr && postLoadSnap->prev_is_rebased);
                }

                // Clock / layout validation & immutable snapshot preservation across hotReload
                StepperV3 hrSt(basePlug, 88ULL);
                const auto snap0 = hrSt.acquireCommittedSnapshot();
                EXPECT(snap0 != nullptr && snap0->prev_is_rebased && snap0->commit_wall_ns > 0);
                hrSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                hrSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                const auto snapBefore = hrSt.acquireCommittedSnapshot();
                EXPECT(snapBefore != nullptr && !snapBefore->prev_is_rebased);
                const uint64_t hashBefore = snapBefore->state_hash_64;
                const auto saveBefore = hrSt.save();

                // Reject 30Hz clock change
                const auto badClk = hrSt.hotReload(bad30So.string());
                EXPECT(!badClk.ok && badClk.error_code == "CLOCK_INVALID");
                EXPECT(hrSt.lastCommitted().state_hash_64 == hashBefore);

                // Reject same-schema state layout change
                const auto badLay = hrSt.hotReload(badLayoutSo.string());
                EXPECT(!badLay.ok && badLay.error_code == "STATE_LAYOUT_MISMATCH");
                EXPECT(hrSt.lastCommitted().state_hash_64 == hashBefore);

                // Valid hotReload: held snapBefore MUST remain 100% immutable (old score 0, old hash),
                // while new snapshot & save() reflect new score 2000 & recomputed hash & prev_is_rebased = true.
                // Because v2So exports on_hot_reload and snapBefore holds baseSlot_, copy-on-write is used (zero_copy_handoff == false).
                const auto okHr = hrSt.hotReload(v2So.string());
                EXPECT(okHr.ok);
                EXPECT(!okHr.zero_copy_handoff);

                // Same-schema plugin without on_hot_reload uses atomic save/create/load handoff (zero_copy_handoff == false)
                {
                    StepperV3 zcSt(basePlug, 89ULL);
                    zcSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    const uint64_t hashBeforeHr = zcSt.lastCommitted().state_hash_64;
                    const auto zcHr = zcSt.hotReload(noHookSo.string());
                    EXPECT(zcHr.ok && !zcHr.zero_copy_handoff);
                    EXPECT(zcSt.lastCommitted().state_hash_64 == hashBeforeHr);
                }

                // SessionV3::hotReload must immediately refresh digest().finalStateHash before any subsequent tick!
                {
                    SessionRequestV3 sreq{};
                    sreq.plugin   = basePlug;
                    sreq.seed     = 90ULL;
                    sreq.paced    = false;
                    sreq.maxSteps = 2u;
                    auto sess = SessionV3::open(sreq);
                    sess->start();
                    EXPECT(sess->wait(5000.0));
                    const uint64_t digestBefore = sess->digest().finalStateHash;
                    const auto sHr = sess->hotReload(v2So.string());
                    EXPECT(sHr.ok);
                    const uint64_t digestAfter = sess->digest().finalStateHash;
                    const uint64_t saveHashAfter = sess->buildHostCheckpoint().save.state_hash_64;
                    EXPECT(digestAfter != digestBefore && digestAfter == saveHashAfter);
                    sess->stop();
                }

                // StepperV3::hotReload must preserve AE_EXEC_FINISHED in lastCommitted().exec_state
                {
                    StepperV3 finSt(basePlug, 91ULL);
                    AeInputEventV3 fEv{};
                    fEv.action = 4u;
                    finSt.stepCommitted({fEv}, {}, ae_host_speed_v3_make(1u, 1u));
                    EXPECT(finSt.lastCommitted().exec_state == AE_EXEC_FINISHED);
                    const auto finHr = finSt.hotReload(v2So.string());
                    EXPECT(finHr.ok);
                    EXPECT(finSt.lastCommitted().exec_state == AE_EXEC_FINISHED);

                    // Once AE_EXEC_FINISHED is committed, begin/stepCommitted/applyPausedCommand must reject!
                    bool beginRejected = false;
                    try {
                        (void)finSt.begin({}, {}, ae_host_speed_v3_make(1u, 1u));
                    } catch (const SessionError& e) {
                        beginRejected = (e.code == "INPUT_AFTER_FINISH");
                    }
                    EXPECT(beginRejected);

                    bool stepRejected = false;
                    try {
                        (void)finSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    } catch (const SessionError& e) {
                        stepRejected = (e.code == "INPUT_AFTER_FINISH");
                    }
                    EXPECT(stepRejected);

                    bool pausedRejected = false;
                    try {
                        AeInputEventV3 pev{};
                        pev.action = 1u;
                        AeCommandResultV3 pres{};
                        (void)finSt.applyPausedCommand(pev, nullptr, 0u, pres);
                    } catch (const SessionError& e) {
                        pausedRejected = (e.code == "INPUT_AFTER_FINISH");
                    }
                    EXPECT(pausedRejected);
                }

                // CanonicalTapeStepperV3 reuse after AE_EXEC_FINISHED + replayTapeFileStreamingV3 finish/prepass parity
                {
                    TapeV3 finTape{};
                    std::memcpy(finTape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                    finTape.header.version     = AE_INPUT_TAPE_V3_VERSION;
                    finTape.header.tick_hz     = basePlug->tickHz();
                    finTape.header.seed        = 92ULL;
                    finTape.header.layout_hash = ae_abi_v3_compute_layout_hash();
                    finTape.header.tick_count  = 5u;
                    finTape.header.speed_num   = 1u;
                    finTape.header.speed_den   = 1u;
                    std::snprintf(finTape.header.game_id, sizeof(finTape.header.game_id), "hr_immutable_test");
                    AeInputEventV3 fEv{};
                    fEv.tick = 1u; fEv.command_id = 1u; fEv.action = 4u;
                    finTape.events.push_back(fEv);
                    finTape.header.event_count = 1u;

                    TapeV3 okTape = finTape;
                    okTape.events.clear();
                    okTape.header.event_count = 0u;
                    okTape.header.tick_count  = 4u;

                    // Reuse same CanonicalTapeStepperV3 instance across finishing tape -> second normal tape
                    ae::core::CanonicalTapeStepperV3 reuseStep;
                    ae::core::CanonicalTapeViewV3 tv1{};
                    tv1.header = finTape.header; tv1.events = finTape.events.data(); tv1.event_count = finTape.events.size();
                    EXPECT(reuseStep.init(basePlug->api(), basePlug->spec(), tv1, nullptr, 0u, nullptr, 0u).ok);
                    uint32_t steps1 = 0u;
                    while (reuseStep.currentTickIndex() < reuseStep.plannedTicks() &&
                           !reuseStep.haltedWhilePaused() && !reuseStep.haltedFinished()) {
                        ae::core::CanonicalStepOutputV3 tr{};
                        EXPECT(reuseStep.stepNextTick(tr).ok);
                        if (!tr.advanced) break;
                        ++steps1;
                    }
                    EXPECT(steps1 == 2u && reuseStep.haltedFinished());

                    ae::core::CanonicalTapeViewV3 tv2{};
                    tv2.header = okTape.header; tv2.events = nullptr; tv2.event_count = 0u;
                    EXPECT(reuseStep.init(basePlug->api(), basePlug->spec(), tv2, nullptr, 0u, nullptr, 0u).ok);
                    EXPECT(!reuseStep.haltedFinished());
                    uint32_t steps2 = 0u;
                    while (reuseStep.currentTickIndex() < reuseStep.plannedTicks() &&
                           !reuseStep.haltedWhilePaused() && !reuseStep.haltedFinished()) {
                        ae::core::CanonicalStepOutputV3 tr{};
                        EXPECT(reuseStep.stepNextTick(tr).ok);
                        if (!tr.advanced) break;
                        ++steps2;
                    }
                    EXPECT(steps2 == 4u && !reuseStep.haltedFinished());

                    // replayTapeFileStreamingV3 matches replayTapeV3 on AE_EXEC_FINISHED & rejects post-finish input
                    const fs::path finPath = tmpRoot / "stream_fin.aei3";
                    finTape.write(finPath.string());
                    const auto memRep = replayTapeV3(basePlug, finTape);
                    const auto stmRep = replayTapeFileStreamingV3(basePlug, finPath.string());
                    EXPECT(stmRep.finished && stmRep.ticksExecuted == memRep.ticksExecuted && stmRep.ticksExecuted == 2u);
                    EXPECT(stmRep.finalStateHash == memRep.finalStateHash);

                    TapeV3 postFin = finTape;
                    AeInputEventV3 late{};
                    late.tick = 2u; late.command_id = 2u; late.action = 1u;
                    postFin.events.push_back(late);
                    postFin.header.event_count = 2u;
                    const fs::path postFinPath = tmpRoot / "stream_post_fin.aei3";
                    postFin.write(postFinPath.string());
                    bool stmPostThrew = false;
                    try {
                        (void)replayTapeFileStreamingV3(basePlug, postFinPath.string());
                    } catch (const SessionError& e) {
                        stmPostThrew = (e.code == "INPUT_AFTER_FINISH");
                    }
                    EXPECT(stmPostThrew);

                    // Streaming prepass rejects out-of-bounds payload_offset/payload_len even with tickLimit=1
                    TapeV3 badPl = okTape;
                    AeInputEventV3 badEv{};
                    badEv.tick = 3u; badEv.command_id = 9u; badEv.action = 1u;
                    badEv.payload_offset = 0u; badEv.payload_len = 64u; // payload section is 0 bytes!
                    badPl.events.push_back(badEv);
                    badPl.header.event_count = 1u;
                    const fs::path badPlPath = tmpRoot / "stream_bad_pl.aei3";
                    badPl.write(badPlPath.string());
                    bool badPlThrew = false;
                    try {
                        ReplayStreamOptionsV3 limOpts{};
                        limOpts.hasTickLimit = true;
                        limOpts.tickLimit    = 1u;
                        (void)replayTapeFileStreamingV3(basePlug, badPlPath.string(), {}, {}, limOpts);
                    } catch (const SessionError& e) {
                        badPlThrew = (e.code == "TAPE_DAMAGED");
                    }
                    EXPECT(badPlThrew);

                    // Direct replayTapeV3 AND streaming replayTapeFileStreamingV3 MUST both reject badPl
                    // even when header speed is 0/1 (CanonicalTapeStepperV3::init pre-validates all payload slices)
                    TapeV3 badPl01 = badPl;
                    badPl01.header.speed_num = 0u;
                    badPl01.header.speed_den = 1u;
                    const fs::path badPl01Path = tmpRoot / "stream_bad_pl_01.aei3";
                    badPl01.write(badPl01Path.string());
                    bool directBadPl01Threw = false;
                    try {
                        (void)replayTapeV3(basePlug, badPl01);
                    } catch (const SessionError& e) {
                        directBadPl01Threw = (e.code == "TAPE_DAMAGED");
                    }
                    EXPECT(directBadPl01Threw);
                    bool streamBadPl01Threw = false;
                    try {
                        (void)replayTapeFileStreamingV3(basePlug, badPl01Path.string());
                    } catch (const SessionError& e) {
                        streamBadPl01Threw = (e.code == "TAPE_DAMAGED");
                    }
                    EXPECT(streamBadPl01Threw);

                    // replaySaveWithWalBytesV3 preserves AE_EXEC_FINISHED when committing into liveStepper
                    StepperV3 liveFin(basePlug, 92ULL);
                    const auto baseEnc = liveFin.save().encode();
                    const auto finBytes = [&]() {
                        std::ifstream ifs(finPath, std::ios::binary);
                        return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                                    std::istreambuf_iterator<char>());
                    }();
                    const auto walRes = replaySaveWithWalBytesV3(
                        basePlug, baseEnc.data(), baseEnc.size(),
                        finBytes.data(), finBytes.size(), {}, {}, {}, &liveFin);
                    EXPECT(walRes.ok && walRes.finished && walRes.final_tick == 2u);
                    EXPECT(liveFin.lastCommitted().exec_state == AE_EXEC_FINISHED);
                    bool postWalRejected = false;
                    try {
                        (void)liveFin.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    } catch (const SessionError& e) {
                        postWalRejected = (e.code == "INPUT_AFTER_FINISH");
                    }
                    EXPECT(postWalRejected);
                }

                // Observer invariance: StepperV3::applyPausedCommand returning AE_CMD_REJECTED must produce
                // 0-bit identical state with vs without acquireCommittedSnapshot()
                {
                    const fs::path pausedSrc = tmpRoot / "hr_paused.cpp";
                    const fs::path pausedSo  = tmpRoot / "libhr_paused.so";
                    writePluginSrc(pausedSrc, 60, 0, 0, false, true);
                    std::string pLog;
                    EXPECT(compileTempPluginSo(pausedSrc, pausedSo, coreInc, pLog));
                    if (fs::exists(pausedSo)) {
                        auto pPlug = PluginV3::load(pausedSo.string());
                        StepperV3 stNoObs(pPlug, 123ULL);
                        StepperV3 stWithObs(pPlug, 123ULL);
                        const auto heldSnap = stWithObs.acquireCommittedSnapshot();
                        EXPECT(heldSnap != nullptr);

                        AeInputEventV3 rejEv{};
                        rejEv.tick = 0u; rejEv.command_id = 77u; rejEv.action = 7u; // returns AE_CMD_REJECTED + mutates score
                        const SaveV3 preSave = stNoObs.save();
                        AeCommandResultV3 r1{}, r2{};
                        EXPECT(stNoObs.applyPausedCommand(rejEv, nullptr, 0u, r1) && r1.status == AE_CMD_REJECTED);
                        EXPECT(stWithObs.applyPausedCommand(rejEv, nullptr, 0u, r2) && r2.status == AE_CMD_REJECTED);

                        // Immediate save() / saveFromSnapshot() before stepping MUST carry refreshed state_hash_64
                        const SaveV3 postSaveNoObs   = stNoObs.save();
                        const SaveV3 postSaveWithObs = stWithObs.saveFromSnapshot();
                        EXPECT(postSaveNoObs.state_hash_64 != preSave.state_hash_64);
                        EXPECT(postSaveNoObs.state_hash_64 == postSaveWithObs.state_hash_64);
                        const auto postEnc = postSaveNoObs.encode();
                        StepperV3 restoredRej(pPlug, 123ULL);
                        EXPECT(restoredRej.loadSaveAtomic(postEnc.data(), postEnc.size(), "rej_paused_save").ok);
                        EXPECT(restoredRej.lastCommitted().state_hash_64 == postSaveNoObs.state_hash_64);

                        const auto c1 = stNoObs.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                        const auto c2 = stWithObs.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                        EXPECT(c1.summary.state_hash_64 == c2.summary.state_hash_64);

                        // Canonical state-hash parity: 0-tick AEI3 with terminal while-paused action 7 MUST yield
                        // the exact same extract_entities state_hash_64 across replayTapeV3, replayTapeFileStreamingV3,
                        // StepperV3::save(), and restored StepperV3!
                        TapeV3 t0Paused{};
                        std::memcpy(t0Paused.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                        t0Paused.header.version     = AE_INPUT_TAPE_V3_VERSION;
                        t0Paused.header.tick_hz     = pPlug->tickHz();
                        t0Paused.header.seed        = 123ULL;
                        t0Paused.header.layout_hash = ae_abi_v3_compute_layout_hash();
                        t0Paused.header.tick_count  = 0u;
                        t0Paused.header.speed_num   = 0u;
                        t0Paused.header.speed_den   = 1u;
                        std::snprintf(t0Paused.header.game_id, sizeof(t0Paused.header.game_id), "hr_immutable_test");
                        AeInputEventV3 t0Ev = rejEv;
                        t0Ev.flags |= kFlagWhilePaused;
                        t0Paused.events.push_back(t0Ev);
                        t0Paused.header.event_count = 1u;
                        const fs::path t0Path = tmpRoot / "hr_paused_0tick.aei3";
                        t0Paused.write(t0Path.string());

                        const auto repDirect = replayTapeV3(pPlug, t0Paused);
                        const auto repStream = replayTapeFileStreamingV3(pPlug, t0Path.string());
                        EXPECT(repDirect.finalStateHash == postSaveNoObs.state_hash_64);
                        EXPECT(repStream.finalStateHash == postSaveNoObs.state_hash_64);
                        EXPECT(repDirect.finalStateHash == restoredRej.lastCommitted().state_hash_64);
                    }
                }

                // applyPausedCommand save_state resize-retry (64B -> 4097B) and observer-invariant rollback on save_state error
                {
                    const fs::path growSrc = tmpRoot / "save_grow_test.cpp";
                    const fs::path growSo  = tmpRoot / "libsave_grow_test.so";
                    {
                        std::ofstream ofs(growSrc, std::ios::binary | std::ios::trunc);
                        ofs << "#include \"ae/abi_v3.h\"\n"
                            << "#include <cstdint>\n"
                            << "#include <cstdio>\n"
                            << "#include <cstring>\n"
                            << "struct alignas(64) GrowState {\n"
                            << "    uint64_t tick;\n"
                            << "    uint32_t flag;\n"
                            << "    uint32_t pad;\n"
                            << "    uint8_t  reserved[48];\n"
                            << "};\n"
                            << "static void get_spec(AeGameSpecV3* out) {\n"
                            << "    std::memset(out, 0, sizeof(*out));\n"
                            << "    out->abi_version          = AE_ABI_VERSION_3;\n"
                            << "    out->struct_size          = sizeof(AeGameSpecV3);\n"
                            << "    out->layout_hash          = ae_abi_v3_compute_layout_hash();\n"
                            << "    out->state_schema_version = 1u;\n"
                            << "    out->default_seed         = 1u;\n"
                            << "    out->state_bytes          = sizeof(GrowState);\n"
                            << "    out->state_align          = alignof(GrowState);\n"
                            << "    out->max_entities         = 1u;\n"
                            << "    out->max_hud_slots        = 1u;\n"
                            << "    out->max_events_per_tick  = 4u;\n"
                            << "    out->render_width         = 64u;\n"
                            << "    out->render_height        = 64u;\n"
                            << "    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;\n"
                            << "    out->endianness           = AE_ENDIAN_LITTLE;\n"
                            << "    out->coords               = ae_coord_contract_default();\n"
                            << "    out->clock                = ae_clock_init_60hz_48khz(0ULL);\n"
                            << "    std::snprintf(out->game_id, sizeof(out->game_id), \"save_grow_test\");\n"
                            << "    std::snprintf(out->version, sizeof(out->version), \"1.0\");\n"
                            << "}\n"
                            << "static int create_v3(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* buf) {\n"
                            << "    std::memset(buf, 0, sizeof(GrowState));\n"
                            << "    return AE_V3_OK;\n"
                            << "}\n"
                            << "static void destroy_v3(void*) {}\n"
                            << "static int step_v3(void* st, const AeInputEventV3*, uint32_t, const uint8_t*, uint32_t,\n"
                            << "                   const AeHostSpeedV3* spd, AeStepSummaryV3* outSum, AeCommandResultV3*, uint32_t* ioCnt) {\n"
                            << "    auto* s = static_cast<GrowState*>(st);\n"
                            << "    s->tick += 1u;\n"
                            << "    if (ioCnt) *ioCnt = 0u;\n"
                            << "    if (outSum) {\n"
                            << "        std::memset(outSum, 0, sizeof(*outSum));\n"
                            << "        outSum->tick = s->tick;\n"
                            << "        outSum->state_schema_version = 1u;\n"
                            << "        outSum->exec_state = AE_EXEC_RUNNING;\n"
                            << "        outSum->speed_num = spd ? spd->speed_num : 1u;\n"
                            << "        outSum->speed_den = (spd && spd->speed_den) ? spd->speed_den : 1u;\n"
                            << "        outSum->state_hash_64 = (s->tick << 8) ^ static_cast<uint64_t>(s->flag + 1u);\n"
                            << "    }\n"
                            << "    return AE_V3_OK;\n"
                            << "}\n"
                            << "static int apply_paused_cmd(void* st, const AeInputEventV3* ev, const uint8_t*, AeCommandResultV3* res) {\n"
                            << "    auto* s = static_cast<GrowState*>(st);\n"
                            << "    std::memset(res, 0, sizeof(*res));\n"
                            << "    res->command_id = ev->command_id;\n"
                            << "    res->status = AE_CMD_REJECTED;\n"
                            << "    if (ev->action == 7u) s->flag = 1u;\n"
                            << "    else if (ev->action == 8u) s->flag = 2u;\n"
                            << "    return AE_V3_OK;\n"
                            << "}\n"
                            << "static int save_state(const void* st, uint8_t* dst, uint32_t cap, uint32_t* outLen) {\n"
                            << "    const auto* s = static_cast<const GrowState*>(st);\n"
                            << "    if (s->flag == 2u) return AE_V3_ERR_CORRUPT_STATE;\n"
                            << "    const uint32_t need = (s->flag == 1u) ? 4097u : static_cast<uint32_t>(sizeof(GrowState));\n"
                            << "    if (outLen) *outLen = need;\n"
                            << "    if (!dst || cap < need) return AE_V3_ERR_BUFFER_TOO_SMALL;\n"
                            << "    std::memset(dst, 0x5A, need);\n"
                            << "    std::memcpy(dst, s, sizeof(GrowState));\n"
                            << "    return AE_V3_OK;\n"
                            << "}\n"
                            << "static int load_state(void* st, const uint8_t* src, uint32_t len) {\n"
                            << "    if (!st || !src || len < sizeof(GrowState)) return AE_V3_ERR_CORRUPT_STATE;\n"
                            << "    std::memcpy(st, src, sizeof(GrowState));\n"
                            << "    return AE_V3_OK;\n"
                            << "}\n"
                            << "static int extract_entities(const void*, AeEntityObsHeader*, AeEntityObsRecord*, uint32_t) { return AE_V3_ERR_INVALID_ARG; }\n"
                            << "static int extract_step_events(const void*, AeHudSlotV2*, uint32_t* h, AeContactEventV2*, uint32_t* c, AeAudioEventV3*, uint32_t* a) {\n"
                            << "    if (h) *h = 0; if (c) *c = 0; if (a) *a = 0; return AE_V3_OK;\n"
                            << "}\n"
                            << "static int synth_audio_block(const void*, uint64_t, uint32_t frames, uint32_t, float* pcm) {\n"
                            << "    if (pcm && frames) std::memset(pcm, 0, frames * 2u * sizeof(float)); return AE_V3_OK;\n"
                            << "}\n"
                            << "static int build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) { return AE_V3_OK; }\n"
                            << "static const char* get_outcome_name(uint32_t) { return \"NONE\"; }\n"
                            << "static AeGameV3 g_api{};\n"
                            << "extern \"C\" const AeGameV3* ae_game_v3_entry(void) {\n"
                            << "    if (g_api.abi_version == 0u) {\n"
                            << "        g_api.abi_version          = AE_ABI_VERSION_3;\n"
                            << "        g_api.struct_size          = sizeof(AeGameV3);\n"
                            << "        g_api.layout_hash          = ae_abi_v3_compute_layout_hash();\n"
                            << "        g_api.state_schema_version = 1u;\n"
                            << "        g_api.state_bytes          = sizeof(GrowState);\n"
                            << "        g_api.state_align          = alignof(GrowState);\n"
                            << "        g_api.max_entities         = 1u;\n"
                            << "        g_api.max_events_per_tick  = 4u;\n"
                            << "        g_api.get_spec             = get_spec;\n"
                            << "        g_api.create_v3            = create_v3;\n"
                            << "        g_api.destroy              = destroy_v3;\n"
                            << "        g_api.step_v3              = step_v3;\n"
                            << "        g_api.apply_paused_command = apply_paused_cmd;\n"
                            << "        g_api.save_state           = save_state;\n"
                            << "        g_api.load_state           = load_state;\n"
                            << "        g_api.extract_entities     = extract_entities;\n"
                            << "        g_api.extract_step_events  = extract_step_events;\n"
                            << "        g_api.synth_audio_block    = synth_audio_block;\n"
                            << "        g_api.build_frame          = build_frame;\n"
                            << "        g_api.get_outcome_name     = get_outcome_name;\n"
                            << "    }\n"
                            << "    return &g_api;\n"
                            << "}\n";
                    }
                    std::string gLog;
                    EXPECT(compileTempPluginSo(growSrc, growSo, coreInc, gLog));
                    if (fs::exists(growSo)) {
                        auto gPlug = PluginV3::load(growSo.string());
                        // (a) 64B -> 4097B save_state resize-retry succeeds identically on headless and observed
                        StepperV3 gHeadless(gPlug, 1ULL);
                        StepperV3 gObserved(gPlug, 1ULL);
                        EXPECT(gObserved.acquireCommittedSnapshot() != nullptr);
                        AeInputEventV3 growEv{};
                        growEv.command_id = 1u; growEv.action = 7u;
                        AeCommandResultV3 rH{}, rO{};
                        EXPECT(gHeadless.applyPausedCommand(growEv, nullptr, 0u, rH) && rH.status == AE_CMD_REJECTED);
                        EXPECT(gObserved.applyPausedCommand(growEv, nullptr, 0u, rO) && rO.status == AE_CMD_REJECTED);
                        const SaveV3 sH = gHeadless.save();
                        const SaveV3 sO = gObserved.saveFromSnapshot();
                        EXPECT(sH.payload.size() == 4097u && sO.payload.size() == 4097u);
                        EXPECT(sH.state_hash_64 == sO.state_hash_64);

                        // (b) AE_V3_ERR_INTERNAL in save_state throws AND leaves identical un-mutated pre-call root
                        StepperV3 fHeadless(gPlug, 1ULL);
                        StepperV3 fObserved(gPlug, 1ULL);
                        EXPECT(fObserved.acquireCommittedSnapshot() != nullptr);
                        AeInputEventV3 failEv{};
                        failEv.command_id = 2u; failEv.action = 8u;
                        bool threwH = false, threwO = false;
                        try { (void)fHeadless.applyPausedCommand(failEv, nullptr, 0u, rH); }
                        catch (const SessionError& e) { threwH = (e.code == "SAVE_FAILED"); }
                        try { (void)fObserved.applyPausedCommand(failEv, nullptr, 0u, rO); }
                        catch (const SessionError& e) { threwO = (e.code == "SAVE_FAILED"); }
                        EXPECT(threwH && threwO);
                        const auto nextH = fHeadless.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                        const auto nextO = fObserved.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                        EXPECT(nextH.summary.state_hash_64 == nextO.summary.state_hash_64);
                        EXPECT(nextH.summary.state_hash_64 == ((1ULL << 8) ^ 1ULL)); // flag stayed 0!
                    }
                }

                // HostCheckpointV3 cryptographic binding rejects stale companion at identical (tick, state_hash)
                // AND concurrent write/read stress under TSan has 0 torn reads
                {
                    StepperV3 stA(basePlug, 555ULL);
                    stA.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    const HostCheckpointV3 cpEmpty = stA.saveHostCheckpoint();

                    AeInputEventV3 qEv{};
                    qEv.tick = 1u; qEv.command_id = 9u; qEv.action = 1u; qEv.v[0] = 42;
                    AeCommandResultV3 qRes{};
                    EXPECT(!stA.applyPausedCommand(qEv, nullptr, 0u, qRes));
                    const HostCheckpointV3 cpQueued = stA.saveHostCheckpoint();
                    EXPECT(cpEmpty.save.tick == cpQueued.save.tick &&
                           cpEmpty.save.state_hash_64 == cpQueued.save.state_hash_64 &&
                           cpQueued.pending_paused.size() == 1u);

                    const fs::path pathA = tmpRoot / "cp_bind_a.lss2";
                    const fs::path pathB = tmpRoot / "cp_bind_b.lss2";
                    cpEmpty.write(pathA.string());
                    cpQueued.write(pathB.string());

                    // Swapping A's stale empty companion onto B's LSS2 must fail closed with CHECKPOINT_MISMATCH!
                    const fs::path staleComp = HostCheckpointV3::defaultCompanionPath(pathA.string());
                    bool swapRejected = false;
                    try {
                        (void)HostCheckpointV3::read(pathB.string(), staleComp.string());
                    } catch (const SessionError& e) {
                        swapRejected = (e.code == "CHECKPOINT_MISMATCH");
                    }
                    EXPECT(swapRejected);

                    // Concurrent multi-threaded HostCheckpointV3::write + read stress on shared path
                    const fs::path sharedPath = tmpRoot / "cp_concurrent.lss2";
                    cpEmpty.write(sharedPath.string());
                    std::atomic<bool> stopIo{false};
                    std::atomic<int>  ioErrs{0};
                    std::thread w1([&]() {
                        for (int i = 0; i < 20; ++i) {
                            try { cpEmpty.write(sharedPath.string()); } catch (...) { ioErrs.fetch_add(1); break; }
                        }
                    });
                    std::thread w2([&]() {
                        for (int i = 0; i < 20; ++i) {
                            try { cpQueued.write(sharedPath.string()); } catch (...) { ioErrs.fetch_add(1); break; }
                        }
                    });
                    std::thread rd([&]() {
                        while (!stopIo.load(std::memory_order_acquire)) {
                            try {
                                const auto got = HostCheckpointV3::read(sharedPath.string());
                                if (got.save.tick != 1u || got.pending_paused.size() > 1u) {
                                    ioErrs.fetch_add(1);
                                    break;
                                }
                            } catch (...) {
                                ioErrs.fetch_add(1);
                                break;
                            }
                        }
                    });
                    w1.join();
                    w2.join();
                    stopIo.store(true, std::memory_order_release);
                    rd.join();
                    EXPECT(ioErrs.load() == 0);
                }

                // Concurrent saveFromSnapshot() vs loadHostCheckpointAtomic(): zero torn seed & zero bypassed pending queue
                {
                    StepperV3 st1(basePlug, 1001ULL);
                    st1.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    const HostCheckpointV3 cpSeed1Empty = st1.saveHostCheckpoint();

                    StepperV3 st2(basePlug, 2002ULL);
                    st2.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    st2.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    AeInputEventV3 qEv{};
                    qEv.tick = 2u; qEv.command_id = 5u; qEv.action = 1u;
                    AeCommandResultV3 qRes{};
                    EXPECT(!st2.applyPausedCommand(qEv, nullptr, 0u, qRes));
                    const HostCheckpointV3 cpSeed2Queued = st2.saveHostCheckpoint();

                    StepperV3 target(basePlug, 1001ULL);
                    EXPECT(target.loadHostCheckpointAtomic(cpSeed1Empty).ok);

                    std::atomic<bool> stopSnap{false};
                    std::atomic<int>  snapErrs{0};
                    std::thread snapReader([&]() {
                        while (!stopSnap.load(std::memory_order_acquire)) {
                            try {
                                const SaveV3 sv = target.saveFromSnapshot();
                                // Standalone saveFromSnapshot MUST ONLY succeed for cpSeed1Empty (tick=1, seed=1001)!
                                // If it ever returns tick=2 or seed=2002, pending_paused visibility or seed coherence tore!
                                if (sv.tick != 1u || sv.seed != 1001ULL) {
                                    snapErrs.fetch_add(1);
                                    break;
                                }
                            } catch (const SessionError& e) {
                                if (e.code != "SAVE_PENDING_QUEUE_NONEMPTY") {
                                    snapErrs.fetch_add(1);
                                    break;
                                }
                            } catch (...) {
                                snapErrs.fetch_add(1);
                                break;
                            }
                        }
                    });
                    for (int i = 0; i < 40; ++i) {
                        EXPECT(target.loadHostCheckpointAtomic((i % 2 == 0) ? cpSeed2Queued : cpSeed1Empty).ok);
                    }
                    stopSnap.store(true, std::memory_order_release);
                    snapReader.join();
                    EXPECT(snapErrs.load() == 0);
                }

                // SessionV3 race between AE_EXEC_FINISHED commit and concurrent setSpeed/pushInput (0 gap, TSan clean)
                {
                    SessionRequestV3 sreq{};
                    sreq.plugin   = basePlug;
                    sreq.seed     = 707ULL;
                    sreq.paced    = false;
                    sreq.maxSteps = 8u;
                    auto sess = SessionV3::open(sreq);
                    AeInputEventV3 fEv{};
                    fEv.action = 4u;
                    (void)sess->pushInput(fEv);
                    sess->start();
                    std::thread racer([&]() {
                        int preFinishPushes = 0;
                        for (int i = 0; i < 40; ++i) {
                            sess->setSpeed(2u, 1u);
                            sess->setSpeed(0u, 1u);
                            if (preFinishPushes < 2 || sess->phase() == Phase::Ended) {
                                AeInputEventV3 extra{};
                                extra.action = 1u;
                                try {
                                    (void)sess->pushInput(extra);
                                    ++preFinishPushes;
                                } catch (...) {}
                            }
                            sess->setSpeed(1u, 1u);
                        }
                    });
                    EXPECT(sess->wait(5000.0));
                    racer.join();
                    EXPECT(sess->phase() == Phase::Ended);
                    // Post-finish calls must be ignored / rejected cleanly with zero tape corruption
                    sess->setSpeed(0u, 1u);
                    {
                        AeInputEventV3 postFin{};
                        postFin.action = 1u;
                        bool threw = false;
                        try { (void)sess->pushInput(postFin); } catch (const SessionError&) { threw = true; }
                        EXPECT(threw);
                    }
                    const auto tPath = tmpRoot / "session_finish_race.aei3";
                    sess->writeTape(tPath.string());
                    const auto rep = replayTapeFileStreamingV3(basePlug, tPath.string());
                    EXPECT(rep.finished && rep.finalStateHash == sess->digest().finalStateHash);
                    sess->stop();
                }
                const auto snapAfter = hrSt.acquireCommittedSnapshot();
                EXPECT(snapAfter != nullptr);
                EXPECT(snapAfter->prev_is_rebased);
                EXPECT(snapAfter->curr_state != snapBefore->curr_state);
                EXPECT(snapAfter->state_hash_64 != hashBefore);
                EXPECT(snapAfter->commit_wall_ns >= snapBefore->commit_wall_ns);
                EXPECT(hrSt.save().state_hash_64 == snapAfter->state_hash_64);
                EXPECT(hrSt.saveFromSnapshot().state_hash_64 == snapAfter->state_hash_64);

                // Verify old held snapshot buffer was NOT mutated in place
                AeFrameRecorderV3 rec{};
                rec.push_2d_rect = capturePushRect;
                CaptureRectCtx oldCtx{};
                EXPECT(snapBefore->plugin->api()->build_frame(
                           snapBefore->curr_state, snapBefore->prev_state, 0.5, &rec, &oldCtx) == AE_V3_OK);
                EXPECT(oldCtx.lastX == 0.0f);
                EXPECT(snapBefore->state_hash_64 == saveBefore.state_hash_64);

                CaptureRectCtx newCtx{};
                EXPECT(hrSt.buildFrame(0.5, &rec, &newCtx) == AE_V3_OK);
                EXPECT(newCtx.lastX == 2000.0f);
                EXPECT(newCtx.lastY == 2000.0f); // prev == curr after hotReload rebase

                // Concurrent TSan stress: 2 reader threads calling buildFrame + saveFromSnapshot
                // while main thread alternates stepCommitted and hotReload
                std::atomic<bool> stopReaders{false};
                std::atomic<int>  readerErrors{0};
                std::atomic<uint64_t> framesRead{0u};
                auto readerFn = [&]() {
                    AeFrameRecorderV3 r{};
                    r.push_2d_rect = capturePushRect;
                    while (!stopReaders.load(std::memory_order_acquire)) {
                        CaptureRectCtx c{};
                        const int rc = hrSt.buildFrame(0.5, &r, &c);
                        if (rc != AE_V3_OK || c.count != 1) {
                            readerErrors.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                        const int scoreInt = static_cast<int>(c.lastX);
                        if (scoreInt < 2000 || (scoreInt % 2000) != 0) {
                            readerErrors.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                        try {
                            const auto sv = hrSt.saveFromSnapshot();
                            if (sv.payload.empty()) {
                                readerErrors.fetch_add(1, std::memory_order_relaxed);
                                break;
                            }
                        } catch (...) {
                            readerErrors.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                        framesRead.fetch_add(1u, std::memory_order_relaxed);
                    }
                };
                std::thread t1(readerFn);
                std::thread t2(readerFn);
                for (int r = 0; r < 12; ++r) {
                    hrSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                    const auto res = hrSt.hotReload((r % 2 == 0) ? baseSo.string() : v2So.string());
                    if (!res.ok) {
                        std::cerr << "[FAIL] concurrent hotReload #" << r << ": " << res.error_message << "\n";
                    }
                    EXPECT(res.ok);
                }
                stopReaders.store(true, std::memory_order_release);
                t1.join();
                t2.join();
                EXPECT(readerErrors.load() == 0);
                EXPECT(framesRead.load() > 0u);
            }
        }
    }
#endif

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
    testSessionFencingQueueReloadAndPlanner(argc > 0 ? argv[0] : nullptr);

    if (g_failures != 0) {
        std::cerr << "[FAIL] ae_purity_lane1_test: " << g_failures << " assertion(s) failed\n";
        return 1;
    }
    std::cout << "[PASS] ae_purity_lane1_test: all Lane 1 purity regression checks passed\n";
    return 0;
}
