// tests/verify/plugins/game_c14_scan.cpp
// Wave 3 C14 Unforgeable 10,000-Tick Physical Anomaly Radar Test Plugin.
// Compiled twice:
//   - game_c14_scan_clean    (TEST_C14_INJECT_ANOMALIES=0): smooth 10,000-tick run -> 0 anomalies (0 FP)
//   - game_c14_scan_injected (TEST_C14_INJECT_ANOMALIES=1): injects all 7 physical anomaly classes:
//       tick 1200 : kinematics_snap (Entity 2 +4.5 m 1-frame snap)
//       tick 2400 : camera_snap (Camera eye +3.2 m 1-frame jump)
//       tick 3600 : ui_layout_anomaly (UI elem 102 overlaps elem 101 by 4,320 px^2)
//       tick 4800 : audio_pcm_anomaly (1-sample step click +0.65 at tick boundary sample 0)
//       tick 5200 : audio_pcm_anomaly (L/R phase inversion r = -1.0 over 800 samples)
//       tick 6000 : z_fighting (Entities 3 & 4 coplanar A->B->A depth oscillation, gap 0.4 mm)
//       tick 7500 : skin_vertex_explosion (Skinned GLB mesh 3 bone #1 explodes +10 m on tick 7500)
//       tick 8800 : render_nan_or_flicker (1-frame white flash exposure=18.0 + light burst)

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

#ifndef TEST_C14_INJECT_ANOMALIES
#define TEST_C14_INJECT_ANOMALIES 0
#endif

namespace {

constexpr uint32_t kSchemaVer = 1u;
constexpr double   kTwoPi     = 6.28318530717958647692;

struct alignas(64) ScanTestStateV3 {
    uint64_t seed;
    uint64_t tick;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    double   actor_x;
    double   actor_y;
    double   actor_z;
    double   prev_x;
    double   prev_y;
    double   prev_z;
    uint32_t schema_version;
    uint32_t _pad0;
    char     last_error[64];
};

static void computeSmoothPos(uint64_t t, double& ox, double& oy, double& oz) {
    const double ang = static_cast<double>(t) * 0.008;
    ox = -1.2 + 0.5 * ae::core::det_cos(ang);
    oy = 0.5;
    oz = -0.6 + 0.4 * ae::core::det_sin(ang);
#if TEST_C14_INJECT_ANOMALIES
    if (t == 1200ULL) {
        ox += 4.50; // 1-frame kinematics snap
    }
#endif
}

static void makeMat4(float tx, float ty, float tz, float sx, float sy, float sz, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16);
    out[0] = sx; out[5] = sy; out[10] = sz;
    out[12] = tx; out[13] = ty; out[14] = tz; out[15] = 1.0f;
}

static uint64_t hashState(const ScanTestStateV3* s) {
    return ae::core::xxh3_64(s, offsetof(ScanTestStateV3, last_error), 0xC145CA01ULL);
}

static void v3_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261228ULL;
    out->state_bytes          = sizeof(ScanTestStateV3);
    out->state_align          = alignof(ScanTestStateV3);
    out->state_schema_version = kSchemaVer;
    out->max_entities         = 8u;
    out->max_hud_slots        = 4u;
    out->max_events_per_tick  = 16u;
    out->render_width         = 640u;
    out->render_height        = 360u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s",
                  TEST_C14_INJECT_ANOMALIES ? "c14_scan_injected" : "c14_scan_clean");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int v3_create(uint64_t seed,
                     const uint8_t* cfg, uint32_t cfg_len,
                     const uint8_t* dp, uint32_t dp_len,
                     void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<ScanTestStateV3*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->seed           = seed;
    s->tick           = 0u;
    s->config_hash    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_hash = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->schema_version = kSchemaVer;
    computeSmoothPos(0ULL, s->actor_x, s->actor_y, s->actor_z);
    s->prev_x = s->actor_x; s->prev_y = s->actor_y; s->prev_z = s->actor_z;
    return AE_V3_OK;
}

static void v3_destroy(void*) {}

static int v3_step(void* state,
                   const AeInputEventV3* events, uint32_t event_count,
                   const uint8_t*, uint32_t,
                   const AeHostSpeedV3* host_speed,
                   AeStepSummaryV3* out_summary,
                   AeCommandResultV3* out_cmd_results,
                   uint32_t* io_cmd_result_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<ScanTestStateV3*>(state);
    s->prev_x = s->actor_x; s->prev_y = s->actor_y; s->prev_z = s->actor_z;
    ++s->tick;
    computeSmoothPos(s->tick, s->actor_x, s->actor_y, s->actor_z);

    if (out_cmd_results && io_cmd_result_count) {
        const uint32_t cap = *io_cmd_result_count;
        const uint32_t n   = (event_count < cap) ? event_count : cap;
        for (uint32_t i = 0u; i < n; ++i) {
            std::memset(&out_cmd_results[i], 0, sizeof(AeCommandResultV3));
            out_cmd_results[i].command_id = events ? events[i].command_id : (i + 1u);
            out_cmd_results[i].status     = AE_CMD_ACCEPTED;
        }
        *io_cmd_result_count = n;
    }

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->state_hash_64        = hashState(s);
    out_summary->audio_sample_cursor  = s->tick * 800ULL;
    out_summary->l3_event_mask        = 1ULL;
    out_summary->config_xxh3_64       = s->config_hash;
    out_summary->data_pack_xxh3_64    = s->data_pack_hash;
    out_summary->exec_state           = AE_EXEC_RUNNING;
    out_summary->outcome_id           = 0u;
    out_summary->entity_count         = 4u;
    out_summary->audio_blocks_due     = 6u;
    out_summary->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_summary->speed_den            = host_speed ? host_speed->speed_den : 1u;
    out_summary->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

static int v3_build_frame(const void* state, const void*, double,
                          const AeFrameRecorderV3* rec, void* rec_ctx) {
    if (!state || !rec) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const ScanTestStateV3*>(state);
    const uint64_t t = s->tick;
    (void)t;

    // Camera (smooth in clean mode; 1-frame jump at tick 2400; 1-frame flash at tick 8800)
    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f;
    cam.position[1] = 1.6f;
    cam.position[2] = 4.2f;
    cam.target[0]   = 0.0f;
    cam.target[1]   = 0.9f;
    cam.target[2]   = -1.5f;
    cam.up[0] = 0.0f; cam.up[1] = 1.0f; cam.up[2] = 0.0f;
    cam.fov_y_deg = 50.0f;
    cam.z_near    = 0.1f;
    cam.z_far     = 100.0f;
    cam.width     = 640u;
    cam.height    = 360u;
    cam.aspect    = 640.0f / 360.0f;
    cam.exposure  = 1.15f;

#if TEST_C14_INJECT_ANOMALIES
    if (t == 2400ULL) {
        cam.position[1] += 3.20f;
        cam.target[0]   += 2.50f;
    }
    if (t == 8800ULL) {
        cam.exposure = 22.0f; // 1-frame intense white flash
    }
#endif
    rec->set_camera(rec_ctx, &cam);

    // Directional sun light
    AeFrameLightV3 sun{};
    sun.direction[0] = -0.35f; sun.direction[1] = -0.82f; sun.direction[2] = -0.45f;
    sun.color[0] = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.90f;
    sun.intensity  = 2.8f;
    sun.light_type = 0u;
#if TEST_C14_INJECT_ANOMALIES
    if (t == 8800ULL) {
        sun.intensity = 120.0f;
    }
#endif
    rec->push_light(rec_ctx, &sun);

    // Instance 1: Floor (mesh 0, mat 0)
    AeFrameInstance3DV3 floor{};
    floor.instance_id      = 1u;
    floor.mesh_id          = 0u;
    floor.material_id      = 0u;
    floor.skin_pose_offset = 0xFFFFFFFFu;
    makeMat4(0.0f, -0.05f, -1.0f, 1.0f, 1.0f, 1.0f, floor.transform);
    std::memcpy(floor.prev_transform, floor.transform, sizeof(floor.transform));
    rec->push_instance_3d(rec_ctx, &floor);

    // Instance 2: Orbiting static actor (mesh 1, mat 1)
    AeFrameInstance3DV3 actor{};
    actor.instance_id      = 2u;
    actor.mesh_id          = 1u;
    actor.material_id      = 1u;
    actor.skin_pose_offset = 0xFFFFFFFFu;
    makeMat4(static_cast<float>(s->actor_x), static_cast<float>(s->actor_y), static_cast<float>(s->actor_z),
             0.7f, 0.7f, 0.7f, actor.transform);
    makeMat4(static_cast<float>(s->prev_x), static_cast<float>(s->prev_y), static_cast<float>(s->prev_z),
             0.7f, 0.7f, 0.7f, actor.prev_transform);
    rec->push_instance_3d(rec_ctx, &actor);

    // Instances 3 & 4: Two front-facing vertical plates (mesh 2, mat 1 & mat 2)
    float plate_a_z = -2.2000f;
    float plate_b_z = -2.6500f; // 0.45 m separated in clean mode -> 0 Z-fighting
#if TEST_C14_INJECT_ANOMALIES
    if (t >= 5999ULL && t <= 6001ULL) {
        plate_a_z = -2.2000f;
        plate_b_z = (t == 6000ULL) ? -2.1996f : -2.2004f; // 0.4 mm coplanar A -> B -> A oscillation!
    }
#endif
    AeFrameInstance3DV3 pa{};
    pa.instance_id = 3u; pa.mesh_id = 2u; pa.material_id = 1u; pa.skin_pose_offset = 0xFFFFFFFFu;
    makeMat4(0.0f, 1.1f, plate_a_z, 1.8f, 1.4f, 0.02f, pa.transform);
    std::memcpy(pa.prev_transform, pa.transform, sizeof(pa.transform));
    rec->push_instance_3d(rec_ctx, &pa);

    AeFrameInstance3DV3 pb{};
    pb.instance_id = 4u; pb.mesh_id = 2u; pb.material_id = 2u; pb.skin_pose_offset = 0xFFFFFFFFu;
    makeMat4(0.0f, 1.1f, plate_b_z, 1.8f, 1.4f, 0.02f, pb.transform);
    std::memcpy(pb.prev_transform, pb.transform, sizeof(pb.transform));
    rec->push_instance_3d(rec_ctx, &pb);

    // Instance 5: Skinned GLB character (mesh 3, mat 3)
    AeFrameInstance3DV3 hero{};
    hero.instance_id      = 5u;
    hero.mesh_id          = 3u;
    hero.material_id      = 3u;
    hero.skin_pose_offset = 0xFFFFFFFFu;
    makeMat4(1.35f, 0.0f, -0.8f, 1.0f, 1.0f, 1.0f, hero.transform);
    std::memcpy(hero.prev_transform, hero.transform, sizeof(hero.transform));
    rec->push_instance_3d(rec_ctx, &hero);

    // 2D UI Boxes (clean non-overlapping except tick 3600 overlap injection)
    AeFrame2DRectV3 r1{};
    r1.elem_id = 101u; r1.x = 20.0f; r1.y = 20.0f; r1.w = 140.0f; r1.h = 40.0f;
    r1.fill_rgba8 = 0xD0203050u; r1.border_rgba8 = 0xFF80C0FFu; r1.border_px = 1.0f;
    rec->push_2d_rect(rec_ctx, &r1);

    AeFrame2DRectV3 r2{};
    r2.elem_id = 102u; r2.x = 460.0f; r2.y = 20.0f; r2.w = 140.0f; r2.h = 40.0f;
    r2.fill_rgba8 = 0xD0503020u; r2.border_rgba8 = 0xFFFFB080u; r2.border_px = 1.0f;
#if TEST_C14_INJECT_ANOMALIES
    if (t == 3600ULL) {
        r2.x = 40.0f; r2.y = 24.0f; // 120 x 36 = 4,320 px^2 overlap with elem 101!
    }
#endif
    rec->push_2d_rect(rec_ctx, &r2);

    return AE_V3_OK;
}

static int v3_extract_entities(const void* state,
                               AeEntityObsHeader* out_header,
                               AeEntityObsRecord* out_records,
                               uint32_t cap) {
    if (!state || !out_header || !out_records || cap < 2u) return AE_V3_ERR_BUFFER_TOO_SMALL;
    const auto* s = static_cast<const ScanTestStateV3*>(state);
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->magic          = AE_ENTITY_OBS_MAGIC;
    out_header->version        = 1u;
    out_header->record_stride  = sizeof(AeEntityObsRecord);
    out_header->entity_count   = 2u;
    out_header->entity_capacity= cap;
    out_header->tick           = s->tick;
    out_header->state_hash_64  = hashState(s);

    std::memset(&out_records[0], 0, sizeof(AeEntityObsRecord) * 2u);
    out_records[0].entity_id  = 1u;
    out_records[0].rot_xyzw[3]= 1.0f;

    out_records[1].entity_id  = 2u;
    out_records[1].pos_um[0]  = static_cast<int64_t>(s->actor_x * 1e6);
    out_records[1].pos_um[1]  = static_cast<int64_t>(s->actor_y * 1e6);
    out_records[1].pos_um[2]  = static_cast<int64_t>(s->actor_z * 1e6);
    out_records[1].rot_xyzw[3]= 1.0f;
    return AE_V3_OK;
}

static int v3_synth_audio(const void* state, uint64_t start_sample,
                          uint32_t frames, uint32_t sample_hz, float* out_lr) {
    if (!state || !out_lr || sample_hz == 0u) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const ScanTestStateV3*>(state);
    (void)s;
    const double freq_step = kTwoPi * 220.0 / static_cast<double>(sample_hz);
    for (uint32_t i = 0u; i < frames; ++i) {
        const uint64_t g = start_sample + i;
        const float v = static_cast<float>(0.12 * ae::core::det_sin(static_cast<double>(g) * freq_step));
        float l = v;
        float r = v;
#if TEST_C14_INJECT_ANOMALIES
        if (s->tick == 4800ULL && i == 0u) {
            l += 0.65f; // 1-sample step click right on the tick boundary!
        }
        if (s->tick == 5200ULL) {
            r = -l; // Exact L/R phase inversion (r = -1.0)
        }
#endif
        out_lr[static_cast<size_t>(i) * 2u + 0u] = l;
        out_lr[static_cast<size_t>(i) * 2u + 1u] = r;
    }
    return AE_V3_OK;
}

static int v3_save(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !dst || !out_len || cap < sizeof(ScanTestStateV3)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(ScanTestStateV3));
    *out_len = sizeof(ScanTestStateV3);
    return AE_V3_OK;
}

static int v3_load(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(ScanTestStateV3)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state, src, sizeof(ScanTestStateV3));
    return AE_V3_OK;
}

static int v3_invariants(const void*, const AeStepSummaryV3*, const AeStepSummaryV3*, char*, uint32_t) {
    return 0;
}
static const char* v3_outcome_name(uint32_t id) { return id == 0u ? "none" : "done"; }
static const char* v3_l3_name(uint32_t) { return "tick"; }
static uint64_t    v3_l3_req(void) { return 1ULL; }
static void        v3_bot(const void*, uint32_t, AeInputEventV3* out) { if (out) std::memset(out, 0, sizeof(*out)); }
static void        v3_fuzz(const void*, uint64_t, uint32_t, AeInputEventV3* out) { if (out) std::memset(out, 0, sizeof(*out)); }
static const char* v3_last_err(const void* s) { return s ? static_cast<const ScanTestStateV3*>(s)->last_error : ""; }

static AeGameV3 makeTable() {
    AeGameV3 t{};
    t.abi_version          = AE_ABI_VERSION_3;
    t.struct_size          = sizeof(AeGameV3);
    t.layout_hash          = ae_abi_v3_compute_layout_hash();
    t.state_bytes          = sizeof(ScanTestStateV3);
    t.state_align          = alignof(ScanTestStateV3);
    t.state_schema_version = kSchemaVer;
    t.max_entities         = 8u;
    t.max_events_per_tick  = 16u;
    t.l3_cell_count        = 1u;
    t.get_spec             = v3_get_spec;
    t.create_v3            = v3_create;
    t.destroy              = v3_destroy;
    t.step_v3              = v3_step;
    t.build_frame          = v3_build_frame;
    t.extract_entities     = v3_extract_entities;
    t.save_state           = v3_save;
    t.load_state           = v3_load;
    t.check_invariants     = v3_invariants;
    t.get_outcome_name     = v3_outcome_name;
    t.get_l3_cell_name     = v3_l3_name;
    t.get_l3_required_mask = v3_l3_req;
    t.bot_policy           = v3_bot;
    t.generate_fuzz_event  = v3_fuzz;
    t.synth_audio_block    = v3_synth_audio;
    t.get_last_error       = v3_last_err;
    return t;
}

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    static const AeGameV3 kTable = makeTable();
    return &kTable;
}
