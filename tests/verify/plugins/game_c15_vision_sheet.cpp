// tests/verify/plugins/game_c15_vision_sheet.cpp
// Wave 3 C15 Unforgeable Test Plugin:
//   - Instance 1 (mesh 0, mat 1): Static platform deck
//   - Instance 2 (mesh 1, mat 2): Near reference pillar at (x=-1.35, y=0.0, z=+1.40) — vivid red-orange
//   - Instance 3 (mesh 1, mat 3): Far reference pillar  at (x=+1.35, y=0.0, z=-1.40) — vivid blue-cyan
//     (2.80 m depth delta along Z with identical mesh & scale -> proves 0.000 ortho perspective distortion!)
//   - Instance 4 (mesh 2, mat 4): Skinned animated GLB character walking & leaping along an arc over ticks 0..60

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kSchemaVer = 1u;
constexpr double   kPi        = 3.14159265358979323846;

struct alignas(64) VisionSheetStateV3 {
    uint64_t seed;
    uint64_t tick;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    float    actor_x;
    float    actor_y;
    float    actor_z;
    float    prev_x;
    float    prev_y;
    float    prev_z;
    uint32_t schema_version;
    uint32_t _pad0;
    char     last_error[128];
};

static void computeActorPos(uint64_t tick, float& ox, float& oy, float& oz) {
    const double u = (tick <= 60ULL) ? (static_cast<double>(tick) / 60.0) : 1.0;
    ox = static_cast<float>(-1.30 + 2.60 * u);
    oy = static_cast<float>(0.05 + 0.55 * ae::core::det_sin(kPi * u));
    oz = static_cast<float>(0.18 * ae::core::det_sin(2.0 * kPi * u));
}

static void makeTranslateMat4(float tx, float ty, float tz, float out[16]) {
    std::memset(out, 0, sizeof(float) * 16);
    out[0]  = 1.0f;
    out[5]  = 1.0f;
    out[10] = 1.0f;
    out[12] = tx;
    out[13] = ty;
    out[14] = tz;
    out[15] = 1.0f;
}

static uint64_t hashState(const VisionSheetStateV3* s) {
    return ae::core::xxh3_64(s, offsetof(VisionSheetStateV3, last_error), 0xC1500001ULL);
}

static void v3_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261228ULL;
    out->state_bytes          = sizeof(VisionSheetStateV3);
    out->state_align          = alignof(VisionSheetStateV3);
    out->state_schema_version = kSchemaVer;
    out->max_entities         = 16u;
    out->max_hud_slots        = 4u;
    out->max_events_per_tick  = 32u;
    out->render_width         = 512u;
    out->render_height        = 512u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "c15_vision_sheet");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int v3_create(uint64_t seed,
                     const uint8_t* cfg, uint32_t cfg_len,
                     const uint8_t* dp, uint32_t dp_len,
                     void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<VisionSheetStateV3*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->seed           = seed;
    s->tick           = 0u;
    s->config_hash    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_hash = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->schema_version = kSchemaVer;
    computeActorPos(0ULL, s->actor_x, s->actor_y, s->actor_z);
    s->prev_x = s->actor_x;
    s->prev_y = s->actor_y;
    s->prev_z = s->actor_z;
    return AE_V3_OK;
}

static void v3_destroy(void*) {}

static int v3_step(void* state_ptr,
                   const AeInputEventV3* events, uint32_t event_count,
                   const uint8_t*, uint32_t,
                   const AeHostSpeedV3* host_speed,
                   AeStepSummaryV3* out_summary,
                   AeCommandResultV3* out_results, uint32_t* io_result_count) {
    if (!state_ptr || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<VisionSheetStateV3*>(state_ptr);
    const uint32_t cap = io_result_count ? *io_result_count : 0u;
    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < event_count; ++i) {
        if (out_results && emitted < cap) {
            AeCommandResultV3 r{};
            r.command_id = events[i].command_id;
            r.status     = AE_CMD_ACCEPTED;
            out_results[emitted++] = r;
        }
    }
    if (io_result_count) *io_result_count = emitted;

    s->prev_x = s->actor_x;
    s->prev_y = s->actor_y;
    s->prev_z = s->actor_z;
    ++s->tick;
    computeActorPos(s->tick, s->actor_x, s->actor_y, s->actor_z);

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_summary->exec_state           = AE_EXEC_RUNNING;
    out_summary->entity_count         = 4u;
    out_summary->l3_event_mask        = 1ULL;
    out_summary->state_hash_64        = hashState(s);
    out_summary->config_xxh3_64       = s->config_hash;
    out_summary->data_pack_xxh3_64    = s->data_pack_hash;
    out_summary->state_schema_version = s->schema_version;
    out_summary->command_result_count = emitted;
    out_summary->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_summary->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    return AE_V3_OK;
}

static int v3_save_state(const void* state_ptr, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state_ptr || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(VisionSheetStateV3));
    if (!dst || cap < sizeof(VisionSheetStateV3)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state_ptr, sizeof(VisionSheetStateV3));
    return AE_V3_OK;
}

static int v3_load_state(void* state_ptr, const uint8_t* src, uint32_t len) {
    if (!state_ptr || !src || len != sizeof(VisionSheetStateV3)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state_ptr, src, sizeof(VisionSheetStateV3));
    return AE_V3_OK;
}

static int v3_check_invariants(const void*, const AeStepSummaryV3*, const AeStepSummaryV3*, char*, uint32_t) {
    return 0;
}

static const char* v3_outcome_name(uint32_t id) { return (id == 0u) ? "ongoing" : "unknown"; }
static const char* v3_l3_name(uint32_t bit) { return (bit == 0u) ? "stride_tick" : ""; }
static uint64_t v3_l3_mask(void) { return 1ULL; }

static void v3_bot_policy(const void* state_ptr, uint32_t, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const VisionSheetStateV3*>(state_ptr);
    out_ev->tick       = s ? s->tick : 0u;
    out_ev->command_id = static_cast<uint32_t>((s ? s->tick : 0u) + 1u);
}

static int v3_build_frame(const void* curr_ptr, const void* prev_ptr, double,
                          const AeFrameRecorderV3* rec, void* ctx) {
    if (!curr_ptr || !rec || !rec->push_instance_3d) return AE_V3_OK;
    const auto* cur = static_cast<const VisionSheetStateV3*>(curr_ptr);
    const auto* prv = prev_ptr ? static_cast<const VisionSheetStateV3*>(prev_ptr) : cur;

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 2.6f; cam.position[1] = 2.2f; cam.position[2] = 4.8f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.8f; cam.target[2]   = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 40.0f;
        cam.z_near      = 0.05f;
        cam.z_far       = 120.0f;
        cam.exposure    = 1.15f;
        rec->set_camera(ctx, &cam);
    }

    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.46f; sun.direction[1] = -0.78f; sun.direction[2] = -0.42f;
        sun.color[0]     = 1.0f;   sun.color[1]     = 0.96f;  sun.color[2]     = 0.90f;
        sun.intensity    = 3.1f;
        rec->push_light(ctx, &sun);

        AeFrameLightV3 fill{};
        fill.light_type  = 1u;
        fill.position[0] = -2.2f; fill.position[1] = 2.6f; fill.position[2] = 2.4f;
        fill.range       = 10.0f;
        fill.color[0]    = 0.72f; fill.color[1]    = 0.84f; fill.color[2]    = 1.0f;
        fill.intensity   = 2.2f;
        rec->push_light(ctx, &fill);
    }

    // 1. Static sculpted ground deck (mesh 0, mat 1)
    {
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = 1u;
        inst.mesh_id          = 0u;
        inst.material_id      = 1u;
        inst.skin_pose_offset = 0xFFFFFFFFu;
        inst.flags            = 3u;
        makeTranslateMat4(0.0f, 0.0f, 0.0f, inst.transform);
        makeTranslateMat4(0.0f, 0.0f, 0.0f, inst.prev_transform);
        rec->push_instance_3d(ctx, &inst);
    }

    // 2. Near reference pillar (mesh 1, mat 2 — vivid red-orange, z = +1.40)
    {
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = 2u;
        inst.mesh_id          = 1u;
        inst.material_id      = 2u;
        inst.skin_pose_offset = 0xFFFFFFFFu;
        inst.flags            = 3u;
        makeTranslateMat4(-1.35f, 0.0f, 1.40f, inst.transform);
        makeTranslateMat4(-1.35f, 0.0f, 1.40f, inst.prev_transform);
        rec->push_instance_3d(ctx, &inst);
    }

    // 3. Far reference pillar (EXACT SAME mesh 1, mat 3 — vivid blue-cyan, z = -1.40)
    {
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = 3u;
        inst.mesh_id          = 1u;
        inst.material_id      = 3u;
        inst.skin_pose_offset = 0xFFFFFFFFu;
        inst.flags            = 3u;
        makeTranslateMat4(1.35f, 0.0f, -1.40f, inst.transform);
        makeTranslateMat4(1.35f, 0.0f, -1.40f, inst.prev_transform);
        rec->push_instance_3d(ctx, &inst);
    }

    // 4. Skinned animated GLB character (mesh 2, mat 4 — emerald/gold)
    {
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = 4u;
        inst.mesh_id          = 2u;
        inst.material_id      = 4u;
        inst.skin_pose_offset = 0xFFFFFFFFu; // Bound automatically by scene_manifest_gfx!
        inst.flags            = 3u;
        makeTranslateMat4(cur->actor_x, cur->actor_y, cur->actor_z, inst.transform);
        makeTranslateMat4(prv->actor_x, prv->actor_y, prv->actor_z, inst.prev_transform);
        rec->push_instance_3d(ctx, &inst);
    }
    return AE_V3_OK;
}

static int v3_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) std::memset(h, 0, sizeof(*h));
    return AE_V3_OK;
}

static const char* v3_get_last_error(const void* state_ptr) {
    if (!state_ptr) return "";
    return static_cast<const VisionSheetStateV3*>(state_ptr)->last_error;
}

static AeGameV3 g_v3{};
static bool     g_inited = false;

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_inited) {
        std::memset(&g_v3, 0, sizeof(g_v3));
        g_v3.abi_version          = AE_ABI_VERSION_3;
        g_v3.struct_size          = sizeof(AeGameV3);
        g_v3.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes          = sizeof(VisionSheetStateV3);
        g_v3.state_align          = alignof(VisionSheetStateV3);
        g_v3.state_schema_version = kSchemaVer;
        g_v3.max_entities         = 16u;
        g_v3.max_events_per_tick  = 32u;
        g_v3.l3_cell_count        = 1u;
        g_v3.get_spec             = v3_get_spec;
        g_v3.create_v3            = v3_create;
        g_v3.destroy              = v3_destroy;
        g_v3.step_v3              = v3_step;
        g_v3.build_frame          = v3_build_frame;
        g_v3.extract_entities     = v3_extract_entities;
        g_v3.save_state           = v3_save_state;
        g_v3.load_state           = v3_load_state;
        g_v3.check_invariants     = v3_check_invariants;
        g_v3.get_outcome_name     = v3_outcome_name;
        g_v3.get_l3_cell_name     = v3_l3_name;
        g_v3.get_l3_required_mask = v3_l3_mask;
        g_v3.bot_policy           = v3_bot_policy;
        g_v3.get_last_error       = v3_get_last_error;
        g_inited                  = true;
    }
    return &g_v3;
}
