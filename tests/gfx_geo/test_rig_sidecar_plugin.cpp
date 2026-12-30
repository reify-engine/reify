// tests/gfx_geo/test_rig_sidecar_plugin.cpp
// Minimal deterministic ABI v3 + ae_rig_pose_v1 test plugin for visual diagnostic parity tests.
// Compiled in three variants via -DTEST_RIG_VARIANT={0,1,2}:
//   0 = baseline (actor at origin via identity bones, morph[0] = 0.35, HUD "HUD_ALPHA")
//   1 = identical state_hash & build_frame, rig translates actor +50m off-screen + morph[0] = 0.95
//   2 = identical 3D scene & rig as variant 0, HUD text changed to "ZZZZZZZZZ"

#include "ae/abi_v3.h"
#include "ae/rig_pose_v1.h"

#include <cstdint>
#include <cstring>

#ifndef TEST_RIG_VARIANT
#define TEST_RIG_VARIANT 0
#endif

namespace {

constexpr uint32_t kMagic         = 0x52494754u;
constexpr uint32_t kSchemaVersion = 1u;
constexpr uint32_t kBoneCount     = 8u;
constexpr uint32_t kMorphCount    = 3u;

struct alignas(64) TestRigState {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    uint64_t state_hash_64;
    uint8_t  _pad[32];
};
static_assert(sizeof(TestRigState) == 64);

struct RigScratch {
    AeRigInstanceOverrideV1 ov[1];
    AeRigDualQuatV1         cb[kBoneCount];
    AeRigDualQuatV1         pb[kBoneCount];
    float                   cm[kMorphCount];
    float                   pm[kMorphCount];
};

static uint64_t compute_state_hash(uint64_t seed, uint64_t tick) noexcept {
    uint64_t h = 14695981039346656037ULL;
    h = ae_abi_v2_fnv_mix(h, seed);
    h = ae_abi_v2_fnv_mix(h, tick);
    return h;
}

static void set_mat4_trs(float m[16], float sx, float sy, float sz, float tx, float ty, float tz) noexcept {
    std::memset(m, 0, sizeof(float) * 16u);
    m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1.0f;
    m[12] = tx; m[13] = ty; m[14] = tz;
}

static AeRigDualQuatV1 make_translation_dq(float tx, float ty, float tz) noexcept {
    AeRigDualQuatV1 dq{};
    dq.real[0] = 0.0f; dq.real[1] = 0.0f; dq.real[2] = 0.0f; dq.real[3] = 1.0f;
    dq.dual[0] = 0.5f * tx;
    dq.dual[1] = 0.5f * ty;
    dq.dual[2] = 0.5f * tz;
    dq.dual[3] = 0.0f;
    return dq;
}

static void g_get_spec(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 42ULL;
    out->state_bytes          = sizeof(TestRigState);
    out->state_align          = alignof(TestRigState);
    out->state_schema_version = kSchemaVersion;
    out->max_entities         = 8u;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = 8u;
    out->render_width         = 640u;
    out->render_height        = 360u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags            = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI;
    out->coords                      = ae_coord_contract_default();
    out->clock.tick_num              = 1u;
    out->clock.tick_den              = 60u;
    out->clock.sub_sim_divisor       = 1u;
    out->clock.audio_sample_hz       = 48000u;
    out->clock.audio_block_frames    = 512u;
    std::memcpy(out->game_id, "test_rig_sidecar", 17u);
    std::memcpy(out->version, "1.0.0", 6u);
}

static int g_create(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<TestRigState*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->magic          = kMagic;
    s->schema_version = kSchemaVersion;
    s->seed           = seed;
    s->tick           = 0ULL;
    s->state_hash_64  = compute_state_hash(seed, 0ULL);
    return AE_V3_OK;
}

static void g_destroy(void*) {}

static int g_step(void* state, const AeInputEventV3*, uint32_t,
                  const uint8_t*, uint32_t, const AeHostSpeedV3*,
                  AeStepSummaryV3* out_summary, AeCommandResultV3*, uint32_t* io_cmd_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<TestRigState*>(state);
    s->tick += 1ULL;
    s->state_hash_64 = compute_state_hash(s->seed, s->tick);
    if (io_cmd_count) *io_cmd_count = 0u;
    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->state_hash_64        = s->state_hash_64;
    out_summary->audio_sample_cursor  = s->tick * 800ULL;
    out_summary->l3_event_mask        = 1ULL;
    out_summary->exec_state           = AE_EXEC_RUNNING;
    out_summary->entity_count         = 1u;
    out_summary->sub_sim_stepped      = 1u;
    out_summary->speed_num            = 1u;
    out_summary->speed_den            = 1u;
    out_summary->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_summary->state_schema_version = kSchemaVersion;
    return AE_V3_OK;
}

static int g_build_frame(const void* state, const void*, double,
                         const AeFrameRecorderV3* rec, void* ctx) {
    if (!state || !rec) return AE_V3_ERR_INVALID_ARG;
    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 1.6f; cam.position[2] = 5.5f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.9f; cam.target[2]   = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 45.0f;
        cam.z_near      = 0.1f;
        cam.z_far       = 200.0f;
        cam.width       = 640u;
        cam.height      = 360u;
        cam.aspect      = 640.0f / 360.0f;
        cam.exposure    = 1.1f;
        rec->set_camera(ctx, &cam);
    }
    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.direction[0] = -0.35f; sun.direction[1] = -0.85f; sun.direction[2] = -0.38f;
        sun.color[0] = 1.0f; sun.color[1] = 0.97f; sun.color[2] = 0.92f;
        sun.intensity = 3.0f;
        sun.light_type = 0u;
        rec->push_light(ctx, &sun);
    }
    if (rec->push_instance_3d) {
        // Floor plane
        AeFrameInstance3DV3 floor_inst{};
        floor_inst.instance_id      = 1u;
        floor_inst.mesh_id          = 1u;
        floor_inst.material_id      = 1u;
        floor_inst.skin_pose_offset = 0xFFFFFFFFu;
        floor_inst.flags            = 3u;
        set_mat4_trs(floor_inst.transform,      1.0f, 1.0f, 1.0f, 0.0f, -0.05f, 0.0f);
        set_mat4_trs(floor_inst.prev_transform, 1.0f, 1.0f, 1.0f, 0.0f, -0.05f, 0.0f);
        rec->push_instance_3d(ctx, &floor_inst);

        // Skinned actor (identical transform across all variants; only rig sidecar moves it in variant 1)
        AeFrameInstance3DV3 actor{};
        actor.instance_id      = 101u;
        actor.mesh_id          = 0u;
        actor.material_id      = 0u;
        actor.skin_pose_offset = 0xFFFFFFFFu;
        actor.flags            = 3u;
        set_mat4_trs(actor.transform,      1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f);
        set_mat4_trs(actor.prev_transform, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f);
        rec->push_instance_3d(ctx, &actor);
    }
    if (rec->push_2d_rect) {
        AeFrame2DRectV3 bg{};
        bg.elem_id          = 10u;
        bg.x                = 20.0f;
        bg.y                = 20.0f;
        bg.w                = 380.0f;
        bg.h                = 72.0f;
        bg.fill_rgba8       = 0xFF141820u;
        bg.border_rgba8     = 0xFFFFFFFFu;
        bg.border_px        = 1.0f;
        bg.corner_radius_px = 4.0f;
        rec->push_2d_rect(ctx, &bg);
    }
    if (rec->push_2d_text_utf8) {
#if TEST_RIG_VARIANT == 2
        static constexpr const char kHudText[] = "WWWWWWWWWW";
#else
        static constexpr const char kHudText[] = "HUD_ALPHA1";
#endif
        AeFrame2DTextV3 txt{};
        txt.elem_id       = 11u;
        txt.x             = 32.0f;
        txt.y             = 32.0f;
        txt.max_w         = 356.0f;
        txt.max_h         = 52.0f;
        txt.font_px       = 40.0f;
        txt.color_rgba8   = 0xFFFFFFFFu;
        txt.text_byte_len = static_cast<uint32_t>(sizeof(kHudText) - 1u);
        rec->push_2d_text_utf8(ctx, &txt, kHudText);
    }
    return AE_V3_OK;
}

static int g_extract_entities(const void* buf, AeEntityObsHeader* hdr,
                              AeEntityObsRecord* recs, uint32_t cap) {
    if (!buf || !hdr) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const TestRigState*>(buf);
    const AeCoordContract cc = ae_coord_contract_default();
    std::memset(hdr, 0, sizeof(*hdr));
    hdr->magic            = AE_ENTITY_OBS_MAGIC;
    hdr->version          = AE_ENTITY_OBS_VERSION;
    hdr->record_stride    = sizeof(AeEntityObsRecord);
    hdr->entity_count     = 1u;
    hdr->entity_capacity  = cap;
    hdr->coord_handedness = cc.handedness;
    hdr->coord_up_axis    = cc.up_axis;
    hdr->coord_cam_fwd    = cc.camera_forward;
    hdr->tick             = s->tick;
    hdr->total_byte_len   = sizeof(*hdr) + sizeof(AeEntityObsRecord);
    hdr->state_hash_64    = s->state_hash_64;
    if (!recs || cap < 1u) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memset(recs, 0, sizeof(AeEntityObsRecord));
    recs[0].entity_id   = 101u;
    recs[0].group_id    = 1u;
    recs[0].health      = 100;
    recs[0].max_health  = 100;
    recs[0].rot_xyzw[3] = 1.0f;
    return AE_V3_OK;
}

static int g_save_state(const void* buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!buf || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(TestRigState);
    if (!dst || cap < sizeof(TestRigState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, buf, sizeof(TestRigState));
    return AE_V3_OK;
}

static int g_load_state(void* buf, const uint8_t* src, uint32_t len) {
    if (!buf || !src || len != sizeof(TestRigState)) return AE_V3_ERR_INVALID_ARG;
    const auto* cand = reinterpret_cast<const TestRigState*>(src);
    if (cand->magic != kMagic || cand->schema_version != kSchemaVersion) {
        return AE_V3_ERR_CORRUPT_STATE;
    }
    std::memcpy(buf, src, sizeof(TestRigState));
    return AE_V3_OK;
}

static int g_check_invariants(const void*, const AeStepSummaryV3*, const AeStepSummaryV3*, char*, uint32_t) {
    return AE_V3_OK;
}

static const char* g_outcome_name(uint32_t) { return "ongoing"; }
static const char* g_l3_name(uint32_t) { return "tick"; }
static uint64_t g_l3_mask(void) { return 1ULL; }
static void g_bot_policy(const void*, uint32_t, AeInputEventV3* out_ev) {
    if (out_ev) std::memset(out_ev, 0, sizeof(*out_ev));
}
static void g_fuzz_event(const void*, uint64_t, uint32_t, AeInputEventV3* out_ev) {
    if (out_ev) std::memset(out_ev, 0, sizeof(*out_ev));
}
static int g_extract_step_events(const void*, AeHudSlotV2*, uint32_t* io_hud,
                                 AeContactEventV2*, uint32_t* io_contacts,
                                 AeAudioEventV3*, uint32_t* io_audio) {
    if (io_hud) *io_hud = 0u;
    if (io_contacts) *io_contacts = 0u;
    if (io_audio) *io_audio = 0u;
    return AE_V3_OK;
}
static int g_synth_audio(const void*, uint64_t, uint32_t frames, uint32_t, float* pcm) {
    if (pcm && frames > 0u) std::memset(pcm, 0, sizeof(float) * 2u * frames);
    return AE_V3_OK;
}
static const char* g_last_error(const void*) { return ""; }

static int g_query_rig(const void* state, const void*, double,
                       AeRigFrameDescV1* out, void* scratch, uint32_t scratch_bytes) {
    if (!state || !out || !scratch) return AE_RIG_POSE_ERR_NULL;
    if (scratch_bytes < sizeof(RigScratch)) return AE_RIG_POSE_ERR_BUFFER_TOO_SMALL;
    auto* lay = static_cast<RigScratch*>(scratch);
    std::memset(lay, 0, sizeof(*lay));

#if TEST_RIG_VARIANT == 1
    const float tx = 50.0f;
    const float m0 = 0.95f;
#else
    const float tx = 0.0f;
    const float m0 = 0.35f;
#endif
    for (uint32_t b = 0u; b < kBoneCount; ++b) {
        lay->cb[b] = make_translation_dq(tx, 0.0f, 0.0f);
        lay->pb[b] = make_translation_dq(tx, 0.0f, 0.0f);
    }
    lay->cm[0] = m0;   lay->cm[1] = 0.20f; lay->cm[2] = 0.10f;
    lay->pm[0] = m0;   lay->pm[1] = 0.20f; lay->pm[2] = 0.10f;

    constexpr uint32_t kFlags = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE |
                                AE_RIG_OVERRIDE_HAS_PREV_PALETTE |
                                AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS |
                                AE_RIG_OVERRIDE_HAS_PREV_MORPH;
    lay->ov[0] = {101u, AE_RIG_POSE_INVALID_INDEX, 0u, kFlags,
                  0u, 0u, kBoneCount, -1, 0u, 0u,
                  0u, 0u, static_cast<uint16_t>(kMorphCount), 0u};

    std::memset(out, 0, sizeof(*out));
    out->override_count     = 1u;
    out->curr_bone_count    = kBoneCount;
    out->prev_bone_count    = kBoneCount;
    out->morph_weight_count = kMorphCount;
    out->prev_morph_count   = kMorphCount;
    out->overrides          = lay->ov;
    out->curr_bones         = lay->cb;
    out->prev_bones         = lay->pb;
    out->morph_weights      = lay->cm;
    out->prev_morph_weights = lay->pm;
    out->pose_hash_64       = ae_rig_frame_desc_v1_hash(out);
    return AE_RIG_POSE_OK;
}

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    static AeGameV3 api{};
    static bool init = false;
    if (!init) {
        api.abi_version          = AE_ABI_VERSION_3;
        api.struct_size          = sizeof(AeGameV3);
        api.layout_hash          = ae_abi_v3_compute_layout_hash();
        api.state_bytes          = sizeof(TestRigState);
        api.state_align          = alignof(TestRigState);
        api.state_schema_version = kSchemaVersion;
        api.max_entities         = 8u;
        api.max_events_per_tick  = 8u;
        api.l3_cell_count        = 1u;
        api.get_spec             = g_get_spec;
        api.create_v3            = g_create;
        api.destroy              = g_destroy;
        api.step_v3              = g_step;
        api.build_frame          = g_build_frame;
        api.extract_entities     = g_extract_entities;
        api.save_state           = g_save_state;
        api.load_state           = g_load_state;
        api.check_invariants     = g_check_invariants;
        api.get_outcome_name     = g_outcome_name;
        api.get_l3_cell_name     = g_l3_name;
        api.get_l3_required_mask = g_l3_mask;
        api.bot_policy           = g_bot_policy;
        api.generate_fuzz_event  = g_fuzz_event;
        api.extract_step_events  = g_extract_step_events;
        api.synth_audio_block    = g_synth_audio;
        api.get_last_error       = g_last_error;
        init = true;
    }
    return &api;
}

extern "C" const AeRigPoseV1* ae_rig_pose_v1_entry(void) {
    static AeRigPoseV1 rig{};
    static bool init = false;
    if (!init) {
        rig.rig_version     = AE_RIG_POSE_V1_VERSION;
        rig.struct_size     = sizeof(AeRigPoseV1);
        rig.layout_hash     = ae_rig_pose_v1_compute_layout_hash();
        rig.v3_layout_hash  = ae_abi_v3_compute_layout_hash();
        rig.max_bones       = kBoneCount;
        rig.scratch_bytes   = static_cast<uint32_t>(sizeof(RigScratch));
        rig.query_frame_rig = g_query_rig;
        init = true;
    }
    return &rig;
}
