/*
 * include/ae/abi_v3.h — Frozen Engine-Neutral Binary C23/C++23 Engine ABI (v3)
 *
 * Design invariants:
 *   1. Zero implicit compiler padding (-Wall -Wextra -Werror -Wpadded clean in C23 and C++23
 *      under both Clang 18 and GCC 13, 100% identical layout_hash across all 4 combinations).
 *   2. Explicit creation contract (create_v3) taking opaque config_bytes & data_pack_bytes;
 *      engine never interprets game vocabulary and seals both XXH3-64 hashes in tape & receipt.
 *   3. Complete separation of execution state (AeExecStateV3: RUNNING/PAUSED/FINISHED/ERROR)
 *      and game-defined outcome_id (0=none, 1..N=free game definition + get_outcome_name).
 *   4. Lossless N-event input stream per tick (AeInputEventV3 + contiguous payload_bytes;
 *      truncation is a hard error) + per-command result & rejection diagnostics (AeCommandResultV3).
 *   5. Fixed rational sim clock (AeRationalClock) + host speed metadata (0x/1x/2x/4x) +
 *      deterministic paused command handling (apply_paused_command or resume-tick queue).
 *   6. Unified 3D/2D/Audio frame submission contract (build_frame + AeFrameRecorderV3) with
 *      explicit uint64_t cause_event_id on every audio event.
 *   7. Versioned state persistence & migration (state_schema_version + save_state/load_state/migrate)
 *      with atomic staging helper that never overwrites live state on failure.
 */
#ifndef AE_ABI_V3_H
#define AE_ABI_V3_H

#include "ae/abi_v2.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AE_ABI_VERSION_3           3u
#define AE_GAME_V3_SYMBOL          "ae_game_v3_entry"
#define AE_FRAME_RECORDER_V3_VER   1u
#define AE_INPUT_TAPE_V3_MAGIC     "AEI3TAPE"
#define AE_INPUT_TAPE_V3_VERSION   3u

/* Hard error codes (never silent truncation) */
#define AE_V3_OK                   0
#define AE_V3_ERR_INVALID_ARG     -1
#define AE_V3_ERR_STATE_ALIGN     -2
#define AE_V3_ERR_TRUNCATION      -10
#define AE_V3_ERR_BUFFER_TOO_SMALL -11
#define AE_V3_ERR_UNSUPPORTED_VER -12
#define AE_V3_ERR_CORRUPT_STATE   -13
#define AE_V3_ERR_PAUSED_REJECTED -14

/* =========================================================================
 * 1. Execution State vs Game Outcome Separation
 * ========================================================================= */
typedef enum AeExecStateV3 {
    AE_EXEC_RUNNING  = 0u,
    AE_EXEC_PAUSED   = 1u,
    AE_EXEC_FINISHED = 2u,
    AE_EXEC_ERROR    = 3u
} AeExecStateV3;

typedef enum AeCommandStatusV3 {
    AE_CMD_ACCEPTED = 0u,
    AE_CMD_REJECTED = 1u
} AeCommandStatusV3;

/* Explicit render provenance (replaces fake Depth=1.0/ObjectID=1 fills) */
typedef enum AeRenderSourceKind {
    AE_RENDER_SOURCE_UNOBSERVED = 0u,
    AE_RENDER_SOURCE_CPU_REF    = 1u,
    AE_RENDER_SOURCE_GPU_REAL   = 2u
} AeRenderSourceKind;

/* Capability bitmask hints declared in AeGameSpecV3.capability_flags */
#define AE_CAP_BIT_3D_SCENE          (1u << 0)
#define AE_CAP_BIT_GROUND_CONTACT    (1u << 1)
#define AE_CAP_BIT_TEXT_UI           (1u << 2)
#define AE_CAP_BIT_AUDIO             (1u << 3)
#define AE_CAP_BIT_VERSUS_BALANCE    (1u << 4)
#define AE_CAP_BIT_CUSTOM_INVARIANTS (1u << 5)

/* =========================================================================
 * 2. AeHostSpeedV3 (16 bytes, align 8)
 *    speed_num = 0 means PAUSED; otherwise rational host speed (1/1, 2/1, 4/1, ...).
 * ========================================================================= */
typedef struct AeHostSpeedV3 {
    alignas(8) uint32_t speed_num;
    uint32_t speed_den;
    uint32_t paused_flag;
    uint32_t _pad0;
} AeHostSpeedV3;

static_assert(sizeof(AeHostSpeedV3) == 16, "AeHostSpeedV3 size must be 16");
static_assert(alignof(AeHostSpeedV3) == 8, "AeHostSpeedV3 align must be 8");
static_assert(offsetof(AeHostSpeedV3, speed_num) == 0, "AeHostSpeedV3.speed_num");
static_assert(offsetof(AeHostSpeedV3, speed_den) == 4, "AeHostSpeedV3.speed_den");
static_assert(offsetof(AeHostSpeedV3, paused_flag) == 8, "AeHostSpeedV3.paused_flag");
static_assert(offsetof(AeHostSpeedV3, _pad0) == 12, "AeHostSpeedV3._pad0");

static inline AeHostSpeedV3 ae_host_speed_v3_make(uint32_t num, uint32_t den) {
    AeHostSpeedV3 s;
    s.speed_num   = num;
    s.speed_den   = (den == 0u) ? 1u : den;
    s.paused_flag = (num == 0u) ? 1u : 0u;
    s._pad0       = 0u;
    return s;
}

static inline bool ae_host_speed_v3_is_valid(const AeHostSpeedV3* s) {
    if (!s || s->speed_den == 0u || s->_pad0 != 0u) return false;
    if (s->speed_num == 0u && s->paused_flag == 0u) return false;
    if (s->speed_num > 0u && s->paused_flag != 0u) return false;
    return true;
}

/* =========================================================================
 * 3. AeInputEventV3 (64 bytes, align 8) — Lossless N-event per tick
 *
 * Tick indexing contract (0-based input vs 1-based post-step summary):
 *   - AeInputEventV3.tick is 0-based: it identifies the pre-step tick index at
 *     which the command enters `step_v3()` (first step = 0, ninth step = 8).
 *   - AeStepSummaryV3.tick is 1-based: it is the post-step committed tick count
 *     returned after `step_v3()` advances the simulation (`++state->tick`).
 *   - Concrete example (60 Hz / 48 kHz = 800 stereo frames/tick):
 *       tape.tick = 8  (0-based, 9th step input, sample offset 8 * 800 = 6400)
 *       -> step_summary.tick = 9 (1-based committed tick after 9th step)
 *       -> cause_event_id = (9ULL << 32) | (uint64_t)ev.command_id
 * ========================================================================= */
typedef struct AeInputEventV3 {
    alignas(8) uint64_t tick; /* 0-based pre-step tick index (e.g. tape.tick=8 -> step_summary.tick=9) */
    uint32_t source;
    uint32_t command_id;
    uint32_t action;
    uint32_t flags;
    int64_t  v[4];
    uint32_t payload_offset;
    uint32_t payload_len;
} AeInputEventV3;

static_assert(sizeof(AeInputEventV3) == 64, "AeInputEventV3 size must be 64");
static_assert(alignof(AeInputEventV3) == 8, "AeInputEventV3 align must be 8");
static_assert(offsetof(AeInputEventV3, tick) == 0, "AeInputEventV3.tick");
static_assert(offsetof(AeInputEventV3, source) == 8, "AeInputEventV3.source");
static_assert(offsetof(AeInputEventV3, command_id) == 12, "AeInputEventV3.command_id");
static_assert(offsetof(AeInputEventV3, action) == 16, "AeInputEventV3.action");
static_assert(offsetof(AeInputEventV3, flags) == 20, "AeInputEventV3.flags");
static_assert(offsetof(AeInputEventV3, v) == 24, "AeInputEventV3.v");
static_assert(offsetof(AeInputEventV3, payload_offset) == 56, "AeInputEventV3.payload_offset");
static_assert(offsetof(AeInputEventV3, payload_len) == 60, "AeInputEventV3.payload_len");

/* =========================================================================
 * 4. AeCommandResultV3 (144 bytes, align 16) — Per-command accept/reject reason
 * ========================================================================= */
typedef struct AeCommandResultV3 {
    alignas(16) uint32_t command_id;
    uint32_t status;       /* 0 = AE_CMD_ACCEPTED, 1 = AE_CMD_REJECTED */
    uint32_t reject_code;
    uint32_t _pad;
    char     diag_field[32];
    char     diag_msg[96];
} AeCommandResultV3;

static_assert(sizeof(AeCommandResultV3) == 144, "AeCommandResultV3 size must be 144");
static_assert(alignof(AeCommandResultV3) == 16, "AeCommandResultV3 align must be 16");
static_assert(offsetof(AeCommandResultV3, command_id) == 0, "AeCommandResultV3.command_id");
static_assert(offsetof(AeCommandResultV3, status) == 4, "AeCommandResultV3.status");
static_assert(offsetof(AeCommandResultV3, reject_code) == 8, "AeCommandResultV3.reject_code");
static_assert(offsetof(AeCommandResultV3, _pad) == 12, "AeCommandResultV3._pad");
static_assert(offsetof(AeCommandResultV3, diag_field) == 16, "AeCommandResultV3.diag_field");
static_assert(offsetof(AeCommandResultV3, diag_msg) == 48, "AeCommandResultV3.diag_msg");

/* =========================================================================
 * 5. AeStepSummaryV3 (96 bytes, align 16)
 *    `tick` is 1-based post-step committed tick count: executing the input batch
 *    stamped `AeInputEventV3.tick = 8` (0-based) produces `AeStepSummaryV3.tick = 9`
 *    (with causal tag e.g. `cause_event_id = (9ULL << 32) | cmd_id`).
 * ========================================================================= */
typedef struct AeStepSummaryV3 {
    alignas(16) uint64_t tick; /* 1-based post-step committed tick count (first step -> 1, tape.tick=8 -> 9) */
    uint64_t state_hash_64;
    uint64_t audio_sample_cursor;
    uint64_t l3_event_mask;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint32_t exec_state;           /* AeExecStateV3 */
    uint32_t outcome_id;           /* 0 = none/ongoing, 1..N = game-defined */
    uint32_t entity_count;
    uint32_t audio_blocks_due;
    uint32_t sub_sim_stepped;
    uint32_t command_result_count;
    uint32_t violation_flags;
    uint32_t status_flags;
    uint32_t speed_num;
    uint32_t speed_den;
    int32_t  elapsed_ms;
    uint32_t state_schema_version;
} AeStepSummaryV3;

static_assert(sizeof(AeStepSummaryV3) == 96, "AeStepSummaryV3 size must be 96");
static_assert(alignof(AeStepSummaryV3) == 16, "AeStepSummaryV3 align must be 16");
static_assert(offsetof(AeStepSummaryV3, tick) == 0, "AeStepSummaryV3.tick");
static_assert(offsetof(AeStepSummaryV3, state_hash_64) == 8, "AeStepSummaryV3.state_hash_64");
static_assert(offsetof(AeStepSummaryV3, audio_sample_cursor) == 16, "AeStepSummaryV3.audio_sample_cursor");
static_assert(offsetof(AeStepSummaryV3, l3_event_mask) == 24, "AeStepSummaryV3.l3_event_mask");
static_assert(offsetof(AeStepSummaryV3, config_xxh3_64) == 32, "AeStepSummaryV3.config_xxh3_64");
static_assert(offsetof(AeStepSummaryV3, data_pack_xxh3_64) == 40, "AeStepSummaryV3.data_pack_xxh3_64");
static_assert(offsetof(AeStepSummaryV3, exec_state) == 48, "AeStepSummaryV3.exec_state");
static_assert(offsetof(AeStepSummaryV3, outcome_id) == 52, "AeStepSummaryV3.outcome_id");
static_assert(offsetof(AeStepSummaryV3, entity_count) == 56, "AeStepSummaryV3.entity_count");
static_assert(offsetof(AeStepSummaryV3, audio_blocks_due) == 60, "AeStepSummaryV3.audio_blocks_due");
static_assert(offsetof(AeStepSummaryV3, sub_sim_stepped) == 64, "AeStepSummaryV3.sub_sim_stepped");
static_assert(offsetof(AeStepSummaryV3, command_result_count) == 68, "AeStepSummaryV3.command_result_count");
static_assert(offsetof(AeStepSummaryV3, violation_flags) == 72, "AeStepSummaryV3.violation_flags");
static_assert(offsetof(AeStepSummaryV3, status_flags) == 76, "AeStepSummaryV3.status_flags");
static_assert(offsetof(AeStepSummaryV3, speed_num) == 80, "AeStepSummaryV3.speed_num");
static_assert(offsetof(AeStepSummaryV3, speed_den) == 84, "AeStepSummaryV3.speed_den");
static_assert(offsetof(AeStepSummaryV3, elapsed_ms) == 88, "AeStepSummaryV3.elapsed_ms");
static_assert(offsetof(AeStepSummaryV3, state_schema_version) == 92, "AeStepSummaryV3.state_schema_version");

/* =========================================================================
 * 6. Unified GPU/2D/Audio Frame Submission Structs (`build_frame`)
 * ========================================================================= */
typedef struct AeFrameCameraV3 {
    alignas(16) float position[3];
    float    fov_y_deg;
    float    target[3];
    float    z_near;
    float    up[3];
    float    z_far;
    uint32_t width;
    uint32_t height;
    float    aspect;
    float    exposure;
} AeFrameCameraV3;

static_assert(sizeof(AeFrameCameraV3) == 64, "AeFrameCameraV3 size must be 64");
static_assert(alignof(AeFrameCameraV3) == 16, "AeFrameCameraV3 align must be 16");
static_assert(offsetof(AeFrameCameraV3, position) == 0, "AeFrameCameraV3.position");
static_assert(offsetof(AeFrameCameraV3, fov_y_deg) == 12, "AeFrameCameraV3.fov_y_deg");
static_assert(offsetof(AeFrameCameraV3, target) == 16, "AeFrameCameraV3.target");
static_assert(offsetof(AeFrameCameraV3, z_near) == 28, "AeFrameCameraV3.z_near");
static_assert(offsetof(AeFrameCameraV3, up) == 32, "AeFrameCameraV3.up");
static_assert(offsetof(AeFrameCameraV3, z_far) == 44, "AeFrameCameraV3.z_far");
static_assert(offsetof(AeFrameCameraV3, width) == 48, "AeFrameCameraV3.width");
static_assert(offsetof(AeFrameCameraV3, height) == 52, "AeFrameCameraV3.height");
static_assert(offsetof(AeFrameCameraV3, aspect) == 56, "AeFrameCameraV3.aspect");
static_assert(offsetof(AeFrameCameraV3, exposure) == 60, "AeFrameCameraV3.exposure");

typedef struct AeFrameInstance3DV3 {
    alignas(16) uint32_t instance_id;
    uint32_t generation;
    uint32_t mesh_id;
    uint32_t material_id;
    float    transform[16];
    float    prev_transform[16];
    uint32_t skin_pose_offset;
    uint32_t flags;
    uint32_t _pad0;
    uint32_t _pad1;
} AeFrameInstance3DV3;

static_assert(sizeof(AeFrameInstance3DV3) == 160, "AeFrameInstance3DV3 size must be 160");
static_assert(alignof(AeFrameInstance3DV3) == 16, "AeFrameInstance3DV3 align must be 16");
static_assert(offsetof(AeFrameInstance3DV3, instance_id) == 0, "AeFrameInstance3DV3.instance_id");
static_assert(offsetof(AeFrameInstance3DV3, generation) == 4, "AeFrameInstance3DV3.generation");
static_assert(offsetof(AeFrameInstance3DV3, mesh_id) == 8, "AeFrameInstance3DV3.mesh_id");
static_assert(offsetof(AeFrameInstance3DV3, material_id) == 12, "AeFrameInstance3DV3.material_id");
static_assert(offsetof(AeFrameInstance3DV3, transform) == 16, "AeFrameInstance3DV3.transform");
static_assert(offsetof(AeFrameInstance3DV3, prev_transform) == 80, "AeFrameInstance3DV3.prev_transform");
static_assert(offsetof(AeFrameInstance3DV3, skin_pose_offset) == 144, "AeFrameInstance3DV3.skin_pose_offset");
static_assert(offsetof(AeFrameInstance3DV3, flags) == 148, "AeFrameInstance3DV3.flags");
static_assert(offsetof(AeFrameInstance3DV3, _pad0) == 152, "AeFrameInstance3DV3._pad0");
static_assert(offsetof(AeFrameInstance3DV3, _pad1) == 156, "AeFrameInstance3DV3._pad1");

/* Zero-ABI-impact per-draw causal attribution helpers (pack 64-bit cause_event_id into reserved _pad0/_pad1) */
static inline void ae_frame_instance_3d_set_cause(AeFrameInstance3DV3* inst, uint64_t cause_event_id) {
    if (!inst) return;
    inst->_pad0 = (uint32_t)(cause_event_id & 0xFFFFFFFFULL);
    inst->_pad1 = (uint32_t)((cause_event_id >> 32) & 0xFFFFFFFFULL);
}
static inline uint64_t ae_frame_instance_3d_get_cause(const AeFrameInstance3DV3* inst) {
    if (!inst) return 0ULL;
    return ((uint64_t)inst->_pad1 << 32) | (uint64_t)inst->_pad0;
}

typedef struct AeFrameLightV3 {
    alignas(16) float position[3];
    float    radius;
    float    direction[3];
    float    range;
    float    color[3];
    float    intensity;
    uint32_t light_type;
    float    cos_inner;
    float    cos_outer;
    float    volumetric;
} AeFrameLightV3;

static_assert(sizeof(AeFrameLightV3) == 64, "AeFrameLightV3 size must be 64");
static_assert(alignof(AeFrameLightV3) == 16, "AeFrameLightV3 align must be 16");
static_assert(offsetof(AeFrameLightV3, position) == 0, "AeFrameLightV3.position");
static_assert(offsetof(AeFrameLightV3, radius) == 12, "AeFrameLightV3.radius");
static_assert(offsetof(AeFrameLightV3, direction) == 16, "AeFrameLightV3.direction");
static_assert(offsetof(AeFrameLightV3, range) == 28, "AeFrameLightV3.range");
static_assert(offsetof(AeFrameLightV3, color) == 32, "AeFrameLightV3.color");
static_assert(offsetof(AeFrameLightV3, intensity) == 44, "AeFrameLightV3.intensity");
static_assert(offsetof(AeFrameLightV3, light_type) == 48, "AeFrameLightV3.light_type");
static_assert(offsetof(AeFrameLightV3, cos_inner) == 52, "AeFrameLightV3.cos_inner");
static_assert(offsetof(AeFrameLightV3, cos_outer) == 56, "AeFrameLightV3.cos_outer");
static_assert(offsetof(AeFrameLightV3, volumetric) == 60, "AeFrameLightV3.volumetric");

typedef struct AeFrame2DRectV3 {
    alignas(16) uint32_t elem_id;
    uint32_t focus_id;
    uint32_t clip_id;
    uint32_t flags;
    float    x;
    float    y;
    float    w;
    float    h;
    uint32_t fill_rgba8;
    uint32_t border_rgba8;
    float    border_px;
    float    corner_radius_px;
} AeFrame2DRectV3;

static_assert(sizeof(AeFrame2DRectV3) == 48, "AeFrame2DRectV3 size must be 48");
static_assert(alignof(AeFrame2DRectV3) == 16, "AeFrame2DRectV3 align must be 16");
static_assert(offsetof(AeFrame2DRectV3, elem_id) == 0, "AeFrame2DRectV3.elem_id");
static_assert(offsetof(AeFrame2DRectV3, focus_id) == 4, "AeFrame2DRectV3.focus_id");
static_assert(offsetof(AeFrame2DRectV3, clip_id) == 8, "AeFrame2DRectV3.clip_id");
static_assert(offsetof(AeFrame2DRectV3, flags) == 12, "AeFrame2DRectV3.flags");
static_assert(offsetof(AeFrame2DRectV3, x) == 16, "AeFrame2DRectV3.x");
static_assert(offsetof(AeFrame2DRectV3, y) == 20, "AeFrame2DRectV3.y");
static_assert(offsetof(AeFrame2DRectV3, w) == 24, "AeFrame2DRectV3.w");
static_assert(offsetof(AeFrame2DRectV3, h) == 28, "AeFrame2DRectV3.h");
static_assert(offsetof(AeFrame2DRectV3, fill_rgba8) == 32, "AeFrame2DRectV3.fill_rgba8");
static_assert(offsetof(AeFrame2DRectV3, border_rgba8) == 36, "AeFrame2DRectV3.border_rgba8");
static_assert(offsetof(AeFrame2DRectV3, border_px) == 40, "AeFrame2DRectV3.border_px");
static_assert(offsetof(AeFrame2DRectV3, corner_radius_px) == 44, "AeFrame2DRectV3.corner_radius_px");

typedef struct AeFrame2DImageV3 {
    alignas(16) uint32_t elem_id;
    uint32_t focus_id;
    uint32_t clip_id;
    uint32_t image_id;
    float    x;
    float    y;
    float    w;
    float    h;
    float    uv_min[2];
    float    uv_max[2];
    uint32_t tint_rgba8;
    uint32_t flags;
    uint32_t _pad0;
    uint32_t _pad1;
} AeFrame2DImageV3;

static_assert(sizeof(AeFrame2DImageV3) == 64, "AeFrame2DImageV3 size must be 64");
static_assert(alignof(AeFrame2DImageV3) == 16, "AeFrame2DImageV3 align must be 16");
static_assert(offsetof(AeFrame2DImageV3, elem_id) == 0, "AeFrame2DImageV3.elem_id");
static_assert(offsetof(AeFrame2DImageV3, focus_id) == 4, "AeFrame2DImageV3.focus_id");
static_assert(offsetof(AeFrame2DImageV3, clip_id) == 8, "AeFrame2DImageV3.clip_id");
static_assert(offsetof(AeFrame2DImageV3, image_id) == 12, "AeFrame2DImageV3.image_id");
static_assert(offsetof(AeFrame2DImageV3, x) == 16, "AeFrame2DImageV3.x");
static_assert(offsetof(AeFrame2DImageV3, y) == 20, "AeFrame2DImageV3.y");
static_assert(offsetof(AeFrame2DImageV3, w) == 24, "AeFrame2DImageV3.w");
static_assert(offsetof(AeFrame2DImageV3, h) == 28, "AeFrame2DImageV3.h");
static_assert(offsetof(AeFrame2DImageV3, uv_min) == 32, "AeFrame2DImageV3.uv_min");
static_assert(offsetof(AeFrame2DImageV3, uv_max) == 40, "AeFrame2DImageV3.uv_max");
static_assert(offsetof(AeFrame2DImageV3, tint_rgba8) == 48, "AeFrame2DImageV3.tint_rgba8");
static_assert(offsetof(AeFrame2DImageV3, flags) == 52, "AeFrame2DImageV3.flags");
static_assert(offsetof(AeFrame2DImageV3, _pad0) == 56, "AeFrame2DImageV3._pad0");
static_assert(offsetof(AeFrame2DImageV3, _pad1) == 60, "AeFrame2DImageV3._pad1");

static inline void ae_frame_2d_image_set_cause(AeFrame2DImageV3* img, uint64_t cause_event_id) {
    if (!img) return;
    img->_pad0 = (uint32_t)(cause_event_id & 0xFFFFFFFFULL);
    img->_pad1 = (uint32_t)((cause_event_id >> 32) & 0xFFFFFFFFULL);
}
static inline uint64_t ae_frame_2d_image_get_cause(const AeFrame2DImageV3* img) {
    if (!img) return 0ULL;
    return ((uint64_t)img->_pad1 << 32) | (uint64_t)img->_pad0;
}

typedef struct AeFrame2DTextV3 {
    alignas(16) uint32_t elem_id;
    uint32_t focus_id;
    uint32_t clip_id;
    uint32_t font_id;
    float    x;
    float    y;
    float    max_w;
    float    max_h;
    float    font_px;
    uint32_t color_rgba8;
    uint32_t bg_rgba8;
    uint32_t align_flags;
    uint32_t text_byte_len;
    uint32_t layout_flags;
    uint32_t _pad0;
    uint32_t _pad1;
} AeFrame2DTextV3;

static_assert(sizeof(AeFrame2DTextV3) == 64, "AeFrame2DTextV3 size must be 64");
static_assert(alignof(AeFrame2DTextV3) == 16, "AeFrame2DTextV3 align must be 16");
static_assert(offsetof(AeFrame2DTextV3, elem_id) == 0, "AeFrame2DTextV3.elem_id");
static_assert(offsetof(AeFrame2DTextV3, focus_id) == 4, "AeFrame2DTextV3.focus_id");
static_assert(offsetof(AeFrame2DTextV3, clip_id) == 8, "AeFrame2DTextV3.clip_id");
static_assert(offsetof(AeFrame2DTextV3, font_id) == 12, "AeFrame2DTextV3.font_id");
static_assert(offsetof(AeFrame2DTextV3, x) == 16, "AeFrame2DTextV3.x");
static_assert(offsetof(AeFrame2DTextV3, y) == 20, "AeFrame2DTextV3.y");
static_assert(offsetof(AeFrame2DTextV3, max_w) == 24, "AeFrame2DTextV3.max_w");
static_assert(offsetof(AeFrame2DTextV3, max_h) == 28, "AeFrame2DTextV3.max_h");
static_assert(offsetof(AeFrame2DTextV3, font_px) == 32, "AeFrame2DTextV3.font_px");
static_assert(offsetof(AeFrame2DTextV3, color_rgba8) == 36, "AeFrame2DTextV3.color_rgba8");
static_assert(offsetof(AeFrame2DTextV3, bg_rgba8) == 40, "AeFrame2DTextV3.bg_rgba8");
static_assert(offsetof(AeFrame2DTextV3, align_flags) == 44, "AeFrame2DTextV3.align_flags");
static_assert(offsetof(AeFrame2DTextV3, text_byte_len) == 48, "AeFrame2DTextV3.text_byte_len");
static_assert(offsetof(AeFrame2DTextV3, layout_flags) == 52, "AeFrame2DTextV3.layout_flags");
static_assert(offsetof(AeFrame2DTextV3, _pad0) == 56, "AeFrame2DTextV3._pad0");
static_assert(offsetof(AeFrame2DTextV3, _pad1) == 60, "AeFrame2DTextV3._pad1");

static inline void ae_frame_2d_text_set_cause(AeFrame2DTextV3* txt, uint64_t cause_event_id) {
    if (!txt) return;
    txt->_pad0 = (uint32_t)(cause_event_id & 0xFFFFFFFFULL);
    txt->_pad1 = (uint32_t)((cause_event_id >> 32) & 0xFFFFFFFFULL);
}
static inline uint64_t ae_frame_2d_text_get_cause(const AeFrame2DTextV3* txt) {
    if (!txt) return 0ULL;
    return ((uint64_t)txt->_pad1 << 32) | (uint64_t)txt->_pad0;
}

typedef struct AeAudioEventV3 {
    alignas(16) uint64_t sample_time;
    uint64_t cause_event_id;   /* Explicit causal provenance link to sim/command/contact event */
    uint32_t cue_id;
    uint32_t bus_id;
    float    gain;
    float    pan;
    float    pitch;
    uint32_t flags;
    float    world_pos[3];
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} AeAudioEventV3;

static_assert(sizeof(AeAudioEventV3) == 64, "AeAudioEventV3 size must be 64");
static_assert(alignof(AeAudioEventV3) == 16, "AeAudioEventV3 align must be 16");
static_assert(offsetof(AeAudioEventV3, sample_time) == 0, "AeAudioEventV3.sample_time");
static_assert(offsetof(AeAudioEventV3, cause_event_id) == 8, "AeAudioEventV3.cause_event_id");
static_assert(offsetof(AeAudioEventV3, cue_id) == 16, "AeAudioEventV3.cue_id");
static_assert(offsetof(AeAudioEventV3, bus_id) == 20, "AeAudioEventV3.bus_id");
static_assert(offsetof(AeAudioEventV3, gain) == 24, "AeAudioEventV3.gain");
static_assert(offsetof(AeAudioEventV3, pan) == 28, "AeAudioEventV3.pan");
static_assert(offsetof(AeAudioEventV3, pitch) == 32, "AeAudioEventV3.pitch");
static_assert(offsetof(AeAudioEventV3, flags) == 36, "AeAudioEventV3.flags");
static_assert(offsetof(AeAudioEventV3, world_pos) == 40, "AeAudioEventV3.world_pos");
static_assert(offsetof(AeAudioEventV3, _pad0) == 52, "AeAudioEventV3._pad0");
static_assert(offsetof(AeAudioEventV3, _pad1) == 56, "AeAudioEventV3._pad1");
static_assert(offsetof(AeAudioEventV3, _pad2) == 60, "AeAudioEventV3._pad2");

typedef struct AeFrameRecorderV3 {
    alignas(8) uint32_t recorder_version;
    uint32_t struct_size;
    uint64_t layout_hash;
    int (*set_camera)(void* rec_ctx, const AeFrameCameraV3* cam);
    int (*push_instance_3d)(void* rec_ctx, const AeFrameInstance3DV3* inst);
    int (*push_light)(void* rec_ctx, const AeFrameLightV3* light);
    int (*push_2d_rect)(void* rec_ctx, const AeFrame2DRectV3* rect);
    int (*push_2d_image)(void* rec_ctx, const AeFrame2DImageV3* img);
    int (*push_2d_text_utf8)(void* rec_ctx, const AeFrame2DTextV3* desc, const char* utf8_bytes);
    int (*push_audio_event)(void* rec_ctx, const AeAudioEventV3* ev);
} AeFrameRecorderV3;

static_assert(sizeof(AeFrameRecorderV3) == 16 + 7 * sizeof(void*), "AeFrameRecorderV3 zero implicit padding");
static_assert(alignof(AeFrameRecorderV3) == 8, "AeFrameRecorderV3 align must be 8");
static_assert(offsetof(AeFrameRecorderV3, recorder_version) == 0, "AeFrameRecorderV3.recorder_version");
static_assert(offsetof(AeFrameRecorderV3, struct_size) == 4, "AeFrameRecorderV3.struct_size");
static_assert(offsetof(AeFrameRecorderV3, layout_hash) == 8, "AeFrameRecorderV3.layout_hash");
static_assert(offsetof(AeFrameRecorderV3, set_camera) == 16, "AeFrameRecorderV3.set_camera");
static_assert(offsetof(AeFrameRecorderV3, push_instance_3d) == 16 + 1 * sizeof(void*), "AeFrameRecorderV3.push_instance_3d");
static_assert(offsetof(AeFrameRecorderV3, push_light) == 16 + 2 * sizeof(void*), "AeFrameRecorderV3.push_light");
static_assert(offsetof(AeFrameRecorderV3, push_2d_rect) == 16 + 3 * sizeof(void*), "AeFrameRecorderV3.push_2d_rect");
static_assert(offsetof(AeFrameRecorderV3, push_2d_image) == 16 + 4 * sizeof(void*), "AeFrameRecorderV3.push_2d_image");
static_assert(offsetof(AeFrameRecorderV3, push_2d_text_utf8) == 16 + 5 * sizeof(void*), "AeFrameRecorderV3.push_2d_text_utf8");
static_assert(offsetof(AeFrameRecorderV3, push_audio_event) == 16 + 6 * sizeof(void*), "AeFrameRecorderV3.push_audio_event");

/* =========================================================================
 * 7. AeGameSpecV3 (208 bytes, align 16)
 * ========================================================================= */
typedef struct AeGameSpecV3 {
    alignas(16) uint32_t abi_version;
    uint32_t struct_size;
    uint64_t layout_hash;
    uint64_t default_seed;
    uint32_t state_bytes;
    uint32_t state_align;
    uint32_t state_schema_version;
    uint32_t max_entities;
    uint32_t max_hud_slots;
    uint32_t max_events_per_tick;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t l3_required_cells;
    uint32_t hash_algorithm;
    uint32_t endianness;
    uint32_t capability_flags;
    uint32_t _pad0;
    uint32_t _pad1;
    AeCoordContract coords;
    AeRationalClock clock;
    char     game_id[24];
    char     version[16];
    uint64_t _reserved0;
} AeGameSpecV3;

static_assert(sizeof(AeGameSpecV3) == 208, "AeGameSpecV3 size must be 208");
static_assert(alignof(AeGameSpecV3) == 16, "AeGameSpecV3 align must be 16");
static_assert(offsetof(AeGameSpecV3, abi_version) == 0, "AeGameSpecV3.abi_version");
static_assert(offsetof(AeGameSpecV3, struct_size) == 4, "AeGameSpecV3.struct_size");
static_assert(offsetof(AeGameSpecV3, layout_hash) == 8, "AeGameSpecV3.layout_hash");
static_assert(offsetof(AeGameSpecV3, default_seed) == 16, "AeGameSpecV3.default_seed");
static_assert(offsetof(AeGameSpecV3, state_bytes) == 24, "AeGameSpecV3.state_bytes");
static_assert(offsetof(AeGameSpecV3, state_align) == 28, "AeGameSpecV3.state_align");
static_assert(offsetof(AeGameSpecV3, state_schema_version) == 32, "AeGameSpecV3.state_schema_version");
static_assert(offsetof(AeGameSpecV3, max_entities) == 36, "AeGameSpecV3.max_entities");
static_assert(offsetof(AeGameSpecV3, max_hud_slots) == 40, "AeGameSpecV3.max_hud_slots");
static_assert(offsetof(AeGameSpecV3, max_events_per_tick) == 44, "AeGameSpecV3.max_events_per_tick");
static_assert(offsetof(AeGameSpecV3, render_width) == 48, "AeGameSpecV3.render_width");
static_assert(offsetof(AeGameSpecV3, render_height) == 52, "AeGameSpecV3.render_height");
static_assert(offsetof(AeGameSpecV3, l3_required_cells) == 56, "AeGameSpecV3.l3_required_cells");
static_assert(offsetof(AeGameSpecV3, hash_algorithm) == 60, "AeGameSpecV3.hash_algorithm");
static_assert(offsetof(AeGameSpecV3, endianness) == 64, "AeGameSpecV3.endianness");
static_assert(offsetof(AeGameSpecV3, capability_flags) == 68, "AeGameSpecV3.capability_flags");
static_assert(offsetof(AeGameSpecV3, _pad0) == 72, "AeGameSpecV3._pad0");
static_assert(offsetof(AeGameSpecV3, _pad1) == 76, "AeGameSpecV3._pad1");
static_assert(offsetof(AeGameSpecV3, coords) == 80, "AeGameSpecV3.coords");
static_assert(offsetof(AeGameSpecV3, clock) == 112, "AeGameSpecV3.clock");
static_assert(offsetof(AeGameSpecV3, game_id) == 160, "AeGameSpecV3.game_id");
static_assert(offsetof(AeGameSpecV3, version) == 184, "AeGameSpecV3.version");
static_assert(offsetof(AeGameSpecV3, _reserved0) == 200, "AeGameSpecV3._reserved0");

/* =========================================================================
 * 8. AeInputTapeHeaderV3 (128 bytes, align 16) — Pins config & data_pack XXH3-64
 * ========================================================================= */
typedef struct AeInputTapeHeaderV3 {
    alignas(16) char magic[8];
    uint32_t version;
    uint32_t tick_hz;
    uint64_t seed;
    uint64_t layout_hash;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint32_t tick_count;
    uint32_t event_count;
    uint32_t payload_bytes;
    uint32_t speed_num;
    uint32_t speed_den;
    uint32_t _pad0;
    char     game_id[24];
    uint8_t  events_sha256[32];
} AeInputTapeHeaderV3;

static_assert(sizeof(AeInputTapeHeaderV3) == 128, "AeInputTapeHeaderV3 size must be 128");
static_assert(alignof(AeInputTapeHeaderV3) == 16, "AeInputTapeHeaderV3 align must be 16");
static_assert(offsetof(AeInputTapeHeaderV3, magic) == 0, "AeInputTapeHeaderV3.magic");
static_assert(offsetof(AeInputTapeHeaderV3, version) == 8, "AeInputTapeHeaderV3.version");
static_assert(offsetof(AeInputTapeHeaderV3, tick_hz) == 12, "AeInputTapeHeaderV3.tick_hz");
static_assert(offsetof(AeInputTapeHeaderV3, seed) == 16, "AeInputTapeHeaderV3.seed");
static_assert(offsetof(AeInputTapeHeaderV3, layout_hash) == 24, "AeInputTapeHeaderV3.layout_hash");
static_assert(offsetof(AeInputTapeHeaderV3, config_xxh3_64) == 32, "AeInputTapeHeaderV3.config_xxh3_64");
static_assert(offsetof(AeInputTapeHeaderV3, data_pack_xxh3_64) == 40, "AeInputTapeHeaderV3.data_pack_xxh3_64");
static_assert(offsetof(AeInputTapeHeaderV3, tick_count) == 48, "AeInputTapeHeaderV3.tick_count");
static_assert(offsetof(AeInputTapeHeaderV3, event_count) == 52, "AeInputTapeHeaderV3.event_count");
static_assert(offsetof(AeInputTapeHeaderV3, payload_bytes) == 56, "AeInputTapeHeaderV3.payload_bytes");
static_assert(offsetof(AeInputTapeHeaderV3, speed_num) == 60, "AeInputTapeHeaderV3.speed_num");
static_assert(offsetof(AeInputTapeHeaderV3, speed_den) == 64, "AeInputTapeHeaderV3.speed_den");
static_assert(offsetof(AeInputTapeHeaderV3, _pad0) == 68, "AeInputTapeHeaderV3._pad0");
static_assert(offsetof(AeInputTapeHeaderV3, game_id) == 72, "AeInputTapeHeaderV3.game_id");
static_assert(offsetof(AeInputTapeHeaderV3, events_sha256) == 96, "AeInputTapeHeaderV3.events_sha256");

/* =========================================================================
 * 9. AeGameV3 Dynamic Plugin Vtable (zero implicit padding)
 * ========================================================================= */
typedef struct AeGameV3 {
    alignas(8) uint32_t abi_version;      /* Must equal AE_ABI_VERSION_3 */
    uint32_t struct_size;                 /* Must equal sizeof(AeGameV3) */
    uint64_t layout_hash;                 /* Must equal ae_abi_v3_compute_layout_hash() */
    uint32_t state_bytes;                 /* Required opaque state buffer size */
    uint32_t state_align;                 /* Power of 2, >= 64 */
    uint32_t state_schema_version;        /* Versioned state schema for save/load/migrate */
    uint32_t max_entities;                /* Declared entity capacity (1,000+ lossless) */
    uint32_t max_events_per_tick;         /* Max N-events accepted per tick before hard error */
    uint32_t l3_cell_count;               /* Number of L3 coverage cells (<= 64) */

    void (*get_spec)(AeGameSpecV3* out_spec);
    int  (*create_v3)(uint64_t seed,
                      const uint8_t* config_bytes, uint32_t config_len,
                      const uint8_t* data_pack_bytes, uint32_t data_pack_len,
                      void* out_state);
    void (*destroy)(void* state);
    int  (*step_v3)(void* state,
                    const AeInputEventV3* events, uint32_t event_count,
                    const uint8_t* payload_bytes, uint32_t payload_len,
                    const AeHostSpeedV3* host_speed,
                    AeStepSummaryV3* out_summary,
                    AeCommandResultV3* out_cmd_results,
                    uint32_t* io_cmd_result_count);
    int  (*apply_paused_command)(void* state,
                                 const AeInputEventV3* ev,
                                 const uint8_t* payload,
                                 AeCommandResultV3* out_res); /* Optional: NULL -> queue to resume tick */
    int  (*build_frame)(const void* state,
                        const void* prev_state,
                        double alpha,
                        const AeFrameRecorderV3* rec,
                        void* rec_ctx);
    int  (*extract_entities)(const void* state,
                             AeEntityObsHeader* out_header,
                             AeEntityObsRecord* out_records,
                             uint32_t record_capacity);
    int  (*save_state)(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len);
    int  (*load_state)(void* state, const uint8_t* src, uint32_t len);
    int  (*migrate)(uint32_t from_version,
                    const uint8_t* src, uint32_t src_len,
                    void* dst_state);     /* Optional: NULL if no migration supported */
    int  (*check_invariants)(const void* state,
                             const AeStepSummaryV3* prev,
                             const AeStepSummaryV3* curr,
                             char* out_violation_id, uint32_t cap);
    const char* (*get_outcome_name)(uint32_t outcome_id);
    const char* (*get_l3_cell_name)(uint32_t index);
    uint64_t    (*get_l3_required_mask)(void);
    void (*bot_policy)(const void* state, uint32_t side, AeInputEventV3* out_event);
    void (*generate_fuzz_event)(const void* state, uint64_t rng_val,
                                uint32_t style, AeInputEventV3* out_event);
    int  (*extract_step_events)(const void* state,
                                AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                                AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                                AeAudioEventV3* out_audio, uint32_t* io_audio_count);
    int  (*synth_audio_block)(const void* state, uint64_t start_sample,
                              uint32_t frames, uint32_t sample_hz, float* stereo_f32_out);
    int  (*render_cpu_frame)(const void* state, uint32_t width, uint32_t height,
                             uint8_t* rgba8_out); /* Optional: NULL -> UNOBSERVED */
    int  (*probe_geometry)(const void* state,
                           double* out_min_clearance_m,
                           uint32_t* out_interpenetration_count); /* Optional */
    const char* (*get_last_error)(const void* state);
} AeGameV3;

static_assert(sizeof(AeGameV3) == 40 + 21 * sizeof(void*), "AeGameV3 must have zero implicit padding");
static_assert(alignof(AeGameV3) == 8, "AeGameV3 align must be 8");
static_assert(offsetof(AeGameV3, abi_version) == 0, "AeGameV3.abi_version");
static_assert(offsetof(AeGameV3, struct_size) == 4, "AeGameV3.struct_size");
static_assert(offsetof(AeGameV3, layout_hash) == 8, "AeGameV3.layout_hash");
static_assert(offsetof(AeGameV3, state_bytes) == 16, "AeGameV3.state_bytes");
static_assert(offsetof(AeGameV3, state_align) == 20, "AeGameV3.state_align");
static_assert(offsetof(AeGameV3, state_schema_version) == 24, "AeGameV3.state_schema_version");
static_assert(offsetof(AeGameV3, max_entities) == 28, "AeGameV3.max_entities");
static_assert(offsetof(AeGameV3, max_events_per_tick) == 32, "AeGameV3.max_events_per_tick");
static_assert(offsetof(AeGameV3, l3_cell_count) == 36, "AeGameV3.l3_cell_count");
static_assert(offsetof(AeGameV3, get_spec) == 40, "AeGameV3.get_spec");
static_assert(offsetof(AeGameV3, create_v3) == 40 + 1 * sizeof(void*), "AeGameV3.create_v3");
static_assert(offsetof(AeGameV3, destroy) == 40 + 2 * sizeof(void*), "AeGameV3.destroy");
static_assert(offsetof(AeGameV3, step_v3) == 40 + 3 * sizeof(void*), "AeGameV3.step_v3");
static_assert(offsetof(AeGameV3, apply_paused_command) == 40 + 4 * sizeof(void*), "AeGameV3.apply_paused_command");
static_assert(offsetof(AeGameV3, build_frame) == 40 + 5 * sizeof(void*), "AeGameV3.build_frame");
static_assert(offsetof(AeGameV3, extract_entities) == 40 + 6 * sizeof(void*), "AeGameV3.extract_entities");
static_assert(offsetof(AeGameV3, save_state) == 40 + 7 * sizeof(void*), "AeGameV3.save_state");
static_assert(offsetof(AeGameV3, load_state) == 40 + 8 * sizeof(void*), "AeGameV3.load_state");
static_assert(offsetof(AeGameV3, migrate) == 40 + 9 * sizeof(void*), "AeGameV3.migrate");
static_assert(offsetof(AeGameV3, check_invariants) == 40 + 10 * sizeof(void*), "AeGameV3.check_invariants");
static_assert(offsetof(AeGameV3, get_outcome_name) == 40 + 11 * sizeof(void*), "AeGameV3.get_outcome_name");
static_assert(offsetof(AeGameV3, get_l3_cell_name) == 40 + 12 * sizeof(void*), "AeGameV3.get_l3_cell_name");
static_assert(offsetof(AeGameV3, get_l3_required_mask) == 40 + 13 * sizeof(void*), "AeGameV3.get_l3_required_mask");
static_assert(offsetof(AeGameV3, bot_policy) == 40 + 14 * sizeof(void*), "AeGameV3.bot_policy");
static_assert(offsetof(AeGameV3, generate_fuzz_event) == 40 + 15 * sizeof(void*), "AeGameV3.generate_fuzz_event");
static_assert(offsetof(AeGameV3, extract_step_events) == 40 + 16 * sizeof(void*), "AeGameV3.extract_step_events");
static_assert(offsetof(AeGameV3, synth_audio_block) == 40 + 17 * sizeof(void*), "AeGameV3.synth_audio_block");
static_assert(offsetof(AeGameV3, render_cpu_frame) == 40 + 18 * sizeof(void*), "AeGameV3.render_cpu_frame");
static_assert(offsetof(AeGameV3, probe_geometry) == 40 + 19 * sizeof(void*), "AeGameV3.probe_geometry");
static_assert(offsetof(AeGameV3, get_last_error) == 40 + 20 * sizeof(void*), "AeGameV3.get_last_error");

typedef const AeGameV3* (*AeGameV3EntryFn)(void);

/* =========================================================================
 * 10. Complete ABI v3 Layout Hash (Clang 18 == GCC 13, C23 == C++23 0-bit diff)
 * ========================================================================= */
static inline uint64_t ae_abi_v3_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_ABI_VERSION_3,
        ae_abi_v2_compute_layout_hash(),

        sizeof(AeHostSpeedV3), alignof(AeHostSpeedV3),
        offsetof(AeHostSpeedV3, speed_num), offsetof(AeHostSpeedV3, speed_den),
        offsetof(AeHostSpeedV3, paused_flag), offsetof(AeHostSpeedV3, _pad0),

        sizeof(AeInputEventV3), alignof(AeInputEventV3),
        offsetof(AeInputEventV3, tick), offsetof(AeInputEventV3, source),
        offsetof(AeInputEventV3, command_id), offsetof(AeInputEventV3, action),
        offsetof(AeInputEventV3, flags), offsetof(AeInputEventV3, v),
        offsetof(AeInputEventV3, payload_offset), offsetof(AeInputEventV3, payload_len),

        sizeof(AeCommandResultV3), alignof(AeCommandResultV3),
        offsetof(AeCommandResultV3, command_id), offsetof(AeCommandResultV3, status),
        offsetof(AeCommandResultV3, reject_code), offsetof(AeCommandResultV3, _pad),
        offsetof(AeCommandResultV3, diag_field), offsetof(AeCommandResultV3, diag_msg),

        sizeof(AeStepSummaryV3), alignof(AeStepSummaryV3),
        offsetof(AeStepSummaryV3, tick), offsetof(AeStepSummaryV3, state_hash_64),
        offsetof(AeStepSummaryV3, audio_sample_cursor), offsetof(AeStepSummaryV3, l3_event_mask),
        offsetof(AeStepSummaryV3, config_xxh3_64), offsetof(AeStepSummaryV3, data_pack_xxh3_64),
        offsetof(AeStepSummaryV3, exec_state), offsetof(AeStepSummaryV3, outcome_id),
        offsetof(AeStepSummaryV3, entity_count), offsetof(AeStepSummaryV3, audio_blocks_due),
        offsetof(AeStepSummaryV3, sub_sim_stepped), offsetof(AeStepSummaryV3, command_result_count),
        offsetof(AeStepSummaryV3, violation_flags), offsetof(AeStepSummaryV3, status_flags),
        offsetof(AeStepSummaryV3, speed_num), offsetof(AeStepSummaryV3, speed_den),
        offsetof(AeStepSummaryV3, elapsed_ms), offsetof(AeStepSummaryV3, state_schema_version),

        sizeof(AeFrameCameraV3), alignof(AeFrameCameraV3),
        offsetof(AeFrameCameraV3, position), offsetof(AeFrameCameraV3, fov_y_deg),
        offsetof(AeFrameCameraV3, target), offsetof(AeFrameCameraV3, width),
        offsetof(AeFrameCameraV3, aspect), offsetof(AeFrameCameraV3, exposure),

        sizeof(AeFrameInstance3DV3), alignof(AeFrameInstance3DV3),
        offsetof(AeFrameInstance3DV3, instance_id), offsetof(AeFrameInstance3DV3, generation),
        offsetof(AeFrameInstance3DV3, mesh_id), offsetof(AeFrameInstance3DV3, material_id),
        offsetof(AeFrameInstance3DV3, transform), offsetof(AeFrameInstance3DV3, prev_transform),
        offsetof(AeFrameInstance3DV3, skin_pose_offset), offsetof(AeFrameInstance3DV3, flags),

        sizeof(AeFrameLightV3), alignof(AeFrameLightV3),
        offsetof(AeFrameLightV3, position), offsetof(AeFrameLightV3, direction),
        offsetof(AeFrameLightV3, color), offsetof(AeFrameLightV3, light_type),

        sizeof(AeFrame2DRectV3), alignof(AeFrame2DRectV3),
        offsetof(AeFrame2DRectV3, elem_id), offsetof(AeFrame2DRectV3, focus_id),
        offsetof(AeFrame2DRectV3, clip_id), offsetof(AeFrame2DRectV3, x),
        offsetof(AeFrame2DRectV3, fill_rgba8), offsetof(AeFrame2DRectV3, corner_radius_px),

        sizeof(AeFrame2DImageV3), alignof(AeFrame2DImageV3),
        offsetof(AeFrame2DImageV3, elem_id), offsetof(AeFrame2DImageV3, image_id),
        offsetof(AeFrame2DImageV3, uv_min), offsetof(AeFrame2DImageV3, uv_max),
        offsetof(AeFrame2DImageV3, tint_rgba8),

        sizeof(AeFrame2DTextV3), alignof(AeFrame2DTextV3),
        offsetof(AeFrame2DTextV3, elem_id), offsetof(AeFrame2DTextV3, focus_id),
        offsetof(AeFrame2DTextV3, clip_id), offsetof(AeFrame2DTextV3, font_id),
        offsetof(AeFrame2DTextV3, font_px), offsetof(AeFrame2DTextV3, color_rgba8),
        offsetof(AeFrame2DTextV3, text_byte_len), offsetof(AeFrame2DTextV3, layout_flags),

        sizeof(AeAudioEventV3), alignof(AeAudioEventV3),
        offsetof(AeAudioEventV3, sample_time), offsetof(AeAudioEventV3, cause_event_id),
        offsetof(AeAudioEventV3, cue_id), offsetof(AeAudioEventV3, bus_id),
        offsetof(AeAudioEventV3, gain), offsetof(AeAudioEventV3, world_pos),

        sizeof(AeFrameRecorderV3), alignof(AeFrameRecorderV3),
        offsetof(AeFrameRecorderV3, recorder_version), offsetof(AeFrameRecorderV3, struct_size),
        offsetof(AeFrameRecorderV3, layout_hash), offsetof(AeFrameRecorderV3, set_camera),
        offsetof(AeFrameRecorderV3, push_instance_3d), offsetof(AeFrameRecorderV3, push_light),
        offsetof(AeFrameRecorderV3, push_2d_rect), offsetof(AeFrameRecorderV3, push_2d_image),
        offsetof(AeFrameRecorderV3, push_2d_text_utf8), offsetof(AeFrameRecorderV3, push_audio_event),

        sizeof(AeGameSpecV3), alignof(AeGameSpecV3),
        offsetof(AeGameSpecV3, abi_version), offsetof(AeGameSpecV3, struct_size),
        offsetof(AeGameSpecV3, layout_hash), offsetof(AeGameSpecV3, state_bytes),
        offsetof(AeGameSpecV3, state_align), offsetof(AeGameSpecV3, state_schema_version),
        offsetof(AeGameSpecV3, max_entities), offsetof(AeGameSpecV3, max_events_per_tick),
        offsetof(AeGameSpecV3, capability_flags), offsetof(AeGameSpecV3, coords),
        offsetof(AeGameSpecV3, clock), offsetof(AeGameSpecV3, game_id),
        offsetof(AeGameSpecV3, version),

        sizeof(AeInputTapeHeaderV3), alignof(AeInputTapeHeaderV3),
        offsetof(AeInputTapeHeaderV3, magic), offsetof(AeInputTapeHeaderV3, version),
        offsetof(AeInputTapeHeaderV3, seed), offsetof(AeInputTapeHeaderV3, config_xxh3_64),
        offsetof(AeInputTapeHeaderV3, data_pack_xxh3_64), offsetof(AeInputTapeHeaderV3, event_count),
        offsetof(AeInputTapeHeaderV3, payload_bytes), offsetof(AeInputTapeHeaderV3, events_sha256),

        sizeof(AeGameV3), alignof(AeGameV3),
        offsetof(AeGameV3, abi_version), offsetof(AeGameV3, struct_size),
        offsetof(AeGameV3, layout_hash), offsetof(AeGameV3, state_bytes),
        offsetof(AeGameV3, state_align), offsetof(AeGameV3, state_schema_version),
        offsetof(AeGameV3, max_entities), offsetof(AeGameV3, max_events_per_tick),
        offsetof(AeGameV3, l3_cell_count),
        offsetof(AeGameV3, get_spec), offsetof(AeGameV3, create_v3),
        offsetof(AeGameV3, destroy), offsetof(AeGameV3, step_v3),
        offsetof(AeGameV3, apply_paused_command), offsetof(AeGameV3, build_frame),
        offsetof(AeGameV3, extract_entities), offsetof(AeGameV3, save_state),
        offsetof(AeGameV3, load_state), offsetof(AeGameV3, migrate),
        offsetof(AeGameV3, check_invariants), offsetof(AeGameV3, get_outcome_name),
        offsetof(AeGameV3, get_l3_cell_name), offsetof(AeGameV3, get_l3_required_mask),
        offsetof(AeGameV3, bot_policy), offsetof(AeGameV3, generate_fuzz_event),
        offsetof(AeGameV3, extract_step_events), offsetof(AeGameV3, synth_audio_block),
        offsetof(AeGameV3, render_cpu_frame), offsetof(AeGameV3, probe_geometry),
        offsetof(AeGameV3, get_last_error)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_abi_v2_fnv_mix(h, sig[i]);
    }
    return h;
}

/* =========================================================================
 * 11. Validation & Atomic Staging Load/Migrate Helpers
 * ========================================================================= */
static inline bool ae_v3_validate_table(const AeGameV3* tbl) {
    if (!tbl) return false;
    if (tbl->abi_version != AE_ABI_VERSION_3) return false;
    if (tbl->struct_size != sizeof(AeGameV3)) return false;
    if (tbl->layout_hash != ae_abi_v3_compute_layout_hash()) return false;
    if (tbl->state_bytes == 0u) return false;
    if (!ae_v2_is_valid_align(tbl->state_align)) return false;
    if (tbl->max_events_per_tick == 0u) return false;
    if (!tbl->get_spec || !tbl->create_v3 || !tbl->destroy || !tbl->step_v3 ||
        !tbl->extract_entities || !tbl->save_state || !tbl->load_state ||
        !tbl->get_outcome_name) {
        return false;
    }
    return true;
}

/*
 * Atomically loads (or migrates from an older schema version) into a staging buffer.
 * Only replaces live_state upon verified success; on any failure, live_state is untouched (0 bytes modified).
 */
static inline int ae_v3_load_or_migrate_atomic(
    const AeGameV3* tbl,
    void* live_state,
    uint32_t from_schema_version,
    const uint8_t* src,
    uint32_t src_len) {
    if (!ae_v3_validate_table(tbl) || !live_state || !src || src_len == 0u) {
        return AE_V3_ERR_INVALID_ARG;
    }
    void* staging = ae_v2_alloc_state(tbl->state_bytes, tbl->state_align);
    if (!staging) return AE_V3_ERR_INVALID_ARG;

    /* Copy current live state as clean baseline into staging before attempting load/migrate */
    memcpy(staging, live_state, tbl->state_bytes);

    int rc = AE_V3_ERR_UNSUPPORTED_VER;
    if (from_schema_version == tbl->state_schema_version) {
        rc = tbl->load_state(staging, src, src_len);
    } else if (tbl->migrate != NULL) {
        rc = tbl->migrate(from_schema_version, src, src_len, staging);
    } else {
        rc = AE_V3_ERR_UNSUPPORTED_VER;
    }

    if (rc == AE_V3_OK) {
        memcpy(live_state, staging, tbl->state_bytes);
    }
    ae_v2_free_state(staging);
    return rc;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AE_ABI_V3_H */
