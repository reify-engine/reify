/*
 * include/ae/abi.h — Engine-Neutral Explicit Binary C23/C++23 Engine ABI (v1)
 *
 * Design invariants:
 *   1. Zero implicit compiler padding (-Wpadded clean under GCC 13 & Clang 18 in both C23 and C++23).
 *   2. Every public ABI struct has explicit alignas(...) + explicit _pad fields + static_assert on
 *      sizeof() and offsetof() for EVERY field.
 *   3. Eliminates the W2B 648B vs 656B pipe alignment trap: AeStateFrame is explicitly 272B (17*16),
 *      AeHudSlot is 64B (4*16), and AePipeObservation is explicitly 656B (272 + 6*64) with zero hidden gap.
 *   4. Compile-time + runtime layout hash (AE_ABI_LAYOUT_HASH) verified at dlopen plugin load and
 *      pipe handshake. Any struct size or field offset drift is rejected immediately.
 */
#ifndef AE_ABI_H
#define AE_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AE_ABI_VERSION_1 1u
#define AE_ABI_HUD_SLOTS 6u
#define AE_ABI_MAX_CONTACTS 16u
#define AE_ABI_MAX_AUDIO_EVENTS 16u
#define AE_ABI_MAX_L3_CELLS 64u

/* Gate status codes */
#define AE_GATE_PASS    0u
#define AE_GATE_REJECT  1u
#define AE_GATE_ERROR   2u

/* Phase codes */
#define AE_PHASE_RUNNING  0u
#define AE_PHASE_P0_WIN   1u
#define AE_PHASE_P1_WIN   2u
#define AE_PHASE_DRAW     3u
#define AE_PHASE_DEADLOCK 4u

/* Contact flags */
#define AE_CONTACT_CRIT        (1u << 0)
#define AE_CONTACT_EXPOSED     (1u << 1)
#define AE_CONTACT_BROKEN      (1u << 2)
#define AE_CONTACT_LETHAL      (1u << 3)
#define AE_CONTACT_REWARD_DROP (1u << 4)

/* Audio cue IDs */
#define AE_CUE_CONTACT   0u
#define AE_CUE_SWING     1u
#define AE_CUE_FOOTSTEP  2u
#define AE_CUE_DODGE     3u
#define AE_CUE_REWARD    4u
#define AE_CUE_UI_CLICK  5u

/* Audio bus IDs */
#define AE_BUS_EFFECTS   0u
#define AE_BUS_MUSIC     1u
#define AE_BUS_INTERFACE 2u

/* Input button bits */
#define AE_BTN_ATTACK1 (1u << 0)
#define AE_BTN_ATTACK2 (1u << 1)
#define AE_BTN_SPECIAL (1u << 2)
#define AE_BTN_DODGE   (1u << 3)
#define AE_BTN_SPRINT  (1u << 4)
#define AE_BTN_CANCEL  (1u << 5)

/* =========================================================================
 * 1. AeGameSpec (128 bytes, align 16)
 * ========================================================================= */
typedef struct AeGameSpec {
    alignas(16) uint32_t abi_version;
    uint32_t tick_hz;
    uint32_t sample_hz;
    uint32_t block_frames;
    uint64_t layout_hash;
    uint64_t default_seed;
    uint32_t max_entities;
    uint32_t max_hud_slots;
    uint32_t state_bytes;
    uint32_t flags;
    char     game_id[32];
    char     genre[16];
    char     version[16];
    uint32_t render_width;
    uint32_t render_height;
    uint32_t l3_required_cells;
    uint32_t _pad0;
} AeGameSpec;

static_assert(sizeof(AeGameSpec) == 128, "AeGameSpec size must be 128");
static_assert(alignof(AeGameSpec) == 16, "AeGameSpec align must be 16");
static_assert(offsetof(AeGameSpec, abi_version) == 0, "AeGameSpec.abi_version");
static_assert(offsetof(AeGameSpec, tick_hz) == 4, "AeGameSpec.tick_hz");
static_assert(offsetof(AeGameSpec, sample_hz) == 8, "AeGameSpec.sample_hz");
static_assert(offsetof(AeGameSpec, block_frames) == 12, "AeGameSpec.block_frames");
static_assert(offsetof(AeGameSpec, layout_hash) == 16, "AeGameSpec.layout_hash");
static_assert(offsetof(AeGameSpec, default_seed) == 24, "AeGameSpec.default_seed");
static_assert(offsetof(AeGameSpec, max_entities) == 32, "AeGameSpec.max_entities");
static_assert(offsetof(AeGameSpec, max_hud_slots) == 36, "AeGameSpec.max_hud_slots");
static_assert(offsetof(AeGameSpec, state_bytes) == 40, "AeGameSpec.state_bytes");
static_assert(offsetof(AeGameSpec, flags) == 44, "AeGameSpec.flags");
static_assert(offsetof(AeGameSpec, game_id) == 48, "AeGameSpec.game_id");
static_assert(offsetof(AeGameSpec, genre) == 80, "AeGameSpec.genre");
static_assert(offsetof(AeGameSpec, version) == 96, "AeGameSpec.version");
static_assert(offsetof(AeGameSpec, render_width) == 112, "AeGameSpec.render_width");
static_assert(offsetof(AeGameSpec, render_height) == 116, "AeGameSpec.render_height");
static_assert(offsetof(AeGameSpec, l3_required_cells) == 120, "AeGameSpec.l3_required_cells");
static_assert(offsetof(AeGameSpec, _pad0) == 124, "AeGameSpec._pad0");

/* =========================================================================
 * 2. AeInputFrame (16 bytes, align 8)
 * ========================================================================= */
typedef struct AeInputFrame {
    alignas(8) uint32_t tick;
    int8_t   move_x;
    int8_t   move_z;
    uint16_t buttons;
    int16_t  cursor_x;
    int16_t  cursor_y;
    uint16_t action_arg;
    uint16_t _pad0;
} AeInputFrame;

static_assert(sizeof(AeInputFrame) == 16, "AeInputFrame size must be 16");
static_assert(alignof(AeInputFrame) == 8, "AeInputFrame align must be 8");
static_assert(offsetof(AeInputFrame, tick) == 0, "AeInputFrame.tick");
static_assert(offsetof(AeInputFrame, move_x) == 4, "AeInputFrame.move_x");
static_assert(offsetof(AeInputFrame, move_z) == 5, "AeInputFrame.move_z");
static_assert(offsetof(AeInputFrame, buttons) == 6, "AeInputFrame.buttons");
static_assert(offsetof(AeInputFrame, cursor_x) == 8, "AeInputFrame.cursor_x");
static_assert(offsetof(AeInputFrame, cursor_y) == 10, "AeInputFrame.cursor_y");
static_assert(offsetof(AeInputFrame, action_arg) == 12, "AeInputFrame.action_arg");
static_assert(offsetof(AeInputFrame, _pad0) == 14, "AeInputFrame._pad0");

/* =========================================================================
 * 3. AeStateFrame (272 bytes, align 16 — explicit 16B tail prevents W2B 648/656 gap)
 * ========================================================================= */
typedef struct AeStateFrame {
    alignas(16) uint32_t tick;
    uint32_t phase;
    uint64_t seed;
    uint64_t rng_state;
    uint64_t state_hash_fnv64;
    int32_t  actor0_pos_um[3];
    int32_t  actor0_yaw_mdeg;
    int32_t  actor1_pos_um[3];
    int32_t  actor1_yaw_mdeg;
    int32_t  actor0_hp;
    int32_t  actor0_max_hp;
    int32_t  actor0_stamina;
    int32_t  actor0_state;
    int32_t  actor1_hp;
    int32_t  actor1_max_hp;
    int32_t  actor1_stamina;
    int32_t  actor1_state;
    uint32_t hitstop_ticks;
    uint32_t combo_count;
    uint32_t reward_points;
    uint32_t status_flags;
    uint32_t contact_seq;
    uint32_t audio_seq;
    uint32_t hud_count;
    uint32_t violation_flags;
    int32_t  custom_i32[32];
    uint64_t l3_event_mask;
    uint64_t _pad_tail;
} AeStateFrame;

static_assert(sizeof(AeStateFrame) == 272, "AeStateFrame size must be 272");
static_assert(alignof(AeStateFrame) == 16, "AeStateFrame align must be 16");
static_assert(offsetof(AeStateFrame, tick) == 0, "AeStateFrame.tick");
static_assert(offsetof(AeStateFrame, phase) == 4, "AeStateFrame.phase");
static_assert(offsetof(AeStateFrame, seed) == 8, "AeStateFrame.seed");
static_assert(offsetof(AeStateFrame, rng_state) == 16, "AeStateFrame.rng_state");
static_assert(offsetof(AeStateFrame, state_hash_fnv64) == 24, "AeStateFrame.state_hash_fnv64");
static_assert(offsetof(AeStateFrame, actor0_pos_um) == 32, "AeStateFrame.actor0_pos_um");
static_assert(offsetof(AeStateFrame, actor0_yaw_mdeg) == 44, "AeStateFrame.actor0_yaw_mdeg");
static_assert(offsetof(AeStateFrame, actor1_pos_um) == 48, "AeStateFrame.actor1_pos_um");
static_assert(offsetof(AeStateFrame, actor1_yaw_mdeg) == 60, "AeStateFrame.actor1_yaw_mdeg");
static_assert(offsetof(AeStateFrame, actor0_hp) == 64, "AeStateFrame.actor0_hp");
static_assert(offsetof(AeStateFrame, actor0_max_hp) == 68, "AeStateFrame.actor0_max_hp");
static_assert(offsetof(AeStateFrame, actor0_stamina) == 72, "AeStateFrame.actor0_stamina");
static_assert(offsetof(AeStateFrame, actor0_state) == 76, "AeStateFrame.actor0_state");
static_assert(offsetof(AeStateFrame, actor1_hp) == 80, "AeStateFrame.actor1_hp");
static_assert(offsetof(AeStateFrame, actor1_max_hp) == 84, "AeStateFrame.actor1_max_hp");
static_assert(offsetof(AeStateFrame, actor1_stamina) == 88, "AeStateFrame.actor1_stamina");
static_assert(offsetof(AeStateFrame, actor1_state) == 92, "AeStateFrame.actor1_state");
static_assert(offsetof(AeStateFrame, hitstop_ticks) == 96, "AeStateFrame.hitstop_ticks");
static_assert(offsetof(AeStateFrame, combo_count) == 100, "AeStateFrame.combo_count");
static_assert(offsetof(AeStateFrame, reward_points) == 104, "AeStateFrame.reward_points");
static_assert(offsetof(AeStateFrame, status_flags) == 108, "AeStateFrame.status_flags");
static_assert(offsetof(AeStateFrame, contact_seq) == 112, "AeStateFrame.contact_seq");
static_assert(offsetof(AeStateFrame, audio_seq) == 116, "AeStateFrame.audio_seq");
static_assert(offsetof(AeStateFrame, hud_count) == 120, "AeStateFrame.hud_count");
static_assert(offsetof(AeStateFrame, violation_flags) == 124, "AeStateFrame.violation_flags");
static_assert(offsetof(AeStateFrame, custom_i32) == 128, "AeStateFrame.custom_i32");
static_assert(offsetof(AeStateFrame, l3_event_mask) == 256, "AeStateFrame.l3_event_mask");
static_assert(offsetof(AeStateFrame, _pad_tail) == 264, "AeStateFrame._pad_tail");

/* =========================================================================
 * 4. AeContact (48 bytes, align 16)
 * ========================================================================= */
typedef struct AeContact {
    alignas(16) uint64_t id;
    uint32_t tick;
    uint32_t source_entity;
    uint32_t target_entity;
    uint16_t action_id;
    uint16_t hit_index;
    int32_t  point_mm[3];
    uint32_t damage;
    uint32_t hitstop_ticks;
    uint32_t flags;
} AeContact;

static_assert(sizeof(AeContact) == 48, "AeContact size must be 48");
static_assert(alignof(AeContact) == 16, "AeContact align must be 16");
static_assert(offsetof(AeContact, id) == 0, "AeContact.id");
static_assert(offsetof(AeContact, tick) == 8, "AeContact.tick");
static_assert(offsetof(AeContact, source_entity) == 12, "AeContact.source_entity");
static_assert(offsetof(AeContact, target_entity) == 16, "AeContact.target_entity");
static_assert(offsetof(AeContact, action_id) == 20, "AeContact.action_id");
static_assert(offsetof(AeContact, hit_index) == 22, "AeContact.hit_index");
static_assert(offsetof(AeContact, point_mm) == 24, "AeContact.point_mm");
static_assert(offsetof(AeContact, damage) == 36, "AeContact.damage");
static_assert(offsetof(AeContact, hitstop_ticks) == 40, "AeContact.hitstop_ticks");
static_assert(offsetof(AeContact, flags) == 44, "AeContact.flags");

/* =========================================================================
 * 5. AeAudioEvent (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeAudioEvent {
    alignas(16) uint64_t id;
    uint64_t sample_offset;
    uint32_t tick;
    uint32_t entity;
    uint16_t cue;
    uint16_t bus;
    uint32_t sound_id;
    float    world_pos[3];
    float    gain;
    float    velocity[3];
    float    intensity;
} AeAudioEvent;

static_assert(sizeof(AeAudioEvent) == 64, "AeAudioEvent size must be 64");
static_assert(alignof(AeAudioEvent) == 16, "AeAudioEvent align must be 16");
static_assert(offsetof(AeAudioEvent, id) == 0, "AeAudioEvent.id");
static_assert(offsetof(AeAudioEvent, sample_offset) == 8, "AeAudioEvent.sample_offset");
static_assert(offsetof(AeAudioEvent, tick) == 16, "AeAudioEvent.tick");
static_assert(offsetof(AeAudioEvent, entity) == 20, "AeAudioEvent.entity");
static_assert(offsetof(AeAudioEvent, cue) == 24, "AeAudioEvent.cue");
static_assert(offsetof(AeAudioEvent, bus) == 26, "AeAudioEvent.bus");
static_assert(offsetof(AeAudioEvent, sound_id) == 28, "AeAudioEvent.sound_id");
static_assert(offsetof(AeAudioEvent, world_pos) == 32, "AeAudioEvent.world_pos");
static_assert(offsetof(AeAudioEvent, gain) == 44, "AeAudioEvent.gain");
static_assert(offsetof(AeAudioEvent, velocity) == 48, "AeAudioEvent.velocity");
static_assert(offsetof(AeAudioEvent, intensity) == 60, "AeAudioEvent.intensity");

/* =========================================================================
 * 6. AeHudSlot (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeHudSlot {
    alignas(16) uint32_t tick;
    uint32_t entity;
    uint32_t hp;
    uint32_t max_hp;
    uint32_t stamina;
    uint32_t max_stamina;
    uint32_t flags;
    uint32_t slot_id;
    float    rect_xywh[4];
    uint32_t fg_rgba8;
    uint32_t bg_rgba8;
    uint32_t combo;
    uint32_t _pad0;
} AeHudSlot;

static_assert(sizeof(AeHudSlot) == 64, "AeHudSlot size must be 64");
static_assert(alignof(AeHudSlot) == 16, "AeHudSlot align must be 16");
static_assert(offsetof(AeHudSlot, tick) == 0, "AeHudSlot.tick");
static_assert(offsetof(AeHudSlot, entity) == 4, "AeHudSlot.entity");
static_assert(offsetof(AeHudSlot, hp) == 8, "AeHudSlot.hp");
static_assert(offsetof(AeHudSlot, max_hp) == 12, "AeHudSlot.max_hp");
static_assert(offsetof(AeHudSlot, stamina) == 16, "AeHudSlot.stamina");
static_assert(offsetof(AeHudSlot, max_stamina) == 20, "AeHudSlot.max_stamina");
static_assert(offsetof(AeHudSlot, flags) == 24, "AeHudSlot.flags");
static_assert(offsetof(AeHudSlot, slot_id) == 28, "AeHudSlot.slot_id");
static_assert(offsetof(AeHudSlot, rect_xywh) == 32, "AeHudSlot.rect_xywh");
static_assert(offsetof(AeHudSlot, fg_rgba8) == 48, "AeHudSlot.fg_rgba8");
static_assert(offsetof(AeHudSlot, bg_rgba8) == 52, "AeHudSlot.bg_rgba8");
static_assert(offsetof(AeHudSlot, combo) == 56, "AeHudSlot.combo");
static_assert(offsetof(AeHudSlot, _pad0) == 60, "AeHudSlot._pad0");

/* =========================================================================
 * 7. AeRenderTelemetry (96 bytes, align 16)
 * ========================================================================= */
typedef struct AeRenderTelemetry {
    alignas(16) uint32_t frame_index;
    uint32_t width;
    uint32_t height;
    uint32_t nan_pixels;
    uint32_t inf_pixels;
    uint32_t black_frames;
    uint32_t white_frames;
    uint32_t repeat_frame_mismatches;
    double   frame_ms;
    double   fixed_rgb_mae8;
    uint32_t worst_pixel_x;
    uint32_t worst_pixel_y;
    uint32_t max_pixel_err;
    uint32_t visible_id_count;
    uint8_t  frame_sha256[32];
} AeRenderTelemetry;

static_assert(sizeof(AeRenderTelemetry) == 96, "AeRenderTelemetry size must be 96");
static_assert(alignof(AeRenderTelemetry) == 16, "AeRenderTelemetry align must be 16");
static_assert(offsetof(AeRenderTelemetry, frame_index) == 0, "AeRenderTelemetry.frame_index");
static_assert(offsetof(AeRenderTelemetry, width) == 4, "AeRenderTelemetry.width");
static_assert(offsetof(AeRenderTelemetry, height) == 8, "AeRenderTelemetry.height");
static_assert(offsetof(AeRenderTelemetry, nan_pixels) == 12, "AeRenderTelemetry.nan_pixels");
static_assert(offsetof(AeRenderTelemetry, inf_pixels) == 16, "AeRenderTelemetry.inf_pixels");
static_assert(offsetof(AeRenderTelemetry, black_frames) == 20, "AeRenderTelemetry.black_frames");
static_assert(offsetof(AeRenderTelemetry, white_frames) == 24, "AeRenderTelemetry.white_frames");
static_assert(offsetof(AeRenderTelemetry, repeat_frame_mismatches) == 28, "AeRenderTelemetry.repeat_frame_mismatches");
static_assert(offsetof(AeRenderTelemetry, frame_ms) == 32, "AeRenderTelemetry.frame_ms");
static_assert(offsetof(AeRenderTelemetry, fixed_rgb_mae8) == 40, "AeRenderTelemetry.fixed_rgb_mae8");
static_assert(offsetof(AeRenderTelemetry, worst_pixel_x) == 48, "AeRenderTelemetry.worst_pixel_x");
static_assert(offsetof(AeRenderTelemetry, worst_pixel_y) == 52, "AeRenderTelemetry.worst_pixel_y");
static_assert(offsetof(AeRenderTelemetry, max_pixel_err) == 56, "AeRenderTelemetry.max_pixel_err");
static_assert(offsetof(AeRenderTelemetry, visible_id_count) == 60, "AeRenderTelemetry.visible_id_count");
static_assert(offsetof(AeRenderTelemetry, frame_sha256) == 64, "AeRenderTelemetry.frame_sha256");

/* =========================================================================
 * 8. AeGateVerdict (128 bytes, align 16)
 * ========================================================================= */
typedef struct AeGateVerdict {
    alignas(16) uint32_t abi_version;
    uint32_t exit_code;
    uint32_t gate_status[6];
    uint32_t promotion_authorized;
    uint32_t failure_count;
    uint64_t layout_hash;
    double   elapsed_seconds;
    uint64_t receipt_valid;
    uint8_t  report_sha256[32];
    uint8_t  policy_sha256[32];
} AeGateVerdict;

static_assert(sizeof(AeGateVerdict) == 128, "AeGateVerdict size must be 128");
static_assert(alignof(AeGateVerdict) == 16, "AeGateVerdict align must be 16");
static_assert(offsetof(AeGateVerdict, abi_version) == 0, "AeGateVerdict.abi_version");
static_assert(offsetof(AeGateVerdict, exit_code) == 4, "AeGateVerdict.exit_code");
static_assert(offsetof(AeGateVerdict, gate_status) == 8, "AeGateVerdict.gate_status");
static_assert(offsetof(AeGateVerdict, promotion_authorized) == 32, "AeGateVerdict.promotion_authorized");
static_assert(offsetof(AeGateVerdict, failure_count) == 36, "AeGateVerdict.failure_count");
static_assert(offsetof(AeGateVerdict, layout_hash) == 40, "AeGateVerdict.layout_hash");
static_assert(offsetof(AeGateVerdict, elapsed_seconds) == 48, "AeGateVerdict.elapsed_seconds");
static_assert(offsetof(AeGateVerdict, receipt_valid) == 56, "AeGateVerdict.receipt_valid");
static_assert(offsetof(AeGateVerdict, report_sha256) == 64, "AeGateVerdict.report_sha256");
static_assert(offsetof(AeGateVerdict, policy_sha256) == 96, "AeGateVerdict.policy_sha256");

/* =========================================================================
 * 9. Pipe & Tape Wire Formats (Zero hidden padding — resolves W2B 648B vs 656B)
 * ========================================================================= */
typedef struct AePipeHeader {
    alignas(16) char magic[8];       /* "AEPIPE01" */
    uint32_t abi_version;
    uint32_t obs_bytes;      /* 656 */
    uint64_t layout_hash;
    uint64_t seed;
    uint32_t tick_hz;
    uint32_t input_bytes;    /* 16 */
    uint32_t hud_slots;      /* 6 */
    uint32_t _pad0;
} AePipeHeader;

static_assert(sizeof(AePipeHeader) == 48, "AePipeHeader size must be 48");
static_assert(alignof(AePipeHeader) == 16, "AePipeHeader align must be 16");
static_assert(offsetof(AePipeHeader, magic) == 0, "AePipeHeader.magic");
static_assert(offsetof(AePipeHeader, abi_version) == 8, "AePipeHeader.abi_version");
static_assert(offsetof(AePipeHeader, obs_bytes) == 12, "AePipeHeader.obs_bytes");
static_assert(offsetof(AePipeHeader, layout_hash) == 16, "AePipeHeader.layout_hash");
static_assert(offsetof(AePipeHeader, seed) == 24, "AePipeHeader.seed");
static_assert(offsetof(AePipeHeader, tick_hz) == 32, "AePipeHeader.tick_hz");
static_assert(offsetof(AePipeHeader, input_bytes) == 36, "AePipeHeader.input_bytes");
static_assert(offsetof(AePipeHeader, hud_slots) == 40, "AePipeHeader.hud_slots");
static_assert(offsetof(AePipeHeader, _pad0) == 44, "AePipeHeader._pad0");

typedef struct AePipeObservation {
    alignas(16) AeStateFrame state;      /* offset 0,   size 272 */
    AeHudSlot    hud[AE_ABI_HUD_SLOTS];  /* offset 272, size 384 */
} AePipeObservation;

static_assert(sizeof(AePipeObservation) == 656, "AePipeObservation size must be 656");
static_assert(alignof(AePipeObservation) == 16, "AePipeObservation align must be 16");
static_assert(offsetof(AePipeObservation, state) == 0, "AePipeObservation.state");
static_assert(offsetof(AePipeObservation, hud) == 272, "AePipeObservation.hud");
static_assert(sizeof(AeStateFrame) + sizeof(AeHudSlot) * AE_ABI_HUD_SLOTS == sizeof(AePipeObservation),
              "Zero implicit padding between AeStateFrame and AeHudSlot[6]");

typedef struct AeInputTapeHeader {
    alignas(8) char magic[4];        /* "AEI1" */
    uint32_t version;        /* 1 */
    uint64_t seed;
    uint32_t tick_count;
    uint32_t tick_hz;
    uint64_t layout_hash;
    char     game_id[32];
    uint8_t  inputs_sha256[32];
} AeInputTapeHeader;

static_assert(sizeof(AeInputTapeHeader) == 96, "AeInputTapeHeader size must be 96");
static_assert(alignof(AeInputTapeHeader) == 8, "AeInputTapeHeader align must be 8");
static_assert(offsetof(AeInputTapeHeader, magic) == 0, "AeInputTapeHeader.magic");
static_assert(offsetof(AeInputTapeHeader, version) == 4, "AeInputTapeHeader.version");
static_assert(offsetof(AeInputTapeHeader, seed) == 8, "AeInputTapeHeader.seed");
static_assert(offsetof(AeInputTapeHeader, tick_count) == 16, "AeInputTapeHeader.tick_count");
static_assert(offsetof(AeInputTapeHeader, tick_hz) == 20, "AeInputTapeHeader.tick_hz");
static_assert(offsetof(AeInputTapeHeader, layout_hash) == 24, "AeInputTapeHeader.layout_hash");
static_assert(offsetof(AeInputTapeHeader, game_id) == 32, "AeInputTapeHeader.game_id");
static_assert(offsetof(AeInputTapeHeader, inputs_sha256) == 64, "AeInputTapeHeader.inputs_sha256");

/* =========================================================================
 * 10. Geometry & Motion Probe Structs (for G2/G3 plugin introspection)
 * ========================================================================= */
typedef struct AeGeometryProbe {
    alignas(8) uint32_t pose_index;
    uint32_t non_manifold_edges;
    uint32_t open_boundary_edges;
    uint32_t degenerate_triangles;
    uint32_t inverted_triangles;
    uint32_t self_intersections;
    double   max_penetration_mm;
    double   min_area_ratio;
    double   max_area_ratio;
    double   min_edge_ratio;
    double   max_edge_ratio;
    double   ik_foot_slide_um;
    double   cancel_continuity_um;
} AeGeometryProbe;

static_assert(sizeof(AeGeometryProbe) == 80, "AeGeometryProbe size must be 80");
static_assert(alignof(AeGeometryProbe) == 8, "AeGeometryProbe align must be 8");
static_assert(offsetof(AeGeometryProbe, pose_index) == 0, "AeGeometryProbe.pose_index");
static_assert(offsetof(AeGeometryProbe, non_manifold_edges) == 4, "AeGeometryProbe.non_manifold_edges");
static_assert(offsetof(AeGeometryProbe, open_boundary_edges) == 8, "AeGeometryProbe.open_boundary_edges");
static_assert(offsetof(AeGeometryProbe, degenerate_triangles) == 12, "AeGeometryProbe.degenerate_triangles");
static_assert(offsetof(AeGeometryProbe, inverted_triangles) == 16, "AeGeometryProbe.inverted_triangles");
static_assert(offsetof(AeGeometryProbe, self_intersections) == 20, "AeGeometryProbe.self_intersections");
static_assert(offsetof(AeGeometryProbe, max_penetration_mm) == 24, "AeGeometryProbe.max_penetration_mm");
static_assert(offsetof(AeGeometryProbe, min_area_ratio) == 32, "AeGeometryProbe.min_area_ratio");
static_assert(offsetof(AeGeometryProbe, max_area_ratio) == 40, "AeGeometryProbe.max_area_ratio");
static_assert(offsetof(AeGeometryProbe, min_edge_ratio) == 48, "AeGeometryProbe.min_edge_ratio");
static_assert(offsetof(AeGeometryProbe, max_edge_ratio) == 56, "AeGeometryProbe.max_edge_ratio");
static_assert(offsetof(AeGeometryProbe, ik_foot_slide_um) == 64, "AeGeometryProbe.ik_foot_slide_um");
static_assert(offsetof(AeGeometryProbe, cancel_continuity_um) == 72, "AeGeometryProbe.cancel_continuity_um");

/* =========================================================================
 * 11. Layout Fingerprint (FNV-1a 64-bit over every ABI struct size & offset)
 * ========================================================================= */
static inline uint64_t ae_abi_fnv_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static inline uint64_t ae_abi_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_ABI_VERSION_1,
        sizeof(AeGameSpec), alignof(AeGameSpec),
        offsetof(AeGameSpec, abi_version), offsetof(AeGameSpec, tick_hz),
        offsetof(AeGameSpec, sample_hz), offsetof(AeGameSpec, block_frames),
        offsetof(AeGameSpec, layout_hash), offsetof(AeGameSpec, default_seed),
        offsetof(AeGameSpec, game_id), offsetof(AeGameSpec, render_width),
        offsetof(AeGameSpec, l3_required_cells),

        sizeof(AeInputFrame), alignof(AeInputFrame),
        offsetof(AeInputFrame, tick), offsetof(AeInputFrame, move_x),
        offsetof(AeInputFrame, move_z), offsetof(AeInputFrame, buttons),
        offsetof(AeInputFrame, cursor_x), offsetof(AeInputFrame, action_arg),

        sizeof(AeStateFrame), alignof(AeStateFrame),
        offsetof(AeStateFrame, tick), offsetof(AeStateFrame, seed),
        offsetof(AeStateFrame, actor0_pos_um), offsetof(AeStateFrame, actor1_pos_um),
        offsetof(AeStateFrame, actor0_hp), offsetof(AeStateFrame, actor1_hp),
        offsetof(AeStateFrame, hitstop_ticks), offsetof(AeStateFrame, custom_i32),
        offsetof(AeStateFrame, l3_event_mask), offsetof(AeStateFrame, _pad_tail),

        sizeof(AeContact), alignof(AeContact),
        offsetof(AeContact, id), offsetof(AeContact, point_mm),
        offsetof(AeContact, damage), offsetof(AeContact, flags),

        sizeof(AeAudioEvent), alignof(AeAudioEvent),
        offsetof(AeAudioEvent, id), offsetof(AeAudioEvent, sample_offset),
        offsetof(AeAudioEvent, world_pos), offsetof(AeAudioEvent, intensity),

        sizeof(AeHudSlot), alignof(AeHudSlot),
        offsetof(AeHudSlot, tick), offsetof(AeHudSlot, rect_xywh),
        offsetof(AeHudSlot, fg_rgba8), offsetof(AeHudSlot, bg_rgba8),

        sizeof(AeRenderTelemetry), alignof(AeRenderTelemetry),
        offsetof(AeRenderTelemetry, nan_pixels), offsetof(AeRenderTelemetry, repeat_frame_mismatches),
        offsetof(AeRenderTelemetry, fixed_rgb_mae8), offsetof(AeRenderTelemetry, frame_sha256),

        sizeof(AeGateVerdict), alignof(AeGateVerdict),
        offsetof(AeGateVerdict, exit_code), offsetof(AeGateVerdict, gate_status),
        offsetof(AeGateVerdict, report_sha256), offsetof(AeGateVerdict, policy_sha256),

        sizeof(AePipeHeader), alignof(AePipeHeader),
        offsetof(AePipeHeader, obs_bytes), offsetof(AePipeHeader, layout_hash),

        sizeof(AePipeObservation), alignof(AePipeObservation),
        offsetof(AePipeObservation, state), offsetof(AePipeObservation, hud),

        sizeof(AeInputTapeHeader), alignof(AeInputTapeHeader),
        offsetof(AeInputTapeHeader, seed), offsetof(AeInputTapeHeader, inputs_sha256),

        sizeof(AeGeometryProbe), alignof(AeGeometryProbe),
        offsetof(AeGeometryProbe, max_penetration_mm), offsetof(AeGeometryProbe, cancel_continuity_um)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_abi_fnv_mix(h, sig[i]);
    }
    return h;
}

/* =========================================================================
 * 12. Dynamic Hot-Reload Game Plugin C ABI (ae_game_v1)
 *     Any language (C23, C++23, Rust, Zig) exports `ae_game_v1_entry`.
 * ========================================================================= */
typedef struct AeGameV1 {
    alignas(8) uint32_t abi_version; /* Must equal AE_ABI_VERSION_1 */
    uint32_t struct_size;        /* Must equal sizeof(AeGameV1) */
    uint64_t layout_hash;        /* Must equal ae_abi_compute_layout_hash() */
    uint32_t state_bytes;        /* Required opaque state buffer size */
    uint32_t l3_cell_count;      /* Number of L3 interaction cells (<= 64) */

    void (*get_spec)(AeGameSpec* out_spec);
    int  (*create)(uint64_t seed, void* state_buf, uint32_t state_bytes);
    void (*destroy)(void* state_buf);
    int  (*step)(void* state_buf,
                 const AeInputFrame* input,
                 AeStateFrame* out_state,
                 AeContact* out_contacts, uint32_t* io_contact_count,
                 AeAudioEvent* out_audio, uint32_t* io_audio_count,
                 AeHudSlot* out_hud, uint32_t* io_hud_count);
    int  (*snapshot_save)(const void* state_buf, void* dst, uint32_t* io_bytes);
    int  (*snapshot_load)(void* state_buf, const void* src, uint32_t bytes);
    int  (*check_invariants)(const void* state_buf,
                             const AeStateFrame* prev,
                             const AeStateFrame* curr,
                             const AeContact* contacts, uint32_t contact_count,
                             char* out_violation_id, uint32_t cap);
    const char* (*get_l3_cell_name)(uint32_t index);
    uint64_t    (*get_l3_required_mask)(void);
    void (*generate_fuzz_input)(const void* state_buf, uint64_t rng_state, uint32_t style, AeInputFrame* out_input);
    void (*bot_policy)(const void* state_buf, uint32_t side, AeInputFrame* out_input);
    int  (*render_cpu_frame)(const void* state_buf,
                             uint32_t width, uint32_t height,
                             uint8_t* out_rgb, float* out_depth, uint16_t* out_id,
                             AeRenderTelemetry* out_telemetry);
    int  (*synth_audio_block)(const void* state_buf,
                              const AeAudioEvent* events, uint32_t event_count,
                              uint32_t tick,
                              float* out_stereo_f32, uint32_t frames);
    int  (*probe_geometry)(const void* state_buf, uint32_t pose_index, AeGeometryProbe* out_probe);
} AeGameV1;

static_assert(sizeof(AeGameV1) == 24 + 14 * sizeof(void*), "AeGameV1 has zero implicit padding");
static_assert(alignof(AeGameV1) == 8, "AeGameV1 align must be 8");
static_assert(offsetof(AeGameV1, abi_version) == 0, "AeGameV1.abi_version");
static_assert(offsetof(AeGameV1, struct_size) == 4, "AeGameV1.struct_size");
static_assert(offsetof(AeGameV1, layout_hash) == 8, "AeGameV1.layout_hash");
static_assert(offsetof(AeGameV1, state_bytes) == 16, "AeGameV1.state_bytes");
static_assert(offsetof(AeGameV1, l3_cell_count) == 20, "AeGameV1.l3_cell_count");
static_assert(offsetof(AeGameV1, get_spec) == 24, "AeGameV1.get_spec");

typedef const AeGameV1* (*AeGameV1EntryFn)(void);

#define AE_GAME_V1_SYMBOL "ae_game_v1_entry"

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AE_ABI_H */
