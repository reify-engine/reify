/*
 * include/ae/abi_v2.h — Unified Engine-Neutral Binary C23/C++23 Engine ABI (v2)
 *
 * Design invariants:
 *   1. Zero implicit compiler padding (-Wall -Wextra -Werror -Wpadded clean in C23 and C++23
 *      under both Clang 18 and GCC 13, including when compiled alongside all ae::core/sim/physics headers).
 *   2. Explicit coordinate system contract: Right-Handed (RH), +Y up, camera -Z forward,
 *      quaternion xyzw, 64-bit range-checked meter / millimeter / micrometer converters.
 *   3. Exact rational tick clock (AeRationalClock): 60Hz base tick, 20Hz sub-sim every 3 ticks,
 *      48kHz audio = 800 samples/tick, 128-sample blocks with exact 4 ticks = 25 blocks (0 drift),
 *      separate 144-sample lookahead latency tracking.
 *   4. Aligned opaque state contract: AeGameV2 declares state_align (minimum 64B supported) and
 *      provides aligned_alloc-based loader helpers.
 *   5. Variable N-entity observation section (AeEntityObsHeader + AeEntityObsRecord[N]):
 *      supports 1,000+ entities with lossless ID, generation, 64-bit um position, xyzw rotation,
 *      velocity, and state roundtrip.
 *   6. Complete layout hash covering ALL structs AND ALL AeGameV2 vtable function slots.
 */
#ifndef AE_ABI_V2_H
#define AE_ABI_V2_H

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L)
#include <stdalign.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define AE_ABI_VERSION_2        2u
#define AE_ABI_MIN_STATE_ALIGN  64u
#define AE_ENTITY_OBS_MAGIC     0x4145454Fu /* "AEEO" */
#define AE_ENTITY_OBS_VERSION   2u

/* Coordinate system & mathematical layout contract constants */
#define AE_HANDEDNESS_RIGHT     1u
#define AE_AXIS_POS_X           0u
#define AE_AXIS_NEG_X           1u
#define AE_AXIS_POS_Y           2u
#define AE_AXIS_NEG_Y           3u
#define AE_AXIS_POS_Z           4u
#define AE_AXIS_NEG_Z           5u
#define AE_QUAT_ORDER_XYZW      1u
#define AE_UNIT_METER           1u
#define AE_UNIT_MILLIMETER      2u
#define AE_UNIT_MICROMETER      3u
#define AE_MATRIX_ROW3X4        1u
#define AE_MATRIX_COL4X4        2u

/* Hash & serialization protocol tags */
#define AE_HASH_ALGO_XXH3_64    1u
#define AE_HASH_ALGO_FNV1A_64   2u
#define AE_ENDIAN_LITTLE        1u

/* Unit conversion error codes */
#define AE_UNIT_OK              0
#define AE_UNIT_ERR_NONFINITE   1
#define AE_UNIT_ERR_OVERFLOW    2
#define AE_UNIT_ERR_NULL        3

/* Phase codes */
#define AE_V2_PHASE_RUNNING     0u
#define AE_V2_PHASE_ENDED       1u
#define AE_V2_PHASE_PAUSED      2u
#define AE_V2_PHASE_ERROR       3u

/* =========================================================================
 * 1. AeCoordContract (32 bytes, align 16)
 * ========================================================================= */
typedef struct AeCoordContract {
    alignas(16) uint32_t handedness;
    uint32_t up_axis;
    uint32_t camera_forward;
    uint32_t quat_order;
    uint32_t length_unit;
    uint32_t matrix_layout;
    uint32_t _reserved0;
    uint32_t _reserved1;
} AeCoordContract;

static_assert(sizeof(AeCoordContract) == 32, "AeCoordContract size must be 32");
static_assert(alignof(AeCoordContract) == 16, "AeCoordContract align must be 16");
static_assert(offsetof(AeCoordContract, handedness) == 0, "AeCoordContract.handedness");
static_assert(offsetof(AeCoordContract, up_axis) == 4, "AeCoordContract.up_axis");
static_assert(offsetof(AeCoordContract, camera_forward) == 8, "AeCoordContract.camera_forward");
static_assert(offsetof(AeCoordContract, quat_order) == 12, "AeCoordContract.quat_order");
static_assert(offsetof(AeCoordContract, length_unit) == 16, "AeCoordContract.length_unit");
static_assert(offsetof(AeCoordContract, matrix_layout) == 20, "AeCoordContract.matrix_layout");
static_assert(offsetof(AeCoordContract, _reserved0) == 24, "AeCoordContract._reserved0");
static_assert(offsetof(AeCoordContract, _reserved1) == 28, "AeCoordContract._reserved1");

/* Valid axis & coordinate contract validation (P0-02) */
static inline bool ae_axis_is_valid(uint32_t axis) {
    return axis <= AE_AXIS_NEG_Z;
}

static inline bool ae_axes_are_orthogonal(uint32_t a, uint32_t b) {
    return ae_axis_is_valid(a) && ae_axis_is_valid(b) && ((a / 2u) != (b / 2u));
}

static inline bool ae_validate_coord_contract(const AeCoordContract* c) {
    if (!c) return false;
    if (c->handedness != AE_HANDEDNESS_RIGHT) return false;
    if (!ae_axes_are_orthogonal(c->up_axis, c->camera_forward)) return false;
    if (c->quat_order != AE_QUAT_ORDER_XYZW) return false;
    if (c->length_unit != AE_UNIT_METER &&
        c->length_unit != AE_UNIT_MILLIMETER &&
        c->length_unit != AE_UNIT_MICROMETER) {
        return false;
    }
    if (c->matrix_layout != AE_MATRIX_ROW3X4 && c->matrix_layout != AE_MATRIX_COL4X4) {
        return false;
    }
    if (c->_reserved0 != 0u || c->_reserved1 != 0u) return false;
    return true;
}

static inline AeCoordContract ae_coord_contract_default(void) {
    AeCoordContract c;
    c.handedness     = AE_HANDEDNESS_RIGHT;
    c.up_axis        = AE_AXIS_POS_Y;
    c.camera_forward = AE_AXIS_NEG_Z;
    c.quat_order     = AE_QUAT_ORDER_XYZW;
    c.length_unit    = AE_UNIT_METER;
    c.matrix_layout  = AE_MATRIX_ROW3X4;
    c._reserved0     = 0u;
    c._reserved1     = 0u;
    return c;
}

/* Converts row-major 3x4 (translation at indices 3,7,11) to column-major 4x4 (translation at 12,13,14). */
static inline void ae_mat3x4_to_col4x4(const float row3x4[12], float col4x4[16]) {
    col4x4[0]  = row3x4[0];  col4x4[1]  = row3x4[4];  col4x4[2]  = row3x4[8];  col4x4[3]  = 0.0f;
    col4x4[4]  = row3x4[1];  col4x4[5]  = row3x4[5];  col4x4[6]  = row3x4[9];  col4x4[7]  = 0.0f;
    col4x4[8]  = row3x4[2];  col4x4[9]  = row3x4[6];  col4x4[10] = row3x4[10]; col4x4[11] = 0.0f;
    col4x4[12] = row3x4[3];  col4x4[13] = row3x4[7];  col4x4[14] = row3x4[11]; col4x4[15] = 1.0f;
}

/* =========================================================================
 * 2. 64-bit Range-Checked Unit Converters (m <-> mm <-> um, zero libm)
 * ========================================================================= */
static inline bool ae_f64_is_finite(double v) {
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline int ae_mm_to_um_i32(int32_t mm, int32_t* out_um) {
    if (!out_um) return AE_UNIT_ERR_NULL;
    const int64_t v = (int64_t)mm * 1000LL;
    if (v > (int64_t)INT32_MAX || v < (int64_t)INT32_MIN) {
        return AE_UNIT_ERR_OVERFLOW;
    }
    *out_um = (int32_t)v;
    return AE_UNIT_OK;
}

static inline int ae_mm_to_um_i64(int64_t mm, int64_t* out_um) {
    if (!out_um) return AE_UNIT_ERR_NULL;
    const int64_t kMaxMm = INT64_MAX / 1000LL;
    const int64_t kMinMm = INT64_MIN / 1000LL;
    if (mm > kMaxMm || mm < kMinMm) {
        return AE_UNIT_ERR_OVERFLOW;
    }
    *out_um = mm * 1000LL;
    return AE_UNIT_OK;
}

static inline int ae_um_to_mm_i64(int64_t um, int64_t* out_mm) {
    if (!out_mm) return AE_UNIT_ERR_NULL;
    if (um >= 0) {
        if (um > INT64_MAX - 500LL) return AE_UNIT_ERR_OVERFLOW;
        *out_mm = (um + 500LL) / 1000LL;
    } else {
        if (um < INT64_MIN + 500LL) return AE_UNIT_ERR_OVERFLOW;
        *out_mm = (um - 500LL) / 1000LL;
    }
    return AE_UNIT_OK;
}

static inline int ae_meters_to_mm_i64(double meters, int64_t* out_mm) {
    if (!out_mm) return AE_UNIT_ERR_NULL;
    if (!ae_f64_is_finite(meters)) return AE_UNIT_ERR_NONFINITE;
    const double scaled = meters * 1000.0;
    /* Keep strictly within exact double-to-int64 representable bounds (+/- 9.0e15) */
    if (scaled > 9007199254740991.0 || scaled < -9007199254740991.0) {
        return AE_UNIT_ERR_OVERFLOW;
    }
    *out_mm = (int64_t)(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
    return AE_UNIT_OK;
}

static inline int ae_meters_to_um_i64(double meters, int64_t* out_um) {
    if (!out_um) return AE_UNIT_ERR_NULL;
    if (!ae_f64_is_finite(meters)) return AE_UNIT_ERR_NONFINITE;
    const double scaled = meters * 1000000.0;
    if (scaled > 9007199254740991.0 || scaled < -9007199254740991.0) {
        return AE_UNIT_ERR_OVERFLOW;
    }
    *out_um = (int64_t)(scaled >= 0.0 ? (scaled + 0.5) : (scaled - 0.5));
    return AE_UNIT_OK;
}

static inline int ae_meters_to_um_i32(double meters, int32_t* out_um) {
    if (!out_um) return AE_UNIT_ERR_NULL;
    int64_t v = 0;
    const int rc = ae_meters_to_um_i64(meters, &v);
    if (rc != AE_UNIT_OK) return rc;
    if (v > (int64_t)INT32_MAX || v < (int64_t)INT32_MIN) {
        return AE_UNIT_ERR_OVERFLOW;
    }
    *out_um = (int32_t)v;
    return AE_UNIT_OK;
}

static inline double ae_mm_to_meters_f64(int64_t mm) { return (double)mm * 0.001; }
static inline double ae_um_to_meters_f64(int64_t um) { return (double)um * 0.000001; }

/* =========================================================================
 * 3. AeRationalClock (48 bytes, align 16)
 *    60Hz base tick, 20Hz sub-sim every 3 ticks, 48kHz audio = 800 samples/tick,
 *    128-sample DSP blocks with exact 4 ticks = 25 blocks (3,200 samples, 0 drift).
 * ========================================================================= */
typedef struct AeRationalClock {
    alignas(16) uint64_t base_tick;
    uint64_t audio_epoch_sample;
    uint32_t tick_num;
    uint32_t tick_den;
    uint32_t sub_sim_divisor;
    uint32_t audio_sample_hz;
    uint32_t audio_block_frames;
    uint32_t audio_lookahead_frames;
    uint32_t audio_samples_remainder;
    uint32_t _pad0;
} AeRationalClock;

static_assert(sizeof(AeRationalClock) == 48, "AeRationalClock size must be 48");
static_assert(alignof(AeRationalClock) == 16, "AeRationalClock align must be 16");
static_assert(offsetof(AeRationalClock, base_tick) == 0, "AeRationalClock.base_tick");
static_assert(offsetof(AeRationalClock, audio_epoch_sample) == 8, "AeRationalClock.audio_epoch_sample");
static_assert(offsetof(AeRationalClock, tick_num) == 16, "AeRationalClock.tick_num");
static_assert(offsetof(AeRationalClock, tick_den) == 20, "AeRationalClock.tick_den");
static_assert(offsetof(AeRationalClock, sub_sim_divisor) == 24, "AeRationalClock.sub_sim_divisor");
static_assert(offsetof(AeRationalClock, audio_sample_hz) == 28, "AeRationalClock.audio_sample_hz");
static_assert(offsetof(AeRationalClock, audio_block_frames) == 32, "AeRationalClock.audio_block_frames");
static_assert(offsetof(AeRationalClock, audio_lookahead_frames) == 36, "AeRationalClock.audio_lookahead_frames");
static_assert(offsetof(AeRationalClock, audio_samples_remainder) == 40, "AeRationalClock.audio_samples_remainder");
static_assert(offsetof(AeRationalClock, _pad0) == 44, "AeRationalClock._pad0");

static inline AeRationalClock ae_clock_init_60hz_48khz(uint64_t audio_epoch_sample) {
    AeRationalClock clk;
    clk.base_tick               = 0ULL;
    clk.audio_epoch_sample      = audio_epoch_sample;
    clk.tick_num                = 1u;
    clk.tick_den                = 60u;
    clk.sub_sim_divisor         = 3u;     /* 60Hz / 3 = exact 20Hz */
    clk.audio_sample_hz         = 48000u;
    clk.audio_block_frames      = 128u;
    clk.audio_lookahead_frames  = 144u;   /* Output limiter lookahead tracked separately */
    clk.audio_samples_remainder = 0u;
    clk._pad0                   = 0u;
    return clk;
}

static inline bool ae_clock_samples_per_tick(const AeRationalClock* clk, uint64_t* out_samples) {
    if (!clk || !out_samples || clk->tick_num == 0u || clk->tick_den == 0u || clk->audio_sample_hz == 0u) {
        return false;
    }
    const uint64_t num = (uint64_t)clk->audio_sample_hz * (uint64_t)clk->tick_num;
    if ((num % (uint64_t)clk->tick_den) != 0ULL) return false;
    const uint64_t spt = num / (uint64_t)clk->tick_den;
    if (spt == 0ULL) return false;
    *out_samples = spt;
    return true;
}

static inline bool ae_clock_sub_sim_should_step(const AeRationalClock* clk, uint64_t tick) {
    if (!clk || clk->sub_sim_divisor == 0u) return false;
    return (tick % (uint64_t)clk->sub_sim_divisor) == 0ULL;
}

static inline bool ae_clock_event_sample_checked(const AeRationalClock* clk,
                                                 uint64_t tick,
                                                 uint32_t subsample,
                                                 uint64_t* out_sample) {
    if (!clk || !out_sample) return false;
    uint64_t spt = 0ULL;
    if (!ae_clock_samples_per_tick(clk, &spt) || spt == 0ULL) return false;
    if (tick > (UINT64_MAX - clk->audio_epoch_sample) / spt) return false;
    const uint64_t base = clk->audio_epoch_sample + (tick * spt);
    if ((uint64_t)subsample > UINT64_MAX - base) return false;
    *out_sample = base + (uint64_t)subsample;
    return true;
}

static inline bool ae_clock_output_sample_checked(const AeRationalClock* clk,
                                                  uint64_t tick,
                                                  uint32_t subsample,
                                                  uint64_t* out_sample) {
    uint64_t ev_sample = 0ULL;
    if (!ae_clock_event_sample_checked(clk, tick, subsample, &ev_sample)) return false;
    if ((uint64_t)clk->audio_lookahead_frames > UINT64_MAX - ev_sample) return false;
    *out_sample = ev_sample + (uint64_t)clk->audio_lookahead_frames;
    return true;
}

static inline uint64_t ae_clock_event_sample(const AeRationalClock* clk, uint64_t tick, uint32_t subsample) {
    uint64_t sample = 0ULL;
    if (!ae_clock_event_sample_checked(clk, tick, subsample, &sample)) return 0ULL;
    return sample;
}

static inline uint64_t ae_clock_output_sample(const AeRationalClock* clk, uint64_t tick, uint32_t subsample) {
    uint64_t sample = 0ULL;
    if (!ae_clock_output_sample_checked(clk, tick, subsample, &sample)) return 0ULL;
    return sample;
}

/* Advances rational clock by 1 base tick and returns exact 128-sample blocks due (6, 6, 6, 7 -> 25/4 ticks). */
static inline bool ae_clock_advance_tick(AeRationalClock* clk, uint32_t* out_blocks_due, bool* out_sub_sim) {
    if (!clk || !out_blocks_due || clk->audio_block_frames == 0u) return false;
    uint64_t spt = 0ULL;
    if (!ae_clock_samples_per_tick(clk, &spt)) return false;

    const bool run_sub = ae_clock_sub_sim_should_step(clk, clk->base_tick);
    if (out_sub_sim) *out_sub_sim = run_sub;

    const uint64_t total_samples = (uint64_t)clk->audio_samples_remainder + spt;
    *out_blocks_due = (uint32_t)(total_samples / (uint64_t)clk->audio_block_frames);
    clk->audio_samples_remainder = (uint32_t)(total_samples % (uint64_t)clk->audio_block_frames);
    clk->base_tick += 1ULL;
    return true;
}

/* =========================================================================
 * 4. AeGameSpecV2 (192 bytes, align 16)
 * ========================================================================= */
typedef struct AeGameSpecV2 {
    alignas(16) uint32_t abi_version;
    uint32_t struct_size;
    uint64_t layout_hash;
    uint64_t default_seed;
    uint32_t state_bytes;
    uint32_t state_align;
    uint32_t max_entities;
    uint32_t max_hud_slots;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t l3_required_cells;
    uint32_t hash_algorithm;
    uint32_t endianness;
    uint32_t flags;
    AeCoordContract coords;
    AeRationalClock clock;
    char     game_id[24];
    char     version[16];
    uint64_t _reserved0;
} AeGameSpecV2;

static_assert(sizeof(AeGameSpecV2) == 192, "AeGameSpecV2 size must be 192");
static_assert(alignof(AeGameSpecV2) == 16, "AeGameSpecV2 align must be 16");
static_assert(offsetof(AeGameSpecV2, abi_version) == 0, "AeGameSpecV2.abi_version");
static_assert(offsetof(AeGameSpecV2, struct_size) == 4, "AeGameSpecV2.struct_size");
static_assert(offsetof(AeGameSpecV2, layout_hash) == 8, "AeGameSpecV2.layout_hash");
static_assert(offsetof(AeGameSpecV2, default_seed) == 16, "AeGameSpecV2.default_seed");
static_assert(offsetof(AeGameSpecV2, state_bytes) == 24, "AeGameSpecV2.state_bytes");
static_assert(offsetof(AeGameSpecV2, state_align) == 28, "AeGameSpecV2.state_align");
static_assert(offsetof(AeGameSpecV2, max_entities) == 32, "AeGameSpecV2.max_entities");
static_assert(offsetof(AeGameSpecV2, max_hud_slots) == 36, "AeGameSpecV2.max_hud_slots");
static_assert(offsetof(AeGameSpecV2, render_width) == 40, "AeGameSpecV2.render_width");
static_assert(offsetof(AeGameSpecV2, render_height) == 44, "AeGameSpecV2.render_height");
static_assert(offsetof(AeGameSpecV2, l3_required_cells) == 48, "AeGameSpecV2.l3_required_cells");
static_assert(offsetof(AeGameSpecV2, hash_algorithm) == 52, "AeGameSpecV2.hash_algorithm");
static_assert(offsetof(AeGameSpecV2, endianness) == 56, "AeGameSpecV2.endianness");
static_assert(offsetof(AeGameSpecV2, flags) == 60, "AeGameSpecV2.flags");
static_assert(offsetof(AeGameSpecV2, coords) == 64, "AeGameSpecV2.coords");
static_assert(offsetof(AeGameSpecV2, clock) == 96, "AeGameSpecV2.clock");
static_assert(offsetof(AeGameSpecV2, game_id) == 144, "AeGameSpecV2.game_id");
static_assert(offsetof(AeGameSpecV2, version) == 168, "AeGameSpecV2.version");
static_assert(offsetof(AeGameSpecV2, _reserved0) == 184, "AeGameSpecV2._reserved0");

/* =========================================================================
 * 5. AeInputFrameV2 (32 bytes, align 8)
 * ========================================================================= */
typedef struct AeInputFrameV2 {
    alignas(8) uint64_t tick;
    int32_t  code;
    int32_t  args[4];
    uint16_t buttons;
    int8_t   move_x;
    int8_t   move_z;
} AeInputFrameV2;

static_assert(sizeof(AeInputFrameV2) == 32, "AeInputFrameV2 size must be 32");
static_assert(alignof(AeInputFrameV2) == 8, "AeInputFrameV2 align must be 8");
static_assert(offsetof(AeInputFrameV2, tick) == 0, "AeInputFrameV2.tick");
static_assert(offsetof(AeInputFrameV2, code) == 8, "AeInputFrameV2.code");
static_assert(offsetof(AeInputFrameV2, args) == 12, "AeInputFrameV2.args");
static_assert(offsetof(AeInputFrameV2, buttons) == 28, "AeInputFrameV2.buttons");
static_assert(offsetof(AeInputFrameV2, move_x) == 30, "AeInputFrameV2.move_x");
static_assert(offsetof(AeInputFrameV2, move_z) == 31, "AeInputFrameV2.move_z");

/* =========================================================================
 * 6. Variable N-Entity Observation Section (supports 1,000+ entities losslessly)
 *    AeEntityObsHeader (64 bytes, align 16) + AeEntityObsRecord[N] (80 bytes, align 16)
 * ========================================================================= */
typedef struct AeEntityObsHeader {
    alignas(16) uint32_t magic;
    uint32_t version;
    uint32_t record_stride;
    uint32_t entity_count;
    uint32_t entity_capacity;
    uint32_t coord_handedness;
    uint32_t coord_up_axis;
    uint32_t coord_cam_fwd;
    uint64_t tick;
    uint64_t total_byte_len;
    uint64_t frame_digest_xxh3; /* XXH3-64 over entire header (with this field zeroed) + entire payload */
    uint64_t state_hash_64;
} AeEntityObsHeader;

static_assert(sizeof(AeEntityObsHeader) == 64, "AeEntityObsHeader size must be 64");
static_assert(alignof(AeEntityObsHeader) == 16, "AeEntityObsHeader align must be 16");
static_assert(offsetof(AeEntityObsHeader, magic) == 0, "AeEntityObsHeader.magic");
static_assert(offsetof(AeEntityObsHeader, version) == 4, "AeEntityObsHeader.version");
static_assert(offsetof(AeEntityObsHeader, record_stride) == 8, "AeEntityObsHeader.record_stride");
static_assert(offsetof(AeEntityObsHeader, entity_count) == 12, "AeEntityObsHeader.entity_count");
static_assert(offsetof(AeEntityObsHeader, entity_capacity) == 16, "AeEntityObsHeader.entity_capacity");
static_assert(offsetof(AeEntityObsHeader, coord_handedness) == 20, "AeEntityObsHeader.coord_handedness");
static_assert(offsetof(AeEntityObsHeader, coord_up_axis) == 24, "AeEntityObsHeader.coord_up_axis");
static_assert(offsetof(AeEntityObsHeader, coord_cam_fwd) == 28, "AeEntityObsHeader.coord_cam_fwd");
static_assert(offsetof(AeEntityObsHeader, tick) == 32, "AeEntityObsHeader.tick");
static_assert(offsetof(AeEntityObsHeader, total_byte_len) == 40, "AeEntityObsHeader.total_byte_len");
static_assert(offsetof(AeEntityObsHeader, frame_digest_xxh3) == 48, "AeEntityObsHeader.frame_digest_xxh3");
static_assert(offsetof(AeEntityObsHeader, state_hash_64) == 56, "AeEntityObsHeader.state_hash_64");

typedef struct AeEntityObsRecord {
    alignas(16) uint32_t entity_id;
    uint32_t generation;
    uint32_t flags;
    uint16_t group_id;
    uint16_t state_code;
    int64_t  pos_um[3];
    float    rot_xyzw[4];
    int32_t  vel_mm_s[3];
    int32_t  health;
    int32_t  max_health;
    uint32_t status_bits;
} AeEntityObsRecord;

static_assert(sizeof(AeEntityObsRecord) == 80, "AeEntityObsRecord size must be 80");
static_assert(alignof(AeEntityObsRecord) == 16, "AeEntityObsRecord align must be 16");
static_assert(offsetof(AeEntityObsRecord, entity_id) == 0, "AeEntityObsRecord.entity_id");
static_assert(offsetof(AeEntityObsRecord, generation) == 4, "AeEntityObsRecord.generation");
static_assert(offsetof(AeEntityObsRecord, flags) == 8, "AeEntityObsRecord.flags");
static_assert(offsetof(AeEntityObsRecord, group_id) == 12, "AeEntityObsRecord.group_id");
static_assert(offsetof(AeEntityObsRecord, state_code) == 14, "AeEntityObsRecord.state_code");
static_assert(offsetof(AeEntityObsRecord, pos_um) == 16, "AeEntityObsRecord.pos_um");
static_assert(offsetof(AeEntityObsRecord, rot_xyzw) == 40, "AeEntityObsRecord.rot_xyzw");
static_assert(offsetof(AeEntityObsRecord, vel_mm_s) == 56, "AeEntityObsRecord.vel_mm_s");
static_assert(offsetof(AeEntityObsRecord, health) == 68, "AeEntityObsRecord.health");
static_assert(offsetof(AeEntityObsRecord, max_health) == 72, "AeEntityObsRecord.max_health");
static_assert(offsetof(AeEntityObsRecord, status_bits) == 76, "AeEntityObsRecord.status_bits");

/* =========================================================================
 * 7. AeStepSummaryV2 (64 bytes, align 16)
 * ========================================================================= */
typedef struct AeStepSummaryV2 {
    alignas(16) uint64_t tick;
    uint64_t state_hash_64;
    uint64_t audio_sample_cursor;
    uint64_t l3_event_mask;
    uint32_t phase;
    uint32_t entity_count;
    uint32_t audio_blocks_due;
    uint32_t sub_sim_stepped;
    uint32_t violation_flags;
    uint32_t status_flags;
    int32_t  elapsed_ms;
    uint32_t _pad0;
} AeStepSummaryV2;

static_assert(sizeof(AeStepSummaryV2) == 64, "AeStepSummaryV2 size must be 64");
static_assert(alignof(AeStepSummaryV2) == 16, "AeStepSummaryV2 align must be 16");
static_assert(offsetof(AeStepSummaryV2, tick) == 0, "AeStepSummaryV2.tick");
static_assert(offsetof(AeStepSummaryV2, state_hash_64) == 8, "AeStepSummaryV2.state_hash_64");
static_assert(offsetof(AeStepSummaryV2, audio_sample_cursor) == 16, "AeStepSummaryV2.audio_sample_cursor");
static_assert(offsetof(AeStepSummaryV2, l3_event_mask) == 24, "AeStepSummaryV2.l3_event_mask");
static_assert(offsetof(AeStepSummaryV2, phase) == 32, "AeStepSummaryV2.phase");
static_assert(offsetof(AeStepSummaryV2, entity_count) == 36, "AeStepSummaryV2.entity_count");
static_assert(offsetof(AeStepSummaryV2, audio_blocks_due) == 40, "AeStepSummaryV2.audio_blocks_due");
static_assert(offsetof(AeStepSummaryV2, sub_sim_stepped) == 44, "AeStepSummaryV2.sub_sim_stepped");
static_assert(offsetof(AeStepSummaryV2, violation_flags) == 48, "AeStepSummaryV2.violation_flags");
static_assert(offsetof(AeStepSummaryV2, status_flags) == 52, "AeStepSummaryV2.status_flags");
static_assert(offsetof(AeStepSummaryV2, elapsed_ms) == 56, "AeStepSummaryV2.elapsed_ms");
static_assert(offsetof(AeStepSummaryV2, _pad0) == 60, "AeStepSummaryV2._pad0");

/* =========================================================================
 * 7b. Versioned V2 Extension Structs & Table (HUD / Contacts / Audio / Geo / Fuzz)
 *     Zero implicit padding (-Wpadded clean in C23 and C++23).
 * ========================================================================= */
#define AE_GAME_V2_EXT_VERSION 1u

/*
 * AeHudSlotV2 color byte-order contract (zero ABI change; verified by `reify run`/`reify gate` WCAG check):
 *   - AeHudSlotV2::fg_rgba8 and bg_rgba8 use packed big-endian RGBA (`0xRRGGBBAA`):
 *       bits [31:24] = R, bits [23:16] = G, bits [15:8] = B, bits [7:0] = A.
 *   - By contrast, ae::ui::rgba8_pack(r, g, b, a), AeUiDrawCmd, AeFrame2D*V3, and GPU shaders use
 *     little-endian memory-order RGBA (`0xAABBGGRR`, bytes [R, G, B, A]):
 *       bits [7:0] = R, bits [15:8] = G, bits [23:16] = B, bits [31:24] = A.
 *   Always convert via ae_ui_rgba8_to_hud_rgba8() / ae_hud_rgba_to_argb() when copying UI colors into AeHudSlotV2.
 */
static inline uint32_t ae_hud_rgba8_pack(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return ((uint32_t)r << 24u) | ((uint32_t)g << 16u) | ((uint32_t)b << 8u) | (uint32_t)a;
}

static inline uint32_t ae_ui_rgba8_to_hud_rgba8(uint32_t ui_rgba8) {
    const uint32_t r = (ui_rgba8 >> 0u) & 0xFFu;
    const uint32_t g = (ui_rgba8 >> 8u) & 0xFFu;
    const uint32_t b = (ui_rgba8 >> 16u) & 0xFFu;
    const uint32_t a = (ui_rgba8 >> 24u) & 0xFFu;
    return (r << 24u) | (g << 16u) | (b << 8u) | a;
}

static inline uint32_t ae_hud_rgba8_to_ui_rgba8(uint32_t hud_rgba8) {
    const uint32_t r = (hud_rgba8 >> 24u) & 0xFFu;
    const uint32_t g = (hud_rgba8 >> 16u) & 0xFFu;
    const uint32_t b = (hud_rgba8 >> 8u) & 0xFFu;
    const uint32_t a = (hud_rgba8 >> 0u) & 0xFFu;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

/* Convenience alias converting ae::ui::rgba8_pack (0xAABBGGRR) to AeHudSlotV2 packed HUD format (0xRRGGBBAA). */
static inline uint32_t ae_hud_rgba_to_argb(uint32_t ui_rgba8) {
    return ae_ui_rgba8_to_hud_rgba8(ui_rgba8);
}

typedef struct AeHudSlotV2 {
    alignas(16) uint32_t slot_id;
    uint32_t flags;
    int32_t  x_px;
    int32_t  y_px;
    int32_t  w_px;
    int32_t  h_px;
    uint32_t fg_rgba8; /* Packed 0xRRGGBBAA (R=[31:24], G=[23:16], B=[15:8], A=[7:0]); use ae_hud_rgba_to_argb() from ae::ui */
    uint32_t bg_rgba8; /* Packed 0xRRGGBBAA (R=[31:24], G=[23:16], B=[15:8], A=[7:0]); use ae_hud_rgba_to_argb() from ae::ui */
    uint32_t hp;
    uint32_t max_hp;
    uint32_t stamina;
    uint32_t max_stamina;
    int32_t  value0;
    int32_t  value1;
    uint32_t _pad0;
    uint32_t _pad1;
} AeHudSlotV2;

static_assert(sizeof(AeHudSlotV2) == 64, "AeHudSlotV2 size must be 64");
static_assert(alignof(AeHudSlotV2) == 16, "AeHudSlotV2 align must be 16");

typedef struct AeContactEventV2 {
    alignas(16) uint32_t tick;
    uint32_t attacker_id;
    uint32_t defender_id;
    uint32_t flags;
    int32_t  damage;
    int32_t  knockback_um;
    int32_t  hit_x_um;
    int32_t  hit_y_um;
} AeContactEventV2;

static_assert(sizeof(AeContactEventV2) == 32, "AeContactEventV2 size must be 32");
static_assert(alignof(AeContactEventV2) == 16, "AeContactEventV2 align must be 16");

typedef struct AeAudioEventV2 {
    alignas(8) uint64_t sample_time;
    uint32_t cue_id;
    uint32_t bus_id;
    float    gain;
    float    pan;
    float    pitch;
    uint32_t flags;
} AeAudioEventV2;

static_assert(sizeof(AeAudioEventV2) == 32, "AeAudioEventV2 size must be 32");
static_assert(alignof(AeAudioEventV2) == 8, "AeAudioEventV2 align must be 8");

typedef struct AeGameV2Ext {
    alignas(8) uint32_t ext_version;   /* Must equal AE_GAME_V2_EXT_VERSION */
    uint32_t struct_size;              /* Must equal sizeof(AeGameV2Ext) */
    uint64_t layout_hash;              /* Must equal ae_abi_v2_compute_layout_hash() */

    int  (*extract_step_events)(const void* state_buf,
                                AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                                AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                                AeAudioEventV2* out_audio, uint32_t* io_audio_count);
    void (*generate_fuzz_input)(const void* state_buf, uint64_t rng_val,
                                uint32_t style, AeInputFrameV2* out_input);
    int  (*render_cpu_frame)(const void* state_buf, uint32_t width, uint32_t height,
                             uint8_t* rgba8_out);
    int  (*synth_audio_block)(const void* state_buf, uint64_t start_sample,
                              uint32_t frames, uint32_t sample_hz, float* stereo_f32_out);
    int  (*probe_geometry)(const void* state_buf,
                           double* out_min_clearance_m,
                           uint32_t* out_interpenetration_count);
} AeGameV2Ext;

static_assert(sizeof(AeGameV2Ext) == 16 + 5 * sizeof(void*), "AeGameV2Ext must have zero implicit padding");
static_assert(alignof(AeGameV2Ext) == 8, "AeGameV2Ext align must be 8");
static_assert(offsetof(AeGameV2Ext, ext_version) == 0, "AeGameV2Ext.ext_version");
static_assert(offsetof(AeGameV2Ext, struct_size) == 4, "AeGameV2Ext.struct_size");
static_assert(offsetof(AeGameV2Ext, layout_hash) == 8, "AeGameV2Ext.layout_hash");
static_assert(offsetof(AeGameV2Ext, extract_step_events) == 16, "AeGameV2Ext.extract_step_events");

/* =========================================================================
 * 8. AeGameV2 Dynamic Plugin Entrypoint Table (aligned state_align >= 64)
 * ========================================================================= */
typedef struct AeGameV2 {
    alignas(8) uint32_t abi_version;   /* Must equal AE_ABI_VERSION_2 */
    uint32_t struct_size;              /* Must equal sizeof(AeGameV2) */
    uint64_t layout_hash;              /* Must equal ae_abi_v2_compute_layout_hash() */
    uint32_t state_bytes;              /* Required opaque state buffer size */
    uint32_t state_align;              /* Required alignment (power of 2, >= 64 supported by loader) */
    uint32_t max_entities;             /* Declared entity capacity (supports 1,000+) */
    uint32_t l3_cell_count;            /* Number of L3 cells */

    void (*get_spec)(AeGameSpecV2* out_spec);
    int  (*create)(uint64_t seed, void* state_buf, uint32_t state_bytes, uint32_t state_align);
    void (*destroy)(void* state_buf);
    int  (*step)(void* state_buf,
                 const AeInputFrameV2* inputs, uint32_t input_count,
                 AeStepSummaryV2* out_summary);
    int  (*extract_entities)(const void* state_buf,
                             AeEntityObsHeader* out_header,
                             AeEntityObsRecord* out_records,
                             uint32_t record_capacity);
    int  (*snapshot_save)(const void* state_buf, void* dst, uint32_t* io_bytes);
    int  (*snapshot_load)(void* state_buf, const void* src, uint32_t bytes);
    int  (*check_invariants)(const void* state_buf,
                             const AeStepSummaryV2* prev,
                             const AeStepSummaryV2* curr,
                             char* out_violation_id, uint32_t cap);
    const char* (*get_l3_cell_name)(uint32_t index);
    uint64_t    (*get_l3_required_mask)(void);
    void (*bot_policy)(const void* state_buf, uint32_t side, AeInputFrameV2* out_input);
    const char* (*get_last_error)(const void* state_buf);
    const AeGameV2Ext* ext;            /* Optional versioned extension table (NULL if pure-sim) */
} AeGameV2;

static_assert(sizeof(AeGameV2) == 32 + 13 * sizeof(void*), "AeGameV2 must have zero implicit padding");
static_assert(alignof(AeGameV2) == 8, "AeGameV2 align must be 8");
static_assert(offsetof(AeGameV2, abi_version) == 0, "AeGameV2.abi_version");
static_assert(offsetof(AeGameV2, struct_size) == 4, "AeGameV2.struct_size");
static_assert(offsetof(AeGameV2, layout_hash) == 8, "AeGameV2.layout_hash");
static_assert(offsetof(AeGameV2, state_bytes) == 16, "AeGameV2.state_bytes");
static_assert(offsetof(AeGameV2, state_align) == 20, "AeGameV2.state_align");
static_assert(offsetof(AeGameV2, max_entities) == 24, "AeGameV2.max_entities");
static_assert(offsetof(AeGameV2, l3_cell_count) == 28, "AeGameV2.l3_cell_count");
static_assert(offsetof(AeGameV2, get_spec) == 32, "AeGameV2.get_spec");

typedef const AeGameV2* (*AeGameV2EntryFn)(void);
#define AE_GAME_V2_SYMBOL "ae_game_v2_entry"

/* =========================================================================
 * 9. Complete Layout Hash (covers EVERY struct AND EVERY AeGameV2 vtable slot)
 * ========================================================================= */
static inline uint64_t ae_abi_v2_fnv_mix(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t ae_abi_v2_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_ABI_VERSION_2,
        sizeof(AeCoordContract), alignof(AeCoordContract),
        offsetof(AeCoordContract, handedness), offsetof(AeCoordContract, up_axis),
        offsetof(AeCoordContract, camera_forward), offsetof(AeCoordContract, quat_order),
        offsetof(AeCoordContract, length_unit), offsetof(AeCoordContract, matrix_layout),

        sizeof(AeRationalClock), alignof(AeRationalClock),
        offsetof(AeRationalClock, base_tick), offsetof(AeRationalClock, audio_epoch_sample),
        offsetof(AeRationalClock, tick_num), offsetof(AeRationalClock, tick_den),
        offsetof(AeRationalClock, sub_sim_divisor), offsetof(AeRationalClock, audio_sample_hz),
        offsetof(AeRationalClock, audio_block_frames), offsetof(AeRationalClock, audio_lookahead_frames),
        offsetof(AeRationalClock, audio_samples_remainder),

        sizeof(AeGameSpecV2), alignof(AeGameSpecV2),
        offsetof(AeGameSpecV2, abi_version), offsetof(AeGameSpecV2, state_bytes),
        offsetof(AeGameSpecV2, state_align), offsetof(AeGameSpecV2, max_entities),
        offsetof(AeGameSpecV2, coords), offsetof(AeGameSpecV2, clock),
        offsetof(AeGameSpecV2, game_id), offsetof(AeGameSpecV2, version),

        sizeof(AeInputFrameV2), alignof(AeInputFrameV2),
        offsetof(AeInputFrameV2, tick), offsetof(AeInputFrameV2, code),
        offsetof(AeInputFrameV2, args), offsetof(AeInputFrameV2, buttons),

        sizeof(AeEntityObsHeader), alignof(AeEntityObsHeader),
        offsetof(AeEntityObsHeader, magic), offsetof(AeEntityObsHeader, record_stride),
        offsetof(AeEntityObsHeader, entity_count), offsetof(AeEntityObsHeader, entity_capacity),
        offsetof(AeEntityObsHeader, tick), offsetof(AeEntityObsHeader, total_byte_len),
        offsetof(AeEntityObsHeader, frame_digest_xxh3), offsetof(AeEntityObsHeader, state_hash_64),

        sizeof(AeEntityObsRecord), alignof(AeEntityObsRecord),
        offsetof(AeEntityObsRecord, entity_id), offsetof(AeEntityObsRecord, generation),
        offsetof(AeEntityObsRecord, pos_um), offsetof(AeEntityObsRecord, rot_xyzw),
        offsetof(AeEntityObsRecord, vel_mm_s), offsetof(AeEntityObsRecord, health),
        offsetof(AeEntityObsRecord, status_bits),

        sizeof(AeStepSummaryV2), alignof(AeStepSummaryV2),
        offsetof(AeStepSummaryV2, tick), offsetof(AeStepSummaryV2, state_hash_64),
        offsetof(AeStepSummaryV2, audio_sample_cursor), offsetof(AeStepSummaryV2, phase),
        offsetof(AeStepSummaryV2, entity_count), offsetof(AeStepSummaryV2, audio_blocks_due),

        sizeof(AeHudSlotV2), alignof(AeHudSlotV2),
        sizeof(AeContactEventV2), alignof(AeContactEventV2),
        sizeof(AeAudioEventV2), alignof(AeAudioEventV2),
        sizeof(AeGameV2Ext), alignof(AeGameV2Ext),
        offsetof(AeGameV2Ext, ext_version), offsetof(AeGameV2Ext, struct_size),
        offsetof(AeGameV2Ext, layout_hash), offsetof(AeGameV2Ext, extract_step_events),
        offsetof(AeGameV2Ext, generate_fuzz_input), offsetof(AeGameV2Ext, render_cpu_frame),
        offsetof(AeGameV2Ext, synth_audio_block), offsetof(AeGameV2Ext, probe_geometry),

        sizeof(AeGameV2), alignof(AeGameV2),
        offsetof(AeGameV2, abi_version), offsetof(AeGameV2, struct_size),
        offsetof(AeGameV2, layout_hash), offsetof(AeGameV2, state_bytes),
        offsetof(AeGameV2, state_align), offsetof(AeGameV2, max_entities),
        offsetof(AeGameV2, l3_cell_count),
        offsetof(AeGameV2, get_spec), offsetof(AeGameV2, create),
        offsetof(AeGameV2, destroy), offsetof(AeGameV2, step),
        offsetof(AeGameV2, extract_entities), offsetof(AeGameV2, snapshot_save),
        offsetof(AeGameV2, snapshot_load), offsetof(AeGameV2, check_invariants),
        offsetof(AeGameV2, get_l3_cell_name), offsetof(AeGameV2, get_l3_required_mask),
        offsetof(AeGameV2, bot_policy), offsetof(AeGameV2, get_last_error),
        offsetof(AeGameV2, ext)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_abi_v2_fnv_mix(h, sig[i]);
    }
    return h;
}

/* =========================================================================
 * 10. Aligned State Loader Helpers (guarantees >= 64B alignment via aligned_alloc)
 * ========================================================================= */
static inline bool ae_v2_is_valid_align(size_t align) {
    return align >= AE_ABI_MIN_STATE_ALIGN && ((align & (align - 1u)) == 0u);
}

static inline void* ae_v2_alloc_state(size_t state_bytes, size_t state_align) {
    const size_t eff_align = (state_align < AE_ABI_MIN_STATE_ALIGN) ? AE_ABI_MIN_STATE_ALIGN : state_align;
    if ((eff_align & (eff_align - 1u)) != 0u || state_bytes == 0u) return NULL;
    const size_t padded_size = (state_bytes + eff_align - 1u) & ~(eff_align - 1u);
    if (padded_size < state_bytes) return NULL; /* overflow guard */
    void* ptr = aligned_alloc(eff_align, padded_size);
    if (!ptr) return NULL;
    if (((uintptr_t)ptr % eff_align) != 0u) {
        free(ptr);
        return NULL;
    }
    memset(ptr, 0, padded_size);
    return ptr;
}

static inline void ae_v2_free_state(void* ptr) {
    free(ptr);
}

/* Validates an AeGameV2 vtable before executing any plugin callback. */
static inline bool ae_v2_validate_table(const AeGameV2* tbl) {
    if (!tbl) return false;
    if (tbl->abi_version != AE_ABI_VERSION_2) return false;
    if (tbl->struct_size != sizeof(AeGameV2)) return false;
    if (tbl->layout_hash != ae_abi_v2_compute_layout_hash()) return false;
    if (tbl->state_bytes == 0u) return false;
    if (!ae_v2_is_valid_align(tbl->state_align)) return false;
    if (!tbl->get_spec || !tbl->create || !tbl->destroy || !tbl->step ||
        !tbl->extract_entities || !tbl->snapshot_save || !tbl->snapshot_load) {
        return false;
    }
    if (tbl->ext != NULL) {
        if (tbl->ext->ext_version != AE_GAME_V2_EXT_VERSION) return false;
        if (tbl->ext->struct_size != sizeof(AeGameV2Ext)) return false;
        if (tbl->ext->layout_hash != ae_abi_v2_compute_layout_hash()) return false;
    }
    return true;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AE_ABI_V2_H */
