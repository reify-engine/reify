/*
 * include/ae/rig_pose_v1.h — Independent Zero-Padding Per-Instance Skin Pose & Morph Target Sidecar (v1)
 *
 * Design invariants:
 *   1. ZERO modifications to frozen `abi_v3.h` — exposed via optional plugin symbol
 *      `ae_rig_pose_v1_entry`. Legacy ABI v3 plugins without this symbol continue to
 *      execute cleanly with manifest-driven clip sampling.
 *   2. Zero implicit compiler padding (-Wall -Wextra -Werror -Wpadded clean in C23 and C++23
 *      under both Clang 18 and GCC 13, 0-bit identical layout hash across all 4 combinations).
 *   3. Shared identically by `reify play`, `reify inspect`, and `reify vision-sheet` across both
 *      Vulkan (`T1Renderer`) and Apple Silicon Metal (`T1MetalRenderer`).
 *   4. Enables multiple instances sharing a single `mesh_id` to submit independent Dual-Quaternion
 *      bone palettes (`curr` and `prev`), independent `(clip_index, phase_q32)` overrides, and
 *      independent morph target weight vectors on every frame.
 */
#ifndef AE_RIG_POSE_V1_H
#define AE_RIG_POSE_V1_H

#include "ae/abi_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AE_RIG_POSE_V1_VERSION          1u
#define AE_RIG_POSE_V1_SYMBOL           "ae_rig_pose_v1_entry"
#define AE_RIG_POSE_V1_LAYOUT_SALT      0x4145524947503031ULL /* "AERIGP01" */
#define AE_RIG_POSE_INVALID_INDEX       0xFFFFFFFFu
#define AE_RIG_POSE_MAX_BONES           64u
#define AE_RIG_POSE_MAX_MORPH_WEIGHTS   64u

/* Structured validation error codes (never silent fallback on mismatched descriptor) */
#define AE_RIG_POSE_OK                       0
#define AE_RIG_POSE_ERR_NULL                -1
#define AE_RIG_POSE_ERR_VERSION             -2
#define AE_RIG_POSE_ERR_SIZE                -3
#define AE_RIG_POSE_ERR_LAYOUT_HASH         -4
#define AE_RIG_POSE_ERR_V3_LAYOUT_MISMATCH  -5
#define AE_RIG_POSE_ERR_NULL_QUERY          -6
#define AE_RIG_POSE_ERR_BOUNDS              -7
#define AE_RIG_POSE_ERR_BUFFER_TOO_SMALL    -8
#define AE_RIG_POSE_ERR_RESERVED_NONZERO    -9
#define AE_RIG_POSE_ERR_MORPH_CAP          -10
#define AE_RIG_POSE_ERR_BONE_CAP           -11

/* AeRigInstanceOverrideV1.flags */
#define AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE (1u << 0)
#define AE_RIG_OVERRIDE_HAS_PREV_PALETTE     (1u << 1)
#define AE_RIG_OVERRIDE_HAS_CLIP_PHASE       (1u << 2)
#define AE_RIG_OVERRIDE_HAS_PREV_PHASE       (1u << 3)
#define AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS    (1u << 4)
#define AE_RIG_OVERRIDE_HAS_PREV_MORPH       (1u << 5)
#define AE_RIG_OVERRIDE_LOOP_CLIP            (1u << 6)

/* =========================================================================
 * 1. AeRigDualQuatV1 (32 bytes, align 16, zero implicit padding)
 *    Unit Dual-Quaternion matching `ae::gfx::T1DualQuat` bit-for-bit.
 * ========================================================================= */
typedef struct AeRigDualQuatV1 {
    alignas(16) float real[4]; /* 0..15  (qx, qy, qz, qw) */
    float             dual[4]; /* 16..31 (dx, dy, dz, dw) */
} AeRigDualQuatV1;

static_assert(sizeof(AeRigDualQuatV1) == 32, "AeRigDualQuatV1 size must be 32");
static_assert(alignof(AeRigDualQuatV1) == 16, "AeRigDualQuatV1 align must be 16");
static_assert(offsetof(AeRigDualQuatV1, real) == 0, "AeRigDualQuatV1.real");
static_assert(offsetof(AeRigDualQuatV1, dual) == 16, "AeRigDualQuatV1.dual");

/* =========================================================================
 * 2. AeRigInstanceOverrideV1 (48 bytes, align 16, zero implicit padding)
 *    Per-instance skin pose and/or morph weight override matched against
 *    submitted `AeFrameInstance3DV3` records by `instance_index` or `instance_id`.
 * ========================================================================= */
typedef struct AeRigInstanceOverrideV1 {
    alignas(16) uint32_t object_id;                /* 0..3   matches AeFrameInstance3DV3.instance_id (0 = ignore) */
    uint32_t             instance_index;           /* 4..7   0-based 3D instance order, or AE_RIG_POSE_INVALID_INDEX */
    uint32_t             mesh_id;                  /* 8..11  expected base mesh_id, or AE_RIG_POSE_INVALID_INDEX */
    uint32_t             flags;                    /* 12..15 AE_RIG_OVERRIDE_* */
    uint32_t             bone_palette_offset;      /* 16..19 offset into AeRigFrameDescV1.curr_bones */
    uint32_t             prev_bone_palette_offset; /* 20..23 offset into AeRigFrameDescV1.prev_bones */
    uint32_t             bone_count;               /* 24..27 bone count for explicit palette (<= AE_RIG_POSE_MAX_BONES) */
    int32_t              clip_index;               /* 28..31 GLB clip index when HAS_CLIP_PHASE */
    uint32_t             phase_q32;                /* 32..35 normalized clip phase in [0..0xFFFFFFFF] */
    uint32_t             prev_phase_q32;           /* 36..39 previous tick clip phase when HAS_PREV_PHASE */
    uint16_t             morph_offset;             /* 40..41 offset into AeRigFrameDescV1.morph_weights */
    uint16_t             prev_morph_offset;        /* 42..43 offset into AeRigFrameDescV1.prev_morph_weights */
    uint16_t             morph_count;              /* 44..45 number of morph weights (<= AE_RIG_POSE_MAX_MORPH_WEIGHTS) */
    uint16_t             reserved_zero;            /* 46..47 must be 0 */
} AeRigInstanceOverrideV1;

static_assert(sizeof(AeRigInstanceOverrideV1) == 48, "AeRigInstanceOverrideV1 size must be 48");
static_assert(alignof(AeRigInstanceOverrideV1) == 16, "AeRigInstanceOverrideV1 align must be 16");
static_assert(offsetof(AeRigInstanceOverrideV1, object_id) == 0, "AeRigInstanceOverrideV1.object_id");
static_assert(offsetof(AeRigInstanceOverrideV1, instance_index) == 4, "AeRigInstanceOverrideV1.instance_index");
static_assert(offsetof(AeRigInstanceOverrideV1, mesh_id) == 8, "AeRigInstanceOverrideV1.mesh_id");
static_assert(offsetof(AeRigInstanceOverrideV1, flags) == 12, "AeRigInstanceOverrideV1.flags");
static_assert(offsetof(AeRigInstanceOverrideV1, bone_palette_offset) == 16, "AeRigInstanceOverrideV1.bone_palette_offset");
static_assert(offsetof(AeRigInstanceOverrideV1, prev_bone_palette_offset) == 20, "AeRigInstanceOverrideV1.prev_bone_palette_offset");
static_assert(offsetof(AeRigInstanceOverrideV1, bone_count) == 24, "AeRigInstanceOverrideV1.bone_count");
static_assert(offsetof(AeRigInstanceOverrideV1, clip_index) == 28, "AeRigInstanceOverrideV1.clip_index");
static_assert(offsetof(AeRigInstanceOverrideV1, phase_q32) == 32, "AeRigInstanceOverrideV1.phase_q32");
static_assert(offsetof(AeRigInstanceOverrideV1, prev_phase_q32) == 36, "AeRigInstanceOverrideV1.prev_phase_q32");
static_assert(offsetof(AeRigInstanceOverrideV1, morph_offset) == 40, "AeRigInstanceOverrideV1.morph_offset");
static_assert(offsetof(AeRigInstanceOverrideV1, prev_morph_offset) == 42, "AeRigInstanceOverrideV1.prev_morph_offset");
static_assert(offsetof(AeRigInstanceOverrideV1, morph_count) == 44, "AeRigInstanceOverrideV1.morph_count");
static_assert(offsetof(AeRigInstanceOverrideV1, reserved_zero) == 46, "AeRigInstanceOverrideV1.reserved_zero");

/* =========================================================================
 * 3. AeRigFrameDescV1 (32 + 5 * sizeof(void*) bytes, align 8, zero padding)
 *    Populated by `AeRigPoseV1::query_frame_rig` using caller-supplied scratch memory
 *    (or static/immutable plugin storage) valid for the duration of frame submission.
 * ========================================================================= */
typedef struct AeRigFrameDescV1 {
    alignas(8) uint32_t            override_count;     /* 0..3   */
    uint32_t                       curr_bone_count;    /* 4..7   */
    uint32_t                       prev_bone_count;    /* 8..11  */
    uint32_t                       morph_weight_count; /* 12..15 */
    uint32_t                       prev_morph_count;   /* 16..19 */
    uint32_t                       reserved_zero;      /* 20..23 */
    uint64_t                       pose_hash_64;       /* 24..31 optional plugin digest */
    const AeRigInstanceOverrideV1* overrides;          /* 32 + 0*ptr */
    const AeRigDualQuatV1*         curr_bones;         /* 32 + 1*ptr */
    const AeRigDualQuatV1*         prev_bones;         /* 32 + 2*ptr */
    const float*                   morph_weights;      /* 32 + 3*ptr */
    const float*                   prev_morph_weights; /* 32 + 4*ptr */
} AeRigFrameDescV1;

static_assert(sizeof(AeRigFrameDescV1) == 32 + 5 * sizeof(void*), "AeRigFrameDescV1 zero implicit padding");
static_assert(alignof(AeRigFrameDescV1) == 8, "AeRigFrameDescV1 align must be 8");
static_assert(offsetof(AeRigFrameDescV1, override_count) == 0, "AeRigFrameDescV1.override_count");
static_assert(offsetof(AeRigFrameDescV1, curr_bone_count) == 4, "AeRigFrameDescV1.curr_bone_count");
static_assert(offsetof(AeRigFrameDescV1, prev_bone_count) == 8, "AeRigFrameDescV1.prev_bone_count");
static_assert(offsetof(AeRigFrameDescV1, morph_weight_count) == 12, "AeRigFrameDescV1.morph_weight_count");
static_assert(offsetof(AeRigFrameDescV1, prev_morph_count) == 16, "AeRigFrameDescV1.prev_morph_count");
static_assert(offsetof(AeRigFrameDescV1, reserved_zero) == 20, "AeRigFrameDescV1.reserved_zero");
static_assert(offsetof(AeRigFrameDescV1, pose_hash_64) == 24, "AeRigFrameDescV1.pose_hash_64");
static_assert(offsetof(AeRigFrameDescV1, overrides) == 32, "AeRigFrameDescV1.overrides");
static_assert(offsetof(AeRigFrameDescV1, curr_bones) == 32 + 1 * sizeof(void*), "AeRigFrameDescV1.curr_bones");
static_assert(offsetof(AeRigFrameDescV1, prev_bones) == 32 + 2 * sizeof(void*), "AeRigFrameDescV1.prev_bones");
static_assert(offsetof(AeRigFrameDescV1, morph_weights) == 32 + 3 * sizeof(void*), "AeRigFrameDescV1.morph_weights");
static_assert(offsetof(AeRigFrameDescV1, prev_morph_weights) == 32 + 4 * sizeof(void*), "AeRigFrameDescV1.prev_morph_weights");

/* =========================================================================
 * 4. AeRigPoseV1 Root Descriptor (32 + sizeof(void*) bytes, align 8)
 *    Returned by optional plugin symbol `ae_rig_pose_v1_entry`.
 * ========================================================================= */
typedef int (*AeRigPoseV1QueryFn)(
    const void*       state,
    const void*       prev_state,
    double            alpha,
    AeRigFrameDescV1* out_desc,
    void*             scratch_buf,
    uint32_t          scratch_bytes);

typedef struct AeRigPoseV1 {
    alignas(8) uint32_t rig_version;     /* 0..3   (AE_RIG_POSE_V1_VERSION) */
    uint32_t            struct_size;     /* 4..7   (sizeof(AeRigPoseV1)) */
    uint64_t            layout_hash;     /* 8..15  (ae_rig_pose_v1_compute_layout_hash()) */
    uint64_t            v3_layout_hash;  /* 16..23 (ae_abi_v3_compute_layout_hash()) */
    uint32_t            max_bones;       /* 24..27 plugin hint (0 = unspecified) */
    uint32_t            scratch_bytes;   /* 28..31 recommended scratch buffer bytes */
    AeRigPoseV1QueryFn  query_frame_rig; /* 32 */
} AeRigPoseV1;

static_assert(sizeof(AeRigPoseV1) == 32 + sizeof(void*), "AeRigPoseV1 zero implicit padding");
static_assert(alignof(AeRigPoseV1) == 8, "AeRigPoseV1 align must be 8");
static_assert(offsetof(AeRigPoseV1, rig_version) == 0, "AeRigPoseV1.rig_version");
static_assert(offsetof(AeRigPoseV1, struct_size) == 4, "AeRigPoseV1.struct_size");
static_assert(offsetof(AeRigPoseV1, layout_hash) == 8, "AeRigPoseV1.layout_hash");
static_assert(offsetof(AeRigPoseV1, v3_layout_hash) == 16, "AeRigPoseV1.v3_layout_hash");
static_assert(offsetof(AeRigPoseV1, max_bones) == 24, "AeRigPoseV1.max_bones");
static_assert(offsetof(AeRigPoseV1, scratch_bytes) == 28, "AeRigPoseV1.scratch_bytes");
static_assert(offsetof(AeRigPoseV1, query_frame_rig) == 32, "AeRigPoseV1.query_frame_rig");

typedef const AeRigPoseV1* (*AeRigPoseV1EntryFn)(void);

/* =========================================================================
 * 5. Layout Hash & Pure Validation Helpers (C23 == C++23, Clang18 == GCC13)
 * ========================================================================= */
static inline uint64_t ae_rig_pose_v1_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_RIG_POSE_V1_LAYOUT_SALT,
        AE_RIG_POSE_V1_VERSION,
        ae_abi_v3_compute_layout_hash(),

        sizeof(AeRigDualQuatV1), alignof(AeRigDualQuatV1),
        offsetof(AeRigDualQuatV1, real),
        offsetof(AeRigDualQuatV1, dual),

        sizeof(AeRigInstanceOverrideV1), alignof(AeRigInstanceOverrideV1),
        offsetof(AeRigInstanceOverrideV1, object_id),
        offsetof(AeRigInstanceOverrideV1, instance_index),
        offsetof(AeRigInstanceOverrideV1, mesh_id),
        offsetof(AeRigInstanceOverrideV1, flags),
        offsetof(AeRigInstanceOverrideV1, bone_palette_offset),
        offsetof(AeRigInstanceOverrideV1, prev_bone_palette_offset),
        offsetof(AeRigInstanceOverrideV1, bone_count),
        offsetof(AeRigInstanceOverrideV1, clip_index),
        offsetof(AeRigInstanceOverrideV1, phase_q32),
        offsetof(AeRigInstanceOverrideV1, prev_phase_q32),
        offsetof(AeRigInstanceOverrideV1, morph_offset),
        offsetof(AeRigInstanceOverrideV1, prev_morph_offset),
        offsetof(AeRigInstanceOverrideV1, morph_count),
        offsetof(AeRigInstanceOverrideV1, reserved_zero),

        sizeof(AeRigFrameDescV1), alignof(AeRigFrameDescV1),
        offsetof(AeRigFrameDescV1, override_count),
        offsetof(AeRigFrameDescV1, curr_bone_count),
        offsetof(AeRigFrameDescV1, prev_bone_count),
        offsetof(AeRigFrameDescV1, morph_weight_count),
        offsetof(AeRigFrameDescV1, prev_morph_count),
        offsetof(AeRigFrameDescV1, reserved_zero),
        offsetof(AeRigFrameDescV1, pose_hash_64),
        offsetof(AeRigFrameDescV1, overrides),
        offsetof(AeRigFrameDescV1, curr_bones),
        offsetof(AeRigFrameDescV1, prev_bones),
        offsetof(AeRigFrameDescV1, morph_weights),
        offsetof(AeRigFrameDescV1, prev_morph_weights),

        sizeof(AeRigPoseV1), alignof(AeRigPoseV1),
        offsetof(AeRigPoseV1, rig_version),
        offsetof(AeRigPoseV1, struct_size),
        offsetof(AeRigPoseV1, layout_hash),
        offsetof(AeRigPoseV1, v3_layout_hash),
        offsetof(AeRigPoseV1, max_bones),
        offsetof(AeRigPoseV1, scratch_bytes),
        offsetof(AeRigPoseV1, query_frame_rig)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_abi_v2_fnv_mix(h, sig[i]);
    }
    return h;
}

static inline int ae_rig_pose_v1_validate(const AeRigPoseV1* api) {
    if (!api) return AE_RIG_POSE_ERR_NULL;
    if (api->rig_version != AE_RIG_POSE_V1_VERSION) return AE_RIG_POSE_ERR_VERSION;
    if (api->struct_size != (uint32_t)sizeof(AeRigPoseV1)) return AE_RIG_POSE_ERR_SIZE;
    if (api->layout_hash != ae_rig_pose_v1_compute_layout_hash()) return AE_RIG_POSE_ERR_LAYOUT_HASH;
    if (api->v3_layout_hash != ae_abi_v3_compute_layout_hash()) return AE_RIG_POSE_ERR_V3_LAYOUT_MISMATCH;
    if (!api->query_frame_rig) return AE_RIG_POSE_ERR_NULL_QUERY;
    return AE_RIG_POSE_OK;
}

static inline int ae_rig_frame_desc_v1_validate(const AeRigFrameDescV1* desc) {
    if (!desc) return AE_RIG_POSE_ERR_NULL;
    if (desc->reserved_zero != 0u) return AE_RIG_POSE_ERR_RESERVED_NONZERO;
    if (desc->override_count > 0u && !desc->overrides) return AE_RIG_POSE_ERR_BOUNDS;
    if (desc->curr_bone_count > 0u && !desc->curr_bones) return AE_RIG_POSE_ERR_BOUNDS;
    if (desc->prev_bone_count > 0u && !desc->prev_bones) return AE_RIG_POSE_ERR_BOUNDS;
    if (desc->morph_weight_count > 0u && !desc->morph_weights) return AE_RIG_POSE_ERR_BOUNDS;
    if (desc->prev_morph_count > 0u && !desc->prev_morph_weights) return AE_RIG_POSE_ERR_BOUNDS;

    for (uint32_t i = 0u; i < desc->override_count; ++i) {
        const AeRigInstanceOverrideV1* ov = &desc->overrides[i];
        if (ov->reserved_zero != 0u) return AE_RIG_POSE_ERR_RESERVED_NONZERO;
        if ((ov->flags & AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE) != 0u) {
            if (ov->bone_count == 0u) return AE_RIG_POSE_ERR_BOUNDS;
            if (ov->bone_count > AE_RIG_POSE_MAX_BONES) return AE_RIG_POSE_ERR_BONE_CAP;
            const uint64_t end = (uint64_t)ov->bone_palette_offset + (uint64_t)ov->bone_count;
            if (end > (uint64_t)desc->curr_bone_count) return AE_RIG_POSE_ERR_BOUNDS;
            if ((ov->flags & AE_RIG_OVERRIDE_HAS_PREV_PALETTE) != 0u) {
                const uint64_t pend = (uint64_t)ov->prev_bone_palette_offset + (uint64_t)ov->bone_count;
                if (pend > (uint64_t)desc->prev_bone_count) return AE_RIG_POSE_ERR_BOUNDS;
            }
        }
        if ((ov->flags & AE_RIG_OVERRIDE_HAS_CLIP_PHASE) != 0u) {
            if (ov->clip_index < 0) return AE_RIG_POSE_ERR_BOUNDS;
        }
        if ((ov->flags & AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS) != 0u) {
            if (ov->morph_count == 0u) return AE_RIG_POSE_ERR_BOUNDS;
            if (ov->morph_count > AE_RIG_POSE_MAX_MORPH_WEIGHTS) {
                return AE_RIG_POSE_ERR_MORPH_CAP;
            }
            const uint64_t mend = (uint64_t)ov->morph_offset + (uint64_t)ov->morph_count;
            if (mend > (uint64_t)desc->morph_weight_count) return AE_RIG_POSE_ERR_BOUNDS;
            if ((ov->flags & AE_RIG_OVERRIDE_HAS_PREV_MORPH) != 0u) {
                const uint64_t pmend = (uint64_t)ov->prev_morph_offset + (uint64_t)ov->morph_count;
                if (pmend > (uint64_t)desc->prev_morph_count) return AE_RIG_POSE_ERR_BOUNDS;
            }
        }
    }
    return AE_RIG_POSE_OK;
}

static inline uint64_t ae_rig_pose_v1_f32_bits(float v) {
    if (v == 0.0f) v = 0.0f; /* canonicalize -0.0f */
    uint32_t u = 0u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return (uint64_t)u;
}

static inline uint64_t ae_rig_frame_desc_v1_hash(const AeRigFrameDescV1* desc) {
    if (!desc) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = ae_abi_v2_fnv_mix(h, desc->override_count);
    h = ae_abi_v2_fnv_mix(h, desc->curr_bone_count);
    h = ae_abi_v2_fnv_mix(h, desc->prev_bone_count);
    h = ae_abi_v2_fnv_mix(h, desc->morph_weight_count);
    h = ae_abi_v2_fnv_mix(h, desc->prev_morph_count);
    for (uint32_t i = 0u; i < desc->override_count; ++i) {
        const AeRigInstanceOverrideV1* ov = &desc->overrides[i];
        h = ae_abi_v2_fnv_mix(h, ov->object_id);
        h = ae_abi_v2_fnv_mix(h, ov->instance_index);
        h = ae_abi_v2_fnv_mix(h, ov->mesh_id);
        h = ae_abi_v2_fnv_mix(h, ov->flags);
        h = ae_abi_v2_fnv_mix(h, ov->bone_palette_offset);
        h = ae_abi_v2_fnv_mix(h, ov->prev_bone_palette_offset);
        h = ae_abi_v2_fnv_mix(h, ov->bone_count);
        h = ae_abi_v2_fnv_mix(h, (uint64_t)(uint32_t)ov->clip_index);
        h = ae_abi_v2_fnv_mix(h, ov->phase_q32);
        h = ae_abi_v2_fnv_mix(h, ov->prev_phase_q32);
        h = ae_abi_v2_fnv_mix(h, ov->morph_offset);
        h = ae_abi_v2_fnv_mix(h, ov->prev_morph_offset);
        h = ae_abi_v2_fnv_mix(h, ov->morph_count);
    }
    for (uint32_t i = 0u; i < desc->curr_bone_count; ++i) {
        for (int k = 0; k < 4; ++k) {
            h = ae_abi_v2_fnv_mix(h, ae_rig_pose_v1_f32_bits(desc->curr_bones[i].real[k]));
            h = ae_abi_v2_fnv_mix(h, ae_rig_pose_v1_f32_bits(desc->curr_bones[i].dual[k]));
        }
    }
    if (desc->prev_bones) {
        for (uint32_t i = 0u; i < desc->prev_bone_count; ++i) {
            for (int k = 0; k < 4; ++k) {
                h = ae_abi_v2_fnv_mix(h, ae_rig_pose_v1_f32_bits(desc->prev_bones[i].real[k]));
                h = ae_abi_v2_fnv_mix(h, ae_rig_pose_v1_f32_bits(desc->prev_bones[i].dual[k]));
            }
        }
    }
    for (uint32_t i = 0u; i < desc->morph_weight_count; ++i) {
        h = ae_abi_v2_fnv_mix(h, ae_rig_pose_v1_f32_bits(desc->morph_weights[i]));
    }
    if (desc->prev_morph_weights) {
        for (uint32_t i = 0u; i < desc->prev_morph_count; ++i) {
            h = ae_abi_v2_fnv_mix(h, ae_rig_pose_v1_f32_bits(desc->prev_morph_weights[i]));
        }
    }
    return h;
}

#ifdef __cplusplus
}
#endif

#endif /* AE_RIG_POSE_V1_H */
