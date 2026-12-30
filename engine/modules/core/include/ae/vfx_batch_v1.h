/*
 * include/ae/vfx_batch_v1.h — Independent Zero-Padding VFX Batch Sidecar ABI (v1)
 *
 * Design invariants:
 *   1. ZERO modifications to frozen `abi_v3.h` — exposed via optional plugin symbol
 *      `ae_vfx_batch_v1_entry`. Legacy ABI v3 plugins without this symbol continue to
 *      execute cleanly with zero VFX overhead.
 *   2. Zero implicit compiler padding (-Wall -Wextra -Werror -Wpadded -pedantic clean in
 *      ISO C23 and C++23 under both Clang 18 and GCC 13; 0-bit identical layout hash).
 *   3. 1:1 binary layout parity with GPU structs in `ae/vfx/vfx_types.hpp` and
 *      `vfx_common.glsl` (`AeVfxParticleV1` 64B, `AeVfxRibbonVertV1` 64B,
 *      `AeVfxDecalV1` 192B) enabling zero-copy CPU->GPU submission on Vulkan and Metal.
 */
#ifndef AE_VFX_BATCH_V1_H
#define AE_VFX_BATCH_V1_H

#include "ae/abi_v3.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AE_VFX_BATCH_V1_VERSION      1u
#define AE_VFX_BATCH_V1_SYMBOL       "ae_vfx_batch_v1_entry"
#define AE_VFX_BATCH_V1_LAYOUT_SALT  0x4145564658423031ULL /* "AEVFXB01" */

/* Structured validation error codes (fail-closed; never silent fallback) */
#define AE_VFX_BATCH_OK                       0
#define AE_VFX_BATCH_ERR_NULL                -1
#define AE_VFX_BATCH_ERR_VERSION             -2
#define AE_VFX_BATCH_ERR_SIZE                -3
#define AE_VFX_BATCH_ERR_LAYOUT_HASH         -4
#define AE_VFX_BATCH_ERR_V3_LAYOUT_MISMATCH  -5
#define AE_VFX_BATCH_ERR_NULL_QUERY          -6
#define AE_VFX_BATCH_ERR_BOUNDS              -7
#define AE_VFX_BATCH_ERR_BUFFER_TOO_SMALL    -8
#define AE_VFX_BATCH_ERR_RESERVED_NONZERO    -9
#define AE_VFX_BATCH_ERR_INDEX_OOB           -10

/* AeVfxFrameDescV1.flags */
#define AE_VFX_FRAME_DISABLE_SOFT_PARTICLES  (1u << 0)
#define AE_VFX_FRAME_HAS_SUN_OVERRIDE        (1u << 1)

/* =========================================================================
 * 1. AeVfxParticleV1 (64 bytes, align 16, zero implicit padding)
 *    Bit-exact with ae::vfx::VfxParticleInstanceGpu and vfx_common.glsl.
 * ========================================================================= */
typedef struct AeVfxParticleV1 {
    alignas(16) float pos_size[4];    /* 0..15  xyz=world pos, w=half-size (m) */
    float             color_rgba[4];  /* 16..31 linear HDR rgb, alpha */
    float             anim_soft[4];   /* 32..47 rot_rad, soft_radius_m, age_norm, vel_stretch */
    uint32_t          meta[4];        /* 48..63 style, causal_slot, emitter_id, flags */
} AeVfxParticleV1;

static_assert(sizeof(AeVfxParticleV1) == 64, "AeVfxParticleV1 size must be 64");
static_assert(alignof(AeVfxParticleV1) == 16, "AeVfxParticleV1 align must be 16");
static_assert(offsetof(AeVfxParticleV1, pos_size) == 0, "AeVfxParticleV1.pos_size");
static_assert(offsetof(AeVfxParticleV1, color_rgba) == 16, "AeVfxParticleV1.color_rgba");
static_assert(offsetof(AeVfxParticleV1, anim_soft) == 32, "AeVfxParticleV1.anim_soft");
static_assert(offsetof(AeVfxParticleV1, meta) == 48, "AeVfxParticleV1.meta");

/* =========================================================================
 * 2. AeVfxRibbonVertV1 (64 bytes, align 16, zero implicit padding)
 *    Bit-exact with ae::vfx::VfxRibbonVertexGpu.
 * ========================================================================= */
typedef struct AeVfxRibbonVertV1 {
    alignas(16) float pos_u[4];       /* 0..15  xyz=world pos, w=u along trail */
    float             color_rgba[4];  /* 16..31 linear HDR rgb, alpha */
    float             params[4];      /* 32..47 x=v [0..1], y=soft_radius_m, z=age_norm, w=glow_boost */
    uint32_t          meta[4];        /* 48..63 style, causal_slot, ribbon_id, flags */
} AeVfxRibbonVertV1;

static_assert(sizeof(AeVfxRibbonVertV1) == 64, "AeVfxRibbonVertV1 size must be 64");
static_assert(alignof(AeVfxRibbonVertV1) == 16, "AeVfxRibbonVertV1 align must be 16");
static_assert(offsetof(AeVfxRibbonVertV1, pos_u) == 0, "AeVfxRibbonVertV1.pos_u");
static_assert(offsetof(AeVfxRibbonVertV1, color_rgba) == 16, "AeVfxRibbonVertV1.color_rgba");
static_assert(offsetof(AeVfxRibbonVertV1, params) == 32, "AeVfxRibbonVertV1.params");
static_assert(offsetof(AeVfxRibbonVertV1, meta) == 48, "AeVfxRibbonVertV1.meta");

/* =========================================================================
 * 3. AeVfxDecalV1 (192 bytes, align 16, zero implicit padding)
 *    Bit-exact with ae::vfx::VfxDecalGpu.
 * ========================================================================= */
typedef struct AeVfxDecalV1 {
    alignas(16) float world_from_decal[16]; /* 0..63   col-major unit cube -> world OBB */
    float             world_to_decal[16];   /* 64..127 col-major world -> OBB local [-0.5, 0.5]^3 */
    float             decal_normal_fade[4]; /* 128..143 xyz=unit proj normal, w=normal_fade_cos */
    float             albedo_rgba[4];       /* 144..159 rgb=albedo, a=opacity */
    float             emissive_rough[4];    /* 160..175 rgb=emissive, w=roughness_mod */
    uint32_t          meta[4];              /* 176..191 pattern, causal_slot, decal_id, seed */
} AeVfxDecalV1;

static_assert(sizeof(AeVfxDecalV1) == 192, "AeVfxDecalV1 size must be 192");
static_assert(alignof(AeVfxDecalV1) == 16, "AeVfxDecalV1 align must be 16");
static_assert(offsetof(AeVfxDecalV1, world_from_decal) == 0, "AeVfxDecalV1.world_from_decal");
static_assert(offsetof(AeVfxDecalV1, world_to_decal) == 64, "AeVfxDecalV1.world_to_decal");
static_assert(offsetof(AeVfxDecalV1, decal_normal_fade) == 128, "AeVfxDecalV1.decal_normal_fade");
static_assert(offsetof(AeVfxDecalV1, albedo_rgba) == 144, "AeVfxDecalV1.albedo_rgba");
static_assert(offsetof(AeVfxDecalV1, emissive_rough) == 160, "AeVfxDecalV1.emissive_rough");
static_assert(offsetof(AeVfxDecalV1, meta) == 176, "AeVfxDecalV1.meta");

/* =========================================================================
 * 4. AeVfxFrameDescV1 (40 + 4 * sizeof(void*) bytes, align 8, zero padding)
 *    Populated by `AeVfxBatchV1::query_frame_vfx` using caller-supplied
 *    scratch memory (or immutable plugin storage) valid for frame submission.
 * ========================================================================= */
typedef struct AeVfxFrameDescV1 {
    alignas(8) uint32_t      particle_count;      /* 0..3   */
    uint32_t                 ribbon_vertex_count; /* 4..7   */
    uint32_t                 ribbon_index_count;  /* 8..11  must be multiple of 3 */
    uint32_t                 decal_count;         /* 12..15 */
    uint32_t                 flags;               /* 16..19 AE_VFX_FRAME_* */
    uint32_t                 reserved_zero;       /* 20..23 must be 0 */
    float                    time_sec;            /* 24..27 */
    uint32_t                 reserved_pad0;       /* 28..31 must be 0 */
    uint64_t                 batch_hash_64;       /* 32..39 optional plugin digest */
    const AeVfxParticleV1*   particles;           /* 40 + 0*ptr */
    const AeVfxRibbonVertV1* ribbon_vertices;     /* 40 + 1*ptr */
    const uint32_t*          ribbon_indices;      /* 40 + 2*ptr */
    const AeVfxDecalV1*      decals;              /* 40 + 3*ptr */
} AeVfxFrameDescV1;

static_assert(sizeof(AeVfxFrameDescV1) == 40 + 4 * sizeof(void*), "AeVfxFrameDescV1 zero implicit padding");
static_assert(alignof(AeVfxFrameDescV1) == 8, "AeVfxFrameDescV1 align must be 8");
static_assert(offsetof(AeVfxFrameDescV1, particle_count) == 0, "AeVfxFrameDescV1.particle_count");
static_assert(offsetof(AeVfxFrameDescV1, ribbon_vertex_count) == 4, "AeVfxFrameDescV1.ribbon_vertex_count");
static_assert(offsetof(AeVfxFrameDescV1, ribbon_index_count) == 8, "AeVfxFrameDescV1.ribbon_index_count");
static_assert(offsetof(AeVfxFrameDescV1, decal_count) == 12, "AeVfxFrameDescV1.decal_count");
static_assert(offsetof(AeVfxFrameDescV1, flags) == 16, "AeVfxFrameDescV1.flags");
static_assert(offsetof(AeVfxFrameDescV1, reserved_zero) == 20, "AeVfxFrameDescV1.reserved_zero");
static_assert(offsetof(AeVfxFrameDescV1, time_sec) == 24, "AeVfxFrameDescV1.time_sec");
static_assert(offsetof(AeVfxFrameDescV1, reserved_pad0) == 28, "AeVfxFrameDescV1.reserved_pad0");
static_assert(offsetof(AeVfxFrameDescV1, batch_hash_64) == 32, "AeVfxFrameDescV1.batch_hash_64");
static_assert(offsetof(AeVfxFrameDescV1, particles) == 40, "AeVfxFrameDescV1.particles");
static_assert(offsetof(AeVfxFrameDescV1, ribbon_vertices) == 40 + 1 * sizeof(void*), "AeVfxFrameDescV1.ribbon_vertices");
static_assert(offsetof(AeVfxFrameDescV1, ribbon_indices) == 40 + 2 * sizeof(void*), "AeVfxFrameDescV1.ribbon_indices");
static_assert(offsetof(AeVfxFrameDescV1, decals) == 40 + 3 * sizeof(void*), "AeVfxFrameDescV1.decals");

/* =========================================================================
 * 5. AeVfxBatchV1 Root Descriptor (32 + sizeof(void*) bytes, align 8)
 *    Returned by optional plugin symbol `ae_vfx_batch_v1_entry`.
 * ========================================================================= */
typedef int (*AeVfxBatchV1QueryFn)(
    const void*       state,
    const void*       prev_state,
    double            alpha,
    AeVfxFrameDescV1* out_desc,
    void*             scratch_buf,
    uint32_t          scratch_bytes);

typedef struct AeVfxBatchV1 {
    alignas(8) uint32_t vfx_version;     /* 0..3   (AE_VFX_BATCH_V1_VERSION) */
    uint32_t            struct_size;     /* 4..7   (sizeof(AeVfxBatchV1)) */
    uint64_t            layout_hash;     /* 8..15  (ae_vfx_batch_v1_compute_layout_hash()) */
    uint64_t            v3_layout_hash;  /* 16..23 (ae_abi_v3_compute_layout_hash()) */
    uint32_t            max_particles;   /* 24..27 plugin hint (0 = unspecified) */
    uint32_t            scratch_bytes;   /* 28..31 recommended scratch buffer bytes */
    AeVfxBatchV1QueryFn query_frame_vfx; /* 32 */
} AeVfxBatchV1;

static_assert(sizeof(AeVfxBatchV1) == 32 + sizeof(void*), "AeVfxBatchV1 zero implicit padding");
static_assert(alignof(AeVfxBatchV1) == 8, "AeVfxBatchV1 align must be 8");
static_assert(offsetof(AeVfxBatchV1, vfx_version) == 0, "AeVfxBatchV1.vfx_version");
static_assert(offsetof(AeVfxBatchV1, struct_size) == 4, "AeVfxBatchV1.struct_size");
static_assert(offsetof(AeVfxBatchV1, layout_hash) == 8, "AeVfxBatchV1.layout_hash");
static_assert(offsetof(AeVfxBatchV1, v3_layout_hash) == 16, "AeVfxBatchV1.v3_layout_hash");
static_assert(offsetof(AeVfxBatchV1, max_particles) == 24, "AeVfxBatchV1.max_particles");
static_assert(offsetof(AeVfxBatchV1, scratch_bytes) == 28, "AeVfxBatchV1.scratch_bytes");
static_assert(offsetof(AeVfxBatchV1, query_frame_vfx) == 32, "AeVfxBatchV1.query_frame_vfx");

typedef const AeVfxBatchV1* (*AeVfxBatchV1EntryFn)(void);

/* =========================================================================
 * 6. Layout Hash & Pure Validation Helpers (C23 == C++23, Clang18 == GCC13)
 * ========================================================================= */
static inline uint64_t ae_vfx_batch_v1_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_VFX_BATCH_V1_LAYOUT_SALT,
        AE_VFX_BATCH_V1_VERSION,
        ae_abi_v3_compute_layout_hash(),

        sizeof(AeVfxParticleV1), alignof(AeVfxParticleV1),
        offsetof(AeVfxParticleV1, pos_size),
        offsetof(AeVfxParticleV1, color_rgba),
        offsetof(AeVfxParticleV1, anim_soft),
        offsetof(AeVfxParticleV1, meta),

        sizeof(AeVfxRibbonVertV1), alignof(AeVfxRibbonVertV1),
        offsetof(AeVfxRibbonVertV1, pos_u),
        offsetof(AeVfxRibbonVertV1, color_rgba),
        offsetof(AeVfxRibbonVertV1, params),
        offsetof(AeVfxRibbonVertV1, meta),

        sizeof(AeVfxDecalV1), alignof(AeVfxDecalV1),
        offsetof(AeVfxDecalV1, world_from_decal),
        offsetof(AeVfxDecalV1, world_to_decal),
        offsetof(AeVfxDecalV1, decal_normal_fade),
        offsetof(AeVfxDecalV1, albedo_rgba),
        offsetof(AeVfxDecalV1, emissive_rough),
        offsetof(AeVfxDecalV1, meta),

        sizeof(AeVfxFrameDescV1), alignof(AeVfxFrameDescV1),
        offsetof(AeVfxFrameDescV1, particle_count),
        offsetof(AeVfxFrameDescV1, ribbon_vertex_count),
        offsetof(AeVfxFrameDescV1, ribbon_index_count),
        offsetof(AeVfxFrameDescV1, decal_count),
        offsetof(AeVfxFrameDescV1, flags),
        offsetof(AeVfxFrameDescV1, reserved_zero),
        offsetof(AeVfxFrameDescV1, time_sec),
        offsetof(AeVfxFrameDescV1, reserved_pad0),
        offsetof(AeVfxFrameDescV1, batch_hash_64),
        offsetof(AeVfxFrameDescV1, particles),
        offsetof(AeVfxFrameDescV1, ribbon_vertices),
        offsetof(AeVfxFrameDescV1, ribbon_indices),
        offsetof(AeVfxFrameDescV1, decals),

        sizeof(AeVfxBatchV1), alignof(AeVfxBatchV1),
        offsetof(AeVfxBatchV1, vfx_version),
        offsetof(AeVfxBatchV1, struct_size),
        offsetof(AeVfxBatchV1, layout_hash),
        offsetof(AeVfxBatchV1, v3_layout_hash),
        offsetof(AeVfxBatchV1, max_particles),
        offsetof(AeVfxBatchV1, scratch_bytes),
        offsetof(AeVfxBatchV1, query_frame_vfx)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_abi_v2_fnv_mix(h, sig[i]);
    }
    return h;
}

#define AE_VFX_BATCH_V1_LAYOUT_HASH (ae_vfx_batch_v1_compute_layout_hash())

static inline int ae_vfx_batch_v1_validate(const AeVfxBatchV1* api) {
    if (!api) return AE_VFX_BATCH_ERR_NULL;
    if (api->vfx_version != AE_VFX_BATCH_V1_VERSION) return AE_VFX_BATCH_ERR_VERSION;
    if (api->struct_size != (uint32_t)sizeof(AeVfxBatchV1)) return AE_VFX_BATCH_ERR_SIZE;
    if (api->layout_hash != ae_vfx_batch_v1_compute_layout_hash()) return AE_VFX_BATCH_ERR_LAYOUT_HASH;
    if (api->v3_layout_hash != ae_abi_v3_compute_layout_hash()) return AE_VFX_BATCH_ERR_V3_LAYOUT_MISMATCH;
    if (!api->query_frame_vfx) return AE_VFX_BATCH_ERR_NULL_QUERY;
    return AE_VFX_BATCH_OK;
}

static inline int ae_vfx_frame_desc_v1_validate(const AeVfxFrameDescV1* desc) {
    if (!desc) return AE_VFX_BATCH_ERR_NULL;
    if (desc->reserved_zero != 0u || desc->reserved_pad0 != 0u) return AE_VFX_BATCH_ERR_RESERVED_NONZERO;
    if (desc->particle_count > 0u && !desc->particles) return AE_VFX_BATCH_ERR_BOUNDS;
    if (desc->ribbon_vertex_count > 0u && !desc->ribbon_vertices) return AE_VFX_BATCH_ERR_BOUNDS;
    if (desc->ribbon_index_count > 0u) {
        if (!desc->ribbon_indices || desc->ribbon_vertex_count == 0u || (desc->ribbon_index_count % 3u) != 0u) {
            return AE_VFX_BATCH_ERR_BOUNDS;
        }
        for (uint32_t i = 0u; i < desc->ribbon_index_count; ++i) {
            if (desc->ribbon_indices[i] >= desc->ribbon_vertex_count) {
                return AE_VFX_BATCH_ERR_INDEX_OOB;
            }
        }
    }
    if (desc->decal_count > 0u && !desc->decals) return AE_VFX_BATCH_ERR_BOUNDS;
    return AE_VFX_BATCH_OK;
}

static inline uint64_t ae_vfx_batch_v1_f32_bits(float v) {
    if (v == 0.0f) v = 0.0f; /* canonicalize -0.0f */
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return (uint64_t)u;
}

static inline uint64_t ae_vfx_frame_desc_v1_hash(const AeVfxFrameDescV1* desc) {
    if (!desc) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    h = ae_abi_v2_fnv_mix(h, desc->particle_count);
    h = ae_abi_v2_fnv_mix(h, desc->ribbon_vertex_count);
    h = ae_abi_v2_fnv_mix(h, desc->ribbon_index_count);
    h = ae_abi_v2_fnv_mix(h, desc->decal_count);
    h = ae_abi_v2_fnv_mix(h, desc->flags);
    h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(desc->time_sec));
    if (desc->particles) {
        for (uint32_t i = 0u; i < desc->particle_count; ++i) {
            const AeVfxParticleV1* p = &desc->particles[i];
            for (int k = 0; k < 4; ++k) {
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(p->pos_size[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(p->color_rgba[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(p->anim_soft[k]));
                h = ae_abi_v2_fnv_mix(h, p->meta[k]);
            }
        }
    }
    if (desc->ribbon_vertices) {
        for (uint32_t i = 0u; i < desc->ribbon_vertex_count; ++i) {
            const AeVfxRibbonVertV1* rv = &desc->ribbon_vertices[i];
            for (int k = 0; k < 4; ++k) {
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(rv->pos_u[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(rv->color_rgba[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(rv->params[k]));
                h = ae_abi_v2_fnv_mix(h, rv->meta[k]);
            }
        }
    }
    if (desc->ribbon_indices) {
        for (uint32_t i = 0u; i < desc->ribbon_index_count; ++i) {
            h = ae_abi_v2_fnv_mix(h, desc->ribbon_indices[i]);
        }
    }
    if (desc->decals) {
        for (uint32_t i = 0u; i < desc->decal_count; ++i) {
            const AeVfxDecalV1* d = &desc->decals[i];
            for (int k = 0; k < 16; ++k) {
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(d->world_from_decal[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(d->world_to_decal[k]));
            }
            for (int k = 0; k < 4; ++k) {
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(d->decal_normal_fade[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(d->albedo_rgba[k]));
                h = ae_abi_v2_fnv_mix(h, ae_vfx_batch_v1_f32_bits(d->emissive_rough[k]));
                h = ae_abi_v2_fnv_mix(h, d->meta[k]);
            }
        }
    }
    return h;
}

#ifdef __cplusplus
}
#endif

#endif /* AE_VFX_BATCH_V1_H */
