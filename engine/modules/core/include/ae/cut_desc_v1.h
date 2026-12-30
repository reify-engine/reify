/*
 * include/ae/cut_desc_v1.h — Independent Zero-Padding Boundary & Relational State Descriptor (v1)
 *
 * Design invariants:
 *   1. ZERO modifications to frozen `abi_v3.h` — exposed via optional symbol `ae_cut_v1_entry`
 *      or explicit descriptor argument. Legacy ABI v3 plugins without this symbol continue to
 *      execute cleanly in `AE_CUT_CONF_OPAQUE` mode.
 *   2. Zero implicit compiler padding (-Wall -Wextra -Werror -Wpadded clean in C23 and C++23
 *      under both Clang 18 and GCC 13, 0-bit identical layout hash across all 4 combinations).
 *   3. Pure observation / structural contract — ZERO aesthetic or genre value scoring.
 */
#ifndef AE_CUT_DESC_V1_H
#define AE_CUT_DESC_V1_H

#include "ae/abi_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AE_CUT_DESC_VERSION_1          1u
#define AE_CUT_V1_SYMBOL               "ae_cut_v1_entry"
#define AE_CUT_V1_LAYOUT_SALT          0x4145435554563031ULL /* "AECUTV01" */

/* Structured validation error codes (never silent fallback on mismatched descriptor) */
#define AE_CUT_OK                      0
#define AE_CUT_ERR_NULL               -1
#define AE_CUT_ERR_VERSION            -2
#define AE_CUT_ERR_SIZE               -3
#define AE_CUT_ERR_LAYOUT_HASH        -4
#define AE_CUT_ERR_V3_LAYOUT_MISMATCH -5
#define AE_CUT_ERR_SCHEMA_MISMATCH    -6
#define AE_CUT_ERR_STATE_BYTES        -7
#define AE_CUT_ERR_FIELD_BOUNDS       -8
#define AE_CUT_ERR_PORT_BOUNDS        -9
#define AE_CUT_ERR_NULL_TABLE         -10
#define AE_CUT_ERR_CONFIDENCE         -11

/* =========================================================================
 * 1. Canonical Enumerations & Flag Bitmasks
 * ========================================================================= */
typedef enum AeStateScalarTypeV1 {
    AE_SCALAR_F32 = 0u,
    AE_SCALAR_I32 = 1u,
    AE_SCALAR_U32 = 2u,
    AE_SCALAR_I64 = 3u,
    AE_SCALAR_F64 = 4u,
    AE_SCALAR_U8  = 5u,
    AE_SCALAR_U64 = 6u
} AeStateScalarTypeV1;

/* AeStateFieldDescV1.flags */
#define AE_FIELD_FLAG_INDEX_PREDICATE   (1u << 0)
#define AE_FIELD_FLAG_DIFF_SENSITIVE    (1u << 1)
#define AE_FIELD_FLAG_INVARIANT_BOUND   (1u << 2)
#define AE_FIELD_FLAG_SECRET_STATE      (1u << 3)
#define AE_FIELD_FLAG_PUBLIC_VIEW       (1u << 4)

typedef enum AeCutChannelKindV1 {
    AE_CUT_CHANNEL_STATE_FIELD      = 0u,
    AE_CUT_CHANNEL_FRAME_DRAW       = 1u,
    AE_CUT_CHANNEL_AUDIO_PCM        = 2u,
    AE_CUT_CHANNEL_NET_PROJECTION   = 3u,
    AE_CUT_CHANNEL_EFFECT_INTENT    = 4u,
    AE_CUT_CHANNEL_KINEMATIC_SOCKET = 5u
} AeCutChannelKindV1;

typedef enum AeCutZoneV1 {
    AE_CUT_ZONE_A = 0u, /* Authoritative deterministic state & intents */
    AE_CUT_ZONE_B = 1u, /* Fixed-hardware/driver reproducible render/audio output */
    AE_CUT_ZONE_D = 2u  /* External OS/network/device submission & consumption boundary */
} AeCutZoneV1;

/* AeCutPortDescV1.flags (16-bit) */
#define AE_CUT_PORT_FLAG_WCET_PROVED       (1u << 0)
#define AE_CUT_PORT_FLAG_SHARED_QUEUE      (1u << 1)
#define AE_CUT_PORT_FLAG_EXTERNAL_COMMIT   (1u << 2)
#define AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE (1u << 3)

/* AeCutKernelDescV1.flags (32-bit) */
#define AE_CUT_KERNEL_FLAG_PURE_READ_ONLY        (1u << 0)
#define AE_CUT_KERNEL_FLAG_HAS_ABSENCE_QUERY     (1u << 1) /* Reads empty cells / absent keys */
#define AE_CUT_KERNEL_FLAG_BOUNDED_WCET          (1u << 2)
#define AE_CUT_KERNEL_FLAG_REQUIRES_PREV_HISTORY (1u << 3)
#define AE_CUT_KERNEL_FLAG_OPAQUE                (1u << 4)

typedef enum AeCutConfidenceV1 {
    AE_CUT_CONF_OPAQUE           = 0u,
    AE_CUT_CONF_OBSERVED         = 1u,
    AE_CUT_CONF_EXHAUSTED_FINITE = 2u,
    AE_CUT_CONF_PROVED           = 3u
} AeCutConfidenceV1;

/* =========================================================================
 * 2. AeStateFieldDescV1 (32 bytes, align 16, zero implicit padding)
 *    Exposes authoritative state buffer column/entity layout & invariant bounds.
 * ========================================================================= */
typedef struct AeStateFieldDescV1 {
    alignas(16) uint32_t field_id;      /* 0..3   */
    uint32_t             byte_offset;   /* 4..7   */
    uint32_t             element_count; /* 8..11  */
    uint32_t             stride_bytes;  /* 12..15 */
    uint16_t             scalar_type;   /* 16..17 (AeStateScalarTypeV1) */
    uint16_t             quant_shift;   /* 18..19 (fixed-point 2^q scale) */
    uint32_t             flags;         /* 20..23 (AE_FIELD_FLAG_*) */
    float                inv_min;       /* 24..27 (static invariant lower bound) */
    float                inv_max;       /* 28..31 (static invariant upper bound) */
} AeStateFieldDescV1;

static_assert(sizeof(AeStateFieldDescV1) == 32, "AeStateFieldDescV1 size must be 32");
static_assert(alignof(AeStateFieldDescV1) == 16, "AeStateFieldDescV1 align must be 16");
static_assert(offsetof(AeStateFieldDescV1, field_id) == 0, "AeStateFieldDescV1.field_id");
static_assert(offsetof(AeStateFieldDescV1, byte_offset) == 4, "AeStateFieldDescV1.byte_offset");
static_assert(offsetof(AeStateFieldDescV1, element_count) == 8, "AeStateFieldDescV1.element_count");
static_assert(offsetof(AeStateFieldDescV1, stride_bytes) == 12, "AeStateFieldDescV1.stride_bytes");
static_assert(offsetof(AeStateFieldDescV1, scalar_type) == 16, "AeStateFieldDescV1.scalar_type");
static_assert(offsetof(AeStateFieldDescV1, quant_shift) == 18, "AeStateFieldDescV1.quant_shift");
static_assert(offsetof(AeStateFieldDescV1, flags) == 20, "AeStateFieldDescV1.flags");
static_assert(offsetof(AeStateFieldDescV1, inv_min) == 24, "AeStateFieldDescV1.inv_min");
static_assert(offsetof(AeStateFieldDescV1, inv_max) == 28, "AeStateFieldDescV1.inv_max");

/* =========================================================================
 * 3. AeCutPortDescV1 (32 bytes, align 16, zero implicit padding)
 *    Declares an observable boundary port, determinism zone, submission deadline,
 *    and post-decision residual work interval [wcet_min_ns, wcet_max_ns].
 * ========================================================================= */
typedef struct AeCutPortDescV1 {
    alignas(16) uint32_t port_id;      /* 0..3   */
    uint8_t              channel_kind; /* 4      (AeCutChannelKindV1) */
    uint8_t              zone;         /* 5      (AeCutZoneV1: A/B/D) */
    uint16_t             flags;        /* 6..7   (AE_CUT_PORT_FLAG_*) */
    uint64_t             deadline_ns;  /* 8..15  (submission deadline / lead ns) */
    uint64_t             wcet_min_ns;  /* 16..23 (C_min lower bound ns) */
    uint64_t             wcet_max_ns;  /* 24..31 (C_max guaranteed upper bound ns) */
} AeCutPortDescV1;

static_assert(sizeof(AeCutPortDescV1) == 32, "AeCutPortDescV1 size must be 32");
static_assert(alignof(AeCutPortDescV1) == 16, "AeCutPortDescV1 align must be 16");
static_assert(offsetof(AeCutPortDescV1, port_id) == 0, "AeCutPortDescV1.port_id");
static_assert(offsetof(AeCutPortDescV1, channel_kind) == 4, "AeCutPortDescV1.channel_kind");
static_assert(offsetof(AeCutPortDescV1, zone) == 5, "AeCutPortDescV1.zone");
static_assert(offsetof(AeCutPortDescV1, flags) == 6, "AeCutPortDescV1.flags");
static_assert(offsetof(AeCutPortDescV1, deadline_ns) == 8, "AeCutPortDescV1.deadline_ns");
static_assert(offsetof(AeCutPortDescV1, wcet_min_ns) == 16, "AeCutPortDescV1.wcet_min_ns");
static_assert(offsetof(AeCutPortDescV1, wcet_max_ns) == 24, "AeCutPortDescV1.wcet_max_ns");

/* =========================================================================
 * 4. AeCutKernelDescV1 (64 bytes, align 16, zero implicit padding)
 *    Declares static page read/write masks (128-bit = up to 128 x 4 KiB pages),
 *    operation WCET bound, absence-query flag, and kernel body identity.
 * ========================================================================= */
typedef struct AeCutKernelDescV1 {
    alignas(16) uint32_t kernel_id;          /* 0..3   */
    uint32_t             flags;              /* 4..7   (AE_CUT_KERNEL_FLAG_*) */
    uint64_t             read_page_mask_lo;  /* 8..15  (pages 0..63) */
    uint64_t             read_page_mask_hi;  /* 16..23 (pages 64..127) */
    uint64_t             write_page_mask_lo; /* 24..31 (pages 0..63) */
    uint64_t             write_page_mask_hi; /* 32..39 (pages 64..127) */
    uint64_t             wcet_ops_bound;     /* 40..47 (static op upper bound) */
    uint64_t             body_identity_hash; /* 48..55 (kernel body content hash) */
    uint32_t             confidence_level;   /* 56..59 (AeCutConfidenceV1) */
    uint32_t             port_mask;          /* 60..63 (bitmask of driven ports 0..31) */
} AeCutKernelDescV1;

static_assert(sizeof(AeCutKernelDescV1) == 64, "AeCutKernelDescV1 size must be 64");
static_assert(alignof(AeCutKernelDescV1) == 16, "AeCutKernelDescV1 align must be 16");
static_assert(offsetof(AeCutKernelDescV1, kernel_id) == 0, "AeCutKernelDescV1.kernel_id");
static_assert(offsetof(AeCutKernelDescV1, flags) == 4, "AeCutKernelDescV1.flags");
static_assert(offsetof(AeCutKernelDescV1, read_page_mask_lo) == 8, "AeCutKernelDescV1.read_page_mask_lo");
static_assert(offsetof(AeCutKernelDescV1, read_page_mask_hi) == 16, "AeCutKernelDescV1.read_page_mask_hi");
static_assert(offsetof(AeCutKernelDescV1, write_page_mask_lo) == 24, "AeCutKernelDescV1.write_page_mask_lo");
static_assert(offsetof(AeCutKernelDescV1, write_page_mask_hi) == 32, "AeCutKernelDescV1.write_page_mask_hi");
static_assert(offsetof(AeCutKernelDescV1, wcet_ops_bound) == 40, "AeCutKernelDescV1.wcet_ops_bound");
static_assert(offsetof(AeCutKernelDescV1, body_identity_hash) == 48, "AeCutKernelDescV1.body_identity_hash");
static_assert(offsetof(AeCutKernelDescV1, confidence_level) == 56, "AeCutKernelDescV1.confidence_level");
static_assert(offsetof(AeCutKernelDescV1, port_mask) == 60, "AeCutKernelDescV1.port_mask");

/* =========================================================================
 * 5. AeCutDescV1 Root Descriptor (64 + 3 * sizeof(void*) bytes, align 8)
 *    Returned by optional plugin symbol `ae_cut_v1_entry`.
 * ========================================================================= */
typedef struct AeCutDescV1 {
    alignas(8) uint32_t       cut_version;           /* 0..3   (AE_CUT_DESC_VERSION_1) */
    uint32_t                  struct_size;           /* 4..7   (sizeof(AeCutDescV1)) */
    uint64_t                  layout_hash;           /* 8..15  (ae_cut_v1_compute_layout_hash()) */
    uint64_t                  v3_layout_hash;        /* 16..23 (ae_abi_v3_compute_layout_hash()) */
    uint64_t                  rules_identity_hash;   /* 24..31 */
    uint64_t                  compiler_profile_hash; /* 32..39 */
    uint32_t                  state_schema_version;  /* 40..43 */
    uint32_t                  state_bytes;           /* 44..47 */
    uint32_t                  field_count;           /* 48..51 */
    uint32_t                  port_count;            /* 52..55 */
    uint32_t                  kernel_count;          /* 56..59 */
    uint32_t                  default_confidence;    /* 60..63 (AeCutConfidenceV1) */
    const AeStateFieldDescV1* fields;                /* 64 */
    const AeCutPortDescV1*    ports;                 /* 64 + sizeof(void*) */
    const AeCutKernelDescV1*  kernels;               /* 64 + 2 * sizeof(void*) */
} AeCutDescV1;

static_assert(sizeof(AeCutDescV1) == 64 + 3 * sizeof(void*), "AeCutDescV1 zero implicit padding");
static_assert(alignof(AeCutDescV1) == 8, "AeCutDescV1 align must be 8");
static_assert(offsetof(AeCutDescV1, cut_version) == 0, "AeCutDescV1.cut_version");
static_assert(offsetof(AeCutDescV1, struct_size) == 4, "AeCutDescV1.struct_size");
static_assert(offsetof(AeCutDescV1, layout_hash) == 8, "AeCutDescV1.layout_hash");
static_assert(offsetof(AeCutDescV1, v3_layout_hash) == 16, "AeCutDescV1.v3_layout_hash");
static_assert(offsetof(AeCutDescV1, rules_identity_hash) == 24, "AeCutDescV1.rules_identity_hash");
static_assert(offsetof(AeCutDescV1, compiler_profile_hash) == 32, "AeCutDescV1.compiler_profile_hash");
static_assert(offsetof(AeCutDescV1, state_schema_version) == 40, "AeCutDescV1.state_schema_version");
static_assert(offsetof(AeCutDescV1, state_bytes) == 44, "AeCutDescV1.state_bytes");
static_assert(offsetof(AeCutDescV1, field_count) == 48, "AeCutDescV1.field_count");
static_assert(offsetof(AeCutDescV1, port_count) == 52, "AeCutDescV1.port_count");
static_assert(offsetof(AeCutDescV1, kernel_count) == 56, "AeCutDescV1.kernel_count");
static_assert(offsetof(AeCutDescV1, default_confidence) == 60, "AeCutDescV1.default_confidence");
static_assert(offsetof(AeCutDescV1, fields) == 64, "AeCutDescV1.fields");
static_assert(offsetof(AeCutDescV1, ports) == 64 + sizeof(void*), "AeCutDescV1.ports");
static_assert(offsetof(AeCutDescV1, kernels) == 64 + 2 * sizeof(void*), "AeCutDescV1.kernels");

/* Optional plugin entry point symbol type (`AE_CUT_V1_SYMBOL` == "ae_cut_v1_entry") */
typedef const AeCutDescV1* (*AeCutV1EntryFn)(void);

/* =========================================================================
 * 6. Layout Hash & Pure Structural Helpers (C23 == C++23, Clang18 == GCC13)
 * ========================================================================= */
static inline uint64_t ae_cut_v1_compute_layout_hash(void) {
    const uint64_t sig[] = {
        AE_CUT_V1_LAYOUT_SALT,
        AE_CUT_DESC_VERSION_1,
        ae_abi_v3_compute_layout_hash(),

        sizeof(AeStateFieldDescV1), alignof(AeStateFieldDescV1),
        offsetof(AeStateFieldDescV1, field_id),
        offsetof(AeStateFieldDescV1, byte_offset),
        offsetof(AeStateFieldDescV1, element_count),
        offsetof(AeStateFieldDescV1, stride_bytes),
        offsetof(AeStateFieldDescV1, scalar_type),
        offsetof(AeStateFieldDescV1, quant_shift),
        offsetof(AeStateFieldDescV1, flags),
        offsetof(AeStateFieldDescV1, inv_min),
        offsetof(AeStateFieldDescV1, inv_max),

        sizeof(AeCutPortDescV1), alignof(AeCutPortDescV1),
        offsetof(AeCutPortDescV1, port_id),
        offsetof(AeCutPortDescV1, channel_kind),
        offsetof(AeCutPortDescV1, zone),
        offsetof(AeCutPortDescV1, flags),
        offsetof(AeCutPortDescV1, deadline_ns),
        offsetof(AeCutPortDescV1, wcet_min_ns),
        offsetof(AeCutPortDescV1, wcet_max_ns),

        sizeof(AeCutKernelDescV1), alignof(AeCutKernelDescV1),
        offsetof(AeCutKernelDescV1, kernel_id),
        offsetof(AeCutKernelDescV1, flags),
        offsetof(AeCutKernelDescV1, read_page_mask_lo),
        offsetof(AeCutKernelDescV1, read_page_mask_hi),
        offsetof(AeCutKernelDescV1, write_page_mask_lo),
        offsetof(AeCutKernelDescV1, write_page_mask_hi),
        offsetof(AeCutKernelDescV1, wcet_ops_bound),
        offsetof(AeCutKernelDescV1, body_identity_hash),
        offsetof(AeCutKernelDescV1, confidence_level),
        offsetof(AeCutKernelDescV1, port_mask),

        sizeof(AeCutDescV1), alignof(AeCutDescV1),
        offsetof(AeCutDescV1, cut_version),
        offsetof(AeCutDescV1, struct_size),
        offsetof(AeCutDescV1, layout_hash),
        offsetof(AeCutDescV1, v3_layout_hash),
        offsetof(AeCutDescV1, rules_identity_hash),
        offsetof(AeCutDescV1, compiler_profile_hash),
        offsetof(AeCutDescV1, state_schema_version),
        offsetof(AeCutDescV1, state_bytes),
        offsetof(AeCutDescV1, field_count),
        offsetof(AeCutDescV1, port_count),
        offsetof(AeCutDescV1, kernel_count),
        offsetof(AeCutDescV1, default_confidence),
        offsetof(AeCutDescV1, fields),
        offsetof(AeCutDescV1, ports),
        offsetof(AeCutDescV1, kernels)
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(sig) / sizeof(sig[0]); ++i) {
        h = ae_abi_v2_fnv_mix(h, sig[i]);
    }
    return h;
}

static inline uint32_t ae_cut_v1_scalar_byte_size(uint16_t scalar_type) {
    switch (scalar_type) {
        case AE_SCALAR_U8:  return 1u;
        case AE_SCALAR_F32:
        case AE_SCALAR_I32:
        case AE_SCALAR_U32: return 4u;
        case AE_SCALAR_I64:
        case AE_SCALAR_F64:
        case AE_SCALAR_U64: return 8u;
        default:            return 0u;
    }
}

static inline const char* ae_cut_v1_channel_kind_name(uint8_t kind) {
    switch (kind) {
        case AE_CUT_CHANNEL_STATE_FIELD:      return "state_field";
        case AE_CUT_CHANNEL_FRAME_DRAW:       return "frame_draw";
        case AE_CUT_CHANNEL_AUDIO_PCM:        return "audio_pcm";
        case AE_CUT_CHANNEL_NET_PROJECTION:   return "net_projection";
        case AE_CUT_CHANNEL_EFFECT_INTENT:    return "effect_intent";
        case AE_CUT_CHANNEL_KINEMATIC_SOCKET: return "kinematic_socket";
        default:                              return "unknown";
    }
}

static inline const char* ae_cut_v1_zone_name(uint8_t zone) {
    switch (zone) {
        case AE_CUT_ZONE_A: return "zone_a";
        case AE_CUT_ZONE_B: return "zone_b";
        case AE_CUT_ZONE_D: return "zone_d";
        default:            return "unknown";
    }
}

static inline const char* ae_cut_v1_confidence_name(uint32_t conf) {
    switch (conf) {
        case AE_CUT_CONF_OPAQUE:           return "opaque";
        case AE_CUT_CONF_OBSERVED:         return "observed";
        case AE_CUT_CONF_EXHAUSTED_FINITE: return "exhausted_finite";
        case AE_CUT_CONF_PROVED:           return "proved";
        default:                           return "unknown";
    }
}

static inline int ae_cut_v1_validate(const AeCutDescV1* desc, const AeGameV3* game) {
    if (!desc) return AE_CUT_ERR_NULL;
    if (desc->cut_version != AE_CUT_DESC_VERSION_1) return AE_CUT_ERR_VERSION;
    if (desc->struct_size != (uint32_t)sizeof(AeCutDescV1)) return AE_CUT_ERR_SIZE;
    if (desc->layout_hash != ae_cut_v1_compute_layout_hash()) return AE_CUT_ERR_LAYOUT_HASH;
    if (desc->v3_layout_hash != ae_abi_v3_compute_layout_hash()) return AE_CUT_ERR_V3_LAYOUT_MISMATCH;
    if (desc->default_confidence > AE_CUT_CONF_PROVED) return AE_CUT_ERR_CONFIDENCE;

    if (game) {
        if (desc->state_schema_version != game->state_schema_version) {
            return AE_CUT_ERR_SCHEMA_MISMATCH;
        }
        if (desc->state_bytes != game->state_bytes) {
            return AE_CUT_ERR_STATE_BYTES;
        }
    }

    if (desc->field_count > 0u && !desc->fields) return AE_CUT_ERR_NULL_TABLE;
    if (desc->port_count > 0u && !desc->ports) return AE_CUT_ERR_NULL_TABLE;
    if (desc->kernel_count > 0u && !desc->kernels) return AE_CUT_ERR_NULL_TABLE;

    for (uint32_t i = 0u; i < desc->field_count; ++i) {
        const AeStateFieldDescV1* f = &desc->fields[i];
        const uint32_t elem_sz = ae_cut_v1_scalar_byte_size(f->scalar_type);
        if (elem_sz == 0u || f->element_count == 0u || f->stride_bytes < elem_sz) {
            return AE_CUT_ERR_FIELD_BOUNDS;
        }
        const uint64_t span = (uint64_t)(f->element_count - 1u) * (uint64_t)f->stride_bytes + (uint64_t)elem_sz;
        const uint64_t end  = (uint64_t)f->byte_offset + span;
        if (end < (uint64_t)f->byte_offset || end > (uint64_t)desc->state_bytes) {
            return AE_CUT_ERR_FIELD_BOUNDS;
        }
        const bool f_contig = (f->stride_bytes == elem_sz);
        const uint32_t f_secret = (f->flags & AE_FIELD_FLAG_SECRET_STATE);
        for (uint32_t j = 0u; j < i; ++j) {
            const AeStateFieldDescV1* g = &desc->fields[j];
            if (g->field_id == f->field_id) {
                return AE_CUT_ERR_FIELD_BOUNDS;
            }
            const uint32_t g_elem_sz = ae_cut_v1_scalar_byte_size(g->scalar_type);
            const bool g_contig = (g->stride_bytes == g_elem_sz);
            const uint32_t g_secret = (g->flags & AE_FIELD_FLAG_SECRET_STATE);
            if (f_contig && g_contig && f_secret == g_secret) {
                const uint64_t g_span = (uint64_t)(g->element_count - 1u) * (uint64_t)g->stride_bytes + (uint64_t)g_elem_sz;
                const uint64_t g_end  = (uint64_t)g->byte_offset + g_span;
                if ((uint64_t)f->byte_offset < g_end && (uint64_t)g->byte_offset < end) {
                    return AE_CUT_ERR_FIELD_BOUNDS;
                }
            }
        }
    }

    for (uint32_t i = 0u; i < desc->port_count; ++i) {
        const AeCutPortDescV1* p = &desc->ports[i];
        if (p->channel_kind > AE_CUT_CHANNEL_KINEMATIC_SOCKET || p->zone > AE_CUT_ZONE_D) {
            return AE_CUT_ERR_PORT_BOUNDS;
        }
        if (p->wcet_min_ns > p->wcet_max_ns) {
            return AE_CUT_ERR_PORT_BOUNDS;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (desc->ports[j].port_id == p->port_id) {
                return AE_CUT_ERR_PORT_BOUNDS;
            }
        }
    }

    for (uint32_t i = 0u; i < desc->kernel_count; ++i) {
        if (desc->kernels[i].confidence_level > AE_CUT_CONF_PROVED) {
            return AE_CUT_ERR_CONFIDENCE;
        }
    }

    return AE_CUT_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* AE_CUT_DESC_V1_H */
