// tests/verify/plugins/game_c17_surgical.cpp
// Wave 3 C17 Single-Source Dual-Binding Test Game:
//   - Compiles WITHOUT A SINGLE SOURCE EDIT as:
//       1) `reify_game_plugin` (.so) — dev/hot-swap plugin
//       2) `reify_game_monolithic` (`-DAE_LINK_MODE_MONOLITHIC=1`) — static single binary
//       3) `reify fork-patch --patch-cpp` — single-TU incremental patch compile
//   - Zero libm calls (`-ffp-contract=off -fno-fast-math`), zero heap allocations in state/step.
//   - Validates non-default `config_bytes` & `data_pack_bytes` preservation across hot-reload & schema v1->v2 migration.

#include "ae/abi_v3_dispatch.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint64_t kFnvBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t fnv1a64Local(const void* data, size_t len, uint64_t seed = kFnvBasis) noexcept {
    if (!data || len == 0u) return 0ULL;
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

// Pure deterministic fixed-order polynomial sine approximation on [-pi, pi] (0 libm, 0 FMA).
inline float detSinApprox(float x) noexcept {
    constexpr float kTwoPi = 6.2831853071795864769f;
    constexpr float kPi    = 3.1415926535897932385f;
    int32_t k = static_cast<int32_t>(x / kTwoPi);
    float r = x - static_cast<float>(k) * kTwoPi;
    if (r > kPi)  r -= kTwoPi;
    if (r < -kPi) r += kTwoPi;
    const float abs_r = (r < 0.0f) ? -r : r;
    const float y     = (4.0f / kPi) * r - (4.0f / (kPi * kPi)) * r * abs_r;
    const float abs_y = (y < 0.0f) ? -y : y;
    return 0.225f * (y * abs_y - y) + y;
}

inline float detCosApprox(float x) noexcept {
    return detSinApprox(x + 1.5707963267948966192f);
}

struct alignas(64) StateV1 {
    uint64_t magic;
    uint64_t seed;
    uint64_t tick;
    uint64_t rng;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    uint32_t speed_scale_milli;
    uint32_t accent_mat_id;
    uint32_t hot_reload_count;
    uint32_t schema_version;
    float    actor_x[4];
    float    actor_y[4];
    float    actor_z[4];
    float    actor_bias[4];
    int64_t  score;
    char     last_error[64];
};

#if defined(TEST_C17_SCHEMA_V2)
struct alignas(64) StateV2 {
    uint64_t magic;
    uint64_t seed;
    uint64_t tick;
    uint64_t rng;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    uint32_t speed_scale_milli;
    uint32_t accent_mat_id;
    uint32_t hot_reload_count;
    uint32_t schema_version;
    float    actor_x[4];
    float    actor_y[4];
    float    actor_z[4];
    float    actor_bias[4];
    int64_t  score;
    uint64_t v2_migrated_tag;
    uint64_t v2_checksum;
    char     last_error[64];
};
using ActiveState = StateV2;
constexpr uint32_t kActiveSchemaVer = 2u;
#else
using ActiveState = StateV1;
constexpr uint32_t kActiveSchemaVer = 1u;
#endif

constexpr uint64_t kStateMagic = 0xC17F04C9A7C40001ULL;

inline uint64_t hashActiveState(const ActiveState& s) noexcept {
    uint64_t h = kFnvBasis;
    auto mix = [&](const void* ptr, size_t n) {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= kFnvPrime;
        }
    };
    mix(&s.magic, sizeof(s.magic));
    mix(&s.seed, sizeof(s.seed));
    mix(&s.tick, sizeof(s.tick));
    mix(&s.rng, sizeof(s.rng));
    mix(&s.config_hash, sizeof(s.config_hash));
    mix(&s.data_pack_hash, sizeof(s.data_pack_hash));
    mix(&s.speed_scale_milli, sizeof(s.speed_scale_milli));
    mix(&s.accent_mat_id, sizeof(s.accent_mat_id));
    mix(&s.schema_version, sizeof(s.schema_version));
    mix(s.actor_x, sizeof(s.actor_x));
    mix(s.actor_y, sizeof(s.actor_y));
    mix(s.actor_z, sizeof(s.actor_z));
    mix(s.actor_bias, sizeof(s.actor_bias));
    mix(&s.score, sizeof(s.score));
#if defined(TEST_C17_SCHEMA_V2)
    mix(&s.v2_migrated_tag, sizeof(s.v2_migrated_tag));
    mix(&s.v2_checksum, sizeof(s.v2_checksum));
#endif
    return h;
}

inline uint32_t readLe32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline float readLeF32(const uint8_t* p) noexcept {
    const uint32_t u = readLe32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void parseConfigAndDataPack(ActiveState& st,
                                   const uint8_t* cfg, uint32_t cfg_len,
                                   const uint8_t* dp, uint32_t dp_len) noexcept {
    st.config_hash       = fnv1a64Local(cfg, cfg_len);
    st.data_pack_hash    = fnv1a64Local(dp, dp_len);
    st.speed_scale_milli = 1000u;
    st.accent_mat_id     = 1u; // crimson default
    for (int i = 0; i < 4; ++i) st.actor_bias[i] = 0.0f;

    if (cfg && cfg_len >= 12u && cfg[0] == 'C' && cfg[1] == '1' && cfg[2] == '7' && cfg[3] == 'C') {
        st.speed_scale_milli = readLe32(cfg + 4);
        st.accent_mat_id     = readLe32(cfg + 8);
    }
    if (dp && dp_len >= 20u && dp[0] == 'C' && dp[1] == '1' && dp[2] == '7' && dp[3] == 'D') {
        for (int i = 0; i < 4; ++i) {
            st.actor_bias[i] = readLeF32(dp + 4 + i * 4);
        }
    }
}

void getSpecV3(AeGameSpecV3* out_spec) {
    if (!out_spec) return;
    std::memset(out_spec, 0, sizeof(*out_spec));
    out_spec->abi_version          = AE_ABI_VERSION_3;
    out_spec->struct_size          = static_cast<uint32_t>(sizeof(AeGameSpecV3));
    out_spec->layout_hash          = ae_abi_v3_compute_layout_hash();
    out_spec->default_seed         = 20261228ULL;
    out_spec->state_bytes          = static_cast<uint32_t>(sizeof(ActiveState));
    out_spec->state_align          = static_cast<uint32_t>(alignof(ActiveState));
    out_spec->state_schema_version = kActiveSchemaVer;
    out_spec->max_entities         = 16u;
    out_spec->max_hud_slots        = 4u;
    out_spec->max_events_per_tick  = 32u;
    out_spec->render_width         = 1024u;
    out_spec->render_height        = 512u;
    out_spec->l3_required_cells    = 1u;
    out_spec->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out_spec->endianness           = AE_ENDIAN_LITTLE;
    out_spec->capability_flags     = AE_CAP_BIT_3D_SCENE;
    out_spec->coords               = ae_coord_contract_default();
    out_spec->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out_spec->game_id, sizeof(out_spec->game_id), "%s", "c17_surgical");
    std::snprintf(out_spec->version, sizeof(out_spec->version), "%s",
#if defined(TEST_C17_SCHEMA_V2)
                  "0.1.0"
#elif defined(TEST_C17_PATCH_VARIANT)
                  "1.0.1-patch"
#else
                  "1.0.0"
#endif
    );
}

int createV3(uint64_t seed,
             const uint8_t* cfg, uint32_t cfg_len,
             const uint8_t* dp, uint32_t dp_len,
             void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<ActiveState*>(out_state);
    std::memset(st, 0, sizeof(*st));
    st->magic          = kStateMagic;
    st->seed           = seed;
    st->tick           = 0u;
    st->rng            = splitmix64(seed ^ 0xC1700001ULL);
    st->schema_version = kActiveSchemaVer;
    parseConfigAndDataPack(*st, cfg, cfg_len, dp, dp_len);

    st->actor_x[0] =  0.0f; st->actor_y[0] = -0.15f; st->actor_z[0] =  0.0f;
    st->actor_x[1] = -0.6f + st->actor_bias[1]; st->actor_y[1] = 0.85f; st->actor_z[1] =  0.25f;
    st->actor_x[2] = -2.3f + st->actor_bias[2]; st->actor_y[2] = 0.75f; st->actor_z[2] = -0.40f;
    st->actor_x[3] =  2.3f + st->actor_bias[3]; st->actor_y[3] = 0.75f; st->actor_z[3] = -0.50f;
    st->score = static_cast<int64_t>(st->speed_scale_milli) + static_cast<int64_t>(st->accent_mat_id * 100u);
#if defined(TEST_C17_SCHEMA_V2)
    st->v2_migrated_tag = 0ULL;
    st->v2_checksum     = st->config_hash ^ st->data_pack_hash;
#endif
    return AE_V3_OK;
}

void destroyV3(void* state) {
    if (!state) return;
    std::memset(state, 0, sizeof(ActiveState));
}

int stepV3(void* state,
           const AeInputEventV3* events,
           uint32_t event_count,
           const uint8_t* /*payload_bytes*/,
           uint32_t /*payload_len*/,
           const AeHostSpeedV3* host_speed,
           AeStepSummaryV3* out_summary,
           AeCommandResultV3* out_cmd_results,
           uint32_t* io_cmd_result_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<ActiveState*>(state);
    if (st->magic != kStateMagic) {
        std::strncpy(st->last_error, "corrupt state magic", sizeof(st->last_error) - 1u);
        return AE_V3_ERR_CORRUPT_STATE;
    }

    const bool paused = (host_speed && (host_speed->speed_num == 0u || host_speed->paused_flag != 0u));
    uint32_t written = 0u;
    const uint32_t cap = io_cmd_result_count ? *io_cmd_result_count : 0u;

    if (events && event_count > 0u) {
        for (uint32_t i = 0; i < event_count; ++i) {
            uint32_t status = AE_CMD_ACCEPTED;
            uint32_t rej    = 0u;
            if (paused) {
                status = AE_CMD_REJECTED;
                rej    = 1u;
            } else if (events[i].action == 1u) {
                st->score += 10;
                st->actor_x[1] += 0.05f;
            } else if (events[i].action == 2u) {
                st->score += 25;
                st->actor_x[1] -= 0.05f;
            } else {
                status = AE_CMD_REJECTED;
                rej    = 2u;
            }
            if (out_cmd_results && written < cap) {
                std::memset(&out_cmd_results[written], 0, sizeof(AeCommandResultV3));
                out_cmd_results[written].command_id  = events[i].command_id;
                out_cmd_results[written].status      = status;
                out_cmd_results[written].reject_code = rej;
                ++written;
            }
        }
    }
    if (io_cmd_result_count) *io_cmd_result_count = written;

    if (!paused) {
        st->tick += 1u;
        st->rng   = splitmix64(st->rng ^ st->tick);

        const float scale = static_cast<float>(st->speed_scale_milli) * 0.001f;
        const float t     = static_cast<float>(st->tick % 3600u) * 0.0174532925f * scale;
        const float s1    = detSinApprox(t);
        const float c1    = detCosApprox(t * 0.5f);

#if defined(TEST_C17_PATCH_VARIANT)
        // Surgical patch: relocate hero actor #1 (+1.45m X, +0.42m Y, -0.35m Z) and adjust score!
        st->actor_x[1] =  0.85f + st->actor_bias[1] + 0.35f * s1;
        st->actor_y[1] =  1.27f + 0.14f * c1;
        st->actor_z[1] = -0.10f;
        st->score     += 3 + static_cast<int64_t>(st->rng & 7ULL);
#else
        st->actor_x[1] = -0.60f + st->actor_bias[1] + 0.35f * s1;
        st->actor_y[1] =  0.85f + 0.14f * c1;
        st->actor_z[1] =  0.25f;
        st->score     += 1 + static_cast<int64_t>(st->rng & 7ULL);
#endif
        st->actor_y[2] = 0.75f + 0.08f * detCosApprox(t * 0.75f);
        st->actor_y[3] = 0.75f + 0.08f * detSinApprox(t * 0.75f);
    }

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = st->tick;
    out_summary->state_hash_64        = hashActiveState(*st);
    out_summary->config_xxh3_64       = st->config_hash;
    out_summary->data_pack_xxh3_64    = st->data_pack_hash;
    out_summary->exec_state           = paused ? AE_EXEC_PAUSED : AE_EXEC_RUNNING;
    out_summary->entity_count         = 4u;
    out_summary->l3_event_mask        = 1ULL;
    out_summary->command_result_count = written;
    out_summary->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_summary->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    out_summary->elapsed_ms           = static_cast<int32_t>((st->tick * 1000ULL) / 60ULL);
    out_summary->state_schema_version = st->schema_version;
    return AE_V3_OK;
}

int buildFrameV3(const void* state,
                 const void* /*prev_state*/,
                 double /*alpha*/,
                 const AeFrameRecorderV3* rec,
                 void* rec_ctx) {
    if (!state || !rec) return AE_V3_ERR_INVALID_ARG;
    const auto* st = static_cast<const ActiveState*>(state);
    if (st->magic != kStateMagic) return AE_V3_ERR_CORRUPT_STATE;

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 3.1f; cam.position[2] = 7.2f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.85f; cam.target[2]  = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 48.0f;
        cam.z_near      = 0.1f;
        cam.z_far       = 80.0f;
        cam.exposure    = 1.1f;
        rec->set_camera(rec_ctx, &cam);
    }

    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.45f;
        sun.direction[1] = -0.82f;
        sun.direction[2] = -0.35f;
        sun.color[0]     = 1.0f;
        sun.color[1]     = 0.96f;
        sun.color[2]     = 0.90f;
        sun.intensity    = 2.6f;
        rec->push_light(rec_ctx, &sun);
    }

    if (rec->push_instance_3d) {
        auto emit_box = [&](uint32_t inst_id, uint32_t mat_id,
                            float px, float py, float pz,
                            float sx, float sy, float sz) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id      = inst_id;
            inst.mesh_id          = 0u;
            inst.material_id      = mat_id;
            inst.skin_pose_offset = 0xFFFFFFFFu;
            inst.flags            = 3u;
            // Column-major 4x4 affine matrix (diagonal [0,5,10,15], translation [12,13,14])
            inst.transform[0]  = sx; inst.transform[5]  = sy; inst.transform[10] = sz; inst.transform[15] = 1.0f;
            inst.transform[12] = px; inst.transform[13] = py; inst.transform[14] = pz;
            std::memcpy(inst.prev_transform, inst.transform, sizeof(inst.transform));
            rec->push_instance_3d(rec_ctx, &inst);
        };

        // [0] Ground slab (unchanged)
        emit_box(100u, 0u, st->actor_x[0], st->actor_y[0], st->actor_z[0], 10.0f, 0.3f, 10.0f);

        // [1] Hero actor (patched in TEST_C17_PATCH_VARIANT: transform + material_id 1 -> 2!)
#if defined(TEST_C17_PATCH_VARIANT)
        const uint32_t hero_mat = (st->accent_mat_id == 2u) ? 3u : 2u;
#else
        const uint32_t hero_mat = st->accent_mat_id;
#endif
        emit_box(101u, hero_mat, st->actor_x[1], st->actor_y[1], st->actor_z[1], 1.15f, 1.35f, 1.15f);

        // [2] Left pillar (unchanged)
        emit_box(102u, 3u, st->actor_x[2], st->actor_y[2], st->actor_z[2], 0.9f, 1.5f, 0.9f);

        // [3] Right marker (unchanged)
        emit_box(103u, 4u, st->actor_x[3], st->actor_y[3], st->actor_z[3], 0.95f, 1.3f, 0.95f);
    }

    return AE_V3_OK;
}

int extractEntitiesV3(const void* state,
                      AeEntityObsHeader* out_header,
                      AeEntityObsRecord* out_records,
                      uint32_t record_capacity) {
    if (!state || !out_header) return AE_V3_ERR_INVALID_ARG;
    const auto* st = static_cast<const ActiveState*>(state);
    if (st->magic != kStateMagic) return AE_V3_ERR_CORRUPT_STATE;

    std::memset(out_header, 0, sizeof(*out_header));
    out_header->tick            = st->tick;
    out_header->entity_count    = 4u;
    out_header->entity_capacity = record_capacity;
    out_header->record_stride   = static_cast<uint32_t>(sizeof(AeEntityObsRecord));
    out_header->state_hash_64   = hashActiveState(*st);

    const uint32_t n = (record_capacity < 4u) ? record_capacity : 4u;
    for (uint32_t i = 0; i < n; ++i) {
        std::memset(&out_records[i], 0, sizeof(AeEntityObsRecord));
        out_records[i].entity_id   = 100u + i;
        out_records[i].group_id    = static_cast<uint16_t>((i == 0u) ? 0u : 1u);
        out_records[i].pos_um[0]   = static_cast<int64_t>(st->actor_x[i] * 1000000.0f);
        out_records[i].pos_um[1]   = static_cast<int64_t>(st->actor_y[i] * 1000000.0f);
        out_records[i].pos_um[2]   = static_cast<int64_t>(st->actor_z[i] * 1000000.0f);
        out_records[i].rot_xyzw[3] = 1.0f;
        out_records[i].health      = (i == 1u) ? static_cast<int32_t>(st->hot_reload_count) : 100;
        out_records[i].max_health  = static_cast<int32_t>(st->speed_scale_milli);
        out_records[i].flags       = st->accent_mat_id;
    }
    return AE_V3_OK;
}

int saveStateV3(const void* state, uint8_t* dst, uint32_t dst_cap, uint32_t* out_len) {
    if (!state || !dst || !out_len) return AE_V3_ERR_INVALID_ARG;
    if (dst_cap < sizeof(ActiveState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(ActiveState));
    *out_len = static_cast<uint32_t>(sizeof(ActiveState));
    return AE_V3_OK;
}

int loadStateV3(void* state, const uint8_t* src, uint32_t src_len) {
    if (!state || !src || src_len != sizeof(ActiveState)) return AE_V3_ERR_CORRUPT_STATE;
    ActiveState tmp{};
    std::memcpy(&tmp, src, sizeof(ActiveState));
    if (tmp.magic != kStateMagic || tmp.schema_version != kActiveSchemaVer) {
        return AE_V3_ERR_CORRUPT_STATE;
    }
    std::memcpy(state, &tmp, sizeof(ActiveState));
    return AE_V3_OK;
}

int migrateV3(uint32_t from_version,
              const uint8_t* src, uint32_t src_len,
              void* dst_state) {
    if (!src || !dst_state) return AE_V3_ERR_INVALID_ARG;
    auto* dst = static_cast<ActiveState*>(dst_state);

    if (from_version == kActiveSchemaVer) {
        return loadStateV3(dst_state, src, src_len);
    }

#if defined(TEST_C17_SCHEMA_V2)
    if (from_version == 1u && src_len == sizeof(StateV1)) {
        StateV1 old{};
        std::memcpy(&old, src, sizeof(StateV1));
        if (old.magic != kStateMagic || old.schema_version != 1u) {
            std::strncpy(dst->last_error, "invalid v1 magic/schema", sizeof(dst->last_error) - 1u);
            return AE_V3_ERR_CORRUPT_STATE;
        }
        // CRITICAL GATE 2 PROOF: create_v3 MUST have received preserved non-default config & data_pack!
        if (dst->config_hash != old.config_hash || dst->data_pack_hash != old.data_pack_hash) {
            std::snprintf(dst->last_error, sizeof(dst->last_error),
                          "%s", "host dropped config/data_pack during hotReload migrate");
            return AE_V3_ERR_INVALID_ARG;
        }
        dst->magic             = kStateMagic;
        dst->seed              = old.seed;
        dst->tick              = old.tick;
        dst->rng               = old.rng;
        dst->config_hash       = old.config_hash;
        dst->data_pack_hash    = old.data_pack_hash;
        dst->speed_scale_milli = old.speed_scale_milli;
        dst->accent_mat_id     = old.accent_mat_id;
        dst->hot_reload_count  = old.hot_reload_count + 1u;
        dst->schema_version    = 2u;
        std::memcpy(dst->actor_x, old.actor_x, sizeof(old.actor_x));
        std::memcpy(dst->actor_y, old.actor_y, sizeof(old.actor_y));
        std::memcpy(dst->actor_z, old.actor_z, sizeof(old.actor_z));
        std::memcpy(dst->actor_bias, old.actor_bias, sizeof(old.actor_bias));
        dst->score             = old.score;
        dst->v2_migrated_tag   = 0x00020001ULL;
        dst->v2_checksum       = old.config_hash ^ old.data_pack_hash;
        return AE_V3_OK;
    }
#endif

    std::strncpy(dst->last_error, "unsupported schema migration version", sizeof(dst->last_error) - 1u);
    return AE_V3_ERR_UNSUPPORTED_VER;
}

int checkInvariantsV3(const void*, const AeStepSummaryV3*, const AeStepSummaryV3*, char*, uint32_t) {
    return 0;
}

const char* outcomeNameV3(uint32_t id) { return (id == 0u) ? "ongoing" : "unknown"; }
const char* l3CellNameV3(uint32_t bit) { return (bit == 0u) ? "c17_tick" : ""; }
uint64_t l3RequiredMaskV3(void) { return 1ULL; }

void botPolicyV3(const void* state, uint32_t, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* st = static_cast<const ActiveState*>(state);
    out_ev->tick       = st ? st->tick : 0u;
    out_ev->command_id = static_cast<uint32_t>((st ? st->tick : 0u) + 1u);
    out_ev->action     = 1u;
}

const char* getLastErrorV3(const void* state) {
    if (!state) return "";
    return static_cast<const ActiveState*>(state)->last_error;
}

static AeGameV3 makeGameApiV3() noexcept {
    AeGameV3 api{};
    api.abi_version          = AE_ABI_VERSION_3;
    api.struct_size          = static_cast<uint32_t>(sizeof(AeGameV3));
    api.layout_hash          = ae_abi_v3_compute_layout_hash();
    api.state_bytes          = static_cast<uint32_t>(sizeof(ActiveState));
    api.state_align          = static_cast<uint32_t>(alignof(ActiveState));
    api.state_schema_version = kActiveSchemaVer;
    api.max_entities         = 16u;
    api.max_events_per_tick  = 32u;
    api.l3_cell_count        = 1u;
    api.get_spec             = &getSpecV3;
    api.create_v3            = &createV3;
    api.destroy              = &destroyV3;
    api.step_v3              = &stepV3;
    api.build_frame          = &buildFrameV3;
    api.extract_entities     = &extractEntitiesV3;
    api.save_state           = &saveStateV3;
    api.load_state           = &loadStateV3;
    api.migrate              = &migrateV3;
    api.check_invariants     = &checkInvariantsV3;
    api.get_outcome_name     = &outcomeNameV3;
    api.get_l3_cell_name     = &l3CellNameV3;
    api.get_l3_required_mask = &l3RequiredMaskV3;
    api.bot_policy           = &botPolicyV3;
    api.get_last_error       = &getLastErrorV3;
    return api;
}

} // namespace

// Optional zero-copy hot-reload hook invoked by host when same-schema handoff occurs.
// Directly proves host preserved non-default config_bytes & data_pack_bytes!
AE_GAME_V3_EXPORT int ae_game_v3_on_hot_reload(void* state,
                                               const uint8_t* cfg, uint32_t cfg_len,
                                               const uint8_t* dp, uint32_t dp_len) {
    if (!state) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<ActiveState*>(state);
    if (st->magic != kStateMagic) return AE_V3_ERR_CORRUPT_STATE;
    const uint64_t ch = fnv1a64Local(cfg, cfg_len);
    const uint64_t dh = fnv1a64Local(dp, dp_len);
    if (ch != st->config_hash || dh != st->data_pack_hash) {
        std::strncpy(st->last_error, "hot-reload config/data_pack hash mismatch", sizeof(st->last_error) - 1u);
        return AE_V3_ERR_INVALID_ARG;
    }
    st->hot_reload_count += 1u;
    return AE_V3_OK;
}

AE_GAME_V3_EXPORT const AeGameV3* ae_game_v3_entry(void) {
    static const AeGameV3 kApi = makeGameApiV3();
    return &kApi;
}
