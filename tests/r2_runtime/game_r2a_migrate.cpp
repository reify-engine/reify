// tests/r2_runtime/game_r2a_migrate.cpp — Deterministic ABI v3 Test Plugin for R2-A Save Migration & Gate Proofs.
// Implements schema v1 -> v2 deterministic migration where migrated v1 state + 60 ticks
// matches native v2 state + 60 ticks with 0-bit difference, while rejecting corrupt payloads atomically.

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kSchemaV1         = 1u;
constexpr uint32_t kSchemaV2         = 2u;
constexpr uint32_t kMagicV1          = 0x52325631u; // "R2V1"
constexpr uint32_t kMagicV2          = 0x52325632u; // "R2V2"
constexpr uint32_t kMaxEntities      = 16u;
constexpr uint32_t kMaxEventsPerTick = 32u;
constexpr uint64_t kHashSeed         = 0x52324153415645ULL;

// Schema v1 binary layout (48 bytes)
struct alignas(8) SaveStateV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  score;
    int64_t  pos_x_um;
    uint64_t checksum;
};

// Schema v2 live state layout (adds v2 fields derived deterministically from v1 or native creation)
struct alignas(64) SaveStateV2 {
    uint32_t magic;
    uint32_t schema_version;
    uint32_t exec_state;
    uint32_t outcome_id;
    uint64_t seed;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint64_t tick;
    int64_t  score;
    int64_t  pos_x_um;
    int64_t  vel_x_um;        // New in v2 (default 1000 um/tick)
    uint64_t l3_mask;
    AeRationalClock clock;
    char     last_err[64];
    uint64_t checksum;
};

static_assert(alignof(SaveStateV2) == 64, "SaveStateV2 must be 64B aligned");

uint64_t computeV1Checksum(const SaveStateV1* s) noexcept {
    return ae::core::xxh3_64(s, offsetof(SaveStateV1, checksum), kHashSeed ^ 0x1111ULL);
}

uint64_t computeV2Checksum(const SaveStateV2* s) noexcept {
    return ae::core::xxh3_64(s, offsetof(SaveStateV2, checksum), kHashSeed ^ 0x2222ULL);
}

uint64_t computeStateHash(const SaveStateV2* s) noexcept {
    const uint64_t words[10] = {
        static_cast<uint64_t>(s->schema_version),
        static_cast<uint64_t>(s->exec_state),
        static_cast<uint64_t>(s->outcome_id),
        s->seed,
        s->config_xxh3_64,
        s->data_pack_xxh3_64,
        s->tick,
        static_cast<uint64_t>(s->score),
        static_cast<uint64_t>(s->pos_x_um),
        static_cast<uint64_t>(s->vel_x_um)
    };
    return ae::core::xxh3_64(words, sizeof(words), kHashSeed ^ 0x3333ULL);
}

const char* r2a_outcome_name(uint32_t oid) {
    switch (oid) {
        case 0u: return "none";
        case 1u: return "completed";
        default: return "unknown";
    }
}

void r2a_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = sizeof(SaveStateV2);
    out->state_align          = alignof(SaveStateV2);
    out->state_schema_version = kSchemaV2;
    out->max_entities         = kMaxEntities;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = kMaxEventsPerTick;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 2u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "r2a_migrate_probe");
    std::snprintf(out->version, sizeof(out->version), "0.1.0");
}

int r2a_create(uint64_t seed,
               const uint8_t* cfg, uint32_t cfg_len,
               const uint8_t* dp, uint32_t dp_len,
               void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(out_state) % alignof(SaveStateV2)) != 0u) {
        return AE_V3_ERR_STATE_ALIGN;
    }
    auto* s = static_cast<SaveStateV2*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->magic             = kMagicV2;
    s->schema_version    = kSchemaV2;
    s->exec_state        = AE_EXEC_RUNNING;
    s->outcome_id        = 0u;
    s->seed              = seed;
    s->config_xxh3_64    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_xxh3_64 = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->tick              = 0ULL;
    s->score             = 0;
    s->pos_x_um          = 0;
    s->vel_x_um          = 1000;
    s->l3_mask           = 0ULL;
    s->clock             = ae_clock_init_60hz_48khz(0ULL);
    s->checksum          = computeV2Checksum(s);
    return AE_V3_OK;
}

void r2a_destroy(void*) {}

int r2a_step(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* /*payload*/, uint32_t /*payload_len*/,
             const AeHostSpeedV3* host_speed,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_res,
             uint32_t* io_res_count) {
    auto* s = static_cast<SaveStateV2*>(state_buf);
    if (!s || !out_sum) return AE_V3_ERR_INVALID_ARG;
    const uint32_t cap = io_res_count ? *io_res_count : 0u;
    if (event_count > kMaxEventsPerTick || (event_count > 0u && (!out_res || cap < event_count))) {
        return AE_V3_ERR_TRUNCATION;
    }

    uint32_t blocks_due = 0;
    bool sub_sim = false;
    ae_clock_advance_tick(&s->clock, &blocks_due, &sub_sim);

    for (uint32_t i = 0; i < event_count; ++i) {
        AeCommandResultV3 cr{};
        cr.command_id = events[i].command_id;
        cr.status     = AE_CMD_ACCEPTED;
        if (events[i].action == 1u) {
            const int64_t delta = (events[i].v[0] != 0) ? events[i].v[0] : 1;
            s->score    += delta;
            s->pos_x_um += s->vel_x_um + delta * 250;
            s->l3_mask  |= (1ULL << 0);
        } else if (events[i].action == 2u) {
            s->vel_x_um += events[i].v[0];
            s->l3_mask  |= (1ULL << 1);
        } else {
            s->pos_x_um += s->vel_x_um;
            s->l3_mask  |= (1ULL << 0);
        }
        out_res[i] = cr;
    }
    if (event_count == 0u) {
        s->pos_x_um += s->vel_x_um;
        s->l3_mask  |= (1ULL << 0);
    }
    if (io_res_count) *io_res_count = event_count;

    ++s->tick;
    if (s->tick >= 4u) s->l3_mask |= (1ULL << 1);
    s->checksum = computeV2Checksum(s);

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = s->tick;
    out_sum->state_hash_64        = computeStateHash(s);
    out_sum->audio_sample_cursor  = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->tick), 0u);
    out_sum->l3_event_mask        = s->l3_mask;
    out_sum->config_xxh3_64       = s->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = s->data_pack_xxh3_64;
    out_sum->exec_state           = s->exec_state;
    out_sum->outcome_id           = s->outcome_id;
    out_sum->entity_count         = 1u;
    out_sum->audio_blocks_due     = blocks_due;
    out_sum->sub_sim_stepped      = sub_sim ? 1u : 0u;
    out_sum->command_result_count = event_count;
    out_sum->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_sum->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

int r2a_extract_entities(const void* state_buf,
                         AeEntityObsHeader* out_hdr,
                         AeEntityObsRecord* out_recs,
                         uint32_t cap) {
    const auto* s = static_cast<const SaveStateV2*>(state_buf);
    if (!s || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    const uint32_t cnt = (cap > 0u) ? 1u : 0u;
    std::memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->magic            = AE_ENTITY_OBS_MAGIC;
    out_hdr->version          = AE_ENTITY_OBS_VERSION;
    out_hdr->record_stride    = sizeof(AeEntityObsRecord);
    out_hdr->entity_count     = cnt;
    out_hdr->entity_capacity  = cap;
    out_hdr->coord_handedness = AE_HANDEDNESS_RIGHT;
    out_hdr->coord_up_axis    = AE_AXIS_POS_Y;
    out_hdr->coord_cam_fwd    = AE_AXIS_NEG_Z;
    out_hdr->tick             = s->tick;
    out_hdr->total_byte_len   = sizeof(AeEntityObsHeader) + static_cast<uint64_t>(cnt) * sizeof(AeEntityObsRecord);
    out_hdr->state_hash_64    = computeStateHash(s);
    if (out_recs && cnt > 0u) {
        std::memset(&out_recs[0], 0, sizeof(AeEntityObsRecord));
        out_recs[0].entity_id   = 1u;
        out_recs[0].generation  = 1u;
        out_recs[0].pos_um[0]   = s->pos_x_um;
        out_recs[0].rot_xyzw[3] = 1.0f;
        out_recs[0].health      = 100;
        out_recs[0].max_health  = 100;
    }
    return AE_V3_OK;
}

int r2a_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* s = static_cast<const SaveStateV2*>(state_buf);
    if (!s || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(SaveStateV2);
    if (!dst || cap < sizeof(SaveStateV2)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    SaveStateV2 copy = *s;
    copy.checksum = computeV2Checksum(&copy);
    std::memcpy(dst, &copy, sizeof(copy));
    return AE_V3_OK;
}

int r2a_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    if (!state_buf || !src || len != sizeof(SaveStateV2)) return AE_V3_ERR_CORRUPT_STATE;
    SaveStateV2 tmp{};
    std::memcpy(&tmp, src, sizeof(tmp));
    if (tmp.magic != kMagicV2 || tmp.schema_version != kSchemaV2) return AE_V3_ERR_UNSUPPORTED_VER;
    if (tmp.checksum != computeV2Checksum(&tmp)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state_buf, &tmp, sizeof(tmp));
    return AE_V3_OK;
}

int r2a_migrate(uint32_t from_version, const uint8_t* src, uint32_t src_len, void* dst_state) {
    if (!src || !dst_state) return AE_V3_ERR_INVALID_ARG;
    if (from_version == kSchemaV2) {
        return r2a_load_state(dst_state, src, src_len);
    }
    if (from_version == kSchemaV1) {
        if (src_len != sizeof(SaveStateV1)) return AE_V3_ERR_CORRUPT_STATE;
        SaveStateV1 v1{};
        std::memcpy(&v1, src, sizeof(v1));
        if (v1.magic != kMagicV1 || v1.schema_version != kSchemaV1) return AE_V3_ERR_CORRUPT_STATE;
        if (v1.checksum != computeV1Checksum(&v1)) return AE_V3_ERR_CORRUPT_STATE;

        // Preserve host-pinned config/data_pack hashes from baseline staging buffer!
        const auto* baseline = static_cast<const SaveStateV2*>(dst_state);
        const uint64_t cfgHash = baseline->config_xxh3_64;
        const uint64_t dpHash  = baseline->data_pack_xxh3_64;

        SaveStateV2 upg{};
        std::memset(&upg, 0, sizeof(upg));
        upg.magic             = kMagicV2;
        upg.schema_version    = kSchemaV2;
        upg.exec_state        = AE_EXEC_RUNNING;
        upg.outcome_id        = 0u;
        upg.seed              = v1.seed;
        upg.config_xxh3_64    = cfgHash;
        upg.data_pack_xxh3_64 = dpHash;
        upg.tick              = v1.tick;
        upg.score             = v1.score;
        upg.pos_x_um          = v1.pos_x_um;
        upg.vel_x_um          = 1000; // Deterministic v2 default matching native v2
        upg.l3_mask           = (v1.tick >= 4ULL) ? 0x03ULL : ((v1.tick > 0ULL) ? 0x01ULL : 0ULL);
        upg.clock             = ae_clock_init_60hz_48khz(0ULL);
        for (uint64_t t = 0; t < v1.tick; ++t) {
            uint32_t bd = 0;
            bool sub = false;
            ae_clock_advance_tick(&upg.clock, &bd, &sub);
        }
        upg.checksum = computeV2Checksum(&upg);
        std::memcpy(dst_state, &upg, sizeof(upg));
        return AE_V3_OK;
    }
    return AE_V3_ERR_UNSUPPORTED_VER;
}

int r2a_check_invariants(const void* state_buf, const AeStepSummaryV3* prev,
                         const AeStepSummaryV3* curr, char* out_viol, uint32_t cap) {
    if (!state_buf || !curr) return AE_V3_ERR_INVALID_ARG;
    if (prev && curr->tick != prev->tick + 1ULL) {
        if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "tick_non_monotonic");
        return 1;
    }
    return 0;
}

const char* r2a_l3_name(uint32_t idx) {
    static const char* kNames[2] = {"step_tick", "state_migrated_or_progressed"};
    return (idx < 2u) ? kNames[idx] : "";
}

uint64_t r2a_l3_mask(void) { return 0x03ULL; }

void r2a_bot_policy(const void* state_buf, uint32_t /*side*/, AeInputEventV3* out_ev) {
    const auto* s = static_cast<const SaveStateV2*>(state_buf);
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    out_ev->tick       = s ? s->tick : 0ULL;
    out_ev->source     = 0u;
    out_ev->command_id = static_cast<uint32_t>((s ? s->tick : 0ULL) + 1ULL);
    out_ev->action     = 1u;
    out_ev->v[0]       = static_cast<int64_t>(((s ? s->tick : 0ULL) % 7ULL) + 1ULL);
}

void r2a_fuzz_event(const void* state_buf, uint64_t rng_val, uint32_t /*style*/, AeInputEventV3* out_ev) {
    const auto* s = static_cast<const SaveStateV2*>(state_buf);
    std::memset(out_ev, 0, sizeof(*out_ev));
    out_ev->tick       = s ? s->tick : 0ULL;
    out_ev->source     = 3u;
    out_ev->command_id = static_cast<uint32_t>((rng_val & 0xFFFFu) + 1u);
    out_ev->action     = static_cast<uint32_t>((rng_val % 2ULL) + 1ULL);
    out_ev->v[0]       = static_cast<int64_t>((rng_val % 5ULL) + 1ULL);
}

int r2a_step_events(const void*,
                    AeHudSlotV2* out_hud, uint32_t* io_hud,
                    AeContactEventV2*, uint32_t* io_c,
                    AeAudioEventV3*, uint32_t* io_a) {
    if (out_hud && io_hud && *io_hud >= 1u) {
        std::memset(out_hud, 0, sizeof(AeHudSlotV2));
        out_hud[0] = {0u, 1u, 16, 16, 120, 18, 0xFFFFFFFFu, 0x101820FFu, 100u, 100u, 100u, 100u, 0, 0, 0, 0};
        *io_hud = 1u;
    } else if (io_hud) {
        *io_hud = 0u;
    }
    if (io_c) *io_c = 0u;
    if (io_a) *io_a = 0u;
    return AE_V3_OK;
}

int r2a_probe_geo(const void*, double* min_clear, uint32_t* interpen) {
    if (min_clear) *min_clear = 0.05;
    if (interpen) *interpen = 0u;
    return AE_V3_OK;
}

const char* r2a_last_err(const void* st) {
    const auto* s = static_cast<const SaveStateV2*>(st);
    return s ? s->last_err : "";
}

AeGameV3 g_tbl{};
bool     g_init = false;

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_tbl.abi_version          = AE_ABI_VERSION_3;
        g_tbl.struct_size          = sizeof(AeGameV3);
        g_tbl.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_tbl.state_bytes          = sizeof(SaveStateV2);
        g_tbl.state_align          = alignof(SaveStateV2);
        g_tbl.state_schema_version = kSchemaV2;
        g_tbl.max_entities         = kMaxEntities;
        g_tbl.max_events_per_tick  = kMaxEventsPerTick;
        g_tbl.l3_cell_count        = 2u;
        g_tbl.get_spec             = r2a_get_spec;
        g_tbl.create_v3            = r2a_create;
        g_tbl.destroy              = r2a_destroy;
        g_tbl.step_v3              = r2a_step;
        g_tbl.extract_entities     = r2a_extract_entities;
        g_tbl.save_state           = r2a_save_state;
        g_tbl.load_state           = r2a_load_state;
        g_tbl.migrate              = r2a_migrate;
        g_tbl.check_invariants     = r2a_check_invariants;
        g_tbl.get_outcome_name     = r2a_outcome_name;
        g_tbl.get_l3_cell_name     = r2a_l3_name;
        g_tbl.get_l3_required_mask = r2a_l3_mask;
        g_tbl.bot_policy           = r2a_bot_policy;
        g_tbl.generate_fuzz_event  = r2a_fuzz_event;
        g_tbl.extract_step_events  = r2a_step_events;
        g_tbl.probe_geometry       = r2a_probe_geo;
        g_tbl.get_last_error       = r2a_last_err;
        g_init = true;
    }
    return &g_tbl;
}
