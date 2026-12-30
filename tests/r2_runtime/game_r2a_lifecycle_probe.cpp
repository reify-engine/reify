// tests/r2_runtime/game_r2a_lifecycle_probe.cpp
// Deterministic ABI v3 probe plugin for verifying StepperV3/SessionV3 lifecycle,
// amend atomicity, paused payload delivery, and zero-leak hot-reload instance cleanup.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

constexpr uint32_t kSchemaVer        = 1u;
constexpr uint32_t kMagic            = 0x4C494645u; // "LIFE"
constexpr uint32_t kMaxEntities      = 8u;
constexpr uint32_t kMaxEventsPerTick = 16u;
constexpr uint64_t kHashSeed         = 0x4C49464550524F42ULL;

std::atomic<int64_t> g_live_instances{0};

struct HeapTag {
    uint64_t magic = 0x5441474845415031ULL;
    uint64_t seed  = 0u;
};

struct SidecarRegistry {
    std::mutex                                mu;
    std::unordered_map<const void*, HeapTag*> live;

    void ensure(const void* buf, uint64_t seed) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = live.find(buf);
        if (it == live.end()) {
            live.emplace(buf, new HeapTag{0x5441474845415031ULL, seed});
            g_live_instances.fetch_add(1, std::memory_order_relaxed);
        } else {
            it->second->seed = seed;
        }
    }

    void release(const void* buf) {
        HeapTag* tag = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = live.find(buf);
            if (it != live.end()) {
                tag = it->second;
                live.erase(it);
                g_live_instances.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        delete tag;
    }

    ~SidecarRegistry() {
        if (!live.empty()) {
            std::fprintf(stderr,
                         "[FATAL] game_r2a_lifecycle_probe unloaded with %zu undestroyed state slots\n",
                         live.size());
            std::abort();
        }
    }
};

SidecarRegistry& registry() {
    static SidecarRegistry reg;
    return reg;
}

struct alignas(64) ProbeState {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  score;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    uint32_t payload_bytes_seen;
    uint8_t  last_payload_byte;
    uint8_t  _pad0[3];
    char     last_err[64];
};

static_assert(alignof(ProbeState) == 64, "ProbeState must be 64-byte aligned");

struct SerializedProbe {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  score;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    uint32_t payload_bytes_seen;
    uint8_t  last_payload_byte;
    uint8_t  _pad0[3];
};

uint64_t computeProbeHash(const ProbeState* s) noexcept {
    const uint64_t words[7] = {
        static_cast<uint64_t>(s->schema_version),
        s->seed,
        s->tick,
        static_cast<uint64_t>(s->score),
        s->config_hash,
        s->data_pack_hash,
        (static_cast<uint64_t>(s->payload_bytes_seen) << 8u) | static_cast<uint64_t>(s->last_payload_byte)
    };
    return ae::core::xxh3_64(words, sizeof(words), kHashSeed);
}

void probe_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 424242ULL;
    out->state_bytes          = sizeof(ProbeState);
    out->state_align          = alignof(ProbeState);
    out->state_schema_version = kSchemaVer;
    out->max_entities         = kMaxEntities;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = kMaxEventsPerTick;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "r2a_lifecycle_probe");
    std::snprintf(out->version, sizeof(out->version), "1.0.0");
}

int probe_create(uint64_t seed,
                 const uint8_t* cfg, uint32_t cfg_len,
                 const uint8_t* dp, uint32_t dp_len,
                 void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<ProbeState*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->magic          = kMagic;
    s->schema_version = kSchemaVer;
    s->seed           = seed;
    s->config_hash    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_hash = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    registry().ensure(out_state, seed);
    return AE_V3_OK;
}

void probe_destroy(void* state_buf) {
    if (!state_buf) return;
    registry().release(state_buf);
    auto* s = static_cast<ProbeState*>(state_buf);
    s->magic = 0u;
}

int probe_step(void* state_buf,
               const AeInputEventV3* events, uint32_t event_count,
               const uint8_t* payload, uint32_t payload_len,
               const AeHostSpeedV3* host_speed,
               AeStepSummaryV3* out_sum,
               AeCommandResultV3* out_res,
               uint32_t* io_res_count) {
    auto* s = static_cast<ProbeState*>(state_buf);
    if (!s || !out_sum || s->magic != kMagic) return AE_V3_ERR_INVALID_ARG;
    registry().ensure(state_buf, s->seed);
    const uint32_t cap = io_res_count ? *io_res_count : 0u;
    if (event_count > kMaxEventsPerTick || (event_count > 0u && (!out_res || cap < event_count))) {
        return AE_V3_ERR_TRUNCATION;
    }

    for (uint32_t i = 0u; i < event_count; ++i) {
        if (events[i].action == 99u) {
            std::snprintf(s->last_err, sizeof(s->last_err), "forced_step_failure");
            return AE_V3_ERR_INVALID_ARG;
        }
        AeCommandResultV3 cr{};
        cr.command_id = events[i].command_id;
        cr.status     = AE_CMD_ACCEPTED;
        if (events[i].action == 1u) {
            s->score += (events[i].v[0] != 0) ? events[i].v[0] : 1;
        } else if (events[i].action == 7u && events[i].payload_len > 0u) {
            if (!payload || events[i].payload_offset + events[i].payload_len > payload_len) {
                std::snprintf(s->last_err, sizeof(s->last_err), "payload_oob");
                return AE_V3_ERR_INVALID_ARG;
            }
            s->payload_bytes_seen += events[i].payload_len;
            s->last_payload_byte   = payload[events[i].payload_offset + events[i].payload_len - 1u];
            s->score              += static_cast<int64_t>(s->last_payload_byte);
        }
        out_res[i] = cr;
    }
    if (io_res_count) *io_res_count = event_count;

    ++s->tick;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = s->tick;
    out_sum->state_hash_64        = computeProbeHash(s);
    out_sum->l3_event_mask        = 1ULL;
    out_sum->config_xxh3_64       = s->config_hash;
    out_sum->data_pack_xxh3_64    = s->data_pack_hash;
    out_sum->exec_state           = AE_EXEC_RUNNING;
    out_sum->entity_count         = 1u;
    out_sum->command_result_count = event_count;
    out_sum->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_sum->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

int probe_extract_entities(const void* state_buf,
                           AeEntityObsHeader* out_hdr,
                           AeEntityObsRecord* out_recs,
                           uint32_t cap) {
    const auto* s = static_cast<const ProbeState*>(state_buf);
    if (!s || !out_hdr || s->magic != kMagic) return AE_V3_ERR_INVALID_ARG;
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
    out_hdr->state_hash_64    = computeProbeHash(s);
    if (out_recs && cnt > 0u) {
        std::memset(&out_recs[0], 0, sizeof(AeEntityObsRecord));
        out_recs[0].entity_id   = 1u;
        out_recs[0].generation  = 1u;
        out_recs[0].pos_um[0]   = s->score;
        out_recs[0].pos_um[1]   = static_cast<int64_t>(s->last_payload_byte);
        out_recs[0].pos_um[2]   = static_cast<int64_t>(s->payload_bytes_seen);
        out_recs[0].rot_xyzw[3] = 1.0f;
        out_recs[0].health      = 100;
        out_recs[0].max_health  = 100;
    }
    return AE_V3_OK;
}

int probe_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* s = static_cast<const ProbeState*>(state_buf);
    if (!s || !out_len || s->magic != kMagic) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(SerializedProbe);
    if (!dst || cap < sizeof(SerializedProbe)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    SerializedProbe wire{};
    wire.magic              = s->magic;
    wire.schema_version     = s->schema_version;
    wire.seed               = s->seed;
    wire.tick               = s->tick;
    wire.score              = s->score;
    wire.config_hash        = s->config_hash;
    wire.data_pack_hash     = s->data_pack_hash;
    wire.payload_bytes_seen = s->payload_bytes_seen;
    wire.last_payload_byte  = s->last_payload_byte;
    std::memcpy(dst, &wire, sizeof(wire));
    return AE_V3_OK;
}

int probe_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    auto* s = static_cast<ProbeState*>(state_buf);
    if (!s || !src || len != sizeof(SerializedProbe)) return AE_V3_ERR_CORRUPT_STATE;
    SerializedProbe wire{};
    std::memcpy(&wire, src, sizeof(wire));
    if (wire.magic != kMagic || wire.schema_version != kSchemaVer) return AE_V3_ERR_CORRUPT_STATE;
    s->magic              = wire.magic;
    s->schema_version     = wire.schema_version;
    s->seed               = wire.seed;
    s->tick               = wire.tick;
    s->score              = wire.score;
    s->config_hash        = wire.config_hash;
    s->data_pack_hash     = wire.data_pack_hash;
    s->payload_bytes_seen = wire.payload_bytes_seen;
    s->last_payload_byte  = wire.last_payload_byte;
    s->last_err[0]        = '\0';
    registry().ensure(state_buf, s->seed);
    return AE_V3_OK;
}

const char* probe_outcome_name(uint32_t) { return "none"; }
const char* probe_l3_name(uint32_t idx) { return (idx == 0u) ? "step" : ""; }
uint64_t    probe_l3_mask(void) { return 1ULL; }
const char* probe_last_err(const void* st) {
    const auto* s = static_cast<const ProbeState*>(st);
    return s ? s->last_err : "";
}

AeGameV3 g_tbl{};
bool     g_init = false;

} // namespace

extern "C" int64_t ae_probe_live_instance_count(void) {
    return g_live_instances.load(std::memory_order_relaxed);
}

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_tbl.abi_version          = AE_ABI_VERSION_3;
        g_tbl.struct_size          = sizeof(AeGameV3);
        g_tbl.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_tbl.state_bytes          = sizeof(ProbeState);
        g_tbl.state_align          = alignof(ProbeState);
        g_tbl.state_schema_version = kSchemaVer;
        g_tbl.max_entities         = kMaxEntities;
        g_tbl.max_events_per_tick  = kMaxEventsPerTick;
        g_tbl.l3_cell_count        = 1u;
        g_tbl.get_spec             = probe_get_spec;
        g_tbl.create_v3            = probe_create;
        g_tbl.destroy              = probe_destroy;
        g_tbl.step_v3              = probe_step;
        g_tbl.extract_entities     = probe_extract_entities;
        g_tbl.save_state           = probe_save_state;
        g_tbl.load_state           = probe_load_state;
        g_tbl.get_outcome_name     = probe_outcome_name;
        g_tbl.get_l3_cell_name     = probe_l3_name;
        g_tbl.get_l3_required_mask = probe_l3_mask;
        g_tbl.get_last_error       = probe_last_err;
        g_init = true;
    }
    return &g_tbl;
}
