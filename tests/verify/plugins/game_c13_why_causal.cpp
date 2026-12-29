// tests/verify/plugins/game_c13_why_causal.cpp
// Minimal deterministic ABI v3 plugin exercising all C13 Why-Silent & Why-Ignored scenarios.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kStateSchemaVersion = 1u;

struct alignas(64) C13State {
    uint64_t tick;
    uint64_t seed;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    int64_t  pos_x;
    int64_t  pos_y;
    int64_t  mana;
    uint32_t hash_includes_tick;
    uint32_t schema_version;
    uint32_t last_audio_count;
    uint32_t _pad0;
    AeAudioEventV3 last_audio[4];
    char     last_error[64];
};

static uint64_t computeStateHash(const C13State* s) {
    if (s->hash_includes_tick) {
        struct FullHashView {
            uint64_t tick;
            uint64_t seed;
            int64_t  pos_x;
            int64_t  pos_y;
            int64_t  mana;
        } v{s->tick, s->seed, s->pos_x, s->pos_y, s->mana};
        return ae::core::xxh3_64(&v, sizeof(v), 0xC13ULL);
    }
    struct GameplayHashView {
        uint64_t seed;
        int64_t  pos_x;
        int64_t  pos_y;
        int64_t  mana;
    } v{s->seed, s->pos_x, s->pos_y, s->mana};
    return ae::core::xxh3_64(&v, sizeof(v), 0xC13ULL);
}

static void c13_get_spec(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261228ULL;
    out->state_bytes          = sizeof(C13State);
    out->state_align          = alignof(C13State);
    out->state_schema_version = kStateSchemaVersion;
    out->max_entities         = 4u;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = 64u;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_AUDIO | AE_CAP_BIT_TEXT_UI;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "game_c13_why_causal");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int c13_create(uint64_t seed,
                      const uint8_t* cfg, uint32_t cfg_len,
                      const uint8_t* dp, uint32_t dp_len,
                      void* state_out) {
    if (!state_out) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<C13State*>(state_out);
    std::memset(s, 0, sizeof(*s));
    s->seed           = seed;
    s->config_hash    = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_hash = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->mana           = 10;
    s->schema_version = kStateSchemaVersion;
    if (cfg && cfg_len == 9u && std::memcmp(cfg, "hash_tick", 9u) == 0) {
        s->hash_includes_tick = 1u;
    }
    return AE_V3_OK;
}

static void c13_destroy(void* /*state*/) {}

static int c13_step(void* state_ptr,
                    const AeInputEventV3* events, uint32_t event_count,
                    const uint8_t* /*payload*/, uint32_t /*payload_len*/,
                    const AeHostSpeedV3* speed,
                    AeStepSummaryV3* out_sum,
                    AeCommandResultV3* out_res, uint32_t* io_res_count) {
    if (!state_ptr || !out_sum) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<C13State*>(state_ptr);
    s->last_audio_count = 0u;

    const uint64_t preTick = s->tick;
    const bool paused = (speed && speed->speed_num == 0u);
    if (!paused) {
        s->tick += 1u;
    }

    const uint32_t outCap = (io_res_count && out_res) ? *io_res_count : 0u;
    uint32_t emittedRes = 0u;

    auto pushAudio = [&](uint64_t sampleTime, uint64_t causeId, uint32_t cueId,
                         float gain, float wx, float wy, float wz) {
        if (s->last_audio_count >= 4u) return;
        AeAudioEventV3& a = s->last_audio[s->last_audio_count++];
        std::memset(&a, 0, sizeof(a));
        a.sample_time    = sampleTime;
        a.cause_event_id = causeId;
        a.cue_id         = cueId;
        a.bus_id         = 1u;
        a.gain           = gain;
        a.pan            = 0.0f;
        a.pitch          = 1.0f;
        a.world_pos[0]   = wx;
        a.world_pos[1]   = wy;
        a.world_pos[2]   = wz;
    };

    for (uint32_t i = 0u; i < event_count; ++i) {
        const AeInputEventV3& ev = events[i];
        AeCommandResultV3 res{};
        res.command_id = ev.command_id;
        res.status     = AE_CMD_ACCEPTED;

        const uint64_t causeId = ((preTick + 1u) << 32) | static_cast<uint64_t>(ev.command_id ? ev.command_id : (i + 1u));
        const uint64_t tickSample = preTick * 800ULL;

        switch (ev.action) {
            case 1u: {
                // Normal audible move
                s->pos_x += (ev.v[0] != 0) ? ev.v[0] : 1;
                pushAudio(tickSample, causeId, 1u, 0.75f, 1.0f, 1.5f, 4.0f);
                break;
            }
            case 2u: {
                // Silent move (emits 0 audio events -> NO_EVENT_EMITTED)
                s->pos_x += (ev.v[0] != 0) ? ev.v[0] : 1;
                break;
            }
            case 3u: {
                // Zero-gain audio event -> ZERO_GAIN_OR_MUTED
                s->pos_y += 1;
                pushAudio(tickSample, causeId, 3u, 0.0f, 1.0f, 1.5f, 4.0f);
                break;
            }
            case 4u: {
                // Far-distance audio event -> DISTANCE_ATTENUATED_ZERO
                s->pos_y += 2;
                pushAudio(tickSample, causeId, 4u, 0.80f, 900.0f, 1.5f, 4.0f);
                break;
            }
            case 5u: {
                // Explicit plugin rejection -> PLUGIN_REJECTED_COMMAND
                res.status      = AE_CMD_REJECTED;
                res.reject_code = 42u;
                std::snprintf(res.diag_field, sizeof(res.diag_field), "%s", "mana");
                std::snprintf(res.diag_msg, sizeof(res.diag_msg), "%s", "insufficient_mana");
                break;
            }
            case 6u: {
                // Accepted no-op (e.g., on cooldown / blocked by wall) -> ACCEPTED_NO_STATE_DIFF
                res.status = AE_CMD_ACCEPTED;
                break;
            }
            case 7u: {
                // Future timestamp audio event -> STALE_OR_FUTURE_TICK (is_future=true)
                s->pos_x += 3;
                pushAudio((preTick + 50ULL) * 800ULL, causeId, 7u, 0.75f, 1.0f, 1.5f, 4.0f);
                break;
            }
            case 9u: {
                // Stale past timestamp audio event -> STALE_OR_FUTURE_TICK (is_future=false)
                s->pos_x += 4;
                pushAudio(0ULL, causeId, 9u, 0.75f, 1.0f, 1.5f, 4.0f);
                break;
            }
            default: {
                s->pos_x += 1;
                break;
            }
        }

        if (out_res && emittedRes < outCap) {
            out_res[emittedRes++] = res;
        }
    }
    if (io_res_count) *io_res_count = emittedRes;

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = s->tick;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->exec_state           = AE_EXEC_RUNNING;
    out_sum->outcome_id           = 0u;
    out_sum->entity_count         = 1u;
    out_sum->l3_event_mask        = 1ULL;
    out_sum->state_hash_64        = computeStateHash(s);
    out_sum->config_xxh3_64       = s->config_hash;
    out_sum->data_pack_xxh3_64    = s->data_pack_hash;
    out_sum->state_schema_version = s->schema_version;
    out_sum->command_result_count = emittedRes;
    out_sum->speed_num            = speed ? speed->speed_num : 1u;
    out_sum->speed_den            = (speed && speed->speed_den > 0u) ? speed->speed_den : 1u;
    return AE_V3_OK;
}

static int c13_extract_step_events(const void* state_ptr,
                                   AeHudSlotV2* /*out_hud*/, uint32_t* io_hud_count,
                                   AeContactEventV2* /*out_contacts*/, uint32_t* io_contact_count,
                                   AeAudioEventV3* out_audio, uint32_t* io_audio_count) {
    if (!state_ptr) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const C13State*>(state_ptr);
    if (io_hud_count) *io_hud_count = 0u;
    if (io_contact_count) *io_contact_count = 0u;
    if (io_audio_count) {
        const uint32_t n = (out_audio && *io_audio_count < s->last_audio_count)
            ? *io_audio_count : s->last_audio_count;
        if (out_audio && n > 0u) {
            std::memcpy(out_audio, s->last_audio, n * sizeof(AeAudioEventV3));
        }
        *io_audio_count = n;
    }
    return AE_V3_OK;
}

static int c13_save_state(const void* state_ptr, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state_ptr || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(C13State));
    if (!dst || cap < sizeof(C13State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state_ptr, sizeof(C13State));
    return AE_V3_OK;
}

static int c13_load_state(void* state_ptr, const uint8_t* src, uint32_t len) {
    if (!state_ptr || !src || len != sizeof(C13State)) return AE_V3_ERR_CORRUPT_STATE;
    C13State tmp{};
    std::memcpy(&tmp, src, sizeof(tmp));
    if (tmp.schema_version != kStateSchemaVersion) return AE_V3_ERR_UNSUPPORTED_VER;
    std::memcpy(state_ptr, &tmp, sizeof(tmp));
    return AE_V3_OK;
}

static int c13_check_invariants(const void* state_ptr,
                                const AeStepSummaryV3* /*prev*/,
                                const AeStepSummaryV3* /*curr*/,
                                char* /*out_viol*/, uint32_t /*cap*/) {
    return state_ptr ? 0 : AE_V3_ERR_INVALID_ARG;
}

static const char* c13_outcome_name(uint32_t id) { return (id == 0u) ? "ongoing" : "unknown"; }
static const char* c13_l3_name(uint32_t bit) { return (bit == 0u) ? "c13_tick" : ""; }
static uint64_t c13_l3_mask(void) { return 1ULL; }

static void c13_bot_policy(const void* state_ptr, uint32_t, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const C13State*>(state_ptr);
    out_ev->tick       = s ? s->tick : 0u;
    out_ev->command_id = static_cast<uint32_t>((s ? s->tick : 0u) + 1u);
    out_ev->action     = 1u;
}

static void c13_fuzz_event(const void* state_ptr, uint64_t rng_val, uint32_t, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const C13State*>(state_ptr);
    out_ev->tick       = s ? s->tick : 0u;
    out_ev->source     = 3u;
    out_ev->command_id = static_cast<uint32_t>((rng_val & 0xFFFFULL) + 1ULL);
    out_ev->action     = 1u;
}

static int c13_build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) {
    return AE_V3_OK;
}

static int c13_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) std::memset(h, 0, sizeof(*h));
    return AE_V3_OK;
}

static const char* c13_last_error(const void* state_ptr) {
    if (!state_ptr) return "";
    return static_cast<const C13State*>(state_ptr)->last_error;
}

static AeGameV3 g_v3{};
static bool g_inited = false;

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_inited) {
        std::memset(&g_v3, 0, sizeof(g_v3));
        g_v3.abi_version          = AE_ABI_VERSION_3;
        g_v3.struct_size          = sizeof(AeGameV3);
        g_v3.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes          = sizeof(C13State);
        g_v3.state_align          = alignof(C13State);
        g_v3.state_schema_version = kStateSchemaVersion;
        g_v3.max_entities         = 4u;
        g_v3.max_events_per_tick  = 64u;
        g_v3.l3_cell_count        = 1u;
        g_v3.get_spec             = c13_get_spec;
        g_v3.create_v3            = c13_create;
        g_v3.destroy              = c13_destroy;
        g_v3.step_v3              = c13_step;
        g_v3.apply_paused_command = nullptr; // intentionally null -> exercises QUEUED_WHILE_PAUSED
        g_v3.build_frame          = c13_build_frame;
        g_v3.extract_entities     = c13_extract_entities;
        g_v3.save_state           = c13_save_state;
        g_v3.load_state           = c13_load_state;
        g_v3.check_invariants     = c13_check_invariants;
        g_v3.get_outcome_name     = c13_outcome_name;
        g_v3.get_l3_cell_name     = c13_l3_name;
        g_v3.get_l3_required_mask = c13_l3_mask;
        g_v3.bot_policy           = c13_bot_policy;
        g_v3.generate_fuzz_event  = c13_fuzz_event;
        g_v3.extract_step_events  = c13_extract_step_events;
        g_v3.get_last_error       = c13_last_error;
        g_inited = true;
    }
    return &g_v3;
}
