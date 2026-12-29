// tests/verify/plugins/game_c05_noncombat.cpp
// Pure genre-neutral non-combat resource/ledger ABI v3 plugin for C05 verification:
//   - Models numeric resource deduction via AeContactEventV2 (damage > 0) with ZERO audio events
//     (proves core G3 does NOT falsely reject non-combat games for missing contact SFX).
//   - Provides clean deterministic ambient PCM for G5 audio metering (LUFS/dBTP/DC) while emitting
//     zero AE_CUE_CONTACT events.
//   - Leaves `probe_geometry = nullptr` (proves G2 does NOT fabricate 0.85/1.15 area ratio stubs).

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kStateSchemaVersion = 1u;

struct alignas(64) NonCombatStateV3 {
    uint64_t seed;
    uint64_t tick;
    uint64_t config_hash;
    uint64_t data_pack_hash;
    uint64_t l3_mask;
    int64_t  treasury;
    int64_t  upkeep_deducted;
    uint32_t last_cmd_count;
    uint32_t exec_state;
    uint32_t schema_version;
    uint32_t _pad0;
    char     last_error[128];
};

static uint64_t hashState(const NonCombatStateV3* s) {
    return ae::core::xxh3_64(s, offsetof(NonCombatStateV3, last_error), 0xC0500001ULL);
}

static void v3_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261228ULL;
    out->state_bytes          = sizeof(NonCombatStateV3);
    out->state_align          = alignof(NonCombatStateV3);
    out->state_schema_version = kStateSchemaVersion;
    out->max_entities         = 16u;
    out->max_hud_slots        = 8u;
    out->max_events_per_tick  = 64u;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_CUSTOM_INVARIANTS | AE_CAP_BIT_TEXT_UI |
                                AE_CAP_BIT_AUDIO | AE_CAP_BIT_3D_SCENE;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "c05_noncombat");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int v3_create(uint64_t seed,
                     const uint8_t* cfg, uint32_t cfg_len,
                     const uint8_t* dp, uint32_t dp_len,
                     void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<NonCombatStateV3*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->seed            = seed;
    s->tick            = 0u;
    s->config_hash     = (cfg && cfg_len > 0u) ? ae::core::xxh3_64(cfg, cfg_len, 0ULL) : 0ULL;
    s->data_pack_hash  = (dp && dp_len > 0u) ? ae::core::xxh3_64(dp, dp_len, 0ULL) : 0ULL;
    s->treasury        = 100000;
    s->upkeep_deducted = 0;
    s->exec_state      = AE_EXEC_RUNNING;
    s->schema_version  = kStateSchemaVersion;
    return AE_V3_OK;
}

static void v3_destroy(void*) {}

static int v3_step(void* state_ptr,
                   const AeInputEventV3* events, uint32_t event_count,
                   const uint8_t*, uint32_t,
                   const AeHostSpeedV3* host_speed,
                   AeStepSummaryV3* out_summary,
                   AeCommandResultV3* out_results, uint32_t* io_result_count) {
    if (!state_ptr || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<NonCombatStateV3*>(state_ptr);
    const uint32_t cap = io_result_count ? *io_result_count : 0u;
    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < event_count; ++i) {
        s->treasury += (events[i].action == 1u) ? 5 : 1;
        if (out_results && emitted < cap) {
            AeCommandResultV3 r{};
            r.command_id = events[i].command_id;
            r.status     = AE_CMD_ACCEPTED;
            out_results[emitted++] = r;
        }
    }
    if (io_result_count) *io_result_count = emitted;
    s->last_cmd_count = event_count;

    // Periodic upkeep/tax deduction (pure non-combat numeric decrease)
    s->upkeep_deducted = 10;
    s->treasury -= s->upkeep_deducted;
    if (s->treasury < 1000) s->treasury += 50000;
    ++s->tick;
    s->l3_mask |= 1ULL;

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_summary->exec_state           = s->exec_state;
    out_summary->outcome_id           = 0u;
    out_summary->entity_count         = 1u;
    out_summary->l3_event_mask        = s->l3_mask;
    out_summary->state_hash_64        = hashState(s);
    out_summary->config_xxh3_64       = s->config_hash;
    out_summary->data_pack_xxh3_64    = s->data_pack_hash;
    out_summary->state_schema_version = s->schema_version;
    out_summary->command_result_count = emitted;
    out_summary->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_summary->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    return AE_V3_OK;
}

static int v3_save_state(const void* state_ptr, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state_ptr || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(NonCombatStateV3));
    if (!dst || cap < sizeof(NonCombatStateV3)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state_ptr, sizeof(NonCombatStateV3));
    return AE_V3_OK;
}

static int v3_load_state(void* state_ptr, const uint8_t* src, uint32_t len) {
    if (!state_ptr || !src || len != sizeof(NonCombatStateV3)) return AE_V3_ERR_CORRUPT_STATE;
    NonCombatStateV3 tmp{};
    std::memcpy(&tmp, src, sizeof(tmp));
    if (tmp.schema_version != kStateSchemaVersion) return AE_V3_ERR_UNSUPPORTED_VER;
    std::memcpy(state_ptr, &tmp, sizeof(tmp));
    return AE_V3_OK;
}

static int v3_check_invariants(const void* state_ptr,
                               const AeStepSummaryV3* prev,
                               const AeStepSummaryV3* curr,
                               char* out_viol, uint32_t cap) {
    if (!state_ptr || !curr) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const NonCombatStateV3*>(state_ptr);
    if (prev && curr->tick != prev->tick + 1ULL) {
        if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "tick_non_monotonic");
        return 1;
    }
    if (s->treasury < 0) {
        if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "treasury_negative");
        return 1;
    }
    return 0;
}

static const char* v3_outcome_name(uint32_t id) { return (id == 0u) ? "ongoing" : "unknown"; }
static const char* v3_l3_name(uint32_t bit) { return (bit == 0u) ? "ledger_tick" : ""; }
static uint64_t v3_l3_mask(void) { return 1ULL; }

static void v3_bot_policy(const void* state_ptr, uint32_t, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const NonCombatStateV3*>(state_ptr);
    out_ev->tick       = s ? s->tick : 0u;
    out_ev->source     = 0u;
    out_ev->command_id = static_cast<uint32_t>((s ? s->tick : 0u) + 1u);
    out_ev->action     = (s && (s->tick % 4u) == 0u) ? 1u : 0u;
}

static void v3_fuzz_event(const void* state_ptr, uint64_t rng_val, uint32_t, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* s = static_cast<const NonCombatStateV3*>(state_ptr);
    out_ev->tick       = s ? s->tick : 0u;
    out_ev->source     = 3u;
    out_ev->command_id = static_cast<uint32_t>((rng_val & 0xFFFFULL) + 1ULL);
    out_ev->action     = static_cast<uint32_t>(rng_val & 1ULL);
}

static int v3_extract_step_events(const void* state_ptr,
                                  AeHudSlotV2* hud, uint32_t* io_hud_count,
                                  AeContactEventV2* contacts, uint32_t* io_contact_count,
                                  AeAudioEventV3*, uint32_t* io_audio_count) {
    const auto* s = static_cast<const NonCombatStateV3*>(state_ptr);
    if (hud && io_hud_count && *io_hud_count >= 1u) {
        std::memset(&hud[0], 0, sizeof(AeHudSlotV2));
        hud[0] = {
            0u, 1u, 16, 16, 120, 24,
            ae_hud_rgba8_pack(255u, 255u, 255u, 255u),
            ae_hud_rgba8_pack(16u, 16u, 24u, 255u),
            static_cast<uint32_t>(s->treasury), 100000u,
            100u, 100u, 0, 0, 0, 0
        };
        *io_hud_count = 1u;
    } else if (io_hud_count) {
        *io_hud_count = 0u;
    }

    // Emit a positive numeric deduction (damage > 0) with ZERO audio events!
    if (contacts && io_contact_count && *io_contact_count >= 1u) {
        std::memset(&contacts[0], 0, sizeof(AeContactEventV2));
        contacts[0].tick        = static_cast<uint32_t>(s->tick);
        contacts[0].attacker_id = 1u;
        contacts[0].defender_id = 2u;
        contacts[0].damage      = static_cast<int32_t>(s->upkeep_deducted);
        *io_contact_count       = 1u;
    } else if (io_contact_count) {
        *io_contact_count = 0u;
    }

    // ZERO contact audio events!
    if (io_audio_count) {
        *io_audio_count = 0u;
    }
    return AE_V3_OK;
}

static int v3_synth_audio(const void*, uint64_t start_sample, uint32_t frames,
                          uint32_t sample_hz, float* out_stereo) {
    if (!out_stereo) return AE_V3_ERR_INVALID_ARG;
    // Pure deterministic gentle ambient sine (~-21 LUFS, peak ~0.12 = -18.4 dBTP, zero DC).
    const double two_pi = 6.28318530717958647692;
    const double freq   = 440.0;
    const double amp    = 0.12;
    for (uint32_t i = 0u; i < frames; ++i) {
        const double t = static_cast<double>(start_sample + i) / static_cast<double>(sample_hz);
        const float v  = static_cast<float>(amp * std::sin(two_pi * freq * t));
        out_stereo[i * 2u]      = v;
        out_stereo[i * 2u + 1u] = v;
    }
    return AE_V3_OK;
}

static int v3_build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) {
    return AE_V3_OK;
}

static int v3_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) std::memset(h, 0, sizeof(*h));
    return AE_V3_OK;
}

static const char* v3_last_error(const void* state_ptr) {
    if (!state_ptr) return "";
    return static_cast<const NonCombatStateV3*>(state_ptr)->last_error;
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
        g_v3.state_bytes          = sizeof(NonCombatStateV3);
        g_v3.state_align          = alignof(NonCombatStateV3);
        g_v3.state_schema_version = kStateSchemaVersion;
        g_v3.max_entities         = 16u;
        g_v3.max_events_per_tick  = 64u;
        g_v3.l3_cell_count        = 1u;
        g_v3.get_spec             = v3_get_spec;
        g_v3.create_v3            = v3_create;
        g_v3.destroy              = v3_destroy;
        g_v3.step_v3              = v3_step;
        g_v3.build_frame          = v3_build_frame;
        g_v3.extract_entities     = v3_extract_entities;
        g_v3.save_state           = v3_save_state;
        g_v3.load_state           = v3_load_state;
        g_v3.check_invariants     = v3_check_invariants;
        g_v3.get_outcome_name     = v3_outcome_name;
        g_v3.get_l3_cell_name     = v3_l3_name;
        g_v3.get_l3_required_mask = v3_l3_mask;
        g_v3.bot_policy           = v3_bot_policy;
        g_v3.generate_fuzz_event  = v3_fuzz_event;
        g_v3.extract_step_events  = v3_extract_step_events;
        g_v3.synth_audio_block    = v3_synth_audio;
        g_v3.render_cpu_frame     = nullptr;
        g_v3.probe_geometry       = nullptr;
        g_v3.get_last_error       = v3_last_error;
        g_inited = true;
    }
    return &g_v3;
}
