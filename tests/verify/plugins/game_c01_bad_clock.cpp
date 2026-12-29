// tests/verify/plugins/game_c01_bad_clock.cpp — Minimal ABI v3 plugin with an invalid rational clock
// (tick_num=1, tick_den=59, audio_sample_hz=48000 -> 48000/59 is non-integer samples/tick).
// Used by ae_c01_canonical_timeline_test to verify unified CLOCK_INVALID rejection across all paths.

#include "ae/abi_v3.h"

#include <cstdio>
#include <cstring>

namespace {

struct alignas(64) BadClockState {
    uint64_t seed;
    uint64_t tick;
};

static void bad_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 1ULL;
    out->state_bytes          = sizeof(BadClockState);
    out->state_align          = alignof(BadClockState);
    out->state_schema_version = 1u;
    out->max_entities         = 1u;
    out->max_hud_slots        = 1u;
    out->max_events_per_tick  = 4u;
    out->render_width         = 64u;
    out->render_height        = 64u;
    out->l3_required_cells    = 0u;
    out->hash_algorithm       = 1u;
    out->endianness           = 1u;
    out->capability_flags     = AE_CAP_BIT_AUDIO;
    out->coords               = ae_coord_contract_default();
    out->clock.tick_num           = 1u;
    out->clock.tick_den           = 59u;   // 48000 * 1 / 59 is NOT an integer!
    out->clock.audio_sample_hz    = 48000u;
    out->clock.audio_block_frames = 128u;
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "c01_bad_clock_probe");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int bad_create_v3(uint64_t seed,
                         const uint8_t*, uint32_t,
                         const uint8_t*, uint32_t,
                         void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<BadClockState*>(out_state);
    st->seed = seed;
    st->tick = 0u;
    return AE_V3_OK;
}

static void bad_destroy(void*) {}

static int bad_step_v3(void* state,
                       const AeInputEventV3*, uint32_t,
                       const uint8_t*, uint32_t,
                       const AeHostSpeedV3*,
                       AeStepSummaryV3* out_summary,
                       AeCommandResultV3*,
                       uint32_t* io_cmd_result_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<BadClockState*>(state);
    ++st->tick;
    if (io_cmd_result_count) *io_cmd_result_count = 0u;
    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick = st->tick;
    out_summary->state_hash_64 = st->tick ^ st->seed;
    out_summary->exec_state = AE_EXEC_RUNNING;
    return AE_V3_OK;
}

static int bad_save_state(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(BadClockState));
    if (!dst) return AE_V3_OK;
    if (cap < sizeof(BadClockState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(BadClockState));
    return AE_V3_OK;
}

static int bad_extract_entities(const void* state,
                                AeEntityObsHeader* out_header,
                                AeEntityObsRecord*,
                                uint32_t) {
    if (!state || !out_header) return AE_V3_ERR_INVALID_ARG;
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->tick = static_cast<const BadClockState*>(state)->tick;
    return AE_V3_OK;
}

static const char* bad_outcome_name(uint32_t) { return "none"; }

static int bad_load_state(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(BadClockState)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state, src, sizeof(BadClockState));
    return AE_V3_OK;
}

static AeGameV3 g_table{};
static bool g_inited = false;

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_inited) {
        std::memset(&g_table, 0, sizeof(g_table));
        g_table.abi_version          = AE_ABI_VERSION_3;
        g_table.struct_size          = sizeof(AeGameV3);
        g_table.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_table.state_bytes          = sizeof(BadClockState);
        g_table.state_align          = alignof(BadClockState);
        g_table.state_schema_version = 1u;
        g_table.max_entities         = 1u;
        g_table.max_events_per_tick  = 4u;
        g_table.get_spec             = bad_get_spec;
        g_table.create_v3            = bad_create_v3;
        g_table.destroy              = bad_destroy;
        g_table.step_v3              = bad_step_v3;
        g_table.extract_entities     = bad_extract_entities;
        g_table.save_state           = bad_save_state;
        g_table.load_state           = bad_load_state;
        g_table.get_outcome_name     = bad_outcome_name;
        g_inited = true;
    }
    return &g_table;
}
