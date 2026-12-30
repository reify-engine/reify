// tests/verify/plugins/game_v03_30hz_probe.cpp
// 30Hz / 48kHz (1600 frames/tick) ABI v3 plugin for 30Hz/48kHz audio verification.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

struct alignas(64) Probe30State {
    uint64_t seed;
    uint64_t tick;
    uint32_t cmd_sum;
    uint32_t pad0;
    uint64_t state_hash;
    AeRationalClock clock;
};

static AeRationalClock make30HzClock() noexcept {
    AeRationalClock clk = ae_clock_init_60hz_48khz(0ULL);
    clk.tick_num = 1u;
    clk.tick_den = 30u;
    clk.audio_sample_hz = 48000u;
    clk.audio_block_frames = 128u;
    return clk;
}

static uint64_t hash30(const Probe30State& s) noexcept {
    return ae::core::xxh3_64(&s, offsetof(Probe30State, state_hash), 0x30485A31ULL);
}

static void g30_get_spec(AeGameSpecV3* out_spec) {
    std::memset(out_spec, 0, sizeof(*out_spec));
    out_spec->abi_version          = AE_ABI_VERSION_3;
    out_spec->struct_size          = static_cast<uint32_t>(sizeof(AeGameSpecV3));
    out_spec->layout_hash          = ae_abi_v3_compute_layout_hash();
    out_spec->state_schema_version = 1u;
    out_spec->state_bytes          = static_cast<uint32_t>(sizeof(Probe30State));
    out_spec->state_align          = static_cast<uint32_t>(alignof(Probe30State));
    out_spec->default_seed         = 1ULL;
    out_spec->max_entities         = 8u;
    out_spec->max_hud_slots        = 4u;
    out_spec->max_events_per_tick  = 8u;
    out_spec->render_width         = 128u;
    out_spec->render_height        = 128u;
    out_spec->l3_required_cells    = 1u;
    out_spec->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out_spec->endianness           = AE_ENDIAN_LITTLE;
    out_spec->capability_flags     = 0u;
    out_spec->coords               = ae_coord_contract_default();
    out_spec->clock                = make30HzClock();
    std::snprintf(out_spec->game_id, sizeof(out_spec->game_id), "game_v03_30hz_probe");
    std::snprintf(out_spec->version, sizeof(out_spec->version), "0.3.0");
}

static int g30_create(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<Probe30State*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->seed       = seed;
    s->clock      = make30HzClock();
    s->state_hash = hash30(*s);
    return AE_V3_OK;
}

static void g30_destroy(void*) {}

static int g30_step(void* state,
                    const AeInputEventV3* events, uint32_t event_count,
                    const uint8_t*, uint32_t,
                    const AeHostSpeedV3* host_speed,
                    AeStepSummaryV3* out_summary,
                    AeCommandResultV3* out_cmd, uint32_t* io_cmd) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<Probe30State*>(state);
    uint32_t n = 0u;
    const uint32_t cap = io_cmd ? *io_cmd : 0u;
    for (uint32_t i = 0u; i < event_count; ++i) {
        s->cmd_sum += events[i].action + static_cast<uint32_t>(events[i].v[0]);
        if (out_cmd && n < cap) {
            out_cmd[n].command_id = events[i].command_id;
            out_cmd[n].status     = AE_CMD_ACCEPTED;
            ++n;
        }
    }
    if (io_cmd) *io_cmd = n;
    if (!host_speed || host_speed->speed_num > 0u) ++s->tick;
    s->state_hash = hash30(*s);
    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick          = s->tick;
    out_summary->elapsed_ms    = static_cast<int32_t>((s->tick * 1000ULL) / 30ULL);
    out_summary->state_hash_64 = s->state_hash;
    out_summary->exec_state    = 1u;
    out_summary->entity_count  = 1u;
    return AE_V3_OK;
}

static int g30_build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) {
    return AE_V3_OK;
}

static int g30_extract_entities(const void* state, AeEntityObsHeader* hdr,
                                AeEntityObsRecord*, uint32_t) {
    if (!state || !hdr) return AE_V3_ERR_INVALID_ARG;
    const auto* s = static_cast<const Probe30State*>(state);
    std::memset(hdr, 0, sizeof(*hdr));
    hdr->tick = s->tick;
    hdr->state_hash_64 = s->state_hash;
    return AE_V3_OK;
}

static int g30_synth_audio(const void*, uint64_t, uint32_t frames, uint32_t sample_hz, float* out) {
    if (!out || sample_hz != 48000u) return AE_V3_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < frames * 2u; ++i) {
        out[i] = 0.125f;
    }
    return AE_V3_OK;
}

static int g30_save(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(Probe30State));
    if (!dst || cap < sizeof(Probe30State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state, sizeof(Probe30State));
    return AE_V3_OK;
}

static int g30_load(void* out_state, const uint8_t* src, uint32_t len) {
    if (!src || !out_state || len != sizeof(Probe30State)) return AE_V3_ERR_INVALID_ARG;
    std::memcpy(out_state, src, sizeof(Probe30State));
    return AE_V3_OK;
}

static const char* g30_outcome(uint32_t) { return "running"; }

} // namespace

extern "C" {
#if defined(_WIN32)
#define AE_P30_EXPORT __declspec(dllexport)
#else
#define AE_P30_EXPORT __attribute__((visibility("default")))
#endif

AE_P30_EXPORT const AeGameV3* ae_game_v3_entry(void) {
    static AeGameV3 tbl{};
    static bool inited = false;
    if (!inited) {
        std::memset(&tbl, 0, sizeof(tbl));
        tbl.abi_version          = AE_ABI_VERSION_3;
        tbl.struct_size          = static_cast<uint32_t>(sizeof(AeGameV3));
        tbl.layout_hash          = ae_abi_v3_compute_layout_hash();
        tbl.state_schema_version = 1u;
        tbl.state_bytes          = static_cast<uint32_t>(sizeof(Probe30State));
        tbl.state_align          = static_cast<uint32_t>(alignof(Probe30State));
        tbl.max_entities         = 8u;
        tbl.max_events_per_tick  = 8u;
        tbl.get_spec             = &g30_get_spec;
        tbl.create_v3            = &g30_create;
        tbl.destroy              = &g30_destroy;
        tbl.step_v3              = &g30_step;
        tbl.build_frame          = &g30_build_frame;
        tbl.extract_entities     = &g30_extract_entities;
        tbl.synth_audio_block    = &g30_synth_audio;
        tbl.save_state           = &g30_save;
        tbl.load_state           = &g30_load;
        tbl.get_outcome_name     = &g30_outcome;
        inited = true;
    }
    return &tbl;
}

} // extern "C"
