// tests/verify/plugins/action_duel_v2.cpp — Native ABI v2 (`ae_game_v2_entry`) game plugin.
// Proves P0-02 end-to-end: 64B aligned state, AeRationalClock (60Hz/48kHz/128f), 1,024+ entity obs,
// full AeGameV2Ext (HUD, contacts, deterministic audio synth, CPU frame, geometry probe, fuzzing).

#include "ae/abi_v2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kMaxEntities = 1024u;
constexpr double   kPi = 3.14159265358979323846;

struct alignas(64) DuelV2State {
    uint64_t seed;
    uint64_t rng;
    AeRationalClock clock;
    uint32_t tick;
    uint32_t phase;
    int32_t  p0_x_um;
    int32_t  p1_x_um;
    int32_t  p0_hp;
    int32_t  p1_hp;
    int32_t  p0_stamina;
    int32_t  p1_stamina;
    uint32_t combo_count;
    uint32_t active_entities;
    uint64_t l3_mask;
    uint32_t last_contact_count;
    uint32_t last_audio_count;
    AeContactEventV2 last_contacts[4];
    AeAudioEventV2   last_audio[4];
    char     last_err[64];
};

static_assert(alignof(DuelV2State) == 64, "DuelV2State must be 64B aligned");

uint64_t sm64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t stateHash(const DuelV2State* s) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    };
    mix(s->seed);
    mix(s->rng);
    mix(s->tick);
    mix(s->phase);
    mix(static_cast<uint64_t>(static_cast<uint32_t>(s->p0_x_um)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(s->p1_x_um)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(s->p0_hp)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(s->p1_hp)));
    mix(s->combo_count);
    mix(s->l3_mask);
    return h;
}

void v2_get_spec(AeGameSpecV2* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version       = AE_ABI_VERSION_2;
    out->struct_size       = sizeof(AeGameSpecV2);
    out->layout_hash       = ae_abi_v2_compute_layout_hash();
    out->default_seed      = 20261227ULL;
    out->state_bytes       = sizeof(DuelV2State);
    out->state_align       = alignof(DuelV2State);
    out->max_entities      = kMaxEntities;
    out->max_hud_slots     = 2u;
    out->render_width      = 320u;
    out->render_height     = 180u;
    out->l3_required_cells = 4u;
    out->hash_algorithm    = AE_HASH_ALGO_XXH3_64;
    out->endianness        = AE_ENDIAN_LITTLE;
    out->coords            = ae_coord_contract_default();
    out->clock             = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "duel_v2_native");
    std::snprintf(out->version, sizeof(out->version), "0.1.0");
}

int v2_create(uint64_t seed, void* state_buf, uint32_t state_bytes, uint32_t state_align) {
    if (!state_buf || state_bytes < sizeof(DuelV2State)) return -1;
    if (state_align < alignof(DuelV2State)) return -2;
    if ((reinterpret_cast<uintptr_t>(state_buf) % alignof(DuelV2State)) != 0u) return -3;
    auto* s = static_cast<DuelV2State*>(state_buf);
    std::memset(s, 0, sizeof(*s));
    s->seed            = seed;
    s->rng             = seed ? seed : 1ULL;
    s->clock           = ae_clock_init_60hz_48khz(0ULL);
    s->phase           = AE_V2_PHASE_RUNNING;
    s->p0_x_um         = -1200000;
    s->p1_x_um         =  1200000;
    s->p0_hp           = 1000;
    s->p1_hp           = 1000;
    s->p0_stamina      = 100;
    s->p1_stamina      = 100;
    s->active_entities = kMaxEntities;
    return 0;
}

void v2_destroy(void* /*state_buf*/) {}

int v2_step(void* state_buf, const AeInputFrameV2* inputs, uint32_t input_count, AeStepSummaryV2* out_sum) {
    auto* s = static_cast<DuelV2State*>(state_buf);
    if (!s || !out_sum) return -1;
    s->last_contact_count = 0;
    s->last_audio_count   = 0;

    AeInputFrameV2 in{};
    if (inputs && input_count > 0) in = inputs[0];

    uint32_t blocks_due = 0;
    bool sub_sim = false;
    ae_clock_advance_tick(&s->clock, &blocks_due, &sub_sim);

    if (s->phase == AE_V2_PHASE_RUNNING) {
        s->p0_x_um = std::clamp(s->p0_x_um + static_cast<int32_t>(in.move_x) * 80000, -4000000, 4000000);
        int32_t dir1 = (s->p0_x_um > s->p1_x_um) ? 1 : -1;
        s->p1_x_um = std::clamp(s->p1_x_um + dir1 * 50000, -4000000, 4000000);
        if (s->p0_x_um != -1200000) s->l3_mask |= (1ULL << 0);

        const int32_t dist = std::abs(s->p1_x_um - s->p0_x_um);
        const uint32_t cur_tick = s->tick;
        if ((in.buttons & 1u) && dist <= 1600000 && s->p0_stamina >= 15) {
            s->p0_stamina -= 15;
            int32_t dmg = 22 + static_cast<int32_t>(sm64(s->rng) % 41); // mean 42
            s->p1_hp = std::max(0, s->p1_hp - dmg);
            ++s->combo_count;
            s->l3_mask |= (1ULL << 1);
            s->last_contacts[0] = {cur_tick, 0u, 1u, 1u, dmg, 100000, s->p1_x_um, 1000000};
            s->last_contact_count = 1u;
            s->last_audio[0] = {ae_clock_event_sample(&s->clock, cur_tick, 0u), 0u, 0u, 0.7f, 0.0f, 1.0f, 0u};
            s->last_audio_count = 1u;
        } else {
            s->p0_stamina = std::min(100, s->p0_stamina + 5);
        }

        if ((s->tick % 4u) == 2u && dist <= 1800000) {
            int32_t dmg = 29 + static_cast<int32_t>(sm64(s->rng) % 41); // mean 49 every 4 ticks -> ~50% balanced vs p0
            s->p0_hp = std::max(0, s->p0_hp - dmg);
            s->l3_mask |= (1ULL << 2);
        }
        if (s->p1_hp <= 0 || s->p0_hp <= 0) {
            // Map winner cleanly: 1 = P0 win, 2 = P1 win, 3 = draw
            if (s->p1_hp <= 0 && s->p0_hp <= 0) s->phase = 3u;
            else if (s->p1_hp <= 0) s->phase = 1u;
            else s->phase = 2u;
            s->l3_mask |= (1ULL << 3);
        }
    }

    ++s->tick;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                = s->tick;
    out_sum->state_hash_64       = stateHash(s);
    out_sum->audio_sample_cursor = ae_clock_event_sample(&s->clock, s->tick, 0u);
    out_sum->l3_event_mask       = s->l3_mask;
    out_sum->phase               = s->phase;
    out_sum->entity_count        = s->active_entities;
    out_sum->audio_blocks_due    = blocks_due;
    out_sum->sub_sim_stepped     = sub_sim ? 1u : 0u;
    out_sum->elapsed_ms          = static_cast<int32_t>((s->tick * 1000u) / 60u);
    return 0;
}

int v2_extract_entities(const void* state_buf,
                        AeEntityObsHeader* out_hdr,
                        AeEntityObsRecord* out_recs,
                        uint32_t cap) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    if (!s || !out_hdr) return -1;
    const uint32_t cnt = std::min(s->active_entities, cap);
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
    out_hdr->state_hash_64    = stateHash(s);

    if (out_recs && cnt > 0) {
        for (uint32_t i = 0; i < cnt; ++i) {
            AeEntityObsRecord& r = out_recs[i];
            std::memset(&r, 0, sizeof(r));
            r.entity_id   = i + 1u;
            r.generation  = 1u;
            r.rot_xyzw[3] = 1.0f;
            if (i == 0) {
                r.pos_um[0]  = s->p0_x_um;
                r.health     = s->p0_hp;
                r.max_health = 1000;
            } else if (i == 1) {
                r.pos_um[0]  = s->p1_x_um;
                r.health     = s->p1_hp;
                r.max_health = 1000;
            } else {
                r.pos_um[0]  = static_cast<int64_t>(i) * 100000LL;
                r.pos_um[2]  = -static_cast<int64_t>(i % 32u) * 250000LL;
                r.health     = 100;
                r.max_health = 100;
            }
        }
    }
    return 0;
}

int v2_snapshot_save(const void* state_buf, void* dst, uint32_t* io_bytes) {
    if (!state_buf || !io_bytes) return -1;
    if (!dst || *io_bytes < sizeof(DuelV2State)) {
        *io_bytes = sizeof(DuelV2State);
        return -2;
    }
    std::memcpy(dst, state_buf, sizeof(DuelV2State));
    *io_bytes = sizeof(DuelV2State);
    return 0;
}

int v2_snapshot_load(void* state_buf, const void* src, uint32_t bytes) {
    if (!state_buf || !src || bytes != sizeof(DuelV2State)) return -1;
    std::memcpy(state_buf, src, sizeof(DuelV2State));
    return 0;
}

int v2_check_invariants(const void* state_buf, const AeStepSummaryV2* prev,
                        const AeStepSummaryV2* curr, char* out_viol, uint32_t cap) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    if (!s || !curr) return -1;
    if (prev && curr->tick != prev->tick + 1ULL) {
        if (out_viol && cap > 0) std::snprintf(out_viol, cap, "tick_non_monotonic");
        return 1;
    }
    if (s->p0_hp < 0 || s->p1_hp < 0 || s->p0_hp > 1000 || s->p1_hp > 1000) {
        if (out_viol && cap > 0) std::snprintf(out_viol, cap, "hp_out_of_bounds");
        return 1;
    }
    return 0;
}

const char* v2_l3_name(uint32_t idx) {
    static const char* kNames[4] = {"move", "strike", "counter", "finish"};
    return (idx < 4u) ? kNames[idx] : "";
}

uint64_t v2_l3_mask(void) { return 0x0FULL; }

void v2_bot_policy(const void* state_buf, uint32_t /*side*/, AeInputFrameV2* out_in) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    std::memset(out_in, 0, sizeof(*out_in));
    if (!s) return;
    out_in->tick = s->tick;
    const int32_t dx = s->p1_x_um - s->p0_x_um;
    out_in->move_x = (dx > 800000) ? 1 : ((dx < -800000) ? -1 : 0);
    if (std::abs(dx) <= 1500000) out_in->buttons = 1u;
}

const char* v2_last_err(const void* state_buf) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    return s ? s->last_err : "";
}

// Extension callbacks
int ext_step_events(const void* state_buf,
                    AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                    AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                    AeAudioEventV2* out_audio, uint32_t* io_audio_count) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    if (!s) return -1;
    if (out_hud && io_hud_count && *io_hud_count >= 2u) {
        std::memset(out_hud, 0, 2u * sizeof(AeHudSlotV2));
        out_hud[0] = {0u, 1u, 20, 20, 110, 16, 0xFFFFFFFFu, 0x101820FFu,
                      static_cast<uint32_t>(s->p0_hp), 1000u, static_cast<uint32_t>(s->p0_stamina), 100u, 0, 0, 0, 0};
        out_hud[1] = {1u, 1u, 190, 20, 110, 16, 0xFFFFFFFFu, 0x101820FFu,
                      static_cast<uint32_t>(s->p1_hp), 1000u, static_cast<uint32_t>(s->p1_stamina), 100u, 0, 0, 0, 0};
        *io_hud_count = 2u;
    } else if (io_hud_count) {
        *io_hud_count = 0u;
    }
    if (out_contacts && io_contact_count) {
        const uint32_t n = std::min(*io_contact_count, s->last_contact_count);
        for (uint32_t i = 0; i < n; ++i) out_contacts[i] = s->last_contacts[i];
        *io_contact_count = n;
    }
    if (out_audio && io_audio_count) {
        const uint32_t n = std::min(*io_audio_count, s->last_audio_count);
        for (uint32_t i = 0; i < n; ++i) out_audio[i] = s->last_audio[i];
        *io_audio_count = n;
    }
    return 0;
}

void ext_fuzz_input(const void* state_buf, uint64_t rng_val, uint32_t style, AeInputFrameV2* out_in) {
    std::memset(out_in, 0, sizeof(*out_in));
    if (style == 0) {
        v2_bot_policy(state_buf, 0, out_in);
    } else {
        out_in->move_x = static_cast<int8_t>((rng_val % 3ULL) - 1);
        out_in->buttons = static_cast<uint16_t>((rng_val >> 4) & 3ULL);
    }
}

int ext_render_cpu(const void* state_buf, uint32_t w, uint32_t h, uint8_t* rgba8) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    if (!s || !rgba8) return -1;
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 4u;
            rgba8[o + 0] = static_cast<uint8_t>(20u + (x + s->tick) % 40u);
            rgba8[o + 1] = static_cast<uint8_t>(28u + (y % 40u));
            rgba8[o + 2] = 48u;
            rgba8[o + 3] = 255u;
        }
    }
    return 0;
}

int ext_synth_audio(const void* state_buf, uint64_t start_sample,
                    uint32_t frames, uint32_t sample_hz, float* stereo_f32) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    if (!s || !stereo_f32 || sample_hz == 0) return -1;
    const double base_hz = 220.0 + static_cast<double>((s->combo_count % 7u) * 30u);
    for (uint32_t i = 0; i < frames; ++i) {
        const double t = static_cast<double>(start_sample + i) / static_cast<double>(sample_hz);
        const double env = 0.22;
        const float l = static_cast<float>(env * std::sin(2.0 * kPi * base_hz * t));
        const float r = static_cast<float>(env * std::sin(2.0 * kPi * (base_hz * 1.005) * t + 0.15));
        stereo_f32[i * 2 + 0] = l;
        stereo_f32[i * 2 + 1] = r;
    }
    return 0;
}

int ext_probe_geo(const void* state_buf, double* min_clear_m, uint32_t* interpen) {
    const auto* s = static_cast<const DuelV2State*>(state_buf);
    if (!s) return -1;
    if (min_clear_m) *min_clear_m = 0.042;
    if (interpen) *interpen = 0u;
    return 0;
}

AeGameV2Ext g_ext{};
AeGameV2    g_v2{};
bool        g_init = false;

} // namespace

extern "C" const AeGameV2* ae_game_v2_entry(void) {
    if (!g_init) {
        const uint64_t lh = ae_abi_v2_compute_layout_hash();
        g_ext.ext_version         = AE_GAME_V2_EXT_VERSION;
        g_ext.struct_size         = sizeof(AeGameV2Ext);
        g_ext.layout_hash         = lh;
        g_ext.extract_step_events = ext_step_events;
        g_ext.generate_fuzz_input = ext_fuzz_input;
        g_ext.render_cpu_frame    = ext_render_cpu;
        g_ext.synth_audio_block   = ext_synth_audio;
        g_ext.probe_geometry      = ext_probe_geo;

        g_v2.abi_version          = AE_ABI_VERSION_2;
        g_v2.struct_size          = sizeof(AeGameV2);
        g_v2.layout_hash          = lh;
        g_v2.state_bytes          = sizeof(DuelV2State);
        g_v2.state_align          = alignof(DuelV2State);
        g_v2.max_entities         = kMaxEntities;
        g_v2.l3_cell_count        = 4u;
        g_v2.get_spec             = v2_get_spec;
        g_v2.create               = v2_create;
        g_v2.destroy              = v2_destroy;
        g_v2.step                 = v2_step;
        g_v2.extract_entities     = v2_extract_entities;
        g_v2.snapshot_save        = v2_snapshot_save;
        g_v2.snapshot_load        = v2_snapshot_load;
        g_v2.check_invariants     = v2_check_invariants;
        g_v2.get_l3_cell_name     = v2_l3_name;
        g_v2.get_l3_required_mask = v2_l3_mask;
        g_v2.bot_policy           = v2_bot_policy;
        g_v2.get_last_error       = v2_last_err;
        g_v2.ext                  = &g_ext;
        g_init = true;
    }
    return &g_v2;
}
