// tests/plugins/tactical_board.cpp — Sample Deterministic Game Plugin #2: Tactical Board (8x8 Grid, 60Hz)
// Demonstrates genre-agnosticism: completely different mechanics (grid coordinates, AP, flank crit,
// stun∩cancel, death∩reward) executing through the EXACT SAME AeGameV1 C ABI & `ae` CLI.

#include "ae/abi.h"
#include "ae/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kTickHz = 60;
constexpr uint32_t kSampleHz = 48000;
constexpr uint32_t kSamplesPerTick = kSampleHz / kTickHz;
constexpr uint32_t kRenderW = 160;
constexpr uint32_t kRenderH = 90;

static const char* kL3Names[4] = {
    "strike_x_unit_x_normal",
    "flank_x_unit_x_crit",
    "stun_x_cancel",
    "death_x_reward"
};
constexpr uint64_t kL3RequiredMask = 0x0FULL;

struct BoardState {
    uint64_t seed;
    uint64_t rng;
    uint32_t tick;
    uint32_t phase;
    int32_t  p0_x, p0_y, p0_hp, p0_ap, p0_stun;
    int32_t  p1_x, p1_y, p1_hp, p1_ap, p1_stun;
    uint32_t turn_cooldown;
    uint32_t reward_points;
    uint32_t contact_seq;
    uint32_t audio_seq;
    uint64_t last_l3_mask;
};

static inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t fnv64(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void boardGetSpec(AeGameSpec* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_1;
    out->tick_hz = kTickHz;
    out->sample_hz = kSampleHz;
    out->block_frames = 128;
    out->layout_hash = ae_abi_compute_layout_hash();
    out->default_seed = 20261227ULL;
    out->max_entities = 2;
    out->max_hud_slots = 2;
    out->state_bytes = sizeof(BoardState);
    out->flags = 2u;
    std::strncpy(out->game_id, "tactical_board", sizeof(out->game_id) - 1);
    std::strncpy(out->genre, "tactical_board", sizeof(out->genre) - 1);
    std::strncpy(out->version, "1.0.0", sizeof(out->version) - 1);
    out->render_width = kRenderW;
    out->render_height = kRenderH;
    out->l3_required_cells = 4;
}

int boardCreate(uint64_t seed, void* state_buf, uint32_t state_bytes) {
    if (!state_buf || state_bytes < sizeof(BoardState)) return -1;
    auto* s = static_cast<BoardState*>(state_buf);
    std::memset(s, 0, sizeof(*s));
    s->seed = seed;
    s->rng = seed ^ 0x517CC1B727220A95ULL;
    s->p0_x = 1; s->p0_y = static_cast<int32_t>(splitmix64(s->rng) % 8);
    s->p1_x = 6; s->p1_y = static_cast<int32_t>(splitmix64(s->rng) % 8);
    s->p0_hp = 500; s->p1_hp = 500;
    s->p0_ap = 4; s->p1_ap = 4;
    return 0;
}

void boardDestroy(void* state_buf) { (void)state_buf; }

int boardStep(void* state_buf,
              const AeInputFrame* input,
              AeStateFrame* out_state,
              AeContact* out_contacts, uint32_t* io_contact_count,
              AeAudioEvent* out_audio, uint32_t* io_audio_count,
              AeHudSlot* out_hud, uint32_t* io_hud_count) {
    auto* s = static_cast<BoardState*>(state_buf);
    uint32_t max_c = io_contact_count ? *io_contact_count : 0;
    uint32_t max_a = io_audio_count ? *io_audio_count : 0;
    uint32_t nc = 0, na = 0;
    uint64_t l3 = 0;

    auto emitHit = [&](uint32_t src, uint32_t tgt, int32_t gx, int32_t gy, uint32_t dmg, uint32_t flags) {
        uint64_t cid = (uint64_t(s->tick) << 32) | uint64_t(nc);
        if (out_contacts && nc < max_c) {
            AeContact& c = out_contacts[nc++];
            std::memset(&c, 0, sizeof(c));
            c.id = cid;
            c.tick = s->tick;
            c.source_entity = src;
            c.target_entity = tgt;
            c.point_mm[0] = gx * 1000;
            c.point_mm[2] = gy * 1000;
            c.damage = dmg;
            c.flags = flags;
            ++s->contact_seq;
        }
        if (out_audio && na < max_a) {
            AeAudioEvent& a = out_audio[na++];
            std::memset(&a, 0, sizeof(a));
            a.id = cid;
            a.sample_offset = uint64_t(s->tick) * kSamplesPerTick;
            a.tick = s->tick;
            a.entity = tgt;
            a.cue = AE_CUE_CONTACT;
            a.bus = AE_BUS_EFFECTS;
            a.sound_id = (flags & AE_CONTACT_CRIT) ? 2u : 1u;
            a.gain = 0.45f;
            a.intensity = 0.8f;
            ++s->audio_seq;
        }
    };

    if (s->phase == AE_PHASE_RUNNING) {
        const uint16_t btns = input ? input->buttons : 0;
        const int8_t mx = input ? input->move_x : 0;
        const int8_t mz = input ? input->move_z : 0;

        // Tactical step executes every 4 ticks (15 tactical pulses/sec)
        if ((s->tick % 4) == 0) {
            s->p0_ap = std::min(6, s->p0_ap + 1);
            s->p1_ap = std::min(6, s->p1_ap + 1);

            // Stun cancel interaction (L3 cell 2: stun_x_cancel)
            if (s->p0_stun > 0) {
                if ((btns & AE_BTN_CANCEL) && s->p0_ap >= 1) {
                    s->p0_stun = 0;
                    s->p0_ap -= 1;
                    l3 |= (1ULL << 2);
                } else {
                    --s->p0_stun;
                }
            }

            if (s->p0_stun == 0 && s->p0_ap >= 1) {
                int32_t manhattan = std::abs(s->p1_x - s->p0_x) + std::abs(s->p1_y - s->p0_y);
                if ((btns & AE_BTN_ATTACK1) && manhattan <= 2) {
                    s->p0_ap -= 1;
                    bool flank = (s->p0_y != s->p1_y);
                    uint32_t dmg = flank ? 115u : 78u;
                    uint32_t fl = flank ? AE_CONTACT_CRIT : 0u;
                    l3 |= flank ? (1ULL << 1) : (1ULL << 0);
                    s->p1_hp = std::max(0, s->p1_hp - static_cast<int32_t>(dmg));
                    if (s->p1_hp == 0) {
                        fl |= AE_CONTACT_LETHAL | AE_CONTACT_REWARD_DROP;
                        s->reward_points += 250;
                        l3 |= (1ULL << 3);
                        s->phase = AE_PHASE_P0_WIN;
                    }
                    emitHit(1, 2, s->p1_x, s->p1_y, dmg, fl);
                } else if (mx != 0 || mz != 0) {
                    int32_t dx = (mx > 20) ? 1 : ((mx < -20) ? -1 : 0);
                    int32_t dy = (mz > 20) ? 1 : ((mz < -20) ? -1 : 0);
                    s->p0_x = std::clamp(s->p0_x + dx, 0, 7);
                    s->p0_y = std::clamp(s->p0_y + dy, 0, 7);
                    s->p0_ap -= 1;
                }
            }

            // Red squad deterministic tactical AI
            if (s->phase == AE_PHASE_RUNNING && s->p1_ap >= 1) {
                int32_t dx = s->p0_x - s->p1_x;
                int32_t dy = s->p0_y - s->p1_y;
                int32_t dist = std::abs(dx) + std::abs(dy);
                if (dist <= 2) {
                    s->p1_ap -= 1;
                    uint32_t r = static_cast<uint32_t>(splitmix64(s->rng) % 100u);
                    uint32_t dmg = (r < 35u) ? 105u : 70u;
                    if (r < 25u) s->p0_stun = 1;
                    s->p0_hp = std::max(0, s->p0_hp - static_cast<int32_t>(dmg));
                    uint32_t fl = (s->p0_hp == 0) ? AE_CONTACT_LETHAL : 0u;
                    if (s->p0_hp == 0) s->phase = AE_PHASE_P1_WIN;
                    emitHit(2, 1, s->p0_x, s->p0_y, dmg, fl);
                } else {
                    if (std::abs(dx) >= std::abs(dy)) s->p1_x += (dx > 0 ? 1 : -1);
                    else s->p1_y += (dy > 0 ? 1 : -1);
                    s->p1_ap -= 1;
                }
            }
        }
    }

    s->last_l3_mask = l3;
    ++s->tick;

    if (out_state) {
        std::memset(out_state, 0, sizeof(*out_state));
        out_state->tick = s->tick;
        out_state->phase = s->phase;
        out_state->seed = s->seed;
        out_state->rng_state = s->rng;
        out_state->actor0_pos_um[0] = s->p0_x * 1000000;
        out_state->actor0_pos_um[2] = s->p0_y * 1000000;
        out_state->actor1_pos_um[0] = s->p1_x * 1000000;
        out_state->actor1_pos_um[2] = s->p1_y * 1000000;
        out_state->actor0_hp = s->p0_hp;
        out_state->actor0_max_hp = 500;
        out_state->actor0_stamina = s->p0_ap;
        out_state->actor0_state = s->p0_stun;
        out_state->actor1_hp = s->p1_hp;
        out_state->actor1_max_hp = 500;
        out_state->actor1_stamina = s->p1_ap;
        out_state->actor1_state = s->p1_stun;
        out_state->reward_points = s->reward_points;
        out_state->contact_seq = s->contact_seq;
        out_state->audio_seq = s->audio_seq;
        out_state->hud_count = 2;
        out_state->l3_event_mask = l3;
        out_state->custom_i32[0] = s->p0_x;
        out_state->custom_i32[1] = s->p0_y;
        out_state->custom_i32[2] = s->p1_x;
        out_state->custom_i32[3] = s->p1_y;
        out_state->state_hash_fnv64 = fnv64(s, sizeof(BoardState));
    }

    if (io_contact_count) *io_contact_count = nc;
    if (io_audio_count) *io_audio_count = na;
    if (out_hud && io_hud_count && *io_hud_count >= 2) {
        std::memset(out_hud, 0, sizeof(AeHudSlot) * (*io_hud_count));
        out_hud[0].tick = s->tick; out_hud[0].entity = 1; out_hud[0].hp = static_cast<uint32_t>(s->p0_hp);
        out_hud[0].max_hp = 500; out_hud[0].flags = 1u; out_hud[0].slot_id = 0;
        out_hud[0].rect_xywh[0] = 0.05f; out_hud[0].rect_xywh[1] = 0.04f; out_hud[0].rect_xywh[2] = 0.35f; out_hud[0].rect_xywh[3] = 0.06f;
        out_hud[0].fg_rgba8 = 0xE8F4FFFFu; out_hud[0].bg_rgba8 = 0x102030FFu;

        out_hud[1].tick = s->tick; out_hud[1].entity = 2; out_hud[1].hp = static_cast<uint32_t>(s->p1_hp);
        out_hud[1].max_hp = 500; out_hud[1].flags = 1u; out_hud[1].slot_id = 1;
        out_hud[1].rect_xywh[0] = 0.60f; out_hud[1].rect_xywh[1] = 0.04f; out_hud[1].rect_xywh[2] = 0.35f; out_hud[1].rect_xywh[3] = 0.06f;
        out_hud[1].fg_rgba8 = 0xFFE8E8FFu; out_hud[1].bg_rgba8 = 0x2E1010FFu;
        *io_hud_count = 2;
    }
    return 0;
}

int boardSnapshotSave(const void* state_buf, void* dst, uint32_t* io_bytes) {
    if (!state_buf || !dst || !io_bytes || *io_bytes < sizeof(BoardState)) return -1;
    std::memcpy(dst, state_buf, sizeof(BoardState));
    *io_bytes = sizeof(BoardState);
    return 0;
}

int boardSnapshotLoad(void* state_buf, const void* src, uint32_t bytes) {
    if (!state_buf || !src || bytes != sizeof(BoardState)) return -1;
    std::memcpy(state_buf, src, sizeof(BoardState));
    return 0;
}

int boardCheckInvariants(const void* state_buf,
                         const AeStateFrame* prev,
                         const AeStateFrame* curr,
                         const AeContact* contacts, uint32_t contact_count,
                         char* out_violation_id, uint32_t cap) {
    (void)prev; (void)contacts; (void)contact_count;
    const auto* s = static_cast<const BoardState*>(state_buf);
    auto fail = [&](const char* id) -> int {
        if (out_violation_id && cap > 0) std::snprintf(out_violation_id, cap, "%s", id);
        return 1;
    };
    if (s->p0_x < 0 || s->p0_x > 7 || s->p0_y < 0 || s->p0_y > 7) return fail("L1_BOARD_OOB_P0");
    if (s->p1_x < 0 || s->p1_x > 7 || s->p1_y < 0 || s->p1_y > 7) return fail("L1_BOARD_OOB_P1");
    if (curr->actor0_hp < 0 || curr->actor1_hp < 0) return fail("L1_BOARD_NEG_HP");
    return 0;
}

const char* boardGetL3Name(uint32_t idx) { return (idx < 4) ? kL3Names[idx] : nullptr; }
uint64_t boardGetL3RequiredMask(void) { return kL3RequiredMask; }

void boardGenerateFuzzInput(const void* state_buf, uint64_t rng_state, uint32_t style, AeInputFrame* out) {
    const auto* s = static_cast<const BoardState*>(state_buf);
    std::memset(out, 0, sizeof(*out));
    uint32_t r = static_cast<uint32_t>(rng_state ^ (rng_state >> 32));
    int32_t dx = s->p1_x - s->p0_x;
    int32_t dy = s->p1_y - s->p0_y;
    if (s->p0_stun > 0) { out->buttons = AE_BTN_CANCEL; return; }
    if (style == 0 || style == 1) {
        if (std::abs(dx) + std::abs(dy) <= 2) {
            out->buttons = AE_BTN_ATTACK1;
        } else {
            out->move_x = (dx > 0) ? 100 : ((dx < 0) ? -100 : 0);
            out->move_z = (dy > 0) ? 100 : ((dy < 0) ? -100 : 0);
        }
    } else {
        out->move_x = static_cast<int8_t>((int(r % 3) - 1) * 100);
        out->move_z = static_cast<int8_t>((int((r / 3) % 3) - 1) * 100);
        out->buttons = (r & 1u) ? AE_BTN_ATTACK1 : AE_BTN_CANCEL;
    }
}

void boardBotPolicy(const void* state_buf, uint32_t side, AeInputFrame* out) {
    (void)side;
    const auto* s = static_cast<const BoardState*>(state_buf);
    std::memset(out, 0, sizeof(*out));
    if (s->p0_stun > 0) { out->buttons = AE_BTN_CANCEL; return; }
    int32_t dx = s->p1_x - s->p0_x;
    int32_t dy = s->p1_y - s->p0_y;
    int32_t dist = std::abs(dx) + std::abs(dy);
    if (dist <= 2) {
        // Occasionally reposition to flank depending on seed hash for ~50% win balance
        uint64_t h = (s->seed * 2862933555777941757ULL) ^ uint64_t(s->tick);
        if (s->p0_y == s->p1_y && (h & 3u) == 0u) {
            out->move_z = (s->p0_y < 7) ? 100 : -100;
        } else {
            out->buttons = AE_BTN_ATTACK1;
        }
    } else {
        out->move_x = (dx > 0) ? 100 : ((dx < 0) ? -100 : 0);
        out->move_z = (dy > 0) ? 100 : ((dy < 0) ? -100 : 0);
    }
}

int boardRenderCpuFrame(const void* state_buf, uint32_t width, uint32_t height,
                        uint8_t* out_rgb, float* out_depth, uint16_t* out_id,
                        AeRenderTelemetry* out_tel) {
    const auto* s = static_cast<const BoardState*>(state_buf);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            int gx = static_cast<int>((x * 8) / width);
            int gy = static_cast<int>((y * 8) / height);
            bool dark = ((gx + gy) & 1) == 0;
            uint8_t r = dark ? 42 : 76;
            uint8_t g = dark ? 52 : 88;
            uint8_t b = dark ? 64 : 102;
            uint16_t id = 10;
            float depth = 4.0f;
            if (gx == s->p0_x && gy == s->p0_y) { r = 64; g = 180; b = 240; id = 1; depth = 1.5f; }
            if (gx == s->p1_x && gy == s->p1_y) { r = 230; g = 74; b = 74; id = 2; depth = 1.6f; }
            size_t idx = size_t(y) * width + x;
            out_rgb[idx * 3 + 0] = r;
            out_rgb[idx * 3 + 1] = g;
            out_rgb[idx * 3 + 2] = b;
            if (out_depth) out_depth[idx] = depth;
            if (out_id) out_id[idx] = id;
        }
    }
    if (out_tel) {
        std::memset(out_tel, 0, sizeof(*out_tel));
        out_tel->frame_index = s->tick;
        out_tel->width = width;
        out_tel->height = height;
        out_tel->visible_id_count = 3;
        auto sha = ae::Sha256::bytes(out_rgb, size_t(width) * height * 3);
        std::memcpy(out_tel->frame_sha256, sha.data(), 32);
    }
    return 0;
}

int boardSynthAudioBlock(const void* state_buf, const AeAudioEvent* events, uint32_t event_count,
                         uint32_t tick, float* out_stereo_f32, uint32_t frames) {
    (void)state_buf; (void)events;
    constexpr double kTwoPi = 6.28318530717958647692;
    const uint64_t base_sample = uint64_t(tick) * frames;
    bool hit = (event_count > 0);
    for (uint32_t i = 0; i < frames; ++i) {
        double t = static_cast<double>(base_sample + i) / static_cast<double>(kSampleHz);
        double bed = 0.05 * std::sin(kTwoPi * 261.63 * t) + 0.03 * std::sin(kTwoPi * 392.0 * t);
        double chime = hit ? (0.18 * std::exp(-static_cast<double>(i) / 160.0) * std::sin(kTwoPi * 523.25 * t)) : 0.0;
        out_stereo_f32[i * 2 + 0] = static_cast<float>(bed + chime);
        out_stereo_f32[i * 2 + 1] = static_cast<float>(bed * 0.97 + chime * 1.03);
    }
    return 0;
}

int boardProbeGeometry(const void* state_buf, uint32_t pose_index, AeGeometryProbe* out) {
    (void)state_buf;
    std::memset(out, 0, sizeof(*out));
    out->pose_index = pose_index;
    out->min_area_ratio = 0.98;
    out->max_area_ratio = 1.02;
    out->min_edge_ratio = 0.98;
    out->max_edge_ratio = 1.02;
    return 0;
}

static AeGameV1 g_board_api = {};

} // namespace

extern "C" const AeGameV1* ae_game_v1_entry(void) {
    g_board_api.abi_version = AE_ABI_VERSION_1;
    g_board_api.struct_size = sizeof(AeGameV1);
    g_board_api.layout_hash = ae_abi_compute_layout_hash();
    g_board_api.state_bytes = sizeof(BoardState);
    g_board_api.l3_cell_count = 4;
    g_board_api.get_spec = boardGetSpec;
    g_board_api.create = boardCreate;
    g_board_api.destroy = boardDestroy;
    g_board_api.step = boardStep;
    g_board_api.snapshot_save = boardSnapshotSave;
    g_board_api.snapshot_load = boardSnapshotLoad;
    g_board_api.check_invariants = boardCheckInvariants;
    g_board_api.get_l3_cell_name = boardGetL3Name;
    g_board_api.get_l3_required_mask = boardGetL3RequiredMask;
    g_board_api.generate_fuzz_input = boardGenerateFuzzInput;
    g_board_api.bot_policy = boardBotPolicy;
    g_board_api.render_cpu_frame = boardRenderCpuFrame;
    g_board_api.synth_audio_block = boardSynthAudioBlock;
    g_board_api.probe_geometry = boardProbeGeometry;
    return &g_board_api;
}
