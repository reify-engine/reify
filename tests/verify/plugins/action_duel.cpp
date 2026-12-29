// tests/plugins/action_duel.cpp — Sample Deterministic Game Plugin #1: Action Duel (60Hz)
// Pure C ABI export (`ae_game_v1_entry`), integer-micrometer determinism, L3 edge interactions,
// CPU reference renderer, 48kHz PCM synth, and compile-time fault injection macros for ae-gate v1 stress testing.

#include "ae/abi.h"
#include "ae/sha256.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kTickHz = 60;
constexpr uint32_t kSampleHz = 48000;
constexpr uint32_t kSamplesPerTick = kSampleHz / kTickHz; // 800
constexpr uint32_t kRenderW = 160;
constexpr uint32_t kRenderH = 90;

static const char* kL3Names[6] = {
    "slash_x_boss_x_normal",
    "slash_x_boss_x_crit",
    "hitstop_x_cancel",
    "death_x_reward",
    "dodge_x_slam_x_evade",
    "stamina_exhaust_x_recover"
};
constexpr uint64_t kL3RequiredMask = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) | (1ULL << 3);

struct DuelState {
    uint64_t seed;
    uint64_t rng;
    uint32_t tick;
    uint32_t phase;
    int32_t  hero_x_um;
    int32_t  boss_x_um;
    int32_t  hero_hp;
    int32_t  boss_hp;
    int32_t  hero_stamina;
    int32_t  boss_stamina;
    uint32_t hero_action;    // 0=idle, 1=slash1, 2=slash2, 3=slash3, 4=dodge
    uint32_t hero_act_tick;
    uint32_t boss_action;    // 0=idle, 1=windup, 2=slam, 3=exposed
    uint32_t boss_act_tick;
    uint32_t hitstop_ticks;
    uint32_t combo_count;
    uint32_t reward_points;
    uint32_t contact_seq;
    uint32_t audio_seq;
    uint32_t hero_invuln;
    uint32_t boss_cooldown;
    uint32_t stamina_exhausted_once;
    uint32_t last_crit_expected;
    uint32_t last_crit_actual;
    uint64_t last_l3_mask;
    uint32_t idle_stall_ticks;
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

void fillHud(const DuelState* s, AeHudSlot* out_hud, uint32_t* io_hud_count) {
    if (!out_hud || !io_hud_count || *io_hud_count < 2) return;
    std::memset(out_hud, 0, sizeof(AeHudSlot) * (*io_hud_count));

    // Slot 0: Hero HP bar
    out_hud[0].tick = s->tick;
    out_hud[0].entity = 1;
    out_hud[0].hp = static_cast<uint32_t>(std::max(0, s->hero_hp));
    out_hud[0].max_hp = 1000;
    out_hud[0].stamina = static_cast<uint32_t>(std::max(0, s->hero_stamina));
    out_hud[0].max_stamina = 100;
    out_hud[0].flags = 1u;
    out_hud[0].slot_id = 0;
    out_hud[0].rect_xywh[0] = 0.04f;
    out_hud[0].rect_xywh[1] = 0.05f;
    out_hud[0].rect_xywh[2] = 0.36f;
    out_hud[0].rect_xywh[3] = 0.06f;
    out_hud[0].fg_rgba8 = 0xF5F5F5FFu;
    out_hud[0].bg_rgba8 = 0x141820FFu;
    out_hud[0].combo = s->combo_count;

    // Slot 1: Boss HP bar
    out_hud[1].tick = s->tick;
    out_hud[1].entity = 2;
    out_hud[1].hp = static_cast<uint32_t>(std::max(0, s->boss_hp));
    out_hud[1].max_hp = 1300;
    out_hud[1].stamina = static_cast<uint32_t>(std::max(0, s->boss_stamina));
    out_hud[1].max_stamina = 100;
    out_hud[1].flags = 1u;
    out_hud[1].slot_id = 1;
#ifdef FAULT_R5B_HUD_OVERLAP
    // Overlaps Slot 0 + fails WCAG 4.5:1 contrast (~1.3:1)
    out_hud[1].rect_xywh[0] = 0.15f;
    out_hud[1].rect_xywh[1] = 0.05f;
    out_hud[1].rect_xywh[2] = 0.38f;
    out_hud[1].rect_xywh[3] = 0.06f;
    out_hud[1].fg_rgba8 = 0x777777FFu;
    out_hud[1].bg_rgba8 = 0x666666FFu;
#else
    out_hud[1].rect_xywh[0] = 0.58f;
    out_hud[1].rect_xywh[1] = 0.05f;
    out_hud[1].rect_xywh[2] = 0.38f;
    out_hud[1].rect_xywh[3] = 0.06f;
    out_hud[1].fg_rgba8 = 0xFFE6C8FFu;
    out_hud[1].bg_rgba8 = 0x1C1418FFu;
#endif
    out_hud[1].combo = 0;
    *io_hud_count = 2;
}

void duelGetSpec(AeGameSpec* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_1;
    out->tick_hz = kTickHz;
    out->sample_hz = kSampleHz;
    out->block_frames = 128;
    out->layout_hash = ae_abi_compute_layout_hash();
    out->default_seed = 20261227ULL;
    out->max_entities = 2;
    out->max_hud_slots = 2;
    out->state_bytes = sizeof(DuelState);
    out->flags = 1u;
    std::strncpy(out->game_id, "action_duel", sizeof(out->game_id) - 1);
    std::strncpy(out->genre, "action_duel", sizeof(out->genre) - 1);
    std::strncpy(out->version, "1.0.0", sizeof(out->version) - 1);
    out->render_width = kRenderW;
    out->render_height = kRenderH;
    out->l3_required_cells = 4;
}

int duelCreate(uint64_t seed, void* state_buf, uint32_t state_bytes) {
    if (!state_buf || state_bytes < sizeof(DuelState)) return -1;
    auto* s = static_cast<DuelState*>(state_buf);
    std::memset(s, 0, sizeof(*s));
    s->seed = seed;
    s->rng = seed ^ 0xA5A55A5A12345678ULL;
    s->hero_x_um = -1500000; // -1.5m
    s->boss_x_um =  1500000; // +1.5m
    s->hero_hp = 1000;
    s->boss_hp = 1300;
    s->hero_stamina = 100;
    s->boss_stamina = 100;
    s->boss_cooldown = 2 + static_cast<uint32_t>(splitmix64(s->rng) % 6);
    return 0;
}

void duelDestroy(void* state_buf) {
    (void)state_buf;
}

int duelStep(void* state_buf,
             const AeInputFrame* input,
             AeStateFrame* out_state,
             AeContact* out_contacts, uint32_t* io_contact_count,
             AeAudioEvent* out_audio, uint32_t* io_audio_count,
             AeHudSlot* out_hud, uint32_t* io_hud_count) {
    auto* s = static_cast<DuelState*>(state_buf);
    uint32_t max_c = io_contact_count ? *io_contact_count : 0;
    uint32_t max_a = io_audio_count ? *io_audio_count : 0;
    uint32_t nc = 0, na = 0;
    uint64_t l3 = 0;
    s->last_crit_expected = 0;
    s->last_crit_actual = 0;

    auto emitContact = [&](uint32_t src, uint32_t tgt, uint16_t act, uint16_t hit_idx,
                           int32_t px_mm, uint32_t dmg, uint32_t hs, uint32_t flags) {
        uint64_t cid = (uint64_t(s->tick) << 32) | uint64_t(nc);
        if (out_contacts && nc < max_c) {
            AeContact& c = out_contacts[nc];
            std::memset(&c, 0, sizeof(c));
            c.id = cid;
            c.tick = s->tick;
            c.source_entity = src;
            c.target_entity = tgt;
            c.action_id = act;
            c.hit_index = hit_idx;
            c.point_mm[0] = px_mm;
            c.point_mm[1] = 1100;
            c.point_mm[2] = 0;
            c.damage = dmg;
            c.hitstop_ticks = hs;
            c.flags = flags;
            ++nc;
            ++s->contact_seq;
        }
        if (dmg > 0 && out_audio && na < max_a) {
            AeAudioEvent& a = out_audio[na];
            std::memset(&a, 0, sizeof(a));
            a.id = cid;
#ifdef FAULT_R3_AUDIO_DRIFT
            a.sample_offset = uint64_t(s->tick) * kSamplesPerTick + 128u;
#else
            a.sample_offset = uint64_t(s->tick) * kSamplesPerTick;
#endif
            a.tick = s->tick;
            a.entity = tgt;
            a.cue = AE_CUE_CONTACT;
            a.bus = AE_BUS_EFFECTS;
            a.sound_id = (flags & AE_CONTACT_CRIT) ? 2u : 1u;
            a.world_pos[0] = static_cast<float>(px_mm) * 0.001f;
            a.world_pos[1] = 1.1f;
            a.gain = (flags & AE_CONTACT_CRIT) ? 0.55f : 0.42f;
            a.intensity = (flags & AE_CONTACT_CRIT) ? 1.0f : 0.7f;
            ++na;
            ++s->audio_seq;
        }
    };

    if (s->phase == AE_PHASE_RUNNING) {
        const uint16_t btns = input ? input->buttons : 0;
        const int8_t mx = input ? input->move_x : 0;

        // Check hitstop cancel (L3 cell 2: hitstop_x_cancel)
        if (s->hitstop_ticks > 0) {
#ifndef FAULT_R1B_L3_DISABLE
            if ((btns & (AE_BTN_DODGE | AE_BTN_CANCEL)) && s->hero_stamina >= 15) {
                s->hitstop_ticks = 0;
                s->hero_action = 4;
                s->hero_act_tick = 0;
                s->hero_invuln = 8;
                s->hero_stamina -= 15;
                l3 |= (1ULL << 2); // hitstop_x_cancel
            } else {
                --s->hitstop_ticks;
            }
#else
            --s->hitstop_ticks;
#endif
        }

        if (s->hitstop_ticks == 0) {
            if (s->hero_invuln > 0) --s->hero_invuln;

            // Movement (micrometers per tick)
            if (s->hero_action == 0) {
                int32_t step_um = static_cast<int32_t>(mx) * 1400;
                s->hero_x_um = std::clamp(s->hero_x_um + step_um, -5000000, 5000000);
                // Regen stamina
                if (s->hero_stamina < 100) {
                    s->hero_stamina = std::min(100, s->hero_stamina + 3);
                    if (s->stamina_exhausted_once && s->hero_stamina >= 40) {
                        l3 |= (1ULL << 5); // stamina_exhaust_x_recover
                        s->stamina_exhausted_once = 0;
                    }
                }
            }

            // Hero action transitions
            if (s->hero_action == 0) {
                if ((btns & AE_BTN_DODGE) && s->hero_stamina >= 20) {
                    s->hero_action = 4;
                    s->hero_act_tick = 0;
                    s->hero_invuln = 10;
                    s->hero_stamina -= 20;
                    if (s->hero_stamina < 15) s->stamina_exhausted_once = 1;
                } else if ((btns & AE_BTN_ATTACK1) && s->hero_stamina >= 12) {
                    s->hero_action = (s->combo_count % 3) + 1;
                    s->hero_act_tick = 0;
                    s->hero_stamina -= 12;
                    if (s->hero_stamina < 15) s->stamina_exhausted_once = 1;
                }
            } else {
                ++s->hero_act_tick;
                if (s->hero_action == 4) {
                    // Dodge dash
                    int32_t dir = (mx < 0) ? -1 : 1;
                    s->hero_x_um = std::clamp(s->hero_x_um + dir * 240000, -5000000, 5000000);
                    if (s->hero_act_tick >= 8) { s->hero_action = 0; s->hero_act_tick = 0; }
                } else {
                    // Slash 1..3 active on tick 4
                    if (s->hero_act_tick == 4) {
                        int32_t dist_um = std::abs(s->boss_x_um - s->hero_x_um);
                        if (dist_um <= 2200000) {
                            static constexpr uint32_t kBaseDmg[3] = {110, 130, 160};
                            uint32_t hit_idx = s->hero_action - 1;
                            uint32_t base = kBaseDmg[hit_idx];
                            bool exposed = (s->boss_action == 3);
                            bool crit = exposed || (hit_idx == 2);
                            uint32_t pct = exposed ? 125u : 100u;
                            uint32_t expected_dmg = crit ? ((base * pct) / 100u) * 2u : (base * pct) / 100u;
#ifdef FAULT_R1_CRIT
                            uint32_t dmg = (base * pct) / 100u; // Missing 2x crit multiplier!
#else
                            uint32_t dmg = expected_dmg;
#endif
                            if (crit) {
                                s->last_crit_expected = expected_dmg;
                                s->last_crit_actual = dmg;
                                l3 |= (1ULL << 1); // slash_x_boss_x_crit
                            } else {
                                l3 |= (1ULL << 0); // slash_x_boss_x_normal
                            }
                            uint32_t flags = (crit ? AE_CONTACT_CRIT : 0u) | (exposed ? AE_CONTACT_EXPOSED : 0u);
                            s->boss_hp = std::max(0, s->boss_hp - static_cast<int32_t>(dmg));
                            s->boss_x_um = std::clamp(s->boss_x_um + 180000, -5000000, 5000000);
                            s->combo_count = (s->combo_count + 1) % 99;
                            s->hitstop_ticks = 4;
                            if (s->boss_hp == 0) {
                                flags |= AE_CONTACT_LETHAL;
#ifndef FAULT_R1B_L3_DISABLE
                                flags |= AE_CONTACT_REWARD_DROP;
                                s->reward_points += 500;
                                l3 |= (1ULL << 3); // death_x_reward
#endif
                                s->phase = AE_PHASE_P0_WIN;
                            }
                            emitContact(1, 2, static_cast<uint16_t>(s->hero_action), static_cast<uint16_t>(hit_idx),
                                        (s->hero_x_um + s->boss_x_um) / 2000, dmg, 4, flags);
                        }
                    }
                    if (s->hero_act_tick >= 10) { s->hero_action = 0; s->hero_act_tick = 0; }
                }
            }

            // Boss deterministic AI
            if (s->phase == AE_PHASE_RUNNING) {
                int32_t diff = s->hero_x_um - s->boss_x_um;
                int32_t dist = std::abs(diff);
                if (s->boss_action == 0) {
                    if (dist > 1600000) {
                        s->boss_x_um += (diff > 0 ? 110000 : -110000);
                    } else if (s->boss_cooldown == 0) {
                        s->boss_action = 1; // windup
                        s->boss_act_tick = 0;
                    }
                    if (s->boss_cooldown > 0) --s->boss_cooldown;
                } else if (s->boss_action == 1) {
                    ++s->boss_act_tick;
                    if (s->boss_act_tick >= 5) {
                        s->boss_action = 2; // slam active
                        s->boss_act_tick = 0;
                    }
                } else if (s->boss_action == 2) {
                    ++s->boss_act_tick;
                    if (s->boss_act_tick == 1 && dist <= 2600000) {
                        if (s->hero_invuln > 0) {
                            l3 |= (1ULL << 4); // dodge_x_slam_x_evade
                        } else {
                            uint32_t bdmg = 275u + static_cast<uint32_t>(splitmix64(s->rng) % 135u);
                            s->hero_hp = std::max(0, s->hero_hp - static_cast<int32_t>(bdmg));
                            uint32_t fl = (s->hero_hp == 0) ? AE_CONTACT_LETHAL : 0u;
                            if (s->hero_hp == 0) s->phase = AE_PHASE_P1_WIN;
                            emitContact(2, 1, 10, 0, s->hero_x_um / 1000, bdmg, 2, fl);
                        }
                    }
                    if (s->boss_act_tick >= 3) {
                        s->boss_action = 3; // exposed recovery
                        s->boss_act_tick = 0;
                    }
                } else if (s->boss_action == 3) {
                    ++s->boss_act_tick;
                    if (s->boss_act_tick >= 5) {
                        s->boss_action = 0;
                        s->boss_act_tick = 0;
                        s->boss_cooldown = 2 + static_cast<uint32_t>(splitmix64(s->rng) % 6u);
                    }
                }
            }
        }

#ifdef FAULT_R6_DEADLOCK
        // Simulate permanent stalemate / deadlock (both actors stall outside strike range -> AE_PHASE_DEADLOCK)
        if (s->phase == AE_PHASE_RUNNING) {
            s->hero_invuln = 2;
            if (s->tick >= 250) s->phase = AE_PHASE_DEADLOCK;
        }
#endif
    }

    s->last_l3_mask = l3;
    ++s->tick;

    if (out_state) {
        std::memset(out_state, 0, sizeof(*out_state));
        out_state->tick = s->tick;
        out_state->phase = s->phase;
        out_state->seed = s->seed;
        out_state->rng_state = s->rng;
        out_state->actor0_pos_um[0] = s->hero_x_um;
        out_state->actor1_pos_um[0] = s->boss_x_um;
        out_state->actor0_hp = s->hero_hp;
        out_state->actor0_max_hp = 1000;
        out_state->actor0_stamina = s->hero_stamina;
        out_state->actor0_state = static_cast<int32_t>(s->hero_action);
        out_state->actor1_hp = s->boss_hp;
        out_state->actor1_max_hp = 1300;
        out_state->actor1_stamina = s->boss_stamina;
        out_state->actor1_state = static_cast<int32_t>(s->boss_action);
        out_state->hitstop_ticks = s->hitstop_ticks;
        out_state->combo_count = s->combo_count;
        out_state->reward_points = s->reward_points;
        out_state->contact_seq = s->contact_seq;
        out_state->audio_seq = s->audio_seq;
        out_state->hud_count = 2;
        out_state->l3_event_mask = l3;
        out_state->state_hash_fnv64 = fnv64(s, sizeof(DuelState));
    }

    if (io_contact_count) *io_contact_count = nc;
    if (io_audio_count) *io_audio_count = na;
    fillHud(s, out_hud, io_hud_count);
    return 0;
}

int duelSnapshotSave(const void* state_buf, void* dst, uint32_t* io_bytes) {
    if (!state_buf || !dst || !io_bytes || *io_bytes < sizeof(DuelState)) return -1;
    std::memcpy(dst, state_buf, sizeof(DuelState));
    *io_bytes = sizeof(DuelState);
    return 0;
}

int duelSnapshotLoad(void* state_buf, const void* src, uint32_t bytes) {
    if (!state_buf || !src || bytes != sizeof(DuelState)) return -1;
    std::memcpy(state_buf, src, sizeof(DuelState));
    return 0;
}

int duelCheckInvariants(const void* state_buf,
                        const AeStateFrame* prev,
                        const AeStateFrame* curr,
                        const AeContact* contacts, uint32_t contact_count,
                        char* out_violation_id, uint32_t cap) {
    const auto* s = static_cast<const DuelState*>(state_buf);
    auto fail = [&](const char* id) -> int {
        if (out_violation_id && cap > 0) std::snprintf(out_violation_id, cap, "%s", id);
        return 1;
    };
    if (curr->actor0_hp < 0 || curr->actor0_hp > curr->actor0_max_hp) return fail("L1_HERO_HP_BOUNDS");
    if (curr->actor1_hp < 0 || curr->actor1_hp > curr->actor1_max_hp) return fail("L1_BOSS_HP_BOUNDS");
    if (curr->actor0_stamina < 0 || curr->actor0_stamina > 100) return fail("L1_STAMINA_BOUNDS");
    if (prev && curr->tick != prev->tick + 1) return fail("L1_TICK_MONOTONIC");

    // Verify crit damage formula directly from contacts (W2B M1 analog)
    static constexpr uint32_t kBaseDmg[3] = {110, 130, 160};
    for (uint32_t i = 0; i < contact_count; ++i) {
        const AeContact& c = contacts[i];
        if (c.source_entity == 1 && c.target_entity == 2 && (c.flags & AE_CONTACT_CRIT)) {
            uint32_t base = (c.hit_index < 3) ? kBaseDmg[c.hit_index] : 110u;
            uint32_t pct = (c.flags & AE_CONTACT_EXPOSED) ? 125u : 100u;
            uint32_t expected = ((base * pct) / 100u) * 2u;
            if (c.damage != expected) {
                return fail("L1_CRIT_DAMAGE_FORMULA");
            }
        }
    }
    if (s->last_crit_expected > 0 && s->last_crit_actual != s->last_crit_expected) {
        return fail("L1_CRIT_DAMAGE_FORMULA");
    }
    return 0;
}

const char* duelGetL3Name(uint32_t idx) {
    return (idx < 6) ? kL3Names[idx] : nullptr;
}

uint64_t duelGetL3RequiredMask(void) {
    return kL3RequiredMask;
}

void duelGenerateFuzzInput(const void* state_buf, uint64_t rng_state, uint32_t style, AeInputFrame* out) {
    const auto* s = static_cast<const DuelState*>(state_buf);
    std::memset(out, 0, sizeof(*out));
    int32_t diff = s->boss_x_um - s->hero_x_um;
    int8_t toward = (diff > 0) ? 120 : -120;
    uint32_t r = static_cast<uint32_t>(rng_state ^ (rng_state >> 32));

    if (style == 0) {
        out->move_x = (std::abs(diff) > 1500000) ? toward : 0;
        if (s->hitstop_ticks > 0 && (r % 3 == 0)) out->buttons = AE_BTN_DODGE | AE_BTN_CANCEL;
        else if (r % 2 == 0) out->buttons = AE_BTN_ATTACK1;
        else if (r % 5 == 0) out->buttons = AE_BTN_DODGE;
    } else if (style == 1) {
        out->move_x = toward;
        out->buttons = (s->boss_action == 1) ? AE_BTN_DODGE : AE_BTN_ATTACK1;
    } else if (style == 2) {
        out->move_x = static_cast<int8_t>((int(r % 255) - 127));
        out->buttons = static_cast<uint16_t>(r & 0x3Fu);
    } else {
        out->move_x = (std::abs(diff) > 1400000) ? toward : static_cast<int8_t>(-toward / 2);
        if (s->hitstop_ticks > 0) out->buttons = AE_BTN_CANCEL | AE_BTN_DODGE;
        else out->buttons = (r & 1u) ? AE_BTN_ATTACK1 : AE_BTN_DODGE;
    }
}

void duelBotPolicy(const void* state_buf, uint32_t side, AeInputFrame* out) {
    (void)side;
    const auto* s = static_cast<const DuelState*>(state_buf);
    std::memset(out, 0, sizeof(*out));
#ifdef FAULT_R6_DEADLOCK
    // Broken policy: stands still and never attacks/dodges -> 0% win rate + deadlock
    out->move_x = (s->hero_x_um > -4500000) ? -120 : 0;
    out->buttons = 0;
    return;
#endif
    int32_t diff = s->boss_x_um - s->hero_x_um;
    int32_t dist = std::abs(diff);
    int8_t toward = (diff > 0) ? 120 : -120;

    // Seed-dependent skill timing gives ~45-55% fair win rate across 1,000 seeds
    uint64_t h = (s->seed * 6364136223846793005ULL) ^ (uint64_t(s->tick) * 1442695040888963407ULL);
    bool dodge_boss = (s->boss_action == 1 && s->boss_act_tick >= 3 && ((h >> 8) % 100) < 38);

    if (s->hitstop_ticks > 0 && ((h >> 16) % 4 == 0)) {
        out->buttons = AE_BTN_CANCEL | AE_BTN_DODGE;
        out->move_x = -toward;
    } else if (dodge_boss && s->hero_stamina >= 20) {
        out->buttons = AE_BTN_DODGE;
        out->move_x = -toward;
    } else if (dist > 1700000) {
        out->move_x = toward;
    } else {
        out->move_x = 0;
        if (s->hero_stamina >= 12) out->buttons = AE_BTN_ATTACK1;
    }
}

static std::atomic<uint32_t> g_render_call_counter{0};

int duelRenderCpuFrame(const void* state_buf,
                       uint32_t width, uint32_t height,
                       uint8_t* out_rgb, float* out_depth, uint16_t* out_id,
                       AeRenderTelemetry* out_tel) {
    const auto* s = static_cast<const DuelState*>(state_buf);
    uint32_t call_seq = g_render_call_counter.fetch_add(1, std::memory_order_relaxed);
    (void)call_seq;

    auto worldToPx = [&](int32_t x_um) -> int32_t {
        double norm = (static_cast<double>(x_um) + 5000000.0) / 10000000.0;
        return static_cast<int32_t>(std::clamp(norm, 0.05, 0.95) * static_cast<double>(width));
    };
    const int32_t hx = worldToPx(s->hero_x_um);
    const int32_t bx = worldToPx(s->boss_x_um);
    const int32_t floor_y = static_cast<int32_t>(height * 72 / 100);

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            size_t idx = size_t(y) * width + x;
            uint8_t r = 0, g = 0, b = 0;
            float depth = 10.0f;
            uint16_t id = 0;

            if (static_cast<int32_t>(y) < floor_y) {
                // Twilight sky gradient
                r = static_cast<uint8_t>(26 + (y * 38) / height);
                g = static_cast<uint8_t>(34 + (y * 42) / height);
                b = static_cast<uint8_t>(58 + (y * 60) / height);
                id = 0;
                depth = 10.0f;
            } else {
                // Wet stone arena floor
                int checker = (((x / 10) + (y / 8)) & 1) ? 14 : 0;
                r = static_cast<uint8_t>(48 + checker);
                g = static_cast<uint8_t>(52 + checker);
                b = static_cast<uint8_t>(62 + checker);
                id = 10;
                depth = 5.0f;
            }

            // Hero silhouette (ID 1)
            if (std::abs(static_cast<int32_t>(x) - hx) <= 7 &&
                static_cast<int32_t>(y) >= floor_y - 26 && static_cast<int32_t>(y) < floor_y) {
                r = 72; g = 188; b = 232;
                id = 1;
                depth = 2.0f;
            }
            // Boss silhouette (ID 2)
            if (std::abs(static_cast<int32_t>(x) - bx) <= 12 &&
                static_cast<int32_t>(y) >= floor_y - 36 && static_cast<int32_t>(y) < floor_y) {
                r = 214; g = 68; b = 58;
                id = 2;
                depth = 2.1f;
            }
            // Weapon trail highlight (ID 3)
            if (s->hero_action >= 1 && s->hero_action <= 3 &&
                static_cast<int32_t>(x) >= hx + 6 && static_cast<int32_t>(x) <= hx + 22 &&
                static_cast<int32_t>(y) >= floor_y - 20 && static_cast<int32_t>(y) <= floor_y - 12) {
                r = 242; g = 218; b = 128;
                id = 3;
                depth = 1.8f;
            }

#ifdef FAULT_R4A_RGB_COLLAPSE
            // W2B M4 exact analog: nan_pixels=0, not pure black/white, but massive fixed-composition RGB corruption!
            r = static_cast<uint8_t>((r > 40) ? (255 - r) / 4 : 180);
            g = static_cast<uint8_t>(g / 5);
            b = static_cast<uint8_t>((b + 140) & 0xFFu);
#endif
#ifdef FAULT_R4B_REPEAT_NONDET
            // Repeat-render non-determinism: same state yields different RGB bytes on subsequent render calls!
            if ((call_seq & 1u) == 1u) {
                r = static_cast<uint8_t>((r + 17) & 0xFFu);
            }
#endif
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
        out_tel->nan_pixels = 0;
        out_tel->inf_pixels = 0;
        out_tel->visible_id_count = 4;
        auto sha = ae::Sha256::bytes(out_rgb, size_t(width) * height * 3);
        std::memcpy(out_tel->frame_sha256, sha.data(), 32);
    }
    return 0;
}

int duelSynthAudioBlock(const void* state_buf,
                        const AeAudioEvent* events, uint32_t event_count,
                        uint32_t tick,
                        float* out_stereo_f32, uint32_t frames) {
    (void)state_buf;
    constexpr double kTwoPi = 6.28318530717958647692;
    const uint64_t base_sample = uint64_t(tick) * frames;

    bool has_contact = false;
    float contact_gain = 0.0f;
    for (uint32_t e = 0; e < event_count; ++e) {
        if (events[e].cue == AE_CUE_CONTACT) {
            has_contact = true;
            contact_gain = std::max(contact_gain, events[e].gain);
        }
    }

    for (uint32_t i = 0; i < frames; ++i) {
        double t = static_cast<double>(base_sample + i) / static_cast<double>(kSampleHz);
        // Zero-DC continuous ambient wind bed (~ -24 LUFS) + contact impact transient
        double bed = 0.055 * std::sin(kTwoPi * 220.0 * t) + 0.035 * std::sin(kTwoPi * 330.0 * t);
        double hit = 0.0;
        if (has_contact) {
            double env = std::exp(-static_cast<double>(i) / 180.0);
            hit = static_cast<double>(contact_gain) * 0.45 * env *
                  (std::sin(kTwoPi * 165.0 * t) + 0.5 * std::sin(kTwoPi * 880.0 * t));
        }
        double L = bed + hit;
        double R = bed * 0.96 + hit * 1.02;
#ifdef FAULT_R5A_AUDIO_CLIP
        // Pre-write gain blowup -> causes |s| >= 1.0 pre-write clips & post-write WAV saturation!
        L *= 18.0;
        R *= 18.0;
#endif
        out_stereo_f32[i * 2 + 0] = static_cast<float>(L);
        out_stereo_f32[i * 2 + 1] = static_cast<float>(R);
    }
    return 0;
}

int duelProbeGeometry(const void* state_buf, uint32_t pose_index, AeGeometryProbe* out) {
    (void)state_buf;
    std::memset(out, 0, sizeof(*out));
    out->pose_index = pose_index;
    out->min_area_ratio = 0.92;
    out->max_area_ratio = 1.08;
    out->min_edge_ratio = 0.94;
    out->max_edge_ratio = 1.06;
#ifdef FAULT_R2_SOCKET
    out->max_penetration_mm = 92.5; // Exceeds 20mm socket penetration budget
    out->self_intersections = 3;
#else
    out->max_penetration_mm = 0.0;
#endif
#ifdef FAULT_R3_AUDIO_DRIFT
    out->ik_foot_slide_um = 420.0; // Exceeds IK foot slide budget
    out->cancel_continuity_um = 310.0;
#else
    out->ik_foot_slide_um = 0.0;
    out->cancel_continuity_um = 0.0;
#endif
    return 0;
}

static AeGameV1 g_duel_api = {};

} // namespace

extern "C" const AeGameV1* ae_game_v1_entry(void) {
    g_duel_api.abi_version = AE_ABI_VERSION_1;
    g_duel_api.struct_size = sizeof(AeGameV1);
    g_duel_api.layout_hash = ae_abi_compute_layout_hash();
    g_duel_api.state_bytes = sizeof(DuelState);
    g_duel_api.l3_cell_count = 6;
    g_duel_api.get_spec = duelGetSpec;
    g_duel_api.create = duelCreate;
    g_duel_api.destroy = duelDestroy;
    g_duel_api.step = duelStep;
    g_duel_api.snapshot_save = duelSnapshotSave;
    g_duel_api.snapshot_load = duelSnapshotLoad;
    g_duel_api.check_invariants = duelCheckInvariants;
    g_duel_api.get_l3_cell_name = duelGetL3Name;
    g_duel_api.get_l3_required_mask = duelGetL3RequiredMask;
    g_duel_api.generate_fuzz_input = duelGenerateFuzzInput;
    g_duel_api.bot_policy = duelBotPolicy;
    g_duel_api.render_cpu_frame = duelRenderCpuFrame;
    g_duel_api.synth_audio_block = duelSynthAudioBlock;
    g_duel_api.probe_geometry = duelProbeGeometry;
    return &g_duel_api;
}
