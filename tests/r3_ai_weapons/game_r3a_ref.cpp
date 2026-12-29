// tests/r3_ai_weapons/game_r3a_ref.cpp — Native ABI v3 Test Plugin for Track R3-A AI Weapons.
// Compiled into three distinct plugins:
//   1. libgame_r3a_ref.so        (clean reference + config-driven capability/defect modes for 300/100 audit)
//   2. libgame_r3a_mutated.so    (-DR3A_MUTATE_TICK17_ENT42=1: simultaneous tick 17 entity #42 pos/audio/pixel mutation)
//   3. libgame_r3a_buggy_fuzz.so (-DR3A_FUZZ_BUG_COMBO=1: 4-step combo invariant violation reachable in 100-300 ticks)

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kSchemaV1         = 1u;
constexpr uint32_t kSchemaV2         = 2u;
constexpr uint32_t kMagicV1          = 0x52335331u; // "R3S1"
constexpr uint32_t kMagicV2          = 0x52335332u; // "R3S2"
constexpr uint32_t kNumEntities      = 64u;
constexpr uint32_t kMaxEventsPerTick = 32u;
constexpr uint32_t kRenderW          = 160u;
constexpr uint32_t kRenderH          = 90u;
constexpr uint64_t kHashSeed         = 0x5233415245465633ULL;

// Config wire protocol: [0xD3, mode, arg0, arg1, arg2, arg3, arg4, arg5]
constexpr uint8_t kCfgMagic = 0xD3u;

enum DefectMode : uint8_t {
    kModeNormal            = 0u,
    kModeLogicRegression   = 1u,
    kModeInputDelay1Tick   = 2u,
    kModeEntityCoordDrift  = 3u,
    kModeNondetLeak        = 4u,
    kModeCmdRejectDefect   = 5u,
    kModeAudioDefect       = 6u,
    kModeHudDefect         = 7u,
    kModeMigrateDrift      = 8u,
    kModeInvariantExecSnap = 9u,
};

// Static atomic counter ONLY touched when config explicitly selects kModeNondetLeak (Defect Category 4).
std::atomic<uint64_t> g_nondet_leak_counter{1u};

struct alignas(8) LegacySaveV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  counter;
    uint64_t rng;
    uint64_t checksum;
};

struct alignas(64) EntitySim {
    uint32_t id;
    uint32_t state_code;
    int64_t  pos_um[3];
    int32_t  vel_mm_s[3];
    int32_t  health;
    int32_t  max_health;
    uint32_t status_bits;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(EntitySim) == 64, "EntitySim must be 64B with zero implicit padding");

struct alignas(64) R3AState {
    uint32_t magic;
    uint32_t schema_version;
    uint32_t exec_state;
    uint32_t outcome_id;
    uint64_t seed;
    uint64_t rng;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint64_t tick;          // 0-based last stepped tick index (0 after first step, 17 after tick 17)
    uint64_t steps_done;    // 1 after first step
    uint64_t l3_mask;
    int64_t  counter;
    uint64_t last_cause_event_id;
    uint32_t last_audio_cue;
    uint32_t last_contact_damage;
    uint32_t combo_stage;
    uint32_t combo_armed_ticks;
    uint32_t speed_num;
    uint32_t speed_den;
    uint32_t paused_cmds;
    uint32_t has_delayed_ev;
    AeInputEventV3 delayed_ev;
    uint8_t  cfg_mode;
    uint8_t  cfg_args[6];
    uint8_t  audio_mutated_flag;
    AeRationalClock clock;
    uint64_t _align_ent[2];
    EntitySim entities[kNumEntities];
    char last_err[64];
    uint64_t checksum;
    uint64_t _tail_pad[7];
};

static_assert(alignof(R3AState) == 64, "R3AState must be 64B aligned");
static_assert(sizeof(R3AState) % 64 == 0, "R3AState must be 64B multiple with zero implicit padding");

uint64_t computeStateHash(const R3AState* s) {
    // Explicit hash over canonical fields + entity array
    const uint64_t head[11] = {
        static_cast<uint64_t>(s->schema_version),
        static_cast<uint64_t>(s->exec_state),
        static_cast<uint64_t>(s->outcome_id),
        s->seed,
        s->rng,
        s->steps_done,
        s->l3_mask,
        static_cast<uint64_t>(s->counter),
        s->last_cause_event_id,
        static_cast<uint64_t>(s->combo_stage),
        static_cast<uint64_t>(s->paused_cmds)
    };
    const uint64_t h0 = ae::core::xxh3_64(head, sizeof(head), kHashSeed);
    return ae::core::xxh3_64(s->entities, sizeof(s->entities), h0);
}

uint64_t computeSaveChecksum(const R3AState* s) {
    return ae::core::xxh3_64(s, offsetof(R3AState, checksum), kHashSeed ^ 0x1122334455667788ULL);
}

uint64_t computeV1Checksum(const LegacySaveV1* v1) {
    return ae::core::xxh3_64(v1, offsetof(LegacySaveV1, checksum), kHashSeed ^ 0x8877665544332211ULL);
}

void initEntitiesDeterministic(R3AState* s, uint64_t seed) {
    ae::core::SplitMix64 sm(seed ? seed : 1ULL);
    for (uint32_t i = 0; i < kNumEntities; ++i) {
        EntitySim& e = s->entities[i];
        std::memset(&e, 0, sizeof(e));
        e.id          = i + 1u;
        e.state_code  = 1u;
        e.pos_um[0]   = static_cast<int64_t>((i % 8u) * 2000000LL) - 7000000LL + static_cast<int64_t>(sm.next_u32() % 50000u);
        e.pos_um[1]   = 0LL;
        e.pos_um[2]   = static_cast<int64_t>((i / 8u) * 2000000LL) - 7000000LL + static_cast<int64_t>(sm.next_u32() % 50000u);
        e.vel_mm_s[0] = static_cast<int32_t>((i % 3u) * 100) - 100;
        e.vel_mm_s[1] = 0;
        e.vel_mm_s[2] = static_cast<int32_t>(((i + 1u) % 3u) * 100) - 100;
        e.health      = 100;
        e.max_health  = 100;
        e.status_bits = 1u;
    }
}

const char* r3a_outcome_name(uint32_t outcome_id) {
    switch (outcome_id) {
        case 0u: return "none";
        case 1u: return "win_primary";
        case 2u: return "win_economic";
        case 3u: return "win_tactical";
        case 4u: return "loss_defeat";
        case 5u: return "loss_timeout";
        default: return "custom_outcome";
    }
}

const char* r3a_l3_name(uint32_t idx) {
    switch (idx) {
        case 0u: return "move_step";
        case 1u: return "action_pulse";
        case 2u: return "contact_strike";
        case 3u: return "state_branch";
        default: return "cell_extra";
    }
}

uint64_t r3a_l3_required_mask() {
    return (1ULL << 0) | (1ULL << 1);
}

void r3a_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = sizeof(R3AState);
    out->state_align          = alignof(R3AState);
    out->state_schema_version = kSchemaV2;
    out->max_entities         = kNumEntities;
    out->max_hud_slots        = 2u;
    out->max_events_per_tick  = kMaxEventsPerTick;
    out->render_width         = kRenderW;
    out->render_height        = kRenderH;
    out->l3_required_cells    = 2u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI |
                                AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
#if defined(R3A_MUTATE_TICK17_ENT42)
    std::snprintf(out->game_id, sizeof(out->game_id), "r3a_mutated_v3");
#elif defined(R3A_FUZZ_BUG_COMBO)
    std::snprintf(out->game_id, sizeof(out->game_id), "r3a_buggy_fuzz_v3");
#else
    std::snprintf(out->game_id, sizeof(out->game_id), "r3a_ref_v3");
#endif
    std::snprintf(out->version, sizeof(out->version), "3.1.0");
}

int r3a_create(uint64_t seed,
               const uint8_t* config_bytes, uint32_t config_len,
               const uint8_t* data_pack_bytes, uint32_t data_pack_len,
               void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(out_state) % alignof(R3AState)) != 0u) {
        return AE_V3_ERR_STATE_ALIGN;
    }
    auto* s = static_cast<R3AState*>(out_state);
    std::memset(s, 0, sizeof(*s));
    s->magic             = kMagicV2;
    s->schema_version    = kSchemaV2;
    s->exec_state        = AE_EXEC_RUNNING;
    s->outcome_id        = 0u;
    s->seed              = seed;
    s->rng               = seed ? seed : 1ULL;
    s->config_xxh3_64    = (config_bytes && config_len > 0u)
        ? ae::core::xxh3_64(config_bytes, config_len, 0ULL) : 0ULL;
    s->data_pack_xxh3_64 = (data_pack_bytes && data_pack_len > 0u)
        ? ae::core::xxh3_64(data_pack_bytes, data_pack_len, 0ULL) : 0ULL;
    s->speed_num         = 1u;
    s->speed_den         = 1u;
    s->clock             = ae_clock_init_60hz_48khz(0ULL);

    if (config_bytes && config_len >= 2u && config_bytes[0] == kCfgMagic) {
        s->cfg_mode = config_bytes[1];
        for (uint32_t i = 0; i < 6u && (i + 2u) < config_len; ++i) {
            s->cfg_args[i] = config_bytes[i + 2u];
        }
    }

    initEntitiesDeterministic(s, seed);
    s->checksum = computeSaveChecksum(s);
    return AE_V3_OK;
}

void r3a_destroy(void* /*state_buf*/) {}

void processEvent(R3AState* s, const AeInputEventV3& ev, bool while_paused, AeCommandResultV3& out_r) {
    std::memset(&out_r, 0, sizeof(out_r));
    out_r.command_id = ev.command_id;

    if (ev.action == 99u) {
        if (s->cfg_mode == kModeCmdRejectDefect) {
            const uint8_t sub = s->cfg_args[0];
            if (sub == 0u) {
                // Defect: silently accepts forbidden command
                out_r.status = AE_CMD_ACCEPTED;
                return;
            }
            if (sub == 1u) {
                // Defect: rejects without reject_code
                out_r.status = AE_CMD_REJECTED;
                out_r.reject_code = 0u;
                std::snprintf(out_r.diag_field, sizeof(out_r.diag_field), "action");
                std::snprintf(out_r.diag_msg, sizeof(out_r.diag_msg), "missing_code");
                return;
            }
            // Defect: rejects with empty diagnostics
            out_r.status = AE_CMD_REJECTED;
            out_r.reject_code = 403u;
            out_r.diag_field[0] = '\0';
            out_r.diag_msg[0] = '\0';
            return;
        }
        out_r.status = AE_CMD_REJECTED;
        out_r.reject_code = 403u;
        std::snprintf(out_r.diag_field, sizeof(out_r.diag_field), "action");
        std::snprintf(out_r.diag_msg, sizeof(out_r.diag_msg), "forbidden_action_code");
        return;
    }

    out_r.status = AE_CMD_ACCEPTED;
    if (while_paused) ++s->paused_cmds;

    switch (ev.action) {
        case 0u:
            s->l3_mask |= (1ULL << 0);
            break;
        case 1u:
            s->counter += (ev.v[0] != 0) ? ev.v[0] : 1;
            s->l3_mask |= (1ULL << 0);
            s->l3_mask |= (1ULL << 1);
            break;
        case 2u:
            s->counter += 3;
            s->l3_mask |= (1ULL << 1);
            s->l3_mask |= (1ULL << 2);
            s->last_contact_damage = 12u;
            break;
        case 3u:
            s->counter += 5;
            s->l3_mask |= (1ULL << 2);
            s->l3_mask |= (1ULL << 3);
            break;
        case 4u:
            if (ev.v[0] >= 1 && ev.v[0] <= 5) {
                s->exec_state = AE_EXEC_FINISHED;
                s->outcome_id = static_cast<uint32_t>(ev.v[0]);
            }
            s->l3_mask |= (1ULL << 3);
            break;
        case 5u:
            s->counter += ev.v[0] + 7;
            s->l3_mask |= (1ULL << 3);
            break;
        default:
            s->counter += 1;
            s->l3_mask |= (1ULL << 0);
            break;
    }

#if defined(R3A_FUZZ_BUG_COMBO)
    // Deterministic 5-step combo state machine reachable in ~100-260 fuzz ticks,
    // shrinkable by ddmin all the way down to 5 ticks (5 active events)!
    if (s->combo_stage == 0u && ev.action == 1u && ev.v[0] == 2) {
        s->combo_stage = 1u;
    } else if (s->combo_stage == 1u && ev.action == 2u && ((ev.flags & 1u) != 0u)) {
        s->combo_stage = 2u;
    } else if (s->combo_stage == 2u && ev.action == 3u && ((ev.flags & 3u) == 2u)) {
        s->combo_stage = 3u;
    } else if (s->combo_stage == 3u && ev.action == 5u && ((ev.flags & 3u) == 3u)) {
        s->combo_stage = 4u;
    } else if (s->combo_stage == 4u && ev.action == 1u && ev.v[0] == -1 && ((ev.flags & 3u) == 1u)) {
        s->combo_stage = 5u; // Triggers COMBO_STATE_OVERFLOW invariant!
    }
#endif
}

int r3a_step(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* /*payload_bytes*/, uint32_t /*payload_len*/,
             const AeHostSpeedV3* host_speed,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_results,
             uint32_t* io_result_count) {
    auto* s = static_cast<R3AState*>(state_buf);
    if (!s || !out_sum) return AE_V3_ERR_INVALID_ARG;
    const uint32_t cap = io_result_count ? *io_result_count : 0u;
    if (event_count > kMaxEventsPerTick || (event_count > 0u && (!out_results || cap < event_count))) {
        return AE_V3_ERR_TRUNCATION;
    }

    const uint64_t cur_tick = s->steps_done; // 0-based tick being stepped right now
    s->tick = cur_tick;
    s->last_contact_damage = 0u;
    s->audio_mutated_flag = 0u;

    uint32_t blocks_due = 0u;
    bool sub_sim = false;
    ae_clock_advance_tick(&s->clock, &blocks_due, &sub_sim);
    if (host_speed) {
        s->speed_num = host_speed->speed_num;
        s->speed_den = host_speed->speed_den ? host_speed->speed_den : 1u;
    }

    // Apply events (with optional 1-tick delay defect mode)
    for (uint32_t i = 0; i < event_count; ++i) {
        AeInputEventV3 ev = events[i];
        if (s->cfg_mode == kModeInputDelay1Tick) {
            AeInputEventV3 prev_ev = s->has_delayed_ev ? s->delayed_ev : AeInputEventV3{};
            s->delayed_ev = ev;
            s->has_delayed_ev = 1u;
            ev = prev_ev;
            ev.command_id = events[i].command_id;
        }
        AeCommandResultV3 res{};
        processEvent(s, ev, false, res);
        out_results[i] = res;
    }
    if (io_result_count) *io_result_count = event_count;

    // Advance deterministic entity kinematics
    ae::core::SplitMix64 sm(s->rng ^ (cur_tick * 0x9E3779B97F4A7C15ULL));
    s->rng = sm.next_u64();

    for (uint32_t i = 0; i < kNumEntities; ++i) {
        EntitySim& e = s->entities[i];
        e.pos_um[0] += static_cast<int64_t>(e.vel_mm_s[0]) * 16LL + (s->counter % 17);
        e.pos_um[2] += static_cast<int64_t>(e.vel_mm_s[2]) * 16LL;
        if (e.pos_um[0] > 15000000LL || e.pos_um[0] < -15000000LL) e.vel_mm_s[0] = -e.vel_mm_s[0];
        if (e.pos_um[2] > 15000000LL || e.pos_um[2] < -15000000LL) e.vel_mm_s[2] = -e.vel_mm_s[2];
    }

    s->last_cause_event_id = 0xAA000000ULL | (cur_tick << 8) | (event_count & 0xFFu);
    s->last_audio_cue = (s->last_contact_damage > 0u) ? 0u : 1u; // 0u == AE_CUE_CONTACT

#if defined(R3A_MUTATE_TICK17_ENT42)
    if (cur_tick == 17ULL) {
        // Simultaneous tick 17 mutation: entity #42 (index 41) coords + health, audio cause_event_id + PCM, pixels!
        EntitySim& e42 = s->entities[41];
        e42.pos_um[0] += 1250000LL; // +1.25 m -> clear multi-pixel shift in CPU frame bbox
        e42.pos_um[2] -= 750000LL;  // -0.75 m
        e42.health    -= 5;
        s->last_cause_event_id = 0xDEAD0017ULL;
        s->audio_mutated_flag  = 1u;
    }
#endif

    // Config-driven defect modes (for 300/100 statistical audit)
    if (s->cfg_mode == kModeLogicRegression && cur_tick == static_cast<uint64_t>(s->cfg_args[0])) {
        s->counter += static_cast<int64_t>(s->cfg_args[1]) + 1;
    } else if (s->cfg_mode == kModeEntityCoordDrift && cur_tick == static_cast<uint64_t>(s->cfg_args[1])) {
        const uint32_t eid = std::max<uint32_t>(1u, std::min<uint32_t>(kNumEntities, s->cfg_args[0]));
        const uint32_t axis = s->cfg_args[2] % 3u;
        const int64_t delta = static_cast<int64_t>(s->cfg_args[3]) * 1000LL + 1LL;
        s->entities[eid - 1u].pos_um[axis] += delta;
    } else if (s->cfg_mode == kModeNondetLeak && cur_tick == static_cast<uint64_t>(s->cfg_args[0])) {
        const uint64_t leak = g_nondet_leak_counter.fetch_add(1u, std::memory_order_relaxed);
        s->counter += static_cast<int64_t>(leak & 0xFFFFu);
        s->entities[0].pos_um[0] += static_cast<int64_t>(leak) * 100LL;
    } else if (s->cfg_mode == kModeInvariantExecSnap) {
        const uint8_t sub = s->cfg_args[0];
        const uint64_t tgt_tick = static_cast<uint64_t>(s->cfg_args[1]);
        if (sub == 0u && cur_tick == tgt_tick) {
            s->exec_state = AE_EXEC_ERROR;
            std::snprintf(s->last_err, sizeof(s->last_err), "injected_exec_error");
        } else if (sub == 1u && cur_tick == tgt_tick) {
            s->entities[0].health = -10; // triggers check_invariants
        }
    }

    ++s->steps_done;
    s->checksum = computeSaveChecksum(s);

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = cur_tick;
    out_sum->state_hash_64        = computeStateHash(s);
    out_sum->audio_sample_cursor  = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->steps_done), 0u);
    out_sum->l3_event_mask        = s->l3_mask;
    out_sum->config_xxh3_64       = s->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = s->data_pack_xxh3_64;
    out_sum->exec_state           = s->exec_state;
    out_sum->outcome_id           = s->outcome_id;
    out_sum->entity_count         = kNumEntities;
    out_sum->audio_blocks_due     = blocks_due;
    out_sum->sub_sim_stepped      = sub_sim ? 1u : 0u;
    out_sum->command_result_count = event_count;
    out_sum->speed_num            = s->speed_num;
    out_sum->speed_den            = s->speed_den;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->steps_done * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

int r3a_apply_paused(void* state_buf, const AeInputEventV3* ev, const uint8_t* /*payload*/, AeCommandResultV3* out_res) {
    auto* s = static_cast<R3AState*>(state_buf);
    if (!s || !ev || !out_res) return AE_V3_ERR_INVALID_ARG;
    processEvent(s, *ev, true, *out_res);
    s->checksum = computeSaveChecksum(s);
    return AE_V3_OK;
}

int r3a_build_frame(const void* state_buf, const void* /*prev*/, double /*alpha*/,
                    const AeFrameRecorderV3* rec, void* rec_ctx) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s || !rec) return AE_V3_ERR_INVALID_ARG;
    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[1] = 6.0f; cam.position[2] = 14.0f;
        cam.fov_y_deg = 45.0f; cam.up[1] = 1.0f;
        cam.z_near = 0.1f; cam.z_far = 500.0f;
        cam.width = kRenderW; cam.height = kRenderH;
        cam.aspect = static_cast<float>(kRenderW) / static_cast<float>(kRenderH);
        cam.exposure = 1.0f;
        rec->set_camera(rec_ctx, &cam);
    }
    if (rec->push_instance_3d) {
        // Push entity #1 and entity #42 as 3D draw instances so draw_cmd_diff captures entity #42 transform shift
        const uint32_t ids[2] = {0u, 41u};
        for (uint32_t idx : ids) {
            const EntitySim& e = s->entities[idx];
            AeFrameInstance3DV3 inst{};
            inst.instance_id = e.id;
            inst.generation  = 1u;
            inst.mesh_id     = 100u + idx;
            inst.material_id = 1u;
            inst.transform[0] = 1.0f; inst.transform[5] = 1.0f;
            inst.transform[10] = 1.0f; inst.transform[15] = 1.0f;
            inst.transform[12] = static_cast<float>(e.pos_um[0]) * 1e-6f;
            inst.transform[13] = static_cast<float>(e.pos_um[1]) * 1e-6f;
            inst.transform[14] = static_cast<float>(e.pos_um[2]) * 1e-6f;
            rec->push_instance_3d(rec_ctx, &inst);
        }
    }
    if (rec->push_2d_rect) {
        AeFrame2DRectV3 r{};
        r.elem_id = 1u; r.x = 8.0f; r.y = 8.0f; r.w = 60.0f; r.h = 12.0f;
        r.fill_rgba8 = 0x101820FFu; r.border_rgba8 = 0xFFFFFFFFu;
        rec->push_2d_rect(rec_ctx, &r);
    }
    if (rec->push_audio_event) {
        AeAudioEventV3 aev{};
        aev.sample_time    = s->tick * 800ULL;
        aev.cause_event_id = s->last_cause_event_id;
        aev.cue_id         = s->last_audio_cue;
        aev.bus_id         = 1u;
        aev.gain           = 0.7f;
        aev.pitch          = 1.0f;
        aev.world_pos[0]   = static_cast<float>(s->entities[41].pos_um[0]) * 1e-6f;
        rec->push_audio_event(rec_ctx, &aev);
    }
    return AE_V3_OK;
}

int r3a_extract_entities(const void* state_buf, AeEntityObsHeader* out_hdr,
                         AeEntityObsRecord* out_recs, uint32_t cap) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    const uint32_t cnt = std::min(kNumEntities, cap);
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
        for (uint32_t i = 0; i < cnt; ++i) {
            const EntitySim& e = s->entities[i];
            AeEntityObsRecord& r = out_recs[i];
            std::memset(&r, 0, sizeof(r));
            r.entity_id   = e.id;
            r.generation  = 1u;
            r.flags       = 1u;
            r.group_id    = static_cast<uint16_t>(i % 4u);
            r.state_code  = static_cast<uint16_t>(e.state_code);
            r.pos_um[0]   = e.pos_um[0];
            r.pos_um[1]   = e.pos_um[1];
            r.pos_um[2]   = e.pos_um[2];
            r.rot_xyzw[3] = 1.0f;
            r.vel_mm_s[0] = e.vel_mm_s[0];
            r.vel_mm_s[1] = e.vel_mm_s[1];
            r.vel_mm_s[2] = e.vel_mm_s[2];
            r.health      = e.health;
            r.max_health  = e.max_health;
            r.status_bits = e.status_bits;
        }
    }
    return AE_V3_OK;
}

int r3a_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = sizeof(R3AState);
    if (!dst || cap < sizeof(R3AState)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    R3AState copy = *s;
    copy.checksum = computeSaveChecksum(&copy);
    std::memcpy(dst, &copy, sizeof(copy));
    return AE_V3_OK;
}

int r3a_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    if (!state_buf || !src || len != sizeof(R3AState)) return AE_V3_ERR_CORRUPT_STATE;
    R3AState tmp{};
    std::memcpy(&tmp, src, sizeof(tmp));
    if (tmp.magic != kMagicV2 || tmp.schema_version != kSchemaV2) return AE_V3_ERR_UNSUPPORTED_VER;
    if (tmp.checksum != computeSaveChecksum(&tmp)) return AE_V3_ERR_CORRUPT_STATE;
    if (tmp.cfg_mode == kModeInvariantExecSnap && tmp.cfg_args[0] == 2u) {
        // Defect: broken snapshot restore mutates state
        tmp.counter += 7;
    }
    std::memcpy(state_buf, &tmp, sizeof(tmp));
    return AE_V3_OK;
}

int r3a_migrate(uint32_t from_version, const uint8_t* src, uint32_t src_len, void* dst_state) {
    if (!src || !dst_state) return AE_V3_ERR_INVALID_ARG;
    if (from_version == kSchemaV2) {
        return r3a_load_state(dst_state, src, src_len);
    }
    if (from_version == kSchemaV1) {
        if (src_len != sizeof(LegacySaveV1)) return AE_V3_ERR_CORRUPT_STATE;
        LegacySaveV1 v1{};
        std::memcpy(&v1, src, sizeof(v1));
        if (v1.magic != kMagicV1 || v1.schema_version != kSchemaV1) return AE_V3_ERR_CORRUPT_STATE;
        if (v1.checksum != computeV1Checksum(&v1)) return AE_V3_ERR_CORRUPT_STATE;

        // Preserve destination's config mode/args & config/data_pack hashes while migrating v1 state
        const auto* existing = static_cast<const R3AState*>(dst_state);
        R3AState up{};
        std::memset(&up, 0, sizeof(up));
        up.magic             = kMagicV2;
        up.schema_version    = kSchemaV2;
        up.exec_state        = AE_EXEC_RUNNING;
        up.seed              = v1.seed;
        up.rng               = v1.rng;
        up.config_xxh3_64    = existing->config_xxh3_64;
        up.data_pack_xxh3_64 = existing->data_pack_xxh3_64;
        up.cfg_mode          = existing->cfg_mode;
        std::memcpy(up.cfg_args, existing->cfg_args, sizeof(up.cfg_args));
        up.steps_done        = v1.tick;
        up.tick              = (v1.tick > 0u) ? (v1.tick - 1u) : 0u;
        up.counter           = v1.counter;
        up.speed_num         = 1u;
        up.speed_den         = 1u;
        up.clock             = ae_clock_init_60hz_48khz(0ULL);
        initEntitiesDeterministic(&up, v1.seed);

        // Replay deterministic entity kinematics up to v1.tick so migrated state matches native v2 run 0-bit!
        int64_t rep_counter = 0;
        uint64_t rep_rng = v1.seed ? v1.seed : 1ULL;
        for (uint64_t rt = 0; rt < v1.tick; ++rt) {
            uint32_t bd = 0u;
            bool ss = false;
            ae_clock_advance_tick(&up.clock, &bd, &ss);
            rep_counter += static_cast<int64_t>((rt % 5u) + 1u);
            ae::core::SplitMix64 sm(rep_rng ^ (rt * 0x9E3779B97F4A7C15ULL));
            rep_rng = sm.next_u64();
            for (uint32_t i = 0; i < kNumEntities; ++i) {
                EntitySim& e = up.entities[i];
                e.pos_um[0] += static_cast<int64_t>(e.vel_mm_s[0]) * 16LL + (rep_counter % 17);
                e.pos_um[2] += static_cast<int64_t>(e.vel_mm_s[2]) * 16LL;
                if (e.pos_um[0] > 15000000LL || e.pos_um[0] < -15000000LL) e.vel_mm_s[0] = -e.vel_mm_s[0];
                if (e.pos_um[2] > 15000000LL || e.pos_um[2] < -15000000LL) e.vel_mm_s[2] = -e.vel_mm_s[2];
            }
            up.l3_mask |= (1ULL << 0) | (1ULL << 1);
            up.last_cause_event_id = 0xAA000000ULL | (rt << 8) | 1u;
            up.last_audio_cue = 1u;
        }
        up.rng = rep_rng;
        up.counter = v1.counter;
        if (up.cfg_mode == kModeMigrateDrift) {
            // Defect: migration silently corrupts counter
            up.counter += static_cast<int64_t>(up.cfg_args[0]) + 1;
        }
        up.checksum = computeSaveChecksum(&up);
        std::memcpy(dst_state, &up, sizeof(up));
        return AE_V3_OK;
    }
    return AE_V3_ERR_UNSUPPORTED_VER;
}

int r3a_check_invariants(const void* state_buf, const AeStepSummaryV3* /*prev*/,
                         const AeStepSummaryV3* /*curr*/, char* out_viol, uint32_t cap) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s) return 0;
#if defined(R3A_FUZZ_BUG_COMBO)
    if (s->combo_stage >= 5u) {
        if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "COMBO_STATE_OVERFLOW");
        return 1;
    }
#endif
    for (uint32_t i = 0; i < kNumEntities; ++i) {
        if (s->entities[i].health < 0) {
            if (out_viol && cap > 0u) std::snprintf(out_viol, cap, "NEG_ENTITY_HEALTH");
            return 1;
        }
    }
    return 0;
}

void r3a_bot_policy(const void* state_buf, uint32_t /*side*/, AeInputEventV3* out_ev) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    std::memset(out_ev, 0, sizeof(*out_ev));
    const uint64_t t = s ? s->steps_done : 0u;
    out_ev->action = static_cast<uint32_t>((t % 3u) + 1u);
    out_ev->v[0]   = static_cast<int64_t>((t % 5u) + 1u);
    out_ev->flags  = static_cast<uint32_t>(t & 3u);
}

void r3a_generate_fuzz_event(const void* /*state_buf*/, uint64_t rng_val,
                             uint32_t style, AeInputEventV3* out_ev) {
    std::memset(out_ev, 0, sizeof(*out_ev));
    const uint32_t bucket = static_cast<uint32_t>((rng_val + style) % 10ULL);
    out_ev->flags = static_cast<uint32_t>((rng_val >> 16) & 3u);
    if (bucket <= 2u) {
        out_ev->action = 0u;
    } else if (bucket <= 4u) {
        out_ev->action = 1u;
        out_ev->v[0]   = static_cast<int64_t>((rng_val >> 8) % 4ULL) - 1; // -1, 0, 1, 2
    } else if (bucket <= 6u) {
        out_ev->action = 2u;
        out_ev->v[0]   = 1;
    } else if (bucket == 7u) {
        out_ev->action = 3u;
    } else if (bucket == 8u) {
        out_ev->action = 5u;
        out_ev->v[0]   = 2;
    } else {
        out_ev->action = 1u;
        out_ev->v[0]   = 2;
    }
}

int r3a_extract_step_events(const void* state_buf,
                            AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                            AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                            AeAudioEventV3* out_audio, uint32_t* io_audio_count) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s) return AE_V3_ERR_INVALID_ARG;

    if (out_hud && io_hud_count && *io_hud_count >= 2u) {
        std::memset(out_hud, 0, sizeof(AeHudSlotV2) * 2u);
        // Clean non-overlapping WCAG-compliant slots inside safe area
        out_hud[0].slot_id  = 0u; out_hud[0].flags = 1u;
        out_hud[0].x_px = 12; out_hud[0].y_px = 10; out_hud[0].w_px = 50; out_hud[0].h_px = 14;
        out_hud[0].fg_rgba8 = 0xFFFFFFFFu; out_hud[0].bg_rgba8 = 0x101820FFu;
        out_hud[0].hp = static_cast<uint32_t>(std::max(0, s->entities[0].health));
        out_hud[0].max_hp = 100u;

        out_hud[1].slot_id  = 1u; out_hud[1].flags = 1u;
        out_hud[1].x_px = 96; out_hud[1].y_px = 10; out_hud[1].w_px = 50; out_hud[1].h_px = 14;
        out_hud[1].fg_rgba8 = 0xFFFFFFFFu; out_hud[1].bg_rgba8 = 0x101820FFu;
        out_hud[1].hp = static_cast<uint32_t>(std::max(0, s->entities[41].health));
        out_hud[1].max_hp = 100u;

        if (s->cfg_mode == kModeHudDefect) {
            const uint8_t sub = s->cfg_args[0];
            if (sub == 0u) {
                // Overlap HUD slots 0 and 1
                out_hud[1].x_px = 20 + static_cast<int32_t>(s->cfg_args[1]);
                out_hud[1].y_px = 10;
            } else if (sub == 1u) {
                // Out of safe area (x < 0 or x + w > render_width)
                out_hud[0].x_px = -8 - static_cast<int32_t>(s->cfg_args[1]);
                out_hud[0].y_px = -4;
            } else {
                // Low WCAG contrast (< 4.5:1)
                out_hud[0].fg_rgba8 = 0x808080FFu;
                out_hud[0].bg_rgba8 = 0x707070FFu;
            }
        }
        *io_hud_count = 2u;
    } else if (io_hud_count) {
        *io_hud_count = 0u;
    }

    if (out_contacts && io_contact_count) {
        if (s->last_contact_damage > 0u && *io_contact_count >= 1u) {
            std::memset(&out_contacts[0], 0, sizeof(AeContactEventV2));
            out_contacts[0].tick        = static_cast<uint32_t>(s->tick);
            out_contacts[0].attacker_id = 1u;
            out_contacts[0].defender_id = 42u;
            out_contacts[0].damage      = static_cast<int32_t>(s->last_contact_damage);
            *io_contact_count = 1u;
        } else {
            *io_contact_count = 0u;
        }
    }

    if (out_audio && io_audio_count) {
        if (s->cfg_mode == kModeAudioDefect && s->cfg_args[0] == 3u) {
            // Defect: contact without sound
            *io_audio_count = 0u;
        } else if (*io_audio_count >= 1u) {
            std::memset(&out_audio[0], 0, sizeof(AeAudioEventV3));
            out_audio[0].sample_time    = s->tick * 800ULL;
            out_audio[0].cause_event_id = (s->cfg_mode == kModeAudioDefect && s->cfg_args[0] == 2u)
                ? 0ULL : s->last_cause_event_id;
            out_audio[0].cue_id         = s->last_audio_cue;
            out_audio[0].bus_id         = 1u;
            out_audio[0].gain           = 0.7f;
            out_audio[0].pitch          = 1.0f;
            out_audio[0].world_pos[0]   = static_cast<float>(s->entities[41].pos_um[0]) * 1e-6f;
            *io_audio_count = 1u;
        } else {
            *io_audio_count = 0u;
        }
    }
    return AE_V3_OK;
}

int r3a_synth_audio_block(const void* state_buf, uint64_t start_sample,
                          uint32_t frames, uint32_t sample_hz, float* stereo_out) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s || !stereo_out || sample_hz == 0u) return AE_V3_ERR_INVALID_ARG;

    if (s->cfg_mode == kModeAudioDefect && s->cfg_args[0] == 1u) {
        // Defect: complete silence
        std::memset(stereo_out, 0, size_t(frames) * 2u * sizeof(float));
        return AE_V3_OK;
    }

    float amp  = 0.30f;
    float freq = 330.0f + static_cast<float>((s->counter & 7) * 15);
    if (s->audio_mutated_flag) {
        freq += 180.0f;
        amp   = 0.48f;
    }
    if (s->cfg_mode == kModeAudioDefect && s->cfg_args[0] == 0u) {
        // Defect: pre-write float32 clipping (> 1.0)
        amp = 1.25f + 0.10f * static_cast<float>(s->cfg_args[1]);
    }

    const float inv_hz = 1.0f / static_cast<float>(sample_hz);
    for (uint32_t f = 0; f < frames; ++f) {
        const float phase = ae::core::kTwoPi * freq * static_cast<float>(start_sample + f) * inv_hz;
        const float val   = amp * ae::core::det_sin(phase);
        stereo_out[size_t(f) * 2u + 0u] = val;
        stereo_out[size_t(f) * 2u + 1u] = val * 0.95f;
    }
    return AE_V3_OK;
}

int r3a_render_cpu_frame(const void* state_buf, uint32_t width, uint32_t height, uint8_t* rgba8_out) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    if (!s || !rgba8_out || width == 0u || height == 0u) return AE_V3_ERR_INVALID_ARG;

    // Non-flat deterministic textured checkerboard background (passes CE-1 Laplacian/flat check)
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t cell = ((x / 8u) + (y / 8u)) & 1u;
            const uint8_t r = static_cast<uint8_t>(cell ? (28u + (x & 31u)) : (52u + (y & 31u)));
            const uint8_t g = static_cast<uint8_t>(cell ? (44u + (y & 31u)) : (76u + (x & 15u)));
            const uint8_t b = static_cast<uint8_t>(cell ? (70u + ((x ^ y) & 31u)) : (110u + ((x + y) & 15u)));
            const size_t off = (size_t(y) * width + x) * 4u;
            rgba8_out[off + 0] = r;
            rgba8_out[off + 1] = g;
            rgba8_out[off + 2] = b;
            rgba8_out[off + 3] = 255u;
        }
    }

    // Draw deterministic 6x6 markers for entities (including entity #42 so coordinate shifts move pixels!)
    for (uint32_t i = 0; i < kNumEntities; ++i) {
        const EntitySim& e = s->entities[i];
        // Map [-16m, +16m] to [6, width-6] and [6, height-6]
        const int64_t nx = ((e.pos_um[0] + 16000000LL) * static_cast<int64_t>(width - 12u)) / 32000000LL + 6LL;
        const int64_t ny = ((e.pos_um[2] + 16000000LL) * static_cast<int64_t>(height - 12u)) / 32000000LL + 6LL;
        const int32_t cx = static_cast<int32_t>(std::clamp<int64_t>(nx, 4, static_cast<int64_t>(width) - 5));
        const int32_t cy = static_cast<int32_t>(std::clamp<int64_t>(ny, 4, static_cast<int64_t>(height) - 5));
        const uint8_t mr = (e.id == 42u) ? 250u : static_cast<uint8_t>(100u + (e.id * 3u) % 140u);
        const uint8_t mg = (e.id == 42u) ? 40u  : static_cast<uint8_t>(120u + (e.id * 7u) % 120u);
        const uint8_t mb = (e.id == 42u) ? 20u  : static_cast<uint8_t>(90u  + (e.id * 11u) % 140u);
        for (int32_t dy = -3; dy <= 3; ++dy) {
            for (int32_t dx = -3; dx <= 3; ++dx) {
                const int32_t px = cx + dx;
                const int32_t py = cy + dy;
                if (px >= 0 && px < static_cast<int32_t>(width) && py >= 0 && py < static_cast<int32_t>(height)) {
                    const size_t off = (size_t(py) * width + size_t(px)) * 4u;
                    rgba8_out[off + 0] = mr;
                    rgba8_out[off + 1] = mg;
                    rgba8_out[off + 2] = mb;
                    rgba8_out[off + 3] = 255u;
                }
            }
        }
    }
    return AE_V3_OK;
}

const char* r3a_last_error(const void* state_buf) {
    const auto* s = static_cast<const R3AState*>(state_buf);
    return (s && s->last_err[0] != '\0') ? s->last_err : "";
}

AeGameV3 makeTable() {
    AeGameV3 t{};
    t.abi_version          = AE_ABI_VERSION_3;
    t.struct_size          = sizeof(AeGameV3);
    t.layout_hash          = ae_abi_v3_compute_layout_hash();
    t.state_bytes          = sizeof(R3AState);
    t.state_align          = alignof(R3AState);
    t.state_schema_version = kSchemaV2;
    t.max_entities         = kNumEntities;
    t.max_events_per_tick  = kMaxEventsPerTick;
    t.l3_cell_count        = 4u;
    t.get_spec             = &r3a_get_spec;
    t.create_v3            = &r3a_create;
    t.destroy              = &r3a_destroy;
    t.step_v3              = &r3a_step;
    t.apply_paused_command = &r3a_apply_paused;
    t.build_frame          = &r3a_build_frame;
    t.extract_entities     = &r3a_extract_entities;
    t.save_state           = &r3a_save_state;
    t.load_state           = &r3a_load_state;
    t.migrate              = &r3a_migrate;
    t.check_invariants     = &r3a_check_invariants;
    t.get_outcome_name     = &r3a_outcome_name;
    t.get_l3_cell_name     = &r3a_l3_name;
    t.get_l3_required_mask = &r3a_l3_required_mask;
    t.bot_policy           = &r3a_bot_policy;
    t.generate_fuzz_event  = &r3a_generate_fuzz_event;
    t.extract_step_events  = &r3a_extract_step_events;
    t.synth_audio_block    = &r3a_synth_audio_block;
    t.render_cpu_frame     = &r3a_render_cpu_frame;
    t.probe_geometry       = nullptr;
    t.get_last_error       = &r3a_last_error;
    return t;
}

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    static const AeGameV3 kTable = makeTable();
    return &kTable;
}
