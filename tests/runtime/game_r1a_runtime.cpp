// tests/runtime/game_r1a_runtime.cpp — Deterministic ABI v3 Test Plugin for Track R1-A Runtime Verification.
// Exercises:
//   - Fixed 60Hz rational clock (800 audio samples/tick, exact 6-6-6-7 cadence)
//   - Paused command handling (apply_paused_command: ACCEPTED + REJECTED with diagnostics)
//   - Live command results (ACCEPTED + REJECTED + UTF-8 payload digest)
//   - Unified build_frame (3D camera/instances, 2D rects, Hangul UTF-8 HUD text, AeAudioEventV3 w/ cause_event_id)
//   - Deterministic 48kHz stereo f32 synth_audio_block (ZERO libm calls; uses ae::core::det_sin)
//   - Versioned XXH3-64 checksummed save_state / load_state

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <cstdio>
#include <cstring>

namespace {

constexpr uint32_t kStateMagic   = 0x53413152u; // "R1AS"
constexpr uint32_t kSchemaVer    = 1u;
constexpr uint32_t kMaxEntities  = 4u;
constexpr uint32_t kMaxEvents    = 64u;
constexpr uint32_t kL3Cells      = 4u;

struct alignas(64) RuntimeState {
    uint64_t        seed;
    uint64_t        config_hash;
    uint64_t        data_pack_hash;
    uint64_t        tick;
    uint64_t        l3_mask;
    uint64_t        score;
    uint64_t        paused_cmds;
    uint64_t        accepted_cmds;
    uint64_t        rejected_cmds;
    uint64_t        last_cause_event_id;
    uint64_t        payload_digest;
    int32_t         entity_x_mm[kMaxEntities];
    int32_t         entity_z_mm[kMaxEntities];
    uint32_t        mode_id;
    uint32_t        last_action;
    uint32_t        last_speed_num;
    uint32_t        last_speed_den;
    uint32_t        tone_hz_milli;
    uint32_t        last_cue_id;
    AeRationalClock clock;
    char            last_error[128];
};

static uint64_t hashState(const RuntimeState* st) {
    // Hash deterministic simulation fields (exclude last_error scratch)
    const size_t n = offsetof(RuntimeState, last_error);
    return ae::core::xxh3_64(st, n, 0x5231415354415445ULL);
}

static void fillResult(AeCommandResultV3* r, uint32_t cmdId, uint32_t status,
                       uint32_t rejectCode, const char* field, const char* msg) {
    std::memset(r, 0, sizeof(*r));
    r->command_id  = cmdId;
    r->status      = status;
    r->reject_code = rejectCode;
    if (field) std::snprintf(r->diag_field, sizeof(r->diag_field), "%s", field);
    if (msg)   std::snprintf(r->diag_msg, sizeof(r->diag_msg), "%s", msg);
}

static void applySingleEvent(RuntimeState* st,
                             const AeInputEventV3* ev,
                             const uint8_t* payload,
                             uint32_t payloadLen,
                             bool whilePaused,
                             AeCommandResultV3* outRes) {
    if (ev->action == 1u) {
        st->entity_x_mm[0] += whilePaused ? 50 : 120;
        st->score += whilePaused ? 7u : 10u;
        st->mode_id = whilePaused ? 4u : 1u;
        st->last_action = 1u;
        st->tone_hz_milli = whilePaused ? 523250u : 440000u;
        st->last_cue_id = whilePaused ? 3u : 1u;
        st->last_cause_event_id = (whilePaused ? 300000ULL : 100000ULL) + ev->command_id;
        st->l3_mask |= whilePaused ? (1ULL << 3) : (1ULL << 0);
        if (whilePaused) st->paused_cmds++;
        st->accepted_cmds++;
        fillResult(outRes, ev->command_id, AE_CMD_ACCEPTED, 0u, "", "ok");
    } else if (ev->action == 2u) {
        st->entity_z_mm[1] += 180;
        st->score += 25u;
        st->mode_id = 2u;
        st->last_action = 2u;
        st->tone_hz_milli = 660000u;
        st->last_cue_id = 2u;
        st->last_cause_event_id = 200000ULL + ev->command_id;
        st->l3_mask |= (1ULL << 1);
        if (whilePaused) st->paused_cmds++;
        st->accepted_cmds++;
        fillResult(outRes, ev->command_id, AE_CMD_ACCEPTED, 0u, "", "ok");
    } else if (ev->action == 5u) {
        if (payload && payloadLen > 0u) {
            st->payload_digest = ae::core::xxh3_64(payload, payloadLen, st->payload_digest ^ 0x55AAULL);
        }
        st->entity_x_mm[2] += 40;
        st->score += 3u;
        st->mode_id = 3u;
        st->last_action = 5u;
        st->tone_hz_milli = 587330u;
        st->last_cue_id = 4u;
        st->last_cause_event_id = 500000ULL + ev->command_id;
        st->l3_mask |= (1ULL << 2);
        if (whilePaused) st->paused_cmds++;
        st->accepted_cmds++;
        fillResult(outRes, ev->command_id, AE_CMD_ACCEPTED, 0u, "", "payload_applied");
    } else if (ev->action == 99u) {
        st->rejected_cmds++;
        fillResult(outRes, ev->command_id, AE_CMD_REJECTED, 403u, "action",
                   whilePaused ? "paused_command_forbidden" : "forbidden_action_code");
    } else {
        st->rejected_cmds++;
        fillResult(outRes, ev->command_id, AE_CMD_REJECTED, 400u, "action", "unknown_action");
    }
}

static void r1a_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = sizeof(AeGameSpecV3);
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = sizeof(RuntimeState);
    out->state_align          = alignof(RuntimeState);
    out->state_schema_version = kSchemaVer;
    out->max_entities         = kMaxEntities;
    out->max_hud_slots        = 8u;
    out->max_events_per_tick  = kMaxEvents;
    out->render_width         = 1280u;
    out->render_height        = 720u;
    out->l3_required_cells    = kL3Cells;
    out->hash_algorithm       = 1u; // XXH3-64
    out->endianness           = 1u; // Little-endian
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "r1a_runtime_probe");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

static int r1a_create_v3(uint64_t seed,
                         const uint8_t* config_bytes, uint32_t config_len,
                         const uint8_t* data_pack_bytes, uint32_t data_pack_len,
                         void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<RuntimeState*>(out_state);
    std::memset(st, 0, sizeof(*st));
    st->seed           = seed;
    st->config_hash    = (config_bytes && config_len) ? ae::core::xxh3_64(config_bytes, config_len, 0) : 0ULL;
    st->data_pack_hash = (data_pack_bytes && data_pack_len) ? ae::core::xxh3_64(data_pack_bytes, data_pack_len, 0) : 0ULL;
    st->clock          = ae_clock_init_60hz_48khz(0ULL);
    st->last_speed_num = 1u;
    st->last_speed_den = 1u;
    st->tone_hz_milli  = 220000u;
    st->last_cue_id    = 1u;
    st->last_cause_event_id = 1ULL;
    for (uint32_t i = 0; i < kMaxEntities; ++i) {
        st->entity_x_mm[i] = static_cast<int32_t>(i * 1000);
        st->entity_z_mm[i] = 0;
    }
    return AE_V3_OK;
}

static void r1a_destroy(void* state) {
    (void)state;
}

static int r1a_apply_paused_command(void* state,
                                    const AeInputEventV3* ev,
                                    const uint8_t* payload,
                                    AeCommandResultV3* out_res) {
    if (!state || !ev || !out_res) return AE_V3_ERR_INVALID_ARG;
    auto* st = static_cast<RuntimeState*>(state);
    applySingleEvent(st, ev, payload, ev->payload_len, true, out_res);
    return AE_V3_OK;
}

static int r1a_step_v3(void* state,
                       const AeInputEventV3* events, uint32_t event_count,
                       const uint8_t* payload_bytes, uint32_t payload_len,
                       const AeHostSpeedV3* host_speed,
                       AeStepSummaryV3* out_summary,
                       AeCommandResultV3* out_cmd_results,
                       uint32_t* io_cmd_result_count) {
    if (!state || !out_summary) return AE_V3_ERR_INVALID_ARG;
    if (event_count > kMaxEvents) return AE_V3_ERR_TRUNCATION;
    auto* st = static_cast<RuntimeState*>(state);

    uint32_t outCap = io_cmd_result_count ? *io_cmd_result_count : 0u;
    uint32_t written = 0u;

    for (uint32_t i = 0; i < event_count; ++i) {
        const AeInputEventV3& ev = events[i];
        const uint8_t* pay = nullptr;
        if (ev.payload_len > 0u) {
            if (!payload_bytes || ev.payload_offset + ev.payload_len > payload_len) {
                return AE_V3_ERR_TRUNCATION;
            }
            pay = payload_bytes + ev.payload_offset;
        }
        AeCommandResultV3 res{};
        applySingleEvent(st, &ev, pay, ev.payload_len, false, &res);
        if (out_cmd_results && written < outCap) {
            out_cmd_results[written++] = res;
        }
    }
    if (io_cmd_result_count) *io_cmd_result_count = written;

    // Deterministic baseline tick progression
    st->tick += 1u;
    st->entity_x_mm[3] += 10;
    uint32_t audioBlocks = 0u;
    bool subSim = false;
    ae_clock_advance_tick(&st->clock, &audioBlocks, &subSim);

    if (host_speed && ae_host_speed_v3_is_valid(host_speed)) {
        st->last_speed_num = host_speed->speed_num;
        st->last_speed_den = host_speed->speed_den;
    }

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = st->tick;
    out_summary->state_hash_64        = hashState(st);
    out_summary->audio_sample_cursor  = ae_clock_event_sample(&st->clock, st->clock.base_tick, 0u);
    out_summary->l3_event_mask        = st->l3_mask;
    out_summary->config_xxh3_64       = st->config_hash;
    out_summary->data_pack_xxh3_64    = st->data_pack_hash;
    out_summary->exec_state           = AE_EXEC_RUNNING;
    out_summary->outcome_id           = 0u;
    out_summary->entity_count         = kMaxEntities;
    out_summary->audio_blocks_due     = audioBlocks;
    out_summary->sub_sim_stepped      = subSim ? 1u : 0u;
    out_summary->command_result_count = written;
    out_summary->speed_num            = st->last_speed_num;
    out_summary->speed_den            = st->last_speed_den;
    out_summary->elapsed_ms           = static_cast<int32_t>((st->tick * 1000ULL) / 60ULL);
    out_summary->state_schema_version = kSchemaVer;
    return AE_V3_OK;
}

static int r1a_build_frame(const void* state,
                           const void* prev_state,
                           double alpha,
                           const AeFrameRecorderV3* rec,
                           void* rec_ctx) {
    (void)prev_state;
    (void)alpha;
    if (!state || !rec) return AE_V3_ERR_INVALID_ARG;
    const auto* st = static_cast<const RuntimeState*>(state);

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 6.0f; cam.position[2] = 10.0f;
        cam.fov_y_deg   = 50.0f;
        cam.target[0]   = 0.0f; cam.target[1] = 0.0f; cam.target[2] = 0.0f;
        cam.z_near      = 0.1f; cam.z_far = 500.0f;
        cam.up[1]       = 1.0f;
        cam.width       = 1280u; cam.height = 720u;
        cam.aspect      = 1280.0f / 720.0f;
        cam.exposure    = 1.0f;
        rec->set_camera(rec_ctx, &cam);
    }
    if (rec->push_instance_3d) {
        for (uint32_t i = 0; i < kMaxEntities; ++i) {
            AeFrameInstance3DV3 inst{};
            inst.instance_id = i + 1u;
            inst.generation  = 1u;
            inst.mesh_id     = i + 1u;
            inst.material_id = 1u;
            inst.transform[0] = 1.0f; inst.transform[5] = 1.0f;
            inst.transform[10] = 1.0f; inst.transform[15] = 1.0f;
            inst.transform[12] = static_cast<float>(st->entity_x_mm[i]) * 0.001f;
            inst.transform[14] = static_cast<float>(st->entity_z_mm[i]) * 0.001f;
            std::memcpy(inst.prev_transform, inst.transform, sizeof(inst.transform));
            rec->push_instance_3d(rec_ctx, &inst);
        }
    }
    if (rec->push_2d_rect) {
        AeFrame2DRectV3 panel{};
        panel.elem_id          = 100u;
        panel.x                = 16.0f;
        panel.y                = 16.0f;
        panel.w                = 520.0f;
        panel.h                = 64.0f;
        panel.fill_rgba8       = 0x182230E8u;
        panel.border_rgba8     = 0x64B4FFFFu;
        panel.border_px        = 2.0f;
        panel.corner_radius_px = 6.0f;
        rec->push_2d_rect(rec_ctx, &panel);
    }
    if (rec->push_2d_text_utf8) {
        const char* modeLabel = "대기";
        if (st->mode_id == 1u) modeLabel = "전진";
        else if (st->mode_id == 2u) modeLabel = "측면이동";
        else if (st->mode_id == 3u) modeLabel = "문자입력";
        else if (st->mode_id == 4u) modeLabel = "정지명령";

        char hud[192];
        const int len = std::snprintf(
            hud, sizeof(hud),
            "상태: 모드=%s 점수=%llu 정지명령=%llu 배속=%ux",
            modeLabel,
            static_cast<unsigned long long>(st->score),
            static_cast<unsigned long long>(st->paused_cmds),
            static_cast<unsigned>(st->last_speed_num));
        AeFrame2DTextV3 desc{};
        desc.elem_id       = 101u;
        desc.x             = 28.0f;
        desc.y             = 32.0f;
        desc.max_w         = 496.0f;
        desc.max_h         = 40.0f;
        desc.font_px       = 20.0f;
        desc.color_rgba8   = 0xF0F4F8FFu;
        desc.text_byte_len = len > 0 ? static_cast<uint32_t>(len) : 0u;
        rec->push_2d_text_utf8(rec_ctx, &desc, hud);
    }
    if (rec->push_audio_event) {
        AeAudioEventV3 aev{};
        aev.sample_time    = ae_clock_event_sample(&st->clock, st->clock.base_tick, 0u);
        aev.cause_event_id = st->last_cause_event_id;
        aev.cue_id         = st->last_cue_id;
        aev.bus_id         = 1u;
        aev.gain           = 0.7f;
        aev.pan            = (st->mode_id == 2u) ? 0.35f : -0.15f;
        aev.pitch          = 1.0f;
        rec->push_audio_event(rec_ctx, &aev);
    }
    return AE_V3_OK;
}

static int r1a_extract_entities(const void* state,
                                AeEntityObsHeader* out_header,
                                AeEntityObsRecord* out_records,
                                uint32_t record_capacity) {
    if (!state || !out_header) return AE_V3_ERR_INVALID_ARG;
    const auto* st = static_cast<const RuntimeState*>(state);
    std::memset(out_header, 0, sizeof(*out_header));
    out_header->tick         = st->tick;
    out_header->entity_count = kMaxEntities;
    if (out_records && record_capacity < kMaxEntities) {
        return AE_V3_ERR_TRUNCATION;
    }
    if (out_records) {
        for (uint32_t i = 0; i < kMaxEntities; ++i) {
            std::memset(&out_records[i], 0, sizeof(AeEntityObsRecord));
            out_records[i].entity_id   = i + 1u;
            out_records[i].generation  = 1u;
            out_records[i].group_id    = static_cast<uint16_t>((i < 2u) ? 1u : 2u);
            out_records[i].state_code  = static_cast<uint16_t>(st->mode_id);
            out_records[i].pos_um[0]   = static_cast<int64_t>(st->entity_x_mm[i]) * 1000LL;
            out_records[i].pos_um[1]   = 0LL;
            out_records[i].pos_um[2]   = static_cast<int64_t>(st->entity_z_mm[i]) * 1000LL;
            out_records[i].rot_xyzw[3] = 1.0f;
            out_records[i].health      = 100;
            out_records[i].max_health  = 100;
            out_records[i].status_bits = st->mode_id;
        }
    }
    return AE_V3_OK;
}

struct WireSave {
    uint32_t     magic;
    uint32_t     schema;
    RuntimeState state;
    uint64_t     checksum;
};

static int r1a_save_state(const void* state, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(WireSave));
    if (!dst) return AE_V3_OK;
    if (cap < sizeof(WireSave)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    WireSave w{};
    w.magic  = kStateMagic;
    w.schema = kSchemaVer;
    std::memcpy(&w.state, state, sizeof(RuntimeState));
    w.checksum = ae::core::xxh3_64(&w, offsetof(WireSave, checksum), 0xCAFEBABE12345678ULL);
    std::memcpy(dst, &w, sizeof(WireSave));
    return AE_V3_OK;
}

static int r1a_load_state(void* state, const uint8_t* src, uint32_t len) {
    if (!state || !src || len != sizeof(WireSave)) return AE_V3_ERR_CORRUPT_STATE;
    WireSave w{};
    std::memcpy(&w, src, sizeof(WireSave));
    if (w.magic != kStateMagic || w.schema != kSchemaVer) return AE_V3_ERR_CORRUPT_STATE;
    const uint64_t expect = ae::core::xxh3_64(&w, offsetof(WireSave, checksum), 0xCAFEBABE12345678ULL);
    if (expect != w.checksum) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state, &w.state, sizeof(RuntimeState));
    return AE_V3_OK;
}

static int r1a_check_invariants(const void* state,
                                const AeStepSummaryV3* prev,
                                const AeStepSummaryV3* curr,
                                char* out_violation_id, uint32_t cap) {
    auto fail = [&](const char* code) -> int {
        if (out_violation_id && cap > 0u) {
            std::snprintf(out_violation_id, cap, "%s", code);
        }
        return 1;
    };
    if (out_violation_id && cap > 0u) out_violation_id[0] = '\0';
    if (!state) return fail("INV_NULL_STATE");
    const auto* st = static_cast<const RuntimeState*>(state);
    if (st->clock.tick_num != 1u || st->clock.tick_den != 60u || st->clock.audio_sample_hz != 48000u) {
        return fail("INV_CLOCK_CORRUPT");
    }
    if (st->last_speed_den == 0u) {
        return fail("INV_SPEED_DEN_ZERO");
    }
    if (st->tone_hz_milli != 0u && (st->tone_hz_milli < 20000u || st->tone_hz_milli > 20000000u)) {
        return fail("INV_TONE_HZ_OOB");
    }
    for (uint32_t i = 0u; i < kMaxEntities; ++i) {
        if (st->entity_x_mm[i] < -1000000000 || st->entity_x_mm[i] > 1000000000 ||
            st->entity_z_mm[i] < -1000000000 || st->entity_z_mm[i] > 1000000000) {
            return fail("INV_ENTITY_POS_OOB");
        }
    }
    if (prev && curr && curr->tick < prev->tick) {
        return fail("INV_TICK_REGRESS");
    }
    if (curr && curr->tick != st->tick) {
        return fail("INV_TICK_MISMATCH");
    }
    if (curr && curr->state_hash_64 != hashState(st)) {
        return fail("INV_STATE_HASH_MISMATCH");
    }
    return AE_V3_OK;
}

static const char* r1a_outcome_name(uint32_t outcome_id) {
    return (outcome_id == 0u) ? "ONGOING" : "COMPLETED";
}

static const char* r1a_l3_name(uint32_t index) {
    static const char* const kNames[kL3Cells] = {"ACT1", "ACT2", "TEXT", "PAUSED"};
    return (index < kL3Cells) ? kNames[index] : "UNKNOWN";
}

static uint64_t r1a_l3_required_mask(void) {
    return (1ULL << kL3Cells) - 1ULL;
}

static void r1a_bot_policy(const void* state, uint32_t side, AeInputEventV3* out_event) {
    std::memset(out_event, 0, sizeof(*out_event));
    const auto* st = static_cast<const RuntimeState*>(state);
    out_event->tick       = st ? st->tick : 0u;
    out_event->source     = side;
    out_event->command_id = static_cast<uint32_t>((st ? st->tick : 0u) + 1u);
    out_event->action     = ((st ? st->tick : 0u) % 2u == 0u) ? 1u : 2u;
}

static void r1a_fuzz(const void* state, uint64_t rng_val, uint32_t style, AeInputEventV3* out_event) {
    (void)style;
    std::memset(out_event, 0, sizeof(*out_event));
    const auto* st = static_cast<const RuntimeState*>(state);
    out_event->tick       = st ? st->tick : 0u;
    out_event->command_id = static_cast<uint32_t>((rng_val & 0xFFFFu) + 1u);
    out_event->action     = (rng_val % 3u == 0u) ? 1u : ((rng_val % 3u == 1u) ? 2u : 99u);
}

static int r1a_extract_step_events(const void* state,
                                   AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                                   AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                                   AeAudioEventV3* out_audio, uint32_t* io_audio_count) {
    (void)out_hud; (void)out_contacts;
    if (io_hud_count) *io_hud_count = 0u;
    if (io_contact_count) *io_contact_count = 0u;
    const auto* st = static_cast<const RuntimeState*>(state);
    if (out_audio && io_audio_count && *io_audio_count >= 1u && st) {
        std::memset(&out_audio[0], 0, sizeof(AeAudioEventV3));
        out_audio[0].sample_time    = ae_clock_event_sample(&st->clock, st->clock.base_tick, 0u);
        out_audio[0].cause_event_id = st->last_cause_event_id;
        out_audio[0].cue_id         = st->last_cue_id;
        out_audio[0].bus_id         = 1u;
        out_audio[0].gain           = 0.7f;
        out_audio[0].pan            = (st->mode_id == 2u) ? 0.35f : -0.15f;
        out_audio[0].pitch          = 1.0f;
        *io_audio_count = 1u;
    } else if (io_audio_count) {
        *io_audio_count = 0u;
    }
    return AE_V3_OK;
}

static int r1a_synth_audio_block(const void* state, uint64_t start_sample,
                                 uint32_t frames, uint32_t sample_hz, float* stereo_f32_out) {
    if (!state || !stereo_f32_out || sample_hz == 0u) return AE_V3_ERR_INVALID_ARG;
    const auto* st = static_cast<const RuntimeState*>(state);
    const float freq = static_cast<float>(st->tone_hz_milli) * 0.001f;
    const float phaseStep = ae::core::kTwoPi * freq / static_cast<float>(sample_hz);
    const float gainL = (st->mode_id == 2u) ? 0.18f : 0.25f;
    const float gainR = (st->mode_id == 2u) ? 0.28f : 0.20f;
    for (uint32_t i = 0; i < frames; ++i) {
        const uint64_t sampleIdx = start_sample + i;
        const uint64_t wrapped = sampleIdx % static_cast<uint64_t>(sample_hz);
        const float s = ae::core::det_sin(static_cast<float>(wrapped) * phaseStep);
        stereo_f32_out[i * 2u + 0u] = s * gainL;
        stereo_f32_out[i * 2u + 1u] = s * gainR;
    }
    return AE_V3_OK;
}

static const char* r1a_last_error(const void* state) {
    const auto* st = static_cast<const RuntimeState*>(state);
    return st ? st->last_error : "";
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
        g_table.state_bytes          = sizeof(RuntimeState);
        g_table.state_align          = alignof(RuntimeState);
        g_table.state_schema_version = kSchemaVer;
        g_table.max_entities         = kMaxEntities;
        g_table.max_events_per_tick  = kMaxEvents;
        g_table.l3_cell_count        = kL3Cells;
        g_table.get_spec             = r1a_get_spec;
        g_table.create_v3            = r1a_create_v3;
        g_table.destroy              = r1a_destroy;
        g_table.step_v3              = r1a_step_v3;
        g_table.apply_paused_command = r1a_apply_paused_command;
        g_table.build_frame          = r1a_build_frame;
        g_table.extract_entities     = r1a_extract_entities;
        g_table.save_state           = r1a_save_state;
        g_table.load_state           = r1a_load_state;
        g_table.migrate              = nullptr;
        g_table.check_invariants     = r1a_check_invariants;
        g_table.get_outcome_name     = r1a_outcome_name;
        g_table.get_l3_cell_name     = r1a_l3_name;
        g_table.get_l3_required_mask = r1a_l3_required_mask;
        g_table.bot_policy           = r1a_bot_policy;
        g_table.generate_fuzz_event  = r1a_fuzz;
        g_table.extract_step_events  = r1a_extract_step_events;
        g_table.synth_audio_block    = r1a_synth_audio_block;
        g_table.render_cpu_frame     = nullptr;
        g_table.probe_geometry       = nullptr;
        g_table.get_last_error       = r1a_last_error;
        g_inited = true;
    }
    return &g_table;
}
