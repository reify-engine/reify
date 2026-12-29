// tests/verify/plugins/game_c03_realtime.cpp — Deterministic ABI v3 plugin for C03 real-time `reify play` proofs.
// Supports:
//   1. Uncommitted amend sentinel checks in build_frame() (action 777 = uncommitted poison, action 778 = committed seal).
//   2. Mouse click/motion (action 10/11/12/13) and parameterized command + payload_bytes (action 20) state/audio/frame branching.
//   3. 3D scene submission compatible with `reify.scene_manifest/1` (mesh_id=0, material_id=0).
//   4. Explicit create_v3() failure diagnostics via get_last_error() on bad config/data_pack.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

constexpr uint64_t kStateMagic       = 0xC0357A7EC0357A7EULL;
constexpr uint32_t kSentinelClean    = 0xC001CAFEu;
constexpr uint32_t kSentinelPoison   = 0xBAD0BEEFu;
constexpr uint32_t kActionPoison     = 777u;
constexpr uint32_t kActionCommitSeal = 778u;
constexpr uint32_t kActionMouseLeft  = 10u;
constexpr uint32_t kActionMouseRight = 11u;
constexpr uint32_t kActionMouseMid   = 12u;
constexpr uint32_t kActionMouseMove  = 13u;
constexpr uint32_t kActionParamCmd   = 20u;
constexpr uint32_t kInvalidSkin      = 0xFFFFFFFFu;
constexpr uint32_t kInstCastRecv     = 3u;

struct alignas(64) C03State {
    uint64_t magic;
    uint32_t schema_version;
    uint32_t sentinel;
    uint64_t seed;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint64_t tick;
    int64_t  score;
    int64_t  mouse_x_milli;
    int64_t  mouse_y_milli;
    uint64_t mouse_clicks;
    uint64_t payload_acc;
    uint64_t last_cause_event_id;
    uint32_t last_cue_id;
    uint32_t pending_audio_count;
    AeAudioEventV3 pending_audio[8];
    AeRationalClock clock;
    uint64_t state_hash;
    char     last_error[160];
};

static_assert(alignof(C03State) >= 64);

uint64_t hashState(const C03State& s) {
    return ae::core::xxh3_64(&s, offsetof(C03State, state_hash), 0xC0305EEDULL);
}

void setIdentityMat4(float m[16], float tx, float ty, float tz) {
    std::memset(m, 0, sizeof(float) * 16);
    m[0]  = 1.0f;
    m[5]  = 1.0f;
    m[10] = 1.0f;
    m[15] = 1.0f;
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
}

void c03_get_spec(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = static_cast<uint32_t>(sizeof(AeGameSpecV3));
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = static_cast<uint32_t>(sizeof(C03State));
    out->state_align          = static_cast<uint32_t>(alignof(C03State));
    out->state_schema_version = 1u;
    out->max_entities         = 32u;
    out->max_hud_slots        = 4u;
    out->max_events_per_tick  = 32u;
    out->render_width         = 320u;
    out->render_height        = 180u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "c03_play_realtime");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

int c03_create(uint64_t seed,
               const uint8_t* config_bytes, uint32_t config_len,
               const uint8_t* data_pack_bytes, uint32_t data_pack_len,
               void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<C03State*>(out_state);
    std::memset(s, 0, sizeof(C03State));
    s->magic          = kStateMagic;
    s->schema_version = 1u;
    s->sentinel       = kSentinelClean;
    s->seed           = seed;
    s->clock          = ae_clock_init_60hz_48khz(0ULL);

    if (config_bytes && config_len > 0u) {
        const std::string cfg(reinterpret_cast<const char*>(config_bytes), config_len);
        if (cfg.find("REJECT_CONFIG") != std::string::npos) {
            std::snprintf(s->last_error, sizeof(s->last_error),
                          "C03_ERR_BAD_CONFIG: invalid tuning knob 'gravity=-99'");
            return AE_V3_ERR_INVALID_ARG;
        }
        s->config_xxh3_64 = ae::core::xxh3_64(config_bytes, config_len, 0ULL);
    }
    if (data_pack_bytes && data_pack_len > 0u) {
        const std::string dp(reinterpret_cast<const char*>(data_pack_bytes), data_pack_len);
        if (dp.find("CORRUPT_PACK") != std::string::npos) {
            std::snprintf(s->last_error, sizeof(s->last_error),
                          "C03_ERR_BAD_DATAPACK: magic header mismatch in pack");
            return AE_V3_ERR_CORRUPT_STATE;
        }
        s->data_pack_xxh3_64 = ae::core::xxh3_64(data_pack_bytes, data_pack_len, 0ULL);
    }

    s->state_hash = hashState(*s);
    return AE_V3_OK;
}

void c03_destroy(void*) {}

void pushAudioCue(C03State* s, uint32_t cueId, uint64_t causeEventId, float gainVal) {
    if (!s || s->pending_audio_count >= 8u) return;
    AeAudioEventV3 ev{};
    ev.sample_time    = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->tick), 0u);
    ev.cue_id         = cueId;
    ev.cause_event_id = causeEventId;
    ev.gain           = gainVal;
    ev.pan            = static_cast<float>(s->mouse_x_milli - 500) * 0.002f;
    ev.pitch          = 1.0f;
    s->pending_audio[s->pending_audio_count++] = ev;
    s->last_cue_id = cueId;
}

int c03_step(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* payload_bytes, uint32_t payload_len,
             const AeHostSpeedV3* host_speed,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_res,
             uint32_t* io_res_count) {
    if (!state_buf || !out_sum) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<C03State*>(state_buf);
    s->pending_audio_count = 0u;

    const bool paused = host_speed && (host_speed->paused_flag != 0u || host_speed->speed_num == 0u);
    const uint32_t resCap = (out_res && io_res_count) ? *io_res_count : 0u;
    uint32_t resWritten = 0u;

    if (!paused) {
        ++s->tick;
    }

    for (uint32_t i = 0u; i < event_count; ++i) {
        const AeInputEventV3& ev = events[i];
        AeCommandResultV3 cr{};
        cr.command_id = ev.command_id;
        cr.status     = AE_CMD_ACCEPTED;

        const uint64_t causeId = (s->tick << 32u) | static_cast<uint64_t>(ev.command_id);
        s->last_cause_event_id = causeId;

        if (ev.action == kActionPoison) {
            s->sentinel = kSentinelPoison;
            s->score -= 999999;
        } else if (ev.action == kActionCommitSeal) {
            s->sentinel = kSentinelClean;
            s->score += 999999 + 1;
        } else if (ev.action == kActionMouseLeft || ev.action == kActionMouseRight || ev.action == kActionMouseMid) {
            s->mouse_x_milli = ev.v[2];
            s->mouse_y_milli = ev.v[3];
            if ((ev.flags & 1u) != 0u) {
                ++s->mouse_clicks;
                const int64_t mult = (ev.action == kActionMouseLeft) ? 10 : ((ev.action == kActionMouseRight) ? 30 : 20);
                s->score += mult + ev.v[2] * 3 + ev.v[3] * 7;
                pushAudioCue(s, 1u, causeId, 0.75f);
            } else {
                s->score += 1;
            }
        } else if (ev.action == kActionMouseMove) {
            s->mouse_x_milli = ev.v[2];
            s->mouse_y_milli = ev.v[3];
            s->score += 2;
        } else if (ev.action == kActionParamCmd) {
            s->score += ev.v[0] * 100 + ev.v[1] * 11 + ev.v[2] * 3 + ev.v[3];
            if (ev.payload_len > 0u) {
                if (!payload_bytes || ev.payload_offset + ev.payload_len > payload_len) {
                    cr.status      = AE_CMD_REJECTED;
                    cr.reject_code = 1u;
                } else {
                    const uint64_t ph = ae::core::xxh3_64(
                        payload_bytes + ev.payload_offset, ev.payload_len, 0xA5A5ULL);
                    s->payload_acc ^= ph;
                    s->score += static_cast<int64_t>(ph & 0xFFFFULL);
                }
            }
            pushAudioCue(s, 2u, causeId, 0.82f);
        } else {
            s->score += static_cast<int64_t>(ev.action) * 5 + ev.v[0];
            pushAudioCue(s, 3u, causeId, 0.68f);
        }

        if (out_res && resWritten < resCap) {
            out_res[resWritten++] = cr;
        }
    }
    if (io_res_count) *io_res_count = resWritten;

    s->state_hash = hashState(*s);

    std::memset(out_sum, 0, sizeof(AeStepSummaryV3));
    out_sum->tick                 = s->tick;
    out_sum->state_hash_64        = s->state_hash;
    out_sum->audio_sample_cursor  = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->tick), 0u);
    out_sum->l3_event_mask        = 1ULL;
    out_sum->config_xxh3_64       = s->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = s->data_pack_xxh3_64;
    out_sum->exec_state           = paused ? AE_EXEC_PAUSED : AE_EXEC_RUNNING;
    out_sum->outcome_id           = 0u;
    out_sum->entity_count         = 2u;
    out_sum->command_result_count = resWritten;
    out_sum->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_sum->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

int c03_build_frame(const void* state_buf, const void* prev_state_buf, double alpha,
                    const AeFrameRecorderV3* rec, void* rec_ctx) {
    const auto* s = static_cast<const C03State*>(state_buf);
    const auto* p = static_cast<const C03State*>(prev_state_buf);
    if (!s || !p || !rec) return AE_V3_ERR_INVALID_ARG;

    // Validate snapshot integrity inside build_frame itself:
    // encode any corruption/poison into the first 2D rect color_rgba8 so the render thread catches it deterministically.
    const bool magicOk    = (s->magic == kStateMagic && p->magic == kStateMagic);
    const bool hashOk     = (s->state_hash == hashState(*s) && p->state_hash == hashState(*p));
    const bool tickPairOk = (s->tick == p->tick || s->tick == p->tick + 1u);
    const bool cleanOk    = (s->sentinel == kSentinelClean && p->sentinel == kSentinelClean);
    uint32_t diagCode = 0u;
    if (!magicOk)    diagCode |= 1u;
    if (!hashOk)     diagCode |= 2u;
    if (!tickPairOk) diagCode |= 4u;
    if (!cleanOk)    diagCode |= 8u;

    const float tInterp = static_cast<float>(p->tick) +
                          static_cast<float>(alpha) * static_cast<float>(s->tick - p->tick);

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 1.6f; cam.position[2] = 4.2f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.4f; cam.target[2]   = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f; cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 45.0f;
        cam.z_near      = 0.1f;
        cam.z_far       = 100.0f;
        cam.width       = 320u;
        cam.height      = 180u;
        cam.aspect      = 320.0f / 180.0f;
        cam.exposure    = 1.1f;
        rec->set_camera(rec_ctx, &cam);
    }

    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.position[0]  = 6.0f; sun.position[1] = 12.0f; sun.position[2] = 8.0f;
        sun.direction[0] = -0.4f; sun.direction[1] = -0.8f; sun.direction[2] = -0.4f;
        sun.color[0]     = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.92f;
        sun.intensity    = 2.8f;
        sun.range        = 100.0f;
        rec->push_light(rec_ctx, &sun);
    }

    if (rec->push_instance_3d) {
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = 1u;
        inst.generation       = 1u;
        inst.mesh_id          = 0u;
        inst.material_id      = 0u;
        inst.skin_pose_offset = kInvalidSkin;
        inst.flags            = kInstCastRecv;
        const float px = static_cast<float>(s->mouse_x_milli - 500) * 0.002f + tInterp * 0.01f;
        const float py = 0.5f + static_cast<float>(s->score % 17) * 0.02f;
        setIdentityMat4(inst.transform, px, py, 0.0f);
        rec->push_instance_3d(rec_ctx, &inst);
    }

    if (rec->push_2d_rect) {
        AeFrame2DRectV3 r{};
        r.elem_id    = static_cast<uint32_t>(s->tick);
        r.x          = 8.0f + static_cast<float>(s->mouse_x_milli) * 0.05f;
        r.y          = 8.0f + static_cast<float>(s->mouse_y_milli) * 0.05f;
        r.w          = 120.0f;
        r.h          = 24.0f;
        r.fill_rgba8 = (diagCode == 0u) ? s->sentinel : (0xFF000000u | diagCode);
        rec->push_2d_rect(rec_ctx, &r);
    }

    if (rec->push_2d_text_utf8) {
        char buf[96]{};
        const int n = std::snprintf(buf, sizeof(buf), "T=%llu S=%lld M=%lld,%lld",
                                    static_cast<unsigned long long>(s->tick),
                                    static_cast<long long>(s->score),
                                    static_cast<long long>(s->mouse_x_milli),
                                    static_cast<long long>(s->mouse_y_milli));
        if (n > 0) {
            AeFrame2DTextV3 td{};
            td.elem_id       = 2u;
            td.x             = 12.0f;
            td.y             = 12.0f;
            td.font_px       = 16.0f;
            td.color_rgba8   = 0xFFFFFFFFu;
            td.text_byte_len = static_cast<uint32_t>(n);
            ae_frame_2d_text_set_cause(&td, s->last_cause_event_id);
            rec->push_2d_text_utf8(rec_ctx, &td, buf);
        }
    }

    if (rec->push_audio_event) {
        for (uint32_t i = 0u; i < s->pending_audio_count; ++i) {
            rec->push_audio_event(rec_ctx, &s->pending_audio[i]);
        }
    }

    return (diagCode == 0u) ? AE_V3_OK : AE_V3_ERR_CORRUPT_STATE;
}

int c03_extract_entities(const void* state_buf,
                         AeEntityObsHeader* out_hdr,
                         AeEntityObsRecord* out_recs,
                         uint32_t cap) {
    const auto* s = static_cast<const C03State*>(state_buf);
    if (!s || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    std::memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->tick          = s->tick;
    out_hdr->state_hash_64 = s->state_hash;
    out_hdr->entity_count  = 1u;
    if (out_recs && cap >= 1u) {
        std::memset(&out_recs[0], 0, sizeof(AeEntityObsRecord));
        out_recs[0].entity_id = 1u;
        out_recs[0].pos_um[0] = s->mouse_x_milli;
        out_recs[0].pos_um[1] = s->mouse_y_milli;
        out_recs[0].pos_um[2] = s->score;
    }
    return AE_V3_OK;
}

int c03_extract_step_events(const void* state_buf,
                            AeHudSlotV2* /*out_hud*/, uint32_t* io_hud_cnt,
                            AeContactEventV2* /*out_contacts*/, uint32_t* io_contact_cnt,
                            AeAudioEventV3* out_audio, uint32_t* io_audio_cnt) {
    const auto* s = static_cast<const C03State*>(state_buf);
    if (!s) return AE_V3_ERR_INVALID_ARG;
    if (io_hud_cnt) *io_hud_cnt = 0u;
    if (io_contact_cnt) *io_contact_cnt = 0u;
    if (out_audio && io_audio_cnt) {
        const uint32_t n = (*io_audio_cnt < s->pending_audio_count) ? *io_audio_cnt : s->pending_audio_count;
        for (uint32_t i = 0u; i < n; ++i) out_audio[i] = s->pending_audio[i];
        *io_audio_cnt = n;
    }
    return AE_V3_OK;
}

int c03_synth_audio_block(const void* state_buf,
                          uint64_t start_sample,
                          uint32_t num_frames,
                          uint32_t sample_hz,
                          float* out_stereo_f32) {
    const auto* s = static_cast<const C03State*>(state_buf);
    if (!s || !out_stereo_f32 || sample_hz == 0u) return AE_V3_ERR_INVALID_ARG;
    // Pure integer-derived deterministic triangle wave (0 libm transcendentals) that depends on score & payload_acc.
    const uint64_t period = 64u + (static_cast<uint64_t>(s->score < 0 ? -s->score : s->score) % 96u) +
                            (s->payload_acc & 0x3Fu);
    for (uint32_t i = 0u; i < num_frames; ++i) {
        const uint64_t phase = (start_sample + i) % period;
        const float tri = (static_cast<float>(phase) / static_cast<float>(period)) * 0.25f - 0.125f;
        out_stereo_f32[i * 2u]      = tri;
        out_stereo_f32[i * 2u + 1u] = -tri;
    }
    return AE_V3_OK;
}

int c03_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state_buf || !dst || !out_len || cap < sizeof(C03State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state_buf, sizeof(C03State));
    *out_len = static_cast<uint32_t>(sizeof(C03State));
    return AE_V3_OK;
}

int c03_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    if (!state_buf || !src || len != sizeof(C03State)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state_buf, src, sizeof(C03State));
    return AE_V3_OK;
}

const char* c03_get_last_error(const void* state_buf) {
    const auto* s = static_cast<const C03State*>(state_buf);
    return s ? s->last_error : "";
}

const char* c03_get_outcome_name(uint32_t outcome_id) {
    return (outcome_id == 0u) ? "ongoing" : "finished";
}

AeGameV3 g_c03_table{};
bool g_c03_init = false;

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_c03_init) {
        std::memset(&g_c03_table, 0, sizeof(g_c03_table));
        g_c03_table.abi_version          = AE_ABI_VERSION_3;
        g_c03_table.struct_size          = static_cast<uint32_t>(sizeof(AeGameV3));
        g_c03_table.layout_hash          = ae_abi_v3_compute_layout_hash();
        g_c03_table.state_bytes          = static_cast<uint32_t>(sizeof(C03State));
        g_c03_table.state_align          = static_cast<uint32_t>(alignof(C03State));
        g_c03_table.state_schema_version = 1u;
        g_c03_table.max_entities         = 32u;
        g_c03_table.max_events_per_tick  = 32u;
        g_c03_table.get_spec             = c03_get_spec;
        g_c03_table.create_v3            = c03_create;
        g_c03_table.destroy              = c03_destroy;
        g_c03_table.step_v3              = c03_step;
        g_c03_table.build_frame          = c03_build_frame;
        g_c03_table.extract_entities     = c03_extract_entities;
        g_c03_table.extract_step_events  = c03_extract_step_events;
        g_c03_table.synth_audio_block    = c03_synth_audio_block;
        g_c03_table.save_state           = c03_save_state;
        g_c03_table.load_state           = c03_load_state;
        g_c03_table.get_outcome_name     = c03_get_outcome_name;
        g_c03_table.get_last_error       = c03_get_last_error;
        g_c03_init = true;
    }
    return &g_c03_table;
}
