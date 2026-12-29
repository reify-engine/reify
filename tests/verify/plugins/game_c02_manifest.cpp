// tests/verify/plugins/game_c02_manifest.cpp — Deterministic ABI v3 test plugin for C02
// Tests real external GLB + texture + PBR material + Hangul UI binding and strict SubmissionLedger fault modes.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace {

constexpr uint32_t kModeNormal     = 0u;
constexpr uint32_t kModeOverflow65 = 1u;
constexpr uint32_t kModeBadMesh    = 2u;
constexpr uint32_t kModeBadMat     = 3u;
constexpr uint32_t kModeNanXform   = 4u;
constexpr uint32_t kModeBadUiTex   = 5u;
constexpr uint32_t kModeUnregMesh1 = 6u;

constexpr uint32_t kInvalidMatId   = 0xFFFFFFFFu;
constexpr uint32_t kInstCastRecv   = 3u; // T1_INST_FLAG_CAST_SHADOW | T1_INST_FLAG_RECEIVE_SHADOW

struct alignas(64) C02State {
    uint32_t schema_version;
    uint32_t mode;
    uint64_t seed;
    uint64_t config_xxh3_64;
    uint64_t data_pack_xxh3_64;
    uint64_t tick;
    uint64_t state_hash;
    AeRationalClock clock;
    char     last_error[128];
};

static_assert(alignof(C02State) >= 64);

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

uint64_t hashState(const C02State& s) {
    return ae::core::xxh3_64(&s, offsetof(C02State, state_hash), 0xC0205EEDULL);
}

void c02_get_spec(AeGameSpecV3* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->abi_version          = AE_ABI_VERSION_3;
    out->struct_size          = static_cast<uint32_t>(sizeof(AeGameSpecV3));
    out->layout_hash          = ae_abi_v3_compute_layout_hash();
    out->default_seed         = 20261227ULL;
    out->state_bytes          = static_cast<uint32_t>(sizeof(C02State));
    out->state_align          = static_cast<uint32_t>(alignof(C02State));
    out->state_schema_version = 1u;
    out->max_entities         = 128u;
    out->max_hud_slots        = 4u;
    out->max_events_per_tick  = 16u;
    out->render_width         = 640u;
    out->render_height        = 360u;
    out->l3_required_cells    = 1u;
    out->hash_algorithm       = AE_HASH_ALGO_XXH3_64;
    out->endianness           = AE_ENDIAN_LITTLE;
    out->capability_flags     = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI;
    out->coords               = ae_coord_contract_default();
    out->clock                = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "c02_manifest_demo");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}

int c02_create(uint64_t seed,
               const uint8_t* config_bytes, uint32_t config_len,
               const uint8_t* data_pack_bytes, uint32_t data_pack_len,
               void* out_state) {
    if (!out_state) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<C02State*>(out_state);
    std::memset(s, 0, sizeof(C02State));
    s->schema_version    = 1u;
    s->seed              = seed;
    s->config_xxh3_64    = (config_bytes && config_len > 0u) ? ae::core::xxh3_64(config_bytes, config_len, 0ULL) : 0ULL;
    s->data_pack_xxh3_64 = (data_pack_bytes && data_pack_len > 0u) ? ae::core::xxh3_64(data_pack_bytes, data_pack_len, 0ULL) : 0ULL;
    s->clock             = ae_clock_init_60hz_48khz(0ULL);
    s->mode              = kModeNormal;
    if (config_bytes && config_len > 0u) {
        const std::string cfg(reinterpret_cast<const char*>(config_bytes), config_len);
        if (cfg.find("overflow65") != std::string::npos)       s->mode = kModeOverflow65;
        else if (cfg.find("unreg_mesh1") != std::string::npos) s->mode = kModeUnregMesh1;
        else if (cfg.find("bad_mesh") != std::string::npos)    s->mode = kModeBadMesh;
        else if (cfg.find("bad_mat") != std::string::npos)     s->mode = kModeBadMat;
        else if (cfg.find("nan_xform") != std::string::npos)   s->mode = kModeNanXform;
        else if (cfg.find("bad_ui_tex") != std::string::npos)  s->mode = kModeBadUiTex;
    }
    s->state_hash = hashState(*s);
    return AE_V3_OK;
}

void c02_destroy(void*) {}

int c02_step(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* /*payload_bytes*/, uint32_t /*payload_len*/,
             const AeHostSpeedV3* host_speed,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_res,
             uint32_t* io_res_count) {
    if (!state_buf || !out_sum) return AE_V3_ERR_INVALID_ARG;
    auto* s = static_cast<C02State*>(state_buf);
    if (out_res && io_res_count) {
        const uint32_t cap = *io_res_count;
        const uint32_t n = (event_count < cap) ? event_count : cap;
        for (uint32_t i = 0u; i < n; ++i) {
            std::memset(&out_res[i], 0, sizeof(AeCommandResultV3));
            out_res[i].command_id = events ? events[i].command_id : 0u;
            out_res[i].status     = AE_CMD_ACCEPTED;
        }
        *io_res_count = n;
    }
    const bool paused = host_speed && (host_speed->paused_flag != 0u || host_speed->speed_num == 0u);
    if (!paused) {
        ++s->tick;
    }
    s->state_hash = hashState(*s);

    std::memset(out_sum, 0, sizeof(AeStepSummaryV3));
    out_sum->tick                 = s->tick;
    out_sum->state_hash_64        = s->state_hash;
    out_sum->audio_sample_cursor  = ae_clock_event_sample(&s->clock, static_cast<uint32_t>(s->tick), 0u);
    out_sum->l3_event_mask        = 1ULL;
    out_sum->config_xxh3_64       = s->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = s->data_pack_xxh3_64;
    out_sum->exec_state           = AE_EXEC_RUNNING;
    out_sum->outcome_id           = 0u;
    out_sum->entity_count         = (s->mode == kModeOverflow65) ? 65u : ((s->mode == kModeUnregMesh1) ? 2u : 3u);
    out_sum->speed_num            = host_speed ? host_speed->speed_num : 1u;
    out_sum->speed_den            = (host_speed && host_speed->speed_den > 0u) ? host_speed->speed_den : 1u;
    out_sum->elapsed_ms           = static_cast<int32_t>((s->tick * 1000ULL) / 60ULL);
    out_sum->state_schema_version = s->schema_version;
    return AE_V3_OK;
}

int c02_build_frame(const void* state_buf, const void* /*prev_state*/, double /*alpha*/,
                    const AeFrameRecorderV3* rec, void* rec_ctx) {
    const auto* s = static_cast<const C02State*>(state_buf);
    if (!s || !rec) return AE_V3_ERR_INVALID_ARG;

    if (rec->set_camera) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 1.45f; cam.position[2] = 3.8f;
        cam.target[0]   = 0.0f; cam.target[1]   = 0.45f; cam.target[2]   = 0.0f;
        cam.up[0]       = 0.0f; cam.up[1]       = 1.0f;  cam.up[2]       = 0.0f;
        cam.fov_y_deg   = 42.0f;
        cam.z_near      = 0.1f;
        cam.z_far       = 100.0f;
        cam.width       = 640u;
        cam.height      = 360u;
        cam.aspect      = 640.0f / 360.0f;
        cam.exposure    = 1.12f;
        rec->set_camera(rec_ctx, &cam);
    }

    if (rec->push_light) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u; // directional
        sun.position[0]  = 8.0f; sun.position[1] = 14.0f; sun.position[2] = 10.0f;
        sun.direction[0] = -0.45f; sun.direction[1] = -0.78f; sun.direction[2] = -0.42f;
        sun.color[0]     = 1.0f; sun.color[1] = 0.96f; sun.color[2] = 0.90f;
        sun.intensity    = 3.1f;
        sun.range        = 100.0f;
        rec->push_light(rec_ctx, &sun);

        AeFrameLightV3 fill{};
        fill.light_type  = 1u; // point
        fill.position[0] = -2.2f; fill.position[1] = 1.8f; fill.position[2] = 2.0f;
        fill.radius      = 0.4f;
        fill.range       = 12.0f;
        fill.color[0]    = 0.48f; fill.color[1] = 0.68f; fill.color[2] = 1.0f;
        fill.intensity   = 1.4f;
        rec->push_light(rec_ctx, &fill);
    }

    auto submitInst = [&](uint32_t obj_id, uint32_t mesh_id, uint32_t mat_id,
                          float tx, float ty, float tz, uint64_t cause, bool make_nan = false) {
        if (!rec->push_instance_3d) return;
        AeFrameInstance3DV3 inst{};
        inst.instance_id      = obj_id;
        inst.generation       = 1u;
        inst.mesh_id          = mesh_id;
        inst.material_id      = mat_id;
        inst.skin_pose_offset = kInvalidMatId;
        inst.flags            = kInstCastRecv;
        setIdentityMat4(inst.transform, tx, ty, tz);
        setIdentityMat4(inst.prev_transform, tx, ty, tz);
        if (make_nan) {
            inst.transform[12] = std::numeric_limits<float>::quiet_NaN();
        }
        ae_frame_instance_3d_set_cause(&inst, cause);
        rec->push_instance_3d(rec_ctx, &inst);
    };

    if (s->mode == kModeOverflow65) {
        for (uint32_t i = 0u; i < 65u; ++i) {
            const float x = -3.0f + 0.1f * static_cast<float>(i);
            submitInst(100u + i, 0u, 0u, x, 0.0f, 0.0f, 0xC0201000ULL + i);
        }
    } else if (s->mode == kModeUnregMesh1) {
        // Mesh 0 is registered; mesh 1 is NOT registered in a single-mesh manifest (regression check:
        // must fail closed via dropped_invalid_mesh, never silently drawn as fallback box with status ok!)
        submitInst(101u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0xC0200010ULL);
        submitInst(201u, 1u, 0u, 0.0f, 0.5f, 0.0f, 0xC0200011ULL);
    } else {
        // Ground plane (mesh 0, explicit textured material 0)
        submitInst(101u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0xC0200001ULL);
        // External Avocado.glb (mesh 1, embedded PBR textures & material)
        submitInst(201u, 1u, kInvalidMatId, -0.82f, 0.0f, 0.10f, 0xC0200002ULL);
        // External BoxTextured.glb (mesh 2, embedded PNG texture & material)
        submitInst(202u, 2u, kInvalidMatId,  0.82f, 0.0f, 0.10f, 0xC0200003ULL);

        if (s->mode == kModeBadMesh) {
            submitInst(301u, 999u, 0u, 0.0f, 0.5f, 0.0f, 0xC0200004ULL);
        } else if (s->mode == kModeBadMat) {
            submitInst(302u, 0u, 333u, 0.0f, 0.5f, 0.0f, 0xC0200005ULL);
        } else if (s->mode == kModeNanXform) {
            submitInst(303u, 0u, 0u, 0.0f, 0.5f, 0.0f, 0xC0200006ULL, true);
        }
    }

    if (rec->push_2d_rect) {
        AeFrame2DRectV3 panel{};
        panel.elem_id          = 501u;
        panel.x                = 16.0f;
        panel.y                = 14.0f;
        panel.w                = 480.0f;
        panel.h                = 42.0f;
        panel.fill_rgba8       = 0xD8201812u;
        panel.border_rgba8     = 0xFFE8C870u;
        panel.border_px        = 1.5f;
        panel.corner_radius_px = 6.0f;
        rec->push_2d_rect(rec_ctx, &panel);
    }

    if (rec->push_2d_image) {
        AeFrame2DImageV3 img{};
        img.elem_id    = 502u;
        img.image_id   = (s->mode == kModeBadUiTex) ? 16u : 1u;
        img.x          = 24.0f;
        img.y          = 20.0f;
        img.w          = 28.0f;
        img.h          = 28.0f;
        img.uv_min[0]  = 0.0f; img.uv_min[1] = 0.0f;
        img.uv_max[0]  = 1.0f; img.uv_max[1] = 1.0f;
        img.tint_rgba8 = 0xFFFFFFFFu;
        rec->push_2d_image(rec_ctx, &img);
    }

    if (rec->push_2d_text_utf8) {
        const char* title = "Reify C02 실자산 매니페스트 · Avocado/BoxTextured";
        AeFrame2DTextV3 txt{};
        txt.elem_id       = 503u;
        txt.x             = 62.0f;
        txt.y             = 24.0f;
        txt.max_w         = 420.0f;
        txt.max_h         = 28.0f;
        txt.font_px       = 18.0f;
        txt.color_rgba8   = 0xFFF5F8FFu;
        txt.bg_rgba8      = 0x00000000u;
        txt.text_byte_len = static_cast<uint32_t>(std::strlen(title));
        rec->push_2d_text_utf8(rec_ctx, &txt, title);
    }

    return AE_V3_OK;
}

int c02_extract_entities(const void* state_buf,
                         AeEntityObsHeader* out_hdr,
                         AeEntityObsRecord* out_recs,
                         uint32_t cap) {
    const auto* s = static_cast<const C02State*>(state_buf);
    if (!s || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    std::memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->tick = s->tick;
    out_hdr->entity_count = 1u;
    if (out_recs && cap >= 1u) {
        std::memset(&out_recs[0], 0, sizeof(AeEntityObsRecord));
        out_recs[0].entity_id = 101u;
        out_recs[0].flags     = 1u;
    }
    return AE_V3_OK;
}

int c02_save_state(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    if (!state_buf || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = static_cast<uint32_t>(sizeof(C02State));
    if (!dst) return AE_V3_OK;
    if (cap < sizeof(C02State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, state_buf, sizeof(C02State));
    return AE_V3_OK;
}

int c02_load_state(void* state_buf, const uint8_t* src, uint32_t len) {
    if (!state_buf || !src || len != sizeof(C02State)) return AE_V3_ERR_INVALID_ARG;
    std::memcpy(state_buf, src, sizeof(C02State));
    return AE_V3_OK;
}

int c02_check_invariants(const void* state_buf,
                         const AeStepSummaryV3* /*prev*/,
                         const AeStepSummaryV3* /*curr*/,
                         char* out_violation_id, uint32_t cap) {
    if (!state_buf) return AE_V3_ERR_INVALID_ARG;
    if (out_violation_id && cap > 0u) out_violation_id[0] = '\0';
    return AE_V3_OK;
}

const char* c02_outcome_name(uint32_t) { return "running"; }
const char* c02_l3_name(uint32_t)      { return "cell0"; }
uint64_t    c02_l3_mask(void)          { return 1ULL; }

void c02_bot_policy(const void*, uint32_t, AeInputEventV3* out_ev) {
    if (out_ev) std::memset(out_ev, 0, sizeof(*out_ev));
}

void c02_fuzz_event(const void*, uint64_t, uint32_t, AeInputEventV3* out_ev) {
    if (out_ev) std::memset(out_ev, 0, sizeof(*out_ev));
}

int c02_extract_step_events(const void*,
                            AeHudSlotV2*, uint32_t* io_hud,
                            AeContactEventV2*, uint32_t* io_con,
                            AeAudioEventV3*, uint32_t* io_aud) {
    if (io_hud) *io_hud = 0u;
    if (io_con) *io_con = 0u;
    if (io_aud) *io_aud = 0u;
    return AE_V3_OK;
}

int c02_synth_audio(const void*, uint64_t, uint32_t frames, uint32_t, float* stereo_out) {
    if (stereo_out && frames > 0u) {
        std::memset(stereo_out, 0, static_cast<size_t>(frames) * 2u * sizeof(float));
    }
    return AE_V3_OK;
}

const char* c02_last_error(const void* state_buf) {
    const auto* s = static_cast<const C02State*>(state_buf);
    return s ? s->last_error : "";
}

const AeGameV3 kTable = {
    AE_ABI_VERSION_3,
    static_cast<uint32_t>(sizeof(AeGameV3)),
    ae_abi_v3_compute_layout_hash(),
    static_cast<uint32_t>(sizeof(C02State)),
    static_cast<uint32_t>(alignof(C02State)),
    1u,
    128u,
    16u,
    1u,
    &c02_get_spec,
    &c02_create,
    &c02_destroy,
    &c02_step,
    nullptr,
    &c02_build_frame,
    &c02_extract_entities,
    &c02_save_state,
    &c02_load_state,
    nullptr,
    &c02_check_invariants,
    &c02_outcome_name,
    &c02_l3_name,
    &c02_l3_mask,
    &c02_bot_policy,
    &c02_fuzz_event,
    &c02_extract_step_events,
    &c02_synth_audio,
    nullptr,
    nullptr,
    &c02_last_error,
};

} // namespace

extern "C" const AeGameV3* ae_game_v3_entry(void) {
    return &kTable;
}
