// src/verify/plugin_bridge.cpp — Native ABI v3 Plugin Loader + Lossless V2->V3 & V1->V3 Up-Adapters.
// All lossy V2->V1 downgrade paths and fake Depth=1.0 / ObjectID=1 fills have been permanently deleted.

#include "ae/plugin_loader.hpp"
#include "ae/core/hash.hpp"
#include "ae/rules_v2_adapter.hpp"
#include "ae/sha256.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace ae {

namespace {

inline void* osDlOpen(const char* path) {
#if defined(_WIN32)
    return static_cast<void*>(::LoadLibraryA(path));
#else
    ::dlerror();
    if (!path || path[0] == '\0') return nullptr;
    std::string resolved(path);
    {
        std::error_code ec;
        const std::filesystem::path p(path);
        const bool has_sep = (resolved.find('/') != std::string::npos || resolved.find('\\') != std::string::npos);
        if (has_sep || std::filesystem::exists(p, ec)) {
            const std::filesystem::path abs_p = std::filesystem::absolute(p, ec);
            if (!ec) {
                std::error_code ec2;
                const std::filesystem::path can_p = std::filesystem::weakly_canonical(abs_p, ec2);
                resolved = (!ec2 && !can_p.empty()) ? can_p.string() : abs_p.string();
            }
        }
    }
    return ::dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* osDlSym(void* h, const char* sym) {
#if defined(_WIN32)
    FARPROC fp = ::GetProcAddress(static_cast<HMODULE>(h), sym);
    void* out = nullptr;
    std::memcpy(&out, &fp, sizeof(out));
    return out;
#else
    ::dlerror();
    return ::dlsym(h, sym);
#endif
}

inline void osDlClose(void* h) {
    if (!h) return;
#if defined(_WIN32)
    ::FreeLibrary(static_cast<HMODULE>(h));
#else
    ::dlclose(h);
#endif
}

inline std::string osDlErrorSafe() {
#if defined(_WIN32)
    return "win32_error_" + std::to_string(::GetLastError());
#else
    return GamePlugin::captureDlErrorSafe();
#endif
}

constexpr uint64_t kV2UpMagic       = 0x4145563255505633ULL; // "AEV2UPV3"
constexpr uint64_t kV1UpMagic       = 0x4145563155505633ULL; // "AEV1UPV3"
constexpr uint64_t kV2SaveWrapMagic = 0x4145563253415645ULL; // "AEV2SAVE"
constexpr uint64_t kV1SaveWrapMagic = 0x4145563153415645ULL; // "AEV1SAVE"
constexpr uint64_t kConfigHashSeed  = 0ULL; // Standard canonical unseeded XXH3-64
constexpr uint64_t kDataPackSeed    = 0ULL; // Standard canonical unseeded XXH3-64
constexpr size_t   kMaxUpSlots      = 32;

struct V2SaveWrapHeader {
    uint64_t        magic = kV2SaveWrapMagic;
    uint32_t        version = 1u;
    uint32_t        has_prev = 0u;
    uint32_t        inner_len = 0u;
    uint32_t        reserved = 0u;
    AeStepSummaryV2 prev_v2{};
    AeStepSummaryV2 curr_v2{};
};

struct V1SaveWrapHeader {
    uint64_t     magic = kV1SaveWrapMagic;
    uint32_t     version = 1u;
    uint32_t     has_prev = 0u;
    uint32_t     last_contact_count = 0u;
    uint32_t     last_audio_count = 0u;
    uint32_t     last_hud_count = 0u;
    uint32_t     inner_len = 0u;
    AeStateFrame prev_v1{};
    AeStateFrame curr_v1{};
    AeContact    last_contacts[AE_ABI_MAX_CONTACTS]{};
    AeAudioEvent last_audio[AE_ABI_MAX_AUDIO_EVENTS]{};
    AeHudSlot    last_hud[AE_ABI_HUD_SLOTS]{};
};

inline size_t alignUpPow2(size_t val, size_t align) {
    return (val + align - 1u) & ~(align - 1u);
}

inline uint64_t hashOpaqueBytes(const uint8_t* ptr, uint32_t len, uint64_t seed) {
    if (!ptr || len == 0u) return 0ULL;
    return ae::core::xxh3_64(ptr, static_cast<size_t>(len), seed);
}

inline void mapLegacyPhaseToV3(uint32_t legacy_phase, uint32_t& out_exec_state, uint32_t& out_outcome_id) {
    switch (legacy_phase) {
        case AE_PHASE_RUNNING:
            out_exec_state = AE_EXEC_RUNNING;
            out_outcome_id = 0u;
            break;
        case AE_PHASE_P0_WIN:
            out_exec_state = AE_EXEC_FINISHED;
            out_outcome_id = 1u;
            break;
        case AE_PHASE_P1_WIN:
            out_exec_state = AE_EXEC_FINISHED;
            out_outcome_id = 2u;
            break;
        case AE_PHASE_DRAW:
            out_exec_state = AE_EXEC_FINISHED;
            out_outcome_id = 3u;
            break;
        case AE_PHASE_DEADLOCK:
            out_exec_state = AE_EXEC_ERROR;
            out_outcome_id = 4u;
            break;
        default:
            out_exec_state = AE_EXEC_FINISHED;
            out_outcome_id = legacy_phase;
            break;
    }
}

const char* legacyOutcomeName(uint32_t outcome_id) {
    switch (outcome_id) {
        case 0u: return "none";
        case 1u: return "p0_win";
        case 2u: return "p1_win";
        case 3u: return "draw";
        case 4u: return "deadlock";
        default: return "unknown";
    }
}

// =========================================================================
// Lossless V2 -> V3 Up-Adapter Envelope (ZERO downgrade to V1!)
// =========================================================================
struct alignas(64) V2UpEnvelope {
    uint64_t        magic = 0;
    const AeGameV2* v2 = nullptr;
    AeGameSpecV2    spec_v2{};
    uint32_t        inner_offset = 0;
    uint32_t        inner_bytes = 0;
    uint32_t        inner_align = 64;
    uint32_t        has_prev = 0;
    uint32_t        is_rules_v1 = 0;
    uint32_t        reserved_pad = 0;
    uint64_t        seed = 0;
    uint64_t        config_xxh3_64 = 0;
    uint64_t        data_pack_xxh3_64 = 0;
    AeStepSummaryV2 prev_v2{};
    AeStepSummaryV2 curr_v2{};
};

inline void* v2EnvInner(void* outer) {
    auto* env = static_cast<V2UpEnvelope*>(outer);
    if (!env || env->magic != kV2UpMagic) return nullptr;
    return static_cast<uint8_t*>(outer) + env->inner_offset;
}

inline const void* v2EnvInnerConst(const void* outer) {
    const auto* env = static_cast<const V2UpEnvelope*>(outer);
    if (!env || env->magic != kV2UpMagic) return nullptr;
    return static_cast<const uint8_t*>(outer) + env->inner_offset;
}

void v2UpDestroy(void* state_buf) {
    auto* env = static_cast<V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2) return;
    env->v2->destroy(v2EnvInner(state_buf));
    env->magic = 0;
}

int v2UpStep(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* payload_bytes, uint32_t payload_len,
             const AeHostSpeedV3* host_speed,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_cmd_results,
             uint32_t* io_cmd_result_count) {
    auto* env = static_cast<V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !out_sum) return AE_V3_ERR_INVALID_ARG;

    const AeHostSpeedV3 spd = host_speed ? *host_speed : ae_host_speed_v3_make(1u, 1u);
    if (!ae_host_speed_v3_is_valid(&spd)) return AE_V3_ERR_INVALID_ARG;

    // A198: Legacy V2/RulesV1 ABI cannot consume arbitrary V3 binary payloads.
    if (payload_len > 0u || (payload_bytes != nullptr && payload_len > 0u)) {
        return AE_V3_ERR_INVALID_ARG;
    }
    if (event_count > 0u && !events) return AE_V3_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < event_count; ++i) {
        if (events[i].payload_len > 0u) return AE_V3_ERR_INVALID_ARG;
    }

    // Paused host speed: do not advance V2 sim tick
    if (spd.paused_flag != 0u) {
        std::memset(out_sum, 0, sizeof(*out_sum));
        out_sum->tick                = env->curr_v2.tick;
        out_sum->state_hash_64       = env->curr_v2.state_hash_64;
        out_sum->audio_sample_cursor = env->curr_v2.audio_sample_cursor;
        out_sum->l3_event_mask       = env->curr_v2.l3_event_mask;
        out_sum->config_xxh3_64      = env->config_xxh3_64;
        out_sum->data_pack_xxh3_64   = env->data_pack_xxh3_64;
        out_sum->exec_state          = AE_EXEC_PAUSED;
        out_sum->outcome_id          = 0u;
        out_sum->entity_count        = env->curr_v2.entity_count;
        out_sum->speed_num           = spd.speed_num;
        out_sum->speed_den           = spd.speed_den;
        out_sum->state_schema_version = 1u;
        if (io_cmd_result_count) *io_cmd_result_count = 0u;
        return AE_V3_OK;
    }

    if (out_cmd_results && io_cmd_result_count && events && event_count > 0u && *io_cmd_result_count < event_count) {
        return AE_V3_ERR_TRUNCATION;
    }

    std::vector<AeInputFrameV2> in2;
    in2.reserve(std::max<uint32_t>(1u, event_count));
    if (events && event_count > 0u) {
        for (uint32_t i = 0; i < event_count; ++i) {
            // A247/A248: Checked lossless conversion into AeInputFrameV2 (no silent clamping or truncation).
            if (events[i].action > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
                events[i].flags > 0xFFFFu) {
                return AE_V3_ERR_INVALID_ARG;
            }
            AeInputFrameV2 f{};
            f.tick    = events[i].tick;
            f.code    = static_cast<int32_t>(events[i].action);
            f.buttons = static_cast<uint16_t>(events[i].flags);
            if (env->is_rules_v1 != 0u) {
                // RulesV1 carries up to 4 int32 arguments directly in args[0..3].
                for (int k = 0; k < 4; ++k) {
                    if (events[i].v[k] < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
                        events[i].v[k] > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                        return AE_V3_ERR_INVALID_ARG;
                    }
                    f.args[k] = static_cast<int32_t>(events[i].v[k]);
                }
            } else {
                if (events[i].v[0] < -128 || events[i].v[0] > 127 ||
                    events[i].v[1] < -128 || events[i].v[1] > 127 ||
                    events[i].v[2] < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
                    events[i].v[2] > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
                    events[i].v[3] < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
                    events[i].v[3] > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                    return AE_V3_ERR_INVALID_ARG;
                }
                f.move_x  = static_cast<int8_t>(events[i].v[0]);
                f.move_z  = static_cast<int8_t>(events[i].v[1]);
                f.args[0] = static_cast<int32_t>(events[i].v[2]);
                f.args[1] = static_cast<int32_t>(events[i].v[3]);
            }
            in2.push_back(f);
        }
    } else {
        AeInputFrameV2 f{};
        f.tick = env->curr_v2.tick;
        in2.push_back(f);
    }

    if (env->has_prev) env->prev_v2 = env->curr_v2;
    AeStepSummaryV2 sum2{};
    int rc = env->v2->step(v2EnvInner(state_buf), in2.data(), static_cast<uint32_t>(in2.size()), &sum2);
    if (rc != 0) return rc;
    env->curr_v2 = sum2;
    env->has_prev = 1u;

    uint32_t res_written = 0u;
    if (out_cmd_results && io_cmd_result_count && events && event_count > 0u) {
        for (uint32_t i = 0; i < event_count; ++i) {
            std::memset(&out_cmd_results[i], 0, sizeof(AeCommandResultV3));
            out_cmd_results[i].command_id = events[i].command_id;
            out_cmd_results[i].status     = AE_CMD_ACCEPTED;
        }
        res_written = event_count;
    }
    if (io_cmd_result_count) *io_cmd_result_count = res_written;

    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = sum2.tick;
    out_sum->state_hash_64        = sum2.state_hash_64;
    out_sum->audio_sample_cursor  = sum2.audio_sample_cursor;
    out_sum->l3_event_mask        = sum2.l3_event_mask;
    out_sum->config_xxh3_64       = env->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = env->data_pack_xxh3_64;
    mapLegacyPhaseToV3(sum2.phase, out_sum->exec_state, out_sum->outcome_id);
    out_sum->entity_count         = sum2.entity_count;
    out_sum->audio_blocks_due     = sum2.audio_blocks_due;
    out_sum->sub_sim_stepped      = sum2.sub_sim_stepped;
    out_sum->command_result_count = res_written;
    out_sum->violation_flags      = sum2.violation_flags;
    out_sum->status_flags         = sum2.status_flags;
    out_sum->speed_num            = spd.speed_num;
    out_sum->speed_den            = spd.speed_den;
    out_sum->elapsed_ms           = sum2.elapsed_ms;
    out_sum->state_schema_version = 1u;
    return AE_V3_OK;
}

int v2UpExtractEntities(const void* state_buf,
                        AeEntityObsHeader* out_hdr,
                        AeEntityObsRecord* out_recs,
                        uint32_t cap) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !env->v2->extract_entities) return AE_V3_ERR_INVALID_ARG;
    return env->v2->extract_entities(v2EnvInnerConst(state_buf), out_hdr, out_recs, cap);
}

int v2UpSaveState(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !out_len) return AE_V3_ERR_INVALID_ARG;
    const uint32_t hdr_sz = static_cast<uint32_t>(sizeof(V2SaveWrapHeader));
    if (!dst || cap < hdr_sz) {
        uint32_t inner_need = 0u;
        (void)env->v2->snapshot_save(v2EnvInnerConst(state_buf), nullptr, &inner_need);
        *out_len = hdr_sz + inner_need;
        return AE_V3_ERR_TRUNCATION;
    }
    uint32_t inner_io = cap - hdr_sz;
    int rc = env->v2->snapshot_save(v2EnvInnerConst(state_buf), dst + hdr_sz, &inner_io);
    if (rc != 0) {
        *out_len = hdr_sz + inner_io;
        return rc;
    }
    V2SaveWrapHeader hdr{};
    hdr.magic     = kV2SaveWrapMagic;
    hdr.version   = 1u;
    hdr.has_prev  = env->has_prev;
    hdr.inner_len = inner_io;
    hdr.prev_v2   = env->prev_v2;
    hdr.curr_v2   = env->curr_v2;
    std::memcpy(dst, &hdr, hdr_sz);
    *out_len = hdr_sz + inner_io;
    return AE_V3_OK;
}

int v2UpLoadState(void* state_buf, const uint8_t* src, uint32_t len) {
    auto* env = static_cast<V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !src) return AE_V3_ERR_INVALID_ARG;
    const uint32_t hdr_sz = static_cast<uint32_t>(sizeof(V2SaveWrapHeader));
    if (len >= hdr_sz) {
        V2SaveWrapHeader hdr{};
        std::memcpy(&hdr, src, hdr_sz);
        if (hdr.magic == kV2SaveWrapMagic && hdr.version == 1u &&
            static_cast<uint64_t>(hdr_sz) + hdr.inner_len == static_cast<uint64_t>(len)) {
            int rc = env->v2->snapshot_load(v2EnvInner(state_buf), src + hdr_sz, hdr.inner_len);
            if (rc != 0) return rc;
            env->has_prev = hdr.has_prev;
            env->prev_v2  = hdr.prev_v2;
            env->curr_v2  = hdr.curr_v2;
            return AE_V3_OK;
        }
    }
    // Raw legacy V2 snapshot bytes: restore inner bytes and rebuild/reset outer metadata cleanly (A205).
    int rc = env->v2->snapshot_load(v2EnvInner(state_buf), src, len);
    if (rc != 0) return rc;
    env->has_prev = 0u;
    env->prev_v2  = AeStepSummaryV2{};
    env->curr_v2  = AeStepSummaryV2{};
    if (env->v2->extract_entities) {
        AeEntityObsHeader hdr{};
        if (env->v2->extract_entities(v2EnvInnerConst(state_buf), &hdr, nullptr, 0u) == 0 ||
            hdr.magic == AE_ENTITY_OBS_MAGIC) {
            env->curr_v2.tick          = hdr.tick;
            env->curr_v2.state_hash_64 = hdr.state_hash_64;
            env->curr_v2.entity_count  = hdr.entity_count;
        }
    }
    return AE_V3_OK;
}

int v2UpCheckInvariants(const void* state_buf,
                        const AeStepSummaryV3* prev,
                        const AeStepSummaryV3* /*curr*/,
                        char* out_viol, uint32_t cap) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !env->v2->check_invariants) return AE_V3_ERR_INVALID_ARG;
    const AeStepSummaryV2* prev2 = (prev != nullptr && env->has_prev) ? &env->prev_v2 : nullptr;
    return env->v2->check_invariants(v2EnvInnerConst(state_buf), prev2, &env->curr_v2, out_viol, cap);
}

void v2UpBotPolicy(const void* state_buf, uint32_t side, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (env && env->magic == kV2UpMagic && env->v2 && env->v2->bot_policy) {
        AeInputFrameV2 in2{};
        env->v2->bot_policy(v2EnvInnerConst(state_buf), side, &in2);
        out_ev->tick   = in2.tick;
        out_ev->source = side;
        out_ev->action = static_cast<uint32_t>(in2.code);
        out_ev->flags  = in2.buttons;
        if (env->is_rules_v1 != 0u) {
            out_ev->v[0] = in2.args[0];
            out_ev->v[1] = in2.args[1];
            out_ev->v[2] = in2.args[2];
            out_ev->v[3] = in2.args[3];
        } else {
            out_ev->v[0] = in2.move_x;
            out_ev->v[1] = in2.move_z;
            out_ev->v[2] = in2.args[0];
            out_ev->v[3] = in2.args[1];
        }
    }
}

void v2UpFuzzEvent(const void* state_buf, uint64_t rng_val, uint32_t style, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (env && env->magic == kV2UpMagic && env->v2 && env->v2->ext && env->v2->ext->generate_fuzz_input) {
        AeInputFrameV2 in2{};
        env->v2->ext->generate_fuzz_input(v2EnvInnerConst(state_buf), rng_val, style, &in2);
        out_ev->tick   = in2.tick;
        out_ev->action = static_cast<uint32_t>(in2.code);
        out_ev->flags  = in2.buttons;
        if (env->is_rules_v1 != 0u) {
            out_ev->v[0] = in2.args[0];
            out_ev->v[1] = in2.args[1];
            out_ev->v[2] = in2.args[2];
            out_ev->v[3] = in2.args[3];
        } else {
            out_ev->v[0] = in2.move_x;
            out_ev->v[1] = in2.move_z;
            out_ev->v[2] = in2.args[0];
            out_ev->v[3] = in2.args[1];
        }
        return;
    }
    out_ev->v[0]  = static_cast<int64_t>((rng_val % 3ULL) - 1);
    out_ev->flags = static_cast<uint32_t>((rng_val >> 8) & 0x3Fu);
}

int v2UpExtractStepEvents(const void* state_buf,
                          AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                          AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                          AeAudioEventV3* out_audio, uint32_t* io_audio_count) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !env->v2->ext || !env->v2->ext->extract_step_events) {
        return AE_V3_ERR_UNSUPPORTED_VER;
    }
    AeAudioEventV2 a2[AE_ABI_MAX_AUDIO_EVENTS]{};
    uint32_t acap = (io_audio_count && out_audio) ? std::min(*io_audio_count, uint32_t(AE_ABI_MAX_AUDIO_EVENTS)) : 0u;
    int rc = env->v2->ext->extract_step_events(v2EnvInnerConst(state_buf),
                                               out_hud, io_hud_count,
                                               out_contacts, io_contact_count,
                                               acap > 0u ? a2 : nullptr, &acap);
    if (rc != 0) return rc;
    if (out_audio && io_audio_count) {
        if (acap > *io_audio_count) {
            *io_audio_count = acap;
            return AE_V3_ERR_TRUNCATION;
        }
        for (uint32_t i = 0; i < acap; ++i) {
            std::memset(&out_audio[i], 0, sizeof(AeAudioEventV3));
            out_audio[i].sample_time    = a2[i].sample_time;
            out_audio[i].cause_event_id = 0ULL; // A203: V2 carries no causal ID; preserve unknown provenance (0)
            out_audio[i].cue_id         = a2[i].cue_id;
            out_audio[i].bus_id         = a2[i].bus_id;
            out_audio[i].gain           = a2[i].gain;
            out_audio[i].pan            = a2[i].pan;
            out_audio[i].pitch          = a2[i].pitch;
            out_audio[i].flags          = a2[i].flags;
        }
        *io_audio_count = acap;
    }
    return AE_V3_OK;
}

int v2UpSynthAudio(const void* state_buf, uint64_t start_sample,
                   uint32_t frames, uint32_t sample_hz, float* stereo_f32_out) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !stereo_f32_out) return AE_V3_ERR_INVALID_ARG;
    if (!env->v2->ext || !env->v2->ext->synth_audio_block) return AE_V3_ERR_UNSUPPORTED_VER;
    return env->v2->ext->synth_audio_block(v2EnvInnerConst(state_buf), start_sample, frames, sample_hz, stereo_f32_out);
}

int v2UpRenderCpu(const void* state_buf, uint32_t w, uint32_t h, uint8_t* rgba8) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2 || !env->v2->ext || !env->v2->ext->render_cpu_frame) {
        return AE_V3_ERR_INVALID_ARG;
    }
    return env->v2->ext->render_cpu_frame(v2EnvInnerConst(state_buf), w, h, rgba8);
}

int v2UpProbeGeo(const void* state_buf, double* min_clear, uint32_t* interpen) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (!env || env->magic != kV2UpMagic || !env->v2) return AE_V3_ERR_INVALID_ARG;
    if (!env->v2->ext || !env->v2->ext->probe_geometry) {
        return AE_V3_ERR_UNSUPPORTED_VER;
    }
    return env->v2->ext->probe_geometry(v2EnvInnerConst(state_buf), min_clear, interpen);
}

const char* v2UpLastError(const void* state_buf) {
    const auto* env = static_cast<const V2UpEnvelope*>(state_buf);
    if (env && env->magic == kV2UpMagic && env->v2 && env->v2->get_last_error) {
        return env->v2->get_last_error(v2EnvInnerConst(state_buf));
    }
    return "";
}

// =========================================================================
// Lossless V1 -> V3 Up-Adapter Envelope (for legacy V1 test plugins only)
// =========================================================================
struct alignas(64) V1UpEnvelope {
    uint64_t        magic = 0;
    const AeGameV1* v1 = nullptr;
    AeGameSpec      spec_v1{};
    uint32_t        inner_offset = 0;
    uint32_t        inner_bytes = 0;
    uint32_t        has_prev = 0;
    uint32_t        last_contact_count = 0;
    uint32_t        last_audio_count = 0;
    uint32_t        last_hud_count = 0;
    uint64_t        seed = 0;
    uint64_t        config_xxh3_64 = 0;
    uint64_t        data_pack_xxh3_64 = 0;
    AeStateFrame    prev_v1{};
    AeStateFrame    curr_v1{};
    AeContact       last_contacts[AE_ABI_MAX_CONTACTS]{};
    AeAudioEvent    last_audio[AE_ABI_MAX_AUDIO_EVENTS]{};
    AeHudSlot       last_hud[AE_ABI_HUD_SLOTS]{};
};

inline void* v1EnvInner(void* outer) {
    auto* env = static_cast<V1UpEnvelope*>(outer);
    if (!env || env->magic != kV1UpMagic) return nullptr;
    return static_cast<uint8_t*>(outer) + env->inner_offset;
}

inline const void* v1EnvInnerConst(const void* outer) {
    const auto* env = static_cast<const V1UpEnvelope*>(outer);
    if (!env || env->magic != kV1UpMagic) return nullptr;
    return static_cast<const uint8_t*>(outer) + env->inner_offset;
}

void v1UpDestroy(void* state_buf) {
    auto* env = static_cast<V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1) return;
    env->v1->destroy(v1EnvInner(state_buf));
    env->magic = 0;
}

int v1UpStep(void* state_buf,
             const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* payload_bytes, uint32_t payload_len,
             const AeHostSpeedV3* host_speed,
             AeStepSummaryV3* out_sum,
             AeCommandResultV3* out_cmd_results,
             uint32_t* io_cmd_result_count) {
    auto* env = static_cast<V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1 || !out_sum) return AE_V3_ERR_INVALID_ARG;

    const AeHostSpeedV3 spd = host_speed ? *host_speed : ae_host_speed_v3_make(1u, 1u);
    if (!ae_host_speed_v3_is_valid(&spd)) return AE_V3_ERR_INVALID_ARG;

    // A197/A198: V1 ABI executes at most 1 input frame per tick and supports no V3 binary payloads.
    if (event_count > 1u) return AE_V3_ERR_TRUNCATION;
    if (event_count > 0u && !events) return AE_V3_ERR_INVALID_ARG;
    if (payload_len > 0u || (payload_bytes != nullptr && payload_len > 0u)) return AE_V3_ERR_INVALID_ARG;
    if (event_count == 1u && events[0].payload_len > 0u) return AE_V3_ERR_INVALID_ARG;

    if (spd.paused_flag != 0u) {
        std::memset(out_sum, 0, sizeof(*out_sum));
        out_sum->tick                = env->curr_v1.tick;
        out_sum->state_hash_64       = env->curr_v1.state_hash_fnv64;
        out_sum->l3_event_mask       = env->curr_v1.l3_event_mask;
        out_sum->config_xxh3_64      = env->config_xxh3_64;
        out_sum->data_pack_xxh3_64   = env->data_pack_xxh3_64;
        out_sum->exec_state          = AE_EXEC_PAUSED;
        out_sum->outcome_id          = 0u;
        out_sum->speed_num           = spd.speed_num;
        out_sum->speed_den           = spd.speed_den;
        out_sum->state_schema_version = 1u;
        if (io_cmd_result_count) *io_cmd_result_count = 0u;
        return AE_V3_OK;
    }

    if (out_cmd_results && io_cmd_result_count && events && event_count > 0u && *io_cmd_result_count < event_count) {
        return AE_V3_ERR_TRUNCATION;
    }

    AeInputFrame in1{};
    if (events && event_count == 1u) {
        // A248: Checked lossless conversion into AeInputFrame (no silent clamping or truncation).
        if (events[0].tick > std::numeric_limits<uint32_t>::max() ||
            events[0].v[0] < -128 || events[0].v[0] > 127 ||
            events[0].v[1] < -128 || events[0].v[1] > 127 ||
            events[0].v[2] < std::numeric_limits<int16_t>::min() ||
            events[0].v[2] > std::numeric_limits<int16_t>::max() ||
            events[0].v[3] < std::numeric_limits<int16_t>::min() ||
            events[0].v[3] > std::numeric_limits<int16_t>::max() ||
            events[0].flags > 0xFFFFu ||
            events[0].action > 0xFFFFu) {
            return AE_V3_ERR_INVALID_ARG;
        }
        in1.tick       = static_cast<uint32_t>(events[0].tick);
        in1.move_x     = static_cast<int8_t>(events[0].v[0]);
        in1.move_z     = static_cast<int8_t>(events[0].v[1]);
        in1.buttons    = static_cast<uint16_t>(events[0].flags);
        in1.cursor_x   = static_cast<int16_t>(events[0].v[2]);
        in1.cursor_y   = static_cast<int16_t>(events[0].v[3]);
        in1.action_arg = static_cast<uint16_t>(events[0].action);
    }

    if (env->has_prev) env->prev_v1 = env->curr_v1;
    std::memset(env->last_hud, 0, sizeof(env->last_hud));
    uint32_t cc = AE_ABI_MAX_CONTACTS;
    uint32_t ac = AE_ABI_MAX_AUDIO_EVENTS;
    uint32_t hc = AE_ABI_HUD_SLOTS;
    int rc = env->v1->step(v1EnvInner(state_buf), &in1, &env->curr_v1,
                           env->last_contacts, &cc, env->last_audio, &ac, env->last_hud, &hc);
    if (rc != 0) return rc;
    if (cc > AE_ABI_MAX_CONTACTS || ac > AE_ABI_MAX_AUDIO_EVENTS || hc > AE_ABI_HUD_SLOTS) {
        return AE_V3_ERR_TRUNCATION;
    }
    env->last_contact_count = cc;
    env->last_audio_count   = ac;
    env->last_hud_count     = hc;
    env->has_prev           = 1u;

    uint32_t res_written = 0u;
    if (out_cmd_results && io_cmd_result_count && events && event_count == 1u) {
        std::memset(&out_cmd_results[0], 0, sizeof(AeCommandResultV3));
        out_cmd_results[0].command_id = events[0].command_id;
        out_cmd_results[0].status     = AE_CMD_ACCEPTED;
        res_written = 1u;
    }
    if (io_cmd_result_count) *io_cmd_result_count = res_written;

    const uint32_t spt = (env->spec_v1.tick_hz > 0u) ? (env->spec_v1.sample_hz / env->spec_v1.tick_hz) : 800u;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick                 = env->curr_v1.tick;
    // A204: Always report canonical V1 FNV-1a state hash consistently across running, paused, and entity observation.
    out_sum->state_hash_64        = env->curr_v1.state_hash_fnv64;
    out_sum->audio_sample_cursor  = static_cast<uint64_t>(env->curr_v1.tick) * spt;
    out_sum->l3_event_mask        = env->curr_v1.l3_event_mask;
    out_sum->config_xxh3_64       = env->config_xxh3_64;
    out_sum->data_pack_xxh3_64    = env->data_pack_xxh3_64;
    mapLegacyPhaseToV3(env->curr_v1.phase, out_sum->exec_state, out_sum->outcome_id);
    out_sum->entity_count         = 2u;
    out_sum->command_result_count = res_written;
    out_sum->violation_flags      = env->curr_v1.violation_flags;
    out_sum->status_flags         = env->curr_v1.status_flags;
    out_sum->speed_num            = spd.speed_num;
    out_sum->speed_den            = spd.speed_den;
    out_sum->elapsed_ms           = static_cast<int32_t>((env->curr_v1.tick * 1000u) / std::max<uint32_t>(1u, env->spec_v1.tick_hz));
    out_sum->state_schema_version = 1u;
    return AE_V3_OK;
}

int v1UpExtractEntities(const void* state_buf,
                        AeEntityObsHeader* out_hdr,
                        AeEntityObsRecord* out_recs,
                        uint32_t cap) {
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !out_hdr) return AE_V3_ERR_INVALID_ARG;
    constexpr uint32_t kV1EntityCount = 2u;
    std::memset(out_hdr, 0, sizeof(*out_hdr));
    out_hdr->magic            = AE_ENTITY_OBS_MAGIC;
    out_hdr->version          = AE_ENTITY_OBS_VERSION;
    out_hdr->record_stride    = sizeof(AeEntityObsRecord);
    out_hdr->entity_count     = kV1EntityCount;
    out_hdr->entity_capacity  = cap;
    out_hdr->coord_handedness = AE_HANDEDNESS_RIGHT;
    out_hdr->coord_up_axis    = AE_AXIS_POS_Y;
    out_hdr->coord_cam_fwd    = AE_AXIS_NEG_Z;
    out_hdr->tick             = env->curr_v1.tick;
    out_hdr->total_byte_len   = sizeof(AeEntityObsHeader) + static_cast<uint64_t>(kV1EntityCount) * sizeof(AeEntityObsRecord);
    out_hdr->state_hash_64    = env->curr_v1.state_hash_fnv64;
    // A199: Report capacity shortage explicitly instead of silently truncating entities.
    if (cap < kV1EntityCount || !out_recs) {
        return AE_V3_ERR_TRUNCATION;
    }
    std::memset(&out_recs[0], 0, sizeof(AeEntityObsRecord));
    out_recs[0].entity_id  = 1u;
    out_recs[0].generation = 1u;
    out_recs[0].state_code = env->curr_v1.actor0_state;
    out_recs[0].pos_um[0]  = env->curr_v1.actor0_pos_um[0];
    out_recs[0].pos_um[1]  = env->curr_v1.actor0_pos_um[1];
    out_recs[0].pos_um[2]  = env->curr_v1.actor0_pos_um[2];
    out_recs[0].rot_xyzw[3] = 1.0f;
    out_recs[0].health     = env->curr_v1.actor0_hp;
    out_recs[0].max_health = env->curr_v1.actor0_max_hp;

    std::memset(&out_recs[1], 0, sizeof(AeEntityObsRecord));
    out_recs[1].entity_id  = 2u;
    out_recs[1].generation = 1u;
    out_recs[1].state_code = env->curr_v1.actor1_state;
    out_recs[1].pos_um[0]  = env->curr_v1.actor1_pos_um[0];
    out_recs[1].pos_um[1]  = env->curr_v1.actor1_pos_um[1];
    out_recs[1].pos_um[2]  = env->curr_v1.actor1_pos_um[2];
    out_recs[1].rot_xyzw[3] = 1.0f;
    out_recs[1].health     = env->curr_v1.actor1_hp;
    out_recs[1].max_health = env->curr_v1.actor1_max_hp;
    return AE_V3_OK;
}

int v1UpSaveState(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) {
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1 || !out_len) return AE_V3_ERR_INVALID_ARG;
    const uint32_t hdr_sz = static_cast<uint32_t>(sizeof(V1SaveWrapHeader));
    if (!dst || cap < hdr_sz) {
        uint32_t inner_need = 0u;
        (void)env->v1->snapshot_save(v1EnvInnerConst(state_buf), nullptr, &inner_need);
        *out_len = hdr_sz + inner_need;
        return AE_V3_ERR_TRUNCATION;
    }
    uint32_t inner_io = cap - hdr_sz;
    int rc = env->v1->snapshot_save(v1EnvInnerConst(state_buf), dst + hdr_sz, &inner_io);
    if (rc != 0) {
        *out_len = hdr_sz + inner_io;
        return rc;
    }
    V1SaveWrapHeader hdr{};
    hdr.magic              = kV1SaveWrapMagic;
    hdr.version            = 1u;
    hdr.has_prev           = env->has_prev;
    hdr.last_contact_count = env->last_contact_count;
    hdr.last_audio_count   = env->last_audio_count;
    hdr.last_hud_count     = env->last_hud_count;
    hdr.inner_len          = inner_io;
    hdr.prev_v1            = env->prev_v1;
    hdr.curr_v1            = env->curr_v1;
    std::memcpy(hdr.last_contacts, env->last_contacts, sizeof(hdr.last_contacts));
    std::memcpy(hdr.last_audio, env->last_audio, sizeof(hdr.last_audio));
    std::memcpy(hdr.last_hud, env->last_hud, sizeof(hdr.last_hud));
    std::memcpy(dst, &hdr, hdr_sz);
    *out_len = hdr_sz + inner_io;
    return AE_V3_OK;
}

int v1UpLoadState(void* state_buf, const uint8_t* src, uint32_t len) {
    auto* env = static_cast<V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1 || !src) return AE_V3_ERR_INVALID_ARG;
    const uint32_t hdr_sz = static_cast<uint32_t>(sizeof(V1SaveWrapHeader));
    if (len >= hdr_sz) {
        V1SaveWrapHeader hdr{};
        std::memcpy(&hdr, src, hdr_sz);
        if (hdr.magic == kV1SaveWrapMagic && hdr.version == 1u &&
            hdr.last_contact_count <= AE_ABI_MAX_CONTACTS &&
            hdr.last_audio_count <= AE_ABI_MAX_AUDIO_EVENTS &&
            hdr.last_hud_count <= AE_ABI_HUD_SLOTS &&
            static_cast<uint64_t>(hdr_sz) + hdr.inner_len == static_cast<uint64_t>(len)) {
            int rc = env->v1->snapshot_load(v1EnvInner(state_buf), src + hdr_sz, hdr.inner_len);
            if (rc != 0) return rc;
            env->has_prev           = hdr.has_prev;
            env->last_contact_count = hdr.last_contact_count;
            env->last_audio_count   = hdr.last_audio_count;
            env->last_hud_count     = hdr.last_hud_count;
            env->prev_v1            = hdr.prev_v1;
            env->curr_v1            = hdr.curr_v1;
            std::memcpy(env->last_contacts, hdr.last_contacts, sizeof(env->last_contacts));
            std::memcpy(env->last_audio, hdr.last_audio, sizeof(env->last_audio));
            std::memcpy(env->last_hud, hdr.last_hud, sizeof(env->last_hud));
            return AE_V3_OK;
        }
    }
    int rc = env->v1->snapshot_load(v1EnvInner(state_buf), src, len);
    if (rc != 0) return rc;
    // Raw legacy V1 snapshot: clear stale outer metadata so pre-load state never leaks (A205).
    env->has_prev           = 0u;
    env->last_contact_count = 0u;
    env->last_audio_count   = 0u;
    env->last_hud_count     = 0u;
    env->prev_v1            = AeStateFrame{};
    env->curr_v1            = AeStateFrame{};
    std::memset(env->last_contacts, 0, sizeof(env->last_contacts));
    std::memset(env->last_audio, 0, sizeof(env->last_audio));
    std::memset(env->last_hud, 0, sizeof(env->last_hud));
    return AE_V3_OK;
}

int v1UpCheckInvariants(const void* state_buf,
                        const AeStepSummaryV3* prev,
                        const AeStepSummaryV3* /*curr*/,
                        char* out_viol, uint32_t cap) {
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1) return AE_V3_ERR_INVALID_ARG;
    const AeStateFrame* p1 = (prev != nullptr && env->has_prev) ? &env->prev_v1 : nullptr;
    return env->v1->check_invariants(v1EnvInnerConst(state_buf), p1, &env->curr_v1,
                                     env->last_contacts, env->last_contact_count, out_viol, cap);
}

void v1UpBotPolicy(const void* state_buf, uint32_t side, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (env && env->magic == kV1UpMagic && env->v1 && env->v1->bot_policy) {
        AeInputFrame in1{};
        env->v1->bot_policy(v1EnvInnerConst(state_buf), side, &in1);
        out_ev->tick   = in1.tick;
        out_ev->source = side;
        out_ev->action = in1.action_arg;
        out_ev->flags  = in1.buttons;
        out_ev->v[0]   = in1.move_x;
        out_ev->v[1]   = in1.move_z;
        out_ev->v[2]   = in1.cursor_x;
        out_ev->v[3]   = in1.cursor_y;
    }
}

void v1UpFuzzEvent(const void* state_buf, uint64_t rng_val, uint32_t style, AeInputEventV3* out_ev) {
    if (!out_ev) return;
    std::memset(out_ev, 0, sizeof(*out_ev));
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (env && env->magic == kV1UpMagic && env->v1 && env->v1->generate_fuzz_input) {
        AeInputFrame in1{};
        env->v1->generate_fuzz_input(v1EnvInnerConst(state_buf), rng_val, style, &in1);
        out_ev->tick   = in1.tick;
        out_ev->action = in1.action_arg;
        out_ev->flags  = in1.buttons;
        out_ev->v[0]   = in1.move_x;
        out_ev->v[1]   = in1.move_z;
        out_ev->v[2]   = in1.cursor_x;
        out_ev->v[3]   = in1.cursor_y;
    }
}

int v1UpExtractStepEvents(const void* state_buf,
                          AeHudSlotV2* out_hud, uint32_t* io_hud_count,
                          AeContactEventV2* out_contacts, uint32_t* io_contact_count,
                          AeAudioEventV3* out_audio, uint32_t* io_audio_count) {
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic) return AE_V3_ERR_INVALID_ARG;

    const float rw = env->spec_v1.render_width ? static_cast<float>(env->spec_v1.render_width) : 320.0f;
    const float rh = env->spec_v1.render_height ? static_cast<float>(env->spec_v1.render_height) : 180.0f;

    // A199: Check caller capacities before copying; report required counts and AE_V3_ERR_TRUNCATION on shortage.
    bool truncated = false;
    if (io_hud_count) {
        if (*io_hud_count < env->last_hud_count || (env->last_hud_count > 0u && !out_hud)) {
            *io_hud_count = env->last_hud_count;
            truncated = true;
        }
    }
    if (io_contact_count) {
        if (*io_contact_count < env->last_contact_count || (env->last_contact_count > 0u && !out_contacts)) {
            *io_contact_count = env->last_contact_count;
            truncated = true;
        }
    }
    if (io_audio_count) {
        if (*io_audio_count < env->last_audio_count || (env->last_audio_count > 0u && !out_audio)) {
            *io_audio_count = env->last_audio_count;
            truncated = true;
        }
    }
    if (truncated) return AE_V3_ERR_TRUNCATION;

    if (out_hud && io_hud_count) {
        const uint32_t n = env->last_hud_count;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& h1 = env->last_hud[i];
            std::memset(&out_hud[i], 0, sizeof(AeHudSlotV2));
            out_hud[i].slot_id     = h1.slot_id;
            out_hud[i].flags       = h1.flags;
            out_hud[i].x_px        = static_cast<int32_t>(std::lround(h1.rect_xywh[0] * rw));
            out_hud[i].y_px        = static_cast<int32_t>(std::lround(h1.rect_xywh[1] * rh));
            out_hud[i].w_px        = static_cast<int32_t>(std::lround(h1.rect_xywh[2] * rw));
            out_hud[i].h_px        = static_cast<int32_t>(std::lround(h1.rect_xywh[3] * rh));
            out_hud[i].fg_rgba8    = h1.fg_rgba8;
            out_hud[i].bg_rgba8    = h1.bg_rgba8;
            out_hud[i].hp          = h1.hp;
            out_hud[i].max_hp      = h1.max_hp;
            out_hud[i].stamina     = h1.stamina;
            out_hud[i].max_stamina = h1.max_stamina;
        }
        *io_hud_count = n;
    }
    if (out_contacts && io_contact_count) {
        const uint32_t n = env->last_contact_count;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& c1 = env->last_contacts[i];
            std::memset(&out_contacts[i], 0, sizeof(AeContactEventV2));
            out_contacts[i].tick         = c1.tick;
            out_contacts[i].attacker_id  = c1.source_entity;
            out_contacts[i].defender_id  = c1.target_entity;
            out_contacts[i].flags        = c1.flags;
            out_contacts[i].damage       = static_cast<int32_t>(c1.damage);
            out_contacts[i].hit_x_um     = c1.point_mm[0] * 1000;
            out_contacts[i].hit_y_um     = c1.point_mm[1] * 1000;
        }
        *io_contact_count = n;
    }
    if (out_audio && io_audio_count) {
        const uint32_t n = env->last_audio_count;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& a1 = env->last_audio[i];
            std::memset(&out_audio[i], 0, sizeof(AeAudioEventV3));
            out_audio[i].sample_time    = a1.sample_offset;
            out_audio[i].cause_event_id = a1.id;
            out_audio[i].cue_id         = a1.cue;
            out_audio[i].bus_id         = a1.bus;
            out_audio[i].gain           = a1.gain;
            out_audio[i].world_pos[0]   = a1.world_pos[0];
            out_audio[i].world_pos[1]   = a1.world_pos[1];
            out_audio[i].world_pos[2]   = a1.world_pos[2];
        }
        *io_audio_count = n;
    }
    return AE_V3_OK;
}

int v1UpSynthAudio(const void* state_buf, uint64_t start_sample,
                   uint32_t frames, uint32_t sample_hz, float* stereo_f32_out) {
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1 || !stereo_f32_out) return AE_V3_ERR_INVALID_ARG;
    // A200: Use the validated rational clock (sample_hz / tick_hz) for tick conversion and reject rate/alignment mismatches.
    if (frames == 0u || env->spec_v1.tick_hz == 0u || sample_hz != env->spec_v1.sample_hz) {
        return AE_V3_ERR_INVALID_ARG;
    }
    const uint64_t spt = static_cast<uint64_t>(env->spec_v1.sample_hz / env->spec_v1.tick_hz);
    if (spt == 0u || (start_sample % spt) != 0u) {
        return AE_V3_ERR_INVALID_ARG;
    }
    const uint64_t tick64 = start_sample / spt;
    if (tick64 > std::numeric_limits<uint32_t>::max()) return AE_V3_ERR_INVALID_ARG;
    return env->v1->synth_audio_block(v1EnvInnerConst(state_buf),
                                      env->last_audio, env->last_audio_count,
                                      static_cast<uint32_t>(tick64), stereo_f32_out, frames);
}

int v1UpProbeGeo(const void* state_buf, double* min_clear, uint32_t* interpen) {
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (!env || env->magic != kV1UpMagic || !env->v1) return AE_V3_ERR_INVALID_ARG;
    AeGeometryProbe gp{};
    int rc = env->v1->probe_geometry(v1EnvInnerConst(state_buf), 0u, &gp);
    if (rc != 0) return rc;
    if (min_clear) *min_clear = -gp.max_penetration_mm / 1000.0;
    if (interpen) *interpen = gp.self_intersections;
    return AE_V3_OK;
}

// =========================================================================
// Per-Slot Up-Adapter Table (strictly for legacy V2->V3 and V1->V3 up-adapters)
// =========================================================================
struct UpSlotState {
    bool            in_use = false;
    PluginAbiKind   kind = PluginAbiKind::None;
    const AeGameV2* v2 = nullptr;
    const AeGameV1* v1 = nullptr;
    AeGameSpecV2    spec_v2{};
    AeGameSpec      spec_v1{};
    AeGameSpecV3    spec_v3{};
    AeGameV3        api_v3{};
    uint32_t        inner_offset = 0;
};

std::mutex g_up_mu;
std::array<UpSlotState, kMaxUpSlots> g_up_slots{};

template <size_t S>
void upSlotGetSpec(AeGameSpecV3* out_spec) {
    if (out_spec) *out_spec = g_up_slots[S].spec_v3;
}

template <size_t S>
int upSlotCreateV3(uint64_t seed,
                   const uint8_t* cfg, uint32_t cfg_len,
                   const uint8_t* dp, uint32_t dp_len,
                   void* state_buf) {
    const auto& sl = g_up_slots[S];
    if (!sl.in_use || !state_buf) return AE_V3_ERR_INVALID_ARG;
    // A198: Reject non-empty config_bytes or data_pack_bytes on legacy adapters that cannot consume them.
    if (cfg_len > 0u || dp_len > 0u) {
        return AE_V3_ERR_INVALID_ARG;
    }
    const uint64_t cfg_h = hashOpaqueBytes(cfg, cfg_len, kConfigHashSeed);
    const uint64_t dp_h  = hashOpaqueBytes(dp, dp_len, kDataPackSeed);

    if (sl.kind == PluginAbiKind::V2 || sl.kind == PluginAbiKind::RulesV1) {
        if (!sl.v2) return AE_V3_ERR_INVALID_ARG;
        auto* env = new (state_buf) V2UpEnvelope{};
        env->magic             = kV2UpMagic;
        env->v2                = sl.v2;
        env->spec_v2           = sl.spec_v2;
        env->inner_offset      = sl.inner_offset;
        env->inner_bytes       = sl.v2->state_bytes;
        env->inner_align       = sl.v2->state_align;
        env->is_rules_v1       = (sl.kind == PluginAbiKind::RulesV1) ? 1u : 0u;
        env->seed              = seed;
        env->config_xxh3_64    = cfg_h;
        env->data_pack_xxh3_64 = dp_h;
        void* inner = static_cast<uint8_t*>(state_buf) + sl.inner_offset;
        if ((reinterpret_cast<uintptr_t>(inner) % sl.v2->state_align) != 0u) return AE_V3_ERR_STATE_ALIGN;
        return sl.v2->create(seed, inner, sl.v2->state_bytes, sl.v2->state_align);
    }
    if (sl.kind == PluginAbiKind::V1) {
        if (!sl.v1) return AE_V3_ERR_INVALID_ARG;
        auto* env = new (state_buf) V1UpEnvelope{};
        env->magic             = kV1UpMagic;
        env->v1                = sl.v1;
        env->spec_v1           = sl.spec_v1;
        env->inner_offset      = sl.inner_offset;
        env->inner_bytes       = sl.v1->state_bytes;
        env->seed              = seed;
        env->config_xxh3_64    = cfg_h;
        env->data_pack_xxh3_64 = dp_h;
        void* inner = static_cast<uint8_t*>(state_buf) + sl.inner_offset;
        return sl.v1->create(seed, inner, sl.v1->state_bytes);
    }
    return AE_V3_ERR_INVALID_ARG;
}

template <size_t S>
const char* upSlotL3Name(uint32_t idx) {
    const auto& sl = g_up_slots[S];
    if (!sl.in_use) return "";
    if (sl.v2 && sl.v2->get_l3_cell_name) return sl.v2->get_l3_cell_name(idx);
    if (sl.v1 && sl.v1->get_l3_cell_name) return sl.v1->get_l3_cell_name(idx);
    return "";
}

template <size_t S>
uint64_t upSlotL3Mask(void) {
    const auto& sl = g_up_slots[S];
    if (!sl.in_use) return 0ULL;
    if (sl.v2 && sl.v2->get_l3_required_mask) return sl.v2->get_l3_required_mask();
    if (sl.v1 && sl.v1->get_l3_required_mask) return sl.v1->get_l3_required_mask();
    return 0ULL;
}

template <size_t... Is>
void bindUpSlotFnsImpl(size_t idx, AeGameV3& dst, std::index_sequence<Is...>) {
    using GetSpecFn = void(*)(AeGameSpecV3*);
    using CreateFn  = int(*)(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void*);
    using CellFn    = const char*(*)(uint32_t);
    using MaskFn    = uint64_t(*)(void);
    static constexpr GetSpecFn kGetSpec[] = { &upSlotGetSpec<Is>... };
    static constexpr CreateFn  kCreate[]  = { &upSlotCreateV3<Is>... };
    static constexpr CellFn    kCell[]    = { &upSlotL3Name<Is>... };
    static constexpr MaskFn    kMask[]    = { &upSlotL3Mask<Is>... };
    dst.get_spec             = kGetSpec[idx];
    dst.create_v3            = kCreate[idx];
    dst.get_l3_cell_name     = kCell[idx];
    dst.get_l3_required_mask = kMask[idx];
}

} // namespace

struct V3UpAdapterBinding {
    size_t slot_index = kMaxUpSlots;
    std::unique_ptr<ae::abi::AeRulesToV2Adapter> rules_adapter;
    ~V3UpAdapterBinding() {
        if (slot_index < kMaxUpSlots) {
            std::lock_guard<std::mutex> lk(g_up_mu);
            g_up_slots[slot_index] = UpSlotState{};
        }
    }
};

struct HostCreateParamsStore {
    std::mutex           mu;
    bool                 valid = false;
    uint64_t             seed  = 0ULL;
    std::vector<uint8_t> config_bytes;
    std::vector<uint8_t> data_pack_bytes;
};

namespace {
std::atomic<uint64_t> g_hot_reload_gen{0u};
} // namespace

GamePlugin::GamePlugin() = default;
GamePlugin::~GamePlugin() { unload(); }

GamePlugin::GamePlugin(GamePlugin&& other) noexcept
    : handle_(other.handle_), abi_kind_(other.abi_kind_), state_align_(other.state_align_),
      v3_api_(other.v3_api_), v3_spec_(other.v3_spec_), clock_info_(other.clock_info_),
      raw_v2_api_(other.raw_v2_api_), raw_v1_api_(other.raw_v1_api_),
      path_(std::move(other.path_)),
      staged_so_path_(std::move(other.staged_so_path_)),
      owns_staged_so_(other.owns_staged_so_),
      on_hot_reload_fn_(other.on_hot_reload_fn_),
      up_adapter_(other.up_adapter_),
      host_params_(std::move(other.host_params_)) {
    other.handle_ = nullptr;
    other.abi_kind_ = PluginAbiKind::None;
    other.state_align_ = AlignedStateBuffer::kMinAlignment;
    other.v3_api_ = nullptr;
    other.clock_info_ = ae::core::RationalClockInfo{};
    other.raw_v2_api_ = nullptr;
    other.raw_v1_api_ = nullptr;
    other.owns_staged_so_ = false;
    other.on_hot_reload_fn_ = nullptr;
    other.up_adapter_ = nullptr;
}

GamePlugin& GamePlugin::operator=(GamePlugin&& other) noexcept {
    if (this != &other) {
        unload();
        handle_           = other.handle_;
        abi_kind_         = other.abi_kind_;
        state_align_      = other.state_align_;
        v3_api_           = other.v3_api_;
        v3_spec_          = other.v3_spec_;
        clock_info_       = other.clock_info_;
        raw_v2_api_       = other.raw_v2_api_;
        raw_v1_api_       = other.raw_v1_api_;
        path_             = std::move(other.path_);
        staged_so_path_   = std::move(other.staged_so_path_);
        owns_staged_so_   = other.owns_staged_so_;
        on_hot_reload_fn_ = other.on_hot_reload_fn_;
        up_adapter_       = other.up_adapter_;
        host_params_      = std::move(other.host_params_);
        other.handle_           = nullptr;
        other.abi_kind_         = PluginAbiKind::None;
        other.state_align_      = AlignedStateBuffer::kMinAlignment;
        other.v3_api_           = nullptr;
        other.clock_info_       = ae::core::RationalClockInfo{};
        other.raw_v2_api_       = nullptr;
        other.raw_v1_api_       = nullptr;
        other.owns_staged_so_   = false;
        other.on_hot_reload_fn_ = nullptr;
        other.up_adapter_       = nullptr;
    }
    return *this;
}

void GamePlugin::unload() {
    if (up_adapter_) {
        delete up_adapter_;
        up_adapter_ = nullptr;
    }
    if (handle_) {
        osDlClose(handle_);
        handle_ = nullptr;
    }
    if (owns_staged_so_ && !staged_so_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(staged_so_path_, ec);
    }
    staged_so_path_.clear();
    owns_staged_so_   = false;
    on_hot_reload_fn_ = nullptr;
    abi_kind_         = PluginAbiKind::None;
    state_align_      = AlignedStateBuffer::kMinAlignment;
    v3_api_           = nullptr;
    v3_spec_          = AeGameSpecV3{};
    clock_info_       = ae::core::RationalClockInfo{};
    raw_v2_api_       = nullptr;
    raw_v1_api_       = nullptr;
}

void GamePlugin::setHostCreateParams(uint64_t seed,
                                     const uint8_t* config_bytes, uint32_t config_len,
                                     const uint8_t* data_pack_bytes, uint32_t data_pack_len) const {
    if (!host_params_) {
        // Initialize lazily on single-threaded setup; callers running parallel createV3 share immutable store.
        host_params_ = std::make_unique<HostCreateParamsStore>();
    }
    std::lock_guard<std::mutex> lk(host_params_->mu);
    host_params_->valid = true;
    host_params_->seed  = seed;
    if (config_bytes && config_len > 0u) {
        host_params_->config_bytes.assign(config_bytes, config_bytes + config_len);
    } else {
        host_params_->config_bytes.clear();
    }
    if (data_pack_bytes && data_pack_len > 0u) {
        host_params_->data_pack_bytes.assign(data_pack_bytes, data_pack_bytes + data_pack_len);
    } else {
        host_params_->data_pack_bytes.clear();
    }
}

bool GamePlugin::hasHostCreateParams() const {
    if (!host_params_) return false;
    std::lock_guard<std::mutex> lk(host_params_->mu);
    return host_params_->valid;
}

uint64_t GamePlugin::hostSeed() const {
    if (!host_params_) return v3_spec_.default_seed;
    std::lock_guard<std::mutex> lk(host_params_->mu);
    return host_params_->valid ? host_params_->seed : v3_spec_.default_seed;
}

std::vector<uint8_t> GamePlugin::hostConfigBytes() const {
    if (!host_params_) return {};
    std::lock_guard<std::mutex> lk(host_params_->mu);
    return host_params_->config_bytes;
}

std::vector<uint8_t> GamePlugin::hostDataPackBytes() const {
    if (!host_params_) return {};
    std::lock_guard<std::mutex> lk(host_params_->mu);
    return host_params_->data_pack_bytes;
}

std::string GamePlugin::stageVersionedPluginPath(const std::string& src_so_path,
                                                 const std::string& cache_dir,
                                                 const std::string& avoid_path) {
    namespace fs = std::filesystem;
    if (src_so_path.empty() || !fs::exists(src_so_path)) {
        throw std::runtime_error("Plugin file does not exist for versioned staging: " + src_so_path);
    }
    const std::string hex = Sha256::fileHex(src_so_path);
    const std::string sha12 = (hex.size() >= 12u) ? hex.substr(0u, 12u) : hex;
#if defined(__APPLE__)
    const std::string ext = ".dylib";
#elif defined(_WIN32)
    const std::string ext = ".dll";
#else
    const std::string ext = ".so";
#endif
    fs::path dir = cache_dir.empty()
        ? (fs::path(src_so_path).parent_path() / ".reify_fork_cache")
        : fs::path(cache_dir);
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        dir = fs::temp_directory_path(ec) / "reify_fork_cache";
        fs::create_directories(dir, ec);
    }

    fs::path dst = dir / ("fork_" + sha12 + ext);
    if (!avoid_path.empty()) {
        std::error_code ec1, ec2;
        fs::path canon_avoid = fs::weakly_canonical(avoid_path, ec1);
        fs::path canon_dst   = fs::weakly_canonical(dst, ec2);
        if (dst.string() == avoid_path || (!ec1 && !ec2 && canon_avoid == canon_dst)) {
            const uint64_t gen = g_hot_reload_gen.fetch_add(1u, std::memory_order_relaxed) + 1u;
            dst = dir / ("fork_" + sha12 + "_r" + std::to_string(gen) + ext);
        }
    }

    // Never overwrite an existing loaded .so in-place: write to unique tmp and atomic-rename.
    if (!fs::exists(dst, ec)) {
        const uint64_t tmp_id = g_hot_reload_gen.fetch_add(1u, std::memory_order_relaxed) + 1u;
        fs::path tmp = dir / (".tmp_fork_" + sha12 + "_" + std::to_string(tmp_id) + ext);
        fs::copy_file(src_so_path, tmp, fs::copy_options::overwrite_existing);
        fs::rename(tmp, dst, ec);
        if (ec) {
            fs::remove(tmp, ec);
            if (!fs::exists(dst)) {
                throw std::runtime_error("Failed staging versioned plugin to " + dst.string());
            }
        }
    }
    return dst.string();
}

static void bindV2UpToV3Slot(const AeGameV2* v2,
                             const std::string& label,
                             PluginAbiKind kind,
                             std::unique_ptr<ae::abi::AeRulesToV2Adapter> rules_adapter,
                             V3UpAdapterBinding*& out_binding,
                             const AeGameV3*& out_v3,
                             AeGameSpecV3& out_spec_v3,
                             size_t& out_align) {
    if (!ae_v2_validate_table(v2)) {
        throw std::runtime_error("AeGameV2 validation failed in '" + label + "'");
    }
    if (v2->state_bytes == 0 || v2->state_bytes > GamePlugin::kMaxStateBytes) {
        throw std::runtime_error("AeGameV2 invalid state_bytes in '" + label + "'");
    }
    if (v2->l3_cell_count > AE_ABI_MAX_L3_CELLS) {
        throw std::runtime_error("AeGameV2 l3_cell_count exceeds 64 in '" + label + "'");
    }

    AeGameSpecV2 s2{};
    v2->get_spec(&s2);
    if (s2.abi_version != AE_ABI_VERSION_2 || s2.struct_size != sizeof(AeGameSpecV2) ||
        s2.layout_hash != ae_abi_v2_compute_layout_hash()) {
        throw std::runtime_error("AeGameSpecV2 ABI/layout mismatch in '" + label + "'");
    }
    if (!ae_validate_coord_contract(&s2.coords)) {
        throw std::runtime_error("AeGameSpecV2 invalid coordinate contract in '" + label + "'");
    }
    if (const auto clkErr = ae::core::validateRationalClock(s2.clock, nullptr); !clkErr.ok) {
        throw std::runtime_error(clkErr.formatted() + " in '" + label + "'");
    }

    const uint32_t eff_align = std::max<uint32_t>(v2->state_align, AE_ABI_MIN_STATE_ALIGN);
    const uint32_t inner_off = static_cast<uint32_t>(alignUpPow2(sizeof(V2UpEnvelope), eff_align));
    const uint32_t total_state_bytes = inner_off + v2->state_bytes;

    AeGameSpecV3 s3{};
    s3.abi_version          = AE_ABI_VERSION_3;
    s3.struct_size          = sizeof(AeGameSpecV3);
    s3.layout_hash          = ae_abi_v3_compute_layout_hash();
    s3.default_seed         = s2.default_seed;
    s3.state_bytes          = total_state_bytes;
    s3.state_align          = eff_align;
    s3.state_schema_version = 1u;
    s3.max_entities         = s2.max_entities;
    s3.max_hud_slots        = s2.max_hud_slots;
    s3.max_events_per_tick  = 64u;
    s3.render_width         = s2.render_width;
    s3.render_height        = s2.render_height;
    s3.l3_required_cells    = s2.l3_required_cells;
    s3.hash_algorithm       = s2.hash_algorithm;
    s3.endianness           = s2.endianness;
    // A201/A202/A136: Derive capabilities and optional hooks honestly from the loaded V2 table.
    uint32_t cap_flags = AE_CAP_BIT_VERSUS_BALANCE;
    if (v2->check_invariants != nullptr) cap_flags |= AE_CAP_BIT_CUSTOM_INVARIANTS;
    if (v2->ext && v2->ext->synth_audio_block != nullptr) cap_flags |= AE_CAP_BIT_AUDIO;
    s3.capability_flags     = cap_flags;
    s3.coords               = s2.coords;
    s3.clock                = s2.clock;
    std::snprintf(s3.game_id, sizeof(s3.game_id), "%.*s", static_cast<int>(sizeof(s3.game_id) - 1), s2.game_id);
    std::snprintf(s3.version, sizeof(s3.version), "%.*s", static_cast<int>(sizeof(s3.version) - 1), s2.version);

    std::lock_guard<std::mutex> lk(g_up_mu);
    size_t free_idx = kMaxUpSlots;
    for (size_t i = 0; i < kMaxUpSlots; ++i) {
        if (!g_up_slots[i].in_use) { free_idx = i; break; }
    }
    if (free_idx == kMaxUpSlots) {
        throw std::runtime_error("Up-adapter slot table full (max 32 concurrent legacy plugins)");
    }

    auto& sl = g_up_slots[free_idx];
    sl = UpSlotState{};
    sl.in_use       = true;
    sl.kind         = kind;
    sl.v2           = v2;
    sl.spec_v2      = s2;
    sl.spec_v3      = s3;
    sl.inner_offset = inner_off;

    std::memset(&sl.api_v3, 0, sizeof(sl.api_v3));
    sl.api_v3.abi_version          = AE_ABI_VERSION_3;
    sl.api_v3.struct_size          = sizeof(AeGameV3);
    sl.api_v3.layout_hash          = ae_abi_v3_compute_layout_hash();
    sl.api_v3.state_bytes          = total_state_bytes;
    sl.api_v3.state_align          = eff_align;
    sl.api_v3.state_schema_version = 1u;
    sl.api_v3.max_entities         = s2.max_entities;
    sl.api_v3.max_events_per_tick  = 64u;
    sl.api_v3.l3_cell_count        = v2->l3_cell_count;
    sl.api_v3.destroy              = v2UpDestroy;
    sl.api_v3.step_v3              = v2UpStep;
    sl.api_v3.extract_entities     = v2UpExtractEntities;
    sl.api_v3.save_state           = v2UpSaveState;
    sl.api_v3.load_state           = v2UpLoadState;
    sl.api_v3.check_invariants     = v2->check_invariants ? v2UpCheckInvariants : nullptr;
    sl.api_v3.get_outcome_name     = legacyOutcomeName;
    sl.api_v3.bot_policy           = v2->bot_policy ? v2UpBotPolicy : nullptr;
    sl.api_v3.generate_fuzz_event  = (v2->ext && v2->ext->generate_fuzz_input) ? v2UpFuzzEvent : nullptr;
    sl.api_v3.extract_step_events  = (v2->ext && v2->ext->extract_step_events) ? v2UpExtractStepEvents : nullptr;
    sl.api_v3.synth_audio_block    = (v2->ext && v2->ext->synth_audio_block) ? v2UpSynthAudio : nullptr;
    sl.api_v3.render_cpu_frame     = (v2->ext && v2->ext->render_cpu_frame) ? v2UpRenderCpu : nullptr;
    sl.api_v3.probe_geometry       = (v2->ext && v2->ext->probe_geometry) ? v2UpProbeGeo : nullptr;
    sl.api_v3.get_last_error       = v2->get_last_error ? v2UpLastError : nullptr;
    bindUpSlotFnsImpl(free_idx, sl.api_v3, std::make_index_sequence<kMaxUpSlots>{});

    auto* binding = new V3UpAdapterBinding();
    binding->slot_index    = free_idx;
    binding->rules_adapter = std::move(rules_adapter);

    out_binding = binding;
    out_v3      = &sl.api_v3;
    out_spec_v3 = s3;
    out_align   = eff_align;
}

static void bindV1UpToV3Slot(const AeGameV1* v1,
                             const std::string& label,
                             V3UpAdapterBinding*& out_binding,
                             const AeGameV3*& out_v3,
                             AeGameSpecV3& out_spec_v3,
                             size_t& out_align) {
    const uint64_t expected_v1_hash = ae_abi_compute_layout_hash();
    if (v1->abi_version != AE_ABI_VERSION_1) {
        throw std::runtime_error("ABI version mismatch in '" + label + "': got " +
                                 std::to_string(v1->abi_version) + ", expected 1");
    }
    if (v1->struct_size != sizeof(AeGameV1)) {
        throw std::runtime_error("AeGameV1 struct_size mismatch in '" + label + "'");
    }
    if (v1->layout_hash != expected_v1_hash) {
        throw std::runtime_error("ABI layout_hash mismatch in '" + label + "': got " +
                                 hexU64(v1->layout_hash) + ", expected " + hexU64(expected_v1_hash));
    }
    if (v1->state_bytes == 0 || v1->state_bytes > GamePlugin::kMaxStateBytes) {
        throw std::runtime_error("Plugin '" + label + "' has invalid state_bytes");
    }
    if (!v1->get_spec || !v1->create || !v1->destroy || !v1->step ||
        !v1->snapshot_save || !v1->snapshot_load || !v1->check_invariants ||
        !v1->get_l3_cell_name || !v1->get_l3_required_mask ||
        !v1->generate_fuzz_input || !v1->bot_policy ||
        !v1->render_cpu_frame || !v1->synth_audio_block || !v1->probe_geometry) {
        throw std::runtime_error("Plugin '" + label + "' has null required function pointer(s)");
    }
    if (v1->l3_cell_count > AE_ABI_MAX_L3_CELLS) {
        throw std::runtime_error("Plugin '" + label + "' l3_cell_count exceeds 64");
    }
    AeGameSpec s1{};
    v1->get_spec(&s1);
    if (s1.abi_version != AE_ABI_VERSION_1 || s1.layout_hash != expected_v1_hash) {
        throw std::runtime_error("Plugin AeGameSpec ABI/layout mismatch in '" + label + "'");
    }
    if (s1.max_hud_slots > AE_ABI_HUD_SLOTS || s1.state_bytes != v1->state_bytes) {
        throw std::runtime_error("Plugin spec bounds/state_bytes mismatch in '" + label + "'");
    }
    if (s1.tick_hz == 0 || s1.sample_hz == 0 || s1.block_frames == 0 || (s1.sample_hz % s1.tick_hz) != 0) {
        throw std::runtime_error("Plugin has invalid clock/audio rate in '" + label + "'");
    }

    const uint32_t eff_align = AE_ABI_MIN_STATE_ALIGN;
    const uint32_t inner_off = static_cast<uint32_t>(alignUpPow2(sizeof(V1UpEnvelope), eff_align));
    const uint32_t total_state_bytes = inner_off + v1->state_bytes;

    AeGameSpecV3 s3{};
    s3.abi_version          = AE_ABI_VERSION_3;
    s3.struct_size          = sizeof(AeGameSpecV3);
    s3.layout_hash          = ae_abi_v3_compute_layout_hash();
    s3.default_seed         = s1.default_seed;
    s3.state_bytes          = total_state_bytes;
    s3.state_align          = eff_align;
    s3.state_schema_version = 1u;
    s3.max_entities         = std::max<uint32_t>(2u, s1.max_entities);
    s3.max_hud_slots        = s1.max_hud_slots;
    s3.max_events_per_tick  = 1u; // A197: V1 executes exactly 1 input frame per tick
    s3.render_width         = s1.render_width;
    s3.render_height        = s1.render_height;
    s3.l3_required_cells    = s1.l3_required_cells;
    s3.hash_algorithm       = AE_HASH_ALGO_FNV1A_64; // A204: Honest V1 FNV-1a algorithm declaration
    s3.endianness           = AE_ENDIAN_LITTLE;
    s3.capability_flags     = AE_CAP_BIT_VERSUS_BALANCE | AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
    s3.coords               = ae_coord_contract_default();
    s3.clock                = ae_clock_init_60hz_48khz(0ULL);
    s3.clock.tick_num       = 1u;
    s3.clock.tick_den       = s1.tick_hz;
    s3.clock.audio_sample_hz    = s1.sample_hz;
    s3.clock.audio_block_frames = s1.block_frames;
    if (const auto clkErr = ae::core::validateRationalClock(s3.clock, nullptr); !clkErr.ok) {
        throw std::runtime_error(clkErr.formatted() + " in '" + label + "'");
    }
    std::snprintf(s3.game_id, sizeof(s3.game_id), "%.*s", static_cast<int>(sizeof(s3.game_id) - 1), s1.game_id);
    std::snprintf(s3.version, sizeof(s3.version), "%.*s", static_cast<int>(sizeof(s3.version) - 1), s1.version);

    std::lock_guard<std::mutex> lk(g_up_mu);
    size_t free_idx = kMaxUpSlots;
    for (size_t i = 0; i < kMaxUpSlots; ++i) {
        if (!g_up_slots[i].in_use) { free_idx = i; break; }
    }
    if (free_idx == kMaxUpSlots) {
        throw std::runtime_error("Up-adapter slot table full (max 32 concurrent legacy plugins)");
    }

    auto& sl = g_up_slots[free_idx];
    sl = UpSlotState{};
    sl.in_use       = true;
    sl.kind         = PluginAbiKind::V1;
    sl.v1           = v1;
    sl.spec_v1      = s1;
    sl.spec_v3      = s3;
    sl.inner_offset = inner_off;

    std::memset(&sl.api_v3, 0, sizeof(sl.api_v3));
    sl.api_v3.abi_version          = AE_ABI_VERSION_3;
    sl.api_v3.struct_size          = sizeof(AeGameV3);
    sl.api_v3.layout_hash          = ae_abi_v3_compute_layout_hash();
    sl.api_v3.state_bytes          = total_state_bytes;
    sl.api_v3.state_align          = eff_align;
    sl.api_v3.state_schema_version = 1u;
    sl.api_v3.max_entities         = s3.max_entities;
    sl.api_v3.max_events_per_tick  = 1u; // A197
    sl.api_v3.l3_cell_count        = v1->l3_cell_count;
    sl.api_v3.destroy              = v1UpDestroy;
    sl.api_v3.step_v3              = v1UpStep;
    sl.api_v3.extract_entities     = v1UpExtractEntities;
    sl.api_v3.save_state           = v1UpSaveState;
    sl.api_v3.load_state           = v1UpLoadState;
    sl.api_v3.check_invariants     = v1UpCheckInvariants;
    sl.api_v3.get_outcome_name     = legacyOutcomeName;
    sl.api_v3.bot_policy           = v1UpBotPolicy;
    sl.api_v3.generate_fuzz_event  = v1UpFuzzEvent;
    sl.api_v3.extract_step_events  = v1UpExtractStepEvents;
    sl.api_v3.synth_audio_block    = v1UpSynthAudio;
    sl.api_v3.render_cpu_frame     = nullptr; // V1 direct path handled in renderCpuFrameV3
    sl.api_v3.probe_geometry       = v1UpProbeGeo;
    bindUpSlotFnsImpl(free_idx, sl.api_v3, std::make_index_sequence<kMaxUpSlots>{});

    auto* binding = new V3UpAdapterBinding();
    binding->slot_index = free_idx;

    out_binding = binding;
    out_v3      = &sl.api_v3;
    out_spec_v3 = s3;
    out_align   = eff_align;
}

void* GamePlugin::lookupSymbol(const char* name) const noexcept {
    if (!handle_ || !name || name[0] == '\0') return nullptr;
    return osDlSym(handle_, name);
}

void GamePlugin::loadInternal(const std::string& open_path, const std::string& label) {
    void* h = osDlOpen(open_path.c_str());
    if (!h) {
        std::string err = osDlErrorSafe();
        throw std::runtime_error("dlopen failed for '" + label + "': " + err);
    }

    // 1. Priority 1: Native ABI v3 (`ae_game_v3_entry`) — ZERO bridge, direct execution!
    if (void* sym_v3 = osDlSym(h, AE_GAME_V3_SYMBOL)) {
        auto entry_fn = reinterpret_cast<AeGameV3EntryFn>(sym_v3);
        const AeGameV3* v3 = entry_fn();
        if (!v3) {
            osDlClose(h);
            throw std::runtime_error("Plugin ae_game_v3_entry returned nullptr: " + label);
        }
        if (!ae_v3_validate_table(v3)) {
            osDlClose(h);
            throw std::runtime_error("AeGameV3 validation failed (version/size/layout_hash/align/callbacks) in '" + label + "'");
        }
        if (v3->state_bytes == 0 || v3->state_bytes > kMaxStateBytes) {
            osDlClose(h);
            throw std::runtime_error("AeGameV3 invalid state_bytes in '" + label + "'");
        }
        if (v3->l3_cell_count > AE_ABI_MAX_L3_CELLS) {
            osDlClose(h);
            throw std::runtime_error("AeGameV3 l3_cell_count exceeds 64 in '" + label + "'");
        }
        AeGameSpecV3 s3{};
        v3->get_spec(&s3);
        if (s3.abi_version != AE_ABI_VERSION_3 || s3.struct_size != sizeof(AeGameSpecV3) ||
            s3.layout_hash != ae_abi_v3_compute_layout_hash()) {
            osDlClose(h);
            throw std::runtime_error("AeGameSpecV3 ABI/layout mismatch in '" + label + "'");
        }
        if (!ae_validate_coord_contract(&s3.coords)) {
            osDlClose(h);
            throw std::runtime_error("AeGameSpecV3 invalid coordinate contract in '" + label + "'");
        }
        if (s3.state_bytes != v3->state_bytes || s3.state_align != v3->state_align ||
            s3.state_schema_version != v3->state_schema_version) {
            osDlClose(h);
            throw std::runtime_error("AeGameSpecV3 state metadata mismatch in '" + label + "'");
        }
        ae::core::RationalClockInfo clk{};
        if (const auto clkErr = ae::core::validateRationalClock(s3.clock, &clk); !clkErr.ok) {
            osDlClose(h);
            throw std::runtime_error(clkErr.formatted() + " in '" + label + "'");
        }

        void* sym_hr = osDlSym(h, "ae_game_v3_on_hot_reload");

        unload();
        handle_           = h;
        abi_kind_         = PluginAbiKind::V3;
        state_align_      = std::max<size_t>(v3->state_align, AlignedStateBuffer::kMinAlignment);
        v3_api_           = v3;
        v3_spec_          = s3;
        clock_info_       = clk;
        raw_v2_api_       = nullptr;
        raw_v1_api_       = nullptr;
        path_             = label;
        on_hot_reload_fn_ = reinterpret_cast<AeGameV3OnHotReloadFn>(sym_hr);
        up_adapter_       = nullptr;
        if (!host_params_) host_params_ = std::make_unique<HostCreateParamsStore>();
        return;
    }

    // 2. Priority 2: ABI v2 (`ae_game_v2_entry`) via lossless V2->V3 up-adapter
    if (void* sym_v2 = osDlSym(h, AE_GAME_V2_SYMBOL)) {
        auto entry_fn = reinterpret_cast<AeGameV2EntryFn>(sym_v2);
        const AeGameV2* v2 = entry_fn();
        if (!v2) {
            osDlClose(h);
            throw std::runtime_error("Plugin ae_game_v2_entry returned nullptr: " + label);
        }
        V3UpAdapterBinding* binding = nullptr;
        const AeGameV3* api_v3 = nullptr;
        AeGameSpecV3 spec_v3{};
        size_t align = AlignedStateBuffer::kMinAlignment;
        try {
            bindV2UpToV3Slot(v2, label, PluginAbiKind::V2, nullptr, binding, api_v3, spec_v3, align);
        } catch (...) {
            osDlClose(h);
            throw;
        }
        ae::core::RationalClockInfo clk{};
        (void)ae::core::validateRationalClock(spec_v3.clock, &clk);
        unload();
        handle_      = h;
        abi_kind_    = PluginAbiKind::V2;
        state_align_ = align;
        v3_api_      = api_v3;
        v3_spec_     = spec_v3;
        clock_info_  = clk;
        raw_v2_api_  = v2;
        raw_v1_api_  = nullptr;
        path_        = label;
        up_adapter_  = binding;
        return;
    }

    // 3. Priority 3: `ae_rules_get` -> AeRulesToV2Adapter -> lossless V2->V3 up-adapter
    if (osDlSym(h, "ae_rules_get") != nullptr) {
        osDlClose(h);
        auto adapter = std::make_unique<ae::abi::AeRulesToV2Adapter>();
        std::string rerr;
        if (!adapter->load_shared_library(open_path, rerr)) {
            throw std::runtime_error("AeRulesToV2Adapter failed for '" + label + "': " + rerr);
        }
        const AeGameV2* v2 = adapter->v2_table();
        V3UpAdapterBinding* binding = nullptr;
        const AeGameV3* api_v3 = nullptr;
        AeGameSpecV3 spec_v3{};
        size_t align = AlignedStateBuffer::kMinAlignment;
        bindV2UpToV3Slot(v2, label, PluginAbiKind::RulesV1, std::move(adapter), binding, api_v3, spec_v3, align);
        ae::core::RationalClockInfo clk{};
        (void)ae::core::validateRationalClock(spec_v3.clock, &clk);
        unload();
        handle_      = nullptr; // owned inside rules_adapter
        abi_kind_    = PluginAbiKind::RulesV1;
        state_align_ = align;
        v3_api_      = api_v3;
        v3_spec_     = spec_v3;
        clock_info_  = clk;
        raw_v2_api_  = v2;
        raw_v1_api_  = nullptr;
        path_        = label;
        up_adapter_  = binding;
        return;
    }

    // 4. Priority 4: Legacy V1 (`ae_game_v1_entry`) via lossless V1->V3 up-adapter
    if (void* sym_v1 = osDlSym(h, AE_GAME_V1_SYMBOL)) {
        auto entry_fn = reinterpret_cast<AeGameV1EntryFn>(sym_v1);
        const AeGameV1* v1 = entry_fn();
        if (!v1) {
            osDlClose(h);
            throw std::runtime_error("Plugin ae_game_v1_entry returned nullptr: " + label);
        }
        V3UpAdapterBinding* binding = nullptr;
        const AeGameV3* api_v3 = nullptr;
        AeGameSpecV3 spec_v3{};
        size_t align = AlignedStateBuffer::kMinAlignment;
        try {
            bindV1UpToV3Slot(v1, label, binding, api_v3, spec_v3, align);
        } catch (...) {
            osDlClose(h);
            throw;
        }
        ae::core::RationalClockInfo clk{};
        (void)ae::core::validateRationalClock(spec_v3.clock, &clk);
        unload();
        handle_      = h;
        abi_kind_    = PluginAbiKind::V1;
        state_align_ = align;
        v3_api_      = api_v3;
        v3_spec_     = spec_v3;
        clock_info_  = clk;
        raw_v2_api_  = nullptr;
        raw_v1_api_  = v1;
        path_        = label;
        up_adapter_  = binding;
        return;
    }

    std::string err = osDlErrorSafe();
    osDlClose(h);
    throw std::runtime_error("Missing entry symbol ('" AE_GAME_V3_SYMBOL "', '" AE_GAME_V2_SYMBOL
                             "', '" AE_GAME_V1_SYMBOL "', or 'ae_rules_get') in '" + label + "': " + err);
}

int GamePlugin::createV3(uint64_t seed,
                         const uint8_t* config_bytes, uint32_t config_len,
                         const uint8_t* data_pack_bytes, uint32_t data_pack_len,
                         void* state_buf,
                         uint64_t* out_config_xxh3,
                         uint64_t* out_data_pack_xxh3) const {
    if (!v3_api_ || !state_buf) return AE_V3_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(state_buf) % state_align_) != 0u) return AE_V3_ERR_STATE_ALIGN;
    if (out_config_xxh3)    *out_config_xxh3    = hashOpaqueBytes(config_bytes, config_len, kConfigHashSeed);
    if (out_data_pack_xxh3) *out_data_pack_xxh3 = hashOpaqueBytes(data_pack_bytes, data_pack_len, kDataPackSeed);
    const int rc = v3_api_->create_v3(seed, config_bytes, config_len, data_pack_bytes, data_pack_len, state_buf);
    if (rc == AE_V3_OK && host_params_) {
        std::lock_guard<std::mutex> lk(host_params_->mu);
        host_params_->valid = true;
        host_params_->seed  = seed;
        if (config_bytes && config_len > 0u) {
            host_params_->config_bytes.assign(config_bytes, config_bytes + config_len);
        } else {
            host_params_->config_bytes.clear();
        }
        if (data_pack_bytes && data_pack_len > 0u) {
            host_params_->data_pack_bytes.assign(data_pack_bytes, data_pack_bytes + data_pack_len);
        } else {
            host_params_->data_pack_bytes.clear();
        }
    }
    return rc;
}

void GamePlugin::destroyV3(void* state_buf) const {
    if (v3_api_ && state_buf) v3_api_->destroy(state_buf);
}

int GamePlugin::stepV3(void* state_buf,
                       const AeInputEventV3* events, uint32_t event_count,
                       const uint8_t* payload_bytes, uint32_t payload_len,
                       const AeHostSpeedV3* host_speed,
                       AeStepSummaryV3* out_summary,
                       AeCommandResultV3* out_cmd_results,
                       uint32_t* io_cmd_result_count) const {
    if (!v3_api_ || !state_buf || !out_summary) return AE_V3_ERR_INVALID_ARG;
    if (event_count > v3_spec_.max_events_per_tick) return AE_V3_ERR_TRUNCATION;
    if (event_count > 0u && !events) return AE_V3_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < event_count; ++i) {
        if (events[i].payload_len > 0u) {
            if (!payload_bytes) return AE_V3_ERR_TRUNCATION;
            const uint64_t end = static_cast<uint64_t>(events[i].payload_offset) +
                                 static_cast<uint64_t>(events[i].payload_len);
            if (end > static_cast<uint64_t>(payload_len)) return AE_V3_ERR_TRUNCATION;
        }
    }
    const AeHostSpeedV3 spd = host_speed ? *host_speed : ae_host_speed_v3_make(1u, 1u);
    if (!ae_host_speed_v3_is_valid(&spd)) return AE_V3_ERR_INVALID_ARG;
    if (out_cmd_results && io_cmd_result_count && *io_cmd_result_count < event_count) {
        return AE_V3_ERR_TRUNCATION;
    }
    return v3_api_->step_v3(state_buf, events, event_count, payload_bytes, payload_len,
                            &spd, out_summary, out_cmd_results, io_cmd_result_count);
}

int GamePlugin::submitPausedCommand(void* state_buf,
                                    const AeInputEventV3& ev,
                                    const uint8_t* payload, uint32_t payload_len,
                                    PausedCommandQueue& queue,
                                    AeCommandResultV3* out_res) const {
    if (!v3_api_ || !state_buf) return AE_V3_ERR_INVALID_ARG;
    // A206: Validate payload pointer/length and normalize event offset/length on both routes.
    if (payload_len > 0u && !payload) return AE_V3_ERR_TRUNCATION;
    AeInputEventV3 norm_ev = ev;
    norm_ev.payload_offset = 0u;
    norm_ev.payload_len    = payload_len;
    if (v3_api_->apply_paused_command != nullptr) {
        return v3_api_->apply_paused_command(state_buf, &norm_ev, payload_len > 0u ? payload : nullptr, out_res);
    }
    PausedCommandItem item{};
    item.event = norm_ev;
    if (payload_len > 0u) {
        item.payload.assign(payload, payload + payload_len);
    }
    queue.pending.push_back(std::move(item));
    if (out_res) {
        std::memset(out_res, 0, sizeof(*out_res));
        out_res->command_id = norm_ev.command_id;
        out_res->status     = AE_CMD_ACCEPTED;
        std::snprintf(out_res->diag_field, sizeof(out_res->diag_field), "paused_queue");
        std::snprintf(out_res->diag_msg, sizeof(out_res->diag_msg), "queued_for_resume_tick");
    }
    return AE_V3_OK;
}

int GamePlugin::stepWithPausedQueue(void* state_buf,
                                    const AeInputEventV3* events, uint32_t event_count,
                                    const uint8_t* payload_bytes, uint32_t payload_len,
                                    const AeHostSpeedV3& host_speed,
                                    PausedCommandQueue& queue,
                                    AeStepSummaryV3* out_summary,
                                    std::vector<AeCommandResultV3>& out_cmd_results) const {
    if (!v3_api_ || !state_buf || !out_summary) return AE_V3_ERR_INVALID_ARG;
    if (!ae_host_speed_v3_is_valid(&host_speed)) return AE_V3_ERR_INVALID_ARG;
    // A207: Preflight complete input span and every payload slice before mutating state or queue.
    if (event_count > 0u && !events) return AE_V3_ERR_INVALID_ARG;
    uint64_t incoming_payload_bytes = 0u;
    for (uint32_t i = 0; i < event_count; ++i) {
        if (events[i].payload_len > 0u) {
            if (!payload_bytes) return AE_V3_ERR_TRUNCATION;
            const uint64_t end = static_cast<uint64_t>(events[i].payload_offset) +
                                 static_cast<uint64_t>(events[i].payload_len);
            if (end > static_cast<uint64_t>(payload_len)) return AE_V3_ERR_TRUNCATION;
            incoming_payload_bytes += events[i].payload_len;
        }
    }

    out_cmd_results.clear();
    if (host_speed.paused_flag != 0u) {
        out_cmd_results.resize(event_count);
        PausedCommandQueue staged;
        for (uint32_t i = 0; i < event_count; ++i) {
            const uint8_t* pl = (events[i].payload_len > 0u) ? (payload_bytes + events[i].payload_offset) : nullptr;
            int prc = submitPausedCommand(state_buf, events[i], pl, events[i].payload_len,
                                          staged, &out_cmd_results[i]);
            if (prc != AE_V3_OK) return prc;
        }
        uint32_t zero_res = 0u;
        int rc = stepV3(state_buf, nullptr, 0u, nullptr, 0u, &host_speed, out_summary, nullptr, &zero_res);
        if (rc == AE_V3_OK && !staged.empty()) {
            queue.pending.insert(queue.pending.end(),
                                 std::make_move_iterator(staged.pending.begin()),
                                 std::make_move_iterator(staged.pending.end()));
        }
        return rc;
    }

    // Running / Resumed: prepend any queued paused commands deterministically before live tick events
    if (queue.empty()) {
        out_cmd_results.resize(event_count);
        uint32_t res_cap = event_count;
        int rc = stepV3(state_buf, events, event_count, payload_bytes, payload_len,
                        &host_speed, out_summary,
                        event_count > 0u ? out_cmd_results.data() : nullptr, &res_cap);
        if (rc == AE_V3_OK) out_cmd_results.resize(res_cap);
        return rc;
    }

    const uint64_t total_ev64 = static_cast<uint64_t>(queue.size()) + static_cast<uint64_t>(event_count);
    if (total_ev64 > v3_spec_.max_events_per_tick) return AE_V3_ERR_TRUNCATION;
    uint64_t queued_payload_bytes = 0u;
    for (const auto& item : queue.pending) queued_payload_bytes += item.payload.size();
    if (queued_payload_bytes + incoming_payload_bytes > std::numeric_limits<uint32_t>::max()) {
        return AE_V3_ERR_TRUNCATION;
    }

    std::vector<AeInputEventV3> merged_events;
    std::vector<uint8_t> merged_payload;
    merged_events.reserve(static_cast<size_t>(total_ev64));
    merged_payload.reserve(static_cast<size_t>(queued_payload_bytes + incoming_payload_bytes));
    for (const auto& item : queue.pending) {
        AeInputEventV3 ev = item.event;
        ev.payload_offset = static_cast<uint32_t>(merged_payload.size());
        ev.payload_len    = static_cast<uint32_t>(item.payload.size());
        merged_payload.insert(merged_payload.end(), item.payload.begin(), item.payload.end());
        merged_events.push_back(ev);
    }
    for (uint32_t i = 0; i < event_count; ++i) {
        AeInputEventV3 ev = events[i];
        if (ev.payload_len > 0u) {
            const uint32_t new_off = static_cast<uint32_t>(merged_payload.size());
            merged_payload.insert(merged_payload.end(),
                                  payload_bytes + ev.payload_offset,
                                  payload_bytes + ev.payload_offset + ev.payload_len);
            ev.payload_offset = new_off;
        } else {
            ev.payload_offset = 0u;
        }
        merged_events.push_back(ev);
    }

    const uint32_t total_ev = static_cast<uint32_t>(merged_events.size());
    out_cmd_results.resize(total_ev);
    uint32_t res_cap = total_ev;
    int rc = stepV3(state_buf, merged_events.data(), total_ev,
                    merged_payload.empty() ? nullptr : merged_payload.data(),
                    static_cast<uint32_t>(merged_payload.size()),
                    &host_speed, out_summary,
                    total_ev > 0u ? out_cmd_results.data() : nullptr, &res_cap);
    if (rc == AE_V3_OK) {
        queue.clear();
        out_cmd_results.resize(res_cap);
    }
    return rc;
}

int GamePlugin::buildFrameV3(const void* state_buf,
                             const void* prev_state_buf,
                             double alpha,
                             const AeFrameRecorderV3* rec,
                             void* rec_ctx) const {
    if (!v3_api_ || !state_buf || !rec) return AE_V3_ERR_INVALID_ARG;
    if (!v3_api_->build_frame) return AE_V3_ERR_UNSUPPORTED_VER;
    return v3_api_->build_frame(state_buf, prev_state_buf, alpha, rec, rec_ctx);
}

int GamePlugin::extractEntitiesV3(const void* state_buf,
                                  AeEntityObsHeader* out_header,
                                  AeEntityObsRecord* out_records,
                                  uint32_t record_capacity) const {
    if (!v3_api_ || !v3_api_->extract_entities || !state_buf) return AE_V3_ERR_INVALID_ARG;
    return v3_api_->extract_entities(state_buf, out_header, out_records, record_capacity);
}

int GamePlugin::saveStateV3(const void* state_buf, uint8_t* dst, uint32_t cap, uint32_t* out_len) const {
    if (!v3_api_ || !v3_api_->save_state || !state_buf || !out_len) return AE_V3_ERR_INVALID_ARG;
    return v3_api_->save_state(state_buf, dst, cap, out_len);
}

int GamePlugin::loadOrMigrateV3Atomic(void* live_state_buf,
                                      uint32_t from_schema_version,
                                      const uint8_t* src,
                                      uint32_t src_len) const {
    if (!v3_api_ || !live_state_buf || !src || src_len == 0u) return AE_V3_ERR_INVALID_ARG;
    return ae_v3_load_or_migrate_atomic(v3_api_, live_state_buf, from_schema_version, src, src_len);
}

AeRenderSourceKind GamePlugin::renderCpuFrameV3(const void* state_buf,
                                                uint32_t width, uint32_t height,
                                                std::vector<uint8_t>& out_rgb,
                                                std::vector<float>* out_depth,
                                                std::vector<uint16_t>* out_ids,
                                                AeRenderTelemetry* out_telemetry) const {
    out_rgb.clear();
    if (out_depth) out_depth->clear();
    if (out_ids)   out_ids->clear();
    if (out_telemetry) std::memset(out_telemetry, 0, sizeof(*out_telemetry));
    if (!v3_api_ || !state_buf || width == 0u || height == 0u) {
        return AE_RENDER_SOURCE_UNOBSERVED;
    }

    const size_t px = static_cast<size_t>(width) * static_cast<size_t>(height);

    // Genuine legacy V1 plugins implement render_cpu_frame(rgb, depth, id, tel) natively
    if (abi_kind_ == PluginAbiKind::V1 && raw_v1_api_ && raw_v1_api_->render_cpu_frame) {
        const void* inner = v1EnvInnerConst(state_buf);
        if (!inner) return AE_RENDER_SOURCE_UNOBSERVED;
        out_rgb.assign(px * 3u, 0u);
        std::vector<float> tmp_depth(px, 0.0f);
        std::vector<uint16_t> tmp_ids(px, 0u);
        AeRenderTelemetry tel{};
        int rc = raw_v1_api_->render_cpu_frame(inner, width, height,
                                               out_rgb.data(), tmp_depth.data(), tmp_ids.data(), &tel);
        if (rc != 0) {
            out_rgb.clear();
            return AE_RENDER_SOURCE_UNOBSERVED;
        }
        bool sha_zero = true;
        for (uint8_t b : tel.frame_sha256) {
            if (b != 0u) { sha_zero = false; break; }
        }
        if (sha_zero) {
            const auto digest = Sha256::bytes(out_rgb.data(), out_rgb.size());
            std::memcpy(tel.frame_sha256, digest.data(), digest.size());
        }
        if (out_depth) *out_depth = std::move(tmp_depth);
        if (out_ids)   *out_ids   = std::move(tmp_ids);
        if (out_telemetry) *out_telemetry = tel;
        return AE_RENDER_SOURCE_CPU_REF;
    }

    // Native V3 / V2: NEVER fabricate Depth=1.0 or ObjectID=1!
    if (!v3_api_->render_cpu_frame) {
        return AE_RENDER_SOURCE_UNOBSERVED;
    }

    std::vector<uint8_t> rgba(px * 4u, 0u);
    int rc = v3_api_->render_cpu_frame(state_buf, width, height, rgba.data());
    if (rc != 0) return AE_RENDER_SOURCE_UNOBSERVED;

    out_rgb.resize(px * 3u);
    uint64_t sum_rgb = 0;
    uint64_t white_px = 0;
    for (size_t i = 0; i < px; ++i) {
        const uint8_t r = rgba[i * 4 + 0];
        const uint8_t g = rgba[i * 4 + 1];
        const uint8_t b = rgba[i * 4 + 2];
        out_rgb[i * 3 + 0] = r;
        out_rgb[i * 3 + 1] = g;
        out_rgb[i * 3 + 2] = b;
        sum_rgb += static_cast<uint64_t>(r) + static_cast<uint64_t>(g) + static_cast<uint64_t>(b);
        if (r >= 250u && g >= 250u && b >= 250u) ++white_px;
    }

    if (out_telemetry) {
        out_telemetry->width  = width;
        out_telemetry->height = height;
        if (px > 0 && sum_rgb == 0) out_telemetry->black_frames = 1u;
        if (px > 0 && white_px == px) out_telemetry->white_frames = 1u;
        const auto digest = Sha256::bytes(out_rgb.data(), out_rgb.size());
        std::memcpy(out_telemetry->frame_sha256, digest.data(), digest.size());
    }
    return AE_RENDER_SOURCE_CPU_REF;
}

int GamePlugin::probeGeometryV3(const void* state_buf, uint32_t pose_index, AeGeometryProbe* out_probe,
                                bool* out_area_ratios_measured,
                                bool* out_probe_supported) const {
    if (out_area_ratios_measured) *out_area_ratios_measured = false;
    if (out_probe_supported) *out_probe_supported = false;
    if (!v3_api_ || !state_buf || !out_probe) return AE_V3_ERR_INVALID_ARG;
    // Never fabricate unmeasured area/edge ratio defaults (e.g. 0.85/1.15); leave unmeasured fields zeroed.
    std::memset(out_probe, 0, sizeof(*out_probe));
    out_probe->pose_index = pose_index;

    if (abi_kind_ == PluginAbiKind::V1 && raw_v1_api_ && raw_v1_api_->probe_geometry) {
        const void* inner = v1EnvInnerConst(state_buf);
        if (!inner) return AE_V3_ERR_INVALID_ARG;
        const int rc = raw_v1_api_->probe_geometry(inner, pose_index, out_probe);
        if (rc == 0) {
            if (out_area_ratios_measured) *out_area_ratios_measured = true;
            if (out_probe_supported) *out_probe_supported = true;
        }
        return rc;
    }
    if (v3_api_->probe_geometry) {
        double min_clear = 0.0;
        uint32_t interpen = 0u;
        int rc = v3_api_->probe_geometry(state_buf, &min_clear, &interpen);
        if (rc != 0) return rc;
        out_probe->self_intersections = interpen;
        out_probe->max_penetration_mm = (min_clear < 0.0) ? (-min_clear * 1000.0) : 0.0;
        if (out_probe_supported) *out_probe_supported = true;
    }
    return AE_V3_OK;
}

bool GamePlugin::extractLegacyV1StateFrame(const void* state_buf, AeStateFrame* out_v1_state) const {
    if (abi_kind_ != PluginAbiKind::V1 || !state_buf || !out_v1_state) return false;
    const auto* env = static_cast<const V1UpEnvelope*>(state_buf);
    if (env->magic != kV1UpMagic) return false;
    *out_v1_state = env->curr_v1;
    return true;
}

std::string GamePlugin::formatLastError(int rc, const void* state_buf) const {
    std::string out = "rc=" + std::to_string(rc);
    if (v3_api_ && v3_api_->get_last_error && state_buf) {
        const char* msg = v3_api_->get_last_error(state_buf);
        if (msg && msg[0] != '\0') {
            out += ": " + Json::sanitizeUtf8(std::string(msg));
        }
    }
    return out;
}

HotReloadMetrics GamePlugin::hotReload(const std::string& new_so_path, AlignedStateBuffer* state_buf) {
    using Clock = std::chrono::steady_clock;
    HotReloadMetrics m{};
    auto t0 = Clock::now();

    const bool had_state = (state_buf != nullptr && !state_buf->empty() && v3_api_ != nullptr);
    const uint32_t old_schema_ver = stateSchemaVersion();
    m.old_schema_version = old_schema_ver;

    // Capture host-owned immutable seed / config_bytes / data_pack_bytes before loading next plugin.
    uint64_t preserved_seed = v3_spec_.default_seed;
    std::vector<uint8_t> preserved_cfg;
    std::vector<uint8_t> preserved_dp;
    bool had_host_params = false;
    if (host_params_) {
        std::lock_guard<std::mutex> lk(host_params_->mu);
        if (host_params_->valid) {
            had_host_params = true;
            preserved_seed  = host_params_->seed;
            preserved_cfg   = host_params_->config_bytes;
            preserved_dp    = host_params_->data_pack_bytes;
        }
    }

    // Never overwrite .so in place: always stage via content-addressed `fork_<sha12>.so`.
    auto t_ld0 = Clock::now();
    const std::string avoid_path = !staged_so_path_.empty() ? staged_so_path_ : path_;
    const std::string staged_path = stageVersionedPluginPath(new_so_path, "", avoid_path);
    m.staged_path = staged_path;

    GamePlugin next_plugin;
    try {
        next_plugin.loadInternal(staged_path, new_so_path);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(staged_path, ec);
        throw;
    }
    next_plugin.staged_so_path_ = staged_path;
    next_plugin.owns_staged_so_ = true;
    auto t_ld1 = Clock::now();
    m.load_verify_ms = std::chrono::duration<double, std::milli>(t_ld1 - t_ld0).count();
    m.new_schema_version = next_plugin.stateSchemaVersion();

    // A208: Require matching game_id before ANY state transfer (fast same-schema OR save/load/migrate).
    if (had_state && std::strcmp(next_plugin.v3Spec().game_id, v3_spec_.game_id) != 0) {
        throw std::runtime_error(
            std::string("Atomic hotReload aborted: game_id mismatch (old='") + v3_spec_.game_id +
            "', new='" + next_plugin.v3Spec().game_id + "'); old instance preserved");
    }

    const bool same_v3_layout =
        had_state &&
        abi_kind_ == PluginAbiKind::V3 &&
        next_plugin.abiKind() == PluginAbiKind::V3 &&
        next_plugin.stateSchemaVersion() == old_schema_ver &&
        next_plugin.stateBytes() == state_buf->size() &&
        state_buf->alignment() >= next_plugin.stateAlign() &&
        std::strcmp(next_plugin.v3Spec().game_id, v3_spec_.game_id) == 0;

    auto t_st0 = Clock::now();
    AlignedStateBuffer next_state;
    if (had_state) {
        if (same_v3_layout) {
            // A209: Preserve exact preimage so a rejected on_hot_reload callback never leaves mutations in live state.
            if (next_plugin.on_hot_reload_fn_ != nullptr) {
                std::vector<uint8_t> preimage(state_buf->data(), state_buf->data() + state_buf->size());
                const int hrc = next_plugin.on_hot_reload_fn_(
                    state_buf->data(),
                    preserved_cfg.empty() ? nullptr : preserved_cfg.data(),
                    static_cast<uint32_t>(preserved_cfg.size()),
                    preserved_dp.empty() ? nullptr : preserved_dp.data(),
                    static_cast<uint32_t>(preserved_dp.size()));
                if (hrc != AE_V3_OK) {
                    std::memcpy(state_buf->data(), preimage.data(), preimage.size());
                    throw std::runtime_error("Atomic hotReload aborted: ae_game_v3_on_hot_reload failed (rc=" +
                                             std::to_string(hrc) + "); old instance preserved");
                }
            }
            m.state_preserved     = true;
            m.zero_copy_handoff   = true;
            m.schema_migrated     = false;
            m.config_preserved    = true;
            m.data_pack_preserved = true;
        } else {
            // Schema upgrade, size change, or legacy up-adapter: atomic save -> createV3(with preserved cfg/dp) -> migrate.
            const uint32_t snap_cap = static_cast<uint32_t>(stateBytes()) + 4096u;
            std::vector<uint8_t> snap(snap_cap);
            uint32_t snap_bytes = 0u;
            const int s_rc = saveStateV3(state_buf->data(), snap.data(), snap_cap, &snap_bytes);
            if (s_rc != 0 || snap_bytes == 0u || snap_bytes > snap_cap) {
                throw std::runtime_error("Atomic hotReload aborted: save_state failed (rc=" +
                                         std::to_string(s_rc) + "); old instance preserved");
            }
            snap.resize(snap_bytes);

            next_state.resize(next_plugin.stateBytes(), next_plugin.stateAlign());
            const uint64_t eff_seed = had_host_params ? preserved_seed : next_plugin.v3Spec().default_seed;
            const int c_rc = next_plugin.createV3(
                eff_seed,
                preserved_cfg.empty() ? nullptr : preserved_cfg.data(),
                static_cast<uint32_t>(preserved_cfg.size()),
                preserved_dp.empty() ? nullptr : preserved_dp.data(),
                static_cast<uint32_t>(preserved_dp.size()),
                next_state.data());
            if (c_rc != 0) {
                throw std::runtime_error("Atomic hotReload aborted: new plugin create_v3() failed (rc=" +
                                         std::to_string(c_rc) + "); old instance preserved");
            }
            const int l_rc = next_plugin.loadOrMigrateV3Atomic(
                next_state.data(), old_schema_ver,
                snap.data(), static_cast<uint32_t>(snap.size()));
            if (l_rc != 0) {
                next_plugin.destroyV3(next_state.data());
                throw std::runtime_error("Atomic hotReload aborted: new plugin load/migrate failed (rc=" +
                                         std::to_string(l_rc) + "); old instance preserved");
            }
            m.state_preserved     = true;
            m.zero_copy_handoff   = false;
            m.schema_migrated     = (next_plugin.stateSchemaVersion() != old_schema_ver);
            m.config_preserved    = true;
            m.data_pack_preserved = true;
        }
    }
    auto t_st1 = Clock::now();
    m.state_restore_ms = std::chrono::duration<double, std::milli>(t_st1 - t_st0).count();

    if (had_host_params) {
        next_plugin.setHostCreateParams(
            preserved_seed,
            preserved_cfg.empty() ? nullptr : preserved_cfg.data(),
            static_cast<uint32_t>(preserved_cfg.size()),
            preserved_dp.empty() ? nullptr : preserved_dp.data(),
            static_cast<uint32_t>(preserved_dp.size()));
    }

    auto t_un0 = Clock::now();
    if (had_state && !same_v3_layout && v3_api_) {
        destroyV3(state_buf->data());
    }
    unload();
    auto t_un1 = Clock::now();
    m.unload_ms = std::chrono::duration<double, std::milli>(t_un1 - t_un0).count();

    *this = std::move(next_plugin);
    if (had_state && !same_v3_layout) {
        state_buf->swap(next_state);
    }
    m.total_reload_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return m;
}

HotReloadMetrics GamePlugin::hotReload(const std::string& new_so_path, std::vector<uint8_t>* state_buf) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    AlignedStateBuffer tmp;
    const bool had = (state_buf != nullptr && !state_buf->empty());
    double copy_ms = 0.0;
    if (had) {
        auto c0 = Clock::now();
        tmp.resize(state_buf->size(), stateAlign());
        std::memcpy(tmp.data(), state_buf->data(), state_buf->size());
        copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    }
    HotReloadMetrics m = hotReload(new_so_path, had ? &tmp : nullptr);
    if (had) {
        auto c1 = Clock::now();
        state_buf->assign(tmp.data(), tmp.data() + tmp.size());
        copy_ms += std::chrono::duration<double, std::milli>(Clock::now() - c1).count();
        // A210: Copying wrapper performed two full state transfers; report end-to-end zero_copy_handoff=false.
        m.zero_copy_handoff = false;
        m.state_restore_ms += copy_ms;
    }
    m.total_reload_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return m;
}

} // namespace ae
