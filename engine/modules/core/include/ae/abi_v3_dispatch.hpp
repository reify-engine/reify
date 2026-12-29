#pragma once
// engine/modules/core/include/ae/abi_v3_dispatch.hpp
// Wave 3 C17: Single-Source Dual-Binding (`dev_plugin` .so <-> `AE_LINK_MODE_MONOLITHIC` static direct link).
//
// Frozen `ae/abi_v3.h` (`0x2aef63a7477ad85e`) is NEVER modified.
// Game source files include this header and export `ae_game_v3_entry()` with `AE_GAME_V3_EXPORT`:
//   - Development / hot-swap (`reify_game_plugin`): compiles to `.so`/`.dylib` with dlopen hot-reload.
//   - Monolithic single-binary (`reify_game_monolithic`, `-DAE_LINK_MODE_MONOLITHIC=1`):
//     statically links the exact same game C++ TU with ZERO PLT/GOT indirection tax and
//     0-bit identical state/draw hashes (`-ffp-contract=off -fno-fast-math`).

#include "ae/abi_v3.h"

#if defined(AE_LINK_MODE_MONOLITHIC) && (AE_LINK_MODE_MONOLITHIC != 0)
  #define AE_IS_MONOLITHIC_BUILD 1
  #define AE_LINK_MODE_NAME "monolithic"
  #ifdef __cplusplus
    #define AE_GAME_V3_EXPORT extern "C"
  #else
    #define AE_GAME_V3_EXPORT
  #endif
#else
  #define AE_IS_MONOLITHIC_BUILD 0
  #define AE_LINK_MODE_NAME "plugin"
  #if defined(_WIN32)
    #ifdef __cplusplus
      #define AE_GAME_V3_EXPORT extern "C" __declspec(dllexport)
    #else
      #define AE_GAME_V3_EXPORT __declspec(dllexport)
    #endif
  #else
    #ifdef __cplusplus
      #define AE_GAME_V3_EXPORT extern "C" __attribute__((visibility("default")))
    #else
      #define AE_GAME_V3_EXPORT __attribute__((visibility("default")))
    #endif
  #endif
#endif

// Optional direct-call dispatch macros for hot loops in monolithic builds.
#if AE_IS_MONOLITHIC_BUILD && defined(AE_MONOLITHIC_STEP_FN)
  #define AE_CALL_STEP_V3(api, st, evs, n, pay, plen, spd, sum, res, rcap) \
      AE_MONOLITHIC_STEP_FN((st), (evs), (n), (pay), (plen), (spd), (sum), (res), (rcap))
#else
  #define AE_CALL_STEP_V3(api, st, evs, n, pay, plen, spd, sum, res, rcap) \
      ((api)->step_v3((st), (evs), (n), (pay), (plen), (spd), (sum), (res), (rcap)))
#endif

#if AE_IS_MONOLITHIC_BUILD && defined(AE_MONOLITHIC_BUILD_FRAME_FN)
  #define AE_CALL_BUILD_FRAME_V3(api, st, prev_st, alpha, rec, rctx) \
      AE_MONOLITHIC_BUILD_FRAME_FN((st), (prev_st), (alpha), (rec), (rctx))
#else
  #define AE_CALL_BUILD_FRAME_V3(api, st, prev_st, alpha, rec, rctx) \
      ((api)->build_frame((st), (prev_st), (alpha), (rec), (rctx)))
#endif

#if AE_IS_MONOLITHIC_BUILD && defined(AE_MONOLITHIC_PUSH_INST3D_FN)
  #define AE_REC_PUSH_INST3D(rec, ctx, inst) AE_MONOLITHIC_PUSH_INST3D_FN((ctx), (inst))
#else
  #define AE_REC_PUSH_INST3D(rec, ctx, inst) ((rec)->push_instance_3d((ctx), (inst)))
#endif

#ifdef __cplusplus

#include "ae/core/hash.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#if AE_IS_MONOLITHIC_BUILD
// Statically linked entry symbol provided by the game TU in `reify_game_monolithic(...)`.
extern "C" const AeGameV3* ae_game_v3_entry(void);
#endif

namespace ae {

// Shared ABI v3 table + spec ingress validator (A097, A120).
// Validates required callbacks, layout hash, capacities, 64-cell L3 ceiling, alignment,
// table/spec agreement, and NUL-terminated <= 23-byte game_id before any allocation.
inline bool validateGameV3TableAndSpec(const AeGameV3* api,
                                       AeGameSpecV3* out_spec = nullptr,
                                       std::string* out_err = nullptr) noexcept {
    auto fail = [&](const char* msg) noexcept -> bool {
        if (out_err) *out_err = msg;
        return false;
    };
    if (!api) return fail("AeGameV3 table pointer is null");
    if (api->abi_version != AE_ABI_VERSION_3 || api->struct_size != sizeof(AeGameV3)) {
        return fail("AeGameV3 ABI version or struct_size mismatch");
    }
    if (api->layout_hash != ae_abi_v3_compute_layout_hash()) {
        return fail("AeGameV3 layout_hash mismatch");
    }
    if (!ae_v3_validate_table(api)) {
        return fail("AeGameV3 failed table/callback/alignment/capacity validation");
    }
    if (api->l3_cell_count > 64u) {
        return fail("AeGameV3 l3_cell_count exceeds 64-bit mask ceiling");
    }

    AeGameSpecV3 spec{};
    api->get_spec(&spec);
    if (spec.abi_version != AE_ABI_VERSION_3 || spec.struct_size != sizeof(AeGameSpecV3)) {
        return fail("AeGameSpecV3 ABI version or struct_size mismatch");
    }
    if (spec.layout_hash != ae_abi_v3_compute_layout_hash()) {
        return fail("AeGameSpecV3 layout_hash mismatch");
    }
    if (spec.state_bytes == 0u || !ae_v2_is_valid_align(spec.state_align)) {
        return fail("AeGameSpecV3 invalid state_bytes or state_align");
    }
    if (spec.state_bytes != api->state_bytes || spec.state_align != api->state_align) {
        return fail("AeGameSpecV3 state_bytes/state_align disagrees with AeGameV3 table");
    }
    if (spec.state_schema_version != api->state_schema_version) {
        return fail("AeGameSpecV3 state_schema_version disagrees with AeGameV3 table");
    }
    if (spec.max_events_per_tick == 0u || spec.max_events_per_tick != api->max_events_per_tick) {
        return fail("AeGameSpecV3 max_events_per_tick invalid or disagrees with AeGameV3 table");
    }
    if (spec.max_entities != api->max_entities) {
        return fail("AeGameSpecV3 max_entities disagrees with AeGameV3 table");
    }
    if (spec.l3_required_cells > 64u) {
        return fail("AeGameSpecV3 l3_required_cells exceeds 64-bit mask ceiling");
    }
    if (std::memchr(spec.game_id, '\0', sizeof(spec.game_id)) == nullptr || spec.game_id[0] == '\0') {
        return fail("AeGameSpecV3 game_id must be non-empty and NUL-terminated within 23 bytes");
    }
    if (std::memchr(spec.version, '\0', sizeof(spec.version)) == nullptr) {
        return fail("AeGameSpecV3 version must be NUL-terminated within 15 bytes");
    }
    if (out_spec) *out_spec = spec;
    return true;
}

// Canonical 64-bit XXH3 digest of all draw commands emitted by `build_frame()`.
// Identical between `dev_plugin` (.so) and `AE_LINK_MODE_MONOLITHIC` static binary.
struct DirectFrameDigestState {
    uint64_t hash            = 0xD2A0F2A3E1C4B5A7ULL;
    uint32_t camera_count    = 0u;
    uint32_t light_count     = 0u;
    uint32_t inst3d_count    = 0u;
    uint32_t rect2d_count    = 0u;
    uint32_t img2d_count     = 0u;
    uint32_t text2d_count    = 0u;
    uint32_t audio_count     = 0u;
    bool     recorder_failed = false;

    void mix(uint32_t tag, const void* data, size_t len) noexcept {
        const uint64_t elem = ae::core::xxh3_64(data, len, static_cast<uint64_t>(tag) ^ hash);
        uint64_t pair[2] = {hash, elem};
        hash = ae::core::xxh3_64(pair, sizeof(pair), 0xA3C59AC3D2E41F01ULL ^ tag);
    }
};

inline uint64_t computeFrameDrawDigest64(const AeGameV3* api,
                                         const void* state_buf,
                                         const void* prev_state_buf = nullptr,
                                         double alpha = 1.0,
                                         uint32_t* out_inst3d_count = nullptr) noexcept {
    if (!api || !state_buf || !api->build_frame) {
        if (out_inst3d_count) *out_inst3d_count = 0u;
        return 0ULL;
    }

    DirectFrameDigestState ds{};
    AeFrameRecorderV3 rec{};
    rec.recorder_version = AE_FRAME_RECORDER_V3_VER;
    rec.struct_size      = static_cast<uint32_t>(sizeof(AeFrameRecorderV3));
    rec.layout_hash      = ae_abi_v3_compute_layout_hash();

    rec.set_camera = [](void* ctx, const AeFrameCameraV3* cam) -> int {
        if (!ctx || !cam) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        ++s->camera_count;
        s->mix(0x101u, cam, sizeof(*cam));
        return AE_V3_OK;
    };
    rec.push_light = [](void* ctx, const AeFrameLightV3* l) -> int {
        if (!ctx || !l) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        ++s->light_count;
        s->mix(0x102u, l, sizeof(*l));
        return AE_V3_OK;
    };
    rec.push_instance_3d = [](void* ctx, const AeFrameInstance3DV3* inst) -> int {
        if (!ctx || !inst) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        ++s->inst3d_count;
        s->mix(0x103u, inst, sizeof(*inst));
        return AE_V3_OK;
    };
    rec.push_2d_rect = [](void* ctx, const AeFrame2DRectV3* r) -> int {
        if (!ctx || !r) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        ++s->rect2d_count;
        s->mix(0x104u, r, sizeof(*r));
        return AE_V3_OK;
    };
    rec.push_2d_image = [](void* ctx, const AeFrame2DImageV3* img) -> int {
        if (!ctx || !img) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        ++s->img2d_count;
        s->mix(0x105u, img, sizeof(*img));
        return AE_V3_OK;
    };
    rec.push_2d_text_utf8 = [](void* ctx, const AeFrame2DTextV3* txt, const char* utf8_bytes) -> int {
        if (!ctx) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        if (!txt || (txt->text_byte_len > 0u && utf8_bytes == nullptr)) {
            s->recorder_failed = true;
            return AE_V3_ERR_INVALID_ARG;
        }
        ++s->text2d_count;
        s->mix(0x106u, txt, sizeof(*txt));
        if (txt->text_byte_len > 0u) {
            s->mix(0x107u, utf8_bytes, txt->text_byte_len);
        }
        return AE_V3_OK;
    };
    rec.push_audio_event = [](void* ctx, const AeAudioEventV3* ev) -> int {
        if (!ctx || !ev) return AE_V3_ERR_INVALID_ARG;
        auto* s = static_cast<DirectFrameDigestState*>(ctx);
        ++s->audio_count;
        s->mix(0x108u, ev, sizeof(*ev));
        return AE_V3_OK;
    };

    const int rc = AE_CALL_BUILD_FRAME_V3(
        api, state_buf, prev_state_buf ? prev_state_buf : state_buf, alpha, &rec, &ds);
    if (rc != AE_V3_OK || ds.recorder_failed) {
        if (out_inst3d_count) *out_inst3d_count = 0u;
        return 0ULL;
    }

    const uint32_t counts[7] = {
        ds.camera_count, ds.light_count, ds.inst3d_count,
        ds.rect2d_count, ds.img2d_count, ds.text2d_count, ds.audio_count
    };
    ds.mix(0x1FFu, counts, sizeof(counts));
    if (out_inst3d_count) *out_inst3d_count = ds.inst3d_count;
    return ds.hash;
}

// Header-only direct static-link driver for `AE_LINK_MODE_MONOLITHIC` (zero dlopen / zero PLT-GOT tax).
class DirectV3Driver {
public:
    DirectV3Driver() = default;
    ~DirectV3Driver() { destroy(); }

    DirectV3Driver(const DirectV3Driver&) = delete;
    DirectV3Driver& operator=(const DirectV3Driver&) = delete;

#if AE_IS_MONOLITHIC_BUILD
    bool bindStatic(std::string* out_err = nullptr) noexcept {
        return bindApi(ae_game_v3_entry(), out_err);
    }
#endif

    bool bindApi(const AeGameV3* api, std::string* out_err = nullptr) noexcept {
        destroy();
        AeGameSpecV3 spec{};
        if (!validateGameV3TableAndSpec(api, &spec, out_err)) {
            return false;
        }
        api_  = api;
        spec_ = spec;
        return true;
    }

    int create(uint64_t seed,
               const uint8_t* cfg = nullptr, uint32_t cfg_len = 0u,
               const uint8_t* dp = nullptr,  uint32_t dp_len  = 0u) {
        if (!api_) return AE_V3_ERR_INVALID_ARG;
        destroyStateOnly();

        const size_t align = std::max<size_t>(64u, static_cast<size_t>(spec_.state_align));
        const size_t size  = static_cast<size_t>(spec_.state_bytes);
        state_mem_   = ::operator new(size, std::align_val_t(align));
        state_align_ = align;
        std::memset(state_mem_, 0, size);

        const int rc = api_->create_v3(seed, cfg, cfg_len, dp, dp_len, state_mem_);
        if (rc != AE_V3_OK) {
            ::operator delete(state_mem_, std::align_val_t(state_align_));
            state_mem_   = nullptr;
            state_align_ = 0u;
            return rc;
        }
        state_live_ = true;
        return AE_V3_OK;
    }

    void destroy() noexcept {
        destroyStateOnly();
        api_  = nullptr;
        spec_ = AeGameSpecV3{};
    }

    int step(const AeInputEventV3* events, uint32_t event_count,
             const uint8_t* payload_bytes, uint32_t payload_len,
             uint32_t speed_num, uint32_t speed_den,
             AeStepSummaryV3* out_summary,
             AeCommandResultV3* out_cmd_results = nullptr,
             uint32_t* inout_cmd_result_cap = nullptr) noexcept {
        if (!api_ || !state_live_ || !out_summary) return AE_V3_ERR_INVALID_ARG;
        AeHostSpeedV3 host_speed = ae_host_speed_v3_make(speed_num, speed_den);
        uint32_t cap = inout_cmd_result_cap ? *inout_cmd_result_cap : 0u;
        const int rc = AE_CALL_STEP_V3(api_, state_mem_, events, event_count,
                                       payload_bytes, payload_len, &host_speed,
                                       out_summary, out_cmd_results, &cap);
        if (inout_cmd_result_cap) *inout_cmd_result_cap = cap;
        return rc;
    }

    // Tight deterministic batch stepper (0 heap allocations inside loop).
    int stepBatch(uint64_t ticks,
                  uint32_t speed_num, uint32_t speed_den,
                  AeStepSummaryV3* out_last_summary,
                  uint64_t* out_state_chain_xxh3 = nullptr) noexcept {
        if (!api_ || !state_live_ || !out_last_summary) return AE_V3_ERR_INVALID_ARG;
        AeHostSpeedV3 host_speed = ae_host_speed_v3_make(speed_num, speed_den);
        AeStepSummaryV3 sum{};
        uint64_t chain = 0xC17B0001DEADBEEFULL;
        for (uint64_t i = 0; i < ticks; ++i) {
            uint32_t cap = 0u;
            const int rc = AE_CALL_STEP_V3(api_, state_mem_, nullptr, 0u, nullptr, 0u,
                                           &host_speed, &sum, nullptr, &cap);
            if (rc != AE_V3_OK) return rc;
            if (out_state_chain_xxh3) {
                uint64_t pair[2] = {chain, sum.state_hash_64};
                chain = ae::core::xxh3_64(pair, sizeof(pair), sum.tick);
            }
        }
        *out_last_summary = sum;
        if (out_state_chain_xxh3) *out_state_chain_xxh3 = chain;
        return AE_V3_OK;
    }

    uint64_t computeDrawDigest64(uint32_t* out_inst3d_count = nullptr) const noexcept {
        return ae::computeFrameDrawDigest64(api_, state_mem_, state_mem_, 1.0, out_inst3d_count);
    }

    const AeGameV3* api() const noexcept { return api_; }
    const AeGameSpecV3& spec() const noexcept { return spec_; }
    const void* state() const noexcept { return state_mem_; }
    void* state() noexcept { return state_mem_; }
    bool isLive() const noexcept { return state_live_; }

private:
    void destroyStateOnly() noexcept {
        if (state_mem_) {
            if (state_live_ && api_ && api_->destroy) {
                api_->destroy(state_mem_);
            }
            ::operator delete(state_mem_, std::align_val_t(state_align_));
            state_mem_   = nullptr;
            state_align_ = 0u;
            state_live_  = false;
        }
    }

    const AeGameV3* api_ = nullptr;
    AeGameSpecV3    spec_{};
    void*           state_mem_   = nullptr;
    size_t          state_align_ = 0u;
    bool            state_live_  = false;
};

} // namespace ae
#endif // __cplusplus
