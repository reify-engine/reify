#pragma once
// ae/core/canonical_timeline.hpp — Single canonical ABI v3 rational clock validator,
// .aei3 tape header validator, and deterministic V3 tape timeline stepper/runner.
// Shared across ae_session (Session::replay, reify play --replay) and
// ae_verify (reify run --mode replay, plugin_worker, reify inspect, reify diff, fuzzer golden).

#include "ae/abi_v3.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ae::core {

// Reserved host-control event encoding inside standard .aei3 tapes (ABI v3 header untouched).
inline constexpr uint32_t kTapeSourceHostControl = 0xAE000001u;
inline constexpr uint32_t kTapeHostActionSpeed   = 0u;           // v[0] = speed_num, v[1] = speed_den
inline constexpr uint32_t kTapeFlagWhilePaused   = 0x80000000u;  // Bit 31: command issued while 0x PAUSED

struct CanonicalError {
    bool        ok = true;
    std::string code;
    std::string message;

    [[nodiscard]] std::string formatted() const {
        return code.empty() ? message : (code + ": " + message);
    }

    static CanonicalError success() { return CanonicalError{true, {}, {}}; }
    static CanonicalError fail(std::string c, std::string msg) {
        return CanonicalError{false, std::move(c), std::move(msg)};
    }
};

struct RationalClockInfo {
    uint32_t tick_hz          = 0;
    uint32_t sample_hz        = 0;
    uint64_t samples_per_tick = 0;
    int64_t  tick_ns          = 0;
};

// Single canonical rational clock validator:
//   - tick_num > 0, tick_den > 0, audio_sample_hz > 0, audio_block_frames > 0
//   - exact integer tick_hz (tick_den % tick_num == 0 && tick_den / tick_num > 0)
//   - exact integer audio samples per tick (ae_clock_samples_per_tick(&clock, &spt) && spt > 0)
[[nodiscard]] CanonicalError validateRationalClock(const AeRationalClock& clock,
                                                   RationalClockInfo* outInfo = nullptr);

// Shared checked host speed validation & tape speed-control decoding (A098).
[[nodiscard]] CanonicalError validateHostSpeedV3(uint32_t speed_num,
                                                 uint32_t speed_den,
                                                 AeHostSpeedV3* outSpeed = nullptr);
[[nodiscard]] CanonicalError validateHostSpeedV3(const AeHostSpeedV3& spd,
                                                 AeHostSpeedV3* outSpeed = nullptr);
[[nodiscard]] CanonicalError decodeTapeSpeedEventV3(const AeInputEventV3& ev,
                                                    AeHostSpeedV3& outSpeed);

struct TapeHeaderValidationOptions {
    bool             is_legacy_v1            = false;
    bool             enforce_identity_and_hz = true; // false only when gate.cpp evaluates game_id/tick_hz as gate failures
    bool             enforce_config_datapack = true; // false only for diff --after override comparisons
    std::string_view tape_label              = "tape";
};

// Single canonical .aei3 tape header validator:
//   Checks ABI version & layout hash, plugin rational clock, tape version/magic/layout_hash/speed_den,
//   game_id, tick_hz, config_xxh3_64, and data_pack_xxh3_64 in deterministic order with unified error codes.
[[nodiscard]] CanonicalError validateTapeHeaderV3(const AeGameSpecV3& spec,
                                                  const AeInputTapeHeaderV3& header,
                                                  uint64_t actualConfigHash,
                                                  uint64_t actualDataPackHash,
                                                  const TapeHeaderValidationOptions& opts = {},
                                                  RationalClockInfo* outClock = nullptr);

enum class ReplayAddressMode : uint8_t {
    Auto     = 0,
    Absolute = 1,
    Relative = 2,
};

struct ReplayPlanRequest {
    AeInputTapeHeaderV3   header{};
    const AeInputEventV3* events           = nullptr;
    size_t                event_count      = 0;
    bool                  has_resume_save  = false;
    uint64_t              resume_base_tick = 0;
    ReplayAddressMode     address_mode     = ReplayAddressMode::Auto;
    bool                  has_tick_limit   = false;
    uint64_t              tick_limit       = 0;
    bool                  is_legacy_v1     = false;
    std::string_view      tape_label       = "tape";
};

struct ReplayPlan {
    uint64_t          base_tick     = 0; // Absolute starting tick B
    uint64_t          declared_end  = 0; // Exclusive absolute end tick declared by tape
    uint64_t          limit_end     = 0; // Exclusive absolute end tick after optional tick_limit
    uint64_t          delta_ticks   = 0; // declared_end - base_tick
    uint64_t          planned_ticks = 0; // limit_end - base_tick
    uint64_t          event_offset  = 0; // abs_tick = raw_tick + event_offset
    ReplayAddressMode resolved_mode = ReplayAddressMode::Absolute;
    AeHostSpeedV3     initial_speed = ae_host_speed_v3_make(1u, 1u);
};

// Single canonical replay planner shared across core timeline, session WAL recovery, and streaming replay.
// Enforces tail-tape base_tick (`header._pad0 > 0`) invariants before any state allocation or stepping.
[[nodiscard]] CanonicalError planReplay(const ReplayPlanRequest& req, ReplayPlan& outPlan);

struct CanonicalTapeViewV3 {
    AeInputTapeHeaderV3   header{};
    const AeInputEventV3* events        = nullptr;
    size_t                event_count   = 0;
    const uint8_t*        payload_bytes = nullptr;
    size_t                payload_size  = 0;
    bool                  is_legacy_v1  = false;
};

struct CanonicalStepOutputV3 {
    uint32_t                       tick_index = 0; // 0-based input tick index
    bool                           advanced   = true;  // false if tape remained 0/1 paused without a resume event
    bool                           paused     = false; // true if speed_num == 0
    bool                           finished   = false; // true if step committed AE_EXEC_FINISHED
    AeStepSummaryV3                summary{};
    AeHostSpeedV3                  step_speed{};
    std::vector<AeInputEventV3>    live_events;        // Non-host, non-paused events executed on this tick
    std::vector<AeCommandResultV3> paused_cmd_results; // Paused commands applied immediately before step_v3
    std::vector<AeCommandResultV3> step_cmd_results;   // Results returned by step_v3 (includes FIFO paused queue if apply_paused_command == NULL)
    std::vector<AeHudSlotV2>       hud_slots;
    std::vector<AeContactEventV2>  contacts;
    std::vector<AeAudioEventV3>    audio_events;
    std::vector<float>             audio_pcm;          // Stereo f32 PCM for this tick (when synth_audio enabled)
};

struct CanonicalTrailingOutputV3 {
    std::vector<AeCommandResultV3> paused_cmd_results;
    AeHostSpeedV3                  final_speed{};
    uint64_t                       final_state_hash = 0;
};

struct CanonicalTapeResultV3 {
    uint64_t          ticks_executed         = 0;
    uint64_t          final_state_hash       = 0;
    AeStepSummaryV3   last_summary{};
    AeHostSpeedV3     final_speed{};
    bool              paused                    = false;
    bool              finished                  = false;
    bool              halted_while_paused       = false;
    bool              trailing_boundary_applied = false;
    uint64_t          config_hash            = 0;
    uint64_t          data_pack_hash         = 0;
    RationalClockInfo clock{};
    std::string       state_chain_sha256;
    std::string       command_results_sha256;
    std::string       audio_events_sha256;
    std::string       reference_pcm_sha256;
    uint64_t          accepted_commands      = 0;
    uint64_t          rejected_commands      = 0;
};

struct CanonicalStepperOptionsV3 {
    TapeHeaderValidationOptions header_opts{};
    bool                        has_seed_override    = false;
    uint64_t                    seed_override        = 0;
    bool                        has_tick_limit       = false;
    uint32_t                    tick_limit           = 0;
    bool                        extract_step_events  = true;
    bool                        synth_audio          = true;
    bool                        validate_header      = true;
    // Optional caller-owned aligned state buffers (allocated with api->state_bytes, api->state_align).
    // When external_state != nullptr, init() calls create_v3 into external_state and does NOT destroy/free it.
    // When external_prev_state != nullptr, pre-step state is mirrored into external_prev_state.
    void*                       external_state       = nullptr;
    void*                       external_prev_state  = nullptr;
};

// Stateful canonical V3 tape stepper:
//   Supports single-pass execution (`runCanonicalTapeV3`) and lockstep tick-by-tick stepping (`diff`, `fuzzer`).
class CanonicalTapeStepperV3 {
public:
    CanonicalTapeStepperV3();
    ~CanonicalTapeStepperV3();

    CanonicalTapeStepperV3(const CanonicalTapeStepperV3&) = delete;
    CanonicalTapeStepperV3& operator=(const CanonicalTapeStepperV3&) = delete;

    [[nodiscard]] CanonicalError init(const AeGameV3* api,
                                      const AeGameSpecV3& spec,
                                      const CanonicalTapeViewV3& tape,
                                      const uint8_t* configBytes,
                                      size_t configLen,
                                      const uint8_t* dataPackBytes,
                                      size_t dataPackLen,
                                      const CanonicalStepperOptionsV3& opts = {});

    [[nodiscard]] CanonicalError stepNextTick(CanonicalStepOutputV3& outStep);

    [[nodiscard]] CanonicalError applyTrailingBoundary(CanonicalTrailingOutputV3* outTrailing = nullptr);

    [[nodiscard]] CanonicalTapeResultV3    finishResult() const;
    [[nodiscard]] uint32_t                 plannedTicks() const noexcept;
    [[nodiscard]] uint32_t                 tapeTickCount() const noexcept;
    [[nodiscard]] uint32_t                 currentTickIndex() const noexcept;
    [[nodiscard]] uint64_t                 finalStateHash() const noexcept;
    [[nodiscard]] uint64_t                 initialRawSaveHash() const noexcept;
    [[nodiscard]] uint64_t                 finalRawSaveHash() const noexcept;
    [[nodiscard]] AeHostSpeedV3            currentSpeed() const noexcept;
    [[nodiscard]] bool                     haltedWhilePaused() const noexcept;
    [[nodiscard]] bool                     haltedFinished() const noexcept;
    [[nodiscard]] size_t                   pendingPausedCount() const noexcept;
    [[nodiscard]] const AeStepSummaryV3&   lastSummary() const noexcept;
    [[nodiscard]] const RationalClockInfo& clockInfo() const noexcept;
    [[nodiscard]] const void*              state() const noexcept;
    [[nodiscard]] const void*              prevState() const noexcept;
    [[nodiscard]] uint64_t                 configHash() const noexcept;
    [[nodiscard]] uint64_t                 dataPackHash() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using CanonicalTickCallbackV3 = std::function<void(const CanonicalStepOutputV3& step,
                                                   const void* state,
                                                   const void* prevState)>;

[[nodiscard]] CanonicalError runCanonicalTapeV3(const AeGameV3* api,
                                                const AeGameSpecV3& spec,
                                                const CanonicalTapeViewV3& tape,
                                                const uint8_t* configBytes,
                                                size_t configLen,
                                                const uint8_t* dataPackBytes,
                                                size_t dataPackLen,
                                                const CanonicalStepperOptionsV3& opts,
                                                CanonicalTapeResultV3& outResult,
                                                const CanonicalTickCallbackV3& onTick = {},
                                                CanonicalTrailingOutputV3* outTrailing = nullptr);

} // namespace ae::core
