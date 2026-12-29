#pragma once
// ae/session/input_fate.hpp — Zero-Overhead Opt-In Reverse Causal Input Tracer (`Why-Ignored`).
// Tracks all 7 input pipeline loss/ignore fates in a pre-allocated fixed 256-slot POD ring:
//   1. WINDOW_UNFOCUSED
//   2. IME_COMPOSING_GUARD
//   3. UNBOUND_INPUT
//   4. CONSUMED_BY_UI
//   5. QUEUED_WHILE_PAUSED
//   6. PLUGIN_REJECTED_COMMAND
//   7. ACCEPTED_NO_STATE_DIFF
// Normal runs (`trace_enabled == false`) perform 0 heap allocations and 1 branch check.

#include "ae/abi_v3.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace ae::session {

enum class InputFateStage : uint8_t {
    PLATFORM_FOCUS = 0,
    IME_GUARD      = 1,
    ACTION_MAP     = 2,
    UI_DISPATCH    = 3,
    SESSION_QUEUE  = 4,
    PLUGIN_STEP    = 5,
    STATE_DIFF     = 6,
};

enum class InputFateReason : uint8_t {
    APPLIED_STATE_CHANGED   = 0,
    WINDOW_UNFOCUSED        = 1,
    IME_COMPOSING_GUARD     = 2,
    UNBOUND_INPUT           = 3,
    CONSUMED_BY_UI          = 4,
    QUEUED_WHILE_PAUSED     = 5,
    PLUGIN_REJECTED_COMMAND = 6,
    ACCEPTED_NO_STATE_DIFF  = 7,
};

const char* inputFateStageName(InputFateStage stage) noexcept;
const char* inputFateReasonName(InputFateReason fate) noexcept;

// Sentinel indicating tick-level state hash changed without a measured per-input byte diff.
inline constexpr uint32_t kStateDiffBytesUnknown = 0xFFFFFFFFu;

// Fixed-size POD record (0 dynamic allocations, trivially copyable).
struct InputFateEntry {
    uint64_t        seq_id               = 0;
    uint64_t        tick                 = 0;
    uint64_t        prev_state_hash      = 0;
    uint64_t        curr_state_hash      = 0;
    uint64_t        counterfactual_hash  = 0;
    uint32_t        command_id           = 0;
    uint32_t        action_id            = 0;
    uint32_t        source_id            = 0;
    uint32_t        ui_widget_id         = 0xFFFFFFFFu;
    uint32_t        reject_code          = 0;
    uint32_t        speed_num            = 1;
    uint32_t        speed_den            = 1;
    uint32_t        state_diff_bytes     = 0;
    float           pointer_x            = -1.0f;
    float           pointer_y            = -1.0f;
    InputFateStage  stage                = InputFateStage::PLATFORM_FOCUS;
    InputFateReason fate                 = InputFateReason::APPLIED_STATE_CHANGED;
    uint8_t         window_focused       = 1;
    uint8_t         ime_active           = 0;
    uint8_t         command_status       = 0; // AeCommandStatusV3
    uint8_t         paused_flag          = 0;
    uint8_t         counterfactual_used  = 0;
    uint8_t         state_diff_known     = 1;
    char            input_name[32]{};
    char            diag_field[32]{};
    char            diag_msg[64]{};
};
static_assert(std::is_trivially_copyable_v<InputFateEntry>,
              "InputFateEntry must remain a fixed-size POD struct");

struct WhyIgnoredQuery {
    bool        has_tick       = false;
    uint64_t    tick           = 0;
    bool        has_command_id = false;
    uint32_t    command_id     = 0;
    bool        has_action_id  = false;
    uint32_t    action_id      = 0;
    std::string input_name;    // Optional filter on physical input name (e.g. "Space", "MouseLeft")
};

struct WhyIgnoredReport {
    bool            matched       = false;
    bool            ignored       = false;
    uint64_t        query_tick    = 0;
    uint32_t        query_command = 0;
    InputFateStage  stage         = InputFateStage::PLATFORM_FOCUS;
    InputFateReason fate          = InputFateReason::UNBOUND_INPUT;
    InputFateEntry  entry{};
    uint32_t        matched_count = 0;
};

// Fixed 256-slot circular POD ring (0 heap allocations in record/reset/iteration).
class InputFateRing {
public:
    static constexpr size_t kCapacity = 256u;

    void reset() noexcept {
        writePos_      = 0u;
        count_         = 0u;
        totalRecorded_ = 0u;
        nextSeq_       = 1u;
    }

    void record(InputFateEntry entry) noexcept {
        entry.seq_id = nextSeq_++;
        slots_[writePos_] = entry;
        writePos_ = (writePos_ + 1u) & (kCapacity - 1u);
        if (count_ < kCapacity) ++count_;
        ++totalRecorded_;
    }

    void recordWindowUnfocused(uint64_t tick, std::string_view inputName,
                               float pointerX = -1.0f, float pointerY = -1.0f) noexcept;

    void recordImeComposingGuard(uint64_t tick, std::string_view inputName,
                                 uint32_t matchedActionId = 0u) noexcept;

    void recordUnboundInput(uint64_t tick, std::string_view inputName,
                            float pointerX = -1.0f, float pointerY = -1.0f) noexcept;

    void recordConsumedByUi(uint64_t tick, std::string_view inputName,
                            uint32_t uiWidgetId,
                            float pointerX = -1.0f, float pointerY = -1.0f) noexcept;

    void recordQueuedWhilePaused(uint64_t tick, const AeInputEventV3& ev,
                                 uint64_t stateHash,
                                 std::string_view inputName = {}) noexcept;

    void recordPluginCommandOutcome(uint64_t tick, const AeInputEventV3& ev,
                                    const AeCommandResultV3& res,
                                    uint64_t prevStateHash, uint64_t currStateHash,
                                    uint32_t speedNum = 1u, uint32_t speedDen = 1u,
                                    bool stateChanged = true,
                                    uint32_t stateDiffBytes = 0u,
                                    bool counterfactualUsed = false,
                                    uint64_t counterfactualHash = 0u,
                                    std::string_view inputName = {}) noexcept;

    size_t   capacity() const noexcept { return kCapacity; }
    size_t   count() const noexcept { return count_; }
    uint64_t totalRecorded() const noexcept { return totalRecorded_; }

    const InputFateEntry& entryAt(size_t chronoIdx) const noexcept {
        const size_t start = (count_ < kCapacity) ? 0u : writePos_;
        return slots_[(start + chronoIdx) & (kCapacity - 1u)];
    }

    WhyIgnoredReport queryWhyIgnored(const WhyIgnoredQuery& q) const noexcept;

private:
    std::array<InputFateEntry, kCapacity> slots_{};
    size_t   writePos_      = 0u;
    size_t   count_         = 0u;
    uint64_t totalRecorded_ = 0u;
    uint64_t nextSeq_       = 1u;
};

// Formats a WhyIgnoredReport as a deterministic single-line JSON document (`reify.why_ignored/1`).
// Uses fixed-precision canonical float formatting and hex u64 hashes (0-bit identical across Clang 18 & GCC 13).
std::string formatWhyIgnoredJsonLine(const WhyIgnoredReport& report);

} // namespace ae::session
