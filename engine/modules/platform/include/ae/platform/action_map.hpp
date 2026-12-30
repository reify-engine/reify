#pragma once
// ae/platform/action_map.hpp — Game-declared action mapping normalizing platform::Happen -> AeInputEventV3.
// Enforces IME collision guard: game shortcuts are suppressed while imeActive == true unless allowDuringIme.

#include "ae/abi_v3.h"
#include "ae/platform/window.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::platform {

struct AeActionBinding {
    std::string buttonName;
    uint32_t    actionId          = 0u;
    uint32_t    sourceId          = 0u;
    int64_t     pressValues[4]    = {1, 0, 0, 0};
    int64_t     releaseValues[4]  = {0, 0, 0, 0};
    bool        emitOnRelease     = false;
    bool        allowDuringIme    = false;
    uint32_t    axisGroupId       = 0u; // Non-zero: recompute live (v[0],v[1]) across all held bindings in group
    int64_t     keyCodeTag        = 0;  // Non-zero: stable per-key tag written into v[2] on press & release
};

struct AeAxisBinding {
    std::string stickName;
    uint32_t    actionId  = 0u;
    uint32_t    sourceId  = 2u;
    int32_t     scale     = 1000; // Fixed-point milli-units for deterministic integer v[0], v[1]
};

enum class ActionTranslateDisposition : uint8_t {
    Emitted           = 0,
    WindowUnfocused   = 1,
    ImeComposingGuard = 2,
    UnboundInput      = 3,
    ReleaseFiltered   = 4,
    IgnoredEventKind  = 5,
};

struct ActionTranslateReport {
    ActionTranslateDisposition disposition     = ActionTranslateDisposition::IgnoredEventKind;
    uint32_t                   emittedCount    = 0u;
    uint32_t                   matchedActionId = 0u;
    uint32_t                   firstCommandId  = 0u;
    bool                       imeActive       = false;
    bool                       allowDuringIme  = false;
    bool                       windowFocused   = true;
};

class AeActionMap {
public:
    void clear();
    void bindButton(AeActionBinding binding);
    void bindAxis(AeAxisBinding binding);

    // Optional: map committed UTF-8 TextInput events into an AeInputEventV3 with contiguous payload_bytes.
    void bindTextCommit(uint32_t actionId, uint32_t sourceId = 0u);
    void clearTextCommit();

    // Optional: map pointer motion (Happen::Point) into an AeInputEventV3 (v[2]=x*1000, v[3]=y*1000).
    void bindPointerMotion(uint32_t actionId, uint32_t sourceId = 1u);
    void clearPointerMotion();

    // Optional: map mouse wheel (Happen::Wheel) into an AeInputEventV3
    // (v[0]=wheelX*scale, v[1]=wheelY*scale, v[2]=x*1000, v[3]=y*1000, flags=16).
    void bindWheel(uint32_t actionId, uint32_t sourceId = 1u, int32_t scale = 1000);
    void clearWheel();

    // Translates one platform::Happen into 0..N AeInputEventV3 records + payload bytes.
    // Returns number of events emitted.
    // Optional `outReport` (default nullptr, 0 overhead) captures exact disposition for Why-Ignored tracing.
    uint32_t translate(const Happen& h,
                       uint64_t tick,
                       uint32_t& ioNextCommandId,
                       std::vector<AeInputEventV3>& outEvents,
                       std::vector<uint8_t>& outPayload,
                       ActionTranslateReport* outReport = nullptr,
                       bool windowFocused = true) const;

    const std::vector<AeActionBinding>& buttonBindings() const { return buttons_; }
    const std::vector<AeAxisBinding>&   axisBindings() const { return axes_; }

private:
    std::vector<AeActionBinding> buttons_;
    std::vector<AeAxisBinding>   axes_;
    mutable std::vector<std::string> heldButtons_;
    bool     hasTextCommit_        = false;
    uint32_t textCommitAction_     = 0u;
    uint32_t textCommitSource_     = 0u;
    bool     hasPointerMotion_     = false;
    uint32_t pointerMotionAction_  = 0u;
    uint32_t pointerMotionSource_  = 1u;
    bool     hasWheel_             = false;
    uint32_t wheelAction_          = 0u;
    uint32_t wheelSource_          = 1u;
    int32_t  wheelScale_           = 1000;
};

} // namespace ae::platform
