#pragma once
// ae/platform/action_map.hpp — Game-declared action mapping normalizing platform::Happen -> AeInputEventV3.
// Enforces IME collision guard: game shortcuts are suppressed while imeActive == true unless allowDuringIme.
// Supports declarative ae.action_map.v1 JSON loading/serialization, modifier chords, relative mouse look,
// zero-libm scaled-radial gamepad deadzone, and automatic held-action release synthesis on rebind/resume.

#include "ae/abi_v3.h"
#include "ae/platform/window.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::platform {

// Modifier chord bitmask flags for AeActionBinding::requiredModifiers.
inline constexpr uint16_t kActionModNone     = 0u;
inline constexpr uint16_t kActionModLShift   = (1u << 0);
inline constexpr uint16_t kActionModRShift   = (1u << 1);
inline constexpr uint16_t kActionModLCtrl    = (1u << 2);
inline constexpr uint16_t kActionModRCtrl    = (1u << 3);
inline constexpr uint16_t kActionModLAlt     = (1u << 4);
inline constexpr uint16_t kActionModRAlt     = (1u << 5);
inline constexpr uint16_t kActionModAnyShift = (1u << 8);
inline constexpr uint16_t kActionModAnyCtrl  = (1u << 9);
inline constexpr uint16_t kActionModAnyAlt   = (1u << 10);

struct AeActionBinding {
    std::string buttonName;
    uint32_t    actionId          = 0u;
    uint32_t    sourceId          = 0u;
    int64_t     pressValues[4]    = {1, 0, 0, 0};
    int64_t     releaseValues[4]  = {0, 0, 0, 0};
    bool        emitOnRelease     = false;
    bool        allowDuringIme    = false;
    uint32_t    axisGroupId       = 0u;    // Non-zero: recompute live (v[0],v[1]) across all held bindings in group
    int64_t     keyCodeTag        = 0;     // Non-zero: stable per-key tag written into v[2] on press & release
    uint16_t    requiredModifiers = 0u;    // Non-zero: modifier chord mask required on press
    int32_t     axisScale         = 1;     // Axis scale multiplier for axisGroupId (1 = legacy [-1,1])
    bool        normalizeDiag     = false; // Normalize 2D diagonal via ae::core::det_sqrt(2) when axisGroupId != 0
    bool        suppressMousePos  = false; // Declarative bindings omit raw mouse coords for binding-independent tapes
};

struct AeAxisBinding {
    std::string stickName;
    uint32_t    actionId       = 0u;
    uint32_t    sourceId       = 2u;
    int32_t     scale          = 1000;  // Fixed-point milli-units for deterministic integer v[0], v[1]
    float       deadzoneInner  = 0.0f;  // Scaled-radial inner deadzone in [0.0, 1.0)
    float       deadzoneOuter  = 1.0f;  // Scaled-radial outer threshold in (deadzoneInner, 1.0]
    float       sensitivityX   = 1.0f;  // Optional X multiplier
    float       sensitivityY   = 1.0f;  // Optional Y multiplier
    bool        radialDeadzone = false; // True: apply zero-libm scaled-radial deadzone
    bool        invertY        = false; // True: invert raw SDL Y axis so stick-up (+Y) matches keyboard_dpad up
};

struct AeRelativeMouseBinding {
    uint32_t actionId      = 0u;
    uint32_t sourceId      = 0u;
    int32_t  scale         = 1000;  // Fixed-point quantization scale
    float    sensitivityX  = 1.0f;  // Scale applied to mouse_dx
    float    sensitivityY  = 1.0f;  // Scale applied to mouse_dy
    float    clampAbs      = 0.0f;  // > 0: clamp scaled delta to [-clampAbs, +clampAbs]
    bool     invertY       = false;
    bool     enableX       = true;  // mouse_dx enabled
    bool     enableY       = true;  // mouse_dy enabled
    bool     requireLocked = true;  // Emit only while Happen::relativeMouse == true
};

struct AeActionMapDefaults {
    float       gamepadRadialDeadzone = 0.15f;
    float       gamepadOuterThreshold = 0.95f;
    float       mouseSensitivityX     = 1.0f;
    float       mouseSensitivityY     = 1.0f;
    bool        mouseInvertY          = false;
    std::string unlockKey             = "Escape";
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
    void bindRelativeMouse(AeRelativeMouseBinding binding);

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

    // Declarative ae.action_map.v1 JSON loader and canonical serializer.
    // Fails closed with an explicit diagnostic error on unknown schema version, unknown key/button token,
    // invalid deadzone (< 0 or >= 1), or duplicate conflicting bindings; existing state is preserved on error.
    // If outReleaseEvents and ioNextCommandId are non-null, held actions are deterministically released first.
    bool loadFromJson(std::string_view jsonText,
                      std::string* outError = nullptr,
                      uint64_t releaseTick = 0u,
                      uint32_t* ioNextCommandId = nullptr,
                      std::vector<AeInputEventV3>* outReleaseEvents = nullptr);

    // Atomically rebinds the action map from ae.action_map.v1 JSON, automatically synthesizing deterministic
    // release events for all currently held actions before installing the new bindings.
    bool rebindFromJson(std::string_view jsonText,
                        uint64_t tick,
                        uint32_t& ioNextCommandId,
                        std::vector<AeInputEventV3>& outReleaseEvents,
                        std::string* outError = nullptr);

    // Rebinds all button bindings matching actionId to newButtonName (with optional newModifiers),
    // automatically synthesizing deterministic release events for currently held actions.
    bool rebindButton(uint32_t actionId,
                      std::string_view newButtonName,
                      uint64_t tick,
                      uint32_t& ioNextCommandId,
                      std::vector<AeInputEventV3>& outReleaseEvents,
                      std::string* outError = nullptr,
                      uint16_t newModifiers = kActionModNone);

    // Synthesizes deterministic release events for every currently held action (for rebind, reset, or resume)
    // and clears internal held state. Returns number of release events emitted.
    uint32_t releaseHeldActions(uint64_t tick,
                                uint32_t& ioNextCommandId,
                                std::vector<AeInputEventV3>& outEvents) const;

    // Serializes current bindings into canonical ae.action_map.v1 JSON.
    std::string toJson() const;

    // Returns sorted unique logical action IDs currently held.
    std::vector<uint32_t> heldActionIds() const;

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

    const std::vector<AeActionBinding>&        buttonBindings() const { return buttons_; }
    const std::vector<AeAxisBinding>&          axisBindings() const { return axes_; }
    const std::vector<AeRelativeMouseBinding>& relativeMouseBindings() const { return relativeMouse_; }
    const AeActionMapDefaults&                 defaults() const { return defaults_; }

private:
    struct HeldActionState {
        uint32_t actionId         = 0u;
        uint32_t sourceId         = 0u;
        uint32_t axisGroupId      = 0u;
        int64_t  releaseValues[4] = {0, 0, 0, 0};
        int64_t  keyCodeTag       = 0;
        bool     isAxisGroup      = false;
        bool     declarativeAxis  = false;
        bool     isStick          = false;
        size_t   bindingIndex     = 0u;
    };

    struct ChordConsumedKey {
        std::string buttonName;
        uint32_t    actionId       = 0u;
        bool        allowDuringIme = false;
        bool        emitOnRelease  = true;
    };

    struct ActiveStickState {
        size_t   axisIndex = 0u;
        uint32_t actionId  = 0u;
        uint32_t sourceId  = 0u;
        int32_t  scale     = 1000;
        int64_t  vx        = 0;
        int64_t  vy        = 0;
    };

    struct ActionMeta {
        std::string name;
        std::string kind;
        uint32_t    actionId       = 0u;
        uint32_t    sourceId       = 0u;
        int32_t     scale          = 1000;
        bool        allowDuringIme = false;
        bool        emitOnRelease  = true;
        int64_t     pressValues[4]   = {1, 0, 0, 0};
        int64_t     releaseValues[4] = {0, 0, 0, 0};
    };

    std::vector<AeActionBinding>          buttons_;
    std::vector<AeAxisBinding>            axes_;
    std::vector<AeRelativeMouseBinding>   relativeMouse_;
    AeActionMapDefaults                   defaults_{};
    std::vector<ActionMeta>               actionMeta_;
    mutable std::vector<std::string>      heldButtons_;
    mutable std::vector<ChordConsumedKey> chordConsumedButtons_;
    mutable std::vector<HeldActionState>  activeActions_;
    mutable std::vector<ActiveStickState> activeSticks_;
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
