#pragma once
// ae/anim/combat_feel.hpp -- Backward-Compatible Facade over Genre-Neutral ae::anim::viscera
//
// Canonical implementations live exclusively in ae/anim/viscera.hpp (ae::anim::viscera).
// This header preserves thin inline compatibility types/aliases for legacy CTest suites
// (e.g., anim_runtime.cpp, ae_purity_lane2_test.cpp) while delegating 100% of logic to
// genre-neutral ae::anim::viscera primitives with ZERO libm calls (lint_det_math clean).
//
// Define AE_VISCERA_DEPRECATE_LEGACY before including this header to emit [[deprecated]]
// diagnostics on legacy genre-specific names.

#include "ae/anim/viscera.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#if defined(AE_VISCERA_DEPRECATE_LEGACY)
#define AE_VISCERA_LEGACY_ATTR(msg) [[deprecated(msg)]]
#else
#define AE_VISCERA_LEGACY_ATTR(msg)
#endif

namespace ae::anim {

// Channel bit assignments used solely by the legacy compatibility bridge into
// ae::anim::viscera::TransitionWindowAutomaton (callers of viscera define their own masks).
inline constexpr uint64_t kCompatChannelStartup  = (1ull << 0u);
inline constexpr uint64_t kCompatChannelActive   = (1ull << 1u);
inline constexpr uint64_t kCompatChannelCancel   = (1ull << 2u);
inline constexpr uint64_t kCompatChannelRecovery = (1ull << 3u);

enum class AE_VISCERA_LEGACY_ATTR("Use ae::anim::viscera::TransitionWindowAutomaton 64-bit channel masks")
CombatPhase : uint8_t {
    Idle = 0, Locomotion = 1, Windup = 2, Active = 3, Hitstop = 4,
    CancelWindow = 5, Recovery = 6, DodgeIFrame = 7, Stagger = 8, Ragdoll = 9
};

struct AE_VISCERA_LEGACY_ATTR("Use ae::anim::viscera::PhaseChannelInterval & MomentumConservingHitstop")
CombatWindow {
    std::string name;
    int hitIndex = 0;
    float startupStart = 0.0f;
    float activeStart = 0.0f;
    float activeEnd = 0.0f;
    float hitstopDuration = 0.07f;
    float cancelStart = 0.0f;
    float cancelEnd = 0.0f;
    float recoveryEnd = 0.0f;
    float damageImpulse = 1.0f;
    float traumaAmount = 0.35f;

    // Bridge into canonical genre-neutral ae::anim::viscera::TransitionStateDesc intervals.
    void appendToTransitionState(viscera::TransitionStateDesc& desc, float clipDurationSec,
                                 uint16_t minCancelPriority = 1u) const noexcept {
        if (!isFiniteF32(clipDurationSec) || clipDurationSec <= 1e-6f) return;
        const float invDur = 1.0f / clipDurationSec;
        if (activeStart > startupStart) {
            (void)desc.addInterval({
                clamp01(startupStart * invDur),
                clamp01(activeStart * invDur),
                kCompatChannelStartup,
                viscera::kChannelMaskNone,
                0u, 0u
            });
        }
        if (activeEnd > activeStart) {
            (void)desc.addInterval({
                clamp01(activeStart * invDur),
                clamp01(activeEnd * invDur),
                kCompatChannelActive,
                viscera::kChannelMaskNone,
                0u, 0u
            });
        }
        if (cancelEnd > cancelStart) {
            (void)desc.addInterval({
                clamp01(cancelStart * invDur),
                clamp01(cancelEnd * invDur),
                kCompatChannelCancel,
                kCompatChannelCancel,
                minCancelPriority, 0u
            });
        }
        if (recoveryEnd > activeEnd) {
            (void)desc.addInterval({
                clamp01(activeEnd * invDur),
                clamp01(recoveryEnd * invDur),
                kCompatChannelRecovery,
                viscera::kChannelMaskNone,
                0u, 0u
            });
        }
    }

    // Bridge into canonical genre-neutral ae::anim::viscera::HitstopConfig.
    [[nodiscard]] viscera::HitstopConfig toHitstopConfig() const noexcept {
        viscera::HitstopConfig cfg{};
        const float durB = (isFiniteF32(hitstopDuration) && hitstopDuration > 1e-4f) ? hitstopDuration : 0.065f;
        cfg.durationBSec = durB;
        cfg.durationASec = durB * 0.65f;
        return cfg;
    }
};

struct AE_VISCERA_LEGACY_ATTR("Use ae::anim::viscera::KineticClipBase & TransitionWindowAutomaton")
CombatClip : viscera::KineticClipBase {
    std::vector<CombatWindow> windows;

    // Convert clip + legacy windows into a canonical genre-neutral TransitionStateDesc.
    [[nodiscard]] viscera::TransitionStateDesc toTransitionStateDesc(
        uint16_t stateId, uint16_t naturalNextStateId = 0u,
        float defaultBlendSec = 0.12f) const noexcept {
        viscera::TransitionStateDesc desc{};
        desc.stateId            = stateId;
        desc.durationSec        = std::max(duration(), 1.0f / 60.0f);
        desc.looping            = looping;
        desc.defaultBlendSec    = defaultBlendSec;
        desc.naturalNextStateId = naturalNextStateId;
        for (const auto& w : windows) {
            w.appendToTransitionState(desc, desc.durationSec);
        }
        return desc;
    }
};

using MotionFeature = viscera::FeatureVector18;

class MotionMatcher : public viscera::PoseFeatureMatcher {
public:
    using viscera::PoseFeatureMatcher::PoseFeatureMatcher;
    using viscera::PoseFeatureMatcher::buildFromClips;
    using viscera::PoseFeatureMatcher::query;

    void build(const Skeleton26& skel, const std::vector<const CombatClip*>& clips) {
        std::vector<const viscera::KineticClipBase*> baseClips;
        baseClips.reserve(clips.size());
        for (const CombatClip* c : clips) {
            baseClips.push_back(static_cast<const viscera::KineticClipBase*>(c));
        }
        buildFromClips(skel, baseClips);
    }
};

using BodyCapsule = viscera::CollisionCapsule;
using XPBDCape    = viscera::XPBDSurfaceSheet;

} // namespace ae::anim

#undef AE_VISCERA_LEGACY_ATTR
