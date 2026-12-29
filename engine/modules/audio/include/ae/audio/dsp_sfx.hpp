#pragma once

#include "ae/audio/common.hpp"

namespace ae::audio {

enum class SfxKind : uint8_t {
    SwordClash = 0,
    ArmorImpact = 1,
    Footstep = 2,
    Fire = 3,
    Wind = 4,
    Rain = 5,
    MonsterRoar = 6
};

enum class SurfaceMaterial : uint8_t {
    Stone = 0,
    Water = 1,
    Dirt = 2,
    Wood = 3
};

const char* sfxKindName(SfxKind k);
const char* surfaceMaterialName(SurfaceMaterial m);

inline constexpr bool isValidSfxKind(SfxKind k) noexcept {
    return static_cast<uint8_t>(k) <= static_cast<uint8_t>(SfxKind::MonsterRoar);
}

inline constexpr bool isValidSurfaceMaterial(SurfaceMaterial m) noexcept {
    return static_cast<uint8_t>(m) <= static_cast<uint8_t>(SurfaceMaterial::Wood);
}

struct SfxParams {
    SfxKind kind = SfxKind::SwordClash;
    SurfaceMaterial material = SurfaceMaterial::Stone;
    uint64_t eventId = 1;
    float velocity = 0.85f;   // 0.1 .. 1.0
    float sizeScale = 1.0f;   // 0.6 .. 1.6
    float durationSec = 0.0f; // 0 = auto default per SfxKind
};

inline bool validateSfxParams(const SfxParams& p) noexcept {
    return isValidSfxKind(p.kind) &&
           isValidSurfaceMaterial(p.material) &&
           std::isfinite(p.velocity) && p.velocity >= 0.0f &&
           std::isfinite(p.sizeScale) && p.sizeScale > 0.0f &&
           std::isfinite(p.durationSec) && p.durationSec >= 0.0f;
}

// Pure C++23 100% deterministic physical/modal SFX synthesizer (zero external WAV or generative assets).
std::vector<float> synthesizeSfxMono(const SfxParams& p);

// Zero-allocation real-time 12-mode physical modal voice + 3D HRTF state
// Used directly inside the 128-sample real-time audio callback for 32-voice stress & live rendering.
struct RealtimeModalVoice {
    static constexpr int kModes = 12;
    static constexpr int kItdBuf = 64; // power of 2 (> 32 samples max ITD)

    bool active = false;
    int remainingFrames = 0;
    int totalFrames = 0;
    int framePos = 0;
    float gain = 1.0f;
    float scrapeGain = 0.0f;
    float scrapeDecay = 0.9995f;
    float subPhase = 0.0f;
    float subInc = 0.0f;
    float subEnv = 0.0f;
    float subDecay = 0.999f;

    // 12 coupled-form decaying sinusoidal eigenmodes (zero trig in sample loop!)
    float c[kModes]{};
    float s[kModes]{};
    float modeBaseOmega[kModes]{};
    float cosStep[kModes]{};
    float sinStep[kModes]{};
    float decay[kModes]{};
    float amp[kModes]{};

    // Per-voice nonlinear scrape filter + PRNG
    BiquadF scrapeBp;
    SplitMix64 rng{1};

    // 3D Spherical-Head HRTF state (ITD ring + head-shadow lowpass + ILD) with continuous C3 smoothing
    Vec3 worldPos{};
    VoiceSpatialParams spatialParams{};
    float smoothAlpha = computeSmoothAlpha(12.0f);
    float distanceAtten = 1.0f;
    float gainL = 0.707f;
    float gainR = 0.707f;
    float targetGainL = 0.707f;
    float targetGainR = 0.707f;
    float curUserGain = 1.0f;
    float targetUserGain = 1.0f;
    float pitchRatio = 1.0f;
    float shadowAlphaL = 0.0f;
    float shadowAlphaR = 0.0f;
    float targetShadowAlphaL = 0.0f;
    float targetShadowAlphaR = 0.0f;
    float shadowStateL = 0.0f;
    float shadowStateR = 0.0f;
    float reverbSend = 0.25f;
    float targetReverbSend = 0.25f;
    bool  explicitReverbSend = false;
    int itdDelayL = 0;
    int itdDelayR = 0;
    float curItdDelayL = 1.0f;
    float targetItdDelayL = 1.0f;
    float curItdDelayR = 1.0f;
    float targetItdDelayR = 1.0f;
    int itdWrite = 0;
    float itdRing[kItdBuf]{};

    SmoothParam smGainL{};
    SmoothParam smGainR{};
    SmoothParam smUserGain{};
    SmoothParam smPitch{};
    SmoothParam smShadowAlphaL{};
    SmoothParam smShadowAlphaR{};
    SmoothParam smReverbSend{};
    SmoothParam smItdDelayL{};
    SmoothParam smItdDelayR{};
    SmoothParam smLpfG{};
    SmoothParam smLpfMix{};
    CytomicLpf  lpf{};

    // Generation tag & smooth fade-out stop state
    uint32_t generation = 0u;
    bool     stopping = false;
    int      fadeOutRemaining = 0;
    int      fadeOutTotal = 0;
    float    fadeStartEnv = 1.0f;
    float    fadeEnv = 1.0f;
    bool     liveControlled = false;

    // Opt-in causal trace metadata (POD, zero heap alloc)
    uint64_t causeEventId = 0;
    uint64_t sourceTick = 0;
    uint32_t cueId = 0;
    float    rawDistance = 0.0f;
    float    requestedGain = 1.0f;
    bool     tracePending = false;
    bool     traceEmittedAudible = false;
    bool     traceEmittedSilence = false;
    float    maxObservedPostGainPeak = 0.0f;
    float    maxObservedRawPeak = 0.0f;

    void trigger(const SfxParams& p, const Vec3& pos,
                 const Vec3& listenerPos, const Vec3& listenerFwd, const Vec3& listenerRight);

    void updateSpatial(const Vec3& pos,
                       const Vec3& listenerPos, const Vec3& listenerFwd, const Vec3& listenerRight,
                       float cullRadius, bool snap) noexcept;
    void setUserGain(float userGain, bool snap = false) noexcept;
    void setPitch(float pitch, bool snap = false) noexcept;
    void setLpf(float cutoffHz, bool snap = false) noexcept;
    void setReverbSend(float send, bool snap = false) noexcept;
    void setSpatialParams(const VoiceSpatialParams& sp,
                          const Vec3& listenerPos, const Vec3& listenerFwd, const Vec3& listenerRight,
                          float cullRadius, bool snap = false) noexcept;
    void setSmoothingTimeMs(float ms) noexcept;
    void requestStop(float fadeOutSec) noexcept;

    // Renders `frames` (<= 128) into dryL/dryR and wetSendL/wetSendR with ZERO heap allocations.
    void renderBlockAdd(float* dryL, float* dryR, float* sendL, float* sendR, int frames,
                        float* outPeakAbs = nullptr);
};

} // namespace ae::audio
