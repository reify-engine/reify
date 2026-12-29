#pragma once
// ae/audio/room_acoustics.hpp — Parametric 24-Tap Image-Source Early Reflections +
// Dynamic Eyring-Sabine 8-Channel Hadamard FDN (Zero-FFT, Zero-Alloc in processBlock,
// 0-bit cross-ISA deterministic via ae::core::det_math).

#include "ae/audio/common.hpp"
#include "ae/core/types.hpp"

#include <array>
#include <cstdint>
#include <memory>

namespace ae::acoustics {

inline constexpr int kEarlyTapCount = 24; // 6 first-order + 18 second-order image sources
inline constexpr int kFdnChannels   = 8;

// Pure physical room acoustics parameters (zero genre/preset hardcoding).
struct RoomAcousticsParams {
    float dims_m[3]           = {12.0f, 6.0f, 16.0f};   // width (X), height (Y), length (Z) in meters
    float absorption_3band[3] = {0.14f, 0.16f, 0.24f};  // mean surface absorption [low, mid, high] in [0.01, 0.99]
    float air_damp            = 0.0012f;                // mid-band air absorption coeff m_air (1/m)
    float outdoor_openness_01 = 0.0f;                   // 0.0 = enclosed room, 1.0 = open-air anechoic
    float source_pos_m[3]     = {4.0f, 1.8f, 5.0f};     // room-local acoustic source position (m)
    float listener_pos_m[3]   = {8.0f, 1.6f, 11.0f};    // room-local listener position (m)
    float listener_fwd[3]     = {0.0f, 0.0f, -1.0f};    // unit listener forward vector
    float listener_right[3]   = {1.0f, 0.0f, 0.0f};     // unit listener right vector
};
AE_ASSERT_DETERMINISTIC_POD(RoomAcousticsParams);

// Inspectable metadata for each of the 24 image-source reflection taps.
struct EarlyTapInfo {
    int   order           = 1;     // 1 = primary wall bounce (6 taps), 2 = secondary bounce (18 taps)
    int   nx              = 0;
    int   ny              = 0;
    int   nz              = 0;
    float distance_m      = 0.0f;
    float delay_ms        = 0.0f;
    int   delay_l_samp    = 1;
    int   delay_r_samp    = 1;
    float gain_l          = 0.0f;
    float gain_r          = 0.0f;
    float lp_alpha        = 0.0f;  // 1-pole high-frequency wall damping state coeff
    bool  delay_saturated = false; // true if reflection delay exceeded kEarlyRingLen - 2 (A043)
};

// Validates that room dimensions ([1, 200] m), absorption ([0.01, 0.995]), air_damp ([0, 0.05]),
// openness ([0, 1]), and room-local source/listener coordinates ([0, L]) are valid and finite (A043).
[[nodiscard]] bool validateRoomAcousticsParams(const RoomAcousticsParams& params) noexcept;

// Eyring-Sabine theoretical RT60 (seconds) for band 0 (low), 1 (mid), or 2 (high).
// RT60(f) = 0.161 * V / (-S * ln(1 - alpha_bar(f)) + 4 * m_air(f) * V)
[[nodiscard]] double computeEyringSabineRt60(const RoomAcousticsParams& params, int band = 1) noexcept;

// Schroeder Backward Integration RT60 estimator (ISO 3382 T20: -5 dB to -25 dB linear regression).
struct SchroederRt60Result {
    double rt60_sec      = 0.0;
    double r_squared     = 0.0;
    double tail_db_at_50ms = -120.0;
    double total_energy  = 0.0;
    bool   valid         = false;
};

[[nodiscard]] SchroederRt60Result measureSchroederRt60(const float* irL, const float* irR,
                                                       size_t numSamples,
                                                       int sampleRate = ae::audio::kSampleRate) noexcept;

// Computes normalized Schroeder Energy Decay Curve (dB, starting at 0 dB) downsampled to `outBins`.
void computeSchroederEdcDb(const float* irL, const float* irR, size_t numSamples,
                           float* outEdcDb, size_t outBins) noexcept;

// Zero-FFT, zero-allocation real-time spatial room processor:
//  - 24-tap exact Image-Source early reflection network on shared circular delay lines
//  - Dynamic Eyring-Sabine 8-channel unitary Hadamard FDN with Jot 1-pole absorptive damping
//  - Clickless parameter smoothing on live room updates
class RoomAcousticsProcessor {
public:
    static constexpr int kBlock        = ae::audio::kBlockFrames;
    static constexpr int kEarlyRingLen = 16384; // power of 2 (~341 ms max early path ~117 m)
    static constexpr int kFdnMaxDelay  = 4096;  // power of 2 (~85.3 ms max FDN delay line)

    RoomAcousticsProcessor();

    void reset(const RoomAcousticsParams& params = RoomAcousticsParams{}) noexcept;

    // Checked room update: rejects out-of-range dimensions, absorption, or out-of-room positions (A043).
    [[nodiscard]] bool trySetRoom(const RoomAcousticsParams& params, bool immediate = false) noexcept;

    // Updates room geometry/absorption/openness.
    // immediate = true snaps FDN prime delays & gains immediately (for init/IR testing);
    // immediate = false smoothly slews gains/damping with zero clicks during live playback.
    void setRoom(const RoomAcousticsParams& params, bool immediate = false) noexcept;

    [[nodiscard]] const RoomAcousticsParams& params() const noexcept { return params_; }
    [[nodiscard]] const RoomAcousticsParams& effectiveParams() const noexcept { return effectiveParams_; }
    [[nodiscard]] const std::array<EarlyTapInfo, kEarlyTapCount>& earlyTaps() const noexcept { return taps_; }
    [[nodiscard]] uint32_t saturatedEarlyTapCount() const noexcept { return saturatedEarlyTaps_; }
    [[nodiscard]] bool hasSaturatedEarlyTaps() const noexcept { return saturatedEarlyTaps_ > 0u; }
    [[nodiscard]] double targetRt60Low() const noexcept  { return targetRt60_[0]; }
    [[nodiscard]] double targetRt60Mid() const noexcept  { return targetRt60_[1]; }
    [[nodiscard]] double targetRt60High() const noexcept { return targetRt60_[2]; }

    // Processes `frames` (<= kBlock) stereo send -> wet stereo output with ZERO heap allocations.
    void processBlock(const float* inL, const float* inR,
                      float* wetL, float* wetR,
                      int frames = kBlock) noexcept;

    // Renders a clean unit stereo impulse response for RT60 / EDC measurement (ZERO heap alloc).
    void renderImpulseResponse(float* outL, float* outR, size_t numSamples) noexcept;

private:
    struct EarlyTapRuntime {
        int   delayL      = 1;
        int   delayR      = 1;
        float targetGainL = 0.0f;
        float targetGainR = 0.0f;
        float curGainL    = 0.0f;
        float curGainR    = 0.0f;
        float lpAlpha     = 0.0f;
        float lpStateL    = 0.0f;
        float lpStateR    = 0.0f;
    };

    void updateTargets(bool snapDelays, bool snapGains) noexcept;
    void selectAdaptivePrimes(double meanFreePathSamples) noexcept;

    RoomAcousticsParams params_{};
    RoomAcousticsParams effectiveParams_{};
    uint32_t            saturatedEarlyTaps_ = 0u;
    double targetRt60_[3] = {1.1, 1.1, 0.9};

    // Shared circular delay line for 24-tap Image-Source Early Reflections (member-owned heap once at ctor)
    std::unique_ptr<std::array<float, kEarlyRingLen>> earlyRingL_;
    std::unique_ptr<std::array<float, kEarlyRingLen>> earlyRingR_;
    int earlyWrite_ = 0;

    std::array<EarlyTapInfo, kEarlyTapCount>    taps_{};
    std::array<EarlyTapRuntime, kEarlyTapCount> tapRt_{};

    // 8-channel unitary Hadamard FDN with Jot 1-pole absorptive filters
    std::unique_ptr<std::array<std::array<float, kFdnMaxDelay>, kFdnChannels>> fdnDelay_;
    int   fdnWrite_[kFdnChannels]{};
    int   fdnLen_[kFdnChannels]{};
    float fdnLpState_[kFdnChannels]{};
    float fdnCurGain_[kFdnChannels]{};
    float fdnTargetGain_[kFdnChannels]{};
    float fdnCurPole_[kFdnChannels]{};
    float fdnTargetPole_[kFdnChannels]{};

    float curEarlyWet_    = 0.45f;
    float targetEarlyWet_ = 0.45f;
    float curLateWet_     = 0.55f;
    float targetLateWet_  = 0.55f;
    float curFdnInject_   = 0.35f;
    float targetFdnInject_ = 0.35f;
};

} // namespace ae::acoustics
