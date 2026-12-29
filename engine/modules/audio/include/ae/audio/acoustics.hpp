#pragma once
// ae/audio/acoustics.hpp — Kernel 4 (`ae::acoustics`):
// Data-driven physical contact acoustics synthesizer:
//   - 64-byte POD AcousticMaterial table + Rod/Plate/Shell/Block eigenmode generator
//   - Hertzian contact pulse F(t) = F_max * sin^(3/2)(pi*t/T_c) (zero sin/cos in sample loop)
//   - Dual-body 16-mode SIMD-friendly Coupled-Form modal resonator bank (zero sin/cos in sample loop)
//   - Continuous Stick-Slip friction (Scrape/Roll) with Poisson micro-asperity excitation
//   - Zero-allocation MicroGrainPool[64] debris / fracture cascade (exponential timing, Pareto size)
//   - Parametric 24-tap Image-Source Early Reflections + Dynamic Eyring-Sabine 8ch Hadamard FDN
//   - Built-in DC blocker + ITU-R BS.1770-4 4x oversampled True-Peak lookahead limiter (<= -1.5 dBTP)

#include "ae/audio/common.hpp"
#include "ae/audio/room_acoustics.hpp"
#include "ae/core/types.hpp"

#include <array>
#include <cstdint>

namespace ae::acoustics {

inline constexpr int      kModalModes        = 16;
inline constexpr int      kMaxModalVoices    = 32;
inline constexpr int      kMaxMicroGrains    = 64;
inline constexpr uint16_t kMaxMaterials      = 64;
inline constexpr uint16_t kInvalidMaterialId = 0xFFFFu;
inline constexpr float    kModeRatioScale    = 1024.0f; // Q6.10 fixed-point [0, 63.999]
inline constexpr int      kLimiterLookahead  = 144;     // 3.0 ms @ 48 kHz

enum class AcousticShape : uint8_t {
    Rod   = 0, // Flexural + torsional beam/bar eigenmodes
    Plate = 1, // Kirchhoff thin plate eigenmodes
    Shell = 2, // Curved thin shell / resonator eigenmodes
    Block = 3, // 3D elastic solid block eigenmodes
};

enum class AcousticContactKind : uint8_t {
    Impact        = 0,
    ScrapePersist = 1,
    RollPersist   = 2,
    Fracture      = 3,
};

// Exact 64-byte POD physical acoustic material definition (zero game/genre vocabulary).
struct AcousticMaterial {
    float    density_kg_m3       = 7850.0f; // rho (kg/m^3)
    float    youngs_gpa          = 200.0f;  // E (GPa)
    float    poisson             = 0.30f;   // nu [0.0, 0.49]
    float    internal_loss_eta   = 0.001f;  // eta_int (hysteretic damping loss factor)
    float    freq_damp_beta      = 0.35f;   // beta (high-frequency damping exponent)
    float    surface_roughness_m = 0.002f;  // sigma_r (m, micro-asperity spacing)
    float    hardness            = 0.85f;   // surface contact hardness [0.05..1.0]
    float    char_length_m       = 0.35f;   // default characteristic dimension L (m)
    uint16_t mode_ratios[kModalModes]{};    // Q6.10 fixed-point eigenmode frequency ratios

    [[nodiscard]] inline float modeRatio(int m) const noexcept {
        return static_cast<float>(mode_ratios[m]) * (1.0f / kModeRatioScale);
    }

    inline void setModeRatio(int m, float ratio) noexcept {
        const float c = ae::audio::clampf(ratio, 0.25f, 63.99f);
        mode_ratios[m] = static_cast<uint16_t>(ae::audio::detRoundI64(static_cast<double>(c * kModeRatioScale)));
    }
};
AE_ASSERT_DETERMINISTIC_POD(AcousticMaterial);
static_assert(sizeof(AcousticMaterial) == 64, "AcousticMaterial must be an exact 64-byte POD");

// Fills 16 Q6.10 eigenmode frequency ratios from continuum-mechanics shape presets.
void generateShapeModes(AcousticShape shape, uint16_t outRatios[kModalModes]) noexcept;

// Validates that an AcousticMaterial's physical parameters lie strictly inside supported model bounds (A040).
[[nodiscard]] bool validateAcousticMaterial(const AcousticMaterial& mat) noexcept;

// Checked builder: returns false without mutating `out` if any physical parameter or shape is out of range (A040).
[[nodiscard]] bool tryMakeAcousticMaterial(float density_kg_m3,
                                           float youngs_gpa,
                                           float poisson,
                                           float internal_loss_eta,
                                           float freq_damp_beta,
                                           float surface_roughness_m,
                                           float hardness,
                                           float char_length_m,
                                           AcousticShape shape,
                                           AcousticMaterial& out) noexcept;

// Builds a clamped 64-byte AcousticMaterial from physical parameters and geometry shape.
[[nodiscard]] AcousticMaterial makeAcousticMaterial(float density_kg_m3,
                                                    float youngs_gpa,
                                                    float poisson,
                                                    float internal_loss_eta,
                                                    float freq_damp_beta,
                                                    float surface_roughness_m,
                                                    float hardness,
                                                    float char_length_m,
                                                    AcousticShape shape) noexcept;

// Standard physical material builders (pure physics constants — zero game/fantasy terminology).
[[nodiscard]] AcousticMaterial makeMaterialSteel(float charLengthM = 0.26f, AcousticShape shape = AcousticShape::Plate) noexcept;
[[nodiscard]] AcousticMaterial makeMaterialStone(float charLengthM = 0.45f, AcousticShape shape = AcousticShape::Block) noexcept;
[[nodiscard]] AcousticMaterial makeMaterialGlass(float charLengthM = 0.20f, AcousticShape shape = AcousticShape::Shell) noexcept;
[[nodiscard]] AcousticMaterial makeMaterialCeramic(float charLengthM = 0.22f, AcousticShape shape = AcousticShape::Shell) noexcept;
[[nodiscard]] AcousticMaterial makeMaterialWood(float charLengthM = 0.50f, AcousticShape shape = AcousticShape::Rod) noexcept;
[[nodiscard]] AcousticMaterial makeMaterialSoil(float charLengthM = 0.65f, AcousticShape shape = AcousticShape::Block) noexcept;
[[nodiscard]] AcousticMaterial makeMaterialRubber(float charLengthM = 0.40f, AcousticShape shape = AcousticShape::Block) noexcept;

// Physics-derived contact event input to AcousticEngine (maps 1:1 from ae::physics::PhysicsContactEvent).
struct AcousticContactEvent {
    uint64_t            event_id        = 1u;
    uint64_t            tick            = 0u;
    uint32_t            body_a          = 0u;
    uint32_t            body_b          = 0u;
    uint16_t            mat_a           = 0u;
    uint16_t            mat_b           = 0u;
    AcousticContactKind kind            = AcousticContactKind::Impact;
    uint8_t             _pad0           = 0u;
    float               world_pos[3]    = {0.0f, 1.6f, 4.0f};
    float               world_normal[3] = {0.0f, 1.0f, 0.0f};
    float               rel_vel_normal  = 2.5f;   // m/s approach speed
    float               rel_vel_tangent = 0.0f;   // m/s tangential sliding/rolling speed
    float               eff_mass_kg     = 1.0f;   // effective reduced mass 1/(1/mA + 1/mB)
    float               eff_radius_m    = 0.05f;  // effective contact radius R* (m)
    float               char_length_a_m = 0.0f;   // <= 0 uses material A default char_length_m
    float               char_length_b_m = 0.0f;   // <= 0 uses material B default char_length_m
    float               normal_impulse  = 0.0f;   // optional N*s impulse from physics solver
};
AE_ASSERT_DETERMINISTIC_POD(AcousticContactEvent);

struct AcousticListener {
    ae::audio::Vec3 pos{0.0f, 1.6f, 6.0f};
    ae::audio::Vec3 fwd{0.0f, 0.0f, -1.0f};
    ae::audio::Vec3 right{1.0f, 0.0f, 0.0f};
};

// Hertzian contact mechanics helper:
//   E* = ((1 - nuA^2)/EA + (1 - nuB^2)/EB)^(-1)
//   T_c = clamp(2.87 * (m_eff^2 / (R* * E*^2 * max(v_n, 0.05)))^(1/5), 0.12 ms, 8.0 ms)
[[nodiscard]] float computeHertzianContactDurationSec(const AcousticMaterial& a,
                                                      const AcousticMaterial& b,
                                                      float effMassKg,
                                                      float effRadiusM,
                                                      float relVelNormal) noexcept;

// Computes energy-weighted spectral centroid (Hz) of a mono signal using deterministic radix-2 FFT.
[[nodiscard]] double computeSpectralCentroidHz(const float* samples, size_t count,
                                               int sampleRate = ae::audio::kSampleRate) noexcept;

// Computes normalized cross-correlation max|dot(x,y)| / (||x|| * ||y||) across equal-length waveforms.
[[nodiscard]] double computeNormalizedCrossCorrelation(const float* x, const float* y, size_t count) noexcept;

// Computes RMS amplitude of a mono or stereo signal.
[[nodiscard]] double computeRms(const float* samples, size_t count) noexcept;

// 4-wide SIMD-friendly zero-trig dual-body 16-mode modal & continuous Stick-Slip voice (POD, zero alloc).
struct ModalFrictionVoice {
    static constexpr int kItdBuf = 64; // power of 2 (> 32 max ITD samples)

    bool     active          = false;
    bool     continuous      = false; // true for ScrapePersist / RollPersist
    uint32_t bodyA           = 0u;
    uint32_t bodyB           = 0u;
    uint16_t matAId          = 0u;
    uint16_t matBId          = 0u;
    float    charLenA_m      = 0.0f;
    float    charLenB_m      = 0.0f;
    uint64_t modalConfigHash = 0u;
    uint64_t lastTouchBlock  = 0u;
    int      onsetDelay      = 0;     // micro-onset jitter (samples)
    int      remainingFrames = 0;

    // Hertzian contact pulse state: F(t) = hertzAmp * sin^(3/2)(pi*t / T_c) via coupled-form osc (0 sin/cos!)
    int      hertzRemaining  = 0;
    float    hertzSin        = 0.0f;
    float    hertzCos        = 1.0f;
    float    hertzCosStep    = 1.0f;
    float    hertzSinStep    = 0.0f;
    float    hertzAmp        = 0.0f;
    float    asperityAmp     = 0.0f;
    float    pulseRadiate    = 0.0f;  // direct surface acceleration radiation during Hertzian contact

    // Continuous Stick-Slip friction state
    float    slipRateProb    = 0.0f;  // lambda / fs per-sample Poisson impulse probability
    float    slipAmp         = 0.0f;
    float    slipLpAlpha     = 0.5f;  // bandwidth-limiting 1-pole coeff proportional to v_t / sigma_r
    float    slipLpState     = 0.0f;
    float    slipEnv         = 0.0f;
    float    slipTargetEnv   = 0.0f;

    // 16 coupled-form damped sinusoidal modes (Body A = 8 modes, Body B = 8 modes, 4-wide SIMD aligned!)
    alignas(16) float c[kModalModes]{};
    alignas(16) float s[kModalModes]{};
    alignas(16) float cosD[kModalModes]{};    // cos(w) * decay (pre-multiplied!)
    alignas(16) float sinD[kModalModes]{};    // sin(w) * decay (pre-multiplied!)
    alignas(16) float amp[kModalModes]{};     // signed modal radiation amplitude
    alignas(16) float excGain[kModalModes]{}; // Hertzian/friction excitation gain per mode
    alignas(16) float slipExc[kModalModes]{}; // velocity-dependent high-mode Stick-Slip weighting

    ae::audio::SplitMix64 rng{1ULL};

    // 3D Spherical-Head HRTF (ITD ring + head-shadow 1-pole + ILD + reverb send)
    float voiceGain    = 1.0f;
    float gainL        = 0.707f;
    float gainR        = 0.707f;
    float shadowAlphaL = 0.0f;
    float shadowAlphaR = 0.0f;
    float shadowStateL = 0.0f;
    float shadowStateR = 0.0f;
    float reverbSend   = 0.25f;
    int   itdDelayL    = 1;
    int   itdDelayR    = 1;
    int   itdWrite     = 0;
    float itdRing[kItdBuf]{};

    void updateSpatial(const ae::audio::Vec3& worldPos, const AcousticListener& listener) noexcept;

    void triggerImpact(const AcousticContactEvent& ev,
                       const AcousticMaterial& matA,
                       const AcousticMaterial& matB,
                       const AcousticListener& listener,
                       uint64_t seed) noexcept;

    void startOrUpdateFriction(const AcousticContactEvent& ev,
                               const AcousticMaterial& matA,
                               const AcousticMaterial& matB,
                               const AcousticListener& listener,
                               uint64_t seed,
                               uint64_t currentBlock,
                               bool isUpdate) noexcept;

    // Zero-alloc, zero-trig 128-sample block renderer.
    void renderBlockAdd(float* dryL, float* dryR, float* sendL, float* sendR, int frames) noexcept;
};

// Fixed-size zero-allocation debris / fracture micro-grain (2-mode coupled-form resonator, 0 trig in loop).
struct MicroGrain {
    bool  active          = false;
    int   delaySamples    = 0;
    int   remainingFrames = 0;
    float c0 = 0.0f, s0 = 0.0f, cosD0 = 1.0f, sinD0 = 0.0f, amp0 = 0.0f;
    float c1 = 0.0f, s1 = 0.0f, cosD1 = 1.0f, sinD1 = 0.0f, amp1 = 0.0f;
    float gainL      = 0.0f;
    float gainR      = 0.0f;
    float reverbSend = 0.25f;
};

struct AcousticEngineStats {
    uint64_t blocksRendered        = 0u;
    uint64_t contactsSubmitted     = 0u;
    uint64_t contactsRejected      = 0u;
    uint64_t impactsTriggered      = 0u;
    uint64_t frictionUpdates       = 0u;
    uint64_t debrisGrainsSpawned   = 0u;
    uint64_t voiceSteals           = 0u;
    uint64_t grainSteals           = 0u;
    uint32_t activeModalVoices     = 0u;
    uint32_t activeMicroGrains     = 0u;
    float    minLimiterGainDb      = 0.0f;
    uint64_t nonFiniteSamplesFixed = 0u;
};

// Complete zero-allocation physical contact & dynamic room acoustics engine (`ae::acoustics`).
class AcousticEngine {
public:
    static constexpr int kBlock = ae::audio::kBlockFrames;

    explicit AcousticEngine(uint64_t seed = 20261228ULL);

    void reset(uint64_t seed = 20261228ULL) noexcept;

    // Registers a 64-byte physical material into the fixed table (returns ID [0..63], or kInvalidMaterialId if full) (A037).
    uint16_t registerMaterial(const AcousticMaterial& mat) noexcept;
    [[nodiscard]] bool trySetMaterial(uint16_t id, const AcousticMaterial& mat) noexcept;
    void     setMaterial(uint16_t id, const AcousticMaterial& mat) noexcept;
    [[nodiscard]] bool hasMaterial(uint16_t id) const noexcept;
    [[nodiscard]] bool tryGetMaterial(uint16_t id, AcousticMaterial& out) const noexcept;
    [[nodiscard]] const AcousticMaterial& material(uint16_t id) const noexcept;
    [[nodiscard]] uint16_t materialCount() const noexcept { return materialCount_; }

    void setListener(const AcousticListener& l) noexcept { listener_ = l; }
    [[nodiscard]] const AcousticListener& listener() const noexcept { return listener_; }

    [[nodiscard]] bool trySetRoom(const RoomAcousticsParams& params, bool immediate = false) noexcept;
    void setRoom(const RoomAcousticsParams& params, bool immediate = false) noexcept;
    [[nodiscard]] const RoomAcousticsParams& room() const noexcept { return room_.params(); }
    [[nodiscard]] const RoomAcousticsProcessor& roomProcessor() const noexcept { return room_; }

    [[nodiscard]] bool trySetDebrisEnergyThreshold(float joules) noexcept;
    void setDebrisEnergyThreshold(float joules) noexcept {
        if (!trySetDebrisEnergyThreshold(joules)) {
            debrisEnergyThresholdJ_ = 0.01f;
        }
    }
    [[nodiscard]] float debrisEnergyThreshold() const noexcept { return debrisEnergyThresholdJ_; }
    void setMasterGain(float lin) noexcept { masterGain_ = (lin >= 0.0f) ? lin : 0.0f; }
    void setWetMix(float mix01) noexcept { wetMix_ = ae::audio::clampf(mix01, 0.0f, 1.0f); }
    void setLimiterEnabled(bool enabled) noexcept { limiterEnabled_ = enabled; }

    // Checked contact submission: rejects invalid kind, unregistered material IDs, or non-finite inputs (A037, A039).
    [[nodiscard]] bool trySubmitContact(const AcousticContactEvent& ev) noexcept;

    // Submits a physical contact event (ZERO heap allocations!).
    //  - Impact: Hertzian pulse + dual-body 16-mode modal voice + automatic debris cascade if KE > threshold
    //  - ScrapePersist / RollPersist: continuous Stick-Slip Poisson micro-impulse voice
    //  - Fracture: impact + high-density Pareto debris cascade into MicroGrainPool[64]
    void submitContact(const AcousticContactEvent& ev) noexcept;

    // Renders exactly 128 stereo frames @ 48 kHz with ZERO heap allocations and ZERO sin/cos in sample loops.
    void renderBlock(float* outL, float* outR) noexcept;

    [[nodiscard]] AcousticEngineStats stats() const noexcept;

private:
    void spawnDebrisCascade(const AcousticContactEvent& ev,
                            const AcousticMaterial& matA,
                            const AcousticMaterial& matB,
                            float impactEnergyJ,
                            bool forceFracture) noexcept;
    void renderMicroGrainsAdd(float* dryL, float* dryR, float* sendL, float* sendR, int frames) noexcept;
    void processLimiterBlock(float* ioL, float* ioR) noexcept;
    float detectTruePeak4x(float x, int ch) noexcept;

    uint64_t seed_ = 20261228ULL;
    uint64_t blockCounter_ = 0u;

    std::array<AcousticMaterial, kMaxMaterials> materials_{};
    std::array<bool, kMaxMaterials>             materialOccupied_{};
    uint16_t materialCount_ = 0u;

    AcousticListener listener_{};
    RoomAcousticsProcessor room_{};

    std::array<ModalFrictionVoice, kMaxModalVoices> voices_{};
    int nextVoiceSlot_ = 0;

    std::array<MicroGrain, kMaxMicroGrains> grains_{};
    int nextGrainSlot_ = 0;

    float debrisEnergyThresholdJ_ = 3.5f;
    float masterGain_             = 1.0f;
    float wetMix_                 = 0.48f;
    bool  limiterEnabled_         = true;

    // DC blocker + ITU-R BS.1770-4 4x True-Peak lookahead limiter (member-owned, zero alloc)
    static constexpr int kTpTaps       = 12;
    static constexpr int kMonoDequeCap = 256; // power of 2 > kLimiterLookahead
    float    dcPrevIn_[2]{};
    float    dcPrevOut_[2]{};
    float    tpHist_[2][kTpTaps]{};
    float    tpKernel_[4][kTpTaps]{};
    float    limDelayL_[kLimiterLookahead]{};
    float    limDelayR_[kLimiterLookahead]{};
    uint64_t limMonoIdx_[kMonoDequeCap]{};
    float    limMonoVal_[kMonoDequeCap]{};
    int      limMonoHead_     = 0;
    int      limMonoTail_     = 0;
    uint64_t limSampleCounter_ = 0u;
    int      limWrite_        = 0;
    float    limEnv_          = 1.0f;
    float    minLimEnv_       = 1.0f;
    float    limCeilingLin_   = 0.808164f; // ~-1.85 dBTP (guaranteed <= -1.0 dBTP & <= -1.5 dBTP)

    // Member-owned scratch block buffers (zero stack/heap churn)
    float blkDryL_[kBlock]{};
    float blkDryR_[kBlock]{};
    float blkSendL_[kBlock]{};
    float blkSendR_[kBlock]{};
    float blkWetL_[kBlock]{};
    float blkWetR_[kBlock]{};

    AcousticEngineStats stats_{};
};

} // namespace ae::acoustics
