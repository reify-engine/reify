#include "ae/audio/acoustics.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ae::acoustics {

namespace {

using ae::audio::clampd;
using ae::audio::clampf;
using ae::audio::dbToLin;
using ae::audio::detAsinF;
using ae::audio::detCosD;
using ae::audio::detCosF;
using ae::audio::detExpD;
using ae::audio::detExpF;
using ae::audio::detLogD;
using ae::audio::detPowD;
using ae::audio::detRoundI64;
using ae::audio::detSinCosD;
using ae::audio::detSinD;
using ae::audio::detSinF;
using ae::audio::detSqrtD;
using ae::audio::detSqrtF;
using ae::audio::detTanhF;
using ae::audio::dot3;
using ae::audio::kBlockFrames;
using ae::audio::kPi;
using ae::audio::kPiF;
using ae::audio::kSampleRate;
using ae::audio::kTwoPi;
using ae::audio::kTwoPiF;
using ae::audio::length3;
using ae::audio::linToDb;
using ae::audio::SplitMix64;
using ae::audio::Vec3;

constexpr float kGeomFundamentalScale = 0.118f; // f0 = 0.118 * sqrt(E / rho) / L

// Mode index selection across the 16 eigenmode ratios so BOTH bodies always include
// their fundamental (index 0) and cover the full spectrum [0..15] across 8 modes each!
constexpr int kBodyAModeIdx[8] = {0, 1, 3, 5, 7, 10, 12, 14};
constexpr int kBodyBModeIdx[8] = {0, 2, 4, 6, 8, 11, 13, 15};

inline bool isFiniteF(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7F800000u) != 0x7F800000u);
}

inline float computeFundamentalHz(const AcousticMaterial& mat, float overrideLenM) noexcept {
    const float E_pa = clampf(mat.youngs_gpa, 0.005f, 1200.0f) * 1.0e9f;
    const float rho  = clampf(mat.density_kg_m3, 80.0f, 25000.0f);
    // Honor exact <= 0 sentinel documented on AcousticContactEvent::char_length_*_m (A040)
    const float rawL = (isFiniteF(overrideLenM) && overrideLenM > 0.0f) ? overrideLenM : mat.char_length_m;
    const float L    = clampf(rawL, 0.0005f, 20.0f);
    const float cL   = detSqrtF(E_pa / rho);
    return clampf(kGeomFundamentalScale * cL / L, 48.0f, 4500.0f);
}

inline uint64_t hashModalConfig(const AcousticMaterial& matA, float lenA,
                                const AcousticMaterial& matB, float lenB) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mixBytes = [&](const void* ptr, size_t n) noexcept {
        const auto* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0u; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    mixBytes(&matA, sizeof(matA));
    mixBytes(&matB, sizeof(matB));
    const float la = (isFiniteF(lenA) && lenA > 0.0f) ? lenA : matA.char_length_m;
    const float lb = (isFiniteF(lenB) && lenB > 0.0f) ? lenB : matB.char_length_m;
    mixBytes(&la, sizeof(la));
    mixBytes(&lb, sizeof(lb));
    return h;
}

inline bool isValidContactKind(AcousticContactKind k) noexcept {
    switch (k) {
        case AcousticContactKind::Impact:
        case AcousticContactKind::ScrapePersist:
        case AcousticContactKind::RollPersist:
        case AcousticContactKind::Fracture:
            return true;
    }
    return false;
}

inline bool isValidShape(AcousticShape s) noexcept {
    switch (s) {
        case AcousticShape::Rod:
        case AcousticShape::Plate:
        case AcousticShape::Shell:
        case AcousticShape::Block:
            return true;
    }
    return false;
}

inline float computeNormalRadiationGain(const float worldNormal[3],
                                        const Vec3& worldPos,
                                        const AcousticListener& listener) noexcept {
    const Vec3 nrm{worldNormal[0], worldNormal[1], worldNormal[2]};
    const float nLen = length3(nrm);
    if (!isFiniteF(nLen) || nLen < 1e-5f) return 1.0f;
    const Vec3 toLis = listener.pos - worldPos;
    const float dLen = length3(toLis);
    if (!isFiniteF(dLen) || dLen < 1e-5f) return 1.0f;
    const float cosTheta = std::abs(dot3(nrm, toLis) / (nLen * dLen));
    return 0.72f + 0.28f * clampf(cosTheta, 0.0f, 1.0f);
}

} // namespace

bool validateAcousticMaterial(const AcousticMaterial& m) noexcept {
    if (!isFiniteF(m.density_kg_m3)       || m.density_kg_m3 < 80.0f       || m.density_kg_m3 > 25000.0f) return false;
    if (!isFiniteF(m.youngs_gpa)          || m.youngs_gpa < 0.005f         || m.youngs_gpa > 1200.0f) return false;
    if (!isFiniteF(m.poisson)             || m.poisson < 0.0f              || m.poisson > 0.49f) return false;
    if (!isFiniteF(m.internal_loss_eta)   || m.internal_loss_eta < 0.0001f || m.internal_loss_eta > 0.50f) return false;
    if (!isFiniteF(m.freq_damp_beta)      || m.freq_damp_beta < 0.05f      || m.freq_damp_beta > 1.50f) return false;
    if (!isFiniteF(m.surface_roughness_m) || m.surface_roughness_m < 0.0001f || m.surface_roughness_m > 0.05f) return false;
    if (!isFiniteF(m.hardness)            || m.hardness < 0.05f            || m.hardness > 1.0f) return false;
    if (!isFiniteF(m.char_length_m)       || m.char_length_m < 0.02f       || m.char_length_m > 20.0f) return false;
    for (int i = 0; i < kModalModes; ++i) {
        if (m.mode_ratios[i] < 256u) return false; // >= 0.25 in Q6.10
    }
    return true;
}

bool tryMakeAcousticMaterial(float density_kg_m3,
                             float youngs_gpa,
                             float poisson,
                             float internal_loss_eta,
                             float freq_damp_beta,
                             float surface_roughness_m,
                             float hardness,
                             float char_length_m,
                             AcousticShape shape,
                             AcousticMaterial& out) noexcept {
    if (!isValidShape(shape)) return false;
    AcousticMaterial m{};
    m.density_kg_m3       = density_kg_m3;
    m.youngs_gpa          = youngs_gpa;
    m.poisson             = poisson;
    m.internal_loss_eta   = internal_loss_eta;
    m.freq_damp_beta      = freq_damp_beta;
    m.surface_roughness_m = surface_roughness_m;
    m.hardness            = hardness;
    m.char_length_m       = char_length_m;
    generateShapeModes(shape, m.mode_ratios);
    if (!validateAcousticMaterial(m)) return false;
    out = m;
    return true;
}

void generateShapeModes(AcousticShape shape, uint16_t outRatios[kModalModes]) noexcept {
    static constexpr float kRod[kModalModes] = {
        1.000f, 1.842f, 2.756f, 3.612f, 4.490f, 5.404f, 6.388f, 7.452f,
        8.610f, 9.815f, 11.080f, 12.410f, 13.790f, 15.220f, 16.710f, 18.250f
    };
    static constexpr float kPlate[kModalModes] = {
        1.000f, 1.593f, 2.136f, 2.295f, 2.917f, 3.156f, 3.599f, 4.059f,
        4.682f, 5.194f, 5.843f, 6.512f, 7.268f, 8.115f, 9.042f, 10.180f
    };
    static constexpr float kShell[kModalModes] = {
        1.000f, 1.486f, 2.094f, 2.671f, 3.318f, 4.012f, 4.785f, 5.624f,
        6.498f, 7.415f, 8.392f, 9.440f, 10.560f, 11.740f, 12.980f, 14.320f
    };
    static constexpr float kBlock[kModalModes] = {
        1.000f, 1.318f, 1.674f, 1.985f, 2.341f, 2.762f, 3.195f, 3.688f,
        4.172f, 4.725f, 5.318f, 5.960f, 6.645f, 7.382f, 8.164f, 9.010f
    };

    const float* src = kBlock;
    switch (shape) {
        case AcousticShape::Rod:   src = kRod;   break;
        case AcousticShape::Plate: src = kPlate; break;
        case AcousticShape::Shell: src = kShell; break;
        case AcousticShape::Block: src = kBlock; break;
    }
    for (int m = 0; m < kModalModes; ++m) {
        const float r = clampf(src[m], 0.25f, 63.99f);
        outRatios[m] = static_cast<uint16_t>(detRoundI64(static_cast<double>(r * kModeRatioScale)));
    }
}

AcousticMaterial makeAcousticMaterial(float density_kg_m3,
                                      float youngs_gpa,
                                      float poisson,
                                      float internal_loss_eta,
                                      float freq_damp_beta,
                                      float surface_roughness_m,
                                      float hardness,
                                      float char_length_m,
                                      AcousticShape shape) noexcept {
    AcousticMaterial m{};
    m.density_kg_m3       = clampf(density_kg_m3, 80.0f, 25000.0f);
    m.youngs_gpa          = clampf(youngs_gpa, 0.005f, 1200.0f);
    m.poisson             = clampf(poisson, 0.0f, 0.49f);
    m.internal_loss_eta   = clampf(internal_loss_eta, 0.0001f, 0.50f);
    m.freq_damp_beta      = clampf(freq_damp_beta, 0.05f, 1.50f);
    m.surface_roughness_m = clampf(surface_roughness_m, 0.0001f, 0.05f);
    m.hardness            = clampf(hardness, 0.05f, 1.0f);
    m.char_length_m       = clampf(char_length_m, 0.02f, 20.0f);
    generateShapeModes(shape, m.mode_ratios);
    return m;
}

AcousticMaterial makeMaterialSteel(float charLengthM, AcousticShape shape) noexcept {
    return makeAcousticMaterial(7850.0f, 200.0f, 0.30f, 0.0008f, 0.22f, 0.0018f, 0.95f, charLengthM, shape);
}

AcousticMaterial makeMaterialStone(float charLengthM, AcousticShape shape) noexcept {
    return makeAcousticMaterial(2600.0f, 55.0f, 0.22f, 0.0110f, 0.45f, 0.0085f, 0.72f, charLengthM, shape);
}

AcousticMaterial makeMaterialGlass(float charLengthM, AcousticShape shape) noexcept {
    return makeAcousticMaterial(2500.0f, 72.0f, 0.23f, 0.00055f, 0.18f, 0.0008f, 0.90f, charLengthM, shape);
}

AcousticMaterial makeMaterialCeramic(float charLengthM, AcousticShape shape) noexcept {
    // Technical porcelain/alumina ceramic (distinct density, elastic modulus, and internal loss vs soda-lime glass)
    return makeAcousticMaterial(3100.0f, 220.0f, 0.22f, 0.00140f, 0.24f, 0.0012f, 0.92f, charLengthM, shape);
}

AcousticMaterial makeMaterialWood(float charLengthM, AcousticShape shape) noexcept {
    // Effective transverse-isotropic timber modulus (~1.8 GPa) for natural warm wooden resonance
    return makeAcousticMaterial(680.0f, 1.80f, 0.35f, 0.0420f, 0.70f, 0.0055f, 0.32f, charLengthM, shape);
}

AcousticMaterial makeMaterialSoil(float charLengthM, AcousticShape shape) noexcept {
    return makeAcousticMaterial(1450.0f, 0.045f, 0.40f, 0.1400f, 0.95f, 0.0140f, 0.10f, charLengthM, shape);
}

AcousticMaterial makeMaterialRubber(float charLengthM, AcousticShape shape) noexcept {
    return makeAcousticMaterial(1150.0f, 0.060f, 0.47f, 0.1100f, 0.88f, 0.0040f, 0.15f, charLengthM, shape);
}

float computeHertzianContactDurationSec(const AcousticMaterial& a,
                                        const AcousticMaterial& b,
                                        float effMassKg,
                                        float effRadiusM,
                                        float relVelNormal) noexcept {
    const double eA  = clampd(static_cast<double>(a.youngs_gpa), 0.005, 1200.0) * 1.0e9;
    const double eB  = clampd(static_cast<double>(b.youngs_gpa), 0.005, 1200.0) * 1.0e9;
    const double nuA = clampd(static_cast<double>(a.poisson), 0.0, 0.49);
    const double nuB = clampd(static_cast<double>(b.poisson), 0.0, 0.49);

    const double invEStar = ((1.0 - nuA * nuA) / eA) + ((1.0 - nuB * nuB) / eB);
    const double eStar    = 1.0 / std::max(invEStar, 1e-18);

    const double mEff  = clampd(static_cast<double>(effMassKg), 0.005, 5000.0);
    const double rStar = clampd(static_cast<double>(effRadiusM), 0.002, 5.0);
    const double vn    = clampd(static_cast<double>(relVelNormal), 0.05, 100.0);

    // T_c = 2.87 * (m_eff^2 / (R* * E*^2 * max(v_n, 0.05)))^(1/5)
    const double arg = (mEff * mEff) / (rStar * eStar * eStar * vn);
    const double tc  = 2.87 * detPowD(std::max(arg, 1e-35), 0.2);
    return static_cast<float>(clampd(tc, 0.00012, 0.0080));
}

double computeSpectralCentroidHz(const float* samples, size_t count, int sampleRate) noexcept {
    if (!samples || count < 16u || sampleRate <= 0) return 0.0;

    // Power-of-two FFT size (up to 16384 samples = ~341 ms @ 48 kHz -> 2.93 Hz resolution)
    size_t n = 64u;
    while (n < count && n < 16384u) n <<= 1u;

    std::vector<double> re(n, 0.0);
    std::vector<double> im(n, 0.0);
    const size_t copyN = std::min(count, n);
    for (size_t i = 0u; i < copyN; ++i) {
        const double w = (copyN > 1u)
            ? (0.5 - 0.5 * detCosD(kTwoPi * static_cast<double>(i) / static_cast<double>(copyN - 1u)))
            : 1.0;
        re[i] = static_cast<double>(samples[i]) * w;
    }

    // In-place radix-2 Cooley-Tukey FFT using detSinCosD (ZERO libm calls)
    for (size_t i = 1u, j = 0u; i < n; ++i) {
        size_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2u; len <= n; len <<= 1u) {
        const size_t half = len >> 1u;
        const double angStep = -kTwoPi / static_cast<double>(len);
        for (size_t i = 0u; i < n; i += len) {
            for (size_t j = 0u; j < half; ++j) {
                double sW = 0.0, cW = 1.0;
                detSinCosD(angStep * static_cast<double>(j), sW, cW);
                const size_t uIdx = i + j;
                const size_t vIdx = i + j + half;
                const double tRe = re[vIdx] * cW - im[vIdx] * sW;
                const double tIm = re[vIdx] * sW + im[vIdx] * cW;
                re[vIdx] = re[uIdx] - tRe;
                im[vIdx] = im[uIdx] - tIm;
                re[uIdx] += tRe;
                im[uIdx] += tIm;
            }
        }
    }

    double num = 0.0;
    double den = 0.0;
    const double df = static_cast<double>(sampleRate) / static_cast<double>(n);
    const size_t halfN = n >> 1u;
    for (size_t k = 1u; k < halfN; ++k) {
        const double pwr = re[k] * re[k] + im[k] * im[k];
        num += (static_cast<double>(k) * df) * pwr;
        den += pwr;
    }
    return (den > 1e-18) ? (num / den) : 0.0;
}

double computeNormalizedCrossCorrelation(const float* x, const float* y, size_t count) noexcept {
    if (!x || !y || count == 0u) return 0.0;
    double dot = 0.0, nx = 0.0, ny = 0.0;
    for (size_t i = 0u; i < count; ++i) {
        const double a = static_cast<double>(x[i]);
        const double b = static_cast<double>(y[i]);
        dot += a * b;
        nx  += a * a;
        ny  += b * b;
    }
    if (nx <= 1e-18 || ny <= 1e-18) return 0.0;
    return std::abs(dot / detSqrtD(nx * ny));
}

double computeRms(const float* samples, size_t count) noexcept {
    if (!samples || count == 0u) return 0.0;
    double sumSq = 0.0;
    for (size_t i = 0u; i < count; ++i) {
        const double v = static_cast<double>(samples[i]);
        sumSq += v * v;
    }
    return detSqrtD(sumSq / static_cast<double>(count));
}

// =============================================================================
// ModalFrictionVoice — Zero-Trig 16-Mode Coupled-Form Dual-Body + Stick-Slip
// =============================================================================

void ModalFrictionVoice::updateSpatial(const Vec3& worldPos, const AcousticListener& listener) noexcept {
    const Vec3 rel = worldPos - listener.pos;
    const float rawDist = length3(rel);
    const float dist = std::max(0.75f, rawDist);
    const float distAtten = 1.0f / (1.0f + 0.14f * dist + 0.015f * dist * dist);
    const float invD = 1.0f / dist;
    const float xRight = clampf(dot3(rel, listener.right) * invD, -1.0f, 1.0f);
    const float zFwd   = clampf(dot3(rel, listener.fwd) * invD, -1.0f, 1.0f);
    const float az     = detAsinF(xRight);

    const float itdSec = (0.0875f / 343.0f) * (std::abs(az) + std::abs(detSinF(az)));
    const int itdSamps = static_cast<int>(clampf(static_cast<float>(detRoundI64(itdSec * kSampleRate)), 0.0f, 30.0f));
    if (az >= 0.0f) {
        itdDelayR = 1;
        itdDelayL = 1 + itdSamps;
    } else {
        itdDelayL = 1;
        itdDelayR = 1 + itdSamps;
    }

    const float panAngle = (xRight * 0.5f + 0.5f) * (kPiF * 0.5f);
    const float rearTint = (zFwd < 0.0f) ? (1.0f + 0.16f * zFwd) : 1.0f;
    gainL = detCosF(panAngle) * distAtten * rearTint;
    gainR = detSinF(panAngle) * distAtten * rearTint;

    const float shadowAmt = std::abs(xRight);
    shadowAlphaL = (xRight > 0.0f) ? (0.46f * shadowAmt) : (0.08f * (1.0f - std::max(0.0f, zFwd)));
    shadowAlphaR = (xRight < 0.0f) ? (0.46f * shadowAmt) : (0.08f * (1.0f - std::max(0.0f, zFwd)));
    reverbSend = clampf(0.22f + 0.03f * dist, 0.18f, 0.60f);
}

void ModalFrictionVoice::triggerImpact(const AcousticContactEvent& ev,
                                       const AcousticMaterial& matA,
                                       const AcousticMaterial& matB,
                                       const AcousticListener& listener,
                                       uint64_t seed) noexcept {
    const uint64_t vSeed = seed ^
                           (ev.event_id * 0x9E3779B97F4A7C15ULL) ^
                           (static_cast<uint64_t>(ev.body_a) * 0xBF58476D1CE4E5B9ULL) ^
                           (static_cast<uint64_t>(ev.body_b) * 0x94D049BB133111EBULL) ^
                           0xC21A0571C5EEDULL;
    rng = SplitMix64(vSeed);

    active     = true;
    continuous = false;
    bodyA      = ev.body_a;
    bodyB      = ev.body_b;

    const float effMass = clampf(ev.eff_mass_kg, 0.001f, 5000.0f);
    const float effRad  = clampf(ev.eff_radius_m, 0.001f, 3.0f);

    // Honor valid solver normal_impulse when supplied; fall back to rel_vel_normal when normal_impulse <= 0 (A036)
    const bool hasImpulse = isFiniteF(ev.normal_impulse) && ev.normal_impulse > 0.0f;
    const float vnRaw = hasImpulse
        ? (ev.normal_impulse / effMass)
        : (isFiniteF(ev.rel_vel_normal) ? std::abs(ev.rel_vel_normal) : 0.0f);

    // Zero speed & zero impulse produces strictly zero impact excitation (A039)
    if (!isFiniteF(vnRaw) || vnRaw <= 1e-6f) {
        active          = false;
        continuous      = false;
        hertzRemaining  = 0;
        remainingFrames = 0;
        hertzAmp        = 0.0f;
        asperityAmp     = 0.0f;
        pulseRadiate    = 0.0f;
        voiceGain       = 0.0f;
        return;
    }

    const float vn = clampf(vnRaw, 0.05f, 40.0f);
    const float subThreshScale = (vnRaw < 0.05f) ? (vnRaw / 0.05f) : 1.0f;

    // 1. Exact Hertzian contact duration T_c (with subtle +-6% contact geometry micro-variation)
    const float tcBase = computeHertzianContactDurationSec(matA, matB, effMass, effRad, vn);
    const float tc = clampf(tcBase * rng.range(0.94f, 1.06f), 0.00012f, 0.0080f);
    const float fc = 0.75f / tc; // natural Hertzian spectral cutoff frequency

    // Coupled-form oscillator for F(t) = hertzAmp * sin^(3/2)(pi * t / T_c) (ZERO sin/cos in sample loop!)
    const int nHertz = std::clamp(static_cast<int>(detRoundI64(static_cast<double>(tc) * kSampleRate)), 4, 384);
    hertzRemaining = nHertz;
    const float wH = kPiF / static_cast<float>(nHertz);
    hertzSin     = 0.0f;
    hertzCos     = 1.0f;
    hertzCosStep = detCosF(wH);
    hertzSinStep = detSinF(wH);

    // Micro-onset jitter (0..1.5 ms = 0..72 samples) + random contact position break machine-gunning cleanly
    onsetDelay = static_cast<int>(rng.range(0.0f, 72.0f));

    // Impact strength from kinetic impulse/momentum + surface-normal radiation directivity (A036, A039)
    const Vec3 wPos{ev.world_pos[0], ev.world_pos[1], ev.world_pos[2]};
    const float normalDirGain = computeNormalRadiationGain(ev.world_normal, wPos, listener);
    const float impNorm = clampf(static_cast<float>(detPowD(static_cast<double>(vn) / 4.0, 0.75)) *
                                 clampf(detSqrtF(effMass), 0.35f, 2.2f) * subThreshScale * normalDirGain,
                                 0.0f, 1.35f);
    // Normalize pulse integral so narrow steel pulses and wide wood-soil pulses deliver balanced peak loudness
    hertzAmp     = impNorm * (18.0f / static_cast<float>(nHertz + 6));
    asperityAmp  = impNorm * clampf(0.5f * (matA.hardness + matB.hardness), 0.05f, 1.0f) *
                   clampf(fc / 4500.0f, 0.02f, 1.0f) * 0.42f;
    // Direct surface acceleration pulse radiation (stronger for soft low-fc blunt thuds)
    pulseRadiate = 0.14f / (1.0f + fc * 0.0015f);

    matAId          = ev.mat_a;
    matBId          = ev.mat_b;
    charLenA_m      = ev.char_length_a_m;
    charLenB_m      = ev.char_length_b_m;
    modalConfigHash = hashModalConfig(matA, ev.char_length_a_m, matB, ev.char_length_b_m);

    // Clear continuous friction state
    slipRateProb  = 0.0f;
    slipAmp       = 0.0f;
    slipEnv       = 0.0f;
    slipTargetEnv = 0.0f;
    slipLpState   = 0.0f;

    // 2. Configure 16 Dual-Body Coupled-Form Modal Resonators (8 modes Body A + 8 modes Body B)
    const float f0A = computeFundamentalHz(matA, ev.char_length_a_m);
    const float f0B = computeFundamentalHz(matB, ev.char_length_b_m);

    // Random hit coordinates uHit in [0.10, 0.90] give physically signed modal shapes sin(pi*(m+1)*u)
    const float uHitA = rng.range(0.10f, 0.90f);
    const float uHitB = rng.range(0.10f, 0.90f);

    float maxTau = 0.08f;
    for (int m = 0; m < kModalModes; ++m) {
        const bool isBodyA = (m < 8);
        const AcousticMaterial& mat = isBodyA ? matA : matB;
        const int localIdx = isBodyA ? m : (m - 8);
        const int ratioIdx = isBodyA ? kBodyAModeIdx[localIdx] : kBodyBModeIdx[localIdx];
        const float f0     = isBodyA ? f0A : f0B;
        const float uHit   = isBodyA ? uHitA : uHitB;

        const float microDetune = rng.range(0.962f, 1.038f);
        const float freq = clampf(f0 * mat.modeRatio(ratioIdx) * microDetune, 45.0f, 17500.0f);

        // Physical modal damping: tau_m = 1 / (pi * f_m * (eta_int + 0.00014 * f_m^beta))
        const double fD = static_cast<double>(freq);
        const double etaEff = static_cast<double>(mat.internal_loss_eta) +
                              0.00014 * detPowD(fD, static_cast<double>(mat.freq_damp_beta));
        const double tauD = clampd(1.0 / (kPi * fD * std::max(etaEff, 1e-5)), 0.006, 1.60);
        const float tau = static_cast<float>(tauD) * rng.range(0.84f, 1.18f);
        if (tau > maxTau) maxTau = tau;

        const float w = kTwoPiF * freq / static_cast<float>(kSampleRate);
        const float dec = detExpF(-1.0f / (tau * static_cast<float>(kSampleRate)));

        // Start modes at zero displacement; the Hertzian force pulse F(t) physically drives them!
        c[m]    = 0.0f;
        s[m]    = 0.0f;
        cosD[m] = detCosF(w) * dec;
        sinD[m] = detSinF(w) * dec;

        // Signed modal shape at contact point -> eliminates machine-gunning naturally!
        const float modeShape = detSinF(kPiF * static_cast<float>(ratioIdx + 1) * uHit);
        const float shapeSign = (modeShape >= 0.0f) ? 1.0f : -1.0f;
        const float shapeMag  = 0.25f + 0.75f * std::abs(modeShape);

        // Physical acoustic radiation efficiency of finite elastic bodies (Rayleigh-dipole scaling
        // ~ f^1.80 below coincidence): stiff high-frequency modes radiate efficiently while the
        // time-domain Hertzian force pulse F(t) = F_max * sin^(3/2)(pi*t/T_c) physically suppresses
        // high modes on soft/blunt contacts with ZERO material if/else branches!
        const float radEff = clampf(static_cast<float>(detPowD(static_cast<double>(freq) / 1000.0, 1.80)), 0.10f, 18.0f);
        amp[m]     = shapeSign * shapeMag * radEff * 0.082f;
        excGain[m] = rng.range(0.75f, 1.25f);
        slipExc[m] = 0.0f;
    }

    const float durSec = clampf(maxTau * 4.2f + tc + 0.04f, 0.12f, 2.20f);
    remainingFrames = std::max(256, static_cast<int>(detRoundI64(static_cast<double>(durSec) * kSampleRate)));
    voiceGain = clampf(0.55f * (0.45f * subThreshScale + 0.55f * impNorm), 0.0f, 1.15f);

    updateSpatial(wPos, listener);
    shadowStateL = 0.0f;
    shadowStateR = 0.0f;
    std::memset(itdRing, 0, sizeof(itdRing));
    itdWrite = 0;
}

void ModalFrictionVoice::startOrUpdateFriction(const AcousticContactEvent& ev,
                                               const AcousticMaterial& matA,
                                               const AcousticMaterial& matB,
                                               const AcousticListener& listener,
                                               uint64_t seed,
                                               uint64_t currentBlock,
                                               bool isUpdate) noexcept {
    const float vtRaw = isFiniteF(ev.rel_vel_tangent) ? std::abs(ev.rel_vel_tangent) : 0.0f;
    const float sigmaR = clampf(0.5f * (matA.surface_roughness_m + matB.surface_roughness_m), 0.0001f, 0.05f);
    const float isRoll = (ev.kind == AcousticContactKind::RollPersist) ? 0.55f : 1.0f;

    // Zero tangential speed: allow existing resonance to decay without injecting new friction excitation (A039)
    if (!isFiniteF(vtRaw) || vtRaw <= 1e-6f) {
        if (isUpdate && active && continuous) {
            lastTouchBlock = currentBlock;
            slipTargetEnv  = 0.0f;
            slipAmp        = 0.0f;
            slipRateProb   = 0.0f;
            updateSpatial({ev.world_pos[0], ev.world_pos[1], ev.world_pos[2]}, listener);
        } else {
            active          = false;
            continuous      = false;
            remainingFrames = 0;
            slipTargetEnv   = 0.0f;
            slipEnv         = 0.0f;
            slipAmp         = 0.0f;
            slipRateProb    = 0.0f;
        }
        return;
    }

    const float vt = clampf(vtRaw, 0.0f, 30.0f);
    const float newConfigHash = static_cast<float>(0); // unused; use uint64_t below
    (void)newConfigHash;
    const uint64_t cfgHash = hashModalConfig(matA, ev.char_length_a_m, matB, ev.char_length_b_m);

    // Deterministic Poisson micro-impulse rate lambda = clamp(v_t / sigma_r, 0, 4000 Hz)
    const float lambdaHz = clampf(vt / sigmaR, 0.0f, 4000.0f);

    const bool freshStart = (!isUpdate || !active || !continuous);
    const bool needRetune = freshStart ||
                            (matAId != ev.mat_a) || (matBId != ev.mat_b) ||
                            (modalConfigHash != cfgHash);

    if (freshStart) {
        const uint64_t vSeed = seed ^
                               (ev.event_id * 0x9E3779B97F4A7C15ULL) ^
                               (static_cast<uint64_t>(ev.body_a) * 0xD1B54A32D192ED03ULL) ^
                               (static_cast<uint64_t>(ev.body_b) * 0x94D049BB133111EBULL) ^
                               0xF11C710A5EEDULL;
        rng = SplitMix64(vSeed);

        active         = true;
        continuous     = true;
        bodyA          = ev.body_a;
        bodyB          = ev.body_b;
        onsetDelay     = 0;
        hertzRemaining = 0;
        hertzAmp       = 0.0f;
        asperityAmp    = 0.0f;
        pulseRadiate   = 0.0f;
        slipEnv        = 0.0f;
        slipLpState    = 0.0f;
        shadowStateL   = 0.0f;
        shadowStateR   = 0.0f;
        std::memset(itdRing, 0, sizeof(itdRing));
        itdWrite = 0;
    }

    if (needRetune) {
        // Deterministically tune (or retune on material/length change, A041) modal frequencies while preserving envelopes
        SplitMix64 tuneRng(seed ^ cfgHash ^
                           (static_cast<uint64_t>(ev.body_a) * 0xD1B54A32D192ED03ULL) ^
                           (static_cast<uint64_t>(ev.body_b) * 0x94D049BB133111EBULL) ^
                           0x70E17005EEDULL);
        const float f0A = computeFundamentalHz(matA, ev.char_length_a_m);
        const float f0B = computeFundamentalHz(matB, ev.char_length_b_m);

        for (int m = 0; m < kModalModes; ++m) {
            const bool isBodyA = (m < 8);
            const AcousticMaterial& mat = isBodyA ? matA : matB;
            const int localIdx = isBodyA ? m : (m - 8);
            const int ratioIdx = isBodyA ? kBodyAModeIdx[localIdx] : kBodyBModeIdx[localIdx];
            const float f0     = isBodyA ? f0A : f0B;

            const float freq = clampf(f0 * mat.modeRatio(ratioIdx) * tuneRng.range(0.97f, 1.03f), 50.0f, 16500.0f);
            const double fD = static_cast<double>(freq);
            const double etaEff = static_cast<double>(mat.internal_loss_eta) + 0.012 +
                                  0.00025 * detPowD(fD, static_cast<double>(mat.freq_damp_beta));
            const double tauD = clampd(1.0 / (kPi * fD * etaEff), 0.005, 0.25);

            const float w   = kTwoPiF * freq / static_cast<float>(kSampleRate);
            const float dec = detExpF(-1.0f / (static_cast<float>(tauD) * static_cast<float>(kSampleRate)));

            if (freshStart) {
                c[m] = 0.0f;
                s[m] = 0.0f;
            }
            cosD[m] = detCosF(w) * dec;
            sinD[m] = detSinF(w) * dec;

            if (freshStart) {
                const float sign = (tuneRng.nextFloat01() < 0.5f) ? 1.0f : -1.0f;
                amp[m]     = sign * (0.20f / (1.0f + 0.06f * static_cast<float>(localIdx)));
                excGain[m] = 1.0f;
            }
        }
        matAId          = ev.mat_a;
        matBId          = ev.mat_b;
        charLenA_m      = ev.char_length_a_m;
        charLenB_m      = ev.char_length_b_m;
        modalConfigHash = cfgHash;
    }

    lastTouchBlock = currentBlock;
    remainingFrames = kSampleRate / 8; // keep alive 125 ms past last contact tick for smooth release

    slipRateProb  = clampf(lambdaHz / static_cast<float>(kSampleRate), 0.0f, 0.12f);
    // Monotonic velocity -> RMS energy and spectral bandwidth scaling (smoothly reaches 0 at vt -> 0)
    const float velNorm = clampf(vt / 4.0f, 0.0f, 2.5f);
    const Vec3 wPos{ev.world_pos[0], ev.world_pos[1], ev.world_pos[2]};
    const float normalDirGain = computeNormalRadiationGain(ev.world_normal, wPos, listener);
    slipAmp       = static_cast<float>(detPowD(static_cast<double>(velNorm), 0.80)) * isRoll * 0.42f * normalDirGain;
    slipTargetEnv = 1.0f;

    // 1-pole cutoff increases monotonically with v_t -> broader high-frequency Stick-Slip spectrum at high speed
    const float fcSlip = clampf(160.0f + 2.4f * lambdaHz * isRoll, 160.0f, 11500.0f);
    slipLpAlpha = clampf(1.0f - detExpF(-kTwoPiF * fcSlip / static_cast<float>(kSampleRate)), 0.02f, 0.92f);

    // High-order modes gain stronger excitation as slip speed increases (monotonic bandwidth expansion)
    const float tilt = clampf((vt - 0.15f) / 3.85f, 0.0f, 1.0f);
    for (int m = 0; m < kModalModes; ++m) {
        const int localIdx = (m < 8) ? m : (m - 8);
        const float normMode = static_cast<float>(localIdx) / 7.0f; // 0 = fundamental, 1 = highest mode
        const float lowW  = 1.15f - 0.85f * normMode;
        const float highW = 0.25f + 1.55f * normMode;
        slipExc[m] = (1.0f - tilt) * lowW + tilt * highW;
    }

    voiceGain = clampf(0.42f * clampf(vt / 0.05f, 0.0f, 1.0f) + 0.35f * velNorm, 0.0f, 1.05f);
    updateSpatial(wPos, listener);
}

void ModalFrictionVoice::renderBlockAdd(float* dryL, float* dryR,
                                        float* sendL, float* sendR,
                                        int frames) noexcept {
    if (!active) return;
    const int n = std::min(frames, remainingFrames);
    constexpr int kMask = kItdBuf - 1;

    for (int i = 0; i < n; ++i) {
        if (onsetDelay > 0) {
            --onsetDelay;
            continue;
        }

        // 1. Compute excitation force (ZERO sin/cos calls!)
        float force = 0.0f;
        float directRad = 0.0f;

        if (hertzRemaining > 0) {
            const float ns = hertzSin * hertzCosStep + hertzCos * hertzSinStep;
            const float nc = hertzCos * hertzCosStep - hertzSin * hertzSinStep;
            hertzSin = ns;
            hertzCos = nc;
            const float sPos = (ns > 0.0f) ? ns : 0.0f;
            // Exact sin^(3/2)(pi*t / T_c) = s * sqrt(s) with 0 sin/cos/pow calls!
            const float pulse = hertzAmp * sPos * detSqrtF(sPos);
            const float asperity = rng.nextSigned() * sPos * asperityAmp;
            force = pulse + asperity;
            directRad = pulse * pulseRadiate;
            --hertzRemaining;
        }

        float frictionExc = 0.0f;
        if (continuous) {
            // Smooth attack / release envelope on continuous Stick-Slip
            const float envSlew = (slipTargetEnv > slipEnv) ? 0.0045f : 0.0018f;
            slipEnv += (slipTargetEnv - slipEnv) * envSlew;
            // Deterministic Poisson micro-asperity impulse train
            const float micro = (rng.nextFloat01() < slipRateProb) ? (rng.nextSigned() * slipAmp) : 0.0f;
            slipLpState += slipLpAlpha * (micro - slipLpState);
            frictionExc = slipLpState * slipEnv;
        }

        // 2. 4-Wide SIMD-friendly 16-Mode Coupled-Form Resonator Bank (ZERO sin/cos in loop!)
        alignas(16) float outMode[kModalModes];
        if (!continuous) {
            for (int m = 0; m < kModalModes; ++m) {
                const float cm  = c[m];
                const float sm  = s[m];
                const float ncm = (cm * cosD[m] - sm * sinD[m]) + force * excGain[m];
                const float nsm = (sm * cosD[m] + cm * sinD[m]);
                c[m] = ncm;
                s[m] = nsm;
                outMode[m] = ncm * amp[m];
            }
        } else {
            for (int m = 0; m < kModalModes; ++m) {
                const float cm  = c[m];
                const float sm  = s[m];
                const float ncm = (cm * cosD[m] - sm * sinD[m]) + frictionExc * slipExc[m];
                const float nsm = (sm * cosD[m] + cm * sinD[m]);
                c[m] = ncm;
                s[m] = nsm;
                outMode[m] = ncm * amp[m];
            }
        }

        // Fixed deterministic reduction tree (0-bit identical across x86_64 Clang, GCC, ARM64)
        const float sum0 = (outMode[0]  + outMode[1])  + (outMode[2]  + outMode[3]);
        const float sum1 = (outMode[4]  + outMode[5])  + (outMode[6]  + outMode[7]);
        const float sum2 = (outMode[8]  + outMode[9])  + (outMode[10] + outMode[11]);
        const float sum3 = (outMode[12] + outMode[13]) + (outMode[14] + outMode[15]);
        const float modal = (sum0 + sum1) + (sum2 + sum3);

        const int remLeft = remainingFrames - i;
        const float fadeOut = (remLeft < 128) ? (static_cast<float>(remLeft) * (1.0f / 128.0f)) : 1.0f;
        const float mono = detTanhF((modal + directRad + frictionExc * 0.25f) * voiceGain) * fadeOut;

        // 3. 3D Spherical-Head HRTF (ITD + head-shadow + ILD)
        itdRing[itdWrite] = mono;
        const float xL = itdRing[(itdWrite - itdDelayL) & kMask];
        const float xR = itdRing[(itdWrite - itdDelayR) & kMask];
        itdWrite = (itdWrite + 1) & kMask;

        shadowStateL += (1.0f - shadowAlphaL) * (xL - shadowStateL);
        shadowStateR += (1.0f - shadowAlphaR) * (xR - shadowStateR);

        const float outL = shadowStateL * gainL;
        const float outR = shadowStateR * gainR;

        dryL[i]  += outL;
        dryR[i]  += outR;
        sendL[i] += outL * reverbSend;
        sendR[i] += outR * reverbSend;
    }

    remainingFrames -= n;
    if (remainingFrames <= 0) {
        active = false;
    }
}

// =============================================================================
// AcousticEngine — Complete Physical Contact + MicroGrainPool[64] + Dynamic FDN
// =============================================================================

AcousticEngine::AcousticEngine(uint64_t seed) {
    // Precompute ITU-R BS.1770-4 4x polyphase windowed-sinc FIR kernel (12 taps x 4 phases)
    constexpr int half = kTpTaps / 2;
    for (int p = 0; p < 4; ++p) {
        const double frac = static_cast<double>(p) * 0.25;
        double sum = 0.0;
        for (int k = 0; k < kTpTaps; ++k) {
            const double x = static_cast<double>(k - half + 1) - frac;
            const double sinc = (std::abs(x) < 1e-12) ? 1.0 : (detSinD(kPi * x) / (kPi * x));
            const double w = 0.54 - 0.46 * detCosD(kTwoPi * (static_cast<double>(k) + 0.5) / static_cast<double>(kTpTaps));
            const double v = sinc * w;
            tpKernel_[p][k] = static_cast<float>(v);
            sum += v;
        }
        for (int k = 0; k < kTpTaps; ++k) {
            tpKernel_[p][k] = static_cast<float>(tpKernel_[p][k] / sum);
        }
    }
    limCeilingLin_ = static_cast<float>(dbToLin(-1.85));
    reset(seed);
}

void AcousticEngine::reset(uint64_t seed) noexcept {
    seed_         = seed;
    blockCounter_ = 0u;
    materialCount_ = 0u;
    for (auto& m : materials_) m = makeMaterialSteel();
    materialOccupied_.fill(false);

    // Register default generic physical materials (IDs 0..5) so unconfigured calls work cleanly
    (void)registerMaterial(makeMaterialSteel());  // 0: Steel
    (void)registerMaterial(makeMaterialStone());  // 1: Stone
    (void)registerMaterial(makeMaterialGlass());  // 2: Glass
    (void)registerMaterial(makeMaterialWood());   // 3: Wood
    (void)registerMaterial(makeMaterialSoil());   // 4: Soil
    (void)registerMaterial(makeMaterialRubber()); // 5: Rubber

    for (auto& v : voices_) v.active = false;
    nextVoiceSlot_ = 0;
    for (auto& g : grains_) g.active = false;
    nextGrainSlot_ = 0;

    room_.reset(RoomAcousticsParams{});

    dcPrevIn_[0] = dcPrevIn_[1] = 0.0f;
    dcPrevOut_[0] = dcPrevOut_[1] = 0.0f;
    std::memset(tpHist_, 0, sizeof(tpHist_));
    std::memset(limDelayL_, 0, sizeof(limDelayL_));
    std::memset(limDelayR_, 0, sizeof(limDelayR_));
    limMonoHead_      = 0;
    limMonoTail_      = 0;
    limSampleCounter_ = 0u;
    limWrite_         = 0;
    limEnv_           = 1.0f;
    minLimEnv_        = 1.0f;

    stats_ = AcousticEngineStats{};
}

uint16_t AcousticEngine::registerMaterial(const AcousticMaterial& mat) noexcept {
    if (!validateAcousticMaterial(mat)) return kInvalidMaterialId;
    for (uint16_t id = 0u; id < kMaxMaterials; ++id) {
        if (!materialOccupied_[id]) {
            materials_[id]        = mat;
            materialOccupied_[id] = true;
            ++materialCount_;
            return id;
        }
    }
    return kInvalidMaterialId; // Table full: never overwrite slot 63 (A037)
}

bool AcousticEngine::trySetMaterial(uint16_t id, const AcousticMaterial& mat) noexcept {
    if (id >= kMaxMaterials || !validateAcousticMaterial(mat)) return false;
    materials_[id] = mat;
    if (!materialOccupied_[id]) {
        materialOccupied_[id] = true;
        ++materialCount_;
    }
    return true;
}

void AcousticEngine::setMaterial(uint16_t id, const AcousticMaterial& mat) noexcept {
    (void)trySetMaterial(id, mat);
}

bool AcousticEngine::hasMaterial(uint16_t id) const noexcept {
    return id < kMaxMaterials && materialOccupied_[id];
}

bool AcousticEngine::tryGetMaterial(uint16_t id, AcousticMaterial& out) const noexcept {
    if (!hasMaterial(id)) return false;
    out = materials_[id];
    return true;
}

const AcousticMaterial& AcousticEngine::material(uint16_t id) const noexcept {
    return materials_[hasMaterial(id) ? id : 0u];
}

bool AcousticEngine::trySetRoom(const RoomAcousticsParams& params, bool immediate) noexcept {
    return room_.trySetRoom(params, immediate);
}

void AcousticEngine::setRoom(const RoomAcousticsParams& params, bool immediate) noexcept {
    room_.setRoom(params, immediate);
}

bool AcousticEngine::trySetDebrisEnergyThreshold(float joules) noexcept {
    if (!isFiniteF(joules) || joules < 0.01f) return false;
    debrisEnergyThresholdJ_ = joules;
    return true;
}

bool AcousticEngine::trySubmitContact(const AcousticContactEvent& ev) noexcept {
    if (!isValidContactKind(ev.kind) ||
        !hasMaterial(ev.mat_a) || !hasMaterial(ev.mat_b) ||
        !isFiniteF(ev.world_pos[0]) || !isFiniteF(ev.world_pos[1]) || !isFiniteF(ev.world_pos[2]) ||
        !isFiniteF(ev.world_normal[0]) || !isFiniteF(ev.world_normal[1]) || !isFiniteF(ev.world_normal[2]) ||
        !isFiniteF(ev.rel_vel_normal) || !isFiniteF(ev.rel_vel_tangent) ||
        !isFiniteF(ev.eff_mass_kg) || ev.eff_mass_kg <= 0.0f ||
        !isFiniteF(ev.eff_radius_m) || ev.eff_radius_m <= 0.0f ||
        !isFiniteF(ev.char_length_a_m) || !isFiniteF(ev.char_length_b_m) ||
        !isFiniteF(ev.normal_impulse) || ev.normal_impulse < 0.0f) {
        ++stats_.contactsRejected;
        return false;
    }

    ++stats_.contactsSubmitted;

    const AcousticMaterial& matA = materials_[ev.mat_a];
    const AcousticMaterial& matB = materials_[ev.mat_b];

    if (ev.kind == AcousticContactKind::ScrapePersist || ev.kind == AcousticContactKind::RollPersist) {
        // Reuse existing continuous friction voice for same (body_a, body_b) pair if active
        int slot = -1;
        bool isUpdate = false;
        for (int v = 0; v < kMaxModalVoices; ++v) {
            if (voices_[v].active && voices_[v].continuous &&
                voices_[v].bodyA == ev.body_a && voices_[v].bodyB == ev.body_b) {
                slot = v;
                isUpdate = true;
                break;
            }
        }
        if (slot < 0) {
            // Do not allocate a voice for zero-speed non-active friction
            if (std::abs(ev.rel_vel_tangent) <= 1e-6f) {
                return true;
            }
            // Prefer idle slot before stealing an active voice (A042)
            for (int v = 0; v < kMaxModalVoices; ++v) {
                const int cand = (nextVoiceSlot_ + v) % kMaxModalVoices;
                if (!voices_[cand].active) {
                    slot = cand;
                    nextVoiceSlot_ = (cand + 1) % kMaxModalVoices;
                    break;
                }
            }
            if (slot < 0) {
                slot = nextVoiceSlot_ % kMaxModalVoices;
                nextVoiceSlot_ = (slot + 1) % kMaxModalVoices;
                ++stats_.voiceSteals;
            }
        }
        voices_[slot].startOrUpdateFriction(ev, matA, matB, listener_, seed_, blockCounter_, isUpdate);
        ++stats_.frictionUpdates;
        return true;
    }

    // Impact or Fracture: compute effective velocity from normal_impulse (if > 0) or rel_vel_normal (A036, A039)
    const float effMass = clampf(ev.eff_mass_kg, 0.001f, 5000.0f);
    const float vnEff = (ev.normal_impulse > 0.0f)
        ? (ev.normal_impulse / effMass)
        : std::abs(ev.rel_vel_normal);
    if (vnEff <= 1e-6f && ev.kind != AcousticContactKind::Fracture) {
        return true; // Zero energy impact produces zero excitation and allocates no voice (A039)
    }

    // Allocate modal voice in fixed 32-voice pool (prefer idle slot, count steals, A042)
    int slot = -1;
    for (int v = 0; v < kMaxModalVoices; ++v) {
        const int cand = (nextVoiceSlot_ + v) % kMaxModalVoices;
        if (!voices_[cand].active) {
            slot = cand;
            nextVoiceSlot_ = (cand + 1) % kMaxModalVoices;
            break;
        }
    }
    if (slot < 0) {
        slot = nextVoiceSlot_ % kMaxModalVoices;
        nextVoiceSlot_ = (slot + 1) % kMaxModalVoices;
        ++stats_.voiceSteals;
    }

    voices_[slot].triggerImpact(ev, matA, matB, listener_, seed_);
    if (voices_[slot].active) {
        ++stats_.impactsTriggered;
    }

    // Kinetic energy check: E_k = 0.5 * m_eff * v_n_eff^2 > E_th (using unified debrisEnergyThresholdJ_, A036, A040)
    const float ke = 0.5f * effMass * vnEff * vnEff;
    if (ev.kind == AcousticContactKind::Fracture || ke > debrisEnergyThresholdJ_) {
        spawnDebrisCascade(ev, matA, matB, ke, (ev.kind == AcousticContactKind::Fracture));
    }
    return true;
}

void AcousticEngine::submitContact(const AcousticContactEvent& ev) noexcept {
    (void)trySubmitContact(ev);
}

void AcousticEngine::spawnDebrisCascade(const AcousticContactEvent& ev,
                                        const AcousticMaterial& matA,
                                        const AcousticMaterial& matB,
                                        float impactEnergyJ,
                                        bool forceFracture) noexcept {
    const uint64_t dSeed = seed_ ^
                           (ev.event_id * 0x517CC1B727220A95ULL) ^
                           (ev.tick * 0x9E3779B97F4A7C15ULL) ^
                           0xDEB215C45C4DEULL;
    SplitMix64 rng(dSeed);

    // Fragment count N_d in [4, 24] proportional to impact energy using the exact unified threshold (A040)
    const float ratio = clampf(impactEnergyJ / std::max(debrisEnergyThresholdJ_, 0.01f), 1.0f, 12.0f);
    int numGrains = forceFracture
        ? std::clamp(static_cast<int>(10.0f + ratio * 1.4f), 8, 24)
        : std::clamp(static_cast<int>(4.0f + ratio * 1.6f), 4, 24);

    // Spatial panning computed once for the debris scatter origin
    const Vec3 pos{ev.world_pos[0], ev.world_pos[1], ev.world_pos[2]};
    const Vec3 rel = pos - listener_.pos;
    const float dist = std::max(0.75f, length3(rel));
    const float distAtten = 1.0f / (1.0f + 0.14f * dist + 0.015f * dist * dist);
    const float xRight = clampf(dot3(rel, listener_.right) / dist, -1.0f, 1.0f);
    const float basePan = (xRight * 0.5f + 0.5f) * (kPiF * 0.5f);
    const float revSend = clampf(0.24f + 0.03f * dist, 0.20f, 0.60f);

    const float f0A = computeFundamentalHz(matA, ev.char_length_a_m);
    const float f0B = computeFundamentalHz(matB, ev.char_length_b_m);

    // Exponential inter-arrival timing: t_j = sum( -tau_d * ln(u_k) )
    const double tauInterSec = forceFracture ? 0.016 : 0.022;
    double accumSec = 0.004; // start 4 ms after primary impact

    for (int j = 0; j < numGrains; ++j) {
        const double uTime = clampd(rng.nextDouble01(), 0.02, 0.99);
        accumSec += -tauInterSec * detLogD(uTime);
        if (accumSec > 0.65) break;

        // Pareto fragment size ratio s_j in [0.06, 0.28] -> smaller fragments ring higher!
        const double uSize = clampd(rng.nextDouble01(), 0.05, 1.0);
        const float sRatio = clampf(static_cast<float>(0.06 * detPowD(uSize, -0.45)), 0.06f, 0.28f);

        const AcousticMaterial& mat = ((j & 1) == 0) ? matA : matB;
        const float fBase = (((j & 1) == 0) ? f0A : f0B) / sRatio;
        const float f0 = clampf(fBase * rng.range(0.88f, 1.14f), 180.0f, 14000.0f);
        const float f1 = clampf(f0 * mat.modeRatio(2) * rng.range(0.92f, 1.08f), 260.0f, 17500.0f);

        const float tau0 = clampf(0.018f / (0.15f + mat.internal_loss_eta * 18.0f) * sRatio * 4.5f, 0.006f, 0.14f);
        const float tau1 = tau0 * 0.55f;

        // Prefer idle MicroGrain slot before stealing an active grain (A042)
        int slot = -1;
        for (int s = 0; s < kMaxMicroGrains; ++s) {
            const int cand = (nextGrainSlot_ + s) % kMaxMicroGrains;
            if (!grains_[cand].active) {
                slot = cand;
                nextGrainSlot_ = (cand + 1) % kMaxMicroGrains;
                break;
            }
        }
        if (slot < 0) {
            slot = nextGrainSlot_ % kMaxMicroGrains;
            nextGrainSlot_ = (slot + 1) % kMaxMicroGrains;
            ++stats_.grainSteals;
        }
        MicroGrain& g = grains_[slot];

        g.active          = true;
        g.delaySamples    = static_cast<int>(detRoundI64(accumSec * static_cast<double>(kSampleRate)));
        g.remainingFrames = std::max(128, static_cast<int>(detRoundI64(static_cast<double>(tau0 * 4.5f) * kSampleRate)));

        const float w0 = kTwoPiF * f0 / static_cast<float>(kSampleRate);
        const float w1 = kTwoPiF * f1 / static_cast<float>(kSampleRate);
        const float d0 = detExpF(-1.0f / (tau0 * static_cast<float>(kSampleRate)));
        const float d1 = detExpF(-1.0f / (tau1 * static_cast<float>(kSampleRate)));

        const float ph0 = rng.nextFloat01() * kTwoPiF;
        const float ph1 = rng.nextFloat01() * kTwoPiF;
        g.c0    = detCosF(ph0);
        g.s0    = detSinF(ph0);
        g.cosD0 = detCosF(w0) * d0;
        g.sinD0 = detSinF(w0) * d0;
        g.c1    = detCosF(ph1);
        g.s1    = detSinF(ph1);
        g.cosD1 = detCosF(w1) * d1;
        g.sinD1 = detSinF(w1) * d1;

        const float energyAmp = clampf(0.18f * detSqrtF(sRatio / 0.14f) *
                                       static_cast<float>(detExpD(-accumSec * 2.4)), 0.03f, 0.34f);
        g.amp0 = energyAmp;
        g.amp1 = energyAmp * 0.62f;

        const float scatterPan = clampf(basePan + rng.range(-0.28f, 0.28f), 0.0f, kPiF * 0.5f);
        g.gainL      = detCosF(scatterPan) * distAtten;
        g.gainR      = detSinF(scatterPan) * distAtten;
        g.reverbSend = revSend;

        ++stats_.debrisGrainsSpawned;
    }
}

void AcousticEngine::renderMicroGrainsAdd(float* dryL, float* dryR,
                                          float* sendL, float* sendR,
                                          int frames) noexcept {
    for (int k = 0; k < kMaxMicroGrains; ++k) {
        MicroGrain& g = grains_[k];
        if (!g.active) continue;

        int i = 0;
        if (g.delaySamples > 0) {
            if (g.delaySamples >= frames) {
                g.delaySamples -= frames;
                continue;
            }
            i = g.delaySamples;
            g.delaySamples = 0;
        }

        const int endIdx = std::min(frames, i + g.remainingFrames);
        const float gL = g.gainL;
        const float gR = g.gainR;
        const float rs = g.reverbSend;

        float c0 = g.c0, s0 = g.s0;
        float c1 = g.c1, s1 = g.s1;
        const float cosD0 = g.cosD0, sinD0 = g.sinD0, amp0 = g.amp0;
        const float cosD1 = g.cosD1, sinD1 = g.sinD1, amp1 = g.amp1;

        for (int p = i; p < endIdx; ++p) {
            const float nc0 = c0 * cosD0 - s0 * sinD0;
            const float ns0 = s0 * cosD0 + c0 * sinD0;
            const float nc1 = c1 * cosD1 - s1 * sinD1;
            const float ns1 = s1 * cosD1 + c1 * sinD1;
            c0 = nc0; s0 = ns0;
            c1 = nc1; s1 = ns1;

            const float mono = nc0 * amp0 + nc1 * amp1;
            const float vL = mono * gL;
            const float vR = mono * gR;
            dryL[p]  += vL;
            dryR[p]  += vR;
            sendL[p] += vL * rs;
            sendR[p] += vR * rs;
        }

        g.c0 = c0; g.s0 = s0;
        g.c1 = c1; g.s1 = s1;
        g.remainingFrames -= (endIdx - i);
        if (g.remainingFrames <= 0) {
            g.active = false;
        }
    }
}

float AcousticEngine::detectTruePeak4x(float x, int ch) noexcept {
    float* h = tpHist_[ch];
    for (int k = kTpTaps - 1; k > 0; --k) h[k] = h[k - 1];
    h[0] = x;

    float peak = std::abs(x);
    for (int p = 1; p < 4; ++p) {
        const float* ker = tpKernel_[p];
        float acc = 0.0f;
        for (int k = 0; k < kTpTaps; ++k) acc += h[k] * ker[k];
        const float aa = std::abs(acc);
        if (aa > peak) peak = aa;
    }
    return peak;
}

void AcousticEngine::processLimiterBlock(float* ioL, float* ioR) noexcept {
    constexpr float kDcR          = 0.9987f; // ~10 Hz HPF @ 48 kHz
    constexpr float kReleaseCoeff = 1.0f / (0.085f * static_cast<float>(kSampleRate));
    constexpr float kAttackCoeff  = 1.0f / (0.0020f * static_cast<float>(kSampleRate));

    for (int i = 0; i < kBlock; ++i) {
        float xL = ioL[i];
        float xR = ioR[i];
        if (!isFiniteF(xL)) { xL = 0.0f; ++stats_.nonFiniteSamplesFixed; }
        if (!isFiniteF(xR)) { xR = 0.0f; ++stats_.nonFiniteSamplesFixed; }

        const float yL = xL - dcPrevIn_[0] + kDcR * dcPrevOut_[0];
        const float yR = xR - dcPrevIn_[1] + kDcR * dcPrevOut_[1];
        dcPrevIn_[0] = xL; dcPrevOut_[0] = yL;
        dcPrevIn_[1] = xR; dcPrevOut_[1] = yR;

        const float tpL = detectTruePeak4x(yL, 0);
        const float tpR = detectTruePeak4x(yR, 1);
        const float tp  = (tpL > tpR) ? tpL : tpR;
        const float neededGain = (tp > limCeilingLin_) ? (limCeilingLin_ / tp) : 1.0f;

        const int readIdx = limWrite_;
        const float delayedL = limDelayL_[readIdx];
        const float delayedR = limDelayR_[readIdx];

        limDelayL_[limWrite_] = yL;
        limDelayR_[limWrite_] = yR;
        limWrite_ = (limWrite_ + 1) % kLimiterLookahead;

        constexpr int kMask = kMonoDequeCap - 1;
        const uint64_t idxNow = limSampleCounter_++;
        while (limMonoTail_ != limMonoHead_ &&
               limMonoVal_[(limMonoTail_ - 1) & kMask] >= neededGain) {
            limMonoTail_ = (limMonoTail_ - 1) & kMask;
        }
        limMonoIdx_[limMonoTail_] = idxNow;
        limMonoVal_[limMonoTail_] = neededGain;
        limMonoTail_ = (limMonoTail_ + 1) & kMask;

        while (limMonoHead_ != limMonoTail_ &&
               idxNow >= static_cast<uint64_t>(kLimiterLookahead) &&
               limMonoIdx_[limMonoHead_] <= idxNow - static_cast<uint64_t>(kLimiterLookahead)) {
            limMonoHead_ = (limMonoHead_ + 1) & kMask;
        }

        const float minWinGain = (limMonoHead_ != limMonoTail_) ? limMonoVal_[limMonoHead_] : 1.0f;
        if (minWinGain < limEnv_) {
            limEnv_ = std::max(minWinGain, limEnv_ - (limEnv_ - minWinGain) * (kAttackCoeff * 18.0f + 0.08f));
            if (minWinGain < limEnv_) limEnv_ = minWinGain;
        } else {
            limEnv_ = std::min(1.0f, limEnv_ + (minWinGain - limEnv_) * kReleaseCoeff);
        }

        ioL[i] = clampf(delayedL * limEnv_, -limCeilingLin_, limCeilingLin_);
        ioR[i] = clampf(delayedR * limEnv_, -limCeilingLin_, limCeilingLin_);

        if (limEnv_ < minLimEnv_) {
            minLimEnv_ = limEnv_;
            stats_.minLimiterGainDb = static_cast<float>(linToDb(static_cast<double>(minLimEnv_)));
        }
    }
}

void AcousticEngine::renderBlock(float* outL, float* outR) noexcept {
    if (!outL || !outR) return;

    std::memset(blkDryL_,  0, sizeof(blkDryL_));
    std::memset(blkDryR_,  0, sizeof(blkDryR_));
    std::memset(blkSendL_, 0, sizeof(blkSendL_));
    std::memset(blkSendR_, 0, sizeof(blkSendR_));

    // 1. Render all active modal / continuous Stick-Slip voices (0 heap alloc, 0 trig in loop)
    for (int v = 0; v < kMaxModalVoices; ++v) {
        if (voices_[v].active) {
            if (voices_[v].continuous && blockCounter_ > voices_[v].lastTouchBlock + 8u) {
                voices_[v].slipTargetEnv = 0.0f;
            }
            voices_[v].renderBlockAdd(blkDryL_, blkDryR_, blkSendL_, blkSendR_, kBlock);
        }
    }

    // 2. Render zero-allocation debris MicroGrainPool[64]
    renderMicroGrainsAdd(blkDryL_, blkDryR_, blkSendL_, blkSendR_, kBlock);

    // 3. 24-Tap Image-Source Early Reflections + Dynamic Eyring-Sabine 8ch Hadamard FDN
    room_.processBlock(blkSendL_, blkSendR_, blkWetL_, blkWetR_, kBlock);

    // 4. Sum Dry + Wet
    const float dryG = masterGain_;
    const float wetG = masterGain_ * wetMix_;
    for (int i = 0; i < kBlock; ++i) {
        outL[i] = blkDryL_[i] * dryG + blkWetL_[i] * wetG;
        outR[i] = blkDryR_[i] * dryG + blkWetR_[i] * wetG;
    }

    // 5. DC Blocker + ITU-R BS.1770-4 4x True-Peak Lookahead Limiter (<= -1.5 dBTP)
    if (limiterEnabled_) {
        processLimiterBlock(outL, outR);
    }

    ++blockCounter_;
    ++stats_.blocksRendered;
}

AcousticEngineStats AcousticEngine::stats() const noexcept {
    AcousticEngineStats s = stats_;
    uint32_t nv = 0u, ng = 0u;
    for (const auto& v : voices_) if (v.active) ++nv;
    for (const auto& g : grains_) if (g.active) ++ng;
    s.activeModalVoices = nv;
    s.activeMicroGrains = ng;
    return s;
}

} // namespace ae::acoustics
