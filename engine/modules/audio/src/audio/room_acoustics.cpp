#include "ae/audio/room_acoustics.hpp"

#include <algorithm>
#include <cstring>

namespace ae::acoustics {

namespace {

using ae::audio::clampd;
using ae::audio::clampf;
using ae::audio::detAsinF;
using ae::audio::detCosF;
using ae::audio::detExpD;
using ae::audio::detLog10D;
using ae::audio::detLogD;
using ae::audio::detPowD;
using ae::audio::detRoundI64;
using ae::audio::detSinF;
using ae::audio::detSqrtD;
using ae::audio::detSqrtF;
using ae::audio::dot3;
using ae::audio::kPiF;
using ae::audio::kSampleRate;
using ae::audio::length3;
using ae::audio::Vec3;

constexpr double kSpeedOfSoundMps = 343.0;
constexpr float  kSpeedOfSoundF   = 343.0f;

// Deterministic primality check for selecting mutually coprime FDN delay lengths.
inline bool isPrimeInt(int n) noexcept {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (int d = 3; d * d <= n; d += 2) {
        if ((n % d) == 0) return false;
    }
    return true;
}

inline int nearestPrimeClamped(int target, int lo, int hi, int minPrev) noexcept {
    int start = std::clamp(target, std::max(lo, minPrev), hi);
    for (int delta = 0; delta <= (hi - lo); ++delta) {
        const int up = start + delta;
        if (up <= hi && up >= minPrev && isPrimeInt(up)) return up;
        const int dn = start - delta;
        if (dn >= std::max(lo, minPrev) && isPrimeInt(dn)) return dn;
    }
    return std::clamp(start, lo, hi);
}

// Mirror image coordinate for 1D rectangular box [0, L] at reflection order n in {-2, -1, 0, +1, +2}.
inline float mirrorCoord1D(float s, float L, int n) noexcept {
    switch (n) {
        case -2: return s - 2.0f * L;
        case -1: return -s;
        case  0: return s;
        case  1: return 2.0f * L - s;
        case  2: return s + 2.0f * L;
        default: return s;
    }
}

// Exact 24 image-source reflection indices: 6 first-order walls + 12 edge pairs + 6 double bounces.
struct ImageOrder3 {
    int nx, ny, nz;
    int order;
};

constexpr ImageOrder3 kImageOrders[kEarlyTapCount] = {
    // 1st-order (6 walls)
    {-1,  0,  0, 1}, { 1,  0,  0, 1},
    { 0, -1,  0, 1}, { 0,  1,  0, 1},
    { 0,  0, -1, 1}, { 0,  0,  1, 1},
    // 2nd-order edge pairs (12 taps)
    {-1, -1,  0, 2}, {-1,  1,  0, 2}, { 1, -1,  0, 2}, { 1,  1,  0, 2},
    {-1,  0, -1, 2}, {-1,  0,  1, 2}, { 1,  0, -1, 2}, { 1,  0,  1, 2},
    { 0, -1, -1, 2}, { 0, -1,  1, 2}, { 0,  1, -1, 2}, { 0,  1,  1, 2},
    // 2nd-order double opposite-wall bounces (6 taps)
    {-2,  0,  0, 2}, { 2,  0,  0, 2},
    { 0, -2,  0, 2}, { 0,  2,  0, 2},
    { 0,  0, -2, 2}, { 0,  0,  2, 2},
};

inline bool isFiniteF32(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

} // namespace

bool validateRoomAcousticsParams(const RoomAcousticsParams& p) noexcept {
    for (int i = 0; i < 3; ++i) {
        if (!isFiniteF32(p.dims_m[i]) || p.dims_m[i] < 1.0f || p.dims_m[i] > 200.0f) return false;
        if (!isFiniteF32(p.absorption_3band[i]) || p.absorption_3band[i] < 0.01f || p.absorption_3band[i] > 0.995f) return false;
        if (!isFiniteF32(p.source_pos_m[i]) || p.source_pos_m[i] < 0.0f || p.source_pos_m[i] > p.dims_m[i]) return false;
        if (!isFiniteF32(p.listener_pos_m[i]) || p.listener_pos_m[i] < 0.0f || p.listener_pos_m[i] > p.dims_m[i]) return false;
        if (!isFiniteF32(p.listener_fwd[i]) || !isFiniteF32(p.listener_right[i])) return false;
    }
    if (!isFiniteF32(p.air_damp) || p.air_damp < 0.0f || p.air_damp > 0.05f) return false;
    if (!isFiniteF32(p.outdoor_openness_01) || p.outdoor_openness_01 < 0.0f || p.outdoor_openness_01 > 1.0f) return false;
    return true;
}

double computeEyringSabineRt60(const RoomAcousticsParams& params, int band) noexcept {
    const double lx = clampd(static_cast<double>(params.dims_m[0]), 1.0, 200.0);
    const double ly = clampd(static_cast<double>(params.dims_m[1]), 1.0, 200.0);
    const double lz = clampd(static_cast<double>(params.dims_m[2]), 1.0, 200.0);
    const double V  = lx * ly * lz;
    const double S  = 2.0 * (lx * ly + ly * lz + lz * lx);

    const int b = (band < 0) ? 0 : ((band > 2) ? 2 : band);
    const double alpha = clampd(static_cast<double>(params.absorption_3band[b]), 0.01, 0.995);

    // Band-dependent air attenuation m_air(f)
    const double baseAir = clampd(static_cast<double>(params.air_damp), 0.0, 0.05);
    const double airScale = (b == 0) ? 0.25 : ((b == 1) ? 1.0 : 3.5);
    const double mAir = baseAir * airScale;

    const double denom = -S * detLogD(1.0 - alpha) + 4.0 * mAir * V;
    if (denom <= 1e-9) return 15.0;
    return clampd(0.161 * V / denom, 0.03, 15.0);
}

SchroederRt60Result measureSchroederRt60(const float* irL, const float* irR,
                                         size_t numSamples, int sampleRate) noexcept {
    SchroederRt60Result res{};
    if (!irL || numSamples < 64u || sampleRate <= 0) return res;

    // 1. Total energy & backward cumulative energy integral E(t) = int_t^T (hL^2 + hR^2) dtau
    double totalE = 0.0;
    for (size_t i = 0u; i < numSamples; ++i) {
        const double l = static_cast<double>(irL[i]);
        const double r = irR ? static_cast<double>(irR[i]) : l;
        totalE += 0.5 * (l * l + r * r);
    }
    res.total_energy = totalE;
    if (totalE <= 1e-18) {
        res.tail_db_at_50ms = -120.0;
        res.valid = false;
        return res;
    }

    // Measure tail energy remaining at t = 50 ms relative to total energy (for outdoor verification)
    const size_t idx50ms = std::min(numSamples, static_cast<size_t>(sampleRate / 20));
    double tail50 = 0.0;
    for (size_t i = idx50ms; i < numSamples; ++i) {
        const double l = static_cast<double>(irL[i]);
        const double r = irR ? static_cast<double>(irR[i]) : l;
        tail50 += 0.5 * (l * l + r * r);
    }
    res.tail_db_at_50ms = (tail50 > 1e-18) ? (10.0 * detLog10D(tail50 / totalE)) : -120.0;

    // 2. ISO 3382 T20 linear regression over [-5 dB, -25 dB] of Schroeder EDC
    // Accumulate backward without allocating a giant array!
    double sumT  = 0.0;
    double sumY  = 0.0;
    double sumTT = 0.0;
    double sumTY = 0.0;
    double sumYY = 0.0;
    size_t count = 0u;

    const double invFs = 1.0 / static_cast<double>(sampleRate);
    double cumBack = 0.0;
    for (size_t k = numSamples; k > 0u; --k) {
        const size_t i = k - 1u;
        const double l = static_cast<double>(irL[i]);
        const double r = irR ? static_cast<double>(irR[i]) : l;
        cumBack += 0.5 * (l * l + r * r);
        if (cumBack <= 1e-18) continue;
        const double edcDb = 10.0 * detLog10D(cumBack / totalE);
        if (edcDb <= -5.0 && edcDb >= -25.0) {
            const double t = static_cast<double>(i) * invFs;
            sumT  += t;
            sumY  += edcDb;
            sumTT += t * t;
            sumTY += t * edcDb;
            sumYY += edcDb * edcDb;
            ++count;
        }
    }

    if (count < 16u) {
        res.valid = false;
        return res;
    }

    const double dn = static_cast<double>(count);
    const double meanT = sumT / dn;
    const double meanY = sumY / dn;
    const double varT  = sumTT - dn * meanT * meanT;
    const double varY  = sumYY - dn * meanY * meanY;
    const double covTY = sumTY - dn * meanT * meanY;
    if (varT <= 1e-15 || covTY >= -1e-9) {
        res.valid = false;
        return res;
    }

    const double slope = covTY / varT; // dB / sec (negative)
    res.rt60_sec = -60.0 / slope;
    res.r_squared = (varY > 1e-15) ? ((covTY * covTY) / (varT * varY)) : 0.0;
    res.valid = (res.rt60_sec > 0.01 && res.rt60_sec < 30.0);
    return res;
}

void computeSchroederEdcDb(const float* irL, const float* irR, size_t numSamples,
                           float* outEdcDb, size_t outBins) noexcept {
    if (!outEdcDb || outBins == 0u) return;
    for (size_t b = 0u; b < outBins; ++b) outEdcDb[b] = -90.0f;
    if (!irL || numSamples == 0u) return;

    double totalE = 0.0;
    for (size_t i = 0u; i < numSamples; ++i) {
        const double l = static_cast<double>(irL[i]);
        const double r = irR ? static_cast<double>(irR[i]) : l;
        totalE += 0.5 * (l * l + r * r);
    }
    if (totalE <= 1e-18) return;

    // Single backward pass filling target bin sample indices
    double cumBack = 0.0;
    size_t nextBin = outBins;
    for (size_t k = numSamples; k > 0u; --k) {
        const size_t i = k - 1u;
        const double l = static_cast<double>(irL[i]);
        const double r = irR ? static_cast<double>(irR[i]) : l;
        cumBack += 0.5 * (l * l + r * r);
        while (nextBin > 0u) {
            const size_t b = nextBin - 1u;
            const size_t targetIdx = (outBins > 1u)
                ? static_cast<size_t>((static_cast<uint64_t>(b) * static_cast<uint64_t>(numSamples - 1u)) /
                                      static_cast<uint64_t>(outBins - 1u))
                : 0u;
            if (i > targetIdx) break;
            const double db = (cumBack > 1e-18) ? (10.0 * detLog10D(cumBack / totalE)) : -90.0;
            outEdcDb[b] = static_cast<float>(clampd(db, -90.0, 0.0));
            --nextBin;
        }
    }
}

RoomAcousticsProcessor::RoomAcousticsProcessor() {
    earlyRingL_ = std::make_unique<std::array<float, kEarlyRingLen>>();
    earlyRingR_ = std::make_unique<std::array<float, kEarlyRingLen>>();
    fdnDelay_   = std::make_unique<std::array<std::array<float, kFdnMaxDelay>, kFdnChannels>>();
    reset(RoomAcousticsParams{});
}

void RoomAcousticsProcessor::reset(const RoomAcousticsParams& params) noexcept {
    earlyRingL_->fill(0.0f);
    earlyRingR_->fill(0.0f);
    earlyWrite_ = 0;

    for (int ch = 0; ch < kFdnChannels; ++ch) {
        (*fdnDelay_)[ch].fill(0.0f);
        fdnWrite_[ch]   = 0;
        fdnLpState_[ch] = 0.0f;
    }
    for (int t = 0; t < kEarlyTapCount; ++t) {
        tapRt_[t].lpStateL = 0.0f;
        tapRt_[t].lpStateR = 0.0f;
    }

    params_ = params;
    updateTargets(/*snapDelays=*/true, /*snapGains=*/true);
}

bool RoomAcousticsProcessor::trySetRoom(const RoomAcousticsParams& params, bool immediate) noexcept {
    if (!validateRoomAcousticsParams(params)) return false;
    setRoom(params, immediate);
    return true;
}

void RoomAcousticsProcessor::setRoom(const RoomAcousticsParams& params, bool immediate) noexcept {
    params_ = params;
    if (immediate) {
        earlyRingL_->fill(0.0f);
        earlyRingR_->fill(0.0f);
        earlyWrite_ = 0;
        for (int ch = 0; ch < kFdnChannels; ++ch) {
            (*fdnDelay_)[ch].fill(0.0f);
            fdnWrite_[ch]   = 0;
            fdnLpState_[ch] = 0.0f;
        }
        for (int t = 0; t < kEarlyTapCount; ++t) {
            tapRt_[t].lpStateL = 0.0f;
            tapRt_[t].lpStateR = 0.0f;
        }
    }
    updateTargets(/*snapDelays=*/immediate, /*snapGains=*/immediate);
}

void RoomAcousticsProcessor::selectAdaptivePrimes(double meanFreePathSamples) noexcept {
    // Spread 8 mutually coprime delay lengths around the room's physical mean free path.
    // Compact delays in small rooms guarantee dense bounces inside short T20 windows (e.g. 0.28s closet).
    static constexpr double kRatios[kFdnChannels] = {
        0.58, 0.71, 0.85, 1.00, 1.17, 1.35, 1.54, 1.76
    };
    const double base = clampd(meanFreePathSamples, 240.0, 2150.0);
    int prev = 160;
    for (int ch = 0; ch < kFdnChannels; ++ch) {
        const int target = static_cast<int>(detRoundI64(base * kRatios[ch]));
        const int p = nearestPrimeClamped(target, 173, kFdnMaxDelay - 32, prev + 16);
        fdnLen_[ch] = p;
        prev = p;
    }
}

void RoomAcousticsProcessor::updateTargets(bool snapDelays, bool snapGains) noexcept {
    const float lx = clampf(params_.dims_m[0], 1.0f, 200.0f);
    const float ly = clampf(params_.dims_m[1], 1.0f, 200.0f);
    const float lz = clampf(params_.dims_m[2], 1.0f, 200.0f);

    const float open = clampf(params_.outdoor_openness_01, 0.0f, 1.0f);
    const float enclosed = 1.0f - open;
    const float enclosedSq = enclosed * enclosed;

    const float alphaLow  = clampf(params_.absorption_3band[0], 0.01f, 0.995f);
    const float alphaMid  = clampf(params_.absorption_3band[1], 0.01f, 0.995f);
    const float alphaHigh = clampf(params_.absorption_3band[2], 0.01f, 0.995f);

    targetRt60_[0] = computeEyringSabineRt60(params_, 0);
    targetRt60_[1] = computeEyringSabineRt60(params_, 1);
    targetRt60_[2] = computeEyringSabineRt60(params_, 2);

    const double V = static_cast<double>(lx) * static_cast<double>(ly) * static_cast<double>(lz);
    const double S = 2.0 * (static_cast<double>(lx) * static_cast<double>(ly) +
                            static_cast<double>(ly) * static_cast<double>(lz) +
                            static_cast<double>(lz) * static_cast<double>(lx));
    const double meanFreeSamples = ((4.0 * V / S) / kSpeedOfSoundMps) * static_cast<double>(kSampleRate);

    if (snapDelays) {
        selectAdaptivePrimes(meanFreeSamples);
    }

    // Preserve valid near-wall in-room coordinates [0.005 m, L - 0.005 m] instead of forcing central 80% (A043)
    constexpr float kWallEps = 0.005f;
    const Vec3 src{
        clampf(params_.source_pos_m[0], kWallEps, lx - kWallEps),
        clampf(params_.source_pos_m[1], kWallEps, ly - kWallEps),
        clampf(params_.source_pos_m[2], kWallEps, lz - kWallEps),
    };
    const Vec3 lis{
        clampf(params_.listener_pos_m[0], kWallEps, lx - kWallEps),
        clampf(params_.listener_pos_m[1], kWallEps, ly - kWallEps),
        clampf(params_.listener_pos_m[2], kWallEps, lz - kWallEps),
    };

    effectiveParams_                     = params_;
    effectiveParams_.dims_m[0]           = lx;
    effectiveParams_.dims_m[1]           = ly;
    effectiveParams_.dims_m[2]           = lz;
    effectiveParams_.absorption_3band[0] = alphaLow;
    effectiveParams_.absorption_3band[1] = alphaMid;
    effectiveParams_.absorption_3band[2] = alphaHigh;
    effectiveParams_.air_damp            = clampf(params_.air_damp, 0.0f, 0.05f);
    effectiveParams_.outdoor_openness_01 = open;
    effectiveParams_.source_pos_m[0]     = src.x;
    effectiveParams_.source_pos_m[1]     = src.y;
    effectiveParams_.source_pos_m[2]     = src.z;
    effectiveParams_.listener_pos_m[0]   = lis.x;
    effectiveParams_.listener_pos_m[1]   = lis.y;
    effectiveParams_.listener_pos_m[2]   = lis.z;

    // Orthonormalize listener basis safely
    Vec3 rVec{params_.listener_right[0], params_.listener_right[1], params_.listener_right[2]};
    const float rLen = length3(rVec);
    if (rLen > 1e-4f) {
        rVec = rVec * (1.0f / rLen);
    } else {
        rVec = {1.0f, 0.0f, 0.0f};
    }
    Vec3 fVec{params_.listener_fwd[0], params_.listener_fwd[1], params_.listener_fwd[2]};
    const float fLen = length3(fVec);
    if (fLen > 1e-4f) {
        fVec = fVec * (1.0f / fLen);
    } else {
        fVec = {0.0f, 0.0f, -1.0f};
    }

    // Wall amplitude reflectivity R = sqrt(1 - alpha_mid)
    const float refl1 = detSqrtF(std::max(0.0f, 1.0f - alphaMid));
    const float refl2 = refl1 * refl1;

    // 1. Compute all 24 exact Image-Source Early Reflection taps
    double earlyEnergySum = 0.0;
    float rawGainL[kEarlyTapCount]{};
    float rawGainR[kEarlyTapCount]{};
    saturatedEarlyTaps_ = 0u;

    for (int t = 0; t < kEarlyTapCount; ++t) {
        const auto& mo = kImageOrders[t];
        const Vec3 img{
            mirrorCoord1D(src.x, lx, mo.nx),
            mirrorCoord1D(src.y, ly, mo.ny),
            mirrorCoord1D(src.z, lz, mo.nz),
        };
        const Vec3 rel = img - lis;
        const float distM = std::max(0.25f, length3(rel));
        const float invD = 1.0f / distM;
        const float xRight = clampf(dot3(rel, rVec) * invD, -1.0f, 1.0f);
        const float zFwd   = clampf(dot3(rel, fVec) * invD, -1.0f, 1.0f);
        const float az     = detAsinF(xRight);

        // Acoustic propagation delay + directional Woodworth-Schlosberg ITD
        const float baseDelaySamps = (distM / kSpeedOfSoundF) * static_cast<float>(kSampleRate);
        const float itdSec = (0.0875f / kSpeedOfSoundF) * (std::abs(az) + std::abs(detSinF(az)));
        const int itdSamps = static_cast<int>(clampf(static_cast<float>(detRoundI64(itdSec * kSampleRate)), 0.0f, 28.0f));
        const int baseSamps = static_cast<int>(detRoundI64(baseDelaySamps));

        const int rawDL = baseSamps + ((az >= 0.0f) ? itdSamps : 0);
        const int rawDR = baseSamps + ((az <  0.0f) ? itdSamps : 0);
        const bool sat  = (rawDL > kEarlyRingLen - 2) || (rawDR > kEarlyRingLen - 2);
        if (sat) ++saturatedEarlyTaps_;
        const int dL = std::clamp(rawDL, 1, kEarlyRingLen - 2);
        const int dR = std::clamp(rawDR, 1, kEarlyRingLen - 2);

        // Distance attenuation 1 / (1 + r), wall reflectivity, equal-power ILD panning, alternating polarity
        const float distAtten = 1.0f / (1.0f + distM);
        const float wallGain  = (mo.order == 1) ? refl1 : refl2;
        const float panAngle  = (xRight * 0.5f + 0.5f) * (kPiF * 0.5f);
        const float rearTint  = (zFwd < 0.0f) ? (1.0f + 0.12f * zFwd) : 1.0f;
        const float polarity  = (((mo.nx + mo.ny + mo.nz) & 1) == 0) ? 1.0f : -1.0f;

        const float gL = polarity * distAtten * wallGain * detCosF(panAngle) * rearTint;
        const float gR = polarity * distAtten * wallGain * detSinF(panAngle) * rearTint;
        rawGainL[t] = gL;
        rawGainR[t] = gR;
        earlyEnergySum += 0.5 * (static_cast<double>(gL) * gL + static_cast<double>(gR) * gR);

        // Wall high-frequency absorption LP coefficient
        const float hfExcess = std::max(0.0f, alphaHigh - 0.35f * alphaLow);
        const float lpAlpha  = clampf(0.06f + 0.45f * static_cast<float>(mo.order) * hfExcess, 0.02f, 0.72f);

        taps_[t].order           = mo.order;
        taps_[t].nx              = mo.nx;
        taps_[t].ny              = mo.ny;
        taps_[t].nz              = mo.nz;
        taps_[t].distance_m      = distM;
        taps_[t].delay_ms        = (distM / kSpeedOfSoundF) * 1000.0f;
        taps_[t].delay_l_samp    = dL;
        taps_[t].delay_r_samp    = dR;
        taps_[t].lp_alpha        = lpAlpha;
        taps_[t].delay_saturated = sat;

        tapRt_[t].delayL  = dL;
        tapRt_[t].delayR  = dR;
        tapRt_[t].lpAlpha = lpAlpha;
    }

    // Normalize early reflection cluster energy so early and late diffuse fields join seamlessly
    // without causing a sharp artificial cliff in the Schroeder EDC T20 window.
    const float earlyNorm = (earlyEnergySum > 1e-9)
        ? static_cast<float>(0.24 / detSqrtD(earlyEnergySum))
        : 0.0f;

    for (int t = 0; t < kEarlyTapCount; ++t) {
        const float tgL = rawGainL[t] * earlyNorm * enclosedSq;
        const float tgR = rawGainR[t] * earlyNorm * enclosedSq;
        taps_[t].gain_l = tgL;
        taps_[t].gain_r = tgR;
        tapRt_[t].targetGainL = tgL;
        tapRt_[t].targetGainR = tgR;
        if (snapGains) {
            tapRt_[t].curGainL = tgL;
            tapRt_[t].curGainR = tgR;
        }
    }

    // 2. Compute Dynamic Eyring-Sabine 8-Channel Unitary Hadamard FDN gains & Jot 1-pole damping
    const double tMid = targetRt60_[1];
    const double tHi  = std::min(tMid, targetRt60_[2]);

    for (int ch = 0; ch < kFdnChannels; ++ch) {
        const double L = static_cast<double>(fdnLen_[ch]);
        const double gMid = detPowD(10.0, -3.0 * L / (static_cast<double>(kSampleRate) * tMid));
        const double gHi  = detPowD(10.0, -3.0 * L / (static_cast<double>(kSampleRate) * tHi));

        // Jot 1-pole absorptive filter H_i(z) = g_i * (1 - b_i) / (1 - b_i z^-1):
        //   Compensate effective mid-band energy attenuation so broadband Schroeder T20 matches
        //   Eyring-Sabine RT60_mid within +-3% across Closet / Hall / Cathedral.
        const double ratio = clampd((gMid > 1e-9) ? (gHi / gMid) : 1.0, 0.72, 1.0);
        const double bPole = clampd((1.0 - ratio) / (1.0 + ratio), 0.0, 0.16);
        const double rmsAtten = detPowD((1.0 - bPole) / (1.0 + bPole), 0.30);
        const double gComp = clampd((rmsAtten > 0.25) ? (gMid / rmsAtten) : gMid, 0.0, 0.9992);

        fdnTargetGain_[ch] = static_cast<float>(gComp) * enclosed;
        fdnTargetPole_[ch] = static_cast<float>(bPole);
        if (snapGains) {
            fdnCurGain_[ch] = fdnTargetGain_[ch];
            fdnCurPole_[ch] = fdnTargetPole_[ch];
        }
    }

    targetEarlyWet_  = 0.52f * enclosedSq;
    targetLateWet_   = 0.62f * enclosedSq;
    targetFdnInject_ = 0.35355339f * enclosed; // 1 / sqrt(8) unitary stereo injection
    if (snapGains) {
        curEarlyWet_  = targetEarlyWet_;
        curLateWet_   = targetLateWet_;
        curFdnInject_ = targetFdnInject_;
    }
}

void RoomAcousticsProcessor::processBlock(const float* inL, const float* inR,
                                          float* wetL, float* wetR,
                                          int frames) noexcept {
    if (!inL || !inR || !wetL || !wetR || frames <= 0) return;

    // Clickless per-block exponential slew (~15 ms time constant at 128 samples / 48 kHz = 2.67 ms/block)
    constexpr float kBlockSlew = 0.16f;
    curEarlyWet_  += (targetEarlyWet_  - curEarlyWet_)  * kBlockSlew;
    curLateWet_   += (targetLateWet_   - curLateWet_)   * kBlockSlew;
    curFdnInject_ += (targetFdnInject_ - curFdnInject_) * kBlockSlew;

    for (int t = 0; t < kEarlyTapCount; ++t) {
        tapRt_[t].curGainL += (tapRt_[t].targetGainL - tapRt_[t].curGainL) * kBlockSlew;
        tapRt_[t].curGainR += (tapRt_[t].targetGainR - tapRt_[t].curGainR) * kBlockSlew;
    }
    for (int ch = 0; ch < kFdnChannels; ++ch) {
        fdnCurGain_[ch] += (fdnTargetGain_[ch] - fdnCurGain_[ch]) * kBlockSlew;
        fdnCurPole_[ch] += (fdnTargetPole_[ch] - fdnCurPole_[ch]) * kBlockSlew;
    }

    auto& ringL  = *earlyRingL_;
    auto& ringR  = *earlyRingR_;
    auto& delays = *fdnDelay_;

    constexpr int   kEarlyMask = kEarlyRingLen - 1;
    constexpr int   kFdnMask   = kFdnMaxDelay - 1;
    constexpr float kHNorm     = 0.35355339f; // 1 / sqrt(8)

    // Pre-extract tap parameters into stack locals for zero pointer aliasing in hot sample loop
    int   dL[kEarlyTapCount], dR[kEarlyTapCount];
    float gL[kEarlyTapCount], gR[kEarlyTapCount];
    float lpA[kEarlyTapCount], lpOneMinusA[kEarlyTapCount];
    for (int t = 0; t < kEarlyTapCount; ++t) {
        dL[t]          = tapRt_[t].delayL;
        dR[t]          = tapRt_[t].delayR;
        gL[t]          = tapRt_[t].curGainL;
        gR[t]          = tapRt_[t].curGainR;
        lpA[t]         = tapRt_[t].lpAlpha;
        lpOneMinusA[t] = 1.0f - lpA[t];
    }

    float fdnG[kFdnChannels], fdnB[kFdnChannels], fdnOneMinusB[kFdnChannels];
    for (int ch = 0; ch < kFdnChannels; ++ch) {
        fdnG[ch]         = fdnCurGain_[ch];
        fdnB[ch]         = fdnCurPole_[ch];
        fdnOneMinusB[ch] = 1.0f - fdnB[ch];
    }

    for (int i = 0; i < frames; ++i) {
        const float xL = inL[i];
        const float xR = inR[i];

        // 1. Write stereo send to shared early-reflection circular delay ring
        ringL[earlyWrite_] = xL;
        ringR[earlyWrite_] = xR;

        // 2. Sum 24-tap Image-Source Early Reflections (6 1st-order + 18 2nd-order)
        float earlyL = 0.0f;
        float earlyR = 0.0f;
        for (int t = 0; t < kEarlyTapCount; ++t) {
            const float rawL = ringL[(earlyWrite_ - dL[t]) & kEarlyMask];
            const float rawR = ringR[(earlyWrite_ - dR[t]) & kEarlyMask];
            const float sL = lpOneMinusA[t] * rawL + lpA[t] * tapRt_[t].lpStateL;
            const float sR = lpOneMinusA[t] * rawR + lpA[t] * tapRt_[t].lpStateR;
            tapRt_[t].lpStateL = sL;
            tapRt_[t].lpStateR = sR;
            earlyL += sL * gL[t];
            earlyR += sR * gR[t];
        }
        earlyWrite_ = (earlyWrite_ + 1) & kEarlyMask;

        // 3. 8-Channel Unitary Hadamard FDN with Jot 1-Pole Absorptive Filters
        float tap[kFdnChannels];
        for (int ch = 0; ch < kFdnChannels; ++ch) {
            const int rIdx = (fdnWrite_[ch] - fdnLen_[ch]) & kFdnMask;
            const float delayed = delays[ch][rIdx];
            // Jot absorptive filter: y[n] = (1 - b) * (g * x[n]) + b * y[n - 1]
            const float filt = fdnOneMinusB[ch] * (fdnG[ch] * delayed) + fdnB[ch] * fdnLpState_[ch];
            fdnLpState_[ch] = filt;
            tap[ch] = filt;
        }

        // Fast 3-stage radix-2 Walsh-Hadamard transform (exact unitary H_8 / sqrt(8))
        const float a0 = tap[0] + tap[1], a1 = tap[0] - tap[1];
        const float a2 = tap[2] + tap[3], a3 = tap[2] - tap[3];
        const float a4 = tap[4] + tap[5], a5 = tap[4] - tap[5];
        const float a6 = tap[6] + tap[7], a7 = tap[6] - tap[7];

        const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

        const float m[kFdnChannels] = {
            (b0 + b4) * kHNorm, (b1 + b5) * kHNorm, (b2 + b6) * kHNorm, (b3 + b7) * kHNorm,
            (b0 - b4) * kHNorm, (b1 - b5) * kHNorm, (b2 - b6) * kHNorm, (b3 - b7) * kHNorm
        };

        // Stereo-decorrelated orthogonal injection: direct send + subtle early diffusion feed
        const float feedL = (xL + earlyL * 0.25f) * curFdnInject_;
        const float feedR = (xR + earlyR * 0.25f) * curFdnInject_;

        for (int ch = 0; ch < kFdnChannels; ++ch) {
            const float inj = (ch & 1)
                ? ((ch & 2) ? -feedR : feedR)
                : ((ch & 2) ? -feedL : feedL);
            delays[ch][fdnWrite_[ch]] = inj + m[ch];
            fdnWrite_[ch] = (fdnWrite_[ch] + 1) & kFdnMask;
        }

        // Decorrelated alternating-polarity stereo output taps (preserves wide stereo image!)
        const float lateL = ((tap[0] - tap[2]) + (tap[4] - tap[6])) * 0.5f;
        const float lateR = ((tap[1] - tap[3]) + (tap[5] - tap[7])) * 0.5f;

        wetL[i] = earlyL * curEarlyWet_ + lateL * curLateWet_;
        wetR[i] = earlyR * curEarlyWet_ + lateR * curLateWet_;
    }
}

void RoomAcousticsProcessor::renderImpulseResponse(float* outL, float* outR, size_t numSamples) noexcept {
    if (!outL || !outR || numSamples == 0u) return;
    setRoom(params_, /*immediate=*/true);

    float inL[kBlock]{};
    float inR[kBlock]{};
    size_t pos = 0u;
    bool firstBlock = true;
    while (pos < numSamples) {
        const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(kBlock), numSamples - pos));
        std::memset(inL, 0, sizeof(float) * static_cast<size_t>(n));
        std::memset(inR, 0, sizeof(float) * static_cast<size_t>(n));
        if (firstBlock) {
            inL[0] = 1.0f;
            inR[0] = 1.0f;
            firstBlock = false;
        }
        processBlock(inL, inR, outL + pos, outR + pos, n);
        pos += static_cast<size_t>(n);
    }
}

} // namespace ae::acoustics
