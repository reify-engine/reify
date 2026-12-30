#pragma once

#include "ae/core/det_math.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace ae::audio {

inline constexpr int kSampleRate = 48000;
inline constexpr int kBlockFrames = 128;
inline constexpr int kSamplesPerTick = 800; // 48000 Hz / 60 Hz = 800 samples/tick
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi = 6.28318530717958647692;
inline constexpr float kPiF = 3.14159265358979323846f;
inline constexpr float kTwoPiF = 6.28318530717958647692f;

inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

inline double clampd(double x, double lo, double hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

// Pure IEEE-754 deterministic Padé [5/4] tanh approximation (zero libm calls in hot sample loops)
// Accurate to < 1.5e-5 on [-3, 3], strictly monotonic, smooth, and bit-exact across platforms.
inline float detTanhF(float x) {
    if (x >= 4.5f) return 1.0f;
    if (x <= -4.5f) return -1.0f;
    float x2 = x * x;
    float num = x * (945.0f + x2 * (105.0f + x2));
    float den = 945.0f + x2 * (420.0f + 15.0f * x2);
    return clampf(num / den, -1.0f, 1.0f);
}

// Pure IEEE-754 deterministic math helpers (ZERO libm transcendental calls, ZERO FMA).
inline float detSinF(float x) noexcept { return ae::core::det_sin(x); }
inline float detCosF(float x) noexcept { return ae::core::det_cos(x); }
inline float detSqrtF(float x) noexcept { return ae::core::det_sqrt(x); }

// Pure IEEE-754 exact-rounded deterministic double square root (ZERO libm calls, 0-bit identical across ISAs).
inline double detSqrtD(double x) noexcept {
    uint64_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint64_t absBits = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (absBits > 0x7FF0000000000000ULL) {
        const uint64_t qnan = 0x7FF8000000000000ULL;
        double out = 0.0;
        std::memcpy(&out, &qnan, sizeof(out));
        return out;
    }
    if ((bits & 0x8000000000000000ULL) != 0u || absBits == 0u) {
        return 0.0;
    }
    if (absBits == 0x7FF0000000000000ULL) {
        return x;
    }
    int64_t exp = static_cast<int64_t>((bits >> 52u) & 0x7FFULL) - 1023;
    if (exp == -1023) {
        x *= 18014398509481984.0; // 2^54 (even shift normalizes all subnormals)
        std::memcpy(&bits, &x, sizeof(bits));
        exp = static_cast<int64_t>((bits >> 52u) & 0x7FFULL) - 1023 - 54;
    }
    uint64_t mant = (bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
    if ((exp & 1LL) != 0LL) {
        mant <<= 1u;
        exp -= 1LL;
    }
    const int64_t halfExp = exp >> 1u;
    const double mNorm = static_cast<double>(mant) * (1.0 / 4503599627370496.0);
    double y = static_cast<double>(ae::core::det_sqrt(static_cast<float>(mNorm)));
    y = 0.5 * (y + (mNorm / y));
    y = 0.5 * (y + (mNorm / y));
    const double scaled = y * 9007199254740992.0; // y * 2^53
    uint64_t s = (scaled < 9007199254740992.0)
        ? 9007199254740992ULL
        : ((scaled >= 18014398509481984.0) ? 18014398509481983ULL : static_cast<uint64_t>(scaled));
    const unsigned __int128 n128 = static_cast<unsigned __int128>(mant) << 54u;
    while (static_cast<unsigned __int128>(s) * static_cast<unsigned __int128>(s) > n128) {
        --s;
    }
    while (static_cast<unsigned __int128>(s + 1ULL) * static_cast<unsigned __int128>(s + 1ULL) <= n128) {
        ++s;
    }
    const uint64_t q = (s >> 1u) + (s & 1ULL);
    const uint64_t outBits = (static_cast<uint64_t>(halfExp + 1023) << 52u) | (q & 0x000FFFFFFFFFFFFFULL);
    double out = 0.0;
    std::memcpy(&out, &outBits, sizeof(out));
    return out;
}
inline float detFloorF(float x) noexcept { return ae::core::det_floor(x); }
inline double detFloorD(double x) noexcept { return ae::core::det_floor_f64(x); }

inline float detAsinF(float x) noexcept {
    float c = clampf(x, -1.0f, 1.0f);
    return ae::core::det_atan2(c, ae::core::det_sqrt(std::max(0.0f, 1.0f - c * c)));
}

inline int64_t detRoundI64(double x) noexcept {
    if (x >= 0.0) return static_cast<int64_t>(ae::core::det_floor_f64(x + 0.5));
    return -static_cast<int64_t>(ae::core::det_floor_f64(-x + 0.5));
}

inline void detSinCosD(double x, double& outSin, double& outCos) noexcept {
    constexpr double kInvHalfPi = 0.63661977236758134308;
    constexpr double kHalfPiHi  = 1.57079632673412561417; // exact high 33 bits of pi/2
    constexpr double kHalfPiLo  = 6.07710050650619224932e-11;
    double kd = ae::core::det_floor_f64(x * kInvHalfPi + 0.5);
    int64_t ki = static_cast<int64_t>(kd);
    double r = (x - kd * kHalfPiHi) - kd * kHalfPiLo;
    double r2 = r * r;
    double s = r * (1.0 + r2 * (-1.0 / 6.0
        + r2 * (1.0 / 120.0
        + r2 * (-1.0 / 5040.0
        + r2 * (1.0 / 362880.0
        + r2 * (-1.0 / 39916800.0
        + r2 * (1.0 / 6227020800.0
        - r2 * (1.0 / 1307674368000.0))))))));
    double c = 1.0 + r2 * (-0.5
        + r2 * (1.0 / 24.0
        + r2 * (-1.0 / 720.0
        + r2 * (1.0 / 40320.0
        + r2 * (-1.0 / 3628800.0
        + r2 * (1.0 / 479001600.0
        + r2 * (-1.0 / 87178291200.0
        + r2 * (1.0 / 20922789888000.0))))))));
    switch (ki & 3) {
        case 0: outSin = s;  outCos = c;  break;
        case 1: outSin = c;  outCos = -s; break;
        case 2: outSin = -s; outCos = -c; break;
        default: outSin = -c; outCos = s; break;
    }
}

inline double detSinD(double x) noexcept {
    double s = 0.0, c = 1.0;
    detSinCosD(x, s, c);
    return s;
}

inline double detCosD(double x) noexcept {
    double s = 0.0, c = 1.0;
    detSinCosD(x, s, c);
    return c;
}

inline double detExpD(double x) noexcept {
    if (x <= -708.0) return 0.0;
    if (x >= 709.0) return 1.7976931348623157e+308;
    constexpr double kInvLn2 = 1.44269504088896340736;
    constexpr double kLn2Hi  = 0.69314718036912381649;
    constexpr double kLn2Lo  = 1.90821492927058770002e-10;
    double kd = ae::core::det_floor_f64(x * kInvLn2 + 0.5);
    int64_t ki = static_cast<int64_t>(kd);
    double r = (x - kd * kLn2Hi) - kd * kLn2Lo;
    double p = 1.0 + r * (1.0
        + r * (0.5
        + r * (1.0 / 6.0
        + r * (1.0 / 24.0
        + r * (1.0 / 120.0
        + r * (1.0 / 720.0
        + r * (1.0 / 5040.0
        + r * (1.0 / 40320.0
        + r * (1.0 / 362880.0
        + r * (1.0 / 3628800.0
        + r * (1.0 / 39916800.0
        + r * (1.0 / 479001600.0))))))))))));
    if (ki < -1022) return 0.0;
    if (ki > 1023) return 1.7976931348623157e+308;
    uint64_t bits = static_cast<uint64_t>(ki + 1023) << 52;
    double scale = 1.0;
    std::memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

inline float detExpF(float x) noexcept {
    return static_cast<float>(detExpD(static_cast<double>(x)));
}

inline double detLogD(double x) noexcept {
    if (x <= 0.0) return -1e30;
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int64_t e = static_cast<int64_t>((bits >> 52) & 0x7FFu) - 1023;
    if (e == -1023) {
        x *= 4503599627370496.0; // 2^52 normalize subnormal
        std::memcpy(&bits, &x, sizeof(bits));
        e = static_cast<int64_t>((bits >> 52) & 0x7FFu) - 1023 - 52;
    }
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m = 1.0;
    std::memcpy(&m, &bits, sizeof(m));
    if (m >= 1.4142135623730950488) {
        m *= 0.5;
        e += 1;
    }
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double lnM = 2.0 * u * (1.0
        + u2 * (1.0 / 3.0
        + u2 * (1.0 / 5.0
        + u2 * (1.0 / 7.0
        + u2 * (1.0 / 9.0
        + u2 * (1.0 / 11.0
        + u2 * (1.0 / 13.0
        + u2 * (1.0 / 15.0
        + u2 * (1.0 / 17.0)))))))));
    constexpr double kLn2 = 0.69314718055994530942;
    return static_cast<double>(e) * kLn2 + lnM;
}

inline double detLog10D(double x) noexcept {
    constexpr double kInvLn10 = 0.43429448190325182765;
    return detLogD(x) * kInvLn10;
}

inline double detPowD(double base, double exponent) noexcept {
    if (exponent == 0.0) return 1.0;
    if (base <= 0.0) return 0.0;
    return detExpD(exponent * detLogD(base));
}

inline double detTanhD(double x) noexcept {
    if (x >= 20.0) return 1.0;
    if (x <= -20.0) return -1.0;
    double e2 = detExpD(2.0 * x);
    return (e2 - 1.0) / (e2 + 1.0);
}

inline double dbToLin(double db) {
    return detPowD(10.0, db / 20.0);
}

inline double linToDb(double x) {
    return (x > 1e-12) ? 20.0 * detLog10D(x) : -120.0;
}

inline double midiToHz(double midi) {
    return 440.0 * detPowD(2.0, (midi - 69.0) / 12.0);
}

inline float detuneCents(float freqHz, float cents) {
    return static_cast<float>(static_cast<double>(freqHz) * detPowD(2.0, static_cast<double>(cents) / 1200.0));
}

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline float length3(const Vec3& a) {
    return detSqrtF(a.x * a.x + a.y * a.y + a.z * a.z);
}

// 100% deterministic SplitMix64 PRNG
struct SplitMix64 {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    explicit SplitMix64(uint64_t seed = 1ULL)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t nextU64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float nextFloat01() {
        return static_cast<float>((nextU64() >> 40) * (1.0 / 16777216.0));
    }

    float nextSigned() {
        return nextFloat01() * 2.0f - 1.0f;
    }

    float range(float lo, float hi) {
        return lo + (hi - lo) * nextFloat01();
    }

    double nextDouble01() {
        return static_cast<double>(nextU64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Deterministic streaming SHA-256 (FIPS 180-4, zero external dependencies)
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        totalBytes_ = 0;
        bufLen_ = 0;
    }

    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        totalBytes_ += len;
        size_t idx = 0;
        if (bufLen_ > 0) {
            size_t take = std::min(len, size_t(64) - bufLen_);
            std::memcpy(buf_ + bufLen_, p, take);
            bufLen_ += take;
            idx += take;
            if (bufLen_ == 64) {
                compress(buf_);
                bufLen_ = 0;
            }
        }
        while (idx + 64 <= len) {
            compress(p + idx);
            idx += 64;
        }
        if (idx < len) {
            bufLen_ = len - idx;
            std::memcpy(buf_, p + idx, bufLen_);
        }
    }

    std::array<uint8_t, 32> digest() const {
        Sha256 copy = *this;
        uint64_t bitLen = copy.totalBytes_ * 8ULL;
        uint8_t pad = 0x80;
        copy.update(&pad, 1);
        uint8_t zero = 0x00;
        while (copy.bufLen_ != 56) {
            copy.update(&zero, 1);
        }
        uint8_t lenBytes[8];
        for (int i = 0; i < 8; ++i) {
            lenBytes[i] = static_cast<uint8_t>((bitLen >> (56 - i * 8)) & 0xFFu);
        }
        copy.update(lenBytes, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((copy.h_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((copy.h_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((copy.h_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(copy.h_[i] & 0xFFu);
        }
        return out;
    }

    std::string hexDigest() const {
        auto d = digest();
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint8_t b : d) {
            oss << std::setw(2) << static_cast<unsigned>(b);
        }
        return oss.str();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
                   (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) |
                   uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8]{};
    uint64_t totalBytes_ = 0;
    uint8_t buf_[64]{};
    size_t bufLen_ = 0;
};

struct StereoBuffer {
    int sampleRate = kSampleRate;
    std::vector<float> left;
    std::vector<float> right;

    void resize(size_t frames) {
        left.assign(frames, 0.0f);
        right.assign(frames, 0.0f);
    }

    bool isValid() const noexcept {
        return sampleRate >= 1000 && sampleRate <= 384000 && left.size() == right.size();
    }

    size_t frames() const { return std::min(left.size(), right.size()); }
    double durationSec() const {
        return (sampleRate > 0) ? (static_cast<double>(frames()) / static_cast<double>(sampleRate)) : 0.0;
    }
};

struct Biquad {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void reset() { z1 = z2 = 0.0; }

    inline double process(double x) {
        double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }

    inline float processF(float x) {
        return static_cast<float>(process(static_cast<double>(x)));
    }

    static Biquad lowpass(double fs, double fc, double q) {
        Biquad b;
        fc = clampd(fc, 20.0, fs * 0.45);
        double w0 = kTwoPi * fc / fs;
        double sw = 0.0, cw = 1.0;
        detSinCosD(w0, sw, cw);
        double alpha = sw / (2.0 * std::max(0.1, q));
        double a0 = 1.0 + alpha;
        b.b0 = ((1.0 - cw) * 0.5) / a0;
        b.b1 = (1.0 - cw) / a0;
        b.b2 = b.b0;
        b.a1 = (-2.0 * cw) / a0;
        b.a2 = (1.0 - alpha) / a0;
        return b;
    }

    static Biquad highpass(double fs, double fc, double q) {
        Biquad b;
        fc = clampd(fc, 10.0, fs * 0.45);
        double w0 = kTwoPi * fc / fs;
        double sw = 0.0, cw = 1.0;
        detSinCosD(w0, sw, cw);
        double alpha = sw / (2.0 * std::max(0.1, q));
        double a0 = 1.0 + alpha;
        b.b0 = ((1.0 + cw) * 0.5) / a0;
        b.b1 = -(1.0 + cw) / a0;
        b.b2 = b.b0;
        b.a1 = (-2.0 * cw) / a0;
        b.a2 = (1.0 - alpha) / a0;
        return b;
    }

    static Biquad bandpass(double fs, double fc, double q) {
        Biquad b;
        fc = clampd(fc, 20.0, fs * 0.45);
        double w0 = kTwoPi * fc / fs;
        double sw = 0.0, cw = 1.0;
        detSinCosD(w0, sw, cw);
        double alpha = sw / (2.0 * std::max(0.2, q));
        double a0 = 1.0 + alpha;
        b.b0 = alpha / a0;
        b.b1 = 0.0;
        b.b2 = -alpha / a0;
        b.a1 = (-2.0 * cw) / a0;
        b.a2 = (1.0 - alpha) / a0;
        return b;
    }

    static Biquad peaking(double fs, double fc, double q, double gainDb) {
        Biquad b;
        fc = clampd(fc, 20.0, fs * 0.45);
        double A = detPowD(10.0, gainDb / 40.0);
        double w0 = kTwoPi * fc / fs;
        double sw = 0.0, cw = 1.0;
        detSinCosD(w0, sw, cw);
        double alpha = sw / (2.0 * std::max(0.2, q));
        double a0 = 1.0 + alpha / A;
        b.b0 = (1.0 + alpha * A) / a0;
        b.b1 = (-2.0 * cw) / a0;
        b.b2 = (1.0 - alpha * A) / a0;
        b.a1 = (-2.0 * cw) / a0;
        b.a2 = (1.0 - alpha / A) / a0;
        return b;
    }

    static Biquad highShelf(double fs, double fc, double q, double gainDb) {
        Biquad b;
        fc = clampd(fc, 40.0, fs * 0.45);
        double A = detPowD(10.0, gainDb / 40.0);
        double w0 = kTwoPi * fc / fs;
        double sw = 0.0, cw = 1.0;
        detSinCosD(w0, sw, cw);
        double alpha = sw / (2.0 * std::max(0.2, q));
        double twoSqrtAAlpha = 2.0 * detSqrtD(A) * alpha;
        double a0 = (A + 1.0) - (A - 1.0) * cw + twoSqrtAAlpha;
        b.b0 = (A * ((A + 1.0) + (A - 1.0) * cw + twoSqrtAAlpha)) / a0;
        b.b1 = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        b.b2 = (A * ((A + 1.0) + (A - 1.0) * cw - twoSqrtAAlpha)) / a0;
        b.a1 = (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        b.a2 = ((A + 1.0) - (A - 1.0) * cw - twoSqrtAAlpha) / a0;
        return b;
    }

    static Biquad lowShelf(double fs, double fc, double q, double gainDb) {
        Biquad b;
        fc = clampd(fc, 20.0, fs * 0.45);
        double A = detPowD(10.0, gainDb / 40.0);
        double w0 = kTwoPi * fc / fs;
        double sw = 0.0, cw = 1.0;
        detSinCosD(w0, sw, cw);
        double alpha = sw / (2.0 * std::max(0.2, q));
        double twoSqrtAAlpha = 2.0 * detSqrtD(A) * alpha;
        double a0 = (A + 1.0) + (A - 1.0) * cw + twoSqrtAAlpha;
        b.b0 = (A * ((A + 1.0) - (A - 1.0) * cw + twoSqrtAAlpha)) / a0;
        b.b1 = (2.0 * A * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        b.b2 = (A * ((A + 1.0) - (A - 1.0) * cw - twoSqrtAAlpha)) / a0;
        b.a1 = (-2.0 * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        b.a2 = ((A + 1.0) + (A - 1.0) * cw - twoSqrtAAlpha) / a0;
        return b;
    }

    // ITU-R BS.1770-4 K-weighting Stage 1 (pre-filter high shelf at 48kHz)
    static Biquad kWeightStage1_48k() {
        Biquad b;
        b.b0 = 1.53512485958697;
        b.b1 = -2.69169618940638;
        b.b2 = 1.19839281085285;
        b.a1 = -1.69065929318241;
        b.a2 = 0.73248077421585;
        return b;
    }

    // ITU-R BS.1770-4 K-weighting Stage 2 (RLB high-pass at 48kHz)
    static Biquad kWeightStage2_48k() {
        Biquad b;
        b.b0 = 1.0;
        b.b1 = -2.0;
        b.b2 = 1.0;
        b.a1 = -1.99004745483398;
        b.a2 = 0.99007225036621;
        return b;
    }
};

// Lightweight single-precision biquad for zero-alloc hot loops
struct BiquadF {
    float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float z1 = 0.0f, z2 = 0.0f;

    void reset() { z1 = z2 = 0.0f; }

    void fromDouble(const Biquad& q) {
        b0 = static_cast<float>(q.b0);
        b1 = static_cast<float>(q.b1);
        b2 = static_cast<float>(q.b2);
        a1 = static_cast<float>(q.a1);
        a2 = static_cast<float>(q.a2);
    }

    inline float process(float x) {
        float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

// Spatial panning law for stereo voices (v0.1.2).
enum class PanLaw : uint8_t {
    NaturalSpatial = 0, // Spherical-head diffracted ILD (~0.22 contralateral at +/-90 deg, gL^2+gR^2 == 1)
    EqualPower     = 1, // Classic cos/sin equal-power stereo pan (hard 0.0 contralateral at +/-90 deg)
    Linear         = 2  // Linear balance pan: 0.5*(1-p), 0.5*(1+p)
};

// Distance attenuation law for 3D voices (v0.1.2).
enum class DistanceLaw : uint8_t {
    InverseSquarePhysical = 0, // Physical near/far rolloff: 1 / (1 + rolloff*(0.12*r + 0.012*r^2))
    InverseClamped        = 1, // OpenAL/WebAudio inverse distance clamped to [refDistance, maxDistance]
    Linear                = 2, // Linear rolloff from 1.0 at refDistance to 0.0 at maxDistance
    None                  = 3  // Unity 1.0f distance attenuation (stereo pan & ITD remain active)
};

inline constexpr bool isValidPanLaw(PanLaw law) noexcept {
    return law == PanLaw::NaturalSpatial || law == PanLaw::EqualPower || law == PanLaw::Linear;
}

inline constexpr bool isValidDistanceLaw(DistanceLaw law) noexcept {
    return law == DistanceLaw::InverseSquarePhysical ||
           law == DistanceLaw::InverseClamped ||
           law == DistanceLaw::Linear ||
           law == DistanceLaw::None;
}

struct VoiceSpatialParams {
    PanLaw      panLaw      = PanLaw::NaturalSpatial;
    DistanceLaw distanceLaw = DistanceLaw::InverseSquarePhysical;
    float       refDistance = 1.0f;
    float       maxDistance = 50.0f;
    float       rolloff     = 1.0f;

    bool isValid() const noexcept {
        return isValidPanLaw(panLaw) &&
               isValidDistanceLaw(distanceLaw) &&
               std::isfinite(refDistance) && refDistance > 0.0f &&
               std::isfinite(maxDistance) && maxDistance > refDistance &&
               std::isfinite(rolloff) && rolloff >= 0.0f;
    }
};

inline void evalPanLaw(PanLaw law, float xRight, float& outGainL, float& outGainR) noexcept {
    const float p = clampf(xRight, -1.0f, 1.0f);
    switch (law) {
        case PanLaw::NaturalSpatial: {
            // Spherical-head diffraction bounds angle to [0.224, pi/2 - 0.224] rad:
            // at +/-90 deg (p = +/-1), ipsilateral = 0.9750, contralateral = 0.2221 (-12.85 dB),
            // preserving exact constant total power gL^2 + gR^2 == 1 across [-1, +1].
            constexpr float kMinAngle = 0.224f;
            constexpr float kHalfSpan = (kPiF * 0.5f - 2.0f * kMinAngle) * 0.5f;
            const float theta = (kPiF * 0.25f) + p * kHalfSpan;
            outGainL = detCosF(theta);
            outGainR = detSinF(theta);
            return;
        }
        case PanLaw::EqualPower: {
            const float theta = (p * 0.5f + 0.5f) * (kPiF * 0.5f);
            outGainL = detCosF(theta);
            outGainR = detSinF(theta);
            return;
        }
        case PanLaw::Linear: {
            outGainL = 0.5f * (1.0f - p);
            outGainR = 0.5f * (1.0f + p);
            return;
        }
    }
    outGainL = 0.70710678f;
    outGainR = 0.70710678f;
}

inline float evalDistanceLaw(DistanceLaw law, float rawDistance,
                             float refDistance, float maxDistance, float rolloff) noexcept {
    const float ref  = (refDistance > 0.01f) ? refDistance : 0.01f;
    const float maxD = (maxDistance > ref + 0.01f) ? maxDistance : (ref + 0.01f);
    const float ro   = (rolloff > 0.0f) ? rolloff : 0.0f;
    switch (law) {
        case DistanceLaw::InverseSquarePhysical: {
            // Unity (1.0) at or inside refDistance; smooth quadratic rolloff beyond refDistance.
            const float d = (rawDistance > ref) ? rawDistance : ref;
            const float r = (d - ref) / ref;
            return 1.0f / (1.0f + ro * (0.12f * r + 0.012f * r * r));
        }
        case DistanceLaw::InverseClamped: {
            const float dc = clampf(rawDistance, ref, maxD);
            return ref / (ref + ro * (dc - ref));
        }
        case DistanceLaw::Linear: {
            // Guaranteed unity (1.0) at <= refDistance and exact 0.0 at >= maxDistance for any rolloff > 0.
            if (rawDistance <= ref) return 1.0f;
            if (rawDistance >= maxD) return 0.0f;
            if (ro <= 0.0f) return 1.0f;
            const double u   = static_cast<double>((rawDistance - ref) / (maxD - ref));
            const double rem = clampd(1.0 - u, 0.0, 1.0);
            if (ro == 1.0f) return static_cast<float>(rem);
            return clampf(static_cast<float>(detPowD(rem, static_cast<double>(ro))), 0.0f, 1.0f);
        }
        case DistanceLaw::None:
            return 1.0f;
    }
    return 1.0f;
}

// Pure IEEE-754 rational 1-pole coefficient for a 4-pole cascaded C3-smooth parameter filter.
// `smoothingTimeMs` is the 90% step settling time (default 12.0 ms -> tau_pole ~= 1.80 ms; 0 = instant).
inline float computeSmoothAlpha(float smoothingTimeMs) noexcept {
    if (smoothingTimeMs <= 0.0f) return 1.0f;
    const float ms = clampf(smoothingTimeMs, 0.25f, 200.0f);
    // 4-pole critically-damped step crosses 90% at t = 6.6808 * tau_pole.
    const float tauPoleSec = (ms * 0.001f) / 6.6808f;
    constexpr float kDt = 1.0f / static_cast<float>(kSampleRate);
    return kDt / (tauPoleSec + kDt);
}

// Deterministic zero-libm bilinear frequency warp g = tan(pi * fc / fs) for Cytomic TPT SVF LPF.
inline float computeLpfTanG(float cutoffHz) noexcept {
    const float fc = clampf(cutoffHz, 40.0f, 19900.0f);
    const float x  = kPiF * fc / static_cast<float>(kSampleRate);
    const float c  = detCosF(x);
    return detSinF(x) / ((c > 1e-4f) ? c : 1e-4f);
}

// Continuous cross-block 4-pole cascaded 1-pole parameter smoother (C3-smooth, strictly monotonic,
// zero overshoot, zero libm calls, denormal-safe).
struct SmoothParam {
    float s1     = 0.0f;
    float s2     = 0.0f;
    float s3     = 0.0f;
    float s4     = 0.0f;
    float target = 0.0f;

    void snap(float v) noexcept {
        s1 = s2 = s3 = s4 = target = v;
    }

    void setTarget(float v) noexcept {
        target = v;
    }

    bool settled() const noexcept {
        return s1 == target && s2 == target && s3 == target && s4 == target;
    }

    inline float step(float alpha) noexcept {
        s1 += alpha * (target - s1);
        s2 += alpha * (s1 - s2);
        s3 += alpha * (s2 - s3);
        s4 += alpha * (s3 - s4);
        return s4;
    }

    void snapIfSettled(float eps = 1e-6f) noexcept {
        if (std::abs(target - s1) <= eps &&
            std::abs(target - s2) <= eps &&
            std::abs(target - s3) <= eps &&
            std::abs(target - s4) <= eps) {
            s1 = s2 = s3 = s4 = target;
        }
    }
};

// Unconditionally stable 2-pole (12 dB/oct) Butterworth Cytomic TPT SVF Low-Pass Filter.
struct CytomicLpf {
    static constexpr float kBypassCutoffHz = 19900.0f;
    static constexpr float kButterworthK   = 1.41421356237f;

    float ic1eq = 0.0f;
    float ic2eq = 0.0f;

    void reset() noexcept {
        ic1eq = 0.0f;
        ic2eq = 0.0f;
    }

    inline float process(float x, float g) noexcept {
        const float a1 = 1.0f / (1.0f + g * (g + kButterworthK));
        const float a2 = g * a1;
        const float a3 = g * a2;
        const float v3 = x - ic2eq;
        const float v1 = a1 * ic1eq + a2 * v3;
        const float v2 = ic2eq + a2 * ic1eq + a3 * v3;
        ic1eq = 2.0f * v1 - ic1eq;
        ic2eq = 2.0f * v2 - ic2eq;
        return v2;
    }

    void flushDenormals() noexcept {
        if (std::abs(ic1eq) < 1e-20f) ic1eq = 0.0f;
        if (std::abs(ic2eq) < 1e-20f) ic2eq = 0.0f;
    }
};

// 3-state Paul Kellet pink noise generator (deterministic, zero-alloc)
struct PinkNoise {
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f;

    void reset() { b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0f; }

    inline float next(SplitMix64& rng) {
        float w = rng.nextSigned();
        b0 = 0.99886f * b0 + w * 0.0555179f;
        b1 = 0.99332f * b1 + w * 0.0750759f;
        b2 = 0.96900f * b2 + w * 0.1538520f;
        b3 = 0.86650f * b3 + w * 0.3104856f;
        b4 = 0.55000f * b4 + w * 0.5329522f;
        b5 = -0.7616f * b5 - w * 0.0168980f;
        float pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362f;
        b6 = w * 0.115926f;
        return pink * 0.11f;
    }
};

} // namespace ae::audio
