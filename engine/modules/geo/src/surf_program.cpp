// engine/modules/geo/src/surf_program.cpp
// Pure C++23 Deterministic CPU Interpreter, Builder, Presets & Patch Baker for ae::surf (256B Bytecode)
// ZERO libm transcendental calls (uses ae::geo::det* exclusively), 0-bit x86_64 == ARM64 & 1T == 8T.

#include "ae/geo/surf_program.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace ae::surf {

using ae::geo::Vec3;
using ae::geo::Vec4;
using ae::geo::clamp01;
using ae::geo::clampf;
using ae::geo::cross;
using ae::geo::detCos;
using ae::geo::detExp;
using ae::geo::detFloor;
using ae::geo::detPow;
using ae::geo::detSin;
using ae::geo::detSqrt;
using ae::geo::dot;
using ae::geo::kTwoPi;
using ae::geo::lengthSq;
using ae::geo::lerp;
using ae::geo::normalize;
using ae::geo::smoothstep;

namespace {

inline float fractDet(float x) noexcept {
    return x - detFloor(x);
}

// Deterministic bit-exact integer hash -> [0, 1) (shared 1:1 with GLSL uint hash!)
inline uint32_t hashU32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

inline uint32_t hashI3(int32_t x, int32_t y, int32_t z, uint32_t seed) noexcept {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u +
                 static_cast<uint32_t>(y) * 668265263u +
                 static_cast<uint32_t>(z) * 2147483647u +
                 seed * 1597334677u;
    return hashU32(h);
}

inline float hash01(int32_t x, int32_t y, int32_t z, uint32_t seed) noexcept {
    return static_cast<float>(hashI3(x, y, z, seed) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

inline float vnoise3D(const Vec3& p, uint32_t seed) noexcept {
    const int32_t ix = static_cast<int32_t>(detFloor(p.x));
    const int32_t iy = static_cast<int32_t>(detFloor(p.y));
    const int32_t iz = static_cast<int32_t>(detFloor(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    const float n000 = hash01(ix,     iy,     iz,     seed);
    const float n100 = hash01(ix + 1, iy,     iz,     seed);
    const float n010 = hash01(ix,     iy + 1, iz,     seed);
    const float n110 = hash01(ix + 1, iy + 1, iz,     seed);
    const float n001 = hash01(ix,     iy,     iz + 1, seed);
    const float n101 = hash01(ix + 1, iy,     iz + 1, seed);
    const float n011 = hash01(ix,     iy + 1, iz + 1, seed);
    const float n111 = hash01(ix + 1, iy + 1, iz + 1, seed);

    const float x00 = n000 + (n100 - n000) * ux;
    const float x10 = n010 + (n110 - n010) * ux;
    const float x01 = n001 + (n101 - n001) * ux;
    const float x11 = n011 + (n111 - n011) * ux;
    const float y0  = x00 + (x10 - x00) * uy;
    const float y1  = x01 + (x11 - x01) * uy;
    return y0 + (y1 - y0) * uz;
}

inline float evalFbm3(Vec3 p, int octaves, float lacunarity, float gain, uint32_t seed) noexcept {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    const int oct = std::clamp(octaves, 1, 4);
    for (int i = 0; i < oct; ++i) {
        sum += amp * vnoise3D(p, seed + static_cast<uint32_t>(i) * 31u);
        norm += amp;
        p = p * lacunarity + Vec3{11.3f, 7.1f, 17.7f};
        amp *= gain;
    }
    return (norm > 1e-6f) ? (sum / norm) : 0.5f;
}

inline Vec3 hashVec3(int32_t x, int32_t y, int32_t z, uint32_t seed) noexcept {
    const uint32_t h = hashI3(x, y, z, seed);
    constexpr float kInv1023 = 1.0f / 1023.0f;
    return {
        static_cast<float>(h & 1023u) * kInv1023,
        static_cast<float>((h >> 10u) & 1023u) * kInv1023,
        static_cast<float>((h >> 20u) & 1023u) * kInv1023
    };
}

inline Vec3 vnoise3DVec3(const Vec3& p, uint32_t seed) noexcept {
    const int32_t ix = static_cast<int32_t>(detFloor(p.x));
    const int32_t iy = static_cast<int32_t>(detFloor(p.y));
    const int32_t iz = static_cast<int32_t>(detFloor(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    const Vec3 n000 = hashVec3(ix,     iy,     iz,     seed);
    const Vec3 n100 = hashVec3(ix + 1, iy,     iz,     seed);
    const Vec3 n010 = hashVec3(ix,     iy + 1, iz,     seed);
    const Vec3 n110 = hashVec3(ix + 1, iy + 1, iz,     seed);
    const Vec3 n001 = hashVec3(ix,     iy,     iz + 1, seed);
    const Vec3 n101 = hashVec3(ix + 1, iy,     iz + 1, seed);
    const Vec3 n011 = hashVec3(ix,     iy + 1, iz + 1, seed);
    const Vec3 n111 = hashVec3(ix + 1, iy + 1, iz + 1, seed);

    const Vec3 x00 = n000 + (n100 - n000) * ux;
    const Vec3 x10 = n010 + (n110 - n010) * ux;
    const Vec3 x01 = n001 + (n101 - n001) * ux;
    const Vec3 x11 = n011 + (n111 - n011) * ux;
    const Vec3 y0  = x00 + (x10 - x00) * uy;
    const Vec3 y1  = x01 + (x11 - x01) * uy;
    return y0 + (y1 - y0) * uz;
}

inline Vec3 evalFbm3Vec3(Vec3 p, int octaves, float lacunarity, float gain, uint32_t seed) noexcept {
    Vec3 sum{0.0f, 0.0f, 0.0f};
    float amp = 0.5f;
    float norm = 0.0f;
    const int oct = std::clamp(octaves, 1, 4);
    for (int i = 0; i < oct; ++i) {
        sum = sum + vnoise3DVec3(p, seed + static_cast<uint32_t>(i) * 31u) * amp;
        norm += amp;
        p = p * lacunarity + Vec3{11.3f, 7.1f, 17.7f};
        amp *= gain;
    }
    return (norm > 1e-6f) ? (sum * (1.0f / norm)) : Vec3{0.5f, 0.5f, 0.5f};
}

inline Vec4 evalWorley3(const Vec3& p, float jitter, uint32_t seed) noexcept {
    const int32_t ix = static_cast<int32_t>(detFloor(p.x));
    const int32_t iy = static_cast<int32_t>(detFloor(p.y));
    const int32_t iz = static_cast<int32_t>(detFloor(p.z));
    float d1 = 1e6f;
    float d2 = 1e6f;
    uint32_t bestH = 0u;
    constexpr float kInv1023 = 1.0f / 1023.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int32_t cx = ix + dx;
                const int32_t cy = iy + dy;
                const int32_t cz = iz + dz;
                const uint32_t h = hashI3(cx, cy, cz, seed + 1u);
                const float jx = 0.5f + (static_cast<float>(h & 1023u) * kInv1023 - 0.5f) * jitter;
                const float jy = 0.5f + (static_cast<float>((h >> 10u) & 1023u) * kInv1023 - 0.5f) * jitter;
                const float jz = 0.5f + (static_cast<float>((h >> 20u) & 1023u) * kInv1023 - 0.5f) * jitter;
                const float rx = static_cast<float>(cx) + jx - p.x;
                const float ry = static_cast<float>(cy) + jy - p.y;
                const float rz = static_cast<float>(cz) + jz - p.z;
                const float dSq = rx * rx + ry * ry + rz * rz;
                if (dSq < d1) {
                    d2 = d1;
                    d1 = dSq;
                    bestH = h;
                } else if (dSq < d2) {
                    d2 = dSq;
                }
            }
        }
    }
    const float f1 = clamp01(detSqrt(d1));
    const float f2 = clamp01(detSqrt(d2));
    const float cellHash = static_cast<float>(hashU32(bestH ^ 0x9E3779B9u) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return {f1, f2, clamp01(f2 - f1), cellHash};
}

// 3D Anisotropic Gabor / Phasor Noise (brushed metal hairline, wood grain, directional fibers)
inline Vec4 evalGaborAniso3(const Vec3& p, float freq, float bandwidth, uint8_t dirMode,
                            float anisoRatio, bool ringMode, uint32_t seed) noexcept {
    // Build anisotropic coordinate q: compressed along streak axis, dense perpendicular to streak axis
    const float invAniso = 1.0f / std::max(anisoRatio, 1.0f);
    Vec3 q{};
    Vec3 carrier{};
    if (ringMode) {
        // Cylindrical ring coordinate around Y axis for wood growth rings + longitudinal fiber streaks
        const float rad = detSqrt(p.x * p.x + p.z * p.z);
        q = {rad * freq, p.y * (freq * invAniso), (p.x - p.z) * (freq * 0.35f)};
        carrier = {1.0f, 0.0f, 0.0f};
    } else if (dirMode == 0u) {
        q = {p.x * (freq * invAniso), p.y * freq, p.z * freq};
        carrier = {0.0f, 0.70710678f, 0.70710678f};
    } else if (dirMode == 1u) {
        q = {p.x * freq, p.y * (freq * invAniso), p.z * freq};
        carrier = {0.70710678f, 0.0f, 0.70710678f};
    } else if (dirMode == 2u) {
        q = {p.x * freq, p.y * freq, p.z * (freq * invAniso)};
        carrier = {0.70710678f, 0.70710678f, 0.0f};
    } else {
        const float u = (p.x + p.y) * 0.70710678f;
        const float v = (p.x - p.y) * 0.70710678f;
        q = {u * (freq * invAniso), v * freq, p.z * freq};
        carrier = {0.0f, 0.85f, 0.52678f};
    }

    const int32_t ix = static_cast<int32_t>(detFloor(q.x));
    const int32_t iy = static_cast<int32_t>(detFloor(q.y));
    const int32_t iz = static_cast<int32_t>(detFloor(q.z));

    const float envK = 3.14159265f * clampf(bandwidth, 0.25f, 2.5f);
    float sum = 0.0f;
    float w2Sum = 0.0f;
    float phaseAcc = 0.0f;
    constexpr float kInv1023  = 1.0f / 1023.0f;
    constexpr float kInv65535 = 1.0f / 65535.0f;

    // 2x2x2 lattice neighborhood with 2 hashes per cell (fast on GPU & CPU!)
    for (int dz = 0; dz <= 1; ++dz) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                const int32_t cx = ix + dx;
                const int32_t cy = iy + dy;
                const int32_t cz = iz + dz;
                const uint32_t h0 = hashI3(cx, cy, cz, seed + 11u);
                const uint32_t h1 = hashU32(h0 ^ 0x517CC1B7u);
                const float jx = static_cast<float>(h0 & 1023u) * kInv1023;
                const float jy = static_cast<float>((h0 >> 10u) & 1023u) * kInv1023;
                const float jz = static_cast<float>((h0 >> 20u) & 1023u) * kInv1023;
                const float ph = static_cast<float>(h1 & 65535u) * kInv65535 * kTwoPi;
                const float fMod = 0.85f + 0.30f * (static_cast<float>((h1 >> 16u) & 65535u) * kInv65535);

                const float rx = q.x - (static_cast<float>(cx) + jx);
                const float ry = q.y - (static_cast<float>(cy) + jy);
                const float rz = q.z - (static_cast<float>(cz) + jz);
                const float r2 = rx * rx + ry * ry + rz * rz;
                const float w = detExp(-envK * r2);
                const float proj = (rx * carrier.x + ry * carrier.y + rz * carrier.z) * fMod;
                const float ang = kTwoPi * proj + ph;
                sum += w * detCos(ang);
                phaseAcc += w * detSin(ang);
                w2Sum += w * w;
            }
        }
    }

    const float invNorm = 1.0f / detSqrt(w2Sum + 0.15f);
    const float signedVal = clampf(sum * invNorm * 0.65f, -1.0f, 1.0f);
    const float val01 = clamp01(0.5f + 0.5f * signedVal);
    const float phase01 = clamp01(0.5f + 0.5f * clampf(phaseAcc * invNorm * 0.65f, -1.0f, 1.0f));
    return {val01, signedVal, phase01, std::fabs(signedVal)};
}

// Triplanar seamless cell pattern (0=woven textile, 1=ashlar/brick, 2=ceramic tile, 3=concentric rings)
inline Vec4 evalPatternCell2D(float u, float v, uint8_t mode, float aspect, float bevel) noexcept {
    u *= std::max(aspect, 0.1f);
    if (mode == 0u) {
        // Interlocking plain/twill woven textile pattern
        const float iu = detFloor(u);
        const float iv = detFloor(v);
        const float fu = u - iu;
        const float fv = v - iv;
        const float checker = detFloor(iu + iv) - 2.0f * detFloor((iu + iv) * 0.5f);
        const float warpProfile = detSin(fu * 3.14159265f);
        const float weftProfile = detSin(fv * 3.14159265f);
        const float threadA = warpProfile * (0.45f + 0.55f * detSin(fv * 3.14159265f));
        const float threadB = weftProfile * (0.45f + 0.55f * detSin(fu * 3.14159265f));
        const float h = (checker > 0.5f) ? std::max(threadA, threadB * 0.45f)
                                         : std::max(threadB, threadA * 0.45f);
        const float edge = std::min(std::min(fu, 1.0f - fu), std::min(fv, 1.0f - fv));
        const float cid = hash01(static_cast<int32_t>(iu), static_cast<int32_t>(iv), 0, 911u);
        return {clamp01(h), clamp01(edge * 2.0f), cid, clamp01(h)};
    }
    if (mode == 1u) {
        // Running-bond masonry / ceramic brick
        const float row = detFloor(v);
        const float rowParity = row - 2.0f * detFloor(row * 0.5f);
        const float us = u + 0.5f * rowParity;
        const float col = detFloor(us);
        const float fu = us - col;
        const float fv = v - row;
        const float b = clampf(bevel, 0.02f, 0.35f);
        const float ex = std::min(fu, 1.0f - fu);
        const float ey = std::min(fv, 1.0f - fv);
        const float edge = std::min(ex, ey);
        const float mask = smoothstep(b * 0.5f, b * 1.5f, edge);
        const float cid = hash01(static_cast<int32_t>(col), static_cast<int32_t>(row), 1, 919u);
        return {mask, clamp01(edge * 2.0f), cid, mask};
    }
    if (mode == 2u) {
        // Beveled ceramic/panel grid tiles
        const float col = detFloor(u);
        const float row = detFloor(v);
        const float fu = u - col;
        const float fv = v - row;
        const float b = clampf(bevel, 0.02f, 0.35f);
        const float edge = std::min(std::min(fu, 1.0f - fu), std::min(fv, 1.0f - fv));
        const float mask = smoothstep(b * 0.4f, b * 1.4f, edge);
        const float cid = hash01(static_cast<int32_t>(col), static_cast<int32_t>(row), 2, 929u);
        return {mask, clamp01(edge * 2.0f), cid, mask};
    }
    // mode 3: concentric wood/mineral rings
    const float r = detSqrt(u * u + v * v);
    const float fracR = fractDet(r);
    const float ring = 0.5f + 0.5f * detSin(r * kTwoPi);
    const float sharp = smoothstep(bevel, 1.0f - bevel, fracR);
    return {ring, fracR, clamp01(fractDet(detFloor(r) * 0.37f)), sharp};
}

inline Vec4 evalTriplanarPattern(const Vec3& p, const Vec3& n, uint8_t mode,
                                 float scale, float aspect, float bevel, float sharpness = 4.0f) noexcept {
    float wx = std::fabs(n.x);
    float wy = std::fabs(n.y);
    float wz = std::fabs(n.z);
    if (std::fabs(sharpness - 4.0f) < 1e-4f) {
        wx = wx * wx * wx * wx;
        wy = wy * wy * wy * wy;
        wz = wz * wz * wz * wz;
    } else {
        const float sh = clampf(sharpness, 0.25f, 32.0f);
        wx = detPow(std::max(wx, 1e-6f), sh);
        wy = detPow(std::max(wy, 1e-6f), sh);
        wz = detPow(std::max(wz, 1e-6f), sh);
    }
    const float ws = wx + wy + wz + 1e-6f;
    wx /= ws; wy /= ws; wz /= ws;

    const Vec4 px = evalPatternCell2D(p.z * scale, p.y * scale, mode, aspect, bevel);
    const Vec4 py = evalPatternCell2D(p.x * scale, p.z * scale, mode, aspect, bevel);
    const Vec4 pz = evalPatternCell2D(p.x * scale, p.y * scale, mode, aspect, bevel);
    return {
        px.x * wx + py.x * wy + pz.x * wz,
        px.y * wx + py.y * wy + pz.y * wz,
        px.z * wx + py.z * wy + pz.z * wz,
        px.w * wx + py.w * wy + pz.w * wz
    };
}

inline float srgbToLinearScalar(float c) noexcept {
    c = clamp01(c);
    return (c <= 0.04045f) ? (c / 12.92f) : detPow((c + 0.055f) / 1.055f, 2.4f);
}

inline Vec3 srgbToLinearVec3(const Vec3& c) noexcept {
    return {srgbToLinearScalar(c.x), srgbToLinearScalar(c.y), srgbToLinearScalar(c.z)};
}

inline float linearToSrgbScalar(float c) noexcept {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * detPow(c, 1.0f / 2.4f) - 0.055f);
}

inline float regChan(const Vec4& v, uint8_t ch) noexcept {
    switch (ch & 3u) {
        case 0u: return v.x;
        case 1u: return v.y;
        case 2u: return v.z;
        default: return v.w;
    }
}

struct SurfVmState {
    Vec3  albedo{0.5f, 0.5f, 0.5f};
    float roughness      = 0.5f;
    float metallic       = 0.0f;
    float height         = 0.5f;
    float clearcoat      = 0.0f;
    float clearcoatRough = 0.06f;
    float sssStrength    = 0.0f;
    Vec3  sssColor{0.0f, 0.0f, 0.0f};
    float sheen          = 0.0f;
    Vec3  emissive{0.0f, 0.0f, 0.0f};
    float normalStrength = 0.0f;
    float normalEps      = 0.004f;
    float heightScale    = 1.0f;
};

// Execute bytecode at a given point and return final SurfVmState[0].
SurfVmState runSurfVmAt(const SurfProgram256& prog, const SurfEvalInput& in, const Vec3& evalLocalPos) noexcept {
    Vec4 reg[kSurfNumRegs]{};
    SurfVmState st[2]{};

    const uint32_t nInst = prog.instCount();
    const uint32_t seed  = prog.seed();
    const float cScale   = prog.coordScale();
    const float triSharp = prog.triplanarSharpness();
    const Vec3 basePos   = evalLocalPos * cScale;
    const Vec3 localN    = normalize(in.localNormal);
    const Vec3 worldN    = normalize(in.worldNormal);

    for (uint32_t ip = 0u; ip < nInst; ++ip) {
        const uint32_t w0 = prog.inst[ip].w0;
        const uint32_t w1 = prog.inst[ip].w1;
        const auto op     = static_cast<SurfOpcode>(w0 & 0xFFu);
        const uint8_t dst = static_cast<uint8_t>((w0 >> 8u) & 0x7u);
        const uint8_t sA  = static_cast<uint8_t>((w0 >> 12u) & 0x7u);
        const uint8_t sB  = static_cast<uint8_t>((w0 >> 16u) & 0x7u);
        const uint8_t aux = static_cast<uint8_t>((w0 >> 20u) & 0xFu);
        const uint8_t im8 = static_cast<uint8_t>((w0 >> 24u) & 0xFFu);

        switch (op) {
            case SurfOpcode::Nop:
                break;
            case SurfOpcode::NoiseFbm3: {
                float scale = 1.0f, lac = 2.0f;
                surfUnpackHalf2x16(w1, scale, lac);
                const Vec3 p = ((aux & 8u) != 0u) ? Vec3{reg[sA].x, reg[sA].y, reg[sA].z} : basePos;
                const int oct = std::max(1, static_cast<int>(aux & 7u));
                const float gain = static_cast<float>(im8) * (1.0f / 255.0f);
                const float v = evalFbm3(p * scale, oct, lac, gain, seed + ip * 13u);
                reg[dst] = {v, v, v, v};
                break;
            }
            case SurfOpcode::NoiseWorley3: {
                float scale = 1.0f, seedOff = 0.0f;
                surfUnpackHalf2x16(w1, scale, seedOff);
                const Vec3 p = ((aux & 8u) != 0u) ? Vec3{reg[sA].x, reg[sA].y, reg[sA].z} : basePos;
                const float jitter = static_cast<float>(im8) * (1.0f / 255.0f);
                const uint32_t sOff = static_cast<uint32_t>(std::max(0, static_cast<int>(detFloor(seedOff + 0.5f))));
                const Vec4 wv = evalWorley3(p * scale, jitter, seed + ip * 17u + sOff * 29u);
                const uint8_t mode = aux & 7u;
                if (mode == 1u) {
                    reg[dst] = {wv.z, wv.x, wv.y, wv.w}; // F2-F1 primary
                } else if (mode == 2u) {
                    const float edge = 1.0f - smoothstep(0.0f, 0.15f, wv.z);
                    reg[dst] = {edge, wv.z, wv.x, wv.w}; // Cell-edge primary
                } else if (mode == 3u) {
                    reg[dst] = {wv.y, wv.x, wv.z, wv.w}; // F2 primary
                } else if (mode == 4u) {
                    reg[dst] = {wv.w, wv.x, wv.z, wv.y}; // Cell hash primary
                } else {
                    reg[dst] = wv;                       // Mode 0: F1 primary (legacy default)
                }
                break;
            }
            case SurfOpcode::NoiseGaborAniso: {
                float freq = 10.0f, bw = 0.8f;
                surfUnpackHalf2x16(w1, freq, bw);
                const Vec3 p = ((aux & 8u) != 0u) ? Vec3{reg[sA].x, reg[sA].y, reg[sA].z} : basePos;
                const uint8_t dirMode = aux & 3u;
                const bool ringMode = (aux & 4u) != 0u;
                const float anisoRatio = 1.0f + static_cast<float>(im8) * 0.125f;
                reg[dst] = evalGaborAniso3(p, freq, bw, dirMode, anisoRatio, ringMode, seed + ip * 23u);
                break;
            }
            case SurfOpcode::PatternCell: {
                float scale = 4.0f, aspect = 1.0f;
                surfUnpackHalf2x16(w1, scale, aspect);
                const Vec3 p = ((aux & 8u) != 0u) ? Vec3{reg[sA].x, reg[sA].y, reg[sA].z} : basePos;
                const float bevel = static_cast<float>(im8) * (1.0f / 255.0f);
                reg[dst] = evalTriplanarPattern(p, localN, aux & 3u, scale, aspect, bevel, triSharp);
                break;
            }
            case SurfOpcode::DomainWarp: {
                float freq = 2.0f, amp = 0.1f;
                surfUnpackHalf2x16(w1, freq, amp);
                const Vec3 p = ((aux & 8u) != 0u) ? Vec3{reg[sA].x, reg[sA].y, reg[sA].z} : basePos;
                const int oct = std::max(1, static_cast<int>(aux & 7u));
                const uint32_t ws = seed + static_cast<uint32_t>(im8) * 37u + ip * 19u;
                const Vec3 w = evalFbm3Vec3(p * freq, oct, 2.0f, 0.5f, ws) - Vec3{0.5f, 0.5f, 0.5f};
                reg[dst] = {p.x + w.x * amp, p.y + w.y * amp, p.z + w.z * amp, 0.0f};
                break;
            }
            case SurfOpcode::MaskCurvature: {
                float lo = 0.15f, hi = 0.65f;
                surfUnpackHalf2x16(w1, lo, hi);
                float c = ((aux & 4u) != 0u) ? -in.curvature : in.curvature;
                if ((aux & 8u) != 0u) {
                    const float nMod = (regChan(reg[sA], aux & 3u) - 0.5f) * (static_cast<float>(im8) * (1.0f / 255.0f));
                    c += nMod;
                }
                const float m = smoothstep(lo, hi, c);
                reg[dst] = {m, m, m, m};
                break;
            }
            case SurfOpcode::MaskCreviceAo: {
                float contrast = 1.4f, bias = 0.0f;
                surfUnpackHalf2x16(w1, contrast, bias);
                float g = detPow(clamp01(1.0f - in.creviceAo), std::max(contrast, 0.1f)) + bias;
                if ((aux & 8u) != 0u) {
                    g += (regChan(reg[sA], aux & 3u) - 0.5f) * (static_cast<float>(im8) * (1.0f / 255.0f));
                }
                g = clamp01(g);
                reg[dst] = {g, g, g, g};
                break;
            }
            case SurfOpcode::MaskSlopeHeight: {
                float yLo = -1.0f, yHi = 1.0f;
                surfUnpackHalf2x16(w1, yLo, yHi);
                const float slopeMin = static_cast<float>(im8) * (2.0f / 255.0f) - 1.0f;
                const bool useWorld = (aux & 4u) != 0u;
                float ny = useWorld ? worldN.y : localN.y;
                const float py = useWorld ? in.worldPos.y : evalLocalPos.y;
                if ((aux & 8u) != 0u) {
                    // 4-bit noiseMod encoded in w0 bits 16..19 (srcB): 0 = legacy 0.35, 1..15 = srcB/15.0
                    const uint32_t sB4 = (w0 >> 16u) & 0xFu;
                    const float nMod = (sB4 == 0u) ? 0.35f : (static_cast<float>(sB4) * (1.0f / 15.0f));
                    ny += (regChan(reg[sA], aux & 3u) - 0.5f) * nMod;
                }
                const float sm = smoothstep(slopeMin, std::min(slopeMin + 0.35f, 1.0f), ny);
                const float hm = (yHi > yLo + 1e-4f) ? smoothstep(yLo, yHi, py) : 1.0f;
                const float m = clamp01(sm * hm);
                reg[dst] = {m, m, m, m};
                break;
            }
            case SurfOpcode::MaskThickness: {
                float scatterDist = 0.55f, minFloor = 0.05f;
                surfUnpackHalf2x16(w1, scatterDist, minFloor);
                const float power = 0.25f + static_cast<float>(im8) * 0.02f;
                const float tNorm = clamp01(1.0f - in.thickness / std::max(scatterDist, 0.05f));
                const float sss = clamp01(minFloor + (1.0f - minFloor) * detPow(tNorm, power));
                reg[dst] = {sss, sss, sss, sss};
                break;
            }
            case SurfOpcode::RemapCurve: {
                float p0 = 0.0f, p1 = 1.0f;
                surfUnpackHalf2x16(w1, p0, p1);
                const float a = regChan(reg[sA], aux & 3u);
                const float b = reg[sB].x;
                const uint8_t mode = (aux >> 2u) & 3u;
                float out = a;
                if (mode == 0u) {
                    const float gamma = 0.25f + static_cast<float>(im8) * (1.0f / 64.0f);
                    out = detPow(smoothstep(p0, p1, a), gamma);
                } else if (mode == 1u) {
                    out = clamp01(a * b * p0 + p1);
                } else if (mode == 2u) {
                    out = clamp01(a * p0 + b * p1);
                } else {
                    out = clamp01(1.0f - a);
                }
                reg[dst] = {out, out, out, out};
                break;
            }
            case SurfOpcode::PbrLayerBase: {
                const uint8_t slot = dst & 1u;
                const Vec3 srgb{
                    static_cast<float>(w1 & 0xFFu) * (1.0f / 255.0f),
                    static_cast<float>((w1 >> 8u) & 0xFFu) * (1.0f / 255.0f),
                    static_cast<float>((w1 >> 16u) & 0xFFu) * (1.0f / 255.0f)
                };
                const float baseRough = 0.04f + static_cast<float>((w1 >> 24u) & 0xFFu) * (0.94f / 255.0f);
                const float baseMetal = static_cast<float>(im8) * (1.0f / 255.0f);
                Vec3 alb = srgbToLinearVec3(srgb);
                float rough = baseRough;
                float h = 0.5f;
                if ((aux & 1u) != 0u) h = clamp01(reg[sA].x);
                if ((aux & 4u) != 0u) alb = alb * clampf(0.75f + 0.50f * reg[sA].x, 0.25f, 1.6f);
                if ((aux & 2u) != 0u) rough = clampf(rough + (reg[sB].x - 0.5f) * 0.26f, 0.04f, 0.98f);

                SurfVmState ns{};
                ns.albedo = alb;
                ns.roughness = rough;
                ns.metallic = baseMetal;
                ns.height = h;
                st[slot] = ns;
                break;
            }
            case SurfOpcode::PbrLayerBlend: {
                float k = 0.16f, biasB = 0.0f;
                surfUnpackHalf2x16(w1, k, biasB);
                const float mask = clamp01(regChan(reg[sA], aux & 3u) * (static_cast<float>(im8) * (1.0f / 255.0f)));
                const float hDiff = (st[1].height + biasB) - st[0].height;
                const float kk = std::max(k, 0.02f);
                float wB = clamp01((mask - 0.5f + hDiff * 0.5f) / kk + 0.5f);
                wB = wB * wB * (3.0f - 2.0f * wB);
                wB = clamp01(wB * smoothstep(0.0f, 0.05f, mask) + smoothstep(0.95f, 1.0f, mask));

                SurfVmState out{};
                out.albedo         = lerp(st[0].albedo, st[1].albedo, wB);
                out.roughness      = st[0].roughness + (st[1].roughness - st[0].roughness) * wB;
                out.metallic       = st[0].metallic + (st[1].metallic - st[0].metallic) * wB;
                out.height         = st[0].height + (st[1].height - st[0].height) * wB;
                out.clearcoat      = st[0].clearcoat + (st[1].clearcoat - st[0].clearcoat) * wB;
                out.clearcoatRough = st[0].clearcoatRough + (st[1].clearcoatRough - st[0].clearcoatRough) * wB;
                out.sssStrength    = st[0].sssStrength + (st[1].sssStrength - st[0].sssStrength) * wB;
                out.sssColor       = lerp(st[0].sssColor, st[1].sssColor, wB);
                out.sheen          = st[0].sheen + (st[1].sheen - st[0].sheen) * wB;
                out.emissive       = lerp(st[0].emissive, st[1].emissive, wB);
                out.normalStrength = std::max(st[0].normalStrength, st[1].normalStrength);
                out.normalEps      = st[0].normalEps;
                out.heightScale    = st[0].heightScale;
                st[dst & 1u] = out;
                break;
            }
            case SurfOpcode::PbrOpWetness: {
                float porosity = 0.55f, flatten = 0.65f;
                surfUnpackHalf2x16(w1, porosity, flatten);
                float w = static_cast<float>(im8) * (1.0f / 255.0f);
                if ((aux & 2u) != 0u) w *= clamp01(reg[sA].x);
                w = clamp01(w);
                auto& s = st[dst & 1u];
                const float darkExp = 1.0f + 0.65f * clamp01(porosity) * w;
                s.albedo = {
                    detPow(std::max(s.albedo.x, 1e-4f), darkExp),
                    detPow(std::max(s.albedo.y, 1e-4f), darkExp),
                    detPow(std::max(s.albedo.z, 1e-4f), darkExp)
                };
                const float rFactor = clamp01(w * (0.75f + 0.25f * clamp01(flatten)));
                s.roughness = s.roughness + (0.04f - s.roughness) * rFactor;
                s.clearcoat = clamp01(s.clearcoat + w * 0.85f);
                s.clearcoatRough = s.clearcoatRough + (0.04f - s.clearcoatRough) * w;
                s.height = s.height + (0.5f - s.height) * clamp01(w * flatten);
                break;
            }
            case SurfOpcode::PbrOpOxidize: {
                const Vec3 oxSrgb{
                    static_cast<float>(w1 & 0xFFu) * (1.0f / 255.0f),
                    static_cast<float>((w1 >> 8u) & 0xFFu) * (1.0f / 255.0f),
                    static_cast<float>((w1 >> 16u) & 0xFFu) * (1.0f / 255.0f)
                };
                const float str = static_cast<float>((w1 >> 24u) & 0xFFu) * (1.0f / 255.0f);
                const float oxRough = 0.04f + static_cast<float>(im8) * (0.94f / 255.0f);
                const float ox = clamp01(regChan(reg[sA], aux & 3u) * str);
                auto& s = st[dst & 1u];
                s.albedo    = lerp(s.albedo, srgbToLinearVec3(oxSrgb), ox);
                s.metallic  = s.metallic * (1.0f - ox * 0.92f);
                s.roughness = s.roughness + (oxRough - s.roughness) * ox;
                s.height    = clamp01(s.height + ox * 0.12f);
                break;
            }
            case SurfOpcode::PbrOpCoatSss: {
                auto& s = st[dst & 1u];
                const uint8_t sub = aux & 3u;
                const float m = ((aux & 4u) != 0u) ? clamp01(reg[sA].x) : 1.0f;
                if (sub == 0u) {
                    float cRough = 0.06f, dummy = 0.0f;
                    surfUnpackHalf2x16(w1, cRough, dummy);
                    s.clearcoat = clamp01((static_cast<float>(im8) * (1.0f / 255.0f)) * m);
                    s.clearcoatRough = clampf(cRough, 0.04f, 0.60f);
                } else if (sub == 1u) {
                    const Vec3 cSrgb{
                        static_cast<float>(w1 & 0xFFu) * (1.0f / 255.0f),
                        static_cast<float>((w1 >> 8u) & 0xFFu) * (1.0f / 255.0f),
                        static_cast<float>((w1 >> 16u) & 0xFFu) * (1.0f / 255.0f)
                    };
                    const float sssAmt = static_cast<float>((w1 >> 24u) & 0xFFu) * (1.0f / 255.0f);
                    s.sssColor = srgbToLinearVec3(cSrgb);
                    s.sssStrength = clamp01(sssAmt * m);
                    s.sheen = clamp01(static_cast<float>(im8) * (1.0f / 255.0f));
                } else if (sub == 2u) {
                    const Vec3 eSrgb{
                        static_cast<float>(w1 & 0xFFu) * (1.0f / 255.0f),
                        static_cast<float>((w1 >> 8u) & 0xFFu) * (1.0f / 255.0f),
                        static_cast<float>((w1 >> 16u) & 0xFFu) * (1.0f / 255.0f)
                    };
                    const float intens = static_cast<float>((w1 >> 24u) & 0xFFu) * (1.0f / 32.0f);
                    s.emissive += srgbToLinearVec3(eSrgb) * (intens * m);
                } else {
                    float albAmp = 0.0f, roughAmp = 0.0f;
                    surfUnpackHalf2x16(w1, albAmp, roughAmp);
                    const float hAmp = static_cast<float>(im8) * (2.0f / 255.0f);
                    s.albedo = s.albedo * clampf(1.0f + (reg[sA].x - 0.5f) * albAmp, 0.2f, 2.0f);
                    s.roughness = clampf(s.roughness + (reg[sB].x - 0.5f) * roughAmp, 0.04f, 0.98f);
                    s.height = clamp01(0.5f + (reg[sA].x - 0.5f) * hAmp);
                }
                break;
            }
            case SurfOpcode::NormalFromHeight: {
                float eps = 0.004f, hScale = 1.0f;
                surfUnpackHalf2x16(w1, eps, hScale);
                auto& s = st[dst & 1u];
                if ((aux & 1u) != 0u) s.height = reg[sA].x;
                s.normalStrength = static_cast<float>(im8) * (2.0f / 255.0f);
                s.normalEps = std::max(eps, 1e-4f);
                s.heightScale = hScale;
                break;
            }
        }
    }
    return st[0];
}

} // namespace

// =========================================================================
// SurfBuilder implementation
// =========================================================================
SurfBuilder::SurfBuilder(uint16_t seed, float coordScale) {
    prog_.header0 = static_cast<uint32_t>(seed) << 16u;
    prog_.header1 = std::bit_cast<uint32_t>(0.25f);
    prog_.header2 = std::bit_cast<uint32_t>(4.0f);
    prog_.header3 = std::bit_cast<uint32_t>(coordScale);
}

void SurfBuilder::emit(uint32_t w0, uint32_t w1) {
    if (count_ >= kSurfMaxInstructions) {
        overflowed_ = true;
        ++droppedCount_;
        return;
    }
    prog_.inst[count_].w0 = w0;
    prog_.inst[count_].w1 = w1;
    ++count_;
}

void SurfBuilder::setDefaultBumpStrength(float strength) noexcept {
    prog_.header1 = std::bit_cast<uint32_t>(std::max(strength, 0.0f));
}

void SurfBuilder::setTriplanarSharpness(float sharpness) noexcept {
    prog_.header2 = std::bit_cast<uint32_t>(clampf(sharpness, 0.25f, 32.0f));
}

uint8_t SurfBuilder::noiseFbm3(uint8_t dstReg, float scale, uint8_t octaves, float lacunarity,
                               float gain, int8_t posReg) {
    const uint8_t aux = static_cast<uint8_t>((std::clamp<int>(octaves, 1, 4) & 7) | (posReg >= 0 ? 8 : 0));
    const uint8_t sA  = posReg >= 0 ? static_cast<uint8_t>(posReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::NoiseFbm3, dstReg, sA, 0, aux, surfFloatToU8(gain)),
         surfPackHalf2x16(scale, lacunarity));
    return dstReg;
}

uint8_t SurfBuilder::noiseWorley3(uint8_t dstReg, float scale, float jitter, float seedOffset,
                                  int8_t posReg, uint8_t mode) {
    const uint8_t aux = static_cast<uint8_t>((mode & 7u) | (posReg >= 0 ? 8u : 0u));
    const uint8_t sA  = posReg >= 0 ? static_cast<uint8_t>(posReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::NoiseWorley3, dstReg, sA, 0, aux, surfFloatToU8(jitter)),
         surfPackHalf2x16(scale, seedOffset));
    return dstReg;
}

uint8_t SurfBuilder::noiseGaborAniso(uint8_t dstReg, float freq, float bandwidth, uint8_t dirMode,
                                     float anisoRatio, bool ringMode, int8_t posReg) {
    const uint8_t aux = static_cast<uint8_t>((dirMode & 3u) | (ringMode ? 4u : 0u) | (posReg >= 0 ? 8u : 0u));
    const uint8_t sA  = posReg >= 0 ? static_cast<uint8_t>(posReg & 7) : 0u;
    const int ratioStep = static_cast<int>(detFloor(std::max(0.0f, (anisoRatio - 1.0f) * 8.0f) + 0.5f));
    const uint8_t imm = static_cast<uint8_t>(std::clamp(ratioStep, 0, 255));
    emit(surfPackW0(SurfOpcode::NoiseGaborAniso, dstReg, sA, 0, aux, imm),
         surfPackHalf2x16(freq, bandwidth));
    return dstReg;
}

uint8_t SurfBuilder::patternCell(uint8_t dstReg, uint8_t patternMode, float scale, float aspect,
                                 float bevel, int8_t posReg) {
    const uint8_t aux = static_cast<uint8_t>((patternMode & 3u) | (posReg >= 0 ? 8u : 0u));
    const uint8_t sA  = posReg >= 0 ? static_cast<uint8_t>(posReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::PatternCell, dstReg, sA, 0, aux, surfFloatToU8(bevel)),
         surfPackHalf2x16(scale, aspect));
    return dstReg;
}

uint8_t SurfBuilder::domainWarp(uint8_t dstPosReg, float freq, float amp, uint8_t octaves,
                                uint8_t seedOff, int8_t srcPosReg) {
    const uint8_t aux = static_cast<uint8_t>((std::clamp<int>(octaves, 1, 3) & 7) | (srcPosReg >= 0 ? 8 : 0));
    const uint8_t sA  = srcPosReg >= 0 ? static_cast<uint8_t>(srcPosReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::DomainWarp, dstPosReg, sA, 0, aux, seedOff),
         surfPackHalf2x16(freq, amp));
    return dstPosReg;
}

uint8_t SurfBuilder::maskCurvature(uint8_t dstReg, float lo, float hi, bool concave,
                                   int8_t noiseReg, float noiseMod) {
    const uint8_t aux = static_cast<uint8_t>((concave ? 4u : 0u) | (noiseReg >= 0 ? 8u : 0u));
    const uint8_t sA  = noiseReg >= 0 ? static_cast<uint8_t>(noiseReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::MaskCurvature, dstReg, sA, 0, aux, surfFloatToU8(noiseMod)),
         surfPackHalf2x16(lo, hi));
    return dstReg;
}

uint8_t SurfBuilder::maskCreviceAo(uint8_t dstReg, float contrast, float bias,
                                   int8_t noiseReg, float noiseMod) {
    const uint8_t aux = static_cast<uint8_t>(noiseReg >= 0 ? 8u : 0u);
    const uint8_t sA  = noiseReg >= 0 ? static_cast<uint8_t>(noiseReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::MaskCreviceAo, dstReg, sA, 0, aux, surfFloatToU8(noiseMod)),
         surfPackHalf2x16(contrast, bias));
    return dstReg;
}

uint8_t SurfBuilder::maskSlopeHeight(uint8_t dstReg, float slopeMin, float yLo, float yHi,
                                     bool worldSpace, int8_t noiseReg, float noiseMod) {
    const bool useNoise = (noiseReg >= 0 && noiseMod > 1e-5f);
    const uint8_t aux = static_cast<uint8_t>((worldSpace ? 4u : 0u) | (useNoise ? 8u : 0u));
    const uint8_t sA  = useNoise ? static_cast<uint8_t>(noiseReg & 7) : 0u;
    uint8_t sB = 0u;
    if (useNoise) {
        const int q = static_cast<int>(detFloor(clamp01(noiseMod) * 15.0f + 0.5f));
        sB = static_cast<uint8_t>(std::clamp(q, 1, 15));
    }
    const uint8_t imm = surfFloatToU8(slopeMin * 0.5f + 0.5f);
    emit(surfPackW0(SurfOpcode::MaskSlopeHeight, dstReg, sA, sB, aux, imm),
         surfPackHalf2x16(yLo, yHi));
    return dstReg;
}

uint8_t SurfBuilder::maskThickness(uint8_t dstReg, float scatterDist, float minFloor, float power) {
    const int pStep = static_cast<int>(detFloor(std::max(0.0f, (power - 0.25f) * 50.0f) + 0.5f));
    const uint8_t imm = static_cast<uint8_t>(std::clamp(pStep, 0, 255));
    emit(surfPackW0(SurfOpcode::MaskThickness, dstReg, 0, 0, 0, imm),
         surfPackHalf2x16(scatterDist, minFloor));
    return dstReg;
}

uint8_t SurfBuilder::remapSmoothstep(uint8_t dstReg, uint8_t srcA, uint8_t chA, float lo, float hi, float gamma) {
    const int gStep = static_cast<int>(detFloor(std::max(0.0f, (gamma - 0.25f) * 64.0f) + 0.5f));
    const uint8_t imm = static_cast<uint8_t>(std::clamp(gStep, 0, 255));
    emit(surfPackW0(SurfOpcode::RemapCurve, dstReg, srcA, 0, static_cast<uint8_t>(chA & 3u), imm),
         surfPackHalf2x16(lo, hi));
    return dstReg;
}

uint8_t SurfBuilder::remapMul(uint8_t dstReg, uint8_t srcA, uint8_t chA, uint8_t srcB, float scale, float bias) {
    const uint8_t aux = static_cast<uint8_t>((chA & 3u) | (1u << 2u));
    emit(surfPackW0(SurfOpcode::RemapCurve, dstReg, srcA, srcB, aux, 0u),
         surfPackHalf2x16(scale, bias));
    return dstReg;
}

uint8_t SurfBuilder::remapAdd(uint8_t dstReg, uint8_t srcA, uint8_t chA, uint8_t srcB, float wA, float wB) {
    const uint8_t aux = static_cast<uint8_t>((chA & 3u) | (2u << 2u));
    emit(surfPackW0(SurfOpcode::RemapCurve, dstReg, srcA, srcB, aux, 0u),
         surfPackHalf2x16(wA, wB));
    return dstReg;
}

uint8_t SurfBuilder::remapInvert(uint8_t dstReg, uint8_t srcA, uint8_t chA) {
    const uint8_t aux = static_cast<uint8_t>((chA & 3u) | (3u << 2u));
    emit(surfPackW0(SurfOpcode::RemapCurve, dstReg, srcA, 0, aux, 0u), 0u);
    return dstReg;
}

void SurfBuilder::pbrLayerBase(uint8_t slot, const Vec3& albedoSrgb, float roughness, float metallic,
                               int8_t heightAlbReg, int8_t roughReg,
                               bool modHeight, bool modRough, bool modAlbedo) {
    uint8_t aux = 0u;
    if (heightAlbReg >= 0 && modHeight) aux |= 1u;
    if (roughReg >= 0 && modRough)      aux |= 2u;
    if (heightAlbReg >= 0 && modAlbedo) aux |= 4u;
    const uint8_t sA = heightAlbReg >= 0 ? static_cast<uint8_t>(heightAlbReg & 7) : 0u;
    const uint8_t sB = roughReg >= 0 ? static_cast<uint8_t>(roughReg & 7) : 0u;
    const float rNorm = clamp01((roughness - 0.04f) / 0.94f);
    emit(surfPackW0(SurfOpcode::PbrLayerBase, slot & 1u, sA, sB, aux, surfFloatToU8(metallic)),
         surfPackRgba8(albedoSrgb.x, albedoSrgb.y, albedoSrgb.z, rNorm));
}

void SurfBuilder::pbrLayerBlend(uint8_t outSlot, uint8_t maskReg, float maskStrength,
                                float heightBlendK, float heightBiasB, uint8_t chMask) {
    emit(surfPackW0(SurfOpcode::PbrLayerBlend, outSlot & 1u, maskReg, 0, chMask & 3u, surfFloatToU8(maskStrength)),
         surfPackHalf2x16(heightBlendK, heightBiasB));
}

void SurfBuilder::pbrOpWetness(uint8_t slot, float wetAmount, float porosity, float puddleFlatten, int8_t wetMaskReg) {
    const uint8_t aux = wetMaskReg >= 0 ? 2u : 1u;
    const uint8_t sA  = wetMaskReg >= 0 ? static_cast<uint8_t>(wetMaskReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::PbrOpWetness, slot & 1u, sA, 0, aux, surfFloatToU8(wetAmount)),
         surfPackHalf2x16(porosity, puddleFlatten));
}

void SurfBuilder::pbrOpOxidize(uint8_t slot, uint8_t maskReg, const Vec3& oxideSrgb,
                               float oxideRough, float strength, uint8_t chMask) {
    const float rNorm = clamp01((oxideRough - 0.04f) / 0.94f);
    emit(surfPackW0(SurfOpcode::PbrOpOxidize, slot & 1u, maskReg, 0, chMask & 3u, surfFloatToU8(rNorm)),
         surfPackRgba8(oxideSrgb.x, oxideSrgb.y, oxideSrgb.z, strength));
}

void SurfBuilder::pbrOpClearcoat(uint8_t slot, float clearcoat, float coatRough, int8_t maskReg) {
    const uint8_t aux = static_cast<uint8_t>(0u | (maskReg >= 0 ? 4u : 0u));
    const uint8_t sA  = maskReg >= 0 ? static_cast<uint8_t>(maskReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::PbrOpCoatSss, slot & 1u, sA, 0, aux, surfFloatToU8(clearcoat)),
         surfPackHalf2x16(coatRough, 0.0f));
}

void SurfBuilder::pbrOpSssSheen(uint8_t slot, const Vec3& sssSrgb, float sssStrength, float sheen, int8_t maskReg) {
    const uint8_t aux = static_cast<uint8_t>(1u | (maskReg >= 0 ? 4u : 0u));
    const uint8_t sA  = maskReg >= 0 ? static_cast<uint8_t>(maskReg & 7) : 0u;
    emit(surfPackW0(SurfOpcode::PbrOpCoatSss, slot & 1u, sA, 0, aux, surfFloatToU8(sheen)),
         surfPackRgba8(sssSrgb.x, sssSrgb.y, sssSrgb.z, sssStrength));
}

void SurfBuilder::pbrOpEmissive(uint8_t slot, const Vec3& emissiveSrgb, float intensity, int8_t maskReg) {
    const uint8_t aux = static_cast<uint8_t>(2u | (maskReg >= 0 ? 4u : 0u));
    const uint8_t sA  = maskReg >= 0 ? static_cast<uint8_t>(maskReg & 7) : 0u;
    const float iNorm = clamp01(intensity * (32.0f / 255.0f));
    emit(surfPackW0(SurfOpcode::PbrOpCoatSss, slot & 1u, sA, 0, aux, 0u),
         surfPackRgba8(emissiveSrgb.x, emissiveSrgb.y, emissiveSrgb.z, iNorm));
}

void SurfBuilder::pbrOpModulate(uint8_t slot, uint8_t srcAlbHeightReg, uint8_t srcRoughReg,
                                float albedoAmp, float roughAmp, float heightAmp) {
    const uint8_t imm = surfFloatToU8(heightAmp * 0.5f);
    emit(surfPackW0(SurfOpcode::PbrOpCoatSss, slot & 1u, srcAlbHeightReg, srcRoughReg, 3u, imm),
         surfPackHalf2x16(albedoAmp, roughAmp));
}

void SurfBuilder::normalFromHeight(uint8_t slot, float strength, float eps, float heightScale, int8_t heightRegOverride) {
    const uint8_t aux = heightRegOverride >= 0 ? 1u : 0u;
    const uint8_t sA  = heightRegOverride >= 0 ? static_cast<uint8_t>(heightRegOverride & 7) : 0u;
    const uint8_t imm = surfFloatToU8(strength * 0.5f);
    emit(surfPackW0(SurfOpcode::NormalFromHeight, slot & 1u, sA, 0, aux, imm),
         surfPackHalf2x16(eps, heightScale));
}

SurfProgram256 SurfBuilder::compile() const noexcept {
    SurfProgram256 out = prog_;
    out.header0 = (out.header0 & 0xFFFFFF00u) | (count_ & 0xFFu);
    return out;
}

// =========================================================================
// Exact Tangent-Space Normal Projection & CPU SurfProgram256 Evaluator
// =========================================================================
Vec3 computeTangentNormalFromHeightFn(
    const std::function<float(const Vec3&)>& heightFn,
    const Vec3& p,
    const Vec3& T,
    const Vec3& B,
    float strength,
    float eps) noexcept {
    const float e = std::max(eps, 1e-5f);
    const float inv2e = 0.5f / e;
    const float dh_dT = (heightFn(p + T * e) - heightFn(p - T * e)) * inv2e;
    const float dh_dB = (heightFn(p + B * e) - heightFn(p - B * e)) * inv2e;
    return normalize({-strength * dh_dT, -strength * dh_dB, 1.0f});
}

SurfEvalOutput evalSurfProgram(const SurfProgram256& prog, const SurfEvalInput& in, bool computeNormal) noexcept {
    const SurfVmState s = runSurfVmAt(prog, in, in.localPos);

    SurfEvalOutput out{};
    out.albedoLinear   = {std::max(s.albedo.x, 0.0f), std::max(s.albedo.y, 0.0f), std::max(s.albedo.z, 0.0f)};
    out.roughness      = clampf(s.roughness, 0.04f, 0.98f);
    out.metallic       = clamp01(s.metallic);
    out.ao             = clampf(in.creviceAo, 0.05f, 1.0f);
    out.height         = s.height;
    out.clearcoat      = clamp01(s.clearcoat);
    out.clearcoatRough = clampf(s.clearcoatRough, 0.04f, 0.60f);
    out.sssStrength    = clamp01(s.sssStrength);
    out.sssColor       = s.sssColor;
    out.sheen          = clamp01(s.sheen);
    out.emissiveLinear = s.emissive;

    const Vec3 N = normalize(in.localNormal);
    Vec3 T_raw = Vec3{in.localTangent.x, in.localTangent.y, in.localTangent.z} -
                 N * dot({in.localTangent.x, in.localTangent.y, in.localTangent.z}, N);
    Vec3 T = (lengthSq(T_raw) > 1e-10f)
                 ? normalize(T_raw)
                 : normalize(cross((std::fabs(N.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, N));
    const Vec3 B = cross(N, T) * (in.localTangent.w < 0.0f ? -1.0f : 1.0f);

    if (computeNormal && s.normalStrength > 1e-4f) {
        const float e = std::max(s.normalEps, 1e-4f);
        const float inv2e = 0.5f / e;
        const float hTp = runSurfVmAt(prog, in, in.localPos + T * e).height * s.heightScale;
        const float hTm = runSurfVmAt(prog, in, in.localPos - T * e).height * s.heightScale;
        const float hBp = runSurfVmAt(prog, in, in.localPos + B * e).height * s.heightScale;
        const float hBm = runSurfVmAt(prog, in, in.localPos - B * e).height * s.heightScale;
        float dh_dT = (hTp - hTm) * inv2e;
        float dh_dB = (hBp - hBm) * inv2e;
        // Clamp extreme numerical slopes while keeping analytical slopes exact
        dh_dT = clampf(dh_dT, -4.0f, 4.0f);
        dh_dB = clampf(dh_dB, -4.0f, 4.0f);
        out.normalTS = normalize({-s.normalStrength * dh_dT, -s.normalStrength * dh_dB, 1.0f});
        out.normalLocal = normalize(T * out.normalTS.x + B * out.normalTS.y + N * out.normalTS.z);
    } else {
        out.normalTS = {0.0f, 0.0f, 1.0f};
        out.normalLocal = N;
    }
    return out;
}

// =========================================================================
// 8 Genre-Neutral Physical Material Presets (0 Bytes External Textures!)
// =========================================================================
const char* surfPresetName(SurfPreset preset) noexcept {
    switch (preset) {
        case SurfPreset::BrushedAluminum:        return "brushed_aluminum";
        case SurfPreset::WornPaintedCastIron:    return "worn_painted_cast_iron";
        case SurfPreset::NaturalWoodGrain:       return "natural_wood_grain";
        case SurfPreset::PorousBasaltConcrete:   return "porous_basalt_concrete";
        case SurfPreset::WetAsphaltStone:        return "wet_asphalt_stone";
        case SurfPreset::AutomotiveClearcoat:    return "automotive_clearcoat";
        case SurfPreset::TranslucentJadeOrganic: return "translucent_jade_organic";
        case SurfPreset::WovenTextileCeramic:    return "woven_textile_ceramic";
        default:                                 return "unknown";
    }
}

SurfProgram256 makeSurfPreset(SurfPreset preset, uint16_t seed) noexcept {
    SurfBuilder s(seed, 1.0f);
    switch (preset) {
        case SurfPreset::BrushedAluminum: {
            // Anisotropic Gabor hairline brushing + fine micro-grain + subtle convex edge polish
            s.noiseGaborAniso(0, 26.0f, 0.55f, 0u, 14.0f, false);
            s.noiseFbm3(1, 8.0f, 3, 2.05f, 0.5f);
            s.maskCurvature(2, 0.15f, 0.65f, false, 1, 0.20f);
            s.pbrLayerBase(0, {0.74f, 0.77f, 0.81f}, 0.27f, 0.96f, 0, 1, true, true, true);
            s.pbrLayerBase(1, {0.90f, 0.92f, 0.95f}, 0.14f, 0.98f, 0, 0, true, false, false);
            s.pbrLayerBlend(0, 2, 0.75f, 0.18f, 0.08f);
            s.normalFromHeight(0, 0.14f, 0.004f, 0.015f);
            break;
        }
        case SurfPreset::WornPaintedCastIron: {
            // Coated cast metal: C18 Curvature chips paint off edges to bare metal + CreviceAO cavity grime
            s.noiseWorley3(0, 18.0f, 0.88f, 1.0f);
            s.noiseFbm3(1, 7.5f, 3, 2.03f, 0.5f);
            s.maskCurvature(2, 0.14f, 0.58f, false, 1, 0.35f);
            s.maskCreviceAo(3, 1.35f, 0.05f, 1, 0.25f);
            // Slot 0: industrial teal-slate powder coat; Slot 1: exposed cast iron on convex edges
            s.pbrLayerBase(0, {0.16f, 0.28f, 0.34f}, 0.48f, 0.06f, 1, 0, true, true, true);
            s.pbrLayerBase(1, {0.62f, 0.65f, 0.70f}, 0.24f, 0.95f, 0, 1, true, false, true);
            s.pbrLayerBlend(0, 2, 0.95f, 0.12f, 0.10f);
            // Cavity dirt & rust oxidation in crevices
            s.pbrOpOxidize(0, 3, {0.22f, 0.14f, 0.09f}, 0.88f, 0.85f);
            s.normalFromHeight(0, 0.24f, 0.004f, 0.020f);
            break;
        }
        case SurfPreset::NaturalWoodGrain: {
            // Domain-warped concentric wood rings + anisotropic Gabor fiber grain
            s.domainWarp(0, 2.8f, 0.16f, 2, 3);
            s.noiseGaborAniso(1, 16.0f, 0.65f, 1u, 10.0f, true, 0);
            s.noiseFbm3(2, 12.0f, 3, 2.05f, 0.5f, 0);
            s.remapAdd(3, 1, 0, 2, 0.68f, 0.32f);
            s.pbrLayerBase(0, {0.34f, 0.20f, 0.10f}, 0.56f, 0.0f, 3, 2, true, true, false);
            s.pbrLayerBase(1, {0.62f, 0.41f, 0.21f}, 0.42f, 0.0f, 1, 1, true, false, false);
            s.pbrLayerBlend(0, 3, 0.90f, 0.22f, 0.0f);
            s.pbrOpClearcoat(0, 0.22f, 0.18f);
            s.normalFromHeight(0, 0.18f, 0.004f, 0.018f);
            break;
        }
        case SurfPreset::PorousBasaltConcrete: {
            // Mineral aggregate: Worley pores + multi-octave FBM + crevice dust
            s.noiseFbm3(0, 8.0f, 4, 2.10f, 0.52f);
            s.noiseWorley3(1, 22.0f, 0.92f, 5.0f);
            s.maskCurvature(2, 0.20f, 0.72f, false, 0, 0.25f);
            s.maskCreviceAo(3, 1.50f, 0.0f, 0, 0.20f);
            s.remapMul(4, 0, 0, 1, 1.0f, 0.05f);
            s.pbrLayerBase(0, {0.33f, 0.32f, 0.30f}, 0.84f, 0.02f, 4, 1, true, true, true);
            s.pbrLayerBase(1, {0.52f, 0.51f, 0.48f}, 0.72f, 0.02f, 0, 0, true, false, false);
            s.pbrLayerBlend(0, 2, 0.65f, 0.20f, 0.05f);
            s.pbrOpOxidize(0, 3, {0.13f, 0.12f, 0.11f}, 0.92f, 0.75f);
            s.normalFromHeight(0, 0.36f, 0.004f, 0.024f);
            break;
        }
        case SurfPreset::WetAsphaltStone: {
            // Dark porous asphalt/stone + puddle wetness mask (albedo darkening + rough->0.04 + F0 clearcoat)
            s.noiseWorley3(0, 28.0f, 0.90f, 9.0f);
            s.noiseFbm3(1, 4.2f, 3, 2.02f, 0.5f);
            s.maskSlopeHeight(2, 0.15f, -2.0f, 2.0f, false, 1, 0.30f);
            s.remapSmoothstep(3, 1, 0, 0.34f, 0.64f, 1.0f);
            s.remapMul(4, 2, 0, 3, 1.0f, 0.25f);
            s.pbrLayerBase(0, {0.26f, 0.27f, 0.29f}, 0.78f, 0.02f, 0, 1, true, true, true);
            s.pbrOpWetness(0, 0.92f, 0.75f, 0.78f, 4);
            s.normalFromHeight(0, 0.26f, 0.004f, 0.018f);
            break;
        }
        case SurfPreset::AutomotiveClearcoat: {
            // Metallic flake car paint + crisp high-gloss dielectric clearcoat lacquer
            s.noiseWorley3(0, 48.0f, 0.95f, 13.0f);
            s.noiseFbm3(1, 6.0f, 2, 2.0f, 0.5f);
            s.pbrLayerBase(0, {0.58f, 0.07f, 0.11f}, 0.24f, 0.72f, 0, 1, false, true, true);
            s.pbrOpClearcoat(0, 0.98f, 0.05f);
            s.normalFromHeight(0, 0.04f, 0.004f, 0.008f);
            break;
        }
        case SurfPreset::TranslucentJadeOrganic: {
            // C18 Thickness-driven Subsurface Scattering (Thin-Translucency) + domain-warped mineral veins
            s.domainWarp(0, 3.2f, 0.14f, 2, 7);
            s.noiseFbm3(1, 6.5f, 3, 2.05f, 0.5f, 0);
            s.maskThickness(2, 0.72f, 0.18f, 1.25f);
            s.pbrLayerBase(0, {0.16f, 0.56f, 0.40f}, 0.22f, 0.0f, 1, 1, true, true, true);
            s.pbrLayerBase(1, {0.42f, 0.78f, 0.60f}, 0.16f, 0.0f, 1, 1, true, false, false);
            s.pbrLayerBlend(0, 2, 0.60f, 0.28f, 0.0f);
            s.pbrOpSssSheen(0, {0.38f, 0.88f, 0.58f}, 0.95f, 0.08f, 2);
            s.pbrOpClearcoat(0, 0.42f, 0.12f);
            s.normalFromHeight(0, 0.08f, 0.004f, 0.012f);
            break;
        }
        case SurfPreset::WovenTextileCeramic:
        default: {
            // Triplanar interlocking woven pattern + fiber roughness + subtle sheen
            s.patternCell(0, 0u, 18.0f, 1.0f, 0.14f);
            s.noiseFbm3(1, 5.0f, 3, 2.0f, 0.5f);
            s.maskCreviceAo(2, 1.25f, 0.0f, 1, 0.20f);
            s.pbrLayerBase(0, {0.68f, 0.60f, 0.48f}, 0.84f, 0.0f, 0, 1, true, true, false);
            s.pbrLayerBase(1, {0.46f, 0.34f, 0.26f}, 0.90f, 0.0f, 0, 1, true, false, false);
            s.pbrLayerBlend(0, 0, 0.65f, 0.25f, 0.0f);
            s.pbrOpOxidize(0, 2, {0.18f, 0.15f, 0.12f}, 0.94f, 0.45f);
            s.pbrOpSssSheen(0, {0.75f, 0.68f, 0.58f}, 0.15f, 0.65f);
            s.normalFromHeight(0, 0.30f, 0.003f, 0.016f);
            break;
        }
    }
    return s.compile();
}

// Genre-neutral physical equivalents for legacy matId 0..9 (zero fantasy identifiers in engine/modules/geo)
SurfProgram256 makeLegacyPhysicalPreset(uint8_t matId, uint16_t seed) noexcept {
    SurfBuilder s(seed, 1.0f);
    switch (matId) {
        case 0: { // Matte brushed dark alloy + edge wear + crevice grime
            s.noiseGaborAniso(0, 28.0f, 0.6f, 1u, 10.0f, false);
            s.noiseWorley3(1, 24.0f, 0.85f, 1.0f);
            s.maskCurvature(2, 0.18f, 0.72f, false, 0, 0.25f);
            s.maskCreviceAo(3, 1.4f, 0.0f);
            s.pbrLayerBase(0, {0.32f, 0.35f, 0.39f}, 0.36f, 0.86f, 1, 0, true, true, true);
            s.pbrLayerBase(1, {0.74f, 0.77f, 0.81f}, 0.20f, 0.96f, 0, 0, true, false, false);
            s.pbrLayerBlend(0, 2, 0.80f, 0.15f, 0.05f);
            s.pbrOpOxidize(0, 3, {0.16f, 0.15f, 0.14f}, 0.72f, 0.45f);
            s.normalFromHeight(0, 0.22f, 0.004f, 0.018f);
            break;
        }
        case 1: { // Burnished brass/bronze alloy
            s.noiseFbm3(0, 22.0f, 3, 2.0f, 0.5f);
            s.maskCurvature(1, 0.18f, 0.72f, false);
            s.maskCreviceAo(2, 1.4f, 0.0f);
            s.pbrLayerBase(0, {0.86f, 0.73f, 0.40f}, 0.26f, 0.92f, 0, 0, true, true, true);
            s.pbrLayerBase(1, {0.96f, 0.88f, 0.62f}, 0.16f, 0.97f, 0, 0, true, false, false);
            s.pbrLayerBlend(0, 1, 0.70f, 0.20f, 0.05f);
            s.pbrOpOxidize(0, 2, {0.50f, 0.42f, 0.26f}, 0.62f, 0.55f);
            s.normalFromHeight(0, 0.12f, 0.004f, 0.012f);
            break;
        }
        case 2: { // Dyed woven textile
            s.patternCell(0, 0u, 28.0f, 1.0f, 0.14f);
            s.noiseFbm3(1, 10.0f, 3, 2.0f, 0.5f);
            s.pbrLayerBase(0, {0.62f, 0.20f, 0.21f}, 0.84f, 0.02f, 0, 1, true, true, true);
            s.pbrOpSssSheen(0, {0.72f, 0.30f, 0.28f}, 0.10f, 0.60f);
            s.normalFromHeight(0, 0.22f, 0.003f, 0.014f);
            break;
        }
        case 3: { // Pebbled matte hide/elastomer
            s.noiseWorley3(0, 42.0f, 0.90f, 3.0f);
            s.noiseFbm3(1, 12.0f, 3, 2.0f, 0.5f);
            s.maskCurvature(2, 0.18f, 0.72f, false);
            s.pbrLayerBase(0, {0.32f, 0.26f, 0.22f}, 0.62f, 0.04f, 0, 1, true, true, true);
            s.pbrLayerBase(1, {0.46f, 0.38f, 0.31f}, 0.48f, 0.04f, 0, 1, true, false, false);
            s.pbrLayerBlend(0, 2, 0.65f, 0.18f, 0.05f);
            s.normalFromHeight(0, 0.26f, 0.003f, 0.016f);
            break;
        }
        case 4: { // Dark fractured mineral with thermal fissures
            s.noiseWorley3(0, 8.5f, 0.90f, 7.0f);
            s.noiseFbm3(1, 16.0f, 3, 2.0f, 0.5f);
            s.remapSmoothstep(2, 0, 2, 0.068f, 0.012f, 1.0f);
            s.pbrLayerBase(0, {0.24f, 0.23f, 0.25f}, 0.48f, 0.50f, 1, 1, true, true, true);
            s.pbrOpEmissive(0, {0.98f, 0.52f, 0.18f}, 1.4f, 2);
            s.normalFromHeight(0, 0.28f, 0.004f, 0.020f);
            break;
        }
        case 5: { // Incandescent thermal seam surface
            s.noiseWorley3(0, 14.0f, 0.90f, 11.0f);
            s.remapSmoothstep(1, 0, 2, 0.22f, 0.02f, 1.0f);
            s.pbrLayerBase(0, {0.96f, 0.62f, 0.24f}, 0.38f, 0.05f, 0, 0, true, false, false);
            s.pbrOpEmissive(0, {0.98f, 0.72f, 0.32f}, 2.2f, 1);
            s.normalFromHeight(0, 0.20f, 0.004f, 0.016f);
            break;
        }
        case 6: { // Weathered porous granite with upward organic deposit
            s.noiseWorley3(0, 24.0f, 0.90f, 13.0f);
            s.noiseFbm3(1, 12.0f, 4, 2.0f, 0.5f);
            s.maskSlopeHeight(2, 0.45f, 0.10f, 0.60f, false, 1, 0.35f);
            s.maskCreviceAo(3, 1.35f, 0.0f);
            s.pbrLayerBase(0, {0.54f, 0.53f, 0.51f}, 0.86f, 0.02f, 1, 0, true, true, true);
            s.pbrLayerBase(1, {0.31f, 0.48f, 0.26f}, 0.92f, 0.0f, 0, 1, true, false, false);
            s.pbrLayerBlend(0, 2, 0.78f, 0.22f, 0.05f);
            s.pbrOpOxidize(0, 3, {0.22f, 0.21f, 0.20f}, 0.92f, 0.40f);
            s.normalFromHeight(0, 0.32f, 0.004f, 0.022f);
            break;
        }
        case 7: { // Warm emissive core
            s.noiseFbm3(0, 14.0f, 3, 2.0f, 0.5f);
            s.pbrLayerBase(0, {0.98f, 0.82f, 0.48f}, 0.35f, 0.0f, 0, 0, false, false, false);
            s.pbrOpEmissive(0, {0.98f, 0.82f, 0.48f}, 1.8f, 0);
            break;
        }
        case 8: { // Polished high-metallic layered brushed alloy
            s.noiseGaborAniso(0, 32.0f, 0.50f, 1u, 16.0f, false);
            s.maskCurvature(1, 0.15f, 0.70f, false);
            s.pbrLayerBase(0, {0.72f, 0.75f, 0.79f}, 0.18f, 0.95f, 0, 0, true, true, true);
            s.pbrLayerBase(1, {0.92f, 0.94f, 0.97f}, 0.10f, 0.98f, 0, 0, true, false, false);
            s.pbrLayerBlend(0, 1, 0.85f, 0.16f, 0.05f);
            s.normalFromHeight(0, 0.10f, 0.004f, 0.012f);
            break;
        }
        default: { // 9: Layered organic composite shell
            s.noiseWorley3(0, 30.0f, 0.88f, 19.0f);
            s.noiseFbm3(1, 18.0f, 3, 2.0f, 0.5f);
            s.maskCurvature(2, 0.18f, 0.72f, false);
            s.pbrLayerBase(0, {0.34f, 0.36f, 0.40f}, 0.58f, 0.22f, 0, 1, true, true, true);
            s.pbrLayerBase(1, {0.69f, 0.65f, 0.59f}, 0.40f, 0.45f, 0, 1, true, false, false);
            s.pbrLayerBlend(0, 2, 0.72f, 0.18f, 0.05f);
            s.normalFromHeight(0, 0.24f, 0.004f, 0.018f);
            break;
        }
    }
    return s.compile();
}

// =========================================================================
// Deterministic Patch Baker (1T == 8T & x86_64 == ARM64 bit-exact)
// =========================================================================
BakedSurfMapsRgba8 bakeSurfProgramPatchRgba8(
    const SurfProgram256& prog,
    uint32_t width,
    uint32_t height,
    int numThreads) {
    BakedSurfMapsRgba8 out{};
    out.width = width;
    out.height = height;
    const size_t nPix = static_cast<size_t>(width) * static_cast<size_t>(height);
    out.albedoSrgb.resize(nPix * 4u, 255u);
    out.normalLin.resize(nPix * 4u, 255u);
    out.ormLin.resize(nPix * 4u, 255u);

    const int nT = std::clamp(numThreads, 1, 8);
    const float invW = 1.0f / static_cast<float>(std::max(width, 1u));
    const float invH = 1.0f / static_cast<float>(std::max(height, 1u));

    auto workerFn = [&](uint32_t yBegin, uint32_t yEnd) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            const float v = (static_cast<float>(y) + 0.5f) * invH;
            for (uint32_t x = 0u; x < width; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) * invW;
                // Map (u, v) onto a gently domed physical test patch so curvature, AO, and thickness vary smoothly
                const float du = u - 0.5f;
                const float dv = v - 0.5f;
                const float r2 = du * du + dv * dv;
                SurfEvalInput in{};
                in.localPos     = {du * 0.8f, 0.25f * (0.5f - r2), dv * 0.8f};
                in.localNormal  = normalize({du * 0.6f, 1.0f, dv * 0.6f});
                in.localTangent = {1.0f, 0.0f, 0.0f, 1.0f};
                in.worldPos     = in.localPos;
                in.worldNormal  = in.localNormal;
                in.curvature    = clampf(0.55f - 2.2f * r2, -0.6f, 0.7f);
                in.creviceAo    = clampf(0.35f + 1.2f * (0.5f - std::fabs(du)), 0.15f, 1.0f);
                in.thickness    = clampf(0.15f + 1.4f * (0.5f - r2), 0.08f, 0.95f);

                const SurfEvalOutput ev = evalSurfProgram(prog, in, true);
                const size_t idx = (static_cast<size_t>(y) * width + x) * 4u;

                out.albedoSrgb[idx + 0u] = surfFloatToU8(linearToSrgbScalar(ev.albedoLinear.x));
                out.albedoSrgb[idx + 1u] = surfFloatToU8(linearToSrgbScalar(ev.albedoLinear.y));
                out.albedoSrgb[idx + 2u] = surfFloatToU8(linearToSrgbScalar(ev.albedoLinear.z));
                out.albedoSrgb[idx + 3u] = 255u;

                out.normalLin[idx + 0u] = surfFloatToU8(ev.normalTS.x * 0.5f + 0.5f);
                out.normalLin[idx + 1u] = surfFloatToU8(ev.normalTS.y * 0.5f + 0.5f);
                out.normalLin[idx + 2u] = surfFloatToU8(ev.normalTS.z * 0.5f + 0.5f);
                out.normalLin[idx + 3u] = 255u;

                out.ormLin[idx + 0u] = surfFloatToU8(ev.ao);
                out.ormLin[idx + 1u] = surfFloatToU8(ev.roughness);
                out.ormLin[idx + 2u] = surfFloatToU8(ev.metallic);
                out.ormLin[idx + 3u] = surfFloatToU8(ev.clearcoat);
            }
        }
    };

    if (nT == 1 || height < 16u) {
        workerFn(0u, height);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nT));
        for (int t = 0; t < nT; ++t) {
            const uint32_t y0 = (static_cast<uint32_t>(t) * height) / static_cast<uint32_t>(nT);
            const uint32_t y1 = (static_cast<uint32_t>(t + 1) * height) / static_cast<uint32_t>(nT);
            threads.emplace_back(workerFn, y0, y1);
        }
        for (auto& th : threads) th.join();
    }

    return out;
}

} // namespace ae::surf
