// engine/modules/geo/src/bc7_encoder.cpp
// Pure C++23 Zero-Dependency Deterministic Fast BC7 Encoder & Decoder (Mode 6 + Mode 1)
//   - 100% pure 64-bit integer arithmetic (ZERO floats in encoder, ZERO libm calls)
//   - 0-bit identical across 1T == 8T, Clang 18 == GCC 13, and x86_64 == ARM64!
//   - Khronos Data Format Specification v1.3 compliant 128-bit BC7 blocks.

#include "ae/geo/bc7_encoder.hpp"
#include "ae/geo/math.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>

namespace ae::geo {

namespace {

// Khronos BC7 exact interpolation weight tables (2-bit, 3-bit, 4-bit)
constexpr uint32_t kWeight2[4] = {
    0u, 21u, 43u, 64u
};

constexpr uint32_t kWeight4[16] = {
    0u, 4u, 9u, 13u, 17u, 21u, 26u, 30u,
    34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u
};

constexpr uint32_t kWeight3[8] = {
    0u, 9u, 18u, 27u, 37u, 46u, 55u, 64u
};

// Standard Khronos BC7 3-subset partition table (all 64 partitions, 16 texels each, values in {0, 1, 2})
// Exact entries from Khronos ARB_texture_compression_bptc Table.P3 / Data Format Spec v1.3
constexpr uint8_t kPartition3Table[64][16] = {
    {0,0,1,1,0,0,1,1,0,2,2,1,2,2,2,2}, {0,0,0,1,0,0,1,1,2,2,1,1,2,2,2,1},
    {0,0,0,0,2,0,0,1,2,2,1,1,2,2,1,1}, {0,2,2,2,0,0,2,2,0,0,1,1,0,1,1,1},
    {0,0,0,0,0,0,0,0,1,1,2,2,1,1,2,2}, {0,0,1,1,0,0,1,1,0,0,2,2,0,0,2,2},
    {0,0,2,2,0,0,2,2,1,1,1,1,1,1,1,1}, {0,0,1,1,0,0,1,1,2,2,1,1,2,2,1,1},
    {0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2}, {0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2},
    {0,0,0,0,1,1,1,1,2,2,2,2,2,2,2,2}, {0,0,1,2,0,0,1,2,0,0,1,2,0,0,1,2},
    {0,1,1,2,0,1,1,2,0,1,1,2,0,1,1,2}, {0,1,2,2,0,1,2,2,0,1,2,2,0,1,2,2},
    {0,0,1,1,0,1,1,2,1,1,2,2,1,2,2,2}, {0,0,1,1,2,0,0,1,2,2,0,0,2,2,2,0},
    {0,0,0,1,0,0,1,1,0,1,1,2,1,1,2,2}, {0,1,1,1,0,0,1,1,2,0,0,1,2,2,0,0},
    {0,0,0,0,1,1,2,2,1,1,2,2,1,1,2,2}, {0,0,2,2,0,0,2,2,0,0,2,2,1,1,1,1},
    {0,1,1,1,0,1,1,1,0,2,2,2,0,2,2,2}, {0,0,0,1,0,0,0,1,2,2,2,1,2,2,2,1},
    {0,0,0,0,0,0,1,1,0,1,2,2,0,1,2,2}, {0,0,0,0,1,1,0,0,2,2,1,0,2,2,1,0},
    {0,1,2,2,0,1,2,2,0,0,1,1,0,0,0,0}, {0,0,1,2,0,0,1,2,1,1,2,2,2,2,2,2},
    {0,1,1,0,1,2,2,1,1,2,2,1,0,1,1,0}, {0,0,0,0,0,1,1,0,1,2,2,1,1,2,2,1},
    {0,0,2,2,1,1,0,2,1,1,0,2,0,0,2,2}, {0,1,1,0,0,1,1,0,2,0,0,2,2,2,2,2},
    {0,0,1,1,0,1,2,2,0,1,2,2,0,0,1,1}, {0,0,0,0,2,0,0,0,2,2,1,1,2,2,2,1},
    {0,0,0,0,0,0,0,2,1,1,2,2,1,2,2,2}, {0,2,2,2,0,0,2,2,0,0,1,2,0,0,1,1},
    {0,0,1,1,0,0,1,2,0,0,2,2,0,2,2,2}, {0,1,2,0,0,1,2,0,0,1,2,0,0,1,2,0},
    {0,0,0,0,1,1,1,1,2,2,2,2,0,0,0,0}, {0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0},
    {0,1,2,0,2,0,1,2,1,2,0,1,0,1,2,0}, {0,0,1,1,2,2,0,0,1,1,2,2,0,0,1,1},
    {0,0,1,1,1,1,2,2,2,2,0,0,0,0,1,1}, {0,1,0,1,0,1,0,1,2,2,2,2,2,2,2,2},
    {0,0,0,0,0,0,0,0,2,1,2,1,2,1,2,1}, {0,0,2,2,1,1,2,2,0,0,2,2,1,1,2,2},
    {0,0,2,2,0,0,1,1,0,0,2,2,0,0,1,1}, {0,2,2,0,1,2,2,1,0,2,2,0,1,2,2,1},
    {0,1,0,1,2,2,2,2,2,2,2,2,0,1,0,1}, {0,0,0,0,2,1,2,1,2,1,2,1,2,1,2,1},
    {0,1,0,1,0,1,0,1,0,1,0,1,2,2,2,2}, {0,2,2,2,0,1,1,1,0,2,2,2,0,1,1,1},
    {0,0,0,2,1,1,1,2,0,0,0,2,1,1,1,2}, {0,0,0,0,2,1,1,2,2,1,1,2,2,1,1,2},
    {0,2,2,2,0,1,1,1,0,1,1,1,0,2,2,2}, {0,0,0,2,1,1,1,2,1,1,1,2,0,0,0,2},
    {0,1,1,0,0,1,1,0,0,1,1,0,2,2,2,2}, {0,0,0,0,0,0,0,0,2,1,1,2,2,1,1,2},
    {0,1,1,0,0,1,1,0,2,2,2,2,2,2,2,2}, {0,0,2,2,0,0,1,1,0,0,1,1,0,0,2,2},
    {0,0,2,2,1,1,2,2,1,1,2,2,0,0,2,2}, {0,0,0,0,0,0,0,0,0,0,0,0,2,1,1,2},
    {0,0,0,2,0,0,0,1,0,0,0,2,0,0,0,1}, {0,2,2,2,1,2,2,2,0,2,2,2,1,2,2,2},
    {0,1,0,1,2,2,2,2,2,2,2,2,2,2,2,2}, {0,1,1,1,2,0,1,1,2,2,0,1,2,2,2,0}
};

// Standard Khronos BC7 anchor indices for subset 1 and subset 2 of 3-subset partitions (0..63)
constexpr uint8_t kAnchorIndex3_1[64] = {
     3, 3,15,15, 8, 3,15,15,  8, 8, 6, 6, 6, 5, 3, 3,
     3, 3, 8,15, 3, 3, 6,10,  5, 8, 8, 6, 8, 5,15,15,
     8,15, 3, 5, 6,10, 8,15, 15, 3,15, 5,15,15,15,15,
     3,15, 5, 5, 5, 8, 5,10,  5,10, 8,13,15,12, 3, 3
};

constexpr uint8_t kAnchorIndex3_2[64] = {
    15, 8, 8, 3,15,15, 3, 8, 15,15,15,15,15,15,15, 8,
    15, 8,15, 3,15, 8,15, 8,  3,15, 6,10,15,15,10, 8,
    15, 3,15,10,10, 8, 9,10,  6,15, 8,15, 3, 6, 6, 8,
    15, 3,15,15,15,15,15,15, 15,15,15,15, 3,15,15, 8
};

inline void applyBc7Rotation(uint8_t rgba[4], uint32_t rot) noexcept {
    if (rot == 1u) {
        std::swap(rgba[0], rgba[3]);
    } else if (rot == 2u) {
        std::swap(rgba[1], rgba[3]);
    } else if (rot == 3u) {
        std::swap(rgba[2], rgba[3]);
    }
}

// Standard Khronos BC7 2-subset partition table (all 64 partitions, 16-bit mask: bit i = subset of pixel i)
// Exact bitmasks from Khronos Data Format Spec v1.3 Table "2-subset partition table"
constexpr uint16_t kPartition2Masks[64] = {
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u
};

// Standard Khronos BC7 anchor index for subset 1 of 2-subset partitions (0..63)
constexpr uint8_t kAnchorIndex2[64] = {
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15,  2,  8,  2,  2,  8,  8, 15,
     2,  8,  2,  2,  8,  8,  2,  2,
    15, 15,  6,  8,  2,  8, 15, 15,
     2,  8,  2,  2,  2, 15, 15,  6,
     6,  2,  6,  8, 15, 15,  2,  2,
    15, 15, 15, 15, 15,  2,  2, 15
};

inline uint8_t interpByte(uint8_t e0, uint8_t e1, uint32_t w) noexcept {
    return static_cast<uint8_t>(((64u - w) * static_cast<uint32_t>(e0) + w * static_cast<uint32_t>(e1) + 32u) >> 6u);
}

inline uint8_t clampByteI64(int64_t v) noexcept {
    if (v <= 0) return 0u;
    if (v >= 255) return 255u;
    return static_cast<uint8_t>(v);
}

// LSB-first 128-bit writer
struct BitWriter128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;
    uint32_t pos = 0u;

    void write(uint32_t val, uint32_t bits) noexcept {
        const uint64_t mask = (bits >= 64u) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1u);
        const uint64_t v = static_cast<uint64_t>(val) & mask;
        if (pos < 64u) {
            lo |= (v << pos);
            if (pos + bits > 64u) {
                hi |= (v >> (64u - pos));
            }
        } else {
            hi |= (v << (pos - 64u));
        }
        pos += bits;
    }

    void flush(uint8_t out16[16]) const noexcept {
        for (int i = 0; i < 8; ++i) out16[i]     = static_cast<uint8_t>((lo >> (i * 8)) & 0xFFu);
        for (int i = 0; i < 8; ++i) out16[8 + i] = static_cast<uint8_t>((hi >> (i * 8)) & 0xFFu);
    }
};

// LSB-first 128-bit reader
struct BitReader128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;
    uint32_t pos = 0u;

    explicit BitReader128(const uint8_t in16[16]) noexcept {
        for (int i = 0; i < 8; ++i) lo |= (static_cast<uint64_t>(in16[i]) << (i * 8));
        for (int i = 0; i < 8; ++i) hi |= (static_cast<uint64_t>(in16[8 + i]) << (i * 8));
    }

    uint32_t read(uint32_t bits) noexcept {
        uint64_t v = 0u;
        if (pos < 64u) {
            v = lo >> pos;
            if (pos + bits > 64u) {
                v |= (hi << (64u - pos));
            }
        } else {
            v = hi >> (pos - 64u);
        }
        pos += bits;
        const uint64_t mask = (bits >= 64u) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1u);
        return static_cast<uint32_t>(v & mask);
    }
};

inline uint8_t snapWithParity(uint8_t v, uint8_t p) noexcept {
    if ((v & 1u) == p) return v;
    if (v == 0u) return 1u;
    if (v == 255u) return 254u;
    // Deterministic bias toward center (keeps range well-conditioned)
    return (v < 128u) ? static_cast<uint8_t>(v + 1u) : static_cast<uint8_t>(v - 1u);
}

// Snap 8-bit target to nearest 6-bit Mode 1 endpoint with shared p-bit:
// decoded8(q6, p) = ((q6 << 2) | (p << 1) | (q6 >> 5))
inline uint8_t quantizeMode1Ep(uint8_t v, uint8_t p) noexcept {
    int32_t bestQ = 0;
    int32_t bestErr = 10000;
    // Narrow search around v >> 2
    int32_t approx = static_cast<int32_t>(v >> 2u);
    int32_t qLo = std::max(0, approx - 2);
    int32_t qHi = std::min(63, approx + 2);
    for (int32_t q = qLo; q <= qHi; ++q) {
        const int32_t dec = (q << 2) | (static_cast<int32_t>(p) << 1) | (q >> 5);
        const int32_t d = dec - static_cast<int32_t>(v);
        const int32_t e = d * d;
        if (e < bestErr) {
            bestErr = e;
            bestQ = q;
        }
    }
    return static_cast<uint8_t>(bestQ);
}

inline uint8_t decodeMode1Ep(uint8_t q6, uint8_t p) noexcept {
    return static_cast<uint8_t>((q6 << 2u) | (p << 1u) | (q6 >> 5u));
}

// Pure integer 4-channel PCA + 2-iteration exact least-squares fitting for BC7 Mode 6
struct Mode6Fit {
    uint8_t e0[4]{};
    uint8_t e1[4]{};
    uint8_t p0 = 0u;
    uint8_t p1 = 0u;
    uint8_t idx[16]{};
    int64_t err = std::numeric_limits<int64_t>::max();
};

Mode6Fit fitMode6(const uint8_t px[16][4]) noexcept {
    // 1. Compute bounding box and exact integer mean (scaled by 16)
    uint8_t minC[4] = {255, 255, 255, 255};
    uint8_t maxC[4] = {0, 0, 0, 0};
    int64_t sumC[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        for (int c = 0; c < 4; ++c) {
            const uint8_t v = px[i][c];
            if (v < minC[c]) minC[c] = v;
            if (v > maxC[c]) maxC[c] = v;
            sumC[c] += v;
        }
    }

    // 2. Principal axis via pure 64-bit integer covariance power iteration (zero floats!)
    int64_t d[16][4];
    for (int i = 0; i < 16; ++i) {
        for (int c = 0; c < 4; ++c) {
            d[i][c] = static_cast<int64_t>(px[i][c]) * 16 - sumC[c];
        }
    }
    int64_t cov[4][4]{};
    for (int i = 0; i < 16; ++i) {
        for (int a = 0; a < 4; ++a) {
            for (int b = a; b < 4; ++b) {
                cov[a][b] += d[i][a] * d[i][b];
            }
        }
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < a; ++b) cov[a][b] = cov[b][a];
    }

    int64_t axis[4] = {
        static_cast<int64_t>(maxC[0] - minC[0]),
        static_cast<int64_t>(maxC[1] - minC[1]),
        static_cast<int64_t>(maxC[2] - minC[2]),
        static_cast<int64_t>(maxC[3] - minC[3])
    };
    if (axis[0] == 0 && axis[1] == 0 && axis[2] == 0 && axis[3] == 0) {
        axis[0] = 1;
    } else {
        for (int iter = 0; iter < 4; ++iter) {
            int64_t next[4] = {0, 0, 0, 0};
            int64_t maxAbs = 0;
            for (int a = 0; a < 4; ++a) {
                int64_t s = 0;
                for (int b = 0; b < 4; ++b) s += cov[a][b] * axis[b];
                next[a] = s;
                const int64_t ab = (s < 0) ? -s : s;
                if (ab > maxAbs) maxAbs = ab;
            }
            if (maxAbs == 0) {
                // Initial bounding-box diagonal can lie in the null space of cov (e.g. anti-correlated R & G).
                // Re-seed with the furthest centered sample d[k], which guarantees d_k^T cov d_k >= |d_k|^4 > 0.
                int bestSample = -1;
                int64_t bestNorm2 = 0;
                for (int i = 0; i < 16; ++i) {
                    int64_t n2 = d[i][0] * d[i][0] + d[i][1] * d[i][1] + d[i][2] * d[i][2] + d[i][3] * d[i][3];
                    if (n2 > bestNorm2) { bestNorm2 = n2; bestSample = i; }
                }
                if (bestSample >= 0) {
                    for (int a = 0; a < 4; ++a) axis[a] = d[bestSample][a];
                    continue;
                }
                break;
            }
            // Deterministic right-shift scaling to keep magnitude in [512, 2048]
            int shift = 0;
            while ((maxAbs >> shift) > 2048) ++shift;
            for (int a = 0; a < 4; ++a) axis[a] = next[a] >> shift;
        }
    }

    // Initial endpoints = extreme projections along principal axis
    int64_t minProj = std::numeric_limits<int64_t>::max();
    int64_t maxProj = std::numeric_limits<int64_t>::min();
    int minIdx = 0;
    int maxIdx = 0;
    for (int i = 0; i < 16; ++i) {
        int64_t proj = 0;
        for (int c = 0; c < 4; ++c) proj += d[i][c] * axis[c];
        if (proj < minProj) { minProj = proj; minIdx = i; }
        if (proj > maxProj) { maxProj = proj; maxIdx = i; }
    }

    uint8_t curE0[4], curE1[4];
    for (int c = 0; c < 4; ++c) {
        curE0[c] = px[minIdx][c];
        curE1[c] = px[maxIdx][c];
    }

    // 3. Exact pure-integer 2-iteration least-squares endpoint refinement
    uint8_t curIdx[16]{};
    for (int iter = 0; iter < 3; ++iter) {
        // Assign optimal 4-bit indices via exact integer projection + local verification
        int64_t dir[4];
        int64_t dirLen2 = 0;
        for (int c = 0; c < 4; ++c) {
            dir[c] = static_cast<int64_t>(curE1[c]) - static_cast<int64_t>(curE0[c]);
            dirLen2 += dir[c] * dir[c];
        }
        uint8_t pal[16][4];
        for (int k = 0; k < 16; ++k) {
            for (int c = 0; c < 4; ++c) pal[k][c] = interpByte(curE0[c], curE1[c], kWeight4[k]);
        }

        for (int i = 0; i < 16; ++i) {
            int bestK = 0;
            if (dirLen2 > 0) {
                int64_t dotV = 0;
                for (int c = 0; c < 4; ++c) dotV += (static_cast<int64_t>(px[i][c]) - curE0[c]) * dir[c];
                int approxK = static_cast<int>((dotV * 15 + (dirLen2 >> 1)) / dirLen2);
                approxK = std::clamp(approxK, 0, 15);
                int loK = std::max(0, approxK - 1);
                int hiK = std::min(15, approxK + 1);
                int64_t bestE = std::numeric_limits<int64_t>::max();
                for (int k = loK; k <= hiK; ++k) {
                    int64_t e = 0;
                    for (int c = 0; c < 4; ++c) {
                        const int64_t diff = static_cast<int64_t>(px[i][c]) - pal[k][c];
                        e += diff * diff;
                    }
                    if (e < bestE) { bestE = e; bestK = k; }
                }
            }
            curIdx[i] = static_cast<uint8_t>(bestK);
        }

        if (iter == 2) break;

        // Solve exact 2x2 least-squares normal equations in int64_t for each channel
        int64_t alpha = 0, beta = 0, gamma = 0;
        int64_t sumA[4] = {0, 0, 0, 0};
        int64_t sumB[4] = {0, 0, 0, 0};
        for (int i = 0; i < 16; ++i) {
            const int64_t w  = static_cast<int64_t>(kWeight4[curIdx[i]]);
            const int64_t iw = 64 - w;
            alpha += iw * iw;
            beta  += w * w;
            gamma += iw * w;
            for (int c = 0; c < 4; ++c) {
                sumA[c] += iw * static_cast<int64_t>(px[i][c]);
                sumB[c] += w  * static_cast<int64_t>(px[i][c]);
            }
        }
        const int64_t det = alpha * beta - gamma * gamma;
        if (det > 0) {
            const int64_t halfDet = det >> 1;
            for (int c = 0; c < 4; ++c) {
                const int64_t num0 = 64 * (beta * sumA[c] - gamma * sumB[c]);
                const int64_t num1 = 64 * (alpha * sumB[c] - gamma * sumA[c]);
                const int64_t v0 = (num0 >= 0) ? ((num0 + halfDet) / det) : ((num0 - halfDet) / det);
                const int64_t v1 = (num1 >= 0) ? ((num1 + halfDet) / det) : ((num1 - halfDet) / det);
                curE0[c] = clampByteI64(v0);
                curE1[c] = clampByteI64(v1);
            }
        }
    }

    // 4. Exhaustively test all 4 (P0, P1) parity combinations with exact Khronos interpolation SSD
    Mode6Fit best{};
    for (uint8_t p0 = 0u; p0 <= 1u; ++p0) {
        for (uint8_t p1 = 0u; p1 <= 1u; ++p1) {
            uint8_t te0[4], te1[4];
            for (int c = 0; c < 4; ++c) {
                te0[c] = snapWithParity(curE0[c], p0);
                te1[c] = snapWithParity(curE1[c], p1);
            }
            uint8_t pal[16][4];
            for (int k = 0; k < 16; ++k) {
                for (int c = 0; c < 4; ++c) pal[k][c] = interpByte(te0[c], te1[c], kWeight4[k]);
            }

            int64_t dir[4];
            int64_t dirLen2 = 0;
            for (int c = 0; c < 4; ++c) {
                dir[c] = static_cast<int64_t>(te1[c]) - static_cast<int64_t>(te0[c]);
                dirLen2 += dir[c] * dir[c];
            }

            uint8_t tIdx[16]{};
            int64_t totalErr = 0;
            for (int i = 0; i < 16; ++i) {
                int bestK = 0;
                int64_t bestE = std::numeric_limits<int64_t>::max();
                if (dirLen2 > 0) {
                    int64_t dotV = 0;
                    for (int c = 0; c < 4; ++c) dotV += (static_cast<int64_t>(px[i][c]) - te0[c]) * dir[c];
                    int approxK = std::clamp(static_cast<int>((dotV * 15 + (dirLen2 >> 1)) / dirLen2), 0, 15);
                    int loK = std::max(0, approxK - 2);
                    int hiK = std::min(15, approxK + 2);
                    for (int k = loK; k <= hiK; ++k) {
                        int64_t e = 0;
                        for (int c = 0; c < 4; ++c) {
                            const int64_t diff = static_cast<int64_t>(px[i][c]) - pal[k][c];
                            e += diff * diff;
                        }
                        if (e < bestE) { bestE = e; bestK = k; }
                    }
                } else {
                    int64_t e = 0;
                    for (int c = 0; c < 4; ++c) {
                        const int64_t diff = static_cast<int64_t>(px[i][c]) - pal[0][c];
                        e += diff * diff;
                    }
                    bestE = e;
                    bestK = 0;
                }
                tIdx[i] = static_cast<uint8_t>(bestK);
                totalErr += bestE;
                if (totalErr >= best.err) break;
            }

            if (totalErr < best.err) {
                best.err = totalErr;
                best.p0 = p0;
                best.p1 = p1;
                std::memcpy(best.e0, te0, 4);
                std::memcpy(best.e1, te1, 4);
                std::memcpy(best.idx, tIdx, 16);
            }
        }
    }
    return best;
}

// Pure integer 2-subset Mode 1 fallback (only triggered on high-variance opaque blocks)
struct Mode1Fit {
    uint8_t part = 0u;
    uint8_t q0[2][3]{}; // [subset][channel] 6-bit endpoint 0
    uint8_t q1[2][3]{}; // [subset][channel] 6-bit endpoint 1
    uint8_t p[2]{};     // shared p-bit per subset
    uint8_t idx[16]{};
    int64_t err = std::numeric_limits<int64_t>::max();
};

Mode1Fit fitMode1(const uint8_t px[16][4], int64_t targetToBeat) noexcept {
    Mode1Fit best{};
    best.err = targetToBeat;

    for (uint8_t part = 0u; part < 64u; ++part) {
        const uint16_t mask = kPartition2Masks[part];
        uint8_t tQ0[2][3]{}, tQ1[2][3]{}, tP[2]{};
        uint8_t tIdx[16]{};
        int64_t partErr = 0;

        for (int sub = 0; sub < 2; ++sub) {
            uint8_t lo[3] = {255, 255, 255};
            uint8_t hi[3] = {0, 0, 0};
            int count = 0;
            int members[16];
            for (int i = 0; i < 16; ++i) {
                if (((mask >> i) & 1u) != static_cast<uint16_t>(sub)) continue;
                members[count++] = i;
                for (int c = 0; c < 3; ++c) {
                    if (px[i][c] < lo[c]) lo[c] = px[i][c];
                    if (px[i][c] > hi[c]) hi[c] = px[i][c];
                }
            }
            if (count == 0) continue;

            // Fast bounding-box diagonal + 1 least-squares refinement in pure int64
            uint8_t e0[3] = {lo[0], lo[1], lo[2]};
            uint8_t e1[3] = {hi[0], hi[1], hi[2]};
            {
                int64_t dir[3] = {
                    static_cast<int64_t>(e1[0]) - e0[0],
                    static_cast<int64_t>(e1[1]) - e0[1],
                    static_cast<int64_t>(e1[2]) - e0[2]
                };
                int64_t dirLen2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
                if (dirLen2 > 0) {
                    int64_t alpha = 0, beta = 0, gamma = 0;
                    int64_t sA[3] = {0, 0, 0}, sB[3] = {0, 0, 0};
                    for (int mi = 0; mi < count; ++mi) {
                        const int i = members[mi];
                        int64_t dv = 0;
                        for (int c = 0; c < 3; ++c) dv += (static_cast<int64_t>(px[i][c]) - e0[c]) * dir[c];
                        const int k = std::clamp(static_cast<int>((dv * 7 + (dirLen2 >> 1)) / dirLen2), 0, 7);
                        const int64_t w = static_cast<int64_t>(kWeight3[k]);
                        const int64_t iw = 64 - w;
                        alpha += iw * iw;
                        beta  += w * w;
                        gamma += iw * w;
                        for (int c = 0; c < 3; ++c) {
                            sA[c] += iw * px[i][c];
                            sB[c] += w  * px[i][c];
                        }
                    }
                    const int64_t det = alpha * beta - gamma * gamma;
                    if (det > 0) {
                        const int64_t hd = det >> 1;
                        for (int c = 0; c < 3; ++c) {
                            const int64_t n0 = 64 * (beta * sA[c] - gamma * sB[c]);
                            const int64_t n1 = 64 * (alpha * sB[c] - gamma * sA[c]);
                            e0[c] = clampByteI64((n0 >= 0) ? ((n0 + hd) / det) : ((n0 - hd) / det));
                            e1[c] = clampByteI64((n1 >= 0) ? ((n1 + hd) / det) : ((n1 - hd) / det));
                        }
                    }
                }
            }

            int64_t bestSubErr = std::numeric_limits<int64_t>::max();
            uint8_t bestSubP = 0u;
            uint8_t bestQ0[3]{}, bestQ1[3]{};
            uint8_t bestSubIdx[16]{};

            for (uint8_t p = 0u; p <= 1u; ++p) {
                uint8_t q0[3], q1[3], d0[3], d1[3];
                for (int c = 0; c < 3; ++c) {
                    q0[c] = quantizeMode1Ep(e0[c], p);
                    q1[c] = quantizeMode1Ep(e1[c], p);
                    d0[c] = decodeMode1Ep(q0[c], p);
                    d1[c] = decodeMode1Ep(q1[c], p);
                }
                uint8_t pal[8][3];
                for (int k = 0; k < 8; ++k) {
                    for (int c = 0; c < 3; ++c) pal[k][c] = interpByte(d0[c], d1[c], kWeight3[k]);
                }
                int64_t subErr = 0;
                uint8_t sIdx[16]{};
                for (int mi = 0; mi < count; ++mi) {
                    const int i = members[mi];
                    int bk = 0;
                    int64_t be = std::numeric_limits<int64_t>::max();
                    for (int k = 0; k < 8; ++k) {
                        int64_t e = 0;
                        for (int c = 0; c < 3; ++c) {
                            const int64_t df = static_cast<int64_t>(px[i][c]) - pal[k][c];
                            e += df * df;
                        }
                        if (e < be) { be = e; bk = k; }
                    }
                    sIdx[mi] = static_cast<uint8_t>(bk);
                    subErr += be;
                    if (subErr >= bestSubErr) break;
                }
                if (subErr < bestSubErr) {
                    bestSubErr = subErr;
                    bestSubP = p;
                    std::memcpy(bestQ0, q0, 3);
                    std::memcpy(bestQ1, q1, 3);
                    std::memcpy(bestSubIdx, sIdx, static_cast<size_t>(count));
                }
            }

            partErr += bestSubErr;
            if (partErr >= best.err) break;
            tP[sub] = bestSubP;
            std::memcpy(tQ0[sub], bestQ0, 3);
            std::memcpy(tQ1[sub], bestQ1, 3);
            for (int mi = 0; mi < count; ++mi) tIdx[members[mi]] = bestSubIdx[mi];
        }

        if (partErr < best.err) {
            best.err = partErr;
            best.part = part;
            std::memcpy(best.q0, tQ0, sizeof(tQ0));
            std::memcpy(best.q1, tQ1, sizeof(tQ1));
            best.p[0] = tP[0];
            best.p[1] = tP[1];
            std::memcpy(best.idx, tIdx, 16);
        }
    }
    return best;
}

void packMode6(Mode6Fit fit, uint8_t out16[16]) noexcept {
    // Enforce anchor pixel 0 MSB == 0 (idx[0] <= 7) by swapping endpoints & inverting indices if needed
    if (fit.idx[0] >= 8u) {
        for (int c = 0; c < 4; ++c) std::swap(fit.e0[c], fit.e1[c]);
        std::swap(fit.p0, fit.p1);
        for (int i = 0; i < 16; ++i) fit.idx[i] = static_cast<uint8_t>(15u - fit.idx[i]);
    }
    BitWriter128 bw;
    // Mode 6: 0000001 (7 bits: bit 6 = 1)
    bw.write(0x40u, 7u);
    // Endpoints R0, R1, G0, G1, B0, B1, A0, A1 (7 bits each = top 7 bits of 8-bit endpoints)
    for (int c = 0; c < 4; ++c) {
        bw.write(static_cast<uint32_t>(fit.e0[c] >> 1u), 7u);
        bw.write(static_cast<uint32_t>(fit.e1[c] >> 1u), 7u);
    }
    // Unique P-bits: P0, P1
    bw.write(fit.p0, 1u);
    bw.write(fit.p1, 1u);
    // Anchor index 0 (3 bits), indices 1..15 (4 bits each)
    bw.write(fit.idx[0], 3u);
    for (int i = 1; i < 16; ++i) bw.write(fit.idx[i], 4u);
    bw.flush(out16);
}

void packMode1(Mode1Fit fit, uint8_t out16[16]) noexcept {
    const uint16_t mask = kPartition2Masks[fit.part];
    const uint8_t anchor1 = kAnchorIndex2[fit.part];
    // Enforce anchor MSB == 0 for subset 0 (pixel 0) and subset 1 (anchor1)
    if (fit.idx[0] >= 4u) {
        for (int c = 0; c < 3; ++c) std::swap(fit.q0[0][c], fit.q1[0][c]);
        for (int i = 0; i < 16; ++i) {
            if (((mask >> i) & 1u) == 0u) fit.idx[i] = static_cast<uint8_t>(7u - fit.idx[i]);
        }
    }
    if (fit.idx[anchor1] >= 4u) {
        for (int c = 0; c < 3; ++c) std::swap(fit.q0[1][c], fit.q1[1][c]);
        for (int i = 0; i < 16; ++i) {
            if (((mask >> i) & 1u) == 1u) fit.idx[i] = static_cast<uint8_t>(7u - fit.idx[i]);
        }
    }
    BitWriter128 bw;
    // Mode 1: 01 (2 bits: bit 1 = 1)
    bw.write(0x02u, 2u);
    // Partition (6 bits)
    bw.write(fit.part, 6u);
    // Endpoints grouped by channel: R0, R1, R2, R3, G0, G1, G2, G3, B0, B1, B2, B3 (6 bits each)
    for (int c = 0; c < 3; ++c) {
        bw.write(fit.q0[0][c], 6u);
        bw.write(fit.q1[0][c], 6u);
        bw.write(fit.q0[1][c], 6u);
        bw.write(fit.q1[1][c], 6u);
    }
    // Shared P-bits: P0 (subset 0), P1 (subset 1)
    bw.write(fit.p[0], 1u);
    bw.write(fit.p[1], 1u);
    // 3-bit indices (2 bits for anchor pixels 0 and anchor1)
    for (int i = 0; i < 16; ++i) {
        const uint32_t bits = (i == 0 || i == static_cast<int>(anchor1)) ? 2u : 3u;
        bw.write(fit.idx[i], bits);
    }
    bw.flush(out16);
}

} // namespace

void encodeBc7Block(const uint8_t rgba64[64], uint8_t outBlock16[16]) noexcept {
    uint8_t px[16][4];
    bool opaque = true;
    for (int i = 0; i < 16; ++i) {
        px[i][0] = rgba64[i * 4 + 0];
        px[i][1] = rgba64[i * 4 + 1];
        px[i][2] = rgba64[i * 4 + 2];
        px[i][3] = rgba64[i * 4 + 3];
        if (px[i][3] != 255u) opaque = false;
    }

    const Mode6Fit m6 = fitMode6(px);
    // Trigger Mode 1 2-subset fallback on high-error opaque blocks (MSE > 10/channel -> err > 480)
    if (opaque && m6.err > 480) {
        const Mode1Fit m1 = fitMode1(px, m6.err);
        if (m1.err < m6.err) {
            packMode1(m1, outBlock16);
            return;
        }
    }
    packMode6(m6, outBlock16);
}

bool decodeBc7Block(const uint8_t block16[16], uint8_t outRgba64[64]) noexcept {
    BitReader128 br(block16);
    // Determine mode by counting trailing zeros in first 8 bits
    int mode = -1;
    for (int m = 0; m < 8; ++m) {
        if (br.read(1u) == 1u) {
            mode = m;
            break;
        }
    }

    if (mode == 0) {
        // Mode 0: 3 subsets, 4-bit partition (0..15), 4-bit RGB + unique P-bit (5b total), 3-bit indices, A=255
        const uint32_t part = br.read(4u);
        const uint8_t anchor1 = kAnchorIndex3_1[part];
        const uint8_t anchor2 = kAnchorIndex3_2[part];
        uint8_t q[3][2][3]{};
        for (int c = 0; c < 3; ++c) {
            for (int s = 0; s < 3; ++s) {
                q[s][0][c] = static_cast<uint8_t>(br.read(4u));
                q[s][1][c] = static_cast<uint8_t>(br.read(4u));
            }
        }
        uint8_t p[3][2]{};
        for (int s = 0; s < 3; ++s) {
            p[s][0] = static_cast<uint8_t>(br.read(1u));
            p[s][1] = static_cast<uint8_t>(br.read(1u));
        }
        uint8_t ep[3][2][3]{};
        for (int s = 0; s < 3; ++s) {
            for (int e = 0; e < 2; ++e) {
                for (int c = 0; c < 3; ++c) {
                    const uint8_t v5 = static_cast<uint8_t>((q[s][e][c] << 1u) | p[s][e]);
                    ep[s][e][c] = static_cast<uint8_t>((v5 << 3u) | (v5 >> 2u));
                }
            }
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = (i == 0 || i == static_cast<int>(anchor1) || i == static_cast<int>(anchor2)) ? 2u : 3u;
            const uint32_t idx = br.read(bits);
            const uint32_t w = kWeight3[idx];
            const int sub = static_cast<int>(kPartition3Table[part][i]);
            for (int c = 0; c < 3; ++c) {
                outRgba64[i * 4 + c] = interpByte(ep[sub][0][c], ep[sub][1][c], w);
            }
            outRgba64[i * 4 + 3] = 255u;
        }
        return true;
    }

    if (mode == 1) {
        // Mode 1: 2 subsets, 6-bit partition, 6-bit RGB + shared P-bit (7b total), 3-bit indices, A=255
        const uint32_t part = br.read(6u);
        const uint16_t mask = kPartition2Masks[part];
        const uint8_t anchor1 = kAnchorIndex2[part];
        uint8_t q0[2][3], q1[2][3];
        for (int c = 0; c < 3; ++c) {
            q0[0][c] = static_cast<uint8_t>(br.read(6u));
            q1[0][c] = static_cast<uint8_t>(br.read(6u));
            q0[1][c] = static_cast<uint8_t>(br.read(6u));
            q1[1][c] = static_cast<uint8_t>(br.read(6u));
        }
        const uint8_t p0 = static_cast<uint8_t>(br.read(1u));
        const uint8_t p1 = static_cast<uint8_t>(br.read(1u));
        uint8_t e0[2][3], e1[2][3];
        for (int c = 0; c < 3; ++c) {
            e0[0][c] = decodeMode1Ep(q0[0][c], p0);
            e1[0][c] = decodeMode1Ep(q1[0][c], p0);
            e0[1][c] = decodeMode1Ep(q0[1][c], p1);
            e1[1][c] = decodeMode1Ep(q1[1][c], p1);
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = (i == 0 || i == static_cast<int>(anchor1)) ? 2u : 3u;
            const uint32_t idx = br.read(bits);
            const uint32_t w = kWeight3[idx];
            const int sub = static_cast<int>((mask >> i) & 1u);
            for (int c = 0; c < 3; ++c) {
                outRgba64[i * 4 + c] = interpByte(e0[sub][c], e1[sub][c], w);
            }
            outRgba64[i * 4 + 3] = 255u;
        }
        return true;
    }

    if (mode == 2) {
        // Mode 2: 3 subsets, 6-bit partition, 5-bit RGB (no P-bits), 2-bit indices, A=255
        const uint32_t part = br.read(6u);
        const uint8_t anchor1 = kAnchorIndex3_1[part];
        const uint8_t anchor2 = kAnchorIndex3_2[part];
        uint8_t ep[3][2][3]{};
        for (int c = 0; c < 3; ++c) {
            for (int s = 0; s < 3; ++s) {
                const uint8_t q0 = static_cast<uint8_t>(br.read(5u));
                const uint8_t q1 = static_cast<uint8_t>(br.read(5u));
                ep[s][0][c] = static_cast<uint8_t>((q0 << 3u) | (q0 >> 2u));
                ep[s][1][c] = static_cast<uint8_t>((q1 << 3u) | (q1 >> 2u));
            }
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = (i == 0 || i == static_cast<int>(anchor1) || i == static_cast<int>(anchor2)) ? 1u : 2u;
            const uint32_t idx = br.read(bits);
            const uint32_t w = kWeight2[idx];
            const int sub = static_cast<int>(kPartition3Table[part][i]);
            for (int c = 0; c < 3; ++c) {
                outRgba64[i * 4 + c] = interpByte(ep[sub][0][c], ep[sub][1][c], w);
            }
            outRgba64[i * 4 + 3] = 255u;
        }
        return true;
    }

    if (mode == 3) {
        // Mode 3: 2 subsets, 6-bit partition, 7-bit RGB + unique P-bit (8b total), 2-bit indices, A=255
        const uint32_t part = br.read(6u);
        const uint16_t mask = kPartition2Masks[part];
        const uint8_t anchor1 = kAnchorIndex2[part];
        uint8_t q[2][2][3]{};
        for (int c = 0; c < 3; ++c) {
            for (int s = 0; s < 2; ++s) {
                q[s][0][c] = static_cast<uint8_t>(br.read(7u));
                q[s][1][c] = static_cast<uint8_t>(br.read(7u));
            }
        }
        uint8_t p[2][2]{};
        for (int s = 0; s < 2; ++s) {
            p[s][0] = static_cast<uint8_t>(br.read(1u));
            p[s][1] = static_cast<uint8_t>(br.read(1u));
        }
        uint8_t ep[2][2][3]{};
        for (int s = 0; s < 2; ++s) {
            for (int e = 0; e < 2; ++e) {
                for (int c = 0; c < 3; ++c) {
                    ep[s][e][c] = static_cast<uint8_t>((q[s][e][c] << 1u) | p[s][e]);
                }
            }
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = (i == 0 || i == static_cast<int>(anchor1)) ? 1u : 2u;
            const uint32_t idx = br.read(bits);
            const uint32_t w = kWeight2[idx];
            const int sub = static_cast<int>((mask >> i) & 1u);
            for (int c = 0; c < 3; ++c) {
                outRgba64[i * 4 + c] = interpByte(ep[sub][0][c], ep[sub][1][c], w);
            }
            outRgba64[i * 4 + 3] = 255u;
        }
        return true;
    }

    if (mode == 4) {
        // Mode 4: 1 subset, 2-bit rotation, 1-bit index selection, 5-bit RGB + 6-bit A, 2-bit + 3-bit indices
        const uint32_t rot = br.read(2u);
        const uint32_t idxMode = br.read(1u);
        uint8_t e0[4]{}, e1[4]{};
        for (int c = 0; c < 3; ++c) {
            const uint8_t q0 = static_cast<uint8_t>(br.read(5u));
            const uint8_t q1 = static_cast<uint8_t>(br.read(5u));
            e0[c] = static_cast<uint8_t>((q0 << 3u) | (q0 >> 2u));
            e1[c] = static_cast<uint8_t>((q1 << 3u) | (q1 >> 2u));
        }
        {
            const uint8_t a0 = static_cast<uint8_t>(br.read(6u));
            const uint8_t a1 = static_cast<uint8_t>(br.read(6u));
            e0[3] = static_cast<uint8_t>((a0 << 2u) | (a0 >> 4u));
            e1[3] = static_cast<uint8_t>((a1 << 2u) | (a1 >> 4u));
        }
        uint32_t idx2[16]{};
        uint32_t idx3[16]{};
        for (int i = 0; i < 16; ++i) idx2[i] = br.read(i == 0 ? 1u : 2u);
        for (int i = 0; i < 16; ++i) idx3[i] = br.read(i == 0 ? 2u : 3u);

        for (int i = 0; i < 16; ++i) {
            const uint32_t wColor = (idxMode == 0u) ? kWeight2[idx2[i]] : kWeight3[idx3[i]];
            const uint32_t wAlpha = (idxMode == 0u) ? kWeight3[idx3[i]] : kWeight2[idx2[i]];
            uint8_t px[4];
            for (int c = 0; c < 3; ++c) px[c] = interpByte(e0[c], e1[c], wColor);
            px[3] = interpByte(e0[3], e1[3], wAlpha);
            applyBc7Rotation(px, rot);
            std::memcpy(outRgba64 + i * 4, px, 4u);
        }
        return true;
    }

    if (mode == 5) {
        // Mode 5: 1 subset, 2-bit rotation, 7-bit RGB + 8-bit A, dual 2-bit indices
        const uint32_t rot = br.read(2u);
        uint8_t e0[4]{}, e1[4]{};
        for (int c = 0; c < 3; ++c) {
            const uint8_t q0 = static_cast<uint8_t>(br.read(7u));
            const uint8_t q1 = static_cast<uint8_t>(br.read(7u));
            e0[c] = static_cast<uint8_t>((q0 << 1u) | (q0 >> 6u));
            e1[c] = static_cast<uint8_t>((q1 << 1u) | (q1 >> 6u));
        }
        e0[3] = static_cast<uint8_t>(br.read(8u));
        e1[3] = static_cast<uint8_t>(br.read(8u));

        uint32_t idxC[16]{};
        uint32_t idxA[16]{};
        for (int i = 0; i < 16; ++i) idxC[i] = br.read(i == 0 ? 1u : 2u);
        for (int i = 0; i < 16; ++i) idxA[i] = br.read(i == 0 ? 1u : 2u);

        for (int i = 0; i < 16; ++i) {
            const uint32_t wColor = kWeight2[idxC[i]];
            const uint32_t wAlpha = kWeight2[idxA[i]];
            uint8_t px[4];
            for (int c = 0; c < 3; ++c) px[c] = interpByte(e0[c], e1[c], wColor);
            px[3] = interpByte(e0[3], e1[3], wAlpha);
            applyBc7Rotation(px, rot);
            std::memcpy(outRgba64 + i * 4, px, 4u);
        }
        return true;
    }

    if (mode == 6) {
        // Mode 6: 1 subset, 7-bit RGBA + unique P-bit (8b total), 4-bit indices
        uint8_t e0[4], e1[4];
        for (int c = 0; c < 4; ++c) {
            e0[c] = static_cast<uint8_t>(br.read(7u));
            e1[c] = static_cast<uint8_t>(br.read(7u));
        }
        const uint8_t p0 = static_cast<uint8_t>(br.read(1u));
        const uint8_t p1 = static_cast<uint8_t>(br.read(1u));
        for (int c = 0; c < 4; ++c) {
            e0[c] = static_cast<uint8_t>((e0[c] << 1u) | p0);
            e1[c] = static_cast<uint8_t>((e1[c] << 1u) | p1);
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t idx = br.read(i == 0 ? 3u : 4u);
            const uint32_t w = kWeight4[idx];
            for (int c = 0; c < 4; ++c) {
                outRgba64[i * 4 + c] = interpByte(e0[c], e1[c], w);
            }
        }
        return true;
    }

    if (mode == 7) {
        // Mode 7: 2 subsets, 6-bit partition, 5-bit RGBA + unique P-bit (6b total), 2-bit indices
        const uint32_t part = br.read(6u);
        const uint16_t mask = kPartition2Masks[part];
        const uint8_t anchor1 = kAnchorIndex2[part];
        uint8_t q[2][2][4]{};
        for (int c = 0; c < 4; ++c) {
            for (int s = 0; s < 2; ++s) {
                q[s][0][c] = static_cast<uint8_t>(br.read(5u));
                q[s][1][c] = static_cast<uint8_t>(br.read(5u));
            }
        }
        uint8_t p[2][2]{};
        for (int s = 0; s < 2; ++s) {
            p[s][0] = static_cast<uint8_t>(br.read(1u));
            p[s][1] = static_cast<uint8_t>(br.read(1u));
        }
        uint8_t ep[2][2][4]{};
        for (int s = 0; s < 2; ++s) {
            for (int e = 0; e < 2; ++e) {
                for (int c = 0; c < 4; ++c) {
                    const uint8_t v6 = static_cast<uint8_t>((q[s][e][c] << 1u) | p[s][e]);
                    ep[s][e][c] = static_cast<uint8_t>((v6 << 2u) | (v6 >> 4u));
                }
            }
        }
        for (int i = 0; i < 16; ++i) {
            const uint32_t bits = (i == 0 || i == static_cast<int>(anchor1)) ? 1u : 2u;
            const uint32_t idx = br.read(bits);
            const uint32_t w = kWeight2[idx];
            const int sub = static_cast<int>((mask >> i) & 1u);
            for (int c = 0; c < 4; ++c) {
                outRgba64[i * 4 + c] = interpByte(ep[sub][0][c], ep[sub][1][c], w);
            }
        }
        return true;
    }

    std::memset(outRgba64, 0, 64);
    return false;
}

std::vector<uint8_t> encodeBc7Rgba8(
    const uint8_t* rgba8,
    uint32_t width,
    uint32_t height,
    int numThreads) {
    if (!rgba8 || width == 0u || height == 0u) return {};
    const uint32_t bxCount = (width + 3u) / 4u;
    const uint32_t byCount = (height + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(bxCount) * byCount * 16u, 0u);

    auto workerFn = [&](uint32_t byBegin, uint32_t byEnd) {
        uint8_t tile[64];
        for (uint32_t by = byBegin; by < byEnd; ++by) {
            for (uint32_t bx = 0u; bx < bxCount; ++bx) {
                for (uint32_t ty = 0u; ty < 4u; ++ty) {
                    const uint32_t sy = std::min(by * 4u + ty, height - 1u);
                    for (uint32_t tx = 0u; tx < 4u; ++tx) {
                        const uint32_t sx = std::min(bx * 4u + tx, width - 1u);
                        const size_t srcOff = (static_cast<size_t>(sy) * width + sx) * 4u;
                        const size_t dstOff = (static_cast<size_t>(ty) * 4u + tx) * 4u;
                        tile[dstOff + 0u] = rgba8[srcOff + 0u];
                        tile[dstOff + 1u] = rgba8[srcOff + 1u];
                        tile[dstOff + 2u] = rgba8[srcOff + 2u];
                        tile[dstOff + 3u] = rgba8[srcOff + 3u];
                    }
                }
                const size_t blkOff = (static_cast<size_t>(by) * bxCount + bx) * 16u;
                encodeBc7Block(tile, out.data() + blkOff);
            }
        }
    };

    const int nT = std::clamp(numThreads, 1, 8);
    if (nT == 1 || byCount < 8u) {
        workerFn(0u, byCount);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nT));
        for (int t = 0; t < nT; ++t) {
            const uint32_t y0 = (static_cast<uint32_t>(t) * byCount) / static_cast<uint32_t>(nT);
            const uint32_t y1 = (static_cast<uint32_t>(t + 1) * byCount) / static_cast<uint32_t>(nT);
            threads.emplace_back(workerFn, y0, y1);
        }
        for (auto& th : threads) th.join();
    }
    return out;
}

std::vector<uint8_t> decodeBc7ToRgba8(
    const uint8_t* bc7Bytes,
    uint32_t width,
    uint32_t height) {
    if (!bc7Bytes || width == 0u || height == 0u) return {};
    const uint32_t bxCount = (width + 3u) / 4u;
    const uint32_t byCount = (height + 3u) / 4u;
    std::vector<uint8_t> out(static_cast<size_t>(width) * height * 4u, 0u);
    uint8_t tile[64];
    for (uint32_t by = 0u; by < byCount; ++by) {
        for (uint32_t bx = 0u; bx < bxCount; ++bx) {
            const size_t blkOff = (static_cast<size_t>(by) * bxCount + bx) * 16u;
            if (!decodeBc7Block(bc7Bytes + blkOff, tile)) {
                return {};
            }
            for (uint32_t ty = 0u; ty < 4u; ++ty) {
                const uint32_t dy = by * 4u + ty;
                if (dy >= height) continue;
                for (uint32_t tx = 0u; tx < 4u; ++tx) {
                    const uint32_t dx = bx * 4u + tx;
                    if (dx >= width) continue;
                    const size_t srcOff = (static_cast<size_t>(ty) * 4u + tx) * 4u;
                    const size_t dstOff = (static_cast<size_t>(dy) * width + dx) * 4u;
                    out[dstOff + 0u] = tile[srcOff + 0u];
                    out[dstOff + 1u] = tile[srcOff + 1u];
                    out[dstOff + 2u] = tile[srcOff + 2u];
                    out[dstOff + 3u] = tile[srcOff + 3u];
                }
            }
        }
    }
    return out;
}

double computeRgba8PsnrDb(
    const uint8_t* refRgba,
    const uint8_t* testRgba,
    uint32_t width,
    uint32_t height,
    bool includeAlpha) noexcept {
    if (!refRgba || !testRgba || width == 0u || height == 0u) return 0.0;
    const size_t nPix = static_cast<size_t>(width) * height;
    const int nCh = includeAlpha ? 4 : 3;
    uint64_t sumSq = 0u;
    for (size_t i = 0u; i < nPix; ++i) {
        for (int c = 0; c < nCh; ++c) {
            const int d = static_cast<int>(refRgba[i * 4u + c]) - static_cast<int>(testRgba[i * 4u + c]);
            sumSq += static_cast<uint64_t>(d * d);
        }
    }
    if (sumSq == 0u) return 99.0;
    const double mse = static_cast<double>(sumSq) / static_cast<double>(nPix * static_cast<size_t>(nCh));
    const float ratio = static_cast<float>(65025.0 / mse);
    // 10 * log10(255^2 / mse) = (10 / ln(10)) * detLog(ratio) — ZERO libm calls!
    constexpr double kTenOverLn10 = 4.3429448190325182765;
    return kTenOverLn10 * static_cast<double>(detLog(ratio));
}

std::vector<uint8_t> downsampleRgba8Box2x2(
    const uint8_t* srcRgba,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t& outDstW,
    uint32_t& outDstH) {
    outDstW = std::max(1u, srcW >> 1u);
    outDstH = std::max(1u, srcH >> 1u);
    std::vector<uint8_t> dst(static_cast<size_t>(outDstW) * outDstH * 4u, 0u);
    for (uint32_t y = 0u; y < outDstH; ++y) {
        const uint32_t sy0 = std::min(y * 2u, srcH - 1u);
        const uint32_t sy1 = std::min(y * 2u + 1u, srcH - 1u);
        for (uint32_t x = 0u; x < outDstW; ++x) {
            const uint32_t sx0 = std::min(x * 2u, srcW - 1u);
            const uint32_t sx1 = std::min(x * 2u + 1u, srcW - 1u);
            const size_t o00 = (static_cast<size_t>(sy0) * srcW + sx0) * 4u;
            const size_t o10 = (static_cast<size_t>(sy0) * srcW + sx1) * 4u;
            const size_t o01 = (static_cast<size_t>(sy1) * srcW + sx0) * 4u;
            const size_t o11 = (static_cast<size_t>(sy1) * srcW + sx1) * 4u;
            const size_t od  = (static_cast<size_t>(y) * outDstW + x) * 4u;
            for (int c = 0; c < 4; ++c) {
                const uint32_t sum = static_cast<uint32_t>(srcRgba[o00 + c]) +
                                     static_cast<uint32_t>(srcRgba[o10 + c]) +
                                     static_cast<uint32_t>(srcRgba[o01 + c]) +
                                     static_cast<uint32_t>(srcRgba[o11 + c]) + 2u;
                dst[od + c] = static_cast<uint8_t>(sum >> 2u);
            }
        }
    }
    return dst;
}

std::vector<uint8_t> encodeKtx2Bc7(
    const uint8_t* rgba8,
    uint32_t width,
    uint32_t height,
    bool isSrgb,
    bool generateMips,
    int numThreads) {
    if (!rgba8 || width == 0u || height == 0u) return {};
    const Ktx2VkFormat fmt = isSrgb ? Ktx2VkFormat::BC7_SRGB_BLOCK : Ktx2VkFormat::BC7_UNORM_BLOCK;

    std::vector<std::vector<uint8_t>> mipPayloads;
    mipPayloads.push_back(encodeBc7Rgba8(rgba8, width, height, numThreads));

    if (generateMips) {
        std::vector<uint8_t> cur(rgba8, rgba8 + static_cast<size_t>(width) * height * 4u);
        uint32_t cw = width;
        uint32_t ch = height;
        while (cw > 1u || ch > 1u) {
            uint32_t nw = 1u, nh = 1u;
            std::vector<uint8_t> next = downsampleRgba8Box2x2(cur.data(), cw, ch, nw, nh);
            mipPayloads.push_back(encodeBc7Rgba8(next.data(), nw, nh, numThreads));
            cur = std::move(next);
            cw = nw;
            ch = nh;
        }
    }

    return encodeKtx2(fmt, width, height, mipPayloads, 1u);
}

} // namespace ae::geo
