#include "ae/rt_gfx/visual_metrics.hpp"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ae::rt_gfx {

namespace {

// Self-contained FIPS 180-4 SHA-256 (zero external deps)
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t bufLen = 0;
    uint64_t totalBits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void processBlock(const uint8_t blk[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        totalBits += static_cast<uint64_t>(len) * 8u;
        size_t off = 0;
        if (bufLen > 0) {
            size_t take = std::min(64 - bufLen, len);
            std::memcpy(buf + bufLen, data, take);
            bufLen += take;
            off += take;
            if (bufLen == 64) {
                processBlock(buf);
                bufLen = 0;
            }
        }
        while (off + 64 <= len) {
            processBlock(data + off);
            off += 64;
        }
        if (off < len) {
            bufLen = len - off;
            std::memcpy(buf, data + off, bufLen);
        }
    }

    std::string finalHex() {
        buf[bufLen++] = 0x80u;
        if (bufLen > 56) {
            std::memset(buf + bufLen, 0, 64 - bufLen);
            processBlock(buf);
            bufLen = 0;
        }
        std::memset(buf + bufLen, 0, 56 - bufLen);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((totalBits >> (56 - i * 8)) & 0xFFu);
        }
        processBlock(buf);
        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 8, 9, "%08x", h[i]);
        }
        out[64] = '\0';
        return std::string(out);
    }
};

RegionStats computeRegion(const uint8_t* rgba, uint32_t width, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    RegionStats st{};
    if (x1 <= x0 || y1 <= y0) return st;
    uint64_t count = static_cast<uint64_t>(x1 - x0) * static_cast<uint64_t>(y1 - y0);
    double sumR = 0.0, sumG = 0.0, sumB = 0.0, sumL = 0.0;
    std::array<uint64_t, 256> hist{};
    for (uint32_t y = y0; y < y1; ++y) {
        const uint8_t* row = rgba + static_cast<size_t>(y) * width * 4u;
        for (uint32_t x = x0; x < x1; ++x) {
            double r = row[x * 4u + 0] / 255.0;
            double g = row[x * 4u + 1] / 255.0;
            double b = row[x * 4u + 2] / 255.0;
            double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sumR += r; sumG += g; sumB += b; sumL += l;
            uint32_t bin = static_cast<uint32_t>(std::clamp(l * 255.0, 0.0, 255.0));
            hist[bin]++;
        }
    }
    double inv = 1.0 / static_cast<double>(count);
    st.meanR = sumR * inv;
    st.meanG = sumG * inv;
    st.meanB = sumB * inv;
    st.meanLuma = sumL * inv;
    st.warmthRB = st.meanR - st.meanB;

    auto percentile = [&](double p) {
        uint64_t target = static_cast<uint64_t>(p * static_cast<double>(count));
        uint64_t acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += hist[i];
            if (acc >= target) return static_cast<double>(i) / 255.0;
        }
        return 1.0;
    };
    st.p05Luma = percentile(0.05);
    st.p95Luma = percentile(0.95);
    st.dynamicRange = st.p95Luma - st.p05Luma;
    return st;
}

} // namespace

std::string sha256Hex(const uint8_t* data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.finalHex();
}

VisualMetrics analyzeRgba8(const uint8_t* rgba, uint32_t width, uint32_t height, uint64_t gpuNanOrInfCount) {
    VisualMetrics m{};
    m.width = width;
    m.height = height;
    m.nanOrInfCount = gpuNanOrInfCount;
    m.full = computeRegion(rgba, width, 0, 0, width, height);
    m.leftHalf = computeRegion(rgba, width, 0, 0, width / 2, height);
    m.rightHalf = computeRegion(rgba, width, width / 2, 0, width, height);
    m.topHalf = computeRegion(rgba, width, 0, 0, width, height / 2);
    m.bottomHalf = computeRegion(rgba, width, 0, height / 2, width, height);
    m.sha256Hex = sha256Hex(rgba, static_cast<size_t>(width) * height * 4u);
    return m;
}

VisualMetrics analyzeHdrFloat(const float* rgbaFloat, uint32_t width, uint32_t height) {
    VisualMetrics m{};
    m.width = width;
    m.height = height;
    if (!rgbaFloat || width == 0u || height == 0u) return m;

    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> sanitized(pixelCount * 4u, 0u);
    uint64_t badCount = 0;

    for (size_t i = 0; i < pixelCount; ++i) {
        bool pixelBad = false;
        for (size_t c = 0; c < 4u; ++c) {
            float v = rgbaFloat[i * 4u + c];
            if (std::isnan(v) || std::isinf(v)) {
                pixelBad = true;
                v = 0.0f;
            }
            float clamped = std::clamp(v, 0.0f, 1.0f);
            sanitized[i * 4u + c] = static_cast<uint8_t>(std::lround(clamped * 255.0f));
        }
        if (pixelBad) ++badCount;
    }

    m = analyzeRgba8(sanitized.data(), width, height, badCount);
    return m;
}

bool writePngRgba8(const std::string& path, const uint8_t* rgba, uint32_t width, uint32_t height) {
    return stbi_write_png(path.c_str(), static_cast<int>(width), static_cast<int>(height),
                          4, rgba, static_cast<int>(width * 4u)) != 0;
}

} // namespace ae::rt_gfx
