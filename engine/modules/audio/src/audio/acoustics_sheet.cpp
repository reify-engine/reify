#include "ae/audio/acoustics_sheet.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace ae::acoustics {

namespace {

using ae::audio::clampd;
using ae::audio::clampf;
using ae::audio::detCosD;
using ae::audio::detFloorF;
using ae::audio::detLog10D;
using ae::audio::detRoundI64;
using ae::audio::detSinCosD;
using ae::audio::kSampleRate;
using ae::audio::kTwoPi;
using ae::audio::Sha256;

struct ColorF {
    float r = 0.0f, g = 0.0f, b = 0.0f;
};

inline float clamp01(float x) noexcept { return clampf(x, 0.0f, 1.0f); }

inline ColorF lerpColor(ColorF a, ColorF b, float t) noexcept {
    const float k = clamp01(t);
    return {a.r + (b.r - a.r) * k, a.g + (b.g - a.g) * k, a.b + (b.b - a.b) * k};
}

// Perceptual inferno-like spectrogram colormap (0 = deep obsidian, 1 = incandescent gold-white)
inline ColorF spectrogramColor(float norm01) noexcept {
    const float u = clamp01(norm01);
    if (u < 0.22f) return lerpColor({0.03f, 0.03f, 0.08f}, {0.18f, 0.06f, 0.36f}, u / 0.22f);
    if (u < 0.48f) return lerpColor({0.18f, 0.06f, 0.36f}, {0.62f, 0.14f, 0.42f}, (u - 0.22f) / 0.26f);
    if (u < 0.76f) return lerpColor({0.62f, 0.14f, 0.42f}, {0.96f, 0.48f, 0.12f}, (u - 0.48f) / 0.28f);
    return lerpColor({0.96f, 0.48f, 0.12f}, {0.99f, 0.96f, 0.74f}, (u - 0.76f) / 0.24f);
}

// Compact deterministic 5x7 ASCII bitmap font (uppercase, digits, punctuation)
struct Glyph5x7 {
    char    ch;
    uint8_t rows[7];
};

constexpr Glyph5x7 kFont5x7[] = {
    {' ', {0x00,0x00,0x00,0x00,0x00,0x00,0x00}},
    {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}},
    {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}},
    {',', {0x00,0x00,0x00,0x00,0x06,0x06,0x0C}},
    {':', {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}},
    {'/', {0x01,0x02,0x04,0x08,0x10,0x00,0x00}},
    {'+', {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}},
    {'=', {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}},
    {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}},
    {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}},
    {'[', {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}},
    {']', {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}},
    {'|', {0x04,0x04,0x04,0x04,0x04,0x04,0x04}},
    {'%', {0x19,0x1A,0x04,0x04,0x0B,0x13,0x00}},
    {'<', {0x02,0x04,0x08,0x10,0x08,0x04,0x02}},
    {'>', {0x08,0x04,0x02,0x01,0x02,0x04,0x08}},
    {'_', {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}},
    {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}},
    {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
    {'2', {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}},
    {'3', {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E}},
    {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}},
    {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
    {'6', {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}},
    {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
    {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}},
    {'9', {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}},
    {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}},
    {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
    {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}},
    {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
    {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}},
    {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
    {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}},
    {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
    {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}},
    {'J', {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}},
    {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}},
    {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
    {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}},
    {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
    {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}},
    {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
    {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}},
    {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
    {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}},
    {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
    {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}},
    {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
    {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}},
    {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
    {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}},
    {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
};

inline const Glyph5x7* lookupGlyph(char c) noexcept {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (const auto& g : kFont5x7) {
        if (g.ch == c) return &g;
    }
    return &kFont5x7[0];
}

struct SheetCanvas {
    int width  = kAudioSheetWidth;
    int height = kAudioSheetHeight;
    std::vector<float> rgb;

    SheetCanvas(int w, int h)
        : width(w), height(h), rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0.0f) {}

    void clear(ColorF bg) noexcept {
        const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
        for (size_t i = 0u; i < n; ++i) {
            rgb[i * 3u + 0u] = bg.r;
            rgb[i * 3u + 1u] = bg.g;
            rgb[i * 3u + 2u] = bg.b;
        }
    }

    inline void blendPixel(int x, int y, ColorF c, float a) noexcept {
        if (x < 0 || y < 0 || x >= width || y >= height || a <= 0.001f) return;
        const float ka = clamp01(a);
        const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
        rgb[idx + 0u] = rgb[idx + 0u] * (1.0f - ka) + c.r * ka;
        rgb[idx + 1u] = rgb[idx + 1u] * (1.0f - ka) + c.g * ka;
        rgb[idx + 2u] = rgb[idx + 2u] * (1.0f - ka) + c.b * ka;
    }

    void fillRect(int x0, int y0, int x1, int y1, ColorF c, float a = 1.0f) noexcept {
        const int lx0 = std::max(0, x0), ly0 = std::max(0, y0);
        const int lx1 = std::min(width, x1), ly1 = std::min(height, y1);
        for (int y = ly0; y < ly1; ++y) {
            for (int x = lx0; x < lx1; ++x) blendPixel(x, y, c, a);
        }
    }

    void strokeRect(int x0, int y0, int x1, int y1, ColorF c, float a = 1.0f) noexcept {
        fillRect(x0, y0, x1, y0 + 1, c, a);
        fillRect(x0, y1 - 1, x1, y1, c, a);
        fillRect(x0, y0, x0 + 1, y1, c, a);
        fillRect(x1 - 1, y0, x1, y1, c, a);
    }

    void drawLine(float x0, float y0, float x1, float y1, float thick, ColorF c,
                  float a, int clipX0, int clipY0, int clipX1, int clipY1, bool dashed = false) noexcept {
        const float dx = x1 - x0;
        const float dy = y1 - y0;
        const float len = ae::core::det_sqrt(dx * dx + dy * dy);
        if (len < 1e-4f) {
            blendPixel(static_cast<int>(x0), static_cast<int>(y0), c, a);
            return;
        }
        const int steps = std::max(1, static_cast<int>(len * 1.6f));
        const int rad   = std::max(0, static_cast<int>(thick * 0.6f + 0.5f));
        for (int s = 0; s <= steps; ++s) {
            if (dashed && ((s / 7) & 1)) continue;
            const float u = static_cast<float>(s) / static_cast<float>(steps);
            const int cx = static_cast<int>(detFloorF(x0 + dx * u + 0.5f));
            const int cy = static_cast<int>(detFloorF(y0 + dy * u + 0.5f));
            for (int oy = -rad; oy <= rad; ++oy) {
                for (int ox = -rad; ox <= rad; ++ox) {
                    const int px = cx + ox;
                    const int py = cy + oy;
                    if (px < clipX0 || px >= clipX1 || py < clipY0 || py >= clipY1) continue;
                    const float dist = ae::core::det_sqrt(static_cast<float>(ox * ox + oy * oy));
                    const float cov  = clamp01(1.0f - (dist - thick * 0.45f));
                    if (cov > 0.01f) blendPixel(px, py, c, a * cov);
                }
            }
        }
    }

    void drawText(int x, int y, const char* text, ColorF c, int scale = 1) noexcept {
        if (!text) return;
        int curX = x;
        for (const char* p = text; *p; ++p) {
            const Glyph5x7* g = lookupGlyph(*p);
            for (int row = 0; row < 7; ++row) {
                const uint8_t bits = g->rows[row];
                for (int col = 0; col < 5; ++col) {
                    if (bits & (1u << (4 - col))) {
                        fillRect(curX + col * scale, y + row * scale,
                                 curX + (col + 1) * scale, y + (row + 1) * scale, c, 1.0f);
                    }
                }
            }
            curX += 6 * scale;
        }
    }

    void exportRgb8(std::vector<uint8_t>& outRgb, std::string& outShaHex) const {
        const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
        outRgb.resize(total);
        for (size_t i = 0u; i < total; ++i) {
            const float v = clamp01(rgb[i]);
            const int iv = std::clamp(static_cast<int>(detRoundI64(static_cast<double>(v) * 255.0)), 0, 255);
            outRgb[i] = static_cast<uint8_t>(iv);
        }
        Sha256 sha;
        sha.update(outRgb.data(), outRgb.size());
        outShaHex = sha.hexDigest();
    }
};

// Deterministic 512-point radix-2 FFT (ZERO libm calls) for STFT spectrogram rendering
void fft512(double* re, double* im) noexcept {
    constexpr size_t kN = 512u;
    for (size_t i = 1u, j = 0u; i < kN; ++i) {
        size_t bit = kN >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2u; len <= kN; len <<= 1u) {
        const size_t half = len >> 1u;
        const double angStep = -kTwoPi / static_cast<double>(len);
        for (size_t i = 0u; i < kN; i += len) {
            for (size_t j = 0u; j < half; ++j) {
                double sW = 0.0, cW = 1.0;
                detSinCosD(angStep * static_cast<double>(j), sW, cW);
                const size_t u = i + j;
                const size_t v = i + j + half;
                const double tRe = re[v] * cW - im[v] * sW;
                const double tIm = re[v] * sW + im[v] * cW;
                re[v] = re[u] - tRe;
                im[v] = im[u] - tIm;
                re[u] += tRe;
                im[u] += tIm;
            }
        }
    }
}

void drawSpectrogram(SheetCanvas& cv, int x0, int y0, int x1, int y1,
                     const std::vector<float>& mono,
                     double maxFreqHz,
                     double centroidHz = -1.0) noexcept {
    const int w = x1 - x0;
    const int h = y1 - y0;
    if (w <= 4 || h <= 4 || mono.size() < 64u) return;

    constexpr size_t kFft = 512u;
    std::array<double, kFft> hann{};
    for (size_t i = 0u; i < kFft; ++i) {
        hann[i] = 0.5 - 0.5 * detCosD(kTwoPi * static_cast<double>(i) / static_cast<double>(kFft - 1u));
    }

    const int cols = std::min(w, 220);
    const size_t maxStart = (mono.size() > kFft) ? (mono.size() - kFft) : 0u;
    const int maxBin = std::clamp(
        static_cast<int>(detRoundI64(maxFreqHz * static_cast<double>(kFft) / static_cast<double>(kSampleRate))),
        2, static_cast<int>(kFft / 2u - 1u));

    std::vector<float> dbGrid(static_cast<size_t>(cols) * static_cast<size_t>(maxBin), -85.0f);
    double peakPwr = 1e-12;

    std::array<double, kFft> re{}, im{};
    for (int col = 0; col < cols; ++col) {
        const size_t start = (cols > 1)
            ? static_cast<size_t>((static_cast<uint64_t>(col) * static_cast<uint64_t>(maxStart)) /
                                  static_cast<uint64_t>(cols - 1))
            : 0u;
        for (size_t i = 0u; i < kFft; ++i) {
            const float s = (start + i < mono.size()) ? mono[start + i] : 0.0f;
            re[i] = static_cast<double>(s) * hann[i];
            im[i] = 0.0;
        }
        fft512(re.data(), im.data());
        for (int b = 0; b < maxBin; ++b) {
            const double p = re[b] * re[b] + im[b] * im[b];
            if (p > peakPwr) peakPwr = p;
            dbGrid[static_cast<size_t>(col) * static_cast<size_t>(maxBin) + static_cast<size_t>(b)] =
                static_cast<float>(p);
        }
    }

    const double invPeak = 1.0 / std::max(peakPwr, 1e-12);
    for (int py = 0; py < h; ++py) {
        const float freqFrac = 1.0f - (static_cast<float>(py) / static_cast<float>(std::max(1, h - 1)));
        const int bin = std::clamp(static_cast<int>(freqFrac * static_cast<float>(maxBin - 1)), 0, maxBin - 1);
        for (int px = 0; px < w; ++px) {
            const int col = std::clamp((px * cols) / std::max(1, w), 0, cols - 1);
            const double p = static_cast<double>(
                dbGrid[static_cast<size_t>(col) * static_cast<size_t>(maxBin) + static_cast<size_t>(bin)]);
            const double db = (p * invPeak > 1e-9) ? (10.0 * detLog10D(p * invPeak)) : -90.0;
            const float norm = static_cast<float>(clampd((db + 64.0) / 64.0, 0.0, 1.0));
            cv.blendPixel(x0 + px, y0 + py, spectrogramColor(norm), 1.0f);
        }
    }

    // Optional horizontal spectral centroid indicator
    if (centroidHz > 0.0) {
        const float cFrac = static_cast<float>(clampd(centroidHz / maxFreqHz, 0.0, 1.0));
        const float cy = static_cast<float>(y1 - 1) - cFrac * static_cast<float>(h - 1);
        cv.drawLine(static_cast<float>(x0), cy, static_cast<float>(x1 - 1), cy, 1.3f,
                    {0.18f, 0.94f, 1.00f}, 0.95f, x0, y0, x1, y1, true);
    }
}

void drawWaveform(SheetCanvas& cv, int x0, int y0, int x1, int y1,
                  const std::vector<float>& mono, ColorF col) noexcept {
    const int w = x1 - x0;
    const int h = y1 - y0;
    if (w <= 4 || h <= 4 || mono.empty()) return;

    float peak = 1e-5f;
    for (float s : mono) {
        const float a = std::abs(s);
        if (a > peak) peak = a;
    }
    const float invPeak = 0.90f / peak;
    const int midY = (y0 + y1) / 2;
    cv.fillRect(x0, midY, x1, midY + 1, {0.20f, 0.28f, 0.38f}, 0.8f);

    for (int px = 0; px < w; ++px) {
        const size_t i0 = static_cast<size_t>((static_cast<uint64_t>(px) * mono.size()) / static_cast<uint64_t>(w));
        const size_t i1 = std::max(i0 + 1u,
            std::min(mono.size(),
                     static_cast<size_t>((static_cast<uint64_t>(px + 1) * mono.size()) / static_cast<uint64_t>(w))));
        float mn = 0.0f, mx = 0.0f;
        for (size_t i = i0; i < i1; ++i) {
            if (mono[i] < mn) mn = mono[i];
            if (mono[i] > mx) mx = mono[i];
        }
        const int yTop = std::clamp(midY - static_cast<int>(mx * invPeak * static_cast<float>(h / 2)), y0, y1 - 1);
        const int yBot = std::clamp(midY - static_cast<int>(mn * invPeak * static_cast<float>(h / 2)), y0, y1 - 1);
        cv.fillRect(x0 + px, yTop, x0 + px + 1, yBot + 1, col, 0.92f);
    }
}

// =============================================================================
// Pure C++23 Deterministic PNG Encoder (CRC32 + Adler32 + Stored DEFLATE)
// Zero external libraries, 0-bit identical across Linux x86_64 & macOS ARM64!
// =============================================================================

uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t n = 0u; n < 256u; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            table[n] = c;
        }
        initialized = true;
    }
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8u);
    }
    return c ^ 0xFFFFFFFFu;
}

inline void pushBe32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void appendPngChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    pushBe32(out, static_cast<uint32_t>(len));
    const size_t typePos = out.size();
    out.insert(out.end(), reinterpret_cast<const uint8_t*>(type), reinterpret_cast<const uint8_t*>(type) + 4);
    if (len > 0u) {
        out.insert(out.end(), data, data + len);
    }
    const uint32_t crc = crc32Update(0u, out.data() + typePos, 4u + len);
    pushBe32(out, crc);
}

} // namespace

void renderAudioSheetRgb8(const AudioSheetData& data,
                          std::vector<uint8_t>& outRgb,
                          std::string& outRgbSha256Hex) {
    SheetCanvas cv(kAudioSheetWidth, kAudioSheetHeight);
    cv.clear({0.045f, 0.058f, 0.082f});

    // Header bar
    cv.fillRect(0, 0, kAudioSheetWidth, 44, {0.025f, 0.036f, 0.055f}, 1.0f);
    cv.fillRect(0, 43, kAudioSheetWidth, 45, {0.18f, 0.45f, 0.68f}, 1.0f);
    cv.drawText(20, 14, "AE::ACOUSTICS (C21) - HERTZIAN MODAL, STICK-SLIP, DEBRIS & EYRING-SABINE 8CH FDN (48KHZ)",
                {0.92f, 0.96f, 1.00f}, 2);

    const int margin = 16;
    const int pW = (kAudioSheetWidth - margin * 3) / 2;
    const int pH = (kAudioSheetHeight - 46 - margin * 3) / 2;
    const int pX[2] = {margin, margin * 2 + pW};
    const int pY[2] = {46 + margin, 46 + margin * 2 + pH};

    auto drawPanelFrame = [&](int col, int row, const char* title) {
        const int x = pX[col], y = pY[row];
        cv.fillRect(x, y, x + pW, y + pH, {0.062f, 0.078f, 0.108f}, 1.0f);
        cv.fillRect(x, y, x + pW, y + 30, {0.085f, 0.115f, 0.165f}, 1.0f);
        cv.strokeRect(x, y, x + pW, y + pH, {0.22f, 0.34f, 0.48f}, 1.0f);
        cv.drawText(x + 12, y + 8, title, {0.90f, 0.95f, 1.00f}, 2);
    };

    // =========================================================================
    // PANEL 1: 4 Material-Pair Hertzian Contact Spectrograms (0..12 kHz)
    // =========================================================================
    drawPanelFrame(0, 0, "1. HERTZIAN CONTACT SPECTROGRAMS (4 MATERIAL PAIRS, 0..12 KHZ)");
    {
        const int vx = pX[0] + 46, vy = pY[0] + 44, vw = pW - 60, vh = pH - 68;
        const int gap = 10;
        const int subW = (vw - gap * 3) / 4;

        // Y-axis frequency ticks (0, 3, 6, 9, 12 kHz)
        const char* yLbls[5] = {"12K", " 9K", " 6K", " 3K", " 0K"};
        for (int g = 0; g < 5; ++g) {
            const int gy = vy + (vh * g) / 4;
            cv.drawText(pX[0] + 8, gy - 3, yLbls[g], {0.65f, 0.78f, 0.90f}, 1);
        }

        for (int i = 0; i < 4; ++i) {
            const int sx = vx + i * (subW + gap);
            const auto& mp = data.impacts[static_cast<size_t>(i)];
            cv.fillRect(sx, vy, sx + subW, vy + vh, {0.02f, 0.025f, 0.04f}, 1.0f);
            drawSpectrogram(cv, sx, vy, sx + subW, vy + vh, mp.mono, 12000.0, mp.centroid_hz);
            cv.strokeRect(sx, vy, sx + subW, vy + vh, {0.26f, 0.38f, 0.52f}, 1.0f);

            char badge[64];
            std::snprintf(badge, sizeof(badge), "FC=%dHZ TC=%.2FMS",
                          static_cast<int>(detRoundI64(mp.centroid_hz)),
                          static_cast<double>(mp.tc_ms));
            cv.fillRect(sx + 2, vy + 2, sx + subW - 2, vy + 28, {0.02f, 0.03f, 0.05f}, 0.78f);
            cv.drawText(sx + 6, vy + 5, mp.label.c_str(), {0.96f, 0.98f, 1.00f}, 1);
            cv.drawText(sx + 6, vy + 16, badge, {0.22f, 0.95f, 1.00f}, 1);
        }
        cv.drawText(vx, vy + vh + 8, "CYAN DASHED LINE = ENERGY-WEIGHTED SPECTRAL CENTROID (ZERO MATERIAL IF/ELSE)",
                    {0.68f, 0.84f, 0.95f}, 1);
    }

    // =========================================================================
    // PANEL 2: Continuous Stick-Slip Sweep (0.2 -> 4.0 m/s) + Debris Cascade
    // =========================================================================
    drawPanelFrame(1, 0, "2. STICK-SLIP VELOCITY SWEEP (0.2->4.0 M/S) + MICROGRAINPOOL[64] DEBRIS");
    {
        const int vx = pX[1] + 50, vy = pY[0] + 44, vw = pW - 66, vh = pH - 64;
        const int specH = (vh * 58) / 100;
        const int waveY = vy + specH + 26;
        const int waveH = vh - specH - 26;

        // Top: Stick-Slip velocity sweep spectrogram
        drawSpectrogram(cv, vx, vy, vx + vw, vy + specH, data.friction_sweep_mono, 12000.0);
        cv.strokeRect(vx, vy, vx + vw, vy + specH, {0.26f, 0.38f, 0.52f}, 1.0f);
        cv.drawText(pX[1] + 10, vy + 2, "12K", {0.65f, 0.78f, 0.90f}, 1);
        cv.drawText(pX[1] + 10, vy + specH / 2 - 3, " 6K", {0.65f, 0.78f, 0.90f}, 1);
        cv.drawText(pX[1] + 10, vy + specH - 8, " 0K", {0.65f, 0.78f, 0.90f}, 1);
        cv.drawText(vx + 6, vy + specH + 6, "VT=0.2 M/S", {0.72f, 0.84f, 0.95f}, 1);
        cv.drawText(vx + vw / 2 - 34, vy + specH + 6, "VT=2.0 M/S", {0.72f, 0.84f, 0.95f}, 1);
        cv.drawText(vx + vw - 76, vy + specH + 6, "VT=4.0 M/S", {0.72f, 0.84f, 0.95f}, 1);

        // Bottom: High-Energy Debris Cascade Waveform
        cv.fillRect(vx, waveY, vx + vw, waveY + waveH, {0.030f, 0.042f, 0.064f}, 1.0f);
        drawWaveform(cv, vx + 2, waveY + 18, vx + vw - 2, waveY + waveH - 4,
                     data.debris_cascade_mono, {1.00f, 0.76f, 0.24f});
        cv.strokeRect(vx, waveY, vx + vw, waveY + waveH, {0.26f, 0.38f, 0.52f}, 1.0f);
        char debTitle[96];
        std::snprintf(debTitle, sizeof(debTitle),
                      "HIGH-ENERGY FRACTURE DEBRIS CASCADE (MICROGRAINPOOL[64], GRAINS=%u, 0 HEAP ALLOC)",
                      data.debris_grain_count);
        cv.drawText(vx + 8, waveY + 5, debTitle, {1.00f, 0.88f, 0.50f}, 1);
    }

    // =========================================================================
    // PANEL 3: 24-Tap Image-Source Early Reflections (Small Room vs Large Hall)
    // =========================================================================
    drawPanelFrame(0, 1, "3. 24-TAP IMAGE-SOURCE EARLY REFLECTIONS (6 1ST-ORDER + 18 2ND-ORDER)");
    {
        const int vx = pX[0] + 54, vy = pY[1] + 46, vw = pW - 72, vh = pH - 68;
        const int subH = (vh - 28) / 2;

        auto drawTapSubpanel = [&](int idx, const std::string& label,
                                   const std::array<EarlyTapInfo, kEarlyTapCount>& taps,
                                   float maxMs) {
            const int sy0 = vy + idx * (subH + 28);
            const int sy1 = sy0 + subH;
            cv.fillRect(vx, sy0, vx + vw, sy1, {0.030f, 0.042f, 0.064f}, 1.0f);
            cv.strokeRect(vx, sy0, vx + vw, sy1, {0.24f, 0.35f, 0.48f}, 1.0f);

            // Gridlines
            for (int g = 1; g <= 3; ++g) {
                const int gy = sy0 + (subH * g) / 4;
                cv.fillRect(vx, gy, vx + vw, gy + 1, {0.12f, 0.17f, 0.25f}, 0.8f);
            }
            for (int g = 1; g <= 5; ++g) {
                const int gx = vx + (vw * g) / 6;
                cv.fillRect(gx, sy0, gx + 1, sy1, {0.12f, 0.17f, 0.25f}, 0.8f);
            }

            // Normalize stems by max tap amplitude in this room so relative falloff is crystal clear
            float maxAmp = 1e-5f;
            for (const auto& t : taps) {
                const float a = std::max(std::abs(t.gain_l), std::abs(t.gain_r));
                if (a > maxAmp) maxAmp = a;
            }

            for (const auto& t : taps) {
                const float u = clamp01(t.delay_ms / maxMs);
                const int sx = vx + 4 + static_cast<int>(u * static_cast<float>(vw - 8));
                const float a = std::max(std::abs(t.gain_l), std::abs(t.gain_r)) / maxAmp;
                const int stemH = std::max(6, static_cast<int>(a * static_cast<float>(subH - 30)));
                const ColorF col = (t.order == 1) ? ColorF{0.16f, 0.90f, 1.00f} : ColorF{1.00f, 0.72f, 0.22f};
                cv.fillRect(sx - 1, sy1 - stemH, sx + 2, sy1 - 1, col, 0.95f);
                cv.fillRect(sx - 3, sy1 - stemH - 2, sx + 4, sy1 - stemH + 2, col, 1.0f);
            }

            cv.drawText(vx + 8, sy0 + 6, label.c_str(), {0.92f, 0.96f, 1.00f}, 1);
            cv.drawText(pX[0] + 10, sy0 + 6, "1.0", {0.65f, 0.78f, 0.90f}, 1);
            cv.drawText(pX[0] + 10, sy1 - 10, "0.0", {0.65f, 0.78f, 0.90f}, 1);
            char xMaxLbl[32];
            std::snprintf(xMaxLbl, sizeof(xMaxLbl), "%.0F MS", static_cast<double>(maxMs));
            cv.drawText(vx, sy1 + 5, "0 MS", {0.65f, 0.78f, 0.90f}, 1);
            cv.drawText(vx + vw - 42, sy1 + 5, xMaxLbl, {0.65f, 0.78f, 0.90f}, 1);
        };

        drawTapSubpanel(0, data.small_room_label + "  |  CYAN=1ST ORDER (6)  GOLD=2ND ORDER (18)",
                        data.small_room_taps, 35.0f);
        drawTapSubpanel(1, data.large_room_label + "  |  CYAN=1ST ORDER (6)  GOLD=2ND ORDER (18)",
                        data.large_room_taps, 220.0f);
    }

    // =========================================================================
    // PANEL 4: Schroeder Backward Integration EDC (Measured vs Eyring-Sabine)
    // =========================================================================
    drawPanelFrame(1, 1, "4. SCHROEDER EDC (DB): CLOSET / HALL / CATHEDRAL / OUTDOOR VS THEORY");
    {
        const int vx = pX[1] + 54, vy = pY[1] + 46, vw = pW - 72, vh = pH - 86;
        cv.fillRect(vx, vy, vx + vw, vy + vh, {0.030f, 0.042f, 0.064f}, 1.0f);
        cv.strokeRect(vx, vy, vx + vw, vy + vh, {0.26f, 0.38f, 0.52f}, 1.0f);

        constexpr float kMinDb = -65.0f;
        constexpr float kMaxDb = 0.0f;
        constexpr float kMaxT  = 2.6f;

        auto dbToY = [&](float db) -> float {
            const float u = clamp01((db - kMinDb) / (kMaxDb - kMinDb));
            return static_cast<float>(vy + vh - 1) - u * static_cast<float>(vh - 1);
        };
        auto tToX = [&](float t) -> float {
            const float u = clamp01(t / kMaxT);
            return static_cast<float>(vx) + u * static_cast<float>(vw - 1);
        };

        // Horizontal dB gridlines (0, -15, -30, -45, -60 dB)
        for (int db = 0; db >= -60; db -= 15) {
            const int gy = static_cast<int>(detRoundI64(dbToY(static_cast<float>(db))));
            const ColorF gc = (db == -45) ? ColorF{0.85f, 0.25f, 0.28f} : ColorF{0.14f, 0.20f, 0.29f};
            cv.fillRect(vx, gy, vx + vw, gy + 1, gc, (db == -45) ? 0.90f : 0.75f);
            char lbl[16];
            std::snprintf(lbl, sizeof(lbl), "%3d", db);
            cv.drawText(pX[1] + 12, gy - 3, lbl, {0.68f, 0.78f, 0.90f}, 1);
        }

        // T20 regression band markers (-5 dB and -25 dB)
        const float y5  = dbToY(-5.0f);
        const float y25 = dbToY(-25.0f);
        cv.drawLine(static_cast<float>(vx), y5,  static_cast<float>(vx + vw - 1), y5,  1.0f,
                    {0.42f, 0.56f, 0.72f}, 0.65f, vx, vy, vx + vw, vy + vh, true);
        cv.drawLine(static_cast<float>(vx), y25, static_cast<float>(vx + vw - 1), y25, 1.0f,
                    {0.42f, 0.56f, 0.72f}, 0.65f, vx, vy, vx + vw, vy + vh, true);

        // Vertical time gridlines (0.5, 1.0, 1.5, 2.0, 2.5 s)
        for (int k = 0; k <= 5; ++k) {
            const float ts = static_cast<float>(k) * 0.5f;
            const int gx = static_cast<int>(detRoundI64(tToX(ts)));
            cv.fillRect(gx, vy, gx + 1, vy + vh, {0.13f, 0.19f, 0.27f}, 0.7f);
            char tlbl[16];
            std::snprintf(tlbl, sizeof(tlbl), "%.1FS", static_cast<double>(ts));
            cv.drawText(gx - 10, vy + vh + 6, tlbl, {0.68f, 0.78f, 0.90f}, 1);
        }

        const ColorF roomCols[4] = {
            {0.18f, 0.88f, 1.00f}, // Closet (cyan)
            {0.26f, 0.94f, 0.54f}, // Medium Hall (green)
            {1.00f, 0.78f, 0.22f}, // Cathedral (amber)
            {1.00f, 0.36f, 0.42f}, // Outdoor (coral)
        };

        for (int r = 0; r < 4; ++r) {
            const auto& rp = data.rooms[static_cast<size_t>(r)];
            const ColorF col = roomCols[r];

            // Theoretical Eyring-Sabine decay line: L(t) = -60 * t / RT60_theory
            if (!rp.is_outdoor && rp.theory_rt60 > 0.01) {
                const float tEnd = std::min(kMaxT, static_cast<float>(rp.theory_rt60 * (-kMinDb / 60.0)));
                const float dbEnd = -60.0f * (tEnd / static_cast<float>(rp.theory_rt60));
                cv.drawLine(tToX(0.0f), dbToY(0.0f), tToX(tEnd), dbToY(dbEnd), 1.4f,
                            lerpColor(col, {1.0f, 1.0f, 1.0f}, 0.45f), 0.78f,
                            vx, vy, vx + vw, vy + vh, true);
            }

            // Measured Schroeder EDC curve (solid thick line; plotted ONLY when Schroeder EDC is valid!)
            const size_t n = rp.edc_db.size();
            if (rp.edc_valid && n >= 2u) {
                for (size_t i = 0u; i + 1u < n; ++i) {
                    const float t0 = static_cast<float>(rp.duration_sec * static_cast<double>(i) / static_cast<double>(n - 1u));
                    const float t1 = static_cast<float>(rp.duration_sec * static_cast<double>(i + 1u) / static_cast<double>(n - 1u));
                    if (t0 > kMaxT) break;
                    cv.drawLine(tToX(t0), dbToY(rp.edc_db[i]), tToX(t1), dbToY(rp.edc_db[i + 1u]),
                                2.0f, col, 0.96f, vx, vy, vx + vw, vy + vh, false);
                }
            } else if (rp.is_outdoor) {
                // Explicit anechoic control badge inside Panel 4 (never fabricate a decay curve)
                const int bx = vx + vw - 260;
                const int by = vy + 10 + r * 16;
                cv.fillRect(bx, by, bx + 250, by + 13, {0.10f, 0.05f, 0.06f}, 0.92f);
                cv.strokeRect(bx, by, bx + 250, by + 13, col, 0.90f);
                cv.drawText(bx + 6, by + 3, "OUTDOOR: ANECHOIC (NO TAIL, T20 N/A)", col, 1);
            } else {
                // Distinct indoor invalid-measurement badge (never mislabel indoor failure as outdoor anechoic, A258)
                const int bx = vx + vw - 260;
                const int by = vy + 10 + r * 16;
                cv.fillRect(bx, by, bx + 250, by + 13, {0.10f, 0.07f, 0.04f}, 0.92f);
                cv.strokeRect(bx, by, bx + 250, by + 13, col, 0.90f);
                char badge[64];
                std::snprintf(badge, sizeof(badge), "%s: INVALID DECAY (T20 N/A)", rp.label.c_str());
                cv.drawText(bx + 6, by + 3, badge, col, 1);
            }

            // Legend row at bottom of panel 4
            const int lx = vx + (r & 1) * (vw / 2);
            const int ly = vy + vh + 22 + (r >> 1) * 14;
            cv.fillRect(lx, ly + 1, lx + 12, ly + 7, col, 1.0f);
            char leg[96];
            if (rp.is_outdoor) {
                std::snprintf(leg, sizeof(leg), "%s: ANECHOIC (NO TAIL, T20 N/A)", rp.label.c_str());
            } else if (!rp.edc_valid) {
                std::snprintf(leg, sizeof(leg), "%s: INVALID DECAY (T20 N/A)", rp.label.c_str());
            } else if (rp.theory_rt60 <= 1e-6) {
                std::snprintf(leg, sizeof(leg), "%s MEAS=%.2FS TH=N/A (ERR N/A)",
                              rp.label.c_str(), rp.measured_rt60);
            } else {
                const double errPct = 100.0 * (rp.measured_rt60 - rp.theory_rt60) / rp.theory_rt60;
                std::snprintf(leg, sizeof(leg), "%s MEAS=%.2FS TH=%.2FS (%+.1F%%)",
                              rp.label.c_str(), rp.measured_rt60, rp.theory_rt60, errPct);
            }
            cv.drawText(lx + 18, ly, leg, {0.86f, 0.93f, 1.00f}, 1);
        }
    }

    cv.exportRgb8(outRgb, outRgbSha256Hex);
}

void encodeDeterministicPngRgb8(const uint8_t* rgb, int width, int height,
                                std::vector<uint8_t>& outPngBytes,
                                std::string& outPngSha256Hex) {
    outPngBytes.clear();
    if (!rgb || width <= 0 || height <= 0) {
        outPngSha256Hex.clear();
        return;
    }

    const size_t rowBytes = static_cast<size_t>(width) * 3u;
    const size_t rawLen   = (1u + rowBytes) * static_cast<size_t>(height);

    // Build filtered scanline stream (filter byte 0 = None per row)
    std::vector<uint8_t> raw(rawLen);
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * (1u + rowBytes);
        dst[0] = 0u;
        std::memcpy(dst + 1u, rgb + static_cast<size_t>(y) * rowBytes, rowBytes);
    }

    // Wrap raw scanlines in deterministic zlib stream using uncompressed DEFLATE stored blocks (BTYPE=00)
    std::vector<uint8_t> zstream;
    zstream.reserve(rawLen + (rawLen / 65535u + 2u) * 5u + 16u);
    zstream.push_back(0x78u); // CMF: DEFLATE, 32K window
    zstream.push_back(0x01u); // FLG: no dict, check bits valid (0x7801 % 31 == 0)

    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    size_t offset = 0u;
    while (offset < rawLen) {
        const size_t chunk = std::min<size_t>(65535u, rawLen - offset);
        const bool isFinal = (offset + chunk >= rawLen);
        const uint16_t len16  = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);

        zstream.push_back(isFinal ? 0x01u : 0x00u);
        zstream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zstream.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        zstream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zstream.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));

        const uint8_t* p = raw.data() + offset;
        zstream.insert(zstream.end(), p, p + chunk);

        // Update Adler-32 checksum
        for (size_t i = 0u; i < chunk; ++i) {
            s1 += p[i];
            if (s1 >= 65521u) s1 -= 65521u;
            s2 += s1;
            if (s2 >= 65521u) s2 -= 65521u;
        }
        offset += chunk;
    }
    const uint32_t adler = (s2 << 16) | s1;
    pushBe32(zstream, adler);

    // Assemble PNG file: Signature + IHDR + IDAT + IEND
    static constexpr uint8_t kPngSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    outPngBytes.reserve(zstream.size() + 128u);
    outPngBytes.insert(outPngBytes.end(), kPngSig, kPngSig + 8);

    uint8_t ihdr[13]{};
    ihdr[0] = static_cast<uint8_t>((width >> 24) & 0xFF);
    ihdr[1] = static_cast<uint8_t>((width >> 16) & 0xFF);
    ihdr[2] = static_cast<uint8_t>((width >> 8) & 0xFF);
    ihdr[3] = static_cast<uint8_t>(width & 0xFF);
    ihdr[4] = static_cast<uint8_t>((height >> 24) & 0xFF);
    ihdr[5] = static_cast<uint8_t>((height >> 16) & 0xFF);
    ihdr[6] = static_cast<uint8_t>((height >> 8) & 0xFF);
    ihdr[7] = static_cast<uint8_t>(height & 0xFF);
    ihdr[8] = 8u;  // bit depth = 8
    ihdr[9] = 2u;  // color type = 2 (RGB truecolor)
    ihdr[10] = 0u; // compression = deflate
    ihdr[11] = 0u; // filter = standard
    ihdr[12] = 0u; // interlace = none
    appendPngChunk(outPngBytes, "IHDR", ihdr, sizeof(ihdr));
    appendPngChunk(outPngBytes, "IDAT", zstream.data(), zstream.size());
    appendPngChunk(outPngBytes, "IEND", nullptr, 0u);

    Sha256 sha;
    sha.update(outPngBytes.data(), outPngBytes.size());
    outPngSha256Hex = sha.hexDigest();
}

bool writeDeterministicPngFile(const std::string& path,
                               const std::vector<uint8_t>& pngBytes) {
    if (path.empty() || pngBytes.empty()) return false;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(pngBytes.data()), static_cast<std::streamsize>(pngBytes.size()));
    return static_cast<bool>(f);
}

} // namespace ae::acoustics
