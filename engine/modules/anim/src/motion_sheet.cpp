#include "ae/anim/motion_sheet.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

namespace ae::motion {

namespace {

using ae::anim::clamp01;
using ae::anim::clampf;
using ae::anim::cross;
using ae::anim::detAbs;
using ae::anim::detCos;
using ae::anim::detFloor;
using ae::anim::detSin;
using ae::anim::detSqrt;
using ae::anim::dot;
using ae::anim::kDeg2Rad;
using ae::anim::length;
using ae::anim::lerp;
using ae::anim::lerpf;
using ae::anim::normalize;

struct ColorF {
    float r = 0.0f, g = 0.0f, b = 0.0f;
};

inline ColorF lerpColor(ColorF a, ColorF b, float t) noexcept {
    const float k = clamp01(t);
    return {lerpf(a.r, b.r, k), lerpf(a.g, b.g, k), lerpf(a.b, b.b, k)};
}

// Perceptual time-ramp color: deep azure -> cyan -> amber gold -> bright coral
inline ColorF timeRampColor(float t) noexcept {
    const float u = clamp01(t);
    if (u < 0.35f) {
        return lerpColor({0.14f, 0.42f, 0.88f}, {0.12f, 0.80f, 0.88f}, u / 0.35f);
    }
    if (u < 0.72f) {
        return lerpColor({0.12f, 0.80f, 0.88f}, {0.98f, 0.80f, 0.20f}, (u - 0.35f) / 0.37f);
    }
    return lerpColor({0.98f, 0.80f, 0.20f}, {1.00f, 0.38f, 0.22f}, (u - 0.72f) / 0.28f);
}

inline ColorF phaseRampColor(uint8_t phase, float t) noexcept {
    if (phase == 0u) return lerpColor({0.20f, 0.36f, 0.88f}, {0.32f, 0.62f, 0.96f}, t);
    if (phase == 1u) return lerpColor({0.10f, 0.88f, 0.85f}, {1.00f, 0.86f, 0.18f}, t);
    return lerpColor({1.00f, 0.46f, 0.18f}, {0.96f, 0.25f, 0.56f}, t);
}

struct Canvas {
    int width  = 0;
    int height = 0;
    std::vector<float> rgb;   // Linear-ish [0,1] RGB buffer for clean anti-aliased blending
    std::vector<float> depth; // Per-pixel Z-buffer (larger = farther)

    Canvas(int w, int h)
        : width(w), height(h),
          rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0.0f),
          depth(static_cast<size_t>(w) * static_cast<size_t>(h), 1e9f) {}

    void clear(ColorF bg) noexcept {
        const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
        for (size_t i = 0u; i < n; ++i) {
            rgb[i * 3u + 0u] = bg.r;
            rgb[i * 3u + 1u] = bg.g;
            rgb[i * 3u + 2u] = bg.b;
            depth[i] = 1e9f;
        }
    }

    void clearRectDepth(int x0, int y0, int x1, int y1) noexcept {
        const int lx0 = std::max(0, x0), ly0 = std::max(0, y0);
        const int lx1 = std::min(width, x1), ly1 = std::min(height, y1);
        for (int y = ly0; y < ly1; ++y) {
            float* drow = depth.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = lx0; x < lx1; ++x) drow[x] = 1e9f;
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

    inline void blendPixelDepth(int x, int y, float z, ColorF c, float a, bool writeDepth) noexcept {
        if (x < 0 || y < 0 || x >= width || y >= height || a <= 0.001f) return;
        const size_t p = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
        if (z > depth[p] + 1e-4f) return;
        const float ka = clamp01(a);
        const size_t idx = p * 3u;
        rgb[idx + 0u] = rgb[idx + 0u] * (1.0f - ka) + c.r * ka;
        rgb[idx + 1u] = rgb[idx + 1u] * (1.0f - ka) + c.g * ka;
        rgb[idx + 2u] = rgb[idx + 2u] * (1.0f - ka) + c.b * ka;
        if (writeDepth && ka >= 0.85f) depth[p] = z;
    }

    void fillRect(int x0, int y0, int x1, int y1, ColorF c, float a = 1.0f) noexcept {
        const int lx0 = std::max(0, x0), ly0 = std::max(0, y0);
        const int lx1 = std::min(width, x1), ly1 = std::min(height, y1);
        for (int y = ly0; y < ly1; ++y) {
            for (int x = lx0; x < lx1; ++x) blendPixel(x, y, c, a);
        }
    }

    void fillRectGradientY(int x0, int y0, int x1, int y1, ColorF topC, ColorF botC) noexcept {
        const int lx0 = std::max(0, x0), ly0 = std::max(0, y0);
        const int lx1 = std::min(width, x1), ly1 = std::min(height, y1);
        const float invH = 1.0f / static_cast<float>(std::max(1, y1 - y0));
        for (int y = ly0; y < ly1; ++y) {
            const ColorF c = lerpColor(topC, botC, static_cast<float>(y - y0) * invH);
            for (int x = lx0; x < lx1; ++x) blendPixel(x, y, c, 1.0f);
        }
    }

    void strokeRect(int x0, int y0, int x1, int y1, ColorF c, float a = 1.0f) noexcept {
        for (int x = x0; x < x1; ++x) {
            blendPixel(x, y0, c, a);
            blendPixel(x, y1 - 1, c, a);
        }
        for (int y = y0; y < y1; ++y) {
            blendPixel(x0, y, c, a);
            blendPixel(x1 - 1, y, c, a);
        }
    }

    // Smooth SDF anti-aliased 2D line segment (with optional dashed pattern & viewport clip)
    void drawLineAA(float x0, float y0, float x1, float y1, float radius, ColorF c, float alpha,
                    int clipX0, int clipY0, int clipX1, int clipY1, bool dashed = false) noexcept {
        const float dx = x1 - x0;
        const float dy = y1 - y0;
        const float segLen = detSqrt(dx * dx + dy * dy);
        if (segLen < 1e-4f) return;
        const float pad = radius + 1.5f;
        const int minX = std::max(clipX0, static_cast<int>(detFloor(std::min(x0, x1) - pad)));
        const int maxX = std::min(clipX1 - 1, static_cast<int>(detFloor(std::max(x0, x1) + pad + 1.0f)));
        const int minY = std::max(clipY0, static_cast<int>(detFloor(std::min(y0, y1) - pad)));
        const int maxY = std::min(clipY1 - 1, static_cast<int>(detFloor(std::max(y0, y1) + pad + 1.0f)));
        const float invL2 = 1.0f / (dx * dx + dy * dy);

        for (int py = minY; py <= maxY; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            for (int px = minX; px <= maxX; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float t = clamp01(((fx - x0) * dx + (fy - y0) * dy) * invL2);
                if (dashed) {
                    const float distAlong = t * segLen;
                    const int phase = static_cast<int>(detFloor(distAlong * 0.14f)) & 1;
                    if (phase != 0) continue;
                }
                const float cx = x0 + dx * t;
                const float cy = y0 + dy * t;
                const float d = detSqrt((fx - cx) * (fx - cx) + (fy - cy) * (fy - cy));
                const float cov = clamp01((radius + 0.8f - d) / 1.6f);
                if (cov > 0.001f) blendPixel(px, py, c, alpha * cov);
            }
        }
    }

    // Crisp 5x7 ASCII bitmap font (uppercase/digits/symbols) for deterministic panel headers & plot ticks
    static uint8_t glyphRow(char ch, int row) noexcept {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
        auto g = [&](uint8_t r0, uint8_t r1, uint8_t r2, uint8_t r3, uint8_t r4, uint8_t r5, uint8_t r6) -> uint8_t {
            const uint8_t rows[7] = {r0, r1, r2, r3, r4, r5, r6};
            return rows[row];
        };
        switch (ch) {
            case 'A': return g(0x0E,0x11,0x11,0x1F,0x11,0x11,0x11);
            case 'B': return g(0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E);
            case 'C': return g(0x0E,0x11,0x10,0x10,0x10,0x11,0x0E);
            case 'D': return g(0x1C,0x12,0x11,0x11,0x11,0x12,0x1C);
            case 'E': return g(0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F);
            case 'F': return g(0x1F,0x10,0x10,0x1E,0x10,0x10,0x10);
            case 'G': return g(0x0E,0x11,0x10,0x17,0x11,0x11,0x0F);
            case 'H': return g(0x11,0x11,0x11,0x1F,0x11,0x11,0x11);
            case 'I': return g(0x0E,0x04,0x04,0x04,0x04,0x04,0x0E);
            case 'J': return g(0x07,0x02,0x02,0x02,0x02,0x12,0x0C);
            case 'K': return g(0x11,0x12,0x14,0x18,0x14,0x12,0x11);
            case 'L': return g(0x10,0x10,0x10,0x10,0x10,0x10,0x1F);
            case 'M': return g(0x11,0x1B,0x15,0x15,0x11,0x11,0x11);
            case 'N': return g(0x11,0x19,0x15,0x13,0x11,0x11,0x11);
            case 'O': return g(0x0E,0x11,0x11,0x11,0x11,0x11,0x0E);
            case 'P': return g(0x1E,0x11,0x11,0x1E,0x10,0x10,0x10);
            case 'Q': return g(0x0E,0x11,0x11,0x11,0x15,0x12,0x0D);
            case 'R': return g(0x1E,0x11,0x11,0x1E,0x14,0x12,0x11);
            case 'S': return g(0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E);
            case 'T': return g(0x1F,0x04,0x04,0x04,0x04,0x04,0x04);
            case 'U': return g(0x11,0x11,0x11,0x11,0x11,0x11,0x0E);
            case 'V': return g(0x11,0x11,0x11,0x11,0x11,0x0A,0x04);
            case 'W': return g(0x11,0x11,0x11,0x15,0x15,0x1B,0x11);
            case 'X': return g(0x11,0x11,0x0A,0x04,0x0A,0x11,0x11);
            case 'Y': return g(0x11,0x11,0x0A,0x04,0x04,0x04,0x04);
            case 'Z': return g(0x1F,0x01,0x02,0x04,0x08,0x10,0x1F);
            case '0': return g(0x0E,0x11,0x13,0x15,0x19,0x11,0x0E);
            case '1': return g(0x04,0x0C,0x04,0x04,0x04,0x04,0x0E);
            case '2': return g(0x0E,0x11,0x01,0x02,0x04,0x08,0x1F);
            case '3': return g(0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E);
            case '4': return g(0x02,0x06,0x0A,0x12,0x1F,0x02,0x02);
            case '5': return g(0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E);
            case '6': return g(0x06,0x08,0x10,0x1E,0x11,0x11,0x0E);
            case '7': return g(0x1F,0x01,0x02,0x04,0x08,0x08,0x08);
            case '8': return g(0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E);
            case '9': return g(0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C);
            case '.': return g(0x00,0x00,0x00,0x00,0x00,0x0C,0x0C);
            case ',': return g(0x00,0x00,0x00,0x00,0x04,0x04,0x08);
            case ':': return g(0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00);
            case '-': return g(0x00,0x00,0x00,0x1F,0x00,0x00,0x00);
            case '+': return g(0x00,0x04,0x04,0x1F,0x04,0x04,0x00);
            case '=': return g(0x00,0x00,0x1F,0x00,0x1F,0x00,0x00);
            case '/': return g(0x01,0x02,0x02,0x04,0x08,0x08,0x10);
            case '(': return g(0x02,0x04,0x08,0x08,0x08,0x04,0x02);
            case ')': return g(0x08,0x04,0x02,0x02,0x02,0x04,0x08);
            case '[': return g(0x0E,0x08,0x08,0x08,0x08,0x08,0x0E);
            case ']': return g(0x0E,0x02,0x02,0x02,0x02,0x02,0x0E);
            case '|': return g(0x04,0x04,0x04,0x04,0x04,0x04,0x04);
            case '<': return g(0x02,0x04,0x08,0x10,0x08,0x04,0x02);
            case '>': return g(0x08,0x04,0x02,0x01,0x02,0x04,0x08);
            case '*': return g(0x00,0x15,0x0E,0x1F,0x0E,0x15,0x00);
            case '%': return g(0x19,0x19,0x02,0x04,0x08,0x13,0x13);
            default:  return 0u;
        }
    }

    void drawText(int x, int y, const char* text, ColorF c, int scale = 2) noexcept {
        if (!text) return;
        int cx = x;
        for (const char* p = text; *p; ++p) {
            for (int r = 0; r < 7; ++r) {
                const uint8_t bits = glyphRow(*p, r);
                for (int col = 0; col < 5; ++col) {
                    if ((bits & (1u << (4 - col))) != 0u) {
                        for (int sy = 0; sy < scale; ++sy) {
                            for (int sx = 0; sx < scale; ++sx) {
                                blendPixel(cx + col * scale + sx, y + r * scale + sy, c, 1.0f);
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    void exportRgb8(std::vector<uint8_t>& outRgb, std::string& outSha256Hex) const {
        const size_t n = rgb.size();
        outRgb.resize(n);
        for (size_t i = 0u; i < n; ++i) {
            const float v = clamp01(rgb[i]);
            // Deterministic sRGB-like lift (sqrt approximation without libm pow)
            const float g = 0.25f * v + 0.75f * detSqrt(v);
            const int iv = static_cast<int>(detFloor(clamp01(g) * 255.0f + 0.5f));
            outRgb[i] = static_cast<uint8_t>(std::clamp(iv, 0, 255));
        }
        ae::anim::DetSha256 sha;
        sha.update(outRgb.data(), outRgb.size());
        char hex[65]{};
        sha.finalizeHex(hex);
        outSha256Hex.assign(hex, 64u);
    }
};

// Perspective 3D Camera for clean deterministic viewport projection
struct Camera3D {
    Vec3  eye{};
    Vec3  right{};
    Vec3  up{};
    Vec3  fwd{};
    float focalPx = 700.0f;
    int   vpX = 0, vpY = 0, vpW = 100, vpH = 100;

    static Camera3D lookAt(Vec3 eyeP, Vec3 targetP, float fovYDeg, int x, int y, int w, int h) noexcept {
        Camera3D cam{};
        cam.eye = eyeP;
        cam.vpX = x; cam.vpY = y; cam.vpW = w; cam.vpH = h;
        cam.fwd = normalize(targetP - eyeP);
        cam.right = normalize(cross(cam.fwd, {0.0f, 1.0f, 0.0f}));
        cam.up = normalize(cross(cam.right, cam.fwd));
        const float halfRad = 0.5f * fovYDeg * kDeg2Rad;
        const float tanH = detSin(halfRad) / std::max(detCos(halfRad), 1e-4f);
        cam.focalPx = (0.5f * static_cast<float>(h)) / std::max(tanH, 1e-4f);
        return cam;
    }

    bool project(const Vec3& p, float& sx, float& sy, float& sz) const noexcept {
        const Vec3 rel = p - eye;
        const float z = dot(rel, fwd);
        if (z <= 0.15f) return false;
        const float x = dot(rel, right);
        const float y = dot(rel, up);
        const float invZ = focalPx / z;
        sx = static_cast<float>(vpX) + 0.5f * static_cast<float>(vpW) + x * invZ;
        sy = static_cast<float>(vpY) + 0.5f * static_cast<float>(vpH) - y * invZ;
        sz = z;
        return true;
    }
};

// Rasterize translucent 3D triangle with depth test (no depth write for glass/terrain overlays)
void drawTri3D(Canvas& cv, const Camera3D& cam, Vec3 a, Vec3 b, Vec3 c, ColorF col, float alpha, bool writeDepth) noexcept {
    float ax, ay, az, bx, by, bz, cx, cy, cz;
    if (!cam.project(a, ax, ay, az) || !cam.project(b, bx, by, bz) || !cam.project(c, cx, cy, cz)) return;

    const int minX = std::max(cam.vpX, static_cast<int>(detFloor(std::min({ax, bx, cx}))));
    const int maxX = std::min(cam.vpX + cam.vpW - 1, static_cast<int>(detFloor(std::max({ax, bx, cx}) + 1.0f)));
    const int minY = std::max(cam.vpY, static_cast<int>(detFloor(std::min({ay, by, cy}))));
    const int maxY = std::min(cam.vpY + cam.vpH - 1, static_cast<int>(detFloor(std::max({ay, by, cy}) + 1.0f)));

    const float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (detAbs(area) < 0.25f) return;
    const float invA = 1.0f / area;

    // Simple directional key + sky lighting on face normal
    const Vec3 n = normalize(cross(b - a, c - a));
    const Vec3 lightDir = normalize({0.45f, 0.85f, 0.35f});
    const float ndl = clamp01(detAbs(dot(n, lightDir)));
    const ColorF lit = {col.r * (0.45f + 0.60f * ndl),
                        col.g * (0.45f + 0.60f * ndl),
                        col.b * (0.45f + 0.60f * ndl)};

    for (int py = minY; py <= maxY; ++py) {
        const float fy = static_cast<float>(py) + 0.5f;
        for (int px = minX; px <= maxX; ++px) {
            const float fx = static_cast<float>(px) + 0.5f;
            const float w0 = ((bx - fx) * (cy - fy) - (by - fy) * (cx - fx)) * invA;
            const float w1 = ((cx - fx) * (ay - fy) - (cy - fy) * (ax - fx)) * invA;
            const float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                const float z = w0 * az + w1 * bz + w2 * cz;
                cv.blendPixelDepth(px, py, z, lit, alpha, writeDepth);
            }
        }
    }
}

void drawLine3D(Canvas& cv, const Camera3D& cam, Vec3 a, Vec3 b, float pxRadius, ColorF col, float alpha, bool dashed = false) noexcept {
    float ax, ay, az, bx, by, bz;
    if (!cam.project(a, ax, ay, az) || !cam.project(b, bx, by, bz)) return;
    cv.drawLineAA(ax, ay, bx, by, pxRadius, col, alpha, cam.vpX, cam.vpY, cam.vpX + cam.vpW, cam.vpY + cam.vpH, dashed);
}

// Anti-aliased shaded 3D capsule bone with Lambert + rim + specular highlight
void drawShadedCapsule3D(Canvas& cv, const Camera3D& cam, Vec3 p0, Vec3 p1,
                         float worldRadius, ColorF baseCol, float alpha, bool writeDepth) noexcept {
    float x0, y0, z0, x1, y1, z1;
    if (!cam.project(p0, x0, y0, z0) || !cam.project(p1, x1, y1, z1)) return;
    const float r0 = clampf((worldRadius * cam.focalPx) / z0, 1.1f, 26.0f);
    const float r1 = clampf((worldRadius * cam.focalPx) / z1, 1.1f, 26.0f);
    const float maxR = std::max(r0, r1);
    const float pad = maxR + 1.5f;

    const int minX = std::max(cam.vpX, static_cast<int>(detFloor(std::min(x0, x1) - pad)));
    const int maxX = std::min(cam.vpX + cam.vpW - 1, static_cast<int>(detFloor(std::max(x0, x1) + pad + 1.0f)));
    const int minY = std::max(cam.vpY, static_cast<int>(detFloor(std::min(y0, y1) - pad)));
    const int maxY = std::min(cam.vpY + cam.vpH - 1, static_cast<int>(detFloor(std::max(y0, y1) + pad + 1.0f)));

    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float l2 = dx * dx + dy * dy;
    const float invL2 = (l2 > 1e-4f) ? (1.0f / l2) : 0.0f;

    for (int py = minY; py <= maxY; ++py) {
        const float fy = static_cast<float>(py) + 0.5f;
        for (int px = minX; px <= maxX; ++px) {
            const float fx = static_cast<float>(px) + 0.5f;
            const float t = (l2 > 1e-4f) ? clamp01(((fx - x0) * dx + (fy - y0) * dy) * invL2) : 0.0f;
            const float cx = x0 + dx * t;
            const float cy = y0 + dy * t;
            const float rad = lerpf(r0, r1, t);
            const float nx2 = fx - cx;
            const float ny2 = fy - cy;
            const float d = detSqrt(nx2 * nx2 + ny2 * ny2);
            const float cov = clamp01((rad + 0.75f - d) / 1.5f);
            if (cov <= 0.001f) continue;

            // Pseudo-3D cylinder surface normal for smooth studio shading
            const float u = clampf(nx2 / std::max(rad, 1e-3f), -1.0f, 1.0f);
            const float v = clampf(-ny2 / std::max(rad, 1e-3f), -1.0f, 1.0f);
            const float nz = detSqrt(std::max(0.0f, 1.0f - clamp01(u * u + v * v)));
            const float ndl = clamp01(u * 0.42f + v * 0.58f + nz * 0.70f);
            const float spec = clamp01((u * 0.25f + v * 0.45f + nz * 0.86f - 0.86f) * 7.0f);
            const float rim  = (1.0f - nz) * 0.28f;
            const ColorF shaded{
                clamp01(baseCol.r * (0.28f + 0.78f * ndl) + spec * 0.35f + rim * 0.25f),
                clamp01(baseCol.g * (0.28f + 0.78f * ndl) + spec * 0.35f + rim * 0.30f),
                clamp01(baseCol.b * (0.28f + 0.78f * ndl) + spec * 0.35f + rim * 0.40f)
            };
            const float z = lerpf(z0, z1, t) - worldRadius * nz;
            cv.blendPixelDepth(px, py, z, shaded, alpha * cov, writeDepth);
        }
    }
}

void drawShadedSphere3D(Canvas& cv, const Camera3D& cam, Vec3 center,
                        float worldRadius, ColorF baseCol, float alpha, bool writeDepth) noexcept {
    drawShadedCapsule3D(cv, cam, center, center, worldRadius, baseCol, alpha, writeDepth);
}

void drawTerrainBox(Canvas& cv, const Camera3D& cam, const SheetTerrainBox& b) noexcept {
    const Vec3 v[8] = {
        {b.minP.x, b.minP.y, b.minP.z}, {b.maxP.x, b.minP.y, b.minP.z},
        {b.maxP.x, b.minP.y, b.maxP.z}, {b.minP.x, b.minP.y, b.maxP.z},
        {b.minP.x, b.maxP.y, b.minP.z}, {b.maxP.x, b.maxP.y, b.minP.z},
        {b.maxP.x, b.maxP.y, b.maxP.z}, {b.minP.x, b.maxP.y, b.maxP.z}
    };
    const ColorF fill{b.r, b.g, b.b};
    const ColorF topFill{clamp01(b.r * 1.25f), clamp01(b.g * 1.25f), clamp01(b.b * 1.25f)};
    const ColorF edge{clamp01(b.r * 1.65f + 0.12f), clamp01(b.g * 1.65f + 0.12f), clamp01(b.b * 1.65f + 0.15f)};

    // Top face & visible side faces (translucent so characters under bridge remain clearly visible!)
    drawTri3D(cv, cam, v[4], v[5], v[6], topFill, b.alpha * 1.15f, false);
    drawTri3D(cv, cam, v[4], v[6], v[7], topFill, b.alpha * 1.15f, false);
    drawTri3D(cv, cam, v[0], v[1], v[5], fill, b.alpha * 0.70f, false);
    drawTri3D(cv, cam, v[0], v[5], v[4], fill, b.alpha * 0.70f, false);
    drawTri3D(cv, cam, v[1], v[2], v[6], fill, b.alpha * 0.80f, false);
    drawTri3D(cv, cam, v[1], v[6], v[5], fill, b.alpha * 0.80f, false);
    drawTri3D(cv, cam, v[2], v[3], v[7], fill, b.alpha * 0.70f, false);
    drawTri3D(cv, cam, v[2], v[7], v[6], fill, b.alpha * 0.70f, false);
    drawTri3D(cv, cam, v[3], v[0], v[4], fill, b.alpha * 0.75f, false);
    drawTri3D(cv, cam, v[3], v[4], v[7], fill, b.alpha * 0.75f, false);

    // Crisp architectural wireframe edges
    const int edges[12][2] = {
        {4,5},{5,6},{6,7},{7,4},{0,1},{1,2},{2,3},{3,0},{0,4},{1,5},{2,6},{3,7}
    };
    for (int i = 0; i < 12; ++i) {
        drawLine3D(cv, cam, v[edges[i][0]], v[edges[i][1]], i < 4 ? 1.1f : 0.7f, edge, b.alpha * 1.5f);
    }
}

void drawTerrainRamp(Canvas& cv, const Camera3D& cam, const SheetTerrainRamp& rm) noexcept {
    const ColorF topC{clamp01(rm.r * 1.25f), clamp01(rm.g * 1.25f), clamp01(rm.b * 1.25f)};
    const ColorF sideC{rm.r * 0.85f, rm.g * 0.85f, rm.b * 0.85f};
    const ColorF edge{clamp01(rm.r * 1.65f + 0.12f), clamp01(rm.g * 1.65f + 0.12f), clamp01(rm.b * 1.65f + 0.15f)};
    const Vec3 d{0.0f, -rm.thickness, 0.0f};

    drawTri3D(cv, cam, rm.p0, rm.p1, rm.p2, topC, rm.alpha * 1.15f, false);
    drawTri3D(cv, cam, rm.p0, rm.p2, rm.p3, topC, rm.alpha * 1.15f, false);
    drawTri3D(cv, cam, rm.p0, rm.p1, rm.p1 + d, sideC, rm.alpha * 0.80f, false);
    drawTri3D(cv, cam, rm.p0, rm.p1 + d, rm.p0 + d, sideC, rm.alpha * 0.80f, false);
    drawTri3D(cv, cam, rm.p2, rm.p3, rm.p3 + d, sideC, rm.alpha * 0.80f, false);
    drawTri3D(cv, cam, rm.p2, rm.p3 + d, rm.p2 + d, sideC, rm.alpha * 0.80f, false);

    drawLine3D(cv, cam, rm.p0, rm.p1, 1.1f, edge, rm.alpha * 1.6f);
    drawLine3D(cv, cam, rm.p1, rm.p2, 1.1f, edge, rm.alpha * 1.6f);
    drawLine3D(cv, cam, rm.p2, rm.p3, 1.1f, edge, rm.alpha * 1.6f);
    drawLine3D(cv, cam, rm.p3, rm.p0, 1.1f, edge, rm.alpha * 1.6f);
}

void drawSkeletonPose3D(Canvas& cv, const Camera3D& cam,
                        const RigTopology64& rig, const WorldPose64& wp,
                        ColorF col, float alpha, bool opaqueFinal, float radiusScale = 1.0f) noexcept {
    const uint32_t n = std::min<uint32_t>(rig.count, wp.count);
    const ColorF jointCol{clamp01(col.r * 1.25f + 0.10f),
                          clamp01(col.g * 1.25f + 0.10f),
                          clamp01(col.b * 1.25f + 0.10f)};
    for (uint32_t i = 1u; i < n; ++i) {
        if (rig.isHelper[i]) continue;
        const int16_t par = rig.parent[i];
        if (par <= 0 || static_cast<uint32_t>(par) >= n) continue; // Skip root-to-pelvis tether
        const Vec3 a = wp.pos[static_cast<uint32_t>(par)];
        const Vec3 b = wp.pos[i];
        if (length(b - a) < 0.015f) continue;
        const float rad = ((i <= 6u) ? 0.042f : 0.030f) * radiusScale;
        drawShadedCapsule3D(cv, cam, a, b, rad, col, alpha, opaqueFinal);
    }
    for (uint32_t i = 1u; i < n; ++i) {
        if (rig.isHelper[i]) continue;
        const float jRad = ((i == static_cast<uint32_t>(rig.headBone)) ? 0.088f
                           : ((i == static_cast<uint32_t>(rig.pelvisBone)) ? 0.056f : 0.036f)) * radiusScale;
        drawShadedSphere3D(cv, cam, wp.pos[i], jRad, jointCol, alpha, opaqueFinal);
    }
}

void drawArrow3D(Canvas& cv, const Camera3D& cam, Vec3 tip, Vec3 dirUnit, float len, ColorF col) noexcept {
    const Vec3 tail = tip - dirUnit * len;
    drawShadedCapsule3D(cv, cam, tail, tip, 0.028f, col, 1.0f, true);
    Vec3 side = cross(dirUnit, {0.0f, 1.0f, 0.0f});
    if (length(side) < 0.1f) side = cross(dirUnit, {1.0f, 0.0f, 0.0f});
    side = normalize(side);
    const Vec3 upA = normalize(cross(side, dirUnit));
    const Vec3 headBase = tip - dirUnit * (len * 0.28f);
    drawShadedCapsule3D(cv, cam, headBase + side * 0.085f, tip, 0.022f, col, 1.0f, true);
    drawShadedCapsule3D(cv, cam, headBase - side * 0.085f, tip, 0.022f, col, 1.0f, true);
    drawShadedCapsule3D(cv, cam, headBase + upA * 0.085f, tip, 0.022f, col, 1.0f, true);
    drawShadedCapsule3D(cv, cam, headBase - upA * 0.085f, tip, 0.022f, col, 1.0f, true);
}

void drawFloorGrid3D(Canvas& cv, const Camera3D& cam, float minX, float maxX, float minZ, float maxZ,
                     float y, float step, ColorF col, float alpha) noexcept {
    for (float x = minX; x <= maxX + 1e-3f; x += step) {
        drawLine3D(cv, cam, {x, y, minZ}, {x, y, maxZ}, 0.65f, col, alpha);
    }
    for (float z = minZ; z <= maxZ + 1e-3f; z += step) {
        drawLine3D(cv, cam, {minX, y, z}, {maxX, y, z}, 0.65f, col, alpha);
    }
}

void drawPlotSeries(Canvas& cv, int px0, int py0, int px1, int py1,
                    const std::vector<float>& vals, float yMin, float yMax,
                    ColorF col, float lineRad, bool dashed = false) noexcept {
    if (vals.size() < 2u) return;
    const float w = static_cast<float>(px1 - px0);
    const float h = static_cast<float>(py1 - py0);
    const float invSpan = 1.0f / std::max(yMax - yMin, 1e-6f);
    const float invN = 1.0f / static_cast<float>(vals.size() - 1u);

    for (size_t i = 0u; i + 1u < vals.size(); ++i) {
        const float xA = static_cast<float>(px0) + w * (static_cast<float>(i) * invN);
        const float xB = static_cast<float>(px0) + w * (static_cast<float>(i + 1u) * invN);
        const float yA = static_cast<float>(py1) - h * clamp01((vals[i] - yMin) * invSpan);
        const float yB = static_cast<float>(py1) - h * clamp01((vals[i + 1u] - yMin) * invSpan);
        cv.drawLineAA(xA, yA, xB, yB, lineRad, col, 0.95f, px0 - 2, py0 - 2, px1 + 2, py1 + 2, dashed);
    }
}

} // namespace

void renderMotionSheetRgb8(const MotionSheetData& data,
                           std::vector<uint8_t>& outRgb,
                           std::string& outRgbSha256Hex,
                           int width,
                           int height) {
    renderMotionSheetRgb8(data, outRgb, outRgbSha256Hex, nullptr, width, height);
}

void renderMotionSheetRgb8(const MotionSheetData& data,
                           std::vector<uint8_t>& outRgb,
                           std::string& outRgbSha256Hex,
                           MotionSheetRenderMeta* outMeta,
                           int width,
                           int height) {
    Canvas cv(width, height);
    cv.clear({0.045f, 0.060f, 0.085f});

    // Header banner
    cv.fillRect(0, 0, width, 46, {0.075f, 0.105f, 0.155f}, 1.0f);
    cv.fillRect(0, 45, width, 47, {0.18f, 0.56f, 0.85f}, 0.9f);
    cv.drawText(20, 15, "AE::MOTION C20 VERIFICATION SHEET  |  64-BONE GAIT, MIN-JERK ARC, 360-DEG IMPULSE + TELEMETRY",
                {0.92f, 0.96f, 1.00f}, 2);

    char metricBuf[160]{};
    std::snprintf(metricBuf, sizeof(metricBuf), "MAX SKATE=%.4fMM  BANK ERR=%.3fDEG  C2 POP=%.4fMM",
                  data.maxSkateMm, data.maxBankErrDeg, data.maxC2PopMm);
    cv.drawText(width - 660, 15, metricBuf, {0.42f, 0.92f, 0.78f}, 2);

    if (outMeta != nullptr) {
        char sideBuf[224]{};
        std::snprintf(sideBuf, sizeof(sideBuf), "%s  BENCH10K=%.3fMS", metricBuf, data.bench10kMs);
        outMeta->bench10kMs                  = data.bench10kMs;
        outMeta->benchTimingIncludedInPixels = false;
        outMeta->summaryLine                 = sideBuf;
    }

    // 4 Panel geometry (2x2 grid)
    const int margin = 14;
    const int topY   = 56;
    const int pW     = (width - margin * 3) / 2;
    const int pH     = (height - topY - margin * 2) / 2;
    const int pX[2]  = {margin, margin * 2 + pW};
    const int pY[2]  = {topY, topY + pH + margin};

    auto drawPanelFrame = [&](int gx, int gy, const char* title) {
        const int x = pX[gx], y = pY[gy];
        cv.fillRectGradientY(x, y, x + pW, y + pH, {0.065f, 0.088f, 0.125f}, {0.038f, 0.050f, 0.072f});
        cv.fillRect(x, y, x + pW, y + 32, {0.090f, 0.125f, 0.180f}, 0.95f);
        cv.strokeRect(x, y, x + pW, y + pH, {0.20f, 0.30f, 0.44f}, 0.95f);
        cv.drawText(x + 12, y + 9, title, {0.86f, 0.93f, 1.00f}, 2);
    };

    // =========================================================================
    // PANEL 1: Multi-Layer Stairs & 2-Floor Bridge (3 Archetypes Strobe + Foot Trajectories)
    // =========================================================================
    drawPanelFrame(0, 0, "1. MULTI-LAYER STAIRS + 2-FLOOR BRIDGE: BIPED(32) / QUAD(40) / REV-MECH(48)");
    {
        const int vx = pX[0] + 2, vy = pY[0] + 34, vw = pW - 4, vh = pH - 36;
        cv.clearRectDepth(vx, vy, vx + vw, vy + vh);
        const Camera3D cam = Camera3D::lookAt({9.8f, 6.2f, -3.6f}, {0.2f, 1.85f, 4.4f}, 36.0f, vx, vy, vw, vh);

        drawFloorGrid3D(cv, cam, -5.0f, 5.0f, -1.0f, 11.0f, 0.0f, 1.0f, {0.16f, 0.24f, 0.34f}, 0.55f);

        // Translucent multi-layer terrain (ground, 25-deg ramp, stairs, 2-floor bridge upper deck & pillars)
        for (const auto& box : data.terrainBoxes) drawTerrainBox(cv, cam, box);
        for (const auto& rmp : data.terrainRamps) drawTerrainRamp(cv, cam, rmp);

        // Foot-tip trajectories (glowing ribbons)
        const ColorF trajCols[3] = {{0.25f, 0.92f, 1.00f}, {0.32f, 0.96f, 0.54f}, {1.00f, 0.72f, 0.24f}};
        for (size_t ti = 0u; ti < data.footTrajectories.size(); ++ti) {
            const auto& pts = data.footTrajectories[ti];
            const ColorF tc = trajCols[ti % 3u];
            for (size_t k = 0u; k + 1u < pts.size(); ++k) {
                drawLine3D(cv, cam, pts[k], pts[k + 1u], 1.55f, tc, 0.85f);
            }
        }

        // Strobe skeletons (older strobes translucent along time color ramp, final pose opaque)
        auto drawStrobes = [&](const RigTopology64& rig, const std::vector<SheetStrobePose>& strobes, float rScale) {
            for (size_t i = 0u; i < strobes.size(); ++i) {
                const bool isLast = (i + 1u == strobes.size());
                const ColorF col = timeRampColor(strobes[i].t01);
                const float alpha = isLast ? 0.98f : lerpf(0.24f, 0.68f, strobes[i].t01);
                drawSkeletonPose3D(cv, cam, rig, strobes[i].pose, col, alpha, isLast, rScale);
            }
        };
        drawStrobes(data.quadRig,  data.quadStrobes,  0.92f);
        drawStrobes(data.mechRig,  data.mechStrobes,  1.05f);
        drawStrobes(data.bipedRig, data.bipedStrobes, 0.95f);

        cv.drawText(vx + 12, vy + vh - 22, "UPPER DECK: BIPED-32   UNDER BRIDGE + 25DEG RAMP: QUAD-40   STAIRS: REV-MECH-48 (3-LINK FABRIK)",
                    {0.72f, 0.85f, 0.96f}, 1);
    }

    // =========================================================================
    // PANEL 2: Zero-Keyframe Minimum-Jerk Strike Strobe (Anticipation -> Active -> Overshoot)
    // =========================================================================
    drawPanelFrame(1, 0, "2. ZERO-KEYFRAME MIN-JERK STRIKE ARC (ANTICIPATION -> ACTIVE -> SPRING OVERSHOOT)");
    {
        const int vx = pX[1] + 2, vy = pY[0] + 34, vw = pW - 4, vh = pH - 36;
        cv.clearRectDepth(vx, vy, vx + vw, vy + vh);
        const Camera3D cam = Camera3D::lookAt({-2.55f, 1.72f, 2.35f}, {-0.05f, 1.12f, 0.12f}, 38.0f, vx, vy, vw, vh);

        drawFloorGrid3D(cv, cam, -1.6f, 1.6f, -1.6f, 1.6f, 0.0f, 0.4f, {0.16f, 0.24f, 0.34f}, 0.50f);

        // Strobe poses colored by phase (Windup=blue, Active=cyan->gold, Follow-through=coral->magenta)
        for (size_t i = 0u; i < data.strikeStrobes.size(); ++i) {
            const auto& st = data.strikeStrobes[i];
            const bool isLast = (i + 1u == data.strikeStrobes.size());
            const ColorF col = phaseRampColor(st.phase, st.t01);
            const float alpha = isLast ? 0.96f : lerpf(0.26f, 0.64f, st.t01);
            drawSkeletonPose3D(cv, cam, data.bipedRig, st.pose, col, alpha, isLast, 0.95f);
        }

        // End-effector 3D arc trail ribbon with phase coloring & markers
        for (size_t i = 0u; i + 1u < data.strikeArcTrail.size(); ++i) {
            const uint8_t ph = (i < data.strikeArcPhases.size()) ? data.strikeArcPhases[i] : 1u;
            const float u = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1u, data.strikeArcTrail.size() - 1u));
            const ColorF tc = phaseRampColor(ph, u);
            drawLine3D(cv, cam, data.strikeArcTrail[i], data.strikeArcTrail[i + 1u], 2.6f, tc, 0.95f);
            if ((i % 3u) == 0u) {
                drawShadedSphere3D(cv, cam, data.strikeArcTrail[i], 0.022f, tc, 0.95f, false);
            }
        }

        // Phase legend bar
        cv.fillRect(vx + 14, vy + vh - 26, vx + 28, vy + vh - 14, {0.28f, 0.54f, 0.94f}, 1.0f);
        cv.drawText(vx + 34, vy + vh - 24, "ANTICIPATION (WINDUP)", {0.72f, 0.85f, 1.0f}, 1);
        cv.fillRect(vx + 200, vy + vh - 26, vx + 214, vy + vh - 14, {0.95f, 0.85f, 0.20f}, 1.0f);
        cv.drawText(vx + 220, vy + vh - 24, "MIN-JERK ACTIVE WHIP", {1.0f, 0.92f, 0.52f}, 1);
        cv.fillRect(vx + 388, vy + vh - 26, vx + 402, vy + vh - 14, {1.0f, 0.36f, 0.42f}, 1.0f);
        cv.drawText(vx + 408, vy + vh - 24, "CRITICALSPRING OVERSHOOT", {1.0f, 0.65f, 0.72f}, 1);
    }

    // =========================================================================
    // PANEL 3: 4-Direction 500 N*s Physical Impulse Reaction Comparison
    // =========================================================================
    drawPanelFrame(0, 1, "3. 360-DEG IMPULSE REACTION KERNEL (500 N*S: FRONT / BACK / LEFT / RIGHT)");
    {
        const int vx = pX[0] + 2, vy = pY[1] + 34, vw = pW - 4, vh = pH - 36;
        cv.clearRectDepth(vx, vy, vx + vw, vy + vh);
        const int nCases = static_cast<int>(std::min<size_t>(data.impulseCases.size(), 4u));
        const int subW = vw / std::max(1, nCases);

        const ColorF impCols[4] = {
            {1.00f, 0.35f, 0.25f},
            {0.25f, 0.90f, 0.72f},
            {1.00f, 0.78f, 0.20f},
            {0.68f, 0.45f, 1.00f}
        };

        for (int c = 0; c < nCases; ++c) {
            const int sx = vx + c * subW;
            if (c > 0) cv.fillRect(sx, vy + 4, sx + 1, vy + vh - 4, {0.16f, 0.24f, 0.35f}, 0.85f);

            const auto& ic = data.impulseCases[static_cast<size_t>(c)];
            const Vec3 eyePos = (c < 2) ? Vec3{2.45f, 1.48f, 0.95f} : Vec3{0.45f, 1.52f, 2.75f};
            const Camera3D cam = Camera3D::lookAt(eyePos, {0.0f, 1.05f, 0.0f}, 42.0f, sx, vy, subW, vh - 26);

            drawFloorGrid3D(cv, cam, -0.8f, 0.8f, -0.8f, 0.8f, 0.0f, 0.4f, {0.15f, 0.22f, 0.32f}, 0.50f);
            // Neutral ghost pose
            drawSkeletonPose3D(cv, cam, data.bipedRig, ic.neutralPose, {0.42f, 0.52f, 0.65f}, 0.32f, false, 0.82f);
            // Reacted pose
            drawSkeletonPose3D(cv, cam, data.bipedRig, ic.reactedPose, impCols[c], 0.98f, true, 0.96f);
            // Impulse vector arrow pointing into hit point
            drawArrow3D(cv, cam, ic.contactPoint, normalize(ic.impulseDir), 0.46f, {1.0f, 0.92f, 0.25f});

            cv.drawText(sx + 16, vy + vh - 22, ic.label.c_str(), {0.88f, 0.94f, 1.0f}, 2);
        }
    }

    // =========================================================================
    // PANEL 4: Quantitative Telemetry Graphs (Skate mm, CoM Banking vs Theory, Pelvis Vy & 42Hz Hitstop)
    // =========================================================================
    drawPanelFrame(1, 1, "4. QUANTITATIVE TELEMETRY (FOOT SKATE MM / COM BANKING / PELVIS VY + 42HZ)");
    {
        const int vx = pX[1] + 18, vy = pY[1] + 44, vw = pW - 36, vh = pH - 58;
        const int gap = 14;
        const int chH = (vh - gap * 2) / 3;

        auto drawChartBox = [&](int idx, const char* title, const char* yHi, const char* yLo,
                                int& ox0, int& oy0, int& ox1, int& oy1) {
            const int y0 = vy + idx * (chH + gap);
            const int y1 = y0 + chH;
            cv.fillRect(vx, y0, vx + vw, y1, {0.032f, 0.045f, 0.066f}, 0.96f);
            cv.strokeRect(vx, y0, vx + vw, y1, {0.16f, 0.25f, 0.36f}, 0.95f);
            cv.drawText(vx + 8, y0 + 5, title, {0.84f, 0.91f, 0.98f}, 1);
            ox0 = vx + 68; oy0 = y0 + 18; ox1 = vx + vw - 14; oy1 = y1 - 12;
            // Subtle horizontal gridlines
            for (int g = 0; g <= 4; ++g) {
                const int gy = oy0 + ((oy1 - oy0) * g) / 4;
                cv.fillRect(ox0, gy, ox1, gy + 1, {0.12f, 0.18f, 0.26f}, 0.75f);
            }
            cv.drawText(vx + 6, oy0 - 2, yHi, {0.60f, 0.72f, 0.84f}, 1);
            cv.drawText(vx + 6, oy1 - 6, yLo, {0.60f, 0.72f, 0.84f}, 1);
        };

        // Chart 4A: Stance Foot Skate (mm) vs 0.010 mm Hard Gate
        {
            int x0, y0, x1, y1;
            drawChartBox(0, "A. STANCE FOOT SKATE (MM)  |  BIPED(CYAN) QUAD(GREEN) MECH(AMBER)  VS  0.01MM GATE(RED)",
                         "0.012", "0.000", x0, y0, x1, y1);
            // Red dashed 0.010 mm threshold line
            const float gateY = static_cast<float>(y1) - static_cast<float>(y1 - y0) * (0.010f / 0.012f);
            cv.drawLineAA(static_cast<float>(x0), gateY, static_cast<float>(x1), gateY, 1.1f,
                          {1.0f, 0.28f, 0.28f}, 0.90f, x0, y0, x1, y1, true);
            drawPlotSeries(cv, x0, y0, x1, y1, data.skateBipedMm, 0.0f, 0.012f, {0.18f, 0.90f, 1.00f}, 1.4f);
            drawPlotSeries(cv, x0, y0, x1, y1, data.skateQuadMm,  0.0f, 0.012f, {0.28f, 0.95f, 0.52f}, 1.4f);
            drawPlotSeries(cv, x0, y0, x1, y1, data.skateMechMm,  0.0f, 0.012f, {1.00f, 0.75f, 0.20f}, 1.4f);
        }

        // Chart 4B: CoM Banking Angle vs Theoretical atan2(v*w, g)
        {
            int x0, y0, x1, y1;
            drawChartBox(1, "B. COM BANKING ANGLE (DEG)  |  MEASURED(CYAN) VS THEORETICAL ATAN2(V*W,G)(GOLD DASHED)",
                         "+24.0", "  0.0", x0, y0, x1, y1);
            drawPlotSeries(cv, x0, y0, x1, y1, data.bankMeasuredDeg, 0.0f, 24.0f, {0.18f, 0.88f, 1.00f}, 1.9f, false);
            drawPlotSeries(cv, x0, y0, x1, y1, data.bankTheoryDeg,   0.0f, 24.0f, {1.00f, 0.82f, 0.20f}, 1.5f, true);
        }

        // Chart 4C: Pelvis Vertical Velocity (m/s) & 42Hz Hitstop Damped Vibration
        {
            int x0, y0, x1, y1;
            drawChartBox(2, "C. PELVIS VERTICAL VELOCITY (M/S, BLUE) + 42HZ HITSTOP VIBRATION (CORAL, SCALED)",
                         "+2.0", "-2.0", x0, y0, x1, y1);
            const float midY = 0.5f * static_cast<float>(y0 + y1);
            cv.drawLineAA(static_cast<float>(x0), midY, static_cast<float>(x1), midY, 0.8f,
                          {0.35f, 0.45f, 0.58f}, 0.65f, x0, y0, x1, y1, false);
            drawPlotSeries(cv, x0, y0, x1, y1, data.pelvisVertVelMps, -2.0f, 2.0f, {0.30f, 0.72f, 1.00f}, 1.5f);
            drawPlotSeries(cv, x0, y0, x1, y1, data.hitstopVibMm,     -2.0f, 2.0f, {1.00f, 0.42f, 0.32f}, 1.4f);
        }
    }

    cv.exportRgb8(outRgb, outRgbSha256Hex);
}

} // namespace ae::motion
