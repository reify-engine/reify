#include "ae/geo/cpu_renderer.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <thread>

namespace ae::geo {

namespace {

inline uint8_t toByte(float x) {
    return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(clamp01(x) * 255.0f)), 0, 255));
}

inline float srgbToLinear(uint8_t b) {
    float c = b / 255.0f;
    return (c <= 0.04045f) ? (c / 12.92f) : detPow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linearToSrgb(float c) {
    c = clamp01(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * detPow(c, 1.0f / 2.4f) - 0.055f);
}

inline Vec3 acesTonemap(const Vec3& x) {
    auto f = [](float v) {
        return clamp01((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f));
    };
    return {f(x.x), f(x.y), f(x.z)};
}

// Bilinear texture sampler
inline Vec3 sampleRgb(const std::vector<uint8_t>& buf, int w, int h, float u, float v, bool srgb) {
    if (buf.empty() || w <= 0 || h <= 0) return {0.5f, 0.5f, 0.5f};
    u = u - std::floor(u);
    v = v - std::floor(v);
    float fx = u * (w - 1), fy = v * (h - 1);
    int x0 = std::clamp(static_cast<int>(fx), 0, w - 1);
    int y0 = std::clamp(static_cast<int>(fy), 0, h - 1);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    float tx = fx - x0, ty = fy - y0;

    auto fetch = [&](int x, int y) -> Vec3 {
        size_t o = (static_cast<size_t>(y) * w + x) * 3;
        if (srgb) return {srgbToLinear(buf[o]), srgbToLinear(buf[o+1]), srgbToLinear(buf[o+2])};
        return {buf[o] / 255.0f, buf[o+1] / 255.0f, buf[o+2] / 255.0f};
    };
    Vec3 c00 = fetch(x0, y0), c10 = fetch(x1, y0), c01 = fetch(x0, y1), c11 = fetch(x1, y1);
    return lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty);
}

// Cook-Torrance GGX direct light evaluation
inline Vec3 evalGGXLight(
    const Vec3& N, const Vec3& V, const Vec3& L, const Vec3& radiance,
    const Vec3& albedo, float roughness, float metallic) {
    float NdotL = std::max(dot(N, L), 0.0f);
    if (NdotL <= 1e-5f) return {0, 0, 0};
    float NdotV = std::max(dot(N, V), 1e-4f);
    Vec3 H = normalize(V + L);
    float NdotH = std::max(dot(N, H), 0.0f);
    float HdotV = std::max(dot(H, V), 0.0f);

    float a = std::max(roughness * roughness, 0.02f);
    float a2 = a * a;
    float denomD = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    float D = a2 / std::max(kPi * denomD * denomD, 1e-6f);

    float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
    float gV = NdotV / (NdotV * (1.0f - k) + k);
    float gL = NdotL / (NdotL * (1.0f - k) + k);
    float G = gV * gL;

    Vec3 F0 = lerp(Vec3{0.04f, 0.04f, 0.04f}, albedo, metallic);
    float f1 = 1.0f - HdotV;
    float f2 = f1 * f1;
    float fres = f2 * f2 * f1;
    Vec3 F = F0 + (Vec3{1, 1, 1} - F0) * fres;

    Vec3 spec = F * (D * G / std::max(4.0f * NdotV * NdotL, 1e-5f));
    Vec3 kD = (Vec3{1, 1, 1} - F) * (1.0f - metallic);
    Vec3 diff = kD * albedo * (1.0f / kPi);
    return (diff + spec) * radiance * NdotL;
}

// Compact 5x7 ASCII bitmap font for crisp HUD captions
const uint8_t* glyph5x7(char c) {
    static const uint8_t kBlank[7] = {0,0,0,0,0,0,0};
    struct G { char ch; uint8_t r[7]; };
    static constexpr G kFont[] = {
        {'0',{0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}}, {'1',{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
        {'2',{0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}}, {'3',{0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}},
        {'4',{0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}}, {'5',{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
        {'6',{0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}}, {'7',{0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
        {'8',{0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}}, {'9',{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}},
        {'A',{0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}}, {'B',{0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
        {'C',{0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}}, {'D',{0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
        {'E',{0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}}, {'F',{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
        {'G',{0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}}, {'H',{0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'I',{0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}}, {'J',{0x07,0x02,0x02,0x02,0x02,0x12,0x0C}},
        {'K',{0x11,0x12,0x14,0x18,0x14,0x12,0x11}}, {'L',{0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
        {'M',{0x11,0x1B,0x15,0x15,0x11,0x11,0x11}}, {'N',{0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
        {'O',{0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'P',{0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
        {'Q',{0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}}, {'R',{0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
        {'S',{0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}}, {'T',{0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'U',{0x11,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'V',{0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
        {'W',{0x11,0x11,0x11,0x15,0x15,0x1B,0x11}}, {'X',{0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
        {'Y',{0x11,0x11,0x0A,0x04,0x04,0x04,0x04}}, {'Z',{0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
        {'-',{0x00,0x00,0x00,0x1F,0x00,0x00,0x00}}, {'.',{0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}},
        {':',{0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}}, {'/',{0x01,0x02,0x02,0x04,0x08,0x08,0x10}},
        {'(',{0x02,0x04,0x08,0x08,0x08,0x04,0x02}}, {')',{0x08,0x04,0x02,0x02,0x02,0x04,0x08}},
        {'=',{0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}}, {'_',{0x00,0x00,0x00,0x00,0x00,0x00,0x1F}},
        {'|',{0x04,0x04,0x04,0x04,0x04,0x04,0x04}}, {'%',{0x18,0x19,0x02,0x04,0x08,0x13,0x03}},
        {'+',{0x00,0x04,0x04,0x1F,0x04,0x04,0x00}}, {',',{0x00,0x00,0x00,0x00,0x04,0x04,0x08}}
    };
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (const auto& g : kFont) if (g.ch == c) return g.r;
    return kBlank;
}

} // namespace

void Framebuffer::clearGradient(uint8_t topR, uint8_t topG, uint8_t topB, uint8_t botR, uint8_t botG, uint8_t botB) {
    std::fill(depth.begin(), depth.end(), 1e9f);
    for (int y = 0; y < height; ++y) {
        float t = static_cast<float>(y) / std::max(height - 1, 1);
        uint8_t r = static_cast<uint8_t>(topR + (botR - topR) * t);
        uint8_t g = static_cast<uint8_t>(topG + (botG - topG) * t);
        uint8_t b = static_cast<uint8_t>(topB + (botB - topB) * t);
        for (int x = 0; x < width; ++x) {
            size_t o = (static_cast<size_t>(y) * width + x) * 3;
            rgb[o] = r; rgb[o+1] = g; rgb[o+2] = b;
        }
    }
}

void Framebuffer::blitSubImage(int dstX, int dstY, const Framebuffer& src) {
    for (int y = 0; y < src.height; ++y) {
        int dy = dstY + y;
        if (dy < 0 || dy >= height) continue;
        for (int x = 0; x < src.width; ++x) {
            int dx = dstX + x;
            if (dx < 0 || dx >= width) continue;
            size_t so = (static_cast<size_t>(y) * src.width + x) * 3;
            size_t doff = (static_cast<size_t>(dy) * width + dx) * 3;
            rgb[doff] = src.rgb[so]; rgb[doff+1] = src.rgb[so+1]; rgb[doff+2] = src.rgb[so+2];
        }
    }
}

void Framebuffer::blitRgbResized(int dstX, int dstY, int dstW, int dstH, const uint8_t* srcRgb, int srcW, int srcH) {
    for (int y = 0; y < dstH; ++y) {
        int dy = dstY + y;
        if (dy < 0 || dy >= height) continue;
        int sy = std::clamp((y * srcH) / std::max(dstH, 1), 0, srcH - 1);
        for (int x = 0; x < dstW; ++x) {
            int dx = dstX + x;
            if (dx < 0 || dx >= width) continue;
            int sx = std::clamp((x * srcW) / std::max(dstW, 1), 0, srcW - 1);
            size_t so = (static_cast<size_t>(sy) * srcW + sx) * 3;
            size_t doff = (static_cast<size_t>(dy) * width + dx) * 3;
            rgb[doff] = srcRgb[so]; rgb[doff+1] = srcRgb[so+1]; rgb[doff+2] = srcRgb[so+2];
        }
    }
}

void Framebuffer::fillRect(int x, int y, int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    for (int py = std::max(0, y); py < std::min(height, y + h); ++py) {
        for (int px = std::max(0, x); px < std::min(width, x + w); ++px) {
            size_t o = (static_cast<size_t>(py) * width + px) * 3;
            rgb[o] = r; rgb[o+1] = g; rgb[o+2] = b;
        }
    }
}

void Framebuffer::drawRectBorder(int x, int y, int w, int h, uint8_t r, uint8_t g, uint8_t b, int th) {
    fillRect(x, y, w, th, r, g, b);
    fillRect(x, y + h - th, w, th, r, g, b);
    fillRect(x, y, th, h, r, g, b);
    fillRect(x + w - th, y, th, h, r, g, b);
}

void Framebuffer::drawText(int x, int y, const std::string& text, uint8_t r, uint8_t g, uint8_t b, int scale) {
    int cx = x;
    for (char ch : text) {
        const uint8_t* rows = glyph5x7(ch);
        for (int ry = 0; ry < 7; ++ry) {
            for (int rx = 0; rx < 5; ++rx) {
                if ((rows[ry] >> (4 - rx)) & 1u) {
                    fillRect(cx + rx * scale, y + ry * scale, scale, scale, r, g, b);
                }
            }
        }
        cx += 6 * scale;
    }
}

void transferPosedToUvMesh(
    const UvMesh& uvMesh,
    const std::vector<Vec3>& weldedPosedPos,
    const std::vector<Vec3>& weldedPosedNrm,
    std::vector<Vec3>& outUvPos,
    std::vector<Vec3>& outUvNrm) {
    const uint32_t nV = uvMesh.vertCount();
    outUvPos.resize(nV);
    outUvNrm.resize(nV);
    for (uint32_t i = 0; i < nV; ++i) {
        uint32_t pid = uvMesh.posIds[i];
        outUvPos[i] = weldedPosedPos[pid];
        outUvNrm[i] = weldedPosedNrm[pid];
    }
}

void renderPbrPanel(
    Framebuffer& fb,
    const CameraView& cam,
    const std::vector<RenderDrawable>& drawables,
    bool drawFloorPlane,
    int numThreads) {

    const int W = fb.width, H = fb.height;
    fb.clearGradient(22, 26, 36, 12, 14, 20);

    // Camera basis (right-handed, -fwd into screen, +right, +up)
    Vec3 fwd = normalize(cam.target - cam.eye);
    Vec3 right = normalize(cross(fwd, cam.up));
    Vec3 up = cross(right, fwd);
    float tanHalfFov = detTan(cam.fovYDeg * 0.5f * kDeg2Rad);
    float aspect = static_cast<float>(W) / static_cast<float>(std::max(H, 1));
    float focalY = 0.5f * H / tanHalfFov;
    float focalX = 0.5f * W / (tanHalfFov * aspect);

    // Optional studio floor plane (y = 0) with subtle radial vignette & grid
    if (drawFloorPlane) {
        for (int py = 0; py < H; ++py) {
            float ndcY = (0.5f * H - (py + 0.5f)) / focalY;
            for (int px = 0; px < W; ++px) {
                float ndcX = ((px + 0.5f) - 0.5f * W) / focalX;
                Vec3 rayD = normalize(fwd + right * ndcX + up * ndcY);
                if (rayD.y < -1e-4f && cam.eye.y > 0.0f) {
                    float t = -cam.eye.y / rayD.y;
                    if (t > 0.05f && t < 25.0f) {
                        Vec3 hit = cam.eye + rayD * t;
                        float r2 = hit.x * hit.x + hit.z * hit.z;
                        if (r2 < 16.0f) {
                            float fade = detExp(-r2 * 0.22f);
                            float gx = std::fabs(hit.x - std::round(hit.x * 2.0f) * 0.5f);
                            float gz = std::fabs(hit.z - std::round(hit.z * 2.0f) * 0.5f);
                            float grid = (gx < 0.012f || gz < 0.012f) ? 1.0f : 0.0f;
                            float aoDisk = 1.0f - 0.52f * detExp(-r2 * 2.8f);
                            float base = (0.045f + 0.030f * grid) * fade * aoDisk;
                            size_t idx = static_cast<size_t>(py) * W + px;
                            fb.depth[idx] = dot(hit - cam.eye, fwd);
                            Vec3 bg{fb.rgb[3*idx] / 255.0f, fb.rgb[3*idx+1] / 255.0f, fb.rgb[3*idx+2] / 255.0f};
                            Vec3 col = lerp(bg, Vec3{base * 1.1f + 0.08f, base * 1.15f + 0.09f, base * 1.3f + 0.11f}, fade * 0.85f);
                            fb.rgb[3*idx+0] = toByte(col.x);
                            fb.rgb[3*idx+1] = toByte(col.y);
                            fb.rgb[3*idx+2] = toByte(col.z);
                        }
                    }
                }
            }
        }
    }

    // Studio 3-point PBR lighting (warm key + cool fill + bright rim)
    const Vec3 keyL  = normalize({ 0.60f,  0.75f,  0.55f});
    const Vec3 keyC  = {3.6f, 3.35f, 3.0f};
    const Vec3 fillL = normalize({-0.75f,  0.30f,  0.40f});
    const Vec3 fillC = {0.95f, 1.15f, 1.55f};
    const Vec3 rimL  = normalize({-0.25f,  0.55f, -0.80f});
    const Vec3 rimC  = {1.80f, 1.95f, 2.35f};

    // Pre-project triangles into screen space for deterministic scanline-band parallel rasterization
    struct ProjTri {
        float sx[3], sy[3], invZ[3];
        Vec3 wp[3], wn[3], wt[3];
        float tw[3];
        Vec2 uv[3];
        const PbrTextureSet* pbr = nullptr;
        bool wire = false;
        int minY = 0, maxY = 0;
    };

    std::vector<ProjTri> pTris;
    for (const auto& d : drawables) {
        if (!d.mesh) continue;
        const auto& posArr = d.overridePos ? *d.overridePos : d.mesh->positions;
        const auto& nrmArr = d.overrideNrm ? *d.overrideNrm : d.mesh->normals;
        const uint32_t nF = d.mesh->triCount();
        pTris.reserve(pTris.size() + nF);

        for (uint32_t t = 0; t < nF; ++t) {
            uint32_t ids[3] = {d.mesh->indices[3*t], d.mesh->indices[3*t+1], d.mesh->indices[3*t+2]};
            ProjTri pt;
            pt.pbr = d.pbr;
            pt.wire = d.wireframeOverlay;
            bool behind = false;
            float yLo = 1e9f, yHi = -1e9f;

            for (int k = 0; k < 3; ++k) {
                Vec3 wp = d.worldTransform.applyPoint(posArr[ids[k]]);
                Vec3 wn = normalize(d.worldTransform.applyDir(nrmArr[ids[k]]));
                Vec4 t4 = d.mesh->tangents[ids[k]];
                Vec3 wt = normalize(d.worldTransform.applyDir({t4.x, t4.y, t4.z}));

                Vec3 rel = wp - cam.eye;
                float vz = dot(rel, fwd);
                if (vz < 0.05f) { behind = true; break; }
                float vx = dot(rel, right);
                float vy = dot(rel, up);

                pt.invZ[k] = 1.0f / vz;
                pt.sx[k] = 0.5f * W + (vx * pt.invZ[k]) * focalX;
                pt.sy[k] = 0.5f * H - (vy * pt.invZ[k]) * focalY;
                pt.wp[k] = wp;
                pt.wn[k] = wn;
                pt.wt[k] = wt;
                pt.tw[k] = t4.w;
                pt.uv[k] = d.mesh->uvs[ids[k]];
                yLo = std::min(yLo, pt.sy[k]);
                yHi = std::max(yHi, pt.sy[k]);
            }
            if (behind) continue;
            // Backface cull in screen space (CCW front face in Y-down screen coords has negative 2D cross!)
            float area2 = (pt.sx[1] - pt.sx[0]) * (pt.sy[2] - pt.sy[0]) - (pt.sx[2] - pt.sx[0]) * (pt.sy[1] - pt.sy[0]);
            if (area2 >= -1e-4f) continue;

            pt.minY = std::max(0, static_cast<int>(std::floor(yLo)));
            pt.maxY = std::min(H - 1, static_cast<int>(std::ceil(yHi)));
            if (pt.minY <= pt.maxY) pTris.push_back(pt);
        }
    }

    // Parallel scanline-band rasterization (zero write races across threads!)
    int nThreads = std::clamp(numThreads, 1, 8);
    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    for (int tid = 0; tid < nThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            int bandY0 = (tid * H) / nThreads;
            int bandY1 = ((tid + 1) * H) / nThreads;

            for (const auto& pt : pTris) {
                int y0 = std::max(bandY0, pt.minY);
                int y1 = std::min(bandY1 - 1, pt.maxY);
                if (y0 > y1) continue;

                int x0 = std::max(0, static_cast<int>(std::floor(std::min({pt.sx[0], pt.sx[1], pt.sx[2]}))));
                int x1 = std::min(W - 1, static_cast<int>(std::ceil(std::max({pt.sx[0], pt.sx[1], pt.sx[2]}))));
                if (x0 > x1) continue;

                float area = (pt.sx[1] - pt.sx[0]) * (pt.sy[2] - pt.sy[0]) - (pt.sx[2] - pt.sx[0]) * (pt.sy[1] - pt.sy[0]);
                float invA = 1.0f / area;

                for (int py = y0; py <= y1; ++py) {
                    float cy = py + 0.5f;
                    for (int px = x0; px <= x1; ++px) {
                        float cx = px + 0.5f;
                        float e0 = ((pt.sx[1] - cx) * (pt.sy[2] - cy) - (pt.sx[2] - cx) * (pt.sy[1] - cy)) * invA;
                        float e1 = ((pt.sx[2] - cx) * (pt.sy[0] - cy) - (pt.sx[0] - cx) * (pt.sy[2] - cy)) * invA;
                        float e2 = 1.0f - e0 - e1;
                        if (e0 < 0.0f || e1 < 0.0f || e2 < 0.0f) continue;

                        float invZ = e0 * pt.invZ[0] + e1 * pt.invZ[1] + e2 * pt.invZ[2];
                        float z = 1.0f / invZ;
                        size_t idx = static_cast<size_t>(py) * W + px;
                        if (z >= fb.depth[idx]) continue;
                        fb.depth[idx] = z;

                        // Perspective-correct interpolation weights
                        float w0 = e0 * pt.invZ[0] * z;
                        float w1 = e1 * pt.invZ[1] * z;
                        float w2 = 1.0f - w0 - w1;

                        Vec3 wp = pt.wp[0] * w0 + pt.wp[1] * w1 + pt.wp[2] * w2;
                        Vec3 N  = normalize(pt.wn[0] * w0 + pt.wn[1] * w1 + pt.wn[2] * w2);
                        Vec3 T  = normalize(pt.wt[0] * w0 + pt.wt[1] * w1 + pt.wt[2] * w2);
                        T = normalize(T - N * dot(N, T));
                        Vec3 B  = cross(N, T) * pt.tw[0];
                        Vec2 uv = pt.uv[0] * w0 + pt.uv[1] * w1 + pt.uv[2] * w2;

                        Vec3 albedo{0.55f, 0.56f, 0.58f};
                        float ao = 1.0f, rough = 0.45f, metal = 0.35f;
                        Vec3 emis{0, 0, 0};

                        if (pt.pbr) {
                            albedo = sampleRgb(pt.pbr->albedo, pt.pbr->width, pt.pbr->height, uv.x, uv.y, true);
                            Vec3 nTS = sampleRgb(pt.pbr->normal, pt.pbr->width, pt.pbr->height, uv.x, uv.y, false) * 2.0f - Vec3{1,1,1};
                            N = normalize(T * nTS.x + B * nTS.y + N * std::max(nTS.z, 0.1f));
                            Vec3 orm = sampleRgb(pt.pbr->orm, pt.pbr->width, pt.pbr->height, uv.x, uv.y, false);
                            ao = orm.x; rough = clampf(orm.y, 0.08f, 0.98f); metal = clamp01(orm.z);
                            if (pt.pbr->hasEmissive) {
                                emis = sampleRgb(pt.pbr->emissive, pt.pbr->width, pt.pbr->height, uv.x, uv.y, true);
                            }
                        }

                        Vec3 V = normalize(cam.eye - wp);
                        Vec3 Lo = evalGGXLight(N, V, keyL,  keyC,  albedo, rough, metal)
                                + evalGGXLight(N, V, fillL, fillC, albedo, rough, metal)
                                + evalGGXLight(N, V, rimL,  rimC,  albedo, rough, metal);

                        // Hemisphere IBL ambient + specular env reflection approximation
                        Vec3 skyC{0.24f, 0.28f, 0.36f}, gndC{0.09f, 0.08f, 0.07f};
                        Vec3 hemi = lerp(gndC, skyC, 0.5f + 0.5f * N.y);
                        Vec3 R = normalize(N * (2.0f * dot(N, V)) - V);
                        Vec3 envSpec = lerp(Vec3{0.08f, 0.09f, 0.11f}, Vec3{0.55f, 0.62f, 0.75f}, clamp01(R.y * 0.7f + 0.35f));
                        Vec3 F0 = lerp(Vec3{0.04f, 0.04f, 0.04f}, albedo, metal);
                        Vec3 amb = (albedo * (1.0f - metal) * hemi * 0.85f + F0 * envSpec * (1.0f - rough * 0.65f)) * ao;

                        Vec3 hdr = Lo + amb + emis;
                        if (pt.wire && (e0 < 0.045f || e1 < 0.045f || e2 < 0.045f)) {
                            hdr = lerp(hdr, Vec3{0.18f, 0.88f, 1.0f}, 0.55f);
                        }
                        Vec3 ldr = acesTonemap(hdr * std::max(cam.exposure, 0.0f));
                        fb.rgb[3*idx + 0] = toByte(linearToSrgb(ldr.x));
                        fb.rgb[3*idx + 1] = toByte(linearToSrgb(ldr.y));
                        fb.rgb[3*idx + 2] = toByte(linearToSrgb(ldr.z));
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
}

} // namespace ae::geo
