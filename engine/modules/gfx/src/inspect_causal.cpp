// engine/modules/gfx/src/inspect_causal.cpp
// Track R3-B: Real-Render 6-Channel GPU Inspection & Pixel->Draw->Entity->Event->Tick Causal Reverse Query.
// Engine-neutral, zero game vocabulary, deterministic SHA-256 & visualization exporters.

#include "ae/gfx/inspect_causal.hpp"
#if defined(__APPLE__)
#include "ae/gfx/t1_metal.hpp"
#else
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/t1_renderer.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace ae::gfx {

namespace {

// IEEE-754 binary16 -> float32 (exact, branchless-safe, deterministic)
float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline uint8_t to_u8(float v) noexcept {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint8_t>(std::lround(c * 255.0f));
}

inline std::string inspect_sha256_hex(const void* data, size_t size) {
#if defined(__APPLE__)
    return metal_sha256_hex(data, size);
#else
    return compute_sha256_hex(data, size);
#endif
}

inline bool inspect_write_png_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba8) {
#if defined(__APPLE__)
    return write_metal_png_rgba8(path, w, h, rgba8);
#else
    return write_t1_png_rgba8(path, w, h, rgba8);
#endif
}

void reconstruct_world_pos_f64(const float inv_vp[16], float u, float v, float revz_d,
                               bool ndc_y_up, float out_wp[3]) noexcept {
    const double ndc_x = static_cast<double>(u) * 2.0 - 1.0;
    const double ndc_y = ndc_y_up ? (1.0 - static_cast<double>(v) * 2.0) : (static_cast<double>(v) * 2.0 - 1.0);
    const double ndc_z = static_cast<double>(revz_d);
    const double x = inv_vp[0]*ndc_x + inv_vp[4]*ndc_y + inv_vp[8]*ndc_z  + inv_vp[12];
    const double y = inv_vp[1]*ndc_x + inv_vp[5]*ndc_y + inv_vp[9]*ndc_z  + inv_vp[13];
    const double z = inv_vp[2]*ndc_x + inv_vp[6]*ndc_y + inv_vp[10]*ndc_z + inv_vp[14];
    const double w = inv_vp[3]*ndc_x + inv_vp[7]*ndc_y + inv_vp[11]*ndc_z + inv_vp[15];
    const double inv_w = (std::fabs(w) > 1e-12) ? (1.0 / w) : 1.0;
    out_wp[0] = static_cast<float>(x * inv_w);
    out_wp[1] = static_cast<float>(y * inv_w);
    out_wp[2] = static_cast<float>(z * inv_w);
}

// Smooth perceptual Turbo-like colormap for depth & heatmaps
void turbo_colormap(float t, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    t = std::clamp(t, 0.0f, 1.0f);
    const float rr = std::clamp(0.1357f + t * (4.6153f + t * (-42.6603f + t * (132.1310f + t * (-152.9423f + t * 59.2863f)))), 0.0f, 1.0f);
    const float gg = std::clamp(0.0914f + t * (2.1941f + t * (  4.8429f + t * (-14.1850f + t * (  4.2772f + t *  2.8295f)))), 0.0f, 1.0f);
    const float bb = std::clamp(0.1066f + t * (12.6419f + t * (-60.5820f + t * (110.3627f + t * (-89.9031f + t * 27.3482f)))), 0.0f, 1.0f);
    r = to_u8(rr);
    g = to_u8(gg);
    b = to_u8(bb);
}

uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

std::string tier_to_str(QualityTier t) {
    switch (t) {
        case QualityTier::T1: return "T1";
        case QualityTier::T2: return "T2";
        case QualityTier::T3: return "T3";
    }
    return "T1";
}

// Minimal crisp 5x7 ASCII bitmap font for visualization sheet captions (engine-neutral, zero external deps)
const uint8_t* glyph_5x7(char c) noexcept {
    static constexpr uint8_t kBlank[7] = {0, 0, 0, 0, 0, 0, 0};
    struct Entry { char ch; uint8_t rows[7]; };
    static constexpr Entry kTable[] = {
        {'0', {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}}, {'1', {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}},
        {'2', {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}}, {'3', {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}},
        {'4', {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}}, {'5', {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}},
        {'6', {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}}, {'7', {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}},
        {'8', {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}}, {'9', {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}},
        {'A', {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}}, {'B', {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}},
        {'C', {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}}, {'D', {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}},
        {'E', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}}, {'F', {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}},
        {'G', {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}}, {'H', {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}},
        {'I', {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}}, {'J', {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}},
        {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}}, {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}},
        {'M', {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}}, {'N', {0x11,0x19,0x15,0x13,0x11,0x11,0x11}},
        {'O', {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'P', {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}},
        {'Q', {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}}, {'R', {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}},
        {'S', {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}}, {'T', {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}},
        {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}}, {'V', {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}},
        {'W', {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}}, {'X', {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}},
        {'Y', {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}}, {'Z', {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}},
        {'.', {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}}, {':', {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}},
        {'-', {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}}, {'+', {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}},
        {'/', {0x01,0x02,0x02,0x04,0x08,0x08,0x10}}, {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}},
        {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}}, {'#', {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}},
        {'=', {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}}, {'_', {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}},
        {',', {0x00,0x00,0x00,0x00,0x04,0x04,0x08}}, {'[', {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}},
        {']', {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}}, {'%', {0x19,0x1A,0x02,0x04,0x08,0x0B,0x13}},
    };
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    for (const auto& e : kTable) {
        if (e.ch == c) return e.rows;
    }
    return kBlank;
}

void draw_text_5x7(std::vector<uint8_t>& img, uint32_t iw, uint32_t ih,
                   int x0, int y0, int scale, const std::string& text,
                   uint8_t r, uint8_t g, uint8_t b) {
    int cx = x0;
    for (char ch : text) {
        const uint8_t* rows = glyph_5x7(ch);
        for (int ry = 0; ry < 7; ++ry) {
            for (int rx = 0; rx < 5; ++rx) {
                if ((rows[ry] & (1u << (4 - rx))) == 0u) continue;
                for (int sy = 0; sy < scale; ++sy) {
                    for (int sx = 0; sx < scale; ++sx) {
                        const int px = cx + rx * scale + sx;
                        const int py = y0 + ry * scale + sy;
                        if (px >= 0 && px < static_cast<int>(iw) && py >= 0 && py < static_cast<int>(ih)) {
                            const size_t idx = (static_cast<size_t>(py) * iw + static_cast<size_t>(px)) * 4u;
                            img[idx + 0] = r;
                            img[idx + 1] = g;
                            img[idx + 2] = b;
                            img[idx + 3] = 255u;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void fill_rect(std::vector<uint8_t>& img, uint32_t iw, uint32_t ih,
               int x0, int y0, int rw, int rh, uint8_t r, uint8_t g, uint8_t b) {
    const int x1 = std::min(x0 + rw, static_cast<int>(iw));
    const int y1 = std::min(y0 + rh, static_cast<int>(ih));
    x0 = std::max(x0, 0);
    y0 = std::max(y0, 0);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * iw + static_cast<size_t>(x)) * 4u;
            img[idx + 0] = r;
            img[idx + 1] = g;
            img[idx + 2] = b;
            img[idx + 3] = 255u;
        }
    }
}

void blit_scaled_rgba8(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
                       uint32_t sx0, uint32_t sy0, uint32_t crop_w, uint32_t crop_h,
                       std::vector<uint8_t>& dst, uint32_t dw, uint32_t dh,
                       uint32_t dx0, uint32_t dy0, uint32_t pw, uint32_t ph) {
    if (src.empty() || sw == 0u || sh == 0u || crop_w == 0u || crop_h == 0u || pw == 0u || ph == 0u) return;
    for (uint32_t py = 0u; py < ph; ++py) {
        const uint32_t dy = dy0 + py;
        if (dy >= dh) continue;
        const uint32_t sy = std::min(sy0 + (py * crop_h) / ph, sh - 1u);
        for (uint32_t px = 0u; px < pw; ++px) {
            const uint32_t dx = dx0 + px;
            if (dx >= dw) continue;
            const uint32_t sx = std::min(sx0 + (px * crop_w) / pw, sw - 1u);
            const size_t sidx = (static_cast<size_t>(sy) * sw + sx) * 4u;
            const size_t didx = (static_cast<size_t>(dy) * dw + dx) * 4u;
            dst[didx + 0] = src[sidx + 0];
            dst[didx + 1] = src[sidx + 1];
            dst[didx + 2] = src[sidx + 2];
            dst[didx + 3] = 255u;
        }
    }
}

} // namespace

void InspectCapture::finalize_from_gpu_buffers() {
    const size_t ren_px = static_cast<size_t>(width) * height;
    const size_t out_px = static_cast<size_t>(output_width) * output_height;
    nan_inf_count = 0u;

    // 1. Reconstruct linear depth_m from GPU Reversed-Z D32F
    depth_linear_m.assign(ren_px, z_far);
    for (uint32_t y = 0u; y < height; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        for (uint32_t x = 0u; x < width; ++x) {
            const size_t i = static_cast<size_t>(y) * width + x;
            const float d = (i < depth_revz.size()) ? depth_revz[i] : 0.0f;
            if (!std::isfinite(d)) {
                ++nan_inf_count;
                depth_linear_m[i] = z_far;
                continue;
            }
            if (d <= 1e-7f) {
                depth_linear_m[i] = z_far;
            } else {
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
                float wp[3];
                reconstruct_world_pos_f64(inv_view_proj, u, v, d, ndc_y_up, wp);
                const float dx = wp[0] - cam_pos[0];
                const float dy = wp[1] - cam_pos[1];
                const float dz = wp[2] - cam_pos[2];
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (!std::isfinite(dist)) {
                    ++nan_inf_count;
                    depth_linear_m[i] = z_far;
                } else {
                    depth_linear_m[i] = dist;
                }
            }
        }
    }

    // 2. Decode world-space normals from raw GPU RGBA16F
    normal_xyz.assign(ren_px * 3u, 0.0f);
    for (size_t i = 0u; i < ren_px; ++i) {
        float nx = 0.0f, ny = 1.0f, nz = 0.0f;
        if (i * 4u + 3u < normal_rough_rgba16f.size()) {
            nx = half_to_float(normal_rough_rgba16f[i * 4u + 0u]);
            ny = half_to_float(normal_rough_rgba16f[i * 4u + 1u]);
            nz = half_to_float(normal_rough_rgba16f[i * 4u + 2u]);
        }
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) {
            ++nan_inf_count;
            nx = 0.0f; ny = 1.0f; nz = 0.0f;
        }
        normal_xyz[i * 3u + 0u] = nx;
        normal_xyz[i * 3u + 1u] = ny;
        normal_xyz[i * 3u + 2u] = nz;
    }

    // 3. Composite visible top 32-bit packed ObjectID+DrawID (UI overlay over 3D scene)
    packed_id.assign(out_px, 0u);
    for (uint32_t y = 0u; y < output_height; ++y) {
        const uint32_t ry = (output_height > 0u) ? std::min((y * height) / output_height, height - 1u) : 0u;
        for (uint32_t x = 0u; x < output_width; ++x) {
            const size_t oi = static_cast<size_t>(y) * output_width + x;
            const uint32_t ui_v = (oi < ui_packed_id.size()) ? ui_packed_id[oi] : 0u;
            if (ui_v != 0u) {
                packed_id[oi] = ui_v;
            } else {
                const uint32_t rx = (output_width > 0u) ? std::min((x * width) / output_width, width - 1u) : 0u;
                const size_t ri = static_cast<size_t>(ry) * width + rx;
                packed_id[oi] = (ri < scene_packed_id.size()) ? scene_packed_id[ri] : 0u;
            }
        }
    }

    // 4 & 5. Decode Shadow & Contact channels from GPU RGBA16F
    shadow_term.assign(ren_px, 1.0f);
    contact_term.assign(ren_px, 0.0f);
    for (size_t i = 0u; i < ren_px; ++i) {
        float sh = 1.0f, ct = 0.0f;
        if (i * 4u + 3u < shadow_contact_rgba16f.size()) {
            sh = half_to_float(shadow_contact_rgba16f[i * 4u + 0u]);
            ct = half_to_float(shadow_contact_rgba16f[i * 4u + 1u]);
        }
        if (!std::isfinite(sh) || !std::isfinite(ct)) {
            ++nan_inf_count;
            sh = 1.0f;
            ct = 0.0f;
        }
        shadow_term[i]  = std::clamp(sh, 0.0f, 1.0f);
        contact_term[i] = std::clamp(ct, 0.0f, 1.0f);
    }

    // 6. Overdraw statistics
    max_overdraw = 0u;
    uint64_t sum_od = 0u;
    for (uint32_t od : overdraw_count) {
        max_overdraw = std::max(max_overdraw, od);
        sum_od += od;
    }
    avg_overdraw = (ren_px > 0u) ? (static_cast<double>(sum_od) / static_cast<double>(ren_px)) : 0.0;

    // 7. Compute bit-exact SHA-256 hashes for RGB and ALL 6 physical channels!
    hashes.rgb_sha256       = inspect_sha256_hex(rgb_rgba8.data(), rgb_rgba8.size());
    hashes.depth_sha256     = inspect_sha256_hex(depth_revz.data(), depth_revz.size() * sizeof(float));
    hashes.normal_sha256    = inspect_sha256_hex(normal_rough_rgba16f.data(), normal_rough_rgba16f.size() * sizeof(uint16_t));
    hashes.packed_id_sha256 = inspect_sha256_hex(packed_id.data(), packed_id.size() * sizeof(uint32_t));
    hashes.shadow_sha256    = inspect_sha256_hex(shadow_term.data(), shadow_term.size() * sizeof(float));
    hashes.contact_sha256   = inspect_sha256_hex(contact_term.data(), contact_term.size() * sizeof(float));
    hashes.overdraw_sha256  = inspect_sha256_hex(overdraw_count.data(), overdraw_count.size() * sizeof(uint32_t));
}

std::vector<uint8_t> InspectCapture::visualize_depth_rgba8() const {
    const size_t n = static_cast<size_t>(width) * height;
    std::vector<uint8_t> out(n * 4u, 255u);
    const float log_max = std::log1p(std::max(z_far * 0.25f, 15.0f));
    for (size_t i = 0u; i < n; ++i) {
        const float d = (i < depth_revz.size()) ? depth_revz[i] : 0.0f;
        if (d <= 1e-7f) {
            out[i * 4u + 0] = 14u;
            out[i * 4u + 1] = 18u;
            out[i * 4u + 2] = 28u;
            out[i * 4u + 3] = 255u;
            continue;
        }
        const float dm = (i < depth_linear_m.size()) ? depth_linear_m[i] : z_far;
        const float t = 1.0f - std::clamp(std::log1p(std::max(dm - 0.4f, 0.0f)) / log_max, 0.0f, 1.0f);
        turbo_colormap(t, out[i * 4u + 0], out[i * 4u + 1], out[i * 4u + 2]);
    }
    return out;
}

std::vector<uint8_t> InspectCapture::visualize_normal_rgba8() const {
    const size_t n = static_cast<size_t>(width) * height;
    std::vector<uint8_t> out(n * 4u, 255u);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t pid = (i < scene_packed_id.size()) ? scene_packed_id[i] : 0u;
        if (pid == 0u) {
            out[i * 4u + 0] = 18u;
            out[i * 4u + 1] = 22u;
            out[i * 4u + 2] = 32u;
            continue;
        }
        const float nx = normal_xyz[i * 3u + 0u];
        const float ny = normal_xyz[i * 3u + 1u];
        const float nz = normal_xyz[i * 3u + 2u];
        out[i * 4u + 0] = to_u8(nx * 0.5f + 0.5f);
        out[i * 4u + 1] = to_u8(ny * 0.5f + 0.5f);
        out[i * 4u + 2] = to_u8(nz * 0.5f + 0.5f);
    }
    return out;
}

std::vector<uint8_t> InspectCapture::visualize_packed_id_rgba8() const {
    const size_t n = static_cast<size_t>(output_width) * output_height;
    std::vector<uint8_t> out(n * 4u, 255u);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t p = (i < packed_id.size()) ? packed_id[i] : 0u;
        if (p == 0u) {
            out[i * 4u + 0] = 16u;
            out[i * 4u + 1] = 20u;
            out[i * 4u + 2] = 30u;
            continue;
        }
        const auto u = unpack_inspect_id(p);
        if (u.is_ui_pass) {
            const uint32_t eid = (u.draw_index < draw_table_ui.size()) ? draw_table_ui[u.draw_index].entity_id : u.draw_index;
            // Highlight UI overlay commands in crisp high-contrast cyan/yellow palette
            const uint32_t h = hash_u32(u.draw_index * 2654435761u ^ eid ^ 0xA5A5u);
            out[i * 4u + 0] = static_cast<uint8_t>(160u + (h & 0x5Fu));
            out[i * 4u + 1] = static_cast<uint8_t>(210u + ((h >> 8u) & 0x2Du));
            out[i * 4u + 2] = static_cast<uint8_t>(220u + ((h >> 16u) & 0x23u));
        } else {
            const uint32_t eid = (u.draw_index < draw_table_3d.size()) ? draw_table_3d[u.draw_index].entity_id : u.draw_index;
            const uint32_t h = hash_u32((eid + 1u) * 73856093u ^ (u.draw_index + 1u) * 19349663u);
            out[i * 4u + 0] = static_cast<uint8_t>(55u + (h & 0xBFu));
            out[i * 4u + 1] = static_cast<uint8_t>(55u + ((h >> 8u) & 0xBFu));
            out[i * 4u + 2] = static_cast<uint8_t>(55u + ((h >> 16u) & 0xBFu));
        }
    }
    return out;
}

std::vector<uint8_t> InspectCapture::visualize_shadow_rgba8() const {
    const size_t n = static_cast<size_t>(width) * height;
    std::vector<uint8_t> out(n * 4u, 255u);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t pid = (i < scene_packed_id.size()) ? scene_packed_id[i] : 0u;
        if (pid == 0u) {
            out[i * 4u + 0] = 28u;
            out[i * 4u + 1] = 36u;
            out[i * 4u + 2] = 52u;
            continue;
        }
        const float s = (i < shadow_term.size()) ? shadow_term[i] : 1.0f;
        // Cool deep indigo in shadow (0) -> warm ivory in direct light (1)
        out[i * 4u + 0] = to_u8(0.08f + 0.90f * s);
        out[i * 4u + 1] = to_u8(0.10f + 0.86f * s);
        out[i * 4u + 2] = to_u8(0.24f + 0.66f * s);
    }
    return out;
}

std::vector<uint8_t> InspectCapture::visualize_contact_rgba8() const {
    const size_t n = static_cast<size_t>(width) * height;
    std::vector<uint8_t> out(n * 4u, 255u);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t pid = (i < scene_packed_id.size()) ? scene_packed_id[i] : 0u;
        if (pid == 0u) {
            out[i * 4u + 0] = 14u;
            out[i * 4u + 1] = 18u;
            out[i * 4u + 2] = 26u;
            continue;
        }
        const float c = (i < contact_term.size()) ? contact_term[i] : 0.0f;
        // 0.0 (no contact) = dark slate-blue; >0 = vivid emerald -> gold -> bright white contact seam!
        if (c <= 0.001f) {
            out[i * 4u + 0] = 28u;
            out[i * 4u + 1] = 34u;
            out[i * 4u + 2] = 48u;
        } else {
            const float r = std::clamp(c * 1.45f - 0.25f, 0.0f, 1.0f);
            const float g = std::clamp(0.28f + c * 0.72f, 0.0f, 1.0f);
            const float b = std::clamp(0.45f - c * 0.25f + std::max(c - 0.75f, 0.0f) * 2.5f, 0.0f, 1.0f);
            out[i * 4u + 0] = to_u8(r);
            out[i * 4u + 1] = to_u8(g);
            out[i * 4u + 2] = to_u8(b);
        }
    }
    return out;
}

std::vector<uint8_t> InspectCapture::visualize_overdraw_rgba8() const {
    const size_t n = static_cast<size_t>(width) * height;
    std::vector<uint8_t> out(n * 4u, 255u);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t od = (i < overdraw_count.size()) ? overdraw_count[i] : 0u;
        if (od == 0u) {
            out[i * 4u + 0] = 10u;
            out[i * 4u + 1] = 12u;
            out[i * 4u + 2] = 20u;
            continue;
        }
        // Piecewise perceptual thermal ramp: 1=deep blue, 2=cyan, 4=green, 6=yellow, 9=orange, 14+=red/white
        const float t = std::clamp(std::log2(static_cast<float>(od) + 1.0f) / 4.0f, 0.0f, 1.0f);
        turbo_colormap(t, out[i * 4u + 0], out[i * 4u + 1], out[i * 4u + 2]);
    }
    return out;
}

bool InspectCapture::export_channel_pngs(const std::string& out_dir) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    const fs::path d(out_dir);
    bool ok = true;
    ok &= inspect_write_png_rgba8((d / "ch0_rgb.png").string(),            output_width, output_height, rgb_rgba8.data());
    ok &= inspect_write_png_rgba8((d / "ch1_depth.png").string(),          width,        height,        visualize_depth_rgba8().data());
    ok &= inspect_write_png_rgba8((d / "ch2_normal.png").string(),         width,        height,        visualize_normal_rgba8().data());
    ok &= inspect_write_png_rgba8((d / "ch3_object_draw_id.png").string(), output_width, output_height, visualize_packed_id_rgba8().data());
    ok &= inspect_write_png_rgba8((d / "ch4_shadow.png").string(),         width,        height,        visualize_shadow_rgba8().data());
    ok &= inspect_write_png_rgba8((d / "ch5_contact.png").string(),        width,        height,        visualize_contact_rgba8().data());
    ok &= inspect_write_png_rgba8((d / "ch6_overdraw.png").string(),       width,        height,        visualize_overdraw_rgba8().data());
    return ok;
}

bool InspectCapture::export_6ch_sheet_png(
    const std::string& out_path,
    const std::vector<InspectProbeOverlay>& probes,
    const std::array<uint32_t, 4>& contact_zoom_rect,
    const std::string& zoom_caption) const {

    const uint32_t pw     = 640u;
    const uint32_t ph     = 360u;
    const uint32_t bar_h  = 28u;
    const uint32_t pad    = 12u;
    const uint32_t hdr_h  = 44u;
    const uint32_t cols   = 4u;
    const uint32_t rows   = 2u;
    const uint32_t sheet_w = pad + cols * (pw + pad);
    const uint32_t sheet_h = hdr_h + pad + rows * (bar_h + ph + pad);

    std::vector<uint8_t> canvas(static_cast<size_t>(sheet_w) * sheet_h * 4u, 255u);
    fill_rect(canvas, sheet_w, sheet_h, 0, 0, static_cast<int>(sheet_w), static_cast<int>(sheet_h), 16u, 19u, 26u);
    fill_rect(canvas, sheet_w, sheet_h, 0, 0, static_cast<int>(sheet_w), static_cast<int>(hdr_h), 24u, 30u, 42u);

    std::ostringstream hdr;
    hdr << "REIFY INSPECT 6-CHANNEL GPU CAPTURE [" << tier_to_str(active_tier) << " "
        << width << "X" << height << " -> " << output_width << "X" << output_height
        << "]  NAN/INF=" << nan_inf_count
        << "  MAX_OVERDRAW=" << max_overdraw
        << "  AVG_OVERDRAW=" << std::fixed << std::setprecision(2) << avg_overdraw;
    draw_text_5x7(canvas, sheet_w, sheet_h, 16, 15, 2, hdr.str(), 230u, 240u, 255u);

    auto v_depth    = visualize_depth_rgba8();
    auto v_normal   = visualize_normal_rgba8();
    auto v_packed   = visualize_packed_id_rgba8();
    auto v_shadow   = visualize_shadow_rgba8();
    auto v_contact  = visualize_contact_rgba8();
    auto v_overdraw = visualize_overdraw_rgba8();

    struct Panel {
        const std::vector<uint8_t>* img;
        uint32_t sw, sh;
        uint32_t sx0, sy0, cw, ch;
        std::string title;
        bool draw_probes;
    };

    const bool has_zoom = (contact_zoom_rect[2] > 0u && contact_zoom_rect[3] > 0u);
    const std::array<Panel, 8> panels = {{
        {&rgb_rgba8,  output_width, output_height, 0u, 0u, output_width, output_height, "0. RGB FINAL + CAUSAL PROBES", true},
        {&v_depth,    width,        height,        0u, 0u, width,        height,        "1. DEPTH (D32F REV-Z / LINEAR M)", false},
        {&v_normal,   width,        height,        0u, 0u, width,        height,        "2. NORMAL (WORLD SPACE RGB16F)", false},
        {&v_packed,   output_width, output_height, 0u, 0u, output_width, output_height, "3. OBJECT_ID + DRAW_ID (32-BIT)", false},
        {&v_shadow,   width,        height,        0u, 0u, width,        height,        "4. SHADOW (REAL CSM/RQ 0..1)", false},
        {&v_contact,  width,        height,        0u, 0u, width,        height,        "5. CONTACT (SSCS + 3D GROUNDING)", false},
        {&v_overdraw, width,        height,        0u, 0u, width,        height,        "6. OVERDRAW (ATOMIC HIT HEATMAP)", false},
        {&v_contact,  width,        height,
            has_zoom ? contact_zoom_rect[0] : 0u,
            has_zoom ? contact_zoom_rect[1] : 0u,
            has_zoom ? contact_zoom_rect[2] : width,
            has_zoom ? contact_zoom_rect[3] : height,
            zoom_caption.empty() ? "7. CONTACT ZOOM (GROUNDING CHECK)" : zoom_caption, false},
    }};

    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        const uint32_t r = idx / cols;
        const uint32_t c = idx % cols;
        const uint32_t x0 = pad + c * (pw + pad);
        const uint32_t y0 = hdr_h + pad + r * (bar_h + ph + pad);

        // Panel frame + header bar
        fill_rect(canvas, sheet_w, sheet_h, static_cast<int>(x0) - 2, static_cast<int>(y0) - 2,
                  static_cast<int>(pw) + 4, static_cast<int>(bar_h + ph) + 4, 52u, 64u, 86u);
        fill_rect(canvas, sheet_w, sheet_h, static_cast<int>(x0), static_cast<int>(y0),
                  static_cast<int>(pw), static_cast<int>(bar_h), 30u, 38u, 52u);
        draw_text_5x7(canvas, sheet_w, sheet_h, static_cast<int>(x0) + 8, static_cast<int>(y0) + 7,
                      2, panels[idx].title, 215u, 232u, 250u);

        const uint32_t img_y0 = y0 + bar_h;
        blit_scaled_rgba8(*panels[idx].img, panels[idx].sw, panels[idx].sh,
                          panels[idx].sx0, panels[idx].sy0, panels[idx].cw, panels[idx].ch,
                          canvas, sheet_w, sheet_h, x0, img_y0, pw, ph);

        if (panels[idx].draw_probes && output_width > 0u && output_height > 0u) {
            for (const auto& pr : probes) {
                const int mx = static_cast<int>(x0 + (pr.x * pw) / output_width);
                const int my = static_cast<int>(img_y0 + (pr.y * ph) / output_height);
                fill_rect(canvas, sheet_w, sheet_h, mx - 8, my - 1, 17, 3, pr.color_rgb[0], pr.color_rgb[1], pr.color_rgb[2]);
                fill_rect(canvas, sheet_w, sheet_h, mx - 1, my - 8, 3, 17, pr.color_rgb[0], pr.color_rgb[1], pr.color_rgb[2]);
                const int lx = std::clamp(mx + 10, static_cast<int>(x0) + 4, static_cast<int>(x0 + pw) - 120);
                const int ly = std::clamp(my - 10, static_cast<int>(img_y0) + 4, static_cast<int>(img_y0 + ph) - 16);
                fill_rect(canvas, sheet_w, sheet_h, lx - 2, ly - 2,
                          static_cast<int>(pr.label.size()) * 6 + 6, 11, 12u, 16u, 24u);
                draw_text_5x7(canvas, sheet_w, sheet_h, lx + 1, ly, 1, pr.label,
                              pr.color_rgb[0], pr.color_rgb[1], pr.color_rgb[2]);
            }
        }
    }

    return inspect_write_png_rgba8(out_path, sheet_w, sheet_h, canvas.data());
}

// =========================================================================
// Pillar B: CausalReverseQuery (`reify.inspect_pixel/1`)
// =========================================================================
CausalPixelQueryResult CausalReverseQuery::inspect_pixel(uint32_t x, uint32_t y) const {
    CausalPixelQueryResult res{};
    res.tier = capture_.active_tier;
    if (capture_.width == 0u || capture_.height == 0u ||
        capture_.output_width == 0u || capture_.output_height == 0u ||
        x >= capture_.output_width || y >= capture_.output_height) {
        return res;
    }

    res.valid = true;
    const uint32_t rx = std::min((x * capture_.width)  / capture_.output_width,  capture_.width  - 1u);
    const uint32_t ry = std::min((y * capture_.height) / capture_.output_height, capture_.height - 1u);
    const size_t   oi = static_cast<size_t>(y)  * capture_.output_width + x;
    const size_t   ri = static_cast<size_t>(ry) * capture_.width        + rx;

    res.pixel.x = x;
    res.pixel.y = y;
    if (oi * 4u + 2u < capture_.rgb_rgba8.size()) {
        res.pixel.rgb[0] = capture_.rgb_rgba8[oi * 4u + 0u];
        res.pixel.rgb[1] = capture_.rgb_rgba8[oi * 4u + 1u];
        res.pixel.rgb[2] = capture_.rgb_rgba8[oi * 4u + 2u];
    }

    const float revz = (ri < capture_.depth_revz.size()) ? capture_.depth_revz[ri] : 0.0f;
    res.pixel.depth_m = (ri < capture_.depth_linear_m.size()) ? capture_.depth_linear_m[ri] : capture_.z_far;
    if (revz > 1e-7f) {
        const float u = (static_cast<float>(rx) + 0.5f) / static_cast<float>(capture_.width);
        const float v = (static_cast<float>(ry) + 0.5f) / static_cast<float>(capture_.height);
        reconstruct_world_pos_f64(capture_.inv_view_proj, u, v, revz, capture_.ndc_y_up, res.pixel.world_pos);
    } else {
        res.pixel.world_pos[0] = capture_.cam_pos[0];
        res.pixel.world_pos[1] = capture_.cam_pos[1];
        res.pixel.world_pos[2] = capture_.cam_pos[2];
    }

    if (ri * 3u + 2u < capture_.normal_xyz.size()) {
        res.pixel.normal[0] = capture_.normal_xyz[ri * 3u + 0u];
        res.pixel.normal[1] = capture_.normal_xyz[ri * 3u + 1u];
        res.pixel.normal[2] = capture_.normal_xyz[ri * 3u + 2u];
    }
    res.pixel.shadow_term    = (ri < capture_.shadow_term.size())    ? capture_.shadow_term[ri]    : 1.0f;
    res.pixel.contact_term   = (ri < capture_.contact_term.size())   ? capture_.contact_term[ri]   : 0.0f;
    res.pixel.overdraw_count = (ri < capture_.overdraw_count.size()) ? capture_.overdraw_count[ri] : 0u;

    // Populate T3 top translucent provenance when present at this pixel (C12 B4 closure)
    const uint32_t trans_packed = (ri < capture_.trans_packed_id.size()) ? capture_.trans_packed_id[ri] : 0u;
    const auto tu = unpack_inspect_id(trans_packed);
    if (tu.valid && !tu.is_ui_pass) {
        res.has_translucent                  = true;
        res.translucent_provenance.pass_name = "t3_translucent";
        res.translucent_provenance.draw_index = tu.draw_index;
        res.translucent_provenance.hit        = true;
        if (tu.draw_index < capture_.draw_table_3d.size()) {
            const auto& trec = capture_.draw_table_3d[tu.draw_index];
            res.translucent_provenance.pass_name        = trec.pass_name.empty() ? "t3_translucent" : trec.pass_name;
            res.translucent_provenance.draw_index       = trec.draw_index;
            res.translucent_provenance.mesh_id          = trec.mesh_id;
            res.translucent_provenance.material_id      = trec.material_id;
            res.translucent_provenance.entity_id        = trec.entity_id;
            res.translucent_provenance.cause_event_id   = trec.cause_event_id;
            res.translucent_provenance.cause_tick       = trec.cause_event_id ? trec.cause_tick : 0u;
            res.translucent_provenance.cause_attributed = (trec.cause_event_id != 0u);
        }
    }

    const uint32_t top_packed = (oi < capture_.packed_id.size()) ? capture_.packed_id[oi] : 0u;
    const auto u = unpack_inspect_id(top_packed);
    if (!u.valid) {
        res.provenance.pass_name = "sky";
        res.provenance.hit       = false;
        return res;
    }

    if (u.is_ui_pass) {
        res.provenance.pass_name    = "ui_overlay";
        res.provenance.draw_index   = u.draw_index;
        res.provenance.ui_cmd_index = u.draw_index;
        res.provenance.is_ui_pass   = true;
        res.provenance.entity_id    = u.object_id16;
        res.provenance.hit          = true;
        if (u.draw_index < capture_.draw_table_ui.size()) {
            const auto& rec = capture_.draw_table_ui[u.draw_index];
            res.provenance.pass_name        = rec.pass_name.empty() ? "ui_overlay" : rec.pass_name;
            res.provenance.draw_index       = rec.draw_index;
            res.provenance.ui_cmd_index     = rec.draw_index;
            res.provenance.mesh_id          = rec.mesh_id;
            res.provenance.material_id      = rec.material_id;
            res.provenance.entity_id        = rec.entity_id;
            res.provenance.cause_event_id   = rec.cause_event_id;
            res.provenance.cause_tick       = rec.cause_event_id ? rec.cause_tick : 0u;
            res.provenance.cause_attributed = (rec.cause_event_id != 0u);
        }
    } else {
        res.provenance.draw_index   = u.draw_index;
        res.provenance.ui_cmd_index = T1_INVALID_INDEX;
        res.provenance.is_ui_pass   = false;
        res.provenance.entity_id    = u.object_id16;
        res.provenance.hit          = true;
        if (u.draw_index < capture_.draw_table_3d.size()) {
            const auto& rec = capture_.draw_table_3d[u.draw_index];
            res.provenance.pass_name        = rec.pass_name;
            res.provenance.draw_index       = rec.draw_index;
            res.provenance.mesh_id          = rec.mesh_id;
            res.provenance.material_id      = rec.material_id;
            res.provenance.entity_id        = rec.entity_id;
            res.provenance.cause_event_id   = rec.cause_event_id;
            res.provenance.cause_tick       = rec.cause_event_id ? rec.cause_tick : 0u;
            res.provenance.cause_attributed = (rec.cause_event_id != 0u);
        }
    }
    return res;
}

std::string CausalPixelQueryResult::to_json(bool pretty) const {
    const char* nl  = pretty ? "\n" : "";
    const char* ind = pretty ? "  " : "";
    const char* in2 = pretty ? "    " : "";

    std::ostringstream hex_ev;
    hex_ev << "0x" << std::hex << std::uppercase << std::setfill('0') << std::setw(8) << provenance.cause_event_id;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{" << nl;
    oss << ind << "\"schema\": \"reify.inspect_pixel/1\"," << nl;
    oss << ind << "\"valid\": " << (valid ? "true" : "false") << "," << nl;
    oss << ind << "\"tier\": \"" << tier_to_str(tier) << "\"," << nl;
    oss << ind << "\"pixel\": {" << nl;
    oss << in2 << "\"x\": " << pixel.x << "," << nl;
    oss << in2 << "\"y\": " << pixel.y << "," << nl;
    oss << in2 << "\"rgb\": [" << static_cast<uint32_t>(pixel.rgb[0]) << ", "
        << static_cast<uint32_t>(pixel.rgb[1]) << ", " << static_cast<uint32_t>(pixel.rgb[2]) << "]," << nl;
    oss << in2 << "\"depth_m\": " << pixel.depth_m << "," << nl;
    oss << in2 << "\"world_pos\": [" << pixel.world_pos[0] << ", " << pixel.world_pos[1] << ", " << pixel.world_pos[2] << "]," << nl;
    oss << in2 << "\"normal\": [" << pixel.normal[0] << ", " << pixel.normal[1] << ", " << pixel.normal[2] << "]," << nl;
    oss << in2 << "\"shadow_term\": " << pixel.shadow_term << "," << nl;
    oss << in2 << "\"contact_term\": " << pixel.contact_term << "," << nl;
    oss << in2 << "\"overdraw_count\": " << pixel.overdraw_count << nl;
    oss << ind << "}," << nl;
    oss << ind << "\"provenance\": {" << nl;
    oss << in2 << "\"pass_name\": \"" << json_escape(provenance.pass_name) << "\"," << nl;
    oss << in2 << "\"draw_index\": " << provenance.draw_index << "," << nl;
    if (provenance.is_ui_pass && provenance.ui_cmd_index != T1_INVALID_INDEX) {
        oss << in2 << "\"ui_cmd_index\": " << provenance.ui_cmd_index << "," << nl;
    } else {
        oss << in2 << "\"ui_cmd_index\": null," << nl;
    }
    if (provenance.mesh_id == T1_INVALID_INDEX) {
        oss << in2 << "\"mesh_id\": null," << nl;
    } else {
        oss << in2 << "\"mesh_id\": " << provenance.mesh_id << "," << nl;
    }
    if (provenance.material_id == T1_INVALID_INDEX) {
        oss << in2 << "\"material_id\": null," << nl;
    } else {
        oss << in2 << "\"material_id\": " << provenance.material_id << "," << nl;
    }
    oss << in2 << "\"entity_id\": " << provenance.entity_id << "," << nl;
    oss << in2 << "\"cause_event_id\": " << provenance.cause_event_id << "," << nl;
    oss << in2 << "\"cause_event_id_hex\": \"" << hex_ev.str() << "\"," << nl;
    oss << in2 << "\"cause_tick\": " << provenance.cause_tick << "," << nl;
    oss << in2 << "\"cause_attributed\": " << (provenance.cause_attributed ? "true" : "false") << nl;
    oss << ind << "}," << nl;
    if (!has_translucent) {
        oss << ind << "\"translucent_provenance\": null" << nl;
    } else {
        std::ostringstream thex;
        thex << "0x" << std::hex << std::uppercase << std::setfill('0') << std::setw(8) << translucent_provenance.cause_event_id;
        oss << ind << "\"translucent_provenance\": {" << nl;
        oss << in2 << "\"pass_name\": \"" << json_escape(translucent_provenance.pass_name) << "\"," << nl;
        oss << in2 << "\"draw_index\": " << translucent_provenance.draw_index << "," << nl;
        if (translucent_provenance.mesh_id == T1_INVALID_INDEX) {
            oss << in2 << "\"mesh_id\": null," << nl;
        } else {
            oss << in2 << "\"mesh_id\": " << translucent_provenance.mesh_id << "," << nl;
        }
        if (translucent_provenance.material_id == T1_INVALID_INDEX) {
            oss << in2 << "\"material_id\": null," << nl;
        } else {
            oss << in2 << "\"material_id\": " << translucent_provenance.material_id << "," << nl;
        }
        oss << in2 << "\"entity_id\": " << translucent_provenance.entity_id << "," << nl;
        oss << in2 << "\"cause_event_id\": " << translucent_provenance.cause_event_id << "," << nl;
        oss << in2 << "\"cause_event_id_hex\": \"" << thex.str() << "\"," << nl;
        oss << in2 << "\"cause_tick\": " << translucent_provenance.cause_tick << "," << nl;
        oss << in2 << "\"cause_attributed\": " << (translucent_provenance.cause_attributed ? "true" : "false") << nl;
        oss << ind << "}" << nl;
    }
    oss << "}";
    return oss.str();
}

std::string CausalReverseQuery::inspect_pixel_json(uint32_t x, uint32_t y, bool pretty) const {
    return inspect_pixel(x, y).to_json(pretty);
}

bool CausalReverseQuery::find_entity_pixel(
    uint32_t entity_id,
    const std::string& pass_filter,
    bool pick_lowest_y,
    uint32_t& out_x,
    uint32_t& out_y) const {

    if (capture_.output_width == 0u || capture_.output_height == 0u) return false;
    std::vector<std::pair<uint32_t, uint32_t>> hits;
    hits.reserve(1024u);

    for (uint32_t y = 0u; y < capture_.output_height; ++y) {
        for (uint32_t x = 0u; x < capture_.output_width; ++x) {
            const uint32_t p = capture_.packed_id[static_cast<size_t>(y) * capture_.output_width + x];
            if (p == 0u) continue;
            const auto u = unpack_inspect_id(p);
            if (!u.valid) continue;
            const auto& tbl = u.is_ui_pass ? capture_.draw_table_ui : capture_.draw_table_3d;
            if (u.draw_index >= tbl.size()) continue;
            const auto& rec = tbl[u.draw_index];
            if (rec.entity_id != entity_id) continue;
            if (!pass_filter.empty() && rec.pass_name != pass_filter) continue;
            hits.emplace_back(x, y);
        }
    }
    if (hits.empty()) return false;

    if (pick_lowest_y) {
        // Screen Y increases downward: highest screen Y = lowest world foot pixel!
        uint32_t max_y = 0u;
        for (const auto& h : hits) max_y = std::max(max_y, h.second);
        // Pick median X among pixels near max_y (within 3 px of sole bottom)
        std::vector<uint32_t> xs;
        for (const auto& h : hits) {
            if (h.second + 3u >= max_y) xs.push_back(h.first);
        }
        std::sort(xs.begin(), xs.end());
        out_x = xs[xs.size() / 2u];
        out_y = (max_y >= 1u) ? (max_y - 1u) : max_y;
        // Verify exact match at (out_x, out_y); fallback to closest hit on that row
        auto q = inspect_pixel(out_x, out_y);
        if (q.provenance.entity_id != entity_id) {
            for (auto it = hits.rbegin(); it != hits.rend(); ++it) {
                if (it->second + 3u >= max_y) {
                    out_x = it->first;
                    out_y = it->second;
                    break;
                }
            }
        }
        return true;
    }

    // Otherwise pick pixel closest to centroid of all matching pixels (guaranteed inside torso/object!)
    double sx = 0.0, sy = 0.0;
    for (const auto& h : hits) { sx += h.first; sy += h.second; }
    const double cx = sx / static_cast<double>(hits.size());
    const double cy = sy / static_cast<double>(hits.size());
    double best_d2 = 1e30;
    for (const auto& h : hits) {
        const double dx = static_cast<double>(h.first) - cx;
        const double dy = static_cast<double>(h.second) - cy;
        const double d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            out_x = h.first;
            out_y = h.second;
        }
    }
    return true;
}

#if !defined(__APPLE__)
// =========================================================================
// T1Renderer Track R3-B Inspect Resource Initialization & Shutdown
// (Allocated ONLY when cfg_.enable_inspect == true; 0 VRAM / 0 GPU cost when false!)
// =========================================================================
bool T1Renderer::init_inspect_resources(std::string& out_error) {
    if (!dev_ || !dev_->device()) return false;
    if (!dev_->fragment_stores_and_atomics_enabled()) {
        out_error = "Inspect mode requires VkPhysicalDeviceFeatures::fragmentStoresAndAtomics";
        return false;
    }

    VkDevice vkdev = dev_->device();
    const uint32_t W = cfg_.width;
    const uint32_t H = cfg_.height;

    // 1. Inspect GPU render targets
    rt_inspect_packed_id_ = dev_->create_texture({
        "r3b_inspect_packed_id", Format::R32Uint, W, H, 1, 1,
        TextureUsage::ColorTarget | TextureUsage::Storage | TextureUsage::Sampled | TextureUsage::TransferSrc,
        MemoryHint::DeviceLocal
    }, 1, 1);
    rt_inspect_trans_packed_id_ = dev_->create_texture({
        "c12_inspect_trans_packed_id", Format::R32Uint, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferSrc | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 1, 1);
    rt_inspect_ui_id_ = dev_->create_texture({
        "r3b_inspect_ui_id", Format::R32Uint, out_w_, out_h_, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferSrc | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 1, 1);
    rt_inspect_overdraw_ = dev_->create_texture({
        "r3b_inspect_overdraw", Format::R32Uint, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferSrc | TextureUsage::TransferDst,
        MemoryHint::DeviceLocal
    }, 1, 1);
    rt_inspect_shadow_contact_ = dev_->create_texture({
        "r3b_inspect_shadow_contact", Format::RGBA16Float, W, H, 1, 1,
        TextureUsage::Storage | TextureUsage::TransferSrc,
        MemoryHint::DeviceLocal
    }, 1, 1);

    // 2. Inspect host readback & Why-Invisible probe buffers (allocated ONLY when enable_inspect == true)
    const uint64_t ren_px = static_cast<uint64_t>(W) * H;
    const uint64_t out_px = static_cast<uint64_t>(out_w_) * out_h_;
    rb_inspect_normal_          = dev_->create_buffer({"r3b_rb_normal",    ren_px * 8u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_inspect_packed_id_       = dev_->create_buffer({"r3b_rb_packed_id", ren_px * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_inspect_trans_packed_id_ = dev_->create_buffer({"c12_rb_trans_id",  ren_px * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_inspect_ui_id_           = dev_->create_buffer({"r3b_rb_ui_id",     out_px * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_inspect_shadow_contact_  = dev_->create_buffer({"r3b_rb_sh_ct",     ren_px * 8u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    rb_inspect_overdraw_        = dev_->create_buffer({"r3b_rb_overdraw",  ren_px * 4u, BufferUsage::TransferDst, MemoryHint::Readback}, 3);
    buf_why_probe_              = dev_->create_buffer({
        "c12_why_probe_ssbo",
        static_cast<uint64_t>(kMaxWhyInvisibleProbes) * sizeof(WhyProbeResultGpu),
        BufferUsage::Storage | BufferUsage::TransferDst,
        MemoryHint::HostShared
    }, 3);
    if (cfg_.max_tier >= QualityTier::T2) {
        buf_inspect_cull_flags_ = dev_->create_buffer({
            "c12_t2_cull_flags",
            static_cast<uint64_t>(std::max(1u, cfg_.max_instances)) * sizeof(uint32_t),
            BufferUsage::Storage | BufferUsage::TransferDst,
            MemoryHint::HostShared
        }, 3);
    }

    // 3. T1 Inspect G-Buffer Render Pass (5 color attachments including rt_inspect_packed_id_ + D32F depth)
    {
        VkAttachmentDescription atts[6]{};
        const VkFormat fmts[6] = {
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_FORMAT_R32_UINT,
            VK_FORMAT_R32_UINT,
            VK_FORMAT_D32_SFLOAT
        };
        for (int i = 0; i < 6; ++i) {
            atts[i].format         = fmts[i];
            atts[i].samples        = VK_SAMPLE_COUNT_1_BIT;
            atts[i].loadOp         = VK_ATTACHMENT_LOAD_OP_CLEAR;
            atts[i].storeOp        = VK_ATTACHMENT_STORE_OP_STORE;
            atts[i].stencilLoadOp  = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[i].initialLayout  = VK_IMAGE_LAYOUT_UNDEFINED;
            atts[i].finalLayout    = (i == 5) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                              : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        VkAttachmentReference crefs[5] = {
            {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {3, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
            {4, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        };
        VkAttachmentReference dref{5, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint       = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount    = 5;
        sp.pColorAttachments       = crefs;
        sp.pDepthStencilAttachment = &dref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass    = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass    = 0;
        deps[0].srcStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[0].dstStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass    = 0;
        deps[1].dstSubpass    = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask  = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 6;
        rpci.pAttachments    = atts;
        rpci.subpassCount    = 1;
        rpci.pSubpasses      = &sp;
        rpci.dependencyCount = 2;
        rpci.pDependencies   = deps;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_gbuf_inspect_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(GBufInspect) failed";
            return false;
        }
        // Compatible LOAD_OP_LOAD variant for custom material pass when inspect is enabled
        for (int i = 0; i < 6; ++i) {
            atts[i].loadOp        = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[i].initialLayout = (i == 5) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                             : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_gbuf_inspect_load_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(GBufInspectLoad) failed";
            return false;
        }

        VkImageView views[6] = {
            dev_->get_texture(rt_albedo_metal_).view,
            dev_->get_texture(rt_normal_rough_).view,
            dev_->get_texture(rt_emissive_ao_).view,
            dev_->get_texture(rt_object_id_).view,
            dev_->get_texture(rt_inspect_packed_id_).view,
            dev_->get_texture(rt_depth_).view
        };
        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_gbuf_inspect_;
        fbci.attachmentCount = 6;
        fbci.pAttachments    = views;
        fbci.width           = W;
        fbci.height          = H;
        fbci.layers          = 1;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_gbuf_inspect_) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer(GBufInspect) failed";
            return false;
        }
    }

    // 4. Dedicated Set-1 Inspect & Why-Invisible Descriptor Pool, Layouts, and Sets (zero layout conflicts!)
    {
        VkDescriptorPoolSize pszs[3] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          24u},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,          8u},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,  8u},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 16u;
        dpci.poolSizeCount = 3u;
        dpci.pPoolSizes    = pszs;
        if (vkCreateDescriptorPool(vkdev, &dpci, nullptr, &inspect_desc_pool_) != VK_SUCCESS) {
            out_error = "vkCreateDescriptorPool(Inspect) failed";
            return false;
        }

        auto make_dsl = [&](const std::vector<VkDescriptorSetLayoutBinding>& b, VkDescriptorSetLayout& out) -> bool {
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.bindingCount = static_cast<uint32_t>(b.size());
            ci.pBindings    = b.data();
            return vkCreateDescriptorSetLayout(vkdev, &ci, nullptr, &out) == VK_SUCCESS;
        };

        if (!make_dsl({{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}}, dsl_inspect_frag_) ||
            !make_dsl({{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                       {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}}, dsl_inspect_trans_) ||
            !make_dsl({{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,  nullptr}}, dsl_inspect_resolve_) ||
            !make_dsl({{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,  nullptr}}, dsl_inspect_shade_) ||
            !make_dsl({{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,  nullptr},
                       {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,  nullptr}}, dsl_inspect_ui_) ||
            !make_dsl({{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                       {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                       {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}}, dsl_why_probe_)) {
            out_error = "Inspect descriptor set layout creation failed";
            return false;
        }
        if (cfg_.max_tier >= QualityTier::T2) {
            if (!make_dsl({{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                           {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_TASK_BIT_EXT, nullptr}},
                          dsl_inspect_t2_visbuf_)) {
                out_error = "T2 inspect descriptor set layout creation failed";
                return false;
            }
        }

        auto alloc_one = [&](VkDescriptorSetLayout dsl, VkDescriptorSet& out) -> bool {
            VkDescriptorSetAllocateInfo ai{};
            ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ai.descriptorPool     = inspect_desc_pool_;
            ai.descriptorSetCount = 1u;
            ai.pSetLayouts        = &dsl;
            return vkAllocateDescriptorSets(vkdev, &ai, &out) == VK_SUCCESS;
        };
        if (!alloc_one(dsl_inspect_frag_, ds_inspect_frag_) ||
            !alloc_one(dsl_inspect_trans_, ds_inspect_trans_) ||
            !alloc_one(dsl_inspect_resolve_, ds_inspect_resolve_) ||
            !alloc_one(dsl_inspect_shade_, ds_inspect_shade_) ||
            !alloc_one(dsl_inspect_ui_, ds_inspect_ui_) ||
            !alloc_one(dsl_why_probe_, ds_why_probe_)) {
            out_error = "Inspect descriptor set allocation failed";
            return false;
        }
        if (cfg_.max_tier >= QualityTier::T2 && !alloc_one(dsl_inspect_t2_visbuf_, ds_inspect_t2_visbuf_)) {
            out_error = "T2 inspect descriptor set allocation failed";
            return false;
        }

        VkDescriptorImageInfo im_od{VK_NULL_HANDLE, dev_->get_texture(rt_inspect_overdraw_).view,       VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo im_pk{VK_NULL_HANDLE, dev_->get_texture(rt_inspect_packed_id_).view,      VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo im_tr{VK_NULL_HANDLE, dev_->get_texture(rt_inspect_trans_packed_id_).view,VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo im_sc{VK_NULL_HANDLE, dev_->get_texture(rt_inspect_shadow_contact_).view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo im_ui{VK_NULL_HANDLE, dev_->get_texture(rt_inspect_ui_id_).view,          VK_IMAGE_LAYOUT_GENERAL};

        VkDescriptorImageInfo im_pr_dep{dev_->nearest_sampler(), dev_->get_texture(rt_depth_).view,              VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo im_pr_pk {dev_->nearest_sampler(), dev_->get_texture(rt_inspect_packed_id_).view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo b_probe{dev_->get_buffer(buf_why_probe_).buf, 0, VK_WHOLE_SIZE};

        std::vector<VkWriteDescriptorSet> ws;
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_frag_,    0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_od,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_trans_,   0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_od,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_trans_,   1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_tr,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_resolve_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_pk,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_shade_,   0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_sc,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_ui_,      0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_od,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_ui_,      1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          &im_ui,     nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_why_probe_,       0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_pr_dep, nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_why_probe_,       1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &im_pr_pk,  nullptr, nullptr});
        ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_why_probe_,       2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         nullptr,    &b_probe,nullptr});

        VkDescriptorBufferInfo b_cull{};
        if (cfg_.max_tier >= QualityTier::T2 && buf_inspect_cull_flags_) {
            b_cull = {dev_->get_buffer(buf_inspect_cull_flags_).buf, 0, VK_WHOLE_SIZE};
            ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_t2_visbuf_, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  &im_od,  nullptr, nullptr});
            ws.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_inspect_t2_visbuf_, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &b_cull, nullptr});
        }
        vkUpdateDescriptorSets(vkdev, static_cast<uint32_t>(ws.size()), ws.data(), 0, nullptr);
    }

    // 5. Inspect Pipeline Layouts & Pipelines (same shader sources compiled with -DAE_INSPECT=1!)
    auto make_pl2 = [&](VkDescriptorSetLayout dsl0, VkDescriptorSetLayout dsl1,
                        VkShaderStageFlags pc_stage, uint32_t pc_size, VkPipelineLayout& out) -> bool {
        VkDescriptorSetLayout sets[2] = {dsl0, dsl1};
        VkPushConstantRange pcr{pc_stage, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 2u;
        plci.pSetLayouts            = sets;
        plci.pushConstantRangeCount = (pc_size > 0u) ? 1u : 0u;
        plci.pPushConstantRanges    = (pc_size > 0u) ? &pcr : nullptr;
        return vkCreatePipelineLayout(vkdev, &plci, nullptr, &out) == VK_SUCCESS;
    };

    auto spv = [&](const char* name) { return cfg_.shader_spv_dir + "/" + name + ".spv"; };
    auto make_compute = [&](const char* name, VkPipelineLayout pl, VkPipeline& out_pipe) -> bool {
        VkShaderModule sm = dev_->load_spv_file(spv(name));
        VkComputePipelineCreateInfo ci{};
        ci.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm;
        ci.stage.pName  = "main";
        ci.layout       = pl;
        VkResult r = vkCreateComputePipelines(vkdev, dev_->pipe_cache(), 1, &ci, nullptr, &out_pipe);
        vkDestroyShaderModule(vkdev, sm, nullptr);
        return r == VK_SUCCESS;
    };

    if (!make_pl2(dsl_raster_, dsl_inspect_frag_,  0,                           0u,                pl_raster_inspect_) ||
        !make_pl2(dsl_shade_,  dsl_inspect_shade_, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(uint32_t)*5, pl_shade_inspect_)  ||
        !make_pl2(dsl_ui_,     dsl_inspect_ui_,    0,                           0u,                pl_ui_inspect_)) {
        out_error = "T1 inspect pipeline layout creation failed";
        return false;
    }
    if (!make_compute("t1_shade_sscs_inspect.comp", pl_shade_inspect_, pipe_shade_inspect_) ||
        !make_compute("t1_ui_overlay_inspect.comp", pl_ui_inspect_,    pipe_ui_inspect_)) {
        out_error = "T1 inspect compute pipeline creation failed";
        return false;
    }

    // Shared ReifyVertex (64B) vertex input state
    VkVertexInputBindingDescription vbind{0, sizeof(ReifyVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs[7] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ReifyVertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ReifyVertex, norm)},
        {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ReifyVertex, tangent)},
        {3, 0, VK_FORMAT_R32_UINT,            offsetof(ReifyVertex, material_index)},
        {4, 0, VK_FORMAT_R32_SFLOAT,          offsetof(ReifyVertex, rough_scale)},
        {5, 0, VK_FORMAT_R32_SFLOAT,          offsetof(ReifyVertex, metal_scale)},
        {6, 0, VK_FORMAT_R32_SFLOAT,          offsetof(ReifyVertex, ao)},
    };
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = 1;
    vi.pVertexBindingDescriptions      = &vbind;
    vi.vertexAttributeDescriptionCount = 7;
    vi.pVertexAttributeDescriptions    = vattrs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
    VkRect2D   sc{{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vp, 1, &sc};

    // T1 Main Raster Inspect Graphics Pipeline (5 color attachments + Overdraw atomic)
    {
        VkShaderModule vs = dev_->load_spv_file(spv("t1_raster_inspect.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t1_raster_inspect.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,   vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba[5]{};
        for (int i = 0; i < 5; ++i) {
            cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        }
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 5;
        cb.pAttachments    = cba;

        VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates    = dyn_states;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.pDynamicState       = &dyn;
        gpci.layout              = pl_raster_inspect_;
        gpci.renderPass          = rp_gbuf_inspect_;
        gpci.subpass             = 0;

        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_raster_inspect_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) {
            out_error = "T1 raster inspect graphics pipeline failed";
            return false;
        }
    }

    // T2 Inspect Pipelines (when max_tier >= T2)
    if (cfg_.max_tier >= QualityTier::T2) {
        if (!make_pl2(dsl_t2_visbuf_,  dsl_inspect_t2_visbuf_, VK_SHADER_STAGE_TASK_BIT_EXT, sizeof(uint32_t), pl_t2_visbuf_inspect_) ||
            !make_pl2(dsl_t2_resolve_, dsl_inspect_resolve_,   0,                            0u,               pl_t2_resolve_inspect_)) {
            out_error = "T2 inspect pipeline layout creation failed";
            return false;
        }
        if (!make_compute("t2_visbuf_resolve_inspect.comp", pl_t2_resolve_inspect_, pipe_t2_resolve_inspect_)) {
            out_error = "T2 resolve inspect compute pipeline failed";
            return false;
        }

        VkShaderModule ts = dev_->load_spv_file(spv("t2_visbuf_inspect.task"));
        VkShaderModule ms_mod = dev_->load_spv_file(spv("t2_visbuf.mesh"));
        VkShaderModule fs = dev_->load_spv_file(spv("t2_visbuf_inspect.frag"));
        VkPipelineShaderStageCreateInfo stages[3]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_TASK_BIT_EXT, ts,     "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_MESH_BIT_EXT, ms_mod, "main", nullptr};
        stages[2] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs,     "main", nullptr};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments    = &cba;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 3;
        gpci.pStages             = stages;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_t2_visbuf_inspect_;
        gpci.renderPass          = rp_visbuf_p1_;
        gpci.subpass             = 0;

        VkResult r1 = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_t2_visbuf_p1_inspect_);
        gpci.renderPass = rp_visbuf_p2_;
        VkResult r2 = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_t2_visbuf_p2_inspect_);
        vkDestroyShaderModule(vkdev, ts, nullptr);
        vkDestroyShaderModule(vkdev, ms_mod, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r1 != VK_SUCCESS || r2 != VK_SUCCESS) {
            out_error = "T2 VisBuf inspect graphics pipelines failed";
            return false;
        }
    }

    // T3 Inspect Pipelines (when max_tier >= T3)
    if (cfg_.max_tier >= QualityTier::T3) {
        if (!make_pl2(dsl_t3_shade_hdr_, dsl_inspect_shade_, 0, 0u, pl_t3_shade_hdr_inspect_) ||
            !make_pl2(dsl_t3_trans_,     dsl_inspect_trans_, 0, 0u, pl_t3_trans_inspect_)) {
            out_error = "T3 inspect pipeline layout creation failed";
            return false;
        }
        if (!make_compute("t3_shade_hdr_inspect.comp", pl_t3_shade_hdr_inspect_, pipe_t3_shade_hdr_inspect_)) {
            out_error = "T3 shade HDR inspect compute pipeline failed";
            return false;
        }

        VkShaderModule vs = dev_->load_spv_file(spv("t3_translucent_inspect.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("t3_translucent_inspect.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,   vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp   = VK_COMPARE_OP_GREATER_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba{};
        cba.blendEnable         = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.colorBlendOp        = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cba.alphaBlendOp        = VK_BLEND_OP_ADD;
        cba.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments    = &cba;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_t3_trans_inspect_;
        gpci.renderPass          = rp_translucent_;
        gpci.subpass             = 0;

        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_t3_trans_inspect_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) {
            out_error = "T3 translucent inspect graphics pipeline failed";
            return false;
        }
    }

    // 6. C12 Why-Invisible Stage-B Hardware Raster Probe (0-attachment RenderPass, T1/T2/T3 shared)
    {
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;

        VkRenderPassCreateInfo rpci{};
        rpci.sType           = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 0u;
        rpci.pAttachments    = nullptr;
        rpci.subpassCount    = 1u;
        rpci.pSubpasses      = &sp;
        if (vkCreateRenderPass(vkdev, &rpci, nullptr, &rp_why_probe_) != VK_SUCCESS) {
            out_error = "vkCreateRenderPass(WhyProbe) failed";
            return false;
        }

        VkFramebufferCreateInfo fbci{};
        fbci.sType           = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass      = rp_why_probe_;
        fbci.attachmentCount = 0u;
        fbci.pAttachments    = nullptr;
        fbci.width           = W;
        fbci.height          = H;
        fbci.layers          = 1u;
        if (vkCreateFramebuffer(vkdev, &fbci, nullptr, &fb_why_probe_) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer(WhyProbe) failed";
            return false;
        }

        if (!make_pl2(dsl_raster_, dsl_why_probe_,
                      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                      sizeof(uint32_t) * 2u, pl_why_probe_)) {
            out_error = "WhyProbe pipeline layout creation failed";
            return false;
        }

        VkShaderModule vs = dev_->load_spv_file(spv("why_invisible_probe.vert"));
        VkShaderModule fs = dev_->load_spv_file(spv("why_invisible_probe.frag"));
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,   vs, "main", nullptr};
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr};

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode    = VK_CULL_MODE_NONE;
        rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth   = 1.0f;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable  = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp   = VK_COMPARE_OP_ALWAYS;

        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 0u;
        cb.pAttachments    = nullptr;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.stageCount          = 2;
        gpci.pStages             = stages;
        gpci.pVertexInputState   = &vi;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState      = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState   = &ms;
        gpci.pDepthStencilState  = &ds;
        gpci.pColorBlendState    = &cb;
        gpci.layout              = pl_why_probe_;
        gpci.renderPass          = rp_why_probe_;
        gpci.subpass             = 0;

        VkResult r = vkCreateGraphicsPipelines(vkdev, dev_->pipe_cache(), 1, &gpci, nullptr, &pipe_why_probe_);
        vkDestroyShaderModule(vkdev, vs, nullptr);
        vkDestroyShaderModule(vkdev, fs, nullptr);
        if (r != VK_SUCCESS) {
            out_error = "WhyProbe graphics pipeline creation failed";
            return false;
        }
    }

    inspect_ready_ = true;
    return true;
}

void T1Renderer::shutdown_inspect_resources() {
    if (!dev_ || !dev_->device()) return;
    VkDevice vkdev = dev_->device();
    auto dp  = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(vkdev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(vkdev, l, nullptr); l = VK_NULL_HANDLE; } };
    auto dd  = [&](VkDescriptorSetLayout& d) { if (d) { vkDestroyDescriptorSetLayout(vkdev, d, nullptr); d = VK_NULL_HANDLE; } };

    dp(pipe_why_probe_);
    dp(pipe_t3_trans_inspect_);
    dp(pipe_t3_shade_hdr_inspect_);
    dp(pipe_t2_resolve_inspect_);
    dp(pipe_t2_visbuf_p2_inspect_);
    dp(pipe_t2_visbuf_p1_inspect_);
    dp(pipe_ui_inspect_);
    dp(pipe_shade_inspect_);
    dp(pipe_raster_inspect_);

    dpl(pl_why_probe_);
    dpl(pl_t3_trans_inspect_);
    dpl(pl_t3_shade_hdr_inspect_);
    dpl(pl_t2_resolve_inspect_);
    dpl(pl_t2_visbuf_inspect_);
    dpl(pl_ui_inspect_);
    dpl(pl_shade_inspect_);
    dpl(pl_raster_inspect_);

    dd(dsl_why_probe_);
    dd(dsl_inspect_ui_);
    dd(dsl_inspect_shade_);
    dd(dsl_inspect_resolve_);
    dd(dsl_inspect_trans_);
    dd(dsl_inspect_t2_visbuf_);
    dd(dsl_inspect_frag_);

    if (inspect_desc_pool_) { vkDestroyDescriptorPool(vkdev, inspect_desc_pool_, nullptr); inspect_desc_pool_ = VK_NULL_HANDLE; }
    if (fb_why_probe_)      { vkDestroyFramebuffer(vkdev, fb_why_probe_, nullptr);         fb_why_probe_      = VK_NULL_HANDLE; }
    if (rp_why_probe_)      { vkDestroyRenderPass(vkdev, rp_why_probe_, nullptr);          rp_why_probe_      = VK_NULL_HANDLE; }
    if (fb_gbuf_inspect_)       { vkDestroyFramebuffer(vkdev, fb_gbuf_inspect_, nullptr);      fb_gbuf_inspect_       = VK_NULL_HANDLE; }
    if (rp_gbuf_inspect_load_)  { vkDestroyRenderPass(vkdev, rp_gbuf_inspect_load_, nullptr);  rp_gbuf_inspect_load_  = VK_NULL_HANDLE; }
    if (rp_gbuf_inspect_)       { vkDestroyRenderPass(vkdev, rp_gbuf_inspect_, nullptr);       rp_gbuf_inspect_       = VK_NULL_HANDLE; }

    auto db = [&](BufferHandle& h) { if (h) { dev_->destroy_buffer(h); h = {}; } };
    auto dt = [&](TextureHandle& h) { if (h) { dev_->destroy_texture(h); h = {}; } };

    dt(rt_inspect_packed_id_);
    dt(rt_inspect_trans_packed_id_);
    dt(rt_inspect_ui_id_);
    dt(rt_inspect_overdraw_);
    dt(rt_inspect_shadow_contact_);

    db(rb_inspect_normal_);
    db(rb_inspect_packed_id_);
    db(rb_inspect_trans_packed_id_);
    db(rb_inspect_ui_id_);
    db(rb_inspect_shadow_contact_);
    db(rb_inspect_overdraw_);
    db(buf_why_probe_);
    db(buf_inspect_cull_flags_);

    ds_inspect_frag_      = VK_NULL_HANDLE;
    ds_inspect_t2_visbuf_ = VK_NULL_HANDLE;
    ds_inspect_trans_     = VK_NULL_HANDLE;
    ds_inspect_resolve_   = VK_NULL_HANDLE;
    ds_inspect_shade_     = VK_NULL_HANDLE;
    ds_inspect_ui_        = VK_NULL_HANDLE;
    ds_why_probe_         = VK_NULL_HANDLE;
    inspect_ready_        = false;
    inspect_enabled_      = false;
    probe_targets_in_shader_read_ = false;
    last_audit_log_.clear();
    soa_draw_table_3d_.clear();
}
#endif // !defined(__APPLE__)

} // namespace ae::gfx
