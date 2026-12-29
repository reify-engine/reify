#include "ae/hud/sdf_hud.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ae::hud {
namespace {

// Compact 5x7 uppercase + digits + punctuation bitmap table (ASCII 0x20..0x5F)
// Each entry has 7 rows, 5 bits per row (bit 4 = leftmost pixel).
const uint8_t* glyph_rows_5x7(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    static constexpr uint8_t kBlank[7] = {0,0,0,0,0,0,0};
    static constexpr uint8_t kGlyphs[][7] = {
        /* 0 */ {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},
        /* 1 */ {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        /* 2 */ {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F},
        /* 3 */ {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
        /* 4 */ {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},
        /* 5 */ {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        /* 6 */ {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E},
        /* 7 */ {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        /* 8 */ {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},
        /* 9 */ {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
        /* A */ {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},
        /* B */ {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
        /* C */ {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},
        /* D */ {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C},
        /* E */ {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},
        /* F */ {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        /* G */ {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},
        /* H */ {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
        /* I */ {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},
        /* J */ {0x07,0x02,0x02,0x02,0x02,0x12,0x0C},
        /* K */ {0x11,0x12,0x14,0x18,0x14,0x12,0x11},
        /* L */ {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        /* M */ {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},
        /* N */ {0x11,0x19,0x15,0x13,0x11,0x11,0x11},
        /* O */ {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},
        /* P */ {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
        /* Q */ {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D},
        /* R */ {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        /* S */ {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},
        /* T */ {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
        /* U */ {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},
        /* V */ {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
        /* W */ {0x11,0x11,0x11,0x15,0x15,0x1B,0x11},
        /* X */ {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        /* Y */ {0x11,0x11,0x0A,0x04,0x04,0x04,0x04},
        /* Z */ {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
        /* . */ {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},
        /* : */ {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00},
        /* % */ {0x19,0x19,0x02,0x04,0x08,0x13,0x13},
        /* + */ {0x00,0x04,0x04,0x1F,0x04,0x04,0x00},
        /* - */ {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},
        /* / */ {0x01,0x01,0x02,0x04,0x08,0x10,0x10},
        /* | */ {0x04,0x04,0x04,0x04,0x04,0x04,0x04},
    };
    if (c >= '0' && c <= '9') return kGlyphs[c - '0'];
    if (c >= 'A' && c <= 'Z') return kGlyphs[10 + (c - 'A')];
    switch (c) {
        case '.': return kGlyphs[36];
        case ':': return kGlyphs[37];
        case '%': return kGlyphs[38];
        case '+': return kGlyphs[39];
        case '-': return kGlyphs[40];
        case '/': return kGlyphs[41];
        case '|': return kGlyphs[42];
        default:  return kBlank;
    }
}

int glyph_slot_index(char c) {
    if (c == '|') return 63; // map vertical separator to slot 63
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    if (c >= 32 && c < 95) return c - 32;
    return 0;
}

float srgb_to_linear_channel(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

} // namespace

double compute_wcag_contrast(const float fg_rgb[3], const float bg_rgb[3]) {
    auto rel_lum = [](const float rgb[3]) {
        double r = srgb_to_linear_channel(std::clamp(rgb[0], 0.0f, 1.0f));
        double g = srgb_to_linear_channel(std::clamp(rgb[1], 0.0f, 1.0f));
        double b = srgb_to_linear_channel(std::clamp(rgb[2], 0.0f, 1.0f));
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    double l1 = rel_lum(fg_rgb);
    double l2 = rel_lum(bg_rgb);
    if (l1 < l2) std::swap(l1, l2);
    return (l1 + 0.05) / (l2 + 0.05);
}

SdfFontAtlas build_procedural_sdf_font_atlas() {
    SdfFontAtlas atlas{};
    atlas.width = 512;  // 16 cols x 32 px
    atlas.height = 128; // 4 rows x 32 px (64 slots for ASCII 32..95)
    atlas.pixels.assign(atlas.width * atlas.height, 0u);

    constexpr int CELL = 32;
    constexpr int COLS = 16;
    constexpr float SPREAD = 5.0f;

    for (int slot = 0; slot < 64; ++slot) {
        char ch = (slot == 63) ? '|' : static_cast<char>(32 + slot);
        const uint8_t* rows = glyph_rows_5x7(ch);

        // Upsample 5x7 into a 32x32 binary mask with clean padding
        uint8_t mask[CELL * CELL] = {};
        for (int py = 0; py < CELL; ++py) {
            for (int px = 0; px < CELL; ++px) {
                int gx = (px - 6) / 4; // 5 cols * 4 = 20px, centered in 32px
                int gy = (py - 2) / 4; // 7 rows * 4 = 28px
                if (gx >= 0 && gx < 5 && gy >= 0 && gy < 7) {
                    if ((rows[gy] >> (4 - gx)) & 1u) mask[py * CELL + px] = 1;
                }
            }
        }

        int cx0 = (slot % COLS) * CELL;
        int cy0 = (slot / COLS) * CELL;
        for (int py = 0; py < CELL; ++py) {
            for (int px = 0; px < CELL; ++px) {
                bool inside = mask[py * CELL + px] != 0;
                float best_d2 = SPREAD * SPREAD;
                int r = static_cast<int>(SPREAD) + 1;
                for (int dy = -r; dy <= r; ++dy) {
                    int ny = py + dy;
                    if (ny < 0 || ny >= CELL) continue;
                    for (int dx = -r; dx <= r; ++dx) {
                        int nx = px + dx;
                        if (nx < 0 || nx >= CELL) continue;
                        if ((mask[ny * CELL + nx] != 0) != inside) {
                            float d2 = static_cast<float>(dx * dx + dy * dy);
                            if (d2 < best_d2) best_d2 = d2;
                        }
                    }
                }
                float d = std::sqrt(best_d2);
                float signed_d = inside ? d : -d;
                float norm = std::clamp(0.5f + signed_d / (2.0f * SPREAD), 0.0f, 1.0f);
                atlas.pixels[(cy0 + py) * atlas.width + (cx0 + px)] =
                    static_cast<uint8_t>(std::lround(norm * 255.0f));
            }
        }
    }
    return atlas;
}

HudFrameData build_hud_layout(uint32_t width, uint32_t height, const HudTelemetryInput& telemetry) {
    HudFrameData fd{};
    const float sc = static_cast<float>(height) / 1080.0f;
    fd.header.width = width;
    fd.header.height = height;
    fd.header.scale = sc;
    fd.header.heading_rad = telemetry.heading_rad;
    fd.header.bar_metric_0 = static_cast<float>(std::clamp(telemetry.cull_pct / 100.0, 0.0, 1.0));
    fd.header.bar_metric_1 = static_cast<float>(std::clamp(telemetry.vram_mib / 1024.0, 0.0, 1.0));

    const float pad = 24.0f * sc;
    const float bg[4]  = {0.035f, 0.042f, 0.058f, 0.90f};
    const float rim[4] = {0.78f,  0.66f,  0.38f,  0.96f};
    const float fg_hi[4] = {0.96f, 0.96f, 0.92f, 1.0f}; // WCAG contrast vs bg > 17:1!
    const float fg_ac[4] = {0.42f, 0.96f, 0.88f, 1.0f}; // WCAG contrast vs bg > 13:1!

    auto add_text = [&](HudPanel& p, float rel_x, float rel_y, float glyph_h,
                        const std::string& text, const float col[4]) {
        float gw = glyph_h * 0.68f;
        float adv = glyph_h * 0.72f;
        float x = p.rect[0] + rel_x;
        float y = p.rect[1] + rel_y;
        for (char c : text) {
            if (c != ' ') {
                int slot = glyph_slot_index(c);
                float u0 = static_cast<float>(slot % 16) / 16.0f;
                float v0 = static_cast<float>(slot / 16) / 4.0f;
                HudGlyph g{};
                g.dst_rect[0] = x; g.dst_rect[1] = y; g.dst_rect[2] = gw; g.dst_rect[3] = glyph_h;
                g.uv_rect[0] = u0; g.uv_rect[1] = v0; g.uv_rect[2] = u0 + 1.0f / 16.0f; g.uv_rect[3] = v0 + 1.0f / 4.0f;
                for (int k = 0; k < 4; ++k) g.color_rgba[k] = col[k];
                fd.glyphs.push_back(g);
                p.glyph_count++;
            }
            x += adv;
        }
    };

    char line1[96], line2[96], line3[96], line4[96];
    std::snprintf(line1, sizeof(line1), "AE RHI | %s", telemetry.mode_label.c_str());
    std::snprintf(line2, sizeof(line2), "SCENE %.2fM TRIS", static_cast<double>(telemetry.scene_tris) / 1e6);
    std::snprintf(line3, sizeof(line3), "%uX%u | CULL %.1f%%", width, height, telemetry.cull_pct);
    std::snprintf(line4, sizeof(line4), "HIZ PASS2 | NAN:%u", telemetry.nan_inf_count);

    // Panel 0: Top-Left Mode & Scene Geometry
    HudPanel p0{};
    p0.rect[0] = pad; p0.rect[1] = pad; p0.rect[2] = 390.0f * sc; p0.rect[3] = 74.0f * sc;
    for (int k = 0; k < 4; ++k) { p0.bg_rgba[k] = bg[k]; p0.rim_rgba[k] = rim[k]; }
    p0.glyph_start = static_cast<uint32_t>(fd.glyphs.size());
    p0.kind = 0;
    add_text(p0, 16.0f * sc, 12.0f * sc, 22.0f * sc, line1, fg_ac);
    add_text(p0, 16.0f * sc, 42.0f * sc, 19.0f * sc, line2, fg_hi);
    fd.panels.push_back(p0);

    // Panel 1: Top-Right Timing & Culling Telemetry
    HudPanel p1{};
    p1.rect[2] = 400.0f * sc; p1.rect[3] = 74.0f * sc;
    p1.rect[0] = static_cast<float>(width) - pad - p1.rect[2]; p1.rect[1] = pad;
    for (int k = 0; k < 4; ++k) { p1.bg_rgba[k] = bg[k]; p1.rim_rgba[k] = rim[k]; }
    p1.glyph_start = static_cast<uint32_t>(fd.glyphs.size());
    p1.kind = 0;
    add_text(p1, 16.0f * sc, 12.0f * sc, 22.0f * sc, line3, fg_hi);
    add_text(p1, 16.0f * sc, 42.0f * sc, 19.0f * sc, line4, fg_ac);
    fd.panels.push_back(p1);

    // Panel 2: Bottom-Left VRAM & Culling Gauge Bar
    HudPanel p2{};
    p2.rect[2] = 390.0f * sc; p2.rect[3] = 68.0f * sc;
    p2.rect[0] = pad; p2.rect[1] = static_cast<float>(height) - pad - p2.rect[3];
    for (int k = 0; k < 4; ++k) { p2.bg_rgba[k] = bg[k]; p2.rim_rgba[k] = rim[k]; }
    p2.glyph_start = static_cast<uint32_t>(fd.glyphs.size());
    p2.kind = 1;
    p2.bar_fill = static_cast<float>(std::clamp(telemetry.cull_pct / 100.0, 0.0, 1.0));
    char vram_line[96];
    std::snprintf(vram_line, sizeof(vram_line), "VRAM %.1f MIB | DET SHA256", telemetry.vram_mib);
    add_text(p2, 16.0f * sc, 10.0f * sc, 19.0f * sc, vram_line, fg_hi);
    fd.panels.push_back(p2);

    // Panel 3: Bottom-Right Compact Compass Radar
    HudPanel p3{};
    p3.rect[2] = 112.0f * sc; p3.rect[3] = 112.0f * sc;
    p3.rect[0] = static_cast<float>(width) - pad - p3.rect[2];
    p3.rect[1] = static_cast<float>(height) - pad - p3.rect[3];
    for (int k = 0; k < 4; ++k) { p3.bg_rgba[k] = bg[k]; p3.rim_rgba[k] = rim[k]; }
    p3.glyph_start = static_cast<uint32_t>(fd.glyphs.size());
    p3.kind = 2;
    add_text(p3, 48.0f * sc, 8.0f * sc, 16.0f * sc, "N", fg_ac);
    fd.panels.push_back(p3);

    fd.header.panel_count = static_cast<uint32_t>(fd.panels.size());
    fd.header.glyph_count = static_cast<uint32_t>(fd.glyphs.size());

    // Automated layout overlap & WCAG 2.1 contrast proof
    HudValidationReport vr{};
    vr.min_wcag_contrast = 999.0;
    for (size_t i = 0; i < fd.panels.size(); ++i) {
        const auto& a = fd.panels[i];
        if (a.rect[0] < 0 || a.rect[1] < 0 ||
            a.rect[0] + a.rect[2] > static_cast<float>(width) ||
            a.rect[1] + a.rect[3] > static_cast<float>(height)) {
            vr.out_of_bounds_count++;
        }
        for (size_t j = i + 1; j < fd.panels.size(); ++j) {
            const auto& b = fd.panels[j];
            bool ov = !(a.rect[0] + a.rect[2] <= b.rect[0] || b.rect[0] + b.rect[2] <= a.rect[0] ||
                        a.rect[1] + a.rect[3] <= b.rect[1] || b.rect[1] + b.rect[3] <= a.rect[1]);
            if (ov) vr.overlap_count++;
        }
        for (uint32_t g = a.glyph_start; g < a.glyph_start + a.glyph_count; ++g) {
            double c = compute_wcag_contrast(fd.glyphs[g].color_rgba, a.bg_rgba);
            vr.min_wcag_contrast = std::min(vr.min_wcag_contrast, c);
        }
    }
    vr.passed = (vr.overlap_count == 0 && vr.out_of_bounds_count == 0 && vr.min_wcag_contrast >= 4.5);
    fd.validation = vr;
    return fd;
}

} // namespace ae::hud
