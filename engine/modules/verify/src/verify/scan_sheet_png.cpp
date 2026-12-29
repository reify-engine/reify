// src/verify/scan_sheet_png.cpp — Wave 3 C14 Deterministic 2048x1152 `scan_anomalies_sheet.png` Compositor.
// Zero GUI buttons/chrome. Pure [t-1, t, t+1] anomaly crop panels + PCM waveform strips + 5x7 bitmap labels.

#include "ae/verify/anomaly_scanner.hpp"
#include "ae/sha256.hpp"

#include <png.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

constexpr uint32_t kSheetW = 2048u;
constexpr uint32_t kSheetH = 1152u;

// Compact 5x7 uppercase ASCII bitmap font (32..95)
struct Glyph5x7 { uint8_t rows[7]; };

Glyph5x7 getGlyph(char raw) noexcept {
    char c = (raw >= 'a' && raw <= 'z') ? static_cast<char>(raw - 'a' + 'A') : raw;
    switch (c) {
        case 'A': return {{0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}};
        case 'B': return {{0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}};
        case 'C': return {{0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}};
        case 'D': return {{0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}};
        case 'E': return {{0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}};
        case 'F': return {{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}};
        case 'G': return {{0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}};
        case 'H': return {{0x11,0x11,0x11,0x1F,0x11,0x11,0x11}};
        case 'I': return {{0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}};
        case 'J': return {{0x07,0x02,0x02,0x02,0x02,0x12,0x0C}};
        case 'K': return {{0x11,0x12,0x14,0x18,0x14,0x12,0x11}};
        case 'L': return {{0x10,0x10,0x10,0x10,0x10,0x10,0x1F}};
        case 'M': return {{0x11,0x1B,0x15,0x15,0x11,0x11,0x11}};
        case 'N': return {{0x11,0x19,0x15,0x13,0x11,0x11,0x11}};
        case 'O': return {{0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}};
        case 'P': return {{0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}};
        case 'Q': return {{0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}};
        case 'R': return {{0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}};
        case 'S': return {{0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}};
        case 'T': return {{0x1F,0x04,0x04,0x04,0x04,0x04,0x04}};
        case 'U': return {{0x11,0x11,0x11,0x11,0x11,0x11,0x0E}};
        case 'V': return {{0x11,0x11,0x11,0x11,0x11,0x0A,0x04}};
        case 'W': return {{0x11,0x11,0x11,0x15,0x15,0x1B,0x11}};
        case 'X': return {{0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}};
        case 'Y': return {{0x11,0x11,0x0A,0x04,0x04,0x04,0x04}};
        case 'Z': return {{0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}};
        case '0': return {{0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}};
        case '1': return {{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}};
        case '2': return {{0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}};
        case '3': return {{0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}};
        case '4': return {{0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}};
        case '5': return {{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}};
        case '6': return {{0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E}};
        case '7': return {{0x1F,0x01,0x02,0x04,0x08,0x08,0x08}};
        case '8': return {{0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}};
        case '9': return {{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}};
        case ':': return {{0x00,0x04,0x04,0x00,0x04,0x04,0x00}};
        case '.': return {{0x00,0x00,0x00,0x00,0x00,0x04,0x04}};
        case ',': return {{0x00,0x00,0x00,0x00,0x04,0x04,0x08}};
        case '-': return {{0x00,0x00,0x00,0x1F,0x00,0x00,0x00}};
        case '_': return {{0x00,0x00,0x00,0x00,0x00,0x00,0x1F}};
        case '/': return {{0x01,0x02,0x02,0x04,0x08,0x08,0x10}};
        case '|': return {{0x04,0x04,0x04,0x04,0x04,0x04,0x04}};
        case '=': return {{0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}};
        case '+': return {{0x00,0x04,0x04,0x1F,0x04,0x04,0x00}};
        case '[': return {{0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}};
        case ']': return {{0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}};
        case '(': return {{0x02,0x04,0x08,0x08,0x08,0x04,0x02}};
        case ')': return {{0x08,0x04,0x02,0x02,0x02,0x04,0x08}};
        default:  return {{0x00,0x00,0x00,0x00,0x00,0x00,0x00}};
    }
}

void putPx(std::vector<uint8_t>& img, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) noexcept {
    if (x >= kSheetW || y >= kSheetH) return;
    const size_t idx = (static_cast<size_t>(y) * kSheetW + x) * 3u;
    img[idx + 0u] = r;
    img[idx + 1u] = g;
    img[idx + 2u] = b;
}

void fillRect(std::vector<uint8_t>& img, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
              uint8_t r, uint8_t g, uint8_t b) noexcept {
    const uint32_t x1 = std::min(kSheetW, x + w);
    const uint32_t y1 = std::min(kSheetH, y + h);
    for (uint32_t py = y; py < y1; ++py) {
        for (uint32_t px = x; px < x1; ++px) putPx(img, px, py, r, g, b);
    }
}

void drawRectOutline(std::vector<uint8_t>& img, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                     uint32_t thick, uint8_t r, uint8_t g, uint8_t b) noexcept {
    if (w == 0u || h == 0u) return;
    fillRect(img, x, y, w, thick, r, g, b);
    fillRect(img, x, (y + h > thick) ? (y + h - thick) : y, w, thick, r, g, b);
    fillRect(img, x, y, thick, h, r, g, b);
    fillRect(img, (x + w > thick) ? (x + w - thick) : x, y, thick, h, r, g, b);
}

void drawText(std::vector<uint8_t>& img, uint32_t x, uint32_t y, uint32_t scale,
              const std::string& text, uint8_t r, uint8_t g, uint8_t b) noexcept {
    uint32_t cx = x;
    for (char ch : text) {
        const Glyph5x7 gl = getGlyph(ch);
        for (uint32_t row = 0u; row < 7u; ++row) {
            for (uint32_t col = 0u; col < 5u; ++col) {
                if ((gl.rows[row] & (1u << (4u - col))) != 0u) {
                    fillRect(img, cx + col * scale, y + row * scale, scale, scale, r, g, b);
                }
            }
        }
        cx += 6u * scale;
        if (cx + 6u * scale >= kSheetW) break;
    }
}

void blitCropRgba(std::vector<uint8_t>& dst,
                  uint32_t dx, uint32_t dy, uint32_t dw, uint32_t dh,
                  const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
                  bool has_bbox, const std::array<uint32_t, 4>& bbox,
                  bool highlight_bbox) noexcept {
    if (src.size() < static_cast<size_t>(sw) * sh * 4u || sw == 0u || sh == 0u || dw == 0u || dh == 0u) {
        fillRect(dst, dx, dy, dw, dh, 24u, 26u, 32u);
        return;
    }

    uint32_t cx0 = 0u, cy0 = 0u, cw = sw, ch = sh;
    if (has_bbox && bbox[2] > 0u && bbox[3] > 0u) {
        const uint32_t margin = 32u;
        cx0 = (bbox[0] > margin) ? (bbox[0] - margin) : 0u;
        cy0 = (bbox[1] > margin) ? (bbox[1] - margin) : 0u;
        const uint32_t cx1 = std::min(sw, bbox[0] + bbox[2] + margin);
        const uint32_t cy1 = std::min(sh, bbox[1] + bbox[3] + margin);
        cw = std::max<uint32_t>(16u, cx1 - cx0);
        ch = std::max<uint32_t>(16u, cy1 - cy0);
        if (cx0 + cw > sw) cx0 = (sw > cw) ? (sw - cw) : 0u;
        if (cy0 + ch > sh) cy0 = (sh > ch) ? (sh - ch) : 0u;
    }

    for (uint32_t py = 0u; py < dh; ++py) {
        const uint32_t sy = cy0 + (py * ch) / dh;
        for (uint32_t px = 0u; px < dw; ++px) {
            const uint32_t sx = cx0 + (px * cw) / dw;
            const size_t si = (static_cast<size_t>(sy) * sw + sx) * 4u;
            putPx(dst, dx + px, dy + py, src[si + 0u], src[si + 1u], src[si + 2u]);
        }
    }

    if (highlight_bbox && has_bbox && bbox[2] > 0u && bbox[3] > 0u) {
        const uint32_t bx = dx + ((bbox[0] >= cx0 ? (bbox[0] - cx0) : 0u) * dw) / cw;
        const uint32_t by = dy + ((bbox[1] >= cy0 ? (bbox[1] - cy0) : 0u) * dh) / ch;
        const uint32_t bw = std::max<uint32_t>(4u, (bbox[2] * dw) / cw);
        const uint32_t bh = std::max<uint32_t>(4u, (bbox[3] * dh) / ch);
        drawRectOutline(dst, bx, by, std::min(bw, dx + dw - bx), std::min(bh, dy + dh - by), 2u, 255u, 64u, 64u);
    }
}

void drawWaveformPanel(std::vector<uint8_t>& dst,
                       uint32_t dx, uint32_t dy, uint32_t dw, uint32_t dh,
                       const std::vector<float>& pcm_lr) noexcept {
    fillRect(dst, dx, dy, dw, dh, 18u, 22u, 28u);
    const uint32_t mid_l = dy + dh / 4u;
    const uint32_t mid_r = dy + (dh * 3u) / 4u;
    fillRect(dst, dx, mid_l, dw, 1u, 60u, 70u, 85u);
    fillRect(dst, dx, mid_r, dw, 1u, 60u, 70u, 85u);
    const size_t frames = pcm_lr.size() / 2u;
    if (frames == 0u || dw == 0u) return;

    const double amp = static_cast<double>(dh) * 0.21;
    for (uint32_t px = 0u; px < dw; ++px) {
        const size_t fi = (static_cast<size_t>(px) * frames) / dw;
        const float vl = std::clamp(std::isfinite(pcm_lr[fi * 2u]) ? pcm_lr[fi * 2u] : 0.0f, -1.0f, 1.0f);
        const float vr = std::clamp(std::isfinite(pcm_lr[fi * 2u + 1u]) ? pcm_lr[fi * 2u + 1u] : 0.0f, -1.0f, 1.0f);
        const uint32_t yl = static_cast<uint32_t>(std::clamp(static_cast<double>(mid_l) - vl * amp,
                                                             static_cast<double>(dy), static_cast<double>(dy + dh - 1u)));
        const uint32_t yr = static_cast<uint32_t>(std::clamp(static_cast<double>(mid_r) - vr * amp,
                                                             static_cast<double>(dy), static_cast<double>(dy + dh - 1u)));
        const uint32_t y0l = std::min(mid_l, yl), y1l = std::max(mid_l, yl);
        for (uint32_t y = y0l; y <= y1l; ++y) putPx(dst, dx + px, y, 80u, 220u, 255u);
        const uint32_t y0r = std::min(mid_r, yr), y1r = std::max(mid_r, yr);
        for (uint32_t y = y0r; y <= y1r; ++y) putPx(dst, dx + px, y, 255u, 180u, 80u);
    }
}

std::string formatEventCaption(const ScanAnomalyEvent& ev) {
    char buf[256];
    if (ev.channel == "z_fighting") {
        std::snprintf(buf, sizeof(buf), "Z_FIGHT T=%llu E=%u/%u OSC=%u GAP=%.2fMM",
                      static_cast<unsigned long long>(ev.tick), ev.entity_id, ev.entity_b,
                      ev.osc_pixels, ev.depth_gap_mm);
    } else if (ev.channel == "skin_vertex_explosion") {
        std::snprintf(buf, sizeof(buf), "SKIN_EXPLODE T=%llu E=%u M=%u STRETCH=%.2fX D=%.2fM",
                      static_cast<unsigned long long>(ev.tick), ev.entity_id, ev.mesh_id,
                      ev.stretch_ratio, ev.delta_m);
    } else if (ev.channel == "render_nan_or_flicker") {
        std::snprintf(buf, sizeof(buf), "RENDER_ANOM T=%llu NAN=%u DLUMA=%.2f",
                      static_cast<unsigned long long>(ev.tick), ev.nan_count, ev.luma_delta);
    } else if (ev.channel == "audio_pcm_anomaly") {
        std::snprintf(buf, sizeof(buf), "AUDIO %s T=%llu SMP=%llu R=%.2f",
                      ev.sub_kind.c_str(), static_cast<unsigned long long>(ev.tick),
                      static_cast<unsigned long long>(ev.sample_index), ev.lr_corr);
    } else if (ev.channel == "ui_layout_anomaly") {
        std::snprintf(buf, sizeof(buf), "UI %s T=%llu E=%u/%u OV=%.0fPX2",
                      ev.sub_kind.c_str(), static_cast<unsigned long long>(ev.tick),
                      ev.entity_id, ev.entity_b, ev.overlap_px2);
    } else if (ev.channel == "camera_snap") {
        std::snprintf(buf, sizeof(buf), "CAM_SNAP T=%llu DEYE=%.2fM DANG=%.1f Z=%.1f",
                      static_cast<unsigned long long>(ev.tick), ev.delta_m, ev.delta_deg, ev.z_mad);
    } else {
        std::snprintf(buf, sizeof(buf), "%s T=%llu E=%u Z=%.1f D=%.2f",
                      ev.channel.c_str(), static_cast<unsigned long long>(ev.tick),
                      ev.entity_id, ev.z_mad, ev.delta_m);
    }
    return std::string(buf);
}

} // namespace

bool writeScanAnomaliesSheetPng(const std::string& out_path,
                                const ScanSummary& summary,
                                const std::vector<ScanVisualClip>& clips,
                                std::string& out_sha256,
                                std::string& out_error) {
    std::vector<uint8_t> img(static_cast<size_t>(kSheetW) * kSheetH * 3u, 14u);

    // Top banner (2048 x 48)
    fillRect(img, 0u, 0u, kSheetW, 48u, 22u, 26u, 34u);
    fillRect(img, 0u, 47u, kSheetW, 1u, 70u, 85u, 110u);
    char hdr[256];
    std::snprintf(hdr, sizeof(hdr),
                  "REIFY.SCAN/1 | PHYSICAL_ANOMALY_RADAR | VISUAL_QUALITY: NOT_MEASURED | TICKS=%llu | ANOMALIES=%zu",
                  static_cast<unsigned long long>(summary.ticks_scanned), summary.anomalies.size());
    drawText(img, 16u, 16u, 2u, hdr, 235u, 240u, 248u);

    // 2 cols x 3 rows = 6 anomaly panels (each 1024 x 368)
    constexpr uint32_t kCols   = 2u;
    constexpr uint32_t kRows   = 3u;
    constexpr uint32_t kPanelW = kSheetW / kCols;          // 1024
    constexpr uint32_t kPanelH = (kSheetH - 48u) / kRows;  // 368

    for (uint32_t idx = 0u; idx < kCols * kRows; ++idx) {
        const uint32_t px = (idx % kCols) * kPanelW;
        const uint32_t py = 48u + (idx / kCols) * kPanelH;
        fillRect(img, px + 4u, py + 4u, kPanelW - 8u, kPanelH - 8u, 20u, 23u, 30u);
        drawRectOutline(img, px + 4u, py + 4u, kPanelW - 8u, kPanelH - 8u, 1u, 52u, 60u, 76u);

        if (idx >= clips.size()) {
            char empty_lbl[64];
            std::snprintf(empty_lbl, sizeof(empty_lbl), "SLOT %u: NO ANOMALY", idx + 1u);
            drawText(img, px + 20u, py + 18u, 2u, empty_lbl, 110u, 120u, 138u);
            continue;
        }

        const ScanVisualClip& cl = clips[idx];
        drawText(img, px + 14u, py + 12u, 2u, formatEventCaption(cl.event), 255u, 215u, 96u);

        const uint32_t body_y = py + 36u;
        const uint32_t body_h = kPanelH - 48u; // 320
        if (cl.is_audio_waveform) {
            drawWaveformPanel(img, px + 14u, body_y, kPanelW - 28u, body_h, cl.pcm_window_lr);
            drawText(img, px + 24u, body_y + 8u, 2u, "L/R PCM WAVEFORM", 180u, 230u, 255u);
        } else {
            const uint32_t sub_w = (kPanelW - 36u) / 3u; // 329
            const uint32_t xs[3] = {px + 12u, px + 18u + sub_w, px + 24u + 2u * sub_w};
            const char* tags[3]  = {"T-1", "T (ANOMALY)", "T+1"};
            const std::vector<uint8_t>* bufs[3] = {&cl.rgba_prev, &cl.rgba_curr, &cl.rgba_next};
            for (int k = 0; k < 3; ++k) {
                blitCropRgba(img, xs[k], body_y, sub_w, body_h,
                             *bufs[k], cl.width, cl.height,
                             cl.event.has_bbox, cl.event.pixel_bbox, k == 1);
                drawRectOutline(img, xs[k], body_y, sub_w, body_h, 1u,
                                k == 1 ? 255u : 80u, k == 1 ? 72u : 90u, k == 1 ? 72u : 110u);
                const uint32_t pill_w = static_cast<uint32_t>(std::strlen(tags[k])) * 12u + 10u;
                fillRect(img, xs[k] + 2u, body_y + 2u, std::min(pill_w, sub_w - 4u), 20u, 14u, 16u, 22u);
                drawText(img, xs[k] + 6u, body_y + 6u, 2u, tags[k],
                         k == 1 ? 255u : 235u, k == 1 ? 130u : 242u, k == 1 ? 130u : 255u);
            }
        }
    }

    try {
        std::filesystem::path p(out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        writePngRgb24(out_path, kSheetW, kSheetH, img.data());
        out_sha256 = Sha256::fileHex(out_path);
        return true;
    } catch (const std::exception& ex) {
        out_error = ex.what();
        return false;
    }
}

} // namespace ae::verify
