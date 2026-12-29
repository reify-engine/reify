// ae/ui/ui_qa.cpp — Deterministic CPU Reference Rasterizer, Self-Contained PNG Encoder & Objective UI QA
// Zero external dependencies, zero <cmath>, zero libm transcendentals.

#include "ae/ui/ui_qa.hpp"
#include "ae/ui/det_util.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <vector>

namespace ae::ui {

// =========================================================================
// 1. Exact WCAG 2.1 sRGB-to-Linear LUT (256 entries, zero std::pow)
// =========================================================================
const float kSrgbToLinearLut256[256] = {
    0.000000000f, 0.000303527f, 0.000607054f, 0.000910581f, 0.001214108f, 0.001517635f, 0.001821162f, 0.002124689f,
    0.002428216f, 0.002731743f, 0.003035270f, 0.003346536f, 0.003676507f, 0.004024717f, 0.004391442f, 0.004776953f,
    0.005181517f, 0.005605392f, 0.006048833f, 0.006512091f, 0.006995410f, 0.007499032f, 0.008023193f, 0.008568126f,
    0.009134059f, 0.009721217f, 0.010329823f, 0.010960094f, 0.011612245f, 0.012286488f, 0.012983032f, 0.013702083f,
    0.014443844f, 0.015208514f, 0.015996293f, 0.016807376f, 0.017641954f, 0.018500220f, 0.019382361f, 0.020288563f,
    0.021219010f, 0.022173885f, 0.023153366f, 0.024157632f, 0.025186860f, 0.026241222f, 0.027320892f, 0.028426040f,
    0.029556834f, 0.030713444f, 0.031896033f, 0.033104767f, 0.034339807f, 0.035601315f, 0.036889450f, 0.038204372f,
    0.039546235f, 0.040915197f, 0.042311411f, 0.043735029f, 0.045186204f, 0.046665086f, 0.048171824f, 0.049706566f,
    0.051269458f, 0.052860647f, 0.054480276f, 0.056128490f, 0.057805430f, 0.059511238f, 0.061246054f, 0.063010018f,
    0.064803267f, 0.066625939f, 0.068478170f, 0.070360096f, 0.072271851f, 0.074213568f, 0.076185381f, 0.078187422f,
    0.080219820f, 0.082282707f, 0.084376212f, 0.086500462f, 0.088655586f, 0.090841711f, 0.093058963f, 0.095307467f,
    0.097587347f, 0.099898728f, 0.102241733f, 0.104616484f, 0.107023103f, 0.109461711f, 0.111932428f, 0.114435374f,
    0.116970668f, 0.119538428f, 0.122138772f, 0.124771818f, 0.127437680f, 0.130136477f, 0.132868322f, 0.135633330f,
    0.138431615f, 0.141263291f, 0.144128471f, 0.147027266f, 0.149959790f, 0.152926152f, 0.155926464f, 0.158960835f,
    0.162029376f, 0.165132195f, 0.168269400f, 0.171441101f, 0.174647404f, 0.177888416f, 0.181164244f, 0.184474995f,
    0.187820772f, 0.191201683f, 0.194617830f, 0.198069320f, 0.201556254f, 0.205078736f, 0.208636870f, 0.212230757f,
    0.215860500f, 0.219526200f, 0.223227957f, 0.226965874f, 0.230740049f, 0.234550582f, 0.238397574f, 0.242281122f,
    0.246201327f, 0.250158285f, 0.254152094f, 0.258182853f, 0.262250658f, 0.266355605f, 0.270497791f, 0.274677312f,
    0.278894263f, 0.283148740f, 0.287440838f, 0.291770650f, 0.296138271f, 0.300543794f, 0.304987314f, 0.309468923f,
    0.313988713f, 0.318546778f, 0.323143209f, 0.327778098f, 0.332451536f, 0.337163615f, 0.341914425f, 0.346704056f,
    0.351532600f, 0.356400144f, 0.361306780f, 0.366252596f, 0.371237680f, 0.376262123f, 0.381326011f, 0.386429434f,
    0.391572478f, 0.396755231f, 0.401977780f, 0.407240212f, 0.412542613f, 0.417885071f, 0.423267670f, 0.428690497f,
    0.434153636f, 0.439657174f, 0.445201195f, 0.450785783f, 0.456411023f, 0.462077000f, 0.467783796f, 0.473531496f,
    0.479320183f, 0.485149940f, 0.491020850f, 0.496932995f, 0.502886458f, 0.508881321f, 0.514917665f, 0.520995573f,
    0.527115126f, 0.533276404f, 0.539479489f, 0.545724461f, 0.552011402f, 0.558340390f, 0.564711506f, 0.571124829f,
    0.577580440f, 0.584078418f, 0.590618841f, 0.597201788f, 0.603827339f, 0.610495571f, 0.617206562f, 0.623960392f,
    0.630757136f, 0.637596874f, 0.644479682f, 0.651405637f, 0.658374817f, 0.665387298f, 0.672443157f, 0.679542470f,
    0.686685312f, 0.693871761f, 0.701101892f, 0.708375780f, 0.715693501f, 0.723055129f, 0.730460740f, 0.737910409f,
    0.745404210f, 0.752942217f, 0.760524505f, 0.768151147f, 0.775822218f, 0.783537792f, 0.791297940f, 0.799102738f,
    0.806952258f, 0.814846572f, 0.822785754f, 0.830769877f, 0.838799012f, 0.846873232f, 0.854992608f, 0.863157213f,
    0.871367119f, 0.879622397f, 0.887923118f, 0.896269353f, 0.904661174f, 0.913098652f, 0.921581856f, 0.930110858f,
    0.938685728f, 0.947306537f, 0.955973353f, 0.964686248f, 0.973445290f, 0.982250550f, 0.991102097f, 1.000000000f
};

// =========================================================================
// 2. CpuImage
// =========================================================================
void CpuImage::allocate(uint32_t w, uint32_t h, uint32_t clear_rgba8) {
    width = w;
    height = h;
    rgba8.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    const uint8_t r = rgba8_r(clear_rgba8);
    const uint8_t g = rgba8_g(clear_rgba8);
    const uint8_t b = rgba8_b(clear_rgba8);
    const uint8_t a = rgba8_a(clear_rgba8);
    for (size_t i = 0u; i < rgba8.size(); i += 4u) {
        rgba8[i + 0u] = r;
        rgba8[i + 1u] = g;
        rgba8[i + 2u] = b;
        rgba8[i + 3u] = a;
    }
}

std::string CpuImage::compute_sha256() const noexcept {
    Sha256 h;
    h.update_u32_le(width);
    h.update_u32_le(height);
    if (!rgba8.empty()) {
        h.update(rgba8.data(), rgba8.size());
    }
    return h.final_hex();
}

// =========================================================================
// 3. Deterministic CPU Software Reference Rasterizer
// =========================================================================
namespace {

inline void blend_pixel(uint8_t* dst, uint8_t sr, uint8_t sg, uint8_t sb, uint8_t sa) noexcept {
    if (sa == 0u) return;
    if (sa == 255u) {
        dst[0] = sr; dst[1] = sg; dst[2] = sb; dst[3] = 255u;
        return;
    }
    const uint32_t a = sa;
    const uint32_t inv_a = 255u - a;
    dst[0] = static_cast<uint8_t>((sr * a + dst[0] * inv_a + 127u) / 255u);
    dst[1] = static_cast<uint8_t>((sg * a + dst[1] * inv_a + 127u) / 255u);
    dst[2] = static_cast<uint8_t>((sb * a + dst[2] * inv_a + 127u) / 255u);
    const uint32_t out_a = a + (dst[3] * inv_a + 127u) / 255u;
    dst[3] = static_cast<uint8_t>(out_a > 255u ? 255u : out_a);
}

// Signed distance to axis-aligned rounded box centered at (cx, cy) with half-extents (hx, hy) and radius r
inline float sd_rounded_box(float px, float py, float cx, float cy, float hx, float hy, float r) noexcept {
    const float qx = det_abs(px - cx) - (hx - r);
    const float qy = det_abs(py - cy) - (hy - r);
    const float ox = det_max(qx, 0.0f);
    const float oy = det_max(qy, 0.0f);
    const float outside = det_sqrt(ox * ox + oy * oy);
    const float inside  = det_min(det_max(qx, qy), 0.0f);
    return outside + inside - r;
}

static void rasterize_rect(const AeUiDrawCmd& cmd, CpuImage& fb) noexcept {
    const AeUiRect vp{0.0f, 0.0f, static_cast<float>(fb.width), static_cast<float>(fb.height)};
    const AeUiRect vis = AeUiRect::intersect(AeUiRect::intersect(cmd.rect, cmd.clip_rect), vp);
    if (vis.empty()) return;

    const int32_t x0 = static_cast<int32_t>(det_floor(vis.x));
    const int32_t y0 = static_cast<int32_t>(det_floor(vis.y));
    const int32_t x1 = static_cast<int32_t>(det_ceil(vis.right()));
    const int32_t y1 = static_cast<int32_t>(det_ceil(vis.bottom()));

    const float cx = cmd.rect.x + cmd.rect.w * 0.5f;
    const float cy = cmd.rect.y + cmd.rect.h * 0.5f;
    const float hx = cmd.rect.w * 0.5f;
    const float hy = cmd.rect.h * 0.5f;
    const float rad = det_clamp(cmd.corner_radius_px, 0.0f, det_min(hx, hy));
    const float bw  = det_max(0.0f, cmd.border_width_px);

    const uint8_t fr = rgba8_r(cmd.color_rgba8), fg = rgba8_g(cmd.color_rgba8),
                  fb_c = rgba8_b(cmd.color_rgba8), fa = rgba8_a(cmd.color_rgba8);
    const uint8_t br = rgba8_r(cmd.border_rgba8), bg = rgba8_g(cmd.border_rgba8),
                  bb = rgba8_b(cmd.border_rgba8), ba = rgba8_a(cmd.border_rgba8);

    const bool has_fill   = (fa > 0u);
    const bool has_border = (ba > 0u && bw > 0.0f);
    if (!has_fill && !has_border) return;

    for (int32_t y = y0; y < y1; ++y) {
        if (y < 0 || y >= static_cast<int32_t>(fb.height)) continue;
        const float py = static_cast<float>(y) + 0.5f;
        uint8_t* row = fb.rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(fb.width) * 4u;
        for (int32_t x = x0; x < x1; ++x) {
            if (x < 0 || x >= static_cast<int32_t>(fb.width)) continue;
            const float px = static_cast<float>(x) + 0.5f;
            const float d = sd_rounded_box(px, py, cx, cy, hx, hy, rad);
            const float outer_cov = det_clamp(0.5f - d, 0.0f, 1.0f);
            if (outer_cov <= 0.0f) continue;

            uint8_t* dst = row + static_cast<size_t>(x) * 4u;
            if (has_fill) {
                const uint8_t eff_a = static_cast<uint8_t>(det_round(static_cast<float>(fa) * outer_cov));
                blend_pixel(dst, fr, fg, fb_c, eff_a);
            }
            if (has_border) {
                const float inner_cov = det_clamp(0.5f - (d + bw), 0.0f, 1.0f);
                const float border_cov = det_clamp(outer_cov - inner_cov, 0.0f, 1.0f);
                if (border_cov > 0.0f) {
                    const uint8_t eff_a = static_cast<uint8_t>(det_round(static_cast<float>(ba) * border_cov));
                    blend_pixel(dst, br, bg, bb, eff_a);
                }
            }
        }
    }
}

static void rasterize_image(
    const AeUiDrawCmd& cmd,
    std::span<const CpuTextureEntry> textures,
    CpuImage& fb
) noexcept {
    const AeUiRect vp{0.0f, 0.0f, static_cast<float>(fb.width), static_cast<float>(fb.height)};
    const AeUiRect vis = AeUiRect::intersect(AeUiRect::intersect(cmd.rect, cmd.clip_rect), vp);
    if (vis.empty() || cmd.rect.w <= 0.0f || cmd.rect.h <= 0.0f) return;

    const CpuImage* tex = nullptr;
    for (const auto& e : textures) {
        if (e.texture_id == cmd.texture_id && e.image != nullptr && e.image->width > 0u && e.image->height > 0u) {
            tex = e.image;
            break;
        }
    }

    const int32_t x0 = static_cast<int32_t>(det_floor(vis.x));
    const int32_t y0 = static_cast<int32_t>(det_floor(vis.y));
    const int32_t x1 = static_cast<int32_t>(det_ceil(vis.right()));
    const int32_t y1 = static_cast<int32_t>(det_ceil(vis.bottom()));

    const float cx = cmd.rect.x + cmd.rect.w * 0.5f;
    const float cy = cmd.rect.y + cmd.rect.h * 0.5f;
    const float hx = cmd.rect.w * 0.5f;
    const float hy = cmd.rect.h * 0.5f;
    const float rad = det_clamp(cmd.corner_radius_px, 0.0f, det_min(hx, hy));

    const uint32_t tr = rgba8_r(cmd.color_rgba8), tg = rgba8_g(cmd.color_rgba8),
                   tb = rgba8_b(cmd.color_rgba8), ta = rgba8_a(cmd.color_rgba8);

    for (int32_t y = y0; y < y1; ++y) {
        if (y < 0 || y >= static_cast<int32_t>(fb.height)) continue;
        const float py = static_cast<float>(y) + 0.5f;
        const float v = cmd.uv_rect.y + ((py - cmd.rect.y) / cmd.rect.h) * cmd.uv_rect.h;
        uint8_t* row = fb.rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(fb.width) * 4u;

        for (int32_t x = x0; x < x1; ++x) {
            if (x < 0 || x >= static_cast<int32_t>(fb.width)) continue;
            const float px = static_cast<float>(x) + 0.5f;
            float cov = 1.0f;
            if (rad > 0.0f) {
                cov = det_clamp(0.5f - sd_rounded_box(px, py, cx, cy, hx, hy, rad), 0.0f, 1.0f);
                if (cov <= 0.0f) continue;
            }
            const float u = cmd.uv_rect.x + ((px - cmd.rect.x) / cmd.rect.w) * cmd.uv_rect.w;

            uint8_t sr = 80u, sg = 140u, sb = 210u, sa = 255u;
            if (tex != nullptr) {
                const float fx = det_clamp(u * static_cast<float>(tex->width)  - 0.5f, 0.0f, static_cast<float>(tex->width  - 1u));
                const float fy = det_clamp(v * static_cast<float>(tex->height) - 0.5f, 0.0f, static_cast<float>(tex->height - 1u));
                const uint32_t ix0 = static_cast<uint32_t>(det_floor(fx));
                const uint32_t iy0 = static_cast<uint32_t>(det_floor(fy));
                const uint32_t ix1 = (ix0 + 1u < tex->width)  ? (ix0 + 1u) : ix0;
                const uint32_t iy1 = (iy0 + 1u < tex->height) ? (iy0 + 1u) : iy0;
                const float wx = fx - static_cast<float>(ix0);
                const float wy = fy - static_cast<float>(iy0);

                const uint8_t* p00 = &tex->rgba8[(static_cast<size_t>(iy0) * tex->width + ix0) * 4u];
                const uint8_t* p10 = &tex->rgba8[(static_cast<size_t>(iy0) * tex->width + ix1) * 4u];
                const uint8_t* p01 = &tex->rgba8[(static_cast<size_t>(iy1) * tex->width + ix0) * 4u];
                const uint8_t* p11 = &tex->rgba8[(static_cast<size_t>(iy1) * tex->width + ix1) * 4u];
                auto bilerp = [&](size_t ch) -> uint8_t {
                    const float top = static_cast<float>(p00[ch]) * (1.0f - wx) + static_cast<float>(p10[ch]) * wx;
                    const float bot = static_cast<float>(p01[ch]) * (1.0f - wx) + static_cast<float>(p11[ch]) * wx;
                    return static_cast<uint8_t>(det_clamp(det_round(top * (1.0f - wy) + bot * wy), 0.0f, 255.0f));
                };
                sr = bilerp(0u); sg = bilerp(1u); sb = bilerp(2u); sa = bilerp(3u);
            } else {
                // Deterministic procedural placeholder gradient when no CPU texture was bound
                sr = static_cast<uint8_t>(det_clamp(det_round(40.0f + u * 120.0f), 0.0f, 255.0f));
                sg = static_cast<uint8_t>(det_clamp(det_round(80.0f + v * 110.0f), 0.0f, 255.0f));
                sb = static_cast<uint8_t>(det_clamp(det_round(160.0f + (1.0f - u) * 70.0f), 0.0f, 255.0f));
                sa = 255u;
            }

            const uint8_t mr = static_cast<uint8_t>((sr * tr + 127u) / 255u);
            const uint8_t mg = static_cast<uint8_t>((sg * tg + 127u) / 255u);
            const uint8_t mb = static_cast<uint8_t>((sb * tb + 127u) / 255u);
            const uint8_t ma = static_cast<uint8_t>(det_round(static_cast<float>((sa * ta + 127u) / 255u) * cov));
            blend_pixel(row + static_cast<size_t>(x) * 4u, mr, mg, mb, ma);
        }
    }
}

static void rasterize_text_glyph(const AeUiDrawCmd& cmd, const FontAtlas& atlas, CpuImage& fb) noexcept {
    if (atlas.width() == 0u || atlas.height() == 0u || cmd.rect.w <= 0.0f || cmd.rect.h <= 0.0f) return;
    const AeUiRect vp{0.0f, 0.0f, static_cast<float>(fb.width), static_cast<float>(fb.height)};
    const AeUiRect vis = AeUiRect::intersect(AeUiRect::intersect(cmd.rect, cmd.clip_rect), vp);
    if (vis.empty()) return;

    const int32_t x0 = static_cast<int32_t>(det_floor(vis.x));
    const int32_t y0 = static_cast<int32_t>(det_floor(vis.y));
    const int32_t x1 = static_cast<int32_t>(det_ceil(vis.right()));
    const int32_t y1 = static_cast<int32_t>(det_ceil(vis.bottom()));

    const auto pix = atlas.pixels();
    const uint32_t aw = atlas.width();
    const uint32_t ah = atlas.height();
    const uint32_t ch = atlas.channels();
    const bool is_msdf = (atlas.format() == AtlasFormat::MSDF_RGB8);

    const float screen_px_range = det_max(1.0f, cmd.sdf_px_range);
    const uint8_t cr = rgba8_r(cmd.color_rgba8), cg = rgba8_g(cmd.color_rgba8),
                  cb = rgba8_b(cmd.color_rgba8), ca = rgba8_a(cmd.color_rgba8);
    if (ca == 0u) return;

    const float inv_255 = 1.0f / 255.0f;

    for (int32_t y = y0; y < y1; ++y) {
        if (y < 0 || y >= static_cast<int32_t>(fb.height)) continue;
        const float py = static_cast<float>(y) + 0.5f;
        const float v = cmd.uv_rect.y + ((py - cmd.rect.y) / cmd.rect.h) * cmd.uv_rect.h;
        const float fy = det_clamp(v * static_cast<float>(ah) - 0.5f, 0.0f, static_cast<float>(ah - 1u));
        const uint32_t iy0 = static_cast<uint32_t>(det_floor(fy));
        const uint32_t iy1 = (iy0 + 1u < ah) ? (iy0 + 1u) : iy0;
        const float wy = fy - static_cast<float>(iy0);

        uint8_t* row = fb.rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(fb.width) * 4u;

        for (int32_t x = x0; x < x1; ++x) {
            if (x < 0 || x >= static_cast<int32_t>(fb.width)) continue;
            const float px = static_cast<float>(x) + 0.5f;
            const float u = cmd.uv_rect.x + ((px - cmd.rect.x) / cmd.rect.w) * cmd.uv_rect.w;
            const float fx = det_clamp(u * static_cast<float>(aw) - 0.5f, 0.0f, static_cast<float>(aw - 1u));
            const uint32_t ix0 = static_cast<uint32_t>(det_floor(fx));
            const uint32_t ix1 = (ix0 + 1u < aw) ? (ix0 + 1u) : ix0;
            const float wx = fx - static_cast<float>(ix0);

            const size_t o00 = (static_cast<size_t>(iy0) * aw + ix0) * ch;
            const size_t o10 = (static_cast<size_t>(iy0) * aw + ix1) * ch;
            const size_t o01 = (static_cast<size_t>(iy1) * aw + ix0) * ch;
            const size_t o11 = (static_cast<size_t>(iy1) * aw + ix1) * ch;

            auto sample_ch = [&](size_t c) -> float {
                const float t = static_cast<float>(pix[o00 + c]) * (1.0f - wx) + static_cast<float>(pix[o10 + c]) * wx;
                const float b = static_cast<float>(pix[o01 + c]) * (1.0f - wx) + static_cast<float>(pix[o11 + c]) * wx;
                return (t * (1.0f - wy) + b * wy) * inv_255;
            };

            float sd_norm = 0.0f;
            if (is_msdf) {
                sd_norm = det_median3(sample_ch(0u), sample_ch(1u), sample_ch(2u));
            } else {
                sd_norm = sample_ch(0u);
            }

            // Convert normalized [0, 1] distance (0.5 = edge, full range = 2 * sdf_px_range) to screen pixels
            const float screen_px_dist = (sd_norm - 0.5f) * (2.0f * screen_px_range);
            const float cov = det_clamp(screen_px_dist + 0.5f, 0.0f, 1.0f);
            if (cov <= 0.0f) continue;

            const uint8_t eff_a = static_cast<uint8_t>(det_round(static_cast<float>(ca) * cov));
            blend_pixel(row + static_cast<size_t>(x) * 4u, cr, cg, cb, eff_a);
        }
    }
}

} // namespace

void rasterize_draw_list(
    const AeUiDrawList&              draw_list,
    const FontAtlas&                 atlas,
    CpuImage&                        out_framebuffer,
    uint32_t                         clear_rgba8,
    std::span<const CpuTextureEntry> textures
) {
    out_framebuffer.allocate(draw_list.viewport_w_px, draw_list.viewport_h_px, clear_rgba8);
    for (const auto& cmd : draw_list.commands) {
        if (cmd.kind == AE_UI_DRAW_RECT) {
            rasterize_rect(cmd, out_framebuffer);
        } else if (cmd.kind == AE_UI_DRAW_IMAGE) {
            rasterize_image(cmd, textures, out_framebuffer);
        } else if (cmd.kind == AE_UI_DRAW_TEXT_GLYPH) {
            rasterize_text_glyph(cmd, atlas, out_framebuffer);
        }
    }
}

// =========================================================================
// 4. Self-Contained Deterministic PNG Encoder (Sub Filter + Fixed-Huffman LZ77 DEFLATE)
// =========================================================================
namespace {

static uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = ((c & 1u) != 0u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0u; i < len; ++i) {
        crc = kTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return ~crc;
}

static uint32_t adler32_calc(const uint8_t* data, size_t len) noexcept {
    uint32_t s1 = 1u, s2 = 0u;
    constexpr uint32_t kMod = 65521u;
    size_t i = 0u;
    while (i < len) {
        const size_t chunk = (len - i < 5552u) ? (len - i) : 5552u;
        for (size_t k = 0u; k < chunk; ++k) {
            s1 += data[i + k];
            s2 += s1;
        }
        s1 %= kMod;
        s2 %= kMod;
        i += chunk;
    }
    return (s2 << 16u) | s1;
}

static void push_u32_be(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u)  & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

static void push_png_chunk(std::vector<uint8_t>& out, const char tag[4], const uint8_t* payload, size_t len) {
    push_u32_be(out, static_cast<uint32_t>(len));
    const size_t tag_pos = out.size();
    out.push_back(static_cast<uint8_t>(tag[0]));
    out.push_back(static_cast<uint8_t>(tag[1]));
    out.push_back(static_cast<uint8_t>(tag[2]));
    out.push_back(static_cast<uint8_t>(tag[3]));
    if (len > 0u) {
        out.insert(out.end(), payload, payload + len);
    }
    const uint32_t crc = crc32_update(0u, out.data() + tag_pos, 4u + len);
    push_u32_be(out, crc);
}

struct BitWriter {
    std::vector<uint8_t> bytes;
    uint32_t buf = 0u;
    uint32_t nbits = 0u;

    void put_bits(uint32_t val, uint32_t count) {
        buf |= (val << nbits);
        nbits += count;
        while (nbits >= 8u) {
            bytes.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf >>= 8u;
            nbits -= 8u;
        }
    }

    void put_bits_rev(uint32_t code, uint32_t count) {
        uint32_t rev = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            rev = (rev << 1u) | ((code >> i) & 1u);
        }
        put_bits(rev, count);
    }

    void emit_fixed_litlen(uint32_t sym) {
        if (sym <= 143u) {
            put_bits_rev(0x30u + sym, 8u);
        } else if (sym <= 255u) {
            put_bits_rev(0x190u + (sym - 144u), 9u);
        } else if (sym <= 279u) {
            put_bits_rev(sym - 256u, 7u);
        } else {
            put_bits_rev(0xC0u + (sym - 280u), 8u);
        }
    }

    void flush_zero() {
        if (nbits > 0u) {
            bytes.push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf = 0u;
            nbits = 0u;
        }
    }
};

// RFC 1951 Fixed-Huffman DEFLATE with deterministic hash-chain LZ77 (fast & compact on UI frames)
static std::vector<uint8_t> zlib_deflate_fixed(const uint8_t* src, size_t len) {
    static constexpr uint16_t kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr uint16_t kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };

    BitWriter bw;
    bw.bytes.reserve(len / 4u + 64u);
    // Zlib header: CMF=0x78 (32K deflate), FLG=0x01 (check bits valid, no dict)
    bw.bytes.push_back(0x78u);
    bw.bytes.push_back(0x01u);

    // Final block (BFINAL=1), Fixed Huffman (BTYPE=01)
    bw.put_bits(1u, 1u);
    bw.put_bits(1u, 2u);

    constexpr size_t kHashSize = 32768u;
    std::vector<int32_t> head(kHashSize, -1);

    auto hash3 = [&](size_t pos) -> size_t {
        const uint32_t v = (static_cast<uint32_t>(src[pos]) << 16u)
                         | (static_cast<uint32_t>(src[pos + 1u]) << 8u)
                         |  static_cast<uint32_t>(src[pos + 2u]);
        return static_cast<size_t>((v * 2654435761u) >> 17u) & (kHashSize - 1u);
    };

    size_t i = 0u;
    while (i < len) {
        size_t best_len  = 0u;
        size_t best_dist = 0u;

        if (i + 3u <= len) {
            const size_t h = hash3(i);
            const int32_t prev = head[h];
            head[h] = static_cast<int32_t>(i);

            if (prev >= 0) {
                const size_t dist = i - static_cast<size_t>(prev);
                if (dist >= 1u && dist <= 32768u) {
                    const size_t max_l = (len - i < 258u) ? (len - i) : 258u;
                    size_t ml = 0u;
                    while (ml < max_l && src[static_cast<size_t>(prev) + ml] == src[i + ml]) {
                        ++ml;
                    }
                    if (ml >= 3u) {
                        best_len  = ml;
                        best_dist = dist;
                    }
                }
            }
        }

        if (best_len >= 3u) {
            // Encode length symbol
            uint32_t li = 0u;
            while (li + 1u < 29u && best_len >= kLenBase[li + 1u]) ++li;
            bw.emit_fixed_litlen(257u + li);
            if (kLenExtra[li] > 0u) {
                bw.put_bits(static_cast<uint32_t>(best_len - kLenBase[li]), kLenExtra[li]);
            }
            // Encode distance symbol
            uint32_t di = 0u;
            while (di + 1u < 30u && best_dist >= kDistBase[di + 1u]) ++di;
            bw.put_bits_rev(di, 5u);
            if (kDistExtra[di] > 0u) {
                bw.put_bits(static_cast<uint32_t>(best_dist - kDistBase[di]), kDistExtra[di]);
            }
            // Update hash for skipped positions (limited to keep fast)
            const size_t end_i = i + best_len;
            for (size_t k = i + 1u; k < end_i && k + 3u <= len && k < i + 8u; ++k) {
                head[hash3(k)] = static_cast<int32_t>(k);
            }
            i = end_i;
        } else {
            bw.emit_fixed_litlen(src[i]);
            ++i;
        }
    }

    bw.emit_fixed_litlen(256u); // End of block
    bw.flush_zero();

    const uint32_t adler = adler32_calc(src, len);
    push_u32_be(bw.bytes, adler);
    return bw.bytes;
}

} // namespace

std::vector<uint8_t> encode_png_rgba8(const CpuImage& image) {
    std::vector<uint8_t> out;
    if (image.width == 0u || image.height == 0u ||
        image.rgba8.size() != static_cast<size_t>(image.width) * static_cast<size_t>(image.height) * 4u) {
        return out;
    }

    // PNG signature
    constexpr uint8_t kSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
    out.insert(out.end(), kSig, kSig + 8u);

    // IHDR chunk
    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    push_u32_be(ihdr, image.width);
    push_u32_be(ihdr, image.height);
    ihdr.push_back(8u); // Bit depth 8
    ihdr.push_back(6u); // Color type 6 (RGBA)
    ihdr.push_back(0u); // Compression deflate
    ihdr.push_back(0u); // Filter method 0
    ihdr.push_back(0u); // Non-interlaced
    push_png_chunk(out, "IHDR", ihdr.data(), ihdr.size());

    // Prepare Sub-filtered scanlines (filter byte = 1, bpp = 4)
    const size_t stride = static_cast<size_t>(image.width) * 4u;
    std::vector<uint8_t> raw(static_cast<size_t>(image.height) * (stride + 1u));
    for (uint32_t y = 0u; y < image.height; ++y) {
        const uint8_t* src_row = image.rgba8.data() + static_cast<size_t>(y) * stride;
        uint8_t* dst_row = raw.data() + static_cast<size_t>(y) * (stride + 1u);
        dst_row[0] = 1u; // Sub filter
        for (size_t x = 0u; x < stride; ++x) {
            const uint8_t left = (x >= 4u) ? src_row[x - 4u] : 0u;
            dst_row[1u + x] = static_cast<uint8_t>(src_row[x] - left);
        }
    }

    const std::vector<uint8_t> idat = zlib_deflate_fixed(raw.data(), raw.size());
    push_png_chunk(out, "IDAT", idat.data(), idat.size());
    push_png_chunk(out, "IEND", nullptr, 0u);
    return out;
}

bool write_png_rgba8_file(const std::string& path, const CpuImage& image, std::string* out_sha256) {
    const std::vector<uint8_t> png = encode_png_rgba8(image);
    if (png.empty()) return false;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!ofs.good()) return false;
    if (out_sha256 != nullptr) {
        *out_sha256 = sha256_hex(png.data(), png.size());
    }
    return true;
}

// =========================================================================
// 5. Objective UI QA Metrics Evaluator
// =========================================================================
UiQaReport evaluate_ui_qa(
    const LayoutResult& layout,
    const CpuImage*     framebuffer,
    float               safe_margin_px
) {
    UiQaReport rep{};
    rep.total_draw_cmds     = static_cast<uint32_t>(layout.draw_list.commands.size());
    rep.missing_glyph_count = layout.draw_list.missing_glyph_count;
    rep.draw_list_sha256    = layout.draw_list.compute_sha256();
    if (framebuffer != nullptr) {
        rep.framebuffer_sha256 = framebuffer->compute_sha256();
    }

    const AeUiRect safe_vp{
        safe_margin_px,
        safe_margin_px,
        det_max(0.0f, static_cast<float>(layout.viewport_w_px) - 2.0f * safe_margin_px),
        det_max(0.0f, static_cast<float>(layout.viewport_h_px) - 2.0f * safe_margin_px)
    };

    // Helper: check if `a` is an ancestor of `b` or both share a STACK parent
    auto is_ancestor = [&](uint32_t anc_id, uint32_t desc_id) -> bool {
        uint32_t cur = desc_id;
        for (int guard = 0; guard < 64 && cur != kInvalidNodeId; ++guard) {
            const LayoutNodeResult* n = layout.find_node(cur);
            if (!n) return false;
            if (n->parent_id == anc_id) return true;
            cur = n->parent_id;
        }
        return false;
    };

    auto shares_stack_parent = [&](const LayoutNodeResult& a, const LayoutNodeResult& b) -> bool {
        if (a.parent_id == kInvalidNodeId || a.parent_id != b.parent_id) return false;
        const LayoutNodeResult* p = layout.find_node(a.parent_id);
        return p != nullptr && p->dir == LayoutDir::STACK;
    };

    // 1. Viewport safe-area overflow + WCAG contrast per text node
    for (const auto& n : layout.nodes) {
        if (!n.visible || n.rect_px.empty()) continue;

        // Check viewport safe-area bounds (skip clipped descendants inside a scroll/clip panel whose clip is inside safe_vp)
        const AeUiRect effective_box = AeUiRect::intersect(n.rect_px, n.clip_rect_px);
        if (!effective_box.empty()) {
            constexpr float kEps = 0.5f;
            if (effective_box.x < safe_vp.x - kEps ||
                effective_box.y < safe_vp.y - kEps ||
                effective_box.right() > safe_vp.right() + kEps ||
                effective_box.bottom() > safe_vp.bottom() + kEps) {
                ++rep.viewport_overflow_node_count;
            }
        }

        if (n.has_text) {
            ++rep.total_text_nodes;
            const uint32_t fg_eff = rgba8_blend_over(n.effective_bg_rgba8, n.text_rgba8);
            const float ratio = wcag_contrast_ratio(fg_eff, n.effective_bg_rgba8);
            if (ratio < rep.min_wcag_contrast) {
                rep.min_wcag_contrast      = ratio;
                rep.worst_contrast_node_id = n.node_id;
            }
        }
    }

    // 2. Unintended overlaps among visible non-ancestor sibling/leaf widgets (excluding explicit STACK layers)
    const size_t nn = layout.nodes.size();
    for (size_t i = 0u; i < nn; ++i) {
        const auto& a = layout.nodes[i];
        if (!a.visible || a.rect_px.empty()) continue;
        const AeUiRect ab = AeUiRect::intersect(a.rect_px, a.clip_rect_px);
        if (ab.empty()) continue;

        for (size_t j = i + 1u; j < nn; ++j) {
            const auto& b = layout.nodes[j];
            if (!b.visible || b.rect_px.empty()) continue;
            if (a.z_order != b.z_order) continue; // Different explicit z-layers (e.g., overlay/modal)
            if (is_ancestor(a.node_id, b.node_id) || is_ancestor(b.node_id, a.node_id)) continue;
            if (shares_stack_parent(a, b)) continue;

            const AeUiRect bb = AeUiRect::intersect(b.rect_px, b.clip_rect_px);
            if (bb.empty()) continue;

            const AeUiRect ov = AeUiRect::intersect(ab, bb);
            if (ov.w > 0.5f && ov.h > 0.5f) {
                ++rep.unintended_overlap_count;
            }
        }
    }

    // 3. Clipped glyph count: glyph quad extending outside its scissor clip_rect or viewport safe area
    for (const auto& cmd : layout.draw_list.commands) {
        if (cmd.kind != AE_UI_DRAW_TEXT_GLYPH) continue;
        constexpr float kEps = 1.0f;
        const bool out_of_clip =
            (cmd.rect.x < cmd.clip_rect.x - kEps) ||
            (cmd.rect.y < cmd.clip_rect.y - kEps) ||
            (cmd.rect.right()  > cmd.clip_rect.right()  + kEps) ||
            (cmd.rect.bottom() > cmd.clip_rect.bottom() + kEps);
        const bool out_of_safe =
            (cmd.rect.x < safe_vp.x - kEps) ||
            (cmd.rect.y < safe_vp.y - kEps) ||
            (cmd.rect.right()  > safe_vp.right()  + kEps) ||
            (cmd.rect.bottom() > safe_vp.bottom() + kEps);
        if (out_of_clip || out_of_safe) {
            ++rep.clipped_glyph_count;
        }
    }

    return rep;
}

} // namespace ae::ui
