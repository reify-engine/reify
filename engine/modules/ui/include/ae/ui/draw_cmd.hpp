#pragma once
// ae/ui/draw_cmd.hpp — Explicit POD 2D UI Draw Command Contract (1:1 ABI v3 build_frame mappable)
// Zero implicit compiler padding (-Wpadded clean), deterministic z_order sorting & SHA-256 hashing.

#include "ae/ui/det_util.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ui {

struct AeUiRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;

    [[nodiscard]] constexpr float right() const noexcept { return x + w; }
    [[nodiscard]] constexpr float bottom() const noexcept { return y + h; }
    [[nodiscard]] constexpr bool empty() const noexcept { return w <= 0.0f || h <= 0.0f; }

    [[nodiscard]] constexpr bool contains(float px, float py) const noexcept {
        return !empty() && px >= x && px < (x + w) && py >= y && py < (y + h);
    }

    [[nodiscard]] static constexpr AeUiRect intersect(const AeUiRect& a, const AeUiRect& b) noexcept {
        const float x0 = det_max(a.x, b.x);
        const float y0 = det_max(a.y, b.y);
        const float x1 = det_min(a.x + a.w, b.x + b.w);
        const float y1 = det_min(a.y + a.h, b.y + b.h);
        if (x1 <= x0 || y1 <= y0) {
            return {x0, y0, 0.0f, 0.0f};
        }
        return {x0, y0, x1 - x0, y1 - y0};
    }
};
static_assert(sizeof(AeUiRect) == 16u, "AeUiRect must be 16 bytes");

enum AeUiDrawCmdKind : uint32_t {
    AE_UI_DRAW_RECT       = 0u,
    AE_UI_DRAW_IMAGE      = 1u,
    AE_UI_DRAW_TEXT_GLYPH = 2u
};

inline constexpr uint32_t AE_UI_CMD_FLAG_NONE          = 0u;
inline constexpr uint32_t AE_UI_CMD_FLAG_SDF_R8        = 1u << 0u;
inline constexpr uint32_t AE_UI_CMD_FLAG_MSDF_RGB8     = 1u << 1u;
inline constexpr uint32_t AE_UI_CMD_FLAG_MISSING_GLYPH = 1u << 2u;
inline constexpr uint32_t AE_UI_CMD_FLAG_CLIPPED       = 1u << 3u;

// 96-byte align(16) POD draw command — maps 1:1 to ABI v3 push_2d_rect / push_2d_image / push_2d_text_utf8.
// Color fields (`color_rgba8`, `border_rgba8`) use `ae::ui::rgba8_pack(r,g,b,a)` little-endian memory-order
// RGBA (`0xAABBGGRR`: R=[7:0], G=[15:8], B=[23:16], A=[31:24]). To copy into ABI v2/v3 `AeHudSlotV2`
// (which uses packed `0xRRGGBBAA` for WCAG checks), convert with `ae::ui::rgba8_to_hud_argb8888()`
// (or `ae_hud_rgba_to_argb()` in `ae/abi_v2.h`).
struct alignas(16) AeUiDrawCmd {
    uint32_t kind             = AE_UI_DRAW_RECT;
    uint32_t node_id          = 0u;
    int32_t  z_order          = 0;
    uint32_t flags            = AE_UI_CMD_FLAG_NONE;
    AeUiRect rect             = {};
    AeUiRect clip_rect        = {};
    AeUiRect uv_rect          = {};
    uint32_t color_rgba8      = 0xFFFFFFFFu;
    uint32_t border_rgba8     = 0u;
    float    border_width_px  = 0.0f;
    float    corner_radius_px = 0.0f;
    uint32_t texture_id       = 0u;
    uint32_t codepoint        = 0u;
    float    sdf_px_range     = 4.0f;
    uint32_t submission_order = 0u;
};

static_assert(sizeof(AeUiDrawCmd) == 96u, "AeUiDrawCmd must be 96 bytes");
static_assert(alignof(AeUiDrawCmd) == 16u, "AeUiDrawCmd align must be 16");
static_assert(offsetof(AeUiDrawCmd, kind) == 0u);
static_assert(offsetof(AeUiDrawCmd, rect) == 16u);
static_assert(offsetof(AeUiDrawCmd, clip_rect) == 32u);
static_assert(offsetof(AeUiDrawCmd, uv_rect) == 48u);
static_assert(offsetof(AeUiDrawCmd, color_rgba8) == 64u);
static_assert(offsetof(AeUiDrawCmd, texture_id) == 80u);
static_assert(offsetof(AeUiDrawCmd, submission_order) == 92u);

class FontAtlas;

// Deterministic 2D draw command recorder (ABI v3 compatible surface).
struct AeUiDrawList {
    uint32_t viewport_w_px = 0u;
    uint32_t viewport_h_px = 0u;
    float    dpi_scale     = 1.0f;
    std::vector<AeUiDrawCmd> commands;
    uint32_t missing_glyph_count = 0u;

    void clear(uint32_t vp_w = 0u, uint32_t vp_h = 0u, float dpi = 1.0f) noexcept {
        viewport_w_px = vp_w;
        viewport_h_px = vp_h;
        dpi_scale = dpi;
        commands.clear();
        missing_glyph_count = 0u;
    }

    void push_2d_rect(
        uint32_t node_id,
        int32_t  z_order,
        AeUiRect rect,
        AeUiRect clip_rect,
        uint32_t fill_rgba8,
        uint32_t border_rgba8 = 0u,
        float    border_width_px = 0.0f,
        float    corner_radius_px = 0.0f
    ) {
        AeUiDrawCmd cmd{};
        cmd.kind             = AE_UI_DRAW_RECT;
        cmd.node_id          = node_id;
        cmd.z_order          = z_order;
        cmd.flags            = AE_UI_CMD_FLAG_NONE;
        cmd.rect             = rect;
        cmd.clip_rect        = clip_rect;
        cmd.color_rgba8      = fill_rgba8;
        cmd.border_rgba8     = border_rgba8;
        cmd.border_width_px  = border_width_px;
        cmd.corner_radius_px = corner_radius_px;
        cmd.submission_order = static_cast<uint32_t>(commands.size());
        commands.push_back(cmd);
    }

    void push_2d_image(
        uint32_t node_id,
        int32_t  z_order,
        AeUiRect rect,
        AeUiRect clip_rect,
        uint32_t texture_id,
        AeUiRect uv_rect = {0.0f, 0.0f, 1.0f, 1.0f},
        uint32_t tint_rgba8 = 0xFFFFFFFFu,
        float    corner_radius_px = 0.0f
    ) {
        AeUiDrawCmd cmd{};
        cmd.kind             = AE_UI_DRAW_IMAGE;
        cmd.node_id          = node_id;
        cmd.z_order          = z_order;
        cmd.flags            = AE_UI_CMD_FLAG_NONE;
        cmd.rect             = rect;
        cmd.clip_rect        = clip_rect;
        cmd.uv_rect          = uv_rect;
        cmd.color_rgba8      = tint_rgba8;
        cmd.corner_radius_px = corner_radius_px;
        cmd.texture_id       = texture_id;
        cmd.submission_order = static_cast<uint32_t>(commands.size());
        commands.push_back(cmd);
    }

    // Defined in layout.cpp (uses FontAtlas metrics & UTF-8 decoder to emit TEXT_GLYPH quads).
    uint32_t push_2d_text_utf8(
        const FontAtlas& atlas,
        uint32_t         node_id,
        int32_t          z_order,
        float            origin_x_px,
        float            baseline_y_px,
        float            font_size_px,
        AeUiRect         clip_rect,
        uint32_t         color_rgba8,
        std::string_view text_utf8
    );

    // Deterministic stable sort by (z_order, submission_order).
    void sort_deterministic() noexcept;

    // Canonical little-endian SHA-256 over viewport header + all AeUiDrawCmd fields.
    [[nodiscard]] std::string compute_sha256() const noexcept;
};

} // namespace ae::ui
