#pragma once
// ae/ui/layout.hpp — Minimal Deterministic 2D UI Tree Layout, UTF-8 Text Wrapping & Scissor Clipping

#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ui {

inline constexpr uint32_t kInvalidNodeId = 0u;

enum class LayoutDir : uint32_t {
    ROW    = 0u,
    COLUMN = 1u,
    STACK  = 2u
};

enum class SizeMode : uint32_t {
    FIXED       = 0u, // Logical pixels (scaled by dpi_scale)
    FIT_CONTENT = 1u, // Shrink-wrap children / measured text
    FLEX_GROW   = 2u  // Share remaining space along parent main axis (or fill cross axis)
};

enum class Align : uint32_t {
    START   = 0u,
    CENTER  = 1u,
    END     = 2u,
    STRETCH = 3u
};

enum class Justify : uint32_t {
    START         = 0u,
    CENTER        = 1u,
    END           = 2u,
    SPACE_BETWEEN = 3u
};

enum class TextAlign : uint32_t {
    LEFT   = 0u,
    CENTER = 1u,
    RIGHT  = 2u
};

struct EdgeInsets {
    float top    = 0.0f;
    float right  = 0.0f;
    float bottom = 0.0f;
    float left   = 0.0f;

    static constexpr EdgeInsets all(float v) noexcept { return {v, v, v, v}; }
    static constexpr EdgeInsets xy(float x, float y) noexcept { return {y, x, y, x}; }
};

struct UiNode {
    uint32_t   id            = kInvalidNodeId;
    uint32_t   parent_id     = kInvalidNodeId; // 0 = root
    int32_t    z_order       = 0;
    int32_t    tab_index     = 0;

    LayoutDir  dir           = LayoutDir::COLUMN;
    SizeMode   width_mode    = SizeMode::FIT_CONTENT;
    SizeMode   height_mode   = SizeMode::FIT_CONTENT;
    float      width         = 0.0f; // Logical px (for FIXED)
    float      height        = 0.0f; // Logical px (for FIXED)
    float      min_width     = 0.0f;
    float      min_height    = 0.0f;
    float      max_width     = 1.0e9f;
    float      max_height    = 1.0e9f;
    float      flex_grow     = 1.0f;

    EdgeInsets padding       = {};
    float      gap           = 0.0f;
    Align      align_items   = Align::START;
    Justify    justify       = Justify::START;

    // Optional explicit offset inside a STACK parent (logical px)
    float      offset_x      = 0.0f;
    float      offset_y      = 0.0f;

    bool       visible       = true;
    bool       clip_children = false;
    bool       clickable     = false;
    bool       focusable     = false;

    // Visual primitives (3 core primitives: RECT, IMAGE, TEXT)
    uint32_t   bg_rgba8         = 0u; // Alpha 0 = transparent (no rect drawn)
    uint32_t   border_rgba8     = 0u;
    float      border_width     = 0.0f; // Logical px
    float      corner_radius    = 0.0f; // Logical px

    uint32_t   image_texture_id = 0u; // Non-zero emits AE_UI_DRAW_IMAGE
    uint32_t   image_tint_rgba8 = 0xFFFFFFFFu;

    std::string text_utf8;
    uint32_t    text_rgba8      = rgba8_pack(240, 244, 248, 255);
    float       font_size       = 16.0f; // Logical px
    float       line_height_mul = 1.35f;
    bool        text_wrap       = true;
    TextAlign   text_align      = TextAlign::LEFT;

    // Optional IME composition span underline (byte range within text_utf8)
    size_t      ime_comp_start  = 0u;
    size_t      ime_comp_len    = 0u;
    uint32_t    ime_underline_rgba8 = rgba8_pack(96, 188, 255, 255);

    // Optional focus ring overlay
    bool        is_focused      = false;
    uint32_t    focus_ring_rgba8 = rgba8_pack(110, 210, 255, 255);
    float       focus_ring_width = 2.5f;
};

struct WrappedLine {
    std::string text;
    float       width_px = 0.0f;
    size_t      byte_start = 0u;
    size_t      byte_end   = 0u;
    uint32_t    glyph_count = 0u;
    uint32_t    missing_glyph_count = 0u;
};

struct TextLayoutMetrics {
    std::vector<WrappedLine> lines;
    float    width_px            = 0.0f;
    float    height_px           = 0.0f;
    float    line_height_px      = 0.0f;
    uint32_t total_glyphs        = 0u;
    uint32_t missing_glyphs      = 0u;
    bool     overflowed_x        = false;
};

// Deterministic UTF-8 Hangul/ASCII text measurement and word/syllable auto-wrapping.
[[nodiscard]] TextLayoutMetrics layout_text_utf8(
    const FontAtlas& atlas,
    std::string_view text_utf8,
    float            font_size_px,
    float            max_width_px,
    bool             wrap,
    float            line_height_mul = 1.35f
);

struct LayoutNodeResult {
    uint32_t node_id             = kInvalidNodeId;
    uint32_t parent_id           = kInvalidNodeId;
    uint32_t tree_order          = 0u;
    int32_t  z_order             = 0;
    int32_t  tab_index           = 0;
    LayoutDir dir                = LayoutDir::COLUMN;
    AeUiRect rect_px             = {};
    AeUiRect clip_rect_px        = {};
    bool     visible             = true;
    bool     clickable           = false;
    bool     focusable           = false;
    bool     has_text            = false;
    bool     text_overflow_x     = false;
    bool     text_overflow_y     = false;
    uint32_t missing_glyphs      = 0u;
    uint32_t bg_rgba8            = 0u;
    uint32_t effective_bg_rgba8  = rgba8_pack(16, 20, 28, 255);
    uint32_t text_rgba8          = 0u;
    uint32_t child_count         = 0u;
};

struct LayoutResult {
    uint32_t viewport_w_px = 0u;
    uint32_t viewport_h_px = 0u;
    float    dpi_scale     = 1.0f;
    std::vector<LayoutNodeResult> nodes;
    AeUiDrawList draw_list;

    [[nodiscard]] const LayoutNodeResult* find_node(uint32_t node_id) const noexcept;
};

// Deterministic minimal 2D UI tree builder + solver.
class UiTree {
public:
    void clear() noexcept { nodes_.clear(); }
    void add_node(UiNode node) { nodes_.push_back(std::move(node)); }
    [[nodiscard]] std::vector<UiNode>& nodes() noexcept { return nodes_; }
    [[nodiscard]] const std::vector<UiNode>& nodes() const noexcept { return nodes_; }

    [[nodiscard]] UiNode* find_mut(uint32_t node_id) noexcept {
        for (auto& n : nodes_) {
            if (n.id == node_id) return &n;
        }
        return nullptr;
    }

    // Solves layout for viewport `(viewport_w_px, viewport_h_px)` at `dpi_scale`
    // and generates the deterministic sorted `AeUiDrawList`.
    [[nodiscard]] LayoutResult solve_and_build(
        const FontAtlas& atlas,
        uint32_t         viewport_w_px,
        uint32_t         viewport_h_px,
        float            dpi_scale = 1.0f,
        uint32_t         root_backdrop_rgba8 = rgba8_pack(18, 22, 30, 255)
    ) const;

private:
    std::vector<UiNode> nodes_;
};

} // namespace ae::ui
