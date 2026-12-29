#pragma once
// ae/ui/ui_qa.hpp — Deterministic CPU Reference Rasterizer, Self-Contained PNG Writer & Objective UI QA

#include "ae/ui/draw_cmd.hpp"
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/layout.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ae::ui {

struct CpuImage {
    uint32_t             width  = 0u;
    uint32_t             height = 0u;
    std::vector<uint8_t> rgba8; // width * height * 4

    void allocate(uint32_t w, uint32_t h, uint32_t clear_rgba8 = rgba8_pack(0, 0, 0, 255));
    [[nodiscard]] std::string compute_sha256() const noexcept;
};

struct CpuTextureEntry {
    uint32_t texture_id = 0u;
    const CpuImage* image = nullptr;
};

// Deterministic CPU software reference rasterizer for AeUiDrawList + SDF/MSDF FontAtlas.
// Zero GPU, zero libm transcendentals, 0-bit identical across GCC 13 and Clang 18.
void rasterize_draw_list(
    const AeUiDrawList&             draw_list,
    const FontAtlas&                atlas,
    CpuImage&                       out_framebuffer,
    uint32_t                        clear_rgba8 = rgba8_pack(16, 20, 28, 255),
    std::span<const CpuTextureEntry> textures = {}
);

// Self-contained deterministic RGBA8 PNG encoder (zero external libraries).
[[nodiscard]] std::vector<uint8_t> encode_png_rgba8(const CpuImage& image);
[[nodiscard]] bool write_png_rgba8_file(const std::string& path, const CpuImage& image, std::string* out_sha256 = nullptr);

struct UiQaReport {
    uint32_t unintended_overlap_count     = 0u;
    uint32_t clipped_glyph_count          = 0u;
    uint32_t viewport_overflow_node_count = 0u;
    uint32_t missing_glyph_count          = 0u;
    uint32_t total_text_nodes             = 0u;
    uint32_t total_draw_cmds              = 0u;
    float    min_wcag_contrast            = 21.0f;
    uint32_t worst_contrast_node_id       = kInvalidNodeId;
    std::string draw_list_sha256;
    std::string framebuffer_sha256;
};

// Evaluates objective UI QA metrics on a solved LayoutResult (+ optional rendered framebuffer).
[[nodiscard]] UiQaReport evaluate_ui_qa(
    const LayoutResult& layout,
    const CpuImage*     framebuffer = nullptr,
    float               safe_margin_px = 0.0f
);

} // namespace ae::ui
