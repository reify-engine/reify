#pragma once
// ae/ui/font_atlas.hpp — Deterministic Pure C++23 TrueType Parser & SDF/MSDF Font Atlas Builder
// Zero external dependencies, zero GPL/LGPL, zero libm transcendentals.
// Supports external TTF paths (OFL/Apache/MIT fonts) AND built-in deterministic fallback glyphs.

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ae::ui {

enum class AtlasFormat : uint32_t {
    SDF_R8    = 1u, // 1 byte/pixel single-channel signed distance field
    MSDF_RGB8 = 3u  // 3 bytes/pixel multi-channel signed distance field (sharp corners via median)
};

inline constexpr uint32_t AE_GLYPH_FLAG_NONE      = 0u;
inline constexpr uint32_t AE_GLYPH_FLAG_MISSING   = 1u << 0u;
inline constexpr uint32_t AE_GLYPH_FLAG_FALLBACK  = 1u << 1u;
inline constexpr uint32_t AE_GLYPH_FLAG_COMPOSITE = 1u << 2u;
inline constexpr uint32_t AE_GLYPH_FLAG_EMPTY     = 1u << 3u; // Whitespace glyph (valid advance, zero bitmap)

struct GlyphMetric {
    uint32_t codepoint   = 0u;
    uint32_t glyph_index = 0u;
    float    u0          = 0.0f;
    float    v0          = 0.0f;
    float    u1          = 0.0f;
    float    v1          = 0.0f;
    float    advance_x   = 0.0f; // In atlas em-pixel units (scale by font_size_px / atlas_em_px)
    float    bearing_x   = 0.0f; // Left bearing to quad origin (includes SDF padding offset)
    float    bearing_y   = 0.0f; // Distance from baseline UP to quad top (includes SDF padding offset)
    float    width       = 0.0f; // Quad width in atlas em-pixel units
    float    height      = 0.0f; // Quad height in atlas em-pixel units
    uint32_t atlas_x     = 0u;
    uint32_t atlas_y     = 0u;
    uint32_t atlas_w     = 0u;
    uint32_t atlas_h     = 0u;
    uint32_t flags       = AE_GLYPH_FLAG_NONE;
};

struct FontAtlasConfig {
    uint32_t    atlas_width      = 2048u;
    uint32_t    atlas_height     = 2048u;
    float       em_size_px       = 28.0f;  // Nominal em height in atlas pixels
    float       sdf_px_range     = 3.0f;   // Signed distance spread in atlas pixels (half-range)
    uint32_t    gutter_px        = 1u;     // Empty gutter between packed glyph cells
    AtlasFormat format           = AtlasFormat::MSDF_RGB8;
    uint32_t    curve_subdiv     = 4u;     // Deterministic quadratic Bezier subdivision steps per segment
    bool        auto_expand      = false;  // Grow atlas dimensions up to max_atlas_width/height when shelf overflows
    uint32_t    max_atlas_width  = 4096u;
    uint32_t    max_atlas_height = 4096u;
};

struct FontAtlasStats {
    uint32_t requested_codepoints = 0u;
    uint32_t packed_glyphs        = 0u;
    uint32_t missing_glyphs       = 0u;
    uint32_t fallback_glyphs      = 0u;
    uint32_t composite_glyphs     = 0u;
    uint32_t atlas_overflow_count = 0u;
    uint32_t used_height_px       = 0u;
    float    occupancy_ratio      = 0.0f;
    bool     used_ttf_source      = false;
    std::string source_error;
};

class FontAtlas {
public:
    FontAtlas() = default;

    // Locate the officially bundled OFL-1.1 Hangul font (NanumGothic.ttf) without any personal HOME paths:
    //   1. $REIFY_FONT_PATH (if set and exists)
    //   2. Executable-relative `../share/reify/fonts/NanumGothic.ttf` (relocated SDK & in-tree build dir)
    //   3. Executable-relative `share/reify/fonts/NanumGothic.ttf` or `../../engine/assets/fonts/NanumGothic.ttf`
    //   4. Relocated CMake INTERFACE fallback `AE_DEFAULT_FONT_PATH` (from ReifyConfig.cmake)
    //   5. System font directory fallback (`/usr/share/fonts/truetype/nanum/NanumGothic.ttf`, `/Library/Fonts/NanumGothic.ttf`)
    [[nodiscard]] static std::string default_sdk_font_path_impl(const char* compile_time_fallback) noexcept;

    [[nodiscard]] static std::string default_sdk_font_path() {
#ifdef AE_DEFAULT_FONT_PATH
        return default_sdk_font_path_impl(AE_DEFAULT_FONT_PATH);
#else
        return default_sdk_font_path_impl(nullptr);
#endif
    }

    // Build deterministic SDF/MSDF atlas from an in-memory TTF byte buffer.
    // If `ttf_bytes` is empty or invalid, cleanly falls back to the built-in deterministic vector font
    // and records `stats_.source_error` (never crashes).
    [[nodiscard]] bool build_from_ttf_memory(
        std::span<const uint8_t> ttf_bytes,
        std::span<const uint32_t> codepoints,
        const FontAtlasConfig& cfg = {}
    );

    // Build deterministic SDF/MSDF atlas from a TTF file path on disk.
    // Returns true if TTF loaded cleanly; on missing/invalid file, falls back safely and returns false.
    [[nodiscard]] bool build_from_ttf_file(
        const std::string& ttf_path,
        std::span<const uint32_t> codepoints,
        const FontAtlasConfig& cfg = {}
    );

    // Build built-in fallback-only atlas (zero external font files required).
    void build_fallback_only(
        std::span<const uint32_t> codepoints,
        const FontAtlasConfig& cfg = {}
    );

    // Deterministic O(log N) binary-search lookup. Returns nullptr if codepoint is not in atlas.
    [[nodiscard]] const GlyphMetric* find_glyph(uint32_t codepoint) const noexcept;

    // Lookup with automatic tofu fallback glyph (and increments `out_missing` if missing/fallback-tofu).
    [[nodiscard]] const GlyphMetric& lookup_or_tofu(uint32_t codepoint, bool* out_is_missing = nullptr) const noexcept;

    [[nodiscard]] uint32_t    width() const noexcept { return width_; }
    [[nodiscard]] uint32_t    height() const noexcept { return height_; }
    [[nodiscard]] uint32_t    channels() const noexcept { return static_cast<uint32_t>(format_); }
    [[nodiscard]] AtlasFormat format() const noexcept { return format_; }
    [[nodiscard]] float       em_size_px() const noexcept { return em_size_px_; }
    [[nodiscard]] float       sdf_px_range() const noexcept { return sdf_px_range_; }
    [[nodiscard]] float       ascent_px() const noexcept { return ascent_px_; }
    [[nodiscard]] float       descent_px() const noexcept { return descent_px_; }
    [[nodiscard]] float       line_height_px() const noexcept { return line_height_px_; }

    [[nodiscard]] std::span<const uint8_t>     pixels() const noexcept { return pixels_; }
    [[nodiscard]] std::span<const GlyphMetric> glyphs() const noexcept { return glyphs_; }
    [[nodiscard]] const FontAtlasStats&        stats() const noexcept { return stats_; }
    [[nodiscard]] const GlyphMetric&           tofu_glyph() const noexcept { return tofu_glyph_; }

    // Canonical SHA-256 over atlas config, font metrics, sorted GlyphMetric table, and raw pixel buffer.
    [[nodiscard]] std::string compute_sha256() const noexcept;

private:
    uint32_t    width_          = 0u;
    uint32_t    height_         = 0u;
    AtlasFormat format_         = AtlasFormat::MSDF_RGB8;
    float       em_size_px_     = 28.0f;
    float       sdf_px_range_   = 3.0f;
    float       ascent_px_      = 22.0f;
    float       descent_px_     = -6.0f;
    float       line_height_px_ = 32.0f;

    std::vector<uint8_t>     pixels_;
    std::vector<GlyphMetric> glyphs_;
    GlyphMetric              tofu_glyph_{};
    FontAtlasStats           stats_{};
};

} // namespace ae::ui
