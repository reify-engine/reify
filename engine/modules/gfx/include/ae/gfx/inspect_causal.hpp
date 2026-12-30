#pragma once
// ae/gfx/inspect_causal.hpp — Track R3-B:
//   Pillar A: Real-Render 6-Channel GPU Inspection (Depth, Normal, ObjectID+DrawID, Shadow, Contact, Overdraw)
//   Pillar B: Pixel(x, y) -> DrawCall -> Entity -> CauseEvent -> Tick Causal Reverse Query (`reify.inspect_pixel/1`)
//
// Engine-neutral, zero game vocabulary, 100% deterministic, zero runtime cost when inspect_enable == false.

#include "ae/gfx/t1_types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::gfx {

// =========================================================================
// 1. 32-Bit Lossless Packed DrawID Helpers (C12: Zero 16-bit truncation for 65,536+ draws)
//    Bit 31     : pass_is_ui (0 = 3D scene pass, 1 = 2D ui_overlay pass)
//    Bits 0..30 : draw_index_plus1 (1..2,147,483,647; 0 = sky / background)
//    Full 32-bit entity_id, mesh_id, material_id & 64-bit cause_event_id live in draw_table_3d / draw_table_ui.
// =========================================================================
inline constexpr uint32_t kInspectUiPassBit     = 0x80000000u;
inline constexpr uint32_t kInspectDrawIndexMask = 0x7FFFFFFFu;
inline constexpr uint32_t kInspectDrawMask      = kInspectDrawIndexMask; // Compat alias
inline constexpr uint32_t kInspectDrawShift     = 0u;
inline constexpr uint32_t kInspectObjectIdMask  = 0u;

// T2/T3 Per-Instance GPU Culling Bitmask Flags (written under #ifdef AE_INSPECT only)
inline constexpr uint32_t kInspectCullBitFrustum  = 1u << 0;
inline constexpr uint32_t kInspectCullBitCone     = 1u << 1;
inline constexpr uint32_t kInspectCullBitHizPass1 = 1u << 2;
inline constexpr uint32_t kInspectCullBitHizFinal = 1u << 3;
inline constexpr uint32_t kInspectCullBitEmitted  = 1u << 4;

inline constexpr uint32_t pack_inspect_3d_id(uint32_t draw_index, uint32_t /*object_id*/ = 0u) noexcept {
    return (draw_index + 1u) & kInspectDrawIndexMask;
}

inline constexpr uint32_t pack_inspect_ui_id(uint32_t ui_draw_index, uint32_t /*widget_id*/ = 0u) noexcept {
    return kInspectUiPassBit | ((ui_draw_index + 1u) & kInspectDrawIndexMask);
}

struct UnpackedInspectId {
    bool     valid       = false;
    bool     is_ui_pass  = false;
    uint32_t draw_index  = 0u;
    uint32_t object_id16 = 0u; // Legacy compat field; resolve full 32-bit entity_id via draw_table_3d/ui
};

inline constexpr UnpackedInspectId unpack_inspect_id(uint32_t packed) noexcept {
    UnpackedInspectId u{};
    const uint32_t d1 = packed & kInspectDrawIndexMask;
    if (d1 == 0u) return u;
    u.valid       = true;
    u.is_ui_pass  = (packed & kInspectUiPassBit) != 0u;
    u.draw_index  = d1 - 1u;
    u.object_id16 = 0u;
    return u;
}

// =========================================================================
// 2. Per-Draw Causal Metadata Table Entry
// =========================================================================
struct CausalMeta {
    uint32_t    entity_id      = 0u;
    uint64_t    cause_event_id = 0u;
    uint64_t    cause_tick     = 0u;
    std::string pass_name; // Optional override; auto-filled by renderer when empty
};

struct CausalDrawRecord {
    std::string pass_name;
    uint32_t    draw_index     = 0u;
    uint32_t    mesh_id        = T1_INVALID_INDEX;
    uint32_t    material_id    = T1_INVALID_INDEX;
    uint32_t    entity_id      = 0u;
    uint32_t    object_id      = 0u;
    uint64_t    cause_event_id = 0u;
    uint64_t    cause_tick     = 0u;
};

// =========================================================================
// 3. Pillar A: Real-Render 6-Channel GPU Inspect Capture
// =========================================================================
struct InspectChannelHashes {
    std::string rgb_sha256;
    std::string depth_sha256;
    std::string normal_sha256;
    std::string packed_id_sha256;
    std::string shadow_sha256;
    std::string contact_sha256;
    std::string overdraw_sha256;
};

struct InspectProbeOverlay {
    uint32_t    x = 0u;
    uint32_t    y = 0u;
    std::string label;
    uint8_t     color_rgb[3] = {255u, 80u, 80u};
};

struct InspectCapture {
    QualityTier active_tier   = QualityTier::T1;
    uint32_t    width         = 0u; // Render width (Depth/Normal/Shadow/Contact/Overdraw/3D ID)
    uint32_t    height        = 0u; // Render height
    uint32_t    output_width  = 0u; // Final output width (RGB & 2D UI ID)
    uint32_t    output_height = 0u; // Final output height

    // Camera state used during this frame (for exact depth_m & world_pos reconstruction)
    float inv_view_proj[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    float cam_pos[3] = {0.0f, 0.0f, 0.0f};
    float z_near     = 0.1f;
    float z_far      = 200.0f;
    bool  ndc_y_up   = false; // false = Vulkan NDC Y-down, true = Metal NDC Y-up

    // Final composited RGB (output_width * output_height * 4)
    std::vector<uint8_t>  rgb_rgba8;

    // Channel 1: Depth (width * height)
    std::vector<float>    depth_revz;     // Raw GPU D32_SFLOAT Reversed-Z (Near=1, Far=0)
    std::vector<float>    depth_linear_m; // Reconstructed Euclidean/view distance in meters

    // Channel 2: World-Space Normal (width * height)
    std::vector<uint16_t> normal_rough_rgba16f; // Raw GPU RGBA16F bytes for lossless GPU SHA-256
    std::vector<float>    normal_xyz;           // Decoded world-space unit normal (width * height * 3)

    // Channel 3: 32-bit Lossless Packed DrawID (3D opaque, T3 translucent top layer, 2D UI overlay)
    std::vector<uint32_t> scene_packed_id; // 3D depth-tested opaque packed ID (width * height)
    std::vector<uint32_t> trans_packed_id; // T3 top translucent packed ID (width * height; 0 when none)
    std::vector<uint32_t> ui_packed_id;    // 2D UI overlay packed ID (output_width * output_height)
    std::vector<uint32_t> packed_id;       // Visible top composited packed ID (output_width * output_height)

    // T2/T3 per-draw GPU culling bitmask (populated only when active_tier >= T2 && enable_inspect)
    std::vector<uint32_t> t2_cull_flags;

    // Channel 4 & 5: Shadow & Contact (width * height)
    std::vector<uint16_t> shadow_contact_rgba16f; // Raw GPU RGBA16F (r=shadow, g=contact, b=combined, a=valid)
    std::vector<float>    shadow_term;            // Real CSM / RQ shadow visibility [0..1]
    std::vector<float>    contact_term;           // Real screen-space contact shadow & 3D ground contact [0..1]

    // Channel 6: Atomic Per-Pixel Overdraw Counter (width * height)
    std::vector<uint32_t> overdraw_count;

    // Provenance Tables attached from AeFrameRecorderV3 submission
    std::vector<CausalDrawRecord> draw_table_3d;
    std::vector<CausalDrawRecord> draw_table_ui;

    // Integrity diagnostics
    uint32_t             nan_inf_count  = 0u;
    uint32_t             max_overdraw   = 0u;
    double               avg_overdraw   = 0.0;
    InspectChannelHashes hashes{};

    // Compute exact linear depths, decoded normals, composited IDs, NaN/Inf scan, and 6-channel SHA-256 hashes.
    void finalize_from_gpu_buffers();

    // Visualization builders (RGBA8, output_width x output_height or width x height)
    [[nodiscard]] std::vector<uint8_t> visualize_depth_rgba8() const;
    [[nodiscard]] std::vector<uint8_t> visualize_normal_rgba8() const;
    [[nodiscard]] std::vector<uint8_t> visualize_packed_id_rgba8() const;
    [[nodiscard]] std::vector<uint8_t> visualize_shadow_rgba8() const;
    [[nodiscard]] std::vector<uint8_t> visualize_contact_rgba8() const;
    [[nodiscard]] std::vector<uint8_t> visualize_overdraw_rgba8() const;

    // Write individual channel PNGs into out_dir
    [[nodiscard]] bool export_channel_pngs(const std::string& out_dir) const;

    // Write 4x2 comprehensive 6-channel contact sheet PNG (`r3b_inspect_6ch_sheet.png`)
    // Optional zoom_rect_px {x, y, w, h} renders a close-up Contact channel panel in slot 8.
    [[nodiscard]] bool export_6ch_sheet_png(
        const std::string& out_path,
        const std::vector<InspectProbeOverlay>& probes = {},
        const std::array<uint32_t, 4>& contact_zoom_rect = {0u, 0u, 0u, 0u},
        const std::string& zoom_caption = "") const;
};

// =========================================================================
// 4. Pillar B: Causal Reverse Query Engine (`reify.inspect_pixel/1`)
//    pixel(x, y) -> draw_call -> entity_id -> cause_event_id -> cause_tick
// =========================================================================
struct CausalPixelSample {
    uint32_t x              = 0u;
    uint32_t y              = 0u;
    uint8_t  rgb[3]         = {0u, 0u, 0u};
    float    depth_m        = 0.0f;
    float    world_pos[3]   = {0.0f, 0.0f, 0.0f};
    float    normal[3]      = {0.0f, 1.0f, 0.0f};
    float    shadow_term    = 1.0f;
    float    contact_term   = 0.0f;
    uint32_t overdraw_count = 0u;
};

struct CausalProvenance {
    std::string pass_name        = "sky";
    uint32_t    draw_index       = 0u;
    uint32_t    ui_cmd_index     = T1_INVALID_INDEX;
    uint32_t    mesh_id          = T1_INVALID_INDEX;
    uint32_t    material_id      = T1_INVALID_INDEX;
    uint32_t    entity_id        = 0u;
    uint64_t    cause_event_id   = 0u;
    uint64_t    cause_tick       = 0u;
    bool        is_ui_pass       = false;
    bool        cause_attributed = false;
    bool        hit              = false;
};

struct CausalPixelQueryResult {
    bool              valid           = false;
    QualityTier       tier            = QualityTier::T1;
    CausalPixelSample pixel{};
    CausalProvenance  provenance{};
    bool              has_translucent = false;
    CausalProvenance  translucent_provenance{};

    // Structured JSON matching `reify.inspect_pixel/1` (backward-compatible + translucent_provenance + ui_cmd_index)
    [[nodiscard]] std::string to_json(bool pretty = true) const;
};

class CausalReverseQuery {
public:
    explicit CausalReverseQuery(const InspectCapture& capture) : capture_(capture) {}

    // Single-call O(1) reverse query from GPU buffers to causal provenance
    [[nodiscard]] CausalPixelQueryResult inspect_pixel(uint32_t x, uint32_t y) const;

    // Convenience: directly returns `reify.inspect_pixel/1` JSON string
    [[nodiscard]] std::string inspect_pixel_json(uint32_t x, uint32_t y, bool pretty = true) const;

    // Utility: locate a pixel belonging to a target entity_id (for automated AI test probes)
    // Optionally filters by pass_name (empty = any) and picks the pixel with min/max Y (e.g. lowest foot pixel).
    [[nodiscard]] bool find_entity_pixel(
        uint32_t entity_id,
        const std::string& pass_filter,
        bool pick_lowest_y,
        uint32_t& out_x,
        uint32_t& out_y) const;

private:
    const InspectCapture& capture_;
};

} // namespace ae::gfx

namespace reify::gfx {
using ::ae::gfx::CausalDrawRecord;
using ::ae::gfx::CausalMeta;
using ::ae::gfx::CausalPixelQueryResult;
using ::ae::gfx::CausalPixelSample;
using ::ae::gfx::CausalProvenance;
using ::ae::gfx::CausalReverseQuery;
using ::ae::gfx::InspectCapture;
using ::ae::gfx::InspectChannelHashes;
using ::ae::gfx::InspectProbeOverlay;
using ::ae::gfx::UnpackedInspectId;
using ::ae::gfx::pack_inspect_3d_id;
using ::ae::gfx::pack_inspect_ui_id;
using ::ae::gfx::unpack_inspect_id;
} // namespace reify::gfx
