#pragma once
// ae/vfx/vfx_why.hpp — Wave 4 C22 VFX `Why-Invisible` & Translucent Causal Provenance Tracker
// Integrates directly with C12 `ae::gfx::InspectCapture` (`trans_packed_id` + `draw_table_3d`)
// and produces canonical `reify.why_missing/1` JSON diagnostics for VFX emitters, ribbons, and decals.

#include "ae/vfx/vfx_sim.hpp"
#include "ae/vfx/vfx_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

#if defined(AE_VFX_HAS_VULKAN)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/why_invisible.hpp"
#endif

namespace ae::vfx {

struct VfxWhyOccluder {
    uint32_t entity_id      = 0u;
    uint32_t draw_index     = 0u;
    uint32_t occluded_px    = 0u;
    double   share          = 0.0;
};

struct VfxInspectLog {
    uint32_t width               = 0u;
    uint32_t height              = 0u;
    uint32_t base_vfx_draw_index = 0u;
    float    cam_pos[3]          = {0.0f, 0.0f, 0.0f};
    float    view_proj[16]       = {};
    float    frustum_planes[6][4] = {}; // LEFT, RIGHT, TOP, BOTTOM, FAR, NEAR (Vulkan Reversed-Z)

    std::vector<VfxCausalSlotEntry>     slots;
    std::vector<VfxInspectSlotStatsGpu> gpu_slot_stats;
    std::vector<uint32_t>               trans_packed_id; // width * height (R32_UINT)
};

struct VfxWhyReport {
    uint32_t    entity_id          = 0u;
    uint64_t    cause_event_id     = 0u;
    uint64_t    cause_tick         = 0u;
    VfxItemKind kind               = VfxItemKind::ParticleEmitter;
    uint32_t    item_id            = 0u;
    uint32_t    causal_slot        = 0u;
    uint32_t    draw_index         = 0xFFFFFFFFu;

    bool        visible            = false;
    uint32_t    visible_pixels     = 0u;

    std::string stage;
    std::string reason;
    std::string summary;

    // Quantitative diagnostics
    uint32_t    active_elements    = 0u;
    float       max_alpha          = 0.0f;
    bool        in_frustum         = true;
    float       signed_distance_m  = 0.0f;
    std::vector<std::string> failed_frustum_planes;

    uint32_t    depth_passed_frags = 0u;
    uint32_t    depth_failed_frags = 0u;
    uint32_t    visible_frags      = 0u;
    uint32_t    soft_faded_frags   = 0u;

    uint32_t    matched_slot_count = 0u;
    uint32_t    visible_slot_count = 0u;
    std::vector<VfxWhyReport> slot_reports;

    std::vector<VfxWhyOccluder> occluders;

    [[nodiscard]] std::string to_json(bool pretty = true) const;
};

// Extract 6 Reversed-Z Vulkan frustum planes (LEFT, RIGHT, TOP, BOTTOM, FAR, NEAR) from column-major VP.
void extract_vfx_frustum_planes(const float vp[16], float out_planes[6][4]) noexcept;

// Pure CPU/Buffer VFX Why-Invisible query (aggregates across all causal slots matching entity_id).
[[nodiscard]] VfxWhyReport query_vfx_why_invisible(
    const VfxInspectLog& log,
    uint32_t entity_id,
    const uint32_t* scene_packed_id = nullptr,
    uint32_t scene_w = 0u,
    uint32_t scene_h = 0u,
    const std::vector<uint32_t>* draw_idx_to_entity_id = nullptr);

// Inspect all causal slots matching entity_id (emitters, ribbons, decals).
[[nodiscard]] std::vector<VfxWhyReport> query_vfx_why_invisible_all(
    const VfxInspectLog& log,
    uint32_t entity_id,
    const uint32_t* scene_packed_id = nullptr,
    uint32_t scene_w = 0u,
    uint32_t scene_h = 0u,
    const std::vector<uint32_t>* draw_idx_to_entity_id = nullptr);

#if defined(AE_VFX_HAS_VULKAN)
// Directly populates C12 `ae::gfx::InspectCapture` with VFX causal draw records and queries Why-Invisible
// with full opaque-occluder entity resolution from `capture.scene_packed_id` + `capture.draw_table_3d`.
[[nodiscard]] VfxWhyReport query_vfx_why_invisible_with_capture(
    const VfxInspectLog& log,
    const ae::gfx::InspectCapture& capture,
    uint32_t entity_id);
#endif

} // namespace ae::vfx
