#pragma once
// ae/gfx/why_invisible.hpp — Wave 3 C12: 2-Stage Reverse Non-Visibility Tracker (`reify.why_missing/1`, domain="visual")
//
// Zero-overhead normal path: when `enable_inspect == false`, 0 B allocated and 0 passes/dispatches executed.
// Stage A: CPU submission boundary, 6-plane Reversed-Z frustum, and 2D UI clip/alpha/texture audit.
// Stage B: T2/T3 GPU culling bitmask + single-pass hardware raster occlusion probe (`why_invisible_probe.frag`).

#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::gfx {

inline constexpr uint32_t kMaxWhyInvisibleProbes = 16u;
inline constexpr uint32_t kWhyProbeOccSlots      = 64u;

enum class WhyTargetKind : uint8_t {
    Entity = 0,
    Draw   = 1,
    Ui     = 2,
};

struct WhyInvisibleTarget {
    WhyTargetKind kind = WhyTargetKind::Entity;
    uint32_t      id   = 0u;
    std::string   raw_spec;
};

// Optional simulation-side entity snapshot (from AeGameV3::extract_entities) for NOT_SUBMITTED diagnostics.
struct WhySimEntitySnapshot {
    uint32_t entity_id = 0u;
    float    pos[3]    = {0.0f, 0.0f, 0.0f};
};

// GPU SSBO layout matching `why_invisible_probe.frag` byte-for-byte (1,088 bytes, 16B aligned).
struct alignas(16) WhyProbeOccSlotGpu {
    uint32_t scene_packed_id = 0u;
    uint32_t occluded_frags  = 0u;
    uint32_t gap_mm_sum_lo   = 0u;
    uint32_t gap_mm_sum_hi   = 0u;
};
static_assert(sizeof(WhyProbeOccSlotGpu) == 16, "WhyProbeOccSlotGpu must be 16 bytes");

struct alignas(16) WhyProbeResultGpu {
    uint32_t rasterized_frags      = 0u;
    uint32_t front_facing_frags    = 0u;
    uint32_t back_facing_frags     = 0u;
    uint32_t alpha_discarded_frags = 0u;

    uint32_t surviving_alpha_frags = 0u;
    uint32_t depth_passed_frags    = 0u;
    uint32_t depth_failed_frags    = 0u;
    uint32_t overflow_frags        = 0u;

    uint32_t bbox_min_x            = 0xFFFFFFFFu;
    uint32_t bbox_min_y            = 0xFFFFFFFFu;
    uint32_t bbox_max_x            = 0u;
    uint32_t bbox_max_y            = 0u;

    uint32_t pad0                  = 0u;
    uint32_t pad1                  = 0u;
    uint32_t pad2                  = 0u;
    uint32_t pad3                  = 0u;

    WhyProbeOccSlotGpu occ[kWhyProbeOccSlots]{};
};
static_assert(sizeof(WhyProbeResultGpu) == 1088, "WhyProbeResultGpu must be 1088 bytes");
static_assert(alignof(WhyProbeResultGpu) == 16, "WhyProbeResultGpu must be 16-byte aligned");

// Per-submission CPU audit entry (populated ONLY when `inspect_active == true`).
struct SubmissionAuditEntry3D {
    uint32_t    submitted_index         = 0u;
    uint32_t    accepted_draw_index     = T1_INVALID_INDEX; // T1_INVALID_INDEX when dropped at Stage A
    uint32_t    entity_id               = 0u;
    uint32_t    object_id               = 0u;
    uint32_t    mesh_id                 = T1_INVALID_INDEX;
    uint32_t    material_id             = T1_INVALID_INDEX;
    uint32_t    resolved_material_id    = T1_INVALID_INDEX;
    uint32_t    mat_flags               = 0u;
    uint32_t    albedo_tex_id           = T1_INVALID_INDEX;
    bool        is_translucent          = false;
    bool        is_skinned              = false;
    uint32_t    skin_pose_offset        = T1_INVALID_INDEX;
    uint32_t    bone_count              = 0u;
    uint32_t    submitted_bones         = 0u;
    uint32_t    mesh_index_count        = 0u;
    uint32_t    meshlet_count           = 0u;
    uint32_t    meshlet_budget_used     = 0u;
    uint32_t    max_global_meshlets     = 0u;
    uint32_t    max_instances           = 0u;
    uint32_t    registered_mesh_count   = 0u;
    uint32_t    registered_material_count = 0u;

    // Transform & alpha diagnostics
    bool        has_nan_inf             = false;
    bool        zero_or_degenerate_xform = false;
    double      det_3x3                 = 1.0;
    float       axis_scales[3]          = {1.0f, 1.0f, 1.0f};
    float       world_pos[3]            = {0.0f, 0.0f, 0.0f};
    float       world_bound_center[3]   = {0.0f, 0.0f, 0.0f};
    float       world_bound_radius      = 0.0f;
    float       model_mat[16]           = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float       effective_alpha         = 1.0f;
    float       alpha_cutoff            = 0.5f;
    bool        material_alpha_zero     = false;

    // Stage A drop classification (empty when accepted)
    std::string drop_stage;
    std::string drop_reason;
};

struct SubmissionAuditEntry2D {
    uint32_t    submitted_index    = 0u;
    uint32_t    accepted_ui_index  = T1_INVALID_INDEX;
    uint32_t    kind               = T1_UI_CMD_RECT;
    uint32_t    entity_id          = 0u;
    uint64_t    cause_event_id     = 0u;
    uint64_t    cause_tick         = 0u;
    uint32_t    texture_id         = 0u;
    bool        slot_uploaded      = false;
    uint32_t    fill_rgba8         = 0u;
    uint32_t    border_rgba8       = 0u;
    float       border_width_px    = 0.0f;
    float       rect_px[4]         = {0.0f, 0.0f, 0.0f, 0.0f};
    float       clip_rect_px[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t    viewport_px[2]     = {0u, 0u};
    uint32_t    max_ui_cmds        = 0u;

    std::string drop_stage;
    std::string drop_reason;
};

struct SubmissionAuditLog {
    uint32_t width                     = 0u;
    uint32_t height                    = 0u;
    uint32_t output_width              = 0u;
    uint32_t output_height             = 0u;
    uint32_t max_instances             = 0u;
    uint32_t max_ui_cmds               = 0u;
    uint32_t max_global_meshlets       = 0u;
    uint32_t registered_mesh_count     = 0u;
    uint32_t registered_material_count = 0u;
    uint32_t submitted_bones           = 0u;

    float    cam_pos[3]                = {0.0f, 0.0f, 0.0f};
    float    cam_fwd[3]                = {0.0f, 0.0f, -1.0f};
    float    view[16]                  = {};
    float    proj[16]                  = {};
    float    view_proj[16]             = {};
    float    frustum_planes[6][4]      = {}; // 0:LEFT, 1:RIGHT, 2:TOP, 3:BOTTOM, 4:FAR, 5:NEAR (Vulkan Y-down Rev-Z)
    float    z_near                    = 0.1f;
    float    z_far                     = 200.0f;

    std::vector<SubmissionAuditEntry3D> entries_3d;
    std::vector<SubmissionAuditEntry2D> entries_2d;

    void clear() noexcept {
        entries_3d.clear();
        entries_2d.clear();
    }
};

struct WhyOccluderEntry {
    uint32_t entity_id        = 0u;
    uint32_t draw_index       = 0u;
    uint32_t mesh_id          = T1_INVALID_INDEX;
    uint32_t occluded_frags   = 0u;
    double   share            = 0.0;
    double   mean_depth_gap_m = 0.0;
};

struct WhyInvisibleReport {
    QualityTier   tier           = QualityTier::T1;
    uint64_t      tick           = 0u;
    WhyInvisibleTarget query{};
    uint32_t      resolved_entity_id   = 0u;
    uint32_t      resolved_draw_index  = T1_INVALID_INDEX;
    uint32_t      resolved_ui_index    = T1_INVALID_INDEX;

    bool          visible        = false;
    uint32_t      visible_pixels = 0u;

    std::string   stage;
    std::string   reason;
    std::string   summary;
    std::string   asset_binding; // Populated by CLI: "MANIFEST_VERIFIED" | "SYNTHETIC_UNIT_CUBE_NO_MANIFEST" | "NO_3D_DRAWS"

    // Quantitative Stage A & Stage B metrics
    uint32_t      submitted_draws           = 0u;
    bool          entity_present_in_sim     = false;
    float         sim_pos_m[3]              = {0.0f, 0.0f, 0.0f};
    uint32_t      submitted_index           = 0u;
    uint32_t      max_instances             = 0u;
    uint32_t      mesh_id                   = T1_INVALID_INDEX;
    uint32_t      registered_mesh_count     = 0u;
    uint32_t      mesh_index_count          = 0u;
    uint32_t      material_id               = T1_INVALID_INDEX;
    uint32_t      registered_material_count = 0u;
    uint32_t      mat_flags                 = 0u;
    double        det_3x3                   = 1.0;
    float         axis_scales[3]            = {1.0f, 1.0f, 1.0f};
    bool          has_nan_inf               = false;
    float         effective_alpha           = 1.0f;
    float         alpha_cutoff              = 0.5f;
    uint32_t      skin_pose_offset          = T1_INVALID_INDEX;
    uint32_t      bone_count                = 0u;
    uint32_t      submitted_bones           = 0u;
    uint32_t      meshlet_count             = 0u;
    uint32_t      meshlet_budget_used       = 0u;
    uint32_t      max_global_meshlets       = 0u;

    bool          in_frustum                = true;
    std::vector<std::string> failed_frustum_planes;
    float         signed_distance_m         = 0.0f;
    float         angle_from_cam_fwd_deg    = 0.0f;
    float         world_pos_m[3]            = {0.0f, 0.0f, 0.0f};
    float         cam_pos_m[3]              = {0.0f, 0.0f, 0.0f};
    float         cam_fwd[3]                = {0.0f, 0.0f, -1.0f};

    // 2D UI metrics
    bool          is_ui_target              = false;
    float         rect_px[4]                = {0.0f, 0.0f, 0.0f, 0.0f};
    float         clip_rect_px[4]           = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t      viewport_px[2]            = {0u, 0u};
    uint32_t      fill_rgba8                = 0u;
    uint32_t      border_rgba8              = 0u;
    uint32_t      image_id                  = 0u;
    uint32_t      max_ui_textures           = T1_MAX_UI_TEXTURES;
    bool          ui_slot_uploaded          = false;
    uint32_t      max_ui_cmds               = 0u;

    // Stage B GPU metrics
    bool          gpu_probe_executed        = false;
    uint32_t      projected_bbox_px[4]      = {0u, 0u, 0u, 0u}; // x, y, w, h
    uint32_t      rasterized_frags          = 0u;
    uint32_t      front_facing_frags        = 0u;
    uint32_t      back_facing_frags         = 0u;
    uint32_t      alpha_discarded_frags     = 0u;
    uint32_t      surviving_alpha_frags     = 0u;
    uint32_t      depth_passed_frags        = 0u;
    uint32_t      depth_failed_frags        = 0u;
    double        occluded_ratio            = 0.0;
    std::vector<std::string> t2_cull_flags;

    std::vector<WhyOccluderEntry> occluders;

    // Serialize to canonical `reify.why_missing/1` (domain: "visual") JSON.
    [[nodiscard]] std::string to_json(bool pretty = true) const;
};

// Parse CLI target spec: "entity:<id>", "draw:<idx>", "ui:<idx>", or bare "<id>" (defaults to entity:<id>).
[[nodiscard]] bool parse_why_invisible_target(const std::string& spec, WhyInvisibleTarget& out_target);

} // namespace ae::gfx

namespace reify::gfx {
using ::ae::gfx::SubmissionAuditEntry2D;
using ::ae::gfx::SubmissionAuditEntry3D;
using ::ae::gfx::SubmissionAuditLog;
using ::ae::gfx::WhyInvisibleReport;
using ::ae::gfx::WhyInvisibleTarget;
using ::ae::gfx::WhyOccluderEntry;
using ::ae::gfx::WhyProbeOccSlotGpu;
using ::ae::gfx::WhyProbeResultGpu;
using ::ae::gfx::WhySimEntitySnapshot;
using ::ae::gfx::WhyTargetKind;
using ::ae::gfx::parse_why_invisible_target;
} // namespace reify::gfx
