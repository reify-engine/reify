#pragma once
// Opaque-handle thin C++23 wrapper over Recast/Detour + dtCrowd (Zlib license).
// ZERO Recast/Detour headers exposed to game translation units.
// P0-05: Full explicit-LE dtCrowd agent snapshot/rollback with atomic failure preservation.

#include "ae/core/det_math.hpp"
#include "ae/core/types.hpp"
#include "ae/physics/state_recorder.hpp"
#include <memory>
#include <vector>

namespace ae::physics {

struct NavBakeConfig {
    core::f32 cell_size             = 0.30f;
    core::f32 cell_height           = 0.20f;
    core::f32 agent_height          = 2.00f;
    core::f32 agent_radius          = 0.50f;
    core::f32 agent_max_climb       = 0.60f;
    core::f32 agent_max_slope_deg   = 45.0f;
    core::i32 region_min_size       = 8;
    core::i32 region_merge_size     = 20;
    core::f32 edge_max_len          = 12.0f;
    core::f32 edge_max_error        = 1.3f;
    core::i32 verts_per_poly        = 6;
    core::f32 detail_sample_dist    = 6.0f;
    core::f32 detail_sample_max_err = 1.0f;
};
AE_ASSERT_DETERMINISTIC_POD(NavBakeConfig);
static_assert(sizeof(NavBakeConfig) == 52, "NavBakeConfig must have zero implicit padding");

struct NavBakeStats {
    core::f64   bake_time_ms = 0.0;
    core::usize nav_bytes    = 0;
    core::i32   poly_count   = 0;
    core::i32   vert_count   = 0;
    core::u32   ok           = 0;
    core::u32   _pad0        = 0;
};
AE_ASSERT_DETERMINISTIC_POD(NavBakeStats);
static_assert(sizeof(NavBakeStats) == 32, "NavBakeStats must have zero implicit padding");

class NavWorld {
public:
    NavWorld();
    ~NavWorld();

    NavWorld(const NavWorld&) = delete;
    NavWorld& operator=(const NavWorld&) = delete;
    NavWorld(NavWorld&&) noexcept;
    NavWorld& operator=(NavWorld&&) noexcept;

    [[nodiscard]] NavBakeStats bake_from_mesh(const core::f32* verts_xyz, core::usize num_verts,
                                              const core::i32* tris_ijk, core::usize num_tris,
                                              const NavBakeConfig& cfg = NavBakeConfig{}) noexcept;

    [[nodiscard]] bool init_crowd(core::i32 max_agents, core::f32 max_agent_radius = 0.6f) noexcept;

    [[nodiscard]] core::i32 add_agent(core::Vec3 pos, core::f32 radius = 0.5f, core::f32 height = 2.0f,
                                      core::f32 max_speed = 4.5f, core::f32 max_accel = 12.0f) noexcept;

    bool set_agent_target(core::i32 agent_id, core::Vec3 target) noexcept;
    void step_crowd(core::f32 dt) noexcept;

    [[nodiscard]] bool       is_agent_active(core::i32 agent_id) const noexcept;
    [[nodiscard]] bool       try_get_agent_position(core::i32 agent_id, core::Vec3& out) const noexcept;
    [[nodiscard]] bool       try_get_agent_velocity(core::i32 agent_id, core::Vec3& out) const noexcept;
    [[nodiscard]] core::Vec3 get_agent_position(core::i32 agent_id) const noexcept;
    [[nodiscard]] core::Vec3 get_agent_velocity(core::i32 agent_id) const noexcept;
    [[nodiscard]] core::i32  active_agent_count() const noexcept;
    [[nodiscard]] core::i32  max_agent_count() const noexcept;
    [[nodiscard]] bool       has_pending_path_requests() const noexcept;

    // Complete dtCrowd explicit-LE snapshot save & atomic restore (preserves state on any mismatch).
    [[nodiscard]] bool save_snapshot(NavSnapshot& out) const noexcept;
    [[nodiscard]] bool restore_snapshot(const NavSnapshot& in) noexcept;

    // Pre-flight validation of raw NavSnapshot bytes without mutating dtCrowd state.
    [[nodiscard]] bool validate_snapshot_bytes(const core::u8* data, core::usize size) const noexcept;

    // Deterministic XXH3-64 fingerprint of the baked dtNavMesh geometry (0 if unbaked).
    [[nodiscard]] core::u64 navmesh_hash_64() const noexcept;

    // Deterministic XXH3-64 hash across all active dtCrowd agents (position, velocity, target, corridor).
    [[nodiscard]] core::u64 compute_crowd_hash() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct ObstacleFieldMesh {
    std::vector<core::f32> verts;
    std::vector<core::i32> tris;
};

[[nodiscard]] ObstacleFieldMesh generate_obstacle_field_mesh(core::f32 half_extent = 24.0f,
                                                             core::i32 pillar_grid = 4) noexcept;

} // namespace ae::physics
