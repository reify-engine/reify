#pragma once
// ae/sim/eikonal_crowd.hpp — 100k-Agent Deterministic Tile-Parallel Eikonal Geodesic Flow
// & Anisotropic Flanking / 8-Sector Surround Continuum Crowd Field (`ae::sim::crowd`).
//
// Guarantees:
//   - Tile-parallel anti-diagonal Fast-Sweeping Eikonal solver (|grad T(x)| = C(x)):
//     0-bit identical across 1T == 4T == 8T == 16T and Clang 18 == GCC 13 == ASan+UBSan.
//   - Fixed-point deterministic chunk histogram (0 atomicAdd(float), 0 per-step heap allocations).
//   - Density backpressure + target 8-octant angular occupancy cost + anisotropic stress-pressure
//     tensor produce emergent flanking & multi-sector encirclement.
//   - Unreachable / sealed obstacle cells halt cleanly with kAgentFlagBlocked (0 NaN, 0 oscillation).
//   - Zero libm transcendental calls, zero genre vocabulary, zero human GUI.

#include "ae/core/types.hpp"

#include <array>
#include <vector>

namespace ae::sim::crowd {

inline constexpr core::u32 kAgentFlagNone    = 0u;
inline constexpr core::u32 kAgentFlagBlocked = 1u << 0; // Sealed/unreachable cell -> cleanly halted
inline constexpr core::u32 kAgentFlagArrived = 1u << 1; // Within target arrival perimeter

inline constexpr core::f32 kDefaultImpassableCost = 1.0e6f;
inline constexpr core::f32 kUnreachablePhi        = 1.0e9f;

// Target cell descriptor (16B POD, zero implicit padding).
struct CrowdTarget {
    core::u32 cell_x = 0u;
    core::u32 cell_y = 0u;
    core::f32 weight = 1.0f;
    core::u32 _pad0  = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(CrowdTarget);
static_assert(sizeof(CrowdTarget) == 16, "CrowdTarget must be 16B with zero implicit padding");

// Continuum Eikonal + anisotropic surround configuration (64B POD, zero implicit padding).
struct CrowdConfig {
    core::f32 dt                        = 1.0f / 60.0f;
    core::f32 max_speed                 = 6.5f;
    core::f32 max_pack_density          = 3.5f;
    core::f32 density_cost_weight       = 0.35f;
    core::f32 sector_cost_weight        = 3.20f;
    core::f32 longitudinal_stiffness    = 0.55f;
    core::f32 transverse_stiffness      = 2.35f;
    core::f32 surround_tangential_gain  = 5.50f;
    core::f32 surround_radius           = 20.0f;
    core::f32 arrival_radius            = 4.0f;
    core::f32 cohesion_gain             = 2.60f;
    core::f32 alignment_gain            = 1.00f;
    core::f32 impassable_cost_threshold = 5000.0f;
    core::u32 eikonal_sweeps            = 2u;
    core::u32 replan_interval_ticks     = 4u;
    core::u32 enable_surround           = 1u; // 1 = backpressure + flanking + 8-sector surround; 0 = naive geodesic rush
};
AE_ASSERT_DETERMINISTIC_POD(CrowdConfig);
static_assert(sizeof(CrowdConfig) == 64, "CrowdConfig must be 64B with zero implicit padding");

// Pure mathematical dispersion & reachability telemetry around targets (64B POD, zero implicit padding).
struct CrowdSurroundMetrics {
    core::u32 sector_counts[8]{};         // Octant occupancy around target(s) within surround_radius
    core::u32 total_in_surround_ring = 0u;
    core::u32 occupied_sectors       = 0u; // Octants meeting occupancy threshold (>= max(1, total/100))
    core::u32 blocked_agents         = 0u;
    core::u32 arrived_agents         = 0u;
    core::f32 min_sector_share       = 0.0f;
    core::f32 max_sector_share       = 0.0f;
    core::f32 angular_spread_01      = 0.0f; // Normalized Gini-Simpson index: (8/7)*(1 - sum(p_k^2)) in [0, 1]
    core::f32 max_cell_density       = 0.0f;
};
AE_ASSERT_DETERMINISTIC_POD(CrowdSurroundMetrics);
static_assert(sizeof(CrowdSurroundMetrics) == 64, "CrowdSurroundMetrics must be 64B with zero implicit padding");

// Deterministic 100k-agent Eikonal geodesic & anisotropic surround crowd world.
class EikonalCrowdWorld {
public:
    static constexpr core::u32 kTileSize    = 16u;
    static constexpr core::u32 kFixedChunks = 16u;

    // Allocates all grid, histogram scratch, and agent SoA buffers once.
    // Subsequent calls to solve_eikonal() and step() perform 0 heap allocations.
    void init(core::u32 grid_width,
              core::u32 grid_height,
              core::usize agent_count,
              const CrowdConfig& cfg = CrowdConfig{});

    void clear() noexcept;

    void set_config(const CrowdConfig& cfg) noexcept;
    [[nodiscard]] const CrowdConfig& config() const noexcept { return cfg_; }

    // Grid obstacle / terrain slowness editing.
    void fill_base_cost(core::f32 cost) noexcept;
    void set_cell_cost(core::u32 x, core::u32 y, core::f32 cost) noexcept;
    void set_obstacle_rect(core::u32 x0, core::u32 y0, core::u32 x1, core::u32 y1,
                           core::f32 cost = kDefaultImpassableCost) noexcept;
    [[nodiscard]] core::f32 cell_cost(core::u32 x, core::u32 y) const noexcept;
    [[nodiscard]] bool      cell_reachable(core::u32 x, core::u32 y) const noexcept;
    [[nodiscard]] core::f32 cell_phi(core::u32 x, core::u32 y) const noexcept;

    // Single or multi-target management.
    void clear_targets() noexcept;
    void add_target(core::u32 cell_x, core::u32 cell_y, core::f32 weight = 1.0f);
    [[nodiscard]] const std::vector<CrowdTarget>& targets() const noexcept { return targets_; }

    // Agent initialization / placement (sanitizes non-finite or out-of-bounds coordinates safely).
    void resize_agents(core::usize agent_count);
    void set_agent(core::usize idx, core::f32 x, core::f32 y,
                   core::f32 vx = 0.0f, core::f32 vy = 0.0f,
                   core::f32 cohesion = 0.85f) noexcept;
    void spawn_agents_rect(core::usize begin_idx, core::usize count,
                           core::f32 x_min, core::f32 x_max,
                           core::f32 y_min, core::f32 y_max,
                           core::u64 seed) noexcept;

    // Tile-parallel deterministic anti-diagonal Fast-Sweeping Eikonal solver (|grad T| = C).
    // Performs 0 heap allocations and is 0-bit identical across 1T == 8T == 16T.
    void solve_eikonal(core::u32 num_threads = 1u);

    // Advances crowd simulation by `num_ticks` using `num_threads` workers.
    // Performs 0 heap allocations after thread-pool warmup and is 0-bit identical across thread counts.
    void step(core::u32 num_ticks = 1u, core::u32 num_threads = 1u);

    // Computes 8-octant surround occupancy & reachability metrics (0 heap allocations).
    [[nodiscard]] CrowdSurroundMetrics compute_surround_metrics() const noexcept;

    // Explicit Little-Endian XXH3-64 state hash over all agent positions, velocities, cohesion, flags.
    [[nodiscard]] core::u64 state_hash() const noexcept;

    // Deterministic binary snapshot serialization / restoration (little-endian + XXH3-64 integrity tag).
    [[nodiscard]] std::vector<core::u8> save_snapshot() const;
    [[nodiscard]] bool restore_snapshot(const core::u8* data, core::usize size);
    [[nodiscard]] bool restore_snapshot(const std::vector<core::u8>& blob) {
        return restore_snapshot(blob.data(), blob.size());
    }

    // Pure integer-slope 8-octant classifier (0 libm, 0 trig, exact across all ISAs).
    [[nodiscard]] static core::u32 classify_octant(core::f32 dx, core::f32 dy) noexcept;

    [[nodiscard]] core::u32   width() const noexcept { return width_; }
    [[nodiscard]] core::u32   height() const noexcept { return height_; }
    [[nodiscard]] core::usize cell_count() const noexcept { return static_cast<core::usize>(width_) * height_; }
    [[nodiscard]] core::usize agent_count() const noexcept { return px_.size(); }
    [[nodiscard]] core::u64   tick() const noexcept { return tick_; }

    [[nodiscard]] const core::f32* pos_x() const noexcept { return px_.data(); }
    [[nodiscard]] const core::f32* pos_y() const noexcept { return py_.data(); }
    [[nodiscard]] const core::f32* vel_x() const noexcept { return vx_.data(); }
    [[nodiscard]] const core::f32* vel_y() const noexcept { return vy_.data(); }
    [[nodiscard]] const core::f32* cohesion() const noexcept { return cohesion_.data(); }
    [[nodiscard]] const core::u32* flags() const noexcept { return flags_.data(); }
    [[nodiscard]] const core::u32* cell_density_counts() const noexcept { return cell_count_.data(); }

private:
    void rebuild_density_histogram(core::u32 num_threads);
    void update_sector_occupancy_from_grid() noexcept;
    void rebuild_effective_cost(core::u32 num_threads);
    void solve_eikonal_on_effective_cost(core::u32 num_threads);
    void compute_pressure_field(core::u32 num_threads);
    void integrate_agents(core::u32 num_threads);

    [[nodiscard]] core::usize find_nearest_target_idx(core::f32 x, core::f32 y) const noexcept;

    core::u32   width_       = 0u;
    core::u32   height_      = 0u;
    core::u64   tick_        = 0u;
    bool        field_dirty_ = true;
    CrowdConfig cfg_{};

    std::vector<CrowdTarget> targets_;

    // Continuum grid arrays (size = width_ * height_).
    std::vector<core::f32> base_cost_;
    std::vector<core::f32> effective_cost_;
    std::vector<core::f32> phi_;
    std::vector<core::u8>  cell_reachable_;
    std::vector<core::f32> grad_x_;
    std::vector<core::f32> grad_y_;
    std::vector<core::u32> cell_count_;
    std::vector<core::f32> vel_bar_x_;
    std::vector<core::f32> vel_bar_y_;
    std::vector<core::f32> press_x_;
    std::vector<core::f32> press_y_;

    // Pre-allocated deterministic chunk scratch buffers (kFixedChunks * width_ * height_).
    std::vector<core::u32> chunk_count_;
    std::vector<core::i64> chunk_mom_x_q16_;
    std::vector<core::i64> chunk_mom_y_q16_;

    // Live 8-sector target occupancy & imbalance ratio (per-target + primary mirror).
    std::array<core::u32, 8>              sector_counts_{};
    std::array<core::f32, 8>              sector_excess_{};
    std::vector<std::array<core::u32, 8>> target_sector_counts_;
    std::vector<std::array<core::f32, 8>> target_sector_excess_;

    // SoA agent arrays (size = agent_count).
    std::vector<core::f32> px_;
    std::vector<core::f32> py_;
    std::vector<core::f32> vx_;
    std::vector<core::f32> vy_;
    std::vector<core::f32> cohesion_;
    std::vector<core::u32> flags_;
};

} // namespace ae::sim::crowd
