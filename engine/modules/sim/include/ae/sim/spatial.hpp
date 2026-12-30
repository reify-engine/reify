#pragma once
// include/ae/sim/spatial.hpp — Zone A Bit-Exact Deterministic Spatial Grid, LOS/Fog-of-War,
// and Planar ORCA Crowd Avoidance Kernel (20,000+ entities in <= 1.0 ms on 8T).
//
// Guarantees:
//   - ZERO libm calls, ZERO FMA, strict IEEE-754 non-contracted arithmetic.
//   - 0-bit parity across Scalar == x86_64 AVX2 == ARM64 NEON, Clang == GCC, and 1T == 8T.
//   - Zero heap allocations during build(), query_radius(), query_cone(), raycast_grid_los(),
//     compute_fog_of_war() (with pre-sized scratch), and step_crowd_avoidance().
//   - Strict game-neutral engine vocabulary (AGENTS.md).

#include "ae/core/det_math.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/core/types.hpp"

#include <array>
#include <span>
#include <string>
#include <vector>

namespace ae::sim::spatial {

inline constexpr core::u32 kDefaultMaxNeighbors = 12u;
inline constexpr core::u32 kHardMaxNeighbors    = 16u;

struct SpatialGridConfig {
    core::f32 origin_x   = 0.0f;
    core::f32 origin_z   = 0.0f;
    core::f32 cell_size  = 2.0f;
    core::u32 grid_w     = 128u;
    core::u32 grid_h     = 128u;
    core::u32 num_layers = 1u;
};
AE_ASSERT_DETERMINISTIC_POD(SpatialGridConfig);
static_assert(sizeof(SpatialGridConfig) == 24, "SpatialGridConfig must have zero implicit padding");

// Compact 16-byte auxiliary payload per cell-sorted entity (1 cache-line write in build(),
// 1 L1 load per neighbor in ORCA instead of 4 scattered array accesses).
struct alignas(16) SortedEntityAux {
    core::f32 r         = 0.0f;
    core::f32 vx        = 0.0f;
    core::f32 vz        = 0.0f;
    core::u32 entity_id = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(SortedEntityAux);
static_assert(sizeof(SortedEntityAux) == 16, "SortedEntityAux must be 16B with zero implicit padding");

enum class SpatialGridStatus : core::u32 {
    Ok                   = 0u,
    InvalidConfig        = 1u,
    CellCountOverflow    = 2u,
    NotInitialized       = 3u,
    NullInput            = 4u,
    CountExceedsCapacity = 5u,
    InvalidLayer         = 6u,
    NonFiniteInput       = 7u,
};

struct SpatialGridResult {
    SpatialGridStatus status         = SpatialGridStatus::Ok;
    core::u32         rejected_index = 0u;

    [[nodiscard]] constexpr bool ok() const noexcept { return status == SpatialGridStatus::Ok; }
};

// Zero-allocation Counting-Sort 2.5D Uniform Spatial Grid.
// Within every cell [cell_start[c], cell_end[c]), entities are guaranteed to be sorted by entity_id ASC.
class UniformSpatialGrid2D {
public:
    UniformSpatialGrid2D() noexcept = default;

    // Pre-allocates all internal SoA buffers once (subsequent build() calls perform 0 heap allocations).
    [[nodiscard]] SpatialGridResult init_checked(const SpatialGridConfig& cfg, core::u32 max_entities);
    void init(const SpatialGridConfig& cfg, core::u32 max_entities);

    // Zero-allocation counting-sort build from SoA input arrays (layers may be nullptr => layer 0;
    // vel_x/vel_z may be nullptr => zero velocity stored in sorted SoA).
    // When num_threads > 1, uses DeterministicThreadPool with strictly disjoint per-worker ranges
    // so the resulting cell layout is 100% bit-exact identical to 1T (entity_id ASC per cell).
    [[nodiscard]] SpatialGridResult build_checked(const core::f32* positions_x,
                                                  const core::f32* positions_z,
                                                  const core::f32* radii,
                                                  const core::u16* layers,
                                                  core::u32 count,
                                                  const core::f32* vel_x = nullptr,
                                                  const core::f32* vel_z = nullptr,
                                                  core::u32 num_threads = 1u,
                                                  core::DeterministicThreadPool* pool = nullptr) noexcept;

    void build(const core::f32* positions_x,
               const core::f32* positions_z,
               const core::f32* radii,
               const core::u16* layers,
               core::u32 count,
               const core::f32* vel_x = nullptr,
               const core::f32* vel_z = nullptr,
               core::u32 num_threads = 1u,
               core::DeterministicThreadPool* pool = nullptr) noexcept;

    [[nodiscard]] SpatialGridResult last_result() const noexcept { return last_result_; }
    [[nodiscard]] core::f32 layer_max_radius(core::u16 layer_id) const noexcept {
        return (layer_id < layer_max_radius_.size()) ? layer_max_radius_[layer_id] : 0.0f;
    }

    // SIMD (AVX2 / ARM64 NEON / Scalar bit-exact) radius proximity query on `layer_id`.
    // Returns number of matching entity IDs written to `out_ids` (canonical deterministic order).
    core::u32 query_radius(core::f32 qx, core::f32 qz, core::f32 radius, core::u16 layer_id,
                           core::u32* out_ids, core::u32 max_out,
                           bool include_entity_radii = false) const noexcept;

    // SIMD (AVX2 / ARM64 NEON / Scalar bit-exact) cone/FOV proximity query on `layer_id`.
    // `dir_x, dir_z` need not be unit length (normalized deterministically via det_sqrt).
    core::u32 query_cone(core::f32 qx, core::f32 qz,
                         core::f32 dir_x, core::f32 dir_z,
                         core::f32 radius, core::f32 cos_half_angle,
                         core::u16 layer_id,
                         core::u32* out_ids, core::u32 max_out) const noexcept;

    // Scalar reference implementations (identical IEEE-754 order) for cross-ISA SIMD parity verification.
    core::u32 query_radius_scalar(core::f32 qx, core::f32 qz, core::f32 radius, core::u16 layer_id,
                                  core::u32* out_ids, core::u32 max_out,
                                  bool include_entity_radii = false) const noexcept;

    core::u32 query_cone_scalar(core::f32 qx, core::f32 qz,
                                core::f32 dir_x, core::f32 dir_z,
                                core::f32 radius, core::f32 cos_half_angle,
                                core::u16 layer_id,
                                core::u32* out_ids, core::u32 max_out) const noexcept;

    [[nodiscard]] const SpatialGridConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] core::u32 entity_count() const noexcept { return entity_count_; }
    [[nodiscard]] core::u32 total_cells() const noexcept { return total_cells_; }
    [[nodiscard]] core::f32 inv_cell_size() const noexcept { return inv_cell_size_; }

    [[nodiscard]] core::u32 cell_index(core::u32 cx, core::u32 cz, core::u32 layer) const noexcept {
        return (layer * cfg_.grid_h + cz) * cfg_.grid_w + cx;
    }

    [[nodiscard]] core::u32 cell_start(core::u32 c) const noexcept { return cell_start_[c]; }
    [[nodiscard]] core::u32 cell_end(core::u32 c) const noexcept { return cell_end_[c]; }
    [[nodiscard]] const core::u32* cell_starts() const noexcept { return cell_start_.data(); }
    [[nodiscard]] const core::u32* cell_ends() const noexcept { return cell_end_.data(); }

    [[nodiscard]] const core::f32* sorted_x() const noexcept { return sorted_x_.data(); }
    [[nodiscard]] const core::f32* sorted_z() const noexcept { return sorted_z_.data(); }
    [[nodiscard]] const SortedEntityAux* sorted_aux() const noexcept { return sorted_aux_.data(); }
    [[nodiscard]] const core::u32* entity_cell() const noexcept { return entity_cell_.data(); }

    // Counts exact overlapping entity pairs (d2 < (r_a + r_b)^2) on same layer.
    [[nodiscard]] core::u64 count_overlapping_pairs() const noexcept;

    // Exact total dynamically allocated backing bytes across all owned internal vectors.
    [[nodiscard]] core::usize allocated_bytes() const noexcept;

private:
    SpatialGridConfig cfg_{};
    core::f32         inv_cell_size_ = 0.5f;
    core::u32         total_cells_   = 0u;
    core::u32         max_entities_  = 0u;
    core::u32         entity_count_  = 0u;
    SpatialGridResult last_result_{};

    static constexpr core::u32 kMaxBuildWorkers = 8u;

    std::vector<core::u32>       cell_counts_;
    std::vector<core::u32>       cell_start_;
    std::vector<core::u32>       cell_end_;
    std::vector<core::u32>       cell_cursor_;
    std::vector<core::u32>       worker_counts_; // kMaxBuildWorkers * total_cells_ (pre-allocated in init)
    std::vector<core::f32>       layer_max_radius_;
    std::vector<core::f32>       worker_layer_max_radius_; // kMaxBuildWorkers * num_layers
    std::vector<core::u32>       entity_cell_;

    std::vector<core::f32>       sorted_x_; // padded by +8 for safe branchless AVX2/NEON tail loads
    std::vector<core::f32>       sorted_z_; // padded by +8 for safe branchless AVX2/NEON tail loads
    std::vector<SortedEntityAux> sorted_aux_;
};

// Obstacle height / occlusion bitmap grid for bit-exact integer Amanatides-Woo DDA LOS & Fog-of-War.
struct OccluderGrid2D {
    core::f32 origin_x      = 0.0f;
    core::f32 origin_z      = 0.0f;
    core::f32 cell_size     = 1.0f;
    core::f32 inv_cell_size = 1.0f;
    core::u32 width         = 0u;
    core::u32 height        = 0u;
    // Height/occlusion level per cell (0 = open, > viewer_height = blocks LOS).
    std::vector<core::u8> occluder_height;

    void init(core::u32 w, core::u32 h, core::f32 cell_sz,
              core::f32 ox = 0.0f, core::f32 oz = 0.0f) {
        width         = w;
        height        = h;
        cell_size     = (cell_sz > 1e-6f) ? cell_sz : 1.0f;
        inv_cell_size = 1.0f / cell_size;
        origin_x      = ox;
        origin_z      = oz;
        occluder_height.assign(static_cast<core::usize>(w) * static_cast<core::usize>(h), 0u);
    }

    void set_cell_height(core::u32 cx, core::u32 cz, core::u8 h) noexcept {
        if (cx < width && cz < height) {
            occluder_height[static_cast<core::usize>(cz) * width + cx] = h;
        }
    }

    void fill_rect(core::u32 x0, core::u32 z0, core::u32 x1, core::u32 z1, core::u8 h) noexcept {
        const core::u32 ex = (x1 < width) ? x1 : width;
        const core::u32 ez = (z1 < height) ? z1 : height;
        for (core::u32 z = z0; z < ez; ++z) {
            for (core::u32 x = x0; x < ex; ++x) {
                occluder_height[static_cast<core::usize>(z) * width + x] = h;
            }
        }
    }

    [[nodiscard]] core::usize word_count() const noexcept {
        return (static_cast<core::usize>(width) * static_cast<core::usize>(height) + 63u) / 64u;
    }
};

struct VisionObserver {
    core::f32 x             = 0.0f;
    core::f32 z             = 0.0f;
    core::f32 vision_radius = 12.0f;
    core::u8  viewer_height = 0u;
    core::u8  _pad0         = 0u;
    core::u16 _pad1         = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(VisionObserver);
static_assert(sizeof(VisionObserver) == 16, "VisionObserver must have zero implicit padding");

// Pure integer/fixed-point Amanatides-Woo DDA grid LOS test (0-bit identical across all ISAs).
// Returns true iff unobstructed line of sight exists from (x0, z0) to (x1, z1).
[[nodiscard]] bool raycast_grid_los(const OccluderGrid2D& grid,
                                    core::f32 x0, core::f32 z0,
                                    core::f32 x1, core::f32 z1,
                                    core::u8 viewer_height = 0u) noexcept;

// Computes bit-exact Fog-of-War visibility bitset (`out_vis_words` size >= grid.word_count()).
// Parallelized via DeterministicThreadPool (1T == 8T 0-bit exact via commutative/associative OR merge).
void compute_fog_of_war(const OccluderGrid2D& grid,
                        const VisionObserver* observers,
                        core::u32 observer_count,
                        core::u64* out_vis_words,
                        core::u32 num_threads = 1u,
                        core::DeterministicThreadPool* pool = nullptr);

// Pre-allocated scratch for zero-allocation Fog-of-War updates inside hot simulation ticks.
struct FogOfWarScratch {
    std::vector<core::u64> worker_words;
    core::u32              max_workers = 0u;
    core::usize            words_per_worker = 0u;

    void prepare(core::usize word_count, core::u32 workers) {
        if (workers == 0u) workers = 1u;
        if (workers > max_workers || word_count > words_per_worker) {
            max_workers      = workers;
            words_per_worker = word_count;
            worker_words.assign(static_cast<core::usize>(workers) * word_count, 0u);
        }
    }
};

void compute_fog_of_war_zero_alloc(const OccluderGrid2D& grid,
                                   const VisionObserver* observers,
                                   core::u32 observer_count,
                                   core::u64* out_vis_words,
                                   FogOfWarScratch& scratch,
                                   core::u32 num_threads = 1u,
                                   core::DeterministicThreadPool* pool = nullptr) noexcept;

struct CrowdAvoidanceConfig {
    core::f32 dt            = 1.0f / 60.0f;
    core::f32 time_horizon  = 1.5f;
    core::f32 neighbor_dist = 2.5f;
    core::u32 max_neighbors = kDefaultMaxNeighbors; // clamped to [1, kHardMaxNeighbors]
    core::f32 min_x         = -1e9f;
    core::f32 max_x         =  1e9f;
    core::f32 min_z         = -1e9f;
    core::f32 max_z         =  1e9f;
    core::u32 clamp_bounds  = 0u;
    core::u32 _pad0         = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(CrowdAvoidanceConfig);
static_assert(sizeof(CrowdAvoidanceConfig) == 40, "CrowdAvoidanceConfig must have zero implicit padding");

// Double-buffered SoA input/output view for deterministic planar ORCA crowd avoidance.
struct CrowdAvoidanceIO {
    core::u32        count = 0u;
    const core::f32* pos_x     = nullptr;
    const core::f32* pos_z     = nullptr;
    const core::f32* vel_x     = nullptr;
    const core::f32* vel_z     = nullptr;
    const core::f32* pref_vx   = nullptr;
    const core::f32* pref_vz   = nullptr;
    const core::f32* radii     = nullptr;
    const core::f32* max_speed = nullptr;
    const core::u16* layers    = nullptr; // optional (nullptr => all layer 0)

    core::f32*       out_vx    = nullptr;
    core::f32*       out_vz    = nullptr;
    core::f32*       out_pos_x = nullptr;
    core::f32*       out_pos_z = nullptr;
};

// Executes 1 deterministic planar ORCA step across `io.count` entities using `grid` (already built
// with positions, radii, layers, and velocities from the current frame).
// Strict read-only prev SoA -> disjoint indexed next SoA guarantees 1T == 8T == x86_64 == ARM64 0-bit parity.
// Returns false without writing outputs if configuration, counts, or spans are invalid.
// When cfg.dt == 0.0f, performs a zero-displacement no-advance step preserving input positions and velocities.
[[nodiscard]] bool step_crowd_avoidance_checked(const UniformSpatialGrid2D& grid,
                                                const CrowdAvoidanceIO& io,
                                                const CrowdAvoidanceConfig& cfg,
                                                core::u32 num_threads = 1u,
                                                core::DeterministicThreadPool* pool = nullptr) noexcept;

void step_crowd_avoidance(const UniformSpatialGrid2D& grid,
                          const CrowdAvoidanceIO& io,
                          const CrowdAvoidanceConfig& cfg,
                          core::u32 num_threads = 1u,
                          core::DeterministicThreadPool* pool = nullptr) noexcept;

// Standard FIPS 180-4 SHA-256 over explicit Little-Endian canonicalized crowd state + fog bitmap.
using Sha256Digest = std::array<core::u8, 32>;

[[nodiscard]] Sha256Digest compute_spatial_state_sha256(
    const core::f32* pos_x,
    const core::f32* pos_z,
    const core::f32* vel_x,
    const core::f32* vel_z,
    core::u32 entity_count,
    const core::u64* fog_words = nullptr,
    core::usize fog_word_count = 0u) noexcept;

[[nodiscard]] std::string sha256_to_hex(const Sha256Digest& digest);

} // namespace ae::sim::spatial
