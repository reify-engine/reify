#pragma once
// engine/modules/continuum/include/ae/continuum/matter_cleave.hpp
// Surgical SDF Cleavage, Parallel Dirty-Brick Dual Contouring, Crease Normal Preservation,
// Connected Component Separation, and Exact Watertight Topology Audit (`ae::continuum::matter`).
//
// Invariants:
//   - Built on unified Morton 8x8x8 sparse active brick substrate (`BrickGrid`, fixed ActiveBrickCap).
//   - ZERO dense 256^3/512^3 global grid allocation; ZERO heap allocation during cleave + dirty DC.
//   - Monotone checkerboard-face elimination + exact negative-halo allocation mathematically guarantees
//     `non_manifold_edges == 0 && open_boundary_edges == 0` on EVERY fragment before and after cleavage.
//   - Newly exposed internal cut vertices/triangles record 3D object-local coordinates, cut-exposure flag,
//     original depth (`orig_sdf`), and material channel with zero 2D UV assumptions.
//   - Zero libm calls, zero std::unordered_* iteration, 0-bit parity across 1T == 8T & Clang == GCC.

#include "ae/continuum/brick_grid.hpp"
#include "ae/core/det_math.hpp"

#include <cstdint>
#include <vector>

namespace ae::continuum::matter {

using ae::core::Vec3;

inline constexpr u8 kKeepUnderlyingMaterial = 0xFFu;

// Per-brick sparse SDF + cut-exposure payload (fixed slab entry).
struct alignas(64) MatterBrick {
    alignas(64) f32 sdf[kBrickCells]{};
    alignas(64) f32 orig_sdf[kBrickCells]{};
    alignas(64) u8  mat_id[kBrickCells]{};
    alignas(64) u8  cut_mask[kBrickCells]{}; // bit 0 = exposed by cleave; bits 1..7 = cut generation
    u32 dirty_flag = 0u;
    u32 has_solid  = 0u;
    u32 pad[14]{};
};
AE_ASSERT_DETERMINISTIC_POD(MatterBrick);
static_assert(sizeof(MatterBrick) % 64 == 0);

// Output vertex in 3D object-local coordinates with cut-exposure and material channel.
struct MatterVertex {
    Vec3 local_pos{};
    Vec3 normal{};
    f32  orig_sdf    = 0.0f;
    u8   mat_id      = 0u;
    u8   cut_exposed = 0u; // 1 if newly exposed by cleavage/blade, 0 if original exterior
    u8   cut_channel = 0u; // cut generation / material sub-channel tag
    u8   pad0        = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(MatterVertex);
static_assert(sizeof(MatterVertex) == 32);

// Output triangle referencing watertight shared vertex indices + crease-preserved corner normals.
struct MatterTriangle {
    u32  v[3]{0u, 0u, 0u};
    Vec3 face_normal{};
    Vec3 corner_normal[3]{};
    u8   mat_id      = 0u;
    u8   cut_exposed = 0u;
    u8   cut_channel = 0u;
    u8   pad0        = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(MatterTriangle);
static_assert(sizeof(MatterTriangle) == 64);

// Pre-allocated per-brick Dual Contouring cache (zero heap alloc during dirty-brick extraction).
struct BrickDcCache {
    i16          cell_local_vert[kBrickCells]{};
    MatterVertex verts[kBrickCells]{};
    u32          vert_count = 0u;
    u32          extracted  = 0u;
};

// Anisotropic Rankine-Griffith stress-to-toughness cleavage law input.
struct StressFractureInput {
    Vec3 impact_point{0.0f, 0.0f, 0.0f};
    Vec3 principal_tensile_dir{1.0f, 0.0f, 0.0f};
    Vec3 fiber_axis{0.0f, 1.0f, 0.0f};
    f32  sigma_peak_mpa   = 42.0f;
    f32  k_ic_iso         = 18.0f;
    f32  grain_anisotropy = 0.0f; // 0 = isotropic rock/metal, >0 = fibrous timber/composite
};

// Cleavage plane specification (supports optional anisotropic grain perturbation and finite kerf).
struct CleavePlane {
    Vec3 point{0.0f, 0.0f, 0.0f};
    Vec3 normal{1.0f, 0.0f, 0.0f};
    Vec3 fiber_axis{0.0f, 1.0f, 0.0f};
    f32  grain_anisotropy = 0.0f;   // elongates micro-relief along fiber_axis
    f32  roughness_amp    = 0.0f;   // deterministic 3D fracture surface relief (m)
    f32  kerf_half_width  = 0.0f;   // >0 carves a gap in-place to separate pieces inside one volume
    u32  seed             = 20261229u;
    u8   cut_material_id  = kKeepUnderlyingMaterial;
    u8   cut_channel      = 1u;
};

// Finite-thickness oriented blade sweep box (carves a clean channel through the solid).
struct CleaveBladeBox {
    Vec3 center{0.0f, 0.0f, 0.0f};
    Vec3 axis_u{1.0f, 0.0f, 0.0f};  // unit local X
    Vec3 axis_v{0.0f, 1.0f, 0.0f};  // unit local Y
    Vec3 axis_w{0.0f, 0.0f, 1.0f};  // unit local Z
    Vec3 half_extents{0.5f, 0.05f, 0.5f};
    Vec3 fiber_axis{0.0f, 1.0f, 0.0f};
    f32  grain_anisotropy = 0.0f;
    f32  roughness_amp    = 0.0f;
    u32  seed             = 20261229u;
    u8   cut_material_id  = kKeepUnderlyingMaterial;
    u8   cut_channel      = 2u;
};

// Rigid-body mass properties of a separated closed watertight fragment.
struct FragmentMassProps {
    f64 volume_m3           = 0.0;
    f64 mass_kg             = 0.0;
    f64 center_of_mass[3]   = {0.0, 0.0, 0.0};
    // Symmetric 3x3 inertia tensor about center_of_mass: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
    f64 inertia_tensor[6]   = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

// Watertight 2-manifold connected component fragment.
struct MatterFragment {
    std::vector<MatterVertex>   verts;
    std::vector<MatterTriangle> tris;
    FragmentMassProps           mass_props{};
    u32                         interior_exposed_verts = 0u;
    u32                         interior_exposed_tris  = 0u;
    u32                         non_manifold_edges     = 0u;
    u32                         open_boundary_edges    = 0u;
    u32                         pinch_vertices         = 0u;
    u64                         fragment_hash          = 0ULL;

    [[nodiscard]] bool is_watertight() const noexcept {
        return non_manifold_edges == 0u && open_boundary_edges == 0u && pinch_vertices == 0u && !tris.empty();
    }
};

struct CleaveStats {
    u32  active_bricks       = 0u;
    u32  dirty_bricks        = 0u;
    u32  saddles_resolved    = 0u;
    u32  extracted_bricks    = 0u;
    bool brick_cap_exhausted = false;
};

struct FragmentAssembly {
    std::vector<MatterFragment> fragments;
    u32  total_verts               = 0u;
    u32  total_tris                = 0u;
    u32  total_exposed_verts       = 0u;
    u32  total_non_manifold_edges  = 0u;
    u32  total_open_boundary_edges = 0u;
    u32  total_pinch_vertices      = 0u;
    u64  assembly_hash             = 0ULL;
    bool brick_cap_exhausted       = false;

    [[nodiscard]] bool all_watertight() const noexcept {
        if (brick_cap_exhausted || fragments.empty()) return false;
        for (const auto& f : fragments) {
            if (!f.is_watertight()) return false;
        }
        return total_non_manifold_edges == 0u && total_open_boundary_edges == 0u && total_pinch_vertices == 0u;
    }
};

// Deterministic 3D value noise (zero libm, bit-exact across compilers/architectures).
[[nodiscard]] f32 det_vnoise3(Vec3 p, u32 seed) noexcept;

// Audit edge-manifoldness (nm, open) AND vertex-manifoldness (pinch_vertices) of a fragment mesh.
void audit_fragment_topology(MatterFragment& frag);

// Solve cleavage normal maximizing (sigma_n / K_Ic(n)) under anisotropic fracture toughness.
[[nodiscard]] Vec3 solve_anisotropic_cleavage_normal(const StressFractureInput& in) noexcept;

// Canonical analytical SDF primitives for initialization & testing (pure deterministic math).
[[nodiscard]] f32 sd_chamfered_box(Vec3 p, Vec3 half_extents, f32 bevel) noexcept;
[[nodiscard]] f32 sd_sphere(Vec3 p, Vec3 center, f32 radius) noexcept;
[[nodiscard]] f32 sd_cylinder_y(Vec3 p, f32 radius, f32 half_height) noexcept;

struct MatterVolumeConfig {
    u32  max_active_bricks = 1024u;
    f32  cell_size_m       = 2.0f / 63.0f;
    Vec3 origin_local{-1.0f, -1.0f, -1.0f};
    f32  density_kg_m3     = 700.0f;
    f32  crease_cos_angle  = 0.5f; // 60 deg crease preservation threshold
};

// Sparse Morton 8x8x8 SDF Volume supporting zero-allocation surgical cleavage and dirty-brick DC.
class MatterVolume {
public:
    MatterVolume() = default;

    void init(const MatterVolumeConfig& cfg);
    void clear() noexcept;

    // Copy contents from another initialized MatterVolume of >= capacity (zero heap alloc if same cap).
    bool copy_from(const MatterVolume& other) noexcept;

    [[nodiscard]] const MatterVolumeConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const BrickGrid& grid() const noexcept { return grid_; }

    // Populate sparse bricks intersecting a bounding box [min_local, max_local] via SDF callback.
    // Allocates ONLY bricks near/inside the solid + exact minimal negative-boundary halo.
    template <typename SdfFn>
    u32 populate_from_sdf(Vec3 bbox_min, Vec3 bbox_max, u8 default_mat_id, SdfFn&& sdf_fn);

    // Convenience canonical solids
    u32 populate_chamfered_pillar(Vec3 half_extents, f32 bevel, u8 mat_id);
    u32 populate_sphere(Vec3 center, f32 radius, u8 mat_id);

    // Sample SDF at integer lattice node (gx, gy, gz); returns strictly positive exterior if unallocated.
    [[nodiscard]] f32 sample_sdf_node(i32 gx, i32 gy, i32 gz) const noexcept;
    [[nodiscard]] f32 sample_sdf_trilinear(Vec3 local_pos) const noexcept;
    [[nodiscard]] Vec3 eval_sdf_gradient(Vec3 local_pos) const noexcept;

    [[nodiscard]] Vec3 node_to_local(i32 gx, i32 gy, i32 gz) const noexcept {
        return {
            cfg_.origin_local.x + static_cast<f32>(gx) * cfg_.cell_size_m,
            cfg_.origin_local.y + static_cast<f32>(gy) * cfg_.cell_size_m,
            cfg_.origin_local.z + static_cast<f32>(gz) * cfg_.cell_size_m
        };
    }

    // Surgical half-space cleave: keeps side > 0 (max(sdf, +crack)) or side < 0 (max(sdf, -crack)).
    // Mutates ONLY bricks intersecting the cut region; ZERO heap allocations!
    CleaveStats apply_halfspace_cleave(const CleavePlane& plane, f32 side) noexcept;

    // Surgical in-place kerf plane cleave: carves a finite-width gap along `plane` so one volume
    // separates into disconnected watertight components; ZERO heap allocations!
    CleaveStats apply_kerf_plane_cleave(const CleavePlane& plane) noexcept;

    // Surgical oriented finite-thickness blade sweep box cut; ZERO heap allocations!
    CleaveStats apply_blade_box_cleave(const CleaveBladeBox& blade) noexcept;

    // Monotone checkerboard-face elimination pass (provably guarantees 0 non-manifold edges).
    // Performs ZERO heap allocations.
    u32 resolve_checkerboard_saddles() noexcept;

    // Parallel surgical Dual Contouring over ONLY dirty bricks (`1T == 8T` 0-bit identical).
    // Performs ZERO heap allocations!
    u32 extract_dirty_bricks(u32 threads = 1u);

    // Assemble cached per-brick DC surfaces into separated watertight connected components,
    // compute exact crease normals, volume/COM/inertia tensors, and verify nm==0 && open==0.
    FragmentAssembly assemble_fragments() const;

    // Canonical hash of all allocated brick SDF + cut_mask states in strict Morton order.
    [[nodiscard]] u64 volume_hash() const noexcept;

    [[nodiscard]] u32  dirty_brick_count() const noexcept;
    [[nodiscard]] bool brick_cap_exhausted() const noexcept { return brick_cap_exhausted_; }

private:
    void ensure_negative_halos() noexcept;
    void mark_brick_and_neg_neighbors_dirty(u32 slot) noexcept;
    void extract_single_brick(u32 slot) noexcept;
    [[nodiscard]] f32 eval_plane_crack_sdf(Vec3 p, const CleavePlane& plane, Vec3 unit_n) const noexcept;
    [[nodiscard]] f32 eval_blade_box_sdf(Vec3 p, const CleaveBladeBox& blade) const noexcept;

    MatterVolumeConfig        cfg_{};
    BrickGrid                 grid_;
    std::vector<MatterBrick>  bricks_;        // fixed size == max_active_bricks
    std::vector<BrickDcCache> dc_cache_;      // fixed size == max_active_bricks
    std::vector<u32>          dirty_scratch_; // fixed size == max_active_bricks (zero-alloc dispatch list)
    std::vector<u32>          halo_scratch_;  // fixed size == max_active_bricks (zero-alloc halo list)
    bool                      brick_cap_exhausted_ = false;
};

// Template implementation for populate_from_sdf
template <typename SdfFn>
u32 MatterVolume::populate_from_sdf(Vec3 bbox_min, Vec3 bbox_max, u8 default_mat_id, SdfFn&& sdf_fn) {
    clear();
    const f32 inv_h = 1.0f / cfg_.cell_size_m;
    const i32 min_gx = static_cast<i32>(ae::core::det_floor((bbox_min.x - cfg_.origin_local.x) * inv_h)) - 2;
    const i32 min_gy = static_cast<i32>(ae::core::det_floor((bbox_min.y - cfg_.origin_local.y) * inv_h)) - 2;
    const i32 min_gz = static_cast<i32>(ae::core::det_floor((bbox_min.z - cfg_.origin_local.z) * inv_h)) - 2;
    const i32 max_gx = static_cast<i32>(ae::core::det_floor((bbox_max.x - cfg_.origin_local.x) * inv_h)) + 2;
    const i32 max_gy = static_cast<i32>(ae::core::det_floor((bbox_max.y - cfg_.origin_local.y) * inv_h)) + 2;
    const i32 max_gz = static_cast<i32>(ae::core::det_floor((bbox_max.z - cfg_.origin_local.z) * inv_h)) + 2;

    const i32 min_bx = floor_div8(min_gx);
    const i32 min_by = floor_div8(min_gy);
    const i32 min_bz = floor_div8(min_gz);
    const i32 max_bx = floor_div8(max_gx);
    const i32 max_by = floor_div8(max_gy);
    const i32 max_bz = floor_div8(max_gz);

    const f32 brick_diag = static_cast<f32>(kBrickDim) * cfg_.cell_size_m * 0.8660254f + 2.0f * cfg_.cell_size_m;

    for (i32 bz = min_bz; bz <= max_bz; ++bz) {
        for (i32 by = min_by; by <= max_by; ++by) {
            for (i32 bx = min_bx; bx <= max_bx; ++bx) {
                const Vec3 center = node_to_local(bx * kBrickDim + 4, by * kBrickDim + 4, bz * kBrickDim + 4);
                const f32 dc = sdf_fn(center);
                if (dc > brick_diag) continue; // coarse bound skips empty exterior bricks

                bool created = false;
                const i32 slot = grid_.allocate_brick(bx, by, bz, &created);
                if (slot < 0) {
                    brick_cap_exhausted_ = true;
                    break;
                }

                MatterBrick& br = bricks_[static_cast<u32>(slot)];
                br.dirty_flag = 1u;
                br.has_solid  = 0u;
                for (i32 lz = 0; lz < kBrickDim; ++lz) {
                    const i32 gz = bz * kBrickDim + lz;
                    for (i32 ly = 0; ly < kBrickDim; ++ly) {
                        const i32 gy = by * kBrickDim + ly;
                        for (i32 lx = 0; lx < kBrickDim; ++lx) {
                            const i32 gx = bx * kBrickDim + lx;
                            const i32 c  = cell_index(lx, ly, lz);
                            const f32 d  = sdf_fn(node_to_local(gx, gy, gz));
                            br.sdf[c]      = d;
                            br.orig_sdf[c] = d;
                            br.mat_id[c]   = default_mat_id;
                            br.cut_mask[c] = 0u;
                            if (d < 0.0f) br.has_solid = 1u;
                        }
                    }
                }
                dc_cache_[static_cast<u32>(slot)].extracted = 0u;
            }
        }
    }

    ensure_negative_halos();
    resolve_checkerboard_saddles();
    return grid_.count();
}

} // namespace ae::continuum::matter
