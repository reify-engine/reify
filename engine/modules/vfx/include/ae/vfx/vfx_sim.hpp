#pragma once
// ae/vfx/vfx_sim.hpp — Wave 4 C22 Deterministic CPU SIMD VFX Simulator
// - 100,000-particle SoA pool with portable AVX2 + ARM64 NEON + Scalar 0-bit identical integration
// - 0 libm calls, -ffp-contract=off, 0 runtime heap allocations per tick
// - 1T == 8T 0-bit identical via fixed-chunk DeterministicThreadPool static-range dispatch
// - 256 Catmull-Rom / Hermite spline ribbon trails with automatic teleport discontinuity cuts
// - 4,096 OBB projected decals with normal-angle attenuation & causal provenance tags

#include "ae/core/prng.hpp"
#include "ae/core/thread_pool.hpp"
#include "ae/vfx/vfx_types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ae::vfx {

// =========================================================================
// 1. 100,000-Particle Deterministic SIMD SoA Pool
// =========================================================================
class ParticleSystemSoA {
public:
    explicit ParticleSystemSoA(uint32_t capacity = kDefaultMaxParticles);

    void reset(uint64_t master_seed = 0xC2201000ULL);
    void set_force_field(const ForceFieldDesc& field) noexcept { field_ = field; }
    [[nodiscard]] const ForceFieldDesc& force_field() const noexcept { return field_; }

    // Register a deterministic emitter; returns emitter_id [0..kMaxEmitters-1] or UINT32_MAX if full.
    uint32_t add_emitter(const EmitterDesc& desc);
    void     update_emitter(uint32_t emitter_id, const EmitterDesc& desc);
    void     trigger_burst(uint32_t emitter_id, uint32_t count);
    void     clear_emitters() noexcept;

    // Advance 1 deterministic tick (0 heap allocations, 1T == 8T 0-bit exact!).
    // If force_scalar == true, runs the scalar reference path (used in tests to verify SIMD == Scalar 0-bit).
    void step(float dt, uint32_t num_threads = 1u,
              ae::core::DeterministicThreadPool* pool = nullptr,
              bool force_scalar = false);

    // Compact GPU instances built deterministically in ascending slot order during step().
    [[nodiscard]] const std::vector<VfxParticleInstanceGpu>& gpu_instances() const noexcept { return gpu_instances_; }
    [[nodiscard]] uint32_t active_count() const noexcept { return active_count_; }
    [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] uint32_t emitter_count() const noexcept { return emitter_count_; }
    [[nodiscard]] const EmitterDesc& emitter_desc(uint32_t id) const noexcept { return emitters_[id].desc; }
    [[nodiscard]] uint32_t emitter_active_particles(uint32_t id) const noexcept {
        return (id < emitter_count_) ? emitter_live_counts_[id] : 0u;
    }
    [[nodiscard]] const std::array<float, 4>& emitter_world_bounds(uint32_t id) const noexcept {
        return emitter_bounds_[id]; // xyz center, w radius
    }

    // Direct read access to SoA state for bit-exact cross-architecture hashing
    [[nodiscard]] const std::vector<float>&    pos_x() const noexcept { return pos_x_; }
    [[nodiscard]] const std::vector<float>&    pos_y() const noexcept { return pos_y_; }
    [[nodiscard]] const std::vector<float>&    pos_z() const noexcept { return pos_z_; }
    [[nodiscard]] const std::vector<float>&    vel_x() const noexcept { return vel_x_; }
    [[nodiscard]] const std::vector<float>&    vel_y() const noexcept { return vel_y_; }
    [[nodiscard]] const std::vector<float>&    vel_z() const noexcept { return vel_z_; }
    [[nodiscard]] const std::vector<float>&    age()   const noexcept { return age_; }
    [[nodiscard]] const std::vector<uint8_t>&  alive() const noexcept { return alive_; }

    [[nodiscard]] uint64_t state_xxh3() const noexcept;

    // Exact total dynamically allocated backing bytes across all owned SoA, scratch, and GPU instance vectors.
    [[nodiscard]] std::size_t allocated_bytes() const noexcept;

private:
    struct EmitterState {
        EmitterDesc    desc{};
        ae::core::PCG64 rng{};
        float          emit_accum = 0.0f;
        uint32_t       pending_burst = 0u;
        uint32_t       active = 0u;
    };

    void integrate_chunk(uint32_t chunk_idx, float dt, float curl_time, bool force_scalar) noexcept;
    void spawn_particle_into_slot(uint32_t slot, uint32_t emitter_id, EmitterState& em) noexcept;

    uint32_t       capacity_      = kDefaultMaxParticles;
    uint32_t       num_chunks_    = 0u;
    uint32_t       active_count_  = 0u;
    uint32_t       emitter_count_ = 0u;
    uint64_t       master_seed_   = 0xC2201000ULL;
    float          sim_time_      = 0.0f;
    ForceFieldDesc field_{};

    // 64-byte-friendly SoA arrays (padded to multiple of 8 for branchless AVX2/NEON loads)
    uint32_t              padded_cap_ = 0u;
    std::vector<float>    pos_x_, pos_y_, pos_z_;
    std::vector<float>    vel_x_, vel_y_, vel_z_;
    std::vector<float>    age_, inv_life_;
    std::vector<float>    rot_, spin_;
    std::vector<float>    size_scale_, soft_radius_;
    std::vector<uint16_t> emitter_idx_;
    std::vector<uint8_t>  alive_;
    std::vector<uint8_t>  style_;

    // Pre-allocated deterministic chunk scratch & free-slot stack (0 runtime allocations!)
    std::vector<uint32_t>               chunk_alive_counts_;
    std::vector<uint32_t>               chunk_alive_offsets_;
    std::vector<uint32_t>               chunk_dead_counts_;
    std::vector<uint32_t>               chunk_dead_offsets_;
    std::vector<uint32_t>               chunk_newly_dead_slots_; // padded_cap_
    std::vector<uint32_t>               free_slots_;             // capacity_
    uint32_t                            free_top_ = 0u;
    std::vector<VfxParticleInstanceGpu> staging_gpu_;            // padded_cap_
    std::vector<VfxParticleInstanceGpu> gpu_instances_;          // compacted active_count_

    std::array<EmitterState, kMaxEmitters>        emitters_{};
    std::array<uint32_t, kMaxEmitters>            emitter_live_counts_{};
    std::array<std::array<float, 4>, kMaxEmitters> emitter_bounds_{};
};

// =========================================================================
// 2. 256 Catmull-Rom / Hermite Spline Ribbon Trail Pool
// =========================================================================
class RibbonTrailPool {
public:
    RibbonTrailPool();

    void reset();
    uint32_t create_ribbon(const RibbonDesc& desc);
    void     update_ribbon_desc(uint32_t ribbon_id, const RibbonDesc& desc);

    // Append a new world control point from a skeletal bone matrix or projectile state.
    // Automatically inserts a discontinuity break if distance > desc.teleport_break_m.
    void push_sample(uint32_t ribbon_id,
                     const float pos[3],
                     const float side_axis[3],
                     float width_scale = 1.0f,
                     bool force_break = false) noexcept;

    // Convenience: directly sample from a 3x4 row-major bone transform (column 0 = side axis, col 3 = pos).
    void push_bone_sample(uint32_t ribbon_id, const ae::core::Mat3x4& bone_world,
                          float width_scale = 1.0f, bool force_break = false) noexcept;

    // Advance ages, expire old samples, and subdivide all active trails via Catmull-Rom splines (0 heap allocs!).
    void step_and_build(float dt, uint32_t num_threads = 1u,
                        ae::core::DeterministicThreadPool* pool = nullptr,
                        uint32_t causal_slot_base = 0u);

    [[nodiscard]] uint32_t ribbon_count() const noexcept { return ribbon_count_; }
    [[nodiscard]] const RibbonDesc& ribbon_desc(uint32_t id) const noexcept { return ribbons_[id].desc; }
    [[nodiscard]] uint32_t ribbon_sample_count(uint32_t id) const noexcept {
        return (id < ribbon_count_) ? ribbons_[id].count : 0u;
    }
    [[nodiscard]] uint32_t ribbon_vertex_count(uint32_t id) const noexcept {
        return (id < ribbon_count_) ? per_ribbon_vcount_[id] : 0u;
    }
    [[nodiscard]] const std::array<float, 4>& ribbon_world_bounds(uint32_t id) const noexcept {
        return per_ribbon_bounds_[id];
    }

    [[nodiscard]] const std::vector<VfxRibbonVertexGpu>& gpu_vertices() const noexcept { return gpu_verts_; }
    [[nodiscard]] const std::vector<uint32_t>&           gpu_indices()  const noexcept { return gpu_indices_; }
    [[nodiscard]] uint32_t total_vertex_count() const noexcept { return total_verts_; }
    [[nodiscard]] uint32_t total_index_count()  const noexcept { return total_indices_; }
    [[nodiscard]] size_t   allocated_bytes()    const noexcept;
    [[nodiscard]] uint64_t state_xxh3() const noexcept;

private:
    struct ControlPoint {
        float    pos[3]       = {0.0f, 0.0f, 0.0f};
        float    side[3]      = {1.0f, 0.0f, 0.0f};
        float    width        = 0.25f;
        float    age          = 0.0f;
        uint32_t break_before = 0u;
    };

    struct RibbonState {
        RibbonDesc desc{};
        std::array<ControlPoint, kRibbonMaxControlPts> ring{};
        uint32_t head  = 0u; // Oldest sample index
        uint32_t count = 0u; // Active sample count [0..kRibbonMaxControlPts]
        uint32_t active = 0u;
    };

    static constexpr uint32_t kMaxVertsPerRibbon   = kRibbonMaxControlPts * kRibbonMaxSubdivSteps * 2u;
    static constexpr uint32_t kMaxIndicesPerRibbon = kRibbonMaxControlPts * kRibbonMaxSubdivSteps * 6u;

    void build_single_ribbon(uint32_t ridx, float dt, uint32_t causal_slot_base) noexcept;

    uint32_t ribbon_count_  = 0u;
    uint32_t total_verts_   = 0u;
    uint32_t total_indices_ = 0u;

    std::vector<RibbonState>                      ribbons_;
    std::vector<VfxRibbonVertexGpu>               scratch_verts_;
    std::vector<uint32_t>                         scratch_indices_;
    std::array<uint32_t, kMaxRibbons>             per_ribbon_vcount_{};
    std::array<uint32_t, kMaxRibbons>             per_ribbon_icount_{};
    std::array<uint32_t, kMaxRibbons>             per_ribbon_voff_{};
    std::array<uint32_t, kMaxRibbons>             per_ribbon_ioff_{};
    std::array<std::array<float, 4>, kMaxRibbons> per_ribbon_bounds_{};

    std::vector<VfxRibbonVertexGpu>               gpu_verts_;
    std::vector<uint32_t>                         gpu_indices_;
};

// =========================================================================
// 3. 4,096 Projected OBB Decal Volume Pool
// =========================================================================
class ProjectedDecalPool {
public:
    ProjectedDecalPool();

    void reset();
    // Spawn a projected decal OBB; returns slot index [0..kMaxDecals-1] (deterministic ring recycle if full).
    uint32_t spawn_decal(const DecalDesc& desc);
    void     step(float dt, uint32_t causal_slot_base = 0u);

    [[nodiscard]] const std::vector<VfxDecalGpu>& gpu_decals() const noexcept { return gpu_decals_; }
    [[nodiscard]] uint32_t active_count() const noexcept { return active_count_; }
    [[nodiscard]] uint32_t slot_count()   const noexcept { return slot_count_; }
    [[nodiscard]] const DecalDesc& slot_desc(uint32_t idx) const noexcept { return slots_[idx].desc; }
    [[nodiscard]] bool slot_alive(uint32_t idx) const noexcept { return idx < slot_count_ && slots_[idx].alive != 0u; }
    [[nodiscard]] float slot_effective_alpha(uint32_t idx) const noexcept {
        return (idx < slot_count_) ? slots_[idx].effective_alpha : 0.0f;
    }
    [[nodiscard]] size_t   allocated_bytes() const noexcept;
    [[nodiscard]] uint64_t state_xxh3() const noexcept;

private:
    struct DecalSlot {
        DecalDesc desc{};
        float     world_from_decal[16] = {};
        float     world_to_decal[16]   = {};
        float     unit_normal[3]       = {0.0f, 1.0f, 0.0f};
        float     age                  = 0.0f;
        float     effective_alpha      = 0.0f;
        uint32_t  alive                = 0u;
    };

    static void build_decal_matrices(const DecalDesc& d,
                                     float out_wfd[16],
                                     float out_wtd[16],
                                     float out_unit_nrm[3]) noexcept;

    std::vector<DecalSlot>   slots_;
    std::vector<VfxDecalGpu> gpu_decals_;
    uint32_t                 slot_count_   = 0u;
    uint32_t                 next_recycle_ = 0u;
    uint32_t                 active_count_ = 0u;
};

// =========================================================================
// 4. Unified Deterministic VFX World (100k Particles + 256 Ribbons + 4,096 Decals)
// =========================================================================
struct VfxCausalSlotEntry {
    VfxItemKind kind            = VfxItemKind::ParticleEmitter;
    uint32_t    item_id         = 0u;
    uint32_t    entity_id       = 0u;
    uint64_t    cause_event_id  = 0u;
    uint64_t    cause_tick      = 0u;
    uint32_t    active_elements = 0u; // active particles / ribbon verts / 1 for alive decal
    float       max_alpha       = 0.0f;
    float       bound_center[3] = {0.0f, 0.0f, 0.0f};
    float       bound_radius    = 0.0f;
};

class VfxWorld {
public:
    explicit VfxWorld(uint32_t max_particles = kDefaultMaxParticles);

    void reset(uint64_t master_seed = 0xC2201000ULL);
    void step(float dt, uint32_t num_threads = 1u,
              ae::core::DeterministicThreadPool* pool = nullptr,
              bool force_scalar = false);

    [[nodiscard]] ParticleSystemSoA&       particles() noexcept { return particles_; }
    [[nodiscard]] const ParticleSystemSoA& particles() const noexcept { return particles_; }
    [[nodiscard]] RibbonTrailPool&         ribbons()   noexcept { return ribbons_; }
    [[nodiscard]] const RibbonTrailPool&   ribbons()   const noexcept { return ribbons_; }
    [[nodiscard]] ProjectedDecalPool&      decals()    noexcept { return decals_; }
    [[nodiscard]] const ProjectedDecalPool& decals()   const noexcept { return decals_; }

    // Deterministic causal table assigning compact 16-bit causal_slot to every emitter, ribbon, and decal
    [[nodiscard]] const std::vector<VfxCausalSlotEntry>& causal_slots() const noexcept { return causal_slots_; }

    // Bit-exact SHA-256 hex digest over all active particles + ribbons + decals GPU buffers (pure C++ SHA-256, 0 external deps!)
    [[nodiscard]] size_t      allocated_bytes() const noexcept;
    [[nodiscard]] std::string compute_buffers_sha256_hex() const;
    [[nodiscard]] uint64_t    compute_state_xxh3() const noexcept;

private:
    void rebuild_causal_slots() noexcept;

    ParticleSystemSoA               particles_;
    RibbonTrailPool                 ribbons_;
    ProjectedDecalPool              decals_;
    std::vector<VfxCausalSlotEntry> causal_slots_;
};

// Pure deterministic C++ SHA-256 (0 OpenSSL dependency so CPU-only ARM64 checks link with ae_core only)
[[nodiscard]] std::string sha256_hex_bytes(const void* data, size_t len);

} // namespace ae::vfx
