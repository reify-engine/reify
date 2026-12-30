#pragma once
// engine/modules/continuum/include/ae/continuum/elemental_field.hpp
// Scriptless Multiphysics Conservation Field (`ae::continuum::field`).
//
// Governing Laws (0 lines of interaction if-else scripts):
//   - Built directly on Morton 8x8x8 sparse active brick substrate (`BrickGrid`) with fixed
//     ActiveBrickCap slab pool (ZERO heap allocations during step()) and equilibrium hibernation.
//   - Exact face-flux antisymmetry (F_{i->j} = -F_{j->i}) for mass (water/ice/vapor/oxygen),
//     charge (Kirchhoff Current Law with harmonic-mean interface conductance), and thermal/latent energy.
//   - Coupled water-dependent electrical conductivity -> 3x timescale-split KCL elliptic relaxation
//     -> Joule heating (Q = I^2 R dt) -> Fourier + antisymmetric Boussinesq heat transfer
//     -> Arrhenius combustion (fuel + oxygen + T > T_ign) -> latent-heat phase change (ice <-> water <-> vapor).
//   - Zero libm calls, zero atomicAdd(float), zero std::unordered_* iteration, 1T == 8T 0-bit parity.

#include "ae/continuum/brick_grid.hpp"

#include <cstdint>
#include <vector>

namespace ae::continuum::field {

// Genre-neutral constitutive material tensor (32B POD)
struct ConstitutiveMaterial {
    f32 thermal_diffusivity;   // effective thermal transport coefficient
    f32 base_conductivity_s_m; // dry electrical conductivity (S/m)
    f32 wet_conductivity_s_m;  // additional conductivity per unit liquid water fraction (S/m)
    f32 ignition_temp_k;       // combustion activation temperature (K)
    f32 combustion_enthalpy;   // thermal energy release per unit fuel mass (C_p * K)
    f32 heat_capacity;         // relative volumetric heat capacity C_p
    f32 porosity;              // [0..1] 0 = impermeable barrier
    f32 pad0;
};
AE_ASSERT_DETERMINISTIC_POD(ConstitutiveMaterial);
static_assert(sizeof(ConstitutiveMaterial) == 32);

enum MaterialClass : u8 {
    MAT_POROUS_MEDIUM       = 0u, // permeable air/soil medium (electrolyte water conducts)
    MAT_IMPERMEABLE_SOLID   = 1u, // impermeable ceramic/stone barrier
    MAT_RESISTIVE_CONDUCTOR = 2u, // metallic resistive conductor (P = I^2 R load)
    MAT_COMBUSTIBLE_SOLID   = 3u, // porous carbonaceous/fibrous combustible solid
    MAT_COUNT               = 4u,
};

inline constexpr u8 kDirichletFixedPotential  = 0x01u;
inline constexpr u8 kDirichletFixedTemp       = 0x02u;
inline constexpr u8 kDirichletWaterSource     = 0x04u;
inline constexpr u8 kDirichletAmbientOxygen   = 0x08u;
inline constexpr u8 kDirichletProbeRegion     = 0x10u; // generic telemetry probe mask (zero hardcoded coords in core)

inline constexpr ConstitutiveMaterial kDefaultMaterials[MAT_COUNT] = {
    // diff,  base_sig, wet_sig, T_ign,   dH_comb,  C_p,  porosity, pad
    { 0.08f,  0.001f,   22.0f,   9999.0f, 0.0f,     1.0f, 1.0f,     0.0f }, // MAT_POROUS_MEDIUM
    { 0.14f,  0.0001f,  0.5f,    9999.0f, 0.0f,     1.8f, 0.0f,     0.0f }, // MAT_IMPERMEABLE_SOLID
    { 0.45f,  2.5f,     2.5f,    9999.0f, 0.0f,     1.2f, 0.15f,    0.0f }, // MAT_RESISTIVE_CONDUCTOR
    { 0.12f,  0.0005f,  4.0f,    395.0f,  2600.0f,  1.1f, 0.85f,    0.0f }, // MAT_COMBUSTIBLE_SOLID
};

// Double-buffered SoA 8x8x8 Field Brick (15,360 B = 240 cache lines)
struct alignas(64) FieldBrick {
    alignas(64) f32 water_mass[kBrickCells]{};    // liquid water mass fraction [0..2]
    alignas(64) f32 ice_mass[kBrickCells]{};      // solid ice mass fraction [0..2]
    alignas(64) f32 vapor_mass[kBrickCells]{};    // vapor/exhaust mass fraction [0..2]
    alignas(64) f32 fuel[kBrickCells]{};          // combustible solid mass [0..2]
    alignas(64) f32 oxygen[kBrickCells]{};        // local O2 concentration [0..1]
    alignas(64) f32 temperature_k[kBrickCells]{}; // temperature (K)
    alignas(64) f32 potential_v[kBrickCells]{};   // electric potential (V)
    alignas(64) u8  mat_id[kBrickCells]{};
    alignas(64) u8  dirichlet_flags[kBrickCells]{};
};
AE_ASSERT_DETERMINISTIC_POD(FieldBrick);
static_assert(sizeof(FieldBrick) == 15360);
static_assert(sizeof(FieldBrick) % 64 == 0);

struct ElementalFieldConfig {
    BrickPoolConfig pool{};
    f32 ambient_temp_k       = 270.15f; // -3 C sub-zero ambient (ice stable unless heated!)
    f32 melt_temp_k          = 273.15f;
    f32 boil_temp_k          = 373.15f;
    f32 latent_melt_k        = 120.0f;  // C_p * K per unit H2O fusion
    f32 latent_boil_k        = 260.0f;  // C_p * K per unit H2O vaporization
    f32 gravity_flow         = 0.38f;
    f32 lateral_flow         = 0.14f;
    f32 vapor_rise           = 0.32f;
    f32 vapor_diffuse        = 0.08f;
    f32 oxygen_diffuse       = 0.12f;
    f32 buoyancy_heat_coeff  = 0.24f;   // antisymmetric Boussinesq vertical heat transport
    f32 ambient_cooling_rate = 0.010f;  // 0.0f for adiabatic closed conservation mode
    f32 joule_scale          = 0.0052f; // P = I^2 R -> thermal energy
    f32 o2_stoich_ratio      = 0.35f;   // O2 consumed per unit fuel burned
    f32 max_water_mass       = 2.0f;
    f32 max_vapor_mass       = 2.0f;
    u32 kcl_subsweeps        = 3u;
    bool open_top_vent       = true;    // false for closed-box conservation verification
    bool enable_hibernation  = true;
};

struct FieldTelemetry {
    f64 total_water_mass    = 0.0;
    f64 total_ice_mass      = 0.0;
    f64 total_vapor_mass    = 0.0;
    f64 total_h2o_mass      = 0.0; // water + ice + vapor
    f64 total_fuel_mass     = 0.0;
    f64 total_oxygen_mass   = 0.0;
    f64 total_thermal_energy = 0.0; // sum(C_p * T)
    f64 total_latent_energy  = 0.0; // sum(L_f * water + (L_f + L_v) * vapor)
    f64 total_conserved_energy = 0.0; // thermal + latent
    f64 kcl_flux_antisymmetry_error = 0.0; // |sum_{faces} (I_{i->j} + I_{j->i})|
    f32 peak_temp_k         = 0.0f;
    f32 max_potential_in_fuel_v = 0.0f;
    f32 max_water_in_gap    = 0.0f;
    u32 burning_cells       = 0u;
    u32 active_bricks       = 0u;
    u32 dormant_bricks      = 0u;
    u32 last_substeps       = 0u;
    u32 cfl_clamped_steps   = 0u;
    bool last_cfl_clamped   = false;
};

class ElementalField {
public:
    ElementalField() = default;

    void init(const ElementalFieldConfig& cfg);
    void clear() noexcept;

    [[nodiscard]] const ElementalFieldConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const BrickGrid& grid() const noexcept { return grid_; }
    [[nodiscard]] BrickGrid&       grid() noexcept { return grid_; }

    // Allocate a brick grid of dimensions [0..nbx) x [0..nby) x [0..nbz) within ActiveBrickCap.
    u32 allocate_box_bricks(i32 nbx, i32 nby, i32 nbz, bool enable_periodic_x_seam = false);

    // Allocate a single brick at (bx, by, bz) initialized to ambient temperature & oxygen.
    i32 allocate_brick(i32 bx, i32 by, i32 bz) noexcept;

    // Reset all allocated bricks to ambient temperature & oxygen defaults and clear forced-active flags.
    void reset_defaults() noexcept;

    // Seed a closed adiabatic multi-phase box (no Dirichlet sources, cooling=0, open_top_vent=false)
    // for strict mass, energy, and KCL antisymmetry conservation proofs.
    void seed_closed_conservation_box();

    // Direct cell access (wakes brick and neighbors on write).
    [[nodiscard]] const FieldBrick& curr_brick(u32 slot) const noexcept { return curr_[slot]; }
    [[nodiscard]] FieldBrick&       edit_brick(u32 slot) noexcept;

    // Advance coupled multiphysics PDE by `dt` using `threads` workers (1T == 8T 0-bit identical).
    // Performs ZERO heap allocations!
    void step(f32 dt, u32 threads = 1u);

    // Returns false if the most recent step() clamped CFL substeps at the safety cap (1024).
    [[nodiscard]] bool step_checked(f32 dt, u32 threads = 1u) {
        step(dt, threads);
        return !last_cfl_clamped_;
    }

    [[nodiscard]] bool last_step_cfl_clamped() const noexcept { return last_cfl_clamped_; }
    [[nodiscard]] u32  last_step_substeps() const noexcept { return last_substeps_; }
    [[nodiscard]] u32  total_cfl_clamped_steps() const noexcept { return cfl_clamped_steps_; }

    // Sync `next_` = `curr_` and reconcile canonical brick state counts (call after manual bulk edits).
    void sync_buffers() noexcept;

    // Deterministic binary snapshot serialization/deserialization (0-bit hash equality on restore
    // and across subsequent steps, atomic fail-closed validation).
    [[nodiscard]] bool save_snapshot(std::vector<u8>& out_bytes) const;
    [[nodiscard]] bool load_snapshot(const u8* data, usize len);
    [[nodiscard]] bool load_snapshot(const std::vector<u8>& bytes) {
        return load_snapshot(bytes.data(), bytes.size());
    }

    [[nodiscard]] FieldTelemetry measure() const noexcept;
    [[nodiscard]] u64 state_hash() const noexcept;

private:
    void init_brick_defaults(u32 slot) noexcept;
    void wake_dormant_flux_neighbors() noexcept;
    void fetch_face_neighbor(u32 slot, i32 lx, i32 ly, i32 lz, u32 face,
                             f32& w, f32& ic, f32& vap, f32& fl, f32& o2, f32& T, f32& V,
                             u8& mat) const noexcept;
    void step_voltage_range(u32 order_begin, u32 order_end) noexcept;
    void step_brick_range(u32 order_begin, u32 order_end, f32 dt) noexcept;

    ElementalFieldConfig    cfg_{};
    BrickGrid               grid_;
    std::vector<FieldBrick> curr_;
    std::vector<FieldBrick> next_;
    std::vector<f32>        brick_max_delta_;
    std::vector<u8>         brick_boundary_mask_;
    std::vector<u32>        newly_dormant_scratch_;
    u32                     last_substeps_     = 0u;
    u32                     cfl_clamped_steps_ = 0u;
    bool                    last_cfl_clamped_  = false;
};

} // namespace ae::continuum::field
