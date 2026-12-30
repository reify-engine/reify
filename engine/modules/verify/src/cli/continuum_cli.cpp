// engine/modules/verify/src/cli/continuum_cli.cpp
// Self-registering `reify continuum` CLI subcommand (`reify.continuum/1`).
// Runs surgical watertight cleavage (`--cleave-check`), 5-stage scriptless multiphysics chain
// (`--field-chain`), or JSON-specified continuum scenarios (`--spec <spec.json>`).
// Zero edits to main.cpp (registers automatically via CliCommandRegistrar).

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/cli_parse.hpp"
#include "ae/json.hpp"

#if defined(AE_CLI_HAS_CONTINUUM)
#include "ae/continuum/continuum.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ae::verify {

namespace {

#if defined(AE_CLI_HAS_CONTINUUM)

std::string hexU64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

enum class CleaveMode : uint32_t {
    Plane  = 0u,
    Blade  = 1u,
    Double = 2u,
};

CleaveMode parseCleaveModeStrict(const std::string& mode) {
    if (mode == "plane")  return CleaveMode::Plane;
    if (mode == "blade")  return CleaveMode::Blade;
    if (mode == "double") return CleaveMode::Double;
    throw std::runtime_error("continuum: invalid --mode '" + mode + "' (expected plane, blade, or double)");
}

const char* cleaveModeName(CleaveMode m) noexcept {
    switch (m) {
        case CleaveMode::Plane:  return "plane";
        case CleaveMode::Blade:  return "blade";
        case CleaveMode::Double: return "double";
    }
    return "plane";
}

ae::core::Vec3 parseVec3Json(const Json& arr, ae::core::Vec3 fallback) {
    if (!arr.isArray() || arr.asArray().size() < 3u) return fallback;
    const auto& a = arr.asArray();
    return {
        static_cast<float>(a[0].asDouble()),
        static_cast<float>(a[1].asDouble()),
        static_cast<float>(a[2].asDouble())
    };
}

Json runCleaveScenario(uint32_t grid_res,
                       CleaveMode mode,
                       uint32_t threads,
                       const Json* cleave_spec) {
    using namespace ae::continuum::matter;
    using Clock = std::chrono::steady_clock;

    const uint64_t gbricks = static_cast<uint64_t>(grid_res / 8u);
    const uint64_t est_bricks = gbricks * gbricks * gbricks + 128ULL;
    MatterVolumeConfig cfg{};
    cfg.max_active_bricks = static_cast<uint32_t>(std::max<uint64_t>(512ULL, std::min<uint64_t>(est_bricks, 65536ULL)));
    cfg.cell_size_m       = 2.0f / static_cast<float>(std::max<uint32_t>(16u, grid_res) - 1u);
    cfg.origin_local      = {-1.0f, -1.0f, -1.0f};
    cfg.density_kg_m3     = 700.0f;

    if (cleave_spec && cleave_spec->isObject()) {
        if (cleave_spec->has("density_kg_m3")) {
            cfg.density_kg_m3 = static_cast<float>(cleave_spec->at("density_kg_m3").asDouble());
        }
        if (cleave_spec->has("max_active_bricks")) {
            cfg.max_active_bricks = parseStrictJsonU32Range(*cleave_spec, "max_active_bricks", "continuum", 16u, 65536u);
        }
    }

    MatterVolume vol;
    vol.init(cfg);
    vol.populate_chamfered_pillar({0.35f, 0.85f, 0.35f}, 0.04f, 3u);
    vol.extract_dirty_bricks(threads);
    const FragmentAssembly before = vol.assemble_fragments();

    StressFractureInput sfi{};
    sfi.impact_point          = {0.0f, 0.05f, 0.0f};
    sfi.principal_tensile_dir = {0.82f, 0.55f, 0.16f};
    sfi.fiber_axis            = {0.0f, 1.0f, 0.0f};
    sfi.sigma_peak_mpa        = 42.0f;
    sfi.k_ic_iso              = 18.0f;
    sfi.grain_anisotropy      = 0.65f;

    CleavePlane plane{};
    plane.point            = sfi.impact_point;
    plane.normal           = solve_anisotropic_cleavage_normal(sfi);
    plane.fiber_axis       = sfi.fiber_axis;
    plane.grain_anisotropy = 0.65f;
    plane.roughness_amp    = 0.030f;
    plane.kerf_half_width  = 1.1f * cfg.cell_size_m;
    plane.seed             = 20261229u;
    plane.cut_material_id  = 4u;
    plane.cut_channel      = 1u;

    if (cleave_spec && cleave_spec->isObject()) {
        if (cleave_spec->has("plane_point"))  plane.point  = parseVec3Json(cleave_spec->at("plane_point"), plane.point);
        if (cleave_spec->has("plane_normal")) plane.normal = parseVec3Json(cleave_spec->at("plane_normal"), plane.normal);
        if (cleave_spec->has("fiber_axis"))   plane.fiber_axis = parseVec3Json(cleave_spec->at("fiber_axis"), plane.fiber_axis);
        if (cleave_spec->has("grain_anisotropy")) plane.grain_anisotropy = static_cast<float>(cleave_spec->at("grain_anisotropy").asDouble());
        if (cleave_spec->has("roughness_amp"))    plane.roughness_amp    = static_cast<float>(cleave_spec->at("roughness_amp").asDouble());
        if (cleave_spec->has("kerf_half_width"))  plane.kerf_half_width  = static_cast<float>(cleave_spec->at("kerf_half_width").asDouble());
    }

    CleaveStats st{};
    const auto t0 = Clock::now();
    if (mode == CleaveMode::Blade) {
        CleaveBladeBox blade{};
        blade.center          = plane.point;
        blade.axis_u          = {1.0f, 0.0f, 0.0f};
        blade.axis_v          = {0.0f, 1.0f, 0.0f};
        blade.axis_w          = {0.0f, 0.0f, 1.0f};
        blade.half_extents    = {0.70f, 1.25f * cfg.cell_size_m, 0.70f};
        blade.fiber_axis      = plane.fiber_axis;
        blade.grain_anisotropy = plane.grain_anisotropy;
        blade.roughness_amp   = 0.015f;
        blade.cut_material_id = 4u;
        blade.cut_channel     = 2u;
        st = vol.apply_blade_box_cleave(blade);
    } else {
        st = vol.apply_kerf_plane_cleave(plane);
        if (mode == CleaveMode::Double) {
            CleavePlane plane2 = plane;
            plane2.point       = {0.0f, -0.25f, 0.0f};
            plane2.normal      = {0.20f, 0.96f, 0.19f};
            plane2.seed        = 20261231u;
            plane2.cut_channel = 2u;
            const CleaveStats st2 = vol.apply_kerf_plane_cleave(plane2);
            st.dirty_bricks     += st2.dirty_bricks;
            st.saddles_resolved += st2.saddles_resolved;
        }
    }
    const auto t1 = Clock::now();
    st.extracted_bricks = vol.extract_dirty_bricks(threads);
    const auto t2 = Clock::now();
    const FragmentAssembly after = vol.assemble_fragments();
    const auto t3 = Clock::now();

    const double cleave_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double remesh_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double assemble_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    Json res = Json::object();
    res["mode"]                       = std::string(cleaveModeName(mode));
    res["grid_res"]                   = static_cast<uint64_t>(grid_res);
    res["threads"]                    = static_cast<uint64_t>(threads);
    res["active_bricks"]              = static_cast<uint64_t>(vol.grid().count());
    res["dirty_bricks"]               = static_cast<uint64_t>(st.dirty_bricks);
    res["extracted_bricks"]           = static_cast<uint64_t>(st.extracted_bricks);
    res["saddles_resolved"]           = static_cast<uint64_t>(st.saddles_resolved);
    res["before_watertight"]          = before.all_watertight();
    res["before_nm"]                  = static_cast<uint64_t>(before.total_non_manifold_edges);
    res["before_open"]                = static_cast<uint64_t>(before.total_open_boundary_edges);
    res["fragment_count"]             = static_cast<uint64_t>(after.fragments.size());
    res["watertight"]                 = after.all_watertight();
    res["brick_cap_exhausted"]        = after.brick_cap_exhausted;
    res["nm"]                         = static_cast<uint64_t>(after.total_non_manifold_edges);
    res["open"]                       = static_cast<uint64_t>(after.total_open_boundary_edges);
    res["pinch_vertices"]             = static_cast<uint64_t>(after.total_pinch_vertices);
    res["total_verts"]                = static_cast<uint64_t>(after.total_verts);
    res["total_tris"]                 = static_cast<uint64_t>(after.total_tris);
    res["total_interior_exposed_verts"] = static_cast<uint64_t>(after.total_exposed_verts);
    res["cleave_ms"]                  = cleave_ms;
    res["remesh_ms"]                  = remesh_ms;
    res["assemble_ms"]                = assemble_ms;
    res["state_hash"]                 = hexU64(after.assembly_hash);

    Json farr = Json::array();
    for (const auto& f : after.fragments) {
        Json fo = Json::object();
        fo["verts"]                  = static_cast<uint64_t>(f.verts.size());
        fo["tris"]                   = static_cast<uint64_t>(f.tris.size());
        fo["interior_exposed_verts"] = static_cast<uint64_t>(f.interior_exposed_verts);
        fo["interior_exposed_tris"]  = static_cast<uint64_t>(f.interior_exposed_tris);
        fo["nm"]                     = static_cast<uint64_t>(f.non_manifold_edges);
        fo["open"]                   = static_cast<uint64_t>(f.open_boundary_edges);
        fo["pinch_vertices"]         = static_cast<uint64_t>(f.pinch_vertices);
        fo["watertight"]             = f.is_watertight();
        fo["volume_m3"]              = f.mass_props.volume_m3;
        fo["mass_kg"]                = f.mass_props.mass_kg;
        Json com = Json::array();
        com.push(f.mass_props.center_of_mass[0]);
        com.push(f.mass_props.center_of_mass[1]);
        com.push(f.mass_props.center_of_mass[2]);
        fo["center_of_mass"] = std::move(com);
        Json idiag = Json::array();
        idiag.push(f.mass_props.inertia_tensor[0]);
        idiag.push(f.mass_props.inertia_tensor[1]);
        idiag.push(f.mass_props.inertia_tensor[2]);
        fo["inertia_diag"] = std::move(idiag);
        fo["hash"]         = hexU64(f.fragment_hash);
        farr.push(std::move(fo));
    }
    res["fragments"] = std::move(farr);
    return res;
}

void configureElectrothermalChannel(ae::continuum::field::ElementalField& world) {
    using namespace ae::continuum::field;
    world.reset_defaults();
    const uint32_t n = world.grid().count();
    for (uint32_t oi = 0u; oi < n; ++oi) {
        const uint32_t slot = world.grid().ordered_slot(oi);
        const ae::continuum::BrickMeta& bm = world.grid().meta(slot);
        FieldBrick& br = world.edit_brick(slot);
        bool has_driver = false;

        for (int32_t lz = 0; lz < ae::continuum::kBrickDim; ++lz) {
            const int32_t gz = bm.bz * ae::continuum::kBrickDim + lz;
            for (int32_t ly = 0; ly < ae::continuum::kBrickDim; ++ly) {
                const int32_t gy = bm.by * ae::continuum::kBrickDim + ly;
                for (int32_t lx = 0; lx < ae::continuum::kBrickDim; ++lx) {
                    const int32_t gx = bm.bx * ae::continuum::kBrickDim + lx;
                    const int32_t c  = ae::continuum::cell_index(lx, ly, lz);

                    if (bm.by == 0 && ly == 0) {
                        br.mat_id[c] = MAT_IMPERMEABLE_SOLID;
                        br.oxygen[c] = 0.0f;
                        continue;
                    }
                    const int32_t rx = gx & 31;
                    const int32_t ry = gy & 15;
                    const int32_t rz = gz & 15;
                    if ((rz == 5 || rz == 10) && ry >= 1 && ry <= 2 && rx >= 5 && rx <= 14) {
                        br.mat_id[c] = MAT_IMPERMEABLE_SOLID;
                        br.oxygen[c] = 0.0f;
                        continue;
                    }
                    if (rx >= 1 && rx <= 4 && ry >= 1 && ry <= 3 && rz >= 6 && rz <= 9) {
                        br.water_mass[c]      = 1.6f;
                        br.potential_v[c]     = 300.0f;
                        br.temperature_k[c]   = 285.0f;
                        br.mat_id[c]          = MAT_RESISTIVE_CONDUCTOR;
                        br.dirichlet_flags[c] = static_cast<uint8_t>(kDirichletFixedPotential | kDirichletWaterSource);
                        has_driver = true;
                    }
                    if (rx >= 5 && rx <= 7 && ry == 1 && rz >= 6 && rz <= 9) {
                        br.water_mass[c] = (rx == 5) ? 1.5f : 0.0f;
                        if (rx == 6 || rx == 7) {
                            br.dirichlet_flags[c] |= kDirichletProbeRegion;
                        }
                    }
                    if (rx >= 8 && rx <= 11 && ry == 1 && rz >= 7 && rz <= 8) {
                        br.mat_id[c] = MAT_RESISTIVE_CONDUCTOR;
                        if (rx == 11) {
                            br.potential_v[c]     = 0.0f;
                            br.dirichlet_flags[c] = kDirichletFixedPotential;
                            has_driver = true;
                        }
                    }
                    if (rx >= 8 && rx <= 11 && ry >= 2 && ry <= 3 && rz >= 6 && rz <= 9) {
                        br.mat_id[c] = MAT_COMBUSTIBLE_SOLID;
                        br.fuel[c]   = 1.4f;
                        br.oxygen[c] = 1.0f;
                    }
                    if (rx >= 12 && rx <= 14 && ry >= 1 && ry <= 4 && rz >= 6 && rz <= 9) {
                        br.ice_mass[c]      = 1.5f;
                        br.temperature_k[c] = 263.15f;
                    }
                    if (bm.nbr6[3] < 0 && ly == 7) {
                        br.dirichlet_flags[c] |= kDirichletAmbientOxygen;
                    }
                }
            }
        }
        world.grid().meta(slot).forced_active = has_driver ? 1u : 0u;
    }
    world.sync_buffers();
}

Json runFieldScenario(uint32_t ticks,
                      uint32_t threads,
                      uint32_t nbx, uint32_t nby, uint32_t nbz,
                      const Json* field_spec) {
    using namespace ae::continuum::field;
    using Clock = std::chrono::steady_clock;

    constexpr uint32_t kMaxBricksPerAxis = 64u;
    constexpr uint64_t kMaxTotalBricks   = 16384ULL;

    if (field_spec && field_spec->isObject()) {
        if (field_spec->has("ticks"))    ticks = parseStrictJsonU32Range(*field_spec, "ticks", "continuum", 1u, 100000u);
        if (field_spec->has("bricks_x")) nbx   = parseStrictJsonU32Range(*field_spec, "bricks_x", "continuum", 2u, kMaxBricksPerAxis);
        if (field_spec->has("bricks_y")) nby   = parseStrictJsonU32Range(*field_spec, "bricks_y", "continuum", 1u, kMaxBricksPerAxis);
        if (field_spec->has("bricks_z")) nbz   = parseStrictJsonU32Range(*field_spec, "bricks_z", "continuum", 1u, kMaxBricksPerAxis);
    }
    if (nbx < 2u || nbx > kMaxBricksPerAxis ||
        nby < 1u || nby > kMaxBricksPerAxis ||
        nbz < 1u || nbz > kMaxBricksPerAxis) {
        throw std::runtime_error("continuum: brick dimensions out of valid range (x in [2,64], y/z in [1,64])");
    }
    const uint64_t total_bricks = static_cast<uint64_t>(nbx) * static_cast<uint64_t>(nby) * static_cast<uint64_t>(nbz);
    if (total_bricks == 0ULL || total_bricks > kMaxTotalBricks) {
        throw std::runtime_error("continuum: total brick count " + std::to_string(total_bricks) +
                                 " exceeds maximum capacity (" + std::to_string(kMaxTotalBricks) + ")");
    }

    // 1. Five-stage scriptless emergent physical chain
    ElementalFieldConfig cfg{};
    cfg.pool.max_active_bricks = static_cast<uint32_t>(total_bricks);
    cfg.enable_hibernation     = true;

    ElementalField world;
    world.init(cfg);
    world.allocate_box_bricks(static_cast<int>(nbx), static_cast<int>(nby), static_cast<int>(nbz), false);
    configureElectrothermalChannel(world);

    const FieldTelemetry init_tm = world.measure();
    float peak_temp = init_tm.peak_temp_k;
    uint32_t peak_burning = init_tm.burning_cells;
    float peak_fuel_v = init_tm.max_potential_in_fuel_v;
    float peak_gap_w  = init_tm.max_water_in_gap;

    const auto t0 = Clock::now();
    for (uint32_t s = 0u; s < ticks; ++s) {
        world.step(0.5f, threads);
        const FieldTelemetry tm = world.measure();
        if (tm.peak_temp_k > peak_temp) peak_temp = tm.peak_temp_k;
        if (tm.burning_cells > peak_burning) peak_burning = tm.burning_cells;
        if (tm.max_potential_in_fuel_v > peak_fuel_v) peak_fuel_v = tm.max_potential_in_fuel_v;
        if (tm.max_water_in_gap > peak_gap_w) peak_gap_w = tm.max_water_in_gap;
    }
    const auto t1 = Clock::now();
    const FieldTelemetry end_tm = world.measure();
    const uint64_t chain_hash   = world.state_hash();
    const double total_ms       = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const double fuel_consumed = init_tm.total_fuel_mass - end_tm.total_fuel_mass;
    const double ice_melted    = init_tm.total_ice_mass  - end_tm.total_ice_mass;
    const bool stage1_water    = peak_gap_w > 0.15f;
    const bool stage2_current  = peak_fuel_v > 100.0f;
    const bool stage3_joule    = peak_temp > kDefaultMaterials[MAT_COMBUSTIBLE_SOLID].ignition_temp_k;
    const bool stage4_ignite   = peak_burning > 0u && fuel_consumed > 0.1;
    const bool stage5_melt     = ice_melted > 5.0;

    // 2. Closed-box adiabatic conservation verification (mass + thermal/latent energy + KCL)
    ElementalFieldConfig ccfg{};
    ccfg.pool.max_active_bricks = 8u;
    ccfg.ambient_cooling_rate   = 0.0f;
    ccfg.joule_scale            = 0.0f; // pure adiabatic closed-box conservation check
    ccfg.open_top_vent          = false;
    ccfg.enable_hibernation     = false;

    ElementalField closed;
    closed.init(ccfg);
    closed.allocate_box_bricks(2, 2, 2, false);
    closed.seed_closed_conservation_box();
    const FieldTelemetry c_init = closed.measure();
    for (uint32_t s = 0u; s < 40u; ++s) {
        closed.step(0.5f, threads);
    }
    const FieldTelemetry c_end = closed.measure();
    const double mass_diff   = std::abs(c_end.total_h2o_mass - c_init.total_h2o_mass);
    const double mass_rel    = (c_init.total_h2o_mass > 1e-9) ? (mass_diff / c_init.total_h2o_mass) : 0.0;
    const double energy_diff = std::abs(c_end.total_conserved_energy - c_init.total_conserved_energy);
    const double energy_rel  = (c_init.total_conserved_energy > 1e-9)
                                   ? (energy_diff / c_init.total_conserved_energy)
                                   : 0.0;

    Json res = Json::object();
    res["ticks"]          = static_cast<uint64_t>(ticks);
    res["threads"]        = static_cast<uint64_t>(threads);
    res["total_bricks"]   = static_cast<uint64_t>(world.grid().count());
    res["active_bricks"]  = static_cast<uint64_t>(end_tm.active_bricks);
    res["dormant_bricks"] = static_cast<uint64_t>(end_tm.dormant_bricks);
    res["total_ms"]       = total_ms;
    res["ms_per_tick"]    = (ticks > 0u) ? (total_ms / static_cast<double>(ticks)) : 0.0;
    res["state_hash"]     = hexU64(chain_hash);

    Json ec = Json::object();
    ec["stage1_water_bridged"]       = stage1_water;
    ec["peak_water_in_gap"]          = static_cast<double>(peak_gap_w);
    ec["stage2_short_circuit"]       = stage2_current;
    ec["peak_potential_in_fuel_v"]   = static_cast<double>(peak_fuel_v);
    ec["stage3_joule_heating"]       = stage3_joule;
    ec["peak_temp_k"]                = static_cast<double>(peak_temp);
    ec["stage4_combustible_ignited"] = stage4_ignite;
    ec["peak_burning_cells"]         = static_cast<uint64_t>(peak_burning);
    ec["init_fuel"]                  = init_tm.total_fuel_mass;
    ec["end_fuel"]                   = end_tm.total_fuel_mass;
    ec["fuel_consumed"]              = fuel_consumed;
    ec["stage5_ice_melted"]          = stage5_melt;
    ec["init_ice"]                   = init_tm.total_ice_mass;
    ec["end_ice"]                    = end_tm.total_ice_mass;
    ec["ice_melted"]                 = ice_melted;
    ec["end_vapor"]                  = end_tm.total_vapor_mass;
    ec["all_5_stages_emerged"]       = (stage1_water && stage2_current && stage3_joule && stage4_ignite && stage5_melt);
    res["emergent_chain"]            = std::move(ec);

    Json cons = Json::object();
    cons["init_h2o_mass"]               = c_init.total_h2o_mass;
    cons["end_h2o_mass"]                = c_end.total_h2o_mass;
    cons["mass_rel_error"]              = mass_rel;
    cons["init_energy"]                 = c_init.total_conserved_energy;
    cons["end_energy"]                  = c_end.total_conserved_energy;
    cons["energy_rel_error"]            = energy_rel;
    cons["kcl_flux_antisymmetry_error"] = c_end.kcl_flux_antisymmetry_error;
    cons["closed_state_hash"]           = hexU64(closed.state_hash());
    res["conservation"]                 = std::move(cons);
    return res;
}

#endif // AE_CLI_HAS_CONTINUUM

int handleContinuumCommand(const CliCommandContext& ctx) {
#if !defined(AE_CLI_HAS_CONTINUUM)
    (void)ctx;
    Json err = Json::object();
    err["protocol"]   = "reify.continuum/1";
    err["ok"]         = false;
    err["error_code"] = "CONTINUUM_MODULE_UNAVAILABLE";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    bool run_cleave = false;
    bool run_field  = false;
    std::string spec_path;
    std::string out_path;
    std::string cleave_mode = "plane";
    uint32_t grid_res = 48u;
    uint32_t ticks    = 240u;
    uint32_t threads  = 1u;
    uint32_t nbx = 4u, nby = 2u, nbz = 2u;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("continuum: missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "-h" || a == "--help") {
            std::cout << "Usage: reify continuum [--cleave-check] [--field-chain] [--spec <spec.json>] "
                         "[--mode plane|blade|double] [--grid-res N] [--ticks T] [--threads K] "
                         "[--bricks-x X --bricks-y Y --bricks-z Z] [--out <report.json>]\n";
            return 0;
        } else if (a == "--cleave-check") { run_cleave = true; }
        else if (a == "--field-chain" || a == "--field-check") { run_field = true; }
        else if (a == "--spec")           { spec_path   = needVal("--spec"); }
        else if (a == "--out")            { out_path    = needVal("--out"); }
        else if (a == "--mode")           { cleave_mode = needVal("--mode"); }
        else if (a == "--grid-res")       { grid_res = parseStrictU32Range(needVal("--grid-res"), "continuum", "--grid-res", 16u, 256u); }
        else if (a == "--ticks")          { ticks    = parseStrictU32Range(needVal("--ticks"), "continuum", "--ticks", 1u, 100000u); }
        else if (a == "--threads")        { threads  = parseStrictU32Range(needVal("--threads"), "continuum", "--threads", 1u, 64u); }
        else if (a == "--bricks-x")       { nbx      = parseStrictU32Range(needVal("--bricks-x"), "continuum", "--bricks-x", 2u, 64u); }
        else if (a == "--bricks-y")       { nby      = parseStrictU32Range(needVal("--bricks-y"), "continuum", "--bricks-y", 1u, 64u); }
        else if (a == "--bricks-z")       { nbz      = parseStrictU32Range(needVal("--bricks-z"), "continuum", "--bricks-z", 1u, 64u); }
        else {
            throw std::runtime_error("continuum: unknown argument: " + a);
        }
    }

    Json spec_doc = Json::object();
    const Json* cleave_spec_ptr = nullptr;
    const Json* field_spec_ptr  = nullptr;

    if (!spec_path.empty()) {
        spec_doc = Json::parseFile(spec_path);
        if (!spec_doc.isObject()) {
            throw std::runtime_error("continuum: --spec root must be a JSON object");
        }
        if (spec_doc.has("threads")) {
            threads = parseStrictJsonU32Range(spec_doc, "threads", "continuum", 1u, 64u);
        }
        if (spec_doc.has("cleave") && spec_doc.at("cleave").isObject()) {
            run_cleave = true;
            cleave_spec_ptr = &spec_doc.at("cleave");
            if (cleave_spec_ptr->has("mode")) {
                if (!cleave_spec_ptr->at("mode").isString()) {
                    throw std::runtime_error("continuum: JSON field 'cleave.mode' must be a string");
                }
                cleave_mode = cleave_spec_ptr->at("mode").asString();
            }
            if (cleave_spec_ptr->has("grid_res")) {
                grid_res = parseStrictJsonU32Range(*cleave_spec_ptr, "grid_res", "continuum", 16u, 256u);
            }
        }
        if (spec_doc.has("field") && spec_doc.at("field").isObject()) {
            run_field = true;
            field_spec_ptr = &spec_doc.at("field");
        }
    }

    if (!run_cleave && !run_field) {
        run_cleave = true;
        run_field  = true;
    }

    const CleaveMode validated_mode = parseCleaveModeStrict(cleave_mode);

    Json doc = Json::object();
    doc["protocol"] = "reify.continuum/1";
    bool overall_ok = true;

    ae::continuum::DetHasher64 agg;
    if (run_cleave) {
        Json cr = runCleaveScenario(grid_res, validated_mode, threads, cleave_spec_ptr);
        if (!cr.at("watertight").asBool()) overall_ok = false;
        agg.mix_u64(std::strtoull(cr.at("state_hash").asString().c_str(), nullptr, 16));
        doc["cleave"] = std::move(cr);
    }
    if (run_field) {
        Json fr = runFieldScenario(ticks, threads, nbx, nby, nbz, field_spec_ptr);
        if (!fr.at("emergent_chain").at("all_5_stages_emerged").asBool()) overall_ok = false;
        agg.mix_u64(std::strtoull(fr.at("state_hash").asString().c_str(), nullptr, 16));
        doc["field"] = std::move(fr);
    }

    doc["ok"]         = overall_ok;
    doc["state_hash"] = hexU64(agg.h);

    const std::string out_txt = doc.dump(2) + "\n";
    if (!out_path.empty()) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) throw std::runtime_error("continuum: failed to write --out: " + out_path);
        of << out_txt;
    }
    std::cout << out_txt;
    return overall_ok ? 0 : 1;
#endif
}

const CliCommandRegistrar kRegContinuum(
    "continuum",
    "Run Morton 8x8x8 sparse continuum surgical cleavage (--cleave-check) and scriptless conservation field (--field-chain) (reify.continuum/1)",
    "reify continuum [--cleave-check] [--field-chain] [--spec <spec.json>] [--threads K]",
    handleContinuumCommand);

} // namespace

} // namespace ae::verify
