// engine/modules/verify/src/cli/chrono_crowd_cli.cpp
// Self-registering `reify chrono-crowd` CLI subcommand (`reify.chrono_crowd/1`).
// Registers via CliCommandRegistrar with ZERO edits to `main.cpp`.

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/cli_parse.hpp"
#include "ae/json.hpp"
#include "ae/verify.hpp"

#if defined(AE_VERIFY_HAS_SIM)
#include "ae/core/thread_pool.hpp"
#include "ae/sim/chrono.hpp"
#include "ae/sim/eikonal_crowd.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

void writeTextFile(const std::string& path, const std::string& content) {
    fs::path p(path);
    if (p.has_parent_path() && !p.parent_path().empty()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("chrono-crowd: cannot open --out file: " + path);
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    f.close();
    if (!f) throw std::runtime_error("chrono-crowd: failed writing --out file: " + path);
}

void printUsage() {
    std::cout
        << "Usage:\n"
        << "  reify chrono-crowd --verify-reversal [--bodies <N>] [--ticks <T>] [--threads <K>] [--seed <u64>] [--out <path.json>]\n"
        << "  reify chrono-crowd --verify-crowd    [--agents <N>] [--ticks <T>] [--grid <W>] [--threads <K>] [--seed <u64>] [--out <path.json>]\n\n"
        << "Options:\n"
        << "  --verify-reversal    Prove 0-byte-history bit-exact symplectic forward+backward time reversal\n"
        << "  --verify-crowd       Verify tile-parallel Eikonal geodesic & 8-sector anisotropic surround crowd\n"
        << "  --bodies <N>         Chrono body count (default: 100000)\n"
        << "  --agents <N>         Crowd agent count (default: 100000)\n"
        << "  --ticks <T>          Tick count (default: 1000 for reversal, 80 for crowd)\n"
        << "  --grid <W>           Square crowd grid dimension WxW (default: 128, min: 32)\n"
        << "  --threads <K>        Deterministic worker thread count (default: 1)\n"
        << "  --seed <u64>         Deterministic PRNG seed (default: 20261229)\n"
        << "  --out <path.json>    Write JSON report to file in addition to stdout\n";
}

#if defined(AE_VERIFY_HAS_SIM)

void buildCrowdScenario(ae::sim::crowd::EikonalCrowdWorld& world,
                        uint32_t grid,
                        size_t agents,
                        uint64_t seed,
                        bool enable_surround,
                        size_t& out_sealed_agents) {
    using namespace ae::sim::crowd;

    CrowdConfig cfg{};
    cfg.dt                       = 1.0f / 30.0f;
    cfg.max_speed                = 11.0f;
    cfg.max_pack_density         = 3.5f;
    cfg.density_cost_weight      = 0.40f;
    cfg.sector_cost_weight       = 3.50f;
    cfg.longitudinal_stiffness   = 0.55f;
    cfg.transverse_stiffness     = 2.40f;
    cfg.surround_tangential_gain = 6.00f;
    cfg.surround_radius          = static_cast<float>(grid) * 0.20f;
    cfg.arrival_radius           = std::max(3.5f, static_cast<float>(grid) * 0.04f);
    cfg.eikonal_sweeps           = 2u;
    cfg.replan_interval_ticks    = 4u;
    cfg.enable_surround          = enable_surround ? 1u : 0u;

    world.init(grid, grid, agents, cfg);

    // Central barrier with two flanking passages so agents route through obstacles toward target.
    const uint32_t wall_x0 = (grid * 42u) / 100u;
    const uint32_t wall_x1 = wall_x0 + 3u;
    const uint32_t mid_y   = grid / 2u;
    const uint32_t gate_lo = (grid * 22u) / 100u;
    const uint32_t gate_hi = (grid * 78u) / 100u;

    if (wall_x1 + 2u < grid) {
        world.set_obstacle_rect(wall_x0, 0u, wall_x1, gate_lo > 4u ? gate_lo - 4u : 0u);
        world.set_obstacle_rect(wall_x0, gate_lo + 6u, wall_x1, gate_hi > 6u ? gate_hi - 6u : gate_hi);
        world.set_obstacle_rect(wall_x0, std::min(grid - 1u, gate_hi + 6u), wall_x1, grid - 1u);
    }

    // Sealed unreachable chamber in top-left corner [2..8] x [2..8] with 1-cell solid perimeter.
    world.set_obstacle_rect(1u, 1u, 9u, 1u);
    world.set_obstacle_rect(1u, 9u, 9u, 9u);
    world.set_obstacle_rect(1u, 1u, 1u, 9u);
    world.set_obstacle_rect(9u, 1u, 9u, 9u);

    const uint32_t tgt_x = (grid * 72u) / 100u;
    const uint32_t tgt_y = mid_y;
    world.add_target(tgt_x, tgt_y);

    out_sealed_agents = (agents >= 32u) ? std::min<size_t>(16u, agents / 16u) : 0u;
    const size_t active_agents = agents - out_sealed_agents;

    // Place active agents on the West approach side of the target so naive rush piles on West octant.
    const float spawn_x0 = static_cast<float>(wall_x1 + 2u);
    const float spawn_x1 = std::max(spawn_x0 + 2.0f, static_cast<float>(tgt_x) - 6.0f);
    const float spawn_y0 = static_cast<float>(mid_y) - static_cast<float>(grid) * 0.16f;
    const float spawn_y1 = static_cast<float>(mid_y) + static_cast<float>(grid) * 0.16f;
    if (active_agents > 0u) {
        world.spawn_agents_rect(0u, active_agents, spawn_x0, spawn_x1, spawn_y0, spawn_y1, seed);
    }
    if (out_sealed_agents > 0u) {
        world.spawn_agents_rect(active_agents, out_sealed_agents, 3.0f, 7.0f, 3.0f, 7.0f, seed ^ 0xA5A5A5A5ULL);
    }
}

Json runVerifyReversal(size_t bodies, uint32_t ticks, uint32_t threads, uint64_t seed, bool& out_ok) {
    using namespace ae::sim::chrono;
    using Clock = std::chrono::steady_clock;

    ReversibleChronoWorld world;
    world.init(bodies, seed);

    const uint64_t hash_t0 = world.state_hash();
    ChronoStepStats fwd_stats{};
    ChronoStepStats bwd_stats{};

    const auto f0 = Clock::now();
    world.step_forward(ticks, threads, &fwd_stats);
    const auto f1 = Clock::now();
    const uint64_t hash_fwd = world.state_hash();

    const auto b0 = Clock::now();
    world.step_backward(ticks, threads, &bwd_stats);
    const auto b1 = Clock::now();
    const uint64_t hash_rev = world.state_hash();

    const double fwd_us = (ticks > 0u)
        ? (std::chrono::duration<double, std::micro>(f1 - f0).count() / static_cast<double>(ticks))
        : 0.0;
    const double bwd_us = (ticks > 0u)
        ? (std::chrono::duration<double, std::micro>(b1 - b0).count() / static_cast<double>(ticks))
        : 0.0;

    const bool exact = (world.history_bytes() == 0u) && (hash_t0 == hash_rev) && (world.tick() == 0);
    out_ok = exact;

    Json j = Json::object();
    j["bodies"]              = static_cast<int64_t>(bodies);
    j["ticks"]               = static_cast<int64_t>(ticks);
    j["threads"]             = static_cast<int64_t>(threads);
    j["seed"]                = static_cast<int64_t>(seed);
    j["history_bytes"]       = static_cast<int64_t>(world.history_bytes());
    j["state_bytes"]         = static_cast<int64_t>(world.state_bytes());
    j["hash_t0"]             = ae::hexU64(hash_t0);
    j["hash_forward"]        = ae::hexU64(hash_fwd);
    j["hash_reverted"]       = ae::hexU64(hash_rev);
    j["zero_bit_exact"]      = exact;
    j["fwd_us_per_tick"]     = fwd_us;
    j["bwd_us_per_tick"]     = bwd_us;
    j["total_fwd_substeps"]  = static_cast<int64_t>(fwd_stats.total_substeps);
    j["total_bwd_substeps"]  = static_cast<int64_t>(bwd_stats.total_substeps);
    j["ok"]                  = exact;
    return j;
}

Json runVerifyCrowd(size_t agents, uint32_t grid, uint32_t ticks, uint32_t threads, uint64_t seed, bool& out_ok) {
    using namespace ae::sim::crowd;
    using Clock = std::chrono::steady_clock;

    size_t sealed_count = 0u;
    EikonalCrowdWorld surround_world;
    buildCrowdScenario(surround_world, grid, agents, seed, true, sealed_count);

    const auto e0 = Clock::now();
    surround_world.solve_eikonal(threads);
    const auto e1 = Clock::now();
    const double eikonal_us = std::chrono::duration<double, std::micro>(e1 - e0).count();

    const auto s0 = Clock::now();
    surround_world.step(ticks, threads);
    const auto s1 = Clock::now();
    const double step_us = (ticks > 0u)
        ? (std::chrono::duration<double, std::micro>(s1 - s0).count() / static_cast<double>(ticks))
        : 0.0;
    const double ns_per_agent = (agents > 0u) ? ((step_us * 1000.0) / static_cast<double>(agents)) : 0.0;

    const CrowdSurroundMetrics sm = surround_world.compute_surround_metrics();
    const uint64_t shash          = surround_world.state_hash();

    // Baseline straight-line geodesic rush (enable_surround = 0) for A/B surround proof.
    size_t base_sealed = 0u;
    EikonalCrowdWorld baseline_world;
    buildCrowdScenario(baseline_world, grid, agents, seed, false, base_sealed);
    baseline_world.solve_eikonal(threads);
    baseline_world.step(ticks, threads);
    const CrowdSurroundMetrics bm = baseline_world.compute_surround_metrics();
    const uint64_t bhash          = baseline_world.state_hash();

    const bool blocked_ok = (ticks == 0u) || (sm.blocked_agents == sealed_count);
    const bool surround_improved = (agents == 0u || ticks == 0u)
        ? true
        : (sm.occupied_sectors > bm.occupied_sectors && sm.angular_spread_01 > bm.angular_spread_01);
    out_ok = blocked_ok && surround_improved;

    Json sectors = Json::array();
    for (int s = 0; s < 8; ++s) sectors.push(static_cast<int64_t>(sm.sector_counts[s]));

    Json base_sectors = Json::array();
    for (int s = 0; s < 8; ++s) base_sectors.push(static_cast<int64_t>(bm.sector_counts[s]));

    Json j = Json::object();
    j["agents"]                      = static_cast<int64_t>(agents);
    j["grid_width"]                  = static_cast<int64_t>(grid);
    j["grid_height"]                 = static_cast<int64_t>(grid);
    j["ticks"]                       = static_cast<int64_t>(ticks);
    j["threads"]                     = static_cast<int64_t>(threads);
    j["seed"]                        = static_cast<int64_t>(seed);
    j["eikonal_us"]                  = eikonal_us;
    j["step_us_per_tick"]            = step_us;
    j["ns_per_agent"]                = ns_per_agent;
    j["state_hash"]                  = ae::hexU64(shash);
    j["baseline_state_hash"]         = ae::hexU64(bhash);
    j["sector_counts"]               = std::move(sectors);
    j["occupied_sectors"]            = static_cast<int64_t>(sm.occupied_sectors);
    j["angular_spread_01"]           = static_cast<double>(sm.angular_spread_01);
    j["blocked_agents"]              = static_cast<int64_t>(sm.blocked_agents);
    j["expected_blocked_agents"]     = static_cast<int64_t>(sealed_count);
    j["arrived_agents"]              = static_cast<int64_t>(sm.arrived_agents);
    j["max_cell_density"]            = static_cast<double>(sm.max_cell_density);
    j["baseline_sector_counts"]      = std::move(base_sectors);
    j["baseline_occupied_sectors"]   = static_cast<int64_t>(bm.occupied_sectors);
    j["baseline_angular_spread_01"]  = static_cast<double>(bm.angular_spread_01);
    j["baseline_max_cell_density"]   = static_cast<double>(bm.max_cell_density);
    j["surround_improved"]           = surround_improved;
    j["ok"]                          = out_ok;
    return j;
}

#endif // AE_VERIFY_HAS_SIM

int handleChronoCrowdCommand(const CliCommandContext& ctx) {
    bool        do_reversal = false;
    bool        do_crowd    = false;
    size_t      bodies      = 100000u;
    size_t      agents      = 100000u;
    bool        has_ticks   = false;
    uint32_t    ticks_opt   = 0u;
    uint32_t    grid        = 128u;
    uint32_t    threads     = 1u;
    uint64_t    seed        = 20261229ULL;
    std::string out_path;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&]() -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error("chrono-crowd: missing value for " + a);
            return ctx.argv[++i];
        };

        if (a == "--help" || a == "-h") {
            printUsage();
            return 0;
        } else if (a == "--verify-reversal") {
            do_reversal = true;
        } else if (a == "--verify-crowd") {
            do_crowd = true;
        } else if (a == "--bodies") {
            bodies = static_cast<size_t>(parseStrictU64Range(needVal(), "chrono-crowd", "--bodies", 0u, 10000000u));
        } else if (a == "--agents") {
            agents = static_cast<size_t>(parseStrictU64Range(needVal(), "chrono-crowd", "--agents", 0u, 10000000u));
        } else if (a == "--ticks") {
            ticks_opt = parseStrictU32Range(needVal(), "chrono-crowd", "--ticks", 1u, 10000000u);
            has_ticks = true;
        } else if (a == "--grid") {
            grid = parseStrictU32Range(needVal(), "chrono-crowd", "--grid", 32u, 4096u);
        } else if (a == "--threads") {
#if defined(AE_VERIFY_HAS_SIM)
            threads = parseStrictU32Range(needVal(), "chrono-crowd", "--threads", 1u, ae::core::kThreadPoolMaxWorkers);
#else
            threads = parseStrictU32Range(needVal(), "chrono-crowd", "--threads", 1u, 64u);
#endif
        } else if (a == "--seed") {
            seed = parseStrictU64Range(needVal(), "chrono-crowd", "--seed", 0u, std::numeric_limits<uint64_t>::max());
        } else if (a == "--out") {
            out_path = needVal();
        } else {
            throw std::runtime_error("chrono-crowd: unknown option: " + a);
        }
    }

    if (!do_reversal && !do_crowd) {
        throw std::runtime_error("chrono-crowd: specify --verify-reversal and/or --verify-crowd");
    }

#if !defined(AE_VERIFY_HAS_SIM)
    throw std::runtime_error("chrono-crowd: ae_sim module was not compiled into this binary");
#else
    Json doc = Json::object();
    doc["protocol"] = "reify.chrono_crowd/1";

    bool all_ok = true;
    if (do_reversal && !do_crowd) {
        const uint32_t rev_ticks = has_ticks ? ticks_opt : 1000u;
        bool rev_ok = false;
        doc["mode"]     = "verify_reversal";
        doc["reversal"] = runVerifyReversal(bodies, rev_ticks, threads, seed, rev_ok);
        all_ok          = rev_ok;
    } else if (do_crowd && !do_reversal) {
        const uint32_t crowd_ticks = has_ticks ? ticks_opt : 80u;
        bool crowd_ok = false;
        doc["mode"]  = "verify_crowd";
        doc["crowd"] = runVerifyCrowd(agents, grid, crowd_ticks, threads, seed, crowd_ok);
        all_ok       = crowd_ok;
    } else {
        const uint32_t rev_ticks   = has_ticks ? ticks_opt : 1000u;
        const uint32_t crowd_ticks = has_ticks ? ticks_opt : 80u;
        bool rev_ok   = false;
        bool crowd_ok = false;
        doc["mode"]     = "verify_both";
        doc["reversal"] = runVerifyReversal(bodies, rev_ticks, threads, seed, rev_ok);
        doc["crowd"]    = runVerifyCrowd(agents, grid, crowd_ticks, threads, seed, crowd_ok);
        all_ok          = rev_ok && crowd_ok;
    }
    doc["ok"] = all_ok;

    const std::string dumped = doc.dump(2) + "\n";
    if (!out_path.empty()) writeTextFile(out_path, dumped);
    std::cout << dumped;
    return all_ok ? 0 : 1;
#endif
}

const CliCommandRegistrar kRegChronoCrowd(
    "chrono-crowd",
    "Verify 0-byte-history reversible symplectic time field (ae::sim::chrono) & 100k Eikonal surround crowd (ae::sim::crowd)",
    "reify chrono-crowd (--verify-reversal | --verify-crowd) [--bodies N] [--agents N] [--ticks T] [--grid W] [--threads K] [--out path.json]",
    handleChronoCrowdCommand);

} // namespace

} // namespace ae::verify
