// src/cli/scan_explore_cli.cpp — Wave 3 C14 Self-Registering CLI Subcommands:
//   - `reify scan`    (`reify.scan/1`,    "mode": "physical_anomaly_radar", "visual_quality": "not_measured")
//   - `reify explore` (`reify.explore/1`, CoW + Merkle deduplicated BFS reachability & softlock verifier)
// Registers via CliCommandRegistrar with ZERO edits to `main.cpp`.

#include "scan_gpu_radar.hpp"
#include "ae/verify/anomaly_scanner.hpp"
#include "ae/verify/cli_registry.hpp"
#if defined(AE_VERIFY_HAS_SIM)
#include "ae/sim/state_explorer.hpp"
#endif
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

#if defined(AE_VERIFY_HAS_SIM)
double round4(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::floor(v * 10000.0 + (v >= 0.0 ? 0.5 : -0.5)) / 10000.0;
}
#endif

std::vector<uint8_t> readOptionalFileBytes(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("Cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("Failed reading file: " + path);
    }
    return out;
}

uint64_t parseU64(const std::string& s, const char* flag) {
    if (s.empty()) throw std::runtime_error(std::string("Empty integer for ") + flag);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') throw std::runtime_error(std::string("Invalid integer for ") + flag + ": " + s);
    return static_cast<uint64_t>(v);
}

std::vector<uint64_t> parseCsvU64(const std::string& s, const char* flag) {
    std::vector<uint64_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(parseU64(tok, flag));
    }
    return out;
}

#if defined(AE_VERIFY_HAS_SIM)
std::vector<ae::sim::StateByteRange> parseIgnoreRanges(const std::string& s) {
    std::vector<ae::sim::StateByteRange> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const size_t colon = tok.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("Invalid --ignore-bytes range (expected off:len): " + tok);
        }
        const uint64_t off = parseU64(tok.substr(0, colon), "--ignore-bytes");
        const uint64_t len = parseU64(tok.substr(colon + 1), "--ignore-bytes");
        out.push_back(ae::sim::StateByteRange{static_cast<uint32_t>(off), static_cast<uint32_t>(len)});
    }
    return out;
}
#endif

void writeTextFile(const std::string& path, const std::string& content) {
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write file: " + path);
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    f.close();
    if (!f) throw std::runtime_error("Failed flushing/closing file: " + path);
}

int handleScanCommand(const CliCommandContext& ctx) {
    std::string game_so, tape_path, cfg_path, dp_path, out_json, emit_strip_dir, sheet_out;
    ScanCpuOptions cpu_opts{};
    ScanGpuOptions gpu_opts{};
    gpu_opts.argv0 = ctx.argv0;
    bool no_gpu = false;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&]() -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error("Missing value for " + a);
            return ctx.argv[++i];
        };
        if (a == "--help" || a == "-h") {
            std::cout
                << "Usage: reify scan --game <lib.so> [--tape <in.aei3>] [--ticks <N>] [--seed <u64>]\n"
                << "                  [--assets <scene_manifest.json>] [--top-k <K>] [--gpu-stride <S>]\n"
                << "                  [--gpu-ticks <t1,t2,...>] [--max-gpu-bursts <M>] [--no-gpu] [--no-audio]\n"
                << "                  [--validate] [--emit-strip <dir>] [--sheet-out <png>] [--out <json>]\n"
                << "2-tier temporal physical anomaly radar (reify.scan/1, mode=physical_anomaly_radar,\n"
                << "visual_quality=not_measured, 0% value judgment).\n";
            return 0;
        } else if (a == "--game")           game_so = needVal();
        else if (a == "--tape")             tape_path = needVal();
        else if (a == "--config")           cfg_path = needVal();
        else if (a == "--data-pack")        dp_path = needVal();
        else if (a == "--assets")           gpu_opts.assets_manifest_path = needVal();
        else if (a == "--shader-dir")       gpu_opts.shader_spv_dir = needVal();
        else if (a == "--shader-src-dir")   gpu_opts.shader_src_dir = needVal();
        else if (a == "--font")             gpu_opts.font_path = needVal();
        else if (a == "--ticks")            { cpu_opts.ticks = static_cast<uint32_t>(parseU64(needVal(), "--ticks")); cpu_opts.has_tick_limit = true; }
        else if (a == "--seed")             { cpu_opts.seed = parseU64(needVal(), "--seed"); cpu_opts.has_seed = true; }
        else if (a == "--top-k")            cpu_opts.top_k = static_cast<uint32_t>(parseU64(needVal(), "--top-k"));
        else if (a == "--gpu-stride")       gpu_opts.gpu_stride = static_cast<uint32_t>(parseU64(needVal(), "--gpu-stride"));
        else if (a == "--gpu-ticks")        gpu_opts.explicit_gpu_ticks = parseCsvU64(needVal(), "--gpu-ticks");
        else if (a == "--max-gpu-bursts")   gpu_opts.max_gpu_bursts = static_cast<uint32_t>(parseU64(needVal(), "--max-gpu-bursts"));
        else if (a == "--budget-ms")        { cpu_opts.thresholds.frame_budget_ms = std::stod(needVal()); cpu_opts.scan_timing = true; }
        else if (a == "--measure-timing")   cpu_opts.scan_timing = true;
        else if (a == "--no-gpu")           no_gpu = true;
        else if (a == "--no-audio")         cpu_opts.scan_audio = false;
        else if (a == "--validate")         gpu_opts.validate_vulkan = true;
        else if (a == "--emit-strip")       emit_strip_dir = needVal();
        else if (a == "--sheet-out")        sheet_out = needVal();
        else if (a == "--out")              out_json = needVal();
        else throw std::runtime_error("Unknown option for reify scan: " + a);
    }

    if (game_so.empty()) throw std::runtime_error("reify scan requires --game <lib.so>");
    if (no_gpu && !gpu_opts.explicit_gpu_ticks.empty()) {
        throw std::runtime_error("reify scan: --gpu-ticks cannot be combined with --no-gpu");
    }

    GamePlugin plugin;
    plugin.load(game_so);
    cpu_opts.config_bytes    = readOptionalFileBytes(cfg_path);
    cpu_opts.data_pack_bytes = readOptionalFileBytes(dp_path);

    InputTapeV3Data tape_data{};
    const InputTapeV3Data* tape_ptr = nullptr;
    if (!tape_path.empty()) {
        readAnyInputTape(tape_path, tape_data);
        tape_ptr = &tape_data;
    }

    std::vector<ScanVisualClip> clips;
    ScanSummary summary = runTemporalScanCpu(plugin, tape_ptr, cpu_opts, &clips);
    if (!summary.ok) {
        std::cerr << scanSummaryToJson(summary).dump(2) << "\n";
        return 1;
    }

    if (!no_gpu) {
        if (!runTemporalScanGpuMicrobursts(plugin, tape_ptr, cpu_opts, gpu_opts, summary, clips)) {
            summary.ok = false;
            std::cerr << scanSummaryToJson(summary).dump(2) << "\n";
            return 1;
        }
    }

    // Prioritize GPU visual clips first on the 2048x1152 sheet, then audio waveforms
    std::stable_sort(clips.begin(), clips.end(), [](const ScanVisualClip& a, const ScanVisualClip& b) {
        if (a.is_audio_waveform != b.is_audio_waveform) return !a.is_audio_waveform;
        return a.event.tick < b.event.tick;
    });

    if (sheet_out.empty() && !emit_strip_dir.empty()) {
        sheet_out = (fs::path(emit_strip_dir) / "scan_anomalies_sheet.png").string();
    }
    if (!sheet_out.empty()) {
        std::string sha, serr;
        if (!writeScanAnomaliesSheetPng(sheet_out, summary, clips, sha, serr)) {
            summary.ok = false;
            summary.error_message = "Failed writing scan_anomalies_sheet.png: " + serr;
            std::cerr << scanSummaryToJson(summary).dump(2) << "\n";
            return 1;
        }
        summary.sheet_path   = sheet_out;
        summary.sheet_sha256 = sha;
        summary.sheet_width  = 2048u;
        summary.sheet_height = 1152u;
    }

    const Json doc = scanSummaryToJson(summary);
    const std::string dumped = doc.dump(2) + "\n";
    if (!out_json.empty()) writeTextFile(out_json, dumped);
    std::cout << dumped;
    return 0;
}

#if defined(AE_VERIFY_HAS_SIM)
Json exploreResultToJson(const ae::sim::StateExploreResult& res,
                         const AeGameSpecV3& spec,
                         const std::string& dedup_mode_name,
                         const std::vector<std::string>& tape_paths,
                         const std::vector<std::string>& tape_sha256s) {
    Json root = Json::object();
    root["protocol"]                  = "reify.explore/1";
    root["mode"]                      = "state_space_bfs_dedup";
    root["visual_quality"]            = "not_measured";
    root["ok"]                        = res.ok;
    if (!res.error_message.empty()) root["error_message"] = res.error_message;
    root["game_id"]                   = std::string(spec.game_id);
    root["dedup_mode"]                = dedup_mode_name;
    root["num_threads"]               = static_cast<int64_t>(res.num_threads);
    root["max_depth_reached"]         = static_cast<int64_t>(res.max_depth_reached);
    root["unique_states_visited"]     = static_cast<int64_t>(res.unique_states_visited);
    root["total_transitions"]         = static_cast<int64_t>(res.total_transitions);
    root["duplicates_pruned"]         = static_cast<int64_t>(res.duplicates_pruned);
    root["cow_peak_active_snapshots"] = static_cast<int64_t>(res.cow_peak_active_snapshots);
    root["cow_total_allocated_bytes"] = static_cast<int64_t>(res.cow_total_allocated_bytes);
    root["aggregate_frontier_hash"]   = hexU64(res.aggregate_frontier_hash);
    root["elapsed_ms"]                = round4(res.elapsed_ms);
    root["states_per_sec"]            = round4(res.states_per_sec);
    root["exhausted_state_space"]     = res.exhausted_state_space;
    root["hit_state_limit"]           = res.hit_state_limit;
    root["found_invariant_violation"] = res.found_invariant_violation;
    root["found_softlock"]            = res.found_softlock;
    root["found_target"]              = res.found_target;

    Json findings = Json::array();
    for (size_t i = 0u; i < res.findings.size(); ++i) {
        const auto& f = res.findings[i];
        Json jf = Json::object();
        jf["kind"]                = ae::sim::exploreFindingKindName(f.kind);
        jf["depth"]               = static_cast<int64_t>(f.depth);
        jf["node_id"]             = static_cast<int64_t>(f.node_id);
        jf["state_hash_64"]       = hexU64(f.state_hash_64);
        jf["merkle_root_64"]      = hexU64(f.merkle_root_64);
        jf["outcome_id"]          = static_cast<int64_t>(f.outcome_id);
        jf["exec_state"]          = static_cast<int64_t>(f.exec_state);
        jf["trap_component_size"] = static_cast<int64_t>(f.trap_component_size);
        jf["detail"]              = f.detail;
        Json path = Json::array();
        for (uint32_t a : f.action_path) path.push(static_cast<int64_t>(a));
        jf["action_path"]         = std::move(path);
        jf["tape_path"]           = (i < tape_paths.size()) ? tape_paths[i] : "";
        jf["tape_sha256"]         = (i < tape_sha256s.size()) ? tape_sha256s[i] : "";
        findings.push(std::move(jf));
    }
    root["findings"] = std::move(findings);

    Json levels = Json::array();
    for (const auto& l : res.levels) {
        Json jl = Json::object();
        jl["depth"]                 = static_cast<int64_t>(l.depth);
        jl["frontier_size"]         = static_cast<int64_t>(l.frontier_size);
        jl["transitions_evaluated"] = static_cast<int64_t>(l.transitions_evaluated);
        jl["new_unique_states"]     = static_cast<int64_t>(l.new_unique_states);
        jl["pruned_duplicates"]     = static_cast<int64_t>(l.pruned_duplicates);
        jl["level_frontier_hash"]   = hexU64(l.level_frontier_hash);
        levels.push(std::move(jl));
    }
    root["levels"] = std::move(levels);
    return root;
}
#endif

int handleExploreCommand(const CliCommandContext& ctx) {
#if !defined(AE_VERIFY_HAS_SIM)
    (void)ctx;
    Json err = Json::object();
    err["protocol"]       = "reify.explore/1";
    err["visual_quality"] = "not_measured";
    err["ok"]             = false;
    err["error_code"]     = "SIM_UNAVAILABLE";
    err["reason"]         = "reify explore requires ae_sim module in this build";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    std::string game_so, cfg_path, dp_path, out_dir, out_json;
    std::string dedup_str = "cow_merkle";
    ae::sim::StateExploreOptions opts{};
    bool has_seed = false;
    uint32_t action_count = 4u;
    bool include_noop = false;
    std::vector<uint64_t> explicit_actions;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&]() -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error("Missing value for " + a);
            return ctx.argv[++i];
        };
        if (a == "--help" || a == "-h") {
            std::cout
                << "Usage: reify explore --game <lib.so> [--threads <T>] [--max-depth <D>] [--max-states <N>]\n"
                << "                     [--deadlock-horizon <H>] [--actions <N> | --action-list <a1,a2,...>]\n"
                << "                     [--include-noop] [--dedup cow_merkle|entity_quantized|summary_hash64]\n"
                << "                     [--ignore-bytes <off:len,...>] [--target-outcome <id>] [--target-l3 <mask>]\n"
                << "                     [--stop-on-invariant] [--stop-on-target] [--out-dir <dir>] [--out <json>]\n"
                << "CoW+Merkle state-hash deduplicated deterministic BFS reachability & softlock verifier (reify.explore/1).\n";
            return 0;
        } else if (a == "--game")              game_so = needVal();
        else if (a == "--config")              cfg_path = needVal();
        else if (a == "--data-pack")           dp_path = needVal();
        else if (a == "--seed")                { opts.seed = parseU64(needVal(), "--seed"); has_seed = true; }
        else if (a == "--threads")             opts.num_threads = static_cast<uint32_t>(parseU64(needVal(), "--threads"));
        else if (a == "--max-depth")           opts.max_depth = static_cast<uint32_t>(parseU64(needVal(), "--max-depth"));
        else if (a == "--max-states")          opts.max_unique_states = static_cast<uint32_t>(parseU64(needVal(), "--max-states"));
        else if (a == "--max-frontier")        opts.max_frontier_per_level = static_cast<uint32_t>(parseU64(needVal(), "--max-frontier"));
        else if (a == "--deadlock-horizon")    opts.deadlock_horizon = static_cast<uint32_t>(parseU64(needVal(), "--deadlock-horizon"));
        else if (a == "--actions")             action_count = static_cast<uint32_t>(parseU64(needVal(), "--actions"));
        else if (a == "--action-list")         explicit_actions = parseCsvU64(needVal(), "--action-list");
        else if (a == "--include-noop")        include_noop = true;
        else if (a == "--dedup")               dedup_str = needVal();
        else if (a == "--ignore-bytes")        opts.ignore_byte_ranges = parseIgnoreRanges(needVal());
        else if (a == "--target-outcome")      opts.target_outcome_id = static_cast<uint32_t>(parseU64(needVal(), "--target-outcome"));
        else if (a == "--target-l3")           opts.target_l3_mask = parseU64(needVal(), "--target-l3");
        else if (a == "--no-softlock")         opts.detect_softlocks = false;
        else if (a == "--no-invariants")       opts.detect_invariants = false;
        else if (a == "--no-target")           opts.detect_target = false;
        else if (a == "--stop-on-invariant")   opts.stop_on_invariant = true;
        else if (a == "--stop-on-target")      opts.stop_on_target = true;
        else if (a == "--out-dir")             out_dir = needVal();
        else if (a == "--out")                 out_json = needVal();
        else throw std::runtime_error("Unknown option for reify explore: " + a);
    }

    if (game_so.empty()) throw std::runtime_error("reify explore requires --game <lib.so>");

    if (dedup_str == "cow_merkle")            opts.dedup_mode = ae::sim::StateDedupMode::CowMerkle;
    else if (dedup_str == "entity_quantized") opts.dedup_mode = ae::sim::StateDedupMode::EntityQuantized;
    else if (dedup_str == "summary_hash64")   opts.dedup_mode = ae::sim::StateDedupMode::SummaryHash64;
    else throw std::runtime_error("Invalid --dedup mode: " + dedup_str);

    GamePlugin plugin;
    plugin.load(game_so);
    const AeGameV3* api = plugin.v3Api();
    AeGameSpecV3 spec{};
    api->get_spec(&spec);
    if (!has_seed) opts.seed = spec.default_seed;

    opts.config_bytes    = readOptionalFileBytes(cfg_path);
    opts.data_pack_bytes = readOptionalFileBytes(dp_path);

    if (!explicit_actions.empty()) {
        for (uint64_t a : explicit_actions) {
            ae::sim::ExploreAction ea{};
            ea.event.source = 1u;
            ea.event.action = static_cast<uint32_t>(a);
            ea.label        = "action_" + std::to_string(a);
            opts.action_space.push_back(std::move(ea));
        }
    } else {
        opts.action_space = ae::sim::StateSpaceExplorer::buildDefaultActionSpace(action_count, include_noop);
    }

    const ae::sim::StateExploreResult res = ae::sim::StateSpaceExplorer::explore(api, opts);

    // Serialize shortest `.aei3` counterexample tapes (and compute exact SHA-256 even when --out-dir omitted!)
    ae::core::RationalClockInfo clk{};
    (void)ae::core::validateRationalClock(spec.clock, &clk);
    const uint32_t tick_hz = (clk.tick_hz > 0u) ? clk.tick_hz : 60u;
    const uint64_t cfg_h   = opts.config_bytes.empty() ? 0ULL
        : ae::core::xxh3_64(opts.config_bytes.data(), opts.config_bytes.size(), 0ULL);
    const uint64_t dp_h    = opts.data_pack_bytes.empty() ? 0ULL
        : ae::core::xxh3_64(opts.data_pack_bytes.data(), opts.data_pack_bytes.size(), 0ULL);

    std::vector<std::string> tape_paths;
    std::vector<std::string> tape_shas;
    for (const auto& f : res.findings) {
        const std::vector<uint8_t> bytes = serializeInputTapeV3(
            opts.seed, tick_hz, std::string(spec.game_id),
            cfg_h, dp_h, 1u, 1u,
            static_cast<uint32_t>(f.counterexample_events.size()),
            f.counterexample_events, f.counterexample_payload);
        tape_shas.push_back(Sha256::hex(bytes.data(), bytes.size()));

        std::string tpath;
        if (!out_dir.empty()) {
            fs::create_directories(out_dir);
            const char* fname = (f.kind == ae::sim::ExploreFindingKind::InvariantViolation)
                ? "invariant_counterexample.aei3"
                : (f.kind == ae::sim::ExploreFindingKind::SoftlockDeadEnd)
                    ? "softlock_counterexample.aei3"
                    : "target_witness.aei3";
            tpath = (fs::path(out_dir) / fname).string();
            std::ofstream tf(tpath, std::ios::binary | std::ios::trunc);
            if (!tf) throw std::runtime_error("Cannot write counterexample tape: " + tpath);
            tf.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            tf.flush();
            tf.close();
            if (!tf) throw std::runtime_error("Failed flushing/closing counterexample tape: " + tpath);
        }
        tape_paths.push_back(std::move(tpath));
    }

    const Json doc = exploreResultToJson(res, spec, dedup_str, tape_paths, tape_shas);
    const std::string dumped = doc.dump(2) + "\n";
    if (!out_json.empty()) writeTextFile(out_json, dumped);
    std::cout << dumped;
    return res.ok ? 0 : 1;
#endif
}

const CliCommandRegistrar kRegScan(
    "scan",
    "2-tier temporal physical anomaly radar (reify.scan/1, 0% value judgment)",
    "reify scan --game <lib.so> [--tape <in.aei3>] [--ticks <N>] [--assets <manifest.json>] [--emit-strip <dir>]",
    handleScanCommand);

const CliCommandRegistrar kRegExplore(
    "explore",
    "CoW+Merkle state-hash deduplicated BFS reachability & softlock verifier (reify.explore/1)",
    "reify explore --game <lib.so> [--threads <T>] [--max-depth <D>] [--deadlock-horizon <H>] [--out-dir <dir>]",
    handleExploreCommand);

} // namespace

} // namespace ae::verify
