// engine/modules/verify/src/cli/query_causal_cli.cpp
// Self-registering `reify query-causal` CLI subcommand (`reify.query_causal/1`) via CliCommandRegistrar
// (0 edits to main.cpp). Queries binary (.aelg) or JSON spacetime ledgers, or deterministic demo multiverses,
// returning bit-exact temporal causal hits, columnar superblock pre-window sensitivity rankings, and parallel-universe bifurcation maps.

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/spacetime_ledger.hpp"
#include "ae/core/hash.hpp"
#include "ae/json.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

u64 parseStrictU64(const std::string& raw, const char* flag) {
    if (raw.empty()) throw std::runtime_error(std::string("query-causal: empty integer for ") + flag);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("query-causal: invalid integer for ") + flag + ": " + raw);
    }
    return static_cast<u64>(v);
}

u32 parseStrictU32(const std::string& raw, const char* flag, u32 min_v = 0u) {
    const u64 v = parseStrictU64(raw, flag);
    if (v < min_v || v > 0xFFFFFFFFULL) {
        throw std::runtime_error(std::string("query-causal: out-of-range integer for ") + flag + ": " + raw);
    }
    return static_cast<u32>(v);
}

PredicateOp parsePredicateOp(const std::string& op) {
    if (op == "<"  || op == "lt") return PredicateOp::Lt;
    if (op == "<=" || op == "le") return PredicateOp::Le;
    if (op == ">"  || op == "gt") return PredicateOp::Gt;
    if (op == ">=" || op == "ge") return PredicateOp::Ge;
    if (op == "==" || op == "eq") return PredicateOp::Eq;
    if (op == "!=" || op == "ne") return PredicateOp::Ne;
    throw std::runtime_error("query-causal: unknown predicate op: " + op);
}

u32 resolveColumnIndex(const SpacetimeLedger& lg, const std::string& col_spec) {
    const auto& names = lg.columnNames();
    for (usize i = 0; i < names.size(); ++i) {
        if (names[i] == col_spec) return static_cast<u32>(i);
    }
    // Try numeric column index
    char* end = nullptr;
    const unsigned long long idx = std::strtoull(col_spec.c_str(), &end, 10);
    if (end && *end == '\0' && idx < lg.columns()) {
        return static_cast<u32>(idx);
    }
    throw std::runtime_error("query-causal: unknown column name or index: " + col_spec);
}

SpacetimeLedger loadLedgerFromJsonFile(const std::string& path) {
    const Json j = Json::parseFile(path);
    if (!j.isObject()) throw std::runtime_error("query-causal: input JSON root must be an object");

    const u32 U     = static_cast<u32>(j.at("universes").asU64());
    const u32 T     = static_cast<u32>(j.at("ticks").asU64());
    const u32 quant = j.has("quant_scale") ? static_cast<u32>(j.at("quant_scale").asU64()) : 256u;

    const auto& col_arr = j.at("columns").asArray();
    const u32   C       = static_cast<u32>(col_arr.size());
    if (U == 0u || T == 0u || C == 0u || C > kLedgerMaxColumns) {
        throw std::runtime_error("query-causal: invalid universes/ticks/columns dimensions in JSON input");
    }
    std::vector<std::string> col_names;
    col_names.reserve(C);
    for (const auto& c : col_arr) col_names.push_back(c.asString());

    std::vector<PredicateRule> rules;
    if (j.has("predicates") && j.at("predicates").isArray()) {
        for (const auto& pj : j.at("predicates").asArray()) {
            PredicateRule pr{};
            pr.name = pj.at("name").asString();
            if (pj.at("column").isString()) {
                const std::string cname = pj.at("column").asString();
                bool found = false;
                for (u32 ci = 0; ci < C; ++ci) {
                    if (col_names[ci] == cname) { pr.col_index = ci; found = true; break; }
                }
                if (!found) throw std::runtime_error("query-causal: predicate references unknown column: " + cname);
            } else {
                pr.col_index = static_cast<u32>(pj.at("column").asU64());
            }
            pr.op = parsePredicateOp(pj.at("op").asString());
            if (pj.has("threshold_q")) {
                pr.threshold_q = static_cast<i32>(pj.at("threshold_q").asInt());
            } else {
                const f64 th = pj.at("threshold").asDouble();
                if (!det_quantize_f64_to_i32(th, quant, pr.threshold_q)) {
                    throw std::runtime_error("query-causal: predicate threshold out of quantized i32 range");
                }
            }
            rules.push_back(std::move(pr));
        }
    }

    SpacetimeLedger lg;
    if (j.has("values_q")) {
        const auto& varr = j.at("values_q").asArray();
        const usize expect = static_cast<usize>(U) * T * C;
        if (varr.size() != expect) {
            throw std::runtime_error("query-causal: values_q length mismatch (expected " + std::to_string(expect) +
                                     ", got " + std::to_string(varr.size()) + ")");
        }
        std::vector<i32> qvals(expect);
        for (usize i = 0; i < expect; ++i) qvals[i] = static_cast<i32>(varr[i].asInt());
        if (!lg.ingestQuantized(U, T, C, quant, col_names, qvals.data(), rules)) {
            throw std::runtime_error("query-causal: failed ingesting quantized JSON ledger");
        }
    } else if (j.has("values")) {
        const auto& varr = j.at("values").asArray();
        const usize expect = static_cast<usize>(U) * T * C;
        if (varr.size() != expect) {
            throw std::runtime_error("query-causal: values length mismatch (expected " + std::to_string(expect) +
                                     ", got " + std::to_string(varr.size()) + ")");
        }
        std::vector<f32> fvals(expect);
        for (usize i = 0; i < expect; ++i) fvals[i] = static_cast<f32>(varr[i].asDouble());
        if (!lg.ingestFloat32(U, T, C, quant, col_names, fvals.data(), rules)) {
            throw std::runtime_error("query-causal: failed ingesting float JSON ledger");
        }
    } else {
        throw std::runtime_error("query-causal: JSON input must contain 'values' or 'values_q'");
    }
    return lg;
}

void printQueryCausalUsage() {
    std::cout
        << "Usage: reify query-causal (--ledger <file.aelg> | --input <file.json> | --demo-multiverse)\n"
        << "                          [--universes <U>] [--ticks <T>] [--seed <u64>]\n"
        << "                          [--onset <pred>] [--min-lag <L>] [--within-ticks <delta>] [--target <pred>]\n"
        << "                          [--onset-mode edge|all] [--window <W>] [--target-col <name|idx>]\n"
        << "                          [--negate-target] [--ref-universe <u32>] [--max-hits <n>]\n"
        << "                          [--write-ledger <out.aelg>] [--out <report.json>]\n";
}

int handleQueryCausalCommand(const CliCommandContext& ctx) {
    std::string ledger_path;
    std::string input_json_path;
    std::string write_ledger_path;
    std::string out_path;
    bool        demo_mode      = false;
    u32         demo_universes = 256u;
    u32         demo_ticks     = 256u;
    u64         demo_seed      = 0x123456789ABCDEF0ULL;

    std::string onset_pred     = "stamina_zero";
    std::string target_pred    = "heavy_damage";
    u32         within_ticks   = 12u;
    u32         min_lag        = 1u;
    bool        edge_only      = true;
    u32         window_ticks   = 30u;
    std::string target_col_str = "hp_delta";
    bool        negate_target  = false;
    bool        has_negate_arg = false;
    u32         ref_universe   = 0u;
    u32         max_hits       = 32u;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        if (a == "--help" || a == "-h") {
            printQueryCausalUsage();
            return 0;
        }
        auto nextVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("query-causal: missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "--ledger")              ledger_path       = nextVal("--ledger");
        else if (a == "--input")          input_json_path   = nextVal("--input");
        else if (a == "--demo-multiverse") demo_mode        = true;
        else if (a == "--universes")      demo_universes    = parseStrictU32(nextVal("--universes"), "--universes", 1u);
        else if (a == "--ticks")          demo_ticks        = parseStrictU32(nextVal("--ticks"), "--ticks", 1u);
        else if (a == "--seed")           demo_seed         = parseStrictU64(nextVal("--seed"), "--seed");
        else if (a == "--onset")          onset_pred        = nextVal("--onset");
        else if (a == "--target")         target_pred       = nextVal("--target");
        else if (a == "--min-lag")        min_lag           = parseStrictU32(nextVal("--min-lag"), "--min-lag", 0u);
        else if (a == "--within-ticks")   within_ticks      = parseStrictU32(nextVal("--within-ticks"), "--within-ticks", 0u);
        else if (a == "--onset-mode") {
            const std::string m = nextVal("--onset-mode");
            if (m == "edge") edge_only = true;
            else if (m == "all") edge_only = false;
            else throw std::runtime_error("query-causal: --onset-mode must be 'edge' or 'all'");
        }
        else if (a == "--edge-only")      edge_only         = true;
        else if (a == "--all-ticks")      edge_only         = false;
        else if (a == "--window")         window_ticks      = parseStrictU32(nextVal("--window"), "--window", 0u);
        else if (a == "--target-col")     target_col_str    = nextVal("--target-col");
        else if (a == "--negate-target")  { negate_target = true; has_negate_arg = true; }
        else if (a == "--ref-universe")   ref_universe      = parseStrictU32(nextVal("--ref-universe"), "--ref-universe", 0u);
        else if (a == "--max-hits")       max_hits          = parseStrictU32(nextVal("--max-hits"), "--max-hits", 0u);
        else if (a == "--write-ledger")   write_ledger_path = nextVal("--write-ledger");
        else if (a == "--out")            out_path          = nextVal("--out");
        else {
            throw std::runtime_error("query-causal: unknown option: " + a);
        }
    }

    const int src_count = (!ledger_path.empty() ? 1 : 0) + (!input_json_path.empty() ? 1 : 0) + (demo_mode ? 1 : 0);
    if (src_count != 1) {
        throw std::runtime_error("query-causal: specify exactly one of --ledger, --input, or --demo-multiverse");
    }

    SpacetimeLedger lg;
    if (!ledger_path.empty()) {
        if (!lg.loadBinary(ledger_path)) {
            throw std::runtime_error("query-causal: failed loading binary ledger: " + ledger_path);
        }
    } else if (!input_json_path.empty()) {
        lg = loadLedgerFromJsonFile(input_json_path);
    } else {
        lg = SpacetimeLedger::buildDemoMultiverse(demo_universes, demo_ticks, demo_seed);
        if (!has_negate_arg && target_col_str == "hp_delta") {
            negate_target = true; // Positive damage magnitude for hp_delta in demo multiverse
        }
    }

    if (!write_ledger_path.empty()) {
        if (!lg.saveBinary(write_ledger_path)) {
            throw std::runtime_error("query-causal: failed writing binary ledger: " + write_ledger_path);
        }
    }

    if (ref_universe >= lg.universes()) {
        throw std::runtime_error("query-causal: --ref-universe out of range");
    }

    if (min_lag > within_ticks) {
        throw std::runtime_error("query-causal: --min-lag (" + std::to_string(min_lag) +
                                 ") exceeds --within-ticks (" + std::to_string(within_ticks) + ")");
    }
    if (lg.findPredicate(onset_pred) == nullptr) {
        throw std::runtime_error("query-causal: unknown onset predicate: " + onset_pred);
    }
    if (lg.findPredicate(target_pred) == nullptr) {
        throw std::runtime_error("query-causal: unknown target predicate: " + target_pred);
    }

    const u32 target_col = resolveColumnIndex(lg, target_col_str);

    CausalQuerySpec qspec{};
    qspec.onset_predicate  = onset_pred;
    qspec.target_predicate = target_pred;
    qspec.within_ticks     = within_ticks;
    qspec.min_lag          = min_lag;
    qspec.edge_only        = edge_only;

    const CausalQueryResult qres  = lg.queryCausal(qspec);
    if (!qres.ok) {
        throw std::runtime_error("query-causal: " + qres.error_message);
    }
    const SensitivityReport srep  = lg.computeSensitivityO1(qres.hits, window_ticks, target_col, negate_target);
    const BifurcationMap    bmap  = lg.findAllBifurcations(ref_universe);
    const LedgerStorageStats stat = lg.storageStats();

    u64 combined_words[3] = {qres.hits_hash_64, srep.sensitivity_hash_64, bmap.bifurcation_hash_64};
    u8  comb_le[24];
    for (int k = 0; k < 3; ++k) {
        for (int b = 0; b < 8; ++b) {
            comb_le[k * 8 + b] = static_cast<u8>((combined_words[k] >> (b * 8)) & 0xFFULL);
        }
    }
    const u64 result_hash = ae::core::xxh3_64(comb_le, sizeof(comb_le), 0x90E47CA05A100001ULL);

    Json doc = Json::object();
    doc["protocol"]    = "reify.query_causal/1";
    doc["universes"]   = static_cast<int64_t>(lg.universes());
    doc["ticks"]       = static_cast<int64_t>(lg.ticks());
    doc["columns"]     = static_cast<int64_t>(lg.columns());
    doc["quant_scale"] = static_cast<int64_t>(lg.quantScale());

    Json st = Json::object();
    st["raw_aos_bytes"]            = stat.raw_aos_bytes;
    st["rle_delta_bytes"]          = stat.rle_delta_bytes;
    st["escape_bytes"]             = stat.escape_bytes;
    st["checkpoint_bytes"]         = stat.checkpoint_bytes;
    st["index_bytes"]              = stat.index_bytes;
    st["prefix_sum_bytes"]         = stat.prefix_sum_bytes;
    st["compressed_stream_bytes"]  = stat.compressed_stream_bytes;
    st["total_resident_ram_bytes"] = stat.total_resident_ram_bytes;
    st["escape_count"]             = stat.escape_count;
    st["compression_ratio"]        = stat.compression_ratio;
    doc["storage_stats"]           = std::move(st);

    Json cq = Json::object();
    cq["onset_predicate"]  = onset_pred;
    cq["target_predicate"] = target_pred;
    cq["min_lag"]          = static_cast<int64_t>(min_lag);
    cq["within_ticks"]     = static_cast<int64_t>(within_ticks);
    cq["onset_mode"]       = edge_only ? "edge" : "all";
    cq["hit_count"]        = static_cast<int64_t>(qres.hits.size());
    cq["hits_hash_64"]     = ae::hexU64(qres.hits_hash_64);
    Json sh = Json::array();
    const usize show_hits = std::min<usize>(qres.hits.size(), max_hits);
    for (usize i = 0; i < show_hits; ++i) {
        Json h = Json::object();
        h["universe"]  = static_cast<int64_t>(qres.hits[i].universe);
        h["t0_onset"]  = static_cast<int64_t>(qres.hits[i].t0_onset);
        h["t1_target"] = static_cast<int64_t>(qres.hits[i].t1_target);
        sh.push(std::move(h));
    }
    cq["sample_hits"] = std::move(sh);
    doc["causal_query"] = std::move(cq);

    Json sens = Json::object();
    sens["window_ticks"]                = static_cast<int64_t>(srep.window_ticks);
    sens["target_column"]               = lg.columnNames()[target_col];
    sens["samples_used"]                = srep.samples_used;
    sens["has_counterfactual_baseline"] = srep.has_counterfactual_baseline;
    sens["non_hit_control_count"]       = static_cast<int64_t>(srep.non_hit_control_count);
    sens["ranking_rule"]                = "zero_var_abs_delta_desc_then_abs_z_desc_then_abs_pearson_desc";
    sens["sensitivity_hash_64"]         = ae::hexU64(srep.sensitivity_hash_64);
    Json rarr = Json::array();
    for (const auto& cs : srep.ranked) {
        Json c = Json::object();
        c["column_index"]              = static_cast<int64_t>(cs.col_index);
        c["column_name"]               = cs.col_name;
        c["pearson_corr"]              = cs.pearson_corr;
        c["counterfactual_z"]          = cs.has_counterfactual_z ? Json(cs.counterfactual_z) : Json(nullptr);
        c["counterfactual_mean_delta"] = cs.has_counterfactual_delta ? Json(cs.counterfactual_mean_delta) : Json(nullptr);
        if (!cs.counterfactual_z_reason.empty()) {
            c["counterfactual_z_reason"] = cs.counterfactual_z_reason;
        }
        c["mean_pre_window"]           = cs.mean_pre_window;
        c["mean_delta_rate"]           = cs.mean_delta_rate;
        rarr.push(std::move(c));
    }
    sens["ranking"] = std::move(rarr);
    doc["sensitivity_ranking"] = std::move(sens);

    Json bm = Json::object();
    bm["ref_universe"]        = static_cast<int64_t>(bmap.ref_universe);
    bm["universes_diverged"]  = static_cast<int64_t>(bmap.universes_diverged);
    bm["earliest_div_tick"]   = static_cast<int64_t>(bmap.earliest_div_tick);
    bm["bifurcation_hash_64"] = ae::hexU64(bmap.bifurcation_hash_64);
    Json sd = Json::array();
    const usize show_divs = std::min<usize>(bmap.divergences.size(), max_hits);
    for (usize i = 0; i < show_divs; ++i) {
        Json d = Json::object();
        d["universe"]    = static_cast<int64_t>(bmap.divergences[i].other_universe);
        d["first_tick"]  = static_cast<int64_t>(bmap.divergences[i].first_tick);
        d["column_mask"] = ae::hexU64(bmap.divergences[i].column_mask);
        sd.push(std::move(d));
    }
    bm["sample_divergences"] = std::move(sd);
    doc["bifurcation_map"]   = std::move(bm);

    doc["result_hash_64"] = ae::hexU64(result_hash);

    const std::string dumped = doc.dump(2) + "\n";
    if (!out_path.empty()) {
        fs::path p(out_path);
        if (p.has_parent_path() && !p.parent_path().empty()) {
            fs::create_directories(p.parent_path());
        }
        std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("query-causal: cannot open --out file: " + out_path);
        f.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
        f.flush();
        if (!f) throw std::runtime_error("query-causal: failed writing --out file: " + out_path);
    }
    std::cout << dumped;
    return 0;
}

const CliCommandRegistrar kRegQueryCausal(
    "query-causal",
    "Run sub-millisecond temporal causal queries, columnar superblock sensitivity ranking, and bifurcation maps on spacetime ledgers",
    "reify query-causal (--ledger <file.aelg> | --input <file.json> | --demo-multiverse) [--onset <p>] [--within-ticks <d>] [--target <p>] [--window <W>]",
    handleQueryCausalCommand);

} // namespace

} // namespace ae::verify
