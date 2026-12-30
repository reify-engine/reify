// engine/modules/verify/src/cli/prove_cli.cpp
// Self-registering `reify prove` CLI subcommand (`reify.prove/1`) via CliCommandRegistrar (0 edits to main.cpp).
// Runs cross-ISA 0-bit ULP Affine Smear Branch-and-Prune formal verification on built-in kinematic/physical
// models or declarative JSON expression specifications.

#include "ae/verify/affine_prover.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/json.hpp"
#include "ae/verify.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

u32 parseStrictU32(const std::string& raw, const char* flag, u32 min_v) {
    if (raw.empty()) throw std::runtime_error(std::string("prove: empty integer for ") + flag);
    for (char c : raw) {
        if (c < '0' || c > '9') {
            throw std::runtime_error(std::string("prove: invalid unsigned integer for ") + flag + ": " + raw);
        }
    }
    char* end = nullptr;
    const unsigned long long v = std::strtoull(raw.c_str(), &end, 10);
    if (!end || *end != '\0' || v < min_v || v > 0xFFFFFFFFULL) {
        throw std::runtime_error(std::string("prove: out-of-range integer for ") + flag + ": " + raw);
    }
    return static_cast<u32>(v);
}

f64 parseFiniteF64(const std::string& raw, const char* label) {
    if (raw.empty()) throw std::runtime_error(std::string("prove: empty float for ") + label);
    char* end = nullptr;
    const f64 v = std::strtod(raw.c_str(), &end);
    if (!end || *end != '\0' || !is_finite_f64(v)) {
        throw std::runtime_error(std::string("prove: invalid finite float for ") + label + ": " + raw);
    }
    return v;
}

ExprNode parseExprJson(const Json& j, const std::map<std::string, u32>& var_map) {
    if (j.isNumber()) {
        ExprNode n{};
        n.op    = ExprOp::Const;
        n.value = j.asDouble();
        if (!is_finite_f64(n.value)) throw std::runtime_error("prove: non-finite constant in spec expression");
        return n;
    }
    if (j.isString()) {
        const auto it = var_map.find(j.asString());
        if (it == var_map.end()) {
            throw std::runtime_error("prove: unknown variable in spec expression: " + j.asString());
        }
        ExprNode n{};
        n.op        = ExprOp::Var;
        n.var_index = it->second;
        return n;
    }
    if (!j.isObject() || !j.has("op")) {
        throw std::runtime_error("prove: expression node must be number, variable name, or object with 'op'");
    }
    const std::string op = j.at("op").asString();
    ExprNode          n{};

    if (op == "const") {
        n.op    = ExprOp::Const;
        n.value = j.at("value").asDouble();
        if (!is_finite_f64(n.value)) throw std::runtime_error("prove: non-finite 'const' value");
        return n;
    }
    if (op == "var") {
        n.op = ExprOp::Var;
        if (j.at("name").isString()) {
            const auto it = var_map.find(j.at("name").asString());
            if (it == var_map.end()) {
                throw std::runtime_error("prove: unknown variable: " + j.at("name").asString());
            }
            n.var_index = it->second;
        } else {
            throw std::runtime_error("prove: 'var' node requires string 'name'");
        }
        return n;
    }

    auto readArgs = [&](usize expected) {
        if (!j.has("args") || !j.at("args").isArray()) {
            throw std::runtime_error("prove: operator '" + op + "' requires array 'args'");
        }
        const auto& arr = j.at("args").asArray();
        if (arr.size() != expected) {
            throw std::runtime_error("prove: operator '" + op + "' expects " + std::to_string(expected) +
                                     " args, got " + std::to_string(arr.size()));
        }
        n.children.reserve(expected);
        for (const auto& ch : arr) {
            n.children.push_back(parseExprJson(ch, var_map));
        }
    };

    if (op == "add")         { n.op = ExprOp::Add;    readArgs(2u); }
    else if (op == "sub")    { n.op = ExprOp::Sub;    readArgs(2u); }
    else if (op == "mul")    { n.op = ExprOp::Mul;    readArgs(2u); }
    else if (op == "div")    { n.op = ExprOp::Div;    readArgs(2u); }
    else if (op == "neg")    { n.op = ExprOp::Neg;    readArgs(1u); }
    else if (op == "square") { n.op = ExprOp::Square; readArgs(1u); }
    else if (op == "sqrt")   { n.op = ExprOp::Sqrt;   readArgs(1u); }
    else if (op == "sin")    { n.op = ExprOp::Sin;    readArgs(1u); }
    else if (op == "cos")    { n.op = ExprOp::Cos;    readArgs(1u); }
    else if (op == "abs")    { n.op = ExprOp::Abs;    readArgs(1u); }
    else if (op == "min")    { n.op = ExprOp::Min;    readArgs(2u); }
    else if (op == "max")    { n.op = ExprOp::Max;    readArgs(2u); }
    else if (op == "clamp")  { n.op = ExprOp::Clamp;  readArgs(3u); }
    else {
        throw std::runtime_error("prove: unsupported expression op: " + op);
    }
    return n;
}

void applyDomainOverride(const std::string& spec, ProverBox& box) {
    std::vector<f64> lo, hi;
    std::stringstream ss(spec);
    std::string       tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const usize colon = tok.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("prove: --domain entry must be lo:hi, got: " + tok);
        }
        const f64 a = parseFiniteF64(tok.substr(0, colon), "--domain lo");
        const f64 b = parseFiniteF64(tok.substr(colon + 1u), "--domain hi");
        if (a > b) throw std::runtime_error("prove: --domain lo > hi in: " + tok);
        lo.push_back(a);
        hi.push_back(b);
    }
    if (lo.size() != box.dim()) {
        throw std::runtime_error("prove: --domain dimension mismatch (expected " + std::to_string(box.dim()) +
                                 ", got " + std::to_string(lo.size()) + ")");
    }
    box.lo = std::move(lo);
    box.hi = std::move(hi);
}

// Deterministic RFC 8259 JSON serializer emitting binary64 floats with full round-trip precision (%.17g).
void dumpJsonPreciseImpl(const Json& v, int indent, int depth, std::ostringstream& os) {
    auto writeIndent = [&](int d) {
        if (indent >= 0) {
            for (int i = 0; i < d * indent; ++i) os << ' ';
        }
    };
    if (v.isNull()) { os << "null"; return; }
    if (v.isBool()) { os << (v.asBool() ? "true" : "false"); return; }
    if (v.isUInt()) { os << v.asU64(); return; }
    if (v.isInt())  { os << v.asInt(); return; }
    if (v.isDouble()) {
        const double d = v.asDouble();
        if (!is_finite_f64(d)) {
            os << "null";
            return;
        }
        const double clean = (d == 0.0) ? 0.0 : d;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", clean);
        os << buf;
        return;
    }
    if (v.isString()) {
        os << v.dump(-1);
        return;
    }
    if (v.isArray()) {
        const auto& arr = v.asArray();
        if (arr.empty()) { os << "[]"; return; }
        os << '[';
        if (indent >= 0) os << '\n';
        for (usize i = 0; i < arr.size(); ++i) {
            writeIndent(depth + 1);
            dumpJsonPreciseImpl(arr[i], indent, depth + 1, os);
            if (i + 1 < arr.size()) os << ',';
            if (indent >= 0) os << '\n';
        }
        writeIndent(depth);
        os << ']';
        return;
    }
    if (v.isObject()) {
        const auto& obj = v.asObject();
        if (obj.empty()) { os << "{}"; return; }
        os << '{';
        if (indent >= 0) os << '\n';
        usize idx = 0;
        for (const auto& [k, val] : obj) {
            writeIndent(depth + 1);
            os << Json(k).dump(-1) << (indent >= 0 ? ": " : ":");
            dumpJsonPreciseImpl(val, indent, depth + 1, os);
            if (++idx < obj.size()) os << ',';
            if (indent >= 0) os << '\n';
        }
        writeIndent(depth);
        os << '}';
        return;
    }
}

std::string dumpJsonPrecise(const Json& v, int indent = 2) {
    std::ostringstream os;
    dumpJsonPreciseImpl(v, indent, 0, os);
    return os.str();
}

void printProveUsage() {
    std::cout
        << "Usage: reify prove (--model <name> | --spec <file.json>) [--max-boxes <n>]\n"
        << "                   [--domain <lo0:hi0,lo1:hi1,...>] [--out <cert.json>]\n"
        << "Built-in models:\n"
        << "  jump_landing_safe           Safe 24-tick jump-landing model (proves PROVED in 1 box)\n"
        << "  jump_landing_corner_defect  Localized corner defect near alpha=31.5 deg (isolates VIOLATED)\n"
        << "  projectile_clearance        Ballistic barrier clearance and landing range envelope\n"
        << "  spring_damper_stability     16-tick spring-damper overshoot and RMS energy bound\n";
}

int handleProveCommand(const CliCommandContext& ctx) {
    std::string model_name;
    std::string spec_path;
    std::string domain_override;
    std::string out_path;
    u32         max_boxes     = 8192u;
    bool        has_max_boxes = false;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        if (a == "--help" || a == "-h") {
            printProveUsage();
            return 0;
        }
        auto nextVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("prove: missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "--model")          model_name      = nextVal("--model");
        else if (a == "--spec")      spec_path       = nextVal("--spec");
        else if (a == "--domain")    domain_override = nextVal("--domain");
        else if (a == "--out")       out_path        = nextVal("--out");
        else if (a == "--max-boxes") {
            max_boxes     = parseStrictU32(nextVal("--max-boxes"), "--max-boxes", 1u);
            has_max_boxes = true;
        } else {
            throw std::runtime_error("prove: unknown option: " + a);
        }
    }

    if (model_name.empty() && spec_path.empty()) {
        throw std::runtime_error("prove: specify either --model <name> or --spec <file.json>");
    }
    if (!model_name.empty() && !spec_path.empty()) {
        throw std::runtime_error("prove: --model and --spec are mutually exclusive");
    }

    std::string              resolved_model_name;
    std::vector<std::string> param_names;
    ContinuousProofRequest   req{};
    std::vector<ExprNode>    spec_exprs; // Keep alive for spec evaluator lambdas

    if (!model_name.empty()) {
        BuiltinModelInfo info{};
        if (!buildBuiltinProverModel(model_name, info)) {
            throw std::runtime_error("prove: unknown built-in model: " + model_name);
        }
        resolved_model_name = info.name;
        param_names         = std::move(info.param_names);
        req.root_box        = std::move(info.default_domain);
        req.constraints     = std::move(info.constraints);
        req.point_eval      = std::move(info.point_eval);
        req.affine_eval     = std::move(info.affine_eval);
        req.max_boxes       = max_boxes;
    } else {
        const Json spec = Json::parseFile(spec_path);
        if (!spec.isObject()) throw std::runtime_error("prove: spec root must be a JSON object");
        resolved_model_name = spec.has("name") ? spec.at("name").asString() : std::string("custom_spec");

        if (spec.has("model")) {
            if (spec.has("parameters") || spec.has("constraints") || spec.has("expr")) {
                throw std::runtime_error("prove: spec cannot combine 'model' with custom 'parameters', 'constraints', or 'expr'");
            }
            BuiltinModelInfo info{};
            if (!buildBuiltinProverModel(spec.at("model").asString(), info)) {
                throw std::runtime_error("prove: unknown spec model: " + spec.at("model").asString());
            }
            param_names     = std::move(info.param_names);
            req.root_box    = std::move(info.default_domain);
            req.constraints = std::move(info.constraints);
            req.point_eval  = std::move(info.point_eval);
            req.affine_eval = std::move(info.affine_eval);

            if (spec.has("domain")) {
                const auto& darr = spec.at("domain").asArray();
                if (darr.size() != req.root_box.dim()) {
                    throw std::runtime_error("prove: spec 'domain' length mismatches model dimension");
                }
                for (usize i = 0; i < darr.size(); ++i) {
                    const f64 lo = darr[i].at("lo").asDouble();
                    const f64 hi = darr[i].at("hi").asDouble();
                    if (!is_finite_f64(lo) || !is_finite_f64(hi) || lo > hi) {
                        throw std::runtime_error("prove: invalid or non-finite domain bound in spec");
                    }
                    req.root_box.lo[i] = lo;
                    req.root_box.hi[i] = hi;
                }
            }
        } else {
            if (!spec.has("parameters") || !spec.at("parameters").isArray()) {
                throw std::runtime_error("prove: custom spec requires array 'parameters'");
            }
            const auto& params = spec.at("parameters").asArray();
            if (params.empty() || params.size() > kDefaultMaxAffineSymbols) {
                throw std::runtime_error("prove: parameter count must be in [1, " +
                                         std::to_string(kDefaultMaxAffineSymbols) + "]");
            }
            std::map<std::string, u32> var_map;
            for (usize i = 0; i < params.size(); ++i) {
                const std::string pname = params[i].at("name").asString();
                if (var_map.count(pname) > 0u) {
                    throw std::runtime_error("prove: duplicate parameter name: " + pname);
                }
                const f64 lo = params[i].at("lo").asDouble();
                const f64 hi = params[i].at("hi").asDouble();
                if (!is_finite_f64(lo) || !is_finite_f64(hi) || lo > hi) {
                    throw std::runtime_error("prove: invalid or non-finite parameter bound for '" + pname + "'");
                }
                var_map[pname] = static_cast<u32>(i);
                param_names.push_back(pname);
                req.root_box.lo.push_back(lo);
                req.root_box.hi.push_back(hi);
            }

            if (!spec.has("constraints") || !spec.at("constraints").isArray()) {
                throw std::runtime_error("prove: custom spec requires array 'constraints'");
            }
            const auto& carr = spec.at("constraints").asArray();
            if (carr.empty() || carr.size() > kMaxProverOutputs) {
                throw std::runtime_error("prove: constraint count must be in [1, " +
                                         std::to_string(kMaxProverOutputs) + "]");
            }
            spec_exprs.reserve(carr.size());
            for (const auto& cj : carr) {
                OutputConstraint oc{};
                oc.name = cj.at("name").asString();
                if (cj.has("lo")) {
                    oc.has_lo = true;
                    oc.lo = cj.at("lo").asDouble();
                    if (!is_finite_f64(oc.lo)) {
                        throw std::runtime_error("prove: non-finite 'lo' bound on constraint '" + oc.name + "'");
                    }
                }
                if (cj.has("hi")) {
                    oc.has_hi = true;
                    oc.hi = cj.at("hi").asDouble();
                    if (!is_finite_f64(oc.hi)) {
                        throw std::runtime_error("prove: non-finite 'hi' bound on constraint '" + oc.name + "'");
                    }
                }
                if (oc.has_lo && oc.has_hi && oc.lo > oc.hi) {
                    throw std::runtime_error("prove: inverted lo > hi bound on constraint '" + oc.name + "'");
                }
                if (cj.has("smear_weight")) {
                    oc.smear_weight = cj.at("smear_weight").asDouble();
                    if (!is_finite_f64(oc.smear_weight) || oc.smear_weight <= 0.0) {
                        throw std::runtime_error("prove: invalid smear_weight on constraint '" + oc.name + "'");
                    }
                }
                if (!oc.has_lo && !oc.has_hi) {
                    throw std::runtime_error("prove: constraint '" + oc.name + "' must specify 'lo' and/or 'hi'");
                }
                spec_exprs.push_back(parseExprJson(cj.at("expr"), var_map));
                req.constraints.push_back(std::move(oc));
            }

            req.point_eval = [&spec_exprs](const f64* x, usize dim, f64* out, usize n) {
                for (usize k = 0; k < n; ++k) out[k] = evalExprPoint(spec_exprs[k], x, dim);
            };
            req.affine_eval = [&spec_exprs](const Affine16* x, usize dim, Affine16* out, usize n) {
                for (usize k = 0; k < n; ++k) out[k] = evalExprAffine(spec_exprs[k], x, dim);
            };
        }

        if (!has_max_boxes && spec.has("max_boxes")) {
            max_boxes = static_cast<u32>(spec.at("max_boxes").asU64());
            if (max_boxes == 0u) throw std::runtime_error("prove: spec 'max_boxes' must be >= 1");
        }
        req.max_boxes = max_boxes;
    }

    if (!domain_override.empty()) {
        applyDomainOverride(domain_override, req.root_box);
    }

    const ContinuousProofResult res = proveContinuousBox(req);

    // Deterministic JSON certificate (0 wall-clock fields -> 0-bit Clang 18 == GCC 13 identical!).
    Json doc = Json::object();
    doc["protocol"]                  = "reify.prove/1";
    doc["model"]                     = resolved_model_name;
    doc["verdict"]                   = proofVerdictToString(res.verdict);
    doc["max_boxes"]                 = static_cast<int64_t>(req.max_boxes);
    doc["boxes_evaluated"]           = static_cast<int64_t>(res.boxes_evaluated);
    doc["boxes_certified"]           = static_cast<int64_t>(res.boxes_certified);
    doc["undetermined_boxes"]        = static_cast<int64_t>(res.undetermined_boxes);
    doc["max_depth_reached"]         = static_cast<int64_t>(res.max_depth_reached);
    doc["certified_volume_ratio"]    = res.certified_volume_ratio;
    doc["undetermined_volume_ratio"] = res.undetermined_volume_ratio;

    Json domArr = Json::array();
    for (usize i = 0; i < req.root_box.dim(); ++i) {
        Json p = Json::object();
        p["name"] = (i < param_names.size()) ? param_names[i] : ("x" + std::to_string(i));
        p["lo"]   = req.root_box.lo[i];
        p["hi"]   = req.root_box.hi[i];
        domArr.push(std::move(p));
    }
    doc["domain"] = std::move(domArr);

    Json conArr = Json::array();
    for (usize k = 0; k < req.constraints.size(); ++k) {
        Json cj = Json::object();
        cj["name"] = req.constraints[k].name;
        if (req.constraints[k].has_lo) cj["lo"] = req.constraints[k].lo;
        if (req.constraints[k].has_hi) cj["hi"] = req.constraints[k].hi;
        if (k < res.certified_enclosure.size() && res.certified_enclosure[k].is_finite()) {
            Json enc = Json::array();
            enc.push(res.certified_enclosure[k].lo);
            enc.push(res.certified_enclosure[k].hi);
            cj["certified_enclosure"] = std::move(enc);
        }
        conArr.push(std::move(cj));
    }
    doc["constraints"] = std::move(conArr);

    if (res.verdict == ProofVerdict::VIOLATED) {
        Json w = Json::object();
        w["violated_constraint"] = (res.violated_constraint_index < req.constraints.size())
            ? req.constraints[res.violated_constraint_index].name
            : std::string("unknown");
        Json pt = Json::object();
        for (usize i = 0; i < res.witness_point.size(); ++i) {
            const std::string key = (i < param_names.size()) ? param_names[i] : ("x" + std::to_string(i));
            pt[key]               = res.witness_point[i];
        }
        w["point"] = std::move(pt);
        Json ov = Json::object();
        for (usize k = 0; k < res.witness_outputs.size() && k < req.constraints.size(); ++k) {
            if (is_finite_f64(res.witness_outputs[k])) {
                ov[req.constraints[k].name] = res.witness_outputs[k];
            } else {
                ov[req.constraints[k].name] = "non_finite";
            }
        }
        w["outputs"] = std::move(ov);
        doc["witness"] = std::move(w);
    }

    if (res.verdict == ProofVerdict::UNDETERMINED && res.worst_candidate_box.dim() == req.root_box.dim()) {
        Json wc = Json::object();
        Json boxArr = Json::array();
        for (usize i = 0; i < res.worst_candidate_box.dim(); ++i) {
            Json b = Json::object();
            b["name"] = (i < param_names.size()) ? param_names[i] : ("x" + std::to_string(i));
            b["lo"]   = res.worst_candidate_box.lo[i];
            b["hi"]   = res.worst_candidate_box.hi[i];
            boxArr.push(std::move(b));
        }
        wc["box"] = std::move(boxArr);
        Json rngArr = Json::array();
        for (usize k = 0; k < res.worst_candidate_ranges.size() && k < req.constraints.size(); ++k) {
            Json rj = Json::object();
            rj["name"] = req.constraints[k].name;
            if (res.worst_candidate_ranges[k].is_finite()) {
                rj["lo"] = res.worst_candidate_ranges[k].lo;
                rj["hi"] = res.worst_candidate_ranges[k].hi;
            } else {
                rj["range"] = "unbounded";
            }
            rngArr.push(std::move(rj));
        }
        wc["enclosure_ranges"] = std::move(rngArr);
        doc["worst_candidate"] = std::move(wc);
    }

    doc["proof_hash_64"] = ae::hexU64(res.proof_hash_64);

    const std::string dumped = dumpJsonPrecise(doc, 2) + "\n";
    if (!out_path.empty()) {
        fs::path p(out_path);
        if (p.has_parent_path() && !p.parent_path().empty()) {
            fs::create_directories(p.parent_path());
        }
        std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("prove: cannot open --out file: " + out_path);
        f.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
        f.flush();
        if (!f) throw std::runtime_error("prove: failed writing --out file: " + out_path);
    }
    std::cout << dumped;
    if (res.verdict == ProofVerdict::PROVED) return 0;
    if (res.verdict == ProofVerdict::VIOLATED) return 1;
    return 2;
}

const CliCommandRegistrar kRegProve(
    "prove",
    "Run cross-ISA 0-bit ULP affine Smear Branch-and-Prune continuous formal verification",
    "reify prove (--model <name> | --spec <file.json>) [--max-boxes <n>] [--domain <lo:hi,...>] [--out <cert.json>]",
    handleProveCommand);

} // namespace

} // namespace ae::verify
