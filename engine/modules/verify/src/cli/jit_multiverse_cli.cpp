// engine/modules/verify/src/cli/jit_multiverse_cli.cpp
// Self-registering `reify multiverse` CLI subcommand (`reify.multiverse/1`).
// Runs N Reify-IR code variants x M parallel universes via ae::jit (Reify-Wavefront + Reify-Slack)
// and emits deterministic state hashes, minimum slack, static wcet_ops, and 4 KiB page masks as JSON.
// Zero edits to main.cpp (registers automatically via CliCommandRegistrar).

#include "ae/verify/cli_registry.hpp"
#include "ae/json.hpp"

#if defined(AE_CLI_HAS_JIT)
#include "ae/jit/jit.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

#if defined(AE_CLI_HAS_JIT)

const char* hostArchTag() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#else
    return "portable";
#endif
}

std::string hexU64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::vector<uint8_t> readBinaryFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("multiverse: cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("multiverse: cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("multiverse: failed reading file: " + path);
    }
    return out;
}

ae::jit::ExecBackend parseBackend(const std::string& s) {
    if (s == "auto")          return ae::jit::ExecBackend::Auto;
    if (s == "wavefront")     return ae::jit::ExecBackend::NativeWave;
    if (s == "scalar")        return ae::jit::ExecBackend::NativeScalar;
    if (s == "interpreter")   return ae::jit::ExecBackend::Interpreter;
    if (s == "portable_simd") return ae::jit::ExecBackend::PortableSimd;
    throw std::runtime_error("multiverse: unknown --backend '" + s +
                             "' (expected auto|wavefront|scalar|interpreter|portable_simd)");
}

ae::jit::AeIrOp parseOpName(const std::string& s) {
    using Op = ae::jit::AeIrOp;
    if (s == "NOP")             return Op::NOP;
    if (s == "LOAD_STATE")      return Op::LOAD_STATE;
    if (s == "STORE_STATE")     return Op::STORE_STATE;
    if (s == "CONST_F32")       return Op::CONST_F32;
    if (s == "FADD")            return Op::FADD;
    if (s == "FSUB")            return Op::FSUB;
    if (s == "FMUL")            return Op::FMUL;
    if (s == "FDIV")            return Op::FDIV;
    if (s == "FSQRT")           return Op::FSQRT;
    if (s == "FABS")            return Op::FABS;
    if (s == "FNEG")            return Op::FNEG;
    if (s == "FMIN")            return Op::FMIN;
    if (s == "FMAX")            return Op::FMAX;
    if (s == "FSELECT_LT")      return Op::FSELECT_LT;
    if (s == "FSELECT_EQ")      return Op::FSELECT_EQ;
    if (s == "CANON_FP")        return Op::CANON_FP;
    if (s == "SLACK_LT")        return Op::SLACK_LT;
    if (s == "FOR_BEGIN")       return Op::FOR_BEGIN;
    if (s == "FOR_END")         return Op::FOR_END;
    if (s == "RET")             return Op::RET;
    if (s == "LOAD_STATE_I32")  return Op::LOAD_STATE_I32;
    if (s == "STORE_STATE_I32") return Op::STORE_STATE_I32;
    if (s == "CONST_I32")       return Op::CONST_I32;
    if (s == "IADD")            return Op::IADD;
    if (s == "ISUB")            return Op::ISUB;
    if (s == "IMUL")            return Op::IMUL;
    if (s == "ISELECT_LT")      return Op::ISELECT_LT;
    if (s == "ISELECT_EQ")      return Op::ISELECT_EQ;
    if (s == "I32_TO_F32")      return Op::I32_TO_F32;
    throw std::runtime_error("multiverse: unknown Reify-IR opcode: " + s);
}

ae::jit::AeIrProgram parseProgramJson(const Json& vobj) {
    if (!vobj.isObject()) throw std::runtime_error("multiverse: variant entry must be a JSON object");

    if (vobj.has("binary_path")) {
        const auto raw = readBinaryFile(vobj.at("binary_path").asString());
        ae::jit::AeIrProgram prog{};
        if (!ae::jit::deserializeProgram(raw.data(), raw.size(), prog)) {
            throw std::runtime_error("multiverse: invalid RFIR binary file: " + vobj.at("binary_path").asString());
        }
        return prog;
    }

    ae::jit::AeIrProgram prog{};
    prog.state_bytes = static_cast<uint32_t>(vobj.at("state_bytes").asU64());
    prog.slack_slots = vobj.has("slack_slots") ? static_cast<uint32_t>(vobj.at("slack_slots").asU64()) : 0u;

    if (vobj.has("consts")) {
        for (const auto& c : vobj.at("consts").asArray()) {
            prog.consts.push_back(static_cast<float>(c.asDouble()));
        }
    }
    if (!vobj.has("instructions") || !vobj.at("instructions").isArray()) {
        throw std::runtime_error("multiverse: variant missing 'instructions' array");
    }
    for (const auto& item : vobj.at("instructions").asArray()) {
        if (!item.isObject()) throw std::runtime_error("multiverse: instruction must be a JSON object");
        ae::jit::AeIrInst ins{};
        ins.op   = parseOpName(item.at("op").asString());
        ins.dst  = item.has("dst")  ? static_cast<uint8_t>(item.at("dst").asU64())  : 0u;
        ins.src0 = item.has("src0") ? static_cast<uint8_t>(item.at("src0").asU64()) : 0u;
        ins.src1 = item.has("src1") ? static_cast<uint8_t>(item.at("src1").asU64()) : 0u;
        if (item.has("imm")) {
            ins.imm = static_cast<uint32_t>(item.at("imm").asU64());
        } else if (item.has("r_true") && item.has("r_false")) {
            ins.imm = ae::jit::packSelectRegs(
                static_cast<uint8_t>(item.at("r_true").asU64()),
                static_cast<uint8_t>(item.at("r_false").asU64()));
        } else if (item.has("trip_count")) {
            const uint16_t trips  = static_cast<uint16_t>(item.at("trip_count").asU64());
            const uint16_t stride = item.has("stride_bytes")
                ? static_cast<uint16_t>(item.at("stride_bytes").asU64())
                : 0u;
            ins.imm = ae::jit::packForBeginImm(trips, stride);
        }
        prog.code.push_back(ins);
    }
    return prog;
}

uint64_t parseU64Arg(const std::string& s, const char* label) {
    if (s.empty()) throw std::runtime_error(std::string("multiverse: empty value for ") + label);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("multiverse: invalid integer for ") + label + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

#endif // AE_CLI_HAS_JIT

int handleMultiverseCommand(const CliCommandContext& ctx) {
#if !defined(AE_CLI_HAS_JIT)
    (void)ctx;
    Json err = Json::object();
    err["protocol"]   = "reify.multiverse/1";
    err["ok"]         = false;
    err["error_code"] = "JIT_MODULE_UNAVAILABLE";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    std::string spec_path;
    std::string batch_bin_path;
    std::string out_path;
    std::string backend_str = "auto";
    uint32_t num_variants   = 16u;
    uint32_t universes      = 8u;
    uint32_t ticks          = 32u;
    uint32_t threads        = 1u;
    uint32_t entities       = 16u;
    uint64_t seed           = 0u;
    bool has_variants_arg   = false;
    bool has_universes_arg  = false;
    bool has_ticks_arg      = false;
    bool has_threads_arg    = false;
    bool has_backend_arg    = false;
    bool full_variants      = false;
    bool synthetic_bench    = false;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("multiverse: missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "-h" || a == "--help") {
            std::cout << "Usage: reify multiverse [--spec <spec.json> | --batch-bin <batch.rfmb>] "
                         "[--synthetic-bench] [--variants N] [--universes M] [--ticks T] [--threads K] "
                         "[--backend auto|wavefront|scalar|interpreter|portable_simd] "
                         "[--seed S] [--full-variants] [--out <report.json>]\n";
            return 0;
        } else if (a == "--spec")          spec_path       = needVal("--spec");
        else if (a == "--batch-bin")       batch_bin_path  = needVal("--batch-bin");
        else if (a == "--out")             out_path        = needVal("--out");
        else if (a == "--backend")         { backend_str   = needVal("--backend"); has_backend_arg = true; }
        else if (a == "--variants")        { num_variants  = static_cast<uint32_t>(parseU64Arg(needVal("--variants"), "--variants")); has_variants_arg = true; }
        else if (a == "--universes")       { universes     = static_cast<uint32_t>(parseU64Arg(needVal("--universes"), "--universes")); has_universes_arg = true; }
        else if (a == "--ticks")           { ticks         = static_cast<uint32_t>(parseU64Arg(needVal("--ticks"), "--ticks")); has_ticks_arg = true; }
        else if (a == "--threads")         { threads       = static_cast<uint32_t>(parseU64Arg(needVal("--threads"), "--threads")); has_threads_arg = true; }
        else if (a == "--entities")        { entities      = static_cast<uint32_t>(parseU64Arg(needVal("--entities"), "--entities")); }
        else if (a == "--seed")            { seed          = parseU64Arg(needVal("--seed"), "--seed"); }
        else if (a == "--full-variants")   { full_variants = true; }
        else if (a == "--synthetic-bench") { synthetic_bench = true; }
        else {
            throw std::runtime_error("multiverse: unknown argument: " + a);
        }
    }

    std::vector<ae::jit::AeIrProgram> programs;
    std::vector<std::string> variant_ids;
    std::vector<std::vector<std::vector<uint8_t>>> init_states;

    if (!spec_path.empty()) {
        const Json spec = Json::parseFile(spec_path);
        if (!spec.isObject()) throw std::runtime_error("multiverse: --spec root must be a JSON object");
        if (spec.has("ticks") && !has_ticks_arg)
            ticks = static_cast<uint32_t>(spec.at("ticks").asU64());
        if (spec.has("universes_per_variant") && !has_universes_arg)
            universes = static_cast<uint32_t>(spec.at("universes_per_variant").asU64());
        if (spec.has("threads") && !has_threads_arg)
            threads = static_cast<uint32_t>(spec.at("threads").asU64());
        if (spec.has("backend") && !has_backend_arg)
            backend_str = spec.at("backend").asString();
        if (spec.has("seed"))
            seed = spec.at("seed").asU64();

        if (spec.has("variants") && spec.at("variants").isArray()) {
            const auto& arr = spec.at("variants").asArray();
            programs.reserve(arr.size());
            variant_ids.reserve(arr.size());
            init_states.resize(arr.size());
            for (size_t v = 0u; v < arr.size(); ++v) {
                const Json& vo = arr[v];
                ae::jit::AeIrProgram p = parseProgramJson(vo);
                const std::string vid = vo.has("id") ? vo.at("id").asString() : ("variant_" + std::to_string(v));
                init_states[v].resize(universes);
                for (uint32_t u = 0u; u < universes; ++u) {
                    init_states[v][u].assign(p.state_bytes, 0u);
                    if (vo.has("initial_states") && vo.at("initial_states").isArray() &&
                        u < vo.at("initial_states").asArray().size()) {
                        const auto& st_arr = vo.at("initial_states").asArray()[u].asArray();
                        const size_t n_f32 = std::min<size_t>(st_arr.size(), p.state_bytes / 4u);
                        for (size_t k = 0u; k < n_f32; ++k) {
                            const float val = static_cast<float>(st_arr[k].asDouble());
                            std::memcpy(init_states[v][u].data() + k * 4u, &val, 4u);
                        }
                    } else if (vo.has("initial_state") && vo.at("initial_state").isArray()) {
                        const auto& st_arr = vo.at("initial_state").asArray();
                        const size_t n_f32 = std::min<size_t>(st_arr.size(), p.state_bytes / 4u);
                        for (size_t k = 0u; k < n_f32; ++k) {
                            const float val = static_cast<float>(st_arr[k].asDouble());
                            std::memcpy(init_states[v][u].data() + k * 4u, &val, 4u);
                        }
                    } else if (synthetic_bench) {
                        // Opt-in synthetic benchmark channel seeding only when explicitly requested
                        const uint32_t n_f32 = p.state_bytes / 4u;
                        if (n_f32 % 8u == 0u && n_f32 > 0u) {
                            ae::jit::initSyntheticChannelState(
                                reinterpret_cast<float*>(init_states[v][u].data()),
                                n_f32 / 8u,
                                static_cast<uint32_t>(seed + v * universes + u));
                        }
                    }
                    // Otherwise caller-supplied state is left cleanly zero-initialized (no implicit state injection).
                }
                programs.push_back(std::move(p));
                variant_ids.push_back(vid);
            }
        } else {
            if (spec.has("num_variants") && !has_variants_arg) {
                num_variants = static_cast<uint32_t>(spec.at("num_variants").asU64());
            }
            if (spec.has("entities")) {
                entities = static_cast<uint32_t>(spec.at("entities").asU64());
            }
        }
    } else if (!batch_bin_path.empty()) {
        const auto raw = readBinaryFile(batch_bin_path);
        if (!ae::jit::deserializeProgramBatch(raw.data(), raw.size(), programs)) {
            ae::jit::AeIrProgram single{};
            if (!ae::jit::deserializeProgram(raw.data(), raw.size(), single)) {
                throw std::runtime_error("multiverse: invalid RFMB/RFIR binary file: " + batch_bin_path);
            }
            programs.push_back(std::move(single));
        }
        variant_ids.reserve(programs.size());
        init_states.resize(programs.size());
        for (size_t v = 0u; v < programs.size(); ++v) {
            variant_ids.push_back("bin_" + std::to_string(v));
            init_states[v].resize(universes);
            const uint32_t st_b = programs[v].state_bytes;
            for (uint32_t u = 0u; u < universes; ++u) {
                init_states[v][u].assign(st_b, 0u);
                if (synthetic_bench) {
                    const uint32_t n_f32 = st_b / 4u;
                    if (n_f32 >= 8u && (n_f32 % 8u) == 0u) {
                        ae::jit::initSyntheticChannelState(
                            reinterpret_cast<float*>(init_states[v][u].data()),
                            n_f32 / 8u,
                            static_cast<uint32_t>(seed + v * universes + u));
                    }
                }
            }
        }
    }

    // Built-in synthetic dynamics benchmark preset when no explicit variant list was provided
    if (programs.empty()) {
        programs.reserve(num_variants);
        variant_ids.reserve(num_variants);
        init_states.resize(num_variants);
        for (uint32_t v = 0u; v < num_variants; ++v) {
            programs.push_back(ae::jit::makeSyntheticDynamicsVariant(static_cast<uint32_t>(seed) + v, entities));
            variant_ids.push_back("preset_" + std::to_string(v));
            init_states[v].resize(universes);
            const uint32_t st_b = programs[v].state_bytes;
            for (uint32_t u = 0u; u < universes; ++u) {
                init_states[v][u].assign(st_b, 0u);
                ae::jit::initSyntheticChannelState(
                    reinterpret_cast<float*>(init_states[v][u].data()),
                    entities,
                    static_cast<uint32_t>(seed + v * universes + u));
            }
        }
    }

    ae::jit::CompiledBatch batch;
    uint32_t failed_idx = 0u;
    ae::jit::VerifyProof failed_proof{};
    if (!batch.compile(std::move(programs), {}, &failed_idx, &failed_proof)) {
        Json err = Json::object();
        err["protocol"]        = "reify.multiverse/1";
        err["ok"]              = false;
        err["error_code"]      = ae::jit::verifyErrorName(failed_proof.error);
        err["error_detail"]    = failed_proof.error_detail;
        err["failed_variant"]  = static_cast<uint64_t>(failed_idx);
        err["error_pc"]        = static_cast<uint64_t>(failed_proof.error_pc);
        const std::string txt = err.dump(2) + "\n";
        if (!out_path.empty()) {
            std::ofstream of(out_path, std::ios::binary);
            of << txt;
        }
        std::cout << txt;
        return 3;
    }

    ae::jit::MultiverseRunConfig cfg{};
    cfg.universes_per_variant = universes;
    cfg.ticks                 = ticks;
    cfg.threads               = std::max<uint32_t>(1u, threads);
    cfg.backend               = parseBackend(backend_str);

    const ae::jit::MultiverseRunResult run = ae::jit::runMultiverse(batch, init_states, cfg);
    const auto& cstats = batch.stats();

    Json doc = Json::object();
    doc["protocol"]              = "reify.multiverse/1";
    doc["ok"]                    = true;
    doc["arch"]                  = hostArchTag();
    doc["backend"]               = ae::jit::execBackendName(run.resolved_backend);
    doc["num_variants"]          = static_cast<uint64_t>(batch.size());
    doc["universes_per_variant"] = static_cast<uint64_t>(universes);
    doc["total_universes"]       = static_cast<uint64_t>(batch.size()) * static_cast<uint64_t>(universes);
    doc["ticks"]                 = static_cast<uint64_t>(ticks);
    doc["threads"]               = static_cast<uint64_t>(cfg.threads);
    doc["compile_total_us"]      = cstats.verify_and_emit_us;
    doc["avg_compile_us"]        = batch.empty() ? 0.0 : (cstats.verify_and_emit_us / static_cast<double>(batch.size()));
    doc["mprotect_wx_us"]        = cstats.mprotect_wx_us;
    doc["exec_total_us"]         = run.exec_us;
    doc["aggregate_state_hash"]  = hexU64(run.aggregate_state_hash);
    doc["aggregate_slack_hash"]  = hexU64(run.aggregate_slack_hash);

    Json var_arr = Json::array();
    const size_t emit_limit = full_variants ? batch.size() : std::min<size_t>(batch.size(), 64u);
    for (size_t v = 0u; v < emit_limit; ++v) {
        const auto& ck = batch[v];
        const auto& vr = run.variants[v];
        Json vo = Json::object();
        vo["id"]              = variant_ids[v];
        vo["verified"]        = ck.proof.ok();
        vo["wcet_ops"]        = static_cast<uint64_t>(ck.proof.wcet_ops);
        vo["read_page_mask"]  = hexU64(ck.proof.read_page_mask);
        vo["write_page_mask"] = hexU64(ck.proof.write_page_mask);
        vo["scalar_bytes"]    = static_cast<uint64_t>(ck.scalar_code_bytes);
        vo["wavefront_bytes"] = static_cast<uint64_t>(ck.wavefront_code_bytes);
        vo["state_hash"]      = hexU64(vr.state_hash);
        vo["slack_hash"]      = hexU64(vr.slack_hash);
        Json s_arr = Json::array();
        for (float sv : vr.min_slack) {
            s_arr.push(std::isfinite(sv) ? static_cast<double>(sv) : 0.0);
        }
        vo["slack_min"] = std::move(s_arr);
        var_arr.push(std::move(vo));
    }
    doc["variants"] = std::move(var_arr);

    const std::string out_txt = doc.dump(2) + "\n";
    if (!out_path.empty()) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) throw std::runtime_error("multiverse: failed to write --out: " + out_path);
        of << out_txt;
    }
    std::cout << out_txt;
    return 0;
#endif
}

const CliCommandRegistrar kRegMultiverse(
    "multiverse",
    "Compile and execute N Reify-IR code variants x M universes via Reify-Wavefront + Reify-Slack (reify.multiverse/1)",
    "reify multiverse [--spec <spec.json> | --batch-bin <batch.rfmb>] [--variants N] [--universes M] [--ticks T]",
    handleMultiverseCommand);

} // namespace

} // namespace ae::verify
