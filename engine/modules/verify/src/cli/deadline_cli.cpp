// engine/modules/verify/src/cli/deadline_cli.cpp
// Self-registering `reify deadline` CLI subcommand (`reify.deadline/1`).
// Registers via CliCommandRegistrar with ZERO edits to `main.cpp`.

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/deadline_analyzer.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

namespace fs = std::filesystem;

std::vector<uint8_t> readOptionalBytes(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("deadline: cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("deadline: cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("deadline: failed reading file: " + path);
    }
    return out;
}

int64_t parseI64(const std::string& s, const char* flag) {
    if (s.empty()) throw std::runtime_error(std::string("deadline: empty integer for ") + flag);
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("deadline: invalid integer for ") + flag + ": " + s);
    }
    return static_cast<int64_t>(v);
}

uint64_t parseU64(const std::string& s, const char* flag) {
    if (s.empty()) throw std::runtime_error(std::string("deadline: empty unsigned integer for ") + flag);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("deadline: invalid unsigned integer for ") + flag + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

void writeTextFile(const std::string& path, const std::string& content) {
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("deadline: cannot write file: " + path);
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    f.close();
    if (!f) throw std::runtime_error("deadline: failed flushing file: " + path);
}

void printUsage() {
    std::cout
        << "Usage:\n"
        << "  reify deadline --spec <deadline_spec.json> [--out <report.json>]\n"
        << "  reify deadline --game <lib.so> --tape-a <a.aei3> --tape-b <b.aei3> [options]\n"
        << "  reify deadline --game <lib.so> --tape-a <a.aei3> --branch-tick <t> --alt-action <a> [options]\n\n"
        << "Options:\n"
        << "  --ticks <N>                  Max simulation ticks (default: tape length)\n"
        << "  --seed <u64>                 Override tape seed\n"
        << "  --config <path>              Optional opaque config_bytes file\n"
        << "  --data-pack <path>           Optional opaque data_pack_bytes file\n"
        << "  --alt-v0 <i64> .. --alt-v3   Alternative command arguments for --branch-tick\n"
        << "  --alt-source <u32>           Alternative command source (default: 1)\n"
        << "  --alt-cmd-id <u32>           Alternative command_id (default: 9001)\n"
        << "  --audio-block-frames <u32>   PCM block size in frames (default: 128)\n"
        << "  --state-lead-ns <i64>        State submission lead ns\n"
        << "  --state-cmin-ns <i64>        State C_min residual ns\n"
        << "  --state-cmax-ns <i64>        State C_max residual ns\n"
        << "  --frame-lead-ns <i64>        Frame draw submission lead ns\n"
        << "  --frame-cmin-ns <i64>        Frame C_min residual ns\n"
        << "  --frame-cmax-ns <i64>        Frame C_max residual ns\n"
        << "  --audio-lead-ns <i64>        Audio PCM submission lead ns\n"
        << "  --audio-cmin-ns <i64>        Audio C_min residual ns\n"
        << "  --audio-cmax-ns <i64>        Audio C_max residual ns\n"
        << "  --target-decision-ns <i64>   Promised latest decision deadline to classify\n"
        << "  --wcet-cert <path.json>      Verified WCET bound certificate (positive per-stage wcet_ns > 0)\n"
        << "  --wcet-proved                Mark positive supplied C_max bounds as verified WCET (requires c_max > 0)\n"
        << "  --out <path.json>            Also write deterministic JSON report to path\n";
}

int handleDeadlineCommand(const CliCommandContext& ctx) {
    std::string spec_path;
    std::string game_so;
    std::string tape_a_path;
    std::string tape_b_path;
    std::string cfg_path;
    std::string dp_path;
    std::string out_path;
    std::string wcet_cert_path;

    bool     has_branch  = false;
    uint64_t branch_tick = 0ULL;
    AeInputEventV3 alt_ev{};
    alt_ev.source     = 1u;
    alt_ev.command_id = 9001u;
    bool has_alt_action = false;

    PluginDeadlineRunOptions run_opts{};

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&]() -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error("deadline: missing value for " + a);
            return ctx.argv[++i];
        };

        if (a == "--help" || a == "-h") {
            printUsage();
            return 0;
        } else if (a == "--spec") {
            spec_path = needVal();
        } else if (a == "--game") {
            game_so = needVal();
        } else if (a == "--tape-a") {
            tape_a_path = needVal();
        } else if (a == "--tape-b") {
            tape_b_path = needVal();
        } else if (a == "--config") {
            cfg_path = needVal();
        } else if (a == "--data-pack") {
            dp_path = needVal();
        } else if (a == "--out") {
            out_path = needVal();
        } else if (a == "--ticks") {
            run_opts.max_ticks = static_cast<uint32_t>(parseU64(needVal(), "--ticks"));
        } else if (a == "--seed") {
            run_opts.seed          = parseU64(needVal(), "--seed");
            run_opts.override_seed = true;
        } else if (a == "--branch-tick") {
            branch_tick = parseU64(needVal(), "--branch-tick");
            has_branch  = true;
        } else if (a == "--alt-action") {
            alt_ev.action  = static_cast<uint32_t>(parseU64(needVal(), "--alt-action"));
            has_alt_action = true;
        } else if (a == "--alt-source") {
            alt_ev.source = static_cast<uint32_t>(parseU64(needVal(), "--alt-source"));
        } else if (a == "--alt-cmd-id") {
            alt_ev.command_id = static_cast<uint32_t>(parseU64(needVal(), "--alt-cmd-id"));
        } else if (a == "--alt-v0") {
            alt_ev.v[0] = parseI64(needVal(), "--alt-v0");
        } else if (a == "--alt-v1") {
            alt_ev.v[1] = parseI64(needVal(), "--alt-v1");
        } else if (a == "--alt-v2") {
            alt_ev.v[2] = parseI64(needVal(), "--alt-v2");
        } else if (a == "--alt-v3") {
            alt_ev.v[3] = parseI64(needVal(), "--alt-v3");
        } else if (a == "--audio-block-frames") {
            run_opts.audio_block_frames = static_cast<uint32_t>(parseU64(needVal(), "--audio-block-frames"));
        } else if (a == "--state-lead-ns") {
            run_opts.state_submit_lead_ns    = parseI64(needVal(), "--state-lead-ns");
            run_opts.state_timing_overridden = true;
        } else if (a == "--state-cmin-ns") {
            run_opts.state_c_min_ns          = parseI64(needVal(), "--state-cmin-ns");
            run_opts.state_timing_overridden = true;
        } else if (a == "--state-cmax-ns") {
            run_opts.state_c_max_ns          = parseI64(needVal(), "--state-cmax-ns");
            run_opts.state_timing_overridden = true;
        } else if (a == "--frame-lead-ns") {
            run_opts.frame_submit_lead_ns    = parseI64(needVal(), "--frame-lead-ns");
            run_opts.frame_timing_overridden = true;
        } else if (a == "--frame-cmin-ns") {
            run_opts.frame_c_min_ns          = parseI64(needVal(), "--frame-cmin-ns");
            run_opts.frame_timing_overridden = true;
        } else if (a == "--frame-cmax-ns") {
            run_opts.frame_c_max_ns          = parseI64(needVal(), "--frame-cmax-ns");
            run_opts.frame_timing_overridden = true;
        } else if (a == "--audio-lead-ns") {
            run_opts.audio_submit_lead_ns    = parseI64(needVal(), "--audio-lead-ns");
            run_opts.audio_timing_overridden = true;
        } else if (a == "--audio-cmin-ns") {
            run_opts.audio_c_min_ns          = parseI64(needVal(), "--audio-cmin-ns");
            run_opts.audio_timing_overridden = true;
        } else if (a == "--audio-cmax-ns") {
            run_opts.audio_c_max_ns          = parseI64(needVal(), "--audio-cmax-ns");
            run_opts.audio_timing_overridden = true;
        } else if (a == "--target-decision-ns") {
            run_opts.target_decision_ns = parseI64(needVal(), "--target-decision-ns");
        } else if (a == "--wcet-cert") {
            wcet_cert_path = needVal();
        } else if (a == "--wcet-proved") {
            // CLI flag alone cannot establish verified WCET provenance without a compiled CutDescV1 proof.
            run_opts.wcet_proved = false;
        } else {
            throw std::runtime_error("deadline: unknown argument: " + a);
        }
    }

    DeadlineAnalysisResult result{};
    if (!spec_path.empty()) {
        const Json spec = Json::parseFile(spec_path);
        result = DeadlineAnalyzer::analyzeJsonSpec(spec);
    } else {
        if (game_so.empty() || tape_a_path.empty()) {
            throw std::runtime_error("deadline: require either --spec <json> or --game <lib.so> --tape-a <a.aei3>");
        }
        if (tape_b_path.empty() && !(has_branch && has_alt_action)) {
            throw std::runtime_error("deadline: require either --tape-b <b.aei3> or (--branch-tick <t> --alt-action <a>)");
        }

        GamePlugin plugin;
        plugin.load(game_so);

        InputTapeV3Data tape_a{};
        readAnyInputTape(tape_a_path, tape_a);

        InputTapeV3Data tape_b{};
        if (!tape_b_path.empty()) {
            readAnyInputTape(tape_b_path, tape_b);
        } else {
            tape_b = DeadlineAnalyzer::makeBranchedTape(tape_a, branch_tick, alt_ev);
        }

        if (!wcet_cert_path.empty()) {
            const Json cert = Json::parseFile(wcet_cert_path);
            if (!cert.isObject()) {
                throw std::runtime_error("deadline: --wcet-cert must be a JSON object");
            }
            bool cert_has_state = false;
            bool cert_has_frame = false;
            bool cert_has_audio = false;
            // Unsigned external JSON certificates supply unverified timing overrides (never mark wcet_proved=true).
            if (cert.has("state_wcet_ns") && cert.at("state_wcet_ns").isInt() && cert.at("state_wcet_ns").asInt() > 0) {
                run_opts.state_c_max_ns          = cert.at("state_wcet_ns").asInt();
                run_opts.state_timing_overridden = true;
                run_opts.state_wcet_proved       = false;
                cert_has_state                   = true;
            }
            if (cert.has("frame_wcet_ns") && cert.at("frame_wcet_ns").isInt() && cert.at("frame_wcet_ns").asInt() > 0) {
                run_opts.frame_c_max_ns          = cert.at("frame_wcet_ns").asInt();
                run_opts.frame_timing_overridden = true;
                run_opts.frame_wcet_proved       = false;
                cert_has_frame                   = true;
            }
            if (cert.has("audio_wcet_ns") && cert.at("audio_wcet_ns").isInt() && cert.at("audio_wcet_ns").asInt() > 0) {
                run_opts.audio_c_max_ns          = cert.at("audio_wcet_ns").asInt();
                run_opts.audio_timing_overridden = true;
                run_opts.audio_wcet_proved       = false;
                cert_has_audio                   = true;
            }
            if (!(cert_has_state || cert_has_frame || cert_has_audio)) {
                throw std::runtime_error("deadline: --wcet-cert contains no positive per-stage wcet_ns > 0 bounds");
            }
        }

        run_opts.config_bytes    = readOptionalBytes(cfg_path);
        run_opts.data_pack_bytes = readOptionalBytes(dp_path);

        result = DeadlineAnalyzer::analyzePluginTapes(plugin, tape_a, tape_b, run_opts);
    }

    const std::string dumped = result.toJson().dump(2) + "\n";
    if (!out_path.empty()) writeTextFile(out_path, dumped);
    std::cout << dumped;

    if (!result.ok) return 1;
    if (result.target_verdict == "impossible_past_limit") return 2;
    if (result.l_safe_status == "unverified_missing_wcet_cost" ||
        result.target_verdict == "unverified_missing_wcet_cost") {
        return 3;
    }
    return 0;
}

const CliCommandRegistrar kRegDeadline(
    "deadline",
    "Latest-feasible-decision deadline back-calculator (reify.deadline/1, L_safe/L_limit, 0% value scoring)",
    "reify deadline --spec <spec.json> | --game <lib.so> --tape-a <a.aei3> (--tape-b <b.aei3> | --branch-tick <t> --alt-action <a>)",
    handleDeadlineCommand);

} // namespace

} // namespace ae::verify
