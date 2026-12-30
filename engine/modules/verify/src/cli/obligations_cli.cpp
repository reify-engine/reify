// engine/modules/verify/src/cli/obligations_cli.cpp
// Self-registering `reify obligations` CLI subcommand (`reify.obligations/1`).
// Registers via CliCommandRegistrar with ZERO edits to `main.cpp`.

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/obligations_verifier.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/verify.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

namespace fs = std::filesystem;

std::vector<uint8_t> readOptionalBytes(const std::string& path) {
    if (path.empty()) return {};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("obligations: cannot open file: " + path);
    const std::streamsize sz = f.tellg();
    if (sz < 0) throw std::runtime_error("obligations: cannot stat file: " + path);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz)) {
        throw std::runtime_error("obligations: failed reading file: " + path);
    }
    return out;
}

uint64_t parseU64(const std::string& s, const char* flag) {
    if (s.empty()) throw std::runtime_error(std::string("obligations: empty integer for ") + flag);
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 0);
    if (!end || *end != '\0') {
        throw std::runtime_error(std::string("obligations: invalid integer for ") + flag + ": " + s);
    }
    return static_cast<uint64_t>(v);
}

std::vector<ObligationByteRange> parseMaskRanges(const std::string& s) {
    std::vector<ObligationByteRange> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const size_t colon = tok.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error("obligations: invalid --public-mask range (expected off:len): " + tok);
        }
        const uint64_t off = parseU64(tok.substr(0u, colon), "--public-mask");
        const uint64_t len = parseU64(tok.substr(colon + 1u), "--public-mask");
        out.push_back(ObligationByteRange{static_cast<uint32_t>(off), static_cast<uint32_t>(len)});
    }
    return out;
}

void writeTextFile(const std::string& path, const std::string& content) {
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("obligations: cannot write file: " + path);
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    f.close();
    if (!f) throw std::runtime_error("obligations: failed flushing file: " + path);
}

void printUsage() {
    std::cout
        << "Usage:\n"
        << "  reify obligations --spec <obligations_spec.json> [--out <report.json>]\n"
        << "  reify obligations --game <new.so> [--old-game <old.so>] --history-a <a.aei3> --history-b <b.aei3>\n"
        << "                    --policy-tape <p.aei3> [--policy-tape <p2.aei3> ...] [options]\n\n"
        << "Options:\n"
        << "  --pair-id <name>           Pair identifier (default: pair_0)\n"
        << "  --keep-ticks <N>           Pre-reveal non-interference ticks (default: 0)\n"
        << "  --horizon <H>              Future distinction horizon ticks (default: 16)\n"
        << "  --public-mask <o:l,...>    Public state byte ranges for `keep` check\n"
        << "  --separate-mask <o:l,...>  State byte ranges for `separate` check\n"
        << "  --exclude-keep-channel <c> Explicitly exclude a default `keep` channel (frame_draw|audio_pcm|public_view)\n"
        << "  --seed <u64>               Override history seed\n"
        << "  --config <path>            Optional opaque config_bytes file\n"
        << "  --data-pack <path>         Optional opaque data_pack_bytes file\n"
        << "  --out <path.json>          Also write deterministic JSON report to path\n";
}

int handleObligationsCommand(const CliCommandContext& ctx) {
    std::string spec_path;
    std::string game_so;
    std::string old_game_so;
    std::string history_a_path;
    std::string history_b_path;
    std::string cfg_path;
    std::string dp_path;
    std::string out_path;
    std::string pair_id = "pair_0";

    std::vector<std::string> policy_tape_paths;
    uint32_t keep_ticks    = 0u;
    uint32_t horizon_ticks = 16u;
    bool     has_seed      = false;
    uint64_t seed          = 0ULL;
    std::vector<ObligationByteRange> public_mask;
    std::vector<ObligationByteRange> separate_mask;
    bool exclude_keep_frame  = false;
    bool exclude_keep_audio  = false;
    bool exclude_keep_public = false;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&]() -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error("obligations: missing value for " + a);
            return ctx.argv[++i];
        };

        if (a == "--help" || a == "-h") {
            printUsage();
            return 0;
        } else if (a == "--spec") {
            spec_path = needVal();
        } else if (a == "--game") {
            game_so = needVal();
        } else if (a == "--old-game") {
            old_game_so = needVal();
        } else if (a == "--history-a") {
            history_a_path = needVal();
        } else if (a == "--history-b") {
            history_b_path = needVal();
        } else if (a == "--policy-tape") {
            policy_tape_paths.push_back(needVal());
        } else if (a == "--pair-id") {
            pair_id = needVal();
        } else if (a == "--keep-ticks") {
            keep_ticks = static_cast<uint32_t>(parseU64(needVal(), "--keep-ticks"));
        } else if (a == "--horizon") {
            horizon_ticks = static_cast<uint32_t>(parseU64(needVal(), "--horizon"));
        } else if (a == "--public-mask") {
            public_mask = parseMaskRanges(needVal());
        } else if (a == "--separate-mask") {
            separate_mask = parseMaskRanges(needVal());
        } else if (a == "--exclude-keep-channel") {
            const ProjectionChannelKind k = parseProjectionChannelName(needVal());
            if (k == ProjectionChannelKind::FrameDraw) exclude_keep_frame = true;
            else if (k == ProjectionChannelKind::AudioPcm) exclude_keep_audio = true;
            else if (k == ProjectionChannelKind::PublicView) exclude_keep_public = true;
            else throw std::runtime_error("obligations: --exclude-keep-channel supports public_view, frame_draw, or audio_pcm");
        } else if (a == "--seed") {
            seed     = parseU64(needVal(), "--seed");
            has_seed = true;
        } else if (a == "--config") {
            cfg_path = needVal();
        } else if (a == "--data-pack") {
            dp_path = needVal();
        } else if (a == "--out") {
            out_path = needVal();
        } else {
            throw std::runtime_error("obligations: unknown argument: " + a);
        }
    }

    ObligationsVerifyResult result{};
    if (!spec_path.empty()) {
        const Json spec = Json::parseFile(spec_path);
        result = ObligationsVerifier::verifyJsonSpec(spec);
    } else {
        if (game_so.empty() || history_a_path.empty() || history_b_path.empty()) {
            throw std::runtime_error("obligations: require either --spec <json> or --game <new.so> --history-a <a.aei3> --history-b <b.aei3>");
        }

        GamePlugin new_plugin;
        new_plugin.load(game_so);

        GamePlugin old_plugin;
        const GamePlugin* old_ptr = nullptr;
        if (!old_game_so.empty()) {
            old_plugin.load(old_game_so);
            old_ptr = &old_plugin;
        }

        ObligationPairSpec pair{};
        pair.pair_id       = pair_id;
        pair.override_seed = has_seed;
        pair.seed          = seed;
        readAnyInputTape(history_a_path, pair.history_a);
        readAnyInputTape(history_b_path, pair.history_b);

        pair.keep.enabled    = true;
        pair.keep.keep_ticks = keep_ticks;
        pair.keep.channels.clear();
        if (!public_mask.empty()) {
            pair.keep.channels.push_back(ProjectionChannelKind::StateMask);
            pair.keep.state_mask = public_mask;
        }
        if (!exclude_keep_public) pair.keep.channels.push_back(ProjectionChannelKind::PublicView);
        if (!exclude_keep_frame)  pair.keep.channels.push_back(ProjectionChannelKind::FrameDraw);
        if (!exclude_keep_audio)  pair.keep.channels.push_back(ProjectionChannelKind::AudioPcm);

        pair.separate.enabled       = true;
        pair.separate.horizon_ticks = horizon_ticks;
        if (!separate_mask.empty()) {
            pair.separate.channels   = {ProjectionChannelKind::StateMask, ProjectionChannelKind::PublicView,
                                        ProjectionChannelKind::FrameDraw, ProjectionChannelKind::AudioPcm};
            pair.separate.state_mask = separate_mask;
        } else {
            // Default separate channels cover public observations only (plus ae_cut_v1_entry public fields if exported);
            // never compare unmasked raw full-buffer state bytes by default.
            pair.separate.channels.clear();
        }

        std::vector<FollowUpPolicySpec> policies;
        if (policy_tape_paths.empty()) {
            FollowUpPolicySpec idle{};
            idle.policy_id = "idle_followup";
            idle.cost      = std::max<uint64_t>(1ULL, horizon_ticks);
            policies.push_back(std::move(idle));
        } else {
            for (size_t idx = 0u; idx < policy_tape_paths.size(); ++idx) {
                FollowUpPolicySpec pol{};
                pol.policy_id = "policy_" + std::to_string(idx);
                readAnyInputTape(policy_tape_paths[idx], pol.tape);
                pol.cost = std::max<uint64_t>(1ULL, pol.tape.header.tick_count ? pol.tape.header.tick_count : horizon_ticks);
                policies.push_back(std::move(pol));
            }
        }

        ObligationsRunOptions ropts{};
        ropts.config_bytes    = readOptionalBytes(cfg_path);
        ropts.data_pack_bytes = readOptionalBytes(dp_path);

        result = ObligationsVerifier::verifyPlugins(new_plugin, old_ptr, {pair}, policies, ropts);
    }

    const std::string dumped = result.toJson().dump(2) + "\n";
    if (!out_path.empty()) writeTextFile(out_path, dumped);
    std::cout << dumped;

    if (result.ok) return 0;
    // Exit code 1 is reserved strictly for obligation verdict failures; operational/input/header/
    // ABI/config/datapack/clock/base-tick mismatches fail closed with exit code 2.
    const bool is_verdict_failure =
        (result.error_code == "LEAK_DETECTED") ||
        (result.error_code == "LOST_DISTINCTION") ||
        (result.error_code == "OBSERVATION_OVERFLOW") ||
        (result.error_code == "UNREACHABLE_SAVE_PAIR");
    return is_verdict_failure ? 1 : 2;
}

const CliCommandRegistrar kRegObligations(
    "obligations",
    "Future-distinction save-pair hyperproperty verifier & greedy set-cover (reify.obligations/1, 0% value scoring)",
    "reify obligations --spec <spec.json> | --game <new.so> [--old-game <old.so>] --history-a <a.aei3> --history-b <b.aei3> --policy-tape <p.aei3>",
    handleObligationsCommand);

} // namespace

} // namespace ae::verify
