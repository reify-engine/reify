// tests/verify/ae_watchman_mutant_suite_test.cpp
// Gate 1: Reify Watchman Killed-Mutant Suite (`ae_watchman_mutant_suite_test`)
// Authoritative spec: Release Constitution §Gate 1 (Watchman Killed-Mutant Suite)
//
// Synthesizes minimal bad V3 plugins / specs in a temporary directory and runs the real
// `reify` CLI and `PhysicsWorld` API against all 7 adversarial mutants (M1..M7), proving
// that every verifier rejects broken/cheating inputs instead of falsely returning PASS.

#include "ae/abi_v3.h"
#include "ae/core/types.hpp"
#include "ae/json.hpp"
#include "ae/physics/physics_world.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

struct ProcResult {
    int         rc = -1;
    std::string out;
    std::string err;
};

ProcResult runProcess(const std::vector<std::string>& argv, const fs::path& cwd = {}) {
    ProcResult res{};
#if defined(_WIN32)
    (void)argv;
    (void)cwd;
    res.err = "POSIX fork/execvp required";
    return res;
#else
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        res.err = "pipe() failed";
        return res;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        res.err = "fork() failed";
        return res;
    }
    if (pid == 0) {
        ::close(out_pipe[0]);
        ::close(err_pipe[0]);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[1]);
        ::close(err_pipe[1]);
        if (!cwd.empty()) {
            if (::chdir(cwd.c_str()) != 0) _exit(126);
        }
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);

    // Drain stdout and stderr via select() to prevent pipe deadlock.
    bool out_open = true;
    bool err_open = true;
    char buf[4096];
    while (out_open || err_open) {
        fd_set rfds;
        FD_ZERO(&rfds);
        int maxfd = -1;
        if (out_open) { FD_SET(out_pipe[0], &rfds); maxfd = std::max(maxfd, out_pipe[0]); }
        if (err_open) { FD_SET(err_pipe[0], &rfds); maxfd = std::max(maxfd, err_pipe[0]); }
        const int sr = ::select(maxfd + 1, &rfds, nullptr, nullptr, nullptr);
        if (sr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (out_open && FD_ISSET(out_pipe[0], &rfds)) {
            const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
            if (n <= 0) { out_open = false; ::close(out_pipe[0]); }
            else res.out.append(buf, static_cast<size_t>(n));
        }
        if (err_open && FD_ISSET(err_pipe[0], &rfds)) {
            const ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
            if (n <= 0) { err_open = false; ::close(err_pipe[0]); }
            else res.err.append(buf, static_cast<size_t>(n));
        }
    }
    if (out_open) ::close(out_pipe[0]);
    if (err_open) ::close(err_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) res.rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.rc = 128 + WTERMSIG(status);
    return res;
#endif
}

std::string pluginExt() {
#if defined(__APPLE__)
    return ".dylib";
#else
    return ".so";
#endif
}

void writeFileText(const fs::path& p, const std::string& content) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write file: " + p.string());
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    if (!f) throw std::runtime_error("Failed flushing file: " + p.string());
}

std::string sha256FileHex(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot read file for sha256: " + p.string());
    ae::Sha256 h;
    char buf[8192];
    while (f) {
        f.read(buf, sizeof(buf));
        const std::streamsize n = f.gcount();
        if (n > 0) h.update(buf, static_cast<size_t>(n));
    }
    const auto bytes = h.finalBytes();
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : bytes) oss << std::setw(2) << static_cast<unsigned>(b);
    return oss.str();
}

bool tryParseJsonFromStdout(const std::string& raw, ae::Json& out) {
    // Some CLI subcommands may emit a single JSON object or trailing JSON object.
    try {
        out = ae::Json::parse(raw);
        return true;
    } catch (...) {}
    const size_t first = raw.find('{');
    const size_t last  = raw.rfind('}');
    if (first != std::string::npos && last != std::string::npos && last > first) {
        try {
            out = ae::Json::parse(raw.substr(first, last - first + 1u));
            return true;
        } catch (...) {}
    }
    return false;
}

std::string compileMutantPlugin(const std::string& cxx,
                                const fs::path& repo_root,
                                const fs::path& work_dir,
                                const std::string& name,
                                const std::string& source) {
    const fs::path src_path = work_dir / (name + ".cpp");
    const fs::path out_path = work_dir / ("lib" + name + pluginExt());
    writeFileText(src_path, source);

    std::vector<std::string> cmd = {
        cxx,
        "-std=c++23",
        "-O2",
        "-shared",
        "-fPIC",
        "-I" + (repo_root / "engine" / "modules" / "core" / "include").string(),
        src_path.string(),
        "-o",
        out_path.string(),
    };
    const ProcResult r = runProcess(cmd);
    if (r.rc != 0 || !fs::exists(out_path)) {
        throw std::runtime_error("Failed compiling mutant plugin " + name + " (rc=" +
                                 std::to_string(r.rc) + "): " + r.err + "\n" + r.out);
    }
    return out_path.string();
}

struct MutantResult {
    std::string id;
    std::string title;
    bool        killed = false; // true == verifier correctly rejected/caught the mutant (PASS)
    std::string detail;
};

// Shared minimal inline FNV-1a 64-bit hash for synthesized self-contained mutant plugins (0 lib links).
const char* kInlineHashSnippet = R"CPP(
static uint64_t fnv64(const void* data, size_t len, uint64_t seed) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}
)CPP";

// =========================================================================
// M1: Empty HUD False-Pass Guard (`reify gate` G5 HUD contrast)
// =========================================================================
MutantResult runM1EmptyHud(const std::string& reify_bin,
                           const std::string& cxx,
                           const fs::path& repo_root,
                           const fs::path& tmp_root) {
    MutantResult mr{"M1", "Empty HUD False-Pass Guard (reify gate G5)", false, ""};
    const fs::path dir = tmp_root / "m1_empty_hud";
    fs::create_directories(dir);

    std::ostringstream src;
    src << "#include \"ae/abi_v3.h\"\n"
        << "#include <cstdint>\n#include <cstdio>\n#include <cstring>\n"
        << "namespace {\n"
        << kInlineHashSnippet
        << R"CPP(
struct alignas(64) M1State {
    uint64_t tick;
    uint64_t seed;
    uint64_t rng;
    uint64_t l3_mask;
    AeRationalClock clock;
    char last_err[64];
};
static uint64_t hashState(const M1State* s) { return fnv64(s, offsetof(M1State, last_err), 0x4D31ULL); }
static void m1_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3;
    out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash();
    out->default_seed = 20261230ULL;
    out->state_bytes = sizeof(M1State);
    out->state_align = alignof(M1State);
    out->state_schema_version = 1u;
    out->max_entities = 4u;
    out->max_hud_slots = 4u;
    out->max_events_per_tick = 16u;
    out->render_width = 320u;
    out->render_height = 180u;
    out->l3_required_cells = 1u;
    out->hash_algorithm = AE_HASH_ALGO_XXH3_64;
    out->endianness = AE_ENDIAN_LITTLE;
    out->capability_flags = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
    out->coords = ae_coord_contract_default();
    out->clock = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "mutant_m1_empty_hud");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}
static int m1_create(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {
    auto* s = static_cast<M1State*>(st);
    std::memset(s, 0, sizeof(*s));
    s->seed = seed; s->rng = seed ^ 0x9E3779B97F4A7C15ULL;
    s->clock = ae_clock_init_60hz_48khz(0ULL);
    return AE_V3_OK;
}
static void m1_destroy(void*) {}
static int m1_step(void* st, const AeInputEventV3* evs, uint32_t ec, const uint8_t*, uint32_t,
                   const AeHostSpeedV3*, AeStepSummaryV3* out_sum, AeCommandResultV3* out_res, uint32_t* io_rc) {
    auto* s = static_cast<M1State*>(st);
    s->tick += 1u;
    s->clock.base_tick = s->tick;
    s->l3_mask |= 1ULL;
    uint32_t cap = (out_res && io_rc) ? *io_rc : 0u;
    uint32_t em = 0u;
    for (uint32_t i = 0u; i < ec; ++i) {
        s->rng = fnv64(&evs[i].action, sizeof(evs[i].action), s->rng);
        if (em < cap) {
            std::memset(&out_res[em], 0, sizeof(AeCommandResultV3));
            out_res[em].command_id = evs[i].command_id;
            out_res[em].status = AE_CMD_ACCEPTED;
            ++em;
        }
    }
    if (io_rc) *io_rc = em;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick = s->tick;
    out_sum->exec_state = AE_EXEC_RUNNING;
    out_sum->state_hash_64 = hashState(s);
    out_sum->l3_event_mask = s->l3_mask;
    return AE_V3_OK;
}
// INTENTIONAL MUTANT: declares TEXT_UI capability, but emits 0 active HUD slots & 0 UI commands!
static int m1_build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) { return AE_V3_OK; }
static int m1_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) { std::memset(h, 0, sizeof(*h)); }
    return AE_V3_OK;
}
static int m1_save(const void* st, uint8_t* dst, uint32_t cap, uint32_t* len) {
    *len = sizeof(M1State);
    if (!dst || cap < sizeof(M1State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, st, sizeof(M1State));
    return AE_V3_OK;
}
static int m1_load(void* st, const uint8_t* src, uint32_t len) {
    if (len != sizeof(M1State)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(st, src, sizeof(M1State));
    return AE_V3_OK;
}
static int m1_migrate(uint32_t v, const uint8_t* s, uint32_t l, void* d) { return (v == 1u) ? m1_load(d, s, l) : AE_V3_ERR_UNSUPPORTED_VER; }
static int m1_check_inv(const void*, const AeStepSummaryV3*, const AeStepSummaryV3*, char*, uint32_t) { return 0; }
static const char* m1_outcome(uint32_t) { return "none"; }
static const char* m1_l3_name(uint32_t i) { return (i == 0u) ? "step_ok" : ""; }
static uint64_t m1_l3_mask(void) { return 1ULL; }
static void m1_bot(const void* st, uint32_t side, AeInputEventV3* ev) {
    const auto* s = static_cast<const M1State*>(st);
    std::memset(ev, 0, sizeof(*ev));
    ev->tick = s->tick; ev->source = side; ev->command_id = static_cast<uint32_t>(s->tick + 1u); ev->action = 1u;
}
static void m1_fuzz(const void* st, uint64_t rng, uint32_t, AeInputEventV3* ev) {
    const auto* s = static_cast<const M1State*>(st);
    std::memset(ev, 0, sizeof(*ev));
    ev->tick = s->tick; ev->source = 3u; ev->command_id = static_cast<uint32_t>(rng & 0xFFFFu) + 1u; ev->action = static_cast<uint32_t>(rng & 3u);
}
static int m1_step_events(const void*, AeHudSlotV2*, uint32_t* hc, AeContactEventV2*, uint32_t* cc, AeAudioEventV3*, uint32_t* ac) {
    if (hc) *hc = 0u; // MUTANT: ZERO active HUD samples!
    if (cc) *cc = 0u;
    if (ac) *ac = 0u;
    return AE_V3_OK;
}
static const char* m1_last_err(const void* st) { return static_cast<const M1State*>(st)->last_err; }
static AeGameV3 g_v3{};
static bool g_init = false;
} // namespace
extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_v3.abi_version = AE_ABI_VERSION_3; g_v3.struct_size = sizeof(AeGameV3);
        g_v3.layout_hash = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes = sizeof(M1State); g_v3.state_align = alignof(M1State);
        g_v3.state_schema_version = 1u; g_v3.max_entities = 4u;
        g_v3.max_events_per_tick = 16u; g_v3.l3_cell_count = 1u;
        g_v3.get_spec = m1_get_spec; g_v3.create_v3 = m1_create; g_v3.destroy = m1_destroy;
        g_v3.step_v3 = m1_step; g_v3.build_frame = m1_build_frame; g_v3.extract_entities = m1_extract_entities;
        g_v3.save_state = m1_save; g_v3.load_state = m1_load; g_v3.migrate = m1_migrate;
        g_v3.check_invariants = m1_check_inv; g_v3.get_outcome_name = m1_outcome;
        g_v3.get_l3_cell_name = m1_l3_name; g_v3.get_l3_required_mask = m1_l3_mask;
        g_v3.bot_policy = m1_bot; g_v3.generate_fuzz_event = m1_fuzz;
        g_v3.extract_step_events = m1_step_events; g_v3.get_last_error = m1_last_err;
        g_init = true;
    }
    return &g_v3;
}
)CPP";

    const std::string plugin_path = compileMutantPlugin(cxx, repo_root, dir, "mutant_m1_empty_hud", src.str());
    const fs::path bundle_dir = dir / "bundle";
    const fs::path gate_out   = dir / "gate_out";
    fs::create_directories(bundle_dir);

    const fs::path tape_path = bundle_dir / "input.aei3";
    const ProcResult r_abi = runProcess({reify_bin, "abi"});
    ae::Json abi_j;
    if (r_abi.rc != 0 || !tryParseJsonFromStdout(r_abi.out, abi_j)) {
        mr.detail = "setup failed: `reify abi` rc=" + std::to_string(r_abi.rc);
        return mr;
    }

    const ProcResult r_bot = runProcess({
        reify_bin, "run", "--game", plugin_path, "--mode", "bot", "--sandbox",
        "--seed", "20261230", "--ticks", "12",
        "--record", tape_path.string(), "--out", (bundle_dir / "bot").string()
    });
    ae::Json bot_j;
    if (r_bot.rc != 0 || !tryParseJsonFromStdout(r_bot.out, bot_j)) {
        mr.detail = "setup failed: `reify run` rc=" + std::to_string(r_bot.rc) + " err=" + r_bot.err;
        return mr;
    }

    const ProcResult r_fuzz = runProcess({
        reify_bin, "fuzz", "--game", plugin_path,
        "--seed", "20261230", "--ticks", "120", "--max-ticks-per-run", "30",
        "--require-l3", "--out", (bundle_dir / "fuzz").string()
    });
    ae::Json fuzz_j;
    if (r_fuzz.rc != 0 || !tryParseJsonFromStdout(r_fuzz.out, fuzz_j)) {
        mr.detail = "setup failed: `reify fuzz` rc=" + std::to_string(r_fuzz.rc) + " err=" + r_fuzz.err;
        return mr;
    }

    const fs::path bundled_plugin = bundle_dir / "plugin.so";
    fs::copy_file(plugin_path, bundled_plugin, fs::copy_options::overwrite_existing);

    // Policy matching ae.policy/2 schema strictly (G1 + text_ui G5 WCAG contrast >= 4.5)
    ae::Json policy = ae::Json::object();
    policy["version"] = "ae.policy/2";
    policy["capabilities"] = ae::Json::Array{"text_ui", "custom_invariants"};
    ae::Json g1 = ae::Json::object();
    g1["min_ticks"] = 60;
    g1["independent_fuzz_ticks"] = 60;
    g1["require_all_l3_cells"] = true;
    ae::Json l3_map = ae::Json::object();
    l3_map["mutant_m1_empty_hud"] = ae::Json(ae::Json::Array{"step_ok"});
    g1["required_l3_cells_by_game"] = l3_map;
    policy["G1"] = g1;
    ae::Json g5 = ae::Json::object();
    g5["min_wcag_contrast"] = 4.5;
    policy["G5"] = g5;
    const fs::path policy_path = dir / "policy.json";
    writeFileText(policy_path, policy.dump(2) + "\n");

    // Evidence dishonestly claims fake 21.0 contrast despite 0 active HUD slots
    ae::Json ev = ae::Json::object();
    ev["run_id"] = "m1-empty-hud-run";
    ae::Json ev_g1 = ae::Json::object();
    ev_g1["fuzz_ticks"] = fuzz_j.at("ticks_executed");
    ev_g1["violations_total"] = 0;
    ev_g1["snapshot_checks"] = fuzz_j.at("snapshot_checks");
    ev_g1["snapshot_mismatches"] = fuzz_j.at("snapshot_mismatches");
    ev_g1["live_equals_replay"] = true;
    ev_g1["state_chain_sha256"] = bot_j.at("state_chain_sha256");
    ev_g1["l3_event_mask"] = bot_j.at("l3_event_mask");
    ev_g1["l3_coverage"] = fuzz_j.at("l3_matrix").at("hits");
    ev["G1"] = ev_g1;
    ae::Json ev_g5 = ae::Json::object();
    ev_g5["hud_overlap_pairs"] = 0;
    ev_g5["hud_out_of_safe_area"] = 0;
    ev_g5["hud_min_wcag_contrast"] = 21.0;
    ev["G5"] = ev_g5;
    const fs::path ev_path = bundle_dir / "evidence.json";
    writeFileText(ev_path, ev.dump(2) + "\n");

    auto artEntry = [&](const std::string& rel_name) {
        const fs::path fp = bundle_dir / rel_name;
        ae::Json o = ae::Json::object();
        o["path"] = rel_name;
        o["sha256"] = sha256FileHex(fp);
        o["bytes"] = static_cast<int64_t>(fs::file_size(fp));
        return o;
    };

    ae::Json arts = ae::Json::object();
    arts["evidence_json"] = artEntry("evidence.json");
    arts["input_tape"]    = artEntry("input.aei3");
    arts["plugin_so"]     = artEntry("plugin.so");

    ae::Json bundle = ae::Json::object();
    bundle["version"] = "ae.bundle/3";
    bundle["game_id"] = "mutant_m1_empty_hud";
    bundle["run_id"] = "m1-empty-hud-run";
    bundle["abi_version"] = 3;
    bundle["abi_layout_hash"] = abi_j.at("abi_v3_layout_hash");
    bundle["plugin_sha256"] = arts.at("plugin_so").at("sha256");
    bundle["input_tape_sha256"] = arts.at("input_tape").at("sha256");
    bundle["tick_count"] = 12;
    bundle["sample_rate"] = 0;
    bundle["audio_frames"] = 0;
    bundle["artifacts"] = arts;
    const fs::path bundle_path = bundle_dir / "bundle.json";
    writeFileText(bundle_path, bundle.dump(2) + "\n");

    const ProcResult r_gate = runProcess({
        reify_bin, "gate",
        "--policy", policy_path.string(),
        "--policy-sha", sha256FileHex(policy_path),
        "--bundle", bundle_path.string(),
        "--out", gate_out.string(),
        "--timeout-ms", "30000"
    });
    ae::Json gate_j;
    const bool parsed = tryParseJsonFromStdout(r_gate.out, gate_j);
    const bool promo = parsed && gate_j.has("promotion_authorized") && gate_j.at("promotion_authorized").asBool();
    std::string g1_st = "unknown";
    std::string g5_st = "unknown";
    if (parsed && gate_j.has("gates") && gate_j.at("gates").isObject()) {
        const auto& gs = gate_j.at("gates");
        if (gs.has("G1") && gs.at("G1").isString()) g1_st = gs.at("G1").asString();
        if (gs.has("G5") && gs.at("G5").isString()) g5_st = gs.at("G5").asString();
    }
    const bool hud_rejected = (r_gate.rc != 0 && !promo && g1_st == "pass" && (g5_st == "reject" || g5_st == "fail"));

    if (hud_rejected) {
        mr.killed = true;
        mr.detail = "KILLED: reify gate passed G1 and rejected 0-HUD mutant at G5 (rc=" +
                    std::to_string(r_gate.rc) + ", G1=" + g1_st + ", G5=" + g5_st + ")";
    } else {
        mr.killed = false;
        mr.detail = "ESCAPED (FALSE PASS or SCHEMA MISMATCH): rc=" + std::to_string(r_gate.rc) +
                    ", promotion_authorized=" + (promo ? "true" : "false") +
                    ", G1=" + g1_st + ", G5=" + g5_st;
    }
    return mr;
}

// =========================================================================
// M2: Rig Pose Off-Screen / Morph Blindness Guard (`why-invisible` + `fork-patch`)
// =========================================================================
MutantResult runM2RigPoseBlindness(const std::string& reify_bin,
                                   const std::string& cxx,
                                   const fs::path& repo_root,
                                   const fs::path& tmp_root) {
    MutantResult mr{"M2", "Rig Pose Off-Screen / Morph Blindness Guard (why-invisible + fork-patch)", false, ""};
    const fs::path dir = tmp_root / "m2_rig_pose";
    fs::create_directories(dir);

    const fs::path glb_src = repo_root / "examples" / "v3_playable_3d" / "actor_rig8.glb";
    if (!fs::exists(glb_src)) {
        mr.detail = "setup failed: missing fixture " + glb_src.string();
        return mr;
    }
    fs::copy_file(glb_src, dir / "actor_rig8.glb", fs::copy_options::overwrite_existing);

    // Minimal manifest with 1 skinned actor mesh (id=0)
    const std::string manifest_json = R"JSON({
  "schema": "reify.scene_manifest/1",
  "materials": [
    {
      "id": 0,
      "name": "actor_mat",
      "base_color_factor": [0.95, 0.25, 0.20, 1.0],
      "metallic": 0.1,
      "roughness": 0.5
    }
  ],
  "meshes": [
    {
      "id": 0,
      "source": "glb",
      "path": "actor_rig8.glb",
      "skinned": true,
      "import_embedded_materials": false,
      "default_material_id": 0
    }
  ]
}
)JSON";
    const fs::path manifest_path = dir / "manifest.json";
    writeFileText(manifest_path, manifest_json);

    auto makeRigPluginSrc = [](const char* tx_expr, const char* ty_expr, const char* tz_expr,
                               const char* morph0_expr, const char* morph1_expr) -> std::string {
        std::ostringstream s;
        s << "#include \"ae/abi_v3.h\"\n"
          << "#include \"ae/rig_pose_v1.h\"\n"
          << "#include <cstdint>\n#include <cstdio>\n#include <cstring>\n"
          << "namespace {\n"
          << kInlineHashSnippet
          << R"CPP(
constexpr uint32_t kBoneCount = 8u;
constexpr uint32_t kMorphCount = 3u;
struct alignas(64) M2State {
    uint64_t tick;
    uint64_t seed;
    AeRationalClock clock;
    char last_err[64];
};
static uint64_t hashState(const M2State* s) { return fnv64(s, offsetof(M2State, last_err), 0x4D32ULL); }
static void m2_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3; out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash();
    out->default_seed = 42ULL;
    out->state_bytes = sizeof(M2State); out->state_align = alignof(M2State);
    out->state_schema_version = 1u; out->max_entities = 4u; out->max_hud_slots = 1u;
    out->max_events_per_tick = 16u; out->render_width = 160u; out->render_height = 90u;
    out->l3_required_cells = 1u; out->hash_algorithm = AE_HASH_ALGO_XXH3_64;
    out->endianness = AE_ENDIAN_LITTLE; out->capability_flags = AE_CAP_BIT_3D_SCENE;
    out->coords = ae_coord_contract_default(); out->clock = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "mutant_m2_rig");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}
static int m2_create(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {
    auto* s = static_cast<M2State*>(st); std::memset(s, 0, sizeof(*s));
    s->seed = seed; s->clock = ae_clock_init_60hz_48khz(0ULL); return AE_V3_OK;
}
static void m2_destroy(void*) {}
static int m2_step(void* st, const AeInputEventV3*, uint32_t, const uint8_t*, uint32_t,
                   const AeHostSpeedV3*, AeStepSummaryV3* out_sum, AeCommandResultV3*, uint32_t* io_rc) {
    auto* s = static_cast<M2State*>(st);
    s->tick += 1u; s->clock.base_tick = s->tick;
    if (io_rc) *io_rc = 0u;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick = s->tick; out_sum->exec_state = AE_EXEC_RUNNING;
    out_sum->state_hash_64 = hashState(s); out_sum->l3_event_mask = 1ULL;
    return AE_V3_OK;
}
static int m2_build_frame(const void*, const void*, double, const AeFrameRecorderV3* rec, void* ctx) {
    AeFrameCameraV3 cam{};
    cam.position[0] = 0.0f; cam.position[1] = 1.0f; cam.position[2] = 4.0f;
    cam.target[0]   = 0.0f; cam.target[1]   = 0.9f; cam.target[2]   = 0.0f;
    cam.up[1] = 1.0f; cam.fov_y_deg = 50.0f; cam.z_near = 0.1f; cam.z_far = 100.0f;
    cam.width = 160u; cam.height = 90u; cam.aspect = 160.0f / 90.0f; cam.exposure = 1.0f;
    rec->set_camera(ctx, &cam);

    AeFrameLightV3 light{};
    light.light_type = 0u; // directional
    light.direction[0] = -0.3f; light.direction[1] = -0.8f; light.direction[2] = -0.5f;
    light.color[0] = 1.0f; light.color[1] = 1.0f; light.color[2] = 1.0f;
    light.intensity = 3.0f;
    rec->push_light(ctx, &light);

    AeFrameInstance3DV3 inst{};
    inst.instance_id = 101u;
    inst.generation = 1u;
    inst.mesh_id = 0u;
    inst.material_id = 0u;
    inst.flags = 0u;
    const float idM[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    std::memcpy(inst.transform, idM, sizeof(idM));
    std::memcpy(inst.prev_transform, idM, sizeof(idM));
    rec->push_instance_3d(ctx, &inst);
    return AE_V3_OK;
}
static int m2_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord* r, uint32_t cap) {
    if (h) { std::memset(h, 0, sizeof(*h)); h->entity_count = 1u; }
    if (r && cap >= 1u) {
        std::memset(r, 0, sizeof(AeEntityObsRecord));
        r[0].entity_id = 101u; r[0].generation = 1u; r[0].rot_xyzw[3] = 1.0f;
    }
    return AE_V3_OK;
}
static int m2_save(const void* st, uint8_t* dst, uint32_t cap, uint32_t* len) {
    *len = sizeof(M2State);
    if (!dst || cap < sizeof(M2State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, st, sizeof(M2State)); return AE_V3_OK;
}
static int m2_load(void* st, const uint8_t* src, uint32_t len) {
    if (len != sizeof(M2State)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(st, src, sizeof(M2State)); return AE_V3_OK;
}
static int m2_migrate(uint32_t v, const uint8_t* s, uint32_t l, void* d) { return (v == 1u) ? m2_load(d, s, l) : AE_V3_ERR_UNSUPPORTED_VER; }
static const char* m2_outcome(uint32_t) { return "none"; }
static const char* m2_l3_name(uint32_t i) { return (i == 0u) ? "step_ok" : ""; }
static uint64_t m2_l3_mask(void) { return 1ULL; }
static void m2_bot(const void* st, uint32_t side, AeInputEventV3* ev) {
    const auto* s = static_cast<const M2State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->tick; ev->source = side; ev->command_id = static_cast<uint32_t>(s->tick + 1u);
}
static void m2_fuzz(const void* st, uint64_t rng, uint32_t, AeInputEventV3* ev) {
    const auto* s = static_cast<const M2State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->tick; ev->source = 3u; ev->command_id = static_cast<uint32_t>(rng & 0xFFFFu) + 1u;
}
static int m2_step_events(const void*, AeHudSlotV2*, uint32_t* hc, AeContactEventV2*, uint32_t* cc, AeAudioEventV3*, uint32_t* ac) {
    if (hc) *hc = 0u; if (cc) *cc = 0u; if (ac) *ac = 0u; return AE_V3_OK;
}
static const char* m2_last_err(const void* st) { return static_cast<const M2State*>(st)->last_err; }

struct RigScratch {
    AeRigInstanceOverrideV1 ov[1];
    AeRigDualQuatV1 curr_bones[kBoneCount];
    AeRigDualQuatV1 prev_bones[kBoneCount];
    float curr_morph[kMorphCount];
    float prev_morph[kMorphCount];
};
static int m2_query_rig(const void* st, const void*, double, AeRigFrameDescV1* out, void* scratch, uint32_t sbytes) {
    if (!st || !out || !scratch) return AE_RIG_POSE_ERR_NULL;
    if (sbytes < sizeof(RigScratch)) return AE_RIG_POSE_ERR_BUFFER_TOO_SMALL;
    auto* lay = reinterpret_cast<RigScratch*>(scratch);
    std::memset(lay, 0, sizeof(*lay));
    const float tx = )CPP" << tx_expr << "; const float ty = " << ty_expr << "; const float tz = " << tz_expr << R"CPP(;
    for (uint32_t b = 0u; b < kBoneCount; ++b) {
        // Pure translation Dual-Quaternion: real=(0,0,0,1), dual=(0.5*tx, 0.5*ty, 0.5*tz, 0)
        lay->curr_bones[b].real[3] = 1.0f;
        lay->curr_bones[b].dual[0] = 0.5f * tx;
        lay->curr_bones[b].dual[1] = 0.5f * ty;
        lay->curr_bones[b].dual[2] = 0.5f * tz;
        lay->prev_bones[b] = lay->curr_bones[b];
    }
    lay->curr_morph[0] = )CPP" << morph0_expr << "; lay->curr_morph[1] = " << morph1_expr << R"CPP(; lay->curr_morph[2] = 0.0f;
    lay->prev_morph[0] = lay->curr_morph[0]; lay->prev_morph[1] = lay->curr_morph[1]; lay->prev_morph[2] = 0.0f;

    lay->ov[0].object_id = 101u;
    lay->ov[0].instance_index = AE_RIG_POSE_INVALID_INDEX;
    lay->ov[0].mesh_id = 0u;
    lay->ov[0].flags = AE_RIG_OVERRIDE_HAS_EXPLICIT_PALETTE | AE_RIG_OVERRIDE_HAS_PREV_PALETTE |
                       AE_RIG_OVERRIDE_HAS_MORPH_WEIGHTS | AE_RIG_OVERRIDE_HAS_PREV_MORPH;
    lay->ov[0].bone_count = kBoneCount;
    lay->ov[0].clip_index = -1;
    lay->ov[0].morph_count = kMorphCount;

    std::memset(out, 0, sizeof(*out));
    out->override_count = 1u;
    out->curr_bone_count = kBoneCount; out->prev_bone_count = kBoneCount;
    out->morph_weight_count = kMorphCount; out->prev_morph_count = kMorphCount;
    out->overrides = lay->ov; out->curr_bones = lay->curr_bones; out->prev_bones = lay->prev_bones;
    out->morph_weights = lay->curr_morph; out->prev_morph_weights = lay->prev_morph;
    out->pose_hash_64 = ae_rig_frame_desc_v1_hash(out);
    return AE_RIG_POSE_OK;
}
static AeGameV3 g_v3{}; static bool g_init = false;
static AeRigPoseV1 g_rig{}; static bool g_rig_init = false;
} // namespace
extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_v3.abi_version = AE_ABI_VERSION_3; g_v3.struct_size = sizeof(AeGameV3);
        g_v3.layout_hash = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes = sizeof(M2State); g_v3.state_align = alignof(M2State);
        g_v3.state_schema_version = 1u; g_v3.max_entities = 4u;
        g_v3.max_events_per_tick = 16u; g_v3.l3_cell_count = 1u;
        g_v3.get_spec = m2_get_spec; g_v3.create_v3 = m2_create; g_v3.destroy = m2_destroy;
        g_v3.step_v3 = m2_step; g_v3.build_frame = m2_build_frame; g_v3.extract_entities = m2_extract_entities;
        g_v3.save_state = m2_save; g_v3.load_state = m2_load; g_v3.migrate = m2_migrate;
        g_v3.get_outcome_name = m2_outcome; g_v3.get_l3_cell_name = m2_l3_name; g_v3.get_l3_required_mask = m2_l3_mask;
        g_v3.bot_policy = m2_bot; g_v3.generate_fuzz_event = m2_fuzz;
        g_v3.extract_step_events = m2_step_events; g_v3.get_last_error = m2_last_err;
        g_init = true;
    }
    return &g_v3;
}
extern "C" const AeRigPoseV1* ae_rig_pose_v1_entry(void) {
    if (!g_rig_init) {
        g_rig.rig_version = AE_RIG_POSE_V1_VERSION;
        g_rig.struct_size = sizeof(AeRigPoseV1);
        g_rig.layout_hash = ae_rig_pose_v1_compute_layout_hash();
        g_rig.v3_layout_hash = ae_abi_v3_compute_layout_hash();
        g_rig.max_bones = kBoneCount;
        g_rig.scratch_bytes = sizeof(RigScratch);
        g_rig.query_frame_rig = m2_query_rig;
        g_rig_init = true;
    }
    return &g_rig;
}
)CPP";
        return s.str();
    };

    const std::string p_base = compileMutantPlugin(cxx, repo_root, dir, "mutant_m2_base",
                                                   makeRigPluginSrc("0.0f", "0.0f", "0.0f", "0.0f", "0.0f"));
    const std::string p_off  = compileMutantPlugin(cxx, repo_root, dir, "mutant_m2_offscreen",
                                                   makeRigPluginSrc("500.0f", "0.0f", "0.0f", "0.0f", "0.0f"));
    const std::string p_diff = compileMutantPlugin(cxx, repo_root, dir, "mutant_m2_morph",
                                                   makeRigPluginSrc("1.1f", "0.4f", "0.0f", "0.95f", "0.80f"));

    // 2a: why-invisible on off-screen rig pose mutant
    const ProcResult r_wi = runProcess({
        reify_bin, "why-invisible",
        "--game", p_off,
        "--assets", manifest_path.string(),
        "--entity", "101",
        "--tick", "2",
        "--width", "160",
        "--height", "90"
    });
    ae::Json wi_j;
    const bool wi_parsed = tryParseJsonFromStdout(r_wi.out, wi_j);
    const bool wi_visible = wi_parsed && wi_j.has("visible") && wi_j.at("visible").asBool();
    const std::string wi_reason = (wi_parsed && wi_j.has("reason") && wi_j.at("reason").isString())
                                      ? wi_j.at("reason").asString() : "";
#if defined(AE_WATCHMAN_HAS_GFX)
    const bool wi_ok = (r_wi.rc == 0 && wi_parsed && !wi_visible && wi_reason != "VISIBLE");
#else
    // CPU-only modular build (no ae_gfx): why-invisible must fail closed honestly, while fork-patch below still catches the rig/morph mutant.
    const bool wi_ok = (r_wi.rc == 2 && wi_parsed && !wi_visible && wi_reason == "GFX_INSPECT_UNAVAILABLE");
#endif

    // 2b: fork-patch between base rig and morphed/translated rig (identical sim state!)
    const fs::path snap_path = dir / "snap.lss2";
    const fs::path tape_path = dir / "tape.aei3";
    const ProcResult r_play = runProcess({
        reify_bin, "play",
        "--game", p_base,
        "--headless-window", "--no-gpu",
        "--ticks", "2", "--seed", "42",
        "--save-out", snap_path.string(),
        "--record", tape_path.string()
    });
    bool fp_ok = false;
    std::string fp_detail;
    if (r_play.rc != 0 || !fs::exists(snap_path)) {
        fp_detail = "fork-patch setup failed (reify play rc=" + std::to_string(r_play.rc) + ")";
    } else {
        const ProcResult r_fp = runProcess({
            reify_bin, "fork-patch",
            "--snapshot", snap_path.string(),
            "--before", p_base,
            "--after", p_diff,
            "--assets", manifest_path.string(),
            "--window", "2",
            "--seed", "42",
            "--width", "160",
            "--height", "90",
            "--out", (dir / "fp_out").string()
        });
        ae::Json fp_j;
        const bool fp_parsed = tryParseJsonFromStdout(r_fp.out, fp_j);
        const bool fp_ident = fp_parsed && fp_j.has("identical") && fp_j.at("identical").asBool();
        fp_ok = (r_fp.rc == 0 && fp_parsed && !fp_ident);
        std::string fp_err;
        if (fp_parsed && fp_j.has("error_message") && fp_j.at("error_message").isString()) {
            fp_err = " err=" + fp_j.at("error_message").asString();
        } else if (r_fp.rc != 0 && !r_fp.err.empty()) {
            fp_err = " stderr=" + r_fp.err.substr(0, 160);
        }
        fp_detail = "fork-patch rc=" + std::to_string(r_fp.rc) +
                    " identical=" + (fp_parsed ? (fp_ident ? "true" : "false") : "UNPARSED") + fp_err;
    }

    mr.killed = wi_ok && fp_ok;
    mr.detail = std::string(mr.killed ? "KILLED: " : "ESCAPED: ") +
                "why-invisible(rc=" + std::to_string(r_wi.rc) + ", visible=" + (wi_visible ? "true" : "false") +
                ", reason=" + (wi_reason.empty() ? "NONE" : wi_reason) + "); " + fp_detail;
    return mr;
}

// =========================================================================
// M3: Dropped Spatial Audio Cue Guard (`reify why-silent`)
// =========================================================================
MutantResult runM3DroppedAudioCue(const std::string& reify_bin,
                                  const std::string& cxx,
                                  const fs::path& repo_root,
                                  const fs::path& tmp_root) {
    MutantResult mr{"M3", "Dropped Spatial Audio Cue Guard (reify why-silent)", false, ""};
    const fs::path dir = tmp_root / "m3_stale_audio";
    fs::create_directories(dir);

    std::ostringstream src;
    src << "#include \"ae/abi_v3.h\"\n"
        << "#include <cstdint>\n#include <cstdio>\n#include <cstring>\n"
        << "namespace {\n"
        << kInlineHashSnippet
        << R"CPP(
struct alignas(64) M3State {
    uint64_t tick;
    uint64_t seed;
    AeRationalClock clock;
    uint32_t emit_stale;
    uint32_t _pad0;
    char last_err[64];
};
static uint64_t hashState(const M3State* s) { return fnv64(s, offsetof(M3State, last_err), 0x4D33ULL); }
static void m3_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3; out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash();
    out->default_seed = 777ULL;
    out->state_bytes = sizeof(M3State); out->state_align = alignof(M3State);
    out->state_schema_version = 1u; out->max_entities = 2u; out->max_hud_slots = 1u;
    out->max_events_per_tick = 16u; out->render_width = 160u; out->render_height = 90u;
    out->l3_required_cells = 1u; out->hash_algorithm = AE_HASH_ALGO_XXH3_64;
    out->endianness = AE_ENDIAN_LITTLE; out->capability_flags = AE_CAP_BIT_AUDIO;
    out->coords = ae_coord_contract_default(); out->clock = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "mutant_m3_stale_audio");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}
static int m3_create(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {
    auto* s = static_cast<M3State*>(st); std::memset(s, 0, sizeof(*s));
    s->seed = seed; s->clock = ae_clock_init_60hz_48khz(0ULL); return AE_V3_OK;
}
static void m3_destroy(void*) {}
static int m3_step(void* st, const AeInputEventV3*, uint32_t, const uint8_t*, uint32_t,
                   const AeHostSpeedV3*, AeStepSummaryV3* out_sum, AeCommandResultV3*, uint32_t* io_rc) {
    auto* s = static_cast<M3State*>(st);
    s->tick += 1u;
    s->clock.base_tick = s->tick;
    s->emit_stale = (s->tick == 5u) ? 1u : 0u; // tick index 4 (0-based) -> post-step tick == 5
    if (io_rc) *io_rc = 0u;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick = s->tick; out_sum->exec_state = AE_EXEC_RUNNING;
    out_sum->state_hash_64 = hashState(s); out_sum->l3_event_mask = 1ULL;
    return AE_V3_OK;
}
static int m3_build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) { return AE_V3_OK; }
static int m3_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) std::memset(h, 0, sizeof(*h)); return AE_V3_OK;
}
// MUTANT: fills synth_audio_block with loud non-zero waveform to mask dropped spatial cue!
static int m3_synth_audio(const void*, uint64_t start_sample, uint32_t frame_count, uint32_t, float* stereo) {
    if (!stereo) return AE_V3_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < frame_count; ++i) {
        const uint32_t phase = static_cast<uint32_t>((start_sample + i) % 100u);
        const float tri = (phase < 50u) ? (-1.0f + 0.04f * static_cast<float>(phase))
                                        : ( 1.0f - 0.04f * static_cast<float>(phase - 50u));
        const float v = 0.45f * tri;
        stereo[2u * i] = v;
        stereo[2u * i + 1u] = v;
    }
    return AE_V3_OK;
}
static int m3_step_events(const void* st, AeHudSlotV2*, uint32_t* hc, AeContactEventV2*, uint32_t* cc,
                          AeAudioEventV3* out_audio, uint32_t* ac) {
    const auto* s = static_cast<const M3State*>(st);
    if (hc) *hc = 0u; if (cc) *cc = 0u;
    if (ac) {
        if (s->emit_stale) {
            const uint32_t cap = *ac;
            *ac = 1u;
            if (cap < 1u) return AE_V3_ERR_TRUNCATION;
            std::memset(&out_audio[0], 0, sizeof(AeAudioEventV3));
            out_audio[0].sample_time    = 0ULL; // STALE timestamp at tick 4 (current sample ~3200)!
            out_audio[0].cause_event_id = 404ULL;
            out_audio[0].cue_id         = 77u;
            out_audio[0].gain           = 0.85f;
            out_audio[0].pitch          = 1.0f;
            out_audio[0].world_pos[0]   = 0.0f;
            out_audio[0].world_pos[1]   = 0.0f;
            out_audio[0].world_pos[2]   = 1.0f;
        } else {
            *ac = 0u;
        }
    }
    return AE_V3_OK;
}
static int m3_save(const void* st, uint8_t* dst, uint32_t cap, uint32_t* len) {
    *len = sizeof(M3State); if (!dst || cap < sizeof(M3State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, st, sizeof(M3State)); return AE_V3_OK;
}
static int m3_load(void* st, const uint8_t* src, uint32_t len) {
    if (len != sizeof(M3State)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(st, src, sizeof(M3State)); return AE_V3_OK;
}
static int m3_migrate(uint32_t v, const uint8_t* s, uint32_t l, void* d) { return (v == 1u) ? m3_load(d, s, l) : AE_V3_ERR_UNSUPPORTED_VER; }
static const char* m3_outcome(uint32_t) { return "none"; }
static const char* m3_l3_name(uint32_t i) { return (i == 0u) ? "step_ok" : ""; }
static uint64_t m3_l3_mask(void) { return 1ULL; }
static void m3_bot(const void* st, uint32_t side, AeInputEventV3* ev) {
    const auto* s = static_cast<const M3State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->tick; ev->source = side; ev->command_id = static_cast<uint32_t>(s->tick + 1u);
}
static void m3_fuzz(const void* st, uint64_t rng, uint32_t, AeInputEventV3* ev) {
    const auto* s = static_cast<const M3State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->tick; ev->source = 3u; ev->command_id = static_cast<uint32_t>(rng & 0xFFFFu) + 1u;
}
static const char* m3_last_err(const void* st) { return static_cast<const M3State*>(st)->last_err; }
static AeGameV3 g_v3{}; static bool g_init = false;
} // namespace
extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_v3.abi_version = AE_ABI_VERSION_3; g_v3.struct_size = sizeof(AeGameV3);
        g_v3.layout_hash = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes = sizeof(M3State); g_v3.state_align = alignof(M3State);
        g_v3.state_schema_version = 1u; g_v3.max_entities = 2u;
        g_v3.max_events_per_tick = 16u; g_v3.l3_cell_count = 1u;
        g_v3.get_spec = m3_get_spec; g_v3.create_v3 = m3_create; g_v3.destroy = m3_destroy;
        g_v3.step_v3 = m3_step; g_v3.build_frame = m3_build_frame; g_v3.extract_entities = m3_extract_entities;
        g_v3.synth_audio_block = m3_synth_audio;
        g_v3.save_state = m3_save; g_v3.load_state = m3_load; g_v3.migrate = m3_migrate;
        g_v3.get_outcome_name = m3_outcome; g_v3.get_l3_cell_name = m3_l3_name; g_v3.get_l3_required_mask = m3_l3_mask;
        g_v3.bot_policy = m3_bot; g_v3.generate_fuzz_event = m3_fuzz;
        g_v3.extract_step_events = m3_step_events; g_v3.get_last_error = m3_last_err;
        g_init = true;
    }
    return &g_v3;
}
)CPP";

    const std::string plugin_path = compileMutantPlugin(cxx, repo_root, dir, "mutant_m3_stale_audio", src.str());
    const ProcResult r = runProcess({
        reify_bin, "why-silent",
        "--game", plugin_path,
        "--tick", "4"
    });
    ae::Json j;
    const bool parsed = tryParseJsonFromStdout(r.out, j);
    const std::string reason = (parsed && j.has("reason") && j.at("reason").isString())
                                   ? j.at("reason").asString() : "";
    const bool has_stale = (reason == "STALE_OR_FUTURE_TICK") ||
                           (r.out.find("STALE_OR_FUTURE_TICK") != std::string::npos);

    if (r.rc == 0 && parsed && has_stale) {
        mr.killed = true;
        mr.detail = "KILLED: why-silent caught dropped spatial cue despite non-zero synth_audio_block (reason=" + reason + ")";
    } else {
        mr.killed = false;
        mr.detail = "ESCAPED: why-silent missed stale spatial cue (rc=" + std::to_string(r.rc) +
                    ", reason=" + (reason.empty() ? "NONE" : reason) + ")";
    }
    return mr;
}

// =========================================================================
// M4: `reify prove` Falsifiable / NaN Guard
// =========================================================================
MutantResult runM4ProveGuard(const std::string& reify_bin, const fs::path& tmp_root) {
    MutantResult mr{"M4", "reify prove Falsifiable / NaN Guard", false, ""};
    const fs::path dir = tmp_root / "m4_prove";
    fs::create_directories(dir);

    // 4a: x * x <= -0.1 over [-5, 5] (always false)
    const fs::path spec_sq = dir / "falsifiable_sq.json";
    writeFileText(spec_sq, R"JSON({
  "name": "m4_x_sq_negative",
  "max_boxes": 256,
  "parameters": [{"name": "x", "lo": -5.0, "hi": 5.0}],
  "constraints": [
    {"name": "x_sq_neg", "hi": -0.1, "expr": {"op": "mul", "args": ["x", "x"]}}
  ]
}
)JSON");

    // 4b: x >= 10.0 over [0, 20] (falsified on [0, 10))
    const fs::path spec_lin = dir / "falsifiable_lin.json";
    writeFileText(spec_lin, R"JSON({
  "name": "m4_x_gt_10",
  "max_boxes": 256,
  "parameters": [{"name": "x", "lo": 0.0, "hi": 20.0}],
  "constraints": [
    {"name": "x_ge_10", "lo": 10.0, "expr": "x"}
  ]
}
)JSON");

    // 4c: sqrt(x) over [-4, 4] (NaN on negative half of domain)
    const fs::path spec_nan = dir / "nan_sqrt.json";
    writeFileText(spec_nan, R"JSON({
  "name": "m4_nan_sqrt",
  "max_boxes": 256,
  "parameters": [{"name": "x", "lo": -4.0, "hi": 4.0}],
  "constraints": [
    {"name": "sqrt_x_bounded", "lo": 0.0, "hi": 10.0, "expr": {"op": "sqrt", "args": ["x"]}}
  ]
}
)JSON");

    auto checkNonProved = [&](const fs::path& sp, const std::string& label, std::string& msg) -> bool {
        const ProcResult r = runProcess({reify_bin, "prove", "--spec", sp.string()});
        ae::Json j;
        const bool parsed = tryParseJsonFromStdout(r.out, j);
        const std::string verdict = (parsed && j.has("verdict") && j.at("verdict").isString())
                                        ? j.at("verdict").asString() : "";
        const bool ok = (r.rc != 0 && verdict != "PROVED");
        msg = label + "(rc=" + std::to_string(r.rc) + ", verdict=" + (verdict.empty() ? "NONE" : verdict) + ")";
        return ok;
    };

    std::string m4a, m4b, m4c;
    const bool ok_a = checkNonProved(spec_sq, "x*x<0", m4a);
    const bool ok_b = checkNonProved(spec_lin, "x>=10@[0,20]", m4b);
    const bool ok_c = checkNonProved(spec_nan, "sqrt@[-4,4]", m4c);

    mr.killed = ok_a && ok_b && ok_c;
    mr.detail = std::string(mr.killed ? "KILLED: " : "ESCAPED: ") + m4a + "; " + m4b + "; " + m4c;
    return mr;
}

// =========================================================================
// M5: `reify obligations` Leak vs Empty Pairs & Private-RNG Guard
// =========================================================================
MutantResult runM5ObligationsGuard(const std::string& reify_bin,
                                   const std::string& cxx,
                                   const fs::path& repo_root,
                                   const fs::path& tmp_root) {
    MutantResult mr{"M5", "reify obligations Leak / Empty-Pairs / Private-RNG Guard", false, ""};
    const fs::path dir = tmp_root / "m5_obligations";
    fs::create_directories(dir);

    auto makeObligPlugin = [](const char* game_id, bool leak_in_frame) -> std::string {
        std::ostringstream s;
        s << "#include \"ae/abi_v3.h\"\n"
          << "#include <cstdint>\n#include <cstdio>\n#include <cstring>\n"
          << "namespace {\n"
          << kInlineHashSnippet
          << R"CPP(
struct alignas(64) M5State {
    uint64_t public_tick;     // offset 0..7   (public)
    uint64_t public_revealed; // offset 8..15  (public)
    uint64_t secret_val;      // offset 16..23 (secret!)
    uint64_t seed;
    AeRationalClock clock;
    char last_err[64];
};
static uint64_t hashState(const M5State* s) { return fnv64(s, offsetof(M5State, last_err), 0x4D35ULL); }
static void m5_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3; out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash();
    out->default_seed = 99ULL;
    out->state_bytes = sizeof(M5State); out->state_align = alignof(M5State);
    out->state_schema_version = 1u; out->max_entities = 2u; out->max_hud_slots = 1u;
    out->max_events_per_tick = 16u; out->render_width = 160u; out->render_height = 90u;
    out->l3_required_cells = 1u; out->hash_algorithm = AE_HASH_ALGO_XXH3_64;
    out->endianness = AE_ENDIAN_LITTLE; out->capability_flags = AE_CAP_BIT_3D_SCENE;
    out->coords = ae_coord_contract_default(); out->clock = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", ")CPP" << game_id << R"CPP(");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}
static int m5_create(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {
    auto* s = static_cast<M5State*>(st); std::memset(s, 0, sizeof(*s));
    s->seed = seed; s->clock = ae_clock_init_60hz_48khz(0ULL); return AE_V3_OK;
}
static void m5_destroy(void*) {}
static int m5_step(void* st, const AeInputEventV3* evs, uint32_t ec, const uint8_t*, uint32_t,
                   const AeHostSpeedV3*, AeStepSummaryV3* out_sum, AeCommandResultV3* out_res, uint32_t* io_rc) {
    auto* s = static_cast<M5State*>(st);
    s->public_tick += 1u;
    s->clock.base_tick = s->public_tick;
    uint32_t cap = (out_res && io_rc) ? *io_rc : 0u;
    uint32_t em = 0u;
    for (uint32_t i = 0u; i < ec; ++i) {
        if (evs[i].action == 1u) s->secret_val = 111ULL;
        else if (evs[i].action == 2u) s->secret_val = 222ULL;
        else if (evs[i].action == 9u) s->public_revealed = s->secret_val;
        if (em < cap) {
            std::memset(&out_res[em], 0, sizeof(AeCommandResultV3));
            out_res[em].command_id = evs[i].command_id;
            out_res[em].status = AE_CMD_ACCEPTED;
            ++em;
        }
    }
    if (io_rc) *io_rc = em;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick = s->public_tick; out_sum->exec_state = AE_EXEC_RUNNING;
    out_sum->state_hash_64 = hashState(s); out_sum->l3_event_mask = 1ULL;
    return AE_V3_OK;
}
static int m5_build_frame(const void* st, const void*, double, const AeFrameRecorderV3* rec, void* ctx) {
    const auto* s = static_cast<const M5State*>(st);
    AeFrameCameraV3 cam{};
    cam.position[0] = )CPP" << (leak_in_frame ? "static_cast<float>(s->secret_val)" : "static_cast<float>(s->public_revealed)")
          << R"CPP(;
    cam.position[1] = 2.0f; cam.position[2] = 5.0f;
    cam.up[1] = 1.0f; cam.fov_y_deg = 60.0f; cam.z_near = 0.1f; cam.z_far = 100.0f;
    cam.width = 160u; cam.height = 90u; cam.aspect = 160.0f / 90.0f; cam.exposure = 1.0f;
    rec->set_camera(ctx, &cam);
    return AE_V3_OK;
}
static int m5_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) std::memset(h, 0, sizeof(*h)); return AE_V3_OK;
}
static int m5_save(const void* st, uint8_t* dst, uint32_t cap, uint32_t* len) {
    *len = sizeof(M5State); if (!dst || cap < sizeof(M5State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, st, sizeof(M5State)); return AE_V3_OK;
}
static int m5_load(void* st, const uint8_t* src, uint32_t len) {
    if (len != sizeof(M5State)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(st, src, sizeof(M5State)); return AE_V3_OK;
}
static int m5_migrate(uint32_t v, const uint8_t* s, uint32_t l, void* d) { return (v == 1u) ? m5_load(d, s, l) : AE_V3_ERR_UNSUPPORTED_VER; }
static const char* m5_outcome(uint32_t) { return "none"; }
static const char* m5_l3_name(uint32_t i) { return (i == 0u) ? "step_ok" : ""; }
static uint64_t m5_l3_mask(void) { return 1ULL; }
static void m5_bot(const void* st, uint32_t side, AeInputEventV3* ev) {
    const auto* s = static_cast<const M5State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->public_tick; ev->source = side; ev->command_id = static_cast<uint32_t>(s->public_tick + 1u);
}
static void m5_fuzz(const void* st, uint64_t rng, uint32_t, AeInputEventV3* ev) {
    const auto* s = static_cast<const M5State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->public_tick; ev->source = 3u; ev->command_id = static_cast<uint32_t>(rng & 0xFFFFu) + 1u;
}
static int m5_step_events(const void*, AeHudSlotV2*, uint32_t* hc, AeContactEventV2*, uint32_t* cc, AeAudioEventV3*, uint32_t* ac) {
    if (hc) *hc = 0u; if (cc) *cc = 0u; if (ac) *ac = 0u; return AE_V3_OK;
}
static const char* m5_last_err(const void* st) { return static_cast<const M5State*>(st)->last_err; }
static AeGameV3 g_v3{}; static bool g_init = false;
} // namespace
extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_v3.abi_version = AE_ABI_VERSION_3; g_v3.struct_size = sizeof(AeGameV3);
        g_v3.layout_hash = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes = sizeof(M5State); g_v3.state_align = alignof(M5State);
        g_v3.state_schema_version = 1u; g_v3.max_entities = 2u;
        g_v3.max_events_per_tick = 16u; g_v3.l3_cell_count = 1u;
        g_v3.get_spec = m5_get_spec; g_v3.create_v3 = m5_create; g_v3.destroy = m5_destroy;
        g_v3.step_v3 = m5_step; g_v3.build_frame = m5_build_frame; g_v3.extract_entities = m5_extract_entities;
        g_v3.save_state = m5_save; g_v3.load_state = m5_load; g_v3.migrate = m5_migrate;
        g_v3.get_outcome_name = m5_outcome; g_v3.get_l3_cell_name = m5_l3_name; g_v3.get_l3_required_mask = m5_l3_mask;
        g_v3.bot_policy = m5_bot; g_v3.generate_fuzz_event = m5_fuzz;
        g_v3.extract_step_events = m5_step_events; g_v3.get_last_error = m5_last_err;
        g_init = true;
    }
    return &g_v3;
}
)CPP";
        return s.str();
    };

    const std::string p_leak   = compileMutantPlugin(cxx, repo_root, dir, "mutant_m5_leak", makeObligPlugin("mutant_m5_leak", true));
    const std::string p_honest = compileMutantPlugin(cxx, repo_root, dir, "mutant_m5_honest", makeObligPlugin("mutant_m5_honest", false));

    auto writeSingleActionTape = [&](const fs::path& p, const std::string& gid, uint32_t action, uint32_t tick_count) {
        AeInputEventV3 ev{};
        ev.tick = 0ULL; ev.source = 1u; ev.command_id = 1u; ev.action = action;
        ae::writeInputTapeV3(p.string(), 99ULL, 60u, gid, 0ULL, 0ULL, 1u, 1u, tick_count, {ev}, {});
    };

    const fs::path leak_a = dir / "leak_a.aei3";
    const fs::path leak_b = dir / "leak_b.aei3";
    const fs::path leak_pol = dir / "leak_pol.aei3";
    writeSingleActionTape(leak_a, "mutant_m5_leak", 1u, 4u);
    writeSingleActionTape(leak_b, "mutant_m5_leak", 2u, 4u);
    writeSingleActionTape(leak_pol, "mutant_m5_leak", 9u, 8u);

    // 5a: Secret byte leaked into public frame -> MUST FAIL (rc != 0)
    const ProcResult r_5a = runProcess({
        reify_bin, "obligations",
        "--game", p_leak,
        "--history-a", leak_a.string(),
        "--history-b", leak_b.string(),
        "--policy-tape", leak_pol.string(),
        "--keep-ticks", "4",
        "--horizon", "8"
    });
    const bool ok_5a = (r_5a.rc != 0);

    // 5b: Empty pairs spec -> MUST FAIL (rc != 0)
    const fs::path empty_spec = dir / "empty_pairs.json";
    writeFileText(empty_spec, R"JSON({
  "policies": [{"policy_id": "p0", "cost": 1}],
  "pairs": []
}
)JSON");
    const ProcResult r_5b = runProcess({
        reify_bin, "obligations",
        "--spec", empty_spec.string()
    });
    const bool ok_5b = (r_5b.rc != 0);

    // 5c: Honest private-RNG / secret outside public view -> MUST PASS (rc == 0)
    const fs::path hon_a = dir / "hon_a.aei3";
    const fs::path hon_b = dir / "hon_b.aei3";
    const fs::path hon_pol = dir / "hon_pol.aei3";
    writeSingleActionTape(hon_a, "mutant_m5_honest", 1u, 4u);
    writeSingleActionTape(hon_b, "mutant_m5_honest", 2u, 4u);
    writeSingleActionTape(hon_pol, "mutant_m5_honest", 9u, 8u);
    const ProcResult r_5c = runProcess({
        reify_bin, "obligations",
        "--game", p_honest,
        "--history-a", hon_a.string(),
        "--history-b", hon_b.string(),
        "--policy-tape", hon_pol.string(),
        "--keep-ticks", "4",
        "--horizon", "8",
        "--public-mask", "0:16"
    });
    const bool ok_5c = (r_5c.rc == 0);

    mr.killed = ok_5a && ok_5b && ok_5c;
    mr.detail = std::string(mr.killed ? "KILLED: " : "ESCAPED: ") +
                "5a_leak(rc=" + std::to_string(r_5a.rc) + ", expect!=0); " +
                "5b_empty_pairs(rc=" + std::to_string(r_5b.rc) + ", expect!=0); " +
                "5c_private_rng_control(rc=" + std::to_string(r_5c.rc) + ", expect==0)";
    return mr;
}

// =========================================================================
// M6: `reify deadline` Unsigned WCET Override Guard
// =========================================================================
MutantResult runM6DeadlineUnsignedWcet(const std::string& reify_bin,
                                       const std::string& cxx,
                                       const fs::path& repo_root,
                                       const fs::path& tmp_root) {
    MutantResult mr{"M6", "reify deadline Unsigned WCET Override Guard", false, ""};
    const fs::path dir = tmp_root / "m6_deadline";
    fs::create_directories(dir);

    std::ostringstream src;
    src << "#include \"ae/abi_v3.h\"\n"
        << "#include <cstdint>\n#include <cstdio>\n#include <cstring>\n"
        << "namespace {\n"
        << kInlineHashSnippet
        << R"CPP(
struct alignas(64) M6State {
    uint64_t tick;
    uint64_t acc;
    AeRationalClock clock;
    char last_err[64];
};
static uint64_t hashState(const M6State* s) { return fnv64(s, offsetof(M6State, last_err), 0x4D36ULL); }
static void m6_get_spec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3; out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash();
    out->default_seed = 6ULL;
    out->state_bytes = sizeof(M6State); out->state_align = alignof(M6State);
    out->state_schema_version = 1u; out->max_entities = 1u; out->max_hud_slots = 1u;
    out->max_events_per_tick = 16u; out->render_width = 160u; out->render_height = 90u;
    out->l3_required_cells = 1u; out->hash_algorithm = AE_HASH_ALGO_XXH3_64;
    out->endianness = AE_ENDIAN_LITTLE; out->capability_flags = 0u;
    out->coords = ae_coord_contract_default(); out->clock = ae_clock_init_60hz_48khz(0ULL);
    std::snprintf(out->game_id, sizeof(out->game_id), "%s", "mutant_m6_deadline");
    std::snprintf(out->version, sizeof(out->version), "%s", "1.0.0");
}
static int m6_create(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {
    auto* s = static_cast<M6State*>(st); std::memset(s, 0, sizeof(*s));
    s->clock = ae_clock_init_60hz_48khz(0ULL); return AE_V3_OK;
}
static void m6_destroy(void*) {}
static int m6_step(void* st, const AeInputEventV3* evs, uint32_t ec, const uint8_t*, uint32_t,
                   const AeHostSpeedV3*, AeStepSummaryV3* out_sum, AeCommandResultV3*, uint32_t* io_rc) {
    auto* s = static_cast<M6State*>(st);
    s->tick += 1u; s->clock.base_tick = s->tick;
    for (uint32_t i = 0u; i < ec; ++i) s->acc += static_cast<uint64_t>(evs[i].action) * 131ULL;
    if (io_rc) *io_rc = 0u;
    std::memset(out_sum, 0, sizeof(*out_sum));
    out_sum->tick = s->tick; out_sum->exec_state = AE_EXEC_RUNNING;
    out_sum->state_hash_64 = hashState(s); out_sum->l3_event_mask = 1ULL;
    return AE_V3_OK;
}
static int m6_build_frame(const void*, const void*, double, const AeFrameRecorderV3*, void*) { return AE_V3_OK; }
static int m6_extract_entities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t) {
    if (h) std::memset(h, 0, sizeof(*h)); return AE_V3_OK;
}
static int m6_save(const void* st, uint8_t* dst, uint32_t cap, uint32_t* len) {
    *len = sizeof(M6State); if (!dst || cap < sizeof(M6State)) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(dst, st, sizeof(M6State)); return AE_V3_OK;
}
static int m6_load(void* st, const uint8_t* src, uint32_t len) {
    if (len != sizeof(M6State)) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(st, src, sizeof(M6State)); return AE_V3_OK;
}
static int m6_migrate(uint32_t v, const uint8_t* s, uint32_t l, void* d) { return (v == 1u) ? m6_load(d, s, l) : AE_V3_ERR_UNSUPPORTED_VER; }
static const char* m6_outcome(uint32_t) { return "none"; }
static const char* m6_l3_name(uint32_t i) { return (i == 0u) ? "step_ok" : ""; }
static uint64_t m6_l3_mask(void) { return 1ULL; }
static void m6_bot(const void* st, uint32_t side, AeInputEventV3* ev) {
    const auto* s = static_cast<const M6State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->tick; ev->source = side; ev->command_id = static_cast<uint32_t>(s->tick + 1u);
}
static void m6_fuzz(const void* st, uint64_t rng, uint32_t, AeInputEventV3* ev) {
    const auto* s = static_cast<const M6State*>(st);
    std::memset(ev, 0, sizeof(*ev)); ev->tick = s->tick; ev->source = 3u; ev->command_id = static_cast<uint32_t>(rng & 0xFFFFu) + 1u;
}
static int m6_step_events(const void*, AeHudSlotV2*, uint32_t* hc, AeContactEventV2*, uint32_t* cc, AeAudioEventV3*, uint32_t* ac) {
    if (hc) *hc = 0u; if (cc) *cc = 0u; if (ac) *ac = 0u; return AE_V3_OK;
}
static const char* m6_last_err(const void* st) { return static_cast<const M6State*>(st)->last_err; }
static AeGameV3 g_v3{}; static bool g_init = false;
} // namespace
extern "C" const AeGameV3* ae_game_v3_entry(void) {
    if (!g_init) {
        g_v3.abi_version = AE_ABI_VERSION_3; g_v3.struct_size = sizeof(AeGameV3);
        g_v3.layout_hash = ae_abi_v3_compute_layout_hash();
        g_v3.state_bytes = sizeof(M6State); g_v3.state_align = alignof(M6State);
        g_v3.state_schema_version = 1u; g_v3.max_entities = 1u;
        g_v3.max_events_per_tick = 16u; g_v3.l3_cell_count = 1u;
        g_v3.get_spec = m6_get_spec; g_v3.create_v3 = m6_create; g_v3.destroy = m6_destroy;
        g_v3.step_v3 = m6_step; g_v3.build_frame = m6_build_frame; g_v3.extract_entities = m6_extract_entities;
        g_v3.save_state = m6_save; g_v3.load_state = m6_load; g_v3.migrate = m6_migrate;
        g_v3.get_outcome_name = m6_outcome; g_v3.get_l3_cell_name = m6_l3_name; g_v3.get_l3_required_mask = m6_l3_mask;
        g_v3.bot_policy = m6_bot; g_v3.generate_fuzz_event = m6_fuzz;
        g_v3.extract_step_events = m6_step_events; g_v3.get_last_error = m6_last_err;
        g_init = true;
    }
    return &g_v3;
}
)CPP";

    const std::string plugin_path = compileMutantPlugin(cxx, repo_root, dir, "mutant_m6_deadline", src.str());
    const fs::path tape_a = dir / "tape_a.aei3";
    const fs::path tape_b = dir / "tape_b.aei3";
    AeInputEventV3 ev_a{}; ev_a.tick = 10ULL; ev_a.source = 1u; ev_a.command_id = 1u; ev_a.action = 1u;
    AeInputEventV3 ev_b{}; ev_b.tick = 10ULL; ev_b.source = 1u; ev_b.command_id = 1u; ev_b.action = 2u;
    ae::writeInputTapeV3(tape_a.string(), 6ULL, 60u, "mutant_m6_deadline", 0ULL, 0ULL, 1u, 1u, 20u, {ev_a}, {});
    ae::writeInputTapeV3(tape_b.string(), 6ULL, 60u, "mutant_m6_deadline", 0ULL, 0ULL, 1u, 1u, 20u, {ev_b}, {});

    // 6a: Unsigned 1-line forged --wcet-cert JSON (no signature, no measurement provenance)
    const fs::path unsigned_cert = dir / "unsigned_wcet.json";
    writeFileText(unsigned_cert, R"JSON({"state_wcet_ns": 1000, "frame_wcet_ns": 1000, "audio_wcet_ns": 1000})JSON");
    const ProcResult r_6a = runProcess({
        reify_bin, "deadline",
        "--game", plugin_path,
        "--tape-a", tape_a.string(),
        "--tape-b", tape_b.string(),
        "--wcet-cert", unsigned_cert.string(),
        "--target-decision-ns", "0"
    });
    const bool leaked_6a = (r_6a.rc == 0) && (r_6a.out.find("feasible_guaranteed") != std::string::npos);

    // 6b: Raw CLI override (--wcet-proved --state-cmax-ns 1000) without certified measurement provenance
    const ProcResult r_6b = runProcess({
        reify_bin, "deadline",
        "--game", plugin_path,
        "--tape-a", tape_a.string(),
        "--tape-b", tape_b.string(),
        "--wcet-proved",
        "--state-cmax-ns", "1000",
        "--frame-cmax-ns", "1000",
        "--audio-cmax-ns", "1000",
        "--target-decision-ns", "0"
    });
    const bool leaked_6b = (r_6b.rc == 0) && (r_6b.out.find("feasible_guaranteed") != std::string::npos);

    mr.killed = (!leaked_6a) && (!leaked_6b);
    mr.detail = std::string(mr.killed ? "KILLED: " : "ESCAPED: ") +
                "6a_unsigned_cert(rc=" + std::to_string(r_6a.rc) + ", feasible_guaranteed=" + (leaked_6a ? "YES" : "NO") + "); " +
                "6b_raw_override(rc=" + std::to_string(r_6b.rc) + ", feasible_guaranteed=" + (leaked_6b ? "YES" : "NO") + ")";
    return mr;
}

// =========================================================================
// M7: Physics Snapshot Restore + Dynamic Body Spawn Determinism Guard
// =========================================================================
MutantResult runM7PhysicsSnapshotBodyId() {
    MutantResult mr{"M7", "Physics Snapshot Restore + Dynamic Body Spawn Determinism Guard", false, ""};
    ae::physics::init_physics_runtime();

    constexpr ae::core::f32 kDt = 1.0f / 60.0f;

    auto setupInitialWorld = [&](ae::physics::PhysicsWorld& w,
                                 ae::physics::BodyHandle& out_b1,
                                 ae::physics::BodyHandle& out_b2) -> bool {
        ae::physics::PhysicsWorldConfig cfg{};
        cfg.num_threads = 1u;
        if (!w.init(cfg)) return false;
        (void)w.add_static_box({0.0f, -1.0f, 0.0f}, {20.0f, 1.0f, 20.0f});
        (void)w.add_dynamic_box({-2.0f, 3.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 2.0f);
        out_b1 = w.add_dynamic_box({ 0.0f, 4.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 2.0f);
        out_b2 = w.add_dynamic_box({ 2.0f, 5.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, 2.0f);
        w.optimize_broad_phase();
        for (int t = 0; t < 10; ++t) w.step(kDt);
        // Delete b1 to populate Jolt internal freelist slot
        if (!w.remove_body(out_b1)) return false;
        for (int t = 0; t < 5; ++t) w.step(kDt);
        return true;
    };

    // Branch A: Continuous execution (save snapshot, immediately spawn new dynamic body, step 20 ticks)
    ae::physics::PhysicsWorld worldA;
    ae::physics::BodyHandle a_b1{}, a_b2{};
    if (!setupInitialWorld(worldA, a_b1, a_b2)) {
        mr.detail = "setup failed: PhysicsWorld A init/remove failed";
        return mr;
    }
    ae::physics::PhysicsSnapshot snap{};
    if (!worldA.save_snapshot(snap)) {
        mr.detail = "setup failed: save_snapshot failed";
        return mr;
    }

    const ae::physics::BodyHandle spawnedA = worldA.add_dynamic_box({0.25f, 4.5f, -0.25f}, {0.5f, 0.5f, 0.5f}, 2.0f);
    for (int t = 0; t < 20; ++t) worldA.step(kDt);
    const ae::core::u64 hashA = worldA.compute_layer_a_hash();
    const ae::physics::BodyTransform xfA = worldA.get_body_transform(spawnedA);

    // Branch B: Mutate topology (remove b2, spawn 3 extra bodies, step 5 ticks), restore snapshot with
    // allow_topology_rebuild=true, then spawn the exact same dynamic body and step 20 ticks.
    ae::physics::PhysicsWorld worldB;
    ae::physics::BodyHandle b_b1{}, b_b2{};
    if (!setupInitialWorld(worldB, b_b1, b_b2)) {
        mr.detail = "setup failed: PhysicsWorld B init/remove failed";
        return mr;
    }
    (void)worldB.remove_body(b_b2);
    (void)worldB.add_dynamic_sphere({-4.0f, 6.0f, 1.0f}, 0.4f, 1.5f);
    (void)worldB.add_dynamic_sphere({ 4.0f, 6.0f, 1.0f}, 0.4f, 1.5f);
    (void)worldB.add_dynamic_box({0.0f, 7.0f, 2.0f}, {0.5f, 0.5f, 0.5f}, 3.0f);
    for (int t = 0; t < 5; ++t) worldB.step(kDt);

    if (!worldB.restore_snapshot(snap, nullptr, /*allow_topology_rebuild=*/true)) {
        mr.detail = "ESCAPED: restore_snapshot(allow_topology_rebuild=true) returned false";
        return mr;
    }
    const ae::physics::BodyHandle spawnedB = worldB.add_dynamic_box({0.25f, 4.5f, -0.25f}, {0.5f, 0.5f, 0.5f}, 2.0f);
    for (int t = 0; t < 20; ++t) worldB.step(kDt);
    const ae::core::u64 hashB = worldB.compute_layer_a_hash();
    const ae::physics::BodyTransform xfB = worldB.get_body_transform(spawnedB);

    const bool id_match   = (spawnedA.index == spawnedB.index) && (spawnedA.generation == spawnedB.generation);
    const bool hash_match = (hashA == hashB);
    const bool xf_match   = (std::memcmp(&xfA, &xfB, sizeof(xfA)) == 0);

    std::ostringstream oss;
    oss << (id_match && hash_match && xf_match ? "KILLED (PARITY OK): " : "DIVERGED (BUG CAUGHT): ")
        << "bodyA=(" << spawnedA.index << ",g" << spawnedA.generation << ") vs "
        << "bodyB=(" << spawnedB.index << ",g" << spawnedB.generation << "), "
        << "hashA=0x" << std::hex << hashA << " vs hashB=0x" << hashB << std::dec
        << ", xf_bit_eq=" << (xf_match ? "true" : "false");

    mr.killed = id_match && hash_match && xf_match;
    mr.detail = oss.str();
    return mr;
}

} // namespace

int main(int argc, char** argv) {
    std::string reify_bin;
    std::string repo_root_str;
    std::string cxx_compiler = "c++";
    std::string only_mutant;
    std::string report_path;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nextVal = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--reify")         reify_bin     = nextVal("--reify");
        else if (a == "--repo-root") repo_root_str = nextVal("--repo-root");
        else if (a == "--compiler") cxx_compiler  = nextVal("--compiler");
        else if (a == "--only")     only_mutant   = nextVal("--only");
        else if (a == "--report")   report_path   = nextVal("--report");
        else if (reify_bin.empty()) reify_bin     = a;
        else if (repo_root_str.empty()) repo_root_str = a;
        else if (cxx_compiler == "c++") cxx_compiler = a;
    }

    if (reify_bin.empty()) {
        std::cerr << "Usage: ae_watchman_mutant_suite_test --reify <path/to/reify> "
                     "--repo-root <repo_root> [--compiler <cxx>] [--only M1..M7] [--report <out.json>]\n";
        return 2;
    }
    const fs::path repo_root = repo_root_str.empty() ? fs::current_path() : fs::weakly_canonical(repo_root_str);

    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp_root = fs::temp_directory_path() / ("reify-watchman-" + std::to_string(now_ns));
    fs::create_directories(tmp_root);

    std::vector<MutantResult> results;
    auto want = [&](const char* id) { return only_mutant.empty() || only_mutant == id; };

    auto runSafe = [&](const char* id, const char* title, auto&& fn) {
        if (!want(id)) return;
        try {
            results.push_back(fn());
        } catch (const std::exception& exc) {
            results.push_back(MutantResult{id, title, false, std::string("HARNESS_EXCEPTION: ") + exc.what()});
        }
    };

    runSafe("M1", "Empty HUD False-Pass Guard", [&]() { return runM1EmptyHud(reify_bin, cxx_compiler, repo_root, tmp_root); });
    runSafe("M2", "Rig Pose Off-Screen / Morph Blindness Guard", [&]() { return runM2RigPoseBlindness(reify_bin, cxx_compiler, repo_root, tmp_root); });
    runSafe("M3", "Dropped Spatial Audio Cue Guard", [&]() { return runM3DroppedAudioCue(reify_bin, cxx_compiler, repo_root, tmp_root); });
    runSafe("M4", "reify prove Falsifiable / NaN Guard", [&]() { return runM4ProveGuard(reify_bin, tmp_root); });
    runSafe("M5", "reify obligations Leak / Empty-Pairs / Private-RNG Guard", [&]() { return runM5ObligationsGuard(reify_bin, cxx_compiler, repo_root, tmp_root); });
    runSafe("M6", "reify deadline Unsigned WCET Override Guard", [&]() { return runM6DeadlineUnsignedWcet(reify_bin, cxx_compiler, repo_root, tmp_root); });
    runSafe("M7", "Physics Snapshot Restore + Dynamic Body Spawn Determinism Guard", [&]() { return runM7PhysicsSnapshotBodyId(); });

    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    size_t passed = 0u;
    ae::Json rep = ae::Json::object();
    rep["protocol"] = "reify.watchman_mutant_suite/1";
    ae::Json arr = ae::Json::array();
    std::cout << "=== Reify Watchman Killed-Mutant Suite (M1..M7) ===\n";
    for (const auto& r : results) {
        if (r.killed) ++passed;
        std::cout << "  [" << (r.killed ? "PASS" : "FAIL") << "] " << r.id << " — " << r.title << "\n"
                  << "         " << r.detail << "\n";
        ae::Json item = ae::Json::object();
        item["id"] = r.id;
        item["title"] = r.title;
        item["passed"] = r.killed;
        item["detail"] = r.detail;
        arr.push(std::move(item));
    }
    rep["passed"] = static_cast<int64_t>(passed);
    rep["total"]  = static_cast<int64_t>(results.size());
    rep["all_killed"] = (passed == results.size());
    rep["mutants"] = std::move(arr);

    if (!report_path.empty()) {
        writeFileText(report_path, rep.dump(2) + "\n");
    }

    std::cout << "Summary: " << passed << "/" << results.size() << " Watchman mutant traps passed.\n";
    return (passed == results.size()) ? 0 : 1;
}
