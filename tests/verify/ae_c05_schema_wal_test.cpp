// tests/verify/ae_c05_schema_wal_test.cpp
// Wave 1 C05 Unforgeable Exit Gate Suite:
//   (1) `reify new-game` -> build generated plugin -> validate game.spec.json, policy.json, bundle.json
//       through single entry-point schema validator with 0 violations + CLI `--help` parity +
//       embedded schemas == repo verify/schemas/*.json 0-line diff.
//   (2) Bogus fields, type mismatches, empty obligations / 0-check gates, unregistered gate names
//       (`G_NONEXISTENT`) -> 0 "pass", exact structured error codes (`SCHEMA_VIOLATION`,
//       `UNKNOWN_GATE`, `ZERO_CHECKS_REJECT`), unexecuted gates == "not_run".
//   (3) `game_id` max length SSOT (`abi_v3.h` == JSON schemas == CLI validator == scaffolder == 23 bytes):
//       23 bytes passes everywhere; 24 bytes immediately rejected everywhere.
//   (4) Non-combat resource deduction (`damage > 0`, 0 audio events) passes G3 without combat-genre
//       false rejection, AND V3 plugin passes tight G2 area-ratio policy (`[0.95, 1.05]`) without fake
//       `0.85`/`1.15` stub poisoning.
//   (5) 10,000 ticks -> LSS2 save + 120-tick `.aei3` WAL tail -> atomic restore+WAL replay matches
//       continuous 0 -> 10,120 ticks with 0-bit identical final state hash & event sequence (both
//       C++ API and `reify play --resume-save --replay`), AND 6 corrupt/foreign save/WAL attacks cause
//       atomic rejection with 0-byte mutation of live state.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "ae/diff.hpp"
#include "ae/json.hpp"
#include "ae/session/session.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace ae;

namespace {

static_assert(sizeof(AeGameSpecV3::game_id) - 1u == 23u, "abi_v3.h AeGameSpecV3::game_id max bytes must be 23");
static_assert(sizeof(AeInputTapeHeaderV3::game_id) - 1u == 23u, "abi_v3.h AeInputTapeHeaderV3::game_id max bytes must be 23");
static_assert(ae::kMaxGameIdBytes == 23u, "ae::kMaxGameIdBytes must equal abi_v3.h SSOT (23)");

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

struct CmdResult {
    int         rc = -1;
    std::string out;
};

CmdResult runCmd(const std::vector<std::string>& argv) {
    CmdResult r;
#if defined(_WIN32)
    (void)argv;
    throw std::runtime_error("POSIX subprocess helper required");
#else
    int pipefd[2]{-1, -1};
    require(::pipe(pipefd) == 0, "pipe() failed");
    pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        r.out.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) r.rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.rc = 128 + WTERMSIG(status);
    return r;
#endif
}

std::string readTextFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "Cannot read file: " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void writeTextFile(const fs::path& p, const std::string& content) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Cannot write file: " + p.string());
    f << content;
    f.flush();
    require(static_cast<bool>(f), "Failed flushing file: " + p.string());
}

Json parseFirstJsonObject(const std::string& text, const std::string& ctx) {
    const auto pos = text.find('{');
    require(pos != std::string::npos, ctx + ": no JSON object in output:\n" + text);
    return Json::parse(text.substr(pos));
}

Json artifactEntry(const fs::path& dir, const std::string& rel) {
    const fs::path p = dir / rel;
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "artifactEntry: missing " + p.string());
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Json e = Json::object();
    e["path"]   = rel;
    e["sha256"] = Sha256::hex(bytes.data(), bytes.size());
    e["bytes"]  = static_cast<int64_t>(bytes.size());
    return e;
}

std::string sha256File(const fs::path& p) {
    const std::string data = readTextFile(p);
    return Sha256::hex(data);
}

void writeWatertightCubeAemesh(const fs::path& path) {
    // 8 vertices, 12 CCW outward-facing congruent right triangles on unit cube [0,1]^3 (area_ratio == 1.0).
    SimpleMesh m;
    m.vertices = {
        0,0,0,  1,0,0,  1,1,0,  0,1,0,
        0,0,1,  1,0,1,  1,1,1,  0,1,1
    };
    m.indices = {
        0,2,1,  0,3,2, // -Z
        4,5,6,  4,6,7, // +Z
        0,1,5,  0,5,4, // -Y
        2,3,7,  2,7,6, // +Y
        0,4,7,  0,7,3, // -X
        1,2,6,  1,6,5  // +X
    };
    writeAemesh(path.string(), m);
}

void writeNonDegeneratePng(const fs::path& path, uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3u, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t checker = ((x / 8u) ^ (y / 8u)) & 1u;
            const uint32_t hash = (x * 73u + y * 137u + ((x * y) % 97u)) & 0xFFu;
            const size_t idx = (size_t(y) * size_t(w) + size_t(x)) * 3u;
            rgb[idx + 0u] = static_cast<uint8_t>(checker ? (40u + (hash % 180u)) : (20u + (hash % 90u)));
            rgb[idx + 1u] = static_cast<uint8_t>(checker ? (120u + ((x * 5u) % 110u)) : (30u + ((y * 7u) % 140u)));
            rgb[idx + 2u] = static_cast<uint8_t>(checker ? (60u + ((y * 3u) % 160u)) : (140u + ((x * 9u) % 100u)));
        }
    }
    writePngRgb24(path.string(), w, h, rgb.data());
}

void assertZeroPassAllNotRun(const Json& gateSummary, const std::string& label) {
    require(gateSummary.has("gates") && gateSummary.at("gates").isObject(), label + ": missing gates");
    for (const auto& [gk, gv] : gateSummary.at("gates").asObject()) {
        require(gv.asString() != "pass", label + ": gate " + gk + " must NEVER be 'pass'");
        require(gv.asString() == "not_run", label + ": unexecuted gate " + gk + " must be 'not_run', got " + gv.asString());
    }
    require(!gateSummary.at("promotion_authorized").asBool(), label + ": promotion_authorized must be false");
    require(!gateSummary.at("receipt_written").asBool(), label + ": receipt_written must be false");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: ae_c05_schema_wal_test <reify_bin> <game_v3_full.so> <game_c05_noncombat.so> <repo_root> <cxx_compiler>\n";
        return 2;
    }
    const std::string reifyBin     = argv[1];
    const std::string gameFullSo   = argv[2];
    const std::string gameNonComSo = argv[3];
    const fs::path    repoRoot     = fs::path(argv[4]);
    const std::string cxxCompiler  = argv[5];

    const fs::path workRoot = fs::temp_directory_path() / ("ae_c05_schema_wal_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(workRoot, ec);
    fs::create_directories(workRoot);

    // =========================================================================
    // [1] Embedded Schemas == Repo verify/schemas/*.json 0-Line Diff + CLI `--help` Audit
    // =========================================================================
    {
        const fs::path dumpedDir = workRoot / "dumped_schemas";
        auto rs = runCmd({reifyBin, "schema", "--out", dumpedDir.string()});
        require(rs.rc == 0, "[1] reify schema --out failed: " + rs.out);

        const fs::path repoSchemasDir = repoRoot / "engine" / "modules" / "verify" / "schemas";
        int compared = 0;
        for (const auto& entry : fs::directory_iterator(repoSchemasDir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
            const std::string fname = entry.path().filename().string();
            const fs::path dumped = dumpedDir / fname;
            require(fs::exists(dumped), "[1] Missing embedded schema for repo file: " + fname);
            const std::string repoTxt   = readTextFile(entry.path());
            const std::string dumpedTxt = readTextFile(dumped);
            require(repoTxt == dumpedTxt, "[1] Embedded schema differs from repo verify/schemas/" + fname);
            ++compared;
        }
        require(compared >= 7, "[1] Expected >= 7 canonical schemas compared");

        // Verify `reify --help` and `reify inspect --help` expose C02/C03/C05 flags
        for (const std::vector<std::string>& hcmd : std::vector<std::vector<std::string>>{
                 {reifyBin, "--help"}, {reifyBin, "inspect", "--help"}}) {
            auto hr = runCmd(hcmd);
            require(hr.rc == 0, "[1] help command failed");
            require(hr.out.find("--assets <scene_manifest.json>") != std::string::npos, "[1] help missing --assets");
            require(hr.out.find("--max-instances <n>") != std::string::npos, "[1] help missing --max-instances");
            require(hr.out.find("--inject-mouse") != std::string::npos, "[1] help missing --inject-mouse");
            require(hr.out.find("--inject-cmd") != std::string::npos, "[1] help missing --inject-cmd");
            require(hr.out.find("--validate <file.json>") != std::string::npos, "[1] help missing schema --validate");
            require(hr.out.find("--gates <G1,G2,...>") != std::string::npos, "[1] help missing gate --gates");
            require(hr.out.find("--resume-save <save.lss2>") != std::string::npos, "[1] help missing play --resume-save");
        }
        std::cout << "[PASS] [1a] Embedded schemas == repo schemas (" << compared << " files, 0-line diff) & CLI --help parity\n";
    }

    // =========================================================================
    // [1b] `reify new-game` -> Build -> Validate spec/policy/bundle (0 violations) -> Gate PASS
    // =========================================================================
    fs::path validPolicyPath;
    std::string validPolicySha;
    fs::path validBundlePath;
    {
        const fs::path projDir = workRoot / "c05_scaf_game";
        auto ng = runCmd({reifyBin, "new-game", "--name", "c05_scaf_game", "--out", projDir.string()});
        require(ng.rc == 0, "[1b] reify new-game failed: " + ng.out);

        // Single entry-point schema validation on generated game.spec.json & policy.json (0 edits!)
        auto vs = runCmd({reifyBin, "schema", "--validate", (projDir / "game.spec.json").string(),
                          "--schema", "game.spec.schema.json"});
        require(vs.rc == 0, "[1b] new-game game.spec.json failed schema validation: " + vs.out);
        Json vsj = parseFirstJsonObject(vs.out, "[1b] game.spec validate");
        require(vsj.at("valid").asBool() && vsj.at("issues").asArray().empty(),
                "[1b] new-game game.spec.json must have 0 issues");

        auto vp = runCmd({reifyBin, "schema", "--validate", (projDir / "policy.json").string(),
                          "--schema", "policy.schema.json"});
        require(vp.rc == 0, "[1b] new-game policy.json failed schema validation: " + vp.out);
        Json vpj = parseFirstJsonObject(vp.out, "[1b] policy validate");
        require(vpj.at("valid").asBool() && vpj.at("issues").asArray().empty(),
                "[1b] new-game policy.json must have 0 issues");

        // `reify plan --spec` also runs entry-point schema validation on game.spec.json
        auto pl = runCmd({reifyBin, "plan", "--spec", (projDir / "game.spec.json").string()});
        require(pl.rc == 0, "[1b] reify plan failed on new-game spec: " + pl.out);

        // Immediately compile generated src/game_v3.cpp -> build/bin/libc05_scaf_game.so
        const fs::path buildBinDir = projDir / "build" / "bin";
        fs::create_directories(buildBinDir);
        const fs::path builtPlugin = buildBinDir / "libc05_scaf_game.so";
        const std::string coreInc = (repoRoot / "engine" / "modules" / "core" / "include").string();
        const std::string hashCpp = (repoRoot / "engine" / "modules" / "core" / "src" / "core" / "hash.cpp").string();
        auto cc = runCmd({cxxCompiler, "-shared", "-fPIC", "-std=c++23", "-O2",
                          "-I" + coreInc,
                          (projDir / "src" / "game_v3.cpp").string(),
                          hashCpp,
                          "-o", builtPlugin.string()});
        require(cc.rc == 0 && fs::exists(builtPlugin), "[1b] Compiling generated new-game plugin failed: " + cc.out);

        // Run generated verify.py end-to-end against reify CLI
        const fs::path verifyOut = projDir / "verify_out";
        auto vr = runCmd({"python3", (projDir / "verify.py").string(),
                          "--build-dir", (projDir / "build").string(),
                          "--reify-bin", reifyBin,
                          "--out-dir", verifyOut.string(),
                          "--ticks", "60",
                          "--fuzz-ticks", "10000"});
        require(vr.rc == 0, "[1b] new-game verify.py failed: " + vr.out);
        Json vrj = parseFirstJsonObject(vr.out, "[1b] verify.py output");
        require(vrj.at("receipt_written").asBool(), "[1b] verify.py must write receipt");
        require(vrj.at("gate").at("gates").at("G1").asString() == "pass", "[1b] G1 must pass");
        require(vrj.at("gate").at("gates").at("G5").asString() == "pass", "[1b] G5 must pass");
        require(vrj.at("gate").at("checks_run").at("G1").asInt() > 0, "[1b] G1 checks_run must be > 0");
        require(vrj.at("gate").at("checks_run").at("G5").asInt() > 0, "[1b] G5 checks_run must be > 0");

        // Validate generated bundle.json through single entry-point schema validator -> 0 violations!
        const fs::path runDir = fs::path(vrj.at("run_dir").asString());
        validBundlePath = runDir / "bundle" / "bundle.json";
        validPolicyPath = projDir / "policy.json";
        validPolicySha  = sha256File(validPolicyPath);
        auto vb = runCmd({reifyBin, "schema", "--validate", validBundlePath.string(),
                          "--schema", "bundle.schema.json"});
        require(vb.rc == 0, "[1b] new-game bundle.json failed schema validation: " + vb.out);
        Json vbj = parseFirstJsonObject(vb.out, "[1b] bundle validate");
        require(vbj.at("valid").asBool() && vbj.at("issues").asArray().empty(),
                "[1b] new-game bundle.json must have 0 issues");

        std::cout << "[PASS] [1b] new-game build + game.spec/policy/bundle 0-violation validation + verify.py PASS\n";
    }

    // =========================================================================
    // [2] Hostile Schema, Type Mismatch, Zero-Check, Unregistered Gate (`G_NONEXISTENT`) & `"not_run"`
    // =========================================================================
    {
        const fs::path badDir = workRoot / "bad_cases";
        fs::create_directories(badDir);
        const Json basePolicy = Json::parseFile(validPolicyPath.string());

        // 2a. Bogus field in game.spec.json -> SCHEMA_VIOLATION
        {
            Json sp = Json::parseFile((workRoot / "c05_scaf_game" / "game.spec.json").string());
            sp["bogus_field"] = 1;
            const fs::path spPath = badDir / "bogus_spec.json";
            writeTextFile(spPath, sp.dump(2) + "\n");
            auto r = runCmd({reifyBin, "schema", "--validate", spPath.string(), "--schema", "game.spec.schema.json"});
            require(r.rc == 1, "[2a] bogus_field in game.spec must exit 1");
            Json j = parseFirstJsonObject(r.out, "[2a]");
            require(!j.at("valid").asBool() && j.at("error_code").asString() == "SCHEMA_VIOLATION",
                    "[2a] expected SCHEMA_VIOLATION");
        }

        // 2b. Bogus field in policy (top-level & nested inside G1) -> SCHEMA_VIOLATION, 0 pass, all not_run
        for (int variant = 0; variant < 2; ++variant) {
            Json p = basePolicy;
            if (variant == 0) p["bogus_field"] = 1;
            else p["G1"]["bogus_nested"] = 1;
            const fs::path pPath = badDir / ("policy_bogus_" + std::to_string(variant) + ".json");
            writeTextFile(pPath, p.dump(2) + "\n");
            auto r = runCmd({reifyBin, "gate",
                             "--policy", pPath.string(), "--policy-sha", sha256File(pPath),
                             "--bundle", validBundlePath.string(),
                             "--out", (badDir / ("out_bogus_" + std::to_string(variant))).string()});
            require(r.rc == 1, "[2b] bogus policy must exit 1: " + r.out);
            Json j = parseFirstJsonObject(r.out, "[2b]");
            require(j.at("error_code").asString() == "SCHEMA_VIOLATION",
                    "[2b] expected SCHEMA_VIOLATION, got: " + r.out);
            assertZeroPassAllNotRun(j, "[2b]");
        }

        // 2c. Type mismatch in policy (G1.min_ticks = "not_an_int") -> SCHEMA_VIOLATION, 0 pass, all not_run
        {
            Json p = basePolicy;
            p["G1"]["min_ticks"] = "not_an_int";
            const fs::path pPath = badDir / "policy_type_mismatch.json";
            writeTextFile(pPath, p.dump(2) + "\n");
            auto r = runCmd({reifyBin, "gate",
                             "--policy", pPath.string(), "--policy-sha", sha256File(pPath),
                             "--bundle", validBundlePath.string(),
                             "--out", (badDir / "out_type_mismatch").string()});
            require(r.rc == 1, "[2c] type mismatch policy must exit 1: " + r.out);
            Json j = parseFirstJsonObject(r.out, "[2c]");
            require(j.at("error_code").asString() == "SCHEMA_VIOLATION",
                    "[2c] expected SCHEMA_VIOLATION, got: " + r.out);
            assertZeroPassAllNotRun(j, "[2c]");
        }

        // 2d. Empty obligation / zero-check gate -> ZERO_CHECKS_REJECT, 0 pass, all not_run
        {
            // (i) required_l3_cells: [] with require_all_l3_cells: true
            Json p1 = basePolicy;
            p1["G1"].asObject().erase("required_l3_cells_by_game");
            p1["G1"]["required_l3_cells"] = Json::array();
            const fs::path p1Path = badDir / "policy_empty_l3.json";
            writeTextFile(p1Path, p1.dump(2) + "\n");
            auto r1 = runCmd({reifyBin, "gate",
                              "--policy", p1Path.string(), "--policy-sha", sha256File(p1Path),
                              "--bundle", validBundlePath.string(),
                              "--out", (badDir / "out_empty_l3").string()});
            require(r1.rc == 1, "[2d-i] empty required_l3_cells must exit 1");
            Json j1 = parseFirstJsonObject(r1.out, "[2d-i]");
            require(j1.at("error_code").asString() == "ZERO_CHECKS_REJECT",
                    "[2d-i] expected ZERO_CHECKS_REJECT, got: " + r1.out);
            assertZeroPassAllNotRun(j1, "[2d-i]");

            // (ii) capabilities: []
            Json p2 = basePolicy;
            p2["capabilities"] = Json::array();
            const fs::path p2Path = badDir / "policy_empty_caps.json";
            writeTextFile(p2Path, p2.dump(2) + "\n");
            auto r2 = runCmd({reifyBin, "gate",
                              "--policy", p2Path.string(), "--policy-sha", sha256File(p2Path),
                              "--bundle", validBundlePath.string(),
                              "--out", (badDir / "out_empty_caps").string()});
            require(r2.rc == 1, "[2d-ii] empty capabilities must exit 1");
            Json j2 = parseFirstJsonObject(r2.out, "[2d-ii]");
            require(j2.at("error_code").asString() == "ZERO_CHECKS_REJECT",
                    "[2d-ii] expected ZERO_CHECKS_REJECT, got: " + r2.out);
            assertZeroPassAllNotRun(j2, "[2d-ii]");

            // (iii) `--gates G6` when versus_balance is disabled -> 0 active checks -> ZERO_CHECKS_REJECT
            auto r3 = runCmd({reifyBin, "gate",
                              "--policy", validPolicyPath.string(), "--policy-sha", validPolicySha,
                              "--bundle", validBundlePath.string(),
                              "--gates", "G6",
                              "--out", (badDir / "out_zero_active_gates").string()});
            require(r3.rc == 1, "[2d-iii] requesting only disabled gate must exit 1");
            Json j3 = parseFirstJsonObject(r3.out, "[2d-iii]");
            require(j3.at("error_code").asString() == "ZERO_CHECKS_REJECT",
                    "[2d-iii] expected ZERO_CHECKS_REJECT, got: " + r3.out);
            assertZeroPassAllNotRun(j3, "[2d-iii]");
        }

        // 2e. Unregistered gate name (`G_NONEXISTENT`) in BOTH policy AND `--gates` -> UNKNOWN_GATE
        {
            Json p = basePolicy;
            p["G_NONEXISTENT"] = Json::object();
            const fs::path pPath = badDir / "policy_unknown_gate.json";
            writeTextFile(pPath, p.dump(2) + "\n");
            auto r1 = runCmd({reifyBin, "gate",
                              "--policy", pPath.string(), "--policy-sha", sha256File(pPath),
                              "--bundle", validBundlePath.string(),
                              "--out", (badDir / "out_unknown_gate_policy").string()});
            require(r1.rc == 1, "[2e-i] unknown gate in policy must exit 1");
            Json j1 = parseFirstJsonObject(r1.out, "[2e-i]");
            require(j1.at("error_code").asString() == "UNKNOWN_GATE",
                    "[2e-i] expected UNKNOWN_GATE, got: " + r1.out);
            assertZeroPassAllNotRun(j1, "[2e-i]");

            auto r2 = runCmd({reifyBin, "gate",
                              "--policy", validPolicyPath.string(), "--policy-sha", validPolicySha,
                              "--bundle", validBundlePath.string(),
                              "--gates", "G1,G_NONEXISTENT",
                              "--out", (badDir / "out_unknown_gate_cli").string()});
            require(r2.rc == 1, "[2e-ii] unknown gate in --gates must exit 1");
            Json j2 = parseFirstJsonObject(r2.out, "[2e-ii]");
            require(j2.at("error_code").asString() == "UNKNOWN_GATE",
                    "[2e-ii] expected UNKNOWN_GATE, got: " + r2.out);
            assertZeroPassAllNotRun(j2, "[2e-ii]");
        }

        // 2f. Selective `--gates G1`: G1 passes (checks_run > 0), unrequested enabled G5 is "not_run" (checks_run == 0)
        {
            auto r = runCmd({reifyBin, "gate",
                             "--policy", validPolicyPath.string(), "--policy-sha", validPolicySha,
                             "--bundle", validBundlePath.string(),
                             "--gates", "G1",
                             "--out", (badDir / "out_only_g1").string()});
            require(r.rc == 0, "[2f] selective --gates G1 should pass: " + r.out);
            Json j = parseFirstJsonObject(r.out, "[2f]");
            require(j.at("gates").at("G1").asString() == "pass", "[2f] G1 must pass");
            require(j.at("gates").at("G5").asString() == "not_run", "[2f] unrequested G5 must be 'not_run'");
            require(j.at("checks_run").at("G1").asInt() > 0, "[2f] G1 checks_run must be > 0");
            require(j.at("checks_run").at("G5").asInt() == 0, "[2f] G5 checks_run must be 0");
        }

        // 2g. Missing or null candidate `evidence.G1` when policy requires `G1` -> fail-closed reject (no policy bypass!)
        for (int variant = 0; variant < 2; ++variant) {
            const std::string tag = (variant == 0) ? "omitted" : "null";
            const fs::path evBDir = badDir / ("bundle_g1_" + tag);
            fs::copy(validBundlePath.parent_path(), evBDir, fs::copy_options::recursive);
            Json evDoc = Json::parseFile((evBDir / "evidence.json").string());
            if (variant == 0) evDoc.asObject().erase("G1");
            else evDoc["G1"] = Json(nullptr);
            writeTextFile(evBDir / "evidence.json", evDoc.dump(2) + "\n");
            Json bDoc = Json::parseFile((evBDir / "bundle.json").string());
            bDoc["artifacts"]["evidence_json"] = artifactEntry(evBDir, "evidence.json");
            const fs::path bPath = evBDir / "bundle.json";
            writeTextFile(bPath, bDoc.dump(2) + "\n");

            Json pReq = basePolicy;
            pReq["G1"]["min_ticks"] = 999999;
            pReq["G1"].asObject().erase("required_l3_cells_by_game");
            pReq["G1"]["required_l3_cells"] = Json(Json::Array{"absent_required_cell"});
            const fs::path pReqPath = badDir / ("policy_g1_" + tag + ".json");
            writeTextFile(pReqPath, pReq.dump(2) + "\n");

            const fs::path outDir = badDir / ("out_g1_" + tag);
            auto r = runCmd({reifyBin, "gate",
                             "--policy", pReqPath.string(), "--policy-sha", sha256File(pReqPath),
                             "--bundle", bPath.string(),
                             "--out", outDir.string()});
            require(r.rc == 1, "[2g-" + tag + "] missing/null evidence.G1 must exit 1: " + r.out);
            Json j = parseFirstJsonObject(r.out, "[2g-" + tag + "]");
            require(j.at("gates").at("G1").asString() == "reject", "[2g-" + tag + "] G1 must reject");
            require(!j.at("promotion_authorized").asBool(), "[2g-" + tag + "] promotion_authorized must be false");
            require(!j.at("receipt_written").asBool(), "[2g-" + tag + "] receipt_written must be false");
            require(!fs::exists(outDir / "receipt.sha256"), "[2g-" + tag + "] receipt.sha256 must not exist");
            require(j.at("error_code").asString() == "MISSING_CANDIDATE_EVIDENCE",
                    "[2g-" + tag + "] expected MISSING_CANDIDATE_EVIDENCE, got: " + r.out);
            // Verify policy floor & required L3 cell violations were ALSO evaluated despite absent candidate G1
            const Json rep = Json::parseFile((outDir / "report.json").string());
            bool sawMissing = false, sawFloor = false, sawCell = false;
            for (const auto& f : rep.at("failures").asArray()) {
                const std::string rl = f.at("rule").asString();
                if (rl == "g1.missing_candidate_evidence") sawMissing = true;
                if (rl == "fuzz_ticks") sawFloor = true;
                if (rl == "l3_required.absent_required_cell") sawCell = true;
            }
            require(sawMissing && sawFloor && sawCell,
                    "[2g-" + tag + "] expected missing_candidate_evidence + fuzz_ticks + absent_required_cell failures");
        }

        // 2h. `text_ui`-only policy + `--gates G1` with invariant-hook plugin -> plugin activates G1 (no premature ZERO_CHECKS_REJECT)
        {
            Json pUi = Json::object();
            pUi["version"]      = basePolicy.at("version");
            pUi["capabilities"] = Json(Json::Array{"text_ui"});
            pUi["G5"]           = basePolicy.at("G5");
            const fs::path pUiPath = badDir / "policy_ui_only.json";
            writeTextFile(pUiPath, pUi.dump(2) + "\n");
            const fs::path outDir = badDir / "out_ui_only_g1";
            auto r = runCmd({reifyBin, "gate",
                             "--policy", pUiPath.string(), "--policy-sha", sha256File(pUiPath),
                             "--bundle", validBundlePath.string(),
                             "--gates", "G1",
                             "--out", outDir.string()});
            require(r.rc == 0, "[2h] text_ui policy + --gates G1 with invariant plugin must exit 0: " + r.out);
            Json j = parseFirstJsonObject(r.out, "[2h]");
            require(j.at("gates").at("G1").asString() == "pass", "[2h] G1 must pass");
            require(j.at("gates").at("G5").asString() == "not_run", "[2h] G5 must be not_run");
            require(j.at("partial_gate_run").asBool(), "[2h] partial_gate_run must be true");
            require(!j.at("promotion_authorized").asBool(), "[2h] promotion_authorized must be false");
            require(!j.at("receipt_written").asBool(), "[2h] receipt_written must be false");
            require(!fs::exists(outDir / "receipt.sha256"), "[2h] receipt.sha256 must not exist");
        }

        std::cout << "[PASS] [2] Bogus fields, type mismatch, zero-check, UNKNOWN_GATE, evidence omission & plugin-G1 verified\n";
    }

    // =========================================================================
    // [3] `game_id` Boundary Length SSOT = 23 Bytes (`abi_v3.h` == Schemas == CLI == Scaffolder)
    // =========================================================================
    {
        const fs::path gidDir = workRoot / "game_id_ssot";
        fs::create_directories(gidDir);

        // Verify schema JSON files literally encode maxLength == 23
        const Json specSchema = Json::parseFile((repoRoot / "engine/modules/verify/schemas/game.spec.schema.json").string());
        const Json bndlSchema = Json::parseFile((repoRoot / "engine/modules/verify/schemas/bundle.schema.json").string());
        require(specSchema.at("properties").at("game_id").at("maxLength").asInt() == 23,
                "[3] game.spec.schema.json game_id.maxLength must be 23");
        require(bndlSchema.at("properties").at("game_id").at("maxLength").asInt() == 23,
                "[3] bundle.schema.json game_id.maxLength must be 23");

        const std::string id23 = "g_123456789012345678901";  // 23 bytes
        const std::string id24 = "g_1234567890123456789012"; // 24 bytes
        require(id23.size() == 23u && id24.size() == 24u, "[3] id length sanity");

        // Scaffolder: 23 passes, 24 rejected
        auto ng23 = runCmd({reifyBin, "new-game", "--name", id23, "--out", (gidDir / "p23").string()});
        require(ng23.rc == 0, "[3] new-game with 23-byte game_id must pass: " + ng23.out);
        auto ng24 = runCmd({reifyBin, "new-game", "--name", id24, "--out", (gidDir / "p24").string()});
        require(ng24.rc != 0, "[3] new-game with 24-byte game_id must be rejected");

        // Single entry-point validator on game.spec.json: 23 passes, 24 rejected
        auto vs23 = runCmd({reifyBin, "schema", "--validate", (gidDir / "p23" / "game.spec.json").string(),
                            "--schema", "game.spec.schema.json"});
        require(vs23.rc == 0, "[3] 23-byte game_id spec must pass schema validation");
        Json sp24 = Json::parseFile((gidDir / "p23" / "game.spec.json").string());
        sp24["game_id"] = id24;
        const fs::path sp24Path = gidDir / "spec24.json";
        writeTextFile(sp24Path, sp24.dump(2) + "\n");
        auto vs24 = runCmd({reifyBin, "schema", "--validate", sp24Path.string(), "--schema", "game.spec.schema.json"});
        require(vs24.rc == 1, "[3] 24-byte game_id spec must fail schema validation");

        // Single entry-point validator & `reify gate` on bundle.json: 23 passes schema, 24 rejected
        Json b23 = Json::parseFile(validBundlePath.string());
        b23["game_id"] = id23;
        const fs::path b23Path = gidDir / "bundle23.json";
        writeTextFile(b23Path, b23.dump(2) + "\n");
        auto vb23 = runCmd({reifyBin, "schema", "--validate", b23Path.string(), "--schema", "bundle.schema.json"});
        require(vb23.rc == 0, "[3] 23-byte game_id bundle must pass schema validation");

        Json b24 = b23;
        b24["game_id"] = id24;
        const fs::path b24Path = gidDir / "bundle24.json";
        writeTextFile(b24Path, b24.dump(2) + "\n");
        auto vb24 = runCmd({reifyBin, "schema", "--validate", b24Path.string(), "--schema", "bundle.schema.json"});
        require(vb24.rc == 1, "[3] 24-byte game_id bundle must fail schema validation");

        auto g24 = runCmd({reifyBin, "gate",
                           "--policy", validPolicyPath.string(), "--policy-sha", validPolicySha,
                           "--bundle", b24Path.string(),
                           "--out", (gidDir / "out_b24").string()});
        require(g24.rc == 1, "[3] gate must reject 24-byte game_id bundle");
        Json g24j = parseFirstJsonObject(g24.out, "[3] gate b24");
        require(g24j.at("error_code").asString() == "SCHEMA_VIOLATION", "[3] expected SCHEMA_VIOLATION on 24-byte game_id");
        assertZeroPassAllNotRun(g24j, "[3] gate b24");

        std::cout << "[PASS] [3] game_id SSOT=23 bytes verified across abi_v3.h, schemas, scaffolder, validator & gate\n";
    }

    // =========================================================================
    // [4] Genre-Neutral Non-Combat Resource Deduction (damage > 0, 0 Audio Events) + No Fake 0.85/1.15 Stub
    // =========================================================================
    {
        const fs::path ncDir = workRoot / "noncombat_gate";
        const fs::path bDir  = ncDir / "bundle";
        fs::create_directories(bDir);

        const fs::path tapePath = bDir / "input.aei3";
        const fs::path wavPath  = bDir / "audio.wav";
        const fs::path prePath  = bDir / "audio.f32";
        const uint32_t kTicks   = 60u;

        auto bot = runCmd({reifyBin, "run", "--game", gameNonComSo, "--mode", "bot",
                           "--seed", "20261228", "--ticks", std::to_string(kTicks),
                           "--record", tapePath.string(),
                           "--write-wav", wavPath.string(),
                           "--write-prewrite", prePath.string(),
                           "--out", (ncDir / "bot_out").string()});
        require(bot.rc == 0, "[4] non-combat bot run failed: " + bot.out);
        Json botj = parseFirstJsonObject(bot.out, "[4] non-combat bot");
        require(botj.at("contacts").asInt() == static_cast<int64_t>(kTicks), "[4] expected positive non-combat deductions");
        require(botj.at("audio_events").asInt() == 0, "[4] expected 0 audio events");
        require(botj.at("contact_without_sound").asInt() == 0,
                "[4] non-combat deduction without audio MUST NOT increment contact_without_sound");

        auto rep = runCmd({reifyBin, "run", "--game", gameNonComSo, "--mode", "replay",
                           "--input", tapePath.string(),
                           "--out", (ncDir / "rep_out").string()});
        require(rep.rc == 0, "[4] non-combat replay failed: " + rep.out);
        Json repj = parseFirstJsonObject(rep.out, "[4] non-combat replay");
        require(repj.at("state_chain_sha256").asString() == botj.at("state_chain_sha256").asString(),
                "[4] bot vs replay state chain mismatch");
        require(repj.at("contact_without_sound").asInt() == 0,
                "[4] replay contact_without_sound must be 0");

        auto fz = runCmd({reifyBin, "fuzz", "--game", gameNonComSo,
                          "--seed", "20261228", "--ticks", "1000", "--require-l3",
                          "--out", (ncDir / "fuzz_out").string()});
        require(fz.rc == 0, "[4] non-combat fuzz failed: " + fz.out);
        Json fzj = parseFirstJsonObject(fz.out, "[4] non-combat fuzz");

        fs::copy_file(gameNonComSo, bDir / "plugin.so", fs::copy_options::overwrite_existing);
        writeWatertightCubeAemesh(bDir / "mesh.aemesh");
        writeNonDegeneratePng(bDir / "frame_actual.png", 64u, 64u);
        fs::copy_file(bDir / "frame_actual.png", bDir / "frame_ref.png", fs::copy_options::overwrite_existing);
        fs::copy_file(bDir / "frame_actual.png", bDir / "frame_repeat.png", fs::copy_options::overwrite_existing);

        Json ev = Json::object();
        ev["run_id"] = "c05-noncombat-run";
        {
            Json e1 = Json::object();
            e1["fuzz_ticks"]          = fzj.at("ticks_executed");
            e1["violations_total"]    = 0;
            e1["snapshot_checks"]     = fzj.at("snapshot_checks");
            e1["snapshot_mismatches"] = fzj.at("snapshot_mismatches");
            e1["live_equals_replay"]  = true;
            e1["state_chain_sha256"]  = botj.at("state_chain_sha256");
            e1["l3_event_mask"]       = botj.at("l3_event_mask");
            e1["l3_coverage"]         = fzj.at("l3_matrix").at("hits");
            ev["G1"] = e1;
        }
        {
            Json e2 = Json::object();
            e2["max_penetration_mm"] = 0.0;
            e2["min_area_ratio"]     = 1.0;
            e2["max_area_ratio"]     = 1.0;
            e2["worst_pose"]         = "rest";
            ev["G2"] = e2;
        }
        {
            Json e3 = Json::object();
            e3["contact_sample_offset_max"] = 0;
            e3["contact_without_sound"]     = 0;
            ev["G3"] = e3;
        }
        {
            Json e4 = Json::object();
            e4["nan_pixels"]              = 0;
            e4["inf_pixels"]              = 0;
            e4["repeat_frame_mismatches"] = 0;
            ev["G4"] = e4;
        }
        {
            Json e5 = Json::object();
            e5["hud_overlap_pairs"]     = botj.at("hud_overlap_pairs");
            e5["hud_out_of_safe_area"]  = botj.at("hud_out_of_safe_area");
            e5["hud_min_wcag_contrast"] = botj.at("hud_min_wcag_contrast");
            ev["G5"] = e5;
        }
        writeTextFile(bDir / "evidence.json", ev.dump(2) + "\n");

        Json arts = Json::object();
        arts["evidence_json"]  = artifactEntry(bDir, "evidence.json");
        arts["input_tape"]     = artifactEntry(bDir, "input.aei3");
        arts["plugin_so"]      = artifactEntry(bDir, "plugin.so");
        arts["mesh_aemesh"]    = artifactEntry(bDir, "mesh.aemesh");
        arts["frame_actual"]   = artifactEntry(bDir, "frame_actual.png");
        arts["frame_ref"]      = artifactEntry(bDir, "frame_ref.png");
        arts["frame_repeat"]   = artifactEntry(bDir, "frame_repeat.png");
        arts["audio_wav"]      = artifactEntry(bDir, "audio.wav");
        arts["audio_prewrite"] = artifactEntry(bDir, "audio.f32");

        Json bndl = Json::object();
        bndl["version"]           = "ae.bundle/3";
        bndl["game_id"]           = "c05_noncombat";
        bndl["run_id"]            = "c05-noncombat-run";
        bndl["abi_version"]       = 3;
        bndl["abi_layout_hash"]   = hexU64(ae_abi_v3_compute_layout_hash());
        bndl["plugin_sha256"]     = arts.at("plugin_so").at("sha256");
        bndl["input_tape_sha256"] = arts.at("input_tape").at("sha256");
        bndl["tick_count"]        = static_cast<int64_t>(kTicks);
        bndl["sample_rate"]       = 48000;
        bndl["audio_frames"]      = static_cast<int64_t>(kTicks * 800u);
        bndl["artifacts"]         = arts;
        const fs::path bndlPath   = bDir / "bundle.json";
        writeTextFile(bndlPath, bndl.dump(2) + "\n");

        // Tight G2 area ratio [0.95, 1.05] would have FAILED if fake 0.85/1.15 stub still existed!
        // Audio capability enabled on a non-combat plugin with damage>0 and 0 audio events would have FAILED G3 before C05!
        Json pol = Json::object();
        pol["version"]      = "ae.policy/2";
        pol["capabilities"] = Json(Json::Array{"custom_invariants", "text_ui", "audio", "3d_scene"});
        {
            Json g1 = Json::object();
            g1["min_ticks"]              = 1000;
            g1["independent_fuzz_ticks"] = 1000;
            g1["require_all_l3_cells"]   = true;
            g1["required_l3_cells"]      = Json(Json::Array{"ledger_tick"});
            pol["G1"] = g1;
        }
        {
            Json g2 = Json::object();
            g2["min_triangles"]      = 12;
            g2["max_penetration_mm"] = 1.0;
            g2["min_area_ratio"]     = 0.95;
            g2["max_area_ratio"]     = 1.05;
            pol["G2"] = g2;
        }
        {
            Json g3 = Json::object();
            g3["max_sample_offset"] = 0;
            pol["G3"] = g3;
        }
        {
            Json g4 = Json::object();
            g4["max_rgb_mae8"]            = 0.5;
            g4["pinned_ref_frame_sha256"] = arts.at("frame_ref").at("sha256");
            pol["G4"] = g4;
        }
        {
            Json g5 = Json::object();
            g5["lufs_min"]          = -36.0;
            g5["lufs_max"]          = -10.0;
            g5["max_dbtp"]          = -1.5;
            g5["max_abs_dc"]        = 0.001;
            g5["min_wcag_contrast"] = 4.5;
            pol["G5"] = g5;
        }
        const fs::path polPath = ncDir / "policy.json";
        writeTextFile(polPath, pol.dump(2) + "\n");

        auto gr = runCmd({reifyBin, "gate",
                          "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                          "--bundle", bndlPath.string(),
                          "--out", (ncDir / "gate_out").string(),
                          "--timeout-ms", "30000"});
        require(gr.rc == 0, "[4] Non-combat + tight G2 gate must PASS: " + gr.out);
        Json gj = parseFirstJsonObject(gr.out, "[4] gate");
        require(gj.at("gates").at("G1").asString() == "pass", "[4] G1 must pass");
        require(gj.at("gates").at("G2").asString() == "pass", "[4] G2 tight [0.95,1.05] must pass without fake 0.85/1.15");
        require(gj.at("gates").at("G3").asString() == "pass", "[4] G3 must pass for non-combat 0-audio deductions");
        require(gj.at("gates").at("G4").asString() == "pass", "[4] G4 must pass");
        require(gj.at("gates").at("G5").asString() == "pass", "[4] G5 must pass");
        require(gj.at("receipt_written").asBool(), "[4] receipt must be written");

        // [4b] Architectural closure regressions (64-bit G4 no-wrap, strict evidence fields, root run_id,
        //      iteration ceilings, capability policy schema-runtime parity, audio-only vs text_ui-only G5).
        {
            const fs::path regDir = ncDir / "reg_closure";
            fs::create_directories(regDir);

            auto writeMutatedBundle = [&](const std::string& tag, const Json& newEv,
                                          bool corruptRepeatFrame = false) -> fs::path {
                const fs::path mb = regDir / ("b_" + tag);
                fs::copy(bDir, mb, fs::copy_options::recursive);
                writeTextFile(mb / "evidence.json", newEv.dump(2) + "\n");
                if (corruptRepeatFrame) {
                    const fs::path alt = mb / "frame_repeat.png";
                    std::vector<uint8_t> rgb(64u * 64u * 3u, 0u);
                    for (uint32_t y = 0; y < 64u; ++y) {
                        for (uint32_t x = 0; x < 64u; ++x) {
                            const size_t idx = (static_cast<size_t>(y) * 64u + x) * 3u;
                            rgb[idx + 0u] = static_cast<uint8_t>(((x * 7u + y * 13u) ^ 0x5Au) & 0xFFu);
                            rgb[idx + 1u] = static_cast<uint8_t>(((x * 11u + y * 5u) ^ 0xA5u) & 0xFFu);
                            rgb[idx + 2u] = static_cast<uint8_t>(((x * 3u + y * 17u) ^ 0x3Cu) & 0xFFu);
                        }
                    }
                    writePngRgb24(alt.string(), 64u, 64u, rgb.data());
                }
                Json bm = Json::parseFile((mb / "bundle.json").string());
                bm["artifacts"]["evidence_json"] = artifactEntry(mb, "evidence.json");
                if (corruptRepeatFrame) {
                    bm["artifacts"]["frame_repeat"] = artifactEntry(mb, "frame_repeat.png");
                }
                const fs::path bmp = mb / "bundle.json";
                writeTextFile(bmp, bm.dump(2) + "\n");
                return bmp;
            };

            // (i) 64-bit G4 wrap-around (2^32 on nan_pixels and 2^32-1 + 1 on repeat_frame_mismatches) -> REJECT
            {
                Json evWrap = ev;
                evWrap["G4"]["nan_pixels"] = static_cast<int64_t>(4294967296LL);
                const fs::path bp = writeMutatedBundle("g4_nan_2p32", evWrap);
                auto r = runCmd({reifyBin, "gate",
                                 "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                                 "--bundle", bp.string(), "--out", (regDir / "out_g4_nan").string()});
                require(r.rc == 1, "[4b-i] G4 nan_pixels=2^32 must exit 1: " + r.out);
                Json rj = parseFirstJsonObject(r.out, "[4b-i]");
                require(rj.at("gates").at("G4").asString() == "reject", "[4b-i] G4 must reject");
                require(!rj.at("receipt_written").asBool(), "[4b-i] no receipt");
            }
            {
                Json evWrap = ev;
                evWrap["G4"]["repeat_frame_mismatches"] = static_cast<int64_t>(4294967295LL);
                const fs::path bp = writeMutatedBundle("g4_rep_2p32m1", evWrap, true);
                auto r = runCmd({reifyBin, "gate",
                                 "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                                 "--bundle", bp.string(), "--out", (regDir / "out_g4_rep").string()});
                require(r.rc == 1, "[4b-i2] G4 repeat_frame_mismatches=2^32-1 + indep=1 must exit 1: " + r.out);
                Json rj = parseFirstJsonObject(r.out, "[4b-i2]");
                require(rj.at("gates").at("G4").asString() == "reject", "[4b-i2] G4 must reject");
                require(!rj.at("receipt_written").asBool(), "[4b-i2] no receipt");
            }

            // (ii) Omitted l3_event_mask (no silent fallback) & empty G2/G4/G5 & no-G3-block-or-evidence -> REJECT
            {
                Json evNoMask = ev;
                evNoMask["G1"].asObject().erase("l3_event_mask");
                const fs::path bp = writeMutatedBundle("g1_no_mask", evNoMask);
                auto r = runCmd({reifyBin, "gate",
                                 "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                                 "--bundle", bp.string(), "--out", (regDir / "out_no_mask").string()});
                require(r.rc == 1, "[4b-ii] omitted l3_event_mask must exit 1: " + r.out);
            }
            for (const char* gname : {"G2", "G4", "G5"}) {
                Json evEmpty = ev;
                evEmpty[gname] = Json::object();
                const fs::path bp = writeMutatedBundle(std::string("empty_") + gname, evEmpty);
                auto r = runCmd({reifyBin, "gate",
                                 "--policy", polPath.string(), "--policy-sha", sha256File(polPath),
                                 "--bundle", bp.string(), "--out", (regDir / (std::string("out_empty_") + gname)).string()});
                require(r.rc == 1, std::string("[4b-ii] empty ") + gname + " must exit 1: " + r.out);
                Json rj = parseFirstJsonObject(r.out, std::string("[4b-ii-") + gname + "]");
                require(rj.at("gates").at(gname).asString() == "reject", std::string("[4b-ii] ") + gname + " must reject");
            }
            {
                Json polNoG3 = pol;
                polNoG3.asObject().erase("G3");
                const fs::path pNoG3 = regDir / "pol_no_g3.json";
                writeTextFile(pNoG3, polNoG3.dump(2) + "\n");
                Json evNoG3 = ev;
                evNoG3.asObject().erase("G3");
                const fs::path bp = writeMutatedBundle("no_g3_ev", evNoG3);
                auto r = runCmd({reifyBin, "gate",
                                 "--policy", pNoG3.string(), "--policy-sha", sha256File(pNoG3),
                                 "--bundle", bp.string(), "--out", (regDir / "out_no_g3").string()});
                require(r.rc == 1, "[4b-ii] missing G3 evidence with audio capability must exit 1: " + r.out);
            }

            // (iii) Unconditional root evidence object & run_id match even on text_ui-only policy
            {
                Json pUiOnly = Json::object();
                pUiOnly["version"]      = "ae.policy/2";
                pUiOnly["capabilities"] = Json(Json::Array{"text_ui"});
                Json g5u = Json::object();
                g5u["min_wcag_contrast"] = 4.5;
                pUiOnly["G5"] = g5u;
                const fs::path pUiPath = regDir / "pol_ui_only.json";
                writeTextFile(pUiPath, pUiOnly.dump(2) + "\n");

                const fs::path bpNull = writeMutatedBundle("ev_null", Json(nullptr));
                auto rNull = runCmd({reifyBin, "gate",
                                     "--policy", pUiPath.string(), "--policy-sha", sha256File(pUiPath),
                                     "--bundle", bpNull.string(), "--out", (regDir / "out_ev_null").string()});
                require(rNull.rc == 1, "[4b-iii] evidence=null on text_ui policy must exit 1: " + rNull.out);

                Json evBadId = ev;
                evBadId["run_id"] = "wrong-run-id";
                const fs::path bpBadId = writeMutatedBundle("ev_wrong_id", evBadId);
                auto rId = runCmd({reifyBin, "gate",
                                   "--policy", pUiPath.string(), "--policy-sha", sha256File(pUiPath),
                                   "--bundle", bpBadId.string(), "--out", (regDir / "out_ev_wrong_id").string()});
                require(rId.rc == 1, "[4b-iii] mismatched run_id on text_ui policy must exit 1: " + rId.out);
            }

            // (iv) Iteration ceilings + capability-required policy blocks + audio-only without min_wcag_contrast
            {
                Json pWrap = pol;
                pWrap["G1"]["min_ticks"] = static_cast<int64_t>(4294967297LL);
                const fs::path pWrapPath = regDir / "pol_g1_ceil.json";
                writeTextFile(pWrapPath, pWrap.dump(2) + "\n");
                auto rs = runCmd({reifyBin, "schema", "--validate", pWrapPath.string(), "--schema", "policy"});
                require(rs.rc == 1, "[4b-iv] schema must reject G1.min_ticks > 1e8");
                auto rg = runCmd({reifyBin, "gate",
                                  "--policy", pWrapPath.string(), "--policy-sha", sha256File(pWrapPath),
                                  "--bundle", bndlPath.string(), "--out", (regDir / "out_g1_ceil").string()});
                require(rg.rc == 1, "[4b-iv] gate must reject G1.min_ticks > 1e8 with rc=1");
                require(parseFirstJsonObject(rg.out, "[4b-iv]").at("error_code").asString() == "SCHEMA_VIOLATION",
                        "[4b-iv] expected SCHEMA_VIOLATION");
            }
            {
                Json pNoG2 = pol;
                pNoG2.asObject().erase("G2");
                const fs::path pNoG2Path = regDir / "pol_no_g2.json";
                writeTextFile(pNoG2Path, pNoG2.dump(2) + "\n");
                auto rs = runCmd({reifyBin, "schema", "--validate", pNoG2Path.string(), "--schema", "policy"});
                require(rs.rc == 1, "[4b-iv] schema must reject 3d_scene policy without G2");
                auto rg = runCmd({reifyBin, "gate",
                                  "--policy", pNoG2Path.string(), "--policy-sha", sha256File(pNoG2Path),
                                  "--bundle", bndlPath.string(), "--out", (regDir / "out_no_g2").string()});
                require(rg.rc == 1, "[4b-iv] gate must reject missing G2 with rc=1 (never exit 2): " + rg.out);
                require(parseFirstJsonObject(rg.out, "[4b-iv-g2]").at("error_code").asString() == "SCHEMA_VIOLATION",
                        "[4b-iv] expected SCHEMA_VIOLATION for missing G2");
            }
            {
                Json pAudOnly = Json::object();
                pAudOnly["version"]      = "ae.policy/2";
                pAudOnly["capabilities"] = Json(Json::Array{"audio"});
                pAudOnly["G3"]           = pol.at("G3");
                Json g5a = pol.at("G5");
                g5a.asObject().erase("min_wcag_contrast");
                pAudOnly["G5"] = g5a;
                const fs::path pAudPath = regDir / "pol_audio_no_wcag.json";
                writeTextFile(pAudPath, pAudOnly.dump(2) + "\n");
                auto rs = runCmd({reifyBin, "schema", "--validate", pAudPath.string(), "--schema", "policy"});
                require(rs.rc == 0, "[4b-iv] schema must accept audio-only policy without min_wcag_contrast: " + rs.out);
                auto rg = runCmd({reifyBin, "gate",
                                  "--policy", pAudPath.string(), "--policy-sha", sha256File(pAudPath),
                                  "--bundle", bndlPath.string(), "--out", (regDir / "out_audio_no_wcag").string()});
                require(rg.rc == 0, "[4b-iv] gate must accept audio-only policy without min_wcag_contrast: " + rg.out);
                Json rj = parseFirstJsonObject(rg.out, "[4b-iv-aud]");
                require(rj.at("gates").at("G5").asString() == "pass", "[4b-iv] G5 must pass");
                require(rj.at("receipt_written").asBool(), "[4b-iv] receipt must be written");
            }
            {
                Json pUiEmpty = Json::object();
                pUiEmpty["version"]      = "ae.policy/2";
                pUiEmpty["capabilities"] = Json(Json::Array{"text_ui"});
                pUiEmpty["G5"]           = Json::object();
                const fs::path pUiEPath = regDir / "pol_ui_no_wcag.json";
                writeTextFile(pUiEPath, pUiEmpty.dump(2) + "\n");
                auto rs = runCmd({reifyBin, "schema", "--validate", pUiEPath.string(), "--schema", "policy"});
                require(rs.rc == 1, "[4b-iv] schema must reject text_ui policy with empty G5");
                auto rg = runCmd({reifyBin, "gate",
                                  "--policy", pUiEPath.string(), "--policy-sha", sha256File(pUiEPath),
                                  "--bundle", bndlPath.string(), "--out", (regDir / "out_ui_no_wcag").string()});
                require(rg.rc == 1, "[4b-iv] gate must reject text_ui policy with empty G5 (rc=1, never exit 2)");
                require(parseFirstJsonObject(rg.out, "[4b-iv-ui]").at("error_code").asString() == "SCHEMA_VIOLATION",
                        "[4b-iv] expected SCHEMA_VIOLATION for text_ui empty G5");
            }
        }

        std::cout << "[PASS] [4] Non-combat 0-audio G3 PASS, tight G2 PASS & C25 closure regressions PASS\n";
    }

    // =========================================================================
    // [5] 10,000-Tick LSS2 Save + 120-Tick WAL Tail Recovery (0-Bit Match) & Atomic 0-Byte Rejection
    // =========================================================================
    {
        const fs::path walDir = workRoot / "save_wal";
        fs::create_directories(walDir);

        auto plugin = ae::session::PluginV3::load(gameFullSo);
        const uint64_t kSeed       = 20261228ULL;
        const uint64_t kBaseTicks  = 10000ULL;
        const uint64_t kWalTicks   = 120ULL;
        const uint64_t kTotalTicks = kBaseTicks + kWalTicks;
        const AeHostSpeedV3 kSpeed = ae_host_speed_v3_make(1u, 1u);

        auto makeEventForTick = [](uint64_t t) -> AeInputEventV3 {
            AeInputEventV3 ev{};
            ev.tick       = t;
            ev.command_id = t + 1u;
            ev.source     = 1u;
            // Deterministic varied actions across 10,120 ticks
            const uint64_t mod = t % 17u;
            if (mod == 0u)      { ev.action = 1u; ev.v[0] = 1; }
            else if (mod == 5u) { ev.action = 2u; ev.v[0] = -1; }
            else if (mod == 9u) { ev.action = 3u; ev.v[1] = 2; }
            else if (mod == 13u){ ev.action = 5u; ev.v[0] = 1; ev.v[1] = 1; }
            else                { ev.action = 0u; }
            return ev;
        };

        // 5a. Continuous 0 -> 10,120 baseline run
        ae::session::StepperV3 contStepper(plugin, kSeed);
        Sha256 tailStateChain;
        Sha256 tailCmdChain;
        Sha256 tailAudioChain;
        Sha256 tailPcmChain;
        std::vector<AeCommandResultV3> contTailCmds;
        std::vector<std::vector<AeAudioEventV3>> contTailAudio;
        for (uint64_t t = 0u; t < kTotalTicks; ++t) {
            std::vector<AeInputEventV3> evs;
            AeInputEventV3 ev = makeEventForTick(t);
            if (ev.action != 0u) evs.push_back(ev);
            contStepper.begin(evs, {}, kSpeed);
            auto cs = contStepper.commit();
            if (t >= kBaseTicks) {
                tailStateChain.update(&cs.summary, sizeof(cs.summary));
                for (const auto& r : cs.commandResults) {
                    tailCmdChain.update(&r, sizeof(r));
                    contTailCmds.push_back(r);
                }
                if (!cs.audioEvents.empty()) {
                    tailAudioChain.update(cs.audioEvents.data(), cs.audioEvents.size() * sizeof(AeAudioEventV3));
                }
                if (!cs.audioPcm.empty()) {
                    tailPcmChain.update(cs.audioPcm.data(), cs.audioPcm.size() * sizeof(float));
                }
                contTailAudio.push_back(cs.audioEvents);
            }
        }
        const uint64_t contFinalTick = contStepper.lastCommitted().tick;
        const uint64_t contFinalHash = contStepper.lastCommitted().state_hash_64;
        require(contFinalTick == kTotalTicks, "[5a] Continuous run must end at tick 10120");
        const std::string contTailStateHex = Sha256::toHex(tailStateChain.finalBytes().data());
        const std::string contTailCmdHex   = Sha256::toHex(tailCmdChain.finalBytes().data());
        const std::string contTailAudioHex = Sha256::toHex(tailAudioChain.finalBytes().data());
        const std::string contTailPcmHex   = Sha256::toHex(tailPcmChain.finalBytes().data());

        // 5b. Split run: 0 -> 10,000 save LSS2 + 120-tick WAL (.aei3 in both absolute & relative tick modes)
        ae::session::StepperV3 baseStepper(plugin, kSeed);
        for (uint64_t t = 0u; t < kBaseTicks; ++t) {
            std::vector<AeInputEventV3> evs;
            AeInputEventV3 ev = makeEventForTick(t);
            if (ev.action != 0u) evs.push_back(ev);
            baseStepper.begin(evs, {}, kSpeed);
            (void)baseStepper.commit();
        }
        const fs::path save10kPath = walDir / "save_10000.lss2";
        const ae::session::SaveV3 save10k = baseStepper.save();
        require(save10k.tick == kBaseTicks, "[5b] Baseline save tick must be 10000");
        save10k.write(save10kPath.string());

        auto makeWalTape = [&](bool relativeTicks) -> ae::session::TapeV3 {
            ae::session::TapeV3 tape{};
            std::memcpy(tape.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
            tape.header.version           = AE_INPUT_TAPE_V3_VERSION;
            tape.header.tick_hz           = plugin->tickHz();
            tape.header.seed              = kSeed;
            tape.header.layout_hash       = ae_abi_v3_compute_layout_hash();
            tape.header.config_xxh3_64    = baseStepper.configHash();
            tape.header.data_pack_xxh3_64 = baseStepper.dataPackHash();
            tape.header.tick_count        = static_cast<uint32_t>(relativeTicks ? kWalTicks : kTotalTicks);
            tape.header.speed_num         = kSpeed.speed_num;
            tape.header.speed_den         = kSpeed.speed_den;
            std::snprintf(tape.header.game_id, sizeof(tape.header.game_id), "%.*s",
                          static_cast<int>(sizeof(tape.header.game_id) - 1), plugin->spec().game_id);
            for (uint64_t dt = 0u; dt < kWalTicks; ++dt) {
                AeInputEventV3 ev = makeEventForTick(kBaseTicks + dt);
                if (ev.action != 0u) {
                    ev.tick = relativeTicks ? dt : (kBaseTicks + dt);
                    tape.events.push_back(ev);
                }
            }
            tape.header.event_count   = static_cast<uint32_t>(tape.events.size());
            tape.header.payload_bytes = 0u;
            return tape;
        };

        const fs::path walAbsPath = walDir / "wal_abs.aei3";
        const fs::path walRelPath = walDir / "wal_rel.aei3";
        makeWalTape(false).write(walAbsPath.string());
        makeWalTape(true).write(walRelPath.string());

        // 5c. Restore + WAL replay (both Absolute & Relative modes) -> 0-bit match with continuous 10,120!
        for (const auto& [label, wpath] : std::vector<std::pair<std::string, fs::path>>{
                 {"abs", walAbsPath}, {"rel", walRelPath}}) {
            ae::session::SaveWalReplayOptions ropts{};
            ropts.capture_observables = true;
            const auto res = ae::session::replaySaveWithWalFilesV3(
                plugin, save10kPath.string(), wpath.string(), {}, {}, ropts, nullptr);
            require(res.ok, "[5c-" + label + "] replaySaveWithWalFilesV3 failed: " + res.error_code + ": " + res.message);
            require(res.base_tick == kBaseTicks, "[5c-" + label + "] base_tick must be 10000");
            require(res.replayed_ticks == kWalTicks, "[5c-" + label + "] replayed_ticks must be 120");
            require(res.final_tick == contFinalTick, "[5c-" + label + "] final_tick must be 10120");
            require(res.final_state_hash == contFinalHash,
                    "[5c-" + label + "] 0-BIT MISMATCH: final_state_hash != continuous 10120 run");
            require(res.state_chain_sha256 == contTailStateHex,
                    "[5c-" + label + "] 0-BIT MISMATCH: state_chain_sha256");
            require(res.command_results_sha256 == contTailCmdHex,
                    "[5c-" + label + "] 0-BIT MISMATCH: command_results_sha256");
            require(res.audio_events_sha256 == contTailAudioHex,
                    "[5c-" + label + "] 0-BIT MISMATCH: audio_events_sha256");
            require(res.reference_pcm_sha256 == contTailPcmHex,
                    "[5c-" + label + "] 0-BIT MISMATCH: reference_pcm_sha256");
            require(res.command_results.size() == contTailCmds.size(),
                    "[5c-" + label + "] command_results count mismatch");
            for (size_t i = 0; i < contTailCmds.size(); ++i) {
                require(std::memcmp(&res.command_results[i], &contTailCmds[i], sizeof(AeCommandResultV3)) == 0,
                        "[5c-" + label + "] command_results element mismatch at " + std::to_string(i));
            }
            require(res.audio_events_per_tick.size() == contTailAudio.size(),
                    "[5c-" + label + "] audio_events_per_tick size mismatch");
            for (size_t t = 0; t < contTailAudio.size(); ++t) {
                require(res.audio_events_per_tick[t].size() == contTailAudio[t].size(),
                        "[5c-" + label + "] audio events count mismatch at tick " + std::to_string(t));
                if (!contTailAudio[t].empty()) {
                    require(std::memcmp(res.audio_events_per_tick[t].data(), contTailAudio[t].data(),
                                        contTailAudio[t].size() * sizeof(AeAudioEventV3)) == 0,
                            "[5c-" + label + "] audio events byte mismatch at tick " + std::to_string(t));
                }
            }
        }

        // Also test CLI `reify play --headless-window --resume-save ... --replay ...`
        {
            auto pr = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window",
                              "--resume-save", save10kPath.string(),
                              "--replay", walAbsPath.string()});
            require(pr.rc == 0, "[5c-cli] reify play --resume-save --replay failed: " + pr.out);
            Json pj = parseFirstJsonObject(pr.out, "[5c-cli]");
            require(pj.at("mode").asString() == "save_wal_replay", "[5c-cli] mode must be save_wal_replay");
            require(pj.at("base_tick").asU64() == kBaseTicks, "[5c-cli] base_tick must be 10000");
            require(pj.at("replayed_ticks").asU64() == kWalTicks, "[5c-cli] replayed_ticks must be 120");
            require(pj.at("final_tick").asU64() == contFinalTick, "[5c-cli] final_tick must be 10120");
            require(pj.at("final_state_hash_64").asString() == hexU64(contFinalHash),
                    "[5c-cli] final_state_hash_64 must 0-bit match continuous run");
            require(pj.at("state_chain_sha256").asString() == contTailStateHex,
                    "[5c-cli] state_chain_sha256 mismatch");
        }

        // 5d. Atomic 0-byte live state mutation check under 6 hostile save/WAL attacks
        {
            ae::session::StepperV3 liveStepper(plugin, kSeed);
            for (uint64_t t = 0u; t < 50u; ++t) {
                std::vector<AeInputEventV3> evs;
                AeInputEventV3 ev = makeEventForTick(t);
                if (ev.action != 0u) evs.push_back(ev);
                liveStepper.begin(evs, {}, kSpeed);
                (void)liveStepper.commit();
            }

            const size_t sb = liveStepper.stateBytes();
            std::vector<uint8_t> snapBase(sb), snapPrev(sb), snapLive(sb);
            std::memcpy(snapBase.data(), liveStepper.baseState(), sb);
            std::memcpy(snapPrev.data(), liveStepper.prevState(), sb);
            std::memcpy(snapLive.data(), liveStepper.liveState(), sb);
            const uint64_t snapTick = liveStepper.lastCommitted().tick;
            const uint64_t snapHash = liveStepper.lastCommitted().state_hash_64;

            auto readRaw = [](const fs::path& p) -> std::vector<uint8_t> {
                std::ifstream f(p, std::ios::binary);
                return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            };
            const std::vector<uint8_t> goodSave = readRaw(save10kPath);
            const std::vector<uint8_t> goodWal  = readRaw(walAbsPath);

            auto assertZeroMutation = [&](const std::string& name, const ae::session::SaveWalReplayResult& r) {
                require(!r.ok, "[5d-" + name + "] hostile input MUST fail");
                require(!r.error_code.empty() && r.error_code != "OK", "[5d-" + name + "] must set error_code");
                require(std::memcmp(liveStepper.baseState(), snapBase.data(), sb) == 0,
                        "[5d-" + name + "] baseState mutated!");
                require(std::memcmp(liveStepper.prevState(), snapPrev.data(), sb) == 0,
                        "[5d-" + name + "] prevState mutated!");
                require(std::memcmp(liveStepper.liveState(), snapLive.data(), sb) == 0,
                        "[5d-" + name + "] liveState mutated!");
                require(liveStepper.lastCommitted().tick == snapTick, "[5d-" + name + "] committed tick mutated!");
                require(liveStepper.lastCommitted().state_hash_64 == snapHash, "[5d-" + name + "] committed hash mutated!");
            };

            // Attack 1: Truncated save
            {
                std::vector<uint8_t> badSave(goodSave.begin(), goodSave.begin() + goodSave.size() / 2u);
                assertZeroMutation("trunc_save",
                    ae::session::replaySaveWithWalBytesV3(plugin, badSave.data(), badSave.size(),
                                                          goodWal.data(), goodWal.size(), {}, {}, {}, &liveStepper));
            }
            // Attack 2: Corrupted/bit-flipped save payload
            {
                std::vector<uint8_t> badSave = goodSave;
                badSave[badSave.size() - 5u] ^= 0xA5u;
                assertZeroMutation("corrupt_save",
                    ae::session::replaySaveWithWalBytesV3(plugin, badSave.data(), badSave.size(),
                                                          goodWal.data(), goodWal.size(), {}, {}, {}, &liveStepper));
            }
            // Attack 3: Foreign game_id save
            {
                ae::session::SaveV3 foreignSave = save10k;
                foreignSave.game_identity = "foreign_other_game 1.0.0";
                foreignSave.game_id_hash  = ae::core::computeSaveGameIdHash("foreign_other_game");
                const std::vector<uint8_t> badSave = foreignSave.encode();
                const auto r = ae::session::replaySaveWithWalBytesV3(
                    plugin, badSave.data(), badSave.size(),
                    goodWal.data(), goodWal.size(), {}, {}, {}, &liveStepper);
                assertZeroMutation("foreign_game_id", r);
                require(r.error_code == "GAME_ID_MISMATCH",
                        "[5d-foreign_game_id] expected GAME_ID_MISMATCH, got " + r.error_code);
            }
            // Attack 4: Unsupported future schema version save
            {
                ae::session::SaveV3 futureSave = save10k;
                futureSave.schema_version = plugin->api()->state_schema_version + 99u;
                const std::vector<uint8_t> badSave = futureSave.encode();
                const auto r = ae::session::replaySaveWithWalBytesV3(
                    plugin, badSave.data(), badSave.size(),
                    goodWal.data(), goodWal.size(), {}, {}, {}, &liveStepper);
                assertZeroMutation("future_schema", r);
                require(r.error_code == "UNSUPPORTED_SCHEMA_VERSION",
                        "[5d-future_schema] expected UNSUPPORTED_SCHEMA_VERSION, got " + r.error_code);
            }
            // Attack 5: Truncated WAL tape
            {
                std::vector<uint8_t> badWal(goodWal.begin(), goodWal.begin() + goodWal.size() / 2u);
                assertZeroMutation("trunc_wal",
                    ae::session::replaySaveWithWalBytesV3(plugin, goodSave.data(), goodSave.size(),
                                                          badWal.data(), badWal.size(), {}, {}, {}, &liveStepper));
            }
            // Attack 6: Bit-flipped tampered WAL tape (modify input event value without updating events_sha256)
            {
                std::vector<uint8_t> badWal = goodWal;
                const size_t flipPos = sizeof(AeInputTapeHeaderV3) + offsetof(AeInputEventV3, v);
                require(flipPos < badWal.size(), "[5d-tampered_wal] flipPos out of bounds");
                badWal[flipPos] ^= 0x5Au;
                const fs::path badWalPath = walDir / "tampered_wal.aei3";
                {
                    std::ofstream f(badWalPath, std::ios::binary | std::ios::trunc);
                    f.write(reinterpret_cast<const char*>(badWal.data()), static_cast<std::streamsize>(badWal.size()));
                }
                const auto r = ae::session::replaySaveWithWalBytesV3(
                    plugin, goodSave.data(), goodSave.size(),
                    badWal.data(), badWal.size(), {}, {}, {}, &liveStepper);
                assertZeroMutation("tampered_wal", r);
                require(r.error_code == "TAPE_TAMPERED",
                        "[5d-tampered_wal] expected TAPE_TAMPERED, got " + r.error_code);

                // CLI also fails cleanly with structured error JSON (exit code 2 on tape integrity error)
                auto prBad = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window",
                                     "--resume-save", save10kPath.string(),
                                     "--replay", badWalPath.string()});
                require(prBad.rc == 2, "[5d-cli] tampered WAL must fail with exit 2");
                Json pjBad = parseFirstJsonObject(prBad.out, "[5d-cli]");
                require(pjBad.at("error_code").asString() == "TAPE_TAMPERED",
                        "[5d-cli] expected TAPE_TAMPERED");
            }

            // Finally verify valid atomic commit into liveStepper updates it cleanly to tick 10120!
            const auto commitRes = ae::session::replaySaveWithWalBytesV3(
                plugin, goodSave.data(), goodSave.size(),
                goodWal.data(), goodWal.size(), {}, {}, {}, &liveStepper);
            require(commitRes.ok, "[5d-commit] valid atomic commit must succeed");
            require(liveStepper.lastCommitted().tick == contFinalTick, "[5d-commit] live tick must be 10120");
            require(liveStepper.lastCommitted().state_hash_64 == contFinalHash,
                    "[5d-commit] live state hash must 0-bit match continuous 10120");
        }

        // 5e. Unified AE_EXEC_FINISHED end-to-end parity across continuous replay, play --resume-save --record,
        //     and run --mode replay --resume-save, plus symmetric INPUT_AFTER_FINISH rejection!
        {
            const fs::path finDir     = walDir / "exec_finished_parity";
            fs::create_directories(finDir);
            const fs::path saveAt4    = finDir / "s4.lss2";
            const fs::path recTail    = finDir / "tail.aei3";
            const fs::path contTape   = finDir / "cont_finish.aei3";
            const fs::path badContTap = finDir / "cont_after_finish.aei3";
            const fs::path badWalTap  = finDir / "wal_after_finish.aei3";

            // Step 0..3 -> save at tick 4
            auto pPrefix = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window", "--no-gpu",
                                   "--ticks", "4", "--seed", "77", "--save-out", saveAt4.string()});
            require(pPrefix.rc == 0 && fs::exists(saveAt4), "[5e] 4-tick prefix save failed: " + pPrefix.out);

            // Resume from tick 4, request 5 ticks, inject finish action 4 (outcome=1) at tick 5 -> must stop at tick 6!
            auto pRec = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window", "--no-gpu",
                                "--resume-save", saveAt4.string(), "--ticks", "5",
                                "--inject-cmd", "5:4:1", "--record", recTail.string()});
            require(pRec.rc == 0 && fs::exists(recTail), "[5e] play --resume-save --record failed: " + pRec.out);
            Json jRec = parseFirstJsonObject(pRec.out, "[5e-play-rec]");
            require(jRec.at("base_tick").asU64() == 4u &&
                    jRec.at("final_tick").asU64() == 6u &&
                    jRec.at("finished").asBool() &&
                    jRec.at("stopped_reason").asString() == "finished",
                    "[5e] play --resume-save --record must stop cleanly at tick 6 with finished=true: " + pRec.out);
            const std::string recHash = jRec.at("final_state_hash_64").asString();

            // Recorded tail tape must contain exact 2 ticks (tick 4 and tick 5) and zero ticks past finish
            const ae::session::TapeV3 tailTape = ae::session::TapeV3::read(recTail.string());
            require(tailTape.header._pad0 == 4u && tailTape.header.tick_count == 2u,
                    "[5e] recorded tail tape must stop at finish tick (base_tick=4, tick_count=2)");

            // Replay save + recorded tail via `reify run --mode replay --resume-save`
            auto pWalRep = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                   "--resume-save", saveAt4.string(), "--input", recTail.string()});
            require(pWalRep.rc == 0, "[5e] run --mode replay --resume-save failed: " + pWalRep.out);
            Json jWal = parseFirstJsonObject(pWalRep.out, "[5e-wal-rep]");
            require(jWal.at("final_tick").asU64() == 6u &&
                    jWal.at("finished").asBool() &&
                    jWal.at("stopped_reason").asString() == "finished" &&
                    jWal.at("final_state_hash_64").asString() == recHash,
                    "[5e] save+WAL replay must 0-bit match play --resume-save --record: " + pWalRep.out);

            // Continuous replay from tick 0 with 9-tick tape containing finish action 4 at tick 5 (no post-finish input)
            auto buildFullTape = [&](bool addPostFinishInput) -> ae::session::TapeV3 {
                ae::session::TapeV3 t{};
                std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                t.header.version     = AE_INPUT_TAPE_V3_VERSION;
                t.header.tick_hz     = plugin->tickHz();
                t.header.seed        = 77ULL;
                t.header.layout_hash = ae_abi_v3_compute_layout_hash();
                t.header.tick_count  = 9u;
                t.header.speed_num   = 1u;
                t.header.speed_den   = 1u;
                std::snprintf(t.header.game_id, sizeof(t.header.game_id), "%.*s",
                              static_cast<int>(sizeof(t.header.game_id) - 1), plugin->spec().game_id);
                AeInputEventV3 finEv{};
                finEv.tick       = 5u;
                finEv.command_id = 1u;
                finEv.source     = 1u;
                finEv.action     = 4u;
                finEv.v[0]       = 1;
                t.events.push_back(finEv);
                if (addPostFinishInput) {
                    AeInputEventV3 lateEv{};
                    lateEv.tick       = 6u;
                    lateEv.command_id = 2u;
                    lateEv.source     = 1u;
                    lateEv.action     = 1u;
                    lateEv.v[0]       = 1;
                    t.events.push_back(lateEv);
                }
                t.header.event_count = static_cast<uint32_t>(t.events.size());
                return t;
            };
            buildFullTape(false).write(contTape.string());
            auto pCont = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                 "--input", contTape.string()});
            require(pCont.rc == 0, "[5e] continuous replay with AE_EXEC_FINISHED failed: " + pCont.out);
            Json jCont = parseFirstJsonObject(pCont.out, "[5e-cont]");
            require(jCont.at("final_tick").asU64() == 6u &&
                    jCont.at("finished").asBool() &&
                    jCont.at("stopped_reason").asString() == "finished" &&
                    jCont.at("final_state_hash_64").asString() == recHash,
                    "[5e] continuous replay must 0-bit match save+WAL and play --record at tick 6: " + pCont.out);

            // Both continuous replay AND save+WAL replay must fail closed with INPUT_AFTER_FINISH when tick 6 has input
            buildFullTape(true).write(badContTap.string());
            auto pBadCont = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                    "--input", badContTap.string()});
            require(pBadCont.rc != 0 && pBadCont.out.find("INPUT_AFTER_FINISH") != std::string::npos,
                    "[5e] continuous replay must reject post-finish input with INPUT_AFTER_FINISH: " + pBadCont.out);

            ae::session::TapeV3 badWal = tailTape;
            badWal.header.tick_count = 5u;
            AeInputEventV3 lateRel{};
            lateRel.tick       = 2u; // absolute tick 4 + 2 = 6 (strictly after finish tick 5!)
            lateRel.command_id = 2u;
            lateRel.source     = 1u;
            lateRel.action     = 1u;
            lateRel.v[0]       = 1;
            badWal.events.push_back(lateRel);
            badWal.header.event_count = static_cast<uint32_t>(badWal.events.size());
            badWal.write(badWalTap.string());
            auto pBadWal = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                   "--resume-save", saveAt4.string(), "--input", badWalTap.string()});
            require(pBadWal.rc != 0 && pBadWal.out.find("INPUT_AFTER_FINISH") != std::string::npos,
                    "[5e] save+WAL replay must reject post-finish input with INPUT_AFTER_FINISH: " + pBadWal.out);

            // (5e-ii) `reify play --inject-cmd` with command strictly after finish tick must fail closed (exit 2)
            auto pBadInj = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window", "--no-gpu",
                                   "--resume-save", saveAt4.string(), "--ticks", "5",
                                   "--inject-cmd", "5:4:1", "--inject-cmd", "6:1:1"});
            require(pBadInj.rc == 2 && pBadInj.out.find("INPUT_AFTER_FINISH") != std::string::npos,
                    "[5e-ii] play --inject-cmd after finish must exit 2 with INPUT_AFTER_FINISH: " + pBadInj.out);

            // (5e-iii) `reify fuzz --golden` passes cleanly on a valid finishing tape
            {
                const ae::session::TapeV3 contT = ae::session::TapeV3::read(contTape.string());
                const auto contRep = ae::session::replayTapeV3(plugin, contT, {}, {}, false);
                require(contRep.ticksExecuted == 6u, "[5e-iii] expected 6 executed ticks on finishing tape");
                Json gJson = Json::object();
                gJson["seed"]                = static_cast<int64_t>(77);
                gJson["tape_path"]           = contTape.string();
                gJson["final_state_hash_64"] = recHash;
                gJson["state_chain_sha256"]  = contRep.stateChainSha256;
                Json arr = Json::array();
                for (const auto& s : contRep.summaries) {
                    arr.push(ae::Sha256::hex(&s, sizeof(s)));
                }
                gJson["state_hashes"] = arr;
                const fs::path goldenJsonPath = finDir / "finish_golden.json";
                {
                    std::ofstream ofs(goldenJsonPath, std::ios::binary | std::ios::trunc);
                    ofs << gJson.dump(2) << "\n";
                }
                auto pFuzz = runCmd({reifyBin, "fuzz", "--game", gameFullSo, "--golden", goldenJsonPath.string(),
                                     "--seed", "77", "--ticks", "5"});
                require(pFuzz.rc == 0, "[5e-iii] fuzz --golden on valid finishing tape failed: " + pFuzz.out);
                Json jFuzz = parseFirstJsonObject(pFuzz.out, "[5e-iii-fuzz]");
                require(jFuzz.has("l4_golden") && jFuzz.at("l4_golden").at("match").asBool() &&
                            jFuzz.at("l4_golden").at("expected_ticks").asU64() == 6u &&
                            jFuzz.at("l4_golden").at("compared_ticks").asU64() == 6u,
                        "[5e-iii] fuzz --golden must report l4_golden.match=true with 6 ticks: " + pFuzz.out);
            }

            // (5e-iiib) `reify play --replay --save-out` preserves positive elapsed_ms from game_v3_full
            //           and `play --resume-save --speed 0/1 --inject-cmd` matches WAL replay 0-bit on apply_paused_command
            {
                const fs::path repSave = finDir / "cont_rep_save.lss2";
                auto pRepSv = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window", "--no-gpu",
                                      "--replay", contTape.string(), "--save-out", repSave.string()});
                require(pRepSv.rc == 0 && fs::exists(repSave),
                        "[5e-iiib] play --replay --save-out failed: " + pRepSv.out);
                const auto sv = ae::session::SaveV3::read(repSave.string());
                require(sv.tick == 6u && sv.elapsed_ms > 0,
                        "[5e-iiib] play --replay --save-out must preserve positive elapsed_ms, got " +
                            std::to_string(sv.elapsed_ms));

                const fs::path pWal = finDir / "full_paused_wal.aei3";
                auto pLiveP = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window", "--no-gpu",
                                      "--resume-save", saveAt4.string(), "--speed", "0/1", "--ticks", "0",
                                      "--inject-cmd", "4:1:7", "--record", pWal.string()});
                require(pLiveP.rc == 0 && fs::exists(pWal),
                        "[5e-iiib] play --resume-save --speed 0/1 --inject-cmd failed: " + pLiveP.out);
                Json jLP = parseFirstJsonObject(pLiveP.out, "[5e-iiib-lp]");
                auto pRepP = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                     "--resume-save", saveAt4.string(), "--input", pWal.string()});
                require(pRepP.rc == 0, "[5e-iiib] run --resume-save paused WAL failed: " + pRepP.out);
                Json jRP = parseFirstJsonObject(pRepP.out, "[5e-iiib-rp]");
                require(jLP.at("final_state_hash_64").asString() == jRP.at("final_state_hash_64").asString(),
                        "[5e-iiib] live paused --inject-cmd on apply_paused_command must 0-bit match WAL replay");
            }

            // (5e-iv) `reify run --mode replay --record` (in-process + --sandbox) trims post-finish host speed events
            const fs::path lateSpdTap = finDir / "cont_finish_late_speed.aei3";
            const fs::path trimInProc = finDir / "trimmed_inproc.aei3";
            const fs::path trimSandbx = finDir / "trimmed_sandbox.aei3";
            {
                ae::session::TapeV3 t = buildFullTape(false);
                AeInputEventV3 lateSpd{};
                lateSpd.tick   = 7u;
                lateSpd.source = ae::core::kTapeSourceHostControl;
                lateSpd.action = ae::core::kTapeHostActionSpeed;
                lateSpd.v[0]   = 2;
                lateSpd.v[1]   = 1;
                t.events.push_back(lateSpd);
                t.header.event_count = static_cast<uint32_t>(t.events.size());
                t.write(lateSpdTap.string());
            }
            for (int sb = 0; sb < 2; ++sb) {
                const fs::path outTap = (sb == 0) ? trimInProc : trimSandbx;
                std::vector<std::string> cmd = {reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                                "--input", lateSpdTap.string(), "--record", outTap.string()};
                if (sb == 1) cmd.push_back("--sandbox");
                auto pTrim = runCmd(cmd);
                require(pTrim.rc == 0 && fs::exists(outTap),
                        "[5e-iv] replay --record (sb=" + std::to_string(sb) + ") failed: " + pTrim.out);
                const ae::session::TapeV3 trimmed = ae::session::TapeV3::read(outTap.string());
                require(trimmed.header.tick_count == 6u,
                        "[5e-iv] recorded finishing tape must have tick_count=6");
                for (const auto& ev : trimmed.events) {
                    require(ev.tick < trimmed.header.tick_count,
                            "[5e-iv] recorded finishing tape must not retain events at or past tick_count");
                }
                auto pRe = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                   "--input", outTap.string()});
                require(pRe.rc == 0, "[5e-iv] replaying trimmed recorded tape failed: " + pRe.out);
                Json jRe = parseFirstJsonObject(pRe.out, "[5e-iv-re]");
                require(jRe.at("final_tick").asU64() == 6u &&
                        jRe.at("final_state_hash_64").asString() == recHash,
                        "[5e-iv] trimmed recorded tape replay must match 0-bit: " + pRe.out);
            }

            // (5e-v) `reify run --mode pipe --record` stops cleanly on AE_EXEC_FINISHED & recorded tape replays 0-bit
            const fs::path pipeRecTap = finDir / "pipe_finish.aei3";
            const fs::path pipeOutDir = finDir / "pipe_out";
            {
                const std::string pipeScript =
                    "printf '%s\\n' "
                    "'{\"action\":0}' "
                    "'{\"action\":0}' "
                    "'{\"action\":0}' "
                    "'{\"action\":0}' "
                    "'{\"action\":0}' "
                    "'{\"action\":4,\"move_x\":1}' "
                    "'{\"action\":1,\"move_x\":1}' "
                    "| \"" + reifyBin + "\" run --game \"" + gameFullSo + "\" --mode pipe --pipe-format jsonl --seed 77 --ticks 9 "
                    "--out \"" + pipeOutDir.string() + "\" --record \"" + pipeRecTap.string() + "\"";
                auto pPipe = runCmd({"/bin/sh", "-c", pipeScript});
                require(pPipe.rc == 0 && fs::exists(pipeRecTap),
                        "[5e-v] run --mode pipe --record failed: " + pPipe.out);
                const Json jPipeRep = Json::parse(readTextFile(pipeOutDir / "pipe_report.json"));
                require(jPipeRep.at("ticks_executed").asU64() == 6u &&
                            jPipeRep.at("finished").asBool() &&
                            jPipeRep.at("stopped_reason").asString() == "finished",
                        "[5e-v] pipe_report.json must report finished=true at tick 6");
                const ae::session::TapeV3 pTape = ae::session::TapeV3::read(pipeRecTap.string());
                require(pTape.header.tick_count == 6u,
                        "[5e-v] pipe recorded tape must halt at finishing tick 6, got " +
                            std::to_string(pTape.header.tick_count));
                auto pPipeRe = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                       "--input", pipeRecTap.string()});
                require(pPipeRe.rc == 0, "[5e-v] replaying pipe recorded tape failed: " + pPipeRe.out);
                Json jPipeRe = parseFirstJsonObject(pPipeRe.out, "[5e-v-re]");
                require(jPipeRe.at("final_tick").asU64() == 6u &&
                        jPipeRe.at("finished").asBool() &&
                        jPipeRe.at("state_chain_sha256").asString() == jPipeRep.at("state_chain_sha256").asString(),
                        "[5e-v] pipe recorded tape must replay 0-bit identically: " + pPipeRe.out);
            }

            // (5e-vi) `reify run --mode replay --resume-save` forwards --ticks, --speed 0/1,
            //         accepts untagged relative WAL (_pad0 == 0, tick_count < save.tick), and rejects --sandbox (exit 2)
            {
                const fs::path untaggedRel = finDir / "untagged_rel.aei3";
                ae::session::TapeV3 uRel = tailTape;
                uRel.header._pad0 = 0u; // untagged relative WAL (tick_count=2 < save.tick=4)
                uRel.write(untaggedRel.string());

                auto pURel = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                     "--resume-save", saveAt4.string(), "--input", untaggedRel.string()});
                require(pURel.rc == 0, "[5e-vi] untagged relative WAL must succeed: " + pURel.out);
                Json jURel = parseFirstJsonObject(pURel.out, "[5e-vi-urel]");
                require(jURel.at("final_tick").asU64() == 6u &&
                        jURel.at("final_state_hash_64").asString() == recHash,
                        "[5e-vi] untagged relative WAL must 0-bit match tagged WAL");

                auto pLim1 = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                     "--resume-save", saveAt4.string(), "--input", recTail.string(),
                                     "--ticks", "1"});
                require(pLim1.rc == 0, "[5e-vi] run --resume-save --ticks 1 failed: " + pLim1.out);
                Json jLim1 = parseFirstJsonObject(pLim1.out, "[5e-vi-lim1]");
                require(jLim1.at("ticks").asU64() == 1u && jLim1.at("final_tick").asU64() == 5u,
                        "[5e-vi] run --resume-save --ticks 1 must advance strictly 1 tick (4 -> 5): " + pLim1.out);

                auto pPause = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                      "--resume-save", saveAt4.string(), "--input", recTail.string(),
                                      "--speed", "0/1"});
                require(pPause.rc == 0, "[5e-vi] run --resume-save --speed 0/1 failed: " + pPause.out);
                Json jPause = parseFirstJsonObject(pPause.out, "[5e-vi-pause]");
                require(jPause.at("ticks").asU64() == 0u && jPause.at("final_tick").asU64() == 4u,
                        "[5e-vi] run --resume-save --speed 0/1 must halt at base tick 4 with 0 advanced ticks: " +
                            pPause.out);

                auto pSbReject = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                         "--resume-save", saveAt4.string(), "--input", recTail.string(),
                                         "--sandbox"});
                require(pSbReject.rc == 2 &&
                            pSbReject.out.find("UNSUPPORTED_FLAG_COMBINATION") != std::string::npos,
                        "[5e-vi] run --resume-save --sandbox must exit 2 with UNSUPPORTED_FLAG_COMBINATION: " +
                            pSbReject.out);

                // (5e-vii) `reify run --mode replay --resume-save --record` writes a replay-valid tail tape
                //          (never exits 0 without creating the file) and rejects .aei1 with exit 2.
                const fs::path walCopyTap = finDir / "wal_recorded_copy.aei3";
                auto pWalRec = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                       "--resume-save", saveAt4.string(), "--input", recTail.string(),
                                       "--record", walCopyTap.string()});
                require(pWalRec.rc == 0 && fs::exists(walCopyTap),
                        "[5e-vii] run --resume-save --record must create target .aei3: " + pWalRec.out);
                Json jWalRec = parseFirstJsonObject(pWalRec.out, "[5e-vii-rec]");
                require(jWalRec.has("record_path") && jWalRec.at("final_tick").asU64() == 6u &&
                            jWalRec.at("final_state_hash_64").asString() == recHash,
                        "[5e-vii] run --resume-save --record report mismatch: " + pWalRec.out);
                auto pWalCopyRe = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                          "--resume-save", saveAt4.string(), "--input", walCopyTap.string()});
                require(pWalCopyRe.rc == 0, "[5e-vii] replaying recorded WAL copy failed: " + pWalCopyRe.out);
                Json jWalCopyRe = parseFirstJsonObject(pWalCopyRe.out, "[5e-vii-re]");
                require(jWalCopyRe.at("final_tick").asU64() == 6u &&
                            jWalCopyRe.at("finished").asBool() &&
                            jWalCopyRe.at("final_state_hash_64").asString() == recHash,
                        "[5e-vii] recorded WAL copy must replay 0-bit identically: " + pWalCopyRe.out);

                auto pBadAei1 = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                        "--resume-save", saveAt4.string(), "--input", recTail.string(),
                                        "--record", (finDir / "bad.aei1").string()});
                require(pBadAei1.rc == 2 &&
                            pBadAei1.out.find("UNSUPPORTED_FLAG_COMBINATION") != std::string::npos,
                        "[5e-vii] run --resume-save --record .aei1 must fail closed (exit 2): " + pBadAei1.out);

                // (5e-vii-b) Untagged full tape (_pad0 == 0, tick_count == 10, events at absolute tick 5 & 9)
                //            recorded via `run --resume-save s4.lss2 --record out.aei3` MUST stamp _pad0 == 4,
                //            replay 0-bit identically with --resume-save s4.lss2 to final_tick 10, AND fail closed
                //            with TAPE_BASE_TICK_MISMATCH when replayed without --resume-save!
                {
                    const fs::path full10Tap  = finDir / "full_10tick_untagged.aei3";
                    const fs::path outTailTap = finDir / "out_tail_from_full10.aei3";
                    {
                        ae::session::TapeV3 ft{};
                        std::memcpy(ft.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                        ft.header.version     = AE_INPUT_TAPE_V3_VERSION;
                        ft.header.tick_hz     = plugin->tickHz();
                        ft.header.seed        = 77ULL;
                        ft.header.layout_hash = ae_abi_v3_compute_layout_hash();
                        ft.header.tick_count  = 10u;
                        ft.header.speed_num   = 1u;
                        ft.header.speed_den   = 1u;
                        ft.header._pad0       = 0u; // untagged full tape (Absolute mode)
                        std::snprintf(ft.header.game_id, sizeof(ft.header.game_id), "%.*s",
                                      static_cast<int>(sizeof(ft.header.game_id) - 1), plugin->spec().game_id);
                        AeInputEventV3 e5{};
                        e5.tick = 5u; e5.command_id = 101u; e5.source = 1u; e5.action = 1u; e5.v[0] = 3;
                        AeInputEventV3 e9{};
                        e9.tick = 9u; e9.command_id = 102u; e9.source = 1u; e9.action = 1u; e9.v[0] = 5;
                        ft.events.push_back(e5);
                        ft.events.push_back(e9);
                        ft.header.event_count = 2u;
                        ft.write(full10Tap.string());
                    }
                    auto pFullRec = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                            "--resume-save", saveAt4.string(), "--input", full10Tap.string(),
                                            "--record", outTailTap.string()});
                    require(pFullRec.rc == 0 && fs::exists(outTailTap),
                            "[5e-vii-b] run --resume-save --input full10 --record failed: " + pFullRec.out);
                    Json jFullRec = parseFirstJsonObject(pFullRec.out, "[5e-vii-b-rec]");
                    const std::string fullRecHash = jFullRec.at("final_state_hash_64").asString();
                    require(jFullRec.at("final_tick").asU64() == 10u && jFullRec.at("ticks").asU64() == 6u,
                            "[5e-vii-b] expected final_tick=10, ticks=6: " + pFullRec.out);

                    const ae::session::TapeV3 outRead = ae::session::TapeV3::read(outTailTap.string());
                    require(outRead.header._pad0 == 4u && outRead.header.tick_count == 6u,
                            "[5e-vii-b] recorded tail MUST stamp _pad0=4 and tick_count=6");

                    auto pTailRe = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                           "--resume-save", saveAt4.string(), "--input", outTailTap.string()});
                    require(pTailRe.rc == 0, "[5e-vii-b] replaying recorded tail with --resume-save failed: " + pTailRe.out);
                    Json jTailRe = parseFirstJsonObject(pTailRe.out, "[5e-vii-b-re]");
                    require(jTailRe.at("final_tick").asU64() == 10u &&
                                jTailRe.at("final_state_hash_64").asString() == fullRecHash,
                            "[5e-vii-b] recorded tail replay hash/tick mismatch: " + pTailRe.out);

                    auto pNoSave = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                           "--input", outTailTap.string()});
                    require(pNoSave.rc != 0 &&
                                pNoSave.out.find("TAPE_BASE_TICK_MISMATCH") != std::string::npos,
                            "[5e-vii-b] replaying _pad0=4 tail without --resume-save MUST fail closed: " + pNoSave.out);
                }

                // (5e-viii) `reify run --mode replay --ticks 0 --record` (in-process & --sandbox) must NOT
                //           copy unprocessed tick-0 kTapeFlagWhilePaused commands when tick_count=1 > 0.
                const fs::path pausedInTap = finDir / "paused_1tick_in.aei3";
                const fs::path empty0Tap   = finDir / "paused_0tick_clean.aei3";
                {
                    ae::session::TapeV3 t{};
                    std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                    t.header.version     = AE_INPUT_TAPE_V3_VERSION;
                    t.header.tick_hz     = plugin->tickHz();
                    t.header.seed        = 77ULL;
                    t.header.layout_hash = ae_abi_v3_compute_layout_hash();
                    t.header.tick_count  = 1u;
                    t.header.speed_num   = 0u;
                    t.header.speed_den   = 1u;
                    std::snprintf(t.header.game_id, sizeof(t.header.game_id), "%.*s",
                                  static_cast<int>(sizeof(t.header.game_id) - 1), plugin->spec().game_id);
                    AeInputEventV3 pev{};
                    pev.tick       = 0u;
                    pev.command_id = 1u;
                    pev.source     = 1u;
                    pev.action     = 1u;
                    pev.v[0]       = 7;
                    pev.flags      = ae::core::kTapeFlagWhilePaused;
                    t.events.push_back(pev);
                    t.header.event_count = 1u;
                    t.write(pausedInTap.string());

                    t.events.clear();
                    t.header.tick_count  = 0u;
                    t.header.event_count = 0u;
                    t.write(empty0Tap.string());
                }
                auto pClean0 = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                       "--input", empty0Tap.string()});
                require(pClean0.rc == 0, "[5e-viii] clean 0-tick baseline failed: " + pClean0.out);
                const std::string clean0Hash =
                    parseFirstJsonObject(pClean0.out, "[5e-viii-clean0]").at("final_state_hash_64").asString();

                for (int sb = 0; sb < 2; ++sb) {
                    const fs::path outZero = finDir / (sb == 0 ? "paused_zero_inproc.aei3" : "paused_zero_sandbox.aei3");
                    std::vector<std::string> cmd = {reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                                    "--ticks", "0", "--input", pausedInTap.string(),
                                                    "--record", outZero.string()};
                    if (sb == 1) cmd.push_back("--sandbox");
                    auto pZ = runCmd(cmd);
                    require(pZ.rc == 0 && fs::exists(outZero),
                            "[5e-viii] --ticks 0 --record (sb=" + std::to_string(sb) + ") failed: " + pZ.out);
                    auto pZRe = runCmd({reifyBin, "run", "--game", gameFullSo, "--mode", "replay",
                                        "--input", outZero.string()});
                    require(pZRe.rc == 0, "[5e-viii] replay of --ticks 0 recorded tape failed: " + pZRe.out);
                    Json jZRe = parseFirstJsonObject(pZRe.out, "[5e-viii-zre]");
                    require(jZRe.at("command_accepted").asU64() == 0u &&
                                jZRe.at("final_state_hash_64").asString() == clean0Hash,
                            "[5e-viii] --ticks 0 --record must not copy unprocessed paused command (sb=" +
                                std::to_string(sb) + "): " + pZRe.out);
                }

                // (5e-ix) `reify diff --snapshot` and `reify fork-patch --snapshot` MUST reject `.hostcp`-bound
                //         LSS2 saves with CHECKPOINT_REQUIRED and MUST NOT step standalone AE_EXEC_FINISHED saves!
                {
                    const fs::path boundSnapPath = finDir / "bound_fork_snap.lss2";
                    {
                        ae::session::StepperV3 bSt(plugin, 77ULL);
                        (void)bSt.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                        bSt.saveHostCheckpoint().write(boundSnapPath.string());
                    }
                    auto pDiffBound = runCmd({reifyBin, "diff", "--before", gameFullSo, "--after", gameFullSo,
                                              "--snapshot", boundSnapPath.string(), "--window", "4"});
                    require(pDiffBound.rc != 0 &&
                                pDiffBound.out.find("CHECKPOINT_REQUIRED") != std::string::npos,
                            "[5e-ix] reify diff --snapshot must reject .hostcp-bound LSS2 with CHECKPOINT_REQUIRED: " +
                                pDiffBound.out);

                    auto pFpBound = runCmd({reifyBin, "fork-patch", "--before", gameFullSo, "--after", gameFullSo,
                                            "--snapshot", boundSnapPath.string(), "--window", "4"});
                    require(pFpBound.rc != 0 &&
                                pFpBound.out.find("CHECKPOINT_REQUIRED") != std::string::npos,
                            "[5e-ix] reify fork-patch --snapshot must reject .hostcp-bound LSS2 with CHECKPOINT_REQUIRED: " +
                                pFpBound.out);

                    // Standalone AE_EXEC_FINISHED save at tick 6: diff --snapshot MUST execute 0 ticks (never step past finish)
                    const fs::path finSnapPath = finDir / "finished_fork_snap.lss2";
                    auto pMakeFin = runCmd({reifyBin, "play", "--game", gameFullSo, "--headless-window", "--no-gpu",
                                            "--seed", "77", "--ticks", "10", "--inject-cmd", "5:4:1",
                                            "--save-out", finSnapPath.string()});
                    require(pMakeFin.rc == 0 && fs::exists(finSnapPath),
                            "[5e-ix] failed creating finished snapshot: " + pMakeFin.out);

                    auto pDiffFin = runCmd({reifyBin, "diff", "--before", gameFullSo, "--after", gameFullSo,
                                            "--snapshot", finSnapPath.string(), "--window", "5"});
                    require(pDiffFin.rc == 0,
                            "[5e-ix] reify diff --snapshot on finished save failed: " + pDiffFin.out);
                    Json jDiffFin = parseFirstJsonObject(pDiffFin.out, "[5e-ix-diff-fin]");
                    require(jDiffFin.at("ticks_executed").asU64() == 0u,
                            "[5e-ix] reify diff --snapshot must NOT step past AE_EXEC_FINISHED: " + pDiffFin.out);

                    // Feeding a tape with an executable input at tick 6 into finished snapshot diff MUST fail closed
                    const fs::path postFinTap = finDir / "post_fin_tick6.aei3";
                    {
                        ae::session::TapeV3 pft{};
                        std::memcpy(pft.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                        pft.header.version     = AE_INPUT_TAPE_V3_VERSION;
                        pft.header.tick_hz     = plugin->tickHz();
                        pft.header.seed        = 77ULL;
                        pft.header.layout_hash = ae_abi_v3_compute_layout_hash();
                        pft.header.tick_count  = 8u;
                        pft.header.speed_num   = 1u;
                        pft.header.speed_den   = 1u;
                        std::snprintf(pft.header.game_id, sizeof(pft.header.game_id), "%.*s",
                                      static_cast<int>(sizeof(pft.header.game_id) - 1), plugin->spec().game_id);
                        AeInputEventV3 e6{};
                        e6.tick = 6u; e6.command_id = 301u; e6.source = 1u; e6.action = 1u; e6.v[0] = 2;
                        pft.events.push_back(e6);
                        pft.header.event_count = 1u;
                        pft.write(postFinTap.string());
                    }
                    auto pDiffFinInput = runCmd({reifyBin, "diff", "--before", gameFullSo, "--after", gameFullSo,
                                                 "--snapshot", finSnapPath.string(), "--window", "5",
                                                 "--tape", postFinTap.string()});
                    require(pDiffFinInput.rc != 0 &&
                                pDiffFinInput.out.find("INPUT_AFTER_FINISH") != std::string::npos,
                            "[5e-ix] reify diff --snapshot with post-finish tape input must fail with INPUT_AFTER_FINISH: " +
                                pDiffFinInput.out);

                    // (5e-x) Snapshot `--ticks 0` + `0/1` paused start MUST still run tick-0 trailing boundary
                    //        `kTapeFlagWhilePaused` commands (matching CanonicalTapeStepperV3::applyTrailingBoundary).
                    {
                        const fs::path snap0Path = finDir / "snap_tick0.lss2";
                        {
                            ae::session::StepperV3 st0(plugin, 77ULL);
                            st0.save().write(snap0Path.string());
                        }
                        const fs::path tap0A = finDir / "zero_paused_a.aei3";
                        const fs::path tap0B = finDir / "zero_paused_b.aei3";
                        {
                            ae::session::TapeV3 t{};
                            std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                            t.header.version     = AE_INPUT_TAPE_V3_VERSION;
                            t.header.tick_hz     = plugin->tickHz();
                            t.header.seed        = 77ULL;
                            t.header.layout_hash = ae_abi_v3_compute_layout_hash();
                            t.header.tick_count  = 0u;
                            t.header.speed_num   = 0u;
                            t.header.speed_den   = 1u;
                            std::snprintf(t.header.game_id, sizeof(t.header.game_id), "%.*s",
                                          static_cast<int>(sizeof(t.header.game_id) - 1), plugin->spec().game_id);
                            t.write(tap0B.string());

                            AeInputEventV3 pev{};
                            pev.tick       = 0u;
                            pev.command_id = 401u;
                            pev.source     = 1u;
                            pev.action     = 1u;
                            pev.v[0]       = 7;
                            pev.flags      = ae::core::kTapeFlagWhilePaused;
                            t.events.push_back(pev);
                            t.header.event_count = 1u;
                            t.write(tap0A.string());
                        }
                        auto pZeroDiff = runCmd({reifyBin, "diff", "--game", gameFullSo,
                                                 "--snapshot", snap0Path.string(), "--ticks", "0",
                                                 "--tape-a", tap0A.string(), "--tape-b", tap0B.string(),
                                                 "--fail-on-diff"});
                        require(pZeroDiff.rc == 1,
                                "[5e-x] diff --snapshot --ticks 0 with paused tick-0 trailing command must exit 1: " +
                                    pZeroDiff.out);
                        Json jZeroDiff = parseFirstJsonObject(pZeroDiff.out, "[5e-x-zero-diff]");
                        require(!jZeroDiff.at("identical").asBool() &&
                                    jZeroDiff.at("ticks_executed").asU64() == 0u,
                                "[5e-x] diff --snapshot --ticks 0 must report identical=false, ticks_executed=0: " +
                                    pZeroDiff.out);
                    }

                    // (5e-xi) Zero-step AE_EXEC_FINISHED snapshot with fork_window_ticks > 0 MUST actually capture
                    //         build_frame output (non-empty camera/instances) and detect build_frame divergence.
                    {
                        DiffOptions dopt{};
                        dopt.before_plugin_path    = gameFullSo;
                        dopt.after_plugin_path     = gameFullSo;
                        dopt.snapshot_path         = finSnapPath.string();
                        dopt.fork_window_ticks     = 5u;
                        dopt.seed                  = 77ULL;
                        dopt.has_explicit_seed     = true;
                        dopt.capture_render_frames = true;
                        dopt.compare_draw_cmds     = true;
                        const DiffResult dr = runCausalDiffFromPaths(dopt);
                        require(dr.identical && dr.ticks_executed == 0u &&
                                    dr.has_captured_render_frames &&
                                    dr.before_render_frame.has_camera &&
                                    !dr.before_render_frame.instances.empty() &&
                                    !dr.after_render_frame.instances.empty(),
                                "[5e-xi] finished snapshot runCausalDiff must capture real non-empty render frames");

                        // Two tiny plugins with identical finished state differing ONLY in build_frame
                        const std::string coreInc = (repoRoot / "engine" / "modules" / "core" / "include").string();
                        auto writeMiniDrawPlugin = [&](const fs::path& cppPath, const fs::path& soPath, int rectX) {
                            std::ofstream ofs(cppPath);
                            ofs << "#include \"ae/abi_v3.h\"\n"
                                << "#include <cstring>\n"
                                << "#include <cstdio>\n"
                                << "namespace {\n"
                                << "struct alignas(64) MiniDrawState { uint64_t tick; uint32_t finished; uint32_t pad; };\n"
                                << "void getSpec(AeGameSpecV3* s) {\n"
                                << "  std::memset(s, 0, sizeof(*s));\n"
                                << "  s->abi_version = AE_ABI_VERSION_3; s->struct_size = sizeof(AeGameSpecV3);\n"
                                << "  s->layout_hash = ae_abi_v3_compute_layout_hash();\n"
                                << "  s->state_bytes = sizeof(MiniDrawState); s->state_align = alignof(MiniDrawState);\n"
                                << "  s->render_width = 640u; s->render_height = 480u;\n"
                                << "  s->hash_algorithm = AE_HASH_ALGO_XXH3_64; s->endianness = AE_ENDIAN_LITTLE;\n"
                                << "  s->coords = ae_coord_contract_default();\n"
                                << "  std::snprintf(s->game_id, sizeof(s->game_id), \"mini_fin_draw\");\n"
                                << "  std::snprintf(s->version, sizeof(s->version), \"1.0.0\");\n"
                                << "  s->clock = ae_clock_init_60hz_48khz(0ULL);\n"
                                << "  s->state_schema_version = 1u; s->max_entities = 4u; s->max_events_per_tick = 4u;\n"
                                << "}\n"
                                << "int createV3(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {\n"
                                << "  std::memset(st, 0, sizeof(MiniDrawState)); return AE_V3_OK;\n"
                                << "}\n"
                                << "void destroyV3(void*) {}\n"
                                << "int stepV3(void* vp, const AeInputEventV3*, uint32_t, const uint8_t*, uint32_t,\n"
                                << "           const AeHostSpeedV3* spd, AeStepSummaryV3* sum, AeCommandResultV3*, uint32_t* cnt) {\n"
                                << "  auto* s = static_cast<MiniDrawState*>(vp);\n"
                                << "  s->tick += 1u; s->finished = 1u;\n"
                                << "  if (cnt) *cnt = 0u;\n"
                                << "  if (sum) {\n"
                                << "    std::memset(sum, 0, sizeof(*sum));\n"
                                << "    sum->tick = s->tick; sum->state_hash_64 = 0x11223344ULL + s->tick;\n"
                                << "    sum->state_schema_version = 1u; sum->exec_state = AE_EXEC_FINISHED;\n"
                                << "    sum->speed_num = spd ? spd->speed_num : 1u; sum->speed_den = (spd && spd->speed_den) ? spd->speed_den : 1u;\n"
                                << "  }\n"
                                << "  return AE_V3_OK;\n"
                                << "}\n"
                                << "int buildFrame(const void*, const void*, double, const AeFrameRecorderV3* rec, void* ctx) {\n"
                                << "  if (!rec) return AE_V3_OK;\n"
                                << "  if (rec->set_camera) {\n"
                                << "    AeFrameCameraV3 cam{}; cam.fov_y_deg = 60.0f; cam.z_near = 0.1f; cam.z_far = 100.0f;\n"
                                << "    cam.position[2] = 5.0f; cam.up[1] = 1.0f; cam.width = 640u; cam.height = 480u; cam.aspect = 1.333333f; cam.exposure = 1.0f;\n"
                                << "    rec->set_camera(ctx, &cam);\n"
                                << "  }\n"
                                << "  if (rec->push_2d_rect) {\n"
                                << "    AeFrame2DRectV3 r{}; r.x = static_cast<float>(" << rectX << "); r.y = 10.0f; r.w = 20.0f; r.h = 20.0f;\n"
                                << "    r.fill_rgba8 = 0xFF0000FFu; rec->push_2d_rect(ctx, &r);\n"
                                << "  }\n"
                                << "  return AE_V3_OK;\n"
                                << "}\n"
                                << "int extractEnt(const void* vp, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t cap) {\n"
                                << "  const auto* s = static_cast<const MiniDrawState*>(vp);\n"
                                << "  std::memset(h, 0, sizeof(*h));\n"
                                << "  h->magic = AE_ENTITY_OBS_MAGIC; h->version = AE_ENTITY_OBS_VERSION;\n"
                                << "  h->record_stride = sizeof(AeEntityObsRecord); h->entity_capacity = cap;\n"
                                << "  h->tick = s->tick; h->state_hash_64 = 0x11223344ULL + s->tick;\n"
                                << "  return AE_V3_OK;\n"
                                << "}\n"
                                << "int saveSt(const void* vp, uint8_t* dst, uint32_t cap, uint32_t* outLen) {\n"
                                << "  *outLen = sizeof(MiniDrawState);\n"
                                << "  if (!dst || cap < sizeof(MiniDrawState)) return AE_V3_ERR_BUFFER_TOO_SMALL;\n"
                                << "  std::memcpy(dst, vp, sizeof(MiniDrawState)); return AE_V3_OK;\n"
                                << "}\n"
                                << "int loadSt(void* vp, const uint8_t* src, uint32_t len) {\n"
                                << "  if (len != sizeof(MiniDrawState)) return AE_V3_ERR_CORRUPT_STATE;\n"
                                << "  std::memcpy(vp, src, sizeof(MiniDrawState)); return AE_V3_OK;\n"
                                << "}\n"
                                << "const char* outcomeName(uint32_t) { return \"FINISHED\"; }\n"
                                << "} // namespace\n"
                                << "extern \"C\" const AeGameV3* ae_game_v3_entry(void) {\n"
                                << "  static AeGameV3 g{};\n"
                                << "  g.abi_version = AE_ABI_VERSION_3; g.struct_size = sizeof(AeGameV3);\n"
                                << "  g.layout_hash = ae_abi_v3_compute_layout_hash();\n"
                                << "  g.state_bytes = sizeof(MiniDrawState); g.state_align = alignof(MiniDrawState);\n"
                                << "  g.state_schema_version = 1u; g.max_entities = 4u; g.max_events_per_tick = 4u; g.l3_cell_count = 1u;\n"
                                << "  g.get_spec = getSpec; g.create_v3 = createV3; g.destroy = destroyV3;\n"
                                << "  g.step_v3 = stepV3; g.build_frame = buildFrame; g.extract_entities = extractEnt;\n"
                                << "  g.save_state = saveSt; g.load_state = loadSt; g.get_outcome_name = outcomeName;\n"
                                << "  return &g;\n"
                                << "}\n";
                            ofs.close();
                            auto cc = runCmd({cxxCompiler, "-shared", "-fPIC", "-std=c++23", "-O2",
                                              "-I" + coreInc, cppPath.string(), "-o", soPath.string()});
                            require(cc.rc == 0 && fs::exists(soPath),
                                    "[5e-xi] compiling mini_fin_draw plugin failed: " + cc.out);
                        };
                        const fs::path finDrawASo = finDir / "libmini_fin_draw_a.so";
                        const fs::path finDrawBSo = finDir / "libmini_fin_draw_b.so";
                        writeMiniDrawPlugin(finDir / "mini_fin_draw_a.cpp", finDrawASo, 10);
                        writeMiniDrawPlugin(finDir / "mini_fin_draw_b.cpp", finDrawBSo, 99);

                        const fs::path finDrawSnap = finDir / "mini_fin_draw.lss2";
                        {
                            auto pMini = ae::session::PluginV3::load(finDrawASo.string());
                            ae::session::StepperV3 stMini(pMini, 11ULL);
                            const auto c = stMini.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                            require(c.summary.exec_state == AE_EXEC_FINISHED,
                                    "[5e-xi] mini_fin_draw must finish at tick 1");
                            stMini.save().write(finDrawSnap.string());
                        }
                        DiffOptions dfp{};
                        dfp.before_plugin_path    = finDrawASo.string();
                        dfp.after_plugin_path     = finDrawBSo.string();
                        dfp.snapshot_path         = finDrawSnap.string();
                        dfp.fork_window_ticks     = 5u;
                        dfp.seed                  = 11ULL;
                        dfp.has_explicit_seed     = true;
                        dfp.capture_render_frames = true;
                        dfp.compare_draw_cmds     = true;
                        const DiffResult drDraw = runCausalDiffFromPaths(dfp);
                        require(!drDraw.identical && drDraw.ticks_executed == 0u &&
                                    drDraw.draw_cmd_diff.has_diff && drDraw.has_captured_render_frames,
                                "[5e-xi] finished snapshot diff must detect build_frame divergence with captured frames");

                        auto pFpFin = runCmd({reifyBin, "fork-patch",
                                              "--before", finDrawASo.string(),
                                              "--after", finDrawBSo.string(),
                                              "--snapshot", finDrawSnap.string(),
                                              "--window", "5", "--no-gpu", "--fail-on-diff"});
                        require(pFpFin.rc == 1,
                                "[5e-xi] fork-patch --snapshot on finished save with differing build_frame must exit 1: " +
                                    pFpFin.out);
                    }

                    // (5e-xii) Tick-0 raw serialized-bytes divergence MUST be tracked via state_bytes (NOT state_hash)
                    //          in tape-mode diff when extract_entities returns identical state_hash_64 and tick 1 converges;
                    //          and fork-patch --window 0 --no-gpu on a build_frame==NULL plugin MUST emit render_tick == fork_from_tick.
                    {
                        const std::string coreInc = (repoRoot / "engine" / "modules" / "core" / "include").string();
                        auto writeRaw0Plugin = [&](const fs::path& cppPath, const fs::path& soPath,
                                                   uint8_t initByte, uint64_t step2Hash) {
                            std::ofstream ofs(cppPath);
                            ofs << "#include \"ae/abi_v3.h\"\n"
                                << "#include <cstring>\n"
                                << "#include <cstdio>\n"
                                << "namespace {\n"
                                << "struct alignas(64) Raw0State { uint64_t tick; uint8_t val; uint8_t pad[55]; };\n"
                                << "void getSpec(AeGameSpecV3* s) {\n"
                                << "  std::memset(s, 0, sizeof(*s));\n"
                                << "  s->abi_version = AE_ABI_VERSION_3; s->struct_size = sizeof(AeGameSpecV3);\n"
                                << "  s->layout_hash = ae_abi_v3_compute_layout_hash();\n"
                                << "  s->state_bytes = sizeof(Raw0State); s->state_align = alignof(Raw0State);\n"
                                << "  s->render_width = 640u; s->render_height = 480u;\n"
                                << "  s->hash_algorithm = AE_HASH_ALGO_XXH3_64; s->endianness = AE_ENDIAN_LITTLE;\n"
                                << "  s->coords = ae_coord_contract_default();\n"
                                << "  std::snprintf(s->game_id, sizeof(s->game_id), \"mini_raw0_diff\");\n"
                                << "  std::snprintf(s->version, sizeof(s->version), \"1.0.0\");\n"
                                << "  s->clock = ae_clock_init_60hz_48khz(0ULL);\n"
                                << "  s->state_schema_version = 1u; s->max_entities = 4u; s->max_events_per_tick = 4u;\n"
                                << "}\n"
                                << "int createV3(uint64_t, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* st) {\n"
                                << "  std::memset(st, 0, sizeof(Raw0State));\n"
                                << "  static_cast<Raw0State*>(st)->val = " << static_cast<unsigned>(initByte) << "u;\n"
                                << "  return AE_V3_OK;\n"
                                << "}\n"
                                << "void destroyV3(void*) {}\n"
                                << "int stepV3(void* vp, const AeInputEventV3*, uint32_t, const uint8_t*, uint32_t,\n"
                                << "           const AeHostSpeedV3* spd, AeStepSummaryV3* sum, AeCommandResultV3*, uint32_t* cnt) {\n"
                                << "  auto* s = static_cast<Raw0State*>(vp);\n"
                                << "  s->tick += 1u; s->val = 0u;\n"
                                << "  const uint64_t h = (s->tick == 1u) ? 2ULL : " << step2Hash << "ULL;\n"
                                << "  if (cnt) *cnt = 0u;\n"
                                << "  if (sum) {\n"
                                << "    std::memset(sum, 0, sizeof(*sum));\n"
                                << "    sum->tick = s->tick; sum->state_hash_64 = h;\n"
                                << "    sum->state_schema_version = 1u; sum->exec_state = AE_EXEC_RUNNING;\n"
                                << "    sum->speed_num = spd ? spd->speed_num : 1u; sum->speed_den = (spd && spd->speed_den) ? spd->speed_den : 1u;\n"
                                << "  }\n"
                                << "  return AE_V3_OK;\n"
                                << "}\n"
                                << "int extractEnt(const void* vp, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t cap) {\n"
                                << "  const auto* s = static_cast<const Raw0State*>(vp);\n"
                                << "  std::memset(h, 0, sizeof(*h));\n"
                                << "  h->magic = AE_ENTITY_OBS_MAGIC; h->version = AE_ENTITY_OBS_VERSION;\n"
                                << "  h->record_stride = sizeof(AeEntityObsRecord); h->entity_capacity = cap;\n"
                                << "  h->tick = s->tick;\n"
                                << "  h->state_hash_64 = (s->tick == 0u) ? 1ULL : ((s->tick == 1u) ? 2ULL : " << step2Hash << "ULL);\n"
                                << "  return AE_V3_OK;\n"
                                << "}\n"
                                << "int saveSt(const void* vp, uint8_t* dst, uint32_t cap, uint32_t* outLen) {\n"
                                << "  *outLen = sizeof(Raw0State);\n"
                                << "  if (!dst || cap < sizeof(Raw0State)) return AE_V3_ERR_BUFFER_TOO_SMALL;\n"
                                << "  std::memcpy(dst, vp, sizeof(Raw0State)); return AE_V3_OK;\n"
                                << "}\n"
                                << "int loadSt(void* vp, const uint8_t* src, uint32_t len) {\n"
                                << "  if (len != sizeof(Raw0State)) return AE_V3_ERR_CORRUPT_STATE;\n"
                                << "  std::memcpy(vp, src, sizeof(Raw0State)); return AE_V3_OK;\n"
                                << "}\n"
                                << "const char* outcomeName(uint32_t) { return \"NONE\"; }\n"
                                << "} // namespace\n"
                                << "extern \"C\" const AeGameV3* ae_game_v3_entry(void) {\n"
                                << "  static AeGameV3 g{};\n"
                                << "  g.abi_version = AE_ABI_VERSION_3; g.struct_size = sizeof(AeGameV3);\n"
                                << "  g.layout_hash = ae_abi_v3_compute_layout_hash();\n"
                                << "  g.state_bytes = sizeof(Raw0State); g.state_align = alignof(Raw0State);\n"
                                << "  g.state_schema_version = 1u; g.max_entities = 4u; g.max_events_per_tick = 4u; g.l3_cell_count = 1u;\n"
                                << "  g.get_spec = getSpec; g.create_v3 = createV3; g.destroy = destroyV3;\n"
                                << "  g.step_v3 = stepV3; g.extract_entities = extractEnt;\n"
                                << "  g.save_state = saveSt; g.load_state = loadSt; g.get_outcome_name = outcomeName;\n"
                                << "  return &g;\n"
                                << "}\n";
                            ofs.close();
                            auto cc = runCmd({cxxCompiler, "-shared", "-fPIC", "-std=c++23", "-O2",
                                              "-I" + coreInc, cppPath.string(), "-o", soPath.string()});
                            require(cc.rc == 0 && fs::exists(soPath),
                                    "[5e-xii] compiling mini_raw0_diff plugin failed: " + cc.out);
                        };
                        const fs::path raw0ASo = finDir / "libmini_raw0_a.so";
                        const fs::path raw0BSo = finDir / "libmini_raw0_b.so";
                        writeRaw0Plugin(finDir / "mini_raw0_a.cpp", raw0ASo, 0u, 3ULL);
                        writeRaw0Plugin(finDir / "mini_raw0_b.cpp", raw0BSo, 1u, 4ULL);

                        auto hasChannel = [](const Json& j, const std::string& ch) {
                            const auto& arr = j.at("first_divergent_channels").asArray();
                            for (const auto& item : arr) {
                                if (item.asString() == ch) return true;
                            }
                            return false;
                        };

                        auto writeEmptyTape = [&](const fs::path& tapPath, uint32_t tickCount) {
                            ae::session::TapeV3 t{};
                            std::memcpy(t.header.magic, AE_INPUT_TAPE_V3_MAGIC, 8);
                            t.header.version     = AE_INPUT_TAPE_V3_VERSION;
                            t.header.tick_hz     = 60u;
                            t.header.seed        = 13ULL;
                            t.header.layout_hash = ae_abi_v3_compute_layout_hash();
                            t.header.tick_count  = tickCount;
                            t.header.speed_num   = 1u;
                            t.header.speed_den   = 1u;
                            std::snprintf(t.header.game_id, sizeof(t.header.game_id), "mini_raw0_diff");
                            t.write(tapPath.string());
                        };

                        // 0-tick and 1-tick convergence: only state_bytes diverges at tick 0 (state_hash_diverged == false).
                        for (uint32_t nTicks : {0u, 1u}) {
                            const fs::path tap = finDir / ("raw0_" + std::to_string(nTicks) + "tick.aei3");
                            writeEmptyTape(tap, nTicks);
                            DiffOptions draw0{};
                            draw0.before_plugin_path = raw0ASo.string();
                            draw0.after_plugin_path  = raw0BSo.string();
                            draw0.tape_path          = tap.string();
                            draw0.ticks              = nTicks;
                            draw0.has_explicit_ticks = true;
                            const DiffResult drRaw0 = runCausalDiffFromPaths(draw0);
                            const Json jRaw0 = diffResultToJson(drRaw0);
                            require(!drRaw0.identical && drRaw0.has_first_divergent_tick &&
                                        drRaw0.first_divergent_tick == 0u &&
                                        drRaw0.state_bytes_diverged && drRaw0.state_bytes_diff_tick == 0u &&
                                        !drRaw0.state_hash_diverged,
                                    "[5e-xii] tape-mode diff must attribute tick-0 raw mismatch solely to state_bytes");
                            require(hasChannel(jRaw0, "state_bytes") && !hasChannel(jRaw0, "state_hash") &&
                                        jRaw0.at("state_hash_diff").isNull(),
                                    "[5e-xii] JSON first_divergent_channels must contain state_bytes and not state_hash");
                        }

                        // (5e-xiii) 2-tick tape: tick-0 raw bytes differ (equal extract_entities hash 1),
                        //           step 0 converges (equal bytes and hash 2), step 1 diverges summary hash (3 vs 4).
                        //           Tick-0 first_divergent_channels MUST contain only state_bytes (not state_hash),
                        //           while state_hash_diverged == true at state_hash_diff_tick == 1.
                        {
                            const fs::path tap2 = finDir / "raw0_2tick.aei3";
                            writeEmptyTape(tap2, 2u);
                            DiffOptions draw2{};
                            draw2.before_plugin_path = raw0ASo.string();
                            draw2.after_plugin_path  = raw0BSo.string();
                            draw2.tape_path          = tap2.string();
                            draw2.ticks              = 2u;
                            draw2.has_explicit_ticks = true;
                            const DiffResult dr2 = runCausalDiffFromPaths(draw2);
                            const Json j2 = diffResultToJson(dr2);
                            require(!dr2.identical && dr2.has_first_divergent_tick && dr2.first_divergent_tick == 0u &&
                                        dr2.state_bytes_diverged && dr2.state_bytes_diff_tick == 0u &&
                                        dr2.state_hash_diverged && dr2.state_hash_diff_tick == 1u,
                                    "[5e-xiii] later step-1 state_hash divergence must not be pinned to tick 0");
                            require(j2.at("first_divergent_tick").asInt() == 0 &&
                                        hasChannel(j2, "state_bytes") && !hasChannel(j2, "state_hash") &&
                                        !j2.at("state_hash_diff").isNull() &&
                                        j2.at("state_hash_diff").at("tick").asInt() == 1,
                                    "[5e-xiii] JSON must keep tick-0 channels=[state_bytes] and state_hash_diff.tick=1");
                        }

                        // (5e-xiv) Zero-step fork-patch with build_frame == NULL plugin on tick-0 and tick-5 snapshots
                        //          MUST emit render_tick == fork_from_tick (0 and 5, never -1 or 4) while keeping
                        //          has_captured_render_frames == false.
                        {
                            const fs::path snap0 = finDir / "raw0_tick0.lss2";
                            const fs::path snap5 = finDir / "raw0_tick5.lss2";
                            {
                                auto pNoBf = ae::session::PluginV3::load(raw0ASo.string());
                                ae::session::StepperV3 stNoBf(pNoBf, 13ULL);
                                stNoBf.save().write(snap0.string());
                                for (int k = 0; k < 5; ++k) {
                                    (void)stNoBf.stepCommitted({}, {}, ae_host_speed_v3_make(1u, 1u));
                                }
                                require(stNoBf.lastCommitted().tick == 5u, "[5e-xiv] expected tick 5 snapshot");
                                stNoBf.save().write(snap5.string());
                            }
                            for (const auto& [snapPath, expectedTick] :
                                 std::vector<std::pair<fs::path, int64_t>>{{snap0, 0}, {snap5, 5}}) {
                                DiffOptions dNoBf{};
                                dNoBf.before_plugin_path    = raw0ASo.string();
                                dNoBf.after_plugin_path     = raw0ASo.string();
                                dNoBf.snapshot_path         = snapPath.string();
                                dNoBf.fork_window_ticks     = 0u;
                                dNoBf.ticks                 = 0u;
                                dNoBf.has_explicit_ticks    = true;
                                dNoBf.seed                  = 13ULL;
                                dNoBf.has_explicit_seed     = true;
                                dNoBf.capture_render_frames = true;
                                const DiffResult rNoBf = runCausalDiffFromPaths(dNoBf);
                                require(rNoBf.identical && rNoBf.ticks_executed == 0u &&
                                            !rNoBf.has_captured_render_frames &&
                                            rNoBf.effective_render_tick == static_cast<uint64_t>(expectedTick),
                                        "[5e-xiv] zero-step snapshot diff without build_frame must keep effective_render_tick == start_tick");

                                const fs::path fpJson = finDir / ("fp_nobf_t" + std::to_string(expectedTick) + ".json");
                                auto pFpNoBf = runCmd({reifyBin, "fork-patch",
                                                       "--before", raw0ASo.string(),
                                                       "--after", raw0ASo.string(),
                                                       "--snapshot", snapPath.string(),
                                                       "--window", "0", "--no-gpu",
                                                       "--json-out", fpJson.string()});
                                require(pFpNoBf.rc == 0 && fs::exists(fpJson),
                                        "[5e-xiv] fork-patch --window 0 --no-gpu failed: " + pFpNoBf.out);
                                const Json jFp = Json::parseFile(fpJson.string());
                                require(jFp.at("render_tick").asInt() == expectedTick &&
                                            jFp.at("fork_from_tick").asInt() == expectedTick &&
                                            jFp.at("window_ticks").asInt() == 0,
                                        "[5e-xiv] fork-patch render_tick mismatch for tick " +
                                            std::to_string(expectedTick) + ": " + jFp.at("render_tick").dump());
                            }
                        }
                    }
                }
            }
        }

        std::cout << "[PASS] [5] 10,000-tick LSS2 + 120-tick WAL 0-bit parity, AE_EXEC_FINISHED parity & 6 hostile checks PASS\n";
    }

    fs::remove_all(workRoot, ec);
    std::cout << "=== ALL C05 SCHEMA + WAL EXIT GATES PASSED (5/5) ===\n";
    return 0;
}
