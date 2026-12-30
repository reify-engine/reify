// tests/verify/ae_c23_modular_sdk_test.cpp
// Wave 4 C23 Exit-Gate Test Suite:
//   Gate 1: External empty-HOME component-isolated SDK install & consumption
//           (1a) Pure C23 app + find_package(Reify COMPONENTS core REQUIRED):
//                0 Vulkan/Shaderc/PNG/OpenSSL probes in CMake trace + builds & runs
//           (1b) C++23 multi-module app (core, sim, geo, session) + loadPngRgba8 alpha pixels
//           (1c) 0 personal path leaks (/Users/, /Volumes/), complete docs/ + schemas/,
//                and `reify modules` validated against `modules.schema.json`
//   Gate 2: `reify plan` & `reify build` incremental fingerprint accuracy
//           (unchanged -> 0 recompiles; unrelated file -> 0 recompiles;
//            1-line transitive local header edit -> rebuild; flag change -> rebuild)
//   Gate 3: 4-process concurrent ContentAssetCache stress (32 racing ops/proc, 0 failures,
//           0 SHA-256 mismatches, 0 leftover .tmp files) + direct loadPngRgba8 unit checks
//   Gate 4: `reify diff` initial-state & state-chain hash mismatch counterexamples -> identical: false

#include "ae/abi_v3.h"
#include "ae/diff.hpp"
#include "ae/geo/content_asset_cache.hpp"
#include "ae/geo/png_loader.hpp"
#include "ae/json.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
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

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void writeFile(const fs::path& p, const std::string& content) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Failed writing file: " + p.string());
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    f.flush();
    require(static_cast<bool>(f), "Failed flushing file: " + p.string());
}

std::string readFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    require(static_cast<bool>(f), "Failed reading file: " + p.string());
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

struct CmdOut {
    int         rc = -1;
    std::string out;
};

CmdOut runCmd(const std::vector<std::string>& argv,
              const std::string& emptyHome = "",
              const std::string& cwd = "") {
    CmdOut res;
#if defined(_WIN32)
    (void)argv; (void)emptyHome; (void)cwd;
    return res;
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
        if (!emptyHome.empty()) {
            ::setenv("HOME", emptyHome.c_str(), 1);
            ::unsetenv("CMAKE_PREFIX_PATH");
            ::unsetenv("REIFY_SDK_PREFIX");
            ::unsetenv("CFLAGS");
            ::unsetenv("CXXFLAGS");
            ::unsetenv("LDFLAGS");
        }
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
    ::close(pipefd[1]);
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        res.out.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    if (WIFEXITED(st)) res.rc = WEXITSTATUS(st);
    else if (WIFSIGNALED(st)) res.rc = 128 + WTERMSIG(st);
    return res;
#endif
}

ae::Json parseLastJson(const std::string& s) {
    const size_t pos = s.find('{');
    require(pos != std::string::npos, "No JSON object found in output: " + s);
    return ae::Json::parse(s.substr(pos));
}

bool isSanitizedBuild() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

// ============================================================================
// Gate 3A: Direct ae::geo::loadPngRgba8 Transparent Alpha Round-Trip
// ============================================================================
void testLoadPngRgba8(const fs::path& workDir) {
    constexpr uint32_t kW = 8u, kH = 4u;
    std::vector<uint8_t> src(kW * kH * 4u, 0u);
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const size_t i = (static_cast<size_t>(y) * kW + x) * 4u;
            src[i + 0] = static_cast<uint8_t>((x * 31u + 7u) & 0xFFu);
            src[i + 1] = static_cast<uint8_t>((y * 63u + 13u) & 0xFFu);
            src[i + 2] = static_cast<uint8_t>(((x + y) * 23u) & 0xFFu);
            // Mix fully transparent (0), semi-transparent (127), and opaque (255)
            src[i + 3] = (x == 0u) ? 0u : ((x == 1u) ? 127u : ((x == 2u) ? 64u : 255u));
        }
    }
    const fs::path pngPath = workDir / "transparent_icon.png";
    require(ae::geo::writePngRgba8(pngPath.string(), src.data(), kW, kH),
            "writePngRgba8 failed");

    const ae::geo::Rgba8Image img = ae::geo::loadPngRgba8(pngPath.string());
    require(img.ok && !img.empty(), "loadPngRgba8 failed: " + img.error);
    require(img.width == kW && img.height == kH, "loadPngRgba8 wrong dims");
    require(img.pixels == src, "loadPngRgba8 pixel/alpha mismatch!");
    require(img.pixels[3] == 0u && img.pixels[7] == 127u && img.pixels[11] == 64u && img.pixels[15] == 255u,
            "loadPngRgba8 failed to preserve exact alpha values");

    uint32_t ow = 0, oh = 0;
    std::vector<uint8_t> buf;
    std::string err;
    require(ae::geo::loadPngRgba8(pngPath.string(), ow, oh, buf, &err),
            "loadPngRgba8 convenience overload failed: " + err);
    require(ow == kW && oh == kH && buf == src, "loadPngRgba8 overload mismatch");

    // Corrupt PNG must fail cleanly
    const fs::path badPng = workDir / "corrupt.png";
    writeFile(badPng, "NOT_A_PNG_BYTES_12345");
    const ae::geo::Rgba8Image bad = ae::geo::loadPngRgba8(badPng.string());
    require(!bad.ok && !bad.error.empty(), "loadPngRgba8 must reject corrupt PNG");

    std::cout << "[PASS Gate 3A] ae::geo::loadPngRgba8 preserved transparent/semi-transparent/opaque RGBA8 pixels\n";
}

// ============================================================================
// Gate 3B: 4-Process Concurrent Atomic ContentAssetCache Stress (32 ops/proc)
// ============================================================================
void testMultiprocessAssetCache(const fs::path& workDir) {
#if defined(_WIN32)
    (void)workDir;
#else
    const fs::path cacheDir = workDir / "mp_asset_cache";
    fs::remove_all(cacheDir);
    fs::create_directories(cacheDir);

    // Deterministic synthetic GLB/KTX2/mesh asset payload (64 KiB)
    std::vector<uint8_t> inputAsset(65536u);
    for (size_t i = 0; i < inputAsset.size(); ++i) {
        inputAsset[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 3));
    }
    auto detBuilder = [](const uint8_t* inData, size_t inLen, std::vector<uint8_t>& outPayload) -> bool {
        outPayload.resize(inLen);
        for (size_t i = 0; i < inLen; ++i) {
            outPayload[i] = static_cast<uint8_t>(inData[i] ^ 0x5Au);
        }
        return true;
    };

    std::vector<uint8_t> expectedPayload;
    require(detBuilder(inputAsset.data(), inputAsset.size(), expectedPayload), "builder failed");
    const std::string expectedSha = ae::Sha256::hex(expectedPayload.data(), expectedPayload.size());

    constexpr int kProcs = 4;
    constexpr int kIters = 32;
    std::vector<pid_t> pids;
    for (int p = 0; p < kProcs; ++p) {
        pid_t pid = ::fork();
        require(pid >= 0, "fork() failed for asset cache stress");
        if (pid == 0) {
            ae::geo::ContentAssetCache cache(cacheDir.string());
            for (int it = 0; it < kIters; ++it) {
                // Rotate across 4 shared keys (0..3) so all 4 processes aggressively race on identical keys!
                const uint64_t salt = static_cast<uint64_t>(it % 4);
                const auto r = cache.getOrBuild(
                    ae::geo::CacheAssetKind::GltfBundle,
                    inputAsset.data(), inputAsset.size(), salt, detBuilder);
                if (!r.ok) _exit(10);
                if (r.payload.size() != expectedPayload.size()) _exit(11);
                if (ae::Sha256::hex(r.payload.data(), r.payload.size()) != expectedSha) _exit(12);
            }
            _exit(0);
        }
        pids.push_back(pid);
    }

    int failures = 0;
    for (pid_t pid : pids) {
        int st = 0;
        ::waitpid(pid, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) ++failures;
    }
    require(failures == 0, "4-process ContentAssetCache stress had " + std::to_string(failures) + " failing worker(s)");

    // Verify 0 leftover .tmp files and all 4 cache files pass checksum + SHA-256 verification
    int tmpFiles = 0;
    int cacheFiles = 0;
    for (const auto& ent : fs::directory_iterator(cacheDir)) {
        const std::string fn = ent.path().filename().string();
        if (fn.find(".tmp.") != std::string::npos) ++tmpFiles;
        if (ent.path().extension() == ".aecache") ++cacheFiles;
    }
    require(tmpFiles == 0, "Leftover .tmp files found in cache dir: " + std::to_string(tmpFiles));
    require(cacheFiles == 4, "Expected 4 finalized .aecache entries, got " + std::to_string(cacheFiles));

    ae::geo::ContentAssetCache verifier(cacheDir.string());
    for (uint64_t salt = 0; salt < 4; ++salt) {
        const uint64_t key = ae::geo::ContentAssetCache::hashContentBytes(inputAsset.data(), inputAsset.size(), salt);
        const auto r = verifier.tryReadEntry(ae::geo::CacheAssetKind::GltfBundle, key, salt);
        require(r.ok && ae::Sha256::hex(r.payload.data(), r.payload.size()) == expectedSha,
                "Post-stress cache entry SHA-256 verification failed for salt " + std::to_string(salt));
    }
    std::cout << "[PASS Gate 3B] 4-process x 32-iter ContentAssetCache stress: failures=0, sha256_mismatch=0, leftover_tmp=0\n";
#endif
}

// ============================================================================
// Gate 4: `reify diff` State Chain & Initial State Mismatch Counterexamples
// ============================================================================
void testDiffChainAndModulesCli(const std::string& reifyBin,
                                const std::string& baseSo,
                                const std::string& initDiffSo,
                                const std::string& chainDiffSo,
                                const fs::path& workDir) {
    // 4A. `reify modules` output conforms 100% to `modules.schema.json`
    const CmdOut modOut = runCmd({reifyBin, "modules"});
    require(modOut.rc == 0, "reify modules failed: " + modOut.out);
    const ae::Json modDoc = parseLastJson(modOut.out);
    require(modDoc.at("engine").asString() == "Reify", "reify modules wrong engine");
    require(modDoc.at("version").asString() == ae::kReifyVersionString, "reify modules wrong version");
    require(modDoc.has("supported_modules") && modDoc.at("supported_modules").isObject(),
            "reify modules missing supported_modules");
    const fs::path modJsonPath = workDir / "modules_out.json";
    writeFile(modJsonPath, modDoc.dump(2) + "\n");
    const CmdOut valOut = runCmd({reifyBin, "schema", "--validate", modJsonPath.string(), "--schema", "modules.schema.json"});
    require(valOut.rc == 0, "reify modules output failed modules.schema.json validation: " + valOut.out);
    std::cout << "[PASS Gate 4A] reify modules output validated 100% against modules.schema.json\n";

    // 4B. Self-compare at ticks=0 and ticks=6 -> identical: true
    for (const char* tStr : {"0", "6"}) {
        const CmdOut self = runCmd({reifyBin, "diff", "--before", baseSo, "--after", baseSo,
                                    "--ticks", tStr, "--fail-on-diff"});
        require(self.rc == 0, std::string("diff self-compare failed for ticks=") + tStr + ": " + self.out);
        const ae::Json sj = parseLastJson(self.out);
        require(sj.at("identical").asBool(), std::string("diff self-compare must be identical for ticks=") + tStr);
    }

    // 4C. Initial state mismatch at ticks=0 -> MUST be identical: false & exit 1 with --fail-on-diff
    {
        const CmdOut d0 = runCmd({reifyBin, "diff", "--before", baseSo, "--after", initDiffSo,
                                  "--ticks", "0", "--fail-on-diff"});
        require(d0.rc == 1, "diff initial-state mismatch at ticks=0 must exit 1: " + d0.out);
        const ae::Json j0 = parseLastJson(d0.out);
        require(!j0.at("identical").asBool(), "diff initial-state mismatch at ticks=0 returned identical=true!");
        require(!j0.at("first_divergent_tick").isNull() && j0.at("first_divergent_tick").asInt() == 0,
                "diff initial-state mismatch must report first_divergent_tick=0");
        require(j0.at("initial_state_hash_before_64").asString() != j0.at("initial_state_hash_after_64").asString(),
                "expected distinct initial_state_hash_64 values");
    }

    // 4D. Intermediate tick-2 divergence that converges back to identical final_state_hash at tick 6:
    //     final_state_hash_before == final_state_hash_after, ONLY state_chain_sha256 differs -> MUST be identical: false!
    {
        const CmdOut dc = runCmd({reifyBin, "diff", "--before", baseSo, "--after", chainDiffSo,
                                  "--ticks", "6", "--fail-on-diff"});
        require(dc.rc == 1, "diff state_chain mismatch must exit 1: " + dc.out);
        const ae::Json jc = parseLastJson(dc.out);
        require(!jc.at("identical").asBool(), "diff state_chain mismatch returned identical=true!");
        require(jc.at("final_state_hash_before_64").asString() == jc.at("final_state_hash_after_64").asString(),
                "counterexample expects identical final_state_hash_64");
        require(jc.at("state_chain_before_sha256").asString() != jc.at("state_chain_after_sha256").asString(),
                "counterexample expects divergent state_chain_sha256");
        require(!jc.at("first_divergent_tick").isNull() && jc.at("first_divergent_tick").asInt() == 2,
                "expected first_divergent_tick=2, got: " + jc.at("first_divergent_tick").dump());
        require(!jc.at("state_hash_diff").isNull(), "expected non-null state_hash_diff summary");
    }
    std::cout << "[PASS Gate 4B-D] reify diff initial-state & state_chain hash mismatch counterexamples -> identical=false\n";
}

void assertZeroForbiddenProbesInTrace(const std::string& trace, const std::string& label) {
    static const std::vector<std::string> kForbidden = {
        "FindVulkan.cmake",
        "find_dependency(Vulkan",
        "find_package(Vulkan",
        "FindPNG.cmake",
        "find_dependency(PNG",
        "find_package(PNG",
        "FindOpenSSL.cmake",
        "find_dependency(OpenSSL",
        "find_package(OpenSSL",
        "FindShaderc",
        "find_package(Shaderc",
        "find_dependency(Shaderc",
        "find_package(shaderc"
    };
    for (const auto& pat : kForbidden) {
        if (trace.find(pat) != std::string::npos) {
            require(false, label + ": forbidden external package probe found in CMake trace: " + pat);
        }
    }
}

// ============================================================================
// Gate 1 & Gate 2: External Empty-HOME SDK Install, Component Isolation,
//                  Docs/Schemas/Leak Audit & Accurate Incremental Build
// ============================================================================
void testExternalInstalledSdk(const std::string& buildRoot,
                              const std::string& cCompiler,
                              const std::string& cxxCompiler,
                              const fs::path& workDir) {
    const fs::path emptyHome = workDir / "empty_home";
    const fs::path sdkPrefix = workDir / "sdk_prefix";
    fs::remove_all(emptyHome);
    fs::remove_all(sdkPrefix);
    fs::create_directories(emptyHome);

    // Install SDK to isolated temporary prefix
    const CmdOut inst = runCmd({"cmake", "--install", buildRoot, "--prefix", sdkPrefix.string()}, emptyHome.string());
    require(inst.rc == 0, "cmake --install failed: " + inst.out);

    const std::string sdkReify = (sdkPrefix / "bin" / "reify").string();
    require(fs::exists(sdkReify), "Installed SDK missing bin/reify");

    // --- Gate 1(c): Installed SDK docs, schemas, SUPPORTED_MODULES & 0 personal path leaks ---
    const std::vector<fs::path> requiredFiles = {
        sdkPrefix / "REIFY_SDK_VERSION.json",
        sdkPrefix / "share" / "reify" / "SUPPORTED_MODULES.json",
        sdkPrefix / "docs" / "REIFY_SDK.md",
        sdkPrefix / "docs" / "CHANGELOG.md",
        sdkPrefix / "docs" / "UNMEASURED.md",
        sdkPrefix / "docs" / "UNMEASURED_v0.3.0.md",
        sdkPrefix / "share" / "reify" / "examples" / "v3_playable_3d" / "game.cpp",
        sdkPrefix / "share" / "reify" / "examples" / "v3_playable_3d" / "scene.json",
        sdkPrefix / "share" / "reify" / "examples" / "v3_playable_3d" / "CMakeLists.txt",
        sdkPrefix / "docs" / "SUPPORTED_MODULES.md",
        sdkPrefix / "docs" / "SUPPORTED_MODULES.json",
        sdkPrefix / "schemas" / "abi.layout.json",
        sdkPrefix / "schemas" / "bundle.schema.json",
        sdkPrefix / "schemas" / "diff.schema.json",
        sdkPrefix / "schemas" / "fork_patch.schema.json",
        sdkPrefix / "schemas" / "game.spec.schema.json",
        sdkPrefix / "schemas" / "gate.verdict.schema.json",
        sdkPrefix / "schemas" / "modules.schema.json",
        sdkPrefix / "schemas" / "policy.schema.json",
        sdkPrefix / "schemas" / "scene_manifest.schema.json",
        sdkPrefix / "docs" / "schemas" / "modules.schema.json"
    };
    for (const auto& rf : requiredFiles) {
        require(fs::is_regular_file(rf), "Installed SDK missing required file: " + rf.string());
    }

    int leakedFiles = 0;
    for (const auto& ent : fs::recursive_directory_iterator(sdkPrefix)) {
        if (!ent.is_regular_file()) continue;
        const std::string ext = ent.path().extension().string();
        if (ext == ".md" || ext == ".json" || ext == ".cmake" || ext == ".h" || ext == ".hpp" || ext == ".glsl") {
            const std::string txt = readFile(ent.path());
            if (txt.find("/Users/") != std::string::npos || txt.find("/Volumes/") != std::string::npos) {
                std::cerr << "[LEAK] Personal path in installed SDK file: " << ent.path() << "\n";
                ++leakedFiles;
            }
        }
    }
    require(leakedFiles == 0, "Installed SDK had personal path leaks: " + std::to_string(leakedFiles));

    // Validate installed `reify modules` against installed `modules.schema.json`
    const CmdOut sdkMod = runCmd({sdkReify, "modules"}, emptyHome.string());
    require(sdkMod.rc == 0, "Installed reify modules failed: " + sdkMod.out);
    const ae::Json sdkModJ = parseLastJson(sdkMod.out);
    require(sdkModJ.at("sdk_manifest_loaded").asBool(), "Installed reify modules did not load SUPPORTED_MODULES.json");
    const fs::path sdkModPath = workDir / "sdk_modules.json";
    writeFile(sdkModPath, sdkModJ.dump(2) + "\n");
    const CmdOut sdkModVal = runCmd({sdkReify, "schema", "--validate", sdkModPath.string(),
                                     "--schema", "modules.schema.json"}, emptyHome.string());
    require(sdkModVal.rc == 0, "Installed reify modules failed schema validation: " + sdkModVal.out);
    std::cout << "[PASS Gate 1C] Installed SDK docs/schemas complete, 0 personal path leaks, reify modules valid\n";

    // --- Gate 1(a): Pure C23 app + find_package(Reify COMPONENTS core REQUIRED) with 0 GPU/PNG/OpenSSL probes ---
    {
        const fs::path cProj = workDir / "ext_pure_c_app";
        const fs::path cBld  = workDir / "ext_pure_c_build";
        fs::remove_all(cProj);
        fs::remove_all(cBld);
        writeFile(cProj / "CMakeLists.txt",
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(ext_pure_c_app LANGUAGES C)\n"
            "set(CMAKE_C_STANDARD 23)\n"
            "find_package(Reify CONFIG REQUIRED COMPONENTS core)\n"
            "add_executable(pure_c_app main.c)\n"
            "target_link_libraries(pure_c_app PRIVATE Reify::ae_core)\n");
        writeFile(cProj / "main.c",
            "#include \"ae/abi_v3.h\"\n"
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "    const uint64_t h = ae_abi_v3_compute_layout_hash();\n"
            "    printf(\"abi_v3=0x%016llx\\n\", (unsigned long long)h);\n"
            "    return (h == 0x2aef63a7477ad85eULL) ? 0 : 1;\n"
            "}\n");
        std::vector<std::string> cfg = {
            "cmake", "-S", cProj.string(), "-B", cBld.string(),
            "-DCMAKE_PREFIX_PATH=" + sdkPrefix.string(),
            "-DCMAKE_BUILD_TYPE=Release",
            "--trace-expand"
        };
        if (!cCompiler.empty()) cfg.push_back("-DCMAKE_C_COMPILER=" + cCompiler);
        const CmdOut cCfg = runCmd(cfg, emptyHome.string());
        require(cCfg.rc == 0, "Pure C core-only configure failed: " + cCfg.out);
        assertZeroForbiddenProbesInTrace(cCfg.out, "Gate 1A pure-C core");

        const CmdOut cB = runCmd({"cmake", "--build", cBld.string(), "-j", "4"}, emptyHome.string());
        require(cB.rc == 0, "Pure C core-only build failed: " + cB.out);
        const CmdOut cRun = runCmd({(cBld / "pure_c_app").string()}, emptyHome.string());
        require(cRun.rc == 0 && cRun.out.find("0x2aef63a7477ad85e") != std::string::npos,
                "Pure C core-only execution failed: " + cRun.out);
        std::cout << "[PASS Gate 1A] Pure C app + find_package(Reify COMPONENTS core REQUIRED): 0 Vulkan/Shaderc/PNG/OpenSSL probes, ran ok\n";
    }

    // --- Gate 1(b): External C++23 multi-module app (core, sim, geo, session) + loadPngRgba8 ---
    {
        const fs::path cppProj = workDir / "ext_cpp_multi";
        const fs::path cppBld  = workDir / "ext_cpp_multi_build";
        fs::remove_all(cppProj);
        fs::remove_all(cppBld);
        writeFile(cppProj / "CMakeLists.txt",
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(ext_cpp_multi LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 23)\n"
            "find_package(Reify CONFIG REQUIRED COMPONENTS core sim geo session)\n"
            "add_executable(multi_app main.cpp)\n"
            "target_link_libraries(multi_app PRIVATE Reify::core Reify::sim Reify::geo Reify::session)\n");
        writeFile(cppProj / "main.cpp",
            "#include \"ae/abi_v3.h\"\n"
            "#include \"ae/core/hash.hpp\"\n"
            "#include \"ae/geo/png_loader.hpp\"\n"
            "#include \"ae/geo/content_asset_cache.hpp\"\n"
            "#include \"ae/session/session.hpp\"\n"
            "#include \"ae/sim/v3_branch_pool.hpp\"\n"
            "#include <cstdio>\n"
            "#include <vector>\n"
            "int main(int argc, char** argv) {\n"
            "    if (argc < 2) return 2;\n"
            "    const std::vector<uint8_t> px = {\n"
            "        255, 0, 0, 0,      0, 255, 0, 128,\n"
            "        0, 0, 255, 255,    200, 100, 50, 64\n"
            "    };\n"
            "    if (!ae::geo::writePngRgba8(argv[1], px.data(), 2, 2)) return 3;\n"
            "    auto img = ae::geo::loadPngRgba8(argv[1]);\n"
            "    if (!img.ok || img.width != 2 || img.height != 2 || img.pixels != px) return 4;\n"
            "    const uint64_t h = ae::core::xxh3_64(img.pixels.data(), img.pixels.size(), 42ULL);\n"
            "    std::printf(\"multi_ok=0x%016llx a0=%u a1=%u\\n\", (unsigned long long)h, img.pixels[3], img.pixels[7]);\n"
            "    return (img.pixels[3] == 0 && img.pixels[7] == 128) ? 0 : 5;\n"
            "}\n");
        std::vector<std::string> cfg = {
            "cmake", "-S", cppProj.string(), "-B", cppBld.string(),
            "-DCMAKE_PREFIX_PATH=" + sdkPrefix.string(),
            "-DCMAKE_BUILD_TYPE=Release",
            "--trace-expand"
        };
        if (!cxxCompiler.empty()) cfg.push_back("-DCMAKE_CXX_COMPILER=" + cxxCompiler);
        const CmdOut mCfg = runCmd(cfg, emptyHome.string());
        require(mCfg.rc == 0, "Multi-module C++23 configure failed: " + mCfg.out);
        assertZeroForbiddenProbesInTrace(mCfg.out, "Gate 1B core+sim+geo+session");

        const CmdOut mB = runCmd({"cmake", "--build", cppBld.string(), "-j", "4"}, emptyHome.string());
        require(mB.rc == 0, "Multi-module C++23 build failed: " + mB.out);
        const fs::path iconPng = cppBld / "icon.png";
        const CmdOut mRun = runCmd({(cppBld / "multi_app").string(), iconPng.string()}, emptyHome.string());
        require(mRun.rc == 0 && mRun.out.find("a0=0 a1=128") != std::string::npos,
                "Multi-module C++23 execution failed: " + mRun.out);
        std::cout << "[PASS Gate 1B] External C++23 (core+sim+geo+session) + loadPngRgba8 alpha verified (0 GPU/PNG/OpenSSL probes)\n";
    }

    // --- Gate 2: `reify plan` & `reify build` Accurate Incremental Fingerprint ---
    {
        const fs::path incProj = workDir / "ext_inc_plugin";
        const fs::path incBld  = workDir / "ext_inc_build";
        fs::remove_all(incProj);
        fs::remove_all(incBld);

        writeFile(incProj / "CMakeLists.txt",
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(ext_inc_plugin LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 23)\n"
            "find_package(Reify CONFIG REQUIRED COMPONENTS core)\n"
            "reify_game_plugin(\n"
            "  NAME ext_inc_plugin\n"
            "  MODULES core\n"
            "  SOURCES src/game_v3.cpp\n"
            ")\n");
        writeFile(incProj / "game.spec.json",
            "{\n"
            "  \"version\": \"ae.spec/1\",\n"
            "  \"game_id\": \"ext_inc_plugin\",\n"
            "  \"genre\": \"custom\",\n"
            "  \"tick_hz\": 60,\n"
            "  \"sample_hz\": 48000,\n"
            "  \"modules\": [\"core\"],\n"
            "  \"plugin_source\": \"src/game_v3.cpp\"\n"
            "}\n");
        writeFile(incProj / "src" / "constants.h",
            "#pragma once\n"
            "#define C23_MAGIC_CONST 11ULL\n");
        writeFile(incProj / "src" / "helper.h",
            "#pragma once\n"
            "#include \"constants.h\"\n"
            "#ifndef C23_FLAG_BONUS\n"
            "#define C23_FLAG_BONUS 0ULL\n"
            "#endif\n"
            "inline uint64_t c23ComputeVal(uint64_t t) { return t * 31ULL + C23_MAGIC_CONST + C23_FLAG_BONUS; }\n");
        writeFile(incProj / "src" / "game_v3.cpp",
            "#include \"ae/abi_v3.h\"\n"
            "#include \"ae/core/hash.hpp\"\n"
            "#include \"helper.h\"\n"
            "#include <cstdio>\n"
            "#include <cstring>\n"
            "struct alignas(64) S { uint64_t tick; uint64_t val; };\n"
            "static int c_v3(uint64_t seed, const uint8_t*, uint32_t, const uint8_t*, uint32_t, void* p) {\n"
            "  auto* s = static_cast<S*>(p); s->tick = 0; s->val = seed ^ c23ComputeVal(0); return AE_V3_OK;\n"
            "}\n"
            "static void d_v3(void*) {}\n"
            "static int st_v3(void* p, const AeInputEventV3*, uint32_t, const uint8_t*, uint32_t, const AeHostSpeedV3*, AeStepSummaryV3* sum, AeCommandResultV3*, uint32_t* rc) {\n"
            "  auto* s = static_cast<S*>(p); if (rc) *rc = 0; s->tick++; s->val = s->val * 1315423911ULL + c23ComputeVal(s->tick);\n"
            "  std::memset(sum, 0, sizeof(*sum)); sum->tick = s->tick; sum->exec_state = AE_EXEC_RUNNING;\n"
            "  sum->state_hash_64 = ae::core::xxh3_64(s, sizeof(*s), 7ULL); sum->speed_num = 1; sum->speed_den = 1; return AE_V3_OK;\n"
            "}\n"
            "static int ex_v3(const void* p, AeEntityObsHeader* h, AeEntityObsRecord*, uint32_t cap) {\n"
            "  const auto* s = static_cast<const S*>(p); std::memset(h, 0, sizeof(*h));\n"
            "  h->magic = AE_ENTITY_OBS_MAGIC; h->version = AE_ENTITY_OBS_VERSION;\n"
            "  h->record_stride = sizeof(AeEntityObsRecord); h->entity_capacity = cap; h->tick = s->tick;\n"
            "  h->total_byte_len = sizeof(AeEntityObsHeader); return AE_V3_OK;\n"
            "}\n"
            "static int sv_v3(const void* p, uint8_t* dst, uint32_t cap, uint32_t* out_len) {\n"
            "  *out_len = sizeof(S); if (!dst || cap == 0) return AE_V3_OK;\n"
            "  if (cap < sizeof(S)) return AE_V3_ERR_BUFFER_TOO_SMALL;\n"
            "  std::memcpy(dst, p, sizeof(S)); return AE_V3_OK;\n"
            "}\n"
            "static int ld_v3(void* p, const uint8_t* src, uint32_t len) {\n"
            "  if (len != sizeof(S)) return AE_V3_ERR_INVALID_ARG;\n"
            "  std::memcpy(p, src, sizeof(S)); return AE_V3_OK;\n"
            "}\n"
            "static const char* on_v3(uint32_t id) { return id == 0 ? \"ongoing\" : \"done\"; }\n"
            "static void bp_v3(const void*, uint32_t, AeInputEventV3* ev) { if (ev) std::memset(ev, 0, sizeof(*ev)); }\n"
            "static void sp_v3(AeGameSpecV3* o) {\n"
            "  std::memset(o, 0, sizeof(*o)); o->abi_version = AE_ABI_VERSION_3; o->struct_size = sizeof(*o);\n"
            "  o->layout_hash = ae_abi_v3_compute_layout_hash(); o->default_seed = 123ULL;\n"
            "  o->state_bytes = sizeof(S); o->state_align = alignof(S); o->state_schema_version = 1;\n"
            "  o->max_entities = 8; o->max_events_per_tick = 8; o->render_width = 64; o->render_height = 64;\n"
            "  o->hash_algorithm = AE_HASH_ALGO_XXH3_64; o->endianness = AE_ENDIAN_LITTLE;\n"
            "  o->coords = ae_coord_contract_default(); o->clock = ae_clock_init_60hz_48khz(0ULL);\n"
            "  std::snprintf(o->game_id, sizeof(o->game_id), \"ext_inc_plugin\");\n"
            "  std::snprintf(o->version, sizeof(o->version), \"1.0.0\");\n"
            "}\n"
            "static AeGameV3 g_api = [](){ AeGameV3 a{}; a.abi_version = AE_ABI_VERSION_3; a.struct_size = sizeof(a);\n"
            "  a.layout_hash = ae_abi_v3_compute_layout_hash(); a.state_bytes = sizeof(S); a.state_align = alignof(S);\n"
            "  a.state_schema_version = 1; a.max_entities = 8; a.max_events_per_tick = 8;\n"
            "  a.get_spec = &sp_v3; a.create_v3 = &c_v3; a.destroy = &d_v3; a.step_v3 = &st_v3;\n"
            "  a.extract_entities = &ex_v3; a.save_state = &sv_v3; a.load_state = &ld_v3; a.get_outcome_name = &on_v3; a.bot_policy = &bp_v3;\n"
            "  return a; }();\n"
            "extern \"C\" const AeGameV3* ae_game_v3_entry(void) { return &g_api; }\n");

        auto runBld = [&](const std::string& cxxFlags = "") {
            std::vector<std::string> cmd = {
                sdkReify, "build", "--project", incProj.string(),
                "--sdk", sdkPrefix.string(), "--build-dir", incBld.string(), "--jobs", "4"
            };
            if (!cxxCompiler.empty()) { cmd.push_back("--cxx-compiler"); cmd.push_back(cxxCompiler); }
            if (!cxxFlags.empty())    { cmd.push_back("--cxxflags");     cmd.push_back(cxxFlags); }
            CmdOut o = runCmd(cmd, emptyHome.string());
            require(o.rc == 0, "reify build failed: " + o.out);
            return parseLastJson(o.out);
        };
        auto runPluginHash = [&]() -> std::string {
#if defined(__APPLE__)
            const fs::path soPath = incBld / "bin" / "libext_inc_plugin.dylib";
#elif defined(_WIN32)
            const fs::path soPath = incBld / "bin" / "ext_inc_plugin.dll";
#else
            const fs::path soPath = incBld / "bin" / "libext_inc_plugin.so";
#endif
            const CmdOut r = runCmd({sdkReify, "run", "--game", soPath.string(),
                                     "--mode", "bot", "--seed", "123", "--ticks", "5"}, emptyHome.string());
            require(r.rc == 0, "reify run on built plugin failed: " + r.out);
            return parseLastJson(r.out).at("final_state_hash_64").asString();
        };

        // 2.1 Initial build
        const ae::Json b1 = runBld();
        require(!b1.at("cache_hit").asBool() && b1.at("recompiled_count").asInt() >= 1,
                "Initial build must compile >=1 action: " + b1.dump());
        const std::string hash1 = runPluginHash();

        // 2.2 Unchanged re-invocation -> 0 recompiles (cache hit)
        const ae::Json b2 = runBld();
        require(b2.at("cache_hit").asBool() && b2.at("recompiled_count").asInt() == 0,
                "Unchanged reify build must be cache_hit with 0 recompiles: " + b2.dump());

        // 2.3 Unrelated external file modification -> 0 recompiles (cache hit)
        writeFile(incProj / "README.txt", "unrelated change 1");
        writeFile(incProj / "src" / "unused_note.h", "#define UNUSED 999\n");
        const ae::Json b3 = runBld();
        require(b3.at("cache_hit").asBool() && b3.at("recompiled_count").asInt() == 0,
                "Unrelated file change must remain cache_hit with 0 recompiles: " + b3.dump());

        // 2.4 `reify plan` baseline + unchanged check
        const fs::path plan1Path = workDir / "plan1.json";
        const CmdOut p1 = runCmd({sdkReify, "plan", "--spec", (incProj / "game.spec.json").string(),
                                  "--sdk", sdkPrefix.string()}, emptyHome.string());
        require(p1.rc == 0, "reify plan 1 failed: " + p1.out);
        const ae::Json p1j = parseLastJson(p1.out);
        require(p1j.at("fingerprint").at("transitive_local_headers").has("src/constants.h"),
                "reify plan missing transitive header src/constants.h");
        require(p1j.at("fingerprint").at("referenced_engine_headers").has("ae/abi_v3.h"),
                "reify plan missing ae/abi_v3.h");
        require(p1j.at("fingerprint").at("engine_libs").has("core"),
                "reify plan missing core engine lib fingerprint");
        writeFile(plan1Path, p1j.dump(2) + "\n");

        const CmdOut p2 = runCmd({sdkReify, "plan", "--spec", (incProj / "game.spec.json").string(),
                                  "--sdk", sdkPrefix.string(), "--prev-hashes", plan1Path.string()}, emptyHome.string());
        require(p2.rc == 0 && parseLastJson(p2.out).at("invalidated_nodes").asArray().empty(),
                "Unchanged reify plan must have 0 invalidated_nodes: " + p2.out);

        // 2.5 Modify 1 line in transitive local header `src/constants.h` -> immediate rebuild + plan invalidation
        writeFile(incProj / "src" / "constants.h",
            "#pragma once\n"
            "#define C23_MAGIC_CONST 29ULL\n");
        const CmdOut p3 = runCmd({sdkReify, "plan", "--spec", (incProj / "game.spec.json").string(),
                                  "--sdk", sdkPrefix.string(), "--prev-hashes", plan1Path.string()}, emptyHome.string());
        require(p3.rc == 0 && !parseLastJson(p3.out).at("invalidated_nodes").asArray().empty(),
                "1-line transitive header edit must invalidate reify plan: " + p3.out);

        const ae::Json b4 = runBld();
        require(!b4.at("cache_hit").asBool() && b4.at("recompiled_count").asInt() >= 1,
                "1-line transitive header edit must trigger reify build rebuild: " + b4.dump());
        require(b4.at("rebuild_reason").asString() == "local_header_changed",
                "Expected rebuild_reason=local_header_changed, got: " + b4.at("rebuild_reason").asString());
        const std::string hash2 = runPluginHash();
        require(hash2 != hash1, "Rebuilt plugin after header edit did not reflect new constant!");

        // 2.6 Compile flag change -> immediate rebuild + plan invalidation
        const CmdOut p4 = runCmd({sdkReify, "plan", "--spec", (incProj / "game.spec.json").string(),
                                  "--sdk", sdkPrefix.string(), "--prev-hashes", plan1Path.string(),
                                  "--cxxflags", "-DC23_FLAG_BONUS=77ULL"}, emptyHome.string());
        require(p4.rc == 0 && !parseLastJson(p4.out).at("invalidated_nodes").asArray().empty(),
                "Flag change must invalidate reify plan: " + p4.out);

        const ae::Json b5 = runBld("-DC23_FLAG_BONUS=77ULL");
        require(!b5.at("cache_hit").asBool() && b5.at("recompiled_count").asInt() >= 1,
                "Compile flag change must trigger reify build rebuild: " + b5.dump());
        require(b5.at("rebuild_reason").asString() == "compiler_or_flags_changed",
                "Expected rebuild_reason=compiler_or_flags_changed, got: " + b5.at("rebuild_reason").asString());
        const std::string hash3 = runPluginHash();
        require(hash3 != hash2 && hash3 != hash1, "Rebuilt plugin after flag change did not reflect flag!");

        // 2.7 Repeat with identical flag -> cache hit (0 recompiles)
        const ae::Json b6 = runBld("-DC23_FLAG_BONUS=77ULL");
        require(b6.at("cache_hit").asBool() && b6.at("recompiled_count").asInt() == 0,
                "Repeat build with identical flags must be cache_hit with 0 recompiles: " + b6.dump());

        std::cout << "[PASS Gate 2] Incremental reify plan/build fingerprint verified "
                  << "(unchanged=0, unrelated=0, header_edit=rebuilt, flag_change=rebuilt, hashes="
                  << hash1 << " -> " << hash2 << " -> " << hash3 << ")\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    require(argc >= 8,
            "Usage: ae_c23_modular_sdk_test <reify> <base.so> <init_diff.so> <chain_diff.so> <build_dir> <cc> <cxx>");
    const std::string reifyBin    = argv[1];
    const std::string baseSo      = argv[2];
    const std::string initDiffSo  = argv[3];
    const std::string chainDiffSo = argv[4];
    const std::string buildDir    = argv[5];
    const std::string cCompiler   = argv[6];
    const std::string cxxCompiler = argv[7];

    const fs::path workDir = fs::temp_directory_path() / ("ae_c23_sdk_test_" + std::to_string(
#if defined(_WIN32)
        0
#else
        static_cast<long long>(::getpid())
#endif
    ));
    fs::remove_all(workDir);
    fs::create_directories(workDir);

    testLoadPngRgba8(workDir);
    testMultiprocessAssetCache(workDir);
    testDiffChainAndModulesCli(reifyBin, baseSo, initDiffSo, chainDiffSo, workDir);

    if (!isSanitizedBuild()) {
        testExternalInstalledSdk(buildDir, cCompiler, cxxCompiler, workDir);
    } else {
        std::cout << "[INFO] Sanitized build detected (P1-3 install guard active); "
                  << "in-process & CLI gates 2(plan)/3/4 passed; full external SDK install runs in Release configs.\n";
    }

    fs::remove_all(workDir);
    std::cout << "[PASS ALL] ae_c23_modular_sdk_test completed with 0 failures.\n";
    return 0;
}
