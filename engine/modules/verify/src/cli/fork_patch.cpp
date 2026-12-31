// engine/modules/verify/src/cli/fork_patch.cpp
// Wave 3 C17: `reify fork-patch` Parallel Mid-Tick Surgical Diff + 2x2 Visual Diff Sheet (`reify.fork_patch/1`).
// Self-registers `"fork-patch"` via CliCommandRegistrar (zero main.cpp bloat).

#include "ae/verify/fork_patch.hpp"

#include "ae/abi_v3.h"
#include "ae/diff.hpp"
#include "ae/fd_io.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"
#include "ae/verify/cli_registry.hpp"
#include "ae/verify/scene_manifest.hpp"
#include "ae/verify/scene_manifest_gfx.hpp"

#if defined(AE_CLI_HAS_GFX_INSPECT)
#include "ae/gfx/rhi_vulkan.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_types.hpp"
#elif defined(AE_CLI_HAS_METAL_GFX)
#include "ae/gfx/t1_metal.hpp"
#include "ae/gfx/t1_types.hpp"
#endif

#if defined(AE_CLI_HAS_RUNTIME)
#include "ae/ui/font_atlas.hpp"
#include "ae/ui/layout.hpp"
#include "ae/ui/utf8.hpp"
#endif

#include <png.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

double round4(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::floor(v * 10000.0 + (v >= 0.0 ? 0.5 : -0.5)) / 10000.0;
}

fs::path resolveExePath(const std::string& argv0) {
    std::error_code ec;
#if defined(__linux__)
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1u);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf);
    }
#elif defined(__APPLE__)
    uint32_t sz = 0u;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0u) {
        std::string tmp(sz, '\0');
        if (_NSGetExecutablePath(tmp.data(), &sz) == 0) {
            return fs::weakly_canonical(fs::path(tmp.c_str()), ec);
        }
    }
#endif
    if (!argv0.empty()) {
        return fs::weakly_canonical(fs::path(argv0), ec);
    }
    return fs::current_path(ec);
}

#if defined(AE_CLI_HAS_GFX_INSPECT)
std::string resolveSpvDir(const std::string& explicitDir, const std::string& argv0) {
    std::error_code ec;
    if (!explicitDir.empty() && fs::exists(fs::path(explicitDir) / "t1_raster.vert.spv", ec)) {
        return explicitDir;
    }
    if (const char* envDir = std::getenv("REIFY_SHADER_SPV_DIR");
        envDir && envDir[0] != '\0' && fs::exists(fs::path(envDir) / "t1_raster.vert.spv", ec)) {
        return std::string(envDir);
    }
    const fs::path exeDir = resolveExePath(argv0).parent_path();
    const std::vector<fs::path> candidates = {
        exeDir / ".." / "share" / "reify" / "shaders" / "gfx" / "spv",
        exeDir / ".." / "_ae_modules" / "gfx" / "spv",
        exeDir / ".." / "engine" / "modules" / "gfx" / "spv",
        exeDir / "share" / "reify" / "shaders" / "gfx" / "spv",
        exeDir / "spv",
    };
    for (const auto& c : candidates) {
        if (fs::exists(c / "t1_raster.vert.spv", ec)) {
            fs::path canon = fs::weakly_canonical(c, ec);
            return (ec ? c : canon).string();
        }
    }
    return explicitDir;
}

std::string resolveShaderSrcDir(const std::string& explicitDir,
                                const std::string& spvDir,
                                const std::string& argv0) {
    std::error_code ec;
    auto has_common = [&](const fs::path& d) -> bool {
        return !d.empty() && fs::exists(d / "t1_common.glsl", ec);
    };
    if (has_common(explicitDir)) return explicitDir;
    if (const char* envDir = std::getenv("REIFY_SHADER_SRC_DIR"); envDir && envDir[0] != '\0') {
        if (has_common(envDir)) return std::string(envDir);
    }
    const fs::path exeDir = resolveExePath(argv0).parent_path();
    std::vector<fs::path> candidates = {
        exeDir / ".." / "share" / "reify" / "shaders" / "gfx" / "src",
        exeDir / ".." / ".." / "engine" / "modules" / "gfx" / "shaders",
        exeDir / ".." / ".." / ".." / "engine" / "modules" / "gfx" / "shaders",
    };
    if (!spvDir.empty()) {
        fs::path sp(spvDir);
        candidates.push_back(sp / ".." / "src");
        candidates.push_back(sp / ".." / ".." / ".." / "engine" / "modules" / "gfx" / "shaders");
    }
    for (const auto& c : candidates) {
        if (has_common(c)) {
            fs::path canon = fs::weakly_canonical(c, ec);
            return (ec ? c : canon).string();
        }
    }
    return explicitDir;
}
#endif

std::vector<std::string> discoverCoreIncludeDirs(const ForkPatchOptions& opts) {
    std::vector<std::string> out = opts.include_dirs;
    std::error_code ec;
    auto add_if_valid = [&](const fs::path& d) {
        if (fs::exists(d / "ae" / "abi_v3.h", ec)) {
            fs::path c = fs::weakly_canonical(d, ec);
            const std::string s = (ec ? d : c).string();
            if (std::find(out.begin(), out.end(), s) == out.end()) {
                out.push_back(s);
            }
        }
    };
    const fs::path exeDir = resolveExePath(opts.argv0).parent_path();
    add_if_valid(exeDir / ".." / "include");
    add_if_valid(exeDir / ".." / ".." / "engine" / "modules" / "core" / "include");
    add_if_valid(exeDir / ".." / ".." / ".." / "engine" / "modules" / "core" / "include");
    if (!opts.patch_cpp_path.empty()) {
        fs::path cur = fs::weakly_canonical(fs::path(opts.patch_cpp_path), ec).parent_path();
        for (int depth = 0; depth < 8 && !cur.empty(); ++depth) {
            add_if_valid(cur / "engine" / "modules" / "core" / "include");
            if (cur == cur.parent_path()) break;
            cur = cur.parent_path();
        }
    }
    add_if_valid(fs::current_path(ec) / "engine" / "modules" / "core" / "include");
    return out;
}

std::string discoverCoreStaticLib(const ForkPatchOptions& opts) {
    std::error_code ec;
    const fs::path exeDir = resolveExePath(opts.argv0).parent_path();
    const std::array<fs::path, 4> cands = {
        exeDir / ".." / "lib" / "libae_core.a",
        exeDir / ".." / "_ae_modules" / "core" / "libae_core.a",
        exeDir / ".." / "engine" / "modules" / "core" / "libae_core.a",
        fs::current_path(ec) / "build" / "_ae_modules" / "core" / "libae_core.a",
    };
    for (const auto& c : cands) {
        if (fs::exists(c, ec)) {
            fs::path canon = fs::weakly_canonical(c, ec);
            return (ec ? c : canon).string();
        }
    }
    return {};
}

std::string resolveCompiler(const std::string& explicit_cxx) {
    if (!explicit_cxx.empty()) return explicit_cxx;
    if (const char* env = std::getenv("AE_FORK_PATCH_CXX"); env && env[0] != '\0') {
        return std::string(env);
    }
    std::error_code ec;
    const std::array<const char*, 5> cands = {
        "/usr/bin/clang++-18",
        "/usr/bin/clang++",
        "/usr/bin/g++-13",
        "/usr/bin/g++",
        "c++",
    };
    for (const char* c : cands) {
        if (c[0] != '/' || fs::exists(c, ec)) return std::string(c);
    }
    return "c++";
}

struct CompileSoResult {
    bool        ok = false;
    bool        cache_hit = false;
    double      build_ms = 0.0;
    std::string output_so_path;
    std::string compiler_used;
    std::string error_output;
};

void collectTransitiveHeaders(const fs::path& src_file,
                              const std::vector<std::string>& inc_dirs,
                              std::set<std::string>& visited,
                              std::vector<fs::path>& out_files) {
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(src_file, ec);
    const std::string key = (ec ? src_file : canon).string();
    if (!visited.insert(key).second) return;
    out_files.push_back(ec ? src_file : canon);

    std::ifstream ifs(src_file, std::ios::binary);
    if (!ifs) return;
    const fs::path base_dir = src_file.parent_path();
    std::string line;
    while (std::getline(ifs, line)) {
        size_t pos = 0u;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size() || line[pos] != '#') continue;
        ++pos;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (line.compare(pos, 7u, "include") != 0) continue;
        pos += 7u;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size() || (line[pos] != '"' && line[pos] != '<')) continue;
        const char close_ch = (line[pos] == '"') ? '"' : '>';
        const size_t end = line.find(close_ch, pos + 1u);
        if (end == std::string::npos || end <= pos + 1u) continue;
        const std::string inc = line.substr(pos + 1u, end - pos - 1u);

        fs::path resolved;
        if (close_ch == '"' && fs::exists(base_dir / inc, ec) && fs::is_regular_file(base_dir / inc, ec)) {
            resolved = base_dir / inc;
        } else {
            for (const auto& d : inc_dirs) {
                const fs::path cand = fs::path(d) / inc;
                if (fs::exists(cand, ec) && fs::is_regular_file(cand, ec)) {
                    resolved = cand;
                    break;
                }
            }
        }
        if (!resolved.empty()) {
            collectTransitiveHeaders(resolved, inc_dirs, visited, out_files);
        }
    }
}

void hashDelimited(Sha256& sha, const std::string& s) {
    sha.update(s.data(), s.size());
    const uint8_t sep = 0u;
    sha.update(&sep, 1u);
}

void hashFileContent(Sha256& sha, const fs::path& p) {
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(p, ec);
    hashDelimited(sha, (ec ? p : canon).string());
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return;
    char buf[16384];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize got = ifs.gcount();
        if (got > 0) sha.update(buf, static_cast<size_t>(got));
    }
    const uint8_t sep = 0xFFu;
    sha.update(&sep, 1u);
}

CompileSoResult compileSingleTuPatch(const ForkPatchOptions& opts) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    CompileSoResult res{};

    const auto src_bytes = readRegularFileOnce(opts.patch_cpp_path, false).bytes;
    const std::string cxx = resolveCompiler(opts.compiler_path);
    res.compiler_used = cxx;

    const auto inc_dirs = discoverCoreIncludeDirs(opts);
    const std::string core_lib = discoverCoreStaticLib(opts);

    // Content-addressed cache key:
    //   source bytes + transitive local/include-dir header contents + compiler binary identity +
    //   ordered compile flags + linked core library contents.
    Sha256 key_sha;
    hashDelimited(key_sha, "ae_fork_patch_cache_v2");
    key_sha.update(src_bytes.data(), src_bytes.size());
    {
        const uint8_t sep = 0xFFu;
        key_sha.update(&sep, 1u);
    }

    // Compiler binary identity (path + file contents when resolvable)
    hashDelimited(key_sha, cxx);
    {
        std::error_code cec;
        if (fs::exists(cxx, cec) && fs::is_regular_file(cxx, cec)) {
            hashFileContent(key_sha, fs::path(cxx));
        }
    }

    // Ordered include dirs and explicit compiler flags
    for (const auto& d : inc_dirs) {
        hashDelimited(key_sha, "-I:" + d);
    }
    for (const auto& f : opts.extra_cxx_flags) {
        hashDelimited(key_sha, "F:" + f);
    }

    // Transitive included header files (canonical path + full contents, deterministic sorted order)
    {
        std::set<std::string> visited;
        std::vector<fs::path> headers;
        collectTransitiveHeaders(fs::path(opts.patch_cpp_path), inc_dirs, visited, headers);
        std::sort(headers.begin(), headers.end());
        for (const auto& h : headers) {
            if (h == fs::weakly_canonical(fs::path(opts.patch_cpp_path))) continue;
            hashFileContent(key_sha, h);
        }
    }

    // Linked core static library contents (SHA-256 of archive bytes, not just its path)
    if (!core_lib.empty()) {
        hashFileContent(key_sha, fs::path(core_lib));
    }

    const auto kdig = key_sha.finalBytes();
    const std::string sha12 = Sha256::toHex(kdig.data()).substr(0u, 12u);

#if defined(__APPLE__)
    const std::string ext = ".dylib";
#else
    const std::string ext = ".so";
#endif
    fs::path cdir = !opts.cache_dir.empty()
        ? fs::path(opts.cache_dir)
        : (!opts.out_dir.empty() ? (fs::path(opts.out_dir) / ".reify_fork_cache")
                                 : (fs::path(opts.patch_cpp_path).parent_path() / ".reify_fork_cache"));
    std::error_code ec;
    fs::create_directories(cdir, ec);

    fs::path dst = cdir / ("fork_" + sha12 + ext);
    res.output_so_path = dst.string();

    if (!opts.no_cache && fs::exists(dst, ec)) {
        res.ok        = true;
        res.cache_hit = true;
        res.build_ms  = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    // Write to unique temp path and atomic-rename so an in-use .so is NEVER overwritten in-place.
    const auto nonce = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    fs::path tmp = cdir / (".tmp_fork_" + sha12 + "_" + std::to_string(nonce) + ext);

    std::vector<std::string> argv_s;
    argv_s.push_back(cxx);
    argv_s.push_back("-std=c++23");
    argv_s.push_back("-shared");
    argv_s.push_back("-fPIC");
    argv_s.push_back("-O2");
    argv_s.push_back("-fno-fast-math");
    argv_s.push_back("-ffp-contract=off");
    argv_s.push_back("-fno-associative-math");
    argv_s.push_back("-fno-reciprocal-math");
    argv_s.push_back("-fno-unsafe-math-optimizations");
#if defined(__x86_64__) || defined(_M_X64)
    argv_s.push_back("-msse4.2");
    argv_s.push_back("-mavx2");
    argv_s.push_back("-mno-fma");
#endif
    if (cxx.find("clang") != std::string::npos && fs::exists("/usr/bin/ld.lld", ec)) {
        argv_s.push_back("-fuse-ld=lld");
    }
    for (const auto& d : inc_dirs) {
        argv_s.push_back("-I" + d);
    }
    for (const auto& f : opts.extra_cxx_flags) {
        argv_s.push_back(f);
    }
    argv_s.push_back("-ffunction-sections");
    argv_s.push_back("-fdata-sections");
#if defined(__linux__)
    argv_s.push_back("-Wl,--gc-sections");
#endif
    argv_s.push_back(opts.patch_cpp_path);
    if (!core_lib.empty()) {
        argv_s.push_back(core_lib);
    }
    argv_s.push_back("-o");
    argv_s.push_back(tmp.string());

#if defined(__linux__) || defined(__APPLE__)
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) {
        res.error_output = "pipe() failed";
        res.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        res.error_output = "fork() failed";
        res.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargv;
        cargv.reserve(argv_s.size() + 1u);
        for (auto& s : argv_s) cargv.push_back(s.data());
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }
    ::close(pipefd[1]);
    std::string cap;
    char buf[1024];
    ssize_t nr = 0;
    while ((nr = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        cap.append(buf, static_cast<size_t>(nr));
    }
    ::close(pipefd[0]);
    int status = 0;
    (void)::waitpid(pid, &status, 0);
    const bool exited_ok = WIFEXITED(status) && (WEXITSTATUS(status) == 0);
    if (!exited_ok) {
        fs::remove(tmp, ec);
        res.error_output = cap.empty() ? "C++ patch compilation failed" : cap;
        res.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    // If --no-cache and dst already existed, give a fresh unique filename so dlopen never reuses old mapping.
    if (opts.no_cache && fs::exists(dst, ec)) {
        dst = cdir / ("fork_" + sha12 + "_" + std::to_string(nonce) + ext);
        res.output_so_path = dst.string();
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        res.error_output = "Failed to rename compiled patch .so to " + dst.string();
        res.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }
    res.ok = true;
    res.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
#else
    res.error_output = "Single-TU C++ patch compilation is only supported on POSIX hosts";
    res.build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
#endif
}

#if defined(AE_CLI_HAS_GFX_INSPECT) || defined(AE_CLI_HAS_METAL_GFX)
// Crisp embedded 5x7 physical bitmap font (zero GUI widgets)
std::array<uint8_t, 7> glyph5x7(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    switch (c) {
        case '0': return {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
        case '1': return {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
        case '2': return {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F};
        case '3': return {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E};
        case '4': return {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
        case '5': return {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
        case '6': return {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
        case '7': return {0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
        case '8': return {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
        case '9': return {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
        case 'A': return {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'B': return {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
        case 'C': return {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
        case 'D': return {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C};
        case 'E': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
        case 'F': return {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
        case 'G': return {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F};
        case 'H': return {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
        case 'I': return {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E};
        case 'J': return {0x07,0x02,0x02,0x02,0x02,0x12,0x0C};
        case 'K': return {0x11,0x12,0x14,0x18,0x14,0x12,0x11};
        case 'L': return {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
        case 'M': return {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
        case 'N': return {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
        case 'O': return {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'P': return {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
        case 'Q': return {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D};
        case 'R': return {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
        case 'S': return {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
        case 'T': return {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
        case 'U': return {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
        case 'V': return {0x11,0x11,0x11,0x11,0x11,0x0A,0x04};
        case 'W': return {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
        case 'X': return {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
        case 'Y': return {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
        case 'Z': return {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F};
        case '-': return {0x00,0x00,0x00,0x1F,0x00,0x00,0x00};
        case '+': return {0x00,0x04,0x04,0x1F,0x04,0x04,0x00};
        case '=': return {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00};
        case '.': return {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C};
        case ',': return {0x00,0x00,0x00,0x00,0x00,0x04,0x08};
        case ':': return {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00};
        case '/': return {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
        case '|': return {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
        case '(': return {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
        case ')': return {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
        case '>': return {0x10,0x08,0x04,0x02,0x04,0x08,0x10};
        case '_': return {0x00,0x00,0x00,0x00,0x00,0x00,0x1F};
        default:  return {0x00,0x00,0x00,0x00,0x00,0x00,0x00};
    }
}

void putRgb(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h,
            int32_t x, int32_t y, uint8_t r, uint8_t g, uint8_t b) {
    if (x < 0 || y < 0 || x >= static_cast<int32_t>(w) || y >= static_cast<int32_t>(h)) return;
    const size_t idx = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3u;
    rgb[idx + 0u] = r;
    rgb[idx + 1u] = g;
    rgb[idx + 2u] = b;
}

void drawTextRgb(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h,
                 int32_t x0, int32_t y0, const std::string& text,
                 uint8_t r, uint8_t g, uint8_t b, int32_t scale = 2) {
    int32_t cx = x0;
    for (char ch : text) {
        const auto rows = glyph5x7(ch);
        for (int32_t ry = 0; ry < 7; ++ry) {
            for (int32_t rx = 0; rx < 5; ++rx) {
                if ((rows[static_cast<size_t>(ry)] & (1u << (4 - rx))) != 0u) {
                    for (int32_t sy = 0; sy < scale; ++sy) {
                        for (int32_t sx = 0; sx < scale; ++sx) {
                            putRgb(rgb, w, h, cx + rx * scale + sx + 1, y0 + ry * scale + sy + 1, 8u, 10u, 14u);
                        }
                    }
                }
            }
        }
        for (int32_t ry = 0; ry < 7; ++ry) {
            for (int32_t rx = 0; rx < 5; ++rx) {
                if ((rows[static_cast<size_t>(ry)] & (1u << (4 - rx))) != 0u) {
                    for (int32_t sy = 0; sy < scale; ++sy) {
                        for (int32_t sx = 0; sx < scale; ++sx) {
                            putRgb(rgb, w, h, cx + rx * scale + sx, y0 + ry * scale + sy, r, g, b);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void drawRectOutlineRgb(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h,
                        int32_t ox, int32_t oy, int32_t rw, int32_t rh,
                        uint8_t r, uint8_t g, uint8_t b, int32_t thickness = 2) {
    if (rw <= 0 || rh <= 0) return;
    for (int32_t t = 0; t < thickness; ++t) {
        for (int32_t x = ox - t; x <= ox + rw + t; ++x) {
            putRgb(rgb, w, h, x, oy - t, r, g, b);
            putRgb(rgb, w, h, x, oy + rh + t, r, g, b);
        }
        for (int32_t y = oy - t; y <= oy + rh + t; ++y) {
            putRgb(rgb, w, h, ox - t, y, r, g, b);
            putRgb(rgb, w, h, ox + rw + t, y, r, g, b);
        }
    }
}

bool writeDeterministicRgbPng(const std::string& path,
                              uint32_t w, uint32_t h,
                              const std::vector<uint8_t>& rgb,
                              std::string& out_sha256) {
    if (w == 0u || h == 0u || rgb.size() < size_t(w) * h * 3u) return false;
    std::vector<uint8_t> png_bytes;
    png_bytes.reserve(size_t(w) * h / 2u + 4096u);

    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) return false;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_write_struct(&png, nullptr);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        return false;
    }

    png_set_write_fn(png, &png_bytes,
        [](png_structp p, png_bytep data, png_size_t len) {
            auto* vec = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(p));
            vec->insert(vec->end(), data, data + len);
        },
        [](png_structp) {});

    png_set_compression_level(png, 1);
    png_set_compression_strategy(png, Z_RLE);
    png_set_filter(png, 0, PNG_FILTER_SUB);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    std::vector<png_const_bytep> rows(h);
    for (uint32_t y = 0u; y < h; ++y) {
        rows[y] = rgb.data() + static_cast<size_t>(y) * w * 3u;
    }
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);

    Sha256 sha;
    sha.update(png_bytes.data(), png_bytes.size());
    const auto dig = sha.finalBytes();
    out_sha256 = Sha256::toHex(dig.data());

    const fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(png_bytes.data()),
              static_cast<std::streamsize>(png_bytes.size()));
    return ofs.good();
}
#endif

struct VisualDiffStats {
    PixelDiffBbox bbox{};
    double        mae_rgb8                  = 0.0;
    double        psnr_db                   = 99.0;
    uint64_t      changed_object_id_pixels  = 0ULL;
    uint64_t      changed_depth_pixels      = 0ULL;
    uint64_t      color_only_changed_pixels = 0ULL;
};

#if defined(AE_CLI_HAS_GFX_INSPECT) || defined(AE_CLI_HAS_METAL_GFX)
inline float linearizeRevZ(float d, float zn, float zf) noexcept {
    const float clamped = std::clamp(d, 0.0f, 1.0f);
    const float denom   = zn + clamped * (zf - zn);
    if (denom <= 1e-6f) return zf;
    return (zn * zf) / denom;
}

VisualDiffStats buildSurgicalDiffSheet2x2(
    uint32_t pw, uint32_t ph,
    uint64_t render_tick,
    float z_near, float z_far,
    const std::vector<uint8_t>& before_rgba,
    const std::vector<uint8_t>& after_rgba,
    const std::vector<uint32_t>& before_obj_id,
    const std::vector<uint32_t>& after_obj_id,
    const std::vector<float>& before_depth,
    const std::vector<float>& after_depth,
    std::vector<uint8_t>& out_sheet_rgb) {
    VisualDiffStats st{};
    const uint32_t sw = pw * 2u;
    const uint32_t sh = ph * 2u;
    out_sheet_rgb.assign(size_t(sw) * sh * 3u, 0u);

    st.bbox.compared     = true;
    st.bbox.tick         = static_cast<int64_t>(render_tick);
    st.bbox.source       = "gpu_real_fork_patch";
    st.bbox.width        = pw;
    st.bbox.height       = ph;
    st.bbox.total_pixels = static_cast<uint64_t>(pw) * static_cast<uint64_t>(ph);

    const float zn = std::max(z_near, 0.01f);
    const float zf = std::max(z_far, zn + 1.0f);
    const bool has_ids   = (before_obj_id.size() >= size_t(pw) * ph && after_obj_id.size() >= size_t(pw) * ph);
    const bool has_depth = (before_depth.size() >= size_t(pw) * ph && after_depth.size() >= size_t(pw) * ph);

    uint32_t min_x = pw, min_y = ph, max_x = 0u, max_y = 0u;
    uint32_t s_min_x = pw, s_min_y = ph, s_max_x = 0u, s_max_y = 0u;
    double sum_abs_rgb = 0.0;
    double sum_sq_rgb  = 0.0;

    for (uint32_t y = 0u; y < ph; ++y) {
        uint8_t* row_tl = out_sheet_rgb.data() + size_t(y) * sw * 3u;
        uint8_t* row_tr = row_tl + size_t(pw) * 3u;
        uint8_t* row_bl = out_sheet_rgb.data() + size_t(ph + y) * sw * 3u;
        uint8_t* row_br = row_bl + size_t(pw) * 3u;
        const size_t row_i = size_t(y) * pw;

        for (uint32_t x = 0u; x < pw; ++x) {
            const size_t i  = row_i + x;
            const size_t i4 = i * 4u;
            const size_t x3 = size_t(x) * 3u;
            const uint8_t br = before_rgba[i4 + 0u];
            const uint8_t bg = before_rgba[i4 + 1u];
            const uint8_t bb = before_rgba[i4 + 2u];
            const uint8_t ar = after_rgba[i4 + 0u];
            const uint8_t ag = after_rgba[i4 + 1u];
            const uint8_t ab = after_rgba[i4 + 2u];

            // [Top-Left] BEFORE
            row_tl[x3 + 0u] = br;
            row_tl[x3 + 1u] = bg;
            row_tl[x3 + 2u] = bb;
            // [Top-Right] AFTER
            row_tr[x3 + 0u] = ar;
            row_tr[x3 + 1u] = ag;
            row_tr[x3 + 2u] = ab;

            const uint32_t dr = static_cast<uint32_t>(std::abs(static_cast<int>(ar) - static_cast<int>(br)));
            const uint32_t dg = static_cast<uint32_t>(std::abs(static_cast<int>(ag) - static_cast<int>(bg)));
            const uint32_t db = static_cast<uint32_t>(std::abs(static_cast<int>(ab) - static_cast<int>(bb)));
            const uint32_t max_d = std::max({dr, dg, db});
            sum_abs_rgb += static_cast<double>(dr + dg + db);
            sum_sq_rgb  += static_cast<double>(dr * dr + dg * dg + db * db);

            // [Bottom-Left] AMPLIFIED |dRGB| x 4 + dimmed 25% context
            if (max_d > 0u) {
                ++st.bbox.changed_pixels;
                if (max_d > st.bbox.max_abs_diff) st.bbox.max_abs_diff = max_d;
                if (x < min_x) min_x = x;
                if (y < min_y) min_y = y;
                if (x > max_x) max_x = x;
                if (y > max_y) max_y = y;

                const uint8_t er = static_cast<uint8_t>(std::min<uint32_t>(255u, dr * 4u));
                const uint8_t eg = static_cast<uint8_t>(std::min<uint32_t>(255u, dg * 4u));
                const uint8_t eb = static_cast<uint8_t>(std::min<uint32_t>(255u, db * 4u));
                // Boost visibility floor so even subtle 1-2 LSB changes are clearly visible
                row_bl[x3 + 0u] = static_cast<uint8_t>(std::min<uint32_t>(255u, er + 40u));
                row_bl[x3 + 1u] = static_cast<uint8_t>(std::min<uint32_t>(255u, eg + 20u));
                row_bl[x3 + 2u] = static_cast<uint8_t>(std::min<uint32_t>(255u, eb + 16u));
            } else {
                row_bl[x3 + 0u] = static_cast<uint8_t>(br >> 2u);
                row_bl[x3 + 1u] = static_cast<uint8_t>(bg >> 2u);
                row_bl[x3 + 2u] = static_cast<uint8_t>(bb >> 2u);
            }

            // [Bottom-Right] STRUCTURAL DIFF (ObjectID=RED, Depth>5mm=YELLOW, Color-only=CYAN)
            bool id_diff = false;
            if (has_ids) {
                const uint32_t ida = before_obj_id[i] & 0x00FFFFFFu;
                const uint32_t idb = after_obj_id[i]  & 0x00FFFFFFu;
                id_diff = (ida != idb);
            }
            bool depth_diff = false;
            if (has_depth) {
                const float za = linearizeRevZ(before_depth[i], zn, zf);
                const float zb = linearizeRevZ(after_depth[i],  zn, zf);
                depth_diff = (std::fabs(za - zb) > 0.005f); // > 5 mm
            }
            if (id_diff) ++st.changed_object_id_pixels;
            if (depth_diff) ++st.changed_depth_pixels;
            if (id_diff || depth_diff) {
                if (x < s_min_x) s_min_x = x;
                if (y < s_min_y) s_min_y = y;
                if (x > s_max_x) s_max_x = x;
                if (y > s_max_y) s_max_y = y;
            }

            if (id_diff) {
                row_br[x3 + 0u] = 235u;
                row_br[x3 + 1u] = 45u;
                row_br[x3 + 2u] = 45u; // RED: ObjectID changed
            } else if (depth_diff) {
                row_br[x3 + 0u] = 245u;
                row_br[x3 + 1u] = 215u;
                row_br[x3 + 2u] = 40u; // YELLOW: Depth > 5mm changed
            } else if (max_d > 0u) {
                ++st.color_only_changed_pixels;
                row_br[x3 + 0u] = 35u;
                row_br[x3 + 1u] = 220u;
                row_br[x3 + 2u] = 235u; // CYAN: Color-only changed
            } else {
                row_br[x3 + 0u] = static_cast<uint8_t>(br / 5u);
                row_br[x3 + 1u] = static_cast<uint8_t>(bg / 5u);
                row_br[x3 + 2u] = static_cast<uint8_t>(bb / 5u);
            }
        }
    }

    const bool has_structural = (st.changed_object_id_pixels > 0u || st.changed_depth_pixels > 0u);
    if (st.bbox.changed_pixels > 0u || has_structural) {
        st.bbox.has_diff = true;
        const uint32_t u_min_x = std::min(min_x, s_min_x);
        const uint32_t u_min_y = std::min(min_y, s_min_y);
        const uint32_t u_max_x = (st.bbox.changed_pixels > 0u && has_structural)
            ? std::max(max_x, s_max_x)
            : (st.bbox.changed_pixels > 0u ? max_x : s_max_x);
        const uint32_t u_max_y = (st.bbox.changed_pixels > 0u && has_structural)
            ? std::max(max_y, s_max_y)
            : (st.bbox.changed_pixels > 0u ? max_y : s_max_y);
        st.bbox.x = u_min_x;
        st.bbox.y = u_min_y;
        st.bbox.w = (u_max_x - u_min_x) + 1u;
        st.bbox.h = (u_max_y - u_min_y) + 1u;
        // Draw crisp red bounding box on Bottom-Left panel
        drawRectOutlineRgb(out_sheet_rgb, sw, sh,
                           static_cast<int32_t>(u_min_x),
                           static_cast<int32_t>(ph + u_min_y),
                           static_cast<int32_t>(st.bbox.w - 1u),
                           static_cast<int32_t>(st.bbox.h - 1u),
                           255u, 40u, 40u, 2);
    }

    const double denom = static_cast<double>(st.bbox.total_pixels) * 3.0;
    st.mae_rgb8 = (denom > 0.0) ? (sum_abs_rgb / denom) : 0.0;
    const double mse = (denom > 0.0) ? (sum_sq_rgb / denom) : 0.0;
    auto detLog10Pos = [](double x) noexcept -> double {
        uint64_t bits = 0u;
        std::memcpy(&bits, &x, sizeof(bits));
        int e2 = static_cast<int>((bits >> 52u) & 0x7FFu) - 1023;
        bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52u);
        double m = 1.0;
        std::memcpy(&m, &bits, sizeof(m));
        if (m > 1.4142135623730950488) { m *= 0.5; ++e2; }
        const double u = (m - 1.0) / (m + 1.0);
        const double u2 = u * u;
        double t = u, s = u;
        for (int k = 3; k <= 15; k += 2) { t *= u2; s += t / static_cast<double>(k); }
        return (2.0 * s + static_cast<double>(e2) * 0.69314718055994530942) * 0.43429448190325182765;
    };
    st.psnr_db = (mse > 1e-9) ? (10.0 * detLog10Pos((255.0 * 255.0) / mse)) : 99.0;

    // 2px neutral divider cross between the 4 panels
    for (uint32_t x = 0u; x < sw; ++x) {
        putRgb(out_sheet_rgb, sw, sh, static_cast<int32_t>(x), static_cast<int32_t>(ph - 1u), 48u, 54u, 64u);
        putRgb(out_sheet_rgb, sw, sh, static_cast<int32_t>(x), static_cast<int32_t>(ph),      48u, 54u, 64u);
    }
    for (uint32_t y = 0u; y < sh; ++y) {
        putRgb(out_sheet_rgb, sw, sh, static_cast<int32_t>(pw - 1u), static_cast<int32_t>(y), 48u, 54u, 64u);
        putRgb(out_sheet_rgb, sw, sh, static_cast<int32_t>(pw),      static_cast<int32_t>(y), 48u, 54u, 64u);
    }

    // Crisp 5x7 labels on all 4 panels (0% GUI chrome)
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "BEFORE T=%llu", static_cast<unsigned long long>(render_tick));
    drawTextRgb(out_sheet_rgb, sw, sh, 12, 12, lbl, 240u, 244u, 250u, 2);

    std::snprintf(lbl, sizeof(lbl), "AFTER T=%llu", static_cast<unsigned long long>(render_tick));
    drawTextRgb(out_sheet_rgb, sw, sh, static_cast<int32_t>(pw) + 12, 12, lbl, 240u, 244u, 250u, 2);

    std::snprintf(lbl, sizeof(lbl), "AMPLIFIED dRGBx4  BBOX=(%u,%u,%u,%u)  MAE=%.2f",
                  st.bbox.x, st.bbox.y, st.bbox.w, st.bbox.h, st.mae_rgb8);
    drawTextRgb(out_sheet_rgb, sw, sh, 12, static_cast<int32_t>(ph) + 12, lbl, 255u, 210u, 110u, 2);

    std::snprintf(lbl, sizeof(lbl), "STRUCTURAL DIFF  RED=dID:%llu  YEL=dZ:%llu  CYN=dRGB:%llu",
                  static_cast<unsigned long long>(st.changed_object_id_pixels),
                  static_cast<unsigned long long>(st.changed_depth_pixels),
                  static_cast<unsigned long long>(st.color_only_changed_pixels));
    drawTextRgb(out_sheet_rgb, sw, sh, static_cast<int32_t>(pw) + 12, static_cast<int32_t>(ph) + 12,
                lbl, 240u, 244u, 250u, 2);

    return st;
}
#endif

#if defined(AE_CLI_HAS_GFX_INSPECT)
bool parseShaderSlotName(const std::string& name, ae::gfx::T1ShaderSlot& out_slot) {
    if (name == "T1_RASTER_FRAG" || name == "t1_raster.frag" || name == "raster") {
        out_slot = ae::gfx::T1ShaderSlot::T1_RASTER_FRAG;
        return true;
    }
    if (name == "T1_SHADE_SSCS_COMP" || name == "t1_shade_sscs.comp" || name == "shade") {
        out_slot = ae::gfx::T1ShaderSlot::T1_SHADE_SSCS_COMP;
        return true;
    }
    if (name == "T1_UI_OVERLAY_COMP" || name == "t1_ui_overlay.comp" || name == "ui") {
        out_slot = ae::gfx::T1ShaderSlot::T1_UI_OVERLAY_COMP;
        return true;
    }
    if (name == "T2_RESOLVE_COMP" || name == "t2_visbuf_resolve.comp" || name == "t2_resolve") {
        out_slot = ae::gfx::T1ShaderSlot::T2_RESOLVE_COMP;
        return true;
    }
    if (name == "T3_SHADE_HDR_COMP" || name == "t3_shade_hdr.comp" || name == "t3_shade") {
        out_slot = ae::gfx::T1ShaderSlot::T3_SHADE_HDR_COMP;
        return true;
    }
    return false;
}

bool populateRecorderFromCaptured(const CapturedFrameCommandsV3& frame,
                                  uint32_t w, uint32_t h,
                                  uint64_t tick, uint32_t tick_hz,
                                  const SceneManifest* manifest,
                                  const SceneManifestBindResult* bind_res,
                                  ae::gfx::T1Renderer& renderer,
                                  SkinnedMeshSlotPool& slot_pool,
                                  const ProbedRigPoseV1* rig_pose,
                                  const void* state_buf,
                                  const void* prev_state_buf,
#if defined(AE_CLI_HAS_RUNTIME)
                                  const ae::ui::FontAtlas* ui_atlas,
#endif
                                  bool studio_light_override,
                                  bool& out_studio_light_applied,
                                  ae::gfx::T1FrameRecorder& rec,
                                  std::string& out_error) {
    rec.reset(w, h);
    if (manifest) {
        (void)applyManifestUiCausalToRecorder(*manifest, rec);
    }
#if defined(AE_CLI_HAS_RUNTIME)
    if (ui_atlas) {
        rec.set_text_expander([ui_atlas, w, h](
            const AeFrame2DTextV3& desc, const char* utf8,
            std::vector<ae::gfx::T1UiDrawCmdGpu>& outCmds) {
            ae::ui::AeUiDrawList dl;
            dl.clear(w, h, 1.0f);
            const ae::ui::AeUiRect clip{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)};
            const float fontPx = (desc.font_px > 0.0f) ? desc.font_px : 16.0f;
            dl.push_2d_text_utf8(*ui_atlas, desc.elem_id, 10, desc.x, desc.y + fontPx, fontPx, clip, desc.color_rgba8,
                                 std::string_view(utf8 ? utf8 : "", desc.text_byte_len));
            for (const auto& c : dl.commands) {
                ae::gfx::T1UiDrawCmdGpu gc{};
                gc.kind          = c.kind;
                gc.flags         = ae::gfx::T1_UI_FLAG_MSDF_RGB8;
                gc.texture_id    = 0u;
                gc.color_rgba8   = c.color_rgba8;
                gc.rect[0]       = c.rect.x;
                gc.rect[1]       = c.rect.y;
                gc.rect[2]       = c.rect.w;
                gc.rect[3]       = c.rect.h;
                gc.clip_rect[0]  = c.clip_rect.x;
                gc.clip_rect[1]  = c.clip_rect.y;
                gc.clip_rect[2]  = c.clip_rect.w;
                gc.clip_rect[3]  = c.clip_rect.h;
                gc.uv_rect[0]    = c.uv_rect.x;
                gc.uv_rect[1]    = c.uv_rect.y;
                gc.uv_rect[2]    = c.uv_rect.w;
                gc.uv_rect[3]    = c.uv_rect.h;
                gc.sdf_px_range  = c.sdf_px_range;
                gc.extra[0]      = static_cast<float>(ui_atlas->width());
                gc.extra[1]      = static_cast<float>(ui_atlas->height());
                outCmds.push_back(gc);
            }
        });
    }
#endif
    AeFrameRecorderV3 tbl = rec.make_v3_table();
    if (frame.has_camera) {
        AeFrameCameraV3 cam = frame.camera;
        if (cam.aspect <= 1e-4f) cam.aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
        (void)tbl.set_camera(&rec, &cam);
    }
    for (size_t i = 0u; i < frame.instances.size(); ++i) {
        const int rc = tbl.push_instance_3d(&rec, &frame.instances[i]);
        if (rc != AE_V3_OK) {
            out_error = "push_instance_3d failed at draw index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    if (!frame.lights.empty()) {
        for (size_t i = 0u; i < frame.lights.size(); ++i) {
            const int rc = tbl.push_light(&rec, &frame.lights[i]);
            if (rc != AE_V3_OK) {
                out_error = "push_light failed at index " + std::to_string(i) +
                            " (rc=" + std::to_string(rc) + ")";
                return false;
            }
        }
    } else if (studio_light_override) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.45f;
        sun.direction[1] = -0.82f;
        sun.direction[2] = -0.35f;
        sun.color[0]     = 1.0f;
        sun.color[1]     = 0.96f;
        sun.color[2]     = 0.90f;
        sun.intensity    = 2.8f;
        const int rc = tbl.push_light(&rec, &sun);
        if (rc != AE_V3_OK) {
            out_error = "push_light(studio_override) failed (rc=" + std::to_string(rc) + ")";
            return false;
        }
        out_studio_light_applied = true;
    }
    for (size_t i = 0u; i < frame.rects.size(); ++i) {
        const int rc = tbl.push_2d_rect(&rec, &frame.rects[i]);
        if (rc != AE_V3_OK) {
            out_error = "push_2d_rect failed at index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    for (size_t i = 0u; i < frame.images.size(); ++i) {
        const int rc = tbl.push_2d_image(&rec, &frame.images[i]);
        if (rc != AE_V3_OK) {
            out_error = "push_2d_image failed at index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    for (size_t i = 0u; i < frame.texts.size(); ++i) {
        const int rc = tbl.push_2d_text_utf8(&rec, &frame.texts[i].desc, frame.texts[i].utf8.c_str());
        if (rc != AE_V3_OK) {
            out_error = "push_2d_text_utf8 failed at index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }

    if (bind_res && bind_res->ok && bind_res->atmosphere_applied) {
        rec.set_atmosphere(bind_res->atmosphere);
    }
    const bool need_rig = (bind_res && bind_res->ok) || (rig_pose && rig_pose->present);
    if (need_rig) {
        SceneManifestBindResult empty_bind{};
        const auto rrep = applyUnifiedRigPosesToVulkanRecorder(
            bind_res ? *bind_res : empty_bind,
            renderer, slot_pool, rec,
            (rig_pose && rig_pose->present) ? rig_pose : nullptr,
            state_buf, prev_state_buf, 1.0, tick, tick_hz,
            "", false, 0.0f, nullptr, false);
        if (!rrep.ok) {
            out_error = "rig pose apply failed: " + rrep.error_message;
            return false;
        }
    }
    return true;
}

bool registerFallbackMeshesAndPalette(ae::gfx::T1Renderer& renderer,
                                      const CapturedFrameCommandsV3& frame_a,
                                      const CapturedFrameCommandsV3& frame_b,
                                      std::string& out_err) {
    uint32_t max_mesh = 0u;
    uint32_t max_mat  = 0u;
    auto scan = [&](const CapturedFrameCommandsV3& f) {
        for (const auto& inst : f.instances) {
            if (inst.mesh_id != ae::gfx::T1_INVALID_INDEX && inst.mesh_id > max_mesh) {
                max_mesh = inst.mesh_id;
            }
            if (inst.material_id != ae::gfx::T1_INVALID_INDEX && inst.material_id > max_mat) {
                max_mat = inst.material_id;
            }
        }
    };
    scan(frame_a);
    scan(frame_b);

    std::vector<ae::gfx::ReifyVertex> verts;
    std::vector<uint32_t> indices;
    (void)buildProceduralReifyMesh("unit_cube", {1.0f, 1.0f, 1.0f}, 1.0f, 0u, verts, indices);
    while (renderer.mesh_count() <= max_mesh) {
        const uint32_t reg = renderer.register_static_mesh(
            verts.data(), static_cast<uint32_t>(verts.size()),
            indices.data(), static_cast<uint32_t>(indices.size()));
        if (reg == ae::gfx::T1_INVALID_INDEX) {
            out_err = "Fallback mesh_id " + std::to_string(max_mesh) +
                      " exceeds T1Renderer mesh capacity (" + std::to_string(renderer.mesh_count()) + ")";
            return false;
        }
    }

    // Deterministic distinct PBR material palette for fallback unit-cube inspection
    static constexpr float kPalette[8][3] = {
        {0.72f, 0.72f, 0.74f}, // 0: neutral stone
        {0.85f, 0.22f, 0.18f}, // 1: crimson
        {0.18f, 0.65f, 0.88f}, // 2: cerulean
        {0.22f, 0.78f, 0.34f}, // 3: emerald
        {0.92f, 0.74f, 0.18f}, // 4: gold
        {0.68f, 0.26f, 0.84f}, // 5: violet
        {0.90f, 0.48f, 0.16f}, // 6: amber
        {0.88f, 0.88f, 0.92f}, // 7: alabaster
    };
    while (renderer.material_count() <= max_mat) {
        const uint32_t idx = renderer.material_count();
        ae::gfx::T1PbrMaterial m{};
        m.base_color_factor[0] = kPalette[idx % 8u][0];
        m.base_color_factor[1] = kPalette[idx % 8u][1];
        m.base_color_factor[2] = kPalette[idx % 8u][2];
        m.base_color_factor[3] = 1.0f;
        m.pbr_factors[0]       = (idx % 3u == 1u) ? 0.35f : 0.08f; // metallic
        m.pbr_factors[1]       = 0.42f;                            // roughness
        m.pbr_factors[2]       = 1.0f;
        m.pbr_factors[3]       = 1.0f;
        if (renderer.register_material(m) == ae::gfx::T1_INVALID_INDEX) {
            out_err = "Fallback material_id " + std::to_string(max_mat) +
                      " exceeds T1Renderer material capacity (" + std::to_string(renderer.material_count()) + ")";
            return false;
        }
    }
    return true;
}
#endif // AE_CLI_HAS_GFX_INSPECT

#if defined(AE_CLI_HAS_METAL_GFX)
bool populateMetalRecorderFromCaptured(const CapturedFrameCommandsV3& frame,
                                       uint32_t w,
                                       uint32_t h,
                                       uint64_t tick,
                                       uint32_t tick_hz,
                                       const SceneManifest* manifest,
                                       const SceneManifestBindResult* bind_res,
                                       ae::gfx::T1MetalRenderer& renderer,
                                       SkinnedMeshSlotPool& slot_pool,
                                       const ProbedRigPoseV1* rig_pose,
                                       const void* state_buf,
                                       const void* prev_state_buf,
#if defined(AE_CLI_HAS_RUNTIME)
                                       const ae::ui::FontAtlas* ui_atlas,
#endif
                                       bool studio_light_override,
                                       bool& out_studio_light_applied,
                                       ae::gfx::T1MetalFrameRecorder& rec,
                                       std::string& out_error) {
    rec.reset(w, h);
    if (manifest) {
        (void)applyManifestUiCausalToMetalRecorder(*manifest, rec);
    }
#if defined(AE_CLI_HAS_RUNTIME)
    if (ui_atlas) {
        rec.set_text_expander([ui_atlas, w, h](
            const AeFrame2DTextV3& desc, const char* utf8,
            std::vector<ae::gfx::T1UiDrawCmdGpu>& outCmds) {
            ae::ui::AeUiDrawList dl;
            dl.clear(w, h, 1.0f);
            const ae::ui::AeUiRect clip{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)};
            const float fontPx = (desc.font_px > 0.0f) ? desc.font_px : 16.0f;
            dl.push_2d_text_utf8(*ui_atlas, desc.elem_id, 10, desc.x, desc.y + fontPx, fontPx, clip, desc.color_rgba8,
                                 std::string_view(utf8 ? utf8 : "", desc.text_byte_len));
            for (const auto& c : dl.commands) {
                ae::gfx::T1UiDrawCmdGpu gc{};
                gc.kind          = c.kind;
                gc.flags         = ae::gfx::T1_UI_FLAG_MSDF_RGB8;
                gc.texture_id    = 0u;
                gc.color_rgba8   = c.color_rgba8;
                gc.rect[0]       = c.rect.x;
                gc.rect[1]       = c.rect.y;
                gc.rect[2]       = c.rect.w;
                gc.rect[3]       = c.rect.h;
                gc.clip_rect[0]  = c.clip_rect.x;
                gc.clip_rect[1]  = c.clip_rect.y;
                gc.clip_rect[2]  = c.clip_rect.w;
                gc.clip_rect[3]  = c.clip_rect.h;
                gc.uv_rect[0]    = c.uv_rect.x;
                gc.uv_rect[1]    = c.uv_rect.y;
                gc.uv_rect[2]    = c.uv_rect.w;
                gc.uv_rect[3]    = c.uv_rect.h;
                gc.sdf_px_range  = c.sdf_px_range;
                gc.extra[0]      = static_cast<float>(ui_atlas->width());
                gc.extra[1]      = static_cast<float>(ui_atlas->height());
                outCmds.push_back(gc);
            }
        });
    }
#endif
    AeFrameRecorderV3 tbl = rec.make_v3_table();
    if (frame.has_camera) {
        AeFrameCameraV3 cam = frame.camera;
        if (cam.aspect <= 1e-4f) cam.aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
        (void)tbl.set_camera(&rec, &cam);
    }
    for (size_t i = 0u; i < frame.instances.size(); ++i) {
        const int rc = tbl.push_instance_3d(&rec, &frame.instances[i]);
        if (rc != AE_V3_OK) {
            out_error = "push_instance_3d failed at draw index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    if (!frame.lights.empty()) {
        for (size_t i = 0u; i < frame.lights.size(); ++i) {
            const int rc = tbl.push_light(&rec, &frame.lights[i]);
            if (rc != AE_V3_OK) {
                out_error = "push_light failed at index " + std::to_string(i) +
                            " (rc=" + std::to_string(rc) + ")";
                return false;
            }
        }
    } else if (studio_light_override) {
        AeFrameLightV3 sun{};
        sun.light_type   = 0u;
        sun.direction[0] = -0.45f;
        sun.direction[1] = -0.82f;
        sun.direction[2] = -0.35f;
        sun.color[0]     = 1.0f;
        sun.color[1]     = 0.96f;
        sun.color[2]     = 0.90f;
        sun.intensity    = 2.8f;
        const int rc = tbl.push_light(&rec, &sun);
        if (rc != AE_V3_OK) {
            out_error = "push_light(studio_override) failed (rc=" + std::to_string(rc) + ")";
            return false;
        }
        out_studio_light_applied = true;
    }
    for (size_t i = 0u; i < frame.rects.size(); ++i) {
        const int rc = tbl.push_2d_rect(&rec, &frame.rects[i]);
        if (rc != AE_V3_OK) {
            out_error = "push_2d_rect failed at index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    for (size_t i = 0u; i < frame.images.size(); ++i) {
        const int rc = tbl.push_2d_image(&rec, &frame.images[i]);
        if (rc != AE_V3_OK) {
            out_error = "push_2d_image failed at index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    for (size_t i = 0u; i < frame.texts.size(); ++i) {
        const int rc = tbl.push_2d_text_utf8(&rec, &frame.texts[i].desc, frame.texts[i].utf8.c_str());
        if (rc != AE_V3_OK) {
            out_error = "push_2d_text_utf8 failed at index " + std::to_string(i) +
                        " (rc=" + std::to_string(rc) + ")";
            return false;
        }
    }
    if (bind_res && bind_res->ok && bind_res->atmosphere_applied) {
        rec.set_atmosphere(bind_res->atmosphere);
    }
    const bool need_rig = (bind_res && bind_res->ok) || (rig_pose && rig_pose->present);
    if (need_rig) {
        SceneManifestBindResult empty_bind{};
        const auto rrep = applyUnifiedRigPosesToMetalRecorder(
            bind_res ? *bind_res : empty_bind,
            renderer, slot_pool, rec,
            (rig_pose && rig_pose->present) ? rig_pose : nullptr,
            state_buf, prev_state_buf, 1.0, tick, tick_hz,
            "", false, 0.0f, nullptr, false);
        if (!rrep.ok) {
            out_error = "rig pose apply failed: " + rrep.error_message;
            return false;
        }
    }
    return true;
}

bool registerFallbackMeshesAndPaletteMetal(ae::gfx::T1MetalRenderer& renderer,
                                           const CapturedFrameCommandsV3& frame_a,
                                           const CapturedFrameCommandsV3& frame_b,
                                           std::string& out_err) {
    uint32_t max_mesh = 0u;
    uint32_t max_mat  = 0u;
    auto scan = [&](const CapturedFrameCommandsV3& f) {
        for (const auto& inst : f.instances) {
            if (inst.mesh_id != ae::gfx::T1_INVALID_INDEX && inst.mesh_id > max_mesh) {
                max_mesh = inst.mesh_id;
            }
            if (inst.material_id != ae::gfx::T1_INVALID_INDEX && inst.material_id > max_mat) {
                max_mat = inst.material_id;
            }
        }
    };
    scan(frame_a);
    scan(frame_b);

    std::vector<ae::gfx::ReifyVertex> verts;
    std::vector<uint32_t> indices;
    (void)buildProceduralReifyMesh("unit_cube", {1.0f, 1.0f, 1.0f}, 1.0f, 0u, verts, indices);
    for (uint32_t mid = 0u; mid <= max_mesh; ++mid) {
        const uint32_t reg = renderer.register_static_mesh(
            verts.data(), static_cast<uint32_t>(verts.size()),
            indices.data(), static_cast<uint32_t>(indices.size()));
        if (reg == ae::gfx::T1_INVALID_INDEX) {
            out_err = "Fallback mesh_id " + std::to_string(max_mesh) +
                      " exceeds T1MetalRenderer mesh capacity (" + std::to_string(mid) + ")";
            return false;
        }
    }

    static constexpr float kPalette[8][3] = {
        {0.72f, 0.72f, 0.74f},
        {0.85f, 0.22f, 0.18f},
        {0.18f, 0.65f, 0.88f},
        {0.22f, 0.78f, 0.34f},
        {0.92f, 0.74f, 0.18f},
        {0.68f, 0.26f, 0.84f},
        {0.90f, 0.48f, 0.16f},
        {0.88f, 0.88f, 0.92f},
    };
    while (renderer.material_count() <= max_mat) {
        const uint32_t idx = renderer.material_count();
        ae::gfx::T1PbrMaterial m{};
        m.base_color_factor[0] = kPalette[idx % 8u][0];
        m.base_color_factor[1] = kPalette[idx % 8u][1];
        m.base_color_factor[2] = kPalette[idx % 8u][2];
        m.base_color_factor[3] = 1.0f;
        m.pbr_factors[0]       = (idx % 3u == 1u) ? 0.35f : 0.08f;
        m.pbr_factors[1]       = 0.42f;
        m.pbr_factors[2]       = 1.0f;
        m.pbr_factors[3]       = 1.0f;
        if (renderer.register_material(m) == ae::gfx::T1_INVALID_INDEX) {
            out_err = "Fallback material_id " + std::to_string(max_mat) +
                      " exceeds T1MetalRenderer material capacity (" + std::to_string(renderer.material_count()) + ")";
            return false;
        }
    }
    return true;
}
#endif // AE_CLI_HAS_METAL_GFX

} // namespace

ForkPatchResult runForkPatch(const ForkPatchOptions& opts) {
    using Clock = std::chrono::steady_clock;
    const auto t_total0 = Clock::now();
    ForkPatchResult out{};

    const bool has_shader = !opts.patch_shader_path.empty();
    const bool has_cpp    = !opts.patch_cpp_path.empty();
    const bool has_after  = !opts.after_plugin_path.empty();
    const int  mode_count = (has_shader ? 1 : 0) + (has_cpp ? 1 : 0) + (has_after ? 1 : 0);

    if (opts.before_plugin_path.empty()) {
        out.exit_code     = 2;
        out.error_code    = "INVALID_ARGS";
        out.error_message = "reify fork-patch requires --before <lib.so> (or --game <lib.so>)";
        return out;
    }
    if (mode_count != 1) {
        out.exit_code     = 2;
        out.error_code    = "INVALID_ARGS";
        out.error_message = "reify fork-patch requires strictly one of --after <.so>, --patch-cpp <.cpp>, or --patch-shader <.glsl>";
        return out;
    }
    if (opts.panel_width < 64u || opts.panel_height < 64u) {
        out.exit_code     = 2;
        out.error_code    = "INVALID_ARGS";
        out.error_message = "reify fork-patch panel dimensions must be >= 64x64 (got " +
                            std::to_string(opts.panel_width) + "x" + std::to_string(opts.panel_height) + ")";
        return out;
    }
    if (!opts.font_path.empty()) {
        std::error_code fec;
        if (!fs::is_regular_file(fs::path(opts.font_path), fec)) {
            out.exit_code     = 1;
            out.error_code    = "SCENE_MANIFEST_FONT_LOAD_FAILED";
            out.error_message = "Explicit --font file does not exist or is not a regular file: " + opts.font_path;
            return out;
        }
    }
    if (has_shader) {
#if !defined(AE_CLI_HAS_GFX_INSPECT)
        out.exit_code     = 2;
        out.error_code    = "SHADER_PATCH_UNAVAILABLE";
        out.error_message = "reify fork-patch --patch-shader requires Vulkan GPU inspect build";
        return out;
#else
        if (opts.no_gpu) {
            out.exit_code     = 2;
            out.error_code    = "SHADER_PATCH_REQUIRES_GPU";
            out.error_message = "reify fork-patch --patch-shader cannot be combined with --no-gpu";
            return out;
        }
#endif
    }

    out.mode = has_shader ? "shader_patch" : (has_cpp ? "cpp_patch" : "so_pair");

    double build_ms      = 0.0;
    double fork_step_ms  = 0.0;
    double render_ms     = 0.0;
    double sheet_ms      = 0.0;
    bool   build_cache_hit = false;
    bool   studio_light_applied = false;
    std::string compiler_used;

#if defined(AE_CLI_HAS_GFX_INSPECT)
    const uint32_t pw = opts.panel_width;
    const uint32_t ph = opts.panel_height;
    const std::string spv_dir = resolveSpvDir(opts.shader_spv_dir, opts.argv0);
    const std::string src_dir = resolveShaderSrcDir(opts.shader_src_dir, spv_dir, opts.argv0);

    ae::gfx::T1ShaderSlot parsed_slot = ae::gfx::T1ShaderSlot::T1_SHADE_SSCS_COMP;
    if (has_shader && !parseShaderSlotName(opts.shader_slot, parsed_slot)) {
        out.exit_code     = 2;
        out.error_code    = "INVALID_SHADER_SLOT";
        out.error_message = "Unknown --shader-slot: " + opts.shader_slot;
        return out;
    }

    // Overlap Vulkan device + T1Renderer initialization with CPU C++ compile & mid-tick fork!
    ae::gfx::T1VulkanDevice vkdev;
    ae::gfx::T1Renderer     renderer;
    bool                    gpu_dev_ok = false;
    bool                    gpu_ren_ok = false;
    std::string             gpu_derr;
    std::string             gpu_rerr;
    std::thread             gpu_init_thread;

    struct GpuGuard {
        std::thread&             init_th;
        std::thread              shutdown_th;
        ae::gfx::T1Renderer&     ren;
        ae::gfx::T1VulkanDevice& dev;
        bool&                    ren_ok;
        bool&                    dev_ok;
        bool                     released = false;
        ~GpuGuard() {
            if (init_th.joinable()) init_th.join();
            if (shutdown_th.joinable()) shutdown_th.join();
            if (!released) {
                if (ren_ok) ren.shutdown();
                if (dev_ok) dev.shutdown();
            }
        }
    } gpu_guard{gpu_init_thread, std::thread{}, renderer, vkdev, gpu_ren_ok, gpu_dev_ok};

    if (!opts.no_gpu) {
        gpu_init_thread = std::thread([&]() {
            ae::gfx::T1DeviceConfig dcfg{};
            dcfg.enable_validation = opts.validate_vulkan;
            dcfg.enable_swapchain  = false;
            dcfg.app_name          = "reify_fork_patch";
            if (opts.assets_manifest_path.empty()) {
                dcfg.gpu_slab_size_bytes     = 16ull * 1024ull * 1024ull;
                dcfg.async_upload_ring_bytes = 2ull * 1024ull * 1024ull;
            }
            gpu_dev_ok = vkdev.init(dcfg, gpu_derr);
            if (!gpu_dev_ok) return;

            ae::gfx::T1RendererConfig rcfg{};
            rcfg.width             = pw;
            rcfg.height            = ph;
            rcfg.output_width      = pw;
            rcfg.output_height     = ph;
            rcfg.max_tier          = ae::gfx::QualityTier::T1;
            rcfg.active_tier       = ae::gfx::QualityTier::T1;
            rcfg.enable_inspect    = false;
            rcfg.strict_submission = false;
            rcfg.shader_spv_dir    = spv_dir;
            rcfg.shader_src_dir    = src_dir;

            if (opts.assets_manifest_path.empty()) {
                // Lightweight fallback unit-cube scene: avoid allocating 32+ MiB unused staging/geometry VRAM.
                rcfg.csm_resolution      = 512u;
                rcfg.max_instances       = 256u;
                rcfg.max_meshes          = 64u;
                rcfg.max_vertices        = 8192u;
                rcfg.max_indices         = 32768u;
                rcfg.max_skin_bind_verts = 64u;
                rcfg.max_skin_out_verts  = 64u;
            } else {
                rcfg.csm_resolution = 1024u;
                rcfg.max_instances  = 2048u;
            }

            if (has_shader) {
                if (parsed_slot == ae::gfx::T1ShaderSlot::T2_RESOLVE_COMP && vkdev.mesh_shader_enabled()) {
                    rcfg.max_tier    = ae::gfx::QualityTier::T2;
                    rcfg.active_tier = ae::gfx::QualityTier::T2;
                } else if (parsed_slot == ae::gfx::T1ShaderSlot::T3_SHADE_HDR_COMP &&
                           vkdev.mesh_shader_enabled() && vkdev.ray_query_enabled()) {
                    rcfg.max_tier    = ae::gfx::QualityTier::T3;
                    rcfg.active_tier = ae::gfx::QualityTier::T3;
                }
            }

            gpu_ren_ok = renderer.init(vkdev, rcfg, gpu_rerr);
            if (gpu_ren_ok) {
                renderer.set_compute_sha256_on_readback(false);
            }
        });
    }
#endif

    // -------------------------------------------------------------------------
    // Stage 1: Resolve / Compile AFTER plugin (content-addressed fork_<sha12>.so)
    // -------------------------------------------------------------------------
    std::string effective_after_so = opts.after_plugin_path;
    if (has_cpp) {
        CompileSoResult cr = compileSingleTuPatch(opts);
        build_ms        = cr.build_ms;
        build_cache_hit = cr.cache_hit;
        compiler_used   = cr.compiler_used;
        if (!cr.ok) {
            out.exit_code     = 1;
            out.error_code    = "PATCH_CPP_BUILD_FAILED";
            out.error_message = cr.error_output;
            Json j = Json::object();
            j["protocol"]       = "reify.fork_patch/1";
            j["ok"]             = false;
            j["visual_quality"] = "not_measured";
            j["mode"]           = out.mode;
            j["error_code"]     = out.error_code;
            j["error_message"]  = out.error_message;
            out.report          = std::move(j);
            return out;
        }
        effective_after_so = cr.output_so_path;
    } else if (has_shader) {
        effective_after_so = opts.before_plugin_path;
    }

    // Stage `.so` files via content-addressed paths (never in-place overwrite)
    std::string staged_before_so = GamePlugin::stageVersionedPluginPath(opts.before_plugin_path, opts.cache_dir);
    std::string staged_after_so  = has_shader
        ? staged_before_so
        : GamePlugin::stageVersionedPluginPath(effective_after_so, opts.cache_dir, staged_before_so);

    // -------------------------------------------------------------------------
    // Stage 2: Parallel Mid-Tick Snapshot Fork & Causal Numerical Diff
    // -------------------------------------------------------------------------
    const auto t_fork0 = Clock::now();
    GamePlugin before_plug, after_plug;
    before_plug.load(staged_before_so);
    if (!has_shader) {
        after_plug.load(staged_after_so);
    }

    DiffOptions dopts{};
    dopts.before_plugin_path    = opts.before_plugin_path;
    dopts.after_plugin_path     = has_shader ? opts.before_plugin_path : effective_after_so;
    dopts.snapshot_path         = opts.snapshot_path;
    dopts.tape_path             = opts.tape_path;
    dopts.config_path           = opts.config_path;
    dopts.data_pack_path        = opts.data_pack_path;
    dopts.seed                  = opts.seed;
    dopts.has_explicit_seed     = opts.has_explicit_seed;
    dopts.ticks                 = opts.window_ticks;
    dopts.has_explicit_ticks    = true;
    dopts.fork_window_ticks     = opts.window_ticks;
    dopts.render_tick           = opts.render_tick;
    dopts.speed_num             = opts.speed_num;
    dopts.speed_den             = opts.speed_den;
    dopts.parallel_fork         = opts.parallel_fork && !has_shader;
    dopts.compare_cpu_frames    = false;
    dopts.compare_draw_cmds     = true;
    dopts.compare_audio_pcm     = !has_shader;
    dopts.capture_render_frames = true;

    DiffResult diff_res = runCausalDiff(before_plug, has_shader ? before_plug : after_plug, dopts);
    fork_step_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_fork0).count();

    const uint64_t render_tick = diff_res.has_captured_render_frames
        ? diff_res.effective_render_tick
        : (diff_res.forked_from_snapshot
               ? (diff_res.ticks_executed > 0u ? (diff_res.fork_from_tick + diff_res.ticks_executed - 1u)
                                               : diff_res.fork_from_tick)
               : (diff_res.ticks_executed > 0u ? (diff_res.ticks_executed - 1u) : 0u));

    // -------------------------------------------------------------------------
    // Stage 3: Real GPU Render (BEFORE & AFTER) + Optional GLSL Hot-Swap + 2x2 Sheet
    // -------------------------------------------------------------------------
    std::string render_source = "UNOBSERVED";
    std::string asset_binding = "UNOBSERVED";
    VisualDiffStats vstats{};
    bool has_visual_diff = false;
    Json shader_swap_json = Json(nullptr);
    bool shader_swap_failed = false;

#if defined(AE_CLI_HAS_GFX_INSPECT)
    if (has_shader && !diff_res.has_captured_render_frames) {
        out.exit_code     = 2;
        out.error_code    = "SHADER_PATCH_NO_FRAME";
        out.error_message = "reify fork-patch --patch-shader requires captured render frames (plugin build_frame absent)";
        return out;
    }
    if (!opts.no_gpu && diff_res.has_captured_render_frames) {
        const auto t_ren0 = Clock::now();
        std::vector<std::string> collected_texts;
        for (const auto& t : diff_res.before_render_frame.texts) {
            if (!t.utf8.empty()) collected_texts.push_back(t.utf8);
        }
        for (const auto& t : diff_res.after_render_frame.texts) {
            if (!t.utf8.empty()) collected_texts.push_back(t.utf8);
        }

#if defined(AE_CLI_HAS_RUNTIME)
        ae::ui::FontAtlas ui_atlas;
        bool has_ui_atlas = false;
        bool fallback_atlas_built = false;
        // Overlap CPU TTF MSDF glyph rasterization with the background Vulkan init thread (0 ms critical-path cost).
        if (opts.assets_manifest_path.empty() && !collected_texts.empty()) {
            const char* env_font_c = std::getenv("REIFY_FONT_PATH");
            const std::string eff_font = !opts.font_path.empty()
                ? opts.font_path
                : ((env_font_c && env_font_c[0] != '\0') ? std::string(env_font_c) : std::string{});
            std::vector<uint32_t> cps;
            cps.push_back(0x20u);
            for (const auto& s : collected_texts) {
                for (uint32_t cp : ae::ui::utf8_decode_all(s)) {
                    if (cp >= 0x20u) cps.push_back(cp);
                }
            }
            std::sort(cps.begin(), cps.end());
            cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
            ae::ui::FontAtlasConfig fcfg{};
            fcfg.atlas_width      = 256u;
            fcfg.atlas_height     = 256u;
            fcfg.em_size_px       = 24.0f;
            fcfg.auto_expand      = true;
            fcfg.max_atlas_width  = 4096u;
            fcfg.max_atlas_height = 4096u;
            fcfg.format           = ae::ui::AtlasFormat::MSDF_RGB8;
            if (!eff_font.empty()) {
                fallback_atlas_built = ui_atlas.build_from_ttf_file(eff_font, cps, fcfg);
                if (!fallback_atlas_built) {
                    if (gpu_init_thread.joinable()) gpu_init_thread.join();
                    out.exit_code     = 1;
                    out.error_code    = "SCENE_MANIFEST_FONT_LOAD_FAILED";
                    out.error_message = "Failed loading explicit --font TTF file: " + eff_font;
                    return out;
                }
            } else {
                ui_atlas.build_fallback_only(cps, fcfg);
                fallback_atlas_built = !ui_atlas.pixels().empty();
            }
        }
#endif

        if (gpu_init_thread.joinable()) gpu_init_thread.join();
        if (!gpu_dev_ok) {
            out.exit_code     = 2;
            out.error_code    = "VULKAN_INIT_FAILED";
            out.error_message = gpu_derr;
            return out;
        }
        render_source = vkdev.is_software_rasterizer() ? "SOFTWARE_RASTER_CPU" : "GPU_REAL";
        if (!gpu_ren_ok) {
            out.exit_code     = 2;
            out.error_code    = "RENDERER_INIT_FAILED";
            out.error_message = gpu_rerr;
            return out;
        }

        SceneManifest manifest{};
        SceneManifestBindResult bind_res{};
        bool has_manifest = false;
        if (!opts.assets_manifest_path.empty()) {
            SceneManifestLoadResult mp = loadSceneManifestFile(opts.assets_manifest_path);
            if (!mp.ok) {
                out.exit_code     = 1;
                out.error_code    = mp.error_code.empty() ? "MANIFEST_INVALID" : mp.error_code;
                out.error_message = mp.error_message;
                return out;
            }
            manifest = std::move(mp.manifest);
#if defined(AE_CLI_HAS_RUNTIME)
            bind_res = bindSceneManifestToT1Renderer(manifest, renderer, opts.font_path, collected_texts, &ui_atlas);
            has_ui_atlas = bind_res.font_loaded;
#else
            bind_res = bindSceneManifestToT1Renderer(manifest, renderer, opts.font_path, collected_texts, nullptr);
#endif
            if (!bind_res.ok) {
                out.exit_code     = 1;
                out.error_code    = bind_res.error_code.empty() ? "MANIFEST_BIND_FAILED" : bind_res.error_code;
                out.error_message = bind_res.error_message;
                return out;
            }
            has_manifest  = true;
            asset_binding = "MANIFEST_VERIFIED";
        } else {
            std::string fb_err;
            if (!registerFallbackMeshesAndPalette(renderer, diff_res.before_render_frame, diff_res.after_render_frame, fb_err)) {
                out.exit_code     = 2;
                out.error_code    = "FALLBACK_ASSET_CAPACITY_EXCEEDED";
                out.error_message = fb_err;
                return out;
            }
            asset_binding = "FALLBACK_UNIT_CUBE";
#if defined(AE_CLI_HAS_RUNTIME)
            if (fallback_atlas_built) {
                has_ui_atlas = renderer.upload_ui_font_atlas_rgb8(
                    0u, ui_atlas.pixels().data(),
                    ui_atlas.width(), ui_atlas.height(), "fork_patch_font_msdf");
            }
#endif
        }

        const GamePlugin& effective_after_plug = has_shader ? before_plug : after_plug;
        const ProbedRigPoseV1 rig_before = probeRigPoseV1FromSymbol(before_plug.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
        const ProbedRigPoseV1 rig_after  = has_shader
            ? rig_before
            : probeRigPoseV1FromSymbol(after_plug.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
        SkinnedMeshSlotPool slot_pool;

        AlignedStateBuffer before_st(std::max<size_t>(16u, before_plug.stateBytes()), std::max<size_t>(16u, before_plug.stateAlign()));
        AlignedStateBuffer before_pv(std::max<size_t>(16u, before_plug.stateBytes()), std::max<size_t>(16u, before_plug.stateAlign()));
        AlignedStateBuffer after_st(std::max<size_t>(16u, effective_after_plug.stateBytes()), std::max<size_t>(16u, effective_after_plug.stateAlign()));
        AlignedStateBuffer after_pv(std::max<size_t>(16u, effective_after_plug.stateBytes()), std::max<size_t>(16u, effective_after_plug.stateAlign()));
        const void* before_st_ptr = nullptr;
        const void* before_pv_ptr = nullptr;
        const void* after_st_ptr  = nullptr;
        const void* after_pv_ptr  = nullptr;
        if (!diff_res.before_render_state.empty() && diff_res.before_render_state.size() == before_plug.stateBytes()) {
            std::memcpy(before_st.data(), diff_res.before_render_state.data(), before_plug.stateBytes());
            before_st_ptr = before_st.data();
        }
        if (!diff_res.before_render_prev_state.empty() && diff_res.before_render_prev_state.size() == before_plug.stateBytes()) {
            std::memcpy(before_pv.data(), diff_res.before_render_prev_state.data(), before_plug.stateBytes());
            before_pv_ptr = before_pv.data();
        }
        if (!diff_res.after_render_state.empty() && diff_res.after_render_state.size() == effective_after_plug.stateBytes()) {
            std::memcpy(after_st.data(), diff_res.after_render_state.data(), effective_after_plug.stateBytes());
            after_st_ptr = after_st.data();
        }
        if (!diff_res.after_render_prev_state.empty() && diff_res.after_render_prev_state.size() == effective_after_plug.stateBytes()) {
            std::memcpy(after_pv.data(), diff_res.after_render_prev_state.data(), effective_after_plug.stateBytes());
            after_pv_ptr = after_pv.data();
        }

        ae::gfx::T1FrameRecorder rec_before, rec_after;
        std::string rec_err;
        if (!populateRecorderFromCaptured(diff_res.before_render_frame, pw, ph, render_tick,
                                          before_plug.tickHz(),
                                          has_manifest ? &manifest : nullptr,
                                          has_manifest ? &bind_res : nullptr,
                                          renderer, slot_pool,
                                          (rig_before.present && before_st_ptr) ? &rig_before : nullptr,
                                          before_st_ptr, before_pv_ptr ? before_pv_ptr : before_st_ptr,
#if defined(AE_CLI_HAS_RUNTIME)
                                          has_ui_atlas ? &ui_atlas : nullptr,
#endif
                                          opts.studio_light_override, studio_light_applied,
                                          rec_before, rec_err)) {
            out.exit_code     = 2;
            out.error_code    = "RECORD_BEFORE_FAILED";
            out.error_message = "BEFORE frame reconstruction failed: " + rec_err;
            return out;
        }
        if (!populateRecorderFromCaptured(diff_res.after_render_frame, pw, ph, render_tick,
                                          effective_after_plug.tickHz(),
                                          has_manifest ? &manifest : nullptr,
                                          has_manifest ? &bind_res : nullptr,
                                          renderer, slot_pool,
                                          (rig_after.present && after_st_ptr) ? &rig_after : nullptr,
                                          after_st_ptr, after_pv_ptr ? after_pv_ptr : after_st_ptr,
#if defined(AE_CLI_HAS_RUNTIME)
                                          has_ui_atlas ? &ui_atlas : nullptr,
#endif
                                          opts.studio_light_override, studio_light_applied,
                                          rec_after, rec_err)) {
            out.exit_code     = 2;
            out.error_code    = "RECORD_AFTER_FAILED";
            out.error_message = "AFTER frame reconstruction failed: " + rec_err;
            return out;
        }

        ae::gfx::T1FrameStats st_before{}, st_after{};
        ae::gfx::T1ReadbackData rb_before{}, rb_after{};
        if (!renderer.render_frame(rec_before, true, false, st_before, &rb_before, nullptr)) {
            out.exit_code     = 2;
            out.error_code    = "RENDER_BEFORE_FAILED";
            out.error_message = "T1Renderer::render_frame failed for BEFORE";
            return out;
        }

        if (has_shader) {
            const auto glsl_bytes = readRegularFileOnce(opts.patch_shader_path, false).bytes;
            const std::string glsl_src(reinterpret_cast<const char*>(glsl_bytes.data()), glsl_bytes.size());
            const ae::gfx::T1ShaderHotSwapResult sw =
                renderer.hot_swap_shader(parsed_slot, glsl_src, opts.no_cache, src_dir);
            build_ms = sw.compile_ms + sw.pso_create_ms;
            shader_swap_json = Json::object();
            shader_swap_json["ok"]                   = sw.ok;
            shader_swap_json["rolled_back"]          = sw.rolled_back;
            shader_swap_json["slot"]                 = opts.shader_slot;
            shader_swap_json["cache_hit"]            = sw.cache_hit;
            shader_swap_json["compile_ms"]           = round4(sw.compile_ms);
            shader_swap_json["pso_create_ms"]        = round4(sw.pso_create_ms);
            shader_swap_json["total_ms"]             = round4(sw.total_ms);
            shader_swap_json["pending_retired_psos"] = static_cast<int64_t>(sw.pending_retired_psos);
            shader_swap_json["source_sha256"]        = sw.source_sha256;
            shader_swap_json["error_message"]        = sw.error_message;
            shader_swap_failed = !sw.ok;
        }

        // Render AFTER (even when shader hot-swap rolled back: proves 0-downtime existing pipeline!)
        if (!renderer.render_frame(rec_after, true, false, st_after, &rb_after, nullptr)) {
            out.exit_code     = 2;
            out.error_code    = "RENDER_AFTER_FAILED";
            out.error_message = "T1Renderer::render_frame failed for AFTER";
            return out;
        }

        // Overlap Vulkan teardown concurrently with CPU 2x2 sheet composition, PNG encoding & JSON write.
        // GpuGuard guarantees shutdown_th is joined cleanly before runForkPatch returns.
        render_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ren0).count();
        gpu_guard.released = true;
        gpu_guard.shutdown_th = std::thread([&]() {
            renderer.shutdown();
            vkdev.shutdown();
        });

        // Build 2x2 surgical diff sheet (2048x1024 default)
        const auto t_sh0 = Clock::now();
        const float zn = rec_before.camera().z_near > 0.0f ? rec_before.camera().z_near : 0.1f;
        const float zf = rec_before.camera().z_far  > zn   ? rec_before.camera().z_far  : 200.0f;
        std::vector<uint8_t> sheet_rgb;
        vstats = buildSurgicalDiffSheet2x2(
            pw, ph, render_tick, zn, zf,
            rb_before.rgba8, rb_after.rgba8,
            rb_before.object_id, rb_after.object_id,
            rb_before.depth, rb_after.depth,
            sheet_rgb);
        has_visual_diff = true;

        std::string sheet_path = opts.sheet_out_path;
        if (sheet_path.empty()) {
            fs::path base_dir = !opts.out_dir.empty() ? fs::path(opts.out_dir) : fs::temp_directory_path();
            sheet_path = (base_dir / "fork_diff_sheet.png").string();
        }
        std::string png_sha;
        const bool wrote_png = writeDeterministicRgbPng(sheet_path, pw * 2u, ph * 2u, sheet_rgb, png_sha);
        if (!wrote_png) {
            out.exit_code     = 2;
            out.error_code    = "SHEET_WRITE_FAILED";
            out.error_message = "Failed writing fork_diff_sheet.png to " + sheet_path;
            return out;
        }
        out.sheet_path   = sheet_path;
        out.sheet_sha256 = png_sha;
        sheet_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_sh0).count();
    }
#elif defined(AE_CLI_HAS_METAL_GFX)
    if (!opts.no_gpu && diff_res.has_captured_render_frames) {
        const auto t_ren0 = Clock::now();
        const uint32_t pw = opts.panel_width;
        const uint32_t ph = opts.panel_height;

        std::vector<std::string> collected_texts;
        for (const auto& t : diff_res.before_render_frame.texts) {
            if (!t.utf8.empty()) collected_texts.push_back(t.utf8);
        }
        for (const auto& t : diff_res.after_render_frame.texts) {
            if (!t.utf8.empty()) collected_texts.push_back(t.utf8);
        }

        const char* env_font_c = std::getenv("REIFY_FONT_PATH");
        const std::string eff_font = !opts.font_path.empty()
            ? opts.font_path
            : ((env_font_c && env_font_c[0] != '\0') ? std::string(env_font_c) : std::string{});

#if defined(AE_CLI_HAS_RUNTIME)
        ae::ui::FontAtlas ui_atlas;
        bool has_ui_atlas = false;
        bool fallback_atlas_built = false;
        if (opts.assets_manifest_path.empty() && !collected_texts.empty()) {
            std::vector<uint32_t> cps;
            cps.push_back(0x20u);
            for (const auto& s : collected_texts) {
                for (uint32_t cp : ae::ui::utf8_decode_all(s)) {
                    if (cp >= 0x20u) cps.push_back(cp);
                }
            }
            std::sort(cps.begin(), cps.end());
            cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
            ae::ui::FontAtlasConfig fcfg{};
            fcfg.atlas_width      = 256u;
            fcfg.atlas_height     = 256u;
            fcfg.em_size_px       = 24.0f;
            fcfg.auto_expand      = true;
            fcfg.max_atlas_width  = 4096u;
            fcfg.max_atlas_height = 4096u;
            fcfg.format           = ae::ui::AtlasFormat::MSDF_RGB8;
            if (!eff_font.empty()) {
                fallback_atlas_built = ui_atlas.build_from_ttf_file(eff_font, cps, fcfg);
                if (!fallback_atlas_built) {
                    out.exit_code     = 1;
                    out.error_code    = "SCENE_MANIFEST_FONT_LOAD_FAILED";
                    out.error_message = "Failed loading explicit --font TTF file: " + eff_font;
                    return out;
                }
            } else {
                ui_atlas.build_fallback_only(cps, fcfg);
                fallback_atlas_built = !ui_atlas.pixels().empty();
            }
        }
#endif

        ae::gfx::T1MetalRenderer renderer;
        ae::gfx::T1MetalConfig mcfg{};
        mcfg.width               = pw;
        mcfg.height              = ph;
        mcfg.csm_resolution      = 1024u;
        mcfg.max_instances       = 2048u;
        mcfg.max_meshes          = 256u;
        mcfg.max_materials       = 256u;
        mcfg.max_ui_cmds         = 2048u;
        mcfg.strict_submission   = !opts.assets_manifest_path.empty();
        mcfg.enable_validation   = opts.validate_vulkan;
        std::string m_err;
        if (!renderer.init(mcfg, m_err)) {
            out.exit_code     = 2;
            out.error_code    = "RENDERER_INIT_FAILED";
            out.error_message = m_err.empty() ? "T1MetalRenderer init failed" : m_err;
            return out;
        }
        struct MetalGuard {
            ae::gfx::T1MetalRenderer& ren;
            ~MetalGuard() {
                ren.wait_idle();
                ren.shutdown();
            }
        } metal_guard{renderer};
        renderer.set_compute_sha256_on_readback(false);
        render_source = "GPU_REAL";

        SceneManifest manifest{};
        SceneManifestBindResult bind_res{};
        bool has_manifest = false;
        if (!opts.assets_manifest_path.empty()) {
            SceneManifestLoadResult mp = loadSceneManifestFile(opts.assets_manifest_path);
            if (!mp.ok) {
                out.exit_code     = 1;
                out.error_code    = mp.error_code.empty() ? "MANIFEST_INVALID" : mp.error_code;
                out.error_message = mp.error_message;
                return out;
            }
            manifest = std::move(mp.manifest);
            const bool has_explicit_font = !eff_font.empty() ||
                (manifest.has_font && !manifest.font.resolved_path.empty());
#if defined(AE_CLI_HAS_RUNTIME)
            const std::vector<std::string> manifest_texts =
                has_explicit_font ? collected_texts : std::vector<std::string>{};
            bind_res = bindSceneManifestToT1MetalRenderer(manifest, renderer, eff_font, manifest_texts, &ui_atlas);
            has_ui_atlas = bind_res.font_loaded;
            if (bind_res.ok && !has_ui_atlas && !has_explicit_font && !collected_texts.empty()) {
                std::vector<uint32_t> cps;
                cps.push_back(0x20u);
                for (const auto& s : collected_texts) {
                    for (uint32_t cp : ae::ui::utf8_decode_all(s)) {
                        if (cp >= 0x20u) cps.push_back(cp);
                    }
                }
                std::sort(cps.begin(), cps.end());
                cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
                ae::ui::FontAtlasConfig fcfg{};
                fcfg.atlas_width      = 256u;
                fcfg.atlas_height     = 256u;
                fcfg.em_size_px       = 24.0f;
                fcfg.auto_expand      = true;
                fcfg.max_atlas_width  = 4096u;
                fcfg.max_atlas_height = 4096u;
                fcfg.format           = ae::ui::AtlasFormat::MSDF_RGB8;
                ui_atlas.build_fallback_only(cps, fcfg);
                if (!ui_atlas.pixels().empty()) {
                    has_ui_atlas = renderer.upload_ui_font_atlas_rgb8(
                        0u, ui_atlas.pixels().data(),
                        ui_atlas.width(), ui_atlas.height(), "fork_patch_font_fallback");
                }
            }
#else
            bind_res = bindSceneManifestToT1MetalRenderer(manifest, renderer, eff_font, collected_texts, nullptr);
#endif
            if (!bind_res.ok) {
                out.exit_code     = 1;
                out.error_code    = bind_res.error_code.empty() ? "MANIFEST_BIND_FAILED" : bind_res.error_code;
                out.error_message = bind_res.error_message;
                return out;
            }
            has_manifest  = true;
            asset_binding = "MANIFEST_VERIFIED";
        } else {
            std::string fb_err;
            if (!registerFallbackMeshesAndPaletteMetal(renderer, diff_res.before_render_frame, diff_res.after_render_frame, fb_err)) {
                out.exit_code     = 2;
                out.error_code    = "FALLBACK_ASSET_CAPACITY_EXCEEDED";
                out.error_message = fb_err;
                return out;
            }
            asset_binding = "FALLBACK_UNIT_CUBE";
#if defined(AE_CLI_HAS_RUNTIME)
            if (fallback_atlas_built) {
                has_ui_atlas = renderer.upload_ui_font_atlas_rgb8(
                    0u, ui_atlas.pixels().data(),
                    ui_atlas.width(), ui_atlas.height(), "fork_patch_font_msdf");
            }
#endif
        }

        const GamePlugin& effective_after_plug = after_plug;
        const ProbedRigPoseV1 rig_before = probeRigPoseV1FromSymbol(before_plug.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
        const ProbedRigPoseV1 rig_after  = probeRigPoseV1FromSymbol(after_plug.lookupSymbol(AE_RIG_POSE_V1_SYMBOL));
        SkinnedMeshSlotPool slot_pool;

        AlignedStateBuffer before_st(std::max<size_t>(16u, before_plug.stateBytes()), std::max<size_t>(16u, before_plug.stateAlign()));
        AlignedStateBuffer before_pv(std::max<size_t>(16u, before_plug.stateBytes()), std::max<size_t>(16u, before_plug.stateAlign()));
        AlignedStateBuffer after_st(std::max<size_t>(16u, effective_after_plug.stateBytes()), std::max<size_t>(16u, effective_after_plug.stateAlign()));
        AlignedStateBuffer after_pv(std::max<size_t>(16u, effective_after_plug.stateBytes()), std::max<size_t>(16u, effective_after_plug.stateAlign()));
        const void* before_st_ptr = nullptr;
        const void* before_pv_ptr = nullptr;
        const void* after_st_ptr  = nullptr;
        const void* after_pv_ptr  = nullptr;
        if (!diff_res.before_render_state.empty() && diff_res.before_render_state.size() == before_plug.stateBytes()) {
            std::memcpy(before_st.data(), diff_res.before_render_state.data(), before_plug.stateBytes());
            before_st_ptr = before_st.data();
        }
        if (!diff_res.before_render_prev_state.empty() && diff_res.before_render_prev_state.size() == before_plug.stateBytes()) {
            std::memcpy(before_pv.data(), diff_res.before_render_prev_state.data(), before_plug.stateBytes());
            before_pv_ptr = before_pv.data();
        }
        if (!diff_res.after_render_state.empty() && diff_res.after_render_state.size() == effective_after_plug.stateBytes()) {
            std::memcpy(after_st.data(), diff_res.after_render_state.data(), effective_after_plug.stateBytes());
            after_st_ptr = after_st.data();
        }
        if (!diff_res.after_render_prev_state.empty() && diff_res.after_render_prev_state.size() == effective_after_plug.stateBytes()) {
            std::memcpy(after_pv.data(), diff_res.after_render_prev_state.data(), effective_after_plug.stateBytes());
            after_pv_ptr = after_pv.data();
        }

        ae::gfx::T1MetalFrameRecorder rec_before, rec_after;
        std::string rec_err;
        if (!populateMetalRecorderFromCaptured(diff_res.before_render_frame, pw, ph, render_tick,
                                               before_plug.tickHz(),
                                               has_manifest ? &manifest : nullptr,
                                               has_manifest ? &bind_res : nullptr,
                                               renderer, slot_pool,
                                               (rig_before.present && before_st_ptr) ? &rig_before : nullptr,
                                               before_st_ptr, before_pv_ptr ? before_pv_ptr : before_st_ptr,
#if defined(AE_CLI_HAS_RUNTIME)
                                               has_ui_atlas ? &ui_atlas : nullptr,
#endif
                                               opts.studio_light_override, studio_light_applied,
                                               rec_before, rec_err)) {
            out.exit_code     = 2;
            out.error_code    = "RECORD_BEFORE_FAILED";
            out.error_message = "BEFORE frame reconstruction failed: " + rec_err;
            return out;
        }
        if (!populateMetalRecorderFromCaptured(diff_res.after_render_frame, pw, ph, render_tick,
                                               effective_after_plug.tickHz(),
                                               has_manifest ? &manifest : nullptr,
                                               has_manifest ? &bind_res : nullptr,
                                               renderer, slot_pool,
                                               (rig_after.present && after_st_ptr) ? &rig_after : nullptr,
                                               after_st_ptr, after_pv_ptr ? after_pv_ptr : after_st_ptr,
#if defined(AE_CLI_HAS_RUNTIME)
                                               has_ui_atlas ? &ui_atlas : nullptr,
#endif
                                               opts.studio_light_override, studio_light_applied,
                                               rec_after, rec_err)) {
            out.exit_code     = 2;
            out.error_code    = "RECORD_AFTER_FAILED";
            out.error_message = "AFTER frame reconstruction failed: " + rec_err;
            return out;
        }

        ae::gfx::T1FrameStats st_before{}, st_after{};
        ae::gfx::T1ReadbackData rb_before{}, rb_after{};
        if (!renderer.render_frame(rec_before, true, st_before, &rb_before, nullptr)) {
            out.exit_code     = 2;
            out.error_code    = "RENDER_BEFORE_FAILED";
            out.error_message = "T1MetalRenderer::render_frame failed for BEFORE";
            return out;
        }
        if (!renderer.render_frame(rec_after, true, st_after, &rb_after, nullptr)) {
            out.exit_code     = 2;
            out.error_code    = "RENDER_AFTER_FAILED";
            out.error_message = "T1MetalRenderer::render_frame failed for AFTER";
            return out;
        }
        render_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ren0).count();

        const auto t_sh0 = Clock::now();
        const float zn = rec_before.camera().z_near > 0.0f ? rec_before.camera().z_near : 0.1f;
        const float zf = rec_before.camera().z_far  > zn   ? rec_before.camera().z_far  : 200.0f;
        std::vector<uint8_t> sheet_rgb;
        vstats = buildSurgicalDiffSheet2x2(
            pw, ph, render_tick, zn, zf,
            rb_before.rgba8, rb_after.rgba8,
            rb_before.object_id, rb_after.object_id,
            rb_before.depth, rb_after.depth,
            sheet_rgb);
        has_visual_diff = true;

        std::string sheet_path = opts.sheet_out_path;
        if (sheet_path.empty()) {
            fs::path base_dir = !opts.out_dir.empty() ? fs::path(opts.out_dir) : fs::temp_directory_path();
            sheet_path = (base_dir / "fork_diff_sheet.png").string();
        }
        std::string png_sha;
        const bool wrote_png = writeDeterministicRgbPng(sheet_path, pw * 2u, ph * 2u, sheet_rgb, png_sha);
        if (!wrote_png) {
            out.exit_code     = 2;
            out.error_code    = "SHEET_WRITE_FAILED";
            out.error_message = "Failed writing fork_diff_sheet.png to " + sheet_path;
            return out;
        }
        out.sheet_path   = sheet_path;
        out.sheet_sha256 = png_sha;
        sheet_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_sh0).count();
    }
#endif // AE_CLI_HAS_GFX_INSPECT / AE_CLI_HAS_METAL_GFX

    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total0).count();
    const bool visual_diff_detected = has_visual_diff &&
        (vstats.bbox.has_diff || vstats.changed_object_id_pixels > 0u || vstats.changed_depth_pixels > 0u);
    const bool overall_identical = diff_res.identical && !visual_diff_detected;
    out.identical = overall_identical;
    out.ok        = !shader_swap_failed;

    Json j = Json::object();
    j["protocol"]        = "reify.fork_patch/1";
    j["ok"]              = out.ok;
    j["visual_quality"]  = "not_measured";
    j["mode"]            = out.mode;
    j["identical"]       = overall_identical;
    j["lighting_override"] = studio_light_applied ? "studio_sun" : "none";
    j["fork_from_tick"]  = static_cast<int64_t>(diff_res.fork_from_tick);
    j["window_ticks"]    = static_cast<int64_t>(diff_res.ticks_executed);
    j["render_tick"]     = static_cast<int64_t>(render_tick);
    j["snapshot_format"] = diff_res.forked_from_snapshot ? diff_res.snapshot_format : std::string("none");
    j["before_plugin"]   = opts.before_plugin_path;
    j["after_plugin"]    = has_shader ? opts.before_plugin_path : effective_after_so;
    j["staged_before"]   = staged_before_so;
    j["staged_after"]    = staged_after_so;
    j["render_source"]   = render_source;
    j["asset_binding"]   = asset_binding;
    if (has_cpp) {
        j["compiler"]        = compiler_used;
        j["build_cache_hit"] = build_cache_hit;
    }

    j["diff"] = diffResultToJson(diff_res);

    if (has_visual_diff) {
        Json pb = Json::object();
        pb["has_diff"]       = vstats.bbox.has_diff;
        pb["x"]              = static_cast<int64_t>(vstats.bbox.x);
        pb["y"]              = static_cast<int64_t>(vstats.bbox.y);
        pb["w"]              = static_cast<int64_t>(vstats.bbox.w);
        pb["h"]              = static_cast<int64_t>(vstats.bbox.h);
        pb["changed_pixels"] = static_cast<int64_t>(vstats.bbox.changed_pixels);
        pb["total_pixels"]   = static_cast<int64_t>(vstats.bbox.total_pixels);
        pb["max_abs_diff"]   = static_cast<int64_t>(vstats.bbox.max_abs_diff);
        pb["width"]          = static_cast<int64_t>(vstats.bbox.width);
        pb["height"]         = static_cast<int64_t>(vstats.bbox.height);
        j["pixel_diff_bbox"]           = std::move(pb);
        j["mae_rgb8"]                  = round4(vstats.mae_rgb8);
        j["psnr_db"]                   = round4(vstats.psnr_db);
        j["changed_object_id_pixels"]  = static_cast<int64_t>(vstats.changed_object_id_pixels);
        j["changed_depth_pixels"]      = static_cast<int64_t>(vstats.changed_depth_pixels);
        j["color_only_changed_pixels"] = static_cast<int64_t>(vstats.color_only_changed_pixels);
        j["sheet_path"]                = out.sheet_path;
        j["sheet_sha256"]              = out.sheet_sha256;
        j["sheet_width"]               = static_cast<int64_t>(opts.panel_width * 2u);
        j["sheet_height"]              = static_cast<int64_t>(opts.panel_height * 2u);
    } else {
        j["pixel_diff_bbox"]           = Json(nullptr);
        j["mae_rgb8"]                  = Json(nullptr);
        j["psnr_db"]                   = Json(nullptr);
        j["changed_object_id_pixels"]  = Json(nullptr);
        j["changed_depth_pixels"]      = Json(nullptr);
        j["color_only_changed_pixels"] = Json(nullptr);
        j["sheet_path"]                = Json(nullptr);
        j["sheet_sha256"]              = Json(nullptr);
        j["sheet_width"]               = static_cast<int64_t>(0);
        j["sheet_height"]              = static_cast<int64_t>(0);
    }

    j["shader_hot_swap"] = shader_swap_json;

    Json tm = Json::object();
    tm["build_ms"]     = round4(build_ms);
    tm["fork_step_ms"] = round4(fork_step_ms);
    tm["render_ms"]    = round4(render_ms);
    tm["sheet_ms"]     = round4(sheet_ms);
    tm["total_ms"]     = round4(total_ms);
    j["timing_ms"]     = std::move(tm);

    out.report = std::move(j);

    if (!opts.json_out_path.empty() || !opts.out_dir.empty()) {
        const fs::path jp = !opts.json_out_path.empty()
            ? fs::path(opts.json_out_path)
            : (fs::path(opts.out_dir) / "fork_patch.json");
        std::error_code dir_ec;
        if (jp.has_parent_path()) {
            fs::create_directories(jp.parent_path(), dir_ec);
            if (dir_ec) {
                out.ok            = false;
                out.exit_code     = 2;
                out.error_code    = "REPORT_WRITE_FAILED";
                out.error_message = "Failed creating directory for JSON report: " + jp.parent_path().string();
                return out;
            }
        }
        std::ofstream jf(jp, std::ios::binary | std::ios::trunc);
        if (!jf) {
            out.ok            = false;
            out.exit_code     = 2;
            out.error_code    = "REPORT_WRITE_FAILED";
            out.error_message = "Failed opening JSON report for write: " + jp.string();
            return out;
        }
        jf << out.report.dump(2) << "\n";
        jf.flush();
        jf.close();
        if (!jf) {
            out.ok            = false;
            out.exit_code     = 2;
            out.error_code    = "REPORT_WRITE_FAILED";
            out.error_message = "Failed flushing/closing JSON report: " + jp.string();
            return out;
        }
    }

    if (shader_swap_failed) {
        out.exit_code = 1;
    } else if (!overall_identical && opts.fail_on_diff) {
        out.exit_code = 1;
    } else {
        out.exit_code = 0;
    }
    return out;
}

namespace {

int cliForkPatchHandler(const CliCommandContext& ctx) {
    ForkPatchOptions opts{};
    opts.argv0 = ctx.argv0;

    std::vector<std::string> args;
    for (int k = 2; k < ctx.argc; ++k) {
        args.emplace_back(ctx.argv[k]);
    }

    auto requireVal = [&](size_t& i, const std::string& flag) -> std::string {
        if (i + 1u >= args.size()) {
            throw std::runtime_error("reify fork-patch: missing value for " + flag);
        }
        return args[++i];
    };

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") {
            std::cout
                << "Usage: reify fork-patch --snapshot <save.lss2|.v3snap> "
                   "(--before <a.so> --after <b.so> | --before <a.so> --patch-cpp <p.cpp> | "
                   "--game <a.so> --patch-shader <[slot=]p.glsl>) "
                   "[--tape <f.aei3>] [--assets <manifest.json>] [--window <N>] [--render-tick <T>] "
                   "[--seed <u64>] [--speed <num/den>] [--config <f>] [--data-pack <f>] "
                   "[--shader-slot <name>] [--width <W>] [--height <H>] [--out <dir>] "
                   "[--sheet-out <png>] [--json-out <json>] [--no-gpu] [--no-cache] "
                   "[--validate] [--fail-on-diff] [--sequential]\n";
            return 0;
        } else if (a == "--before" || a == "--game") {
            opts.before_plugin_path = requireVal(i, a);
        } else if (a == "--after") {
            opts.after_plugin_path = requireVal(i, a);
        } else if (a == "--patch-cpp") {
            opts.patch_cpp_path = requireVal(i, a);
        } else if (a == "--patch-shader") {
            const std::string raw = requireVal(i, a);
            const auto eq = raw.find('=');
            if (eq != std::string::npos && eq > 0u) {
                opts.shader_slot       = raw.substr(0u, eq);
                opts.patch_shader_path = raw.substr(eq + 1u);
            } else {
                opts.patch_shader_path = raw;
            }
        } else if (a == "--shader-slot") {
            opts.shader_slot = requireVal(i, a);
        } else if (a == "--snapshot") {
            opts.snapshot_path = requireVal(i, a);
        } else if (a == "--tape") {
            opts.tape_path = requireVal(i, a);
        } else if (a == "--window" || a == "--ticks") {
            opts.window_ticks = static_cast<uint32_t>(std::stoull(requireVal(i, a)));
        } else if (a == "--render-tick") {
            opts.render_tick = static_cast<int64_t>(std::stoll(requireVal(i, a)));
        } else if (a == "--seed") {
            opts.seed = std::stoull(requireVal(i, a));
            opts.has_explicit_seed = true;
        } else if (a == "--speed") {
            const std::string sp = requireVal(i, a);
            const size_t sl = sp.find('/');
            if (sl == std::string::npos) throw std::runtime_error("Invalid --speed (expected num/den): " + sp);
            opts.speed_num = static_cast<uint32_t>(std::stoull(sp.substr(0u, sl)));
            opts.speed_den = static_cast<uint32_t>(std::stoull(sp.substr(sl + 1u)));
        } else if (a == "--config") {
            opts.config_path = requireVal(i, a);
        } else if (a == "--data-pack") {
            opts.data_pack_path = requireVal(i, a);
        } else if (a == "--assets") {
            opts.assets_manifest_path = requireVal(i, a);
        } else if (a == "--font") {
            opts.font_path = requireVal(i, a);
        } else if (a == "--shader-dir") {
            opts.shader_spv_dir = requireVal(i, a);
        } else if (a == "--shader-src-dir") {
            opts.shader_src_dir = requireVal(i, a);
        } else if (a == "--out") {
            opts.out_dir = requireVal(i, a);
        } else if (a == "--sheet-out") {
            opts.sheet_out_path = requireVal(i, a);
        } else if (a == "--json-out") {
            opts.json_out_path = requireVal(i, a);
        } else if (a == "--cache-dir") {
            opts.cache_dir = requireVal(i, a);
        } else if (a == "--compiler") {
            opts.compiler_path = requireVal(i, a);
        } else if (a == "--include-dir") {
            opts.include_dirs.push_back(requireVal(i, a));
        } else if (a == "--cxx-flag") {
            opts.extra_cxx_flags.push_back(requireVal(i, a));
        } else if (a == "--width") {
            opts.panel_width = static_cast<uint32_t>(std::stoull(requireVal(i, a)));
        } else if (a == "--height") {
            opts.panel_height = static_cast<uint32_t>(std::stoull(requireVal(i, a)));
        } else if (a == "--validate") {
            opts.validate_vulkan = true;
        } else if (a == "--no-gpu") {
            opts.no_gpu = true;
        } else if (a == "--no-cache") {
            opts.no_cache = true;
        } else if (a == "--fail-on-diff") {
            opts.fail_on_diff = true;
        } else if (a == "--sequential") {
            opts.parallel_fork = false;
        } else if (a == "--studio-light") {
            opts.studio_light_override = true;
        } else {
            throw std::runtime_error("reify fork-patch: unknown flag: " + a);
        }
    }

    ForkPatchResult res = runForkPatch(opts);
    if (res.report.isObject()) {
        std::cout << res.report.dump(2) << "\n";
    } else {
        Json err = Json::object();
        err["protocol"]       = "reify.fork_patch/1";
        err["ok"]             = false;
        err["visual_quality"] = "not_measured";
        err["error_code"]     = res.error_code;
        err["error_message"]  = res.error_message;
        std::cout << err.dump(2) << "\n";
    }
    return res.exit_code;
}

CliCommandRegistrar g_reg_fork_patch(
    "fork-patch",
    "Mid-tick snapshot parallel surgical diff (.so pair, --patch-cpp, or --patch-shader) + 2x2 fork_diff_sheet.png",
    "reify fork-patch --snapshot <save.lss2|.v3snap> (--before <a.so> --after <b.so> | --before <a.so> --patch-cpp <p.cpp> | --game <a.so> --patch-shader <[slot=]p.glsl>) [--tape <f.aei3>] [--assets <manifest.json>] [--window 60] [--out <dir>]",
    &cliForkPatchHandler);

} // namespace

} // namespace ae::verify
