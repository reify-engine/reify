// engine/modules/verify/src/cli/sdk_build_fingerprint.cpp — Accurate incremental
// build fingerprinting for `reify plan` and `reify build`.

#include "ae/verify/sdk_build_fingerprint.hpp"
#include "ae/abi_v3.h"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ae::verify {

namespace fs = std::filesystem;

namespace {

fs::path resolveSelfExe(const std::string& argv0) {
#if defined(__APPLE__)
    char buf[4096]{};
    uint32_t sz = static_cast<uint32_t>(sizeof(buf));
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        std::error_code ec;
        fs::path p = fs::weakly_canonical(fs::path(buf), ec);
        return ec ? fs::path(buf) : p;
    }
#elif defined(__linux__)
    char buf[4096]{};
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return fs::path(buf);
    }
#endif
    if (argv0.empty()) return {};
    std::error_code ec;
    fs::path p = fs::weakly_canonical(fs::path(argv0), ec);
    return ec ? fs::path(argv0) : p;
}

std::string runFirstLineCapture(const std::vector<std::string>& argv_vec) {
#if defined(_WIN32)
    (void)argv_vec;
    return "unknown";
#else
    if (argv_vec.empty() || argv_vec[0].empty()) return "unknown";
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) return "unknown";
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return "unknown";
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv_vec.size() + 1u);
        for (const auto& s : argv_vec) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    std::string out;
    char buf[1024];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
        if (out.size() > 8192u) break;
    }
    ::close(pipefd[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    std::istringstream iss(out);
    std::string first;
    std::getline(iss, first);
    while (!first.empty() && (first.back() == '\r' || first.back() == '\n' || first.back() == ' ')) {
        first.pop_back();
    }
    return first.empty() ? "unknown" : first;
#endif
}

std::string stripComments(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    bool in_line = false;
    bool in_block = false;
    bool in_str = false;
    for (size_t i = 0; i < src.size(); ++i) {
        const char c = src[i];
        const char next = (i + 1u < src.size()) ? src[i + 1u] : '\0';
        if (in_line) {
            if (c == '\n') { in_line = false; out.push_back('\n'); }
            continue;
        }
        if (in_block) {
            if (c == '*' && next == '/') { in_block = false; ++i; }
            else if (c == '\n') out.push_back('\n');
            continue;
        }
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1u < src.size()) { out.push_back(next); ++i; }
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '/' && next == '/') { in_line = true; ++i; continue; }
        if (c == '/' && next == '*') { in_block = true; ++i; continue; }
        if (c == '"') { in_str = true; out.push_back(c); continue; }
        out.push_back(c);
    }
    return out;
}

std::vector<std::pair<std::string, bool>> extractIncludes(const std::string& text) {
    std::vector<std::pair<std::string, bool>> out; // (path, is_angled)
    const std::string clean = stripComments(text);
    std::istringstream iss(clean);
    std::string line;
    static const std::regex incRe(R"(^\s*#\s*include\s*([<"])([^>"]+)[>"])");
    while (std::getline(iss, line)) {
        std::smatch m;
        if (std::regex_search(line, m, incRe)) {
            out.emplace_back(m[2].str(), m[1].str() == "<");
        }
    }
    return out;
}

std::string readTextFile(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

std::string hashMapDeterministic(const std::map<std::string, std::string>& m) {
    ae::Sha256 h;
    for (const auto& [k, v] : m) {
        h.update(k.data(), k.size());
        h.update("=", 1u);
        h.update(v.data(), v.size());
        h.update("\n", 1u);
    }
    const auto d = h.finalBytes();
    return ae::Sha256::toHex(d.data());
}

std::string canonicalString(const fs::path& p) {
    std::error_code ec;
    fs::path c = fs::weakly_canonical(p, ec);
    return (ec ? p : c).lexically_normal().string();
}

std::string relativeOrName(const fs::path& p, const fs::path& base) {
    std::error_code ec;
    fs::path rel = fs::relative(p, base, ec);
    if (!ec && !rel.empty() && rel.string().rfind("..", 0u) != 0u) {
        return rel.generic_string();
    }
    return p.filename().generic_string();
}

std::vector<fs::path> collectSdkIncludeDirs(const std::string& sdk_prefix, const std::string& argv0) {
    std::vector<fs::path> dirs;
    std::error_code ec;
    if (!sdk_prefix.empty()) {
        fs::path inc = fs::path(sdk_prefix) / "include";
        if (fs::is_directory(inc, ec)) dirs.push_back(inc);
    }
    const fs::path exe = resolveSelfExe(argv0);
    if (!exe.empty()) {
        fs::path p1 = exe.parent_path().parent_path() / "include";
        if (fs::is_directory(p1, ec)) dirs.push_back(p1);
        // In-tree build dir support: <repo>/build/bin/reify -> <repo>/engine/modules/*/include
        fs::path repo_mods = exe.parent_path().parent_path().parent_path() / "engine" / "modules";
        if (fs::is_directory(repo_mods, ec)) {
            for (const auto& ent : fs::directory_iterator(repo_mods, ec)) {
                fs::path mi = ent.path() / "include";
                if (fs::is_directory(mi, ec)) dirs.push_back(mi);
            }
        }
    }
    std::sort(dirs.begin(), dirs.end());
    dirs.erase(std::unique(dirs.begin(), dirs.end()), dirs.end());
    return dirs;
}

std::vector<fs::path> collectSdkLibDirs(const std::string& sdk_prefix, const std::string& argv0) {
    std::vector<fs::path> dirs;
    std::error_code ec;
    if (!sdk_prefix.empty()) {
        for (const char* sub : {"lib", "lib64"}) {
            fs::path d = fs::path(sdk_prefix) / sub;
            if (fs::is_directory(d, ec)) dirs.push_back(d);
        }
    }
    const fs::path exe = resolveSelfExe(argv0);
    if (!exe.empty()) {
        fs::path build_root = exe.parent_path().parent_path();
        for (const char* sub : {"lib", "lib64"}) {
            fs::path d = build_root / sub;
            if (fs::is_directory(d, ec)) dirs.push_back(d);
        }
        fs::path ae_mods = build_root / "_ae_modules";
        if (fs::is_directory(ae_mods, ec)) {
            for (const auto& ent : fs::directory_iterator(ae_mods, ec)) {
                if (ent.is_directory(ec)) dirs.push_back(ent.path());
            }
        }
    }
    return dirs;
}

void parseCmakeSourcesAndModules(const fs::path& cmake_path,
                                 const fs::path& project_dir,
                                 std::vector<fs::path>& out_sources,
                                 std::set<std::string>& out_modules) {
    const std::string txt = readTextFile(cmake_path);
    if (txt.empty()) return;
    static const std::regex srcRe(R"(([A-Za-z0-9_./-]+\.(?:cpp|cxx|cc|hpp|mm|c|C|h|m))(?![A-Za-z0-9_]))");
    for (std::sregex_iterator it(txt.begin(), txt.end(), srcRe), end; it != end; ++it) {
        const std::string tok = (*it)[1].str();
        fs::path cand = project_dir / tok;
        std::error_code ec;
        if (fs::is_regular_file(cand, ec)) {
            out_sources.push_back(cand);
        }
    }
    static const std::vector<std::string> kKnownMods = {
        "core", "sim", "physics", "gfx", "geo", "anim", "scene",
        "audio", "audio_device", "world", "verify", "ui", "platform", "session", "rt_gfx", "vfx", "jit"
    };
    for (const auto& m : kKnownMods) {
        const std::regex modRe("\\b(?:Reify::)?(?:ae_)?" + m + "\\b");
        if (std::regex_search(txt, modRe)) {
            out_modules.insert(m);
        }
    }
}

void expandModuleDependencyClosure(std::set<std::string>& modules) {
    static const std::map<std::string, std::vector<std::string>> kModDeps = {
        {"core",         {}},
        {"sim",          {"core"}},
        {"physics",      {"core"}},
        {"gfx",          {"core"}},
        {"geo",          {"core"}},
        {"anim",         {"core", "geo"}},
        {"scene",        {"core", "geo", "anim"}},
        {"audio",        {"core"}},
        {"audio_device", {"core", "audio"}},
        {"world",        {"core"}},
        {"verify",       {"core"}},
        {"ui",           {"core"}},
        {"platform",     {"core"}},
        {"session",      {"core"}},
        {"rt_gfx",       {}},
        {"vfx",          {"core"}},
        {"jit",          {"core"}}
    };
    std::vector<std::string> work(modules.begin(), modules.end());
    for (size_t i = 0; i < work.size(); ++i) {
        auto it = kModDeps.find(work[i]);
        if (it == kModDeps.end()) continue;
        for (const auto& dep : it->second) {
            if (modules.insert(dep).second) {
                work.push_back(dep);
            }
        }
    }
}

std::string combineFlags(const std::string& explicit_flags, const char* env_name) {
    std::string out;
    if (env_name) {
        if (const char* ev = std::getenv(env_name); ev && ev[0] != '\0') {
            out = ev;
        }
    }
    if (!explicit_flags.empty()) {
        if (!out.empty()) out.push_back(' ');
        out += explicit_flags;
    }
    return out;
}

} // namespace

std::string sha256FileStreaming(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    ae::Sha256 h;
    std::array<char, 65536> buf{};
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = f.gcount();
        if (got > 0) h.update(buf.data(), static_cast<size_t>(got));
    }
    const auto d = h.finalBytes();
    return ae::Sha256::toHex(d.data());
}

std::string locateReifySdkPrefix(const std::string& explicit_sdk, const std::string& argv0) {
    std::error_code ec;
    auto hasConfig = [&](const fs::path& p) -> bool {
        return fs::exists(p / "lib" / "cmake" / "Reify" / "ReifyConfig.cmake", ec) ||
               fs::exists(p / "lib64" / "cmake" / "Reify" / "ReifyConfig.cmake", ec);
    };
    if (!explicit_sdk.empty()) {
        fs::path p = fs::absolute(fs::path(explicit_sdk), ec);
        return (ec ? fs::path(explicit_sdk) : p).string();
    }
    const fs::path exe = resolveSelfExe(argv0);
    if (!exe.empty()) {
        fs::path cand = exe.parent_path().parent_path();
        if (hasConfig(cand)) return cand.string();
    }
    if (const char* envSdk = std::getenv("REIFY_SDK_PREFIX"); envSdk && envSdk[0] != '\0') {
        return envSdk;
    }
    if (const char* envPref = std::getenv("CMAKE_PREFIX_PATH"); envPref && envPref[0] != '\0') {
        return envPref;
    }
    return {};
}

Json SdkBuildFingerprint::toJson() const {
    Json j = Json::object();
    j["fingerprint_version"]   = 2;
    j["combined_sha256"]       = combined_sha256;
    j["cmake_sha256"]          = cmake_sha256;
    j["sources_sha256"]        = sources_sha256;
    j["local_headers_sha256"]  = local_headers_sha256;
    j["abi_v3_layout_hash"]    = abi_v3_layout_hash;
    j["abi_v3_header_sha256"]  = abi_v3_header_sha256;
    j["engine_headers_sha256"] = engine_headers_sha256;
    j["compiler_version"]      = compiler_version;
    j["c_compiler_version"]    = c_compiler_version;
    j["compile_flags"]         = effective_cxxflags;
    j["c_compile_flags"]       = effective_cflags;
    j["link_flags"]            = effective_ldflags;
    j["compiler_flags_sha256"] = compiler_flags_sha256;
    j["engine_libs_sha256"]    = engine_libs_sha256;

    Json srcs = Json::object();
    for (const auto& [k, v] : source_hashes) srcs[k] = v;
    j["sources"] = std::move(srcs);

    Json lhdrs = Json::object();
    for (const auto& [k, v] : local_header_hashes) lhdrs[k] = v;
    j["transitive_local_headers"] = std::move(lhdrs);

    Json ehdrs = Json::object();
    for (const auto& [k, v] : engine_header_hashes) ehdrs[k] = v;
    j["referenced_engine_headers"] = std::move(ehdrs);

    Json elibs = Json::object();
    for (const auto& [k, v] : engine_lib_hashes) elibs[k] = v;
    j["engine_libs"] = std::move(elibs);
    return j;
}

SdkBuildFingerprint computeSdkBuildFingerprint(const SdkFingerprintOptions& opts) {
    SdkBuildFingerprint fp;
    fp.resolved_sdk_prefix = locateReifySdkPrefix(opts.sdk_prefix, opts.argv0);
    fp.abi_v3_layout_hash  = ae::hexU64(ae_abi_v3_compute_layout_hash());

    std::error_code ec;
    const fs::path projDir = opts.project_dir.empty() ? fs::current_path(ec) : fs::path(opts.project_dir);

    std::vector<fs::path> entrySources;
    std::set<std::string> modules(opts.modules.begin(), opts.modules.end());
    modules.insert("core");

    for (const auto& s : opts.entry_sources) {
        if (s.empty()) continue;
        fs::path p(s);
        if (p.is_relative()) p = projDir / p;
        if (!fs::is_regular_file(p, ec)) {
            throw std::runtime_error("Explicit fingerprint entry source does not exist: " + p.string());
        }
        entrySources.push_back(p);
    }

    if (opts.scan_cmake_file) {
        const fs::path cm = projDir / "CMakeLists.txt";
        if (fs::is_regular_file(cm, ec)) {
            fp.cmake_sha256 = sha256FileStreaming(cm.string());
            parseCmakeSourcesAndModules(cm, projDir, entrySources, modules);
        }
    }
    expandModuleDependencyClosure(modules);

    const std::vector<fs::path> sdkIncDirs = collectSdkIncludeDirs(fp.resolved_sdk_prefix, opts.argv0);
    const std::vector<fs::path> sdkLibDirs = collectSdkLibDirs(fp.resolved_sdk_prefix, opts.argv0);

    // Always fingerprint SDK `ae/abi_v3.h` when present on disk
    for (const auto& idir : sdkIncDirs) {
        const fs::path abi3 = idir / "ae" / "abi_v3.h";
        if (fs::is_regular_file(abi3, ec)) {
            fp.abi_v3_header_sha256 = sha256FileStreaming(abi3.string());
            fp.engine_header_hashes["ae/abi_v3.h"] = fp.abi_v3_header_sha256;
            break;
        }
    }

    // BFS over entry sources -> transitive local headers + referenced engine public headers
    std::set<std::string> visitedCanon;
    struct ScanItem {
        fs::path path;
        bool     is_engine;
        bool     is_entry;
        std::string engine_rel;
    };
    std::vector<ScanItem> queue;
    for (const auto& es : entrySources) {
        const std::string c = canonicalString(es);
        if (visitedCanon.insert(c).second) {
            queue.push_back({es, false, true, ""});
        }
    }

    auto resolveLocalHeader = [&](const fs::path& fromDir, const std::string& inc, fs::path& out) -> bool {
        const std::array<fs::path, 4> roots = {
            fromDir, projDir, projDir / "include", projDir / "src"
        };
        for (const auto& r : roots) {
            fs::path cand = r / inc;
            if (fs::is_regular_file(cand, ec)) {
                out = cand;
                return true;
            }
        }
        return false;
    };
    auto resolveEngineHeader = [&](const std::string& inc, fs::path& out, std::string& relName) -> bool {
        for (const auto& idir : sdkIncDirs) {
            fs::path cand = idir / inc;
            if (fs::is_regular_file(cand, ec)) {
                out = cand;
                relName = fs::path(inc).lexically_normal().generic_string();
                return true;
            }
        }
        return false;
    };

    for (size_t qi = 0; qi < queue.size(); ++qi) {
        const ScanItem cur = queue[qi];
        const std::string sha = sha256FileStreaming(cur.path.string());
        if (cur.is_engine) {
            fp.engine_header_hashes[cur.engine_rel] = sha;
        } else if (cur.is_entry) {
            fp.source_hashes[relativeOrName(cur.path, projDir)] = sha;
        } else {
            fp.local_header_hashes[relativeOrName(cur.path, projDir)] = sha;
        }

        const std::string text = readTextFile(cur.path);
        const auto incs = extractIncludes(text);
        const fs::path curDir = cur.path.parent_path();
        for (const auto& [incStr, isAngled] : incs) {
            fs::path resolved;
            std::string engRel;
            if (!isAngled && !cur.is_engine && resolveLocalHeader(curDir, incStr, resolved)) {
                const std::string c = canonicalString(resolved);
                if (visitedCanon.insert(c).second) {
                    queue.push_back({resolved, false, false, ""});
                }
                continue;
            }
            if (resolveEngineHeader(incStr, resolved, engRel)) {
                const std::string c = canonicalString(resolved);
                if (visitedCanon.insert(c).second) {
                    queue.push_back({resolved, true, false, engRel});
                }
                continue;
            }
            if (isAngled && !cur.is_engine && resolveLocalHeader(curDir, incStr, resolved)) {
                const std::string c = canonicalString(resolved);
                if (visitedCanon.insert(c).second) {
                    queue.push_back({resolved, false, false, ""});
                }
                continue;
            }
            if (cur.is_engine) {
                fs::path sibling = curDir / incStr;
                if (fs::is_regular_file(sibling, ec)) {
                    const std::string c = canonicalString(sibling);
                    if (visitedCanon.insert(c).second) {
                        queue.push_back({sibling, true, false, relativeOrName(sibling, curDir.parent_path())});
                    }
                }
            }
        }
    }

    fp.sources_sha256        = hashMapDeterministic(fp.source_hashes);
    fp.local_headers_sha256  = hashMapDeterministic(fp.local_header_hashes);
    fp.engine_headers_sha256 = hashMapDeterministic(fp.engine_header_hashes);

    // Compiler version + compile/link flags
    std::string cxxBin = opts.cxx_compiler;
    if (cxxBin.empty()) {
        if (const char* envCxx = std::getenv("CXX"); envCxx && envCxx[0] != '\0') cxxBin = envCxx;
        else cxxBin = "c++";
    }
    std::string ccBin = opts.c_compiler;
    if (ccBin.empty()) {
        if (const char* envCc = std::getenv("CC"); envCc && envCc[0] != '\0') ccBin = envCc;
        else ccBin = "cc";
    }
    fp.compiler_version   = runFirstLineCapture({cxxBin, "--version"});
    fp.c_compiler_version = (ccBin == cxxBin) ? fp.compiler_version : runFirstLineCapture({ccBin, "--version"});
    fp.effective_cflags   = combineFlags(opts.cflags, "CFLAGS");
    fp.effective_cxxflags = combineFlags(opts.cxxflags, "CXXFLAGS");
    fp.effective_ldflags  = combineFlags(opts.ldflags, "LDFLAGS");

    {
        ae::Sha256 ch;
        const std::string blob =
            fp.compiler_version + "|" + fp.c_compiler_version + "|" +
            opts.config + "|" +
            fp.effective_cflags + "|" + fp.effective_cxxflags + "|" + fp.effective_ldflags;
        ch.update(blob.data(), blob.size());
        const auto d = ch.finalBytes();
        fp.compiler_flags_sha256 = ae::Sha256::toHex(d.data());
    }

    // Linked engine module static libraries
    for (const auto& m : modules) {
        const std::string libName = "libae_" + m + ".a";
        for (const auto& ldir : sdkLibDirs) {
            const fs::path cand = ldir / libName;
            if (fs::is_regular_file(cand, ec)) {
                fp.engine_lib_hashes[m] = sha256FileStreaming(cand.string());
                break;
            }
        }
    }
    fp.engine_libs_sha256 = hashMapDeterministic(fp.engine_lib_hashes);

    // Master combined SHA-256
    {
        ae::Sha256 mh;
        const std::string master =
            "reify-fp-v2|" + fp.cmake_sha256 + "|" +
            fp.sources_sha256 + "|" + fp.local_headers_sha256 + "|" +
            fp.abi_v3_layout_hash + "|" + fp.abi_v3_header_sha256 + "|" +
            fp.engine_headers_sha256 + "|" + fp.compiler_flags_sha256 + "|" +
            fp.engine_libs_sha256;
        mh.update(master.data(), master.size());
        const auto d = mh.finalBytes();
        fp.combined_sha256 = ae::Sha256::toHex(d.data());
    }
    return fp;
}

Json computeAccurateBuildPlan(const Json& spec,
                              const Json* prev_hashes,
                              const std::string& spec_dir,
                              const SdkFingerprintOptions& fp_opts) {
    // Delegate schema validation and canonical/legacy DAG topology to computeBuildPlan()
    Json plan = ae::computeBuildPlan(spec, nullptr, spec_dir);

    SdkFingerprintOptions fopt = fp_opts;
    if (fopt.project_dir.empty()) fopt.project_dir = spec_dir;
    auto pushUnique = [](std::vector<std::string>& vec, const std::string& val) {
        if (val.empty()) return;
        if (std::find(vec.begin(), vec.end(), val) == vec.end()) vec.push_back(val);
    };
    if (spec.has("plugin_source") && spec.at("plugin_source").isString()) {
        pushUnique(fopt.entry_sources, spec.at("plugin_source").asString());
    }
    if (spec.has("scene_source") && spec.at("scene_source").isString()) {
        pushUnique(fopt.entry_sources, spec.at("scene_source").asString());
    }
    if (plan.has("required_modules") && plan.at("required_modules").isArray()) {
        for (const auto& m : plan.at("required_modules").asArray()) {
            const std::string ms = m.asString();
            if (ms != "game_plugin" && ms != "scene_runner") pushUnique(fopt.modules, ms);
        }
    }

    const SdkBuildFingerprint fp = computeSdkBuildFingerprint(fopt);

    const Json* prev_map = prev_hashes;
    if (prev_map && prev_map->isObject() && prev_map->has("node_hashes") &&
        prev_map->at("node_hashes").isObject()) {
        prev_map = &prev_map->at("node_hashes");
    }

    std::map<std::string, std::string> node_hashes;
    std::set<std::string> invalidated;
    Json new_dag = Json::array();
    Json new_inv = Json::array();
    Json new_nh  = Json::object();

    for (const auto& node : plan.at("dag").asArray()) {
        const std::string id = node.at("id").asString();
        std::string key = node.at("hash").asString() + "|v3:" + fp.abi_v3_layout_hash +
                          "|abi3h:" + fp.abi_v3_header_sha256;
        if (auto it = fp.engine_lib_hashes.find(id); it != fp.engine_lib_hashes.end()) {
            key += "|lib:" + it->second;
        }
        if (id == "game_plugin" || id == "sim_kernel" || id == "scene_runner") {
            key += "|src:" + fp.sources_sha256 +
                   "|lhdr:" + fp.local_headers_sha256 +
                   "|ehdr:" + fp.engine_headers_sha256 +
                   "|cf:" + fp.compiler_flags_sha256 +
                   "|elibs:" + fp.engine_libs_sha256 +
                   "|cm:" + fp.cmake_sha256;
        }
        for (const auto& d : node.at("deps").asArray()) {
            const std::string ds = d.asString();
            if (auto it = node_hashes.find(ds); it != node_hashes.end()) {
                key += "|dep:" + ds + ":" + it->second;
            }
        }
        const std::string h = ae::Sha256::hex(key);
        node_hashes[id] = h;
        new_nh[id]      = h;

        bool dirty = (!prev_map || !prev_map->has(id) || prev_map->at(id).asString() != h);
        for (const auto& d : node.at("deps").asArray()) {
            if (invalidated.count(d.asString()) > 0u) dirty = true;
        }
        if (dirty) {
            invalidated.insert(id);
            new_inv.push(id);
        }

        Json nn = node;
        nn["hash"]        = h;
        nn["invalidated"] = dirty;
        new_dag.push(std::move(nn));
    }

    plan["abi_v3_layout_hash"]  = fp.abi_v3_layout_hash;
    plan["fingerprint_version"] = 2;
    plan["fingerprint"]         = fp.toJson();
    plan["dag"]                 = std::move(new_dag);
    plan["invalidated_nodes"]   = std::move(new_inv);
    plan["node_hashes"]         = std::move(new_nh);
    return plan;
}

std::string classifyFingerprintChange(const Json& prev_fp,
                                      const SdkBuildFingerprint& curr_fp,
                                      const std::string& prev_sdk,
                                      const std::string& curr_sdk) {
    if (!prev_fp.isObject()) return "initial_build";
    auto getStr = [&](const char* k) -> std::string {
        return (prev_fp.has(k) && prev_fp.at(k).isString()) ? prev_fp.at(k).asString() : "";
    };
    if (prev_sdk != curr_sdk) return "sdk_path_changed";
    if (getStr("cmake_sha256") != curr_fp.cmake_sha256) return "cmake_changed";
    if (getStr("compiler_flags_sha256") != curr_fp.compiler_flags_sha256) return "compiler_or_flags_changed";
    if (getStr("abi_v3_header_sha256") != curr_fp.abi_v3_header_sha256 ||
        getStr("engine_headers_sha256") != curr_fp.engine_headers_sha256) return "sdk_header_changed";
    if (getStr("engine_libs_sha256") != curr_fp.engine_libs_sha256) return "engine_lib_changed";
    if (getStr("local_headers_sha256") != curr_fp.local_headers_sha256) return "local_header_changed";
    if (getStr("sources_sha256") != curr_fp.sources_sha256) return "source_changed";
    return "fingerprint_changed";
}

int64_t countCompiledActionsFromBuildLog(const std::string& build_log) {
    std::istringstream iss(build_log);
    std::string line;
    static const std::regex ninjaActRe(R"(^\[[0-9]+/[0-9]+\]\s+(?:Building|Compiling|Linking)\b)");
    static const std::regex makeActRe(R"(^\[\s*[0-9]+%\]\s+(?:Building|Linking)\b)");
    int64_t count = 0;
    while (std::getline(iss, line)) {
        if (std::regex_search(line, ninjaActRe) || std::regex_search(line, makeActRe)) {
            ++count;
        }
    }
    return count;
}

} // namespace ae::verify
