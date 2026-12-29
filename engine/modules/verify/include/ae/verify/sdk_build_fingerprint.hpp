#pragma once
// ae/verify/sdk_build_fingerprint.hpp — Accurate incremental build fingerprinting
// for `reify plan` and `reify build`:
//   1) Plugin sources + transitive local `#include "..."` headers (content SHA-256)
//   2) SDK `ae/abi_v3.h` + transitively referenced engine public headers
//   3) Compiler version + build config + compile/link flags
//   4) Linked engine module static libraries (`.a`)

#include "ae/json.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ae::verify {

struct SdkFingerprintOptions {
    std::string              project_dir;
    std::string              sdk_prefix;
    std::string              argv0;
    std::string              config = "Release";
    std::string              c_compiler;
    std::string              cxx_compiler;
    std::string              cflags;
    std::string              cxxflags;
    std::string              ldflags;
    std::vector<std::string> entry_sources;   // Explicit source files (e.g. plugin_source, scene_source)
    std::vector<std::string> modules;         // Requested Reify modules
    bool                     scan_cmake_file = true;
};

struct SdkBuildFingerprint {
    std::string                        combined_sha256;
    std::string                        cmake_sha256;
    std::string                        sources_sha256;
    std::string                        local_headers_sha256;
    std::string                        abi_v3_layout_hash;
    std::string                        abi_v3_header_sha256;
    std::string                        engine_headers_sha256;
    std::string                        compiler_version;
    std::string                        c_compiler_version;
    std::string                        compiler_flags_sha256;
    std::string                        engine_libs_sha256;
    std::string                        effective_cflags;
    std::string                        effective_cxxflags;
    std::string                        effective_ldflags;
    std::string                        resolved_sdk_prefix;
    std::map<std::string, std::string> source_hashes;
    std::map<std::string, std::string> local_header_hashes;
    std::map<std::string, std::string> engine_header_hashes;
    std::map<std::string, std::string> engine_lib_hashes;

    Json toJson() const;
};

// Locate installed SDK prefix (from explicit path, self exe parent, or env).
std::string locateReifySdkPrefix(const std::string& explicit_sdk, const std::string& argv0);

// Compute full deterministic build fingerprint (content-hashed, mtime-independent).
SdkBuildFingerprint computeSdkBuildFingerprint(const SdkFingerprintOptions& opts);

// Enrich `computeBuildPlan()` output with full v3 header, transitive include,
// compiler/flags, and engine library fingerprints and recompute DAG invalidation.
Json computeAccurateBuildPlan(const Json& spec,
                              const Json* prev_hashes,
                              const std::string& spec_dir,
                              const SdkFingerprintOptions& fp_opts);

// Classify exact human-readable rebuild reason between a previous and current fingerprint JSON.
std::string classifyFingerprintChange(const Json& prev_fp,
                                      const SdkBuildFingerprint& curr_fp,
                                      const std::string& prev_sdk,
                                      const std::string& curr_sdk);

// Count compiled/linked actions from CMake Ninja/Makefile stdout/stderr output.
int64_t countCompiledActionsFromBuildLog(const std::string& build_log);

// Compute SHA-256 of a file on disk using streaming I/O (empty string if unreadable).
std::string sha256FileStreaming(const std::string& path);

} // namespace ae::verify
