#pragma once
// include/ae/sandbox.hpp — Isolated child-process plugin execution (fork + exec + setrlimit + pipe IPC).
// Prevents candidate .so crashes (SIGSEGV/SIGABRT/SIGFPE) or infinite loops from killing ae-gate or ae CLI.

#include "ae/json.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae {

struct SandboxLimits {
    uint64_t memory_limit_bytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB RLIMIT_AS
    uint64_t cpu_limit_seconds  = 5ULL;                       // 5 s RLIMIT_CPU
    uint64_t fsize_limit_bytes  = 64ULL * 1024ULL * 1024ULL;  // 64 MiB RLIMIT_FSIZE
    uint32_t timeout_ms         = 5000u;                      // 5 s wall-clock watchdog
};

struct SandboxResult {
    bool        ok = false;
    bool        crashed = false;
    bool        timed_out = false;
    int         signal = 0;
    std::string signal_name;
    int         exit_code = -1;
    std::string reason;
    std::string raw_stdout;
    std::string raw_stderr;
    double      elapsed_ms = 0.0;
    Json        payload;
};

// Locate the sibling `ae_plugin_worker` executable next to /proc/self/exe.
std::string resolvePluginWorkerBinary();

// Spawn `ae_plugin_worker` with `args`, optional inherited open fds (cleared of FD_CLOEXEC in child),
// resource limits (`setrlimit`), and wall-clock poll() timeout with SIGKILL on hang.
SandboxResult runPluginWorker(const std::vector<std::string>& worker_args,
                              const std::vector<int>& inherit_fds,
                              const SandboxLimits& limits);

std::string signalName(int sig);

} // namespace ae
