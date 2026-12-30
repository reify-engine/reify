// src/verify/sandbox.cpp — Fork+exec+setrlimit+poll() isolated child-process plugin runner (P0-12).

#include "ae/sandbox.hpp"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach-o/dyld.h>
#endif
#if !defined(_WIN32)
#include <fcntl.h>
#include <poll.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ae {

namespace fs = std::filesystem;

std::string signalName(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV";
        case SIGABRT: return "SIGABRT";
        case SIGFPE:  return "SIGFPE";
        case SIGILL:  return "SIGILL";
        case SIGTERM: return "SIGTERM";
#if !defined(_WIN32)
        case SIGBUS:  return "SIGBUS";
        case SIGKILL: return "SIGKILL";
        case SIGXCPU: return "SIGXCPU";
        case SIGXFSZ: return "SIGXFSZ";
        case SIGALRM: return "SIGALRM";
        case SIGPIPE: return "SIGPIPE";
#endif
        default:      return "SIG" + std::to_string(sig);
    }
}

std::string resolvePluginWorkerBinary() {
#if defined(__APPLE__)
    char exe_buf[4096]{};
    uint32_t sz = static_cast<uint32_t>(sizeof(exe_buf));
    if (_NSGetExecutablePath(exe_buf, &sz) == 0) {
        std::error_code ec;
        fs::path resolved = fs::weakly_canonical(fs::path(exe_buf), ec);
        fs::path sibling = (ec ? fs::path(exe_buf) : resolved).parent_path() / "ae_plugin_worker";
        if (fs::exists(sibling)) return sibling.string();
    }
#elif !defined(_WIN32)
    char exe_buf[4096]{};
    ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        fs::path sibling = fs::path(exe_buf).parent_path() / "ae_plugin_worker";
        if (fs::exists(sibling)) return sibling.string();
    }
#endif
    if (fs::exists("./ae_plugin_worker")) return fs::absolute("./ae_plugin_worker").string();
    return "ae_plugin_worker";
}

#if !defined(_WIN32)
namespace {

void setNonBlocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

void clearCloexec(int fd) {
    int flags = ::fcntl(fd, F_GETFD, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFD, flags & ~FD_CLOEXEC);
}

} // namespace
#endif

SandboxResult runPluginWorker(const std::vector<std::string>& worker_args,
                              const std::vector<int>& inherit_fds,
                              const SandboxLimits& limits) {
#if defined(_WIN32)
    (void)worker_args;
    (void)inherit_fds;
    (void)limits;
    SandboxResult res{};
    res.ok = false;
    res.reason = "POSIX fork/exec/setrlimit plugin worker sandbox is not implemented on _WIN32 (v1.1 scope)";
    return res;
#else
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    SandboxResult res{};
    const std::string worker_bin = resolvePluginWorkerBinary();

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) {
        res.reason = std::string("pipe(stdout) failed: ") + std::strerror(errno);
        return res;
    }
    if (::pipe(err_pipe) != 0) {
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        res.reason = std::string("pipe(stderr) failed: ") + std::strerror(errno);
        return res;
    }

    // Build argv before fork() (no heap allocation in child)
    std::vector<std::string> full_args;
    full_args.reserve(1 + worker_args.size());
    full_args.push_back(worker_bin);
    for (const auto& a : worker_args) full_args.push_back(a);
    std::vector<char*> c_argv;
    c_argv.reserve(full_args.size() + 1);
    for (auto& a : full_args) c_argv.push_back(a.data());
    c_argv.push_back(nullptr);

    // AddressSanitizer and ThreadSanitizer reserve multi-terabyte virtual shadow memory via mmap on child startup;
    // skipping virtual memory limits only in ASan/TSan-instrumented builds preserves strict enforcement
    // in all production builds while allowing sanitizer end-to-end verification of sandboxed workers.
#if defined(__SANITIZE_ADDRESS__)
    constexpr bool kAsanInstrumented = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    constexpr bool kAsanInstrumented = true;
#else
    constexpr bool kAsanInstrumented = false;
#endif
#else
    constexpr bool kAsanInstrumented = false;
#endif

#if defined(__SANITIZE_THREAD__)
    constexpr bool kTsanInstrumented = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
    constexpr bool kTsanInstrumented = true;
#else
    constexpr bool kTsanInstrumented = false;
#endif
#else
    constexpr bool kTsanInstrumented = false;
#endif

    constexpr bool kSanitizerMemoryOverhead = kAsanInstrumented || kTsanInstrumented;

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        res.reason = std::string("fork() failed: ") + std::strerror(errno);
        return res;
    }

    if (pid == 0) {
        // --- ISOLATED CHILD PROCESS ---
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);

        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) ::close(devnull);
        }

        // Ensure explicitly inherited fds remain open across execv
        for (int fd : inherit_fds) {
            if (fd > STDERR_FILENO) clearCloexec(fd);
        }

        // Apply strict POSIX resource limits (setrlimit) and fail closed on any error.
        auto failRlimit = [](const char* msg) {
            if (msg) {
                const ssize_t ignored = ::write(STDERR_FILENO, msg, std::strlen(msg));
                (void)ignored;
            }
            ::_exit(126);
        };
        struct rlimit rl{};
        rl.rlim_cur = 0;
        rl.rlim_max = 0;
        if (::setrlimit(RLIMIT_CORE, &rl) != 0) {
            failRlimit("SANDBOX_RLIMIT_FAILED: setrlimit(RLIMIT_CORE) failed\n");
        }

        // On Linux/POSIX, enforce RLIMIT_AS strictly fail-closed in the child.
        // On macOS (Darwin/XNU), the dyld shared cache maps ~400 GiB of virtual address space
        // into every 64-bit process before main(), so setrlimit(RLIMIT_AS) returns EINVAL for any
        // limit below that pre-mapped VA size; on __APPLE__ the parent enforces limits.memory_limit_bytes
        // against the child's actual physical footprint via proc_pid_rusage(RUSAGE_INFO_V4).
#if !defined(__APPLE__)
        if (!kSanitizerMemoryOverhead && limits.memory_limit_bytes > 0) {
            rl.rlim_cur = static_cast<rlim_t>(limits.memory_limit_bytes);
            rl.rlim_max = static_cast<rlim_t>(limits.memory_limit_bytes);
            if (::setrlimit(RLIMIT_AS, &rl) != 0) {
                failRlimit("SANDBOX_RLIMIT_FAILED: setrlimit(RLIMIT_AS) failed\n");
            }
        }
#endif
        if (limits.cpu_limit_seconds > 0) {
            rl.rlim_cur = static_cast<rlim_t>(limits.cpu_limit_seconds);
            rl.rlim_max = static_cast<rlim_t>(limits.cpu_limit_seconds + 1u);
            if (::setrlimit(RLIMIT_CPU, &rl) != 0) {
                failRlimit("SANDBOX_RLIMIT_FAILED: setrlimit(RLIMIT_CPU) failed\n");
            }
        }
        if (limits.fsize_limit_bytes > 0) {
            rl.rlim_cur = static_cast<rlim_t>(limits.fsize_limit_bytes);
            rl.rlim_max = static_cast<rlim_t>(limits.fsize_limit_bytes);
            if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) {
                failRlimit("SANDBOX_RLIMIT_FAILED: setrlimit(RLIMIT_FSIZE) failed\n");
            }
        }

        ::execv(worker_bin.c_str(), c_argv.data());
        ::_exit(127);
    }

    // --- PARENT PROCESS ---
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    setNonBlocking(out_pipe[0]);
    setNonBlocking(err_pipe[0]);

    const uint32_t effective_timeout_ms = (limits.timeout_ms > 0u) ? limits.timeout_ms : 5000u;
    auto deadline = t0 + std::chrono::milliseconds(effective_timeout_ms);
    bool out_open = true;
    bool err_open = true;
    bool killed_timeout = false;
    bool killed_oom = false;
    uint64_t oom_observed_bytes = 0;

    char buf[4096];
    constexpr size_t kMaxCapture = 16u * 1024u * 1024u;

    bool reaped = false;
    int status = 0;

    while (out_open || err_open) {
        auto now = Clock::now();
        int wait_ms = 50;
#if defined(__APPLE__)
        if (!kSanitizerMemoryOverhead && limits.memory_limit_bytes > 0 && !killed_timeout && !killed_oom) {
            rusage_info_v4 ri{};
            if (::proc_pid_rusage(pid, RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&ri)) == 0) {
                if (ri.ri_phys_footprint > limits.memory_limit_bytes) {
                    oom_observed_bytes = ri.ri_phys_footprint;
                    ::kill(pid, SIGKILL);
                    killed_oom = true;
                    wait_ms = 100;
                }
            }
        }
#endif
        if (!killed_timeout && !killed_oom) {
            if (now >= deadline) {
                ::kill(pid, SIGKILL);
                killed_timeout = true;
                res.timed_out = true;
                wait_ms = 100;
            } else {
                auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                wait_ms = static_cast<int>(std::min<int64_t>(rem, 100));
                if (wait_ms < 1) wait_ms = 1;
            }
        }

        struct pollfd pfds[2]{};
        nfds_t nfds = 0;
        int out_idx = -1, err_idx = -1;
        if (out_open) { out_idx = static_cast<int>(nfds); pfds[nfds++] = {out_pipe[0], POLLIN, 0}; }
        if (err_open) { err_idx = static_cast<int>(nfds); pfds[nfds++] = {err_pipe[0], POLLIN, 0}; }

        int pr = ::poll(pfds, nfds, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            // Check if child already exited without closing (shouldn't happen unless grandchildren)
            int st_chk = 0;
            pid_t w = ::waitpid(pid, &st_chk, WNOHANG);
            if (w == pid) {
                // Drain remaining bytes once and exit
                ssize_t n = 0;
                while (out_open && (n = ::read(out_pipe[0], buf, sizeof(buf))) > 0) {
                    if (res.raw_stdout.size() < kMaxCapture) res.raw_stdout.append(buf, static_cast<size_t>(n));
                }
                while (err_open && (n = ::read(err_pipe[0], buf, sizeof(buf))) > 0) {
                    if (res.raw_stderr.size() < kMaxCapture) res.raw_stderr.append(buf, static_cast<size_t>(n));
                }
                ::close(out_pipe[0]); ::close(err_pipe[0]);
                out_open = err_open = false;

                res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (WIFSIGNALED(st_chk)) {
                    res.crashed = true;
                    res.signal = WTERMSIG(st_chk);
                    res.signal_name = signalName(res.signal);
                    if (killed_oom) {
                        res.reason = "Plugin worker exceeded memory limit (" +
                                     std::to_string(oom_observed_bytes) + " > " +
                                     std::to_string(limits.memory_limit_bytes) + " bytes)";
                    } else if (res.timed_out || res.signal == SIGXCPU) {
                        res.timed_out = true;
                        res.reason = "Plugin worker timed out (" + res.signal_name + ", " +
                                     std::to_string(effective_timeout_ms) + " ms limit)";
                    } else {
                        res.reason = "Plugin worker crashed with signal " + res.signal_name +
                                     " (" + std::to_string(res.signal) + ")";
                    }
                    return res;
                }
                res.exit_code = WIFEXITED(st_chk) ? WEXITSTATUS(st_chk) : -1;
                status = st_chk;
                reaped = true;
                break;
            }
            continue;
        }

        if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n > 0) {
                    if (res.raw_stdout.size() < kMaxCapture) res.raw_stdout.append(buf, static_cast<size_t>(n));
                } else if (n == 0) {
                    ::close(out_pipe[0]);
                    out_open = false;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    ::close(out_pipe[0]);
                    out_open = false;
                    break;
                }
            }
        }
        if (err_idx >= 0 && (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            while (true) {
                ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
                if (n > 0) {
                    if (res.raw_stderr.size() < kMaxCapture) res.raw_stderr.append(buf, static_cast<size_t>(n));
                } else if (n == 0) {
                    ::close(err_pipe[0]);
                    err_open = false;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    if (errno == EINTR) continue;
                    ::close(err_pipe[0]);
                    err_open = false;
                    break;
                }
            }
        }
    }

    if (out_open) ::close(out_pipe[0]);
    if (err_open) ::close(err_pipe[0]);

    if (!reaped) {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        if (WIFSIGNALED(status)) {
            res.crashed = true;
            res.signal = WTERMSIG(status);
            res.signal_name = signalName(res.signal);
            if (killed_oom) {
                res.reason = "Plugin worker exceeded memory limit (" +
                             std::to_string(oom_observed_bytes) + " > " +
                             std::to_string(limits.memory_limit_bytes) + " bytes)";
            } else if (res.timed_out || res.signal == SIGXCPU) {
                res.timed_out = true;
                res.reason = "Plugin worker timed out (" + res.signal_name + ", " +
                             std::to_string(effective_timeout_ms) + " ms limit)";
            } else {
                res.reason = "Plugin worker crashed with signal " + res.signal_name +
                             " (" + std::to_string(res.signal) + ")";
            }
            return res;
        }

        res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

    if (killed_oom) {
        res.crashed = true;
        res.reason = "Plugin worker exceeded memory limit (" +
                     std::to_string(oom_observed_bytes) + " > " +
                     std::to_string(limits.memory_limit_bytes) + " bytes)";
        return res;
    }
    if (res.timed_out) {
        res.reason = "Plugin worker timed out after " + std::to_string(effective_timeout_ms) + " ms";
        return res;
    }
    try {
        if (!res.raw_stdout.empty()) {
            res.payload = Json::parse(res.raw_stdout);
        }
    } catch (const std::exception& e) {
        res.reason = std::string("Plugin worker produced invalid JSON (exit=") +
                     std::to_string(res.exit_code) + "): " + e.what();
        return res;
    }

    if (res.exit_code == 0 && res.payload.isObject() &&
        res.payload.has("status") && res.payload.at("status").asString() == "ok") {
        res.ok = true;
    } else if (res.payload.isObject() && res.payload.has("reason")) {
        res.reason = Json::sanitizeUtf8(res.payload.at("reason").asString());
    } else {
        res.reason = "Plugin worker failed (exit=" + std::to_string(res.exit_code) + ")" +
                     (res.raw_stderr.empty() ? "" : (": " + Json::sanitizeUtf8(res.raw_stderr)));
    }
    return res;
#endif
}

} // namespace ae
