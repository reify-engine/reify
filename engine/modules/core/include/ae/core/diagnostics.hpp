#pragma once
// ae/core/diagnostics.hpp — Structured Machine-Readable Diagnostics Module (`reify.diagnostics/1`).
// Provides:
//   1. Per-pass CPU/GPU timing histograms & statistics (mean, median, p95, p99, max, min, n)
//   2. Per-module & total CPU/GPU memory allocation budget tracker (`budget_bytes`, `current_bytes`, `peak_bytes`, `over_budget`)
//   3. Fixed-memory 64-entry CrashTailLog ring buffer (recent ticks/inputs/events/pass markers)
//   4. Atomic JSON dump (`reify.diagnostics/1`) on normal exit, exception, or POSIX signal (async-signal-safe path)
//
// Invariant: ZERO libm transcendental calls (Zone A lint_det_math.sh clean).

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace ae::core {

inline constexpr const char* kDiagnosticsSchemaVersion = "reify.diagnostics/1";
inline constexpr size_t      kCrashTailCapacity        = 64u;
inline constexpr size_t      kPassHistogramBuckets     = 12u;

// Fixed upper bounds in microseconds for pass timing histogram buckets [0..10]; bucket 11 is overflow (>= 100ms).
inline constexpr double kPassHistogramUpperUs[kPassHistogramBuckets - 1u] = {
    50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16670.0, 33330.0, 100000.0
};

enum class PassScopeKind : uint8_t {
    Cpu = 0,
    Gpu = 1,
};

inline const char* passScopeKindName(PassScopeKind k) noexcept {
    return (k == PassScopeKind::Gpu) ? "gpu" : "cpu";
}

struct PassTimingStats {
    std::string name;
    PassScopeKind scope = PassScopeKind::Cpu;
    uint64_t sample_count = 0;
    double   total_us  = 0.0;
    double   min_us    = 0.0;
    double   mean_us   = 0.0;
    double   median_us = 0.0;
    double   p95_us    = 0.0;
    double   p99_us    = 0.0;
    double   max_us    = 0.0;
    std::array<uint64_t, kPassHistogramBuckets> histogram{};
};

enum class BudgetDomain : uint8_t {
    CpuMemory = 0,
    GpuMemory = 1,
};

inline const char* budgetDomainName(BudgetDomain d) noexcept {
    return (d == BudgetDomain::GpuMemory) ? "gpu" : "cpu";
}

struct ModuleBudgetStats {
    std::string  module_name;
    BudgetDomain domain        = BudgetDomain::CpuMemory;
    uint64_t     budget_bytes  = 0;
    uint64_t     current_bytes = 0;
    uint64_t     peak_bytes    = 0;
    uint64_t     alloc_count   = 0;
    uint64_t     free_count    = 0;
    bool         currently_over_budget = false;
    bool         peak_over_budget      = false;
    bool         over_budget           = false; // true if current or peak exceeded budget_bytes (>0)
};

enum class CrashTailKind : uint8_t {
    Tick       = 0,
    Input      = 1,
    Event      = 2,
    PassMarker = 3,
    Error      = 4,
};

inline const char* crashTailKindName(CrashTailKind k) noexcept {
    switch (k) {
        case CrashTailKind::Tick:       return "tick";
        case CrashTailKind::Input:      return "input";
        case CrashTailKind::Event:      return "event";
        case CrashTailKind::PassMarker: return "pass_marker";
        case CrashTailKind::Error:      return "error";
    }
    return "event";
}

// Fixed-size POD entry stored in CrashTailLog (zero heap allocation on push).
struct CrashTailEntry {
    uint64_t      seq          = 0;
    uint64_t      tick         = 0;
    int64_t       timestamp_ns = 0;
    uint64_t      aux_u64      = 0;
    CrashTailKind kind         = CrashTailKind::Event;
    char          tag[32]{};
    char          detail[64]{};
};

// Fixed-memory 64-entry ring buffer for post-mortem crash tail reconstruction.
class CrashTailLog {
public:
    CrashTailLog() noexcept = default;

    void clear() noexcept;

    // Push a new entry into the fixed 64-slot ring buffer (zero heap allocation).
    uint64_t push(CrashTailKind kind,
                  uint64_t tick,
                  std::string_view tag,
                  std::string_view detail = {},
                  uint64_t auxU64 = 0,
                  int64_t timestampNs = 0) noexcept;

    // Return entries in chronological order (oldest -> newest), up to kCrashTailCapacity.
    std::vector<CrashTailEntry> snapshot() const;

    // Lock-free async-signal-safe copy into caller-supplied fixed array; returns count copied.
    size_t copyChronologicalSignalSafe(CrashTailEntry* outBuf, size_t maxCount) const noexcept;

    uint64_t totalPushed() const noexcept { return write_seq_.load(std::memory_order_acquire); }
    size_t   size() const noexcept {
        const uint64_t total = totalPushed();
        return (total < kCrashTailCapacity) ? static_cast<size_t>(total) : kCrashTailCapacity;
    }

private:
    std::array<CrashTailEntry, kCrashTailCapacity> entries_{};
    std::atomic<uint64_t>                          write_seq_{0};
};

class Diagnostics {
public:
    explicit Diagnostics(size_t maxSamplesPerPass = 4096u);

    // -------------------------------------------------------------------------
    // 1. Pass Timing
    // -------------------------------------------------------------------------
    void recordPassTimeUs(std::string_view passName, PassScopeKind scope, double durationUs);
    void recordPassTimeNs(std::string_view passName, PassScopeKind scope, uint64_t durationNs);

    std::vector<PassTimingStats> collectPassStats() const;
    bool getPassStats(std::string_view passName, PassScopeKind scope, PassTimingStats& out) const;

    // -------------------------------------------------------------------------
    // 2. Module & Global Allocation Budgets (CPU / GPU)
    // -------------------------------------------------------------------------
    void setModuleBudget(std::string_view moduleName, BudgetDomain domain, uint64_t budgetBytes);
    void recordAlloc(std::string_view moduleName, BudgetDomain domain, uint64_t bytes);
    void recordFree(std::string_view moduleName, BudgetDomain domain, uint64_t bytes);
    void setCurrentUsage(std::string_view moduleName, BudgetDomain domain, uint64_t currentBytes);

    // Optional aggregate domain cap (e.g. M4 Max 250 MiB = 262,144,000 bytes).
    void setTotalBudget(BudgetDomain domain, uint64_t budgetBytes);

    std::vector<ModuleBudgetStats> collectBudgetStats() const;
    ModuleBudgetStats              collectTotalBudgetStats(BudgetDomain domain) const;
    bool                           anyOverBudget() const;

    // -------------------------------------------------------------------------
    // 3. Fixed-Memory 64-Entry Crash Tail Ring Buffer
    // -------------------------------------------------------------------------
    CrashTailLog&       crashTail() noexcept { return tail_; }
    const CrashTailLog& crashTail() const noexcept { return tail_; }

    uint64_t logTick(uint64_t tick, uint64_t stateHash = 0, std::string_view detail = {}) noexcept;
    uint64_t logInput(uint64_t tick, uint32_t commandId, std::string_view tag, std::string_view detail = {}) noexcept;
    uint64_t logEvent(uint64_t tick, std::string_view tag, std::string_view detail = {}, uint64_t aux = 0) noexcept;
    uint64_t logPassMarker(uint64_t tick, std::string_view passName, std::string_view phase = "end", uint64_t durationNs = 0) noexcept;
    uint64_t logError(uint64_t tick, std::string_view code, std::string_view message = {}) noexcept;

    // -------------------------------------------------------------------------
    // 4. Structured JSON Serialization & Atomic Crash Dump (`reify.diagnostics/1`)
    // -------------------------------------------------------------------------
    std::string toJson(std::string_view terminationReason = "normal", int signalNum = 0) const;

    // Atomically writes `<path>.part` -> rename `<path>`. Returns true on success.
    bool dumpAtomic(const std::string& filePath,
                    std::string_view terminationReason = "normal",
                    int signalNum = 0) const;

    // Async-signal-safe POSIX dump of fixed-memory crash tail + total budget counters.
    // Suitable for calling inside a POSIX signal handler (zero malloc, zero std::string).
    bool dumpSignalSafe(const char* filePath, int signalNum) const noexcept;

    // Register active Diagnostics instance & target path for POSIX crash signal capture.
    static void registerCrashDumpTarget(const Diagnostics* diag, const std::string& filePath) noexcept;
    static void unregisterCrashDumpTarget() noexcept;
    static void handleCrashSignal(int sig) noexcept;

    void reset();

private:
    struct PassAccumulator {
        PassScopeKind scope = PassScopeKind::Cpu;
        uint64_t      total_count = 0;
        double        total_us = 0.0;
        double        min_us = 0.0;
        double        max_us = 0.0;
        std::array<uint64_t, kPassHistogramBuckets> histogram{};
        std::vector<double> samples; // Ring-buffered up to maxSamplesPerPass_
        size_t              ring_write_idx = 0;
    };

    struct BudgetAccumulator {
        BudgetDomain domain = BudgetDomain::CpuMemory;
        uint64_t     budget_bytes  = 0;
        uint64_t     current_bytes = 0;
        uint64_t     peak_bytes    = 0;
        uint64_t     alloc_count   = 0;
        uint64_t     free_count    = 0;
    };

    using PassKey   = std::pair<std::string, uint8_t>;
    using BudgetKey = std::pair<std::string, uint8_t>;

    static PassTimingStats   finalizePassStats(const std::string& name, const PassAccumulator& acc);
    static ModuleBudgetStats finalizeBudgetStats(const std::string& mod, const BudgetAccumulator& acc);
    void                     refreshTotalAtomicsLocked() noexcept;

    size_t                              maxSamplesPerPass_ = 4096u;
    mutable std::mutex                  mu_;
    std::map<PassKey, PassAccumulator>  passes_;
    std::map<BudgetKey, BudgetAccumulator> budgets_;
    uint64_t                            totalBudgetBytes_[2]{0, 0};
    uint64_t                            totalPeakBytes_[2]{0, 0};

    // Lock-free mirrors for async-signal-safe crash dump
    std::atomic<uint64_t>               atomicTotalCurrent_[2]{{0}, {0}};
    std::atomic<uint64_t>               atomicTotalPeak_[2]{{0}, {0}};
    std::atomic<uint64_t>               atomicTotalBudget_[2]{{0}, {0}};

    CrashTailLog                        tail_;
};

// RAII scoped CPU/GPU pass timer that records duration into Diagnostics on destruction.
class ScopedPassTimer {
public:
    ScopedPassTimer(Diagnostics& diag,
                    std::string_view passName,
                    PassScopeKind scope = PassScopeKind::Cpu,
                    uint64_t tickForMarker = 0,
                    bool emitMarker = false) noexcept
        : diag_(diag),
          passName_(passName),
          scope_(scope),
          tick_(tickForMarker),
          emitMarker_(emitMarker),
          start_(std::chrono::steady_clock::now()) {}

    ~ScopedPassTimer() {
        const auto end = std::chrono::steady_clock::now();
        const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count();
        const uint64_t durNs = (ns > 0) ? static_cast<uint64_t>(ns) : 0ULL;
        diag_.recordPassTimeNs(passName_, scope_, durNs);
        if (emitMarker_) {
            diag_.logPassMarker(tick_, passName_, "end", durNs);
        }
    }

    ScopedPassTimer(const ScopedPassTimer&) = delete;
    ScopedPassTimer& operator=(const ScopedPassTimer&) = delete;

private:
    Diagnostics&                         diag_;
    std::string                          passName_;
    PassScopeKind                        scope_;
    uint64_t                             tick_;
    bool                                 emitMarker_;
    std::chrono::steady_clock::time_point start_;
};

} // namespace ae::core
