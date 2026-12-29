// engine/modules/core/src/core/diagnostics.cpp — Structured Diagnostics JSON (`reify.diagnostics/1`).
// ZERO libm transcendental calls (lint_det_math.sh clean).

#include "ae/core/diagnostics.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#if !defined(_WIN32)
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ae::core {

namespace {

int64_t steadyNowNs() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void copyFixedStr(char* dst, size_t cap, std::string_view src) noexcept {
    if (cap == 0u) return;
    const size_t n = (src.size() < cap - 1u) ? src.size() : (cap - 1u);
    if (n > 0u) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

size_t histogramBucketIndex(double us) noexcept {
    if (!(us >= 0.0)) return 0u;
    for (size_t i = 0; i < kPassHistogramBuckets - 1u; ++i) {
        if (us < kPassHistogramUpperUs[i]) return i;
    }
    return kPassHistogramBuckets - 1u;
}

double deterministicQuantile(const std::vector<double>& sorted, double q) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1u) return sorted[0];
    if (q <= 0.0) return sorted.front();
    if (q >= 1.0) return sorted.back();
    const double pos = q * static_cast<double>(sorted.size() - 1u);
    const size_t lo  = static_cast<size_t>(pos);
    const size_t hi  = (lo + 1u < sorted.size()) ? (lo + 1u) : lo;
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
}

std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u || c >= 0x7Fu) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string fmtDouble(double v) {
    if (!(v == v)) return "0.0"; // guard NaN
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << v;
    return oss.str();
}

// Global async-signal-safe crash dump target (fixed path buffer, zero heap allocation).
std::atomic<const Diagnostics*> g_crashDiag{nullptr};
char                            g_crashPath[512]{};

#if !defined(_WIN32)
void writeAllFd(int fd, const char* data, size_t len) noexcept {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
}

void writeStrFd(int fd, const char* s) noexcept {
    if (!s) return;
    writeAllFd(fd, s, std::strlen(s));
}

void writeU64Fd(int fd, uint64_t v) noexcept {
    char buf[32];
    size_t idx = sizeof(buf);
    if (v == 0u) {
        writeAllFd(fd, "0", 1);
        return;
    }
    while (v > 0u && idx > 0u) {
        buf[--idx] = static_cast<char>('0' + (v % 10u));
        v /= 10u;
    }
    writeAllFd(fd, buf + idx, sizeof(buf) - idx);
}

void writeI64Fd(int fd, int64_t v) noexcept {
    if (v < 0) {
        writeAllFd(fd, "-", 1);
        writeU64Fd(fd, static_cast<uint64_t>(-(v + 1)) + 1ULL);
    } else {
        writeU64Fd(fd, static_cast<uint64_t>(v));
    }
}

void writeJsonEscapedFd(int fd, const char* s) noexcept {
    if (!s) return;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p != 0u; ++p) {
        const unsigned char c = *p;
        if (c == '"' || c == '\\') {
            char esc[2] = {'\\', static_cast<char>(c)};
            writeAllFd(fd, esc, 2);
        } else if (c == '\n') {
            writeAllFd(fd, "\\n", 2);
        } else if (c == '\r') {
            writeAllFd(fd, "\\r", 2);
        } else if (c == '\t') {
            writeAllFd(fd, "\\t", 2);
        } else if (c >= 0x20u && c < 0x7Fu) {
            char ch = static_cast<char>(c);
            writeAllFd(fd, &ch, 1);
        }
    }
}
#endif

} // namespace

// =============================================================================
// CrashTailLog
// =============================================================================
void CrashTailLog::clear() noexcept {
    write_seq_.store(0u, std::memory_order_release);
    for (auto& e : entries_) e = CrashTailEntry{};
}

uint64_t CrashTailLog::push(CrashTailKind kind,
                            uint64_t tick,
                            std::string_view tag,
                            std::string_view detail,
                            uint64_t auxU64,
                            int64_t timestampNs) noexcept {
    const uint64_t seq = write_seq_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    const size_t slot  = static_cast<size_t>((seq - 1u) % kCrashTailCapacity);

    CrashTailEntry& e = entries_[slot];
    e.seq          = seq;
    e.tick         = tick;
    e.timestamp_ns = (timestampNs != 0) ? timestampNs : steadyNowNs();
    e.aux_u64      = auxU64;
    e.kind         = kind;
    copyFixedStr(e.tag, sizeof(e.tag), tag);
    copyFixedStr(e.detail, sizeof(e.detail), detail);
    return seq;
}

size_t CrashTailLog::copyChronologicalSignalSafe(CrashTailEntry* outBuf, size_t maxCount) const noexcept {
    if (!outBuf || maxCount == 0u) return 0u;
    const uint64_t total = write_seq_.load(std::memory_order_acquire);
    if (total == 0u) return 0u;

    const size_t count = static_cast<size_t>(
        (total < kCrashTailCapacity) ? total : static_cast<uint64_t>(kCrashTailCapacity));
    const size_t take  = (count < maxCount) ? count : maxCount;
    const uint64_t startSeq = (total >= take) ? (total - take + 1u) : 1u;

    for (size_t i = 0; i < take; ++i) {
        const size_t slot = static_cast<size_t>((startSeq + i - 1u) % kCrashTailCapacity);
        outBuf[i] = entries_[slot];
    }
    return take;
}

std::vector<CrashTailEntry> CrashTailLog::snapshot() const {
    std::array<CrashTailEntry, kCrashTailCapacity> tmp{};
    const size_t n = copyChronologicalSignalSafe(tmp.data(), tmp.size());
    return std::vector<CrashTailEntry>(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(n));
}

// =============================================================================
// Diagnostics
// =============================================================================
Diagnostics::Diagnostics(size_t maxSamplesPerPass)
    : maxSamplesPerPass_(maxSamplesPerPass > 0u ? maxSamplesPerPass : 4096u) {}

void Diagnostics::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    passes_.clear();
    budgets_.clear();
    totalBudgetBytes_[0] = totalBudgetBytes_[1] = 0u;
    totalPeakBytes_[0]   = totalPeakBytes_[1]   = 0u;
    for (int d = 0; d < 2; ++d) {
        atomicTotalCurrent_[d].store(0u, std::memory_order_release);
        atomicTotalPeak_[d].store(0u, std::memory_order_release);
        atomicTotalBudget_[d].store(0u, std::memory_order_release);
    }
    tail_.clear();
}

void Diagnostics::recordPassTimeUs(std::string_view passName, PassScopeKind scope, double durationUs) {
    if (!(durationUs >= 0.0)) durationUs = 0.0;
    std::lock_guard<std::mutex> lk(mu_);
    PassKey key{std::string(passName), static_cast<uint8_t>(scope)};
    auto& acc = passes_[key];
    acc.scope = scope;
    if (acc.total_count == 0u) {
        acc.min_us = durationUs;
        acc.max_us = durationUs;
    } else {
        if (durationUs < acc.min_us) acc.min_us = durationUs;
        if (durationUs > acc.max_us) acc.max_us = durationUs;
    }
    acc.total_count += 1u;
    acc.total_us    += durationUs;
    acc.histogram[histogramBucketIndex(durationUs)] += 1u;

    if (acc.samples.size() < maxSamplesPerPass_) {
        acc.samples.push_back(durationUs);
    } else {
        acc.samples[acc.ring_write_idx] = durationUs;
        acc.ring_write_idx = (acc.ring_write_idx + 1u) % maxSamplesPerPass_;
    }
}

void Diagnostics::recordPassTimeNs(std::string_view passName, PassScopeKind scope, uint64_t durationNs) {
    recordPassTimeUs(passName, scope, static_cast<double>(durationNs) * 1e-3);
}

PassTimingStats Diagnostics::finalizePassStats(const std::string& name, const PassAccumulator& acc) {
    PassTimingStats s;
    s.name         = name;
    s.scope        = acc.scope;
    s.sample_count = acc.total_count;
    s.total_us     = acc.total_us;
    s.min_us       = acc.min_us;
    s.max_us       = acc.max_us;
    s.mean_us      = (acc.total_count > 0u) ? (acc.total_us / static_cast<double>(acc.total_count)) : 0.0;
    s.histogram    = acc.histogram;

    if (!acc.samples.empty()) {
        std::vector<double> sorted = acc.samples;
        std::sort(sorted.begin(), sorted.end());
        s.median_us = deterministicQuantile(sorted, 0.50);
        s.p95_us    = deterministicQuantile(sorted, 0.95);
        s.p99_us    = deterministicQuantile(sorted, 0.99);
    }
    return s;
}

std::vector<PassTimingStats> Diagnostics::collectPassStats() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<PassTimingStats> out;
    out.reserve(passes_.size());
    for (const auto& [key, acc] : passes_) {
        out.push_back(finalizePassStats(key.first, acc));
    }
    return out;
}

bool Diagnostics::getPassStats(std::string_view passName, PassScopeKind scope, PassTimingStats& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    const PassKey key{std::string(passName), static_cast<uint8_t>(scope)};
    auto it = passes_.find(key);
    if (it == passes_.end()) return false;
    out = finalizePassStats(it->first.first, it->second);
    return true;
}

void Diagnostics::refreshTotalAtomicsLocked() noexcept {
    uint64_t cur[2] = {0u, 0u};
    for (const auto& [key, acc] : budgets_) {
        const size_t d = static_cast<size_t>(key.second < 2u ? key.second : 0u);
        cur[d] += acc.current_bytes;
    }
    for (size_t d = 0; d < 2u; ++d) {
        if (cur[d] > totalPeakBytes_[d]) totalPeakBytes_[d] = cur[d];
        atomicTotalCurrent_[d].store(cur[d], std::memory_order_release);
        atomicTotalPeak_[d].store(totalPeakBytes_[d], std::memory_order_release);
        atomicTotalBudget_[d].store(totalBudgetBytes_[d], std::memory_order_release);
    }
}

void Diagnostics::setModuleBudget(std::string_view moduleName, BudgetDomain domain, uint64_t budgetBytes) {
    std::lock_guard<std::mutex> lk(mu_);
    BudgetKey key{std::string(moduleName), static_cast<uint8_t>(domain)};
    auto& acc = budgets_[key];
    acc.domain       = domain;
    acc.budget_bytes = budgetBytes;
    refreshTotalAtomicsLocked();
}

void Diagnostics::recordAlloc(std::string_view moduleName, BudgetDomain domain, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    BudgetKey key{std::string(moduleName), static_cast<uint8_t>(domain)};
    auto& acc = budgets_[key];
    acc.domain = domain;
    acc.current_bytes += bytes;
    if (acc.current_bytes > acc.peak_bytes) acc.peak_bytes = acc.current_bytes;
    acc.alloc_count += 1u;
    refreshTotalAtomicsLocked();
}

void Diagnostics::recordFree(std::string_view moduleName, BudgetDomain domain, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    BudgetKey key{std::string(moduleName), static_cast<uint8_t>(domain)};
    auto& acc = budgets_[key];
    acc.domain = domain;
    acc.current_bytes = (bytes >= acc.current_bytes) ? 0u : (acc.current_bytes - bytes);
    acc.free_count += 1u;
    refreshTotalAtomicsLocked();
}

void Diagnostics::setCurrentUsage(std::string_view moduleName, BudgetDomain domain, uint64_t currentBytes) {
    std::lock_guard<std::mutex> lk(mu_);
    BudgetKey key{std::string(moduleName), static_cast<uint8_t>(domain)};
    auto& acc = budgets_[key];
    acc.domain = domain;
    acc.current_bytes = currentBytes;
    if (acc.current_bytes > acc.peak_bytes) acc.peak_bytes = acc.current_bytes;
    refreshTotalAtomicsLocked();
}

void Diagnostics::setTotalBudget(BudgetDomain domain, uint64_t budgetBytes) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t d = static_cast<size_t>(domain == BudgetDomain::GpuMemory ? 1u : 0u);
    totalBudgetBytes_[d] = budgetBytes;
    refreshTotalAtomicsLocked();
}

ModuleBudgetStats Diagnostics::finalizeBudgetStats(const std::string& mod, const BudgetAccumulator& acc) {
    ModuleBudgetStats s;
    s.module_name           = mod;
    s.domain                = acc.domain;
    s.budget_bytes          = acc.budget_bytes;
    s.current_bytes         = acc.current_bytes;
    s.peak_bytes            = acc.peak_bytes;
    s.alloc_count           = acc.alloc_count;
    s.free_count            = acc.free_count;
    s.currently_over_budget = (acc.budget_bytes > 0u && acc.current_bytes > acc.budget_bytes);
    s.peak_over_budget      = (acc.budget_bytes > 0u && acc.peak_bytes > acc.budget_bytes);
    s.over_budget           = (s.currently_over_budget || s.peak_over_budget);
    return s;
}

std::vector<ModuleBudgetStats> Diagnostics::collectBudgetStats() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ModuleBudgetStats> out;
    out.reserve(budgets_.size());
    for (const auto& [key, acc] : budgets_) {
        out.push_back(finalizeBudgetStats(key.first, acc));
    }
    return out;
}

ModuleBudgetStats Diagnostics::collectTotalBudgetStats(BudgetDomain domain) const {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t d = static_cast<size_t>(domain == BudgetDomain::GpuMemory ? 1u : 0u);
    BudgetAccumulator tot{};
    tot.domain       = domain;
    tot.budget_bytes = totalBudgetBytes_[d];
    tot.peak_bytes   = totalPeakBytes_[d];
    for (const auto& [key, acc] : budgets_) {
        if (acc.domain == domain) {
            tot.current_bytes += acc.current_bytes;
            tot.alloc_count   += acc.alloc_count;
            tot.free_count    += acc.free_count;
        }
    }
    if (tot.current_bytes > tot.peak_bytes) tot.peak_bytes = tot.current_bytes;
    return finalizeBudgetStats("_total_", tot);
}

bool Diagnostics::anyOverBudget() const {
    const auto mods = collectBudgetStats();
    for (const auto& m : mods) {
        if (m.over_budget) return true;
    }
    if (collectTotalBudgetStats(BudgetDomain::CpuMemory).over_budget) return true;
    if (collectTotalBudgetStats(BudgetDomain::GpuMemory).over_budget) return true;
    return false;
}

uint64_t Diagnostics::logTick(uint64_t tick, uint64_t stateHash, std::string_view detail) noexcept {
    return tail_.push(CrashTailKind::Tick, tick, "tick", detail, stateHash);
}

uint64_t Diagnostics::logInput(uint64_t tick, uint32_t commandId, std::string_view tag, std::string_view detail) noexcept {
    return tail_.push(CrashTailKind::Input, tick, tag, detail, static_cast<uint64_t>(commandId));
}

uint64_t Diagnostics::logEvent(uint64_t tick, std::string_view tag, std::string_view detail, uint64_t aux) noexcept {
    return tail_.push(CrashTailKind::Event, tick, tag, detail, aux);
}

uint64_t Diagnostics::logPassMarker(uint64_t tick, std::string_view passName, std::string_view phase, uint64_t durationNs) noexcept {
    return tail_.push(CrashTailKind::PassMarker, tick, passName, phase, durationNs);
}

uint64_t Diagnostics::logError(uint64_t tick, std::string_view code, std::string_view message) noexcept {
    return tail_.push(CrashTailKind::Error, tick, code, message, 0u);
}

std::string Diagnostics::toJson(std::string_view terminationReason, int signalNum) const {
    const auto passes     = collectPassStats();
    const auto budgets    = collectBudgetStats();
    const auto cpuTot     = collectTotalBudgetStats(BudgetDomain::CpuMemory);
    const auto gpuTot     = collectTotalBudgetStats(BudgetDomain::GpuMemory);
    const auto tailItems  = tail_.snapshot();
    const uint64_t totalPushed = tail_.totalPushed();
    const bool overAny = anyOverBudget();

    std::ostringstream os;
    os << "{\n";
    os << "  \"schema\": \"" << kDiagnosticsSchemaVersion << "\",\n";
    os << "  \"termination_reason\": \"" << jsonEscape(terminationReason) << "\",\n";
    os << "  \"signal\": " << signalNum << ",\n";
    os << "  \"any_over_budget\": " << (overAny ? "true" : "false") << ",\n";

    // 1. Pass timing histogram & stats
    os << "  \"histogram_bucket_upper_us\": [";
    for (size_t i = 0; i < kPassHistogramBuckets - 1u; ++i) {
        if (i > 0u) os << ", ";
        os << fmtDouble(kPassHistogramUpperUs[i]);
    }
    os << "],\n";

    os << "  \"passes\": [\n";
    for (size_t i = 0; i < passes.size(); ++i) {
        const auto& p = passes[i];
        os << "    {\n";
        os << "      \"name\": \"" << jsonEscape(p.name) << "\",\n";
        os << "      \"scope\": \"" << passScopeKindName(p.scope) << "\",\n";
        os << "      \"n\": " << p.sample_count << ",\n";
        os << "      \"total_us\": " << fmtDouble(p.total_us) << ",\n";
        os << "      \"min_us\": " << fmtDouble(p.min_us) << ",\n";
        os << "      \"mean_us\": " << fmtDouble(p.mean_us) << ",\n";
        os << "      \"median_us\": " << fmtDouble(p.median_us) << ",\n";
        os << "      \"p95_us\": " << fmtDouble(p.p95_us) << ",\n";
        os << "      \"p99_us\": " << fmtDouble(p.p99_us) << ",\n";
        os << "      \"max_us\": " << fmtDouble(p.max_us) << ",\n";
        os << "      \"histogram\": [";
        for (size_t b = 0; b < kPassHistogramBuckets; ++b) {
            if (b > 0u) os << ", ";
            os << p.histogram[b];
        }
        os << "]\n";
        os << "    }" << (i + 1u < passes.size() ? "," : "") << "\n";
    }
    os << "  ],\n";

    // 2. Budgets (total + per-module)
    auto emitBudget = [&](const ModuleBudgetStats& b, const char* indent) {
        os << indent << "{\n";
        os << indent << "  \"module\": \"" << jsonEscape(b.module_name) << "\",\n";
        os << indent << "  \"domain\": \"" << budgetDomainName(b.domain) << "\",\n";
        os << indent << "  \"budget_bytes\": " << b.budget_bytes << ",\n";
        os << indent << "  \"current_bytes\": " << b.current_bytes << ",\n";
        os << indent << "  \"peak_bytes\": " << b.peak_bytes << ",\n";
        os << indent << "  \"alloc_count\": " << b.alloc_count << ",\n";
        os << indent << "  \"free_count\": " << b.free_count << ",\n";
        os << indent << "  \"currently_over_budget\": " << (b.currently_over_budget ? "true" : "false") << ",\n";
        os << indent << "  \"peak_over_budget\": " << (b.peak_over_budget ? "true" : "false") << ",\n";
        os << indent << "  \"over_budget\": " << (b.over_budget ? "true" : "false") << "\n";
        os << indent << "}";
    };

    os << "  \"totals\": {\n";
    os << "    \"cpu\": ";
    emitBudget(cpuTot, "    ");
    os << ",\n";
    os << "    \"gpu\": ";
    emitBudget(gpuTot, "    ");
    os << "\n  },\n";

    os << "  \"budgets\": [\n";
    for (size_t i = 0; i < budgets.size(); ++i) {
        emitBudget(budgets[i], "    ");
        os << (i + 1u < budgets.size() ? "," : "") << "\n";
    }
    os << "  ],\n";

    // 3. Crash tail ring buffer
    os << "  \"crash_tail\": {\n";
    os << "    \"capacity\": " << kCrashTailCapacity << ",\n";
    os << "    \"total_events_pushed\": " << totalPushed << ",\n";
    os << "    \"retained_count\": " << tailItems.size() << ",\n";
    os << "    \"entries\": [\n";
    for (size_t i = 0; i < tailItems.size(); ++i) {
        const auto& e = tailItems[i];
        os << "      {\"seq\": " << e.seq
           << ", \"tick\": " << e.tick
           << ", \"timestamp_ns\": " << e.timestamp_ns
           << ", \"kind\": \"" << crashTailKindName(e.kind) << "\""
           << ", \"tag\": \"" << jsonEscape(e.tag) << "\""
           << ", \"detail\": \"" << jsonEscape(e.detail) << "\""
           << ", \"aux_u64\": " << e.aux_u64 << "}"
           << (i + 1u < tailItems.size() ? "," : "") << "\n";
    }
    os << "    ]\n";
    os << "  }\n";
    os << "}\n";
    return os.str();
}

bool Diagnostics::dumpAtomic(const std::string& filePath,
                             std::string_view terminationReason,
                             int signalNum) const {
    if (filePath.empty()) return false;
    try {
        std::filesystem::path dst(filePath);
        if (dst.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(dst.parent_path(), ec);
        }
        const std::string tmpPath = filePath + ".part";
        const std::string payload = toJson(terminationReason, signalNum);
        {
            std::ofstream f(tmpPath, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            f.flush();
            if (!f) return false;
        }
        std::error_code ec;
        std::filesystem::rename(std::filesystem::path(tmpPath), dst, ec);
        return !ec;
    } catch (...) {
        return false;
    }
}

bool Diagnostics::dumpSignalSafe(const char* filePath, int signalNum) const noexcept {
#if defined(_WIN32)
    (void)filePath;
    (void)signalNum;
    return false;
#else
    if (!filePath || filePath[0] == '\0') return false;
    char tmpPath[560];
    const size_t plen = std::strlen(filePath);
    if (plen + 6u >= sizeof(tmpPath)) return false;
    std::memcpy(tmpPath, filePath, plen);
    std::memcpy(tmpPath + plen, ".part", 6u);

    const int fd = ::open(tmpPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    const uint64_t cpuCur = atomicTotalCurrent_[0].load(std::memory_order_acquire);
    const uint64_t cpuPk  = atomicTotalPeak_[0].load(std::memory_order_acquire);
    const uint64_t cpuBud = atomicTotalBudget_[0].load(std::memory_order_acquire);
    const uint64_t gpuCur = atomicTotalCurrent_[1].load(std::memory_order_acquire);
    const uint64_t gpuPk  = atomicTotalPeak_[1].load(std::memory_order_acquire);
    const uint64_t gpuBud = atomicTotalBudget_[1].load(std::memory_order_acquire);
    const bool overCpu    = (cpuBud > 0u && (cpuCur > cpuBud || cpuPk > cpuBud));
    const bool overGpu    = (gpuBud > 0u && (gpuCur > gpuBud || gpuPk > gpuBud));

    CrashTailEntry entries[kCrashTailCapacity]{};
    const size_t n = tail_.copyChronologicalSignalSafe(entries, kCrashTailCapacity);
    const uint64_t pushed = tail_.totalPushed();

    writeStrFd(fd, "{\n  \"schema\": \"reify.diagnostics/1\",\n  \"termination_reason\": \"signal\",\n  \"signal\": ");
    writeI64Fd(fd, signalNum);
    writeStrFd(fd, ",\n  \"signal_safe_dump\": true,\n  \"any_over_budget\": ");
    writeStrFd(fd, (overCpu || overGpu) ? "true" : "false");
    writeStrFd(fd, ",\n  \"totals\": {\n    \"cpu\": {\"budget_bytes\": ");
    writeU64Fd(fd, cpuBud);
    writeStrFd(fd, ", \"current_bytes\": ");
    writeU64Fd(fd, cpuCur);
    writeStrFd(fd, ", \"peak_bytes\": ");
    writeU64Fd(fd, cpuPk);
    writeStrFd(fd, ", \"over_budget\": ");
    writeStrFd(fd, overCpu ? "true" : "false");
    writeStrFd(fd, "},\n    \"gpu\": {\"budget_bytes\": ");
    writeU64Fd(fd, gpuBud);
    writeStrFd(fd, ", \"current_bytes\": ");
    writeU64Fd(fd, gpuCur);
    writeStrFd(fd, ", \"peak_bytes\": ");
    writeU64Fd(fd, gpuPk);
    writeStrFd(fd, ", \"over_budget\": ");
    writeStrFd(fd, overGpu ? "true" : "false");
    writeStrFd(fd, "}\n  },\n  \"crash_tail\": {\n    \"capacity\": 64,\n    \"total_events_pushed\": ");
    writeU64Fd(fd, pushed);
    writeStrFd(fd, ",\n    \"retained_count\": ");
    writeU64Fd(fd, static_cast<uint64_t>(n));
    writeStrFd(fd, ",\n    \"entries\": [\n");
    for (size_t i = 0; i < n; ++i) {
        writeStrFd(fd, "      {\"seq\": ");
        writeU64Fd(fd, entries[i].seq);
        writeStrFd(fd, ", \"tick\": ");
        writeU64Fd(fd, entries[i].tick);
        writeStrFd(fd, ", \"timestamp_ns\": ");
        writeI64Fd(fd, entries[i].timestamp_ns);
        writeStrFd(fd, ", \"kind\": \"");
        writeStrFd(fd, crashTailKindName(entries[i].kind));
        writeStrFd(fd, "\", \"tag\": \"");
        writeJsonEscapedFd(fd, entries[i].tag);
        writeStrFd(fd, "\", \"detail\": \"");
        writeJsonEscapedFd(fd, entries[i].detail);
        writeStrFd(fd, "\", \"aux_u64\": ");
        writeU64Fd(fd, entries[i].aux_u64);
        writeStrFd(fd, (i + 1u < n) ? "},\n" : "}\n");
    }
    writeStrFd(fd, "    ]\n  }\n}\n");
    ::close(fd);
    return ::rename(tmpPath, filePath) == 0;
#endif
}

void Diagnostics::registerCrashDumpTarget(const Diagnostics* diag, const std::string& filePath) noexcept {
    copyFixedStr(g_crashPath, sizeof(g_crashPath), filePath);
    g_crashDiag.store(diag, std::memory_order_release);
}

void Diagnostics::unregisterCrashDumpTarget() noexcept {
    g_crashDiag.store(nullptr, std::memory_order_release);
    g_crashPath[0] = '\0';
}

void Diagnostics::handleCrashSignal(int sig) noexcept {
    const Diagnostics* d = g_crashDiag.load(std::memory_order_acquire);
    if (d && g_crashPath[0] != '\0') {
        (void)d->dumpSignalSafe(g_crashPath, sig);
    }
}

} // namespace ae::core
