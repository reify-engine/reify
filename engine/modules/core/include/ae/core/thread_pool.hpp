#pragma once
// include/ae/core/thread_pool.hpp — Persistent Deterministic Work-Stealing Thread Pool.
// Guarantees:
//   - Zero OS thread spawns per wave/batch (workers created once at construction or lazy grow).
//   - Per-worker alignas(64) Chase-Lev work-stealing deques eliminate single-cursor cache-line bouncing.
//   - Strict job_id (0 .. N-1) index-order reduction guarantees 0-bit parity across 1T == 8T == 16T == 32T.
//   - Zero libm calls, zero game-specific vocabulary, LSan/ASan/UBSan clean teardown.

#include "ae/core/hash.hpp"
#include "ae/core/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace ae::core {

inline constexpr u32 kThreadPoolMaxWorkers = 64u;

// Packed work range [begin, end) stored inside Chase-Lev deques so both fine-grained
// single-item stealing (end == begin + 1) and huge item counts remain O(1) bounded.
struct WorkRange {
    u32 begin = 0u;
    u32 end   = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(WorkRange);
static_assert(sizeof(WorkRange) == 8, "WorkRange must be 8B with zero implicit padding");

// Lock-free Chase-Lev work-stealing deque (Le et al., PPoPP 2013 memory ordering).
// Cache-line isolated top/bottom indices prevent false sharing between owner and thieves.
class alignas(64) WorkStealingDeque {
public:
    enum class StealStatus : u32 {
        Empty   = 0u,
        Abort   = 1u,
        Success = 2u,
    };

    WorkStealingDeque() noexcept = default;
    ~WorkStealingDeque() noexcept = default;

    WorkStealingDeque(const WorkStealingDeque&) = delete;
    WorkStealingDeque& operator=(const WorkStealingDeque&) = delete;

    // Non-concurrent setup before releasing a wave (resizes power-of-2 ring if needed).
    void reset_for_wave(usize min_capacity);

    // Owner-only push (safe before wave release or from owning worker).
    void push_bottom(u64 packed_range) noexcept;

    // Owner-only pop from bottom (LIFO for cache locality).
    [[nodiscard]] bool pop_bottom(u64& out_packed) noexcept;

    // Concurrent thief steal from top (FIFO for load balancing).
    [[nodiscard]] StealStatus steal_top(u64& out_packed) noexcept;

    [[nodiscard]] bool empty_relaxed() const noexcept {
        return bottom_.load(std::memory_order_relaxed) <= top_.load(std::memory_order_relaxed);
    }

private:
    alignas(64) std::atomic<i64> top_{0};
    alignas(64) std::atomic<i64> bottom_{0};
    std::vector<u64> ring_;
    usize            mask_ = 0u;
};

// Persistent work-stealing thread pool with deterministic ordered reduction helpers.
class DeterministicThreadPool {
public:
    explicit DeterministicThreadPool(u32 num_threads = 1u);
    ~DeterministicThreadPool() noexcept;

    DeterministicThreadPool(const DeterministicThreadPool&) = delete;
    DeterministicThreadPool& operator=(const DeterministicThreadPool&) = delete;

    // Lazily grows background worker count if requested > current capacity (never shrinks or respawns).
    void ensure_workers(u32 num_threads);

    // Total logical workers available (worker 0 = caller thread, workers 1..N-1 = persistent OS threads).
    [[nodiscard]] u32 worker_count() const noexcept { return total_workers_; }

    // Total OS std::thread objects ever constructed by this pool (invariant across waves!).
    [[nodiscard]] u64 os_threads_created() const noexcept {
        return os_threads_created_.load(std::memory_order_relaxed);
    }

    // Total waves dispatched through this pool.
    [[nodiscard]] u64 waves_dispatched() const noexcept {
        return waves_dispatched_.load(std::memory_order_relaxed);
    }

    // Total successful cross-worker work-steals completed across all waves.
    [[nodiscard]] u64 steals_completed() const noexcept {
        return steals_completed_.load(std::memory_order_relaxed);
    }

    void reset_steal_counter() noexcept {
        steals_completed_.store(0u, std::memory_order_relaxed);
    }

    // Executes `item_fn(worker_id, item_idx)` for every item_idx in [0, item_count) using up to
    // `active_threads` workers (0 => use all workers). Propagates the lowest-worker-id exception if any.
    void parallel_for(usize item_count,
                      u32 active_threads,
                      const std::function<void(u32 worker_id, usize item_idx)>& item_fn);

    // Executes `worker_fn(worker_id, next_item_fn)` across `eff` workers where `next_item_fn(out_idx)`
    // pulls from the worker's own Chase-Lev deque and steals from peers when empty.
    void parallel_for_workers(usize item_count,
                              u32 active_threads,
                              const std::function<void(u32 worker_id,
                                                       const std::function<bool(usize&)>& next_item)>& worker_fn);

    // Templated zero-std::function-overhead fast dispatch for hot loops.
    template <typename ItemFn>
    void parallel_for_fast(usize item_count, u32 active_threads, ItemFn&& item_fn) {
        if (item_count == 0u) return;
        const u32 eff = clamp_active(active_threads, item_count);
        if (eff <= 1u || is_current_thread_worker()) {
            for (usize i = 0u; i < item_count; ++i) {
                item_fn(0u, i);
            }
            waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        using FnPtr = std::remove_reference_t<ItemFn>*;
        FnPtr fn_ptr = &item_fn;
        dispatch_raw(item_count, eff, fn_ptr, [](void* ctx, u32 wid, usize idx) {
            (*static_cast<FnPtr>(ctx))(wid, idx);
        });
    }

    // Templated static-stripe range dispatch (worker w always gets the exact same index range [begin, end),
    // preserving private L2/L3 cache affinity across repeated waves over the same buffer).
    template <typename RangeFn>
    void parallel_for_static_ranges(usize item_count, u32 active_threads, RangeFn&& range_fn) {
        if (item_count == 0u) return;
        const u32 eff = clamp_active(active_threads, item_count);
        if (eff <= 1u || is_current_thread_worker()) {
            range_fn(0u, 0u, item_count);
            waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        using FnPtr = std::remove_reference_t<RangeFn>*;
        FnPtr fn_ptr = &range_fn;
        dispatch_static_range_raw(item_count, eff, fn_ptr, [](void* ctx, u32 wid, usize b, usize e) {
            (*static_cast<FnPtr>(ctx))(wid, b, e);
        });
    }

    // Deterministic strict index-order reduction over per-item 64-bit hashes (1T == 8T == 16T == 32T 0-bit).
    [[nodiscard]] static u64 reduce_ordered_xxh3(const u64* per_item_hashes,
                                                 usize count,
                                                 u64 seed = 0x523341464F4C4431ULL) noexcept;

private:
    using RawItemThunk   = void (*)(void* ctx, u32 worker_id, usize item_idx);
    using RawWorkerThunk = void (*)(void* ctx, u32 worker_id, DeterministicThreadPool* pool);
    using RawRangeThunk  = void (*)(void* ctx, u32 worker_id, usize begin_idx, usize end_idx);

    struct WaveState {
        u32            active_workers   = 1u;
        u32            mode             = 1u; // 1 = RawItemThunk, 0 = RawWorkerThunk, 2 = RawRangeThunk
        usize          total_items      = 0u;
        void*          user_ctx         = nullptr;
        RawItemThunk   item_thunk       = nullptr;
        RawWorkerThunk worker_thunk     = nullptr;
        RawRangeThunk  range_thunk      = nullptr;
    };

    [[nodiscard]] u32 clamp_active(u32 requested, usize item_count) const noexcept;
    [[nodiscard]] bool is_current_thread_worker() const noexcept;

    void spawn_additional_workers_locked(u32 target_total);
    void populate_deques_locked(usize item_count, u32 eff);
    void release_and_wait_wave_locked(u32 eff);
    void dispatch_raw(usize item_count, u32 eff, void* ctx, RawItemThunk thunk);
    void dispatch_worker_raw(usize item_count, u32 eff, void* ctx, RawWorkerThunk thunk);
    void dispatch_static_range_raw(usize item_count, u32 eff, void* ctx, RawRangeThunk thunk);
    void execute_worker_wave(u32 worker_id) noexcept;
    [[nodiscard]] bool try_pop_or_steal(u32 worker_id, u32 eff, u64& out_packed) noexcept;
    void worker_loop(u32 worker_id, u64 initial_epoch) noexcept;

    std::mutex                                      dispatch_mutex_;
    std::mutex                                      wake_mutex_;
    std::condition_variable                         wake_cv_;

    std::vector<std::thread>                        threads_;
    std::vector<std::unique_ptr<WorkStealingDeque>> deques_;
    std::vector<std::exception_ptr>                 errors_;

    u32                                             total_workers_ = 1u;
    WaveState                                       wave_{};

    alignas(64) std::atomic<u64>                    atomic_epoch_{0u};
    alignas(64) std::atomic<u32>                    atomic_remaining_bg_{0u};
    alignas(64) std::atomic<u32>                    sleepers_{0u};
    alignas(64) std::atomic<bool>                   atomic_stop_{false};

    std::atomic<u64>                                os_threads_created_{0u};
    std::atomic<u64>                                waves_dispatched_{0u};
    std::atomic<u64>                                steals_completed_{0u};
};

using WorkStealingPool = DeterministicThreadPool;

// Process-lifetime persistent pool shared by ae::sim and ae::verify (cleanly destroyed at exit, 0 LSan leaks).
[[nodiscard]] DeterministicThreadPool& shared_deterministic_pool(u32 min_threads = 1u);

} // namespace ae::core
