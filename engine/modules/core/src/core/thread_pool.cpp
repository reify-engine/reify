#include "ae/core/thread_pool.hpp"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ae::core {

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

thread_local DeterministicThreadPool* g_tls_current_pool = nullptr;

inline u64 pack_range(u32 begin, u32 end) noexcept {
    return (static_cast<u64>(begin) << 32) | static_cast<u64>(end);
}

inline void unpack_range(u64 packed, u32& out_begin, u32& out_end) noexcept {
    out_begin = static_cast<u32>(packed >> 32);
    out_end   = static_cast<u32>(packed & 0xFFFFFFFFULL);
}

inline usize next_pow2_min64(usize n) noexcept {
    usize p = 64u;
    while (p < n) p <<= 1u;
    return p;
}

} // namespace

// =============================================================================
// WorkStealingDeque (Chase-Lev, Le et al. PPoPP 2013)
// =============================================================================

void WorkStealingDeque::reset_for_wave(usize min_capacity) {
    const usize cap = next_pow2_min64(min_capacity + 1u);
    if (ring_.size() < cap) {
        ring_.assign(cap, 0u);
        mask_ = cap - 1u;
    }
    top_.store(0, std::memory_order_relaxed);
    bottom_.store(0, std::memory_order_relaxed);
}

void WorkStealingDeque::push_bottom(u64 packed_range) noexcept {
    const i64 b = bottom_.load(std::memory_order_relaxed);
    ring_[static_cast<usize>(b) & mask_] = packed_range;
    std::atomic_thread_fence(std::memory_order_release);
    bottom_.store(b + 1, std::memory_order_relaxed);
}

bool WorkStealingDeque::pop_bottom(u64& out_packed) noexcept {
    const i64 b = bottom_.load(std::memory_order_relaxed) - 1;
    bottom_.store(b, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    i64 t = top_.load(std::memory_order_relaxed);
    if (t <= b) {
        out_packed = ring_[static_cast<usize>(b) & mask_];
        if (t == b) {
            if (!top_.compare_exchange_strong(t, t + 1,
                                              std::memory_order_seq_cst,
                                              std::memory_order_relaxed)) {
                bottom_.store(b + 1, std::memory_order_relaxed);
                return false;
            }
            bottom_.store(b + 1, std::memory_order_relaxed);
        }
        return true;
    }
    bottom_.store(b + 1, std::memory_order_relaxed);
    return false;
}

WorkStealingDeque::StealStatus WorkStealingDeque::steal_top(u64& out_packed) noexcept {
    i64 t = top_.load(std::memory_order_acquire);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const i64 b = bottom_.load(std::memory_order_acquire);
    if (t < b) {
        const u64 val = ring_[static_cast<usize>(t) & mask_];
        if (!top_.compare_exchange_strong(t, t + 1,
                                          std::memory_order_seq_cst,
                                          std::memory_order_relaxed)) {
            return StealStatus::Abort;
        }
        out_packed = val;
        return StealStatus::Success;
    }
    return StealStatus::Empty;
}

// =============================================================================
// DeterministicThreadPool
// =============================================================================

DeterministicThreadPool::DeterministicThreadPool(u32 num_threads) {
    const u32 target = std::clamp<u32>(num_threads, 1u, kThreadPoolMaxWorkers);
    deques_.push_back(std::make_unique<WorkStealingDeque>());
    errors_.resize(1u, nullptr);
    total_workers_ = 1u;
    if (target > 1u) {
        std::lock_guard<std::mutex> lk(dispatch_mutex_);
        spawn_additional_workers_locked(target);
    }
}

DeterministicThreadPool::~DeterministicThreadPool() noexcept {
    atomic_stop_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(wake_mutex_);
        wake_cv_.notify_all();
    }
    for (auto& th : threads_) {
        if (th.joinable()) th.join();
    }
}

void DeterministicThreadPool::ensure_workers(u32 num_threads) {
    const u32 target = std::clamp<u32>(num_threads, 1u, kThreadPoolMaxWorkers);
    if (target <= total_workers_) return;
    std::lock_guard<std::mutex> lk(dispatch_mutex_);
    if (target > total_workers_) {
        spawn_additional_workers_locked(target);
    }
}

void DeterministicThreadPool::spawn_additional_workers_locked(u32 target_total) {
    const u32 old_total = total_workers_;
    if (target_total <= old_total) return;

    u64 init_epoch = 0u;
    {
        std::lock_guard<std::mutex> wlk(wake_mutex_);
        deques_.reserve(target_total);
        for (u32 w = old_total; w < target_total; ++w) {
            deques_.push_back(std::make_unique<WorkStealingDeque>());
        }
        errors_.resize(target_total, nullptr);
        total_workers_ = target_total;
        init_epoch = atomic_epoch_.load(std::memory_order_acquire);
    }

    threads_.reserve(target_total - 1u);
    for (u32 w = old_total; w < target_total; ++w) {
        threads_.emplace_back([this, w, init_epoch]() noexcept { worker_loop(w, init_epoch); });
        os_threads_created_.fetch_add(1u, std::memory_order_relaxed);
    }
}

u32 DeterministicThreadPool::clamp_active(u32 requested, usize item_count) const noexcept {
    if (item_count == 0u) return 1u;
    u32 eff = (requested == 0u) ? total_workers_ : requested;
    eff = std::clamp<u32>(eff, 1u, kThreadPoolMaxWorkers);
    if (static_cast<usize>(eff) > item_count) {
        eff = static_cast<u32>(item_count);
    }
    return eff;
}

bool DeterministicThreadPool::is_current_thread_worker() const noexcept {
    return g_tls_current_pool == this;
}

void DeterministicThreadPool::populate_deques_locked(usize item_count, u32 eff) {
    // Use chunk size = 1 for up to 16,384 items per worker (individual item stealing for imbalanced loads);
    // for giant counts, chunk into ~256 stealable tasks per worker.
    const usize max_entries_per_worker = 16384u;
    usize chunk = 1u;
    if (item_count > static_cast<usize>(eff) * max_entries_per_worker) {
        chunk = (item_count + static_cast<usize>(eff) * 256u - 1u) / (static_cast<usize>(eff) * 256u);
    }
    const usize total_tasks = (item_count + chunk - 1u) / chunk;
    const usize per_worker_cap = (total_tasks + eff - 1u) / eff + 4u;

    for (u32 w = 0u; w < eff; ++w) {
        deques_[w]->reset_for_wave(per_worker_cap);
        errors_[w] = nullptr;
    }

    // Distribute contiguous slices to each worker for spatial cache locality;
    // any worker finishing early steals from the top of busy peers' deques.
    const usize base_tasks = total_tasks / eff;
    const usize rem_tasks  = total_tasks % eff;
    usize task_cursor = 0u;
    for (u32 w = 0u; w < eff; ++w) {
        const usize w_tasks = base_tasks + (w < rem_tasks ? 1u : 0u);
        // Push in reverse order so pop_bottom() pops ascending indices (better hardware prefetcher locality)
        // while steal_top() steals from the tail end of the worker's slice!
        for (usize k = w_tasks; k > 0u; --k) {
            const usize t_idx = task_cursor + (k - 1u);
            const usize b = t_idx * chunk;
            const usize e = std::min<usize>(item_count, b + chunk);
            deques_[w]->push_bottom(pack_range(static_cast<u32>(b), static_cast<u32>(e)));
        }
        task_cursor += w_tasks;
    }
}

bool DeterministicThreadPool::try_pop_or_steal(u32 worker_id, u32 eff, u64& out_packed) noexcept {
    // 1. Fast path: pop from own Chase-Lev deque
    if (deques_[worker_id]->pop_bottom(out_packed)) {
        return true;
    }
    // 2. Steal path: probe victim deques round-robin starting at (worker_id + 1) % eff
    for (u32 round = 0u; round < 3u; ++round) {
        bool saw_abort = false;
        for (u32 step = 1u; step < eff; ++step) {
            const u32 victim = (worker_id + step) % eff;
            const auto st = deques_[victim]->steal_top(out_packed);
            if (st == WorkStealingDeque::StealStatus::Success) {
                steals_completed_.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            if (st == WorkStealingDeque::StealStatus::Abort) {
                saw_abort = true;
            }
        }
        if (!saw_abort) break;
    }
    return false;
}

void DeterministicThreadPool::execute_worker_wave(u32 worker_id) noexcept {
    DeterministicThreadPool* prev_pool = g_tls_current_pool;
    g_tls_current_pool = this;
    try {
        const u32 eff = wave_.active_workers;
        if (wave_.mode == 1u) {
            u64 packed = 0u;
            while (try_pop_or_steal(worker_id, eff, packed)) {
                u32 b = 0u, e = 0u;
                unpack_range(packed, b, e);
                for (u32 idx = b; idx < e; ++idx) {
                    wave_.item_thunk(wave_.user_ctx, worker_id, static_cast<usize>(idx));
                }
            }
        } else if (wave_.mode == 2u) {
            const usize total = wave_.total_items;
            const usize base  = total / eff;
            const usize rem   = total % eff;
            const usize b     = static_cast<usize>(worker_id) * base + std::min<usize>(worker_id, rem);
            const usize e     = b + base + (worker_id < rem ? 1u : 0u);
            if (b < e) {
                wave_.range_thunk(wave_.user_ctx, worker_id, b, e);
            }
        } else {
            wave_.worker_thunk(wave_.user_ctx, worker_id, this);
        }
    } catch (...) {
        errors_[worker_id] = std::current_exception();
    }
    g_tls_current_pool = prev_pool;
}

void DeterministicThreadPool::worker_loop(u32 worker_id, u64 initial_epoch) noexcept {
    u64 seen_epoch = initial_epoch;
    for (;;) {
        // Hybrid adaptive spin before blocking on condvar: ~1 us barrier wakeup on back-to-back waves,
        // 0% CPU usage when idle.
        for (u32 spin = 0u; spin < 4096u; ++spin) {
            if (atomic_epoch_.load(std::memory_order_acquire) != seen_epoch ||
                atomic_stop_.load(std::memory_order_acquire)) {
                break;
            }
            cpu_relax();
        }

        if (atomic_epoch_.load(std::memory_order_acquire) == seen_epoch &&
            !atomic_stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(wake_mutex_);
            sleepers_.fetch_add(1u, std::memory_order_seq_cst);
            wake_cv_.wait(lk, [&]() {
                return atomic_stop_.load(std::memory_order_acquire) ||
                       atomic_epoch_.load(std::memory_order_seq_cst) != seen_epoch;
            });
            sleepers_.fetch_sub(1u, std::memory_order_seq_cst);
        }

        if (atomic_stop_.load(std::memory_order_acquire)) return;
        seen_epoch = atomic_epoch_.load(std::memory_order_acquire);

        if (worker_id < wave_.active_workers) {
            execute_worker_wave(worker_id);
        }
        atomic_remaining_bg_.fetch_sub(1u, std::memory_order_release);
    }
}

void DeterministicThreadPool::release_and_wait_wave_locked(u32 eff) {
    waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
    // Every background worker (1 .. total_workers_ - 1) wakes on atomic_epoch_ and reads
    // wave_.active_workers; therefore wait for ALL background workers to acknowledge this
    // epoch so no preempted idle worker (worker_id >= eff) can race on wave_ in the next wave.
    const u32 bg_workers = (total_workers_ > 1u) ? (total_workers_ - 1u) : 0u;
    atomic_remaining_bg_.store(bg_workers, std::memory_order_release);

    const u64 next_ep = atomic_epoch_.load(std::memory_order_relaxed) + 1u;
    atomic_epoch_.store(next_ep, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> wlk(wake_mutex_);
        wake_cv_.notify_all();
    }

    // Calling thread executes as worker 0 (zero context-switch waste)
    execute_worker_wave(0u);

    u32 wait_spin = 0u;
    while (atomic_remaining_bg_.load(std::memory_order_acquire) != 0u) {
        if (wait_spin < 8192u) {
            cpu_relax();
            ++wait_spin;
        } else {
            std::this_thread::yield();
        }
    }

    for (u32 w = 0u; w < eff; ++w) {
        if (errors_[w]) {
            std::exception_ptr ep = errors_[w];
            errors_[w] = nullptr;
            std::rethrow_exception(ep);
        }
    }
}

void DeterministicThreadPool::dispatch_raw(usize item_count, u32 eff, void* ctx, RawItemThunk thunk) {
    std::lock_guard<std::mutex> dlk(dispatch_mutex_);
    if (eff > total_workers_) {
        spawn_additional_workers_locked(eff);
    }
    populate_deques_locked(item_count, eff);
    wave_.active_workers = eff;
    wave_.mode           = 1u;
    wave_.total_items    = item_count;
    wave_.user_ctx       = ctx;
    wave_.item_thunk     = thunk;
    wave_.worker_thunk   = nullptr;
    wave_.range_thunk    = nullptr;
    release_and_wait_wave_locked(eff);
}

void DeterministicThreadPool::dispatch_worker_raw(usize item_count, u32 eff, void* ctx, RawWorkerThunk thunk) {
    std::lock_guard<std::mutex> dlk(dispatch_mutex_);
    if (eff > total_workers_) {
        spawn_additional_workers_locked(eff);
    }
    populate_deques_locked(item_count, eff);
    wave_.active_workers = eff;
    wave_.mode           = 0u;
    wave_.total_items    = item_count;
    wave_.user_ctx       = ctx;
    wave_.item_thunk     = nullptr;
    wave_.worker_thunk   = thunk;
    wave_.range_thunk    = nullptr;
    release_and_wait_wave_locked(eff);
}

void DeterministicThreadPool::dispatch_static_range_raw(usize item_count, u32 eff, void* ctx, RawRangeThunk thunk) {
    std::lock_guard<std::mutex> dlk(dispatch_mutex_);
    if (eff > total_workers_) {
        spawn_additional_workers_locked(eff);
    }
    for (u32 w = 0u; w < eff; ++w) {
        errors_[w] = nullptr;
    }
    wave_.active_workers = eff;
    wave_.mode           = 2u;
    wave_.total_items    = item_count;
    wave_.user_ctx       = ctx;
    wave_.item_thunk     = nullptr;
    wave_.worker_thunk   = nullptr;
    wave_.range_thunk    = thunk;
    release_and_wait_wave_locked(eff);
}

void DeterministicThreadPool::parallel_for(usize item_count,
                                           u32 active_threads,
                                           const std::function<void(u32 worker_id, usize item_idx)>& item_fn) {
    if (item_count == 0u) return;
    const u32 eff = clamp_active(active_threads, item_count);
    if (eff <= 1u || is_current_thread_worker()) {
        for (usize i = 0u; i < item_count; ++i) {
            item_fn(0u, i);
        }
        waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
        return;
    }
    const auto* fn_ptr = &item_fn;
    dispatch_raw(item_count, eff, const_cast<void*>(static_cast<const void*>(fn_ptr)),
                 [](void* ctx, u32 wid, usize idx) {
                     (*static_cast<const std::function<void(u32, usize)>*>(ctx))(wid, idx);
                 });
}

void DeterministicThreadPool::parallel_for_workers(
    usize item_count,
    u32 active_threads,
    const std::function<void(u32 worker_id, const std::function<bool(usize&)>& next_item)>& worker_fn) {
    if (item_count == 0u) return;
    const u32 eff = clamp_active(active_threads, item_count);
    if (eff <= 1u || is_current_thread_worker()) {
        usize cursor = 0u;
        const std::function<bool(usize&)> next_fn = [&](usize& out_idx) -> bool {
            if (cursor >= item_count) return false;
            out_idx = cursor++;
            return true;
        };
        worker_fn(0u, next_fn);
        waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
        return;
    }

    struct WorkerCallCtx {
        const std::function<void(u32, const std::function<bool(usize&)>&)>* fn;
        u32 eff;
    };
    WorkerCallCtx call_ctx{&worker_fn, eff};
    dispatch_worker_raw(item_count, eff, &call_ctx,
                        [](void* ctx, u32 wid, DeterministicThreadPool* pool) {
                            const auto* c = static_cast<const WorkerCallCtx*>(ctx);
                            u32 cur_b = 0u, cur_e = 0u;
                            const std::function<bool(usize&)> next_fn = [&, wid, pool](usize& out_idx) -> bool {
                                if (cur_b < cur_e) {
                                    out_idx = static_cast<usize>(cur_b++);
                                    return true;
                                }
                                u64 packed = 0u;
                                if (!pool->try_pop_or_steal(wid, c->eff, packed)) {
                                    return false;
                                }
                                unpack_range(packed, cur_b, cur_e);
                                out_idx = static_cast<usize>(cur_b++);
                                return true;
                            };
                            (*(c->fn))(wid, next_fn);
                        });
}

u64 DeterministicThreadPool::reduce_ordered_xxh3(const u64* per_item_hashes,
                                                 usize count,
                                                 u64 seed) noexcept {
    if (!per_item_hashes || count == 0u) {
        return xxh3_64(&seed, sizeof(seed), seed);
    }
    std::vector<u8> le_bytes(count * 8u, 0u);
    for (usize i = 0u; i < count; ++i) {
        const u64 h = per_item_hashes[i];
        const usize off = i * 8u;
        for (int b = 0; b < 8; ++b) {
            le_bytes[off + static_cast<usize>(b)] = static_cast<u8>((h >> (b * 8)) & 0xFFu);
        }
    }
    return xxh3_64(le_bytes.data(), le_bytes.size(), seed);
}

DeterministicThreadPool& shared_deterministic_pool(u32 min_threads) {
    static DeterministicThreadPool s_pool(1u);
    if (min_threads > 1u) {
        s_pool.ensure_workers(min_threads);
    }
    return s_pool;
}

} // namespace ae::core
