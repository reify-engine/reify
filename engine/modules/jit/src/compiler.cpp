// engine/modules/jit/src/compiler.cpp
// Reify-IR v1 batch compiler, multithreaded Code-Space Multiverse runner,
// and built-in deterministic synthetic dynamics variant generator (via KernelBuilder).

#include "ae/jit/compiler.hpp"
#include "ae/jit/kernel_builder.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace ae::jit {

const char* execBackendName(ExecBackend b) noexcept {
    switch (b) {
        case ExecBackend::Auto:         return "auto";
        case ExecBackend::Interpreter:  return "interpreter";
        case ExecBackend::PortableSimd: return "portable_simd";
        case ExecBackend::NativeScalar: return "native_scalar";
        case ExecBackend::NativeWave:   return "native_wavefront";
    }
    return "unknown";
}

bool hasNativeScalarJit() noexcept {
#if defined(__x86_64__)
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx");
#else
    return true;
#endif
#elif defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

bool hasNativeWavefrontJit() noexcept {
#if defined(__x86_64__)
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    return true;
#endif
#elif defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

u32 nativeWavefrontWidth() noexcept {
#if defined(__x86_64__)
    return kWavefrontWidthX86;
#elif defined(__aarch64__)
    return kWavefrontWidthArm64;
#else
    return kWavefrontWidthX86;
#endif
}

#if defined(__clang__)
__attribute__((no_sanitize("function")))
#endif
inline void invokeNativeKernel(NativeKernelFn fn,
                               void* state,
                               const f32* consts,
                               f32* slack,
                               const JitSpecialConsts* specials) noexcept {
    fn(state, consts, slack, specials);
}

void CompiledKernel::runScalar(void* state, f32* slack, u32 ticks, ExecBackend backend) const noexcept {
    const f32* consts = program.consts.empty() ? nullptr : program.consts.data();
    const bool use_native =
        (backend == ExecBackend::NativeScalar || backend == ExecBackend::Auto) &&
        (scalar_fn != nullptr);

    if (use_native) {
        for (u32 t = 0u; t < ticks; ++t) {
            invokeNativeKernel(scalar_fn, state, consts, slack, &kJitSpecialConsts);
        }
    } else {
        for (u32 t = 0u; t < ticks; ++t) {
            execInterpreter(program, state, slack);
        }
    }
}

void CompiledKernel::runWavefront(void* state_aosoa, f32* slack_aosoa, u32 ticks, ExecBackend backend) const noexcept {
    const f32* consts = program.consts.empty() ? nullptr : program.consts.data();
    const bool use_native =
        (backend == ExecBackend::NativeWave || backend == ExecBackend::Auto) &&
        (wavefront_fn != nullptr);

    if (use_native) {
        for (u32 t = 0u; t < ticks; ++t) {
            invokeNativeKernel(wavefront_fn, state_aosoa, consts, slack_aosoa, &kJitSpecialConsts);
        }
    } else {
        for (u32 t = 0u; t < ticks; ++t) {
            execPortableWavefront(program, state_aosoa, slack_aosoa, wavefront_width);
        }
    }
}

bool CompiledBatch::compile(std::vector<AeIrProgram> programs,
                            const VerifyOptions& opts,
                            u32* out_failed_index,
                            VerifyProof* out_failed_proof) {
    using Clock = std::chrono::steady_clock;

    slab_.reset();
    kernels_.clear();
    stats_ = CompileBatchStats{};

    const usize n = programs.size();
    if (n == 0u) return true;

    const auto t0 = Clock::now();

    // 1. Static O(N) verification pass for every variant + total slab estimation
    kernels_.resize(n);
    usize est_slab_bytes = 0u;
    const bool emit_scalar_native = hasNativeScalarJit();
    const bool emit_wave_native   = hasNativeWavefrontJit();
    const u32  wf_width           = nativeWavefrontWidth();

    for (usize i = 0u; i < n; ++i) {
        VerifyProof proof = verifyProgram(programs[i], opts);
        if (!proof.ok()) {
            if (out_failed_index) *out_failed_index = static_cast<u32>(i);
            if (out_failed_proof) *out_failed_proof = proof;
            kernels_.clear();
            return false;
        }
        kernels_[i].program         = std::move(programs[i]);
        kernels_[i].proof           = proof;
        kernels_[i].wavefront_width = wf_width;
#if defined(__x86_64__)
        const usize slot_est = estimateX86_64CodeBytes(kernels_[i].program);
#elif defined(__aarch64__)
        const usize slot_est = estimateArm64CodeBytes(kernels_[i].program);
#else
        const usize slot_est = 0u;
#endif
        if (emit_scalar_native) est_slab_bytes += slot_est + 32u;
        if (emit_wave_native)   est_slab_bytes += slot_est + 32u;
    }

    // 2. Single-mmap W^X slab emission for all scalar + wavefront kernels under RAII write-protect guard
    auto t1 = t0;
    auto t2 = t0;
    if (est_slab_bytes > 0u) {
        if (!slab_.allocate(est_slab_bytes)) {
            kernels_.clear();
            return false;
        }

        JitWriteProtectScope wx_guard(slab_);
        if (!wx_guard.isWritable()) {
            slab_.reset();
            kernels_.clear();
            return false;
        }

        for (usize i = 0u; i < n; ++i) {
            CompiledKernel& ck = kernels_[i];
#if defined(__x86_64__)
            const usize cap = estimateX86_64CodeBytes(ck.program);
            if (emit_scalar_native) {
                u8* p = slab_.reserve(cap, 16u);
                if (!p) { slab_.reset(); kernels_.clear(); return false; }
                const usize sz = emitX86_64(ck.program, p, cap, false);
                if (sz == 0u) { slab_.reset(); kernels_.clear(); return false; }
                slab_.commit(p, sz, 16u);
                ck.scalar_fn         = reinterpret_cast<NativeKernelFn>(p);
                ck.scalar_code_bytes = sz;
                stats_.total_scalar_bytes += sz;
            }
            if (emit_wave_native) {
                u8* p = slab_.reserve(cap, 16u);
                if (!p) { slab_.reset(); kernels_.clear(); return false; }
                const usize sz = emitX86_64(ck.program, p, cap, true);
                if (sz == 0u) { slab_.reset(); kernels_.clear(); return false; }
                slab_.commit(p, sz, 16u);
                ck.wavefront_fn         = reinterpret_cast<NativeKernelFn>(p);
                ck.wavefront_code_bytes = sz;
                stats_.total_wavefront_bytes += sz;
            }
#elif defined(__aarch64__)
            const usize cap = estimateArm64CodeBytes(ck.program);
            if (emit_scalar_native) {
                u8* p = slab_.reserve(cap, 16u);
                if (!p) { slab_.reset(); kernels_.clear(); return false; }
                const usize sz = emitArm64(ck.program, p, cap, false);
                if (sz == 0u) { slab_.reset(); kernels_.clear(); return false; }
                slab_.commit(p, sz, 16u);
                ck.scalar_fn         = reinterpret_cast<NativeKernelFn>(p);
                ck.scalar_code_bytes = sz;
                stats_.total_scalar_bytes += sz;
            }
            if (emit_wave_native) {
                u8* p = slab_.reserve(cap, 16u);
                if (!p) { slab_.reset(); kernels_.clear(); return false; }
                const usize sz = emitArm64(ck.program, p, cap, true);
                if (sz == 0u) { slab_.reset(); kernels_.clear(); return false; }
                slab_.commit(p, sz, 16u);
                ck.wavefront_fn         = reinterpret_cast<NativeKernelFn>(p);
                ck.wavefront_code_bytes = sz;
                stats_.total_wavefront_bytes += sz;
            }
#endif
        }

        t1 = Clock::now();
        if (!wx_guard.finalizeExecutable()) {
            slab_.reset();
            kernels_.clear();
            return false;
        }
        t2 = Clock::now();
    } else {
        t1 = Clock::now();
        t2 = t1;
    }

    stats_.variant_count      = static_cast<u32>(n);
    stats_.verify_and_emit_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    stats_.mprotect_wx_us     = std::chrono::duration<double, std::micro>(t2 - t1).count();
    return true;
}

MultiverseRunResult runMultiverse(
    const CompiledBatch& batch,
    const std::vector<std::vector<std::vector<u8>>>& initial_states,
    const MultiverseRunConfig& cfg,
    std::vector<std::vector<std::vector<u8>>>* out_final_states) {
    using Clock = std::chrono::steady_clock;

    MultiverseRunResult res{};
    const usize num_variants = batch.size();
    res.variants.resize(num_variants);

    if (out_final_states) {
        out_final_states->resize(num_variants);
        for (usize v = 0u; v < num_variants; ++v) {
            (*out_final_states)[v].resize(cfg.universes_per_variant);
        }
    }

    ExecBackend resolved = cfg.backend;
    if (resolved == ExecBackend::Auto) {
        if (hasNativeWavefrontJit())      resolved = ExecBackend::NativeWave;
        else if (hasNativeScalarJit())    resolved = ExecBackend::NativeScalar;
        else                              resolved = ExecBackend::PortableSimd;
    } else if (resolved == ExecBackend::NativeWave && !hasNativeWavefrontJit()) {
        resolved = ExecBackend::PortableSimd;
    } else if (resolved == ExecBackend::NativeScalar && !hasNativeScalarJit()) {
        resolved = ExecBackend::Interpreter;
    }
    res.resolved_backend = resolved;

    if (num_variants == 0u || cfg.universes_per_variant == 0u) {
        return res;
    }

    const auto t0 = Clock::now();

    auto run_variant = [&](usize v) {
        const CompiledKernel& ck = batch[v];
        const u32 st_bytes  = ck.program.state_bytes;
        const u32 sl_slots  = ck.program.slack_slots;
        const u32 M         = cfg.universes_per_variant;
        const u32 T         = cfg.ticks;

        std::vector<std::vector<u8>> states(M);
        for (u32 u = 0u; u < M; ++u) {
            states[u].assign(st_bytes, 0u);
            if (v < initial_states.size() && u < initial_states[v].size()) {
                const auto& src = initial_states[v][u];
                const usize copy_len = std::min<usize>(src.size(), st_bytes);
                if (copy_len > 0u) std::memcpy(states[u].data(), src.data(), copy_len);
            }
        }

        std::vector<std::vector<f32>> slacks(M, std::vector<f32>(sl_slots, cfg.initial_slack_value));

        if (resolved == ExecBackend::NativeWave || resolved == ExecBackend::PortableSimd) {
            const u32 W = (resolved == ExecBackend::NativeWave) ? ck.wavefront_width : kWavefrontWidthX86;
            std::vector<u8>  aosoa_state(static_cast<usize>(st_bytes) * W, 0u);
            std::vector<f32> aosoa_slack(static_cast<usize>(sl_slots) * W, cfg.initial_slack_value);
            std::vector<const void*> in_ptrs(W, nullptr);
            std::vector<void*>       out_ptrs(W, nullptr);

            for (u32 u0 = 0u; u0 < M; u0 += W) {
                const u32 cnt = std::min<u32>(W, M - u0);
                for (u32 l = 0u; l < cnt; ++l) {
                    in_ptrs[l]  = states[u0 + l].data();
                    out_ptrs[l] = states[u0 + l].data();
                }
                transposeToAoSoA(in_ptrs.data(), cnt, W, st_bytes, aosoa_state.data());
                std::fill(aosoa_slack.begin(), aosoa_slack.end(), cfg.initial_slack_value);

                f32* sl_ptr = aosoa_slack.empty() ? nullptr : aosoa_slack.data();
                if (resolved == ExecBackend::NativeWave) {
                    ck.runWavefront(aosoa_state.data(), sl_ptr, T, ExecBackend::NativeWave);
                } else {
                    for (u32 t = 0u; t < T; ++t) {
                        execPortableWavefront(ck.program, aosoa_state.data(), sl_ptr, W);
                    }
                }

                transposeFromAoSoA(aosoa_state.data(), cnt, W, st_bytes, out_ptrs.data());
                for (u32 l = 0u; l < cnt; ++l) {
                    for (u32 s = 0u; s < sl_slots; ++s) {
                        slacks[u0 + l][s] = aosoa_slack[static_cast<usize>(s) * W + l];
                    }
                }
            }
        } else {
            for (u32 u = 0u; u < M; ++u) {
                f32* sl_ptr = slacks[u].empty() ? nullptr : slacks[u].data();
                ck.runScalar(states[u].data(), sl_ptr, T, resolved);
            }
        }

        // Canonical variant hashes & per-slot minimum slack
        MultiverseVariantResult vr{};
        u64 sh = 0x5641525354415445ULL ^ static_cast<u64>(v);
        u64 lh = 0x564152534C41434BULL ^ static_cast<u64>(v);
        vr.min_slack.assign(sl_slots, cfg.initial_slack_value);

        for (u32 u = 0u; u < M; ++u) {
            sh = ae::core::xxh3_64(states[u].data(), states[u].size(), sh);
            if (sl_slots > 0u) {
                lh = ae::core::xxh3_64(slacks[u].data(), static_cast<usize>(sl_slots) * sizeof(f32), lh);
                for (u32 s = 0u; s < sl_slots; ++s) {
                    vr.min_slack[s] = detMinF32(slacks[u][s], vr.min_slack[s]);
                }
            }
            if (out_final_states) {
                (*out_final_states)[v][u] = std::move(states[u]);
            }
        }
        vr.state_hash = sh;
        vr.slack_hash = lh;
        res.variants[v] = std::move(vr);
    };

    const u32 threads = std::max<u32>(1u, std::min<u32>(cfg.threads, static_cast<u32>(num_variants)));
    if (threads == 1u) {
        for (usize v = 0u; v < num_variants; ++v) run_variant(v);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (u32 tid = 0u; tid < threads; ++tid) {
            const usize v0 = (num_variants * tid) / threads;
            const usize v1 = (num_variants * (tid + 1u)) / threads;
            workers.emplace_back([&, v0, v1]() {
                for (usize v = v0; v < v1; ++v) run_variant(v);
            });
        }
        for (auto& th : workers) th.join();
    }

    // Deterministic order-independent aggregation over variant results 0..N-1
    std::vector<u64> sh_vec(num_variants);
    std::vector<u64> lh_vec(num_variants);
    for (usize v = 0u; v < num_variants; ++v) {
        sh_vec[v] = res.variants[v].state_hash;
        lh_vec[v] = res.variants[v].slack_hash;
    }
    res.aggregate_state_hash = ae::core::xxh3_64(sh_vec.data(), sh_vec.size() * sizeof(u64), 0x4D554C5449535431ULL);
    res.aggregate_slack_hash = ae::core::xxh3_64(lh_vec.data(), lh_vec.size() * sizeof(u64), 0x4D554C5449534C31ULL);

    const auto t1 = Clock::now();
    res.exec_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return res;
}

namespace {

inline u64 splitmix64(u64& state) noexcept {
    u64 z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

inline f32 randRange(u64& rng, f32 lo, f32 hi) noexcept {
    const u32 r = static_cast<u32>(splitmix64(rng) & 0xFFFFFFu);
    return lo + (hi - lo) * (static_cast<f32>(r) / 16777216.0f);
}

} // namespace

// Built-in deterministic synthetic dynamics + Reify-Slack kernel authored via C++23 KernelBuilder.
// Genre-neutral per-record layout (8 x f32 = 32 bytes):
//   +0: ch0, +4: ch1, +8: ch2, +12: ch3, +16: ch4, +20: ch5, +24: ch6, +28: ch7
AeIrProgram makeSyntheticDynamicsVariant(u32 variant_id, u32 entities) {
    u64 rng = 0x517CC1B727220A95ULL ^ (static_cast<u64>(variant_id + 1u) * 0x9E3779B97F4A7C15ULL);
    const f32 dt          = 1.0f / 60.0f;
    const f32 damping     = randRange(rng, 0.92f, 0.995f);
    const f32 accel_ch3   = randRange(rng, -18.0f, -6.0f);
    const f32 bound_ch0   = randRange(rng, 12.0f, 32.0f);
    const f32 reflect_k   = randRange(rng, 0.4f, 0.92f);
    const f32 ch5_gain    = randRange(rng, 1.5f, 6.0f);
    const f32 ch5_thresh  = randRange(rng, 0.5f, 3.0f);
    const f32 ch4_drain   = randRange(rng, 2.0f, 15.0f);
    const f32 coupling_k  = randRange(rng, 0.01f, 0.15f);
    const f32 eps_norm    = randRange(rng, 0.1f, 0.5f);
    const f32 ratio_scale = randRange(rng, 0.8f, 1.4f);

    const u32 rule_mode = variant_id & 3u;
    constexpr u32 kStrideBytes = 32u;
    constexpr u32 kSlackSlots  = 4u;

    KernelBuilder kb(entities * kStrideBytes, kSlackSlots);
    kb.for_range(entities, kStrideBytes, [&](KernelBuilder& b) {
        auto ch0 = b.load_f32(0u);
        auto ch1 = b.load_f32(4u);
        auto ch2 = b.load_f32(8u);
        auto ch3 = b.load_f32(12u);
        auto ch4 = b.load_f32(16u);
        auto ch5 = b.load_f32(20u);

        auto c_dt     = b.const_f32(dt);
        auto c_damp   = b.const_f32(damping);
        auto c_accel  = b.const_f32(accel_ch3);
        auto c_zero   = b.const_f32(0.0f);
        auto c_refl   = b.const_f32(reflect_k);
        auto c_bound  = b.const_f32(bound_ch0);

        // Linear drift & damping
        ch3 = (ch3 + c_accel * c_dt) * c_damp;
        ch2 = ch2 * c_damp;

        // Structural coupling mutation by variant_id & 3
        auto c_k = b.const_f32(coupling_k);
        if (rule_mode == 0u || rule_mode == 2u) {
            ch2 = ch2 - (c_k * ch0) * c_dt;
        } else {
            ch2 = ch2 + (c_k * ch1) * c_dt;
            ch3 = ch3 - (c_k * ch0) * c_dt;
        }

        // Integrate primary channels
        ch0 = ch0 + ch2 * c_dt;
        ch1 = ch1 + ch3 * c_dt;

        // Norm = sqrt(ch2^2 + ch3^2 + eps)
        auto rate_norm = b.sqrt(ch2 * ch2 + ch3 * ch3 + b.const_f32(eps_norm));

        // Symmetric boundary reflection & Reify-Slack slot 0
        auto abs_ch0 = b.abs(ch0);
        b.slack_lt(0u, abs_ch0, c_bound);
        auto refl_ch2 = -(ch2 * c_refl);
        ch2 = b.select_lt(c_bound, abs_ch0, refl_ch2, ch2);
        ch0 = b.clamp(ch0, -c_bound, c_bound);

        // Lower boundary reflection & Reify-Slack slot 1
        b.slack_lt(1u, ch1, c_zero);
        auto refl_ch3 = -(ch3 * c_refl);
        ch3 = b.select_lt(ch1, c_zero, refl_ch3, ch3);
        ch1 = b.max(ch1, c_zero);

        // Coupled bounded reservoir channels (ch4, ch5) & Reify-Slack slots 2 & 3
        auto c_thresh = b.const_f32(ch5_thresh);
        b.slack_lt(2u, rate_norm, c_thresh);
        ch5 = b.clamp(ch5 + (b.const_f32(ch5_gain) - rate_norm) * c_dt, c_zero, b.const_f32(100.0f));

        b.slack_lt(3u, ch5, c_thresh);
        auto next_ch4 = ch4 - b.const_f32(ch4_drain) * c_dt;
        ch4 = b.max(b.select_lt(ch5, c_thresh, next_ch4, ch4), c_zero);

        if (rule_mode >= 2u) {
            auto ch7 = b.canon((rate_norm * b.const_f32(ratio_scale)) / (ch4 + b.const_f32(eps_norm)));
            b.store_f32(28u, ch7);
        }

        b.store_f32(0u,  b.canon(ch0));
        b.store_f32(4u,  b.canon(ch1));
        b.store_f32(8u,  b.canon(ch2));
        b.store_f32(12u, b.canon(ch3));
        b.store_f32(16u, b.canon(ch4));
        b.store_f32(20u, b.canon(ch5));
    });

    return kb.build();
}

void initSyntheticChannelState(f32* state, u32 entities, u32 universe_id) noexcept {
    u64 rng = 0x243F6A8885A308D3ULL ^ (static_cast<u64>(universe_id + 1u) * 0xBF58476D1CE4E5B9ULL);
    for (u32 e = 0u; e < entities; ++e) {
        f32* s = state + static_cast<usize>(e) * 8u;
        s[0] = randRange(rng, -10.0f, 10.0f); // ch0
        s[1] = randRange(rng, 1.0f, 12.0f);   // ch1
        s[2] = randRange(rng, -8.0f, 8.0f);   // ch2
        s[3] = randRange(rng, -4.0f, 8.0f);   // ch3
        s[4] = randRange(rng, 60.0f, 100.0f); // ch4
        s[5] = randRange(rng, 10.0f, 80.0f);  // ch5
        s[6] = 0.0f;                          // ch6
        s[7] = 0.0f;                          // ch7
    }
}

} // namespace ae::jit
