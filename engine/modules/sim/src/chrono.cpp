// engine/modules/sim/src/chrono.cpp
// Zero-byte-history bit-exact reversible integer symplectic integrator & local time dilation field.

#include "ae/sim/chrono.hpp"

#include "ae/core/hash.hpp"
#include "ae/core/thread_pool.hpp"

#include <algorithm>
#include <array>

namespace ae::sim::chrono {

namespace {

// Exact two's-complement modular addition/subtraction in Z / 2^64 Z.
// Guarantees 0 signed-overflow UB under UBSan AND exact bijection across all int64_t values.
[[nodiscard]] inline constexpr core::i64 add_wrap_i64(core::i64 a, core::i64 b) noexcept {
    return static_cast<core::i64>(static_cast<core::u64>(a) + static_cast<core::u64>(b));
}

[[nodiscard]] inline constexpr core::i64 sub_wrap_i64(core::i64 a, core::i64 b) noexcept {
    return static_cast<core::i64>(static_cast<core::u64>(a) - static_cast<core::u64>(b));
}

[[nodiscard]] inline constexpr unsigned __int128 abs_i128(__int128 v) noexcept {
    return (v < 0) ? (static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v))
                   : static_cast<unsigned __int128>(v);
}

[[nodiscard]] inline constexpr core::i64 clamp_i128_to_i64(__int128 v, core::i64 max_abs) noexcept {
    const __int128 hi = static_cast<__int128>(max_abs);
    const __int128 lo = -hi;
    if (v > hi) return max_abs;
    if (v < lo) return -max_abs;
    return static_cast<core::i64>(v);
}

// Exact integer phase-threshold crossing count in Q16.16 (overflow-free across 64-bit wrap).
inline core::u32 advance_phase_forward(core::i64& phase_q16, core::u32 rate_q16) noexcept {
    const core::u64 old_u = static_cast<core::u64>(phase_q16);
    const core::u64 new_u = old_u + static_cast<core::u64>(rate_q16);
    phase_q16 = static_cast<core::i64>(new_u);
    constexpr core::u64 kWholeMask = (core::u64{1} << 48) - 1u;
    return static_cast<core::u32>(((new_u >> 16) - (old_u >> 16)) & kWholeMask);
}

inline core::u32 advance_phase_backward(core::i64& phase_q16, core::u32 rate_q16) noexcept {
    const core::u64 old_u = static_cast<core::u64>(phase_q16);
    const core::u64 prev_u = old_u - static_cast<core::u64>(rate_q16);
    phase_q16 = static_cast<core::i64>(prev_u);
    constexpr core::u64 kWholeMask = (core::u64{1} << 48) - 1u;
    return static_cast<core::u32>(((old_u >> 16) - (prev_u >> 16)) & kWholeMask);
}

inline void write_le_u64(core::u8* dst, core::u64 v) noexcept {
    for (int b = 0; b < 8; ++b) {
        dst[b] = static_cast<core::u8>((v >> (b * 8)) & 0xFFu);
    }
}

[[nodiscard]] core::u64 hash_i64_array_le(const std::vector<core::i64>& arr, core::u64 seed) noexcept {
    constexpr core::usize kChunkElems = 128u;
    core::u8 buf[kChunkElems * 8u];
    core::u64 acc = seed;
    const core::usize n = arr.size();
    core::usize pos = 0u;
    while (pos < n) {
        const core::usize cnt = std::min<core::usize>(kChunkElems, n - pos);
        for (core::usize k = 0u; k < cnt; ++k) {
            write_le_u64(buf + k * 8u, static_cast<core::u64>(arr[pos + k]));
        }
        acc = core::xxh3_64(buf, cnt * 8u, acc);
        pos += cnt;
    }
    return acc;
}

} // namespace

// ============================================================================
// TimeDilationField
// ============================================================================

bool TimeDilationField::has_active_bubbles() const noexcept {
    for (const auto& b : bubbles_) {
        if (b.enabled != 0u) return true;
    }
    return false;
}

bool TimeDilationField::bubble_contains(const TimeDilationBubble& b,
                                        core::i64 x_q32,
                                        core::i64 y_q32,
                                        core::i64 z_q32) noexcept {
    if (b.enabled == 0u) return false;
    const __int128 dx = static_cast<__int128>(x_q32) - static_cast<__int128>(b.center_x_q32);
    const __int128 dy = static_cast<__int128>(y_q32) - static_cast<__int128>(b.center_y_q32);
    const __int128 dz = static_cast<__int128>(z_q32) - static_cast<__int128>(b.center_z_q32);
    const unsigned __int128 adx = abs_i128(dx);
    const unsigned __int128 ady = abs_i128(dy);
    const unsigned __int128 adz = abs_i128(dz);

    if (b.shape == static_cast<core::u32>(TimeBubbleShape::Box)) {
        if (b.half_x_q32 < 0 || b.half_y_q32 < 0 || b.half_z_q32 < 0) return false;
        return adx <= static_cast<unsigned __int128>(b.half_x_q32) &&
               ady <= static_cast<unsigned __int128>(b.half_y_q32) &&
               adz <= static_cast<unsigned __int128>(b.half_z_q32);
    }

    // Sphere: radius stored in half_x_q32.
    if (b.half_x_q32 < 0) return false;
    const unsigned __int128 r = static_cast<unsigned __int128>(b.half_x_q32);
    // Bounding-cube early reject also guarantees adx, ady, adz <= r < 2^63, so
    // adx^2 + ady^2 + adz^2 <= 3 * (2^63 - 1)^2 < 2^128 (zero overflow in unsigned __int128!).
    if (adx > r || ady > r || adz > r) return false;
    const unsigned __int128 dist2 = (adx * adx) + (ady * ady) + (adz * adz);
    const unsigned __int128 r2    = r * r;
    return dist2 <= r2;
}

core::u32 TimeDilationField::sample_rate_q16(core::i64 x_q32,
                                             core::i64 y_q32,
                                             core::i64 z_q32,
                                             core::u32 max_rate_q16) const noexcept {
    core::u32 selected_rate = default_rate_q16_;
    bool      matched       = false;
    core::u32 best_prio     = 0u;

    for (const auto& b : bubbles_) {
        if (b.enabled == 0u) continue;
        if (!bubble_contains(b, x_q32, y_q32, z_q32)) continue;
        if (!matched || b.priority >= best_prio) {
            matched       = true;
            best_prio     = b.priority;
            selected_rate = b.rate_q16;
        }
    }
    return std::min<core::u32>(selected_rate, max_rate_q16);
}

// ============================================================================
// ReversibleChronoWorld
// ============================================================================

void ReversibleChronoWorld::init(core::usize body_count,
                                 core::u64 seed,
                                 const ChronoForceConfig& cfg) {
    cfg_  = cfg;
    tick_ = 0;
    springs_.clear();
    crossings_.clear();
    qx_.resize(body_count);
    qy_.resize(body_count);
    qz_.resize(body_count);
    vx_.resize(body_count);
    vy_.resize(body_count);
    vz_.resize(body_count);
    phase_q16_.assign(body_count, 0);
    scratch_rates_.assign(body_count, 0u);
    scratch_substeps_.assign(body_count, 0u);

    core::u64 s = (seed == 0u) ? 0x123456789ABCDEF0ULL : seed;
    auto rng_i64 = [&s](core::i64 span) noexcept -> core::i64 {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const core::u64 v = s * 0x2545F4914F6CDD1DULL;
        const core::u64 u_span = static_cast<core::u64>(span);
        return static_cast<core::i64>(v % u_span) - (span / 2);
    };

    const core::i64 pos_span = 20 * kChronoOneQ32;
    const core::i64 vel_span = kChronoOneQ32 >> 4;
    for (core::usize i = 0u; i < body_count; ++i) {
        qx_[i] = rng_i64(pos_span);
        qy_[i] = rng_i64(pos_span);
        qz_[i] = rng_i64(pos_span);
        vx_[i] = rng_i64(vel_span);
        vy_[i] = rng_i64(vel_span);
        vz_[i] = rng_i64(vel_span);
    }
}

void ReversibleChronoWorld::resize(core::usize body_count) {
    tick_ = 0;
    crossings_.clear();
    qx_.assign(body_count, 0);
    qy_.assign(body_count, 0);
    qz_.assign(body_count, 0);
    vx_.assign(body_count, 0);
    vy_.assign(body_count, 0);
    vz_.assign(body_count, 0);
    phase_q16_.assign(body_count, 0);
    scratch_rates_.assign(body_count, 0u);
    scratch_substeps_.assign(body_count, 0u);
}

void ReversibleChronoWorld::clear() noexcept {
    tick_ = 0;
    crossings_.clear();
    qx_.clear();
    qy_.clear();
    qz_.clear();
    vx_.clear();
    vy_.clear();
    vz_.clear();
    phase_q16_.clear();
    scratch_rates_.clear();
    scratch_substeps_.clear();
    springs_.clear();
}

bool ReversibleChronoWorld::set_body(core::usize idx, const ChronoBodyState& state) noexcept {
    if (idx >= qx_.size()) return false;
    qx_[idx]        = state.pos_q[0];
    qy_[idx]        = state.pos_q[1];
    qz_[idx]        = state.pos_q[2];
    vx_[idx]        = state.vel_q[0];
    vy_[idx]        = state.vel_q[1];
    vz_[idx]        = state.vel_q[2];
    phase_q16_[idx] = state.phase_acc_q16;
    return true;
}

bool ReversibleChronoWorld::get_body(core::usize idx, ChronoBodyState& out_state) const noexcept {
    if (idx >= qx_.size()) return false;
    out_state.pos_q[0]      = qx_[idx];
    out_state.pos_q[1]      = qy_[idx];
    out_state.pos_q[2]      = qz_[idx];
    out_state.vel_q[0]      = vx_[idx];
    out_state.vel_q[1]      = vy_[idx];
    out_state.vel_q[2]      = vz_[idx];
    out_state.phase_acc_q16 = phase_q16_[idx];
    return true;
}

void ReversibleChronoWorld::eval_conservative_force(core::i64 x_q32,
                                                    core::i64 y_q32,
                                                    core::i64 z_q32,
                                                    const ChronoForceConfig& cfg,
                                                    core::i64& out_fx,
                                                    core::i64& out_fy,
                                                    core::i64& out_fz) noexcept {
    const core::u32 lin_sh = std::min<core::u32>(cfg.linear_shift, 62u);
    const core::u32 anh_sh = std::min<core::u32>(cfg.anharmonic_shift, 62u);
    const core::u32 fsc_sh = std::min<core::u32>(cfg.force_scale_shift, 62u);
    const core::i64 max_f  = (cfg.max_force_q32 > 0) ? cfg.max_force_q32 : 0;

    // Promote to __int128 so even extreme INT64_MIN / INT64_MAX positions produce zero overflow UB.
    const __int128 x_s  = static_cast<__int128>(x_q32) >> 16;
    const __int128 y_s  = static_cast<__int128>(y_q32) >> 16;
    const __int128 z_s  = static_cast<__int128>(z_q32) >> 16;
    const __int128 r2_s = ((x_s * x_s) >> 32) + ((y_s * y_s) >> 32) + ((z_s * z_s) >> 32);

    constexpr __int128 kMaxKnl = static_cast<__int128>(1) << 20;
    __int128 k_nl = static_cast<__int128>(1) + (r2_s >> anh_sh);
    if (k_nl > kMaxKnl) k_nl = kMaxKnl;

    const __int128 raw_fx = -(((static_cast<__int128>(x_q32) >> lin_sh) * k_nl) >> fsc_sh);
    const __int128 raw_fy = -(((static_cast<__int128>(y_q32) >> lin_sh) * k_nl) >> fsc_sh)
                            + static_cast<__int128>(cfg.gravity_y_q32);
    const __int128 raw_fz = -(((static_cast<__int128>(z_q32) >> lin_sh) * k_nl) >> fsc_sh);

    out_fx = clamp_i128_to_i64(raw_fx, max_f);
    out_fy = clamp_i128_to_i64(raw_fy, max_f);
    out_fz = clamp_i128_to_i64(raw_fz, max_f);
}

void ReversibleChronoWorld::apply_springs_kick(bool forward, const core::u32* active_substeps) noexcept {
    if (springs_.empty()) return;
    const core::usize n     = qx_.size();
    const core::i64   max_f = (cfg_.max_force_q32 > 0) ? cfg_.max_force_q32 : 0;

    for (const auto& sp : springs_) {
        if (sp.body_a >= n || sp.body_b >= n || sp.body_a == sp.body_b) continue;
        if (active_substeps && (active_substeps[sp.body_a] == 0u || active_substeps[sp.body_b] == 0u)) {
            continue;
        }
        const core::u32 sh = std::min<core::u32>(sp.stiffness_shift, 62u);
        const __int128 dx = static_cast<__int128>(qx_[sp.body_b]) - static_cast<__int128>(qx_[sp.body_a]);
        const __int128 dy = static_cast<__int128>(qy_[sp.body_b]) - static_cast<__int128>(qy_[sp.body_a]);
        const __int128 dz = static_cast<__int128>(qz_[sp.body_b]) - static_cast<__int128>(qz_[sp.body_a]);

        const core::i64 fx = clamp_i128_to_i64(dx >> sh, max_f);
        const core::i64 fy = clamp_i128_to_i64(dy >> sh, max_f);
        const core::i64 fz = clamp_i128_to_i64(dz >> sh, max_f);

        if (forward) {
            vx_[sp.body_a] = add_wrap_i64(vx_[sp.body_a], fx);
            vy_[sp.body_a] = add_wrap_i64(vy_[sp.body_a], fy);
            vz_[sp.body_a] = add_wrap_i64(vz_[sp.body_a], fz);
            vx_[sp.body_b] = sub_wrap_i64(vx_[sp.body_b], fx);
            vy_[sp.body_b] = sub_wrap_i64(vy_[sp.body_b], fy);
            vz_[sp.body_b] = sub_wrap_i64(vz_[sp.body_b], fz);
        } else {
            vx_[sp.body_a] = sub_wrap_i64(vx_[sp.body_a], fx);
            vy_[sp.body_a] = sub_wrap_i64(vy_[sp.body_a], fy);
            vz_[sp.body_a] = sub_wrap_i64(vz_[sp.body_a], fz);
            vx_[sp.body_b] = add_wrap_i64(vx_[sp.body_b], fx);
            vy_[sp.body_b] = add_wrap_i64(vy_[sp.body_b], fy);
            vz_[sp.body_b] = add_wrap_i64(vz_[sp.body_b], fz);
        }
    }
}

void ReversibleChronoWorld::step_forward(core::u32 num_ticks,
                                         core::u32 num_threads,
                                         ChronoStepStats* stats) {
    if (num_ticks == 0u) return;
    const core::usize n = qx_.size();
    if (n == 0u) {
        tick_ = add_wrap_i64(tick_, static_cast<core::i64>(num_ticks));
        if (stats) stats->ticks_executed += num_ticks;
        return;
    }

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    auto dispatch = [&](auto&& range_fn) {
        if (!pool) {
            range_fn(0u, 0u, n);
        } else {
            pool->parallel_for_static_ranges(n, eff_threads, range_fn);
        }
    };

    const bool has_bubbles  = time_field_.has_active_bubbles();
    const core::u32 def_rate = std::min<core::u32>(time_field_.default_rate_q16(), cfg_.max_rate_q16);
    const ChronoForceConfig cfg = cfg_;

    // Fast path 1: uniform 1.0x rate, no active spatial bubbles, no elastic springs.
    if (!has_bubbles && def_rate == kChronoOneQ16 && springs_.empty()) {
        for (core::u32 t = 0u; t < num_ticks; ++t) {
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    core::i64 fx = 0, fy = 0, fz = 0;
                    eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                    vx_[i]        = add_wrap_i64(vx_[i], fx);
                    vy_[i]        = add_wrap_i64(vy_[i], fy);
                    vz_[i]        = add_wrap_i64(vz_[i], fz);
                    qx_[i]        = add_wrap_i64(qx_[i], vx_[i]);
                    qy_[i]        = add_wrap_i64(qy_[i], vy_[i]);
                    qz_[i]        = add_wrap_i64(qz_[i], vz_[i]);
                    phase_q16_[i] = add_wrap_i64(phase_q16_[i], static_cast<core::i64>(kChronoOneQ16));
                }
            });
            tick_ = add_wrap_i64(tick_, 1);
        }
        if (stats) {
            stats->ticks_executed += num_ticks;
            stats->total_substeps += static_cast<core::u64>(num_ticks) * static_cast<core::u64>(n);
        }
        return;
    }

    // Fast path 2: uniform 1.0x rate with elastic springs (strictly synchronous kick-drift).
    if (!has_bubbles && def_rate == kChronoOneQ16 && !springs_.empty()) {
        for (core::u32 t = 0u; t < num_ticks; ++t) {
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    core::i64 fx = 0, fy = 0, fz = 0;
                    eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                    vx_[i] = add_wrap_i64(vx_[i], fx);
                    vy_[i] = add_wrap_i64(vy_[i], fy);
                    vz_[i] = add_wrap_i64(vz_[i], fz);
                }
            });
            apply_springs_kick(true);
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    qx_[i]        = add_wrap_i64(qx_[i], vx_[i]);
                    qy_[i]        = add_wrap_i64(qy_[i], vy_[i]);
                    qz_[i]        = add_wrap_i64(qz_[i], vz_[i]);
                    phase_q16_[i] = add_wrap_i64(phase_q16_[i], static_cast<core::i64>(kChronoOneQ16));
                }
            });
            tick_ = add_wrap_i64(tick_, 1);
        }
        if (stats) {
            stats->ticks_executed += num_ticks;
            stats->total_substeps += static_cast<core::u64>(num_ticks) * static_cast<core::u64>(n);
        }
        return;
    }

    // General path: arbitrary uniform rate (including 0x freeze, 0.25x, 2.0x) or spatial TimeDilationBubbles.
    // Preserves springs reversibly via split-step synchronous spring kick S followed by per-body kick-drift T,
    // and records sparse BoundaryCrossing entries ONLY when a body crosses between different bubble rates.
    if (scratch_rates_.size() < n) scratch_rates_.resize(n);
    if (scratch_substeps_.size() < n) scratch_substeps_.resize(n);

    std::array<core::u64, core::kThreadPoolMaxWorkers> worker_substeps{};
    std::array<core::u64, core::kThreadPoolMaxWorkers> worker_frozen{};
    std::array<std::vector<BoundaryCrossing>, core::kThreadPoolMaxWorkers> worker_crossings{};

    const bool has_springs = !springs_.empty();

    for (core::u32 t = 0u; t < num_ticks; ++t) {
        if (!has_bubbles && def_rate == 0u) {
            worker_frozen[0] += static_cast<core::u64>(n);
            tick_ = add_wrap_i64(tick_, 1);
            continue;
        }
        const core::i64 next_tick = add_wrap_i64(tick_, 1);

        if (has_springs) {
            // Phase 1: sample pre-tick rates and advance phases so synchronous spring kick knows active endpoints.
            dispatch([&](core::u32 wid, core::usize b, core::usize e) noexcept {
                core::u64 local_sub = 0u;
                core::u64 local_frz = 0u;
                for (core::usize i = b; i < e; ++i) {
                    const core::u32 r = has_bubbles
                        ? time_field_.sample_rate_q16(qx_[i], qy_[i], qz_[i], cfg.max_rate_q16)
                        : def_rate;
                    scratch_rates_[i] = r;
                    if (r == 0u) {
                        scratch_substeps_[i] = 0u;
                        ++local_frz;
                    } else {
                        const core::u32 substeps = advance_phase_forward(phase_q16_[i], r);
                        scratch_substeps_[i] = substeps;
                        local_sub += substeps;
                    }
                }
                worker_substeps[wid] += local_sub;
                worker_frozen[wid]   += local_frz;
            });
            // Phase 2: synchronous reversible spring kick at pre-drift positions q0.
            apply_springs_kick(true, scratch_substeps_.data());
            // Phase 3: per-body conservative kick-drift + sparse boundary crossing capture.
            dispatch([&](core::u32 wid, core::usize b, core::usize e) {
                for (core::usize i = b; i < e; ++i) {
                    const core::u32 substeps = scratch_substeps_[i];
                    if (substeps == 0u) continue;
                    for (core::u32 s = 0u; s < substeps; ++s) {
                        core::i64 fx = 0, fy = 0, fz = 0;
                        eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                        vx_[i] = add_wrap_i64(vx_[i], fx);
                        vy_[i] = add_wrap_i64(vy_[i], fy);
                        vz_[i] = add_wrap_i64(vz_[i], fz);
                        qx_[i] = add_wrap_i64(qx_[i], vx_[i]);
                        qy_[i] = add_wrap_i64(qy_[i], vy_[i]);
                        qz_[i] = add_wrap_i64(qz_[i], vz_[i]);
                    }
                    if (has_bubbles) {
                        const core::u32 r_after = time_field_.sample_rate_q16(qx_[i], qy_[i], qz_[i], cfg.max_rate_q16);
                        if (r_after != scratch_rates_[i]) {
                            worker_crossings[wid].push_back(BoundaryCrossing{
                                next_tick, static_cast<core::u32>(i), scratch_rates_[i]});
                        }
                    }
                }
            });
        } else {
            dispatch([&](core::u32 wid, core::usize b, core::usize e) {
                core::u64 local_sub = 0u;
                core::u64 local_frz = 0u;
                for (core::usize i = b; i < e; ++i) {
                    const core::u32 r = has_bubbles
                        ? time_field_.sample_rate_q16(qx_[i], qy_[i], qz_[i], cfg.max_rate_q16)
                        : def_rate;
                    if (r == 0u) {
                        ++local_frz;
                        continue;
                    }
                    const core::u32 substeps = advance_phase_forward(phase_q16_[i], r);
                    local_sub += substeps;
                    for (core::u32 s = 0u; s < substeps; ++s) {
                        core::i64 fx = 0, fy = 0, fz = 0;
                        eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                        vx_[i] = add_wrap_i64(vx_[i], fx);
                        vy_[i] = add_wrap_i64(vy_[i], fy);
                        vz_[i] = add_wrap_i64(vz_[i], fz);
                        qx_[i] = add_wrap_i64(qx_[i], vx_[i]);
                        qy_[i] = add_wrap_i64(qy_[i], vy_[i]);
                        qz_[i] = add_wrap_i64(qz_[i], vz_[i]);
                    }
                    if (has_bubbles && substeps > 0u) {
                        const core::u32 r_after = time_field_.sample_rate_q16(qx_[i], qy_[i], qz_[i], cfg.max_rate_q16);
                        if (r_after != r) {
                            worker_crossings[wid].push_back(BoundaryCrossing{
                                next_tick, static_cast<core::u32>(i), r});
                        }
                    }
                }
                worker_substeps[wid] += local_sub;
                worker_frozen[wid]   += local_frz;
            });
        }

        if (has_bubbles) {
            for (core::u32 w = 0u; w < eff_threads; ++w) {
                if (!worker_crossings[w].empty()) {
                    crossings_.insert(crossings_.end(),
                                      worker_crossings[w].begin(),
                                      worker_crossings[w].end());
                    worker_crossings[w].clear();
                }
            }
        }
        tick_ = next_tick;
    }

    if (stats) {
        stats->ticks_executed += num_ticks;
        for (core::u32 w = 0u; w < core::kThreadPoolMaxWorkers; ++w) {
            stats->total_substeps    += worker_substeps[w];
            stats->frozen_body_ticks += worker_frozen[w];
        }
    }
}

void ReversibleChronoWorld::step_backward(core::u32 num_ticks,
                                          core::u32 num_threads,
                                          ChronoStepStats* stats) {
    if (num_ticks == 0u) return;
    const core::usize n = qx_.size();
    if (n == 0u) {
        tick_ = sub_wrap_i64(tick_, static_cast<core::i64>(num_ticks));
        if (stats) stats->ticks_executed += num_ticks;
        return;
    }

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    auto dispatch = [&](auto&& range_fn) {
        if (!pool) {
            range_fn(0u, 0u, n);
        } else {
            pool->parallel_for_static_ranges(n, eff_threads, range_fn);
        }
    };

    const bool has_bubbles   = time_field_.has_active_bubbles();
    const core::u32 def_rate = std::min<core::u32>(time_field_.default_rate_q16(), cfg_.max_rate_q16);
    const ChronoForceConfig cfg = cfg_;

    // Fast path 1: uniform 1.0x rate, no active spatial bubbles, no elastic springs.
    if (!has_bubbles && def_rate == kChronoOneQ16 && springs_.empty()) {
        for (core::u32 t = 0u; t < num_ticks; ++t) {
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    phase_q16_[i] = sub_wrap_i64(phase_q16_[i], static_cast<core::i64>(kChronoOneQ16));
                    qx_[i]        = sub_wrap_i64(qx_[i], vx_[i]);
                    qy_[i]        = sub_wrap_i64(qy_[i], vy_[i]);
                    qz_[i]        = sub_wrap_i64(qz_[i], vz_[i]);
                    core::i64 fx = 0, fy = 0, fz = 0;
                    eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                    vx_[i]        = sub_wrap_i64(vx_[i], fx);
                    vy_[i]        = sub_wrap_i64(vy_[i], fy);
                    vz_[i]        = sub_wrap_i64(vz_[i], fz);
                }
            });
            tick_ = sub_wrap_i64(tick_, 1);
        }
        if (stats) {
            stats->ticks_executed += num_ticks;
            stats->total_substeps += static_cast<core::u64>(num_ticks) * static_cast<core::u64>(n);
        }
        return;
    }

    // Fast path 2: uniform 1.0x rate with elastic springs (exact inverse drift -> inverse kick).
    if (!has_bubbles && def_rate == kChronoOneQ16 && !springs_.empty()) {
        for (core::u32 t = 0u; t < num_ticks; ++t) {
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    phase_q16_[i] = sub_wrap_i64(phase_q16_[i], static_cast<core::i64>(kChronoOneQ16));
                    qx_[i]        = sub_wrap_i64(qx_[i], vx_[i]);
                    qy_[i]        = sub_wrap_i64(qy_[i], vy_[i]);
                    qz_[i]        = sub_wrap_i64(qz_[i], vz_[i]);
                }
            });
            apply_springs_kick(false);
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    core::i64 fx = 0, fy = 0, fz = 0;
                    eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                    vx_[i] = sub_wrap_i64(vx_[i], fx);
                    vy_[i] = sub_wrap_i64(vy_[i], fy);
                    vz_[i] = sub_wrap_i64(vz_[i], fz);
                }
            });
            tick_ = sub_wrap_i64(tick_, 1);
        }
        if (stats) {
            stats->ticks_executed += num_ticks;
            stats->total_substeps += static_cast<core::u64>(num_ticks) * static_cast<core::u64>(n);
        }
        return;
    }

    // General path: arbitrary uniform rate or spatial TimeDilationBubbles (exact inverse of forward path).
    if (scratch_rates_.size() < n) scratch_rates_.resize(n);
    if (scratch_substeps_.size() < n) scratch_substeps_.resize(n);

    std::array<core::u64, core::kThreadPoolMaxWorkers> worker_substeps{};
    std::array<core::u64, core::kThreadPoolMaxWorkers> worker_frozen{};
    const bool has_springs = !springs_.empty();

    for (core::u32 t = 0u; t < num_ticks; ++t) {
        if (!has_bubbles && def_rate == 0u) {
            worker_frozen[0] += static_cast<core::u64>(n);
            tick_ = sub_wrap_i64(tick_, 1);
            continue;
        }

        // Locate any sparse boundary crossings recorded when entering `tick_` during step_forward.
        core::usize cross_begin = crossings_.size();
        while (cross_begin > 0u && crossings_[cross_begin - 1u].post_tick == tick_) {
            --cross_begin;
        }
        const bool have_tick_crossings = (cross_begin < crossings_.size());

        if (have_tick_crossings || has_springs) {
            // Prepare effective rate per body (override with exact recorded pre-crossing rate when present).
            dispatch([&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize i = b; i < e; ++i) {
                    scratch_rates_[i] = has_bubbles
                        ? time_field_.sample_rate_q16(qx_[i], qy_[i], qz_[i], cfg.max_rate_q16)
                        : def_rate;
                }
            });
            for (core::usize c = cross_begin; c < crossings_.size(); ++c) {
                const auto& cr = crossings_[c];
                if (cr.body_idx < n) {
                    scratch_rates_[cr.body_idx] = cr.prev_rate_q16;
                }
            }
            if (have_tick_crossings) {
                crossings_.resize(cross_begin);
            }

            // Phase 1: inverse per-body phase + conservative drift-kick (restores q0 and v1).
            dispatch([&](core::u32 wid, core::usize b, core::usize e) noexcept {
                core::u64 local_sub = 0u;
                core::u64 local_frz = 0u;
                for (core::usize i = b; i < e; ++i) {
                    const core::u32 r = scratch_rates_[i];
                    if (r == 0u) {
                        scratch_substeps_[i] = 0u;
                        ++local_frz;
                        continue;
                    }
                    const core::u32 substeps = advance_phase_backward(phase_q16_[i], r);
                    scratch_substeps_[i] = substeps;
                    local_sub += substeps;
                    for (core::u32 s = 0u; s < substeps; ++s) {
                        qx_[i] = sub_wrap_i64(qx_[i], vx_[i]);
                        qy_[i] = sub_wrap_i64(qy_[i], vy_[i]);
                        qz_[i] = sub_wrap_i64(qz_[i], vz_[i]);
                        core::i64 fx = 0, fy = 0, fz = 0;
                        eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                        vx_[i] = sub_wrap_i64(vx_[i], fx);
                        vy_[i] = sub_wrap_i64(vy_[i], fy);
                        vz_[i] = sub_wrap_i64(vz_[i], fz);
                    }
                }
                worker_substeps[wid] += local_sub;
                worker_frozen[wid]   += local_frz;
            });

            // Phase 2: exact inverse synchronous spring kick on restored q0.
            if (has_springs) {
                apply_springs_kick(false, scratch_substeps_.data());
            }
        } else {
            dispatch([&](core::u32 wid, core::usize b, core::usize e) noexcept {
                core::u64 local_sub = 0u;
                core::u64 local_frz = 0u;
                for (core::usize i = b; i < e; ++i) {
                    const core::u32 r = has_bubbles
                        ? time_field_.sample_rate_q16(qx_[i], qy_[i], qz_[i], cfg.max_rate_q16)
                        : def_rate;
                    if (r == 0u) {
                        ++local_frz;
                        continue;
                    }
                    const core::u32 substeps = advance_phase_backward(phase_q16_[i], r);
                    local_sub += substeps;
                    for (core::u32 s = 0u; s < substeps; ++s) {
                        qx_[i] = sub_wrap_i64(qx_[i], vx_[i]);
                        qy_[i] = sub_wrap_i64(qy_[i], vy_[i]);
                        qz_[i] = sub_wrap_i64(qz_[i], vz_[i]);
                        core::i64 fx = 0, fy = 0, fz = 0;
                        eval_conservative_force(qx_[i], qy_[i], qz_[i], cfg, fx, fy, fz);
                        vx_[i] = sub_wrap_i64(vx_[i], fx);
                        vy_[i] = sub_wrap_i64(vy_[i], fy);
                        vz_[i] = sub_wrap_i64(vz_[i], fz);
                    }
                }
                worker_substeps[wid] += local_sub;
                worker_frozen[wid]   += local_frz;
            });
        }
        tick_ = sub_wrap_i64(tick_, 1);
    }

    if (stats) {
        stats->ticks_executed += num_ticks;
        for (core::u32 w = 0u; w < core::kThreadPoolMaxWorkers; ++w) {
            stats->total_substeps    += worker_substeps[w];
            stats->frozen_body_ticks += worker_frozen[w];
        }
    }
}

core::u64 ReversibleChronoWorld::state_hash() const noexcept {
    core::u8 hdr[16];
    write_le_u64(hdr + 0u, static_cast<core::u64>(qx_.size()));
    write_le_u64(hdr + 8u, static_cast<core::u64>(tick_));

    core::u64 h = core::xxh3_64(hdr, sizeof(hdr), 0x4348524F4E4F5633ULL);
    h = hash_i64_array_le(qx_, h ^ 0x1111111111111111ULL);
    h = hash_i64_array_le(qy_, h ^ 0x2222222222222222ULL);
    h = hash_i64_array_le(qz_, h ^ 0x3333333333333333ULL);
    h = hash_i64_array_le(vx_, h ^ 0x4444444444444444ULL);
    h = hash_i64_array_le(vy_, h ^ 0x5555555555555555ULL);
    h = hash_i64_array_le(vz_, h ^ 0x6666666666666666ULL);
    h = hash_i64_array_le(phase_q16_, h ^ 0x7777777777777777ULL);
    return h;
}

core::usize ReversibleChronoWorld::state_bytes() const noexcept {
    return qx_.size() * 7u * sizeof(core::i64);
}

} // namespace ae::sim::chrono
