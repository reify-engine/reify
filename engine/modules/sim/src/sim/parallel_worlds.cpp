#include "ae/sim/parallel_worlds.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/le_codec.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/thread_pool.hpp"

#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ae::sim {

namespace {

inline core::u32 xorshift32(core::u32 x) noexcept {
    x ^= (x << 13);
    x ^= (x >> 17);
    x ^= (x << 5);
    return x;
}

inline core::f32 clamp_f(core::f32 v, core::f32 lo, core::f32 hi) noexcept {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

} // namespace

void init_single_lane(SingleLanePod& lane, core::u64 seed, const SimLaneConfig& cfg) noexcept {
    lane = SingleLanePod{};
    core::SplitMix64 sm(seed == 0 ? 1ULL : seed);
    lane.primary_x        = (sm.next_unit_f32() - 0.5f) * 4.0f;
    lane.primary_z        = (sm.next_unit_f32() - 0.5f) * 4.0f;
    lane.primary_val      = 120.0f;
    lane.primary_cooldown = 0;
    lane.active           = 0xFFFFFFFFu;
    const core::u32 r0    = sm.next_u32();
    lane.rng_state        = (r0 == 0u) ? 0xA5A55A5Au : r0;

    for (core::usize a = 0; a < kBatchAgents; ++a) {
        const core::f32 angle = (static_cast<core::f32>(a) / static_cast<core::f32>(kBatchAgents)) * core::kTwoPi;
        const core::f32 rad   = (a == 0 ? 5.5f : (3.5f + sm.next_unit_f32() * 6.5f));
        core::f32 s = 0.0f, c = 1.0f;
        core::det_sincos(angle, s, c);
        lane.agent_x[a]   = clamp_f(c * rad, -cfg.bound_half, cfg.bound_half);
        lane.agent_z[a]   = clamp_f(s * rad, -cfg.bound_half, cfg.bound_half);
        lane.agent_val[a] = (a == 0) ? 260.0f : (55.0f + static_cast<core::f32>(a % 4) * 15.0f);
        lane.agent_cd[a]  = static_cast<core::i32>(a % 3);
    }
}

void init_batch_256(LaneBatch256& batch, core::u64 master_seed, const SimLaneConfig& cfg) noexcept {
    batch = LaneBatch256{};
    batch.cfg = cfg;
    for (core::usize w = 0; w < kBatchLanes; ++w) {
        SingleLanePod lane{};
        init_single_lane(lane, master_seed + static_cast<core::u64>(w) * 0x9E3779B97F4A7C15ULL, cfg);
        batch.primary_x[w]        = lane.primary_x;
        batch.primary_z[w]        = lane.primary_z;
        batch.primary_val[w]      = lane.primary_val;
        batch.primary_cooldown[w] = lane.primary_cooldown;
        batch.active[w]           = lane.active;
        batch.rng_state[w]        = lane.rng_state;
        batch.lane_tick[w]        = 0u;
        batch.cleared[w]          = 0u;
        batch.accum_out[w]        = 0.0f;
        batch.accum_in[w]         = 0.0f;
        batch.invariant_viol[w]   = 0u;
        for (core::usize a = 0; a < kBatchAgents; ++a) {
            batch.agent_x[a][w]   = lane.agent_x[a];
            batch.agent_z[a][w]   = lane.agent_z[a];
            batch.agent_val[a][w] = lane.agent_val[a];
            batch.agent_cd[a][w]  = lane.agent_cd[a];
        }
    }
}

void fork_256_from_single(const SingleLanePod& src, LaneBatch256& dst, core::u64 branch_seed_base,
                          const SimLaneConfig& cfg) noexcept {
    dst = LaneBatch256{};
    dst.cfg = cfg;
    for (core::usize w = 0; w < kBatchLanes; ++w) {
        dst.primary_x[w]        = src.primary_x;
        dst.primary_z[w]        = src.primary_z;
        dst.primary_val[w]      = src.primary_val;
        dst.primary_cooldown[w] = src.primary_cooldown;
        dst.active[w]           = src.active;
        const core::u32 mix     = static_cast<core::u32>((branch_seed_base ^ (static_cast<core::u64>(w) * 2654435761ULL)) & 0xFFFFFFFFULL);
        const core::u32 rs      = src.rng_state ^ mix;
        dst.rng_state[w]        = (rs == 0u) ? 0x13579BDFu : rs;
        dst.lane_tick[w]        = src.tick;
        dst.cleared[w]          = src.cleared;
        dst.accum_out[w]        = src.accum_out;
        dst.accum_in[w]         = src.accum_in;
        dst.invariant_viol[w]   = src.invariant_viol;
        for (core::usize a = 0; a < kBatchAgents; ++a) {
            dst.agent_x[a][w]   = src.agent_x[a];
            dst.agent_z[a][w]   = src.agent_z[a];
            dst.agent_val[a][w] = src.agent_val[a];
            dst.agent_cd[a][w]  = src.agent_cd[a];
        }
    }
}

bool extract_lane_checked(const LaneBatch256& src, core::usize lane_idx, SingleLanePod& dst) noexcept {
    dst = SingleLanePod{};
    if (lane_idx >= kBatchLanes) {
        dst.active = 0u;
        return false;
    }
    dst.primary_x        = src.primary_x[lane_idx];
    dst.primary_z        = src.primary_z[lane_idx];
    dst.primary_val      = src.primary_val[lane_idx];
    dst.primary_cooldown = src.primary_cooldown[lane_idx];
    dst.active           = src.active[lane_idx];
    dst.rng_state        = src.rng_state[lane_idx];
    dst.tick             = src.lane_tick[lane_idx];
    dst.cleared          = src.cleared[lane_idx];
    dst.accum_out        = src.accum_out[lane_idx];
    dst.accum_in         = src.accum_in[lane_idx];
    dst.invariant_viol   = src.invariant_viol[lane_idx];
    for (core::usize a = 0; a < kBatchAgents; ++a) {
        dst.agent_x[a]   = src.agent_x[a][lane_idx];
        dst.agent_z[a]   = src.agent_z[a][lane_idx];
        dst.agent_val[a] = src.agent_val[a][lane_idx];
        dst.agent_cd[a]  = src.agent_cd[a][lane_idx];
    }
    return true;
}

void extract_lane(const LaneBatch256& src, core::usize lane_idx, SingleLanePod& dst) noexcept {
    (void)extract_lane_checked(src, lane_idx, dst);
}

void step_batch_scalar(LaneBatch256& batch, core::u32 global_tick, StepStats* stats) noexcept {
    const SimLaneConfig& cfg = batch.cfg;
    const core::f32 p_step = cfg.primary_speed * cfg.dt;
    const core::f32 a_step = cfg.agent_speed * cfg.dt;
    const core::f32 bound  = cfg.bound_half;
    const core::f32 nbound = -bound;
    const bool do_interact = ((global_tick & 3u) == 0u);
    const bool do_dash     = ((global_tick & 7u) == 4u);

    for (core::usize blk = 0; blk < kBatchBlocks; ++blk) {
        const core::usize base = blk * kSimdWidth;
        core::u32 any_active = 0u;
        core::u64 active_in_blk = 0u;
        for (core::usize l = 0; l < kSimdWidth; ++l) {
            const core::u32 a = batch.active[base + l];
            any_active |= a;
            if (a != 0u) ++active_in_blk;
        }
        if (any_active == 0u) {
            if (stats) ++stats->blocks_skipped;
            continue;
        }
        if (stats) {
            ++stats->blocks_evaluated;
            stats->active_lane_ticks += active_in_blk;
        }

        for (core::usize l = 0; l < kSimdWidth; ++l) {
            const core::usize w = base + l;
            if (batch.active[w] == 0u) continue;

            core::u32 rng = xorshift32(batch.rng_state[w]);
            batch.rng_state[w] = rng;

            const core::f32 dir_x = (rng & 1u) ? 1.0f : -1.0f;
            const core::f32 dir_z = (rng & 2u) ? 1.0f : -1.0f;
            const core::f32 move_scale = do_dash ? 2.0f : 1.0f;

            core::f32 px = clamp_f(batch.primary_x[w] + (dir_x * (p_step * move_scale)), nbound, bound);
            core::f32 pz = clamp_f(batch.primary_z[w] + (dir_z * (p_step * move_scale)), nbound, bound);
            core::i32 pcd = batch.primary_cooldown[w];
            if (pcd > 0) pcd -= 1;
            if (do_dash) pcd = 3;

            core::f32 pval   = batch.primary_val[w];
            core::f32 a_out  = batch.accum_out[w];
            core::f32 a_in   = batch.accum_in[w];
            core::u32 clr    = batch.cleared[w];
            core::u32 alive_agents = 0u;

            for (core::usize a = 0; a < kBatchAgents; ++a) {
                core::f32 aval = batch.agent_val[a][w];
                if (aval <= 0.0f) continue;

                core::f32 ax = batch.agent_x[a][w];
                core::f32 az = batch.agent_z[a][w];
                core::i32 acd = batch.agent_cd[a][w];

                const core::f32 dx = px - ax;
                const core::f32 dz = pz - az;
                const core::f32 dist_sq = (dx * dx) + (dz * dz);

                const core::f32 sx = (dx > 0.0f) ? 1.0f : ((dx < 0.0f) ? -1.0f : 0.0f);
                const core::f32 sz = (dz > 0.0f) ? 1.0f : ((dz < 0.0f) ? -1.0f : 0.0f);
                ax = clamp_f(ax + (sx * a_step), nbound, bound);
                az = clamp_f(az + (sz * a_step), nbound, bound);

                if (do_interact && (dist_sq <= cfg.interact_range_sq)) {
                    const core::f32 new_aval = aval - cfg.interact_delta;
                    a_out += cfg.interact_delta;
                    if (new_aval <= 0.0f) ++clr;
                    aval = new_aval;
                    // Kinematic slot 0 invariant: no impulse displacement applied
                    if (!(a == 0 && cfg.slot0_kinematic != 0u)) {
                        ax = clamp_f(ax - (sx * cfg.impulse_dist), nbound, bound);
                        az = clamp_f(az - (sz * cfg.impulse_dist), nbound, bound);
                    }
                }

                if (acd > 0) {
                    acd -= 1;
                } else if ((aval > 0.0f) && (dist_sq <= cfg.agent_reach_sq)) {
                    if (pcd == 0) {
                        pval -= cfg.agent_delta;
                        a_in += cfg.agent_delta;
                    }
                    acd = 6;
                }

                batch.agent_x[a][w]   = ax;
                batch.agent_z[a][w]   = az;
                batch.agent_val[a][w] = aval;
                batch.agent_cd[a][w]  = acd;
                if (aval > 0.0f) ++alive_agents;
            }

            batch.primary_x[w]        = px;
            batch.primary_z[w]        = pz;
            batch.primary_val[w]      = pval;
            batch.primary_cooldown[w] = pcd;
            batch.accum_out[w]        = a_out;
            batch.accum_in[w]         = a_in;
            batch.cleared[w]          = clr;
            batch.lane_tick[w]       += 1u;

            if (pval <= 0.0f || alive_agents == 0u) {
                batch.active[w] = 0u;
            }
        }
    }
}

void step_batch_avx2(LaneBatch256& batch, core::u32 global_tick, StepStats* stats) noexcept {
#if !defined(__AVX2__)
    step_batch_scalar(batch, global_tick, stats);
#else
    const SimLaneConfig& cfg = batch.cfg;
    const __m256 v_zero      = _mm256_setzero_ps();
    const __m256 v_one       = _mm256_set1_ps(1.0f);
    const __m256 v_neg_one   = _mm256_set1_ps(-1.0f);
    const __m256 v_bound     = _mm256_set1_ps(cfg.bound_half);
    const __m256 v_nbound    = _mm256_set1_ps(-cfg.bound_half);
    const __m256 v_pstep     = _mm256_set1_ps(cfg.primary_speed * cfg.dt * (((global_tick & 7u) == 4u) ? 2.0f : 1.0f));
    const __m256 v_astep     = _mm256_set1_ps(cfg.agent_speed * cfg.dt);
    const __m256 v_irange    = _mm256_set1_ps(cfg.interact_range_sq);
    const __m256 v_idelta    = _mm256_set1_ps(cfg.interact_delta);
    const __m256 v_imp       = _mm256_set1_ps(cfg.impulse_dist);
    const __m256 v_areach    = _mm256_set1_ps(cfg.agent_reach_sq);
    const __m256 v_adelta    = _mm256_set1_ps(cfg.agent_delta);

    const __m256i vi_zero    = _mm256_setzero_si256();
    const __m256i vi_one     = _mm256_set1_epi32(1);
    const __m256i vi_two     = _mm256_set1_epi32(2);
    const __m256i vi_three   = _mm256_set1_epi32(3);
    const __m256i vi_six     = _mm256_set1_epi32(6);

    const bool do_interact   = ((global_tick & 3u) == 0u);
    const bool do_dash       = ((global_tick & 7u) == 4u);

    auto clamp_v = [&](__m256 v) noexcept {
        return _mm256_min_ps(_mm256_max_ps(v, v_nbound), v_bound);
    };

    for (core::usize blk = 0; blk < kBatchBlocks; ++blk) {
        const core::usize base = blk * kSimdWidth;
        const __m256i act_i = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch.active[base]));
        const int act_mask  = _mm256_movemask_ps(_mm256_castsi256_ps(act_i));
        if (act_mask == 0) {
            if (stats) ++stats->blocks_skipped;
            continue;
        }
        if (stats) {
            ++stats->blocks_evaluated;
            stats->active_lane_ticks += static_cast<core::u64>(__builtin_popcount(static_cast<unsigned>(act_mask)));
        }

        const __m256 act_f = _mm256_castsi256_ps(act_i);

        __m256i rng_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch.rng_state[base]));
        __m256i rng = _mm256_xor_si256(rng_old, _mm256_slli_epi32(rng_old, 13));
        rng = _mm256_xor_si256(rng, _mm256_srli_epi32(rng, 17));
        rng = _mm256_xor_si256(rng, _mm256_slli_epi32(rng, 5));
        const __m256i rng_out = _mm256_or_si256(_mm256_and_si256(act_i, rng), _mm256_andnot_si256(act_i, rng_old));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&batch.rng_state[base]), rng_out);

        const __m256 bit0_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(rng, vi_one), vi_one));
        const __m256 bit1_m = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(rng, vi_two), vi_two));
        const __m256 dir_x  = _mm256_blendv_ps(v_neg_one, v_one, bit0_m);
        const __m256 dir_z  = _mm256_blendv_ps(v_neg_one, v_one, bit1_m);

        const __m256 px_old   = _mm256_load_ps(&batch.primary_x[base]);
        const __m256 pz_old   = _mm256_load_ps(&batch.primary_z[base]);
        const __m256 pval_old = _mm256_load_ps(&batch.primary_val[base]);
        const __m256 out_old  = _mm256_load_ps(&batch.accum_out[base]);
        const __m256 in_old   = _mm256_load_ps(&batch.accum_in[base]);
        const __m256i pcd_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch.primary_cooldown[base]));
        const __m256i clr_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch.cleared[base]));

        const __m256 px = clamp_v(_mm256_add_ps(px_old, _mm256_mul_ps(dir_x, v_pstep)));
        const __m256 pz = clamp_v(_mm256_add_ps(pz_old, _mm256_mul_ps(dir_z, v_pstep)));

        __m256i pcd = _mm256_sub_epi32(pcd_old, _mm256_and_si256(_mm256_cmpgt_epi32(pcd_old, vi_zero), vi_one));
        if (do_dash) pcd = vi_three;

        __m256 pval  = pval_old;
        __m256 a_out = out_old;
        __m256 a_in  = in_old;
        __m256i clr  = clr_old;
        __m256i alive_agents = vi_zero;

        const __m256 pcd_zero_f = _mm256_castsi256_ps(_mm256_cmpeq_epi32(pcd, vi_zero));

        for (core::usize a = 0; a < kBatchAgents; ++a) {
            const __m256 aval_old = _mm256_load_ps(&batch.agent_val[a][base]);
            const __m256 alive_f  = _mm256_and_ps(act_f, _mm256_cmp_ps(aval_old, v_zero, _CMP_GT_OQ));
            const __m256i alive_i = _mm256_castps_si256(alive_f);

            const __m256 ax_old  = _mm256_load_ps(&batch.agent_x[a][base]);
            const __m256 az_old  = _mm256_load_ps(&batch.agent_z[a][base]);
            const __m256i acd_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch.agent_cd[a][base]));

            const __m256 dx = _mm256_sub_ps(px, ax_old);
            const __m256 dz = _mm256_sub_ps(pz, az_old);
            const __m256 dist_sq = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dz, dz));

            const __m256 sx = _mm256_blendv_ps(
                _mm256_blendv_ps(v_zero, v_neg_one, _mm256_cmp_ps(dx, v_zero, _CMP_LT_OQ)),
                v_one, _mm256_cmp_ps(dx, v_zero, _CMP_GT_OQ)
            );
            const __m256 sz = _mm256_blendv_ps(
                _mm256_blendv_ps(v_zero, v_neg_one, _mm256_cmp_ps(dz, v_zero, _CMP_LT_OQ)),
                v_one, _mm256_cmp_ps(dz, v_zero, _CMP_GT_OQ)
            );

            __m256 ax   = clamp_v(_mm256_add_ps(ax_old, _mm256_mul_ps(sx, v_astep)));
            __m256 az   = clamp_v(_mm256_add_ps(az_old, _mm256_mul_ps(sz, v_astep)));
            __m256 aval = aval_old;

            if (do_interact) {
                const __m256 hit_f = _mm256_and_ps(alive_f, _mm256_cmp_ps(dist_sq, v_irange, _CMP_LE_OQ));
                const __m256 new_aval = _mm256_sub_ps(aval, v_idelta);
                aval  = _mm256_blendv_ps(aval, new_aval, hit_f);
                a_out = _mm256_add_ps(a_out, _mm256_and_ps(hit_f, v_idelta));
                const __m256i killed_i = _mm256_and_si256(
                    _mm256_castps_si256(hit_f),
                    _mm256_castps_si256(_mm256_cmp_ps(new_aval, v_zero, _CMP_LE_OQ))
                );
                clr = _mm256_add_epi32(clr, _mm256_and_si256(killed_i, vi_one));
                if (!(a == 0 && cfg.slot0_kinematic != 0u)) {
                    const __m256 kb_x = clamp_v(_mm256_sub_ps(ax, _mm256_mul_ps(sx, v_imp)));
                    const __m256 kb_z = clamp_v(_mm256_sub_ps(az, _mm256_mul_ps(sz, v_imp)));
                    ax = _mm256_blendv_ps(ax, kb_x, hit_f);
                    az = _mm256_blendv_ps(az, kb_z, hit_f);
                }
            }

            const __m256 still_alive_f = _mm256_and_ps(alive_f, _mm256_cmp_ps(aval, v_zero, _CMP_GT_OQ));
            const __m256i cd_pos_i = _mm256_cmpgt_epi32(acd_old, vi_zero);
            const __m256 cd_zero_f = _mm256_castsi256_ps(_mm256_andnot_si256(cd_pos_i, _mm256_cmpeq_epi32(vi_zero, vi_zero)));
            const __m256 in_reach_f = _mm256_and_ps(still_alive_f, _mm256_cmp_ps(dist_sq, v_areach, _CMP_LE_OQ));
            const __m256 trigger_f = _mm256_and_ps(cd_zero_f, in_reach_f);
            const __m256 apply_f   = _mm256_and_ps(trigger_f, pcd_zero_f);

            pval = _mm256_sub_ps(pval, _mm256_and_ps(apply_f, v_adelta));
            a_in = _mm256_add_ps(a_in, _mm256_and_ps(apply_f, v_adelta));

            const __m256i acd_dec = _mm256_sub_epi32(acd_old, _mm256_and_si256(cd_pos_i, vi_one));
            const __m256i trig_i  = _mm256_castps_si256(trigger_f);
            const __m256i acd_new = _mm256_or_si256(_mm256_and_si256(trig_i, vi_six),
                                                    _mm256_andnot_si256(trig_i, acd_dec));

            alive_agents = _mm256_add_epi32(alive_agents,
                                            _mm256_and_si256(_mm256_castps_si256(still_alive_f), vi_one));

            _mm256_store_ps(&batch.agent_x[a][base],   _mm256_blendv_ps(ax_old, ax, alive_f));
            _mm256_store_ps(&batch.agent_z[a][base],   _mm256_blendv_ps(az_old, az, alive_f));
            _mm256_store_ps(&batch.agent_val[a][base], _mm256_blendv_ps(aval_old, aval, alive_f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(&batch.agent_cd[a][base]),
                               _mm256_or_si256(_mm256_and_si256(alive_i, acd_new),
                                               _mm256_andnot_si256(alive_i, acd_old)));
        }

        _mm256_store_ps(&batch.primary_x[base],   _mm256_blendv_ps(px_old, px, act_f));
        _mm256_store_ps(&batch.primary_z[base],   _mm256_blendv_ps(pz_old, pz, act_f));
        _mm256_store_ps(&batch.primary_val[base], _mm256_blendv_ps(pval_old, pval, act_f));
        _mm256_store_ps(&batch.accum_out[base],   _mm256_blendv_ps(out_old, a_out, act_f));
        _mm256_store_ps(&batch.accum_in[base],    _mm256_blendv_ps(in_old, a_in, act_f));

        _mm256_store_si256(reinterpret_cast<__m256i*>(&batch.primary_cooldown[base]),
                           _mm256_or_si256(_mm256_and_si256(act_i, pcd), _mm256_andnot_si256(act_i, pcd_old)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&batch.cleared[base]),
                           _mm256_or_si256(_mm256_and_si256(act_i, clr), _mm256_andnot_si256(act_i, clr_old)));

        const __m256i ticks_old = _mm256_load_si256(reinterpret_cast<const __m256i*>(&batch.lane_tick[base]));
        const __m256i ticks_new = _mm256_add_epi32(ticks_old, _mm256_and_si256(act_i, vi_one));
        _mm256_store_si256(reinterpret_cast<__m256i*>(&batch.lane_tick[base]), ticks_new);

        const __m256i p_done_i   = _mm256_castps_si256(_mm256_cmp_ps(pval, v_zero, _CMP_LE_OQ));
        const __m256i a_done_i   = _mm256_cmpeq_epi32(alive_agents, vi_zero);
        const __m256i finished_i = _mm256_or_si256(p_done_i, a_done_i);
        const __m256i next_act_i = _mm256_andnot_si256(finished_i, act_i);
        _mm256_store_si256(reinterpret_cast<__m256i*>(&batch.active[base]), next_act_i);
    }
#endif
}

void step_batch_neon(LaneBatch256& batch, core::u32 global_tick, StepStats* stats) noexcept {
#if !(defined(__aarch64__) || defined(_M_ARM64))
    step_batch_scalar(batch, global_tick, stats);
#else
    const SimLaneConfig& cfg  = batch.cfg;
    const float32x4_t v_zero    = vdupq_n_f32(0.0f);
    const float32x4_t v_one     = vdupq_n_f32(1.0f);
    const float32x4_t v_neg_one = vdupq_n_f32(-1.0f);
    const float32x4_t v_bound   = vdupq_n_f32(cfg.bound_half);
    const float32x4_t v_nbound  = vdupq_n_f32(-cfg.bound_half);
    const bool do_interact      = ((global_tick & 3u) == 0u);
    const bool do_dash          = ((global_tick & 7u) == 4u);
    const float32x4_t v_pstep   = vdupq_n_f32(cfg.primary_speed * cfg.dt * (do_dash ? 2.0f : 1.0f));
    const float32x4_t v_astep   = vdupq_n_f32(cfg.agent_speed * cfg.dt);
    const float32x4_t v_irange  = vdupq_n_f32(cfg.interact_range_sq);
    const float32x4_t v_idelta  = vdupq_n_f32(cfg.interact_delta);
    const float32x4_t v_imp     = vdupq_n_f32(cfg.impulse_dist);
    const float32x4_t v_areach  = vdupq_n_f32(cfg.agent_reach_sq);
    const float32x4_t v_adelta  = vdupq_n_f32(cfg.agent_delta);

    const uint32x4_t vu_zero = vdupq_n_u32(0u);
    const uint32x4_t vu_one  = vdupq_n_u32(1u);
    const uint32x4_t vu_two  = vdupq_n_u32(2u);
    const int32x4_t  vs_zero = vdupq_n_s32(0);
    const int32x4_t  vs_three = vdupq_n_s32(3);
    const int32x4_t  vs_six   = vdupq_n_s32(6);

    auto clamp_v = [&](float32x4_t v) noexcept -> float32x4_t {
        v = vbslq_f32(vcltq_f32(v, v_nbound), v_nbound, v);
        v = vbslq_f32(vcgtq_f32(v, v_bound),  v_bound,  v);
        return v;
    };

    auto step_half = [&](core::usize off, uint32x4_t act_u, uint32x4_t act_m) noexcept {
        const uint32x4_t rng_old = vld1q_u32(&batch.rng_state[off]);
        uint32x4_t rng = veorq_u32(rng_old, vshlq_n_u32(rng_old, 13));
        rng = veorq_u32(rng, vshrq_n_u32(rng, 17));
        rng = veorq_u32(rng, vshlq_n_u32(rng, 5));
        vst1q_u32(&batch.rng_state[off], vbslq_u32(act_m, rng, rng_old));

        const uint32x4_t bit0_m = vceqq_u32(vandq_u32(rng, vu_one), vu_one);
        const uint32x4_t bit1_m = vceqq_u32(vandq_u32(rng, vu_two), vu_two);
        const float32x4_t dir_x = vbslq_f32(bit0_m, v_one, v_neg_one);
        const float32x4_t dir_z = vbslq_f32(bit1_m, v_one, v_neg_one);

        const float32x4_t px_old   = vld1q_f32(&batch.primary_x[off]);
        const float32x4_t pz_old   = vld1q_f32(&batch.primary_z[off]);
        const float32x4_t pval_old = vld1q_f32(&batch.primary_val[off]);
        const float32x4_t out_old  = vld1q_f32(&batch.accum_out[off]);
        const float32x4_t in_old   = vld1q_f32(&batch.accum_in[off]);
        const int32x4_t   pcd_old  = vld1q_s32(&batch.primary_cooldown[off]);
        const uint32x4_t  clr_old  = vld1q_u32(&batch.cleared[off]);

        const float32x4_t px = clamp_v(vaddq_f32(px_old, vmulq_f32(dir_x, v_pstep)));
        const float32x4_t pz = clamp_v(vaddq_f32(pz_old, vmulq_f32(dir_z, v_pstep)));

        int32x4_t pcd = vsubq_s32(pcd_old, vreinterpretq_s32_u32(vandq_u32(vcgtq_s32(pcd_old, vs_zero), vu_one)));
        if (do_dash) pcd = vs_three;

        float32x4_t pval = pval_old;
        float32x4_t a_out = out_old;
        float32x4_t a_in  = in_old;
        uint32x4_t  clr   = clr_old;
        uint32x4_t  alive_agents = vu_zero;

        const uint32x4_t pcd_zero_m = vceqq_s32(pcd, vs_zero);

        for (core::usize a = 0; a < kBatchAgents; ++a) {
            const float32x4_t aval_old = vld1q_f32(&batch.agent_val[a][off]);
            const uint32x4_t  alive_m  = vandq_u32(act_m, vcgtq_f32(aval_old, v_zero));

            const float32x4_t ax_old  = vld1q_f32(&batch.agent_x[a][off]);
            const float32x4_t az_old  = vld1q_f32(&batch.agent_z[a][off]);
            const int32x4_t   acd_old = vld1q_s32(&batch.agent_cd[a][off]);

            const float32x4_t dx      = vsubq_f32(px, ax_old);
            const float32x4_t dz      = vsubq_f32(pz, az_old);
            const float32x4_t dist_sq = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dz, dz));

            const float32x4_t sx = vbslq_f32(
                vcgtq_f32(dx, v_zero), v_one,
                vbslq_f32(vcltq_f32(dx, v_zero), v_neg_one, v_zero)
            );
            const float32x4_t sz = vbslq_f32(
                vcgtq_f32(dz, v_zero), v_one,
                vbslq_f32(vcltq_f32(dz, v_zero), v_neg_one, v_zero)
            );

            float32x4_t ax   = clamp_v(vaddq_f32(ax_old, vmulq_f32(sx, v_astep)));
            float32x4_t az   = clamp_v(vaddq_f32(az_old, vmulq_f32(sz, v_astep)));
            float32x4_t aval = aval_old;

            if (do_interact) {
                const uint32x4_t  hit_m    = vandq_u32(alive_m, vcleq_f32(dist_sq, v_irange));
                const float32x4_t new_aval = vsubq_f32(aval, v_idelta);
                aval  = vbslq_f32(hit_m, new_aval, aval);
                a_out = vaddq_f32(a_out, vbslq_f32(hit_m, v_idelta, v_zero));
                const uint32x4_t killed_m = vandq_u32(hit_m, vcleq_f32(new_aval, v_zero));
                clr = vaddq_u32(clr, vandq_u32(killed_m, vu_one));
                if (!(a == 0 && cfg.slot0_kinematic != 0u)) {
                    const float32x4_t kb_x = clamp_v(vsubq_f32(ax, vmulq_f32(sx, v_imp)));
                    const float32x4_t kb_z = clamp_v(vsubq_f32(az, vmulq_f32(sz, v_imp)));
                    ax = vbslq_f32(hit_m, kb_x, ax);
                    az = vbslq_f32(hit_m, kb_z, az);
                }
            }

            const uint32x4_t still_alive_m = vandq_u32(alive_m, vcgtq_f32(aval, v_zero));
            const uint32x4_t cd_pos_m      = vcgtq_s32(acd_old, vs_zero);
            const uint32x4_t cd_zero_m     = vmvnq_u32(cd_pos_m);
            const uint32x4_t in_reach_m    = vandq_u32(still_alive_m, vcleq_f32(dist_sq, v_areach));
            const uint32x4_t trigger_m     = vandq_u32(cd_zero_m, in_reach_m);
            const uint32x4_t apply_m       = vandq_u32(trigger_m, pcd_zero_m);

            pval = vsubq_f32(pval, vbslq_f32(apply_m, v_adelta, v_zero));
            a_in = vaddq_f32(a_in, vbslq_f32(apply_m, v_adelta, v_zero));

            const int32x4_t acd_dec = vsubq_s32(acd_old, vreinterpretq_s32_u32(vandq_u32(cd_pos_m, vu_one)));
            const int32x4_t acd_new = vbslq_s32(trigger_m, vs_six, acd_dec);

            alive_agents = vaddq_u32(alive_agents, vandq_u32(still_alive_m, vu_one));

            vst1q_f32(&batch.agent_x[a][off],   vbslq_f32(alive_m, ax, ax_old));
            vst1q_f32(&batch.agent_z[a][off],   vbslq_f32(alive_m, az, az_old));
            vst1q_f32(&batch.agent_val[a][off], vbslq_f32(alive_m, aval, aval_old));
            vst1q_s32(&batch.agent_cd[a][off],  vbslq_s32(alive_m, acd_new, acd_old));
        }

        vst1q_f32(&batch.primary_x[off],   vbslq_f32(act_m, px, px_old));
        vst1q_f32(&batch.primary_z[off],   vbslq_f32(act_m, pz, pz_old));
        vst1q_f32(&batch.primary_val[off], vbslq_f32(act_m, pval, pval_old));
        vst1q_f32(&batch.accum_out[off],   vbslq_f32(act_m, a_out, out_old));
        vst1q_f32(&batch.accum_in[off],    vbslq_f32(act_m, a_in, in_old));

        vst1q_s32(&batch.primary_cooldown[off], vbslq_s32(act_m, pcd, pcd_old));
        vst1q_u32(&batch.cleared[off],          vbslq_u32(act_m, clr, clr_old));

        const uint32x4_t ticks_old = vld1q_u32(&batch.lane_tick[off]);
        const uint32x4_t ticks_new = vaddq_u32(ticks_old, vandq_u32(act_m, vu_one));
        vst1q_u32(&batch.lane_tick[off], ticks_new);

        const uint32x4_t p_done_m   = vcleq_f32(pval, v_zero);
        const uint32x4_t a_done_m   = vceqq_u32(alive_agents, vu_zero);
        const uint32x4_t finished_m = vorrq_u32(p_done_m, a_done_m);
        const uint32x4_t next_act_u = vbicq_u32(act_u, finished_m);
        vst1q_u32(&batch.active[off], next_act_u);
    };

    for (core::usize blk = 0; blk < kBatchBlocks; ++blk) {
        const core::usize base = blk * kSimdWidth;
        const uint32x4_t act0  = vld1q_u32(&batch.active[base + 0]);
        const uint32x4_t act1  = vld1q_u32(&batch.active[base + 4]);
        if (vmaxvq_u32(vorrq_u32(act0, act1)) == 0u) {
            if (stats) ++stats->blocks_skipped;
            continue;
        }
        const uint32x4_t m0 = vtstq_u32(act0, act0);
        const uint32x4_t m1 = vtstq_u32(act1, act1);
        if (stats) {
            ++stats->blocks_evaluated;
            const core::u32 cnt = vaddvq_u32(vandq_u32(m0, vu_one)) + vaddvq_u32(vandq_u32(m1, vu_one));
            stats->active_lane_ticks += static_cast<core::u64>(cnt);
        }
        step_half(base + 0, act0, m0);
        step_half(base + 4, act1, m1);
    }
#endif
}

void step_batch_simd(LaneBatch256& batch, core::u32 global_tick, StepStats* stats) noexcept {
#if defined(__AVX2__)
    step_batch_avx2(batch, global_tick, stats);
#elif defined(__aarch64__) || defined(_M_ARM64)
    step_batch_neon(batch, global_tick, stats);
#else
    step_batch_scalar(batch, global_tick, stats);
#endif
}

core::u64 hash_batch_256(const LaneBatch256& batch) noexcept {
    // Explicit LE serialization excluding _tail_pad so padding bytes can never affect hashes.
    std::vector<core::u8> buf;
    buf.reserve(sizeof(LaneBatch256));
    core::LeWriter w(buf);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.primary_x[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.primary_z[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.primary_val[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_i32(batch.primary_cooldown[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_u32(batch.active[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_u32(batch.rng_state[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_u32(batch.lane_tick[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_u32(batch.cleared[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.accum_out[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.accum_in[i]);
    for (core::usize i = 0; i < kBatchLanes; ++i) w.write_u32(batch.invariant_viol[i]);
    for (core::usize a = 0; a < kBatchAgents; ++a) {
        for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.agent_x[a][i]);
        for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.agent_z[a][i]);
        for (core::usize i = 0; i < kBatchLanes; ++i) w.write_f32(batch.agent_val[a][i]);
        for (core::usize i = 0; i < kBatchLanes; ++i) w.write_i32(batch.agent_cd[a][i]);
    }
    w.write_f32(batch.cfg.dt);
    w.write_f32(batch.cfg.bound_half);
    w.write_f32(batch.cfg.primary_speed);
    w.write_f32(batch.cfg.interact_range_sq);
    w.write_f32(batch.cfg.interact_delta);
    w.write_f32(batch.cfg.impulse_dist);
    w.write_f32(batch.cfg.agent_speed);
    w.write_f32(batch.cfg.agent_reach_sq);
    w.write_f32(batch.cfg.agent_delta);
    w.write_u32(batch.cfg.slot0_kinematic);
    return core::xxh3_64(buf.data(), buf.size(), 0x256BEEF123456789ULL);
}

bool run_multi_batch_mt_checked(LaneBatch256* batches, core::usize num_batches,
                                core::u32 num_ticks, core::u32 num_threads,
                                MultiBatchResult& out_res,
                                bool use_avx2) noexcept {
    out_res = MultiBatchResult{};
    if (num_batches > 0u && batches == nullptr) return false;
    if (num_batches == 0u || num_ticks == 0u) return true;
    if (num_threads == 0) num_threads = 1;
    if (num_threads > num_batches) num_threads = static_cast<core::u32>(num_batches);

    std::vector<StepStats> per_batch_stats(num_batches);

    auto run_one = [&](core::u32 /*wid*/, core::usize b) noexcept {
        StepStats st{};
        for (core::u32 t = 0; t < num_ticks; ++t) {
            if (use_avx2) step_batch_simd(batches[b], t, &st);
            else step_batch_scalar(batches[b], t, &st);
        }
        per_batch_stats[b] = st;
    };

    if (num_threads == 1) {
        for (core::usize b = 0; b < num_batches; ++b) {
            run_one(0u, b);
        }
    } else {
        auto& pool = core::shared_deterministic_pool(num_threads);
        pool.parallel_for_fast(num_batches, num_threads, run_one);
    }

    core::u64 h_xxh3  = 0x9E3779B97F4A7C15ULL;
    core::u64 h_fnv1a = core::kFnv1aOffsetBasis;
    for (core::usize b = 0; b < num_batches; ++b) {
        const core::u64 bh = hash_batch_256(batches[b]);
        core::u8 bh_le[8];
        for (int i = 0; i < 8; ++i) bh_le[i] = static_cast<core::u8>((bh >> (i * 8)) & 0xFFu);
        h_xxh3  = core::xxh3_64(bh_le, sizeof(bh_le), h_xxh3);
        h_fnv1a = core::fnv1a64(bh_le, sizeof(bh_le), h_fnv1a);
        out_res.blocks_evaluated  += per_batch_stats[b].blocks_evaluated;
        out_res.blocks_skipped    += per_batch_stats[b].blocks_skipped;
        out_res.active_lane_ticks += per_batch_stats[b].active_lane_ticks;
        for (core::usize w = 0; w < kBatchLanes; ++w) {
            out_res.total_invariant_viol += batches[b].invariant_viol[w];
        }
    }
    out_res.aggregate_xxh3_hash  = h_xxh3;
    out_res.aggregate_fnv1a_hash = h_fnv1a;
    return true;
}

MultiBatchResult run_multi_batch_mt(LaneBatch256* batches, core::usize num_batches,
                                    core::u32 num_ticks, core::u32 num_threads,
                                    bool use_avx2) noexcept {
    MultiBatchResult res{};
    (void)run_multi_batch_mt_checked(batches, num_batches, num_ticks, num_threads, res, use_avx2);
    return res;
}

} // namespace ae::sim
