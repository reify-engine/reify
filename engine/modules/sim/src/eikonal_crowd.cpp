// engine/modules/sim/src/eikonal_crowd.cpp
// Deterministic tile-parallel Fast-Sweeping Eikonal solver & 100k-agent anisotropic surround crowd.

#include "ae/sim/eikonal_crowd.hpp"

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/thread_pool.hpp"

#include <algorithm>
#include <cstdlib>

namespace ae::sim::crowd {

namespace {

inline constexpr core::f32 kUnreachableThreshold = 0.5e9f;
inline constexpr core::f32 kMinPositiveCost      = 0.05f;
inline constexpr core::f32 kTan22_5              = 0.41421356f;
inline constexpr core::u32 kCrowdSnapshotMagic   = 0x53434541u; // "AECS"
inline constexpr core::u32 kCrowdSnapshotVersion = 1u;

[[nodiscard]] inline constexpr core::f32 minf(core::f32 a, core::f32 b) noexcept {
    return (a < b) ? a : b;
}

[[nodiscard]] inline constexpr core::f32 maxf(core::f32 a, core::f32 b) noexcept {
    return (a > b) ? a : b;
}

[[nodiscard]] inline constexpr core::f32 absf(core::f32 v) noexcept {
    return (v < 0.0f) ? -v : v;
}

[[nodiscard]] inline constexpr core::f32 clampf(core::f32 v, core::f32 lo, core::f32 hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

[[nodiscard]] inline CrowdConfig sanitize_config(const CrowdConfig& raw) noexcept {
    const CrowdConfig def{};
    CrowdConfig out = raw;
    auto san_pos = [](core::f32 v, core::f32 fallback, core::f32 lo, core::f32 hi) noexcept -> core::f32 {
        if (!core::is_finite_f32(v) || v < lo) return fallback;
        return clampf(v, lo, hi);
    };
    auto san_nn = [](core::f32 v, core::f32 fallback, core::f32 hi) noexcept -> core::f32 {
        if (!core::is_finite_f32(v) || v < 0.0f) return fallback;
        return clampf(v, 0.0f, hi);
    };
    out.dt                        = san_pos(raw.dt, def.dt, 1.0e-5f, 1.0f);
    out.max_speed                 = san_nn(raw.max_speed, def.max_speed, 1000.0f);
    out.max_pack_density          = san_pos(raw.max_pack_density, def.max_pack_density, 0.25f, 10000.0f);
    out.density_cost_weight       = san_nn(raw.density_cost_weight, def.density_cost_weight, 1000.0f);
    out.sector_cost_weight        = san_nn(raw.sector_cost_weight, def.sector_cost_weight, 1000.0f);
    out.longitudinal_stiffness    = san_nn(raw.longitudinal_stiffness, def.longitudinal_stiffness, 1000.0f);
    out.transverse_stiffness      = san_nn(raw.transverse_stiffness, def.transverse_stiffness, 1000.0f);
    out.surround_tangential_gain  = san_nn(raw.surround_tangential_gain, def.surround_tangential_gain, 1000.0f);
    out.surround_radius           = san_pos(raw.surround_radius, def.surround_radius, 1.0f, 100000.0f);
    out.arrival_radius            = san_pos(raw.arrival_radius, def.arrival_radius, 0.25f, 100000.0f);
    out.cohesion_gain             = san_nn(raw.cohesion_gain, def.cohesion_gain, 1000.0f);
    out.alignment_gain            = san_nn(raw.alignment_gain, def.alignment_gain, 1000.0f);
    out.impassable_cost_threshold = san_pos(raw.impassable_cost_threshold, def.impassable_cost_threshold, 1.0f, 1.0e8f);
    out.eikonal_sweeps            = std::clamp<core::u32>(raw.eikonal_sweeps, 1u, 64u);
    out.replan_interval_ticks     = raw.replan_interval_ticks;
    out.enable_surround           = (raw.enable_surround != 0u) ? 1u : 0u;
    return out;
}

[[nodiscard]] inline core::f32 sanitize_coord(core::f32 v, core::f32 hi) noexcept {
    if (!core::is_finite_f32(v)) return 0.0f;
    return core::canonical_zero(clampf(v, 0.0f, hi));
}

[[nodiscard]] inline core::f32 sanitize_vel(core::f32 v) noexcept {
    if (!core::is_finite_f32(v)) return 0.0f;
    return core::canonical_zero(clampf(v, -1000.0f, 1000.0f));
}

[[nodiscard]] inline core::u32 coord_to_cell(core::f32 v, core::u32 dim) noexcept {
    if (dim <= 1u || !core::is_finite_f32(v) || v <= 0.0f) return 0u;
    const core::f32 max_c = static_cast<core::f32>(dim - 1u);
    if (v >= max_c) return dim - 1u;
    return static_cast<core::u32>(v);
}

inline void write_le_u32(core::u8* dst, core::u32 v) noexcept {
    dst[0] = static_cast<core::u8>(v & 0xFFu);
    dst[1] = static_cast<core::u8>((v >> 8) & 0xFFu);
    dst[2] = static_cast<core::u8>((v >> 16) & 0xFFu);
    dst[3] = static_cast<core::u8>((v >> 24) & 0xFFu);
}

inline void write_le_u64(core::u8* dst, core::u64 v) noexcept {
    for (int b = 0; b < 8; ++b) {
        dst[b] = static_cast<core::u8>((v >> (b * 8)) & 0xFFu);
    }
}

[[nodiscard]] core::u64 hash_f32_array_le(const std::vector<core::f32>& arr, core::u64 seed) noexcept {
    constexpr core::usize kChunkElems = 256u;
    core::u8 buf[kChunkElems * 4u];
    core::u64 acc = seed;
    const core::usize n = arr.size();
    core::usize pos = 0u;
    while (pos < n) {
        const core::usize cnt = std::min<core::usize>(kChunkElems, n - pos);
        for (core::usize k = 0u; k < cnt; ++k) {
            const core::f32 v = core::canonical_zero(arr[pos + k]);
            write_le_u32(buf + k * 4u, core::f32_to_bits(v));
        }
        acc = core::xxh3_64(buf, cnt * 4u, acc);
        pos += cnt;
    }
    return acc;
}

[[nodiscard]] core::u64 hash_u32_array_le(const std::vector<core::u32>& arr, core::u64 seed) noexcept {
    constexpr core::usize kChunkElems = 256u;
    core::u8 buf[kChunkElems * 4u];
    core::u64 acc = seed;
    const core::usize n = arr.size();
    core::usize pos = 0u;
    while (pos < n) {
        const core::usize cnt = std::min<core::usize>(kChunkElems, n - pos);
        for (core::usize k = 0u; k < cnt; ++k) {
            write_le_u32(buf + k * 4u, arr[pos + k]);
        }
        acc = core::xxh3_64(buf, cnt * 4u, acc);
        pos += cnt;
    }
    return acc;
}

} // namespace

core::u32 EikonalCrowdWorld::classify_octant(core::f32 dx, core::f32 dy) noexcept {
    if (!core::is_finite_f32(dx) || !core::is_finite_f32(dy)) return 0u;
    const core::f32 adx = absf(dx);
    const core::f32 ady = absf(dy);
    if (ady <= adx * kTan22_5) {
        return (dx >= 0.0f) ? 0u : 4u; // East (0) or West (4)
    }
    if (adx <= ady * kTan22_5) {
        return (dy >= 0.0f) ? 2u : 6u; // North (2) or South (6)
    }
    if (dx >= 0.0f) {
        return (dy >= 0.0f) ? 1u : 7u; // NE (1) or SE (7)
    }
    return (dy >= 0.0f) ? 3u : 5u; // NW (3) or SW (5)
}

void EikonalCrowdWorld::init(core::u32 grid_width,
                             core::u32 grid_height,
                             core::usize agent_count,
                             const CrowdConfig& cfg) {
    width_       = grid_width;
    height_      = grid_height;
    tick_        = 0u;
    field_dirty_ = true;
    cfg_         = sanitize_config(cfg);
    targets_.clear();
    target_sector_counts_.clear();
    target_sector_excess_.clear();

    const core::usize cells = static_cast<core::usize>(width_) * static_cast<core::usize>(height_);
    base_cost_.assign(cells, 1.0f);
    effective_cost_.assign(cells, 1.0f);
    phi_.assign(cells, kUnreachablePhi);
    cell_reachable_.assign(cells, 0u);
    grad_x_.assign(cells, 0.0f);
    grad_y_.assign(cells, 0.0f);
    cell_count_.assign(cells, 0u);
    vel_bar_x_.assign(cells, 0.0f);
    vel_bar_y_.assign(cells, 0.0f);
    press_x_.assign(cells, 0.0f);
    press_y_.assign(cells, 0.0f);

    const core::usize chunk_total = static_cast<core::usize>(kFixedChunks) * cells;
    chunk_count_.assign(chunk_total, 0u);
    chunk_mom_x_q16_.assign(chunk_total, 0);
    chunk_mom_y_q16_.assign(chunk_total, 0);

    sector_counts_.fill(0u);
    sector_excess_.fill(0.0f);

    resize_agents(agent_count);
}

void EikonalCrowdWorld::set_config(const CrowdConfig& cfg) noexcept {
    cfg_         = sanitize_config(cfg);
    field_dirty_ = true;
}

void EikonalCrowdWorld::clear() noexcept {
    width_       = 0u;
    height_      = 0u;
    tick_        = 0u;
    field_dirty_ = true;
    targets_.clear();
    target_sector_counts_.clear();
    target_sector_excess_.clear();
    base_cost_.clear();
    effective_cost_.clear();
    phi_.clear();
    cell_reachable_.clear();
    grad_x_.clear();
    grad_y_.clear();
    cell_count_.clear();
    vel_bar_x_.clear();
    vel_bar_y_.clear();
    press_x_.clear();
    press_y_.clear();
    chunk_count_.clear();
    chunk_mom_x_q16_.clear();
    chunk_mom_y_q16_.clear();
    sector_counts_.fill(0u);
    sector_excess_.fill(0.0f);
    px_.clear();
    py_.clear();
    vx_.clear();
    vy_.clear();
    cohesion_.clear();
    flags_.clear();
}

void EikonalCrowdWorld::fill_base_cost(core::f32 cost) noexcept {
    const core::f32 c = core::is_finite_f32(cost) ? maxf(cost, kMinPositiveCost) : kDefaultImpassableCost;
    std::fill(base_cost_.begin(), base_cost_.end(), c);
    field_dirty_ = true;
}

void EikonalCrowdWorld::set_cell_cost(core::u32 x, core::u32 y, core::f32 cost) noexcept {
    if (x >= width_ || y >= height_) return;
    const core::f32 c = core::is_finite_f32(cost) ? maxf(cost, kMinPositiveCost) : kDefaultImpassableCost;
    base_cost_[static_cast<core::usize>(y) * width_ + x] = c;
    field_dirty_ = true;
}

void EikonalCrowdWorld::set_obstacle_rect(core::u32 x0, core::u32 y0, core::u32 x1, core::u32 y1,
                                          core::f32 cost) noexcept {
    if (width_ == 0u || height_ == 0u) return;
    const core::u32 ax = std::min<core::u32>(x0, x1);
    const core::u32 bx = std::min<core::u32>(std::max<core::u32>(x0, x1), width_ - 1u);
    const core::u32 ay = std::min<core::u32>(y0, y1);
    const core::u32 by = std::min<core::u32>(std::max<core::u32>(y0, y1), height_ - 1u);
    if (ax >= width_ || ay >= height_) return;

    const core::f32 c = core::is_finite_f32(cost) ? maxf(cost, kMinPositiveCost) : kDefaultImpassableCost;
    for (core::u32 y = ay; y <= by; ++y) {
        const core::usize row = static_cast<core::usize>(y) * width_;
        for (core::u32 x = ax; x <= bx; ++x) {
            base_cost_[row + x] = c;
        }
    }
    field_dirty_ = true;
}

core::f32 EikonalCrowdWorld::cell_cost(core::u32 x, core::u32 y) const noexcept {
    if (x >= width_ || y >= height_) return kDefaultImpassableCost;
    return base_cost_[static_cast<core::usize>(y) * width_ + x];
}

bool EikonalCrowdWorld::cell_reachable(core::u32 x, core::u32 y) const noexcept {
    if (x >= width_ || y >= height_) return false;
    return cell_reachable_[static_cast<core::usize>(y) * width_ + x] != 0u;
}

core::f32 EikonalCrowdWorld::cell_phi(core::u32 x, core::u32 y) const noexcept {
    if (x >= width_ || y >= height_) return kUnreachablePhi;
    return phi_[static_cast<core::usize>(y) * width_ + x];
}

void EikonalCrowdWorld::clear_targets() noexcept {
    targets_.clear();
    target_sector_counts_.clear();
    target_sector_excess_.clear();
    sector_counts_.fill(0u);
    sector_excess_.fill(0.0f);
    field_dirty_ = true;
}

void EikonalCrowdWorld::add_target(core::u32 cell_x, core::u32 cell_y, core::f32 weight) {
    if (cell_x >= width_ || cell_y >= height_) return;
    const core::f32 w = (core::is_finite_f32(weight) && weight > 0.0f) ? clampf(weight, 1.0e-3f, 1.0e4f) : 1.0f;
    targets_.push_back(CrowdTarget{cell_x, cell_y, w, 0u});
    target_sector_counts_.emplace_back();
    target_sector_counts_.back().fill(0u);
    target_sector_excess_.emplace_back();
    target_sector_excess_.back().fill(0.0f);
    field_dirty_ = true;
}

void EikonalCrowdWorld::resize_agents(core::usize agent_count) {
    px_.assign(agent_count, 0.0f);
    py_.assign(agent_count, 0.0f);
    vx_.assign(agent_count, 0.0f);
    vy_.assign(agent_count, 0.0f);
    cohesion_.assign(agent_count, 0.85f);
    flags_.assign(agent_count, kAgentFlagNone);
}

void EikonalCrowdWorld::set_agent(core::usize idx, core::f32 x, core::f32 y,
                                  core::f32 vx, core::f32 vy, core::f32 cohesion) noexcept {
    if (idx >= px_.size()) return;
    const core::f32 max_x = (width_ > 0u) ? static_cast<core::f32>(width_ - 1u) : 0.0f;
    const core::f32 max_y = (height_ > 0u) ? static_cast<core::f32>(height_ - 1u) : 0.0f;
    px_[idx]       = sanitize_coord(x, max_x);
    py_[idx]       = sanitize_coord(y, max_y);
    vx_[idx]       = sanitize_vel(vx);
    vy_[idx]       = sanitize_vel(vy);
    cohesion_[idx] = core::is_finite_f32(cohesion) ? clampf(cohesion, 0.05f, 1.0f) : 0.85f;
    flags_[idx]    = kAgentFlagNone;
}

void EikonalCrowdWorld::spawn_agents_rect(core::usize begin_idx, core::usize count,
                                          core::f32 x_min, core::f32 x_max,
                                          core::f32 y_min, core::f32 y_max,
                                          core::u64 seed) noexcept {
    if (width_ == 0u || height_ == 0u || begin_idx >= px_.size() || count == 0u) return;
    const core::f32 max_x = static_cast<core::f32>(width_ - 1u);
    const core::f32 max_y = static_cast<core::f32>(height_ - 1u);
    const core::f32 lo_x  = sanitize_coord(minf(x_min, x_max), max_x);
    const core::f32 hi_x  = sanitize_coord(maxf(x_min, x_max), max_x);
    const core::f32 lo_y  = sanitize_coord(minf(y_min, y_max), max_y);
    const core::f32 hi_y  = sanitize_coord(maxf(y_min, y_max), max_y);
    const core::f32 span_x = hi_x - lo_x;
    const core::f32 span_y = hi_y - lo_y;

    core::u64 s = (seed == 0u) ? 0x9E3779B97F4A7C15ULL : seed;
    auto next_f01 = [&s]() noexcept -> core::f32 {
        s += 0x9E3779B97F4A7C15ULL;
        core::u64 z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return static_cast<core::f32>(z & 0x00FFFFFFULL) * (1.0f / 16777216.0f);
    };

    const core::usize end_idx = std::min<core::usize>(px_.size(), begin_idx + count);
    for (core::usize i = begin_idx; i < end_idx; ++i) {
        px_[i]       = sanitize_coord(lo_x + next_f01() * span_x, max_x);
        py_[i]       = sanitize_coord(lo_y + next_f01() * span_y, max_y);
        vx_[i]       = 0.0f;
        vy_[i]       = 0.0f;
        cohesion_[i] = 0.85f;
        flags_[i]    = kAgentFlagNone;
    }
}

core::usize EikonalCrowdWorld::find_nearest_target_idx(core::f32 x, core::f32 y) const noexcept {
    if (targets_.size() <= 1u) return 0u;
    core::usize best = 0u;
    core::f32   best_score = 1.0e30f;
    core::u32   best_cx = 0u;
    core::u32   best_cy = 0u;
    bool        have_best = false;
    for (core::usize t = 0u; t < targets_.size(); ++t) {
        const core::f32 dx = x - (static_cast<core::f32>(targets_[t].cell_x) + 0.5f);
        const core::f32 dy = y - (static_cast<core::f32>(targets_[t].cell_y) + 0.5f);
        const core::f32 w  = (core::is_finite_f32(targets_[t].weight) && targets_[t].weight > 0.0f)
                                 ? targets_[t].weight : 1.0f;
        const core::f32 score = (dx * dx + dy * dy) / (w * w);
        if (!have_best || score < best_score ||
            (score == best_score && (targets_[t].cell_y < best_cy ||
             (targets_[t].cell_y == best_cy && targets_[t].cell_x < best_cx)))) {
            have_best  = true;
            best_score = score;
            best       = t;
            best_cx    = targets_[t].cell_x;
            best_cy    = targets_[t].cell_y;
        }
    }
    return best;
}

void EikonalCrowdWorld::solve_eikonal(core::u32 num_threads) {
    if (width_ == 0u || height_ == 0u) return;
    std::copy(base_cost_.begin(), base_cost_.end(), effective_cost_.begin());
    solve_eikonal_on_effective_cost(num_threads);
    field_dirty_ = false;
}

void EikonalCrowdWorld::solve_eikonal_on_effective_cost(core::u32 num_threads) {
    const core::usize cells = cell_count();
    if (cells == 0u) return;

    std::fill(phi_.begin(), phi_.end(), kUnreachablePhi);

    core::f32 max_weight = 0.0f;
    for (const auto& t : targets_) {
        if (t.cell_x < width_ && t.cell_y < height_) {
            const core::usize idx = static_cast<core::usize>(t.cell_y) * width_ + t.cell_x;
            if (base_cost_[idx] < cfg_.impassable_cost_threshold) {
                const core::f32 w = (core::is_finite_f32(t.weight) && t.weight > 0.0f) ? t.weight : 1.0f;
                if (w > max_weight) max_weight = w;
            }
        }
    }

    const core::f32 weight_penalty_scale = maxf(cfg_.arrival_radius, 4.0f);
    bool any_valid_target = false;
    for (const auto& t : targets_) {
        if (t.cell_x < width_ && t.cell_y < height_) {
            const core::usize idx = static_cast<core::usize>(t.cell_y) * width_ + t.cell_x;
            if (base_cost_[idx] < cfg_.impassable_cost_threshold) {
                const core::f32 w = (core::is_finite_f32(t.weight) && t.weight > 0.0f) ? t.weight : 1.0f;
                const core::f32 init_phi = (max_weight > w)
                    ? minf((max_weight / w - 1.0f) * weight_penalty_scale, cfg_.impassable_cost_threshold * 0.1f)
                    : 0.0f;
                if (init_phi < phi_[idx]) {
                    phi_[idx] = init_phi;
                }
                any_valid_target = true;
            }
        }
    }

    if (!any_valid_target) {
        std::fill(cell_reachable_.begin(), cell_reachable_.end(), 0u);
        std::fill(grad_x_.begin(), grad_x_.end(), 0.0f);
        std::fill(grad_y_.begin(), grad_y_.end(), 0.0f);
        return;
    }

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    const core::u32 w        = width_;
    const core::u32 h        = height_;
    const core::f32 imp_thr  = cfg_.impassable_cost_threshold;
    const core::u32 ntx      = (w + kTileSize - 1u) / kTileSize;
    const core::u32 nty      = (h + kTileSize - 1u) / kTileSize;
    const core::u32 n_diag   = ntx + nty - 1u;
    const core::u32 n_sweeps = std::max<core::u32>(1u, cfg_.eikonal_sweeps);

    auto update_cell = [&](core::u32 x, core::u32 y) noexcept {
        const core::usize c = static_cast<core::usize>(y) * w + x;
        const core::f32   f = effective_cost_[c];
        if (f >= imp_thr || phi_[c] == 0.0f) return;

        const core::f32 px_l = (x > 0u)      ? phi_[c - 1u] : kUnreachablePhi;
        const core::f32 px_r = (x + 1u < w)  ? phi_[c + 1u] : kUnreachablePhi;
        const core::f32 py_d = (y > 0u)      ? phi_[c - w]  : kUnreachablePhi;
        const core::f32 py_u = (y + 1u < h)  ? phi_[c + w]  : kUnreachablePhi;

        const core::f32 a = minf(px_l, px_r);
        const core::f32 b = minf(py_d, py_u);
        if (a >= kUnreachableThreshold && b >= kUnreachableThreshold) return;

        core::f32 u_new = kUnreachablePhi;
        const core::f32 diff = absf(a - b);
        if (diff >= f) {
            u_new = minf(a, b) + f;
        } else {
            const core::f32 disc = maxf(2.0f * f * f - diff * diff, 0.0f);
            u_new = 0.5f * (a + b + core::det_sqrt(disc));
        }
        if (u_new < phi_[c]) {
            phi_[c] = u_new;
        }
    };

    // Anti-diagonal tile-parallel sweep: tiles sharing diagonal index `d` are strictly disjoint
    // and never read each other's cells -> 0-bit identical to sequential sweep for any thread count!
    auto run_directional_sweep = [&](bool rev_x, bool rev_y) {
        for (core::u32 d = 0u; d < n_diag; ++d) {
            const core::u32 r0_min = (d >= nty) ? (d - (nty - 1u)) : 0u;
            const core::u32 r0_max = std::min<core::u32>(d, ntx - 1u);
            const core::u32 wave_n = r0_max - r0_min + 1u;

            auto run_tile_range = [&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
                for (core::usize k = b; k < e; ++k) {
                    const core::u32 rx = r0_min + static_cast<core::u32>(k);
                    const core::u32 ry = d - rx;
                    const core::u32 tx = rev_x ? (ntx - 1u - rx) : rx;
                    const core::u32 ty = rev_y ? (nty - 1u - ry) : ry;

                    const core::u32 x0 = tx * kTileSize;
                    const core::u32 x1 = std::min<core::u32>(w, x0 + kTileSize);
                    const core::u32 y0 = ty * kTileSize;
                    const core::u32 y1 = std::min<core::u32>(h, y0 + kTileSize);

                    if (!rev_y) {
                        for (core::u32 y = y0; y < y1; ++y) {
                            if (!rev_x) {
                                for (core::u32 x = x0; x < x1; ++x) update_cell(x, y);
                            } else {
                                for (core::u32 x = x1; x > x0; --x) update_cell(x - 1u, y);
                            }
                        }
                    } else {
                        for (core::u32 y = y1; y > y0; --y) {
                            const core::u32 yy = y - 1u;
                            if (!rev_x) {
                                for (core::u32 x = x0; x < x1; ++x) update_cell(x, yy);
                            } else {
                                for (core::u32 x = x1; x > x0; --x) update_cell(x - 1u, yy);
                            }
                        }
                    }
                }
            };

            if (!pool || wave_n < 4u) {
                run_tile_range(0u, 0u, wave_n);
            } else {
                const core::u32 wave_threads = std::min<core::u32>(eff_threads, wave_n);
                pool->parallel_for_static_ranges(wave_n, wave_threads, run_tile_range);
            }
        }
    };

    for (core::u32 s = 0u; s < n_sweeps; ++s) {
        run_directional_sweep(false, false); // (+x, +y)
        run_directional_sweep(true,  false); // (-x, +y)
        run_directional_sweep(true,  true);  // (-x, -y)
        run_directional_sweep(false, true);  // (+x, -y)
    }

    // Parallel upwind geodesic gradient computation (strictly ignores unreachable/wall neighbors).
    auto compute_grad_rows = [&](core::u32 /*wid*/, core::usize row_b, core::usize row_e) noexcept {
        for (core::usize yy = row_b; yy < row_e; ++yy) {
            const core::u32   y   = static_cast<core::u32>(yy);
            const core::usize row = yy * w;
            for (core::u32 x = 0u; x < w; ++x) {
                const core::usize c  = row + x;
                const core::f32   pc = phi_[c];
                const bool reach = (base_cost_[c] < imp_thr) && (pc < kUnreachableThreshold);
                cell_reachable_[c] = reach ? 1u : 0u;
                if (!reach || pc == 0.0f) {
                    grad_x_[c] = 0.0f;
                    grad_y_[c] = 0.0f;
                    continue;
                }

                // Upwind derivative along X using only reachable neighbors (prevents wall-phi distortion).
                const core::f32 pl = (x > 0u && base_cost_[c - 1u] < imp_thr && phi_[c - 1u] < kUnreachableThreshold)
                    ? phi_[c - 1u] : pc;
                const core::f32 pr = (x + 1u < w && base_cost_[c + 1u] < imp_thr && phi_[c + 1u] < kUnreachableThreshold)
                    ? phi_[c + 1u] : pc;
                core::f32 gx = 0.0f;
                if (pl < pc && pl <= pr) {
                    gx = pc - pl; // -gx < 0 -> steer left toward smaller phi
                } else if (pr < pc) {
                    gx = pr - pc; // -gx > 0 -> steer right toward smaller phi
                }

                const core::f32 pd = (y > 0u && base_cost_[c - w] < imp_thr && phi_[c - w] < kUnreachableThreshold)
                    ? phi_[c - w] : pc;
                const core::f32 pu = (y + 1u < h && base_cost_[c + w] < imp_thr && phi_[c + w] < kUnreachableThreshold)
                    ? phi_[c + w] : pc;
                core::f32 gy = 0.0f;
                if (pd < pc && pd <= pu) {
                    gy = pc - pd;
                } else if (pu < pc) {
                    gy = pu - pc;
                }

                const core::f32 len2 = gx * gx + gy * gy;
                if (len2 > 1.0e-10f) {
                    const core::f32 inv = 1.0f / core::det_sqrt(len2);
                    grad_x_[c] = core::canonical_zero(-gx * inv);
                    grad_y_[c] = core::canonical_zero(-gy * inv);
                } else {
                    grad_x_[c] = 0.0f;
                    grad_y_[c] = 0.0f;
                }
            }
        }
    };

    if (!pool || h <= 1u) {
        compute_grad_rows(0u, 0u, h);
    } else {
        pool->parallel_for_static_ranges(h, eff_threads, compute_grad_rows);
    }
}

void EikonalCrowdWorld::rebuild_density_histogram(core::u32 num_threads) {
    const core::usize cells = cell_count();
    const core::usize n     = px_.size();
    if (cells == 0u) return;

    if (n == 0u) {
        std::fill(cell_count_.begin(), cell_count_.end(), 0u);
        std::fill(vel_bar_x_.begin(), vel_bar_x_.end(), 0.0f);
        std::fill(vel_bar_y_.begin(), vel_bar_y_.end(), 0.0f);
        return;
    }

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    // Stage 1A: Fixed 16-chunk integer splatting (0 atomicAdd(float), 0 heap allocs).
    auto splat_chunks = [&](core::u32 /*wid*/, core::usize ch_b, core::usize ch_e) noexcept {
        for (core::usize ch = ch_b; ch < ch_e; ++ch) {
            const core::usize base = ch * cells;
            core::u32* cnt_ptr = chunk_count_.data() + base;
            core::i64* mx_ptr  = chunk_mom_x_q16_.data() + base;
            core::i64* my_ptr  = chunk_mom_y_q16_.data() + base;
            std::fill(cnt_ptr, cnt_ptr + cells, 0u);
            std::fill(mx_ptr, mx_ptr + cells, core::i64{0});
            std::fill(my_ptr, my_ptr + cells, core::i64{0});

            const core::usize s = (ch * n) / kFixedChunks;
            const core::usize e = ((ch + 1u) * n) / kFixedChunks;
            for (core::usize i = s; i < e; ++i) {
                const core::u32 cx = coord_to_cell(px_[i], width_);
                const core::u32 cy = coord_to_cell(py_[i], height_);
                const core::usize c = static_cast<core::usize>(cy) * width_ + cx;
                cnt_ptr[c] += 1u;
                const core::i64 vxq = static_cast<core::i64>(sanitize_vel(vx_[i]) * 65536.0f);
                const core::i64 vyq = static_cast<core::i64>(sanitize_vel(vy_[i]) * 65536.0f);
                mx_ptr[c] += vxq;
                my_ptr[c] += vyq;
            }
        }
    };

    if (!pool) {
        splat_chunks(0u, 0u, kFixedChunks);
    } else {
        pool->parallel_for_static_ranges(kFixedChunks, eff_threads, splat_chunks);
    }

    // Stage 1B: Fixed ascending chunk reduction (0..15) per cell -> 1T == 8T == 16T 0-bit exact!
    auto reduce_cells = [&](core::u32 /*wid*/, core::usize cb, core::usize ce) noexcept {
        for (core::usize c = cb; c < ce; ++c) {
            core::u32 sum_cnt = 0u;
            core::i64 sum_mx  = 0;
            core::i64 sum_my  = 0;
            for (core::u32 ch = 0u; ch < kFixedChunks; ++ch) {
                const core::usize off = static_cast<core::usize>(ch) * cells + c;
                sum_cnt += chunk_count_[off];
                sum_mx  += chunk_mom_x_q16_[off];
                sum_my  += chunk_mom_y_q16_[off];
            }
            cell_count_[c] = sum_cnt;
            if (sum_cnt > 0u) {
                const core::f32 inv = 1.0f / (static_cast<core::f32>(sum_cnt) * 65536.0f);
                vel_bar_x_[c] = core::canonical_zero(static_cast<core::f32>(sum_mx) * inv);
                vel_bar_y_[c] = core::canonical_zero(static_cast<core::f32>(sum_my) * inv);
            } else {
                vel_bar_x_[c] = 0.0f;
                vel_bar_y_[c] = 0.0f;
            }
        }
    };

    if (!pool) {
        reduce_cells(0u, 0u, cells);
    } else {
        pool->parallel_for_static_ranges(cells, eff_threads, reduce_cells);
    }
}

void EikonalCrowdWorld::update_sector_occupancy_from_grid() noexcept {
    sector_counts_.fill(0u);
    sector_excess_.fill(0.0f);
    for (auto& arr : target_sector_counts_) arr.fill(0u);
    for (auto& arr : target_sector_excess_) arr.fill(0.0f);
    if (targets_.empty() || width_ == 0u || height_ == 0u) return;

    const core::i64 max_span = static_cast<core::i64>(std::max<core::u32>(width_, height_));
    const core::f64 raw_r    = core::is_finite_f32(cfg_.surround_radius)
                                   ? static_cast<core::f64>(cfg_.surround_radius)
                                   : 1.0;
    const core::f64 clamped_r = std::clamp(raw_r, 1.0, static_cast<core::f64>(max_span) * 2.0 + 1.0);
    const core::f32 r_max    = static_cast<core::f32>(clamped_r);
    const core::f32 r2_max   = r_max * r_max;
    const core::i64 r_int    = static_cast<core::i64>(std::min<core::f64>(clamped_r, static_cast<core::f64>(max_span))) + 1;

    const core::usize nt = targets_.size();
    for (core::usize ti = 0u; ti < nt; ++ti) {
        const CrowdTarget& tgt = targets_[ti];
        const core::f32 tcx = static_cast<core::f32>(tgt.cell_x) + 0.5f;
        const core::f32 tcy = static_cast<core::f32>(tgt.cell_y) + 0.5f;

        const core::i64 px64 = static_cast<core::i64>(tgt.cell_x);
        const core::i64 py64 = static_cast<core::i64>(tgt.cell_y);
        const core::i32 x0 = static_cast<core::i32>(std::max<core::i64>(0, px64 - r_int));
        const core::i32 x1 = static_cast<core::i32>(std::min<core::i64>(static_cast<core::i64>(width_) - 1, px64 + r_int));
        const core::i32 y0 = static_cast<core::i32>(std::max<core::i64>(0, py64 - r_int));
        const core::i32 y1 = static_cast<core::i32>(std::min<core::i64>(static_cast<core::i64>(height_) - 1, py64 + r_int));

        auto& sc = target_sector_counts_[ti];
        auto& se = target_sector_excess_[ti];
        core::u64 total = 0u;
        for (core::i32 y = y0; y <= y1; ++y) {
            const core::usize row = static_cast<core::usize>(y) * width_;
            const core::f32   cy  = static_cast<core::f32>(y) + 0.5f;
            const core::f32   dy  = cy - tcy;
            for (core::i32 x = x0; x <= x1; ++x) {
                const core::u32 cnt = cell_count_[row + static_cast<core::usize>(x)];
                if (cnt == 0u) continue;
                const core::f32 cx = static_cast<core::f32>(x) + 0.5f;
                const core::f32 dx = cx - tcx;
                const core::f32 d2 = dx * dx + dy * dy;
                if (d2 > r2_max || d2 < 0.25f) continue;
                if (nt > 1u && find_nearest_target_idx(cx, cy) != ti) continue;
                const core::u32 oct = classify_octant(dx, dy);
                sc[oct] += cnt;
                total += cnt;
            }
        }

        if (total > 0u) {
            const core::f32 mean = static_cast<core::f32>(total) * 0.125f;
            const core::f32 inv_mean = 1.0f / maxf(mean, 1.0f);
            for (core::u32 s = 0u; s < 8u; ++s) {
                const core::f32 diff = static_cast<core::f32>(sc[s]) - mean;
                se[s] = (diff > 0.0f) ? minf(diff * inv_mean, 4.0f) : 0.0f;
            }
        }
    }

    // Mirror target 0 (or combined counts) into legacy primary arrays.
    sector_counts_ = target_sector_counts_[0];
    sector_excess_ = target_sector_excess_[0];
}

void EikonalCrowdWorld::rebuild_effective_cost(core::u32 num_threads) {
    const core::usize cells = cell_count();
    if (cells == 0u) return;

    if (cfg_.enable_surround == 0u) {
        std::copy(base_cost_.begin(), base_cost_.end(), effective_cost_.begin());
        return;
    }

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    const core::u32 w        = width_;
    const core::f32 imp_thr  = cfg_.impassable_cost_threshold;
    const core::f32 pack_rho = maxf(cfg_.max_pack_density, 0.5f);
    const core::f32 dens_w   = maxf(cfg_.density_cost_weight, 0.0f);
    const core::f32 sect_w   = maxf(cfg_.sector_cost_weight, 0.0f);
    const core::usize nt     = targets_.size();
    const bool      has_tgt  = (nt > 0u);
    const core::f32 outer_r2 = (cfg_.surround_radius * 1.6f) * (cfg_.surround_radius * 1.6f);
    const core::f32 inner_r2 = maxf(cfg_.arrival_radius * 0.5f, 1.0f) * maxf(cfg_.arrival_radius * 0.5f, 1.0f);

    auto update_rows = [&](core::u32 /*wid*/, core::usize rb, core::usize re) noexcept {
        for (core::usize yy = rb; yy < re; ++yy) {
            const core::usize row = yy * w;
            const core::f32   cy  = static_cast<core::f32>(yy) + 0.5f;
            for (core::u32 x = 0u; x < w; ++x) {
                const core::usize c  = row + x;
                const core::f32   bc = base_cost_[c];
                if (bc >= imp_thr) {
                    effective_cost_[c] = bc;
                    continue;
                }
                const core::f32 rho = static_cast<core::f32>(cell_count_[c]);
                const core::f32 ex  = maxf(rho - pack_rho, 0.0f);
                core::f32 extra = dens_w * minf(ex, 24.0f);

                if (has_tgt && sect_w > 0.0f) {
                    const core::f32 cx = static_cast<core::f32>(x) + 0.5f;
                    const core::usize ti = (nt == 1u) ? 0u : find_nearest_target_idx(cx, cy);
                    const core::f32 dx = cx - (static_cast<core::f32>(targets_[ti].cell_x) + 0.5f);
                    const core::f32 dy = cy - (static_cast<core::f32>(targets_[ti].cell_y) + 0.5f);
                    const core::f32 d2 = dx * dx + dy * dy;
                    if (d2 >= inner_r2 && d2 <= outer_r2) {
                        const core::u32 oct = classify_octant(dx, dy);
                        extra += sect_w * target_sector_excess_[ti][oct];
                    }
                }
                effective_cost_[c] = minf(bc + extra, imp_thr * 0.25f);
            }
        }
    };

    if (!pool || height_ <= 1u) {
        update_rows(0u, 0u, height_);
    } else {
        pool->parallel_for_static_ranges(height_, eff_threads, update_rows);
    }
}

void EikonalCrowdWorld::compute_pressure_field(core::u32 num_threads) {
    const core::usize cells = cell_count();
    if (cells == 0u) return;

    if (cfg_.enable_surround == 0u) {
        std::fill(press_x_.begin(), press_x_.end(), 0.0f);
        std::fill(press_y_.begin(), press_y_.end(), 0.0f);
        return;
    }

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    const core::u32 w       = width_;
    const core::u32 h       = height_;
    const core::f32 imp_thr = cfg_.impassable_cost_threshold;
    const core::f32 pack    = maxf(cfg_.max_pack_density, 0.25f);
    const core::f32 k_long  = cfg_.longitudinal_stiffness;
    const core::f32 k_trans = cfg_.transverse_stiffness;

    auto p_of = [pack](core::f32 rho) noexcept -> core::f32 {
        const core::f32 capped = minf(rho, 18.0f);
        const core::f32 ex     = maxf(capped - pack, 0.0f);
        return 0.25f * ex * ex + 0.10f * capped;
    };
    const core::f32 max_press = maxf(cfg_.max_speed * 3.0f, 12.0f);

    auto compute_rows = [&](core::u32 /*wid*/, core::usize rb, core::usize re) noexcept {
        for (core::usize yy = rb; yy < re; ++yy) {
            const core::u32   y   = static_cast<core::u32>(yy);
            const core::usize row = yy * w;
            for (core::u32 x = 0u; x < w; ++x) {
                const core::usize c = row + x;
                if (cell_reachable_[c] == 0u) {
                    press_x_[c] = 0.0f;
                    press_y_[c] = 0.0f;
                    continue;
                }

                const core::f32 pc = p_of(static_cast<core::f32>(cell_count_[c]));
                const core::f32 pl = (x > 0u && base_cost_[c - 1u] < imp_thr)
                    ? p_of(static_cast<core::f32>(cell_count_[c - 1u])) : pc;
                const core::f32 pr = (x + 1u < w && base_cost_[c + 1u] < imp_thr)
                    ? p_of(static_cast<core::f32>(cell_count_[c + 1u])) : pc;
                const core::f32 pd = (y > 0u && base_cost_[c - w] < imp_thr)
                    ? p_of(static_cast<core::f32>(cell_count_[c - w])) : pc;
                const core::f32 pu = (y + 1u < h && base_cost_[c + w] < imp_thr)
                    ? p_of(static_cast<core::f32>(cell_count_[c + w])) : pc;

                const core::f32 dpdx = 0.5f * (pr - pl);
                const core::f32 dpdy = 0.5f * (pu - pd);

                // Project onto flow-aligned geodesic frame (t = geodesic dir, n = transverse flanking axis).
                const core::f32 tx = grad_x_[c];
                const core::f32 ty = grad_y_[c];
                core::f32 fx = 0.0f;
                core::f32 fy = 0.0f;
                if (tx == 0.0f && ty == 0.0f) {
                    fx = -k_trans * dpdx;
                    fy = -k_trans * dpdy;
                } else {
                    const core::f32 nx      = -ty;
                    const core::f32 ny      = tx;
                    const core::f32 p_long  = dpdx * tx + dpdy * ty;
                    const core::f32 p_trans = dpdx * nx + dpdy * ny;
                    fx = -(k_long * p_long * tx + k_trans * p_trans * nx);
                    fy = -(k_long * p_long * ty + k_trans * p_trans * ny);
                }
                const core::f32 f2 = fx * fx + fy * fy;
                if (f2 > max_press * max_press) {
                    const core::f32 inv = max_press / core::det_sqrt(f2);
                    fx *= inv;
                    fy *= inv;
                }
                press_x_[c] = core::canonical_zero(fx);
                press_y_[c] = core::canonical_zero(fy);
            }
        }
    };

    if (!pool || h <= 1u) {
        compute_rows(0u, 0u, h);
    } else {
        pool->parallel_for_static_ranges(h, eff_threads, compute_rows);
    }
}

void EikonalCrowdWorld::integrate_agents(core::u32 num_threads) {
    const core::usize n = px_.size();
    if (n == 0u || width_ == 0u || height_ == 0u) return;

    const core::u32 eff_threads = std::clamp<core::u32>(num_threads, 1u, core::kThreadPoolMaxWorkers);
    core::DeterministicThreadPool* pool =
        (eff_threads > 1u) ? &core::shared_deterministic_pool(eff_threads) : nullptr;

    const core::u32 w         = width_;
    const core::u32 h         = height_;
    const core::f32 max_x     = static_cast<core::f32>(w - 1u);
    const core::f32 max_y     = static_cast<core::f32>(h - 1u);
    const core::f32 dt        = (core::is_finite_f32(cfg_.dt) && cfg_.dt > 0.0f) ? cfg_.dt : (1.0f / 60.0f);
    const core::f32 max_spd   = (core::is_finite_f32(cfg_.max_speed) && cfg_.max_speed > 0.0f) ? cfg_.max_speed : 6.0f;
    const core::f32 max_spd2  = max_spd * max_spd;
    const core::f32 imp_thr   = cfg_.impassable_cost_threshold;
    const core::f32 surr_r    = maxf(cfg_.surround_radius, 1.0f);
    const core::f32 arr_r     = maxf(cfg_.arrival_radius, 0.5f);
    const core::f32 tang_gain = cfg_.surround_tangential_gain;
    const core::f32 coh_gain  = cfg_.cohesion_gain;
    const core::f32 aln_gain  = cfg_.alignment_gain;
    const bool      do_surr   = (cfg_.enable_surround != 0u);
    const bool      has_tgt   = !targets_.empty();

    auto integrate_range = [&](core::u32 /*wid*/, core::usize b, core::usize e) noexcept {
        for (core::usize i = b; i < e; ++i) {
            const core::f32 x  = sanitize_coord(px_[i], max_x);
            const core::f32 y  = sanitize_coord(py_[i], max_y);
            const core::u32 cx = coord_to_cell(x, w);
            const core::u32 cy = coord_to_cell(y, h);
            const core::usize c = static_cast<core::usize>(cy) * w + cx;

            // Unreachable or sealed obstacle cell -> clean deterministic halt (0 NaN, 0 oscillation).
            if (cell_reachable_[c] == 0u) {
                px_[i]    = x;
                py_[i]    = y;
                vx_[i]    = 0.0f;
                vy_[i]    = 0.0f;
                flags_[i] = kAgentFlagBlocked;
                continue;
            }

            core::u32 flg = kAgentFlagNone;
            core::f32 des_vx = grad_x_[c] * max_spd;
            core::f32 des_vy = grad_y_[c] * max_spd;

            const core::f32 core_r = maxf(arr_r * 0.75f, 1.5f);
            core::f32 near_tcx = 0.0f;
            core::f32 near_tcy = 0.0f;

            if (has_tgt) {
                const core::usize tidx = find_nearest_target_idx(x, y);
                near_tcx               = static_cast<core::f32>(targets_[tidx].cell_x) + 0.5f;
                near_tcy               = static_cast<core::f32>(targets_[tidx].cell_y) + 0.5f;
                const core::f32   dx   = x - near_tcx;
                const core::f32   dy   = y - near_tcy;
                const core::f32   d2   = dx * dx + dy * dy;
                const core::f32   dist = core::det_sqrt(d2);

                if (dist <= arr_r) {
                    flg |= kAgentFlagArrived;
                }

                const core::f32 rx     = (dist > 1.0e-4f) ? (dx / dist) : -1.0f;
                const core::f32 ry     = (dist > 1.0e-4f) ? (dy / dist) : 0.0f;
                const core::f32 tx_ccw = -ry;
                const core::f32 ty_ccw = rx;

                if (do_surr && dist > 1.0e-4f && dist <= surr_r) {
                    // Steer tangentially around the target from crowded octants toward emptier adjacent octants.
                    const auto& t_counts = target_sector_counts_[tidx];
                    const auto& t_excess = target_sector_excess_[tidx];
                    const core::u32 oct  = classify_octant(dx, dy);
                    const core::u32 ccw1 = (oct + 1u) & 7u;
                    const core::u32 ccw2 = (oct + 2u) & 7u;
                    const core::u32 cw1  = (oct + 7u) & 7u;
                    const core::u32 cw2  = (oct + 6u) & 7u;

                    const core::f32 c_here = static_cast<core::f32>(t_counts[oct]);
                    const core::f32 c_ccw  = static_cast<core::f32>(t_counts[ccw1])
                                           + 0.5f * static_cast<core::f32>(t_counts[ccw2]);
                    const core::f32 c_cw   = static_cast<core::f32>(t_counts[cw1])
                                           + 0.5f * static_cast<core::f32>(t_counts[cw2]);
                    const core::f32 denom  = c_here + c_ccw + c_cw + 1.0f;

                    core::f32 swirl = (c_cw - c_ccw) / denom;
                    // Deterministic symmetry breaker so mirror-symmetric columns split evenly left & right.
                    if (absf(swirl) < 0.08f && t_excess[oct] > 0.05f) {
                        swirl = ((i & 1u) == 0u) ? 0.75f : -0.75f;
                    }
                    const core::f32 tang_spd = clampf(swirl * tang_gain * max_spd, -max_spd, max_spd);
                    des_vx += tx_ccw * tang_spd;
                    des_vy += ty_ccw * tang_spd;
                }

                // Physical target core contact boundary (identical for surround & naive modes: no phasing through target).
                if (dist <= core_r) {
                    const core::f32 v_rad = des_vx * rx + des_vy * ry;
                    if (v_rad < 0.0f) {
                        des_vx -= v_rad * rx;
                        des_vy -= v_rad * ry;
                    }
                }
            }

            core::f32 coh = cohesion_[i];
            const core::f32 rho_loc = static_cast<core::f32>(cell_count_[c]);
            if (do_surr) {
                if (rho_loc > 9.0f) {
                    coh = maxf(0.15f, coh - 0.04f * dt * (rho_loc - 9.0f));
                } else {
                    coh = minf(1.0f, coh + 0.02f * dt);
                }
            }
            cohesion_[i] = coh;

            const core::f32 cur_vx = sanitize_vel(vx_[i]);
            const core::f32 cur_vy = sanitize_vel(vy_[i]);

            core::f32 ax = (des_vx - cur_vx) * (coh_gain * coh);
            core::f32 ay = (des_vy - cur_vy) * (coh_gain * coh);
            if (do_surr) {
                ax += press_x_[c] * (2.0f - coh) + (vel_bar_x_[c] - cur_vx) * (aln_gain * coh);
                ay += press_y_[c] * (2.0f - coh) + (vel_bar_y_[c] - cur_vy) * (aln_gain * coh);
            }

            core::f32 nvx = cur_vx + ax * dt;
            core::f32 nvy = cur_vy + ay * dt;
            const core::f32 spd2 = nvx * nvx + nvy * nvy;
            if (spd2 > max_spd2) {
                const core::f32 inv = max_spd / core::det_sqrt(spd2);
                nvx *= inv;
                nvy *= inv;
            }

            core::f32 npx = sanitize_coord(x + nvx * dt, max_x);
            core::f32 npy = sanitize_coord(y + nvy * dt, max_y);

            // Prevent phasing through physical target core perimeter (both modes obey the same boundary).
            if (has_tgt) {
                const core::f32 ndx = npx - near_tcx;
                const core::f32 ndy = npy - near_tcy;
                const core::f32 nd2 = ndx * ndx + ndy * ndy;
                if (nd2 < core_r * core_r) {
                    const core::f32 nd = core::det_sqrt(nd2);
                    const core::f32 rx = (nd > 1.0e-4f) ? (ndx / nd) : ((x < near_tcx) ? -1.0f : 1.0f);
                    const core::f32 ry = (nd > 1.0e-4f) ? (ndy / nd) : 0.0f;
                    npx = sanitize_coord(near_tcx + rx * core_r, max_x);
                    npy = sanitize_coord(near_tcy + ry * core_r, max_y);
                    const core::f32 v_rad = nvx * rx + nvy * ry;
                    if (v_rad < 0.0f) {
                        nvx -= v_rad * rx;
                        nvy -= v_rad * ry;
                    }
                }
            }

            // Continuous 2D grid DDA segment check (prevents tunneling through 1-cell solid walls at high speed*dt).
            auto cell_passable = [&](core::i32 gx, core::i32 gy) noexcept -> bool {
                if (gx < 0 || gy < 0 || gx >= static_cast<core::i32>(w) || gy >= static_cast<core::i32>(h)) {
                    return false;
                }
                const core::usize idx = static_cast<core::usize>(gy) * w + static_cast<core::usize>(gx);
                return base_cost_[idx] < imp_thr && cell_reachable_[idx] != 0u;
            };

            auto segment_clear = [&](core::f32 sx, core::f32 sy, core::f32 ex, core::f32 ey,
                                     core::f32* out_t_safe) noexcept -> bool {
                core::i32 ix = static_cast<core::i32>(coord_to_cell(sx, w));
                core::i32 iy = static_cast<core::i32>(coord_to_cell(sy, h));
                const core::i32 tx_end = static_cast<core::i32>(coord_to_cell(ex, w));
                const core::i32 ty_end = static_cast<core::i32>(coord_to_cell(ey, h));
                if (!cell_passable(ix, iy)) {
                    if (out_t_safe) *out_t_safe = 0.0f;
                    return false;
                }
                if (ix == tx_end && iy == ty_end) {
                    if (out_t_safe) *out_t_safe = 1.0f;
                    return true;
                }

                const core::f32 ddx = ex - sx;
                const core::f32 ddy = ey - sy;
                const core::i32 step_x = (tx_end > ix) ? 1 : ((tx_end < ix) ? -1 : 0);
                const core::i32 step_y = (ty_end > iy) ? 1 : ((ty_end < iy) ? -1 : 0);
                const core::f32 inv_dx = (step_x != 0 && absf(ddx) > 1.0e-7f) ? (1.0f / absf(ddx)) : 1.0e30f;
                const core::f32 inv_dy = (step_y != 0 && absf(ddy) > 1.0e-7f) ? (1.0f / absf(ddy)) : 1.0e30f;

                const core::f32 next_bx = (step_x > 0) ? static_cast<core::f32>(ix + 1) : static_cast<core::f32>(ix);
                const core::f32 next_by = (step_y > 0) ? static_cast<core::f32>(iy + 1) : static_cast<core::f32>(iy);
                core::f32 t_max_x = (step_x != 0) ? (absf(next_bx - sx) * inv_dx) : 1.0e30f;
                core::f32 t_max_y = (step_y != 0) ? (absf(next_by - sy) * inv_dy) : 1.0e30f;

                const core::i32 max_steps = std::abs(tx_end - ix) + std::abs(ty_end - iy) + 2;
                core::f32 t_safe = 0.0f;
                for (core::i32 s = 0; s < max_steps && (ix != tx_end || iy != ty_end); ++s) {
                    const bool can_x = (ix != tx_end) && (step_x != 0);
                    const bool can_y = (iy != ty_end) && (step_y != 0);
                    if (can_x && (!can_y || t_max_x < t_max_y)) {
                        const core::f32 t_hit = t_max_x;
                        ix += step_x;
                        t_max_x += inv_dx;
                        if (!cell_passable(ix, iy)) {
                            if (out_t_safe) *out_t_safe = clampf(t_hit * 0.98f, 0.0f, 1.0f);
                            return false;
                        }
                        t_safe = t_hit;
                    } else if (can_y && (!can_x || t_max_y < t_max_x)) {
                        const core::f32 t_hit = t_max_y;
                        iy += step_y;
                        t_max_y += inv_dy;
                        if (!cell_passable(ix, iy)) {
                            if (out_t_safe) *out_t_safe = clampf(t_hit * 0.98f, 0.0f, 1.0f);
                            return false;
                        }
                        t_safe = t_hit;
                    } else if (can_x && can_y) {
                        // Exact corner crossing: both orthogonal neighbors must be passable to prevent corner slip.
                        const core::f32 t_hit = t_max_x;
                        if (!cell_passable(ix + step_x, iy) || !cell_passable(ix, iy + step_y)) {
                            if (out_t_safe) *out_t_safe = clampf(t_hit * 0.98f, 0.0f, 1.0f);
                            return false;
                        }
                        ix += step_x;
                        iy += step_y;
                        t_max_x += inv_dx;
                        t_max_y += inv_dy;
                        if (!cell_passable(ix, iy)) {
                            if (out_t_safe) *out_t_safe = clampf(t_hit * 0.98f, 0.0f, 1.0f);
                            return false;
                        }
                        t_safe = t_hit;
                    } else {
                        break;
                    }
                }
                if (out_t_safe) *out_t_safe = maxf(t_safe, 1.0f);
                return cell_passable(tx_end, ty_end);
            };

            core::f32 t_safe = 0.0f;
            if (!segment_clear(x, y, npx, npy, &t_safe)) {
                // Try sliding along Y only (verified via DDA).
                if (segment_clear(x, y, x, npy, nullptr)) {
                    npx = x;
                    nvx = -0.2f * nvx;
                } else if (segment_clear(x, y, npx, y, nullptr)) {
                    // Try sliding along X only (verified via DDA).
                    npy = y;
                    nvy = -0.2f * nvy;
                } else {
                    // Stop cleanly before obstacle (never tunnel through).
                    const core::f32 stop_x = sanitize_coord(x + (npx - x) * t_safe, max_x);
                    const core::f32 stop_y = sanitize_coord(y + (npy - y) * t_safe, max_y);
                    const core::u32 scx = coord_to_cell(stop_x, w);
                    const core::u32 scy = coord_to_cell(stop_y, h);
                    if (t_safe > 1.0e-3f && cell_passable(static_cast<core::i32>(scx), static_cast<core::i32>(scy)) &&
                        segment_clear(x, y, stop_x, stop_y, nullptr)) {
                        npx = stop_x;
                        npy = stop_y;
                    } else {
                        npx = x;
                        npy = y;
                    }
                    nvx = 0.0f;
                    nvy = 0.0f;
                }
            }

            px_[i]    = core::canonical_zero(npx);
            py_[i]    = core::canonical_zero(npy);
            vx_[i]    = core::canonical_zero(nvx);
            vy_[i]    = core::canonical_zero(nvy);
            flags_[i] = flg;
        }
    };

    if (!pool) {
        integrate_range(0u, 0u, n);
    } else {
        pool->parallel_for_static_ranges(n, eff_threads, integrate_range);
    }
}

void EikonalCrowdWorld::step(core::u32 num_ticks, core::u32 num_threads) {
    if (num_ticks == 0u || width_ == 0u || height_ == 0u) return;

    for (core::u32 t = 0u; t < num_ticks; ++t) {
        rebuild_density_histogram(num_threads);
        update_sector_occupancy_from_grid();

        const bool periodic_replan = (cfg_.enable_surround != 0u) &&
                                     (cfg_.replan_interval_ticks > 0u) &&
                                     ((tick_ % cfg_.replan_interval_ticks) == 0u);
        if (field_dirty_ || periodic_replan) {
            rebuild_effective_cost(num_threads);
            solve_eikonal_on_effective_cost(num_threads);
            field_dirty_ = false;
        }

        compute_pressure_field(num_threads);
        integrate_agents(num_threads);
        ++tick_;
    }
}

CrowdSurroundMetrics EikonalCrowdWorld::compute_surround_metrics() const noexcept {
    CrowdSurroundMetrics m{};
    const core::usize n = px_.size();
    if (n == 0u || width_ == 0u || height_ == 0u) return m;

    const core::f64 raw_r  = core::is_finite_f32(cfg_.surround_radius)
                                 ? static_cast<core::f64>(cfg_.surround_radius)
                                 : 1.0;
    const core::f64 max_d  = static_cast<core::f64>(width_) + static_cast<core::f64>(height_) + 2.0;
    const core::f32 surr_r = static_cast<core::f32>(std::clamp(raw_r, 1.0, max_d));
    const core::f32 surr_r2 = surr_r * surr_r;
    const bool has_tgt = !targets_.empty();

    for (core::usize i = 0u; i < n; ++i) {
        if ((flags_[i] & kAgentFlagBlocked) != 0u) ++m.blocked_agents;
        if ((flags_[i] & kAgentFlagArrived) != 0u) ++m.arrived_agents;

        if (has_tgt && (flags_[i] & kAgentFlagBlocked) == 0u) {
            // Order-independent nearest target selection with deterministic (cell_y, cell_x) tie-break.
            bool      have_best = false;
            core::f32 best_d2   = 0.0f;
            core::f32 best_dx   = 0.0f;
            core::f32 best_dy   = 0.0f;
            core::u32 best_cx   = 0u;
            core::u32 best_cy   = 0u;
            for (const CrowdTarget& t : targets_) {
                const core::f32 dx = px_[i] - (static_cast<core::f32>(t.cell_x) + 0.5f);
                const core::f32 dy = py_[i] - (static_cast<core::f32>(t.cell_y) + 0.5f);
                const core::f32 d2 = dx * dx + dy * dy;
                if (!have_best || d2 < best_d2 ||
                    (d2 == best_d2 && (t.cell_y < best_cy || (t.cell_y == best_cy && t.cell_x < best_cx)))) {
                    have_best = true;
                    best_d2   = d2;
                    best_dx   = dx;
                    best_dy   = dy;
                    best_cx   = t.cell_x;
                    best_cy   = t.cell_y;
                }
            }
            if (have_best && best_d2 <= surr_r2 && best_d2 > 1.0e-4f) {
                const core::u32 oct = classify_octant(best_dx, best_dy);
                m.sector_counts[oct] += 1u;
                m.total_in_surround_ring += 1u;
            }
        }
    }

    if (m.total_in_surround_ring > 0u) {
        const core::u32 min_occ = std::max<core::u32>(1u, m.total_in_surround_ring / 100u);
        const core::f32 inv_tot = 1.0f / static_cast<core::f32>(m.total_in_surround_ring);
        core::f32 min_s  = 1.0f;
        core::f32 max_s  = 0.0f;
        core::f32 sum_p2 = 0.0f;
        for (core::u32 s = 0u; s < 8u; ++s) {
            if (m.sector_counts[s] >= min_occ) ++m.occupied_sectors;
            const core::f32 p = static_cast<core::f32>(m.sector_counts[s]) * inv_tot;
            if (p < min_s) min_s = p;
            if (p > max_s) max_s = p;
            sum_p2 += p * p;
        }
        m.min_sector_share  = min_s;
        m.max_sector_share  = max_s;
        m.angular_spread_01 = clampf((8.0f / 7.0f) * (1.0f - sum_p2), 0.0f, 1.0f);
    }

    core::u32 max_c = 0u;
    for (core::u32 c : cell_count_) {
        if (c > max_c) max_c = c;
    }
    m.max_cell_density = static_cast<core::f32>(max_c);
    return m;
}

core::u64 EikonalCrowdWorld::state_hash() const noexcept {
    core::u8 hdr[24];
    write_le_u32(hdr + 0u, width_);
    write_le_u32(hdr + 4u, height_);
    write_le_u64(hdr + 8u, static_cast<core::u64>(px_.size()));
    write_le_u64(hdr + 16u, tick_);

    core::u64 h = core::xxh3_64(hdr, sizeof(hdr), 0x43524F5744563033ULL);
    h = hash_f32_array_le(px_,       h ^ 0x1020304050607080ULL);
    h = hash_f32_array_le(py_,       h ^ 0x2030405060708090ULL);
    h = hash_f32_array_le(vx_,       h ^ 0x30405060708090A0ULL);
    h = hash_f32_array_le(vy_,       h ^ 0x405060708090A0B0ULL);
    h = hash_f32_array_le(cohesion_, h ^ 0x5060708090A0B0C0ULL);
    h = hash_u32_array_le(flags_,    h ^ 0x60708090A0B0C0D0ULL);
    return h;
}

std::vector<core::u8> EikonalCrowdWorld::save_snapshot() const {
    std::vector<core::u8> out;
    auto push_u32 = [&](core::u32 v) {
        core::u8 b[4];
        write_le_u32(b, v);
        out.insert(out.end(), b, b + 4);
    };
    auto push_u64 = [&](core::u64 v) {
        core::u8 b[8];
        write_le_u64(b, v);
        out.insert(out.end(), b, b + 8);
    };
    auto push_f32 = [&](core::f32 v) {
        push_u32(core::f32_to_bits(core::canonical_zero(v)));
    };
    auto push_f32_vec = [&](const std::vector<core::f32>& v) {
        for (core::f32 x : v) push_f32(x);
    };
    auto push_u32_vec = [&](const std::vector<core::u32>& v) {
        for (core::u32 x : v) push_u32(x);
    };

    const core::usize cells = cell_count();
    const core::usize agents = px_.size();
    out.reserve(128u + targets_.size() * 12u + cells * 37u + agents * 24u);

    push_u32(kCrowdSnapshotMagic);
    push_u32(kCrowdSnapshotVersion);
    push_u32(width_);
    push_u32(height_);
    push_u64(static_cast<core::u64>(agents));
    push_u64(tick_);
    push_u32(field_dirty_ ? 1u : 0u);
    push_u32(static_cast<core::u32>(targets_.size()));

    // Config (16 fields)
    push_f32(cfg_.dt);
    push_f32(cfg_.max_speed);
    push_f32(cfg_.max_pack_density);
    push_f32(cfg_.density_cost_weight);
    push_f32(cfg_.sector_cost_weight);
    push_f32(cfg_.longitudinal_stiffness);
    push_f32(cfg_.transverse_stiffness);
    push_f32(cfg_.surround_tangential_gain);
    push_f32(cfg_.surround_radius);
    push_f32(cfg_.arrival_radius);
    push_f32(cfg_.cohesion_gain);
    push_f32(cfg_.alignment_gain);
    push_f32(cfg_.impassable_cost_threshold);
    push_u32(cfg_.eikonal_sweeps);
    push_u32(cfg_.replan_interval_ticks);
    push_u32(cfg_.enable_surround);

    // Targets
    for (const auto& t : targets_) {
        push_u32(t.cell_x);
        push_u32(t.cell_y);
        push_f32(t.weight);
    }

    // Grid arrays
    push_f32_vec(base_cost_);
    push_f32_vec(effective_cost_);
    push_f32_vec(phi_);
    out.insert(out.end(), cell_reachable_.begin(), cell_reachable_.end());
    push_f32_vec(grad_x_);
    push_f32_vec(grad_y_);
    push_u32_vec(cell_count_);
    push_f32_vec(vel_bar_x_);
    push_f32_vec(vel_bar_y_);
    push_f32_vec(press_x_);
    push_f32_vec(press_y_);

    // Agent arrays
    push_f32_vec(px_);
    push_f32_vec(py_);
    push_f32_vec(vx_);
    push_f32_vec(vy_);
    push_f32_vec(cohesion_);
    push_u32_vec(flags_);

    // Integrity digest (XXH3-64 over entire payload before digest)
    const core::u64 digest = core::xxh3_64(out.data(), out.size(), 0x41454353534E4150ULL);
    push_u64(digest);
    return out;
}

bool EikonalCrowdWorld::restore_snapshot(const core::u8* data, core::usize size) {
    if (!data || size < 112u) return false;

    const core::usize payload_size = size - 8u;
    core::u64 expected_digest = 0u;
    for (int b = 0; b < 8; ++b) {
        expected_digest |= (static_cast<core::u64>(data[payload_size + static_cast<core::usize>(b)]) << (b * 8));
    }
    const core::u64 actual_digest = core::xxh3_64(data, payload_size, 0x41454353534E4150ULL);
    if (actual_digest != expected_digest) return false;

    core::usize pos = 0u;
    auto read_u32 = [&](core::u32& v) noexcept -> bool {
        if (pos + 4u > payload_size) return false;
        v = static_cast<core::u32>(data[pos]) |
            (static_cast<core::u32>(data[pos + 1u]) << 8) |
            (static_cast<core::u32>(data[pos + 2u]) << 16) |
            (static_cast<core::u32>(data[pos + 3u]) << 24);
        pos += 4u;
        return true;
    };
    auto read_u64 = [&](core::u64& v) noexcept -> bool {
        if (pos + 8u > payload_size) return false;
        v = 0u;
        for (int b = 0; b < 8; ++b) {
            v |= (static_cast<core::u64>(data[pos + static_cast<core::usize>(b)]) << (b * 8));
        }
        pos += 8u;
        return true;
    };
    auto read_f32 = [&](core::f32& v) noexcept -> bool {
        core::u32 bits = 0u;
        if (!read_u32(bits)) return false;
        v = core::bits_to_f32(bits);
        return true;
    };
    auto read_f32_vec = [&](std::vector<core::f32>& v, core::usize count) -> bool {
        if (pos + count * 4u > payload_size) return false;
        v.resize(count);
        for (core::usize i = 0u; i < count; ++i) {
            if (!read_f32(v[i])) return false;
        }
        return true;
    };
    auto read_u32_vec = [&](std::vector<core::u32>& v, core::usize count) -> bool {
        if (pos + count * 4u > payload_size) return false;
        v.resize(count);
        for (core::usize i = 0u; i < count; ++i) {
            if (!read_u32(v[i])) return false;
        }
        return true;
    };

    core::u32 magic = 0u, version = 0u, w = 0u, h = 0u, dirty_u = 0u, tgt_count = 0u;
    core::u64 agents64 = 0u, tick64 = 0u;
    if (!read_u32(magic) || magic != kCrowdSnapshotMagic) return false;
    if (!read_u32(version) || version != kCrowdSnapshotVersion) return false;
    if (!read_u32(w) || !read_u32(h)) return false;
    if (w > 16384u || h > 16384u) return false;
    const core::usize cells = static_cast<core::usize>(w) * static_cast<core::usize>(h);
    if (!read_u64(agents64) || agents64 > 20000000ULL) return false;
    const core::usize agents = static_cast<core::usize>(agents64);
    if (!read_u64(tick64) || !read_u32(dirty_u) || !read_u32(tgt_count)) return false;
    if (tgt_count > 65536u) return false;

    CrowdConfig raw_cfg{};
    if (!read_f32(raw_cfg.dt) || !read_f32(raw_cfg.max_speed) ||
        !read_f32(raw_cfg.max_pack_density) || !read_f32(raw_cfg.density_cost_weight) ||
        !read_f32(raw_cfg.sector_cost_weight) || !read_f32(raw_cfg.longitudinal_stiffness) ||
        !read_f32(raw_cfg.transverse_stiffness) || !read_f32(raw_cfg.surround_tangential_gain) ||
        !read_f32(raw_cfg.surround_radius) || !read_f32(raw_cfg.arrival_radius) ||
        !read_f32(raw_cfg.cohesion_gain) || !read_f32(raw_cfg.alignment_gain) ||
        !read_f32(raw_cfg.impassable_cost_threshold) || !read_u32(raw_cfg.eikonal_sweeps) ||
        !read_u32(raw_cfg.replan_interval_ticks) || !read_u32(raw_cfg.enable_surround)) {
        return false;
    }

    std::vector<CrowdTarget> tgts;
    tgts.reserve(tgt_count);
    for (core::u32 i = 0u; i < tgt_count; ++i) {
        CrowdTarget t{};
        if (!read_u32(t.cell_x) || !read_u32(t.cell_y) || !read_f32(t.weight)) return false;
        if (t.cell_x >= w || t.cell_y >= h) return false;
        t.weight = (core::is_finite_f32(t.weight) && t.weight > 0.0f) ? clampf(t.weight, 1.0e-3f, 1.0e4f) : 1.0f;
        tgts.push_back(t);
    }

    EikonalCrowdWorld tmp;
    tmp.width_       = w;
    tmp.height_      = h;
    tmp.tick_        = tick64;
    tmp.field_dirty_ = (dirty_u != 0u);
    tmp.cfg_         = sanitize_config(raw_cfg);
    tmp.targets_     = std::move(tgts);
    tmp.target_sector_counts_.assign(tmp.targets_.size(), std::array<core::u32, 8>{});
    tmp.target_sector_excess_.assign(tmp.targets_.size(), std::array<core::f32, 8>{});

    if (!read_f32_vec(tmp.base_cost_, cells)) return false;
    if (!read_f32_vec(tmp.effective_cost_, cells)) return false;
    if (!read_f32_vec(tmp.phi_, cells)) return false;
    if (pos + cells > payload_size) return false;
    tmp.cell_reachable_.assign(data + pos, data + pos + cells);
    pos += cells;
    if (!read_f32_vec(tmp.grad_x_, cells)) return false;
    if (!read_f32_vec(tmp.grad_y_, cells)) return false;
    if (!read_u32_vec(tmp.cell_count_, cells)) return false;
    if (!read_f32_vec(tmp.vel_bar_x_, cells)) return false;
    if (!read_f32_vec(tmp.vel_bar_y_, cells)) return false;
    if (!read_f32_vec(tmp.press_x_, cells)) return false;
    if (!read_f32_vec(tmp.press_y_, cells)) return false;

    if (!read_f32_vec(tmp.px_, agents)) return false;
    if (!read_f32_vec(tmp.py_, agents)) return false;
    if (!read_f32_vec(tmp.vx_, agents)) return false;
    if (!read_f32_vec(tmp.vy_, agents)) return false;
    if (!read_f32_vec(tmp.cohesion_, agents)) return false;
    if (!read_u32_vec(tmp.flags_, agents)) return false;
    if (pos != payload_size) return false;

    const core::usize chunk_total = static_cast<core::usize>(kFixedChunks) * cells;
    tmp.chunk_count_.assign(chunk_total, 0u);
    tmp.chunk_mom_x_q16_.assign(chunk_total, 0);
    tmp.chunk_mom_y_q16_.assign(chunk_total, 0);
    tmp.update_sector_occupancy_from_grid();

    *this = std::move(tmp);
    return true;
}

} // namespace ae::sim::crowd
