// Separated Game B: 3D Tactical Squad Simulation (`games/det_tactical_3d/`, MODULES: core sim).
// P0-01 & P1-01: Requests ZERO physics (Jolt/Recast) and ZERO graphics (Vulkan).
// Proves 0% physics/Vulkan configuration/linking + 1T == 8T bit-exact parity across 1,000 matches.

#include "ae/core/arena.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/fixed_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/sim/snapshot.hpp"
#include "ae/sim/world_view.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace ae::core;
using namespace ae::sim;

constexpr i32   kGridW        = 16;
constexpr i32   kGridD        = 16;
constexpr usize kUnitsPerTeam = 4;
constexpr usize kTotalUnits   = kUnitsPerTeam * 2;

inline i32 tile_elevation_mm(i32 gx, i32 gz) noexcept {
    const i32 dx = gx - 8;
    const i32 dz = gz - 8;
    const i32 r2 = dx * dx + dz * dz;
    if (r2 <= 9) return 3000;
    if (r2 <= 28) return 1500;
    return 0;
}

inline bool tile_has_cover(i32 gx, i32 gz) noexcept {
    return ((gx == 5 || gx == 10) && (gz >= 4 && gz <= 11 && (gz % 2 == 0))) ||
           ((gz == 5 || gz == 10) && (gx >= 4 && gx <= 11 && (gx % 2 == 0)));
}

inline bool has_cover_between(Vec3Mm a, Vec3Mm b) noexcept {
    const i32 ax = a.x / 1000, az = a.z / 1000;
    const i32 bx = b.x / 1000, bz = b.z / 1000;
    const i32 steps = 8;
    for (i32 s = 1; s < steps; ++s) {
        const i32 gx = ax + ((bx - ax) * s) / steps;
        const i32 gz = az + ((bz - az) * s) / steps;
        if (gx >= 0 && gx < kGridW && gz >= 0 && gz < kGridD && tile_has_cover(gx, gz)) {
            const i32 cover_top = tile_elevation_mm(gx, gz) + 1400;
            const i32 ray_y = a.y + ((b.y - a.y) * s) / steps + 1200;
            if (ray_y <= cover_top) return true;
        }
    }
    return false;
}

struct MatchSummary {
    i32 winner     = -1;
    u32 ticks      = 0;
    u64 final_hash = 0;
    u32 inv_fails  = 0;
};

class SquadObserver final : public ILayerBObserver {
public:
    u64 last_hash = 0;
    void observe(const WorldView& view) noexcept override {
        last_hash = view.chain_hash();
    }
};

MatchSummary run_single_match(u64 match_seed, bool verify_snapshot_replay) noexcept {
    LayerAWorld w{};
    w.reset(match_seed, 16.0f);
    w.entity_count = static_cast<u32>(kTotalUnits);

    constexpr f32 kBaseHp[kUnitsPerTeam]  = {145.0f, 95.0f, 110.0f, 105.0f};
    constexpr f32 kBaseAtk[kUnitsPerTeam] = {24.0f,  31.0f, 27.0f,  19.0f};

    PCG64& spawn_rng = w.rng.get(RngSubsystem::Spawn);
    for (usize i = 0; i < kUnitsPerTeam; ++i) {
        const i32 gx_a = 1 + static_cast<i32>(i) + spawn_rng.range_i32(0, 1);
        const i32 gz_a = 2 + static_cast<i32>(i) * 3;
        w.entities[i] = EntityStateA{
            static_cast<u32>(i), 1u, static_cast<u16>(i), 0,
            {gx_a * 1000 + 500, tile_elevation_mm(gx_a, gz_a), gz_a * 1000 + 500},
            {1.0f, 0.0f, 0.0f}, kBaseHp[i], kBaseHp[i], 0.0f, 0.0f, 0, 1, 0
        };

        const i32 gx_b = 14 - static_cast<i32>(i) - spawn_rng.range_i32(0, 1);
        const i32 gz_b = 13 - static_cast<i32>(i) * 3;
        w.entities[kUnitsPerTeam + i] = EntityStateA{
            static_cast<u32>(kUnitsPerTeam + i), 1u, static_cast<u16>(i), 1,
            {gx_b * 1000 + 500, tile_elevation_mm(gx_b, gz_b), gz_b * 1000 + 500},
            {-1.0f, 0.0f, 0.0f}, kBaseHp[i], kBaseHp[i], 0.0f, 0.0f, 0, 1, 0
        };
    }

    SquadObserver obs;
    LayerASnapshot snap{};
    u32 inv_fails = 0;
    constexpr u32 kMaxTicks = 120;

    auto step_tick = [&](u32 t) noexcept {
        PCG64& rules_rng  = w.rng.get(RngSubsystem::Rules);
        PCG64& policy_rng = w.rng.get(RngSubsystem::Policy);

        for (usize i = 0; i < kTotalUnits; ++i) {
            EntityStateA& self = w.entities[i];
            if (!self.alive) continue;
            if (self.timer0 > 0.0f) self.timer0 -= 1.0f;

            i32 best_target = -1;
            u32 best_dist = 0xFFFFFFFFu;
            for (usize j = 0; j < kTotalUnits; ++j) {
                const EntityStateA& other = w.entities[j];
                if (!other.alive || other.group_id == self.group_id) continue;
                const u32 d = self.pos_mm.dist_mm(other.pos_mm);
                if (d < best_dist) {
                    best_dist = d;
                    best_target = static_cast<i32>(j);
                }
            }
            if (best_target < 0) continue;

            EntityStateA& target = w.entities[static_cast<usize>(best_target)];
            const u32 range_mm = (self.flags == 1) ? 7500u : 2800u;

            if (best_dist > range_mm) {
                const i32 dx = target.pos_mm.x - self.pos_mm.x;
                const i32 dz = target.pos_mm.z - self.pos_mm.z;
                const i32 sx = (dx > 0) ? 750 : ((dx < 0) ? -750 : 0);
                const i32 sz = (dz > 0) ? 750 : ((dz < 0) ? -750 : 0);
                const i32 jitter = policy_rng.range_i32(-100, 100);
                self.pos_mm.x = std::max(500, std::min(15500, self.pos_mm.x + sx + jitter));
                self.pos_mm.z = std::max(500, std::min(15500, self.pos_mm.z + sz - jitter));
                self.pos_mm.y = tile_elevation_mm(self.pos_mm.x / 1000, self.pos_mm.z / 1000);
            } else if (self.timer0 <= 0.0f) {
                f32 dmg = kBaseAtk[self.flags % kUnitsPerTeam];
                if (self.pos_mm.y > target.pos_mm.y) dmg *= 1.25f;
                if (has_cover_between(self.pos_mm, target.pos_mm)) dmg *= 0.65f;
                if (rules_rng.range_i32(0, 9) == 0) dmg *= 1.5f;
                target.attr0 -= dmg;
                if (target.attr0 <= 0.0f) {
                    target.attr0 = 0.0f;
                    target.alive = 0;
                }
                self.timer0 = 2.0f;
            }
        }

        w.tick = t + 1;
        (void)w.commit_tick_hash();
        const WorldView view(w);
        obs.observe(view);
    };

    u32 finished_tick = kMaxTicks;
    i32 winner = -1;
    for (u32 t = 0; t < kMaxTicks; ++t) {
        if (verify_snapshot_replay && t == 20u) {
            snap.save_verified(w, t);
        }
        step_tick(t);

        u32 alive_a = 0, alive_b = 0;
        for (usize i = 0; i < kTotalUnits; ++i) {
            if (w.entities[i].alive) {
                if (w.entities[i].group_id == 0) ++alive_a;
                else ++alive_b;
            }
        }
        if (alive_a == 0 || alive_b == 0) {
            finished_tick = t + 1;
            winner = (alive_a > alive_b) ? 0 : ((alive_b > alive_a) ? 1 : -1);
            break;
        }
    }

    const u64 cont_hash = w.hash_chain.chain_hash;
    if (verify_snapshot_replay && finished_tick > 20u) {
        if (!snap.restore_verified(w)) ++inv_fails;
        for (u32 t = 20u; t < finished_tick; ++t) {
            step_tick(t);
        }
        if (w.hash_chain.chain_hash != cont_hash) ++inv_fails;
    }

    return MatchSummary{winner, finished_tick, cont_hash, inv_fails};
}

struct BatchRun {
    u64 aggregate_hash = 0;
    u32 wins_a         = 0;
    u32 wins_b         = 0;
    u32 draws          = 0;
    u64 total_ticks    = 0;
    u32 inv_fails      = 0;
    f64 elapsed_ms     = 0.0;
};

BatchRun run_matches(u32 num_matches, u64 base_seed, u32 num_threads, bool verify_replay) {
    if (num_threads == 0) num_threads = 1;
    if (num_threads > num_matches) num_threads = num_matches;

    std::vector<MatchSummary> results(num_matches);
    const auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](u32 begin, u32 end) noexcept {
        for (u32 m = begin; m < end; ++m) {
            results[m] = run_single_match(base_seed + static_cast<u64>(m) * 0x9E3779B97F4A7C15ULL,
                                          verify_replay && (m < 16u));
        }
    };

    if (num_threads == 1) {
        worker(0, num_matches);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        const u32 chunk = num_matches / num_threads;
        const u32 rem   = num_matches % num_threads;
        u32 cur = 0;
        for (u32 tid = 0; tid < num_threads; ++tid) {
            const u32 cnt = chunk + (tid < rem ? 1u : 0u);
            threads.emplace_back(worker, cur, cur + cnt);
            cur += cnt;
        }
        for (auto& th : threads) th.join();
    }

    const auto t1 = std::chrono::steady_clock::now();
    BatchRun out{};
    out.elapsed_ms = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    u64 agg = 0x7AC71CA13D000002ULL;
    for (u32 m = 0; m < num_matches; ++m) {
        u8 h_le[8];
        for (int b = 0; b < 8; ++b) h_le[b] = static_cast<u8>((results[m].final_hash >> (b * 8)) & 0xFFu);
        agg = xxh3_64(h_le, sizeof(h_le), agg);
        if (results[m].winner == 0) ++out.wins_a;
        else if (results[m].winner == 1) ++out.wins_b;
        else ++out.draws;
        out.total_ticks += results[m].ticks;
        out.inv_fails   += results[m].inv_fails;
    }
    out.aggregate_hash = agg;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    u32 matches = 1000;
    u64 seed    = 20261227ULL;
    u32 threads = 1;
    bool verify_mt = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--matches") == 0 && i + 1 < argc) matches = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (std::strcmp(argv[i], "--no-mt-verify") == 0) verify_mt = false;
    }

    const BatchRun r1 = run_matches(matches, seed, threads, true);
    bool parity_1t_8t = true;
    f64 elapsed_8t_ms = 0.0;
    if (verify_mt) {
        const BatchRun r8 = run_matches(matches, seed, 8, false);
        parity_1t_8t = (r1.aggregate_hash == r8.aggregate_hash);
        elapsed_8t_ms = r8.elapsed_ms;
    }

    const bool ok = parity_1t_8t && (r1.inv_fails == 0);
    std::printf(
        "{\"game\":\"det_tactical_3d\",\"modules\":[\"core\",\"sim\"],"
        "\"matches\":%u,\"threads\":%u,\"elapsed_1t_ms\":%.3f,\"elapsed_8t_ms\":%.3f,"
        "\"wins_a\":%u,\"wins_b\":%u,\"draws\":%u,\"avg_ticks\":%.2f,"
        "\"invariant_fails\":%u,\"parity_1t_8t\":%s,"
        "\"aggregate_hash\":\"0x%016llx\",\"ok\":%s}\n",
        matches, threads, r1.elapsed_ms, elapsed_8t_ms,
        r1.wins_a, r1.wins_b, r1.draws,
        static_cast<f64>(r1.total_ticks) / static_cast<f64>(matches),
        r1.inv_fails,
        parity_1t_8t ? "true" : "false",
        static_cast<unsigned long long>(r1.aggregate_hash),
        ok ? "true" : "false"
    );
    return ok ? 0 : 1;
}
