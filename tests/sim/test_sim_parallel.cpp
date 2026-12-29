// Game-agnostic 256-lane parallel batch determinism test (P1-01 & P0-03)

#include "ae/sim/parallel_worlds.hpp"
#include "ae/sim/snapshot.hpp"
#include "ae/sim/world_view.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

using namespace ae::core;
using namespace ae::sim;

int main() {
    bool ok = true;

    // 1. Scalar == AVX2 bit-exact parity across 256 lanes * 240 ticks
    LaneBatch256 b_scalar{}, b_avx2{};
    init_batch_256(b_scalar, 20261227ULL);
    init_batch_256(b_avx2, 20261227ULL);

    StepStats st_s{}, st_a{};
    for (u32 t = 0; t < 240; ++t) {
        step_batch_scalar(b_scalar, t, &st_s);
        step_batch_avx2(b_avx2, t, &st_a);
    }
    const u64 h_scalar = hash_batch_256(b_scalar);
    const u64 h_avx2   = hash_batch_256(b_avx2);
    const bool scalar_avx2_match = (h_scalar == h_avx2) && (st_s.active_lane_ticks == st_a.active_lane_ticks);
    if (!scalar_avx2_match) ok = false;

    // 2. Fork-256 branching & lane extraction
    SingleLanePod root{};
    init_single_lane(root, 7777ULL);
    LaneBatch256 forked{};
    fork_256_from_single(root, forked, 9999ULL);
    for (u32 t = 0; t < 60; ++t) step_batch_avx2(forked, t);
    SingleLanePod lane0{}, lane1{};
    extract_lane(forked, 0, lane0);
    extract_lane(forked, 1, lane1);
    const bool fork_diverged = (lane0.rng_state != lane1.rng_state);
    if (!fork_diverged) ok = false;

    // 3. 1T == 4T == 8T bit-exact parity over 16 batches (4,096 lanes) * 120 ticks
    constexpr usize kNumBatches = 16;
    constexpr u32 kTicks = 120;
    auto run_mt = [&](u32 threads) {
        std::vector<LaneBatch256> batches(kNumBatches);
        for (usize b = 0; b < kNumBatches; ++b) {
            init_batch_256(batches[b], 10000ULL + static_cast<u64>(b) * 1337ULL);
        }
        return run_multi_batch_mt(batches.data(), batches.size(), kTicks, threads, true);
    };

    const auto t0 = std::chrono::steady_clock::now();
    const MultiBatchResult r1 = run_mt(1);
    const auto t1 = std::chrono::steady_clock::now();
    const MultiBatchResult r4 = run_mt(4);
    const MultiBatchResult r8 = run_mt(8);
    const auto t2 = std::chrono::steady_clock::now();

    const bool mt_match =
        (r1.aggregate_xxh3_hash == r4.aggregate_xxh3_hash) &&
        (r1.aggregate_xxh3_hash == r8.aggregate_xxh3_hash) &&
        (r1.active_lane_ticks == r8.active_lane_ticks);
    if (!mt_match) ok = false;

    const f64 ms_1t = std::chrono::duration<f64, std::milli>(t1 - t0).count();
    const f64 ms_8t = std::chrono::duration<f64, std::milli>(t2 - t1).count() * 0.5;

    std::printf(
        "{\"test\":\"test_sim_parallel\","
        "\"scalar_avx2_match\":%s,"
        "\"fork_diverged\":%s,"
        "\"mt_1t_4t_8t_match\":%s,"
        "\"active_lane_ticks\":%llu,"
        "\"blocks_evaluated\":%llu,"
        "\"blocks_skipped\":%llu,"
        "\"ms_1t\":%.3f,"
        "\"ms_8t_est\":%.3f,"
        "\"aggregate_xxh3_hash\":\"0x%016llx\","
        "\"ok\":%s}\n",
        scalar_avx2_match ? "true" : "false",
        fork_diverged ? "true" : "false",
        mt_match ? "true" : "false",
        static_cast<unsigned long long>(r1.active_lane_ticks),
        static_cast<unsigned long long>(r1.blocks_evaluated),
        static_cast<unsigned long long>(r1.blocks_skipped),
        ms_1t, ms_8t,
        static_cast<unsigned long long>(r1.aggregate_xxh3_hash),
        ok ? "true" : "false"
    );
    return ok ? 0 : 1;
}
