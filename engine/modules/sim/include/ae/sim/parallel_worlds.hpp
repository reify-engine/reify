#pragma once
// Game-agnostic 256-Lane SoA + Explicit x86_64 AVX2 8-lane Parallel Batch Simulation Engine.
// P1-01 & P0-03 fixes:
//   - Zero game-specific vocabulary in engine/ (generic multi-entity kinematic + interaction lanes)
//   - Zero implicit compiler padding (-Wpadded clean in Clang 18 & GCC 13)
//   - Explicit LE hashing (padding-free), 100% Scalar == AVX2 and 1T == 4T == 8T bit-exact parity.

#include "ae/core/hash.hpp"
#include "ae/core/types.hpp"

namespace ae::sim {

inline constexpr core::usize kBatchLanes  = 256;
inline constexpr core::usize kBatchAgents = 16;
inline constexpr core::usize kSimdWidth   = 8;
inline constexpr core::usize kBatchBlocks = kBatchLanes / kSimdWidth; // 32 blocks of 8 lanes

struct SimLaneConfig {
    core::f32 dt                  = 0.05f;
    core::f32 bound_half          = 16.0f;
    core::f32 primary_speed       = 6.8f;
    core::f32 interact_range_sq   = 3.4f * 3.4f;
    core::f32 interact_delta      = 28.0f;
    core::f32 impulse_dist        = 1.5f;
    core::f32 agent_speed         = 3.2f;
    core::f32 agent_reach_sq      = 1.4f * 1.4f;
    core::f32 agent_delta         = 9.0f;
    core::u32 slot0_kinematic     = 1; // Invariant: slot 0 is kinematic (displacement forbidden)
};
AE_ASSERT_DETERMINISTIC_POD(SimLaneConfig);
static_assert(sizeof(SimLaneConfig) == 40, "SimLaneConfig must have zero implicit padding");

// Single canonical lane state (source for O(1) Fork-256). 320B = 5*64, ZERO implicit padding.
struct alignas(64) SingleLanePod {
    core::f32 primary_x        = 0.0f;
    core::f32 primary_z        = 0.0f;
    core::f32 primary_val      = 120.0f;
    core::i32 primary_cooldown = 0;
    core::u32 active           = 0xFFFFFFFFu;
    core::u32 rng_state        = 1u;
    core::u32 tick             = 0u;
    core::u32 cleared          = 0u;
    core::f32 accum_out        = 0.0f;
    core::f32 accum_in         = 0.0f;
    core::u32 invariant_viol   = 0u;
    core::u32 _pad0            = 0u;
    core::f32 agent_x[kBatchAgents]{};
    core::f32 agent_z[kBatchAgents]{};
    core::f32 agent_val[kBatchAgents]{};
    core::i32 agent_cd[kBatchAgents]{};
    core::u32 _tail_pad[4]{}; // Explicit 16B tail pad -> 320B (64B multiple)
};
AE_ASSERT_DETERMINISTIC_POD(SingleLanePod);
static_assert(sizeof(SingleLanePod) == 320, "SingleLanePod must be 320B with zero implicit padding");

// 256-Lane 64-byte aligned Structure-of-Arrays (SoA) batch.
struct alignas(64) LaneBatch256 {
    alignas(64) core::f32 primary_x[kBatchLanes]{};
    alignas(64) core::f32 primary_z[kBatchLanes]{};
    alignas(64) core::f32 primary_val[kBatchLanes]{};
    alignas(64) core::i32 primary_cooldown[kBatchLanes]{};
    alignas(64) core::u32 active[kBatchLanes]{};
    alignas(64) core::u32 rng_state[kBatchLanes]{};
    alignas(64) core::u32 lane_tick[kBatchLanes]{};
    alignas(64) core::u32 cleared[kBatchLanes]{};
    alignas(64) core::f32 accum_out[kBatchLanes]{};
    alignas(64) core::f32 accum_in[kBatchLanes]{};
    alignas(64) core::u32 invariant_viol[kBatchLanes]{};

    alignas(64) core::f32 agent_x[kBatchAgents][kBatchLanes]{};
    alignas(64) core::f32 agent_z[kBatchAgents][kBatchLanes]{};
    alignas(64) core::f32 agent_val[kBatchAgents][kBatchLanes]{};
    alignas(64) core::i32 agent_cd[kBatchAgents][kBatchLanes]{};

    SimLaneConfig cfg{};
    core::u32 _tail_pad[6]{}; // Explicit 24B tail pad -> 64B multiple
};
AE_ASSERT_DETERMINISTIC_POD(LaneBatch256);
static_assert(sizeof(LaneBatch256) % 64 == 0, "LaneBatch256 must be cache-line multiple");

struct StepStats {
    core::u64 blocks_evaluated     = 0;
    core::u64 blocks_skipped       = 0;
    core::u64 active_lane_ticks    = 0; // Strictly counts active lanes executed (never skipped lanes!)
};
static_assert(sizeof(StepStats) == 24, "StepStats must have zero implicit padding");

struct MultiBatchResult {
    core::u64 aggregate_xxh3_hash  = 0;
    core::u64 aggregate_fnv1a_hash = 0;
    core::u64 active_lane_ticks    = 0;
    core::u64 blocks_evaluated     = 0;
    core::u64 blocks_skipped       = 0;
    core::u32 total_invariant_viol = 0;
    core::u32 _pad0                = 0;
};
static_assert(sizeof(MultiBatchResult) == 48, "MultiBatchResult must have zero implicit padding");

void init_batch_256(LaneBatch256& batch, core::u64 master_seed, const SimLaneConfig& cfg = SimLaneConfig{}) noexcept;
void init_single_lane(SingleLanePod& lane, core::u64 seed, const SimLaneConfig& cfg = SimLaneConfig{}) noexcept;
void fork_256_from_single(const SingleLanePod& src, LaneBatch256& dst, core::u64 branch_seed_base,
                          const SimLaneConfig& cfg = SimLaneConfig{}) noexcept;
[[nodiscard]] bool extract_lane_checked(const LaneBatch256& src, core::usize lane_idx, SingleLanePod& dst) noexcept;
void extract_lane(const LaneBatch256& src, core::usize lane_idx, SingleLanePod& dst) noexcept;

void step_batch_scalar(LaneBatch256& batch, core::u32 global_tick, StepStats* stats = nullptr) noexcept;
void step_batch_avx2(LaneBatch256& batch, core::u32 global_tick, StepStats* stats = nullptr) noexcept;
void step_batch_neon(LaneBatch256& batch, core::u32 global_tick, StepStats* stats = nullptr) noexcept;
void step_batch_simd(LaneBatch256& batch, core::u32 global_tick, StepStats* stats = nullptr) noexcept;

[[nodiscard]] core::u64 hash_batch_256(const LaneBatch256& batch) noexcept;

[[nodiscard]] bool run_multi_batch_mt_checked(LaneBatch256* batches, core::usize num_batches,
                                              core::u32 num_ticks, core::u32 num_threads,
                                              MultiBatchResult& out_res,
                                              bool use_avx2 = true) noexcept;
MultiBatchResult run_multi_batch_mt(LaneBatch256* batches, core::usize num_batches,
                                    core::u32 num_ticks, core::u32 num_threads,
                                    bool use_avx2 = true) noexcept;

} // namespace ae::sim
