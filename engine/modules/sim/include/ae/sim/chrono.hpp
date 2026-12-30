#pragma once
// ae/sim/chrono.hpp — Zero-Byte-Snapshot Bit-Exact Reversible Integer Symplectic Time Field
// & Local Time Dilation Bubbles (`ae::sim::chrono`).
//
// Guarantees & Scope Boundary:
//   - Zero history/snapshot bytes (history_bytes() == 0) in zero-bubble uniform-rate conservative
//     symplectic mode: forward T ticks followed by backward T ticks recovers initial
//     (pos_q, vel_q, phase_acc_q16) with 0-bit error via exact modular integer symplectic
//     shear maps in Z / 2^64 Z.
//   - When spatial TimeDilationBubble regions are enabled, sparse 16-byte BoundaryCrossing records
//     are appended ONLY when a body transitions between different bubble rates, ensuring bit-exact
//     reversal across discontinuous bubble boundaries (reported accurately by history_bytes()).
//   - Scope boundary: reversible shear maps apply strictly to conservative modular integer symplectic
//     state (ChronoBodyState + conservative ElasticSpring couplings). Arbitrary lossy/irreversible
//     game rules (e.g., entity destruction, clamping, branching state machines) require explicit
//     snapshots or WAL logs (`ae::session::StepperV3` / `ae::sim::RollbackRing`).
//   - Overflow-free & UB-free across the entire int64_t range (promoted via __int128 / uint64_t wrap).
//   - Zero libm transcendental calls, zero floating-point rounding drift, zero per-tick heap allocations.
//   - 0-bit identical across 1T == 8T == 16T and Clang 18 == GCC 13 == ASan+UBSan == ARM64 AppleClang.

#include "ae/core/types.hpp"

#include <vector>

namespace ae::sim::chrono {

inline constexpr core::i64 kChronoOneQ32 = core::i64{1} << 32; // 1.0 meter in Q32.32
inline constexpr core::u32 kChronoOneQ16 = core::u32{1} << 16; // 1.0x time rate in Q16.16

enum class TimeBubbleShape : core::u32 {
    Sphere = 0u,
    Box    = 1u,
};

// Local spatial time-dilation region (64B POD, zero implicit padding).
// rate_q16 == 0      -> complete temporal freeze dome (0 substeps, 0 state explosion)
// rate_q16 == 16384  -> 0.25x slow pocket
// rate_q16 == 65536  -> 1.0x normal coordinate time
// rate_q16 == 131072 -> 2.0x accelerated zone
struct TimeDilationBubble {
    core::i64 center_x_q32 = 0;
    core::i64 center_y_q32 = 0;
    core::i64 center_z_q32 = 0;
    core::i64 half_x_q32   = 0; // Sphere radius or Box half-extent X (Q32.32)
    core::i64 half_y_q32   = 0; // Box half-extent Y (Q32.32)
    core::i64 half_z_q32   = 0; // Box half-extent Z (Q32.32)
    core::u32 shape        = 0u; // TimeBubbleShape
    core::u32 rate_q16     = kChronoOneQ16;
    core::u32 enabled      = 1u;
    core::u32 priority     = 0u; // Higher priority wins on overlap; ties resolved by later index
};
AE_ASSERT_DETERMINISTIC_POD(TimeDilationBubble);
static_assert(sizeof(TimeDilationBubble) == 64, "TimeDilationBubble must be 64B with zero implicit padding");

// Conservative integer force-field parameters (32B POD, zero implicit padding).
struct ChronoForceConfig {
    core::i64 gravity_y_q32     = -(core::i64{1} << 21); // -g * dt^2 in Q32.32
    core::i64 max_force_q32     = (core::i64{1} << 46);  // Symmetric saturation cap in Q32.32
    core::u32 linear_shift      = 11u;                   // Linear restoring stiffness right-shift
    core::u32 anharmonic_shift  = 10u;                   // Cubic anharmonic right-shift
    core::u32 force_scale_shift = 4u;                    // Final restoring force right-shift
    core::u32 max_rate_q16      = (16u << 16);           // Maximum local time dilation rate (16.0x)
};
AE_ASSERT_DETERMINISTIC_POD(ChronoForceConfig);
static_assert(sizeof(ChronoForceConfig) == 32, "ChronoForceConfig must be 32B with zero implicit padding");

// Pairwise conservative integer elastic coupling between two bodies (16B POD, zero implicit padding).
// Pure function of positions (q[body_a], q[body_b]) -> preserves 0-bit exact symplectic bijection.
struct ElasticSpring {
    core::u32 body_a          = 0u;
    core::u32 body_b          = 0u;
    core::u32 stiffness_shift = 12u; // Spring force = (q_b - q_a) >> stiffness_shift
    core::u32 _pad0           = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(ElasticSpring);
static_assert(sizeof(ElasticSpring) == 16, "ElasticSpring must be 16B with zero implicit padding");

// Per-body state view (56B POD, zero implicit padding).
struct ChronoBodyState {
    core::i64 pos_q[3]{};       // Position in Q32.32 meters
    core::i64 vel_q[3]{};       // Momentum / displacement per substep (v * dt) in Q32.32
    core::i64 phase_acc_q16 = 0; // Proper-time phase accumulator in Q16.16
};
AE_ASSERT_DETERMINISTIC_POD(ChronoBodyState);
static_assert(sizeof(ChronoBodyState) == 56, "ChronoBodyState must be 56B with zero implicit padding");

// Deterministic step telemetry (24B POD, zero implicit padding).
struct ChronoStepStats {
    core::u64 ticks_executed    = 0u;
    core::u64 total_substeps    = 0u;
    core::u64 frozen_body_ticks = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(ChronoStepStats);
static_assert(sizeof(ChronoStepStats) == 24, "ChronoStepStats must be 24B with zero implicit padding");

// Spatial field of spherical and box-shaped local time dilation bubbles (Q16.16).
class TimeDilationField {
public:
    void set_default_rate_q16(core::u32 rate_q16) noexcept { default_rate_q16_ = rate_q16; }
    [[nodiscard]] core::u32 default_rate_q16() const noexcept { return default_rate_q16_; }

    void clear_bubbles() noexcept { bubbles_.clear(); }
    void reserve_bubbles(core::usize cap) { bubbles_.reserve(cap); }

    core::usize add_bubble(const TimeDilationBubble& bubble) {
        const core::usize idx = bubbles_.size();
        bubbles_.push_back(bubble);
        return idx;
    }

    bool set_bubble_enabled(core::usize idx, bool enabled) noexcept {
        if (idx >= bubbles_.size()) return false;
        bubbles_[idx].enabled = enabled ? 1u : 0u;
        return true;
    }

    bool set_bubble_rate_q16(core::usize idx, core::u32 rate_q16) noexcept {
        if (idx >= bubbles_.size()) return false;
        bubbles_[idx].rate_q16 = rate_q16;
        return true;
    }

    [[nodiscard]] const std::vector<TimeDilationBubble>& bubbles() const noexcept { return bubbles_; }
    [[nodiscard]] bool has_active_bubbles() const noexcept;

    // Overflow-free point-in-bubble test across full int64_t coordinate space.
    [[nodiscard]] static bool bubble_contains(const TimeDilationBubble& b,
                                              core::i64 x_q32,
                                              core::i64 y_q32,
                                              core::i64 z_q32) noexcept;

    // Evaluates local Q16.16 time rate at (x, y, z), clamped to [0, max_rate_q16].
    [[nodiscard]] core::u32 sample_rate_q16(core::i64 x_q32,
                                            core::i64 y_q32,
                                            core::i64 z_q32,
                                            core::u32 max_rate_q16 = (16u << 16)) const noexcept;

private:
    core::u32                       default_rate_q16_ = kChronoOneQ16;
    std::vector<TimeDilationBubble> bubbles_;
};

// Zero-byte-history bit-exact reversible integer symplectic world (SoA layout).
// Forward shear map (Kick-Drift):
//   p' = p + F(q)  (mod 2^64)
//   q' = q + p'    (mod 2^64)
// Backward shear map (exact algebraic inverse):
//   q  = q' - p'   (mod 2^64)
//   p  = p' - F(q) (mod 2^64)
class ReversibleChronoWorld {
public:
    // Initializes `body_count` bodies with deterministic PRNG state in Q32.32.
    // All SoA buffers are allocated here; subsequent step_forward/step_backward perform 0 allocations.
    void init(core::usize body_count,
              core::u64 seed = 0x123456789ABCDEF0ULL,
              const ChronoForceConfig& cfg = ChronoForceConfig{});

    // Resizes SoA arrays to `body_count` zero-initialized bodies and resets tick to 0.
    void resize(core::usize body_count);
    void clear() noexcept;

    void set_config(const ChronoForceConfig& cfg) noexcept { cfg_ = cfg; }
    [[nodiscard]] const ChronoForceConfig& config() const noexcept { return cfg_; }

    [[nodiscard]] TimeDilationField&       time_field() noexcept { return time_field_; }
    [[nodiscard]] const TimeDilationField& time_field() const noexcept { return time_field_; }

    void clear_springs() noexcept { springs_.clear(); }
    void add_spring(const ElasticSpring& spring) { springs_.push_back(spring); }
    [[nodiscard]] const std::vector<ElasticSpring>& springs() const noexcept { return springs_; }

    bool set_body(core::usize idx, const ChronoBodyState& state) noexcept;
    [[nodiscard]] bool get_body(core::usize idx, ChronoBodyState& out_state) const noexcept;

    // Pure overflow-free conservative integer force evaluator F(q).
    static void eval_conservative_force(core::i64 x_q32,
                                        core::i64 y_q32,
                                        core::i64 z_q32,
                                        const ChronoForceConfig& cfg,
                                        core::i64& out_fx,
                                        core::i64& out_fy,
                                        core::i64& out_fz) noexcept;

    // Advances world forward by `num_ticks` using `num_threads` workers (clamped to [1, kThreadPoolMaxWorkers]).
    // Allocates 0 history bytes in zero-bubble mode; records sparse boundary crossings when bubbles are active.
    void step_forward(core::u32 num_ticks = 1u,
                      core::u32 num_threads = 1u,
                      ChronoStepStats* stats = nullptr);

    // Rewinds world backward by `num_ticks` using exact inverse shear maps (num_threads clamped to [1, kThreadPoolMaxWorkers]).
    void step_backward(core::u32 num_ticks = 1u,
                       core::u32 num_threads = 1u,
                       ChronoStepStats* stats = nullptr);

    // CamelCase convenience aliases.
    void stepForward(core::u32 num_ticks = 1u,
                     core::u32 num_threads = 1u,
                     ChronoStepStats* stats = nullptr) {
        step_forward(num_ticks, num_threads, stats);
    }
    void stepBackward(core::u32 num_ticks = 1u,
                      core::u32 num_threads = 1u,
                      ChronoStepStats* stats = nullptr) {
        step_backward(num_ticks, num_threads, stats);
    }

    // Explicit Little-Endian XXH3-64 state hash over all positions, velocities, and phase accumulators.
    // Performs 0 heap allocations and is 0-bit identical across threads, compilers, and ISAs.
    [[nodiscard]] core::u64 state_hash() const noexcept;

    [[nodiscard]] core::i64   tick() const noexcept { return tick_; }
    [[nodiscard]] core::usize body_count() const noexcept { return qx_.size(); }
    [[nodiscard]] core::usize history_bytes() const noexcept {
        return crossings_.size() * sizeof(BoundaryCrossing);
    }
    [[nodiscard]] core::usize state_bytes() const noexcept;

    // Read-only SoA array accessors.
    [[nodiscard]] const core::i64* pos_x() const noexcept { return qx_.data(); }
    [[nodiscard]] const core::i64* pos_y() const noexcept { return qy_.data(); }
    [[nodiscard]] const core::i64* pos_z() const noexcept { return qz_.data(); }
    [[nodiscard]] const core::i64* vel_x() const noexcept { return vx_.data(); }
    [[nodiscard]] const core::i64* vel_y() const noexcept { return vy_.data(); }
    [[nodiscard]] const core::i64* vel_z() const noexcept { return vz_.data(); }
    [[nodiscard]] const core::i64* phase_acc_q16() const noexcept { return phase_q16_.data(); }

private:
    struct BoundaryCrossing {
        core::i64 post_tick     = 0;
        core::u32 body_idx      = 0u;
        core::u32 prev_rate_q16 = 0u;
    };
    static_assert(sizeof(BoundaryCrossing) == 16, "BoundaryCrossing must be 16B");

    void apply_springs_kick(bool forward, const core::u32* active_substeps = nullptr) noexcept;

    ChronoForceConfig             cfg_{};
    TimeDilationField             time_field_{};
    std::vector<ElasticSpring>    springs_;
    std::vector<BoundaryCrossing> crossings_;
    std::vector<core::u32>        scratch_rates_;
    std::vector<core::u32>        scratch_substeps_;

    // Contiguous SoA state arrays (0 snapshot / history buffers exist).
    std::vector<core::i64> qx_;
    std::vector<core::i64> qy_;
    std::vector<core::i64> qz_;
    std::vector<core::i64> vx_;
    std::vector<core::i64> vy_;
    std::vector<core::i64> vz_;
    std::vector<core::i64> phase_q16_;

    core::i64 tick_ = 0;
};

} // namespace ae::sim::chrono
