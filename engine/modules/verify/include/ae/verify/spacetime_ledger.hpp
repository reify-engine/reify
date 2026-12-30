#pragma once
// ae/verify/spacetime_ledger.hpp — 4-Layer Algebraic Spacetime Columnar Ledger & Sub-Millisecond Causal Query Engine.
//   Layer 0: 64-bit word Universe Predicate Skip-Mask
//   Layer 1: Bit-Sliced Temporal Predicate Strips (64 ticks / u64) with Onset & EventuallyWindow bit-parallel operators
//   Layer 2: O(1) Algebraic Prefix-Sum Integral Columns (int64_t, zero overflow) for window mean/rate/Pearson sensitivity
//   Layer 3: 32-tick Checkpoint Anchors (int32_t) + RLE-0 Compressed Deltas (int16_t + lossless overflow escape) + xxh3_64 block hashes
// Zero libm, zero fesetround, cross-compiler 0-bit deterministic (Clang 18 == GCC 13).

#include "ae/core/hash.hpp"
#include "ae/core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ae::verify {

using ae::core::f32;
using ae::core::f64;
using ae::core::i16;
using ae::core::i32;
using ae::core::i64;
using ae::core::u16;
using ae::core::u32;
using ae::core::u64;
using ae::core::u8;
using ae::core::usize;

inline constexpr u32 kLedgerBlockTicks      = 32u;
inline constexpr u32 kLedgerMaxColumns      = 64u;
inline constexpr u32 kLedgerMaxPredicates   = 256u;
inline constexpr i16 kDeltaEscapeSentinel   = static_cast<i16>(-32768);
inline constexpr i16 kDeltaRleZeroSentinel  = static_cast<i16>(-32767);
inline constexpr i32 kDeltaLiteralMin       = -32766;
inline constexpr i32 kDeltaLiteralMax       = 32767;

enum class PredicateOp : u32 {
    Lt = 0u,
    Le = 1u,
    Gt = 2u,
    Ge = 3u,
    Eq = 4u,
    Ne = 5u,
};

struct PredicateRule {
    std::string name;
    u32         col_index   = 0u;
    PredicateOp op          = PredicateOp::Le;
    i32         threshold_q = 0; // Quantized threshold (value * quant_scale)
};

struct PredicateStrip {
    std::string      name;
    std::vector<u64> skip_mask; // Layer 0: ceil(U / 64) words
    std::vector<u64> bits;      // Layer 1: U * ceil(T / 64) words
};

struct CausalQuerySpec {
    std::string onset_predicate;
    std::string target_predicate;
    u32         within_ticks = 12u;
    bool        edge_only    = true; // true: Onset(P) = P & ~(P << 1); false: all active ticks of P
    u32         min_lag      = 1u;   // 0 allows same-tick co-occurrence [t0, t0 + within_ticks]; 1 = strict future [t0+1, ...]
};

struct CausalHit {
    u32 universe   = 0u;
    u32 t0_onset   = 0u;
    u32 t1_target  = 0u;
};

struct CausalQueryResult {
    bool                   ok = true;
    std::string            error_message;
    std::vector<CausalHit> hits;
    u64                    hits_hash_64 = 0ULL;
};

struct ColumnSensitivity {
    u32         col_index                 = 0u;
    std::string col_name;
    f64         pearson_corr              = 0.0;
    f64         counterfactual_z          = 0.0;   // Finite standardized HIT vs non-HIT shift when has_counterfactual_z
    bool        has_counterfactual_z      = false;
    f64         counterfactual_mean_delta = 0.0;   // Raw unstandardized (hit_mean - control_mean) when baseline exists
    bool        has_counterfactual_delta  = false;
    std::string counterfactual_z_reason;           // Empty when finite; "no_non_hit_control" or "zero_within_group_variance"
    f64         mean_pre_window           = 0.0;
    f64         mean_delta_rate           = 0.0;
};

struct SensitivityReport {
    u64                            samples_used                = 0ULL;
    u32                            window_ticks                = 0u;
    u32                            target_col                  = 0u;
    bool                           has_counterfactual_baseline = false;
    u32                            non_hit_control_count       = 0u;
    std::vector<ColumnSensitivity> per_column; // Indexed by col_index [0..C-1]
    std::vector<ColumnSensitivity> ranked;     // Sorted: zero-var separated (|mean_delta| desc), then finite |z| desc, then |pearson| desc
    u64                            sensitivity_hash_64         = 0ULL;
};

struct BifurcationPoint {
    u32  other_universe = 0u;
    u32  first_tick     = 0u;
    u64  column_mask    = 0ULL;
    bool diverged       = false;
};

struct BifurcationMap {
    u32                           ref_universe        = 0u;
    u32                           universes_diverged  = 0u;
    u32                           earliest_div_tick   = 0u;
    std::vector<BifurcationPoint> divergences; // Only diverged sibling universes in ascending universe order
    u64                           bifurcation_hash_64 = 0ULL;
};

struct LedgerStorageStats {
    u64 raw_aos_bytes            = 0ULL;
    u64 rle_delta_bytes          = 0ULL;
    u64 escape_bytes             = 0ULL;
    u64 checkpoint_bytes         = 0ULL;
    u64 index_bytes              = 0ULL; // Layer 0 + Layer 1 + Layer 3 block hashes + offsets
    u64 prefix_sum_bytes         = 0ULL; // Layer 2 int64_t prefix-sum integral
    u64 compressed_stream_bytes  = 0ULL; // rle_delta + escape + checkpoint + index (on-disk / compressed stream)
    u64 total_resident_ram_bytes = 0ULL; // compressed_stream_bytes + prefix_sum_bytes (full in-RAM footprint)
    u64 escape_count             = 0ULL;
    f64 compression_ratio        = 1.0;  // raw_aos_bytes / compressed_stream_bytes
};

// Pure zero-libm rounding float32 -> int32 using f64 precision (exact for all f32 integers up to 2^24, zero UB).
[[nodiscard]] i32 det_round_f32_to_i32(f32 v) noexcept;

// Checked f64 quantization: value * quant_scale rounded to nearest int32 (away from zero on ties).
// Returns false on non-finite input, quant_scale == 0, or int64/int32 representable range overflow.
[[nodiscard]] bool det_quantize_f64_to_i32(f64 value, u32 quant_scale, i32& out_q) noexcept;

// Layer 1 bit-parallel temporal logic primitives (exact across 64-bit word boundaries, arbitrary delta >= 1).
void temporalOnsetBits(const u64* in_words, u32 ticks, u64* out_words) noexcept;
void temporalEventuallyWindowBits(const u64* in_words, u32 ticks, u32 delta, u64* out_words) noexcept;

class SpacetimeLedger {
public:
    // Ingest exact quantized int32_t trajectories: row_major[(u * T + t) * C + c].
    // Guarantees 100% lossless round-trip across the entire [INT32_MIN, INT32_MAX] domain via overflow-safe escapes!
    bool ingestQuantized(u32                             universes,
                         u32                             ticks,
                         u32                             columns,
                         u32                             quant_scale,
                         const std::vector<std::string>& col_names,
                         const i32*                      row_major_values,
                         const std::vector<PredicateRule>& rules = {});

    // Ingest float32 trajectories quantized by quant_scale: row_major[(u * T + t) * C + c].
    bool ingestFloat32(u32                             universes,
                       u32                             ticks,
                       u32                             columns,
                       u32                             quant_scale,
                       const std::vector<std::string>& col_names,
                       const f32*                      row_major_values,
                       const std::vector<PredicateRule>& rules = {});

    // Add a predicate strip after ingest by evaluating a PredicateRule over Layer 2 O(1) values.
    bool addPredicateFromRule(const PredicateRule& rule);

    // Add a raw bit-sliced predicate strip directly (bits.size() == universes * words_per_u).
    bool addPredicateBits(const std::string& name, std::vector<u64> bits);

    // Metadata accessors
    [[nodiscard]] u32                             universes() const noexcept { return universes_; }
    [[nodiscard]] u32                             ticks() const noexcept { return ticks_; }
    [[nodiscard]] u32                             columns() const noexcept { return columns_; }
    [[nodiscard]] u32                             quantScale() const noexcept { return quant_scale_; }
    [[nodiscard]] u32                             wordsPerUniverse() const noexcept { return words_per_u_; }
    [[nodiscard]] u32                             blocksPerUniverse() const noexcept { return blocks_per_u_; }
    [[nodiscard]] const std::vector<std::string>& columnNames() const noexcept { return col_names_; }
    [[nodiscard]] const PredicateStrip*           findPredicate(const std::string& name) const noexcept;
    [[nodiscard]] const std::vector<PredicateStrip>& predicates() const noexcept { return predicates_; }
    [[nodiscard]] LedgerStorageStats              storageStats() const noexcept;

    // Layer 1: Sub-millisecond bit-parallel temporal causal query (`onset -> within_ticks -> target`).
    [[nodiscard]] CausalQueryResult queryCausal(const CausalQuerySpec& spec) const;

    // Layer 2: O(1) Algebraic Prefix-Sum Integral queries (2 memory reads, zero loop, int64_t overflow-proof).
    [[nodiscard]] i32 pointValQ_O1(u32 col, u32 u, u32 t) const noexcept;
    [[nodiscard]] f64 pointVal_O1(u32 col, u32 u, u32 t) const noexcept;
    [[nodiscard]] i64 windowSumQ_O1(u32 col, u32 u, u32 t_start, u32 t_end) const noexcept;
    [[nodiscard]] f64 windowMean_O1(u32 col, u32 u, u32 t_start, u32 t_end) const noexcept;
    [[nodiscard]] f64 windowDeltaRate_O1(u32 col, u32 u, u32 t_start, u32 t_end) const noexcept;

    // Layer 2: O(1)-per-hit Pearson sensitivity ranking across all columns over pre-window [t0 - W, t0].
    [[nodiscard]] SensitivityReport computeSensitivityO1(const std::vector<CausalHit>& hits,
                                                         u32                           window_ticks,
                                                         u32                           target_col,
                                                         bool                          negate_target = false) const;

    // Layer 3: Lossless 32-tick block decode & arbitrary trajectory slice reconstruction.
    [[nodiscard]] u32 decodeBlockQ(u32 col, u32 u, u32 blk, i32* out_32) const noexcept;
    bool              extractTrajectorySliceQ(u32 col, u32 u, u32 t_start, u32 t_end, std::vector<i32>& out) const;
    bool              extractTrajectorySlice(u32 col, u32 u, u32 t_start, u32 t_end, std::vector<f64>& out) const;
    [[nodiscard]] u64 blockHash(u32 u, u32 blk) const noexcept;

    // Layer 3: Fast cross-universe earliest bifurcation tick & column bitmask discovery.
    [[nodiscard]] BifurcationPoint findFirstBifurcation(u32 ref_u, u32 other_u) const noexcept;
    [[nodiscard]] BifurcationMap   findAllBifurcations(u32 ref_u) const;

    // Binary serialization/deserialization ("AELG0001" + xxh3_64 integrity checksum).
    bool saveBinary(const std::string& path) const;
    bool loadBinary(const std::string& path);

    // Deterministic synthetic multiverse builder (8 numeric columns + threshold predicates).
    static SpacetimeLedger buildDemoMultiverse(u32 universes, u32 ticks, u64 seed = 0x123456789ABCDEF0ULL);

private:
    u32                      universes_   = 0u;
    u32                      ticks_       = 0u;
    u32                      columns_     = 0u;
    u32                      quant_scale_ = 256u;
    u32                      words_per_u_ = 0u;
    u32                      blocks_per_u_= 0u;
    u32                      skip_words_  = 0u;
    std::vector<std::string> col_names_;

    // Layer 0 & Layer 1
    std::vector<PredicateStrip> predicates_;

    // Layer 2: [col][u][t + 1] (i64 cumulative sum of quantized values)
    std::vector<i64> prefix_integral_;

    // Layer 3: 32-tick anchors + RLE-0 compressed i16 deltas + lossless i32 overflow escapes + xxh3_64 block hashes
    std::vector<i32> checkpoints_;
    std::vector<i16> rle_deltas_;
    std::vector<i32> escape_values_;
    std::vector<u32> block_rle_offsets_;
    std::vector<u32> block_esc_offsets_;
    std::vector<u64> block32_hashes_;
};

} // namespace ae::verify
