// engine/modules/verify/src/verify/spacetime_ledger.cpp
// 4-Layer Algebraic Spacetime Columnar Ledger & Sub-Millisecond Causal Query Engine implementation.
// Strictly ZERO libm calls and ZERO fenv/fesetround usage.

#include "ae/verify/spacetime_ledger.hpp"
#include "ae/verify/affine_prover.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

inline constexpr u8  kLedgerMagic[8] = {'A', 'E', 'L', 'G', '0', '0', '0', '1'};
inline constexpr u64 kLedgerHashSeed = 0x57AC371E00000001ULL;

inline void appendLeU32(std::vector<u8>& buf, u32 v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<u8>((v >> (i * 8)) & 0xFFu));
}

inline void appendLeU64(std::vector<u8>& buf, u64 v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<u8>((v >> (i * 8)) & 0xFFULL));
}

inline void appendLeI32(std::vector<u8>& buf, i32 v) {
    appendLeU32(buf, static_cast<u32>(v));
}

inline void appendLeI64(std::vector<u8>& buf, i64 v) {
    appendLeU64(buf, static_cast<u64>(v));
}

inline void appendLeF64(std::vector<u8>& buf, f64 v) {
    const f64 c = is_nan_f64(v) ? canonical_qnan_f64() : ae::core::canonical_zero_f64(v);
    appendLeU64(buf, std::bit_cast<u64>(c));
}

inline bool evalPredicateQ(i32 val_q, PredicateOp op, i32 thresh_q) noexcept {
    switch (op) {
        case PredicateOp::Lt: return val_q <  thresh_q;
        case PredicateOp::Le: return val_q <= thresh_q;
        case PredicateOp::Gt: return val_q >  thresh_q;
        case PredicateOp::Ge: return val_q >= thresh_q;
        case PredicateOp::Eq: return val_q == thresh_q;
        case PredicateOp::Ne: return val_q != thresh_q;
    }
    return false;
}

inline u64 lastWordMask(u32 ticks) noexcept {
    const u32 rem = ticks & 63u;
    return (rem == 0u) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

// Shifts a multi-word bitset right by `shift_bits` (i.e. out[t] = in[t + shift_bits], 0 beyond ticks).
// Completely UB-free for ANY shift_bits >= 0 (never shifts u64 by 64).
inline void shiftRightBitset(const u64* in_words, u32 word_count, u32 shift_bits, u64* out_words) noexcept {
    if (shift_bits == 0u) {
        for (u32 w = 0; w < word_count; ++w) out_words[w] = in_words[w];
        return;
    }
    const u32 ws = shift_bits >> 6u;
    const u32 bs = shift_bits & 63u;
    for (u32 w = 0; w < word_count; ++w) {
        if (w + ws >= word_count) {
            out_words[w] = 0ULL;
        } else if (bs == 0u) {
            out_words[w] = in_words[w + ws];
        } else {
            const u64 lo = in_words[w + ws] >> bs;
            const u64 hi = (w + ws + 1u < word_count) ? (in_words[w + ws + 1u] << (64u - bs)) : 0ULL;
            out_words[w] = lo | hi;
        }
    }
}

inline u64 splitmix64(u64& s) noexcept {
    u64 z = (s += 0x9E3779B97F4A7C15ULL);
    z     = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z     = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

// Little-endian binary reader/writer helpers for saveBinary/loadBinary.
class BinWriter {
public:
    std::vector<u8> bytes;

    void u8v(u8 v) { bytes.push_back(v); }
    void u32v(u32 v) { appendLeU32(bytes, v); }
    void u64v(u64 v) { appendLeU64(bytes, v); }
    void i16v(i16 v) {
        const u16 u = static_cast<u16>(v);
        bytes.push_back(static_cast<u8>(u & 0xFFu));
        bytes.push_back(static_cast<u8>((u >> 8u) & 0xFFu));
    }
    void i32v(i32 v) { appendLeI32(bytes, v); }
    void i64v(i64 v) { appendLeI64(bytes, v); }
    void str(const std::string& s) {
        u32v(static_cast<u32>(s.size()));
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
};

class BinReader {
public:
    const u8* data = nullptr;
    usize     size = 0u;
    usize     pos  = 0u;

    bool readBytes(void* dst, usize n) noexcept {
        if (pos > size || n > size - pos) return false;
        if (n > 0u) std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }
    bool u32v(u32& out) noexcept {
        u8 b[4];
        if (!readBytes(b, 4u)) return false;
        out = static_cast<u32>(b[0]) | (static_cast<u32>(b[1]) << 8u) |
              (static_cast<u32>(b[2]) << 16u) | (static_cast<u32>(b[3]) << 24u);
        return true;
    }
    bool u64v(u64& out) noexcept {
        u8 b[8];
        if (!readBytes(b, 8u)) return false;
        out = 0ULL;
        for (int i = 0; i < 8; ++i) out |= (static_cast<u64>(b[i]) << (i * 8));
        return true;
    }
    bool i16v(i16& out) noexcept {
        u8 b[2];
        if (!readBytes(b, 2u)) return false;
        const u16 u = static_cast<u16>(static_cast<u16>(b[0]) | (static_cast<u16>(b[1]) << 8u));
        out         = static_cast<i16>(u);
        return true;
    }
    bool i32v(i32& out) noexcept {
        u32 u = 0u;
        if (!u32v(u)) return false;
        out = static_cast<i32>(u);
        return true;
    }
    bool i64v(i64& out) noexcept {
        u64 u = 0ULL;
        if (!u64v(u)) return false;
        out = static_cast<i64>(u);
        return true;
    }
    bool str(std::string& out, u32 max_len = 65536u) {
        u32 len = 0u;
        if (!u32v(len) || len > max_len || len > size - pos) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), len);
        pos += len;
        return true;
    }
};

} // namespace

// ============================================================================
// Pure Integer Rounding & Layer 1 Bit-Parallel Temporal Operators
// ============================================================================
i32 det_round_f32_to_i32(f32 v) noexcept {
    // Perform rounding in f64 so f32 integers in [2^23, 2^24] (e.g. 8388609) do not suffer
    // f32 (v + 0.5f) RN-even drift to 8388610.
    const f64 d = static_cast<f64>(v);
    if (!is_finite_f64(d)) return 0;
    if (d >= 2147483647.0) return std::numeric_limits<i32>::max();
    if (d <= -2147483648.0) return std::numeric_limits<i32>::min();
    const i64 r = (d >= 0.0) ? static_cast<i64>(d + 0.5) : static_cast<i64>(d - 0.5);
    if (r >= static_cast<i64>(std::numeric_limits<i32>::max())) return std::numeric_limits<i32>::max();
    if (r <= static_cast<i64>(std::numeric_limits<i32>::min())) return std::numeric_limits<i32>::min();
    return static_cast<i32>(r);
}

bool det_quantize_f64_to_i32(f64 value, u32 quant_scale, i32& out_q) noexcept {
    if (!is_finite_f64(value) || quant_scale == 0u) return false;
    const f64 scaled = value * static_cast<f64>(quant_scale);
    if (!is_finite_f64(scaled)) return false;
    // Explicit int64_t & int32_t range guard before integer cast (zero UB).
    constexpr f64 kMaxRounded = 2147483647.5;  // rounds to 2147483648 -> exceeds INT32_MAX
    constexpr f64 kMinRounded = -2147483648.5; // rounds to -2147483649 -> below INT32_MIN
    if (scaled >= kMaxRounded || scaled <= kMinRounded) return false;
    const i64 r = (scaled >= 0.0) ? static_cast<i64>(scaled + 0.5) : static_cast<i64>(scaled - 0.5);
    if (r > static_cast<i64>(std::numeric_limits<i32>::max()) ||
        r < static_cast<i64>(std::numeric_limits<i32>::min())) {
        return false;
    }
    out_q = static_cast<i32>(r);
    return true;
}

void temporalOnsetBits(const u64* in_words, u32 ticks, u64* out_words) noexcept {
    if (ticks == 0u || !in_words || !out_words) return;
    const u32 wc      = (ticks + 63u) >> 6u;
    const u64 lmask   = lastWordMask(ticks);
    u64       prev_ms = 0ULL;
    for (u32 w = 0; w < wc; ++w) {
        const u64 cur     = (w + 1u == wc) ? (in_words[w] & lmask) : in_words[w];
        const u64 shifted = (cur << 1u) | prev_ms;
        prev_ms           = cur >> 63u;
        out_words[w]      = cur & ~shifted;
    }
}

void temporalEventuallyWindowBits(const u64* in_words, u32 ticks, u32 delta, u64* out_words) noexcept {
    if (ticks == 0u || !in_words || !out_words) return;
    const u32 wc = (ticks + 63u) >> 6u;
    for (u32 w = 0; w < wc; ++w) out_words[w] = 0ULL;
    if (delta == 0u || ticks <= 1u) return;

    const u32 eff_delta = std::min<u32>(delta, ticks - 1u);
    const u64 lmask     = lastWordMask(ticks);

    // Small stack-allocated fast path for T <= 4096 ticks (64 words) to keep sub-microsecond latency!
    constexpr u32 kStackWords = 64u;
    u64           s_clean[kStackWords];
    u64           s_pow[kStackWords];
    u64           s_tmp[kStackWords];

    std::vector<u64> h_clean, h_pow, h_tmp;
    u64*             clean = s_clean;
    u64*             pow_r = s_pow;
    u64*             tmp   = s_tmp;

    if (wc > kStackWords) {
        h_clean.resize(wc);
        h_pow.resize(wc);
        h_tmp.resize(wc);
        clean = h_clean.data();
        pow_r = h_pow.data();
        tmp   = h_tmp.data();
    }

    for (u32 w = 0; w < wc; ++w) {
        clean[w] = (w + 1u == wc) ? (in_words[w] & lmask) : in_words[w];
    }

    // Binary doubling over [1..eff_delta]: O(wc * log2(eff_delta)) word operations!
    // pow_r initially represents shift_right(clean, 1) covering [1..1].
    shiftRightBitset(clean, wc, 1u, pow_r);

    u32 covered = 0u;
    u32 step    = 1u;
    while (step <= eff_delta) {
        if ((eff_delta & step) != 0u) {
            shiftRightBitset(pow_r, wc, covered, tmp);
            for (u32 w = 0; w < wc; ++w) out_words[w] |= tmp[w];
            covered += step;
        }
        if (step > eff_delta / 2u) break;
        shiftRightBitset(pow_r, wc, step, tmp);
        for (u32 w = 0; w < wc; ++w) pow_r[w] |= tmp[w];
        step <<= 1u;
    }

    out_words[wc - 1u] &= lmask;
}

// ============================================================================
// SpacetimeLedger Ingest (4-Layer Encoding with Lossless RLE-0 + Overflow Escape + xxh3_64)
// ============================================================================
bool SpacetimeLedger::ingestQuantized(u32                               universes,
                                      u32                               ticks,
                                      u32                               columns,
                                      u32                               quant_scale,
                                      const std::vector<std::string>&   col_names,
                                      const i32*                        row_major_values,
                                      const std::vector<PredicateRule>& rules) {
    if (universes == 0u || ticks == 0u || columns == 0u || columns > kLedgerMaxColumns ||
        quant_scale == 0u || !row_major_values || rules.size() > kLedgerMaxPredicates) {
        return false;
    }

    universes_    = universes;
    ticks_        = ticks;
    columns_      = columns;
    quant_scale_  = quant_scale;
    words_per_u_  = (ticks + 63u) >> 6u;
    blocks_per_u_ = (ticks + kLedgerBlockTicks - 1u) / kLedgerBlockTicks;
    skip_words_   = (universes + 63u) >> 6u;

    col_names_.resize(columns);
    for (u32 c = 0; c < columns; ++c) {
        col_names_[c] = (c < col_names.size() && !col_names[c].empty())
            ? col_names[c]
            : ("col_" + std::to_string(c));
    }

    const usize total_blocks_per_col = static_cast<usize>(universes_) * blocks_per_u_;
    const usize total_blocks_all     = static_cast<usize>(columns_) * total_blocks_per_col;

    // Layer 2: O(1) int64_t prefix-sum integral
    prefix_integral_.assign(static_cast<usize>(columns_) * universes_ * (static_cast<usize>(ticks_) + 1u), 0);

    // Layer 3: checkpoints, RLE-0 deltas, overflow escapes, offsets, block hashes
    checkpoints_.assign(total_blocks_all, 0);
    rle_deltas_.clear();
    rle_deltas_.reserve(static_cast<usize>(columns_) * universes_ * (ticks_ / 2u + 1u));
    escape_values_.clear();
    block_rle_offsets_.assign(total_blocks_all + 1u, 0u);
    block_esc_offsets_.assign(total_blocks_all + 1u, 0u);
    block32_hashes_.assign(static_cast<usize>(universes_) * blocks_per_u_, 0ULL);

    // 1. Populate Layer 2 (prefix sums) and Layer 3 (anchors + RLE-0 + overflow escapes) in column-major block order.
    for (u32 c = 0; c < columns_; ++c) {
        for (u32 u = 0; u < universes_; ++u) {
            const usize pbase = (static_cast<usize>(c) * universes_ + u) * (static_cast<usize>(ticks_) + 1u);
            i64         psum  = 0;
            prefix_integral_[pbase] = 0;

            for (u32 blk = 0; blk < blocks_per_u_; ++blk) {
                const usize bidx = (static_cast<usize>(c) * universes_ + u) * blocks_per_u_ + blk;
                block_rle_offsets_[bidx] = static_cast<u32>(rle_deltas_.size());
                block_esc_offsets_[bidx] = static_cast<u32>(escape_values_.size());

                const u32 t0      = blk * kLedgerBlockTicks;
                const u32 blk_len = std::min<u32>(kLedgerBlockTicks, ticks_ - t0);

                const i32 anchor  = row_major_values[(static_cast<usize>(u) * ticks_ + t0) * columns_ + c];
                checkpoints_[bidx] = anchor;
                psum += static_cast<i64>(anchor);
                prefix_integral_[pbase + t0 + 1u] = psum;

                i32 prev_q    = anchor;
                u32 zero_run  = 0u;

                auto flushZeros = [&]() {
                    if (zero_run == 0u) return;
                    if (zero_run == 1u) {
                        rle_deltas_.push_back(0);
                    } else if (zero_run == 2u) {
                        rle_deltas_.push_back(0);
                        rle_deltas_.push_back(0);
                    } else {
                        rle_deltas_.push_back(kDeltaRleZeroSentinel);
                        rle_deltas_.push_back(static_cast<i16>(zero_run));
                    }
                    zero_run = 0u;
                };

                for (u32 dt = 1u; dt < blk_len; ++dt) {
                    const u32 t    = t0 + dt;
                    const i32 q    = row_major_values[(static_cast<usize>(u) * ticks_ + t) * columns_ + c];
                    psum          += static_cast<i64>(q);
                    prefix_integral_[pbase + t + 1u] = psum;

                    const i64 diff64 = static_cast<i64>(q) - static_cast<i64>(prev_q);
                    if (diff64 == 0) {
                        ++zero_run;
                    } else {
                        flushZeros();
                        if (diff64 >= kDeltaLiteralMin && diff64 <= kDeltaLiteralMax) {
                            rle_deltas_.push_back(static_cast<i16>(diff64));
                        } else {
                            // Overflow-safe escape: store exact int32_t target value -> 0% loss across INT32_MIN..INT32_MAX!
                            rle_deltas_.push_back(kDeltaEscapeSentinel);
                            escape_values_.push_back(q);
                        }
                    }
                    prev_q = q;
                }
                // Trailing zero_run at the end of a block is implicitly decoded as constant -> 0 bytes emitted!
            }
        }
    }
    block_rle_offsets_[total_blocks_all] = static_cast<u32>(rle_deltas_.size());
    block_esc_offsets_[total_blocks_all] = static_cast<u32>(escape_values_.size());

    // 2. Compute Layer 3 32-tick block xxh3_64 hashes over canonical little-endian i32 values across all columns.
    std::vector<u8> blk_buf(static_cast<usize>(kLedgerBlockTicks) * columns_ * 4u, 0u);
    for (u32 u = 0; u < universes_; ++u) {
        for (u32 blk = 0; blk < blocks_per_u_; ++blk) {
            const u32 t0      = blk * kLedgerBlockTicks;
            const u32 blk_len = std::min<u32>(kLedgerBlockTicks, ticks_ - t0);
            usize     off     = 0u;
            for (u32 dt = 0; dt < blk_len; ++dt) {
                const i32* row = &row_major_values[(static_cast<usize>(u) * ticks_ + (t0 + dt)) * columns_];
                for (u32 c = 0; c < columns_; ++c) {
                    const u32 v = static_cast<u32>(row[c]);
                    blk_buf[off + 0u] = static_cast<u8>(v & 0xFFu);
                    blk_buf[off + 1u] = static_cast<u8>((v >> 8u) & 0xFFu);
                    blk_buf[off + 2u] = static_cast<u8>((v >> 16u) & 0xFFu);
                    blk_buf[off + 3u] = static_cast<u8>((v >> 24u) & 0xFFu);
                    off += 4u;
                }
            }
            block32_hashes_[static_cast<usize>(u) * blocks_per_u_ + blk] =
                ae::core::xxh3_64(blk_buf.data(), off, kLedgerHashSeed ^ static_cast<u64>(blk));
        }
    }

    // 3. Build Layer 0 & Layer 1 predicate strips for any initial rules.
    predicates_.clear();
    for (const auto& r : rules) {
        if (!addPredicateFromRule(r)) return false;
    }
    return true;
}

bool SpacetimeLedger::ingestFloat32(u32                               universes,
                                    u32                               ticks,
                                    u32                               columns,
                                    u32                               quant_scale,
                                    const std::vector<std::string>&   col_names,
                                    const f32*                        row_major_values,
                                    const std::vector<PredicateRule>& rules) {
    if (universes == 0u || ticks == 0u || columns == 0u || columns > kLedgerMaxColumns ||
        quant_scale == 0u || !row_major_values || rules.size() > kLedgerMaxPredicates) {
        return false;
    }
    const usize total = static_cast<usize>(universes) * ticks * columns;
    std::vector<i32> qvals(total);
    for (usize i = 0; i < total; ++i) {
        if (!det_quantize_f64_to_i32(static_cast<f64>(row_major_values[i]), quant_scale, qvals[i])) {
            return false;
        }
    }
    return ingestQuantized(universes, ticks, columns, quant_scale, col_names, qvals.data(), rules);
}

bool SpacetimeLedger::addPredicateFromRule(const PredicateRule& rule) {
    if (universes_ == 0u || ticks_ == 0u || rule.name.empty() || rule.col_index >= columns_ ||
        predicates_.size() >= kLedgerMaxPredicates) {
        return false;
    }
    if (findPredicate(rule.name) != nullptr) return false;

    std::vector<u64> bits(static_cast<usize>(universes_) * words_per_u_, 0ULL);
    for (u32 u = 0; u < universes_; ++u) {
        const usize pbase = (static_cast<usize>(rule.col_index) * universes_ + u) * (static_cast<usize>(ticks_) + 1u);
        u64*        ubits = &bits[static_cast<usize>(u) * words_per_u_];
        for (u32 t = 0; t < ticks_; ++t) {
            const i32 val_q = static_cast<i32>(prefix_integral_[pbase + t + 1u] - prefix_integral_[pbase + t]);
            if (evalPredicateQ(val_q, rule.op, rule.threshold_q)) {
                ubits[t >> 6u] |= (1ULL << (t & 63u));
            }
        }
    }
    return addPredicateBits(rule.name, std::move(bits));
}

bool SpacetimeLedger::addPredicateBits(const std::string& name, std::vector<u64> bits) {
    if (universes_ == 0u || ticks_ == 0u || name.empty() ||
        predicates_.size() >= kLedgerMaxPredicates || findPredicate(name) != nullptr) {
        return false;
    }
    if (bits.size() != static_cast<usize>(universes_) * words_per_u_) {
        return false;
    }

    const u64        lmask = lastWordMask(ticks_);
    std::vector<u64> skip(skip_words_, 0ULL);

    for (u32 u = 0; u < universes_; ++u) {
        u64* ubits = &bits[static_cast<usize>(u) * words_per_u_];
        ubits[words_per_u_ - 1u] &= lmask;
        u64 any = 0ULL;
        for (u32 w = 0; w < words_per_u_; ++w) any |= ubits[w];
        if (any != 0ULL) {
            skip[u >> 6u] |= (1ULL << (u & 63u));
        }
    }

    PredicateStrip strip{};
    strip.name      = name;
    strip.skip_mask = std::move(skip);
    strip.bits      = std::move(bits);
    predicates_.push_back(std::move(strip));
    return true;
}

const PredicateStrip* SpacetimeLedger::findPredicate(const std::string& name) const noexcept {
    for (const auto& p : predicates_) {
        if (p.name == name) return &p;
    }
    return nullptr;
}

LedgerStorageStats SpacetimeLedger::storageStats() const noexcept {
    LedgerStorageStats st{};
    st.raw_aos_bytes    = static_cast<u64>(universes_) * ticks_ * columns_ * sizeof(f32);
    st.rle_delta_bytes  = static_cast<u64>(rle_deltas_.size()) * sizeof(i16);
    st.escape_bytes     = static_cast<u64>(escape_values_.size()) * sizeof(i32);
    st.checkpoint_bytes = static_cast<u64>(checkpoints_.size()) * sizeof(i32);
    st.prefix_sum_bytes = static_cast<u64>(prefix_integral_.size()) * sizeof(i64);
    st.escape_count     = static_cast<u64>(escape_values_.size());

    u64 idx_b = static_cast<u64>(block32_hashes_.size()) * sizeof(u64)
              + static_cast<u64>(block_rle_offsets_.size()) * sizeof(u32)
              + static_cast<u64>(block_esc_offsets_.size()) * sizeof(u32);
    for (const auto& p : predicates_) {
        idx_b += static_cast<u64>(p.skip_mask.size() + p.bits.size()) * sizeof(u64);
    }
    st.index_bytes = idx_b;

    const u64 compressed_total   = st.rle_delta_bytes + st.escape_bytes + st.checkpoint_bytes + st.index_bytes;
    st.compressed_stream_bytes   = compressed_total;
    st.total_resident_ram_bytes  = compressed_total + st.prefix_sum_bytes;
    st.compression_ratio         = (compressed_total > 0ULL)
        ? (static_cast<f64>(st.raw_aos_bytes) / static_cast<f64>(compressed_total))
        : 1.0;
    return st;
}

// ============================================================================
// Layer 0 + Layer 1: Sub-Millisecond Bit-Parallel Temporal Causal Query
// ============================================================================
CausalQueryResult SpacetimeLedger::queryCausal(const CausalQuerySpec& spec) const {
    CausalQueryResult res{};
    const PredicateStrip* p_src = findPredicate(spec.onset_predicate);
    const PredicateStrip* p_dst = findPredicate(spec.target_predicate);
    if (!p_src) {
        res.ok = false;
        res.error_message = "unknown onset predicate: " + spec.onset_predicate;
        return res;
    }
    if (!p_dst) {
        res.ok = false;
        res.error_message = "unknown target predicate: " + spec.target_predicate;
        return res;
    }
    if (spec.min_lag > spec.within_ticks) {
        res.ok = false;
        res.error_message = "min_lag exceeds within_ticks";
        return res;
    }
    if (ticks_ == 0u || (spec.min_lag > 0u && spec.within_ticks == 0u)) {
        return res;
    }

    const u64        lmask = lastWordMask(ticks_);
    std::vector<u64> onset_buf(words_per_u_, 0ULL);
    std::vector<u64> win_buf(words_per_u_, 0ULL);
    std::vector<u64> shifted_dst;
    if (spec.min_lag > 1u) {
        shifted_dst.resize(words_per_u_, 0ULL);
    }

    for (u32 sw = 0; sw < skip_words_; ++sw) {
        // Layer 0 universe skip-mask intersection: skips 64 universes per CPU instruction!
        u64 active = p_src->skip_mask[sw] & p_dst->skip_mask[sw];
        while (active != 0ULL) {
            const u32 bit = static_cast<u32>(std::countr_zero(active));
            active &= (active - 1ULL);
            const u32 u = (sw << 6u) + bit;
            if (u >= universes_) break;

            const u64* src_w = &p_src->bits[static_cast<usize>(u) * words_per_u_];
            const u64* dst_w = &p_dst->bits[static_cast<usize>(u) * words_per_u_];

            if (spec.min_lag == 0u) {
                if (spec.within_ticks > 0u) {
                    temporalEventuallyWindowBits(dst_w, ticks_, spec.within_ticks, win_buf.data());
                } else {
                    std::fill(win_buf.begin(), win_buf.end(), 0ULL);
                }
                for (u32 w = 0; w < words_per_u_; ++w) {
                    const u64 dw = (w + 1u == words_per_u_) ? (dst_w[w] & lmask) : dst_w[w];
                    win_buf[w] |= dw;
                }
            } else if (spec.min_lag == 1u) {
                temporalEventuallyWindowBits(dst_w, ticks_, spec.within_ticks, win_buf.data());
            } else {
                // min_lag >= 2: evaluate [min_lag, within_ticks] by shifting dst right by (min_lag - 1)
                // then applying Eventually[1 .. within_ticks - min_lag + 1].
                shiftRightBitset(dst_w, words_per_u_, spec.min_lag - 1u, shifted_dst.data());
                shifted_dst[words_per_u_ - 1u] &= lmask;
                temporalEventuallyWindowBits(shifted_dst.data(), ticks_,
                                             spec.within_ticks - spec.min_lag + 1u, win_buf.data());
            }

            const u64* eff_src = src_w;
            if (spec.edge_only) {
                temporalOnsetBits(src_w, ticks_, onset_buf.data());
                eff_src = onset_buf.data();
            }

            for (u32 w = 0; w < words_per_u_; ++w) {
                u64 hits = eff_src[w] & win_buf[w];
                while (hits != 0ULL) {
                    const u32 b = static_cast<u32>(std::countr_zero(hits));
                    hits &= (hits - 1ULL);
                    const u32 t0 = (w << 6u) + b;
                    if (t0 >= ticks_ || spec.min_lag > ticks_ - 1u - t0) continue;

                    // Find earliest target tick t1 in [t0 + min_lag, min(t0 + within_ticks, ticks - 1)]
                    const u32 t_lim = (spec.within_ticks >= ticks_ - 1u - t0) ? (ticks_ - 1u) : (t0 + spec.within_ticks);
                    u32       t1    = t0 + spec.min_lag;
                    for (; t1 <= t_lim; ++t1) {
                        if ((dst_w[t1 >> 6u] & (1ULL << (t1 & 63u))) != 0ULL) break;
                    }
                    if (t1 <= t_lim) {
                        res.hits.push_back(CausalHit{u, t0, t1});
                    }
                }
            }
        }
    }

    std::vector<u8> hbuf;
    hbuf.reserve(res.hits.size() * 12u + 8u);
    appendLeU32(hbuf, static_cast<u32>(res.hits.size()));
    appendLeU32(hbuf, spec.within_ticks);
    for (const auto& h : res.hits) {
        appendLeU32(hbuf, h.universe);
        appendLeU32(hbuf, h.t0_onset);
        appendLeU32(hbuf, h.t1_target);
    }
    res.hits_hash_64 = ae::core::xxh3_64(hbuf.data(), hbuf.size(), 0xCA05A10000000001ULL);
    return res;
}

// ============================================================================
// Layer 2: O(1) Algebraic Prefix-Sum Integral Queries & Sensitivity Ranking
// ============================================================================
i32 SpacetimeLedger::pointValQ_O1(u32 col, u32 u, u32 t) const noexcept {
    if (col >= columns_ || u >= universes_ || t >= ticks_) return 0;
    const usize base = (static_cast<usize>(col) * universes_ + u) * (static_cast<usize>(ticks_) + 1u);
    return static_cast<i32>(prefix_integral_[base + t + 1u] - prefix_integral_[base + t]);
}

f64 SpacetimeLedger::pointVal_O1(u32 col, u32 u, u32 t) const noexcept {
    return static_cast<f64>(pointValQ_O1(col, u, t)) / static_cast<f64>(quant_scale_);
}

i64 SpacetimeLedger::windowSumQ_O1(u32 col, u32 u, u32 t_start, u32 t_end) const noexcept {
    if (col >= columns_ || u >= universes_ || t_start >= ticks_ || t_end >= ticks_ || t_start > t_end) return 0;
    const usize base = (static_cast<usize>(col) * universes_ + u) * (static_cast<usize>(ticks_) + 1u);
    return prefix_integral_[base + t_end + 1u] - prefix_integral_[base + t_start];
}

f64 SpacetimeLedger::windowMean_O1(u32 col, u32 u, u32 t_start, u32 t_end) const noexcept {
    if (col >= columns_ || u >= universes_ || t_start >= ticks_ || t_end >= ticks_ || t_start > t_end) return 0.0;
    const i64 sum_q = windowSumQ_O1(col, u, t_start, t_end);
    const f64 denom = static_cast<f64>(static_cast<u64>(t_end - t_start + 1u) * static_cast<u64>(quant_scale_));
    return static_cast<f64>(sum_q) / denom;
}

f64 SpacetimeLedger::windowDeltaRate_O1(u32 col, u32 u, u32 t_start, u32 t_end) const noexcept {
    if (col >= columns_ || u >= universes_ || t_start >= ticks_ || t_end >= ticks_ || t_start > t_end) return 0.0;
    if (t_end == t_start) return 0.0;
    const i64 d_q = static_cast<i64>(pointValQ_O1(col, u, t_end)) - static_cast<i64>(pointValQ_O1(col, u, t_start));
    const f64 den = static_cast<f64>(static_cast<u64>(t_end - t_start) * static_cast<u64>(quant_scale_));
    return static_cast<f64>(d_q) / den;
}

SensitivityReport SpacetimeLedger::computeSensitivityO1(const std::vector<CausalHit>& hits,
                                                        u32                           window_ticks,
                                                        u32                           target_col,
                                                        bool                          negate_target) const {
    SensitivityReport rep{};
    rep.window_ticks = window_ticks;
    rep.target_col   = target_col;
    if (columns_ == 0u || target_col >= columns_) return rep;

    std::vector<f64> sum_x(columns_, 0.0);
    std::vector<f64> sum_x2(columns_, 0.0);
    std::vector<f64> sum_xy(columns_, 0.0);
    std::vector<f64> sum_rate(columns_, 0.0);
    // Welford online centered moments + exact quantized window-sum extrema prevent catastrophic
    // variance cancellation and stop constant/static columns from hijacking Tier-2 rank!
    std::vector<f64> welford_mean(columns_, 0.0);
    std::vector<f64> welford_m2(columns_, 0.0);
    std::vector<i64> hit_sumq_min(columns_, std::numeric_limits<i64>::max());
    std::vector<i64> hit_sumq_max(columns_, std::numeric_limits<i64>::min());
    std::vector<u8>  is_hit_u(universes_, 0u);
    std::vector<u32> valid_t0_counts(ticks_, 0u);
    f64              sum_y  = 0.0;
    f64              sum_y2 = 0.0;
    u64              n      = 0ULL;

    // Partition hit vs non-hit universes across ALL hits BEFORE filtering by onset >= window_ticks,
    // so early-hit universes (onset < window_ticks) are NEVER leaked into the non-hit control baseline.
    for (const auto& h : hits) {
        if (h.universe >= universes_ || h.t0_onset >= ticks_ || h.t1_target >= ticks_) continue;
        is_hit_u[h.universe] = 1u;
    }

    for (const auto& h : hits) {
        if (h.universe >= universes_ || h.t0_onset >= ticks_ || h.t1_target >= ticks_) continue;
        if (h.t0_onset < window_ticks) continue;
        const u32 t_start = h.t0_onset - window_ticks;
        const u32 t_end   = h.t0_onset;

        ++valid_t0_counts[h.t0_onset];

        f64 y = pointVal_O1(target_col, h.universe, h.t1_target);
        if (negate_target) y = -y;
        sum_y  += y;
        sum_y2 += y * y;
        ++n;
        const f64 inv_cur = 1.0 / static_cast<f64>(n);

        for (u32 c = 0; c < columns_; ++c) {
            const i64 sq = windowSumQ_O1(c, h.universe, t_start, t_end);
            if (sq < hit_sumq_min[c]) hit_sumq_min[c] = sq;
            if (sq > hit_sumq_max[c]) hit_sumq_max[c] = sq;
            const f64 m = windowMean_O1(c, h.universe, t_start, t_end);
            const f64 r = windowDeltaRate_O1(c, h.universe, t_start, t_end);
            sum_x[c]    += m;
            sum_x2[c]   += m * m;
            sum_xy[c]   += m * y;
            sum_rate[c] += r;
            const f64 delta = m - welford_mean[c];
            welford_mean[c] += delta * inv_cur;
            welford_m2[c]   += delta * (m - welford_mean[c]);
        }
    }

    // Build deterministic matched-tick non-hit counterfactual reference (deconfounds shared seed/time noise).
    std::vector<u32> non_hit_all;
    non_hit_all.reserve(universes_);
    for (u32 u = 0; u < universes_; ++u) {
        if (!is_hit_u[u]) non_hit_all.push_back(u);
    }
    std::vector<u32> ref_us;
    if (!non_hit_all.empty()) {
        constexpr usize kMaxRefUniverses = 256u;
        if (non_hit_all.size() <= kMaxRefUniverses) {
            ref_us = non_hit_all;
        } else {
            ref_us.reserve(kMaxRefUniverses);
            for (usize k = 0; k < kMaxRefUniverses; ++k) {
                ref_us.push_back(non_hit_all[(k * non_hit_all.size()) / kMaxRefUniverses]);
            }
        }
    }
    const bool has_counterfactual = (!ref_us.empty() && n >= 1ULL);
    rep.has_counterfactual_baseline = has_counterfactual;
    rep.non_hit_control_count       = static_cast<u32>(non_hit_all.size());
    std::vector<f64> cf_ref_mean(columns_, 0.0);
    std::vector<f64> cf_ref_var(columns_, 0.0);
    std::vector<i64> ref_sumq_min(columns_, std::numeric_limits<i64>::max());
    std::vector<i64> ref_sumq_max(columns_, std::numeric_limits<i64>::min());
    if (has_counterfactual) {
        const f64 inv_ref = 1.0 / static_cast<f64>(ref_us.size());
        const f64 inv_n   = 1.0 / static_cast<f64>(n);
        std::vector<f64> ref_vals(ref_us.size(), 0.0);
        for (u32 t0 = window_ticks; t0 < ticks_; ++t0) {
            const u32 wt = valid_t0_counts[t0];
            if (wt == 0u) continue;
            const u32 t_start = t0 - window_ticks;
            const u32 t_end   = t0;
            const f64 wfrac   = static_cast<f64>(wt) * inv_n;
            for (u32 c = 0; c < columns_; ++c) {
                f64 s1 = 0.0;
                for (usize ri = 0u; ri < ref_us.size(); ++ri) {
                    const u32 u = ref_us[ri];
                    const i64 sq = windowSumQ_O1(c, u, t_start, t_end);
                    if (sq < ref_sumq_min[c]) ref_sumq_min[c] = sq;
                    if (sq > ref_sumq_max[c]) ref_sumq_max[c] = sq;
                    const f64 m = windowMean_O1(c, u, t_start, t_end);
                    ref_vals[ri] = m;
                    s1 += m;
                }
                const f64 mu = s1 * inv_ref;
                // Two-pass centered variance avoids catastrophic cancellation on large-offset columns.
                f64 s2_centered = 0.0;
                for (usize ri = 0u; ri < ref_us.size(); ++ri) {
                    const f64 d = ref_vals[ri] - mu;
                    s2_centered += d * d;
                }
                const f64 var = s2_centered * inv_ref;
                cf_ref_mean[c] += wfrac * mu;
                cf_ref_var[c]  += wfrac * var;
            }
        }
    }

    rep.samples_used = n;
    rep.per_column.resize(columns_);

    const f64 fn    = static_cast<f64>(n);
    const f64 var_y = (n >= 2ULL) ? (fn * sum_y2 - sum_y * sum_y) : 0.0;

    for (u32 c = 0; c < columns_; ++c) {
        ColumnSensitivity cs{};
        cs.col_index = c;
        cs.col_name  = col_names_[c];
        if (n >= 1ULL) {
            cs.mean_pre_window = ae::core::canonical_zero_f64(sum_x[c] / fn);
            cs.mean_delta_rate = ae::core::canonical_zero_f64(sum_rate[c] / fn);
        }
        if (n >= 2ULL && hit_sumq_min[c] != hit_sumq_max[c]) {
            const f64 num   = fn * sum_xy[c] - sum_x[c] * sum_y;
            const f64 var_x = std::max(0.0, fn * welford_m2[c]);
            const f64 prod  = var_x * std::max(0.0, var_y);
            const f64 denom = (prod > 0.0) ? det_sqrt_f64(prod) : 0.0;
            if (denom > 1.0e-12) {
                cs.pearson_corr = ae::core::canonical_zero_f64(std::clamp(num / denom, -1.0, 1.0));
            }
        }
        if (has_counterfactual) {
            const bool strictly_constant =
                (hit_sumq_min[c] == hit_sumq_max[c]) &&
                (ref_sumq_min[c] == ref_sumq_max[c]) &&
                (hit_sumq_min[c] == ref_sumq_min[c]);
            if (strictly_constant) {
                cs.has_counterfactual_delta  = true;
                cs.counterfactual_mean_delta = 0.0;
                cs.has_counterfactual_z      = false;
                cs.counterfactual_z          = 0.0;
                cs.counterfactual_z_reason   = "constant_column";
            } else {
                const f64 hit_mu     = welford_mean[c];
                const f64 hit_var    = std::max(0.0, welford_m2[c] / fn);
                const f64 pooled_var = 0.5 * (hit_var + cf_ref_var[c]);
                const f64 diff       = hit_mu - cf_ref_mean[c];
                const f64 scale      = std::max(1.0, std::max(det_abs_f64(hit_mu), det_abs_f64(cf_ref_mean[c])));
                const f64 eps_diff   = 1.0e-9 * scale;
                const f64 sigma      = (pooled_var > 0.0) ? det_sqrt_f64(pooled_var) : 0.0;
                cs.has_counterfactual_delta  = true;
                cs.counterfactual_mean_delta = (det_abs_f64(diff) <= eps_diff) ? 0.0 : ae::core::canonical_zero_f64(diff);
                if (sigma > 1.0e-12) {
                    cs.has_counterfactual_z = true;
                    cs.counterfactual_z     = ae::core::canonical_zero_f64(cs.counterfactual_mean_delta / sigma);
                } else {
                    cs.has_counterfactual_z    = false;
                    cs.counterfactual_z        = 0.0;
                    cs.counterfactual_z_reason = "zero_within_group_variance";
                }
            }
        } else {
            cs.has_counterfactual_z    = false;
            cs.counterfactual_z        = 0.0;
            cs.counterfactual_z_reason = "no_non_hit_control";
        }
        rep.per_column[c] = cs;
    }

    rep.ranked = rep.per_column;
    std::sort(rep.ranked.begin(), rep.ranked.end(), [has_counterfactual](const ColumnSensitivity& a, const ColumnSensitivity& b) {
        if (has_counterfactual) {
            const auto rankTier = [](const ColumnSensitivity& x) -> int {
                if (!x.has_counterfactual_z && x.has_counterfactual_delta && det_abs_f64(x.counterfactual_mean_delta) > 1.0e-12) {
                    return 2; // Exact zero-within-group-variance separation (infinite standardized shift)
                }
                if (x.has_counterfactual_z && det_abs_f64(x.counterfactual_z) > 1.0e-12) {
                    return 1; // Finite standardized counterfactual z
                }
                return 0;
            };
            const int ta = rankTier(a);
            const int tb = rankTier(b);
            if (ta != tb) return ta > tb;
            if (ta == 2) {
                const f64 da = det_abs_f64(a.counterfactual_mean_delta);
                const f64 db = det_abs_f64(b.counterfactual_mean_delta);
                if (da != db) return da > db;
            } else if (ta == 1) {
                const f64 za = det_abs_f64(a.counterfactual_z);
                const f64 zb = det_abs_f64(b.counterfactual_z);
                if (za != zb) return za > zb;
                const f64 da = det_abs_f64(a.counterfactual_mean_delta);
                const f64 db = det_abs_f64(b.counterfactual_mean_delta);
                if (da != db) return da > db;
            }
        }
        const f64 aa = det_abs_f64(a.pearson_corr);
        const f64 ba = det_abs_f64(b.pearson_corr);
        if (aa != ba) return aa > ba;
        return a.col_index < b.col_index;
    });

    std::vector<u8> hbuf;
    hbuf.reserve(columns_ * 56u + 24u);
    appendLeU64(hbuf, rep.samples_used);
    appendLeU32(hbuf, rep.window_ticks);
    appendLeU32(hbuf, rep.target_col);
    appendLeU32(hbuf, rep.non_hit_control_count);
    for (const auto& cs : rep.per_column) {
        appendLeU32(hbuf, cs.col_index);
        appendLeU32(hbuf, (cs.has_counterfactual_z ? 1u : 0u) | (cs.has_counterfactual_delta ? 2u : 0u));
        appendLeF64(hbuf, cs.pearson_corr);
        appendLeF64(hbuf, cs.counterfactual_z);
        appendLeF64(hbuf, cs.counterfactual_mean_delta);
        appendLeF64(hbuf, cs.mean_pre_window);
        appendLeF64(hbuf, cs.mean_delta_rate);
    }
    rep.sensitivity_hash_64 = ae::core::xxh3_64(hbuf.data(), hbuf.size(), 0x5E45171700000002ULL);
    return rep;
}

// ============================================================================
// Layer 3: Lossless RLE-0 + Overflow Escape Decoding & Bifurcation Search
// ============================================================================
u32 SpacetimeLedger::decodeBlockQ(u32 col, u32 u, u32 blk, i32* out_32) const noexcept {
    if (col >= columns_ || u >= universes_ || blk >= blocks_per_u_ || !out_32) return 0u;
    const u32   t0      = blk * kLedgerBlockTicks;
    const u32   blk_len = std::min<u32>(kLedgerBlockTicks, ticks_ - t0);
    const usize bidx    = (static_cast<usize>(col) * universes_ + u) * blocks_per_u_ + blk;

    i32 acc    = checkpoints_[bidx];
    out_32[0]  = acc;
    u32 dt     = 1u;
    u32 rpos   = block_rle_offsets_[bidx];
    const u32 rend = block_rle_offsets_[bidx + 1u];
    u32 epos   = block_esc_offsets_[bidx];
    const u32 eend = block_esc_offsets_[bidx + 1u];

    while (dt < blk_len && rpos < rend) {
        const i16 tok = rle_deltas_[rpos++];
        if (tok == kDeltaEscapeSentinel) {
            if (epos < eend) {
                acc = escape_values_[epos++];
            }
            out_32[dt++] = acc;
        } else if (tok == kDeltaRleZeroSentinel) {
            u32 run = 0u;
            if (rpos < rend) {
                const i16 raw_run = rle_deltas_[rpos++];
                run = (raw_run > 0) ? static_cast<u32>(raw_run) : 0u;
            }
            while (run > 0u && dt < blk_len) {
                out_32[dt++] = acc;
                --run;
            }
        } else {
            acc = static_cast<i32>(static_cast<i64>(acc) + static_cast<i64>(tok));
            out_32[dt++] = acc;
        }
    }

    // Remaining trailing ticks in block are constant (implicit trailing RLE-0 compression).
    while (dt < blk_len) {
        out_32[dt++] = acc;
    }
    return blk_len;
}

bool SpacetimeLedger::extractTrajectorySliceQ(u32 col, u32 u, u32 t_start, u32 t_end, std::vector<i32>& out) const {
    if (col >= columns_ || u >= universes_ || t_start >= ticks_ || t_end >= ticks_ || t_start > t_end) {
        return false;
    }
    const u32 len = t_end - t_start + 1u;
    out.resize(len);
    const u32 blk_first = t_start / kLedgerBlockTicks;
    const u32 blk_last  = t_end / kLedgerBlockTicks;

    i32 buf[kLedgerBlockTicks];
    for (u32 blk = blk_first; blk <= blk_last; ++blk) {
        const u32 blk_len = decodeBlockQ(col, u, blk, buf);
        const u32 t0      = blk * kLedgerBlockTicks;
        const u32 lo      = (t_start > t0) ? (t_start - t0) : 0u;
        const u32 hi      = std::min<u32>(blk_len - 1u, t_end - t0);
        for (u32 dt = lo; dt <= hi; ++dt) {
            out[(t0 + dt) - t_start] = buf[dt];
        }
    }
    return true;
}

bool SpacetimeLedger::extractTrajectorySlice(u32 col, u32 u, u32 t_start, u32 t_end, std::vector<f64>& out) const {
    std::vector<i32> qout;
    if (!extractTrajectorySliceQ(col, u, t_start, t_end, qout)) return false;
    out.resize(qout.size());
    const f64 scale_d = static_cast<f64>(quant_scale_);
    for (usize i = 0; i < qout.size(); ++i) {
        out[i] = static_cast<f64>(qout[i]) / scale_d;
    }
    return true;
}

u64 SpacetimeLedger::blockHash(u32 u, u32 blk) const noexcept {
    if (u >= universes_ || blk >= blocks_per_u_) return 0ULL;
    return block32_hashes_[static_cast<usize>(u) * blocks_per_u_ + blk];
}

BifurcationPoint SpacetimeLedger::findFirstBifurcation(u32 ref_u, u32 other_u) const noexcept {
    BifurcationPoint bp{};
    bp.other_universe = other_u;
    bp.first_tick     = ticks_;
    bp.column_mask    = 0ULL;
    bp.diverged       = false;

    if (ref_u >= universes_ || other_u >= universes_ || ref_u == other_u) {
        return bp;
    }

    const u64* ref_h = &block32_hashes_[static_cast<usize>(ref_u) * blocks_per_u_];
    const u64* cur_h = &block32_hashes_[static_cast<usize>(other_u) * blocks_per_u_];

    u32 div_blk = blocks_per_u_;
    for (u32 b = 0; b < blocks_per_u_; ++b) {
        if (ref_h[b] != cur_h[b]) {
            div_blk = b;
            break;
        }
    }
    if (div_blk == blocks_per_u_) {
        return bp;
    }

    // Decode all columns for the single diverging 32-tick block to locate exact earliest tick & column mask.
    const u32 t0      = div_blk * kLedgerBlockTicks;
    const u32 blk_len = std::min<u32>(kLedgerBlockTicks, ticks_ - t0);

    std::array<i32, kLedgerBlockTicks> ref_col{};
    std::array<i32, kLedgerBlockTicks> cur_col{};

    u32 best_dt = blk_len;
    u64 mask    = 0ULL;
    for (u32 c = 0; c < columns_; ++c) {
        (void)decodeBlockQ(c, ref_u, div_blk, ref_col.data());
        (void)decodeBlockQ(c, other_u, div_blk, cur_col.data());
        for (u32 dt = 0; dt < blk_len && dt <= best_dt; ++dt) {
            if (ref_col[dt] != cur_col[dt]) {
                if (dt < best_dt) {
                    best_dt = dt;
                    mask    = (1ULL << c);
                } else {
                    mask |= (1ULL << c);
                }
                break;
            }
        }
    }

    if (best_dt < blk_len) {
        bp.diverged    = true;
        bp.first_tick  = t0 + best_dt;
        bp.column_mask = mask;
    }
    return bp;
}

BifurcationMap SpacetimeLedger::findAllBifurcations(u32 ref_u) const {
    BifurcationMap bm{};
    bm.ref_universe      = ref_u;
    bm.earliest_div_tick = ticks_;
    if (ref_u >= universes_) return bm;

    std::vector<u8> hbuf;
    hbuf.reserve(static_cast<usize>(universes_) * 16u + 16u);
    appendLeU32(hbuf, ref_u);

    for (u32 u = 0; u < universes_; ++u) {
        if (u == ref_u) continue;
        const BifurcationPoint bp = findFirstBifurcation(ref_u, u);
        if (!bp.diverged) continue;
        ++bm.universes_diverged;
        if (bp.first_tick < bm.earliest_div_tick) bm.earliest_div_tick = bp.first_tick;
        bm.divergences.push_back(bp);
        appendLeU32(hbuf, bp.other_universe);
        appendLeU32(hbuf, bp.first_tick);
        appendLeU64(hbuf, bp.column_mask);
    }

    appendLeU32(hbuf, bm.universes_diverged);
    appendLeU32(hbuf, bm.earliest_div_tick);
    bm.bifurcation_hash_64 = ae::core::xxh3_64(hbuf.data(), hbuf.size(), 0xB1F04CA700000003ULL);
    return bm;
}

// ============================================================================
// Binary Serialization / Deserialization ("AELG0001" + xxh3_64 checksum)
// ============================================================================
bool SpacetimeLedger::saveBinary(const std::string& path) const {
    if (universes_ == 0u || ticks_ == 0u || columns_ == 0u ||
        predicates_.size() > kLedgerMaxPredicates) {
        return false;
    }

    BinWriter w;
    w.bytes.insert(w.bytes.end(), std::begin(kLedgerMagic), std::end(kLedgerMagic));
    w.u32v(universes_);
    w.u32v(ticks_);
    w.u32v(columns_);
    w.u32v(quant_scale_);
    for (const auto& cname : col_names_) w.str(cname);

    w.u32v(static_cast<u32>(predicates_.size()));
    for (const auto& p : predicates_) {
        w.str(p.name);
        w.u32v(static_cast<u32>(p.skip_mask.size()));
        for (u64 v : p.skip_mask) w.u64v(v);
        w.u32v(static_cast<u32>(p.bits.size()));
        for (u64 v : p.bits) w.u64v(v);
    }

    w.u32v(static_cast<u32>(checkpoints_.size()));
    for (i32 v : checkpoints_) w.i32v(v);
    w.u32v(static_cast<u32>(rle_deltas_.size()));
    for (i16 v : rle_deltas_) w.i16v(v);
    w.u32v(static_cast<u32>(escape_values_.size()));
    for (i32 v : escape_values_) w.i32v(v);
    w.u32v(static_cast<u32>(block_rle_offsets_.size()));
    for (u32 v : block_rle_offsets_) w.u32v(v);
    w.u32v(static_cast<u32>(block_esc_offsets_.size()));
    for (u32 v : block_esc_offsets_) w.u32v(v);
    w.u32v(static_cast<u32>(block32_hashes_.size()));
    for (u64 v : block32_hashes_) w.u64v(v);

    // Note: Layer 2 prefix_integral_ is reconstructed deterministically on load from Layer 3 (keeps file compact!).
    const u64 checksum = ae::core::xxh3_64(w.bytes.data(), w.bytes.size(), kLedgerHashSeed);
    w.u64v(checksum);

    std::filesystem::path p(path);
    if (p.has_parent_path() && !p.parent_path().empty()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(w.bytes.data()), static_cast<std::streamsize>(w.bytes.size()));
    f.flush();
    return static_cast<bool>(f);
}

bool SpacetimeLedger::loadBinary(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 32) return false;
    std::vector<u8> raw(static_cast<usize>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(raw.data()), sz)) return false;

    if (std::memcmp(raw.data(), kLedgerMagic, sizeof(kLedgerMagic)) != 0) return false;

    // Verify trailing 64-bit xxh3_64 integrity checksum before decoding anything.
    const usize payload_len = raw.size() - 8u;
    u64         stored_crc  = 0ULL;
    for (int i = 0; i < 8; ++i) stored_crc |= (static_cast<u64>(raw[payload_len + static_cast<usize>(i)]) << (i * 8));
    const u64 calc_crc = ae::core::xxh3_64(raw.data(), payload_len, kLedgerHashSeed);
    if (stored_crc != calc_crc) return false;

    BinReader r{raw.data(), payload_len, sizeof(kLedgerMagic)};
    u32 U = 0, T = 0, C = 0, Q = 0;
    if (!r.u32v(U) || !r.u32v(T) || !r.u32v(C) || !r.u32v(Q)) return false;
    if (U == 0u || T == 0u || C == 0u || C > kLedgerMaxColumns || Q == 0u) return false;

    SpacetimeLedger tmp;
    tmp.universes_    = U;
    tmp.ticks_        = T;
    tmp.columns_      = C;
    tmp.quant_scale_  = Q;
    tmp.words_per_u_  = (T + 63u) >> 6u;
    tmp.blocks_per_u_ = (T + kLedgerBlockTicks - 1u) / kLedgerBlockTicks;
    tmp.skip_words_   = (U + 63u) >> 6u;

    tmp.col_names_.resize(C);
    for (u32 c = 0; c < C; ++c) {
        if (!r.str(tmp.col_names_[c])) return false;
    }

    u32 n_preds = 0u;
    if (!r.u32v(n_preds) || n_preds > kLedgerMaxPredicates) return false;
    tmp.predicates_.resize(n_preds);
    for (u32 p = 0; p < n_preds; ++p) {
        if (!r.str(tmp.predicates_[p].name)) return false;
        u32 n_skip = 0u, n_bits = 0u;
        if (!r.u32v(n_skip) || n_skip != tmp.skip_words_) return false;
        tmp.predicates_[p].skip_mask.resize(n_skip);
        for (u32 i = 0; i < n_skip; ++i) {
            if (!r.u64v(tmp.predicates_[p].skip_mask[i])) return false;
        }
        if (!r.u32v(n_bits) || n_bits != static_cast<u32>(static_cast<u64>(U) * tmp.words_per_u_)) return false;
        tmp.predicates_[p].bits.resize(n_bits);
        for (u32 i = 0; i < n_bits; ++i) {
            if (!r.u64v(tmp.predicates_[p].bits[i])) return false;
        }
    }

    const usize total_blocks_all = static_cast<usize>(C) * U * tmp.blocks_per_u_;
    u32 n_chk = 0, n_rle = 0, n_esc = 0, n_ro = 0, n_eo = 0, n_bh = 0;
    if (!r.u32v(n_chk) || n_chk != total_blocks_all) return false;
    tmp.checkpoints_.resize(n_chk);
    for (u32 i = 0; i < n_chk; ++i) { if (!r.i32v(tmp.checkpoints_[i])) return false; }

    if (!r.u32v(n_rle)) return false;
    tmp.rle_deltas_.resize(n_rle);
    for (u32 i = 0; i < n_rle; ++i) { if (!r.i16v(tmp.rle_deltas_[i])) return false; }

    if (!r.u32v(n_esc)) return false;
    tmp.escape_values_.resize(n_esc);
    for (u32 i = 0; i < n_esc; ++i) { if (!r.i32v(tmp.escape_values_[i])) return false; }

    if (!r.u32v(n_ro) || n_ro != total_blocks_all + 1u) return false;
    tmp.block_rle_offsets_.resize(n_ro);
    for (u32 i = 0; i < n_ro; ++i) {
        if (!r.u32v(tmp.block_rle_offsets_[i]) || tmp.block_rle_offsets_[i] > n_rle) return false;
    }

    if (!r.u32v(n_eo) || n_eo != total_blocks_all + 1u) return false;
    tmp.block_esc_offsets_.resize(n_eo);
    for (u32 i = 0; i < n_eo; ++i) {
        if (!r.u32v(tmp.block_esc_offsets_[i]) || tmp.block_esc_offsets_[i] > n_esc) return false;
    }

    if (!r.u32v(n_bh) || n_bh != static_cast<u32>(static_cast<u64>(U) * tmp.blocks_per_u_)) return false;
    tmp.block32_hashes_.resize(n_bh);
    for (u32 i = 0; i < n_bh; ++i) { if (!r.u64v(tmp.block32_hashes_[i])) return false; }

    if (r.pos != payload_len) return false;

    // Reconstruct Layer 2 O(1) prefix-sum integral directly from Layer 3 blocks!
    tmp.prefix_integral_.assign(static_cast<usize>(C) * U * (static_cast<usize>(T) + 1u), 0);
    std::array<i32, kLedgerBlockTicks> blk_vals{};
    for (u32 c = 0; c < C; ++c) {
        for (u32 u = 0; u < U; ++u) {
            const usize pbase = (static_cast<usize>(c) * U + u) * (static_cast<usize>(T) + 1u);
            i64         psum  = 0;
            tmp.prefix_integral_[pbase] = 0;
            for (u32 blk = 0; blk < tmp.blocks_per_u_; ++blk) {
                const u32 blen = tmp.decodeBlockQ(c, u, blk, blk_vals.data());
                const u32 t0   = blk * kLedgerBlockTicks;
                for (u32 dt = 0; dt < blen; ++dt) {
                    psum += static_cast<i64>(blk_vals[dt]);
                    tmp.prefix_integral_[pbase + t0 + dt + 1u] = psum;
                }
            }
        }
    }

    *this = std::move(tmp);
    return true;
}

// ============================================================================
// Deterministic Synthetic Multiverse Generator
// ============================================================================
SpacetimeLedger SpacetimeLedger::buildDemoMultiverse(u32 universes, u32 ticks, u64 seed) {
    constexpr u32 kCols = 8u;
    const std::vector<std::string> col_names = {
        "pos_x", "pos_y", "speed", "hp", "hp_delta", "stamina", "threat_dist", "hit_timer"
    };

    std::vector<f32> base_traj(static_cast<usize>(ticks) * kCols, 0.0f);
    {
        u64 rng      = seed;
        f32 s[kCols] = {0.0f, 1.0f, 4.0f, 100.0f, 0.0f, 60.0f, 15.0f, 0.0f};
        for (u32 t = 0; t < ticks; ++t) {
            const f32 r = static_cast<f32>(splitmix64(rng) & 0xFFu) * (1.0f / 256.0f);
            s[0] += (r - 0.5f) * 0.5f;
            s[1] += (r - 0.48f) * 0.2f;
            s[2] = std::max(0.0f, s[2] + (r - 0.45f) * 0.4f);
            s[4] = 0.0f;
            s[5] = std::clamp(s[5] - 0.35f + (r * 0.4f), 0.0f, 100.0f);
            s[6] = std::max(0.5f, s[6] - 0.04f);
            s[7] = std::max(0.0f, s[7] - (1.0f / 60.0f));
            for (u32 c = 0; c < kCols; ++c) base_traj[static_cast<usize>(t) * kCols + c] = s[c];
        }
    }

    std::vector<f32> raw_stream(static_cast<usize>(universes) * ticks * kCols, 0.0f);
    const u32        min_branch  = std::min<u32>(32u, ticks / 4u);
    const u32        branch_span = std::max<u32>(1u, std::min<u32>(160u, ticks - min_branch));

    for (u32 u = 0; u < universes; ++u) {
        u64 rng = (seed ^ 0x9E3779B97F4A7C15ULL) ^ (static_cast<u64>(u + 1u) * 0xBF58476D1CE4E5B9ULL);
        const u32  branch_tick   = min_branch + static_cast<u32>(splitmix64(rng) % branch_span);
        const bool is_vulnerable = (u % 17u == 0u);
        f32        s[kCols]{};
        for (u32 t = 0; t < ticks; ++t) {
            if (t < branch_tick) {
                for (u32 c = 0; c < kCols; ++c) s[c] = base_traj[static_cast<usize>(t) * kCols + c];
            } else {
                const f32 r = static_cast<f32>(splitmix64(rng) & 0xFFu) * (1.0f / 256.0f);
                s[0] += (r - 0.5f) * 0.8f;
                s[1] += (r - 0.5f) * 0.3f;
                s[2] = std::clamp(s[2] + (r - 0.45f) * 0.6f, 0.0f, 20.0f);
                s[5] = std::clamp(s[5] - (is_vulnerable ? 1.4f : 0.25f) + r * 0.3f, 0.0f, 100.0f);
                s[6] = std::clamp(s[6] - (is_vulnerable ? 0.25f : 0.02f), 0.2f, 30.0f);
                if (is_vulnerable && s[5] <= 0.01f && (t % 11u == 0u)) {
                    const f32 dmg = 12.0f + s[2] * 0.8f + (10.0f - std::min(s[6], 10.0f));
                    s[4]          = -dmg;
                    s[3]          = std::max(0.0f, s[3] - dmg);
                } else {
                    s[4] = 0.0f;
                }
                s[7] = (s[4] < -1.0f) ? 1.0f : std::max(0.0f, s[7] - 0.05f);
            }
            std::memcpy(&raw_stream[(static_cast<usize>(u) * ticks + t) * kCols], s, sizeof(s));
        }
    }

    const u32                        kQuant = 256u;
    const std::vector<PredicateRule> rules  = {
        PredicateRule{"stamina_zero", 5u, PredicateOp::Le, 0},
        PredicateRule{"heavy_damage", 4u, PredicateOp::Lt, -10 * static_cast<i32>(kQuant)},
    };

    SpacetimeLedger lg;
    (void)lg.ingestFloat32(universes, ticks, kCols, kQuant, col_names, raw_stream.data(), rules);
    return lg;
}

} // namespace ae::verify
