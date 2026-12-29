#pragma once
// Deterministic 64-bit state hashing:
//   - xxh3_64: Official specification-compliant XXH3-64 (100% bit-exact with libxxhash 0.8.2 XXH3_64bits).
//   - fnv1a64: Standard FNV-1a-64.
//   - StateHashChain: Rolling tick hash chain using explicit Little-Endian encoding.

#include "ae/core/types.hpp"

namespace ae::core {

inline constexpr u64 kFnv1aOffsetBasis = 14695981039346656037ULL;
inline constexpr u64 kFnv1aPrime       = 1099511628211ULL;

// Hash algorithm protocol tags (explicit versioned identity for cross-module verification).
inline constexpr u32 kHashAlgoXxh3_64  = 1u;
inline constexpr u32 kHashAlgoFnv1a_64 = 2u;
inline constexpr u32 kHashAlgoSha256   = 3u;

[[nodiscard]] u64 fnv1a64(const void* data, usize size, u64 seed = kFnv1aOffsetBasis) noexcept;
[[nodiscard]] u64 xxh3_64(const void* data, usize size, u64 seed = 0) noexcept;
[[nodiscard]] u64 xxh3_64_scalar(const void* data, usize size, u64 seed = 0) noexcept;

// Rolling state hash chain across ticks using explicit LE serialization (endian- & padding-independent).
struct StateHashChain {
    u64 chain_hash = 0x243F6A8885A308D3ULL;
    u64 last_state = 0;
    u64 tick_count = 0;

    void reset(u64 init_seed = 0x243F6A8885A308D3ULL) noexcept {
        chain_hash = init_seed;
        last_state = 0;
        tick_count = 0;
    }

    u64 push(u64 tick, u64 state_hash) noexcept {
        u8 buf[24];
        const u64 vals[3] = {chain_hash, tick, state_hash};
        for (usize k = 0; k < 3; ++k) {
            for (int b = 0; b < 8; ++b) {
                buf[k * 8 + static_cast<usize>(b)] = static_cast<u8>((vals[k] >> (b * 8)) & 0xFFu);
            }
        }
        chain_hash = xxh3_64(buf, sizeof(buf), 0x9E3779B97F4A7C15ULL);
        last_state = state_hash;
        ++tick_count;
        return chain_hash;
    }
};
AE_ASSERT_DETERMINISTIC_POD(StateHashChain);
static_assert(sizeof(StateHashChain) == 24, "StateHashChain must have zero implicit padding");

} // namespace ae::core
