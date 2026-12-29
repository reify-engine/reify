#pragma once
// Deterministic SplitMix64 + PCG64 (XSL-RR-128/64) and subsystem-isolated RNG streams.
// P0-04 fix: Strictly sequenced state mutations (zero unspecified '|' evaluation order).
// P0-03 fix: Explicit Little-Endian serialization + zero implicit padding (-Wpadded clean).

#include "ae/core/le_codec.hpp"
#include "ae/core/types.hpp"

namespace ae::core {

struct SplitMix64 {
    u64 state = 0x9E3779B97F4A7C15ULL;

    constexpr explicit SplitMix64(u64 seed = 1) noexcept : state(seed) {}

    [[nodiscard]] constexpr u64 next_u64() noexcept {
        u64 z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    [[nodiscard]] constexpr u32 next_u32() noexcept {
        return static_cast<u32>(next_u64() >> 32);
    }

    [[nodiscard]] constexpr i32 range_i32(i32 lo, i32 hi) noexcept {
        if (hi <= lo) return lo;
        const u64 span = static_cast<u64>(static_cast<i64>(hi) - static_cast<i64>(lo)) + 1ULL;
        const u64 r = next_u64() % span;
        return static_cast<i32>(static_cast<i64>(lo) + static_cast<i64>(r));
    }

    [[nodiscard]] constexpr f32 next_unit_f32() noexcept {
        return static_cast<f32>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
};
AE_ASSERT_DETERMINISTIC_POD(SplitMix64);
static_assert(sizeof(SplitMix64) == 8, "SplitMix64 must have zero implicit padding");

// PCG-XSL-RR-128/64 (2^128 period, 2^127 independent streams).
// Stored as u64 halves to guarantee standard-layout trivially-copyable ABI everywhere.
struct PCG64 {
    u64 state_lo = 0;
    u64 state_hi = 0;
    u64 inc_lo   = 1;
    u64 inc_hi   = 0;

    static constexpr unsigned __int128 kMult =
        (static_cast<unsigned __int128>(0x2360ED051FC65DA4ULL) << 64) |
        static_cast<unsigned __int128>(0x4385DF649FCCF645ULL);

    static constexpr PCG64 from_seed(u64 seed, u64 stream_id = 0) noexcept {
        SplitMix64 sm(seed ^ (stream_id * 0x9E3779B97F4A7C15ULL));
        // P0-04: Explicit local sequencing eliminates unspecified evaluation order across '|'.
        const u64 init_hi = sm.next_u64();
        const u64 init_lo = sm.next_u64();
        const u64 seq_lo  = sm.next_u64();

        const unsigned __int128 init_state =
            (static_cast<unsigned __int128>(init_hi) << 64) | static_cast<unsigned __int128>(init_lo);
        const unsigned __int128 init_seq =
            (static_cast<unsigned __int128>(stream_id) << 64) | static_cast<unsigned __int128>(seq_lo);
        const unsigned __int128 inc = (init_seq << 1) | static_cast<unsigned __int128>(1);

        PCG64 rng{};
        rng.inc_lo = static_cast<u64>(inc);
        rng.inc_hi = static_cast<u64>(inc >> 64);
        rng.state_lo = 0;
        rng.state_hi = 0;
        (void)rng.next_u64();
        const unsigned __int128 s = rng.load_state() + init_state;
        rng.store_state(s);
        (void)rng.next_u64();
        return rng;
    }

    [[nodiscard]] constexpr u64 next_u64() noexcept {
        const unsigned __int128 s = load_state() * kMult + load_inc();
        store_state(s);
        const u64 xored = static_cast<u64>(s >> 64) ^ static_cast<u64>(s);
        const unsigned rot = static_cast<unsigned>(s >> 122);
        return (xored >> rot) | (xored << ((-rot) & 63u));
    }

    [[nodiscard]] constexpr u32 next_u32() noexcept {
        return static_cast<u32>(next_u64() >> 32);
    }

    [[nodiscard]] constexpr i32 range_i32(i32 lo, i32 hi) noexcept {
        if (hi <= lo) return lo;
        const u64 span = static_cast<u64>(static_cast<i64>(hi) - static_cast<i64>(lo)) + 1ULL;
        const u64 thresh = (-span) % span;
        u64 r = 0;
        do {
            r = next_u64();
        } while (r < thresh);
        return static_cast<i32>(static_cast<i64>(lo) + static_cast<i64>(r % span));
    }

    [[nodiscard]] constexpr f32 next_unit_f32() noexcept {
        return static_cast<f32>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }

    [[nodiscard]] constexpr f32 next_signed_f32() noexcept {
        return next_unit_f32() * 2.0f - 1.0f;
    }

    void serialize_le(LeWriter& w) const {
        w.write_u64(state_lo);
        w.write_u64(state_hi);
        w.write_u64(inc_lo);
        w.write_u64(inc_hi);
    }

    [[nodiscard]] bool deserialize_le(LeReader& r) noexcept {
        return r.read_u64(state_lo) && r.read_u64(state_hi) &&
               r.read_u64(inc_lo) && r.read_u64(inc_hi);
    }

private:
    [[nodiscard]] constexpr unsigned __int128 load_state() const noexcept {
        return (static_cast<unsigned __int128>(state_hi) << 64) | state_lo;
    }
    [[nodiscard]] constexpr unsigned __int128 load_inc() const noexcept {
        return (static_cast<unsigned __int128>(inc_hi) << 64) | inc_lo;
    }
    constexpr void store_state(unsigned __int128 s) noexcept {
        state_lo = static_cast<u64>(s);
        state_hi = static_cast<u64>(s >> 64);
    }
};
AE_ASSERT_DETERMINISTIC_POD(PCG64);
static_assert(sizeof(PCG64) == 32, "PCG64 must have zero implicit padding");

enum class RngSubsystem : u32 {
    Physics  = 0,
    Rules    = 1,
    Policy   = 2,
    Nav      = 3,
    Spawn    = 4,
    Event    = 5,
    Cosmetic = 6,
    Count    = 7,
};

struct SubsystemRngBank {
    static constexpr usize kCount = static_cast<usize>(RngSubsystem::Count);
    PCG64 streams[kCount]{};

    static constexpr SubsystemRngBank from_master_seed(u64 master_seed) noexcept {
        SubsystemRngBank bank{};
        for (usize i = 0; i < kCount; ++i) {
            bank.streams[i] = PCG64::from_seed(master_seed, static_cast<u64>(i) + 1ULL);
        }
        return bank;
    }

    [[nodiscard]] constexpr PCG64& get(RngSubsystem sub) noexcept {
        return streams[static_cast<usize>(sub)];
    }

    [[nodiscard]] constexpr const PCG64& get(RngSubsystem sub) const noexcept {
        return streams[static_cast<usize>(sub)];
    }

    void serialize_le(LeWriter& w) const {
        for (usize i = 0; i < kCount; ++i) {
            streams[i].serialize_le(w);
        }
    }

    [[nodiscard]] bool deserialize_le(LeReader& r) noexcept {
        for (usize i = 0; i < kCount; ++i) {
            if (!streams[i].deserialize_le(r)) return false;
        }
        return true;
    }
};
AE_ASSERT_DETERMINISTIC_POD(SubsystemRngBank);
static_assert(sizeof(SubsystemRngBank) == 7 * 32, "SubsystemRngBank must have zero implicit padding");

} // namespace ae::core
