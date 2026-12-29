#include "ae/core/hash.hpp"
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ae::core {

namespace {

// Official XXH3-64 constants (Yann Collet xxHash 0.8.2 specification).
inline constexpr u32 kPrime32_1 = 0x9E3779B1U;
inline constexpr u32 kPrime32_2 = 0x85EBCA77U;
inline constexpr u32 kPrime32_3 = 0xC2B2AE3DU;

inline constexpr u64 kPrime64_1 = 0x9E3779B185EBCA87ULL;
inline constexpr u64 kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
inline constexpr u64 kPrime64_3 = 0x165667B19E3779F9ULL;
inline constexpr u64 kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
inline constexpr u64 kPrime64_5 = 0x27D4EB2F165667C5ULL;

inline constexpr u64 kPrimeMx1  = 0x165667919E3779F9ULL;
inline constexpr u64 kPrimeMx2  = 0x9FB21C651E98DF25ULL;

inline constexpr usize kSecretDefaultSize = 192;
inline constexpr usize kStripeLen         = 64;
inline constexpr usize kSecretConsumeRate = 8;
inline constexpr usize kAccNb             = 8;
inline constexpr usize kStripesPerBlock   = (kSecretDefaultSize - kStripeLen) / kSecretConsumeRate; // 16
inline constexpr usize kBlockLen          = kStripeLen * kStripesPerBlock;                           // 1024

alignas(64) inline constexpr u8 kDefaultSecret[kSecretDefaultSize] = {
    0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
    0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
    0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
    0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
    0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
    0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
    0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
    0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
    0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
    0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
    0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
    0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
};

alignas(64) inline constexpr u64 kInitAcc[kAccNb] = {
    kPrime32_3, kPrime64_1, kPrime64_2, kPrime64_3,
    kPrime64_4, kPrime32_2, kPrime64_5, kPrime32_1
};

#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || \
    defined(__x86_64__) || defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define AE_HASH_LITTLE_ENDIAN 1
#else
#define AE_HASH_LITTLE_ENDIAN 0
#endif

// Explicit endian-independent Little-Endian loads/stores (strict-aliasing & alignment safe).
inline u32 read_le32(const u8* p) noexcept {
#if AE_HASH_LITTLE_ENDIAN
    u32 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#else
    return static_cast<u32>(p[0]) |
           (static_cast<u32>(p[1]) << 8) |
           (static_cast<u32>(p[2]) << 16) |
           (static_cast<u32>(p[3]) << 24);
#endif
}

inline u64 read_le64(const u8* p) noexcept {
#if AE_HASH_LITTLE_ENDIAN
    u64 v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
#else
    return static_cast<u64>(read_le32(p)) |
           (static_cast<u64>(read_le32(p + 4)) << 32);
#endif
}

inline void write_le64(u8* p, u64 v) noexcept {
#if AE_HASH_LITTLE_ENDIAN
    std::memcpy(p, &v, sizeof(v));
#else
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<u8>((v >> (i * 8)) & 0xFFu);
    }
#endif
}

inline u32 bswap32(u32 v) noexcept {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8) |
           ((v & 0xFF000000u) >> 24);
}

inline u64 bswap64(u64 v) noexcept {
    return (static_cast<u64>(bswap32(static_cast<u32>(v & 0xFFFFFFFFULL))) << 32) |
           static_cast<u64>(bswap32(static_cast<u32>(v >> 32)));
}

inline u64 rotl64(u64 x, unsigned r) noexcept {
    return (x << r) | (x >> (64u - r));
}

inline u64 xorshift64(u64 v, int shift) noexcept {
    return v ^ (v >> shift);
}

inline u64 mul128_fold64(u64 lhs, u64 rhs) noexcept {
    const unsigned __int128 prod = static_cast<unsigned __int128>(lhs) * static_cast<unsigned __int128>(rhs);
    return static_cast<u64>(prod) ^ static_cast<u64>(prod >> 64);
}

inline u64 xxh64_avalanche(u64 h) noexcept {
    h ^= h >> 33;
    h *= kPrime64_2;
    h ^= h >> 29;
    h *= kPrime64_3;
    h ^= h >> 32;
    return h;
}

inline u64 xxh3_avalanche(u64 h) noexcept {
    h = xorshift64(h, 37);
    h *= kPrimeMx1;
    h = xorshift64(h, 32);
    return h;
}

inline u64 xxh3_rrmxmx(u64 h64, u64 len) noexcept {
    h64 ^= rotl64(h64, 49) ^ rotl64(h64, 24);
    h64 *= kPrimeMx2;
    h64 ^= (h64 >> 35) + len;
    h64 *= kPrimeMx2;
    return xorshift64(h64, 28);
}

inline u64 mix16b(const u8* input, const u8* secret, u64 seed) noexcept {
    const u64 input_lo = read_le64(input);
    const u64 input_hi = read_le64(input + 8);
    return mul128_fold64(
        input_lo ^ (read_le64(secret) + seed),
        input_hi ^ (read_le64(secret + 8) - seed)
    );
}

inline u64 len_1to3_64b(const u8* input, usize len, const u8* secret, u64 seed) noexcept {
    const u8 c1 = input[0];
    const u8 c2 = input[len >> 1];
    const u8 c3 = input[len - 1];
    const u32 combined =
        (static_cast<u32>(c1) << 16) |
        (static_cast<u32>(c2) << 24) |
        (static_cast<u32>(c3) << 0) |
        (static_cast<u32>(len) << 8);
    const u64 bitflip = static_cast<u64>(read_le32(secret) ^ read_le32(secret + 4)) + seed;
    const u64 keyed = static_cast<u64>(combined) ^ bitflip;
    return xxh64_avalanche(keyed);
}

inline u64 len_4to8_64b(const u8* input, usize len, const u8* secret, u64 seed) noexcept {
    seed ^= static_cast<u64>(bswap32(static_cast<u32>(seed))) << 32;
    const u32 input1 = read_le32(input);
    const u32 input2 = read_le32(input + len - 4);
    const u64 bitflip = (read_le64(secret + 8) ^ read_le64(secret + 16)) - seed;
    const u64 input64 = static_cast<u64>(input2) + (static_cast<u64>(input1) << 32);
    const u64 keyed = input64 ^ bitflip;
    return xxh3_rrmxmx(keyed, static_cast<u64>(len));
}

inline u64 len_9to16_64b(const u8* input, usize len, const u8* secret, u64 seed) noexcept {
    const u64 bitflip1 = (read_le64(secret + 24) ^ read_le64(secret + 32)) + seed;
    const u64 bitflip2 = (read_le64(secret + 40) ^ read_le64(secret + 48)) - seed;
    const u64 input_lo = read_le64(input) ^ bitflip1;
    const u64 input_hi = read_le64(input + len - 8) ^ bitflip2;
    const u64 acc = static_cast<u64>(len) + bswap64(input_lo) + input_hi + mul128_fold64(input_lo, input_hi);
    return xxh3_avalanche(acc);
}

inline u64 len_0to16_64b(const u8* input, usize len, const u8* secret, u64 seed) noexcept {
    if (len > 8) return len_9to16_64b(input, len, secret, seed);
    if (len >= 4) return len_4to8_64b(input, len, secret, seed);
    if (len > 0) return len_1to3_64b(input, len, secret, seed);
    return xxh64_avalanche(seed ^ (read_le64(secret + 56) ^ read_le64(secret + 64)));
}

inline u64 len_17to128_64b(const u8* input, usize len, const u8* secret, u64 seed) noexcept {
    u64 acc = static_cast<u64>(len) * kPrime64_1;
    if (len > 32) {
        if (len > 64) {
            if (len > 96) {
                acc += mix16b(input + 48, secret + 96, seed);
                acc += mix16b(input + len - 64, secret + 112, seed);
            }
            acc += mix16b(input + 32, secret + 64, seed);
            acc += mix16b(input + len - 48, secret + 80, seed);
        }
        acc += mix16b(input + 16, secret + 32, seed);
        acc += mix16b(input + len - 32, secret + 48, seed);
    }
    acc += mix16b(input + 0, secret + 0, seed);
    acc += mix16b(input + len - 16, secret + 16, seed);
    return xxh3_avalanche(acc);
}

inline u64 len_129to240_64b(const u8* input, usize len, const u8* secret, u64 seed) noexcept {
    u64 acc = static_cast<u64>(len) * kPrime64_1;
    const usize nb_rounds = len / 16;
    for (usize i = 0; i < 8; ++i) {
        acc += mix16b(input + (16 * i), secret + (16 * i), seed);
    }
    acc = xxh3_avalanche(acc);
    for (usize i = 8; i < nb_rounds; ++i) {
        acc += mix16b(input + (16 * i), secret + (16 * (i - 8)) + 3, seed);
    }
    acc += mix16b(input + len - 16, secret + (136 - 17), seed);
    return xxh3_avalanche(acc);
}

inline void init_custom_secret(u8* custom_secret, u64 seed) noexcept {
    const usize nb_rounds = kSecretDefaultSize / 16;
    for (usize i = 0; i < nb_rounds; ++i) {
        const u64 lo = read_le64(kDefaultSecret + 16 * i) + seed;
        const u64 hi = read_le64(kDefaultSecret + 16 * i + 8) - seed;
        write_le64(custom_secret + 16 * i, lo);
        write_le64(custom_secret + 16 * i + 8, hi);
    }
}

inline void accumulate_512(u64* acc, const u8* input, const u8* secret) noexcept {
    for (usize i = 0; i < kAccNb; ++i) {
        const u64 data_val = read_le64(input + 8 * i);
        const u64 data_key = data_val ^ read_le64(secret + 8 * i);
        acc[i ^ 1u] += data_val;
        acc[i] += static_cast<u64>(data_key & 0xFFFFFFFFULL) * static_cast<u64>(data_key >> 32);
    }
}

inline void scramble_acc(u64* acc, const u8* secret) noexcept {
    for (usize i = 0; i < kAccNb; ++i) {
        const u64 key64 = read_le64(secret + 8 * i);
        u64 acc64 = acc[i];
        acc64 = xorshift64(acc64, 47);
        acc64 ^= key64;
        acc64 *= kPrime32_1;
        acc[i] = acc64;
    }
}

inline u64 merge_accs(const u64* acc, const u8* secret, u64 start) noexcept {
    u64 result64 = start;
    for (usize i = 0; i < 4; ++i) {
        result64 += mul128_fold64(
            acc[2 * i] ^ read_le64(secret + 16 * i),
            acc[2 * i + 1] ^ read_le64(secret + 16 * i + 8)
        );
    }
    return xxh3_avalanche(result64);
}

inline u64 hash_long_64b_scalar(const u8* input, usize len, const u8* secret) noexcept {
    alignas(64) u64 acc[kAccNb] = {
        kPrime32_3, kPrime64_1, kPrime64_2, kPrime64_3,
        kPrime64_4, kPrime32_2, kPrime64_5, kPrime32_1
    };

    const usize nb_blocks = (len - 1) / kBlockLen;

    for (usize n = 0; n < nb_blocks; ++n) {
        const u8* blk_in = input + n * kBlockLen;
        for (usize s = 0; s < kStripesPerBlock; ++s) {
            accumulate_512(acc, blk_in + s * kStripeLen, secret + s * kSecretConsumeRate);
        }
        scramble_acc(acc, secret + kSecretDefaultSize - kStripeLen);
    }

    const usize nb_stripes = ((len - 1) - (kBlockLen * nb_blocks)) / kStripeLen;
    for (usize s = 0; s < nb_stripes; ++s) {
        accumulate_512(acc, input + nb_blocks * kBlockLen + s * kStripeLen, secret + s * kSecretConsumeRate);
    }

    // Final overlapping 64-byte stripe (XXH_SECRET_LASTACC_START = 7)
    accumulate_512(acc, input + len - kStripeLen, secret + kSecretDefaultSize - kStripeLen - 7);

    // Merge accumulators (XXH_SECRET_MERGEACCS_START = 11)
    return merge_accs(acc, secret + 11, static_cast<u64>(len) * kPrime64_1);
}

#if defined(__AVX2__)
inline u64 hash_long_64b_simd(const u8* input, usize len, const u8* secret) noexcept {
    __m256i acc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kInitAcc + 0));
    __m256i acc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kInitAcc + 4));
    const __m256i prime32 = _mm256_set1_epi32(static_cast<int>(kPrime32_1));

    auto acc_stripe = [&](const u8* inp, const u8* sec) noexcept {
        const __m256i d0   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + 0));
        const __m256i k0   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sec + 0));
        const __m256i dk0  = _mm256_xor_si256(d0, k0);
        const __m256i dkh0 = _mm256_shuffle_epi32(dk0, _MM_SHUFFLE(0, 3, 0, 1));
        const __m256i p0   = _mm256_mul_epu32(dk0, dkh0);
        const __m256i ds0  = _mm256_shuffle_epi32(d0, _MM_SHUFFLE(1, 0, 3, 2));
        acc0 = _mm256_add_epi64(acc0, ds0);
        acc0 = _mm256_add_epi64(acc0, p0);

        const __m256i d1   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + 32));
        const __m256i k1   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sec + 32));
        const __m256i dk1  = _mm256_xor_si256(d1, k1);
        const __m256i dkh1 = _mm256_shuffle_epi32(dk1, _MM_SHUFFLE(0, 3, 0, 1));
        const __m256i p1   = _mm256_mul_epu32(dk1, dkh1);
        const __m256i ds1  = _mm256_shuffle_epi32(d1, _MM_SHUFFLE(1, 0, 3, 2));
        acc1 = _mm256_add_epi64(acc1, ds1);
        acc1 = _mm256_add_epi64(acc1, p1);
    };

    auto scramble = [&](const u8* sec) noexcept {
        acc0 = _mm256_xor_si256(acc0, _mm256_srli_epi64(acc0, 47));
        acc0 = _mm256_xor_si256(acc0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sec + 0)));
        {
            const __m256i hi0 = _mm256_srli_epi64(acc0, 32);
            const __m256i lo0 = _mm256_mul_epu32(acc0, prime32);
            const __m256i p0h = _mm256_slli_epi64(_mm256_mul_epu32(hi0, prime32), 32);
            acc0 = _mm256_add_epi64(lo0, p0h);
        }

        acc1 = _mm256_xor_si256(acc1, _mm256_srli_epi64(acc1, 47));
        acc1 = _mm256_xor_si256(acc1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sec + 32)));
        {
            const __m256i hi1 = _mm256_srli_epi64(acc1, 32);
            const __m256i lo1 = _mm256_mul_epu32(acc1, prime32);
            const __m256i p1h = _mm256_slli_epi64(_mm256_mul_epu32(hi1, prime32), 32);
            acc1 = _mm256_add_epi64(lo1, p1h);
        }
    };

    const usize nb_blocks = (len - 1) / kBlockLen;
    const u8* const scramble_sec = secret + kSecretDefaultSize - kStripeLen;

    for (usize n = 0; n < nb_blocks; ++n) {
        const u8* const blk_in = input + n * kBlockLen;
        _mm_prefetch(reinterpret_cast<const char*>(blk_in + 384), _MM_HINT_T0);
        acc_stripe(blk_in +  0 * kStripeLen, secret +  0 * kSecretConsumeRate);
        acc_stripe(blk_in +  1 * kStripeLen, secret +  1 * kSecretConsumeRate);
        acc_stripe(blk_in +  2 * kStripeLen, secret +  2 * kSecretConsumeRate);
        acc_stripe(blk_in +  3 * kStripeLen, secret +  3 * kSecretConsumeRate);
        acc_stripe(blk_in +  4 * kStripeLen, secret +  4 * kSecretConsumeRate);
        acc_stripe(blk_in +  5 * kStripeLen, secret +  5 * kSecretConsumeRate);
        acc_stripe(blk_in +  6 * kStripeLen, secret +  6 * kSecretConsumeRate);
        acc_stripe(blk_in +  7 * kStripeLen, secret +  7 * kSecretConsumeRate);
        _mm_prefetch(reinterpret_cast<const char*>(blk_in + 896), _MM_HINT_T0);
        acc_stripe(blk_in +  8 * kStripeLen, secret +  8 * kSecretConsumeRate);
        acc_stripe(blk_in +  9 * kStripeLen, secret +  9 * kSecretConsumeRate);
        acc_stripe(blk_in + 10 * kStripeLen, secret + 10 * kSecretConsumeRate);
        acc_stripe(blk_in + 11 * kStripeLen, secret + 11 * kSecretConsumeRate);
        acc_stripe(blk_in + 12 * kStripeLen, secret + 12 * kSecretConsumeRate);
        acc_stripe(blk_in + 13 * kStripeLen, secret + 13 * kSecretConsumeRate);
        acc_stripe(blk_in + 14 * kStripeLen, secret + 14 * kSecretConsumeRate);
        acc_stripe(blk_in + 15 * kStripeLen, secret + 15 * kSecretConsumeRate);
        scramble(scramble_sec);
    }

    const usize nb_stripes = ((len - 1) - (kBlockLen * nb_blocks)) / kStripeLen;
    const u8* const tail_in = input + nb_blocks * kBlockLen;
    for (usize s = 0; s < nb_stripes; ++s) {
        acc_stripe(tail_in + s * kStripeLen, secret + s * kSecretConsumeRate);
    }

    acc_stripe(input + len - kStripeLen, secret + kSecretDefaultSize - kStripeLen - 7);

    alignas(64) u64 acc[kAccNb];
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc + 0), acc0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(acc + 4), acc1);
    return merge_accs(acc, secret + 11, static_cast<u64>(len) * kPrime64_1);
}
#elif defined(__aarch64__) || defined(_M_ARM64)
inline u64 hash_long_64b_simd(const u8* input, usize len, const u8* secret) noexcept {
    uint64x2_t acc0 = vld1q_u64(kInitAcc + 0);
    uint64x2_t acc1 = vld1q_u64(kInitAcc + 2);
    uint64x2_t acc2 = vld1q_u64(kInitAcc + 4);
    uint64x2_t acc3 = vld1q_u64(kInitAcc + 6);
    const uint32x2_t prime32 = vdup_n_u32(kPrime32_1);

    auto acc_q = [](uint64x2_t a, const u8* inp, const u8* sec) noexcept -> uint64x2_t {
        const uint64x2_t d    = vreinterpretq_u64_u8(vld1q_u8(inp));
        const uint64x2_t k    = vreinterpretq_u64_u8(vld1q_u8(sec));
        const uint64x2_t dk   = veorq_u64(d, k);
        const uint32x2_t dklo = vmovn_u64(dk);
        const uint32x2_t dkhi = vshrn_n_u64(dk, 32);
        const uint64x2_t ds   = vextq_u64(d, d, 1);
        a = vaddq_u64(a, ds);
        return vmlal_u32(a, dklo, dkhi);
    };

    auto acc_stripe = [&](const u8* inp, const u8* sec) noexcept {
        acc0 = acc_q(acc0, inp +  0, sec +  0);
        acc1 = acc_q(acc1, inp + 16, sec + 16);
        acc2 = acc_q(acc2, inp + 32, sec + 32);
        acc3 = acc_q(acc3, inp + 48, sec + 48);
    };

    auto sc_q = [&](uint64x2_t a, const u8* sec) noexcept -> uint64x2_t {
        a = veorq_u64(a, vshrq_n_u64(a, 47));
        a = veorq_u64(a, vreinterpretq_u64_u8(vld1q_u8(sec)));
        const uint32x2_t lo = vmovn_u64(a);
        const uint32x2_t hi = vshrn_n_u64(a, 32);
        const uint64x2_t p0 = vmull_u32(lo, prime32);
        const uint64x2_t p1 = vshlq_n_u64(vmull_u32(hi, prime32), 32);
        return vaddq_u64(p0, p1);
    };

    auto scramble = [&](const u8* sec) noexcept {
        acc0 = sc_q(acc0, sec +  0);
        acc1 = sc_q(acc1, sec + 16);
        acc2 = sc_q(acc2, sec + 32);
        acc3 = sc_q(acc3, sec + 48);
    };

    const usize nb_blocks = (len - 1) / kBlockLen;
    const u8* const scramble_sec = secret + kSecretDefaultSize - kStripeLen;

    for (usize n = 0; n < nb_blocks; ++n) {
        const u8* const blk_in = input + n * kBlockLen;
        __builtin_prefetch(blk_in + 384, 0, 0);
        acc_stripe(blk_in +  0 * kStripeLen, secret +  0 * kSecretConsumeRate);
        acc_stripe(blk_in +  1 * kStripeLen, secret +  1 * kSecretConsumeRate);
        acc_stripe(blk_in +  2 * kStripeLen, secret +  2 * kSecretConsumeRate);
        acc_stripe(blk_in +  3 * kStripeLen, secret +  3 * kSecretConsumeRate);
        acc_stripe(blk_in +  4 * kStripeLen, secret +  4 * kSecretConsumeRate);
        acc_stripe(blk_in +  5 * kStripeLen, secret +  5 * kSecretConsumeRate);
        acc_stripe(blk_in +  6 * kStripeLen, secret +  6 * kSecretConsumeRate);
        acc_stripe(blk_in +  7 * kStripeLen, secret +  7 * kSecretConsumeRate);
        __builtin_prefetch(blk_in + 896, 0, 0);
        acc_stripe(blk_in +  8 * kStripeLen, secret +  8 * kSecretConsumeRate);
        acc_stripe(blk_in +  9 * kStripeLen, secret +  9 * kSecretConsumeRate);
        acc_stripe(blk_in + 10 * kStripeLen, secret + 10 * kSecretConsumeRate);
        acc_stripe(blk_in + 11 * kStripeLen, secret + 11 * kSecretConsumeRate);
        acc_stripe(blk_in + 12 * kStripeLen, secret + 12 * kSecretConsumeRate);
        acc_stripe(blk_in + 13 * kStripeLen, secret + 13 * kSecretConsumeRate);
        acc_stripe(blk_in + 14 * kStripeLen, secret + 14 * kSecretConsumeRate);
        acc_stripe(blk_in + 15 * kStripeLen, secret + 15 * kSecretConsumeRate);
        scramble(scramble_sec);
    }

    const usize nb_stripes = ((len - 1) - (kBlockLen * nb_blocks)) / kStripeLen;
    const u8* const tail_in = input + nb_blocks * kBlockLen;
    for (usize s = 0; s < nb_stripes; ++s) {
        acc_stripe(tail_in + s * kStripeLen, secret + s * kSecretConsumeRate);
    }

    acc_stripe(input + len - kStripeLen, secret + kSecretDefaultSize - kStripeLen - 7);

    alignas(64) u64 acc[kAccNb];
    vst1q_u64(acc + 0, acc0);
    vst1q_u64(acc + 2, acc1);
    vst1q_u64(acc + 4, acc2);
    vst1q_u64(acc + 6, acc3);
    return merge_accs(acc, secret + 11, static_cast<u64>(len) * kPrime64_1);
}
#else
inline u64 hash_long_64b_simd(const u8* input, usize len, const u8* secret) noexcept {
    return hash_long_64b_scalar(input, len, secret);
}
#endif

} // namespace

u64 fnv1a64(const void* data, usize size, u64 seed) noexcept {
    const auto* p = static_cast<const u8*>(data);
    u64 h = seed;
    for (usize i = 0; i < size; ++i) {
        h ^= static_cast<u64>(p[i]);
        h *= kFnv1aPrime;
    }
    return h;
}

u64 xxh3_64_scalar(const void* data, usize size, u64 seed) noexcept {
    const auto* p = static_cast<const u8*>(data);
    if (size <= 16) return len_0to16_64b(p, size, kDefaultSecret, seed);
    if (size <= 128) return len_17to128_64b(p, size, kDefaultSecret, seed);
    if (size <= 240) return len_129to240_64b(p, size, kDefaultSecret, seed);

    if (seed == 0) {
        return hash_long_64b_scalar(p, size, kDefaultSecret);
    }
    alignas(64) u8 custom_secret[kSecretDefaultSize];
    init_custom_secret(custom_secret, seed);
    return hash_long_64b_scalar(p, size, custom_secret);
}

u64 xxh3_64(const void* data, usize size, u64 seed) noexcept {
    const auto* p = static_cast<const u8*>(data);
    if (size <= 16) return len_0to16_64b(p, size, kDefaultSecret, seed);
    if (size <= 128) return len_17to128_64b(p, size, kDefaultSecret, seed);
    if (size <= 240) return len_129to240_64b(p, size, kDefaultSecret, seed);

    if (seed == 0) {
        return hash_long_64b_simd(p, size, kDefaultSecret);
    }
    alignas(64) u8 custom_secret[kSecretDefaultSize];
    init_custom_secret(custom_secret, seed);
    return hash_long_64b_simd(p, size, custom_secret);
}

} // namespace ae::core
