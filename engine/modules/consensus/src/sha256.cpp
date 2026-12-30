// engine/modules/consensus/src/sha256.cpp
// Pure C++23 FIPS 180-4 SHA-256 reference implementation with optional runtime-detected
// hardware acceleration (x86_64 SHA-NI / ARMv8 Crypto). Zero external dependencies.

#include "ae/consensus/sha256.hpp"

#include <cstdio>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define AE_CONSENSUS_CAN_TRY_SHANI 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define AE_CONSENSUS_CAN_TRY_SHANI 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
#define AE_CONSENSUS_HAS_ARMV8_SHA256 1
#include <arm_neon.h>
#else
#define AE_CONSENSUS_HAS_ARMV8_SHA256 0
#endif

namespace ae::consensus {

namespace {

inline constexpr u32 kSha256Iv[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

inline constexpr u32 kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline constexpr u32 rotr32(u32 x, u32 n) noexcept {
    return (x >> n) | (x << (32u - n));
}

void compressBlockScalar(u32 h[8], const u8 b[64]) noexcept {
    u32 w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<u32>(b[i * 4 + 0]) << 24u) |
               (static_cast<u32>(b[i * 4 + 1]) << 16u) |
               (static_cast<u32>(b[i * 4 + 2]) << 8u)  |
               static_cast<u32>(b[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const u32 s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const u32 s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    u32 a = h[0], bb = h[1], c = h[2], d = h[3];
    u32 e = h[4], f  = h[5], g = h[6], hh = h[7];

    for (int i = 0; i < 64; ++i) {
        const u32 S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const u32 ch  = (e & f) ^ ((~e) & g);
        const u32 t1  = hh + S1 + ch + kSha256K[i] + w[i];
        const u32 S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const u32 maj = (a & bb) ^ (a & c) ^ (bb & c);
        const u32 t2  = S0 + maj;

        hh = g;
        g  = f;
        f  = e;
        e  = d + t1;
        d  = c;
        c  = bb;
        bb = a;
        a  = t1 + t2;
    }

    h[0] += a;
    h[1] += bb;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

#if AE_CONSENSUS_CAN_TRY_SHANI
bool detectShaNi() noexcept {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (__get_cpuid(1u, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    const bool has_ssse3  = (ecx & (1u << 9u)) != 0u;
    const bool has_sse4_1 = (ecx & (1u << 19u)) != 0u;
    if (!has_ssse3 || !has_sse4_1) {
        return false;
    }
    if (__get_cpuid_max(0u, nullptr) < 7u) {
        return false;
    }
    eax = ebx = ecx = edx = 0u;
    __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
    return (ebx & (1u << 29u)) != 0u;
}

__attribute__((target("sha,sse4.1")))
void compressBlockShaNi(u32 state[8], const u8 block[64]) noexcept {
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i tmp = _mm_shuffle_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[0])), 0xB1); // CDAB
    __m128i state1 = _mm_shuffle_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[4])), 0x1B); // EFGH
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8); // ABEF
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);      // CDGH
    const __m128i abef_save = state0;
    const __m128i cdgh_save = state1;

    __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 0)), shuf_mask);
    __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16)), shuf_mask);
    __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 32)), shuf_mask);
    __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 48)), shuf_mask);

#define AE_SHA_ROUND4(m, k_off)                                                                        \
    do {                                                                                               \
        __m128i msg = _mm_add_epi32((m), _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kSha256K[(k_off)]))); \
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);                                           \
        msg    = _mm_shuffle_epi32(msg, 0x0E);                                                         \
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);                                           \
    } while (0)

#define AE_SHA_SCHED(m0, m1, m2, m3)                                                                   \
    _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32((m0), (m1)), _mm_alignr_epi8((m3), (m2), 4)), (m3))

    AE_SHA_ROUND4(msg0, 0);
    AE_SHA_ROUND4(msg1, 4);  msg0 = AE_SHA_SCHED(msg0, msg1, msg2, msg3);
    AE_SHA_ROUND4(msg2, 8);  msg1 = AE_SHA_SCHED(msg1, msg2, msg3, msg0);
    AE_SHA_ROUND4(msg3, 12); msg2 = AE_SHA_SCHED(msg2, msg3, msg0, msg1);
    AE_SHA_ROUND4(msg0, 16); msg3 = AE_SHA_SCHED(msg3, msg0, msg1, msg2);
    AE_SHA_ROUND4(msg1, 20); msg0 = AE_SHA_SCHED(msg0, msg1, msg2, msg3);
    AE_SHA_ROUND4(msg2, 24); msg1 = AE_SHA_SCHED(msg1, msg2, msg3, msg0);
    AE_SHA_ROUND4(msg3, 28); msg2 = AE_SHA_SCHED(msg2, msg3, msg0, msg1);
    AE_SHA_ROUND4(msg0, 32); msg3 = AE_SHA_SCHED(msg3, msg0, msg1, msg2);
    AE_SHA_ROUND4(msg1, 36); msg0 = AE_SHA_SCHED(msg0, msg1, msg2, msg3);
    AE_SHA_ROUND4(msg2, 40); msg1 = AE_SHA_SCHED(msg1, msg2, msg3, msg0);
    AE_SHA_ROUND4(msg3, 44); msg2 = AE_SHA_SCHED(msg2, msg3, msg0, msg1);
    AE_SHA_ROUND4(msg0, 48); msg3 = AE_SHA_SCHED(msg3, msg0, msg1, msg2);
    AE_SHA_ROUND4(msg1, 52);
    AE_SHA_ROUND4(msg2, 56);
    AE_SHA_ROUND4(msg3, 60);

#undef AE_SHA_ROUND4
#undef AE_SHA_SCHED

    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);

    tmp    = _mm_shuffle_epi32(state0, 0x1B);       // FEBA
    state1 = _mm_shuffle_epi32(state1, 0xB1);       // DCHG
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);    // DCBA
    state1 = _mm_alignr_epi8(state1, tmp, 8);       // HGFE

    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[0]), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[4]), state1);
}
#endif

#if AE_CONSENSUS_HAS_ARMV8_SHA256
void compressBlockArmV8(u32 state[8], const u8 block[64]) noexcept {
    uint32x4_t abcd = vld1q_u32(&state[0]);
    uint32x4_t efgh = vld1q_u32(&state[4]);
    const uint32x4_t abcd_save = abcd;
    const uint32x4_t efgh_save = efgh;

    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block + 48)));

    auto round4 = [&](uint32x4_t m, int k_off) {
        const uint32x4_t tmp = vaddq_u32(m, vld1q_u32(&kSha256K[k_off]));
        const uint32x4_t prev_abcd = abcd;
        abcd = vsha256hq_u32(abcd, efgh, tmp);
        efgh = vsha256h2q_u32(efgh, prev_abcd, tmp);
    };
    auto sched = [](uint32x4_t s0, uint32x4_t s1, uint32x4_t s2, uint32x4_t s3) -> uint32x4_t {
        return vsha256su1q_u32(vsha256su0q_u32(s0, s1), s2, s3);
    };

    round4(m0, 0);
    round4(m1, 4);  m0 = sched(m0, m1, m2, m3);
    round4(m2, 8);  m1 = sched(m1, m2, m3, m0);
    round4(m3, 12); m2 = sched(m2, m3, m0, m1);
    round4(m0, 16); m3 = sched(m3, m0, m1, m2);
    round4(m1, 20); m0 = sched(m0, m1, m2, m3);
    round4(m2, 24); m1 = sched(m1, m2, m3, m0);
    round4(m3, 28); m2 = sched(m2, m3, m0, m1);
    round4(m0, 32); m3 = sched(m3, m0, m1, m2);
    round4(m1, 36); m0 = sched(m0, m1, m2, m3);
    round4(m2, 40); m1 = sched(m1, m2, m3, m0);
    round4(m3, 44); m2 = sched(m2, m3, m0, m1);
    round4(m0, 48); m3 = sched(m3, m0, m1, m2);
    round4(m1, 52);
    round4(m2, 56);
    round4(m3, 60);

    abcd = vaddq_u32(abcd, abcd_save);
    efgh = vaddq_u32(efgh, efgh_save);
    vst1q_u32(&state[0], abcd);
    vst1q_u32(&state[4], efgh);
}
#endif

bool hwAccelAvailable() noexcept {
#if AE_CONSENSUS_CAN_TRY_SHANI
    static const bool kAvailable = detectShaNi();
    return kAvailable;
#elif AE_CONSENSUS_HAS_ARMV8_SHA256
    return true;
#else
    return false;
#endif
}

inline void compressBlockAuto(u32 state[8], const u8 block[64], bool force_scalar) noexcept {
    if (!force_scalar) {
#if AE_CONSENSUS_CAN_TRY_SHANI
        if (hwAccelAvailable()) {
            compressBlockShaNi(state, block);
            return;
        }
#elif AE_CONSENSUS_HAS_ARMV8_SHA256
        compressBlockArmV8(state, block);
        return;
#endif
    }
    compressBlockScalar(state, block);
}

int hexNibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

} // namespace

void Sha256Hasher::reset() noexcept {
    std::memcpy(state_, kSha256Iv, sizeof(state_));
    total_bytes_ = 0u;
    buf_len_     = 0u;
}

void Sha256Hasher::update(const void* data, usize len) noexcept {
    if (len == 0u || data == nullptr) return;
    const auto* src = static_cast<const u8*>(data);
    total_bytes_ += static_cast<u64>(len);

    usize pos = 0u;
    if (buf_len_ > 0u) {
        const usize need = 64u - buf_len_;
        const usize take = (len < need) ? len : need;
        std::memcpy(buffer_ + buf_len_, src, take);
        buf_len_ += take;
        pos += take;
        if (buf_len_ == 64u) {
            compressBlockAuto(state_, buffer_, false);
            buf_len_ = 0u;
        }
    }
    while (pos + 64u <= len) {
        compressBlockAuto(state_, src + pos, false);
        pos += 64u;
    }
    if (pos < len) {
        const usize rem = len - pos;
        std::memcpy(buffer_, src + pos, rem);
        buf_len_ = rem;
    }
}

void Sha256Hasher::updateU32Le(u32 v) noexcept {
    const u8 le[4] = {
        static_cast<u8>(v & 0xFFu),
        static_cast<u8>((v >> 8u) & 0xFFu),
        static_cast<u8>((v >> 16u) & 0xFFu),
        static_cast<u8>((v >> 24u) & 0xFFu),
    };
    update(le, sizeof(le));
}

void Sha256Hasher::updateU64Le(u64 v) noexcept {
    const u8 le[8] = {
        static_cast<u8>(v & 0xFFu),
        static_cast<u8>((v >> 8u) & 0xFFu),
        static_cast<u8>((v >> 16u) & 0xFFu),
        static_cast<u8>((v >> 24u) & 0xFFu),
        static_cast<u8>((v >> 32u) & 0xFFu),
        static_cast<u8>((v >> 40u) & 0xFFu),
        static_cast<u8>((v >> 48u) & 0xFFu),
        static_cast<u8>((v >> 56u) & 0xFFu),
    };
    update(le, sizeof(le));
}

void Sha256Hasher::finalizeImpl(bool force_scalar, Hash256& out) noexcept {
    u32 h[8];
    std::memcpy(h, state_, sizeof(h));

    u8 tail[128]{};
    if (buf_len_ > 0u) {
        std::memcpy(tail, buffer_, buf_len_);
    }
    tail[buf_len_] = 0x80u;
    const usize pad_blocks = (buf_len_ + 1u + 8u <= 64u) ? 1u : 2u;
    const usize len_off    = pad_blocks * 64u - 8u;
    const u64   total_bits = total_bytes_ * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + static_cast<usize>(i)] = static_cast<u8>((total_bits >> ((7 - i) * 8)) & 0xFFu);
    }

    compressBlockAuto(h, tail, force_scalar);
    if (pad_blocks == 2u) {
        compressBlockAuto(h, tail + 64u, force_scalar);
    }

    for (usize i = 0u; i < 8u; ++i) {
        out.bytes[i * 4u + 0u] = static_cast<u8>((h[i] >> 24u) & 0xFFu);
        out.bytes[i * 4u + 1u] = static_cast<u8>((h[i] >> 16u) & 0xFFu);
        out.bytes[i * 4u + 2u] = static_cast<u8>((h[i] >> 8u) & 0xFFu);
        out.bytes[i * 4u + 3u] = static_cast<u8>(h[i] & 0xFFu);
    }
}

Hash256 Sha256Hasher::finalize() noexcept {
    Hash256 out{};
    finalizeImpl(false, out);
    return out;
}

Hash256 Sha256Hasher::finalizeScalar() noexcept {
    Hash256 out{};
    finalizeImpl(true, out);
    return out;
}

Hash256 sha256(const void* data, usize len) noexcept {
    Sha256Hasher h;
    h.update(data, len);
    return h.finalize();
}

Hash256 sha256Scalar(const void* data, usize len) noexcept {
    u32 h[8];
    std::memcpy(h, kSha256Iv, sizeof(h));
    const auto* src = static_cast<const u8*>(data);
    usize pos = 0u;
    if (src != nullptr) {
        while (pos + 64u <= len) {
            compressBlockScalar(h, src + pos);
            pos += 64u;
        }
    }
    u8 tail[128]{};
    const usize rem = (src != nullptr) ? (len - pos) : 0u;
    if (rem > 0u) {
        std::memcpy(tail, src + pos, rem);
    }
    tail[rem] = 0x80u;
    const usize pad_blocks = (rem + 1u + 8u <= 64u) ? 1u : 2u;
    const usize len_off    = pad_blocks * 64u - 8u;
    const u64   total_bits = static_cast<u64>((src != nullptr) ? len : 0u) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + static_cast<usize>(i)] = static_cast<u8>((total_bits >> ((7 - i) * 8)) & 0xFFu);
    }
    compressBlockScalar(h, tail);
    if (pad_blocks == 2u) {
        compressBlockScalar(h, tail + 64u);
    }
    Hash256 out{};
    for (usize i = 0u; i < 8u; ++i) {
        out.bytes[i * 4u + 0u] = static_cast<u8>((h[i] >> 24u) & 0xFFu);
        out.bytes[i * 4u + 1u] = static_cast<u8>((h[i] >> 16u) & 0xFFu);
        out.bytes[i * 4u + 2u] = static_cast<u8>((h[i] >> 8u) & 0xFFu);
        out.bytes[i * 4u + 3u] = static_cast<u8>(h[i] & 0xFFu);
    }
    return out;
}

bool sha256HardwareAccelerated() noexcept {
    return hwAccelAvailable();
}

std::string hash256ToHex(const Hash256& h) {
    static constexpr char kHex[17] = "0123456789abcdef";
    std::string out(64u, '0');
    for (usize i = 0u; i < 32u; ++i) {
        out[i * 2u + 0u] = kHex[(h.bytes[i] >> 4u) & 0x0Fu];
        out[i * 2u + 1u] = kHex[h.bytes[i] & 0x0Fu];
    }
    return out;
}

bool hexToHash256(const std::string& hex, Hash256& out) noexcept {
    if (hex.size() != 64u) return false;
    Hash256 tmp{};
    for (usize i = 0u; i < 32u; ++i) {
        const int hi = hexNibble(hex[i * 2u + 0u]);
        const int lo = hexNibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return false;
        tmp.bytes[i] = static_cast<u8>((hi << 4) | lo);
    }
    out = tmp;
    return true;
}

} // namespace ae::consensus
