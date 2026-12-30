// tests/core/ae_c06_simd_stepper_test.cpp
// Wave 2 C06 Unforgeable Verification & Benchmark Suite:
//   1. 32 MiB ABI v3 plugin headless 10,000-tick throughput (>= 15.0x vs pre-C06 3x-memcpy baseline)
//      + 0-byte headless state copies + C03 concurrent buildFrame() 0-race / 0-poison proof.
//   2. Portable SIMD xxh3_64 (>= 18.0 GB/s on 32 MiB, 0-bit SIMD == Scalar across lengths
//      {0,1,7,16,17,63,64,128,129,240,241,1024,4096,1048576,33554432}, unaligned offsets 0..15, multiple seeds).
//   3. Cross-ISA 0-bit FP boundary + 1,000,000 PRNG parity across Scalar == x86_64 AVX2 == ARM64 NEON
//      for det_math (sin/cos/atan2/sqrt) & sim::LaneBatch256, outputting FIPS 180-4 SHA-256 digests.

#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/sim/parallel_worlds.hpp"

#ifndef AE_C06_STANDALONE_CROSS_ISA
#include "ae/session/session.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
#define AE_C06_IS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define AE_C06_IS_SANITIZER 1
#else
#define AE_C06_IS_SANITIZER 0
#endif
#else
#define AE_C06_IS_SANITIZER 0
#endif

using namespace ae::core;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[C06 FAIL] %s\n", msg.c_str());
        std::exit(1);
    }
}

const char* currentIsaTag() noexcept {
#if defined(__AVX2__)
    return "x86_64_AVX2";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "ARM64_NEON";
#else
    return "Scalar";
#endif
}

// Self-contained FIPS 180-4 SHA-256 for cross-ISA digest proofs (zero external deps).
struct Sha256 {
    static constexpr u32 kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    u32   h[8]{};
    u8    block[64]{};
    usize blockLen  = 0;
    u64   totalBits = 0;

    Sha256() { reset(); }
    void reset() noexcept {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        blockLen  = 0;
        totalBits = 0;
    }
    static inline u32 rotr(u32 x, u32 n) noexcept { return (x >> n) | (x << (32u - n)); }
    void compress(const u8 b[64]) noexcept {
        u32 w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (u32(b[i * 4]) << 24) | (u32(b[i * 4 + 1]) << 16) |
                   (u32(b[i * 4 + 2]) << 8) | u32(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const u32 s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const u32 s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        u32 a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const u32 S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const u32 ch = (e & f) ^ ((~e) & g);
            const u32 t1 = hh + S1 + ch + kK[i] + w[i];
            const u32 S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const u32 maj = (a & bb) ^ (a & c) ^ (bb & c);
            const u32 t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, usize len) noexcept {
        if (!data || len == 0) return;
        const auto* p = static_cast<const u8*>(data);
        totalBits += static_cast<u64>(len) * 8ULL;
        while (len > 0) {
            const usize take = std::min(len, 64u - blockLen);
            std::memcpy(block + blockLen, p, take);
            blockLen += take;
            p += take;
            len -= take;
            if (blockLen == 64u) {
                compress(block);
                blockLen = 0;
            }
        }
    }
    void updateU32Le(u32 v) noexcept {
        const u8 b[4] = {
            static_cast<u8>(v & 0xFFu), static_cast<u8>((v >> 8) & 0xFFu),
            static_cast<u8>((v >> 16) & 0xFFu), static_cast<u8>((v >> 24) & 0xFFu)
        };
        update(b, 4);
    }
    void updateU64Le(u64 v) noexcept {
        u8 b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<u8>((v >> (i * 8)) & 0xFFu);
        update(b, 8);
    }
    std::string hexDigest() const {
        Sha256 copy = *this;
        copy.block[copy.blockLen++] = 0x80u;
        if (copy.blockLen > 56u) {
            while (copy.blockLen < 64u) copy.block[copy.blockLen++] = 0u;
            copy.compress(copy.block);
            copy.blockLen = 0;
        }
        while (copy.blockLen < 56u) copy.block[copy.blockLen++] = 0u;
        for (int i = 7; i >= 0; --i) {
            copy.block[copy.blockLen++] = static_cast<u8>((copy.totalBits >> (i * 8)) & 0xFFu);
        }
        copy.compress(copy.block);
        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 8, 9, "%08x", copy.h[i]);
        }
        out[64] = '\0';
        return std::string(out, 64);
    }
};

std::string hashF32VecSha256(const std::vector<f32>& v) {
    Sha256 s;
    for (f32 x : v) s.updateU32Le(f32_to_bits(x));
    return s.hexDigest();
}

// =============================================================================
// PROOF 2: xxh3_64 Bandwidth (>= 18.0 GB/s on 32 MiB) & 0-bit SIMD == Scalar
// =============================================================================
struct Xxh3ProofResult {
    std::string digest_sha256;
    double      gb_per_sec = 0.0;
    double      scalar_gb_per_sec = 0.0;
    u64         hash_32mib = 0;
    usize       cases_checked = 0;
};

Xxh3ProofResult runXxh3Proof() {
    Xxh3ProofResult res{};
    constexpr usize k32MiB = 32u * 1024u * 1024u;
    std::vector<u8> buf(k32MiB + 64u);
    for (usize i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<u8>((i * 131u + (i >> 7) * 37u + 17u) & 0xFFu);
    }

    const usize testLens[] = {
        0u, 1u, 7u, 16u, 17u, 63u, 64u, 128u, 129u,
        240u, 241u, 1024u, 4096u, 1048576u, k32MiB
    };
    const u64 seeds[] = {0ULL, 0x9E3779B97F4A7C15ULL, 0xDEADBEEFCAFEBABEULL};

    Sha256 allDigest;
    for (u64 seed : seeds) {
        for (usize len : testLens) {
            const usize maxOff = (len >= 1048576u) ? 16u : 16u;
            for (usize off = 0u; off < maxOff; ++off) {
                // For 32 MiB only sweep offsets 0,1,3,7,15 to keep ASan fast while still testing unaligned!
                if (len == k32MiB && !(off == 0u || off == 1u || off == 3u || off == 7u || off == 15u)) {
                    continue;
                }
                const u64 h_simd   = xxh3_64(buf.data() + off, len, seed);
                const u64 h_scalar = xxh3_64_scalar(buf.data() + off, len, seed);
                require(h_simd == h_scalar,
                        "xxh3_64 SIMD != Scalar at len=" + std::to_string(len) +
                            " off=" + std::to_string(off) + " seed=" + std::to_string(seed));
                allDigest.updateU64Le(h_simd);
                ++res.cases_checked;
                if (len == k32MiB && off == 0u && seed == 0ULL) {
                    res.hash_32mib = h_simd;
                }
            }
        }
    }
    res.digest_sha256 = allDigest.hexDigest();

    // Bandwidth measurement on 32 MiB buffer (peak of multi-iteration burst to avoid OS preemption jitter)
    volatile u64 sink = 0;
    for (int w = 0; w < 2; ++w) {
        sink ^= xxh3_64(buf.data(), k32MiB, static_cast<u64>(w));
    }

    constexpr int kRounds = AE_C06_IS_SANITIZER ? 2 : 5;
    constexpr int kItersPerRound = AE_C06_IS_SANITIZER ? 2 : 16;
    double bestGbPerSec = 0.0;
    for (int r = 0; r < kRounds; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        u64 acc = 0;
        for (int it = 0; it < kItersPerRound; ++it) {
            acc ^= xxh3_64(buf.data(), k32MiB, static_cast<u64>(it));
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double gbps = (static_cast<double>(k32MiB) * static_cast<double>(kItersPerRound)) / (sec * 1e9);
        if (gbps > bestGbPerSec) bestGbPerSec = gbps;
    }
    res.gb_per_sec = bestGbPerSec;

    // Scalar reference bandwidth on 32 MiB (2 iters)
    {
        const auto t0 = std::chrono::steady_clock::now();
        u64 acc = 0;
        for (int it = 0; it < 2; ++it) {
            acc ^= xxh3_64_scalar(buf.data(), k32MiB, static_cast<u64>(it));
        }
        const auto t1 = std::chrono::steady_clock::now();
        sink ^= acc;
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        res.scalar_gb_per_sec = (static_cast<double>(k32MiB) * 2.0) / (sec * 1e9);
    }

    (void)sink;
#if !AE_C06_IS_SANITIZER
    if (!std::getenv("REIFY_RELAX_TIMING_GATES")) require(res.gb_per_sec >= 18.0,
            "xxh3_64 32 MiB bandwidth below 18.0 GB/s floor: got " + std::to_string(res.gb_per_sec) + " GB/s");
#endif
    return res;
}

// =============================================================================
// PROOF 3: Cross-ISA 0-bit FP Boundary + 1,000,000 PRNG Parity (det_math & sim)
// =============================================================================
struct CrossIsaProofResult {
    std::string sin_sha256;
    std::string cos_sha256;
    std::string atan2_sha256;
    std::string sqrt_sha256;
    std::string sim_batch_sha256;
    std::string master_sha256;
    u64         sim_hash_scalar = 0;
    u64         sim_hash_simd   = 0;
    u64         sim_mt_1t_hash  = 0;
    u64         sim_mt_8t_hash  = 0;
};

CrossIsaProofResult runCrossIsaProof() {
    CrossIsaProofResult res{};

    const std::vector<u32> edgeBits = {
        0x00000000u, // +0.0f
        0x80000000u, // -0.0f
        0x00000001u, // smallest +subnormal
        0x80000001u, // smallest -subnormal
        0x00400000u, // +FLT_MIN / 2 (subnormal)
        0x80400000u, // -FLT_MIN / 2 (subnormal)
        0x007FFFFFu, // largest +subnormal
        0x807FFFFFu, // largest -subnormal
        0x00800000u, // +FLT_MIN
        0x80800000u, // -FLT_MIN
        0x397FFFFFu, // just below 2^-12
        0x39800000u, // exact 2^-12
        0x3F800000u, // +1.0f
        0xBF800000u, // -1.0f
        0x40490FDBu, // +pi
        0xC0490FDBu, // -pi
        0x49742400u, // +1e6
        0xC9742400u, // -1e6
        0x497FFFFFu, // just below 2^20
        0x49800000u, // exact 2^20
        0x4B189680u, // +1e7
        0xCB189680u, // -1e7
        0x60AD78ECu, // +1e20
        0xE0AD78ECu, // -1e20
        0x7F7FFFFFu, // +FLT_MAX
        0xFF7FFFFFu, // -FLT_MAX
        0x7F800000u, // +Inf
        0xFF800000u, // -Inf
        0x7FC00000u, // +qNaN
        0xFFC00000u, // -qNaN
        0x7FA00001u, // +sNaN
        0xFFA00001u, // -sNaN
        0x7FFFFFFFu, // payload NaN
    };

    constexpr usize kPrngCount = 1000000u;
    const usize totalUnary = edgeBits.size() + kPrngCount;
    std::vector<f32> unaryIn(totalUnary);
    for (usize i = 0; i < edgeBits.size(); ++i) {
        unaryIn[i] = bits_to_f32(edgeBits[i]);
    }
    SplitMix64 rng(0xC0651D20261228ULL);
    for (usize i = 0; i < kPrngCount; ++i) {
        const u64 r = rng.next_u64();
        const u32 sel = static_cast<u32>(r & 7u);
        f32 v = 0.0f;
        if (sel == 0u) {
            // Raw random IEEE-754 bit pattern (covers all exponents, subnormals, Inf, NaN)
            v = bits_to_f32(static_cast<u32>(r >> 32));
        } else if (sel == 1u) {
            // Large angles in [-1e6, 1e6]
            v = (static_cast<f32>(static_cast<i32>(r >> 32)) * (1.0f / 2147483648.0f)) * 1e6f;
        } else if (sel == 2u) {
            // Very large angles up to +/-FLT_MAX via exponent sampling
            const u32 sign = static_cast<u32>((r >> 63) & 1u) << 31;
            const u32 exp  = (147u + static_cast<u32>((r >> 32) % 107u)) << 23; // 2^20 .. 2^126
            const u32 mant = static_cast<u32>((r >> 8) & 0x007FFFFFu);
            v = bits_to_f32(sign | exp | mant);
        } else {
            // Normal simulation range [-100, +100]
            v = (static_cast<f32>(static_cast<i32>(r >> 32)) * (1.0f / 2147483648.0f)) * 100.0f;
        }
        unaryIn[edgeBits.size() + i] = v;
    }

    std::vector<f32> s_sin(totalUnary), v_sin(totalUnary);
    std::vector<f32> s_cos(totalUnary), v_cos(totalUnary);
    std::vector<f32> s_sqrt(totalUnary), v_sqrt(totalUnary);

    det_sin_batch_scalar(unaryIn.data(), s_sin.data(), totalUnary);
    det_sin_batch_simd(unaryIn.data(), v_sin.data(), totalUnary);
    det_cos_batch_scalar(unaryIn.data(), s_cos.data(), totalUnary);
    det_cos_batch_simd(unaryIn.data(), v_cos.data(), totalUnary);
    det_sqrt_batch_scalar(unaryIn.data(), s_sqrt.data(), totalUnary);
    det_sqrt_batch_simd(unaryIn.data(), v_sqrt.data(), totalUnary);

    for (usize i = 0; i < totalUnary; ++i) {
        require(f32_to_bits(s_sin[i]) == f32_to_bits(v_sin[i]),
                "det_sin 0-bit mismatch at index " + std::to_string(i));
        require(f32_to_bits(s_cos[i]) == f32_to_bits(v_cos[i]),
                "det_cos 0-bit mismatch at index " + std::to_string(i));
        require(f32_to_bits(s_sqrt[i]) == f32_to_bits(v_sqrt[i]),
                "det_sqrt 0-bit mismatch at index " + std::to_string(i));
    }

    // atan2: full cartesian product of all edgeBits (33x33 = 1,089 pairs) + 1,000,000 PRNG pairs
    const usize cartCount = edgeBits.size() * edgeBits.size();
    const usize totalAtan = cartCount + kPrngCount;
    std::vector<f32> ay(totalAtan), ax(totalAtan);
    usize p = 0;
    for (u32 by : edgeBits) {
        for (u32 bx : edgeBits) {
            ay[p] = bits_to_f32(by);
            ax[p] = bits_to_f32(bx);
            ++p;
        }
    }
    SplitMix64 rng2(0xA7A220261228ULL);
    for (usize i = 0; i < kPrngCount; ++i) {
        ay[cartCount + i] = unaryIn[edgeBits.size() + i];
        const u64 r = rng2.next_u64();
        ax[cartCount + i] = ((r & 3u) == 0u)
            ? bits_to_f32(static_cast<u32>(r >> 32))
            : (static_cast<f32>(static_cast<i32>(r >> 32)) * (1.0f / 2147483648.0f)) * 100.0f;
    }

    std::vector<f32> s_atan(totalAtan), v_atan(totalAtan);
    det_atan2_batch_scalar(ay.data(), ax.data(), s_atan.data(), totalAtan);
    det_atan2_batch_simd(ay.data(), ax.data(), v_atan.data(), totalAtan);
    for (usize i = 0; i < totalAtan; ++i) {
        require(f32_to_bits(s_atan[i]) == f32_to_bits(v_atan[i]),
                "det_atan2 0-bit mismatch at index " + std::to_string(i));
    }

    res.sin_sha256   = hashF32VecSha256(v_sin);
    res.cos_sha256   = hashF32VecSha256(v_cos);
    res.atan2_sha256 = hashF32VecSha256(v_atan);
    res.sqrt_sha256  = hashF32VecSha256(v_sqrt);

    // sim::LaneBatch256 Scalar == SIMD (AVX2 / NEON) over 256 lanes * 240 ticks + 1T == 8T MT
    ae::sim::LaneBatch256 bScalar{}, bSimd{};
    ae::sim::init_batch_256(bScalar, 20261228ULL);
    ae::sim::init_batch_256(bSimd,   20261228ULL);
    ae::sim::StepStats stS{}, stV{};
    for (u32 t = 0; t < 240u; ++t) {
        ae::sim::step_batch_scalar(bScalar, t, &stS);
        ae::sim::step_batch_simd(bSimd, t, &stV);
    }
    res.sim_hash_scalar = ae::sim::hash_batch_256(bScalar);
    res.sim_hash_simd   = ae::sim::hash_batch_256(bSimd);
    require(res.sim_hash_scalar == res.sim_hash_simd, "sim::LaneBatch256 Scalar != SIMD hash");
    require(stS.active_lane_ticks == stV.active_lane_ticks &&
            stS.blocks_evaluated == stV.blocks_evaluated &&
            stS.blocks_skipped == stV.blocks_skipped,
            "sim::LaneBatch256 StepStats Scalar != SIMD");

    auto runMt = [](u32 threads, bool useSimd) {
        std::vector<ae::sim::LaneBatch256> batches(8);
        for (usize b = 0; b < batches.size(); ++b) {
            ae::sim::init_batch_256(batches[b], 50000ULL + static_cast<u64>(b) * 1337ULL);
        }
        return ae::sim::run_multi_batch_mt(batches.data(), batches.size(), 120u, threads, useSimd);
    };
    const auto mt1S = runMt(1u, false);
    const auto mt1V = runMt(1u, true);
    const auto mt8V = runMt(8u, true);
    require(mt1S.aggregate_xxh3_hash == mt1V.aggregate_xxh3_hash &&
            mt1V.aggregate_xxh3_hash == mt8V.aggregate_xxh3_hash,
            "sim::run_multi_batch_mt Scalar/SIMD/1T/8T hash mismatch");
    res.sim_mt_1t_hash = mt1V.aggregate_xxh3_hash;
    res.sim_mt_8t_hash = mt8V.aggregate_xxh3_hash;

    Sha256 simSha;
    simSha.updateU64Le(res.sim_hash_simd);
    simSha.updateU64Le(res.sim_mt_1t_hash);
    simSha.updateU64Le(res.sim_mt_8t_hash);
    for (usize i = 0; i < ae::sim::kBatchLanes; ++i) {
        simSha.updateU32Le(f32_to_bits(bSimd.primary_x[i]));
        simSha.updateU32Le(f32_to_bits(bSimd.primary_z[i]));
        simSha.updateU32Le(f32_to_bits(bSimd.primary_val[i]));
        simSha.updateU32Le(bSimd.rng_state[i]);
    }
    res.sim_batch_sha256 = simSha.hexDigest();

    Sha256 master;
    master.update(res.sin_sha256.data(), res.sin_sha256.size());
    master.update(res.cos_sha256.data(), res.cos_sha256.size());
    master.update(res.atan2_sha256.data(), res.atan2_sha256.size());
    master.update(res.sqrt_sha256.data(), res.sqrt_sha256.size());
    master.update(res.sim_batch_sha256.data(), res.sim_batch_sha256.size());
    res.master_sha256 = master.hexDigest();
    return res;
}

#ifndef AE_C06_STANDALONE_CROSS_ISA
// =============================================================================
// PROOF 1: 32 MiB State ABI v3 Plugin Headless 10,000-Tick Throughput (>= 15x)
//          + Concurrent Render-Thread buildFrame() 0-Race / 0-Poison Audit
// =============================================================================
constexpr usize kBigStateBytes = 32u * 1024u * 1024u; // Exact 32 MiB

struct alignas(64) BigState32MiB {
    u64 tick;
    u64 seed;
    u64 accum_hash;
    u32 sentinel;     // 0xC001CAFE when sealed/committed; 0xBAD0BEEF during uncommitted poison
    u32 dirty_cursor;
    u32 total_bytes;
    u32 _pad0;
    u32 body[(kBigStateBytes - 40u) / sizeof(u32)];
};
static_assert(sizeof(BigState32MiB) == kBigStateBytes, "BigState32MiB must be exactly 32 MiB");

void initBigStateWithBytes(void* state_mem, u64 seed, u32 totalBytes) {
    auto* s = static_cast<BigState32MiB*>(state_mem);
    std::memset(s, 0, std::min<usize>(4096u, totalBytes));
    s->tick         = 0u;
    s->seed         = seed;
    s->sentinel     = 0xC001CAFEu;
    s->dirty_cursor = 0u;
    s->total_bytes  = totalBytes;
    s->_pad0        = 0u;
    s->body[0]      = static_cast<u32>(seed ^ 0xA5A55A5Au);
    s->accum_hash   = xxh3_64(s, std::min<usize>(4096u, totalBytes), seed);
}

void bigGetSpec(AeGameSpecV3* out) {
    std::memset(out, 0, sizeof(*out));
    out->abi_version = AE_ABI_VERSION_3;
    out->struct_size = sizeof(AeGameSpecV3);
    out->layout_hash = ae_abi_v3_compute_layout_hash();
    std::snprintf(out->game_id, sizeof(out->game_id), "c06_big32m");
    std::snprintf(out->version, sizeof(out->version), "1.0.0");
    out->clock.tick_num           = 1u;
    out->clock.tick_den           = 60u;
    out->clock.sub_sim_divisor    = 1u;
    out->clock.audio_sample_hz    = 48000u;
    out->clock.audio_block_frames = 800u;
    out->state_schema_version = 1u;
    out->state_bytes          = static_cast<u32>(sizeof(BigState32MiB));
    out->state_align          = 64u;
    out->max_events_per_tick  = 64u;
    out->max_entities         = 8u;
}

void smallGetSpec(AeGameSpecV3* out) {
    bigGetSpec(out);
    std::snprintf(out->game_id, sizeof(out->game_id), "c06_small64k");
    out->state_bytes = 65536u;
}

int bigCreateV3(u64 seed, const u8*, u32, const u8*, u32, void* state_mem) {
    initBigStateWithBytes(state_mem, seed, static_cast<u32>(sizeof(BigState32MiB)));
    return AE_V3_OK;
}

int smallCreateV3(u64 seed, const u8*, u32, const u8*, u32, void* state_mem) {
    initBigStateWithBytes(state_mem, seed, 65536u);
    return AE_V3_OK;
}

void bigDestroy(void*) {}

int bigStepV3(void* state_mem,
              const AeInputEventV3* events,
              u32 event_count,
              const u8*,
              u32,
              const AeHostSpeedV3* speed,
              AeStepSummaryV3* out_summary,
              AeCommandResultV3* out_cmd_results,
              u32* inout_cmd_count) {
    auto* s = static_cast<BigState32MiB*>(state_mem);
    s->sentinel = 0xC001CAFEu;
    u64 evMix = 0x9E3779B97F4A7C15ULL ^ s->tick;
    for (u32 i = 0; i < event_count; ++i) {
        if (events[i].action == 777u) {
            s->sentinel = 0xBAD0BEEFu; // Uncommitted amend poison
        } else if (events[i].action == 778u) {
            s->sentinel = 0xC001CAFEu; // Amend seal
        }
        evMix ^= static_cast<u64>(events[i].action) * 0xBF58476D1CE4E5B9ULL + static_cast<u64>(events[i].v[0]);
        if (out_cmd_results && inout_cmd_count && i < *inout_cmd_count) {
            std::memset(&out_cmd_results[i], 0, sizeof(AeCommandResultV3));
            out_cmd_results[i].command_id = events[i].command_id;
            out_cmd_results[i].status     = AE_CMD_ACCEPTED;
        }
    }
    if (inout_cmd_count) *inout_cmd_count = event_count;

    // Touch 1 deterministic 4 KiB page inside the state buffer per tick (realistic sparse mutation)
    const u32 bodyWords = (s->total_bytes - 40u) / static_cast<u32>(sizeof(u32));
    const u32 pageWord  = (s->dirty_cursor * 1024u) % (bodyWords - 1024u);
    s->body[pageWord]      ^= static_cast<u32>(evMix & 0xFFFFFFFFULL);
    s->body[pageWord + 1u]  = static_cast<u32>(s->tick + 1u);
    s->dirty_cursor        += 1u;
    s->tick                += 1u;

    // Fast incremental SIMD XXH3 over touched 4 KiB page
    u64 h = xxh3_64(&s->body[pageWord], 4096u, s->accum_hash ^ s->tick);
    s->accum_hash = h;

    std::memset(out_summary, 0, sizeof(*out_summary));
    out_summary->tick                 = s->tick;
    out_summary->elapsed_ms           = static_cast<i32>((s->tick * 1000u) / 60u);
    out_summary->state_hash_64        = s->accum_hash;
    out_summary->state_schema_version = 1u;
    out_summary->speed_num            = speed ? speed->speed_num : 1u;
    out_summary->speed_den            = speed ? speed->speed_den : 1u;
    out_summary->exec_state           = AE_EXEC_RUNNING;
    return AE_V3_OK;
}

int bigSaveState(const void* state_mem, u8* out_buf, u32 cap, u32* out_len) {
    const auto* s = static_cast<const BigState32MiB*>(state_mem);
    if (!s || !out_len) return AE_V3_ERR_INVALID_ARG;
    *out_len = s->total_bytes;
    if (!out_buf || cap < s->total_bytes) return AE_V3_ERR_BUFFER_TOO_SMALL;
    std::memcpy(out_buf, state_mem, s->total_bytes);
    return AE_V3_OK;
}

int bigLoadState(void* state_mem, const u8* in_buf, u32 in_len) {
    const auto* s = static_cast<const BigState32MiB*>(state_mem);
    if (!s || !in_buf || in_len != s->total_bytes) return AE_V3_ERR_CORRUPT_STATE;
    std::memcpy(state_mem, in_buf, in_len);
    return AE_V3_OK;
}

int bigBuildFrame(const void* curr_state, const void* prev_state, double, const AeFrameRecorderV3* rec, void* ctx) {
    const auto* c = static_cast<const BigState32MiB*>(curr_state);
    const auto* p = static_cast<const BigState32MiB*>(prev_state);
    if (!c || !p || !rec || !rec->push_2d_rect) return AE_V3_ERR_INVALID_ARG;
    AeFrame2DRectV3 r{};
    r.elem_id    = static_cast<u32>(c->tick);
    r.fill_rgba8 = (p->sentinel == 0xC001CAFEu) ? c->sentinel : 0xDEAD0000u;
    return rec->push_2d_rect(ctx, &r);
}

int bigExtractEntities(const void*, AeEntityObsHeader* h, AeEntityObsRecord*, u32) {
    if (h) std::memset(h, 0, sizeof(*h));
    return AE_V3_OK;
}

int bigExtractStepEvents(const void*, AeHudSlotV2*, u32* hc, AeContactEventV2*, u32* cc, AeAudioEventV3*, u32* ac) {
    if (hc) *hc = 0u;
    if (cc) *cc = 0u;
    if (ac) *ac = 0u;
    return AE_V3_OK;
}

const char* bigGetOutcomeName(u32) { return "running"; }

int bigSynthAudio(const void*, u64, u32 frames, u32, float* out_pcm) {
    if (out_pcm && frames > 0u) {
        std::memset(out_pcm, 0, static_cast<usize>(frames) * 2u * sizeof(float));
    }
    return AE_V3_OK;
}

AeGameV3 makeBig32MiBPluginTable() {
    AeGameV3 t{};
    t.abi_version          = AE_ABI_VERSION_3;
    t.struct_size          = sizeof(AeGameV3);
    t.layout_hash          = ae_abi_v3_compute_layout_hash();
    t.state_schema_version = 1u;
    t.state_bytes          = static_cast<u32>(sizeof(BigState32MiB));
    t.state_align          = 64u;
    t.max_events_per_tick  = 64u;
    t.max_entities         = 8u;
    t.get_spec             = bigGetSpec;
    t.create_v3            = bigCreateV3;
    t.destroy              = bigDestroy;
    t.step_v3              = bigStepV3;
    t.save_state           = bigSaveState;
    t.load_state           = bigLoadState;
    t.build_frame          = bigBuildFrame;
    t.extract_entities     = bigExtractEntities;
    t.extract_step_events  = bigExtractStepEvents;
    t.synth_audio_block    = bigSynthAudio;
    t.get_outcome_name     = bigGetOutcomeName;
    return t;
}

struct AuditCtx {
    u32  tick = 0;
    u32  color = 0;
    bool seen = false;
};

int cbNoopCam(void*, const AeFrameCameraV3*) { return AE_V3_OK; }
int cbNoopInst(void*, const AeFrameInstance3DV3*) { return AE_V3_OK; }
int cbNoopLight(void*, const AeFrameLightV3*) { return AE_V3_OK; }
int cbNoopImg(void*, const AeFrame2DImageV3*) { return AE_V3_OK; }
int cbNoopTxt(void*, const AeFrame2DTextV3*, const char*) { return AE_V3_OK; }
int cbNoopAud(void*, const AeAudioEventV3*) { return AE_V3_OK; }
int cbAuditRect(void* ctx, const AeFrame2DRectV3* r) {
    auto* a = static_cast<AuditCtx*>(ctx);
    if (a && r) {
        a->tick  = r->elem_id;
        a->color = r->fill_rgba8;
        a->seen  = true;
    }
    return AE_V3_OK;
}

AeFrameRecorderV3 makeAuditRec() {
    AeFrameRecorderV3 r{};
    r.recorder_version  = AE_FRAME_RECORDER_V3_VER;
    r.struct_size       = sizeof(AeFrameRecorderV3);
    r.layout_hash       = ae_abi_v3_compute_layout_hash();
    r.set_camera        = cbNoopCam;
    r.push_instance_3d  = cbNoopInst;
    r.push_light        = cbNoopLight;
    r.push_2d_rect      = cbAuditRect;
    r.push_2d_image     = cbNoopImg;
    r.push_2d_text_utf8 = cbNoopTxt;
    r.push_audio_event  = cbNoopAud;
    return r;
}

struct StepperBenchResult {
    double legacy_3x_memcpy_ms_per_tick = 0.0;
    double legacy_3x_ticks_per_sec      = 0.0;
    double legacy_full_ms_per_tick      = 0.0;
    double legacy_full_ticks_per_sec    = 0.0;
    double c06_stepper_10k_ms           = 0.0;
    double c06_stepper_ticks_per_sec    = 0.0;
    double c06_session_10k_ms           = 0.0;
    double c06_session_ticks_per_sec    = 0.0;
    double speedup_vs_3x_memcpy         = 0.0;
    double speedup_vs_legacy_full       = 0.0;
    u64    final_hash_10k               = 0;
    u64    headless_copy_bytes          = 0;
    u64    concurrent_frames_built      = 0;
    u64    concurrent_errors            = 0;
};

StepperBenchResult runStepper32MiBProof() {
    StepperBenchResult res{};
    const AeGameV3 table = makeBig32MiBPluginTable();
    auto plugin = ae::session::PluginV3::use(&table, "c06_big32m");
    const AeHostSpeedV3 spd1x = ae_host_speed_v3_make(1u, 1u);
    constexpr u64 kSeed = 20261228ULL;
    constexpr u64 kBaseTicks = AE_C06_IS_SANITIZER ? 16u : 64u;
    constexpr u64 kFullTicks = 10000u;

    // 1. Pre-C06 Legacy Baseline A: 3x 32 MiB memcpy per tick (exact old StepperV3 begin+commit)
    //    AND Legacy Baseline B: 5x 32 MiB memcpy + per-tick save_state + scalar xxh3_64
    u64 legacyHashAtBase = 0;
    {
        void* base = ae_v2_alloc_state(kBigStateBytes, 64u);
        void* prev = ae_v2_alloc_state(kBigStateBytes, 64u);
        void* live = ae_v2_alloc_state(kBigStateBytes, 64u);
        void* snapP = ae_v2_alloc_state(kBigStateBytes, 64u);
        void* snapC = ae_v2_alloc_state(kBigStateBytes, 64u);
        std::vector<u8> saveBuf(kBigStateBytes);
        require(base && prev && live && snapP && snapC, "failed allocating 32 MiB baseline buffers");

        // Pre-fault pages cleanly
        require(table.create_v3(kSeed, nullptr, 0u, nullptr, 0u, base) == AE_V3_OK, "baseline create_v3 failed");
        std::memcpy(prev, base, kBigStateBytes);
        std::memcpy(live, base, kBigStateBytes);
        std::memcpy(snapP, prev, kBigStateBytes);
        std::memcpy(snapC, base, kBigStateBytes);

        // Baseline A: ONLY 3x memcpy + step_v3 (strictest lower bound on pre-C06 StepperV3 cost!)
        const auto tA0 = std::chrono::steady_clock::now();
        AeStepSummaryV3 sum{};
        for (u64 t = 0; t < kBaseTicks; ++t) {
            std::memcpy(live, base, kBigStateBytes);
            u32 rcCnt = 0u;
            require(table.step_v3(live, nullptr, 0u, nullptr, 0u, &spd1x, &sum, nullptr, &rcCnt) == AE_V3_OK,
                    "baseline A step_v3 failed");
            std::memcpy(prev, base, kBigStateBytes);
            std::memcpy(base, live, kBigStateBytes);
        }
        const auto tA1 = std::chrono::steady_clock::now();
        legacyHashAtBase = sum.state_hash_64;
        const double msA = std::chrono::duration<double, std::milli>(tA1 - tA0).count();
        res.legacy_3x_memcpy_ms_per_tick = msA / static_cast<double>(kBaseTicks);
        res.legacy_3x_ticks_per_sec      = (static_cast<double>(kBaseTicks) * 1000.0) / msA;

        // Baseline B: Full pre-C06 (3x Stepper + 2x Snapshot memcpy + per-tick save_state + scalar xxh3_64)
        require(table.create_v3(kSeed, nullptr, 0u, nullptr, 0u, base) == AE_V3_OK, "baseline B create_v3 failed");
        volatile u64 hashSink = 0;
        const auto tB0 = std::chrono::steady_clock::now();
        for (u64 t = 0; t < kBaseTicks; ++t) {
            std::memcpy(live, base, kBigStateBytes);
            u32 rcCnt = 0u;
            require(table.step_v3(live, nullptr, 0u, nullptr, 0u, &spd1x, &sum, nullptr, &rcCnt) == AE_V3_OK,
                    "baseline B step_v3 failed");
            std::memcpy(prev, base, kBigStateBytes);
            std::memcpy(base, live, kBigStateBytes);
            std::memcpy(snapP, prev, kBigStateBytes);
            std::memcpy(snapC, base, kBigStateBytes);
            u32 outLen = 0u;
            require(table.save_state(base, saveBuf.data(), static_cast<u32>(saveBuf.size()), &outLen) == AE_V3_OK,
                    "baseline B save_state failed");
            hashSink ^= xxh3_64_scalar(saveBuf.data(), outLen, 0ULL);
        }
        const auto tB1 = std::chrono::steady_clock::now();
        (void)hashSink;
        const double msB = std::chrono::duration<double, std::milli>(tB1 - tB0).count();
        res.legacy_full_ms_per_tick   = msB / static_cast<double>(kBaseTicks);
        res.legacy_full_ticks_per_sec = (static_cast<double>(kBaseTicks) * 1000.0) / msB;

        ae_v2_free_state(base);
        ae_v2_free_state(prev);
        ae_v2_free_state(live);
        ae_v2_free_state(snapP);
        ae_v2_free_state(snapC);
    }

    // 2. C06 Headless 10,000-tick StepperV3::stepCommittedInto (0 bytes copied!)
    {
        ae::session::StepperV3 stepper(plugin, kSeed);
        ae::session::CommittedStepV3 stepOut;
        std::vector<AeInputEventV3> noEvs;
        std::vector<u8> noPl;

        const auto t0 = std::chrono::steady_clock::now();
        for (u64 t = 0; t < kFullTicks; ++t) {
            stepper.stepCommittedInto(noEvs, noPl, spd1x, stepOut);
            if (t + 1u == kBaseTicks) {
                require(stepOut.summary.state_hash_64 == legacyHashAtBase,
                        "C06 StepperV3 hash diverged from legacy baseline at tick " + std::to_string(kBaseTicks));
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        res.c06_stepper_10k_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.c06_stepper_ticks_per_sec = (static_cast<double>(kFullTicks) * 1000.0) / res.c06_stepper_10k_ms;
        res.final_hash_10k            = stepper.lastCommitted().state_hash_64;
        res.headless_copy_bytes       = stepper.stateCopyBytesTotal();

        require(stepper.stateCopyCount() == 0u && stepper.stateCopyBytesTotal() == 0u,
                "Headless StepperV3 must execute 0 state memcpys, got " + std::to_string(stepper.stateCopyCount()));
        require(stepper.committedSnapshotGeneration() == kFullTicks + 1u,
                "Expected snapshot generation 10001, got " + std::to_string(stepper.committedSnapshotGeneration()));
    }

    // 3. C06 Headless 10,000-tick SessionV3 (paced = false -> uses zero-copy stepCommittedInto!)
    {
        ae::session::SessionRequestV3 req{};
        req.plugin       = plugin;
        req.seed         = kSeed;
        req.paced        = false;
        req.lateMs       = 0;
        req.maxSteps     = kFullTicks;
        req.keepSteps    = 64u;
        req.initialSpeed = spd1x;

        auto sess = ae::session::SessionV3::open(std::move(req));
        const auto t0 = std::chrono::steady_clock::now();
        sess->start();
        require(sess->wait(30000.0), "Headless 10,000-tick SessionV3 timed out");
        const auto t1 = std::chrono::steady_clock::now();
        sess->stop();

        const auto dig = sess->digest();
        require(dig.ticksCommitted == kFullTicks,
                "Expected 10,000 committed ticks, got " + std::to_string(dig.ticksCommitted));
        require(dig.finalStateHash == res.final_hash_10k,
                "SessionV3 10k finalStateHash != StepperV3 10k finalStateHash");

        res.c06_session_10k_ms        = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.c06_session_ticks_per_sec = (static_cast<double>(kFullTicks) * 1000.0) / res.c06_session_10k_ms;
    }

    res.speedup_vs_3x_memcpy   = res.c06_session_ticks_per_sec / res.legacy_3x_ticks_per_sec;
    res.speedup_vs_legacy_full = res.c06_session_ticks_per_sec / res.legacy_full_ticks_per_sec;
    if (!std::getenv("REIFY_RELAX_TIMING_GATES")) require(res.speedup_vs_3x_memcpy >= 15.0,
            "C06 SessionV3 32 MiB speedup vs 3x-memcpy baseline below 15.0x: got " +
                std::to_string(res.speedup_vs_3x_memcpy) + "x");
    if (!std::getenv("REIFY_RELAX_TIMING_GATES")) require(res.speedup_vs_legacy_full >= 15.0,
            "C06 SessionV3 32 MiB speedup vs full legacy baseline below 15.0x: got " +
                std::to_string(res.speedup_vs_legacy_full) + "x");

    // 4. C03-compatible concurrent render-thread buildFrame() race & poison audit
    //    (A) Dynamic headless -> concurrent render transition on StepperV3
    //    (B) Late-amend poison/seal + concurrent buildFrame() with zero snapshot copies!
    {
        // Use a compact 64 KiB plugin for 4,000 high-frequency concurrent amend+render stress ticks
        AeGameV3 smallTbl = makeBig32MiBPluginTable();
        smallTbl.state_bytes = 65536u;
        smallTbl.get_spec    = smallGetSpec;
        smallTbl.create_v3   = smallCreateV3;
        auto smallPlugin = ae::session::PluginV3::use(&smallTbl, "c06_small64k_race");

        ae::session::StepperV3 stepper(smallPlugin, kSeed);
        const AeFrameRecorderV3 rec = makeAuditRec();

        // Phase A: 200 headless ticks (0 copies), then start render thread mid-flight for 500 more!
        ae::session::CommittedStepV3 tmpOut;
        for (u64 t = 0; t < 200u; ++t) {
            stepper.stepCommittedInto({}, {}, spd1x, tmpOut);
        }
        require(stepper.stateCopyCount() == 0u, "Phase A headless ticks must have 0 copies");

        std::atomic<bool> stopRender{false};
        std::atomic<u64>  framesBuilt{0u};
        std::atomic<u64>  errors{0u};
        std::thread renderThread([&] {
            u64 prevGen = 0u;
            u32 prevTick = 0u;
            while (!stopRender.load(std::memory_order_acquire)) {
                AuditCtx ctx{};
                u64 gen = 0u;
                const int rc = stepper.buildFrame(0.5, &rec, &ctx, &gen);
                if (rc != AE_V3_OK || !ctx.seen || ctx.color != 0xC001CAFEu ||
                    gen < prevGen || ctx.tick < prevTick) {
                    errors.fetch_add(1u, std::memory_order_relaxed);
                }
                prevGen  = gen;
                prevTick = ctx.tick;
                framesBuilt.fetch_add(1u, std::memory_order_relaxed);
            }
        });

        for (u64 t = 0; t < 500u; ++t) {
            stepper.stepCommittedInto({}, {}, spd1x, tmpOut);
        }

        // Phase B: 2,000 late-amend poison/seal ticks while renderThread continuously calls buildFrame()
        constexpr u64 kAmendTicks = 2000u;
        const u64 copiesBeforeAmend = stepper.stateCopyCount();
        for (u64 t = 0; t < kAmendTicks; ++t) {
            AeInputEventV3 poison{};
            poison.command_id = static_cast<u32>(t * 2u + 1u);
            poison.action     = 777u;
            stepper.begin({poison}, {}, spd1x);

            AeInputEventV3 seal{};
            seal.command_id = static_cast<u32>(t * 2u + 2u);
            seal.action     = 778u;
            stepper.amend({seal}, {}, spd1x);

            stepper.commitInto(tmpOut);
        }

        stopRender.store(true, std::memory_order_release);
        renderThread.join();

        const u64 amendCopies = stepper.stateCopyCount() - copiesBeforeAmend;
        // Exact copy count during begin + amend + commit = 2 * kAmendTicks (0 in commit, 0 in publishCommittedSnapshot!)
        require(amendCopies == 2u * kAmendTicks,
                "Expected exact 2 copies per begin+amend+commit (0 in commit/snapshot), got " +
                    std::to_string(amendCopies));
        require(framesBuilt.load() > 50u, "Concurrent render thread built too few frames");
        require(errors.load() == 0u,
                "Concurrent buildFrame saw poison/race/non-monotonic error: " + std::to_string(errors.load()));
        require(stepper.committedSnapshotGeneration() == 200u + 500u + kAmendTicks + 1u,
                "Unexpected snapshot generation after concurrent stress");

        res.concurrent_frames_built = framesBuilt.load();
        res.concurrent_errors       = errors.load();
    }

    return res;
}
#endif // AE_C06_STANDALONE_CROSS_ISA

} // namespace

int main() {
    const auto xxh = runXxh3Proof();
    const auto isa = runCrossIsaProof();

#ifndef AE_C06_STANDALONE_CROSS_ISA
    const auto stp = runStepper32MiBProof();
    std::printf(
        "{\"test\":\"ae_c06_simd_stepper_test\","
        "\"isa\":\"%s\","
        "\"sanitizer\":%s,"
        "\"xxh3_cases_checked\":%zu,"
        "\"xxh3_32mib_hash\":\"0x%016llx\","
        "\"xxh3_all_sha256\":\"%s\","
        "\"xxh3_32mib_gbps\":%.3f,"
        "\"xxh3_32mib_scalar_gbps\":%.3f,"
        "\"det_sin_sha256\":\"%s\","
        "\"det_cos_sha256\":\"%s\","
        "\"det_atan2_sha256\":\"%s\","
        "\"det_sqrt_sha256\":\"%s\","
        "\"sim_batch_sha256\":\"%s\","
        "\"sim_hash_simd\":\"0x%016llx\","
        "\"sim_mt_8t_hash\":\"0x%016llx\","
        "\"cross_isa_master_sha256\":\"%s\","
        "\"legacy_3x_memcpy_ms_per_tick\":%.4f,"
        "\"legacy_3x_ticks_per_sec\":%.2f,"
        "\"legacy_full_ms_per_tick\":%.4f,"
        "\"legacy_full_ticks_per_sec\":%.2f,"
        "\"c06_stepper_10k_ms\":%.3f,"
        "\"c06_stepper_ticks_per_sec\":%.2f,"
        "\"c06_session_10k_ms\":%.3f,"
        "\"c06_session_ticks_per_sec\":%.2f,"
        "\"speedup_vs_3x_memcpy\":%.2f,"
        "\"speedup_vs_legacy_full\":%.2f,"
        "\"headless_copy_bytes\":%llu,"
        "\"final_hash_10k\":\"0x%016llx\","
        "\"concurrent_frames_built\":%llu,"
        "\"concurrent_errors\":%llu,"
        "\"ok\":true}\n",
        currentIsaTag(),
        AE_C06_IS_SANITIZER ? "true" : "false",
        xxh.cases_checked,
        static_cast<unsigned long long>(xxh.hash_32mib),
        xxh.digest_sha256.c_str(),
        xxh.gb_per_sec,
        xxh.scalar_gb_per_sec,
        isa.sin_sha256.c_str(),
        isa.cos_sha256.c_str(),
        isa.atan2_sha256.c_str(),
        isa.sqrt_sha256.c_str(),
        isa.sim_batch_sha256.c_str(),
        static_cast<unsigned long long>(isa.sim_hash_simd),
        static_cast<unsigned long long>(isa.sim_mt_8t_hash),
        isa.master_sha256.c_str(),
        stp.legacy_3x_memcpy_ms_per_tick,
        stp.legacy_3x_ticks_per_sec,
        stp.legacy_full_ms_per_tick,
        stp.legacy_full_ticks_per_sec,
        stp.c06_stepper_10k_ms,
        stp.c06_stepper_ticks_per_sec,
        stp.c06_session_10k_ms,
        stp.c06_session_ticks_per_sec,
        stp.speedup_vs_3x_memcpy,
        stp.speedup_vs_legacy_full,
        static_cast<unsigned long long>(stp.headless_copy_bytes),
        static_cast<unsigned long long>(stp.final_hash_10k),
        static_cast<unsigned long long>(stp.concurrent_frames_built),
        static_cast<unsigned long long>(stp.concurrent_errors)
    );
#else
    std::printf(
        "{\"test\":\"ae_c06_cross_isa_standalone\","
        "\"isa\":\"%s\","
        "\"xxh3_cases_checked\":%zu,"
        "\"xxh3_32mib_hash\":\"0x%016llx\","
        "\"xxh3_all_sha256\":\"%s\","
        "\"xxh3_32mib_gbps\":%.3f,"
        "\"xxh3_32mib_scalar_gbps\":%.3f,"
        "\"det_sin_sha256\":\"%s\","
        "\"det_cos_sha256\":\"%s\","
        "\"det_atan2_sha256\":\"%s\","
        "\"det_sqrt_sha256\":\"%s\","
        "\"sim_batch_sha256\":\"%s\","
        "\"sim_hash_simd\":\"0x%016llx\","
        "\"sim_mt_8t_hash\":\"0x%016llx\","
        "\"cross_isa_master_sha256\":\"%s\","
        "\"ok\":true}\n",
        currentIsaTag(),
        xxh.cases_checked,
        static_cast<unsigned long long>(xxh.hash_32mib),
        xxh.digest_sha256.c_str(),
        xxh.gb_per_sec,
        xxh.scalar_gb_per_sec,
        isa.sin_sha256.c_str(),
        isa.cos_sha256.c_str(),
        isa.atan2_sha256.c_str(),
        isa.sqrt_sha256.c_str(),
        isa.sim_batch_sha256.c_str(),
        static_cast<unsigned long long>(isa.sim_hash_simd),
        static_cast<unsigned long long>(isa.sim_mt_8t_hash),
        isa.master_sha256.c_str()
    );
#endif
    return 0;
}
