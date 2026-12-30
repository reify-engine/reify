// tests/jit/ae_v02_jit_wavefront_test.cpp
// Exit-gate verification suite for ae::jit (Reify-IR v1, KernelBuilder, Reify-Wavefront, Reify-Slack):
//   1. 10+ malicious/malformed IR rejection checks + static WCET & 4 KiB CowRadixArena page-mask proofs
//   2. IEEE-754 special FP boundary parity (-0.0, +0.0, subnormal 1e-40, +/-Inf, sqrt(-1), NaN 0xFFC00001)
//      + MXCSR=0x1F80 prologue enforcement & restore check across Interpreter/PortableSIMD/ScalarJIT/AVX2Wavefront
//   3. 1,024 distinct physics/combat variants x 8 universes (8,192 universes), 1T == 8T 0-bit hash & Reify-Slack
//      + single-variant compile latency measurement
//   4. ARM64 AArch64 Scalar + 4-Wide NEON instruction-word unit tests (FPCR guard, zero FMA/fminnm/frsqrte)
//   5. `reify multiverse` CLI end-to-end JSON + RFMB binary batch verification (when reify path provided)

#include "ae/jit/jit.hpp"
#include "ae/core/cow_arena.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

using namespace ae::jit;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

std::string hex64(u64 v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// =============================================================================
// Test 1: Malicious / Malformed IR Rejection (>= 10 classes) + Static Proofs
// =============================================================================
void testStaticVerifierAndRejection() {
    std::printf("[Test 1] Static verifier rejection & WCET/PageMask proofs...\n");

    // (1) Empty program
    {
        AeIrProgram p{};
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::EmptyProgram, "Must reject empty program");
    }

    // (2) Undefined register read
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.code = {
            {AeIrOp::FADD, 0, 3, 4, 0},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::UndefinedRegister, "Must reject undefined register");
    }

    // (3) Loop underflow (unmatched FOR_END)
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.code = {
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::UnmatchedLoopEnd, "Must reject unmatched FOR_END");
    }

    // (4) Loop overflow / unclosed FOR_BEGIN
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.code = {
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(4u, 4u)},
            {AeIrOp::LOAD_STATE, 0, 0, 0, 0u},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::UnclosedLoop, "Must reject unclosed FOR_BEGIN");
    }

    // (5) State OOB (strided loop access exceeds state_bytes)
    {
        AeIrProgram p{};
        p.state_bytes = 32u; // bytes 0..31
        p.code = {
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(9u, 4u)}, // max offset = 8*4 = 32 -> end 36 > 32!
            {AeIrOp::LOAD_STATE, 0, 0, 0, 0u},
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::StateOffsetOutOfBounds, "Must reject loop-strided state OOB");
    }

    // (6) Unaligned state byte offset (imm = 2)
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.code = {
            {AeIrOp::LOAD_STATE, 0, 0, 0, 2u},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::UnalignedStateOffset, "Must reject unaligned state offset");
    }

    // (7) Unaligned loop stride (stride = 6)
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.code = {
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(4u, 6u)},
            {AeIrOp::LOAD_STATE, 0, 0, 0, 0u},
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::UnalignedLoopStride, "Must reject unaligned loop stride");
    }

    // (8) Excessive loop nesting (depth 3 > 2)
    {
        AeIrProgram p{};
        p.state_bytes = 256u;
        p.code = {
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(2u, 4u)},
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(2u, 4u)},
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(2u, 4u)},
            {AeIrOp::LOAD_STATE, 0, 0, 0, 0u},
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        auto pr = verifyProgram(p);
        CHECK(!pr.ok() && pr.error == VerifyError::LoopNestingExceeded, "Must reject loop nesting > 2");
    }

    // (9) Loop trip count out of range (0 and 4097)
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.code = {
            {AeIrOp::FOR_BEGIN, 0, 0, 0, packForBeginImm(0u, 4u)},
            {AeIrOp::FOR_END, 0, 0, 0, 0},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        CHECK(verifyProgram(p).error == VerifyError::InvalidLoopTripCount, "Must reject trip_count == 0");

        p.code[0].imm = packForBeginImm(4097u, 0u);
        CHECK(verifyProgram(p).error == VerifyError::InvalidLoopTripCount, "Must reject trip_count == 4097");
    }

    // (10) Register out of range (>= 32) & Type mismatch (i32 fed into FADD) & Slack OOB & Invalid opcode
    {
        AeIrProgram p{};
        p.state_bytes = 64u;
        p.consts = {1.0f};
        p.code = {
            {AeIrOp::CONST_F32, 32, 0, 0, 0u},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        CHECK(verifyProgram(p).error == VerifyError::RegisterOutOfRange, "Must reject reg >= 32");

        p.code = {
            {AeIrOp::CONST_I32, 0, 0, 0, 0u},
            {AeIrOp::FADD, 1, 0, 0, 0u},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        CHECK(verifyProgram(p).error == VerifyError::RegisterTypeMismatch, "Must reject i32 used in FADD");

        p.slack_slots = 2u;
        p.code = {
            {AeIrOp::CONST_F32, 0, 0, 0, 0u},
            {AeIrOp::SLACK_LT, 0, 0, 0, 2u},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        CHECK(verifyProgram(p).error == VerifyError::SlackSlotOutOfBounds, "Must reject slack slot OOB");

        p.code = {
            {static_cast<AeIrOp>(250u), 0, 0, 0, 0u},
            {AeIrOp::RET, 0, 0, 0, 0},
        };
        CHECK(verifyProgram(p).error == VerifyError::InvalidOpcode, "Must reject invalid opcode");
    }

    // (11) Valid nested loop (depth 2) + exact WCET + exact multi-page CowRadixArena page masks + binary round-trip
    {
        // State = 6 pages = 24,576 bytes. Read page 0 (off 0) and page 2 (off 8192); Write page 5 (off 20480).
        constexpr u32 kStateBytes = 6u * 4096u;
        KernelBuilder kb(kStateBytes, 1u);
        kb.for_range(4u, 16u, [&](KernelBuilder& b0) {
            b0.for_range(4u, 4u, [&](KernelBuilder& b1) {
                auto a = b1.load_f32(0u);       // page 0
                auto c = b1.load_f32(8192u);    // page 2
                auto s = b1.canon(a + c);
                b1.store_f32(20480u, s);        // page 5
            });
        });
        AeIrProgram prog = kb.build();
        CHECK(!kb.hasError(), "KernelBuilder nested loop must succeed");
        auto pr = verifyProgram(prog);
        CHECK(pr.ok(), "Nested loop program must verify OK");
        CHECK(pr.max_nesting == 2u, "max_nesting must be 2");
        CHECK(pr.read_page_mask == ((1ULL << 0u) | (1ULL << 2u)), "read_page_mask must be pages {0,2}");
        CHECK(pr.write_page_mask == (1ULL << 5u), "write_page_mask must be page {5}");
        CHECK(pr.wcet_ops > 0u, "wcet_ops must be positive");

        ae::core::DirtyPageBitmap dirty{};
        dirty.init(6u);
        pr.markWritePages(dirty);
        CHECK(dirty.dirty_count == 1u && dirty.is_dirty(5u) && !dirty.is_dirty(0u),
              "DirtyPageBitmap integration must mark exact write page 5");

        // Binary serialization roundtrip
        auto bin = serializeProgram(prog);
        AeIrProgram decoded{};
        CHECK(deserializeProgram(bin.data(), bin.size(), decoded), "Binary deserializeProgram must succeed");
        CHECK(hashProgram(prog) == hashProgram(decoded), "Program hash must match after binary roundtrip");

        // Execute nested loop on Interpreter vs Scalar JIT vs Wavefront JIT
        CompiledBatch batch;
        CHECK(batch.compile({prog}), "Nested loop batch compile must succeed");

        std::vector<f32> s_int(kStateBytes / 4u, 0.0f);
        for (u32 i = 0u; i < 16u; ++i) {
            s_int[i] = static_cast<f32>(i) * 1.25f;
            s_int[2048u + i] = static_cast<f32>(i) * -0.5f + 3.0f;
        }
        std::vector<f32> s_jit = s_int;
        f32 sl_int = 1e9f, sl_jit = 1e9f;
        batch[0].runScalar(s_int.data(), &sl_int, 1u, ExecBackend::Interpreter);
        batch[0].runScalar(s_jit.data(), &sl_jit, 1u, ExecBackend::NativeScalar);
        CHECK(std::memcmp(s_int.data(), s_jit.data(), kStateBytes) == 0,
              "Nested depth-2 loop Interpreter == NativeScalar JIT 0-bit match");
        CHECK(s_int[5120u + 15u] == (15.0f * 1.25f + (15.0f * -0.5f + 3.0f)),
              "Nested depth-2 loop final element value check");
    }
}

// =============================================================================
// Test 2: IEEE-754 Special Boundary Parity + RegI32 + Spill Regs (> 9) + MXCSR
// =============================================================================
void testSpecialFpBoundariesAndMxcsr() {
    std::printf("[Test 2] Special IEEE-754 FP boundaries, RegI32, >9 spills & MXCSR=0x1F80 guard...\n");

    // Layout: 32 x 4B = 128 bytes
    // Inputs in slots [0..15] (f32), [16..19] (i32)
    // Outputs written to slots [20..31] (f32 & i32)
    constexpr u32 kStateBytes = 32u * 4u;
    constexpr u32 kSlackSlots = 4u;

    KernelBuilder kb(kStateBytes, kSlackSlots);
    // Load 12 simultaneous live values to force virtual register spills (>= 9) on x86_64
    auto v0  = kb.load_f32(0u);   // -0.0f
    auto v1  = kb.load_f32(4u);   // +0.0f
    auto v2  = kb.load_f32(8u);   // subnormal 1e-40f
    auto v3  = kb.load_f32(12u);  // -subnormal -1e-40f
    auto v4  = kb.load_f32(16u);  // +Inf
    auto v5  = kb.load_f32(20u);  // -Inf
    auto v6  = kb.load_f32(24u);  // -1.0f (for sqrt(-1) -> NaN -> CANON_FP)
    auto v7  = kb.load_f32(28u);  // non-canonical NaN payload 0xFFC00001
    auto v8  = kb.load_f32(32u);  // normal 3.5f
    auto v9  = kb.load_f32(36u);  // normal 7.25f
    auto v10 = kb.load_f32(40u);  // sNaN-like payload 0x7F800001
    auto v11 = kb.load_f32(44u);  // 2.0f

    // 1. CANON_FP on -0.0 -> +0.0 and non-canonical NaN 0xFFC00001 -> 0x7FC00000
    auto c_neg0 = kb.canon(v0);
    auto c_nan  = kb.canon(v7);
    auto c_snan = kb.canon(v10);
    // 2. Subnormal arithmetic (must NOT flush to zero even if caller sets FTZ/DAZ!)
    auto sub_add = v2 + v2;            // 2e-40f (still subnormal!)
    auto sub_mul = v2 * v11;           // 2e-40f
    auto sub_sum = sub_add + v3;       // 1e-40f
    // 3. sqrt(-1.0f) -> canonical qNaN 0x7FC00000; sqrt(v9) -> exact IEEE rounded
    auto sq_neg = kb.sqrt(v6);
    auto sq_pos = kb.sqrt(v9);
    // 4. Ordered FMIN / FMAX / FSELECT_LT / FSELECT_EQ on NaN & -0.0/+0.0 & +/-Inf
    auto mn_nan  = kb.min(v7, v8);                         // (NaN < 3.5) is false -> 3.5
    auto mx_inf  = kb.max(v4, v5);                         // (-Inf < +Inf) is true -> +Inf
    auto sel_eq0 = kb.select_eq(v0, v1, v9, v8);           // (-0.0 == +0.0) is true -> 7.25
    auto sel_nan = kb.select_eq(v7, v7, v9, v8);           // (NaN == NaN) is false -> 3.5

    // 5. Reify-Slack on normal, subnormal, Inf, and NaN (NaN must NOT corrupt slack!)
    kb.slack_lt(0u, v8, v9);    // |3.5 - 7.25| = 3.75
    kb.slack_lt(1u, v2, v1);    // |1e-40 - 0| = 1e-40
    kb.slack_lt(2u, v7, v8);    // |NaN - 3.5| = NaN -> preserves initial slack!
    kb.slack_lt(3u, v4, v5);    // |+Inf - (-Inf)| = +Inf

    // 6. RegI32 operations (including signed wrapping overflow + ISELECT_LT/EQ + I32_TO_F32)
    auto i0 = kb.load_i32(64u);
    auto i1 = kb.load_i32(68u);
    auto i_wrap = (i0 + i1) * kb.const_i32(3) - i1;
    auto i_sel  = kb.select_lt(i0, i1, i_wrap, i0);
    auto i_eq   = kb.select_eq(i0, i0, i_sel, i1);
    auto i_flt  = kb.to_f32(i_eq);

    // Store outputs
    kb.store_f32(80u,  c_neg0);
    kb.store_f32(84u,  c_nan);
    kb.store_f32(88u,  c_snan);
    kb.store_f32(92u,  sub_sum + sub_mul);
    kb.store_f32(96u,  sq_neg);
    kb.store_f32(100u, sq_pos);
    kb.store_f32(104u, mn_nan);
    kb.store_f32(108u, mx_inf);
    kb.store_f32(112u, sel_eq0 + sel_nan);
    kb.store_f32(116u, kb.canon(v4 + v5)); // Inf + (-Inf) = NaN -> 0x7FC00000
    kb.store_i32(120u, i_eq);
    kb.store_f32(124u, i_flt);

    AeIrProgram prog = kb.build();
    CHECK(!kb.hasError(), "Special FP KernelBuilder build must succeed");
    auto proof = verifyProgram(prog);
    CHECK(proof.ok(), "Special FP program must verify OK");
    CHECK(proof.max_reg_used >= 10u, "Test must exercise virtual register spill path (>= 10 regs)");

    CompiledBatch batch;
    CHECK(batch.compile({prog}), "Special FP compile must succeed");

    // Prepare 8 distinct universe lanes with varying special bit patterns
    constexpr u32 kW = 8u;
    std::array<std::array<u32, 32u>, kW> init_u{};
    for (u32 u = 0u; u < kW; ++u) {
        auto& s = init_u[u];
        s.fill(0u);
        s[0]  = 0x80000000u;                                  // -0.0f
        s[1]  = 0x00000000u;                                  // +0.0f
        s[2]  = 0x00000047u + u;                              // subnormal ~1e-40f
        s[3]  = 0x80000047u + u;                              // -subnormal
        s[4]  = 0x7F800000u;                                  // +Inf
        s[5]  = 0xFF800000u;                                  // -Inf
        s[6]  = std::bit_cast<u32>(-1.0f - static_cast<f32>(u)); // negative -> sqrt NaN
        s[7]  = 0xFFC00001u + u;                              // non-canonical negative qNaN payload
        s[8]  = std::bit_cast<u32>(3.5f + static_cast<f32>(u) * 0.125f);
        s[9]  = std::bit_cast<u32>(7.25f + static_cast<f32>(u) * 0.375f);
        s[10] = 0x7F800001u + u;                              // signaling-like NaN payload
        s[11] = std::bit_cast<u32>(2.0f);
        s[16] = 0x7FFFFFF0u + u * 5u;                         // triggers signed i32 wrapping overflow!
        s[17] = static_cast<u32>(static_cast<i32>(-17) + static_cast<i32>(u) * 11);
    }

    // Run all 4 backends while intentionally corrupting caller MXCSR to FTZ|DAZ|RoundUp (0xDF80)!
    std::array<std::array<u32, 32u>, kW> st_interp = init_u;
    std::array<std::array<u32, 32u>, kW> st_scalar = init_u;
    std::array<std::array<u32, 32u>, kW> st_port   = init_u;
    std::array<std::array<u32, 32u>, kW> st_wave   = init_u;

    std::array<std::array<f32, kSlackSlots>, kW> sl_interp{};
    std::array<std::array<f32, kSlackSlots>, kW> sl_scalar{};
    std::array<std::array<f32, kSlackSlots>, kW> sl_port{};
    std::array<std::array<f32, kSlackSlots>, kW> sl_wave{};
    for (u32 u = 0u; u < kW; ++u) {
        sl_interp[u].fill(1e30f);
        sl_scalar[u].fill(1e30f);
        sl_port[u].fill(1e30f);
        sl_wave[u].fill(1e30f);
    }

#if defined(__x86_64__) || defined(_M_X64)
    const unsigned int orig_mxcsr = _mm_getcsr();
    const unsigned int dirty_mxcsr = 0xDF80u; // FTZ=1, DAZ=1, RC=round-upward, all masked
    _mm_setcsr(dirty_mxcsr);
#endif

    for (u32 u = 0u; u < kW; ++u) {
        batch[0].runScalar(st_interp[u].data(), sl_interp[u].data(), 1u, ExecBackend::Interpreter);
#if defined(__x86_64__) || defined(_M_X64)
        CHECK(_mm_getcsr() == dirty_mxcsr, "Interpreter must restore caller MXCSR");
#endif
        batch[0].runScalar(st_scalar[u].data(), sl_scalar[u].data(), 1u, ExecBackend::NativeScalar);
#if defined(__x86_64__) || defined(_M_X64)
        CHECK(_mm_getcsr() == dirty_mxcsr, "NativeScalar JIT must restore caller MXCSR");
#endif
    }

    // Portable SIMD Wavefront (8-wide)
    {
        std::vector<u32> aosoa(32u * kW, 0u);
        std::vector<f32> sl_aosoa(kSlackSlots * kW, 1e30f);
        const void* in_ptrs[kW];
        void* out_ptrs[kW];
        for (u32 u = 0u; u < kW; ++u) { in_ptrs[u] = st_port[u].data(); out_ptrs[u] = st_port[u].data(); }
        transposeToAoSoA(in_ptrs, kW, kW, kStateBytes, aosoa.data());
        execPortableWavefront(prog, aosoa.data(), sl_aosoa.data(), kW);
#if defined(__x86_64__) || defined(_M_X64)
        CHECK(_mm_getcsr() == dirty_mxcsr, "PortableWavefront must restore caller MXCSR");
#endif
        transposeFromAoSoA(aosoa.data(), kW, kW, kStateBytes, out_ptrs);
        for (u32 u = 0u; u < kW; ++u)
            for (u32 s = 0u; s < kSlackSlots; ++s) sl_port[u][s] = sl_aosoa[s * kW + u];
    }

    // Native Wavefront JIT (8-wide on x86_64 AVX2, 4-wide on ARM64 NEON)
    {
        const u32 nw = batch[0].wavefront_width;
        for (u32 u0 = 0u; u0 < kW; u0 += nw) {
            const u32 cnt = std::min<u32>(nw, kW - u0);
            std::vector<u32> aosoa(32u * nw, 0u);
            std::vector<f32> sl_aosoa(kSlackSlots * nw, 1e30f);
            std::vector<const void*> in_ptrs(nw, nullptr);
            std::vector<void*> out_ptrs(nw, nullptr);
            for (u32 l = 0u; l < cnt; ++l) {
                in_ptrs[l] = st_wave[u0 + l].data();
                out_ptrs[l] = st_wave[u0 + l].data();
            }
            transposeToAoSoA(in_ptrs.data(), cnt, nw, kStateBytes, aosoa.data());
            batch[0].runWavefront(aosoa.data(), sl_aosoa.data(), 1u, ExecBackend::NativeWave);
#if defined(__x86_64__) || defined(_M_X64)
            CHECK(_mm_getcsr() == dirty_mxcsr, "NativeWavefront JIT must restore caller MXCSR");
#endif
            transposeFromAoSoA(aosoa.data(), cnt, nw, kStateBytes, out_ptrs.data());
            for (u32 l = 0u; l < cnt; ++l)
                for (u32 s = 0u; s < kSlackSlots; ++s) sl_wave[u0 + l][s] = sl_aosoa[s * nw + l];
        }
    }

#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(orig_mxcsr);
#endif

    // Verify canonical bits AND 4-way 0-bit parity!
    for (u32 u = 0u; u < kW; ++u) {
        CHECK(st_interp[u][20] == 0x00000000u, "CANON_FP(-0.0f) must be +0.0f (0x00000000)");
        CHECK(st_interp[u][21] == kCanonicalQNaNBits, "CANON_FP(0xFFC00001) must be 0x7FC00000");
        CHECK(st_interp[u][22] == kCanonicalQNaNBits, "CANON_FP(0x7F800001) must be 0x7FC00000");
        CHECK(st_interp[u][23] != 0u, "Subnormal arithmetic must NOT flush to zero (MXCSR FTZ=0)");
        CHECK(st_interp[u][24] == kCanonicalQNaNBits, "FSQRT(-1) must canonicalize to 0x7FC00000");
        CHECK(st_interp[u][29] == kCanonicalQNaNBits, "CANON_FP(+Inf + -Inf) must be 0x7FC00000");
        CHECK(sl_interp[u][2] == 1e30f, "SLACK_LT on NaN must preserve previous slack value");

        CHECK(std::memcmp(st_interp[u].data(), st_scalar[u].data(), kStateBytes) == 0,
              "Special FP state: Interpreter == NativeScalar JIT 0-bit");
        CHECK(std::memcmp(st_interp[u].data(), st_port[u].data(), kStateBytes) == 0,
              "Special FP state: Interpreter == PortableWavefront 0-bit");
        CHECK(std::memcmp(st_interp[u].data(), st_wave[u].data(), kStateBytes) == 0,
              "Special FP state: Interpreter == NativeWavefront JIT 0-bit");

        CHECK(std::memcmp(sl_interp[u].data(), sl_scalar[u].data(), kSlackSlots * sizeof(f32)) == 0,
              "Special FP slack: Interpreter == NativeScalar JIT 0-bit");
        CHECK(std::memcmp(sl_interp[u].data(), sl_port[u].data(), kSlackSlots * sizeof(f32)) == 0,
              "Special FP slack: Interpreter == PortableWavefront 0-bit");
        CHECK(std::memcmp(sl_interp[u].data(), sl_wave[u].data(), kSlackSlots * sizeof(f32)) == 0,
              "Special FP slack: Interpreter == NativeWavefront JIT 0-bit");
    }

    const u64 special_hash = ae::core::xxh3_64(st_wave.data(), sizeof(st_wave), 0x5350454346503031ULL) ^
                             ae::core::xxh3_64(sl_wave.data(), sizeof(sl_wave), 0x53504543534C3031ULL);
    std::printf("  SPECIAL_FP_HASH=%s\n", hex64(special_hash).c_str());

    // Cross-ISA NaN sign/payload canonicalization WITHOUT explicit CANON_FP:
    // 0.0f / 0.0f, Inf - Inf, 0.0f * Inf, sqrt(-1.0f), and negative payload NaN (0xFFDEAD01)
    // must ALL produce exact 0x7FC00000u across Interpreter, PortableSimd, NativeScalar, and NativeWave!
    {
        constexpr u32 kNanStateBytes = 16u * 4u;
        KernelBuilder nkb(kNanStateBytes, 1u);
        auto z   = nkb.load_f32(0u);   // +0.0f
        auto pinf = nkb.load_f32(4u);  // +Inf
        auto neg1 = nkb.load_f32(8u);  // -1.0f
        auto badn = nkb.load_f32(12u); // 0xFFDEAD01u (negative payload NaN)
        auto x35  = nkb.load_f32(16u); // 3.5f

        // Deliberately NO kb.canon(...) wrapper — raw arithmetic ops MUST canonicalize NaN!
        auto r_div00  = z / z;              // 0.0f / 0.0f
        auto r_infsub = pinf - pinf;        // +Inf - +Inf
        auto r_mul0i  = z * pinf;           // 0.0f * +Inf
        auto r_sqrtn  = nkb.sqrt(neg1);     // sqrt(-1.0f)
        auto r_addnan = badn + z;           // 0xFFDEAD01 + 0.0f
        auto r_minnan = nkb.min(x35, badn); // (3.5 < NaN) is false -> badn -> canonicalized!
        auto r_maxnan = nkb.max(x35, badn); // (3.5 > NaN) is false -> badn -> canonicalized!

        nkb.store_f32(32u, r_div00);
        nkb.store_f32(36u, r_infsub);
        nkb.store_f32(40u, r_mul0i);
        nkb.store_f32(44u, r_sqrtn);
        nkb.store_f32(48u, r_addnan);
        nkb.store_f32(52u, r_minnan);
        nkb.store_f32(56u, r_maxnan);

        AeIrProgram nprog = nkb.build();
        CHECK(!nkb.hasError() && verifyProgram(nprog).ok(), "NaN-canon program must verify OK");
        CompiledBatch nbatch;
        CHECK(nbatch.compile({nprog}), "NaN-canon compile must succeed");

        std::array<std::array<u32, 16u>, kW> nan_init{};
        for (u32 u = 0u; u < kW; ++u) {
            nan_init[u].fill(0u);
            nan_init[u][0] = 0x00000000u;                     // +0.0f
            nan_init[u][1] = 0x7F800000u;                     // +Inf
            nan_init[u][2] = std::bit_cast<u32>(-1.0f);       // -1.0f
            nan_init[u][3] = 0xFFDEAD01u + u;                 // negative non-canonical NaN payload
            nan_init[u][4] = std::bit_cast<u32>(3.5f);        // 3.5f
        }

        auto run_nan_backend = [&](ExecBackend bk) {
            auto st = nan_init;
            std::array<f32, kW> sl{};
            sl.fill(1e30f);
            if (bk == ExecBackend::Interpreter || bk == ExecBackend::NativeScalar) {
                for (u32 u = 0u; u < kW; ++u) {
                    nbatch[0].runScalar(st[u].data(), &sl[u], 1u, bk);
                }
            } else if (bk == ExecBackend::PortableSimd) {
                std::vector<u32> aosoa(16u * kW, 0u);
                std::vector<f32> sl_a(kW, 1e30f);
                const void* ip[kW];
                void* op[kW];
                for (u32 u = 0u; u < kW; ++u) { ip[u] = st[u].data(); op[u] = st[u].data(); }
                transposeToAoSoA(ip, kW, kW, kNanStateBytes, aosoa.data());
                execPortableWavefront(nprog, aosoa.data(), sl_a.data(), kW);
                transposeFromAoSoA(aosoa.data(), kW, kW, kNanStateBytes, op);
            } else {
                const u32 nw = nbatch[0].wavefront_width;
                for (u32 u0 = 0u; u0 < kW; u0 += nw) {
                    const u32 cnt = std::min<u32>(nw, kW - u0);
                    std::vector<u32> aosoa(16u * nw, 0u);
                    std::vector<f32> sl_a(nw, 1e30f);
                    std::vector<const void*> ip(nw, nullptr);
                    std::vector<void*> op(nw, nullptr);
                    for (u32 l = 0u; l < cnt; ++l) { ip[l] = st[u0 + l].data(); op[l] = st[u0 + l].data(); }
                    transposeToAoSoA(ip.data(), cnt, nw, kNanStateBytes, aosoa.data());
                    nbatch[0].runWavefront(aosoa.data(), sl_a.data(), 1u, ExecBackend::NativeWave);
                    transposeFromAoSoA(aosoa.data(), cnt, nw, kNanStateBytes, op.data());
                }
            }
            return st;
        };

        const auto ni = run_nan_backend(ExecBackend::Interpreter);
        const auto np = run_nan_backend(ExecBackend::PortableSimd);
        const auto ns = run_nan_backend(ExecBackend::NativeScalar);
        const auto nw = run_nan_backend(ExecBackend::NativeWave);

        for (u32 u = 0u; u < kW; ++u) {
            for (u32 slot = 8u; slot <= 14u; ++slot) {
                CHECK(ni[u][slot] == kCanonicalQNaNBits, "Interpreter raw NaN op must produce exact 0x7FC00000");
                CHECK(np[u][slot] == kCanonicalQNaNBits, "PortableSimd raw NaN op must produce exact 0x7FC00000");
                CHECK(ns[u][slot] == kCanonicalQNaNBits, "NativeScalar raw NaN op must produce exact 0x7FC00000");
                CHECK(nw[u][slot] == kCanonicalQNaNBits, "NativeWave raw NaN op must produce exact 0x7FC00000");
            }
        }
        const u64 nan_canon_hash = ae::core::xxh3_64(nw.data(), sizeof(nw), 0x4E414E43414E3033ULL);
        std::printf("  NAN_CANON_HASH=%s\n", hex64(nan_canon_hash).c_str());

        // Portable IEEE-754 detSqrtIeeeF32Generic must match detSqrtIeeeF32 0-bit on all edge cases & 100k random bits
        const u32 edge_bits[] = {
            0x00000000u, // +0.0f
            0x80000000u, // -0.0f -> +0.0f (canonicalized)
            0xBF800000u, // -1.0f -> canonical qNaN 0x7FC00000
            0x80000001u, // -min subnormal -> canonical qNaN 0x7FC00000
            0xFF800000u, // -Inf -> canonical qNaN 0x7FC00000
            0x7F800000u, // +Inf -> +Inf
            0x7FC00001u, // non-canonical qNaN -> canonical qNaN 0x7FC00000
            0xFFC01234u, // negative NaN -> canonical qNaN 0x7FC00000
            0x00000001u, // min positive subnormal
            0x00000002u,
            0x00400000u, // mid subnormal
            0x007FFFFFu, // max positive subnormal
            0x00800000u, // min positive normal
            0x3F000000u, // 0.5f
            0x3F800000u, // 1.0f
            0x40000000u, // 2.0f
            0x40400000u, // 3.0f
            0x40800000u, // 4.0f
            0x7F7FFFFFu, // FLT_MAX
        };
        CHECK(std::bit_cast<u32>(detSqrtIeeeF32Generic(-1.0f)) == kCanonicalQNaNBits,
              "detSqrtIeeeF32Generic(-1.0f) must return canonical qNaN 0x7FC00000");
        CHECK(std::bit_cast<u32>(detSqrtIeeeF32Generic(-0.0f)) == 0x00000000u,
              "detSqrtIeeeF32Generic(-0.0f) must canonicalize to +0.0f");
        CHECK(std::bit_cast<u32>(detSqrtIeeeF32Generic(std::bit_cast<f32>(0x7F800000u))) == 0x7F800000u,
              "detSqrtIeeeF32Generic(+Inf) must return +Inf");
        bool generic_sqrt_parity = true;
        for (u32 b : edge_bits) {
            const f32 x = std::bit_cast<f32>(b);
            if (std::bit_cast<u32>(detSqrtIeeeF32Generic(x)) != std::bit_cast<u32>(detSqrtIeeeF32(x))) {
                generic_sqrt_parity = false;
            }
        }
        u64 rng = 0x517CC1B727220A95ULL;
        for (u32 i = 0u; i < 100000u; ++i) {
            rng ^= rng >> 12u;
            rng ^= rng << 25u;
            rng ^= rng >> 27u;
            const u32 bits = static_cast<u32>((rng * 0x2545F4914F6CDD1DULL) >> 32u);
            const f32 x = std::bit_cast<f32>(bits);
            if (std::bit_cast<u32>(detSqrtIeeeF32Generic(x)) != std::bit_cast<u32>(detSqrtIeeeF32(x))) {
                generic_sqrt_parity = false;
                break;
            }
        }
        CHECK(generic_sqrt_parity,
              "detSqrtIeeeF32Generic must be 0-bit identical to detSqrtIeeeF32 across edge cases and 100k random floats");
    }
}

// =============================================================================
// Test 3: 1,024 Code Variants x 8 Universes (8,192 Universes) 1T == 8T + Slack
// =============================================================================
void testMultiverse1024x8() {
    std::printf("[Test 3] 1,024 code variants x 8 universes (8,192 universes) 1T == 8T & 4-backend parity...\n");

    constexpr u32 kVariants  = 1024u;
    constexpr u32 kUniverses = 8u;
    constexpr u32 kEntities  = 16u;
    constexpr u32 kTicks     = 32u;

    std::vector<AeIrProgram> progs;
    progs.reserve(kVariants);
    for (u32 v = 0u; v < kVariants; ++v) {
        progs.push_back(makeSyntheticDynamicsVariant(v, kEntities));
    }

    CompiledBatch batch;
    u32 failed_idx = 0u;
    VerifyProof failed_proof{};
    const bool ok = batch.compile(std::move(progs), {}, &failed_idx, &failed_proof);
    CHECK(ok, "1,024-variant batch compilation must succeed");
    if (!ok) return;

    const auto& cs = batch.stats();
    const double avg_dual_us   = cs.verify_and_emit_us / static_cast<double>(kVariants);
    const double avg_single_us = avg_dual_us * 0.5;
    std::printf("  Compiled %u variants (scalar+wavefront = %u kernels) in %.2f us (avg %.3f us/kernel, mprotect %.2f us)\n",
                cs.variant_count, cs.variant_count * 2u, cs.verify_and_emit_us, avg_single_us, cs.mprotect_wx_us);
    std::printf("  Avg code size: scalar=%.1f B, wavefront=%.1f B\n",
                static_cast<double>(cs.total_scalar_bytes) / kVariants,
                static_cast<double>(cs.total_wavefront_bytes) / kVariants);

    // Build initial states for 1,024 variants x 8 universes = 8,192 universes
    const u32 st_bytes = batch[0].program.state_bytes;
    std::vector<std::vector<std::vector<u8>>> init_states(kVariants);
    for (u32 v = 0u; v < kVariants; ++v) {
        init_states[v].resize(kUniverses);
        for (u32 u = 0u; u < kUniverses; ++u) {
            init_states[v][u].assign(st_bytes, 0u);
            initSyntheticChannelState(reinterpret_cast<f32*>(init_states[v][u].data()), kEntities, v * kUniverses + u);
        }
    }

    // Run 1T vs 8T on NativeWavefront (or Auto)
    MultiverseRunConfig cfg1{};
    cfg1.universes_per_variant = kUniverses;
    cfg1.ticks                 = kTicks;
    cfg1.threads               = 1u;
    cfg1.backend               = ExecBackend::Auto;

    MultiverseRunConfig cfg8 = cfg1;
    cfg8.threads = 8u;

    const auto r1t = runMultiverse(batch, init_states, cfg1);
    const auto r8t = runMultiverse(batch, init_states, cfg8);

    CHECK(r1t.aggregate_state_hash == r8t.aggregate_state_hash,
          "1,024x8 multiverse 1T == 8T state hash must be 0-bit identical");
    CHECK(r1t.aggregate_slack_hash == r8t.aggregate_slack_hash,
          "1,024x8 multiverse 1T == 8T Reify-Slack hash must be 0-bit identical");

    // Exhaustive 4-backend parity across first 64 variants x 8 universes (512 universes, all 4 rule_modes)
    {
        std::vector<AeIrProgram> sub_progs;
        std::vector<std::vector<std::vector<u8>>> sub_states(64u);
        for (u32 v = 0u; v < 64u; ++v) {
            sub_progs.push_back(batch[v].program);
            sub_states[v] = init_states[v];
        }
        CompiledBatch sub_batch;
        CHECK(sub_batch.compile(std::move(sub_progs)), "64-variant parity sub-batch compile");

        MultiverseRunConfig c_int{kUniverses, kTicks, 1u, ExecBackend::Interpreter, 1e30f};
        MultiverseRunConfig c_prt{kUniverses, kTicks, 1u, ExecBackend::PortableSimd, 1e30f};
        MultiverseRunConfig c_scl{kUniverses, kTicks, 1u, ExecBackend::NativeScalar, 1e30f};
        MultiverseRunConfig c_wav{kUniverses, kTicks, 4u, ExecBackend::NativeWave, 1e30f};

        const auto ri = runMultiverse(sub_batch, sub_states, c_int);
        const auto rp = runMultiverse(sub_batch, sub_states, c_prt);
        const auto rs = runMultiverse(sub_batch, sub_states, c_scl);
        const auto rw = runMultiverse(sub_batch, sub_states, c_wav);

        CHECK(ri.aggregate_state_hash == rp.aggregate_state_hash, "64x8 state: Interpreter == PortableSimd");
        CHECK(ri.aggregate_state_hash == rs.aggregate_state_hash, "64x8 state: Interpreter == NativeScalar");
        CHECK(ri.aggregate_state_hash == rw.aggregate_state_hash, "64x8 state: Interpreter == NativeWave");
        CHECK(ri.aggregate_slack_hash == rp.aggregate_slack_hash, "64x8 slack: Interpreter == PortableSimd");
        CHECK(ri.aggregate_slack_hash == rs.aggregate_slack_hash, "64x8 slack: Interpreter == NativeScalar");
        CHECK(ri.aggregate_slack_hash == rw.aggregate_slack_hash, "64x8 slack: Interpreter == NativeWave");
    }

    std::printf("  Wavefront 1T: %.2f us | 8T: %.2f us (backend=%s)\n",
                r1t.exec_us, r8t.exec_us, execBackendName(r8t.resolved_backend));
    std::printf("  MULTIVERSE_8192_STATE_HASH=%s\n", hex64(r8t.aggregate_state_hash).c_str());
    std::printf("  MULTIVERSE_8192_SLACK_HASH=%s\n", hex64(r8t.aggregate_slack_hash).c_str());
}

// =============================================================================
// Test 4: ARM64 AArch64 Instruction-Word Unit Tests & x86_64 Invariant Audit
// =============================================================================
void testArm64AndX86EncodingInvariants() {
    std::printf("[Test 4] ARM64 AArch64 (Scalar + 4-Wide NEON) instruction-word & x86_64 invariant audit...\n");

    KernelBuilder kb(128u, 2u);
    kb.for_range(4u, 32u, [&](KernelBuilder& b) {
        auto x = b.load_f32(0u);
        auto y = b.load_f32(4u);
        auto k = b.const_f32(0.5f);
        auto s = b.sqrt(b.abs(x * k + y));
        b.slack_lt(0u, x, y);
        auto m = b.min(s, y);
        auto q = b.select_eq(x, y, m, -s);
        auto iv = b.load_i32(8u) + b.const_i32(7);
        b.store_i32(8u, iv);
        b.store_f32(0u, b.canon(q + b.to_f32(iv)));
    });
    AeIrProgram prog = kb.build();
    CHECK(verifyProgram(prog).ok(), "Encoding test kernel must verify OK");

    auto verify_arm64_stream = [&](bool wide) {
        std::vector<u8> buf(estimateArm64CodeBytes(prog), 0u);
        const usize sz = emitArm64(prog, buf.data(), buf.size(), wide);
        CHECK(sz >= 24u && (sz % 4u) == 0u, "ARM64 emitted size must be non-zero and 4B aligned");
        const usize nwords = sz / 4u;
        std::vector<u32> words(nwords, 0u);
        for (usize i = 0u; i < nwords; ++i) {
            words[i] = static_cast<u32>(buf[i * 4u + 0u]) |
                       (static_cast<u32>(buf[i * 4u + 1u]) << 8u) |
                       (static_cast<u32>(buf[i * 4u + 2u]) << 16u) |
                       (static_cast<u32>(buf[i * 4u + 3u]) << 24u);
        }

        // Prologue/epilogue FPCR + RET exact word checks
        CHECK(words[0] == 0xD53B440Fu, "ARM64 prologue[0] must be 'mrs x15, fpcr' (0xD53B440F)");
        CHECK(words[1] == 0xD51B441Fu, "ARM64 prologue[1] must be 'msr fpcr, xzr' (0xD51B441F)");
        CHECK(words[nwords - 2u] == 0xD51B440Fu, "ARM64 epilogue[-2] must be 'msr fpcr, x15' (0xD51B440F)");
        CHECK(words[nwords - 1u] == 0xD65F03C0u, "ARM64 epilogue[-1] must be 'ret' (0xD65F03C0)");

        bool saw_fadd   = false;
        bool saw_fsqrt  = false;
        bool saw_fcmgt  = false;
        bool saw_bsl    = false;
        bool saw_cbnz   = false;
        bool saw_dup4s  = false;
        bool saw_bad_op = false;

        for (u32 w : words) {
            if (!wide) {
                if ((w & 0xFFE0FC00u) == 0x1E202800u) saw_fadd = true;  // fadd sD, sN, sM
                if ((w & 0xFFFFFC00u) == 0x1E21C000u) saw_fsqrt = true; // fsqrt sD, sN
            } else {
                if ((w & 0xFFE0FC00u) == 0x4E20D400u) saw_fadd = true;  // fadd vD.4s, vN.4s, vM.4s
                if ((w & 0xFFFFFC00u) == 0x6EA1F800u) saw_fsqrt = true; // fsqrt vD.4s, vN.4s
                if ((w & 0xFFFFFC00u) == 0x4E040400u) saw_dup4s = true; // dup vD.4s, vN.s[0]
            }
            if ((w & 0xFFE0FC00u) == 0x6EA0E400u) saw_fcmgt = true; // fcmgt.4s
            if ((w & 0xFFE0FC00u) == 0x6E601C00u) saw_bsl   = true; // bsl.16b
            if ((w & 0xFF00001Fu) == 0x35000009u) saw_cbnz  = true; // cbnz w9, rel

            // Forbidden AArch64 instructions:
            //   1. Scalar FMADD/FMSUB/FNMADD/FNMSUB: 0x1F000000..0x1F7FFFFF
            if ((w & 0xFF000000u) == 0x1F000000u) saw_bad_op = true;
            //   2. Vector FMLA/FMLS (.4s): 0x4E20CC00 / 0x4EA0CC00
            if ((w & 0xBF60FC00u) == 0x0E20CC00u) saw_bad_op = true;
            //   3. Scalar/Vector FMIN/FMAX/FMINNM/FMAXNM:
            if ((w & 0xFFE0CC00u) == 0x1E204800u) saw_bad_op = true; // scalar fmin/fmax/fminnm/fmaxnm
            if ((w & 0xBF20FC00u) == 0x0E20F400u) saw_bad_op = true; // vector fmin/fmax
            if ((w & 0xBF20FC00u) == 0x0E20C400u) saw_bad_op = true; // vector fminnm/fmaxnm
            //   4. FRECPE / FRSQRTE:
            if ((w & 0xBFFFFC00u) == 0x0EA1D800u || (w & 0xBFFFFC00u) == 0x2EA1D800u) saw_bad_op = true;
        }

        CHECK(saw_fadd,  "ARM64 stream must contain IEEE fadd");
        CHECK(saw_fsqrt, "ARM64 stream must contain IEEE fsqrt");
        CHECK(saw_fcmgt, "ARM64 stream must contain ordered fcmgt.4s");
        CHECK(saw_bsl,   "ARM64 stream must contain bitwise bsl.16b");
        CHECK(saw_cbnz,  "ARM64 stream must contain bounded loop cbnz w9");
        if (wide) CHECK(saw_dup4s, "ARM64 4-wide NEON stream must contain dup.4s broadcast");
        CHECK(!saw_bad_op, "ARM64 stream must contain ZERO FMA, fmin/fminnm, or frecpe/frsqrte");
    };

    verify_arm64_stream(false);
    verify_arm64_stream(true);

    // x86_64 code stream audit: MXCSR save/load present, ret terminator, zero VEX FMA3 (0F38 98..BF)
    for (bool wide : {false, true}) {
        std::vector<u8> buf(estimateX86_64CodeBytes(prog), 0u);
        const usize sz = emitX86_64(prog, buf.data(), buf.size(), wide);
        CHECK(sz > 32u && buf[sz - 1u] == 0xC3u, "x86_64 stream must end with RET (0xC3)");
        bool saw_vstmxcsr = false;
        bool saw_vldmxcsr = false;
        for (usize i = 0u; i + 3u < sz; ++i) {
            if (buf[i] == 0xC5u && buf[i + 1u] == 0xF8u && buf[i + 2u] == 0xAEu) {
                const u8 reg_ext = (buf[i + 3u] >> 3u) & 7u;
                if (reg_ext == 3u) saw_vstmxcsr = true;
                if (reg_ext == 2u) saw_vldmxcsr = true;
            }
        }
        CHECK(saw_vstmxcsr && saw_vldmxcsr, "x86_64 stream must emit vstmxcsr & vldmxcsr");
    }

    // JitWriteProtectScope RAII guard restores W^X execute protection on early abort!
    {
        JitCodeSlab slab;
        CHECK(slab.allocate(4096u), "JitCodeSlab allocate(4096) must succeed");
        CHECK(!slab.isWritable(), "freshly allocated slab must NOT leave thread writable");
        {
            JitWriteProtectScope wp(slab);
            CHECK(wp.isWritable() && slab.isWritable(), "JitWriteProtectScope must enable write mode");
            // Simulate emission error / early scope exit WITHOUT calling finalizeExecutable()!
        }
        CHECK(!slab.isWritable(), "JitWriteProtectScope destructor must restore execute protection on abort");

        // Immediately compile and run a live native JIT kernel on this thread to prove MAP_JIT W^X state is clean!
        KernelBuilder post_kb(16u, 1u);
        auto a = post_kb.load_f32(0u);
        post_kb.store_f32(0u, a + post_kb.const_f32(1.0f));
        CompiledBatch post_batch;
        CHECK(post_batch.compile({post_kb.build()}), "subsequent JIT compile after aborted scope must succeed");
        f32 st[4] = {41.0f, 0.0f, 0.0f, 0.0f};
        f32 sl[1] = {1e30f};
        post_batch[0].runScalar(st, sl, 1u, ExecBackend::NativeScalar);
        CHECK(st[0] == 42.0f, "native JIT execution after aborted write scope must work without SIGBUS");
    }
}

// =============================================================================
// Test 5: `reify multiverse` CLI End-to-End Test (JSON spec + RFMB batch + preset)
// =============================================================================
void testMultiverseCli(const char* reify_exe) {
    if (!reify_exe || reify_exe[0] == '\0') return;
    std::printf("[Test 5] `reify multiverse` CLI end-to-end verification...\n");

    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "reify_v02_jit_cli_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    const fs::path out_wav = tmp_dir / "out_wav.json";
    const fs::path out_int = tmp_dir / "out_int.json";
    const fs::path out_bin = tmp_dir / "out_bin.json";
    const fs::path out_spc = tmp_dir / "out_spec.json";
    const fs::path batch_file = tmp_dir / "batch.rfmb";
    const fs::path spec_file  = tmp_dir / "spec.json";

    auto run_cmd = [](const std::string& cmd) -> int {
        return std::system(cmd.c_str());
    };
    auto read_all = [](const fs::path& p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    auto extract_json_str = [](const std::string& doc, const std::string& key) -> std::string {
        const std::string pat = "\"" + key + "\": \"";
        const size_t p = doc.find(pat);
        if (p == std::string::npos) return "";
        const size_t s = p + pat.size();
        const size_t e = doc.find('"', s);
        return (e == std::string::npos) ? "" : doc.substr(s, e - s);
    };

    // (a) Preset mode: wavefront vs interpreter must match 0-bit
    const std::string cmd_wav = std::string("\"") + reify_exe +
        "\" multiverse --variants 16 --universes 8 --ticks 16 --threads 4 --backend wavefront --out \"" +
        out_wav.string() + "\" > /dev/null";
    const std::string cmd_int = std::string("\"") + reify_exe +
        "\" multiverse --variants 16 --universes 8 --ticks 16 --threads 1 --backend interpreter --out \"" +
        out_int.string() + "\" > /dev/null";
    CHECK(run_cmd(cmd_wav) == 0, "reify multiverse --backend wavefront exit 0");
    CHECK(run_cmd(cmd_int) == 0, "reify multiverse --backend interpreter exit 0");

    const std::string jwav = read_all(out_wav);
    const std::string jint = read_all(out_int);
    CHECK(jwav.find("\"protocol\": \"reify.multiverse/1\"") != std::string::npos, "CLI protocol tag check");
    CHECK(jwav.find("\"ok\": true") != std::string::npos, "CLI ok:true check");
    const std::string h_wav = extract_json_str(jwav, "aggregate_state_hash");
    const std::string h_int = extract_json_str(jint, "aggregate_state_hash");
    const std::string s_wav = extract_json_str(jwav, "aggregate_slack_hash");
    const std::string s_int = extract_json_str(jint, "aggregate_slack_hash");
    CHECK(!h_wav.empty() && h_wav == h_int, "CLI wavefront == interpreter aggregate_state_hash 0-bit");
    CHECK(!s_wav.empty() && s_wav == s_int, "CLI wavefront == interpreter aggregate_slack_hash 0-bit");

    // (b) Binary RFMB batch mode (zero-initialized by default vs --synthetic-bench)
    {
        std::vector<AeIrProgram> progs = {makeSyntheticDynamicsVariant(0u, 16u), makeSyntheticDynamicsVariant(1u, 16u)};
        const auto bin = serializeProgramBatch(progs);
        std::ofstream bf(batch_file, std::ios::binary);
        bf.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
        bf.close();

        const fs::path out_bin_synth = tmp_dir / "out_bin_synth.json";
        const std::string cmd_bin = std::string("\"") + reify_exe +
            "\" multiverse --batch-bin \"" + batch_file.string() +
            "\" --universes 8 --ticks 8 --out \"" + out_bin.string() + "\" > /dev/null";
        const std::string cmd_bin_synth = std::string("\"") + reify_exe +
            "\" multiverse --batch-bin \"" + batch_file.string() +
            "\" --synthetic-bench --universes 8 --ticks 8 --out \"" + out_bin_synth.string() + "\" > /dev/null";
        CHECK(run_cmd(cmd_bin) == 0, "reify multiverse --batch-bin exit 0");
        CHECK(run_cmd(cmd_bin_synth) == 0, "reify multiverse --batch-bin --synthetic-bench exit 0");
        const std::string jbin = read_all(out_bin);
        const std::string jbin_s = read_all(out_bin_synth);
        CHECK(jbin.find("\"num_variants\": 2") != std::string::npos, "CLI --batch-bin ran 2 variants");
        CHECK(extract_json_str(jbin, "aggregate_state_hash") != extract_json_str(jbin_s, "aggregate_state_hash"),
              "--batch-bin default zero-init must differ from --synthetic-bench seeded state");
    }

    // (c) Declarative JSON IR spec mode + zero-initialized custom IR state (0 genre injection!)
    {
        const fs::path zero_spec_file = tmp_dir / "zero_init_spec.json";
        const fs::path out_zero_spc   = tmp_dir / "out_zero_spec.json";
        std::ofstream zf(zero_spec_file, std::ios::binary);
        zf << R"({
  "ticks": 1,
  "universes_per_variant": 4,
  "backend": "wavefront",
  "variants": [
    {
      "id": "zero_passthrough_32b",
      "state_bytes": 32,
      "slack_slots": 1,
      "consts": [0.0],
      "instructions": [
        {"op": "LOAD_STATE", "dst": 0, "imm": 0},
        {"op": "LOAD_STATE", "dst": 1, "imm": 4},
        {"op": "LOAD_STATE", "dst": 2, "imm": 8},
        {"op": "LOAD_STATE", "dst": 3, "imm": 12},
        {"op": "STORE_STATE","src0": 0, "imm": 0},
        {"op": "STORE_STATE","src0": 1, "imm": 4},
        {"op": "STORE_STATE","src0": 2, "imm": 8},
        {"op": "STORE_STATE","src0": 3, "imm": 12},
        {"op": "RET"}
      ]
    }
  ]
})";
        zf.close();
        const std::string cmd_z = std::string("\"") + reify_exe +
            "\" multiverse --spec \"" + zero_spec_file.string() + "\" --out \"" + out_zero_spc.string() + "\" > /dev/null";
        CHECK(run_cmd(cmd_z) == 0, "reify multiverse --spec (zero-init 32B) exit 0");
        const std::string jz = read_all(out_zero_spc);

        // Compute expected exact aggregate_state_hash for 1 variant x 4 universes of all-zero 32B state
        // matching compiler.cpp::runMultiverse (seed 0x5641525354415445ULL ^ 0, agg 0x4D554C5449535431ULL)
        std::array<u8, 32u> zeros{};
        u64 sh = 0x5641525354415445ULL ^ 0ULL;
        for (u32 u = 0u; u < 4u; ++u) {
            sh = ae::core::xxh3_64(zeros.data(), zeros.size(), sh);
        }
        const u64 expected_agg = ae::core::xxh3_64(&sh, sizeof(sh), 0x4D554C5449535431ULL);
        const std::string got_agg = extract_json_str(jz, "aggregate_state_hash");
        CHECK(got_agg == hex64(expected_agg),
              "custom --spec without initial_state must stay 100% zero-initialized (no hp/stamina injection!)");
    }

    // (d) Declarative JSON IR spec mode with explicit initial_state
    {
        std::ofstream sf(spec_file, std::ios::binary);
        sf << R"({
  "ticks": 4,
  "universes_per_variant": 8,
  "backend": "wavefront",
  "variants": [
    {
      "id": "custom_decay",
      "state_bytes": 16,
      "slack_slots": 1,
      "consts": [0.5, 1.0],
      "initial_state": [8.0, 2.0, 0.0, 0.0],
      "instructions": [
        {"op": "LOAD_STATE", "dst": 0, "imm": 0},
        {"op": "CONST_F32",  "dst": 1, "imm": 0},
        {"op": "CONST_F32",  "dst": 2, "imm": 1},
        {"op": "FMUL",       "dst": 0, "src0": 0, "src1": 1},
        {"op": "SLACK_LT",   "src0": 0, "src1": 2, "imm": 0},
        {"op": "CANON_FP",   "dst": 0, "src0": 0},
        {"op": "STORE_STATE","src0": 0, "imm": 0},
        {"op": "RET"}
      ]
    }
  ]
})";
        sf.close();
        const std::string cmd_spc = std::string("\"") + reify_exe +
            "\" multiverse --spec \"" + spec_file.string() + "\" --out \"" + out_spc.string() + "\" > /dev/null";
        CHECK(run_cmd(cmd_spc) == 0, "reify multiverse --spec JSON exit 0");
        const std::string jspc = read_all(out_spc);
        CHECK(jspc.find("\"id\": \"custom_decay\"") != std::string::npos, "CLI --spec custom variant ran");
        CHECK(jspc.find("\"wcet_ops\": 8") != std::string::npos, "CLI --spec exact static wcet_ops == 8");
    }

    fs::remove_all(tmp_dir, ec);
}

// =============================================================================
// Test 6: Early RET Parity, Large-Loop ARM64 Branch Range & >1 MiB Dirty Bitmap
// =============================================================================
void testJitSoundnessRegressions() {
    std::printf("[Test 6] Early RET 0-bit parity, ARM64 CBNZ long-branch & >1 MiB dirty-page bitmap...\n");

    // 6a. Early RET mid-stream: native x86_64/ARM64 MUST jump to epilogue and NEVER execute trailing stores!
    {
        AeIrProgram prog{};
        prog.state_bytes = 16u;
        prog.slack_slots = 1u;
        prog.consts      = {1.0f, 2.0f};
        prog.code        = {
            {AeIrOp::CONST_F32,   0u, 0u, 0u, 0u}, // r0 = 1.0f
            {AeIrOp::STORE_STATE, 0u, 0u, 0u, 0u}, // state[0] = 1.0f
            {AeIrOp::RET,         0u, 0u, 0u, 0u}, // EARLY RET -> must skip the following 2.0f store!
            {AeIrOp::CONST_F32,   1u, 0u, 0u, 1u}, // r1 = 2.0f
            {AeIrOp::STORE_STATE, 0u, 1u, 0u, 0u}, // state[0] = 2.0f (UNREACHABLE!)
            {AeIrOp::RET,         0u, 0u, 0u, 0u},
        };
        const VerifyProof vp = verifyProgram(prog);
        CHECK(vp.ok(), "Early-RET program must verify OK");

        CompiledBatch batch;
        CHECK(batch.compile({prog}), "Early-RET program must compile OK");

        for (ExecBackend bk : {ExecBackend::Interpreter, ExecBackend::NativeScalar}) {
            alignas(32) f32 st[4]{};
            alignas(32) f32 sl[1]{1e30f};
            batch[0].runScalar(st, sl, 1u, bk);
            CHECK(st[0] == 1.0f, "Early RET scalar execution must return 1.0f (not fall through to 2.0f)");
        }
        for (ExecBackend bk : {ExecBackend::PortableSimd, ExecBackend::NativeWave}) {
            const u32 W = batch[0].wavefront_width;
            std::vector<f32> st_aosoa(4u * W, 0.0f);
            std::vector<f32> sl_aosoa(1u * W, 1e30f);
            batch[0].runWavefront(st_aosoa.data(), sl_aosoa.data(), 1u, bk);
            for (u32 lane = 0u; lane < W; ++lane) {
                CHECK(st_aosoa[lane] == 1.0f, "Early RET wavefront must return 1.0f across all lanes");
            }
        }

        // Verify ARM64 emitter emits an unconditional B branch for the non-terminal RET
        for (bool wide : {false, true}) {
            std::vector<u8> buf(estimateArm64CodeBytes(prog), 0u);
            const usize sz = emitArm64(prog, buf.data(), buf.size(), wide);
            CHECK(sz >= 24u && (sz % 4u) == 0u, "ARM64 early-RET code size valid");
            bool saw_uncond_b = false;
            for (usize i = 0u; i + 4u <= sz; i += 4u) {
                const u32 w = static_cast<u32>(buf[i]) |
                              (static_cast<u32>(buf[i + 1u]) << 8u) |
                              (static_cast<u32>(buf[i + 2u]) << 16u) |
                              (static_cast<u32>(buf[i + 3u]) << 24u);
                if ((w & 0xFC000000u) == 0x14000000u) saw_uncond_b = true;
            }
            CHECK(saw_uncond_b, "ARM64 emitter must emit unconditional B to epilogue for early RET");
        }
    }

    // 6b. ARM64 CBNZ > 262,144 words long-branch fallback (CBZ +2; B rel26)
    {
        AeIrProgram big_loop{};
        big_loop.state_bytes = 32u;
        big_loop.slack_slots = 1u;
        big_loop.consts      = {1.0f};
        big_loop.code.reserve(70010u);
        big_loop.code.push_back({AeIrOp::CONST_F32, 0u, 0u, 0u, 0u});
        big_loop.code.push_back({AeIrOp::FOR_BEGIN, 0u, 0u, 0u, 2u | (0u << 16u)});
        // Each CANON_FP emits >= 4 ARM64 words (scalar & NEON) -> 70,000 ops > 280,000 words (> 262,144 imm19 limit!)
        for (u32 k = 0u; k < 70000u; ++k) {
            big_loop.code.push_back({AeIrOp::CANON_FP, 0u, 0u, 0u, 0u});
        }
        big_loop.code.push_back({AeIrOp::FOR_END,     0u, 0u, 0u, 0u});
        big_loop.code.push_back({AeIrOp::STORE_STATE, 0u, 0u, 0u, 0u});
        big_loop.code.push_back({AeIrOp::RET,         0u, 0u, 0u, 0u});

        for (bool wide : {false, true}) {
            const usize cap = estimateArm64CodeBytes(big_loop);
            std::vector<u8> buf(cap, 0u);
            const usize sz = emitArm64(big_loop, buf.data(), buf.size(), wide);
            CHECK(sz > 262144u * 4u && (sz % 4u) == 0u, "ARM64 long loop must emit > 262,144 words cleanly");
            // Check for CBZ w9, +2 (0x34000049) immediately followed by negative B rel26 (0x17xxxxxx)
            bool saw_cbz_plus2_then_neg_b = false;
            for (usize i = 0u; i + 8u <= sz; i += 4u) {
                const u32 w0 = static_cast<u32>(buf[i]) | (static_cast<u32>(buf[i + 1u]) << 8u) |
                               (static_cast<u32>(buf[i + 2u]) << 16u) | (static_cast<u32>(buf[i + 3u]) << 24u);
                const u32 w1 = static_cast<u32>(buf[i + 4u]) | (static_cast<u32>(buf[i + 5u]) << 8u) |
                               (static_cast<u32>(buf[i + 6u]) << 16u) | (static_cast<u32>(buf[i + 7u]) << 24u);
                if (w0 == 0x34000049u && (w1 & 0xFE000000u) == 0x16000000u) {
                    saw_cbz_plus2_then_neg_b = true;
                    break;
                }
            }
            CHECK(saw_cbz_plus2_then_neg_b,
                  "ARM64 loop > 262,144 words must use CBZ w9, +2 + B rel26 (never truncate CBNZ imm19)");
        }
    }

    // 6c. > 1 MiB dirty-page bitmap tracking (pages >= 256 up to 64 MiB)
    {
        constexpr u32 kReadPage  = 300u;   // 1.2 MiB (> 256-page old cap)
        constexpr u32 kWritePage = 16000u; // 62.5 MiB (near 64 MiB ceiling)
        KernelBuilder kb(64u * 1024u * 1024u, 1u);
        auto v = kb.load_f32(kReadPage * 4096u);
        kb.store_f32(kWritePage * 4096u, v + kb.const_f32(3.0f));
        const AeIrProgram prog = kb.build();
        const VerifyProof vp   = verifyProgram(prog);
        CHECK(vp.ok(), "> 1 MiB state kernel must verify OK");
        CHECK(vp.isReadPageTouched(kReadPage),  "Page 300 (> 1 MiB) must be tracked in read dirty bitmap");
        CHECK(vp.isWritePageDirty(kWritePage),  "Page 16000 (~62.5 MiB) must be tracked in write dirty bitmap");
        CHECK(!vp.isWritePageDirty(kReadPage),  "Read-only page 300 must not be marked write-dirty");
    }
}

} // namespace

int main(int argc, char** argv) {
    testStaticVerifierAndRejection();
    testSpecialFpBoundariesAndMxcsr();
    testMultiverse1024x8();
    testArm64AndX86EncodingInvariants();
    testJitSoundnessRegressions();
    if (argc >= 2) {
        testMultiverseCli(argv[1]);
    }

    if (g_failures == 0) {
        std::printf("[PASS] ae_v02_jit_wavefront_test: ALL CHECKS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] ae_v02_jit_wavefront_test: %d failures\n", g_failures);
    return 1;
}
