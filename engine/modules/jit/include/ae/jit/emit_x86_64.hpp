#pragma once
// ae/jit/emit_x86_64.hpp — Single-pass native x86_64 VEX machine-code emitter
// for Reify-IR v1 (Scalar strict IEEE-754 non-FMA + 8-Wide AVX2 Reify-Wavefront).
// Pure C++ buffer emission: compiles & can be unit-tested on any host architecture.

#include "ae/jit/reify_ir.hpp"

#include <cstddef>

namespace ae::jit {

// 64-byte aligned constant table passed as 4th ABI argument (rcx on System V AMD64, x3 on AAPCS64).
struct alignas(64) JitSpecialConsts {
    u32 zero[8];         // offset   0: +0.0f x8
    u32 abs_mask[8];     // offset  32: 0x7FFFFFFF x8
    u32 sign_mask[8];    // offset  64: 0x80000000 x8
    u32 qnan[8];         // offset  96: 0x7FC00000 x8
    u32 mxcsr_canonical; // offset 128: 0x00001F80 (RN-even, FTZ=0, DAZ=0)
    u32 _pad[15];        // offset 132..191 (exact 192B = 3 x 64B cache lines, 0 padding)
};
AE_ASSERT_DETERMINISTIC_POD(JitSpecialConsts);
static_assert(sizeof(JitSpecialConsts) == 192, "JitSpecialConsts must have zero implicit padding");

inline constexpr JitSpecialConsts kJitSpecialConsts = {
    {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u},
    {0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu,
     0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu},
    {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
     0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u},
    {kCanonicalQNaNBits, kCanonicalQNaNBits, kCanonicalQNaNBits, kCanonicalQNaNBits,
     kCanonicalQNaNBits, kCanonicalQNaNBits, kCanonicalQNaNBits, kCanonicalQNaNBits},
    kCanonicalMxcsr,
    {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u},
};

using NativeKernelFn = void (*)(void* state, const f32* consts, f32* slack, const JitSpecialConsts* specials);

// Emits native x86_64 machine code for a verified AeIrProgram into out_buf[0..out_cap).
// - wavefront_8wide == false: Scalar VEX IEEE-754 non-FMA kernel (1 universe).
// - wavefront_8wide == true : 8-Wide AVX2 Lockstep Reify-Wavefront kernel (8 universes AoSoA).
// Returns emitted byte count, or 0 on buffer overflow / unsupported op.
[[nodiscard]] usize emitX86_64(const AeIrProgram& prog,
                               u8* out_buf,
                               usize out_cap,
                               bool wavefront_8wide) noexcept;

// Conservative upper bound on emitted code size for slab reservation.
[[nodiscard]] usize estimateX86_64CodeBytes(const AeIrProgram& prog) noexcept;

} // namespace ae::jit
