#pragma once
// ae/jit/emit_arm64.hpp — Single-pass native AArch64 (ARM64) machine-code emitter
// for Reify-IR v1 (Scalar FP + 4-Wide NEON Reify-Wavefront).
// Pure C++ buffer emission: compiles & unit-tests A64 instruction words on ALL hosts (x86_64 & ARM64).

#include "ae/jit/emit_x86_64.hpp"
#include "ae/jit/reify_ir.hpp"

#include <cstddef>

namespace ae::jit {

// Emits native AArch64 32-bit LE instruction words for a verified AeIrProgram into out_buf[0..out_cap).
// - Enforces 5 IEEE-754 0-bit invariants:
//     1. ZERO FMA (fmadd/fmla)
//     2. ZERO fmin/fminnm/fmax/fmaxnm -> ordered fcmgt + bsl
//     3. CANON_FP: -0.0 -> +0.0, NaN -> 0x7FC00000
//     4. Prologue saves FPCR (mrs x15, fpcr) and zeroes FPCR (msr fpcr, xzr); epilogue restores FPCR
//     5. ZERO frecpe/frsqrte -> exact IEEE fsqrt only
// - wavefront_4wide == false: Scalar FP (1 universe)
// - wavefront_4wide == true : 4-Wide NEON Lockstep Reify-Wavefront (4 universes AoSoA)
// Returns emitted byte count (always a multiple of 4), or 0 on overflow/error.
[[nodiscard]] usize emitArm64(const AeIrProgram& prog,
                              u8* out_buf,
                              usize out_cap,
                              bool wavefront_4wide) noexcept;

[[nodiscard]] usize estimateArm64CodeBytes(const AeIrProgram& prog) noexcept;

} // namespace ae::jit
