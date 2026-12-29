#pragma once
// ae/jit/interpreter.hpp — Reference C++23 scalar interpreter & Portable SIMD Wavefront oracle
// for Reify-IR v1. Guaranteed 0-bit identical to native x86_64 & ARM64 JIT backends on all inputs.

#include "ae/jit/reify_ir.hpp"

namespace ae::jit {

// RAII canonical FP control guard: forces MXCSR=0x1F80 (x86_64) or FPCR=0x0 (ARM64) on entry,
// and restores caller's previous control register on scope exit.
class ScopedCanonicalFpMode {
public:
    ScopedCanonicalFpMode() noexcept;
    ~ScopedCanonicalFpMode() noexcept;

    ScopedCanonicalFpMode(const ScopedCanonicalFpMode&) = delete;
    ScopedCanonicalFpMode& operator=(const ScopedCanonicalFpMode&) = delete;

private:
    u64 saved_ctrl_ = 0u;
};

// Executes a verified AeIrProgram on a single universe state buffer (ground-truth scalar oracle).
// state_bytes must be >= prog.state_bytes; slack must have >= prog.slack_slots entries (or nullptr if 0).
void execInterpreter(const AeIrProgram& prog, void* state, f32* slack) noexcept;

// Executes a verified AeIrProgram across W parallel universes in Universe-Major AoSoA layout:
//   scalar element i (at byte offset 4*i) for universe lane u in [0..W-1] sits at:
//     state_aosoa[i * W + u]   (4-byte word, f32 or i32)
//   slack slot s for lane u sits at:
//     slack_aosoa[s * W + u]
// Supported W: any W >= 1 (typically 4 or 8). 0-bit identical lane-for-lane to execInterpreter().
void execPortableWavefront(const AeIrProgram& prog,
                           void* state_aosoa,
                           f32* slack_aosoa,
                           u32 width) noexcept;

// AoSoA <-> AoS transpose helpers for Wavefront execution (works for arbitrary 4B-aligned state_bytes).
void transposeToAoSoA(const void* const* scalar_states,
                      u32 count,
                      u32 width,
                      u32 state_bytes,
                      void* out_aosoa) noexcept;

void transposeFromAoSoA(const void* in_aosoa,
                        u32 count,
                        u32 width,
                        u32 state_bytes,
                        void* const* out_scalar_states) noexcept;

} // namespace ae::jit
