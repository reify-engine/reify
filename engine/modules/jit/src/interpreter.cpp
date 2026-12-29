// engine/modules/jit/src/interpreter.cpp
// Reference C++23 scalar interpreter & Portable SIMD Wavefront oracle for Reify-IR v1.
// Enforces MXCSR=0x1F80 / FPCR=0x0 via RAII and 0-bit identical IEEE-754 semantics.

#include "ae/jit/interpreter.hpp"

#include <bit>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace ae::jit {

ScopedCanonicalFpMode::ScopedCanonicalFpMode() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    saved_ctrl_ = static_cast<u64>(_mm_getcsr());
    _mm_setcsr(kCanonicalMxcsr);
#elif defined(__aarch64__)
    u64 cur = 0u;
    asm volatile("mrs %0, fpcr" : "=r"(cur));
    saved_ctrl_ = cur;
    asm volatile("msr fpcr, xzr" ::: "memory");
#else
    saved_ctrl_ = 0u;
#endif
}

ScopedCanonicalFpMode::~ScopedCanonicalFpMode() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(static_cast<unsigned int>(saved_ctrl_));
#elif defined(__aarch64__)
    const u64 prev = saved_ctrl_;
    asm volatile("msr fpcr, %0" : : "r"(prev) : "memory");
#endif
}

void execInterpreter(const AeIrProgram& prog, void* state, f32* slack) noexcept {
    ScopedCanonicalFpMode fp_guard;

    auto* state_bytes = static_cast<u8*>(state);
    alignas(64) u32 reg[kMaxVirtualRegs]{};

    struct LoopFrame {
        u32 head_pc       = 0u;
        u32 remaining     = 0u;
        u32 stride_bytes  = 0u;
        u32 saved_base    = 0u;
    };
    LoopFrame loop_stack[kMaxLoopNesting]{};
    u32 depth    = 0u;
    u32 base_off = 0u;

    auto rf = [&](u8 r) noexcept -> f32 { return std::bit_cast<f32>(reg[r]); };
    auto ri = [&](u8 r) noexcept -> i32 { return std::bit_cast<i32>(reg[r]); };
    auto wf = [&](u8 r, f32 v) noexcept { reg[r] = std::bit_cast<u32>(v); };

    const usize n = prog.code.size();
    for (usize pc = 0u; pc < n; ++pc) {
        const AeIrInst& ins = prog.code[pc];
        switch (ins.op) {
            case AeIrOp::NOP:
                break;

            case AeIrOp::LOAD_STATE:
            case AeIrOp::LOAD_STATE_I32: {
                u32 bits = 0u;
                std::memcpy(&bits, state_bytes + base_off + ins.imm, 4u);
                reg[ins.dst] = bits;
                break;
            }

            case AeIrOp::STORE_STATE:
            case AeIrOp::STORE_STATE_I32: {
                const u32 bits = reg[ins.src0];
                std::memcpy(state_bytes + base_off + ins.imm, &bits, 4u);
                break;
            }

            case AeIrOp::CONST_F32:
            case AeIrOp::CONST_I32:
                reg[ins.dst] = std::bit_cast<u32>(prog.consts[ins.imm]);
                break;

            case AeIrOp::FADD: wf(ins.dst, canonicalizeNaNF32(rf(ins.src0) + rf(ins.src1))); break;
            case AeIrOp::FSUB: wf(ins.dst, canonicalizeNaNF32(rf(ins.src0) - rf(ins.src1))); break;
            case AeIrOp::FMUL: wf(ins.dst, canonicalizeNaNF32(rf(ins.src0) * rf(ins.src1))); break;
            case AeIrOp::FDIV: wf(ins.dst, canonicalizeNaNF32(rf(ins.src0) / rf(ins.src1))); break;
            case AeIrOp::FSQRT: wf(ins.dst, detSqrtIeeeF32(rf(ins.src0))); break;
            case AeIrOp::FABS: wf(ins.dst, detAbsF32(rf(ins.src0))); break;
            case AeIrOp::FNEG: wf(ins.dst, detNegF32(rf(ins.src0))); break;
            case AeIrOp::FMIN: wf(ins.dst, detMinF32(rf(ins.src0), rf(ins.src1))); break;
            case AeIrOp::FMAX: wf(ins.dst, detMaxF32(rf(ins.src0), rf(ins.src1))); break;

            case AeIrOp::FSELECT_LT: {
                const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_reg = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                reg[ins.dst] = (rf(ins.src0) < rf(ins.src1)) ? reg[rt] : reg[rf_reg];
                break;
            }

            case AeIrOp::FSELECT_EQ: {
                const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_reg = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                reg[ins.dst] = (rf(ins.src0) == rf(ins.src1)) ? reg[rt] : reg[rf_reg];
                break;
            }

            case AeIrOp::CANON_FP:
                wf(ins.dst, canonicalizeF32(rf(ins.src0)));
                break;

            case AeIrOp::SLACK_LT: {
                const f32 d = detAbsF32(rf(ins.src0) - rf(ins.src1));
                const f32 cur = slack[ins.imm];
                slack[ins.imm] = (d < cur) ? d : cur;
                break;
            }

            case AeIrOp::IADD:
                reg[ins.dst] = static_cast<u32>(reg[ins.src0] + reg[ins.src1]);
                break;
            case AeIrOp::ISUB:
                reg[ins.dst] = static_cast<u32>(reg[ins.src0] - reg[ins.src1]);
                break;
            case AeIrOp::IMUL:
                reg[ins.dst] = static_cast<u32>(reg[ins.src0] * reg[ins.src1]);
                break;

            case AeIrOp::ISELECT_LT: {
                const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_reg = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                reg[ins.dst] = (ri(ins.src0) < ri(ins.src1)) ? reg[rt] : reg[rf_reg];
                break;
            }

            case AeIrOp::ISELECT_EQ: {
                const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_reg = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                reg[ins.dst] = (ri(ins.src0) == ri(ins.src1)) ? reg[rt] : reg[rf_reg];
                break;
            }

            case AeIrOp::I32_TO_F32:
                wf(ins.dst, static_cast<f32>(ri(ins.src0)));
                break;

            case AeIrOp::FOR_BEGIN: {
                const u32 trips  = ins.imm & 0xFFFFu;
                const u32 stride = (ins.imm >> 16u) & 0xFFFFu;
                loop_stack[depth] = LoopFrame{static_cast<u32>(pc), trips, stride, base_off};
                ++depth;
                break;
            }

            case AeIrOp::FOR_END: {
                LoopFrame& f = loop_stack[depth - 1u];
                base_off += f.stride_bytes;
                if (--f.remaining > 0u) {
                    pc = f.head_pc;
                } else {
                    base_off = f.saved_base;
                    --depth;
                }
                break;
            }

            case AeIrOp::RET:
                return;
        }
    }
}

void execPortableWavefront(const AeIrProgram& prog,
                           void* state_aosoa,
                           f32* slack_aosoa,
                           u32 width) noexcept {
    if (width == 0u) return;
    ScopedCanonicalFpMode fp_guard;

    auto* st_bytes = static_cast<u8*>(state_aosoa);
    // Stack buffer for common W <= 16 (zero heap alloc); fallback vector for larger W
    alignas(64) u32 stack_regs[kMaxVirtualRegs * 16u]{};
    std::vector<u32> heap_regs;
    u32* regs = stack_regs;
    if (width > 16u) {
        heap_regs.assign(static_cast<usize>(kMaxVirtualRegs) * width, 0u);
        regs = heap_regs.data();
    }

    struct LoopFrame {
        u32 head_pc       = 0u;
        u32 remaining     = 0u;
        u32 stride_bytes  = 0u;
        u32 saved_base    = 0u;
    };
    LoopFrame loop_stack[kMaxLoopNesting]{};
    u32 depth    = 0u;
    u32 base_off = 0u; // in scalar byte units

    auto rptr = [&](u8 r) noexcept -> u32* { return regs + static_cast<usize>(r) * width; };

    const usize n = prog.code.size();
    for (usize pc = 0u; pc < n; ++pc) {
        const AeIrInst& ins = prog.code[pc];
        switch (ins.op) {
            case AeIrOp::NOP:
                break;

            case AeIrOp::LOAD_STATE:
            case AeIrOp::LOAD_STATE_I32: {
                const usize byte_off = static_cast<usize>(base_off + ins.imm) * width;
                std::memcpy(rptr(ins.dst), st_bytes + byte_off, static_cast<usize>(width) * 4u);
                break;
            }

            case AeIrOp::STORE_STATE:
            case AeIrOp::STORE_STATE_I32: {
                const usize byte_off = static_cast<usize>(base_off + ins.imm) * width;
                std::memcpy(st_bytes + byte_off, rptr(ins.src0), static_cast<usize>(width) * 4u);
                break;
            }

            case AeIrOp::CONST_F32:
            case AeIrOp::CONST_I32: {
                const u32 bits = std::bit_cast<u32>(prog.consts[ins.imm]);
                u32* dst = rptr(ins.dst);
                for (u32 lane = 0u; lane < width; ++lane) dst[lane] = bits;
                break;
            }

            case AeIrOp::FADD: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(canonicalizeNaNF32(std::bit_cast<f32>(a[l]) + std::bit_cast<f32>(b[l])));
                break;
            }
            case AeIrOp::FSUB: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(canonicalizeNaNF32(std::bit_cast<f32>(a[l]) - std::bit_cast<f32>(b[l])));
                break;
            }
            case AeIrOp::FMUL: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(canonicalizeNaNF32(std::bit_cast<f32>(a[l]) * std::bit_cast<f32>(b[l])));
                break;
            }
            case AeIrOp::FDIV: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(canonicalizeNaNF32(std::bit_cast<f32>(a[l]) / std::bit_cast<f32>(b[l])));
                break;
            }
            case AeIrOp::FSQRT: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(detSqrtIeeeF32(std::bit_cast<f32>(a[l])));
                break;
            }
            case AeIrOp::FABS: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0);
                for (u32 l = 0u; l < width; ++l) d[l] = a[l] & 0x7FFFFFFFu;
                break;
            }
            case AeIrOp::FNEG: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0);
                for (u32 l = 0u; l < width; ++l) d[l] = a[l] ^ 0x80000000u;
                break;
            }
            case AeIrOp::FMIN: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) {
                    const f32 fa = std::bit_cast<f32>(a[l]);
                    const f32 fb = std::bit_cast<f32>(b[l]);
                    d[l] = std::bit_cast<u32>(detMinF32(fa, fb));
                }
                break;
            }
            case AeIrOp::FMAX: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) {
                    const f32 fa = std::bit_cast<f32>(a[l]);
                    const f32 fb = std::bit_cast<f32>(b[l]);
                    d[l] = std::bit_cast<u32>(detMaxF32(fa, fb));
                }
                break;
            }
            case AeIrOp::FSELECT_LT: {
                u32* d = rptr(ins.dst);
                const u32* a = rptr(ins.src0);
                const u32* b = rptr(ins.src1);
                const u32* rt = rptr(static_cast<u8>(ins.imm & 0xFFu));
                const u32* rf_p = rptr(static_cast<u8>((ins.imm >> 8u) & 0xFFu));
                for (u32 l = 0u; l < width; ++l) {
                    d[l] = (std::bit_cast<f32>(a[l]) < std::bit_cast<f32>(b[l])) ? rt[l] : rf_p[l];
                }
                break;
            }
            case AeIrOp::FSELECT_EQ: {
                u32* d = rptr(ins.dst);
                const u32* a = rptr(ins.src0);
                const u32* b = rptr(ins.src1);
                const u32* rt = rptr(static_cast<u8>(ins.imm & 0xFFu));
                const u32* rf_p = rptr(static_cast<u8>((ins.imm >> 8u) & 0xFFu));
                for (u32 l = 0u; l < width; ++l) {
                    d[l] = (std::bit_cast<f32>(a[l]) == std::bit_cast<f32>(b[l])) ? rt[l] : rf_p[l];
                }
                break;
            }
            case AeIrOp::CANON_FP: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(canonicalizeF32(std::bit_cast<f32>(a[l])));
                break;
            }
            case AeIrOp::SLACK_LT: {
                const u32* a = rptr(ins.src0);
                const u32* b = rptr(ins.src1);
                f32* sl = slack_aosoa + static_cast<usize>(ins.imm) * width;
                for (u32 l = 0u; l < width; ++l) {
                    const f32 diff = detAbsF32(std::bit_cast<f32>(a[l]) - std::bit_cast<f32>(b[l]));
                    const f32 cur = sl[l];
                    sl[l] = (diff < cur) ? diff : cur;
                }
                break;
            }
            case AeIrOp::IADD: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = static_cast<u32>(a[l] + b[l]);
                break;
            }
            case AeIrOp::ISUB: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = static_cast<u32>(a[l] - b[l]);
                break;
            }
            case AeIrOp::IMUL: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0); const u32* b = rptr(ins.src1);
                for (u32 l = 0u; l < width; ++l) d[l] = static_cast<u32>(a[l] * b[l]);
                break;
            }
            case AeIrOp::ISELECT_LT: {
                u32* d = rptr(ins.dst);
                const u32* a = rptr(ins.src0);
                const u32* b = rptr(ins.src1);
                const u32* rt = rptr(static_cast<u8>(ins.imm & 0xFFu));
                const u32* rf_p = rptr(static_cast<u8>((ins.imm >> 8u) & 0xFFu));
                for (u32 l = 0u; l < width; ++l) {
                    d[l] = (std::bit_cast<i32>(a[l]) < std::bit_cast<i32>(b[l])) ? rt[l] : rf_p[l];
                }
                break;
            }
            case AeIrOp::ISELECT_EQ: {
                u32* d = rptr(ins.dst);
                const u32* a = rptr(ins.src0);
                const u32* b = rptr(ins.src1);
                const u32* rt = rptr(static_cast<u8>(ins.imm & 0xFFu));
                const u32* rf_p = rptr(static_cast<u8>((ins.imm >> 8u) & 0xFFu));
                for (u32 l = 0u; l < width; ++l) {
                    d[l] = (a[l] == b[l]) ? rt[l] : rf_p[l];
                }
                break;
            }
            case AeIrOp::I32_TO_F32: {
                u32* d = rptr(ins.dst); const u32* a = rptr(ins.src0);
                for (u32 l = 0u; l < width; ++l) d[l] = std::bit_cast<u32>(static_cast<f32>(std::bit_cast<i32>(a[l])));
                break;
            }
            case AeIrOp::FOR_BEGIN: {
                const u32 trips  = ins.imm & 0xFFFFu;
                const u32 stride = (ins.imm >> 16u) & 0xFFFFu;
                loop_stack[depth] = LoopFrame{static_cast<u32>(pc), trips, stride, base_off};
                ++depth;
                break;
            }
            case AeIrOp::FOR_END: {
                LoopFrame& f = loop_stack[depth - 1u];
                base_off += f.stride_bytes;
                if (--f.remaining > 0u) {
                    pc = f.head_pc;
                } else {
                    base_off = f.saved_base;
                    --depth;
                }
                break;
            }
            case AeIrOp::RET:
                return;
        }
    }
}

void transposeToAoSoA(const void* const* scalar_states,
                      u32 count,
                      u32 width,
                      u32 state_bytes,
                      void* out_aosoa) noexcept {
    if (width == 0u || state_bytes == 0u || count == 0u) return;
    const u32 words = state_bytes >> 2u;
    auto* dst = static_cast<u8*>(out_aosoa);
    for (u32 lane = 0u; lane < width; ++lane) {
        const u32 src_idx = (lane < count) ? lane : 0u;
        const auto* src = static_cast<const u8*>(scalar_states[src_idx]);
        for (u32 w = 0u; w < words; ++w) {
            std::memcpy(dst + (static_cast<usize>(w) * width + lane) * 4u, src + static_cast<usize>(w) * 4u, 4u);
        }
    }
}

void transposeFromAoSoA(const void* in_aosoa,
                        u32 count,
                        u32 width,
                        u32 state_bytes,
                        void* const* out_scalar_states) noexcept {
    if (width == 0u || state_bytes == 0u || count == 0u) return;
    const u32 words = state_bytes >> 2u;
    const auto* src = static_cast<const u8*>(in_aosoa);
    const u32 n = (count < width) ? count : width;
    for (u32 lane = 0u; lane < n; ++lane) {
        auto* dst = static_cast<u8*>(out_scalar_states[lane]);
        for (u32 w = 0u; w < words; ++w) {
            std::memcpy(dst + static_cast<usize>(w) * 4u, src + (static_cast<usize>(w) * width + lane) * 4u, 4u);
        }
    }
}

} // namespace ae::jit
