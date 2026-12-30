// engine/modules/jit/src/emit_x86_64.cpp
// Single-pass native x86_64 VEX machine-code emitter for Reify-IR v1.
// Supports both Scalar IEEE-754 non-FMA and 8-Wide AVX2 Reify-Wavefront Lockstep.
//
// System V AMD64 ABI:
//   void fn(void* rdi_state, const f32* rsi_consts, f32* rdx_slack, const JitSpecialConsts* rcx_sp)
//
// Vector Register Allocation (zero callee-saved spills, zero red-zone dependency):
//   xmm/ymm0..8   : pinned fast virtual registers 0..8
//   xmm/ymm9      : scratch C
//   xmm/ymm10     : scratch A
//   xmm/ymm11     : scratch B / compare mask
//   xmm/ymm12     : constant +0.0f      ([rcx + 0])
//   xmm/ymm13     : constant 0x7FFFFFFF ([rcx + 32])
//   xmm/ymm14     : constant 0x80000000 ([rcx + 64])
//   xmm/ymm15     : constant 0x7FC00000 ([rcx + 96])
//
// GPRs (100% caller-saved):
//   rdi = current state ptr
//   rsi = consts ptr
//   rdx = slack ptr
//   rcx = JitSpecialConsts ptr
//   r8d / r9  = depth-0 loop counter / saved rdi
//   r10d / r11 = depth-1 loop counter / saved rdi
//
// 5 IEEE-754 0-Bit Invariants enforced:
//   1. ZERO FMA instructions (no vfmadd*)
//   2. ZERO vminss/vminps/vmaxss/vmaxps -> vcmpss/vcmpps(LT_OQ) + vblendvps
//   3. CANON_FP: -0.0 -> +0.0, all NaN -> 0x7FC00000
//   4. Prologue saves MXCSR via vstmxcsr and loads MXCSR=0x1F80 via vldmxcsr; epilogue restores MXCSR
//   5. ZERO vrcp*/vrsqrt* -> exact IEEE vsqrtss/vsqrtps + CANON_FP

#include "ae/jit/emit_x86_64.hpp"

#include <cstring>
#include <limits>
#include <vector>

namespace ae::jit {

namespace {

constexpr u8 kRegRax = 0u;
constexpr u8 kRegRcx = 1u;
constexpr u8 kRegRdx = 2u;
constexpr u8 kRegRsp = 4u;
constexpr u8 kRegRsi = 6u;
constexpr u8 kRegRdi = 7u;

constexpr u8 kNumPinnedRegs = 9u; // vregs 0..8 pinned in xmm/ymm0..8; 9..31 spill to 32B-aligned frame
constexpr u8 kScratchC      = 9u;
constexpr u8 kScratchA      = 10u;
constexpr u8 kScratchMask   = 11u;
constexpr u8 kConstZero     = 12u;
constexpr u8 kConstAbs      = 13u;
constexpr u8 kConstSign     = 14u;
constexpr u8 kConstQNaN     = 15u;

constexpr u8 kCmpEqOq   = 0x00u; // Ordered quiet equal
constexpr u8 kCmpUnordQ = 0x03u; // Unordered quiet (NaN)
constexpr u8 kCmpLtOq   = 0x11u; // Ordered quiet less-than

class X86Emitter {
public:
    X86Emitter(u8* buf, usize cap) noexcept : buf_(buf), cap_(cap) {}

    [[nodiscard]] usize size() const noexcept { return pos_; }
    [[nodiscard]] bool  overflow() const noexcept { return overflow_; }
    void setOverflow() noexcept { overflow_ = true; }

    void b1(u8 v) noexcept {
        if (pos_ < cap_) buf_[pos_++] = v;
        else overflow_ = true;
    }

    void u32le(u32 v) noexcept {
        if (pos_ + 4u <= cap_) {
            buf_[pos_++] = static_cast<u8>(v & 0xFFu);
            buf_[pos_++] = static_cast<u8>((v >> 8u) & 0xFFu);
            buf_[pos_++] = static_cast<u8>((v >> 16u) & 0xFFu);
            buf_[pos_++] = static_cast<u8>((v >> 24u) & 0xFFu);
        } else {
            overflow_ = true;
        }
    }

    void patchI32(usize offset, i32 v) noexcept {
        if (offset + 4u <= cap_) {
            const u32 uv = static_cast<u32>(v);
            buf_[offset + 0u] = static_cast<u8>(uv & 0xFFu);
            buf_[offset + 1u] = static_cast<u8>((uv >> 8u) & 0xFFu);
            buf_[offset + 2u] = static_cast<u8>((uv >> 16u) & 0xFFu);
            buf_[offset + 3u] = static_cast<u8>((uv >> 24u) & 0xFFu);
        }
    }

    // 3-byte VEX prefix: C4 [RXB mmmmm] [W vvvv L pp]
    void vex3(u8 reg, u8 rm, u8 vvvv, u8 L, u8 pp, u8 mmmmm, u8 W = 0u) noexcept {
        const u8 R = static_cast<u8>((~(reg >> 3u)) & 1u);
        const u8 X = 1u;
        const u8 B = static_cast<u8>((~(rm >> 3u)) & 1u);
        const u8 byte1 = static_cast<u8>((R << 7u) | (X << 6u) | (B << 5u) | (mmmmm & 0x1Fu));
        const u8 byte2 = static_cast<u8>(((W & 1u) << 7u) | (((~vvvv) & 0xFu) << 3u) | ((L & 1u) << 2u) | (pp & 3u));
        b1(0xC4u);
        b1(byte1);
        b1(byte2);
    }

    void modrmReg(u8 reg, u8 rm) noexcept {
        b1(static_cast<u8>(0xC0u | ((reg & 7u) << 3u) | (rm & 7u)));
    }

    void modrmDisp32(u8 reg, u8 base, i32 disp) noexcept {
        b1(static_cast<u8>(0x80u | ((reg & 7u) << 3u) | (base & 7u)));
        if ((base & 7u) == 4u) b1(0x24u); // SIB for rsp/r12
        u32le(static_cast<u32>(disp));
    }

    void vexRR(u8 opcode, u8 dst, u8 src0, u8 src1, u8 L, u8 pp, u8 mmmmm = 1u) noexcept {
        vex3(dst, src1, src0, L, pp, mmmmm, 0u);
        b1(opcode);
        modrmReg(dst, src1);
    }

    void vexRRI(u8 opcode, u8 dst, u8 src0, u8 src1, u8 imm8, u8 L, u8 pp, u8 mmmmm = 1u) noexcept {
        vexRR(opcode, dst, src0, src1, L, pp, mmmmm);
        b1(imm8);
    }

    // VEX.LZ.0F.WIG AE /3 : vstmxcsr [rsp + disp32]
    void emitVstmxcsrRsp(i32 disp) noexcept {
        b1(0xC5u);
        b1(0xF8u);
        b1(0xAEu);
        modrmDisp32(3u, kRegRsp, disp);
    }

    // VEX.LZ.0F.WIG AE /2 : vldmxcsr [base + disp32] (base in 0..7)
    void emitVldmxcsr(u8 base, i32 disp) noexcept {
        b1(0xC5u);
        b1(0xF8u);
        b1(0xAEu);
        modrmDisp32(2u, base, disp);
    }

    void emitLoad(u8 dst, u8 base, i32 disp, bool wide) noexcept {
        if (wide) {
            // vmovups ymm_dst, [base + disp32]
            vex3(dst, base, 0u, 1u, 0u, 1u);
            b1(0x10u);
            modrmDisp32(dst, base, disp);
        } else {
            // vmovss xmm_dst, [base + disp32]
            vex3(dst, base, 0u, 0u, 2u, 1u);
            b1(0x10u);
            modrmDisp32(dst, base, disp);
        }
    }

    void emitStore(u8 src, u8 base, i32 disp, bool wide) noexcept {
        if (wide) {
            // vmovups [base + disp32], ymm_src
            vex3(src, base, 0u, 1u, 0u, 1u);
            b1(0x11u);
            modrmDisp32(src, base, disp);
        } else {
            // vmovss [base + disp32], xmm_src
            vex3(src, base, 0u, 0u, 2u, 1u);
            b1(0x11u);
            modrmDisp32(src, base, disp);
        }
    }

    void emitBroadcastConst(u8 dst, u8 base, i32 disp, bool wide) noexcept {
        if (wide) {
            // vbroadcastss ymm_dst, [base + disp32] (VEX.256.66.0F38.W0 18 /r)
            vex3(dst, base, 0u, 1u, 1u, 2u);
            b1(0x18u);
            modrmDisp32(dst, base, disp);
        } else {
            emitLoad(dst, base, disp, false);
        }
    }

    void emitBlendvps(u8 dst, u8 src_false, u8 src_true, u8 mask_reg, bool wide) noexcept {
        // VEX.L.66.0F3A.W0 4A /r /is4
        vexRRI(0x4Au, dst, src_false, src_true, static_cast<u8>(mask_reg << 4u),
               wide ? 1u : 0u, 1u, 3u);
    }

    void emitCmpFp(u8 dst_mask, u8 a, u8 b, u8 pred, bool wide) noexcept {
        // vcmpss / vcmpps dst_mask, a, b, pred
        vexRRI(0xC2u, dst_mask, a, b, pred, wide ? 1u : 0u, wide ? 0u : 2u, 1u);
    }

    // Canonicalize any NaN lane to positive qNaN 0x7FC00000 (eliminates x86_64 0xFFC00000 vs ARM64 0x7FC00000 divergence).
    void emitCanonNaN(u8 dst, u8 src, bool wide) noexcept {
        emitCmpFp(kScratchMask, src, src, kCmpUnordQ, wide);
        emitBlendvps(dst, src, kConstQNaN, kScratchMask, wide);
    }

    void emitCanonFp(u8 dst, u8 src, bool wide) noexcept {
        // Step 1: if src == 0.0 (-0.0 or +0.0) -> +0.0 (kConstZero)
        emitCmpFp(kScratchMask, src, kConstZero, kCmpEqOq, wide);
        emitBlendvps(kScratchC, src, kConstZero, kScratchMask, wide);
        // Step 2: if unordered (NaN) -> canonical qNaN (kConstQNaN)
        emitCmpFp(kScratchMask, kScratchC, kScratchC, kCmpUnordQ, wide);
        emitBlendvps(dst, kScratchC, kConstQNaN, kScratchMask, wide);
    }

    void emitVzeroupper() noexcept {
        b1(0xC5u);
        b1(0xF8u);
        b1(0x77u);
    }

    void emitRet() noexcept {
        b1(0xC3u);
    }

private:
    u8*   buf_      = nullptr;
    usize cap_      = 0u;
    usize pos_      = 0u;
    bool  overflow_ = false;
};

} // namespace

usize estimateX86_64CodeBytes(const AeIrProgram& prog) noexcept {
    // Generous safe upper bound: 128B prologue/epilogue + 80B per IR instruction (incl. NaN canonicalization)
    return 128u + prog.code.size() * 80u;
}

usize emitX86_64(const AeIrProgram& prog, u8* out_buf, usize out_cap, bool wavefront_8wide) noexcept {
    if (!out_buf || out_cap == 0u || prog.code.empty()) return 0u;
    (void)kRegRax;

    const u8 L  = wavefront_8wide ? 1u : 0u;
    const u8 pp = wavefront_8wide ? 0u : 2u; // ps (wide) vs ss (scalar)
    const i32 elem_scale = wavefront_8wide ? 8 : 1; // scalar byte offset * elem_scale

    bool needs_spill = false;
    for (const AeIrInst& ins : prog.code) {
        if (ins.dst >= kNumPinnedRegs || ins.src0 >= kNumPinnedRegs || ins.src1 >= kNumPinnedRegs) {
            needs_spill = true;
            break;
        }
        if (ins.op == AeIrOp::FSELECT_LT || ins.op == AeIrOp::FSELECT_EQ ||
            ins.op == AeIrOp::ISELECT_LT || ins.op == AeIrOp::ISELECT_EQ) {
            const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
            const u8 rf = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
            if (rt >= kNumPinnedRegs || rf >= kNumPinnedRegs) {
                needs_spill = true;
                break;
            }
        }
    }

    // 32-byte aligned stack frame (never touches red zone -> 100% ASan/UBSan & signal safe)
    // Spill slots for vregs 9..31 = 23 * 32 = 736 bytes -> frame = 768B, MXCSR saved at [rsp + 736]
    // No-spill frame = 32B, MXCSR saved at [rsp + 0]
    const u32 frame_bytes = needs_spill ? 768u : 32u;
    const i32 mxcsr_off   = needs_spill ? 736  : 0;

    X86Emitter e(out_buf, out_cap);

    // Prologue: push rbp; mov rbp, rsp; and rsp, -32; sub rsp, frame_bytes
    e.b1(0x55u);
    e.b1(0x48u); e.b1(0x89u); e.b1(0xE5u);
    e.b1(0x48u); e.b1(0x83u); e.b1(0xE4u); e.b1(0xE0u);
    e.b1(0x48u); e.b1(0x81u); e.b1(0xECu); e.u32le(frame_bytes);

    // Save caller MXCSR and enforce canonical MXCSR = 0x1F80 (RN-even, FTZ=0, DAZ=0)
    e.emitVstmxcsrRsp(mxcsr_off);
    e.emitVldmxcsr(kRegRcx, 128);

    // Load 4 IEEE-754 special constant vectors from rcx
    e.emitLoad(kConstZero, kRegRcx,  0, wavefront_8wide);
    e.emitLoad(kConstAbs,  kRegRcx, 32, wavefront_8wide);
    e.emitLoad(kConstSign, kRegRcx, 64, wavefront_8wide);
    e.emitLoad(kConstQNaN, kRegRcx, 96, wavefront_8wide);

    auto spillOff = [](u8 vreg) noexcept -> i32 {
        return static_cast<i32>(static_cast<u32>(vreg - kNumPinnedRegs) * 32u);
    };
    auto loadVreg = [&](u8 vreg, u8 scratch) noexcept -> u8 {
        if (vreg < kNumPinnedRegs) return vreg;
        e.emitLoad(scratch, kRegRsp, spillOff(vreg), wavefront_8wide);
        return scratch;
    };
    auto dstPhys = [](u8 vreg) noexcept -> u8 {
        return (vreg < kNumPinnedRegs) ? vreg : kScratchA;
    };
    auto commitVreg = [&](u8 vreg, u8 phys) noexcept {
        if (vreg >= kNumPinnedRegs) {
            e.emitStore(phys, kRegRsp, spillOff(vreg), wavefront_8wide);
        }
    };

    struct LoopState {
        usize head_pos     = 0u;
        u32   stride_bytes = 0u;
    };
    LoopState loop_stack[kMaxLoopNesting]{};
    u32 loop_depth = 0u;
    std::vector<usize> ret_patch_offsets;

    const usize num_insts = prog.code.size();
    for (usize pc = 0u; pc < num_insts; ++pc) {
        const AeIrInst& ins = prog.code[pc];
        switch (ins.op) {
            case AeIrOp::NOP:
                break;

            case AeIrOp::CONST_F32:
            case AeIrOp::CONST_I32: {
                const u8 d = dstPhys(ins.dst);
                e.emitBroadcastConst(d, kRegRsi, static_cast<i32>(ins.imm * 4u), wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::LOAD_STATE:
            case AeIrOp::LOAD_STATE_I32: {
                const u8 d = dstPhys(ins.dst);
                e.emitLoad(d, kRegRdi, static_cast<i32>(ins.imm) * elem_scale, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::STORE_STATE:
            case AeIrOp::STORE_STATE_I32: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                e.emitStore(s0, kRegRdi, static_cast<i32>(ins.imm) * elem_scale, wavefront_8wide);
                break;
            }

            case AeIrOp::FADD:
            case AeIrOp::FSUB:
            case AeIrOp::FMUL:
            case AeIrOp::FDIV: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 s1 = loadVreg(ins.src1, kScratchC);
                const u8 d  = dstPhys(ins.dst);
                u8 opc = 0x58u;
                if (ins.op == AeIrOp::FSUB) opc = 0x5Cu;
                else if (ins.op == AeIrOp::FMUL) opc = 0x59u;
                else if (ins.op == AeIrOp::FDIV) opc = 0x5Eu;
                e.vexRR(opc, d, s0, s1, L, pp);
                e.emitCanonNaN(d, d, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FSQRT: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.vexRR(0x51u, d, wavefront_8wide ? 0u : s0, s0, L, pp);
                e.emitCanonFp(d, d, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FABS: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.vexRR(0x54u, d, s0, kConstAbs, L, 0u); // vandps
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FNEG: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.vexRR(0x57u, d, s0, kConstSign, L, 0u); // vxorps
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FMIN: {
                // Exact cross-ISA: (a < b) ? a : b, with NaN canonicalized to 0x7FC00000
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 s1 = loadVreg(ins.src1, kScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitCmpFp(kScratchMask, s0, s1, kCmpLtOq, wavefront_8wide);
                e.emitBlendvps(d, s1, s0, kScratchMask, wavefront_8wide);
                e.emitCanonNaN(d, d, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FMAX: {
                // Exact cross-ISA: (b < a) ? a : b, with NaN canonicalized to 0x7FC00000
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 s1 = loadVreg(ins.src1, kScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitCmpFp(kScratchMask, s1, s0, kCmpLtOq, wavefront_8wide);
                e.emitBlendvps(d, s1, s0, kScratchMask, wavefront_8wide);
                e.emitCanonNaN(d, d, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FSELECT_LT:
            case AeIrOp::FSELECT_EQ: {
                const u8 rt_v = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_v = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                const u8 s0   = loadVreg(ins.src0, kScratchA);
                const u8 s1   = loadVreg(ins.src1, kScratchC);
                const u8 pred = (ins.op == AeIrOp::FSELECT_LT) ? kCmpLtOq : kCmpEqOq;
                e.emitCmpFp(kScratchMask, s0, s1, pred, wavefront_8wide);
                const u8 rt = loadVreg(rt_v, kScratchA);
                const u8 rf = loadVreg(rf_v, kScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitBlendvps(d, rf, rt, kScratchMask, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::CANON_FP: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.emitCanonFp(d, s0, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::SLACK_LT: {
                // d = |src0 - src1|; slack[slot] = (d < cur) ? d : cur
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 s1 = loadVreg(ins.src1, kScratchC);
                e.vexRR(0x5Cu, kScratchA, s0, s1, L, pp);               // kScratchA = s0 - s1
                e.vexRR(0x54u, kScratchA, kScratchA, kConstAbs, L, 0u); // kScratchA = |s0 - s1|
                const i32 disp = static_cast<i32>(ins.imm) * (wavefront_8wide ? 32 : 4);
                e.emitLoad(kScratchC, kRegRdx, disp, wavefront_8wide);  // kScratchC = cur_slack
                e.emitCmpFp(kScratchMask, kScratchA, kScratchC, kCmpLtOq, wavefront_8wide);
                e.emitBlendvps(kScratchA, kScratchC, kScratchA, kScratchMask, wavefront_8wide);
                e.emitStore(kScratchA, kRegRdx, disp, wavefront_8wide);
                break;
            }

            case AeIrOp::IADD:
            case AeIrOp::ISUB:
            case AeIrOp::IMUL: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 s1 = loadVreg(ins.src1, kScratchC);
                const u8 d  = dstPhys(ins.dst);
                if (ins.op == AeIrOp::IADD)      e.vexRR(0xFEu, d, s0, s1, L, 1u, 1u); // vpaddd
                else if (ins.op == AeIrOp::ISUB) e.vexRR(0xFAu, d, s0, s1, L, 1u, 1u); // vpsubd
                else                             e.vexRR(0x40u, d, s0, s1, L, 1u, 2u); // vpmulld
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::ISELECT_LT:
            case AeIrOp::ISELECT_EQ: {
                const u8 rt_v = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_v = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                const u8 s0   = loadVreg(ins.src0, kScratchA);
                const u8 s1   = loadVreg(ins.src1, kScratchC);
                if (ins.op == AeIrOp::ISELECT_LT) {
                    // vpcmpgtd mask, s1, s0  (s1 > s0 <=> s0 < s1)
                    e.vexRR(0x66u, kScratchMask, s1, s0, L, 1u, 1u);
                } else {
                    // vpcmpeqd mask, s0, s1
                    e.vexRR(0x76u, kScratchMask, s0, s1, L, 1u, 1u);
                }
                const u8 rt = loadVreg(rt_v, kScratchA);
                const u8 rf = loadVreg(rf_v, kScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitBlendvps(d, rf, rt, kScratchMask, wavefront_8wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::I32_TO_F32: {
                const u8 s0 = loadVreg(ins.src0, kScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.vexRR(0x5Bu, d, 0u, s0, L, 0u, 1u); // vcvtdq2ps
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FOR_BEGIN: {
                if (loop_depth >= kMaxLoopNesting) return 0u;
                const u32 trips  = ins.imm & 0xFFFFu;
                const u32 stride = ((ins.imm >> 16u) & 0xFFFFu) * static_cast<u32>(elem_scale);
                if (loop_depth == 0u) {
                    // mov r9, rdi (49 89 F9); mov r8d, trips (41 B8 imm32)
                    e.b1(0x49u); e.b1(0x89u); e.b1(0xF9u);
                    e.b1(0x41u); e.b1(0xB8u); e.u32le(trips);
                } else {
                    // mov r11, rdi (49 89 FB); mov r10d, trips (41 BA imm32)
                    e.b1(0x49u); e.b1(0x89u); e.b1(0xFBu);
                    e.b1(0x41u); e.b1(0xBAu); e.u32le(trips);
                }
                loop_stack[loop_depth] = LoopState{e.size(), stride};
                ++loop_depth;
                break;
            }

            case AeIrOp::FOR_END: {
                if (loop_depth == 0u) return 0u;
                --loop_depth;
                const LoopState& ls = loop_stack[loop_depth];
                if (ls.stride_bytes != 0u) {
                    // add rdi, imm32 (48 81 C7 imm32)
                    e.b1(0x48u); e.b1(0x81u); e.b1(0xC7u); e.u32le(ls.stride_bytes);
                }
                if (loop_depth == 0u) {
                    // dec r8d (41 FF C8)
                    e.b1(0x41u); e.b1(0xFFu); e.b1(0xC8u);
                } else {
                    // dec r10d (41 FF CA)
                    e.b1(0x41u); e.b1(0xFFu); e.b1(0xCAu);
                }
                // jnz rel32 (0F 85 rel32)
                e.b1(0x0Fu); e.b1(0x85u);
                const usize disp_pos = e.size();
                e.u32le(0u);
                const int64_t rel64 = static_cast<int64_t>(ls.head_pos) - static_cast<int64_t>(e.size());
                if (rel64 < std::numeric_limits<i32>::min() || rel64 > std::numeric_limits<i32>::max()) {
                    return 0u;
                }
                e.patchI32(disp_pos, static_cast<i32>(rel64));
                if (loop_depth == 0u) {
                    // mov rdi, r9 (4C 89 CF)
                    e.b1(0x4Cu); e.b1(0x89u); e.b1(0xCFu);
                } else {
                    // mov rdi, r11 (4C 89 DF)
                    e.b1(0x4Cu); e.b1(0x89u); e.b1(0xDFu);
                }
                break;
            }

            case AeIrOp::RET:
                if (loop_depth != 0u) return 0u;
                if (pc + 1u < num_insts) {
                    // jmp rel32 to epilogue label (E9 rel32)
                    e.b1(0xE9u);
                    ret_patch_offsets.push_back(e.size());
                    e.u32le(0u);
                }
                break;
        }
    }

    // Patch all non-terminal RET jumps to the function epilogue label
    const usize epilogue_pos = e.size();
    for (usize disp_pos : ret_patch_offsets) {
        const int64_t rel64 = static_cast<int64_t>(epilogue_pos) - static_cast<int64_t>(disp_pos + 4u);
        if (rel64 < std::numeric_limits<i32>::min() || rel64 > std::numeric_limits<i32>::max()) {
            return 0u;
        }
        e.patchI32(disp_pos, static_cast<i32>(rel64));
    }

    // Epilogue: restore caller MXCSR, restore stack frame, vzeroupper (if AVX2), ret
    e.emitVldmxcsr(kRegRsp, mxcsr_off);
    e.b1(0x48u); e.b1(0x89u); e.b1(0xECu); // mov rsp, rbp
    e.b1(0x5Du);                           // pop rbp
    if (wavefront_8wide) e.emitVzeroupper();
    e.emitRet();

    return e.overflow() ? 0u : e.size();
}

} // namespace ae::jit
