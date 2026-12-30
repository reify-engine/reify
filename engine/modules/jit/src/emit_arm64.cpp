// engine/modules/jit/src/emit_arm64.cpp
// Single-pass native AArch64 (ARM64) machine-code emitter for Reify-IR v1.
// Pure C++ buffer emission: builds & unit-tests valid A64 instruction words on ALL hosts.
//
// AAPCS64 ABI:
//   void fn(void* x0_state, const f32* x1_consts, f32* x2_slack, const JitSpecialConsts* x3_sp)
//
// Caller-saved SIMD registers (ZERO callee-saved v8..v15 touched!):
//   v0..v7    : pinned virtual regs 0..7
//   v16..v24  : pinned virtual regs 8..16  (17 pinned regs total; 17..31 spill to 16B stack frame)
//   v25       : scratch A
//   v26       : scratch B / compare mask
//   v27       : scratch C
//   v28       : constant +0.0f      ([x3 + 0])
//   v29       : constant 0x7FFFFFFF ([x3 + 32])
//   v30       : constant 0x80000000 ([x3 + 64])
//   v31       : constant 0x7FC00000 ([x3 + 96])
//
// Caller-saved GPRs:
//   x0  = state ptr
//   x1  = consts ptr
//   x2  = slack ptr
//   x3  = specials ptr
//   x9/x10  = depth-0 loop counter (w9) / saved x0
//   x11/x12 = depth-1 loop counter (w11) / saved x0
//   x13     = scratch address / immediate temp
//   x15     = saved caller FPCR

#include "ae/jit/emit_arm64.hpp"

#include <cstdint>
#include <vector>

namespace ae::jit {

namespace {

constexpr u8 kX0   = 0u;
constexpr u8 kX1   = 1u;
constexpr u8 kX2   = 2u;
constexpr u8 kX3   = 3u;
constexpr u8 kX9   = 9u;
constexpr u8 kX10  = 10u;
constexpr u8 kX11  = 11u;
constexpr u8 kX12  = 12u;
constexpr u8 kX13  = 13u;
constexpr u8 kX15  = 15u;
constexpr u8 kSp   = 31u;

constexpr u8 kNumArmPinned = 17u; // vregs 0..7 -> v0..v7, vregs 8..16 -> v16..v24
constexpr u8 kVScratchA    = 25u;
constexpr u8 kVScratchMask = 26u;
constexpr u8 kVScratchC    = 27u;
constexpr u8 kVConstZero   = 28u;
constexpr u8 kVConstAbs    = 29u;
constexpr u8 kVConstSign   = 30u;
constexpr u8 kVConstQNaN   = 31u;

constexpr u8 mapPinnedArmVreg(u8 vreg) noexcept {
    return (vreg < 8u) ? vreg : static_cast<u8>(16u + (vreg - 8u));
}

class Arm64Emitter {
public:
    Arm64Emitter(u8* buf, usize cap) noexcept : buf_(buf), cap_(cap) {}

    [[nodiscard]] usize byteSize() const noexcept { return pos_; }
    [[nodiscard]] usize wordIndex() const noexcept { return pos_ >> 2u; }
    [[nodiscard]] bool  overflow() const noexcept { return overflow_; }

    void w32(u32 insn) noexcept {
        if (pos_ + 4u <= cap_) {
            buf_[pos_++] = static_cast<u8>(insn & 0xFFu);
            buf_[pos_++] = static_cast<u8>((insn >> 8u) & 0xFFu);
            buf_[pos_++] = static_cast<u8>((insn >> 16u) & 0xFFu);
            buf_[pos_++] = static_cast<u8>((insn >> 24u) & 0xFFu);
        } else {
            overflow_ = true;
        }
    }

    void patchW32(usize word_idx, u32 insn) noexcept {
        const usize byte_off = word_idx << 2u;
        if (byte_off + 4u <= cap_) {
            buf_[byte_off + 0u] = static_cast<u8>(insn & 0xFFu);
            buf_[byte_off + 1u] = static_cast<u8>((insn >> 8u) & 0xFFu);
            buf_[byte_off + 2u] = static_cast<u8>((insn >> 16u) & 0xFFu);
            buf_[byte_off + 3u] = static_cast<u8>((insn >> 24u) & 0xFFu);
        } else {
            overflow_ = true;
        }
    }

    // FPCR save/clear/restore (IEEE-754 Law #4)
    void emitMrsFpcr(u8 xt) noexcept  { w32(0xD53B4400u | (xt & 31u)); }
    void emitMsrFpcr(u8 xt) noexcept  { w32(0xD51B4400u | (xt & 31u)); }
    void emitMsrFpcrZero() noexcept   { w32(0xD51B441Fu); } // msr fpcr, xzr

    void emitRet() noexcept           { w32(0xD65F03C0u); }

    // GPR ops
    void emitMovX(u8 xd, u8 xm) noexcept {
        w32(0xAA0003E0u | ((static_cast<u32>(xm) & 31u) << 16u) | (xd & 31u));
    }

    void emitMovImm32(u8 wd, u32 imm) noexcept {
        const u32 lo = imm & 0xFFFFu;
        const u32 hi = (imm >> 16u) & 0xFFFFu;
        w32(0x52800000u | (lo << 5u) | (wd & 31u)); // movz wd, #lo
        if (hi != 0u) {
            w32(0x72A00000u | (hi << 5u) | (wd & 31u)); // movk wd, #hi, lsl #16
        }
    }

    void emitSubSp(u32 imm12) noexcept {
        w32(0xD10003FFu | ((imm12 & 0xFFFu) << 10u));
    }

    void emitAddSp(u32 imm12) noexcept {
        w32(0x910003FFu | ((imm12 & 0xFFFu) << 10u));
    }

    void emitAddXImm(u8 xd, u8 xn, u32 imm) noexcept {
        if (imm == 0u) {
            if (xd != xn) emitMovX(xd, xn);
            return;
        }
        if (imm <= 4095u) {
            w32(0x91000000u | ((imm & 0xFFFu) << 10u) | ((static_cast<u32>(xn) & 31u) << 5u) | (xd & 31u));
        } else {
            emitMovImm32(kX13, imm);
            // add xd, xn, x13
            w32(0x8B000000u | (static_cast<u32>(kX13) << 16u) | ((static_cast<u32>(xn) & 31u) << 5u) | (xd & 31u));
        }
    }

    void emitSubWImm1(u8 wd, u8 wn) noexcept {
        w32(0x51000400u | ((static_cast<u32>(wn) & 31u) << 5u) | (wd & 31u)); // sub wd, wn, #1
    }

    void emitB(int64_t rel_words) noexcept {
        constexpr int64_t kImm26Min = -(1LL << 25);
        constexpr int64_t kImm26Max =  (1LL << 25) - 1LL;
        if (rel_words < kImm26Min || rel_words > kImm26Max) {
            overflow_ = true;
            return;
        }
        const u32 imm26 = static_cast<u32>(rel_words) & 0x03FFFFFFu;
        w32(0x14000000u | imm26);
    }

    void emitCbnzW(u8 wn, int64_t rel_words) noexcept {
        constexpr int64_t kImm19Min = -(1LL << 18);
        constexpr int64_t kImm19Max =  (1LL << 18) - 1LL;
        if (rel_words >= kImm19Min && rel_words <= kImm19Max) {
            const u32 imm19 = static_cast<u32>(rel_words) & 0x7FFFFu;
            w32(0x35000000u | (imm19 << 5u) | (wn & 31u));
            return;
        }
        // Long-range fallback: CBZ Wn, +2_words; B (rel_words - 1) (±128 MiB range)
        w32(0x34000000u | (2u << 5u) | (wn & 31u));
        emitB(rel_words - 1);
    }

    // Load/Store scalar sT (4B) or vector qT (16B) at [base + byte_off]
    void emitLoadVec(u8 vt, u8 base, u32 byte_off, bool wide) noexcept {
        if (wide) {
            if ((byte_off & 15u) == 0u && (byte_off >> 4u) <= 4095u) {
                const u32 imm12 = byte_off >> 4u;
                w32(0x3DC00000u | (imm12 << 10u) | ((static_cast<u32>(base) & 31u) << 5u) | (vt & 31u));
            } else {
                emitAddXImm(kX13, base, byte_off);
                w32(0x3DC00000u | (static_cast<u32>(kX13) << 5u) | (vt & 31u));
            }
        } else {
            if ((byte_off & 3u) == 0u && (byte_off >> 2u) <= 4095u) {
                const u32 imm12 = byte_off >> 2u;
                w32(0xBD400000u | (imm12 << 10u) | ((static_cast<u32>(base) & 31u) << 5u) | (vt & 31u));
            } else {
                emitAddXImm(kX13, base, byte_off);
                w32(0xBD400000u | (static_cast<u32>(kX13) << 5u) | (vt & 31u));
            }
        }
    }

    void emitStoreVec(u8 vt, u8 base, u32 byte_off, bool wide) noexcept {
        if (wide) {
            if ((byte_off & 15u) == 0u && (byte_off >> 4u) <= 4095u) {
                const u32 imm12 = byte_off >> 4u;
                w32(0x3D800000u | (imm12 << 10u) | ((static_cast<u32>(base) & 31u) << 5u) | (vt & 31u));
            } else {
                emitAddXImm(kX13, base, byte_off);
                w32(0x3D800000u | (static_cast<u32>(kX13) << 5u) | (vt & 31u));
            }
        } else {
            if ((byte_off & 3u) == 0u && (byte_off >> 2u) <= 4095u) {
                const u32 imm12 = byte_off >> 2u;
                w32(0xBD000000u | (imm12 << 10u) | ((static_cast<u32>(base) & 31u) << 5u) | (vt & 31u));
            } else {
                emitAddXImm(kX13, base, byte_off);
                w32(0xBD000000u | (static_cast<u32>(kX13) << 5u) | (vt & 31u));
            }
        }
    }

    // dup vD.4s, vN.s[0]
    void emitDup4S(u8 vd, u8 vn) noexcept {
        w32(0x4E040400u | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    // FP arithmetic (Scalar S or 4-Wide NEON 4S; ZERO FMA!)
    void emitFadd(u8 vd, u8 vn, u8 vm, bool wide) noexcept {
        const u32 base = wide ? 0x4E20D400u : 0x1E202800u;
        w32(base | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitFsub(u8 vd, u8 vn, u8 vm, bool wide) noexcept {
        const u32 base = wide ? 0x4EA0D400u : 0x1E203800u;
        w32(base | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitFmul(u8 vd, u8 vn, u8 vm, bool wide) noexcept {
        const u32 base = wide ? 0x6E20DC00u : 0x1E200800u;
        w32(base | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitFdiv(u8 vd, u8 vn, u8 vm, bool wide) noexcept {
        const u32 base = wide ? 0x6E20FC00u : 0x1E201800u;
        w32(base | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitFsqrt(u8 vd, u8 vn, bool wide) noexcept {
        const u32 base = wide ? 0x6EA1F800u : 0x1E21C000u;
        w32(base | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    // Bitwise NEON 16B ops (identical bit behavior for scalar lane 0 and 4S vector)
    void emitAnd16B(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x4E201C00u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitEor16B(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x6E201C00u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitMov16B(u8 vd, u8 vn) noexcept {
        if (vd == vn) return;
        w32(0x4EA01C00u | ((static_cast<u32>(vn) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    void emitNot16B(u8 vd, u8 vn) noexcept {
        w32(0x6E205800u | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    // Ordered FP compare (4S vector; lane 0 matches scalar IEEE-754 ordered compare)
    // fcmgt vD.4s, vN.4s, vM.4s  (vN > vM) -> for a < b, emitFcmgt4S(mask, b, a)
    void emitFcmgt4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x6EA0E400u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    // fcmeq vD.4s, vN.4s, vM.4s  (vN == vM)
    void emitFcmeq4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x4E20E400u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    // bsl vD.16b, vN.16b, vM.16b  (vD = (vD & vN) | (~vD & vM))
    void emitBsl16B(u8 vd_mask, u8 v_true, u8 v_false) noexcept {
        w32(0x6E601C00u | ((static_cast<u32>(v_false) & 31u) << 16u) |
            ((static_cast<u32>(v_true) & 31u) << 5u) | (vd_mask & 31u));
    }

    // Integer 4S NEON ops (wrapping 32-bit two's complement)
    void emitAdd4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x4EA08400u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }
    void emitSub4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x6EA08400u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }
    void emitMul4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x4EA09C00u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }
    void emitCmgt4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x4EA03400u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }
    void emitCmeq4S(u8 vd, u8 vn, u8 vm) noexcept {
        w32(0x6EA08C00u | ((static_cast<u32>(vm) & 31u) << 16u) | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }
    void emitScvtf4S(u8 vd, u8 vn) noexcept {
        w32(0x4E21D800u | ((static_cast<u32>(vn) & 31u) << 5u) | (vd & 31u));
    }

    // Canonicalize any NaN lane to positive qNaN 0x7FC00000 (cross-ISA parity with x86_64 & interpreter).
    void emitCanonNaN(u8 vd, u8 src) noexcept {
        emitFcmeq4S(kVScratchMask, src, src);          // all-1s if ordered (not NaN), all-0s if NaN
        emitBsl16B(kVScratchMask, src, kVConstQNaN);   // ordered ? src : 0x7FC00000
        emitMov16B(vd, kVScratchMask);
    }

    // CANON_FP: -0.0 -> +0.0, NaN -> 0x7FC00000 (uses kVScratchMask & kVScratchC)
    void emitCanonFp(u8 vd, u8 src) noexcept {
        // Step 1: mask = (src == 0.0); kVScratchC = bsl(mask, +0.0, src)
        emitFcmeq4S(kVScratchMask, src, kVConstZero);
        emitBsl16B(kVScratchMask, kVConstZero, src);
        emitMov16B(kVScratchC, kVScratchMask);
        // Step 2: mask = !(kVScratchC == kVScratchC) (true iff NaN)
        emitFcmeq4S(kVScratchMask, kVScratchC, kVScratchC);
        emitNot16B(kVScratchMask, kVScratchMask);
        emitBsl16B(kVScratchMask, kVConstQNaN, kVScratchC);
        emitMov16B(vd, kVScratchMask);
    }

private:
    u8*   buf_      = nullptr;
    usize cap_      = 0u;
    usize pos_      = 0u;
    bool  overflow_ = false;
};

} // namespace

usize estimateArm64CodeBytes(const AeIrProgram& prog) noexcept {
    return 128u + prog.code.size() * 64u;
}

usize emitArm64(const AeIrProgram& prog, u8* out_buf, usize out_cap, bool wavefront_4wide) noexcept {
    if (!out_buf || out_cap < 16u || prog.code.empty()) return 0u;

    const u32 elem_scale = wavefront_4wide ? 4u : 1u;

    bool needs_spill = false;
    for (const AeIrInst& ins : prog.code) {
        if (ins.dst >= kNumArmPinned || ins.src0 >= kNumArmPinned || ins.src1 >= kNumArmPinned) {
            needs_spill = true;
            break;
        }
        if (ins.op == AeIrOp::FSELECT_LT || ins.op == AeIrOp::FSELECT_EQ ||
            ins.op == AeIrOp::ISELECT_LT || ins.op == AeIrOp::ISELECT_EQ) {
            const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
            const u8 rf = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
            if (rt >= kNumArmPinned || rf >= kNumArmPinned) {
                needs_spill = true;
                break;
            }
        }
    }

    // 15 spill slots (vregs 17..31) * 16 bytes = 240 bytes -> round up to 256 (16B aligned)
    const u32 frame_bytes = needs_spill ? 256u : 0u;

    Arm64Emitter e(out_buf, out_cap);

    // Prologue: save FPCR in x15, force FPCR = 0x0 (RN-even, FZ=0, DN=0)
    e.emitMrsFpcr(kX15);
    e.emitMsrFpcrZero();
    if (needs_spill) {
        e.emitSubSp(frame_bytes);
    }

    // Load 4 special constants from x3 (16B Q-loads work for both scalar lane 0 and 4-wide NEON)
    e.emitLoadVec(kVConstZero, kX3,  0u, true);
    e.emitLoadVec(kVConstAbs,  kX3, 32u, true);
    e.emitLoadVec(kVConstSign, kX3, 64u, true);
    e.emitLoadVec(kVConstQNaN, kX3, 96u, true);

    auto spillOff = [](u8 vreg) noexcept -> u32 {
        return static_cast<u32>(vreg - kNumArmPinned) * 16u;
    };
    auto loadVreg = [&](u8 vreg, u8 scratch) noexcept -> u8 {
        if (vreg < kNumArmPinned) return mapPinnedArmVreg(vreg);
        e.emitLoadVec(scratch, kSp, spillOff(vreg), wavefront_4wide);
        return scratch;
    };
    auto dstPhys = [](u8 vreg) noexcept -> u8 {
        return (vreg < kNumArmPinned) ? mapPinnedArmVreg(vreg) : kVScratchA;
    };
    auto commitVreg = [&](u8 vreg, u8 phys) noexcept {
        if (vreg >= kNumArmPinned) {
            e.emitStoreVec(phys, kSp, spillOff(vreg), wavefront_4wide);
        }
    };

    struct LoopState {
        usize head_word    = 0u;
        u32   stride_bytes = 0u;
    };
    LoopState loop_stack[kMaxLoopNesting]{};
    u32 loop_depth = 0u;
    std::vector<usize> ret_patch_words;

    const usize num_insts = prog.code.size();
    for (usize pc = 0u; pc < num_insts; ++pc) {
        const AeIrInst& ins = prog.code[pc];
        switch (ins.op) {
            case AeIrOp::NOP:
                break;

            case AeIrOp::CONST_F32:
            case AeIrOp::CONST_I32: {
                const u8 d = dstPhys(ins.dst);
                e.emitLoadVec(d, kX1, ins.imm * 4u, false);
                if (wavefront_4wide) {
                    e.emitDup4S(d, d);
                }
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::LOAD_STATE:
            case AeIrOp::LOAD_STATE_I32: {
                const u8 d = dstPhys(ins.dst);
                e.emitLoadVec(d, kX0, ins.imm * elem_scale, wavefront_4wide);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::STORE_STATE:
            case AeIrOp::STORE_STATE_I32: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                e.emitStoreVec(s0, kX0, ins.imm * elem_scale, wavefront_4wide);
                break;
            }

            case AeIrOp::FADD:
            case AeIrOp::FSUB:
            case AeIrOp::FMUL:
            case AeIrOp::FDIV: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 s1 = loadVreg(ins.src1, kVScratchC);
                const u8 d  = dstPhys(ins.dst);
                if (ins.op == AeIrOp::FADD)      e.emitFadd(d, s0, s1, wavefront_4wide);
                else if (ins.op == AeIrOp::FSUB) e.emitFsub(d, s0, s1, wavefront_4wide);
                else if (ins.op == AeIrOp::FMUL) e.emitFmul(d, s0, s1, wavefront_4wide);
                else                             e.emitFdiv(d, s0, s1, wavefront_4wide);
                e.emitCanonNaN(d, d);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FSQRT: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.emitFsqrt(d, s0, wavefront_4wide);
                e.emitCanonFp(d, d);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FABS: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.emitAnd16B(d, s0, kVConstAbs);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FNEG: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.emitEor16B(d, s0, kVConstSign);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FMIN: {
                // Exact cross-ISA: (a < b) ? a : b  (NEVER uses fmin/fminnm!), NaN canonicalized to 0x7FC00000
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 s1 = loadVreg(ins.src1, kVScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitFcmgt4S(kVScratchMask, s1, s0); // s1 > s0 <=> s0 < s1
                e.emitBsl16B(kVScratchMask, s0, s1);
                e.emitMov16B(d, kVScratchMask);
                e.emitCanonNaN(d, d);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FMAX: {
                // Exact cross-ISA: (b < a) ? a : b  (NEVER uses fmax/fmaxnm!), NaN canonicalized to 0x7FC00000
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 s1 = loadVreg(ins.src1, kVScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitFcmgt4S(kVScratchMask, s0, s1); // s0 > s1 <=> s1 < s0
                e.emitBsl16B(kVScratchMask, s0, s1);
                e.emitMov16B(d, kVScratchMask);
                e.emitCanonNaN(d, d);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FSELECT_LT:
            case AeIrOp::FSELECT_EQ: {
                const u8 rt_v = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_v = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                const u8 s0   = loadVreg(ins.src0, kVScratchA);
                const u8 s1   = loadVreg(ins.src1, kVScratchC);
                if (ins.op == AeIrOp::FSELECT_LT) e.emitFcmgt4S(kVScratchMask, s1, s0);
                else                              e.emitFcmeq4S(kVScratchMask, s0, s1);
                const u8 rt = loadVreg(rt_v, kVScratchA);
                const u8 rf = loadVreg(rf_v, kVScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitBsl16B(kVScratchMask, rt, rf);
                e.emitMov16B(d, kVScratchMask);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::CANON_FP: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.emitCanonFp(d, s0);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::SLACK_LT: {
                // d = |src0 - src1|; slack[slot] = (d < cur) ? d : cur
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 s1 = loadVreg(ins.src1, kVScratchC);
                e.emitFsub(kVScratchA, s0, s1, wavefront_4wide);
                e.emitAnd16B(kVScratchA, kVScratchA, kVConstAbs);
                const u32 disp = ins.imm * (wavefront_4wide ? 16u : 4u);
                e.emitLoadVec(kVScratchC, kX2, disp, wavefront_4wide);
                e.emitFcmgt4S(kVScratchMask, kVScratchC, kVScratchA); // cur > diff <=> diff < cur
                e.emitBsl16B(kVScratchMask, kVScratchA, kVScratchC);
                e.emitStoreVec(kVScratchMask, kX2, disp, wavefront_4wide);
                break;
            }

            case AeIrOp::IADD:
            case AeIrOp::ISUB:
            case AeIrOp::IMUL: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 s1 = loadVreg(ins.src1, kVScratchC);
                const u8 d  = dstPhys(ins.dst);
                if (ins.op == AeIrOp::IADD)      e.emitAdd4S(d, s0, s1);
                else if (ins.op == AeIrOp::ISUB) e.emitSub4S(d, s0, s1);
                else                             e.emitMul4S(d, s0, s1);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::ISELECT_LT:
            case AeIrOp::ISELECT_EQ: {
                const u8 rt_v = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf_v = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                const u8 s0   = loadVreg(ins.src0, kVScratchA);
                const u8 s1   = loadVreg(ins.src1, kVScratchC);
                if (ins.op == AeIrOp::ISELECT_LT) e.emitCmgt4S(kVScratchMask, s1, s0);
                else                              e.emitCmeq4S(kVScratchMask, s0, s1);
                const u8 rt = loadVreg(rt_v, kVScratchA);
                const u8 rf = loadVreg(rf_v, kVScratchC);
                const u8 d  = dstPhys(ins.dst);
                e.emitBsl16B(kVScratchMask, rt, rf);
                e.emitMov16B(d, kVScratchMask);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::I32_TO_F32: {
                const u8 s0 = loadVreg(ins.src0, kVScratchA);
                const u8 d  = dstPhys(ins.dst);
                e.emitScvtf4S(d, s0);
                commitVreg(ins.dst, d);
                break;
            }

            case AeIrOp::FOR_BEGIN: {
                if (loop_depth >= kMaxLoopNesting) return 0u;
                const u32 trips  = ins.imm & 0xFFFFu;
                const u32 stride = ((ins.imm >> 16u) & 0xFFFFu) * elem_scale;
                if (loop_depth == 0u) {
                    e.emitMovX(kX10, kX0);
                    e.emitMovImm32(kX9, trips);
                } else {
                    e.emitMovX(kX12, kX0);
                    e.emitMovImm32(kX11, trips);
                }
                loop_stack[loop_depth] = LoopState{e.wordIndex(), stride};
                ++loop_depth;
                break;
            }

            case AeIrOp::FOR_END: {
                if (loop_depth == 0u) return 0u;
                --loop_depth;
                const LoopState& ls = loop_stack[loop_depth];
                if (ls.stride_bytes != 0u) {
                    e.emitAddXImm(kX0, kX0, ls.stride_bytes);
                }
                const u8 ctr = (loop_depth == 0u) ? kX9 : kX11;
                e.emitSubWImm1(ctr, ctr);
                const int64_t rel = static_cast<int64_t>(ls.head_word) - static_cast<int64_t>(e.wordIndex());
                e.emitCbnzW(ctr, rel);
                e.emitMovX(kX0, (loop_depth == 0u) ? kX10 : kX12);
                break;
            }

            case AeIrOp::RET:
                if (loop_depth != 0u) return 0u;
                if (pc + 1u < num_insts) {
                    ret_patch_words.push_back(e.wordIndex());
                    e.w32(0x14000000u); // B rel26 placeholder, patched to epilogue
                }
                break;
        }
    }

    const usize epilogue_word = e.wordIndex();
    constexpr int64_t kImm26Min = -(1LL << 25);
    constexpr int64_t kImm26Max =  (1LL << 25) - 1LL;
    for (usize patch_w : ret_patch_words) {
        const int64_t rel = static_cast<int64_t>(epilogue_word) - static_cast<int64_t>(patch_w);
        if (rel < kImm26Min || rel > kImm26Max) return 0u;
        const u32 imm26 = static_cast<u32>(rel) & 0x03FFFFFFu;
        e.patchW32(patch_w, 0x14000000u | imm26);
    }

    if (needs_spill) {
        e.emitAddSp(frame_bytes);
    }
    e.emitMsrFpcr(kX15);
    e.emitRet();

    return e.overflow() ? 0u : e.byteSize();
}

} // namespace ae::jit
