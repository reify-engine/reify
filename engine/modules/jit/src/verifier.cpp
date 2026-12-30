// engine/modules/jit/src/verifier.cpp
// Single-pass O(N) static verifier, IEEE-754 sqrt helper, and LE binary codec for Reify-IR v1.

#include "ae/jit/reify_ir.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace ae::jit {

const char* verifyErrorName(VerifyError err) noexcept {
    switch (err) {
        case VerifyError::Ok:                     return "OK";
        case VerifyError::EmptyProgram:           return "EMPTY_PROGRAM";
        case VerifyError::InvalidOpcode:          return "INVALID_OPCODE";
        case VerifyError::ConstPoolOverflow:      return "CONST_POOL_OVERFLOW";
        case VerifyError::ConstIndexOutOfBounds:  return "CONST_INDEX_OUT_OF_BOUNDS";
        case VerifyError::InvalidStateSize:       return "INVALID_STATE_SIZE";
        case VerifyError::InvalidSlackSlots:      return "INVALID_SLACK_SLOTS";
        case VerifyError::RegisterOutOfRange:     return "REGISTER_OUT_OF_RANGE";
        case VerifyError::UndefinedRegister:      return "UNDEFINED_REGISTER";
        case VerifyError::RegisterTypeMismatch:   return "REGISTER_TYPE_MISMATCH";
        case VerifyError::UnalignedStateOffset:   return "UNALIGNED_STATE_OFFSET";
        case VerifyError::StateOffsetOutOfBounds: return "STATE_OFFSET_OUT_OF_BOUNDS";
        case VerifyError::UnalignedLoopStride:    return "UNALIGNED_LOOP_STRIDE";
        case VerifyError::InvalidLoopTripCount:   return "INVALID_LOOP_TRIP_COUNT";
        case VerifyError::LoopNestingExceeded:    return "LOOP_NESTING_EXCEEDED";
        case VerifyError::UnmatchedLoopEnd:       return "UNMATCHED_LOOP_END";
        case VerifyError::UnclosedLoop:           return "UNCLOSED_LOOP";
        case VerifyError::LoopTypeDivergence:     return "LOOP_TYPE_DIVERGENCE";
        case VerifyError::SlackSlotOutOfBounds:   return "SLACK_SLOT_OUT_OF_BOUNDS";
        case VerifyError::WcetExceeded:           return "WCET_EXCEEDED";
        case VerifyError::MissingRet:             return "MISSING_RET";
    }
    return "UNKNOWN_ERROR";
}

f32 detSqrtIeeeF32Generic(f32 x) noexcept {
    const u32 bits = std::bit_cast<u32>(x);
    const u32 abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits == 0u) {
        return 0.0f; // canonicalizeF32(+-0.0f) == +0.0f
    }
    if (abs_bits > 0x7F800000u || (bits & 0x80000000u) != 0u) {
        return std::bit_cast<f32>(kCanonicalQNaNBits);
    }
    if (bits == 0x7F800000u) {
        return x; // +Inf
    }

    i32 exp = static_cast<i32>((bits >> 23u) & 0xFFu) - 127;
    u64 sig = static_cast<u64>(bits & 0x007FFFFFu);
    if ((bits >> 23u) == 0u) {
        exp = -126;
        while ((sig & (1ULL << 23u)) == 0u) {
            sig <<= 1u;
            --exp;
        }
    } else {
        sig |= (1ULL << 23u);
    }
    if ((exp & 1) != 0) {
        sig <<= 1u;
        --exp;
    }

    // Exact 25-bit integer sqrt of rad = sig * 2^25 gives 24-bit significand + exact halfway bit.
    // Because rad is even while any odd square is odd, exact halfway ties cannot occur, so
    // rounding up iff bit 0 is set matches IEEE-754 FE_TONEAREST to 0 ULP for all binary32 inputs.
    u64 rem = sig << 25u;
    u64 q = 0u;
    for (int shift = 24; shift >= 0; --shift) {
        const u64 cand = ((q << 1u) + (1ULL << shift)) << shift;
        if (rem >= cand) {
            rem -= cand;
            q |= (1ULL << shift);
        }
    }
    const u32 mant = static_cast<u32>((q >> 1u) + (q & 1u));
    const u32 out_biased_exp = static_cast<u32>((exp >> 1) + 127);
    const u32 out_bits = (out_biased_exp << 23u) | (mant & 0x007FFFFFu);
    return canonicalizeF32(std::bit_cast<f32>(out_bits));
}

f32 detSqrtIeeeF32(f32 x) noexcept {
    f32 out = 0.0f;
#if defined(__x86_64__) || defined(_M_X64)
    asm("vsqrtss %1, %1, %0" : "=x"(out) : "x"(x));
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm("fsqrt %s0, %s1" : "=w"(out) : "w"(x));
#else
    return detSqrtIeeeF32Generic(x);
#endif
    return canonicalizeF32(out);
}

namespace {

inline void markPageBit(u64& mask64, std::array<u64, kPageMaskWords>& mask_ext, u64 byte_off) noexcept {
    const u64 pg = byte_off >> ae::core::kCowPageShift;
    if (pg < 64u) {
        mask64 |= (1ULL << pg);
    }
    if (pg < static_cast<u64>(kPageMaskWords) * 64u) {
        mask_ext[static_cast<usize>(pg >> 6u)] |= (1ULL << (pg & 63u));
    }
}

struct VerifierLoopFrame {
    u32 trips               = 1u;
    u32 stride_bytes        = 0u;
    u32 entry_defined_mask  = 0u;
    u32 entry_i32_mask      = 0u;
    u32 written_mask        = 0u;
    u32 read_before_write   = 0u;
};

void markLoopPages(u64& mask64,
                   std::array<u64, kPageMaskWords>& mask_ext,
                   u32 base_imm,
                   const VerifierLoopFrame* stack,
                   u32 depth) noexcept {
    if (depth == 0u) {
        markPageBit(mask64, mask_ext, base_imm);
        return;
    }

    auto mark_range = [&](u64 start_byte, u64 end_byte) noexcept {
        const u64 p0 = start_byte >> ae::core::kCowPageShift;
        const u64 p1 = end_byte >> ae::core::kCowPageShift;
        const u64 cap = static_cast<u64>(kPageMaskWords) * 64u;
        if (p0 >= cap) return;
        const u64 hi = (p1 < cap) ? p1 : (cap - 1u);
        for (u64 p = p0; p <= hi; ++p) {
            if (p < 64u) mask64 |= (1ULL << p);
            mask_ext[static_cast<usize>(p >> 6u)] |= (1ULL << (p & 63u));
        }
    };

    if (depth == 1u) {
        const u64 t0 = stack[0].trips;
        const u64 s0 = stack[0].stride_bytes;
        if (s0 == 0u || t0 <= 1u) {
            markPageBit(mask64, mask_ext, base_imm);
        } else if (s0 <= ae::core::kCowPageBytes) {
            mark_range(base_imm, static_cast<u64>(base_imm) + (t0 - 1u) * s0);
        } else {
            const u64 max_tracked = static_cast<u64>(kPageMaskWords) * 64u * ae::core::kCowPageBytes;
            for (u64 i = 0u; i < t0; ++i) {
                const u64 off = static_cast<u64>(base_imm) + i * s0;
                if (off >= max_tracked) break;
                markPageBit(mask64, mask_ext, off);
            }
        }
        return;
    }

    // depth == 2
    const u64 t0 = stack[0].trips;
    const u64 s0 = stack[0].stride_bytes;
    const u64 t1 = stack[1].trips;
    const u64 s1 = stack[1].stride_bytes;
    const u64 max_tracked = static_cast<u64>(kPageMaskWords) * 64u * ae::core::kCowPageBytes;

    if (s0 <= ae::core::kCowPageBytes && s1 <= ae::core::kCowPageBytes) {
        const u64 end_off = static_cast<u64>(base_imm) + (t0 - 1u) * s0 + (t1 - 1u) * s1;
        mark_range(base_imm, end_off);
        return;
    }

    for (u64 i = 0u; i < t0; ++i) {
        const u64 outer_off = static_cast<u64>(base_imm) + i * s0;
        if (outer_off >= max_tracked) break;
        if (s1 == 0u || t1 <= 1u) {
            markPageBit(mask64, mask_ext, outer_off);
        } else if (s1 <= ae::core::kCowPageBytes) {
            mark_range(outer_off, outer_off + (t1 - 1u) * s1);
        } else {
            for (u64 j = 0u; j < t1; ++j) {
                const u64 off = outer_off + j * s1;
                if (off >= max_tracked) break;
                markPageBit(mask64, mask_ext, off);
            }
        }
    }
}

inline void writeU32Le(std::vector<u8>& out, u32 v) {
    out.push_back(static_cast<u8>(v & 0xFFu));
    out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

inline void writeU16Le(std::vector<u8>& out, u16 v) {
    out.push_back(static_cast<u8>(v & 0xFFu));
    out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
}

inline bool readU32Le(const u8* data, usize size, usize& pos, u32& out) noexcept {
    if (pos + 4u > size) return false;
    out = static_cast<u32>(data[pos]) |
          (static_cast<u32>(data[pos + 1u]) << 8u) |
          (static_cast<u32>(data[pos + 2u]) << 16u) |
          (static_cast<u32>(data[pos + 3u]) << 24u);
    pos += 4u;
    return true;
}

inline bool readU16Le(const u8* data, usize size, usize& pos, u16& out) noexcept {
    if (pos + 2u > size) return false;
    out = static_cast<u16>(static_cast<u16>(data[pos]) | (static_cast<u16>(data[pos + 1u]) << 8u));
    pos += 2u;
    return true;
}

} // namespace

VerifyProof verifyProgram(const AeIrProgram& prog, const VerifyOptions& opts) noexcept {
    VerifyProof p{};
    auto fail = [&](VerifyError err, u32 pc, const char* detail) noexcept -> VerifyProof {
        p.error        = err;
        p.error_pc     = pc;
        p.error_detail = detail;
        return p;
    };

    if (prog.code.empty()) {
        return fail(VerifyError::EmptyProgram, 0u, "Program instruction stream is empty");
    }
    if (prog.consts.size() > kMaxConstPoolEntries) {
        return fail(VerifyError::ConstPoolOverflow, 0u, "Constant pool exceeds kMaxConstPoolEntries");
    }
    if (prog.state_bytes > kMaxStateBytes || (prog.state_bytes & 3u) != 0u) {
        return fail(VerifyError::InvalidStateSize, 0u, "state_bytes must be 4-byte aligned and <= 64 MiB");
    }
    if (prog.slack_slots > kMaxSlackSlots) {
        return fail(VerifyError::InvalidSlackSlots, 0u, "slack_slots exceeds kMaxSlackSlots");
    }

    const u32 allowed_nesting = std::min(opts.max_nesting, kMaxLoopNesting);
    const u32 allowed_trips   = std::min(opts.max_trips, kMaxLoopTripCount);

    VerifierLoopFrame loop_stack[kMaxLoopNesting]{};
    u64 ops_stack[kMaxLoopNesting + 1u]{};
    u32 depth        = 0u;
    u32 defined_mask = 0u;
    u32 i32_mask     = 0u; // bit r == 1 means reg r holds i32; 0 means f32
    u32 max_reg      = 0u;
    u32 max_nest     = 0u;
    bool saw_ret     = false;

    auto note_reg = [&](u8 r) noexcept {
        if (static_cast<u32>(r) + 1u > max_reg) max_reg = static_cast<u32>(r) + 1u;
    };

    auto check_dst = [&](u8 r, u32 pc) noexcept -> VerifyError {
        if (r >= kMaxVirtualRegs) {
            p.error_pc = pc;
            return VerifyError::RegisterOutOfRange;
        }
        note_reg(r);
        return VerifyError::Ok;
    };

    auto check_src = [&](u8 r, bool expect_i32, u32 pc) noexcept -> VerifyError {
        if (r >= kMaxVirtualRegs) {
            p.error_pc = pc;
            return VerifyError::RegisterOutOfRange;
        }
        if ((defined_mask & (1u << r)) == 0u) {
            p.error_pc = pc;
            return VerifyError::UndefinedRegister;
        }
        const bool actual_i32 = ((i32_mask & (1u << r)) != 0u);
        if (actual_i32 != expect_i32) {
            p.error_pc = pc;
            return VerifyError::RegisterTypeMismatch;
        }
        for (u32 d = 0u; d < depth; ++d) {
            if ((loop_stack[d].written_mask & (1u << r)) == 0u) {
                loop_stack[d].read_before_write |= (1u << r);
            }
        }
        note_reg(r);
        return VerifyError::Ok;
    };

    auto define_reg = [&](u8 r, bool is_i32) noexcept {
        defined_mask |= (1u << r);
        if (is_i32) i32_mask |= (1u << r);
        else        i32_mask &= ~(1u << r);
        for (u32 d = 0u; d < depth; ++d) {
            loop_stack[d].written_mask |= (1u << r);
        }
    };

    auto check_state_access = [&](u32 imm, u32 pc, bool is_write) noexcept -> VerifyError {
        if ((imm & 3u) != 0u) {
            p.error_pc = pc;
            return VerifyError::UnalignedStateOffset;
        }
        u64 max_span = 0u;
        for (u32 d = 0u; d < depth; ++d) {
            max_span += static_cast<u64>(loop_stack[d].trips - 1u) *
                        static_cast<u64>(loop_stack[d].stride_bytes);
        }
        const u64 max_end = static_cast<u64>(imm) + max_span + 4u;
        if (max_end > static_cast<u64>(prog.state_bytes)) {
            p.error_pc = pc;
            return VerifyError::StateOffsetOutOfBounds;
        }
        if (is_write) {
            markLoopPages(p.write_page_mask, p.write_page_mask_ext, imm, loop_stack, depth);
        } else {
            markLoopPages(p.read_page_mask, p.read_page_mask_ext, imm, loop_stack, depth);
        }
        return VerifyError::Ok;
    };

    const u32 n = static_cast<u32>(prog.code.size());
    for (u32 pc = 0u; pc < n; ++pc) {
        const AeIrInst& ins = prog.code[pc];
        const u8 raw_op = static_cast<u8>(ins.op);
        if (raw_op > static_cast<u8>(AeIrOp::I32_TO_F32)) {
            return fail(VerifyError::InvalidOpcode, pc, "Unknown Reify-IR opcode");
        }

        if (ins.op != AeIrOp::FOR_BEGIN && ins.op != AeIrOp::FOR_END) {
            ops_stack[depth] += 1u;
            if (ops_stack[depth] > opts.max_wcet_ops) {
                return fail(VerifyError::WcetExceeded, pc, "Static WCET bound exceeded");
            }
        }

        switch (ins.op) {
            case AeIrOp::NOP:
                break;

            case AeIrOp::CONST_F32:
            case AeIrOp::CONST_I32: {
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "Destination register out of range");
                }
                if (ins.imm >= prog.consts.size()) {
                    return fail(VerifyError::ConstIndexOutOfBounds, pc, "Constant pool index out of bounds");
                }
                define_reg(ins.dst, ins.op == AeIrOp::CONST_I32);
                break;
            }

            case AeIrOp::LOAD_STATE:
            case AeIrOp::LOAD_STATE_I32: {
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "LOAD_STATE destination register out of range");
                }
                if (auto e = check_state_access(ins.imm, pc, false); e != VerifyError::Ok) {
                    return fail(e, pc, e == VerifyError::UnalignedStateOffset
                                           ? "LOAD_STATE offset is not 4-byte aligned"
                                           : "LOAD_STATE offset exceeds state_bytes");
                }
                define_reg(ins.dst, ins.op == AeIrOp::LOAD_STATE_I32);
                break;
            }

            case AeIrOp::STORE_STATE:
            case AeIrOp::STORE_STATE_I32: {
                const bool expect_i32 = (ins.op == AeIrOp::STORE_STATE_I32);
                if (auto e = check_src(ins.src0, expect_i32, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "STORE_STATE source register invalid or wrong type");
                }
                if (auto e = check_state_access(ins.imm, pc, true); e != VerifyError::Ok) {
                    return fail(e, pc, e == VerifyError::UnalignedStateOffset
                                           ? "STORE_STATE offset is not 4-byte aligned"
                                           : "STORE_STATE offset exceeds state_bytes");
                }
                break;
            }

            case AeIrOp::FADD:
            case AeIrOp::FSUB:
            case AeIrOp::FMUL:
            case AeIrOp::FDIV:
            case AeIrOp::FMIN:
            case AeIrOp::FMAX: {
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "FP binop dst out of range");
                }
                if (auto e = check_src(ins.src0, false, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "FP binop src0 undefined or type mismatch");
                }
                if (auto e = check_src(ins.src1, false, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "FP binop src1 undefined or type mismatch");
                }
                define_reg(ins.dst, false);
                break;
            }

            case AeIrOp::FSQRT:
            case AeIrOp::FABS:
            case AeIrOp::FNEG:
            case AeIrOp::CANON_FP: {
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "FP unop dst out of range");
                }
                if (auto e = check_src(ins.src0, false, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "FP unop src0 undefined or type mismatch");
                }
                define_reg(ins.dst, false);
                break;
            }

            case AeIrOp::FSELECT_LT:
            case AeIrOp::FSELECT_EQ:
            case AeIrOp::ISELECT_LT:
            case AeIrOp::ISELECT_EQ: {
                const bool is_i32 = (ins.op == AeIrOp::ISELECT_LT || ins.op == AeIrOp::ISELECT_EQ);
                const u8 rt = static_cast<u8>(ins.imm & 0xFFu);
                const u8 rf = static_cast<u8>((ins.imm >> 8u) & 0xFFu);
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SELECT dst out of range");
                }
                if (auto e = check_src(ins.src0, is_i32, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SELECT src0 invalid or type mismatch");
                }
                if (auto e = check_src(ins.src1, is_i32, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SELECT src1 invalid or type mismatch");
                }
                if (auto e = check_src(rt, is_i32, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SELECT true-reg invalid or type mismatch");
                }
                if (auto e = check_src(rf, is_i32, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SELECT false-reg invalid or type mismatch");
                }
                define_reg(ins.dst, is_i32);
                break;
            }

            case AeIrOp::SLACK_LT: {
                if (auto e = check_src(ins.src0, false, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SLACK_LT src0 invalid or type mismatch");
                }
                if (auto e = check_src(ins.src1, false, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "SLACK_LT src1 invalid or type mismatch");
                }
                if (ins.imm >= prog.slack_slots) {
                    return fail(VerifyError::SlackSlotOutOfBounds, pc, "SLACK_LT slot exceeds slack_slots");
                }
                break;
            }

            case AeIrOp::IADD:
            case AeIrOp::ISUB:
            case AeIrOp::IMUL: {
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "Int binop dst out of range");
                }
                if (auto e = check_src(ins.src0, true, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "Int binop src0 invalid or type mismatch");
                }
                if (auto e = check_src(ins.src1, true, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "Int binop src1 invalid or type mismatch");
                }
                define_reg(ins.dst, true);
                break;
            }

            case AeIrOp::I32_TO_F32: {
                if (auto e = check_dst(ins.dst, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "I32_TO_F32 dst out of range");
                }
                if (auto e = check_src(ins.src0, true, pc); e != VerifyError::Ok) {
                    return fail(e, pc, "I32_TO_F32 src0 invalid or not i32");
                }
                define_reg(ins.dst, false);
                break;
            }

            case AeIrOp::FOR_BEGIN: {
                if (depth >= allowed_nesting) {
                    return fail(VerifyError::LoopNestingExceeded, pc, "FOR_BEGIN exceeds max nesting depth");
                }
                const u32 trips  = ins.imm & 0xFFFFu;
                const u32 stride = (ins.imm >> 16u) & 0xFFFFu;
                if (trips == 0u || trips > allowed_trips) {
                    return fail(VerifyError::InvalidLoopTripCount, pc, "FOR_BEGIN trip_count outside [1..4096]");
                }
                if ((stride & 3u) != 0u) {
                    return fail(VerifyError::UnalignedLoopStride, pc, "FOR_BEGIN stride_bytes must be 4-byte aligned");
                }
                loop_stack[depth] = VerifierLoopFrame{trips, stride, defined_mask, i32_mask, 0u, 0u};
                ++depth;
                ops_stack[depth] = 0u;
                if (depth > max_nest) max_nest = depth;
                break;
            }

            case AeIrOp::FOR_END: {
                if (depth == 0u) {
                    return fail(VerifyError::UnmatchedLoopEnd, pc, "FOR_END without matching FOR_BEGIN");
                }
                const u64 body_ops = ops_stack[depth];
                --depth;
                const VerifierLoopFrame& f = loop_stack[depth];
                // Ensure loop-carried registers (read before write inside loop) kept identical scalar type
                const u32 live_in_mask = f.entry_defined_mask & f.read_before_write;
                if ((i32_mask & live_in_mask) != (f.entry_i32_mask & live_in_mask)) {
                    return fail(VerifyError::LoopTypeDivergence, pc, "Loop-carried register changed scalar type");
                }
                const u64 loop_cost = static_cast<u64>(f.trips) * (body_ops + 1u);
                if (loop_cost > opts.max_wcet_ops || ops_stack[depth] + loop_cost > opts.max_wcet_ops) {
                    return fail(VerifyError::WcetExceeded, pc, "Static loop WCET bound exceeded");
                }
                ops_stack[depth] += loop_cost;
                break;
            }

            case AeIrOp::RET: {
                if (depth != 0u) {
                    return fail(VerifyError::UnclosedLoop, pc, "RET inside unclosed FOR_BEGIN loop");
                }
                saw_ret = true;
                break;
            }
        }
    }

    if (depth != 0u) {
        return fail(VerifyError::UnclosedLoop, n - 1u, "Unclosed FOR_BEGIN loop at end of program");
    }
    if (!saw_ret) {
        return fail(VerifyError::MissingRet, n - 1u, "Program missing RET terminator");
    }

    p.error        = VerifyError::Ok;
    p.error_detail = "";
    p.error_pc     = 0u;
    p.wcet_ops     = static_cast<u32>(ops_stack[0]);
    p.defined_mask = defined_mask;
    p.max_reg_used = max_reg;
    p.max_nesting  = max_nest;
    return p;
}

std::vector<u8> serializeProgram(const AeIrProgram& prog) {
    std::vector<u8> out;
    out.reserve(24u + prog.consts.size() * 4u + prog.code.size() * 8u);
    writeU32Le(out, kReifyIrBinaryMagic);
    writeU16Le(out, static_cast<u16>(kReifyIrVersion));
    writeU16Le(out, 0u);
    writeU32Le(out, prog.state_bytes);
    writeU32Le(out, prog.slack_slots);
    writeU32Le(out, static_cast<u32>(prog.consts.size()));
    writeU32Le(out, static_cast<u32>(prog.code.size()));
    for (f32 c : prog.consts) {
        writeU32Le(out, std::bit_cast<u32>(c));
    }
    for (const AeIrInst& ins : prog.code) {
        out.push_back(static_cast<u8>(ins.op));
        out.push_back(ins.dst);
        out.push_back(ins.src0);
        out.push_back(ins.src1);
        writeU32Le(out, ins.imm);
    }
    return out;
}

bool deserializeProgram(const u8* data, usize size, AeIrProgram& out_prog) noexcept {
    if (!data || size < 24u) return false;
    usize pos = 0u;
    u32 magic = 0u;
    u16 ver = 0u, flags = 0u;
    u32 state_bytes = 0u, slack_slots = 0u, const_cnt = 0u, inst_cnt = 0u;
    if (!readU32Le(data, size, pos, magic) || magic != kReifyIrBinaryMagic) return false;
    if (!readU16Le(data, size, pos, ver) || ver != static_cast<u16>(kReifyIrVersion)) return false;
    if (!readU16Le(data, size, pos, flags) || flags != 0u) return false;
    if (!readU32Le(data, size, pos, state_bytes)) return false;
    if (!readU32Le(data, size, pos, slack_slots)) return false;
    if (!readU32Le(data, size, pos, const_cnt)) return false;
    if (!readU32Le(data, size, pos, inst_cnt)) return false;

    if (const_cnt > kMaxConstPoolEntries || inst_cnt > 1048576u) return false;
    const usize expected_bytes = 24u + static_cast<usize>(const_cnt) * 4u + static_cast<usize>(inst_cnt) * 8u;
    if (size != expected_bytes) return false;

    AeIrProgram tmp{};
    tmp.state_bytes = state_bytes;
    tmp.slack_slots = slack_slots;
    tmp.consts.resize(const_cnt);
    for (u32 i = 0u; i < const_cnt; ++i) {
        u32 bits = 0u;
        if (!readU32Le(data, size, pos, bits)) return false;
        tmp.consts[i] = std::bit_cast<f32>(bits);
    }
    tmp.code.resize(inst_cnt);
    for (u32 i = 0u; i < inst_cnt; ++i) {
        if (pos + 8u > size) return false;
        AeIrInst ins{};
        ins.op   = static_cast<AeIrOp>(data[pos++]);
        ins.dst  = data[pos++];
        ins.src0 = data[pos++];
        ins.src1 = data[pos++];
        if (!readU32Le(data, size, pos, ins.imm)) return false;
        tmp.code[i] = ins;
    }
    out_prog = std::move(tmp);
    return true;
}

std::vector<u8> serializeProgramBatch(const std::vector<AeIrProgram>& programs) {
    std::vector<u8> out;
    writeU32Le(out, kReifyIrBatchMagic);
    writeU32Le(out, kReifyIrVersion);
    writeU32Le(out, static_cast<u32>(programs.size()));
    for (const auto& p : programs) {
        const auto bin = serializeProgram(p);
        writeU32Le(out, static_cast<u32>(bin.size()));
        out.insert(out.end(), bin.begin(), bin.end());
    }
    return out;
}

bool deserializeProgramBatch(const u8* data, usize size, std::vector<AeIrProgram>& out_programs) {
    if (!data || size < 12u) return false;
    usize pos = 0u;
    u32 magic = 0u, ver = 0u, count = 0u;
    if (!readU32Le(data, size, pos, magic) || magic != kReifyIrBatchMagic) return false;
    if (!readU32Le(data, size, pos, ver) || ver != kReifyIrVersion) return false;
    if (!readU32Le(data, size, pos, count)) return false;
    if (count > 1000000u) return false;

    std::vector<AeIrProgram> res;
    res.reserve(count);
    for (u32 i = 0u; i < count; ++i) {
        u32 len = 0u;
        if (!readU32Le(data, size, pos, len)) return false;
        if (pos + len > size) return false;
        AeIrProgram p{};
        if (!deserializeProgram(data + pos, len, p)) return false;
        pos += len;
        res.push_back(std::move(p));
    }
    if (pos != size) return false;
    out_programs = std::move(res);
    return true;
}

u64 hashProgram(const AeIrProgram& prog) {
    const auto bin = serializeProgram(prog);
    return ae::core::xxh3_64(bin.data(), bin.size(), 0x5245494659495231ULL);
}

} // namespace ae::jit
