#pragma once
// ae/jit/kernel_builder.hpp — Type-safe C++23 KernelBuilder API with RegF32 / RegI32
// operator overloading, structured for_range() loop builder, and deterministic linear-scan
// virtual register packing into Reify-IR v1's 32-slot SSA register file.
// Zero custom text DSLs or parsers: AI agents write standard C++23 directly.

#include "ae/jit/reify_ir.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ae::jit {

class KernelBuilder;

// Type-safe handle for an SSA f32 virtual value inside KernelBuilder.
class RegF32 {
public:
    constexpr RegF32() noexcept = default;
    constexpr RegF32(KernelBuilder* b, u32 vreg) noexcept : b_(b), id_(vreg) {}

    [[nodiscard]] constexpr bool           valid() const noexcept { return b_ != nullptr; }
    [[nodiscard]] constexpr u32            id() const noexcept { return id_; }
    [[nodiscard]] constexpr KernelBuilder* builder() const noexcept { return b_; }

private:
    KernelBuilder* b_  = nullptr;
    u32            id_ = 0u;
};

// Type-safe handle for an SSA i32 virtual value inside KernelBuilder.
class RegI32 {
public:
    constexpr RegI32() noexcept = default;
    constexpr RegI32(KernelBuilder* b, u32 vreg) noexcept : b_(b), id_(vreg) {}

    [[nodiscard]] constexpr bool           valid() const noexcept { return b_ != nullptr; }
    [[nodiscard]] constexpr u32            id() const noexcept { return id_; }
    [[nodiscard]] constexpr KernelBuilder* builder() const noexcept { return b_; }

private:
    KernelBuilder* b_  = nullptr;
    u32            id_ = 0u;
};

class KernelBuilder {
public:
    explicit KernelBuilder(u32 state_bytes, u32 slack_slots = 0u) noexcept
        : state_bytes_(state_bytes), slack_slots_(slack_slots) {}

    [[nodiscard]] u32 stateBytes() const noexcept { return state_bytes_; }
    [[nodiscard]] u32 slackSlots() const noexcept { return slack_slots_; }
    [[nodiscard]] bool hasError() const noexcept { return has_error_; }
    [[nodiscard]] const char* errorDetail() const noexcept { return error_detail_; }

    // Constants (automatically deduplicated by exact 32-bit pattern)
    [[nodiscard]] RegF32 const_f32(f32 val) {
        const u32 idx = internConstBits(std::bit_cast<u32>(val));
        const u32 dst = allocTemp(false);
        emitRaw(AeIrOp::CONST_F32, dst, 0u, 0u, idx);
        return RegF32(this, dst);
    }

    [[nodiscard]] RegI32 const_i32(i32 val) {
        const u32 idx = internConstBits(std::bit_cast<u32>(val));
        const u32 dst = allocTemp(true);
        emitRaw(AeIrOp::CONST_I32, dst, 0u, 0u, idx);
        return RegI32(this, dst);
    }

    // State memory I/O (4-byte aligned byte offsets, statically bounds-checked at verify time)
    [[nodiscard]] RegF32 load_f32(u32 byte_offset) {
        const u32 dst = allocTemp(false);
        emitRaw(AeIrOp::LOAD_STATE, dst, 0u, 0u, byte_offset);
        return RegF32(this, dst);
    }

    void store_f32(u32 byte_offset, RegF32 val) {
        checkSameBuilder(val.builder());
        emitRaw(AeIrOp::STORE_STATE, 0u, val.id(), 0u, byte_offset);
    }

    [[nodiscard]] RegI32 load_i32(u32 byte_offset) {
        const u32 dst = allocTemp(true);
        emitRaw(AeIrOp::LOAD_STATE_I32, dst, 0u, 0u, byte_offset);
        return RegI32(this, dst);
    }

    void store_i32(u32 byte_offset, RegI32 val) {
        checkSameBuilder(val.builder());
        emitRaw(AeIrOp::STORE_STATE_I32, 0u, val.id(), 0u, byte_offset);
    }

    // Floating-point operations (strictly IEEE-754 non-FMA, ordered select)
    [[nodiscard]] RegF32 add(RegF32 a, RegF32 b) { return emitBinF32(AeIrOp::FADD, a, b); }
    [[nodiscard]] RegF32 sub(RegF32 a, RegF32 b) { return emitBinF32(AeIrOp::FSUB, a, b); }
    [[nodiscard]] RegF32 mul(RegF32 a, RegF32 b) { return emitBinF32(AeIrOp::FMUL, a, b); }
    [[nodiscard]] RegF32 div(RegF32 a, RegF32 b) { return emitBinF32(AeIrOp::FDIV, a, b); }
    [[nodiscard]] RegF32 min(RegF32 a, RegF32 b) { return emitBinF32(AeIrOp::FMIN, a, b); }
    [[nodiscard]] RegF32 max(RegF32 a, RegF32 b) { return emitBinF32(AeIrOp::FMAX, a, b); }
    [[nodiscard]] RegF32 sqrt(RegF32 a)          { return emitUnF32(AeIrOp::FSQRT, a); }
    [[nodiscard]] RegF32 abs(RegF32 a)           { return emitUnF32(AeIrOp::FABS, a); }
    [[nodiscard]] RegF32 neg(RegF32 a)           { return emitUnF32(AeIrOp::FNEG, a); }
    [[nodiscard]] RegF32 canon(RegF32 a)         { return emitUnF32(AeIrOp::CANON_FP, a); }

    [[nodiscard]] RegF32 clamp(RegF32 x, RegF32 lo, RegF32 hi) {
        return min(max(x, lo), hi);
    }

    [[nodiscard]] RegF32 select_lt(RegF32 a, RegF32 b, RegF32 if_true, RegF32 if_false) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        checkSameBuilder(if_true.builder());
        checkSameBuilder(if_false.builder());
        const u32 dst = allocTemp(false);
        emitSelect(AeIrOp::FSELECT_LT, dst, a.id(), b.id(), if_true.id(), if_false.id());
        return RegF32(this, dst);
    }

    [[nodiscard]] RegF32 select_eq(RegF32 a, RegF32 b, RegF32 if_true, RegF32 if_false) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        checkSameBuilder(if_true.builder());
        checkSameBuilder(if_false.builder());
        const u32 dst = allocTemp(false);
        emitSelect(AeIrOp::FSELECT_EQ, dst, a.id(), b.id(), if_true.id(), if_false.id());
        return RegF32(this, dst);
    }

    // Reify-Slack branchless boundary distance field tracker: slack[slot] = min(slack[slot], |a - b|)
    void slack_lt(u32 slot, RegF32 a, RegF32 b) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        emitRaw(AeIrOp::SLACK_LT, 0u, a.id(), b.id(), slot);
    }

    // Integer operations (32-bit two's complement wrapping)
    [[nodiscard]] RegI32 add(RegI32 a, RegI32 b) { return emitBinI32(AeIrOp::IADD, a, b); }
    [[nodiscard]] RegI32 sub(RegI32 a, RegI32 b) { return emitBinI32(AeIrOp::ISUB, a, b); }
    [[nodiscard]] RegI32 mul(RegI32 a, RegI32 b) { return emitBinI32(AeIrOp::IMUL, a, b); }

    [[nodiscard]] RegI32 select_lt(RegI32 a, RegI32 b, RegI32 if_true, RegI32 if_false) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        checkSameBuilder(if_true.builder());
        checkSameBuilder(if_false.builder());
        const u32 dst = allocTemp(true);
        emitSelect(AeIrOp::ISELECT_LT, dst, a.id(), b.id(), if_true.id(), if_false.id());
        return RegI32(this, dst);
    }

    [[nodiscard]] RegI32 select_eq(RegI32 a, RegI32 b, RegI32 if_true, RegI32 if_false) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        checkSameBuilder(if_true.builder());
        checkSameBuilder(if_false.builder());
        const u32 dst = allocTemp(true);
        emitSelect(AeIrOp::ISELECT_EQ, dst, a.id(), b.id(), if_true.id(), if_false.id());
        return RegI32(this, dst);
    }

    [[nodiscard]] RegF32 to_f32(RegI32 a) {
        checkSameBuilder(a.builder());
        const u32 dst = allocTemp(false);
        emitRaw(AeIrOp::I32_TO_F32, dst, a.id(), 0u, 0u);
        return RegF32(this, dst);
    }

    // Structured bounded loop builder (trip_count <= 4096, nesting <= 2)
    template <typename Fn>
    void for_range(u32 trip_count, u32 stride_bytes, Fn&& body) {
        if (trip_count == 0u || trip_count > kMaxLoopTripCount) {
            setError("KernelBuilder::for_range trip_count out of [1..4096]");
            return;
        }
        if ((stride_bytes & 3u) != 0u || stride_bytes > 0xFFFFu) {
            setError("KernelBuilder::for_range stride_bytes must be 4-byte aligned and <= 65532");
            return;
        }
        if (loop_depth_ >= kMaxLoopNesting) {
            setError("KernelBuilder::for_range nesting exceeds maximum depth 2");
            return;
        }
        const u32 imm = packForBeginImm(static_cast<u16>(trip_count), static_cast<u16>(stride_bytes));
        emitRaw(AeIrOp::FOR_BEGIN, 0u, 0u, 0u, imm);
        ++loop_depth_;
        body(*this);
        --loop_depth_;
        emitRaw(AeIrOp::FOR_END, 0u, 0u, 0u, 0u);
    }

    // Finalizes SSA values via deterministic linear-scan register allocation into 0..31 slots
    // and emits a verified-ready AeIrProgram terminated by RET.
    [[nodiscard]] AeIrProgram build() {
        AeIrProgram prog{};
        prog.state_bytes = state_bytes_;
        prog.slack_slots = slack_slots_;
        prog.consts      = consts_;
        if (has_error_) {
            return prog; // empty -> verifyProgram() rejects cleanly
        }

        const usize n = raw_.size();
        const usize num_vregs = vreg_is_i32_.size();
        std::vector<u32> def_pc(num_vregs, 0u);
        std::vector<u32> last_use(num_vregs, 0u);
        std::vector<u8>  has_use(num_vregs, 0u);

        // Track loop intervals so any value defined before a loop and used inside stays live through FOR_END
        struct LoopSpan { u32 begin_pc; u32 end_pc; };
        std::vector<u32> open_loops;
        std::vector<LoopSpan> spans;
        for (u32 pc = 0u; pc < static_cast<u32>(n); ++pc) {
            const RawInst& ri = raw_[pc];
            if (ri.op == AeIrOp::FOR_BEGIN) {
                open_loops.push_back(pc);
            } else if (ri.op == AeIrOp::FOR_END) {
                if (!open_loops.empty()) {
                    spans.push_back({open_loops.back(), pc});
                    open_loops.pop_back();
                }
            }
            if (ri.writes_dst) {
                def_pc[ri.dst] = pc;
                last_use[ri.dst] = pc;
            }
            auto record_use = [&](u32 r, bool used) {
                if (!used) return;
                has_use[r] = 1u;
                if (pc > last_use[r]) last_use[r] = pc;
            };
            record_use(ri.src0, ri.reads_src0);
            record_use(ri.src1, ri.reads_src1);
            record_use(ri.sel_t, ri.is_select);
            record_use(ri.sel_f, ri.is_select);
        }

        // Extend live ranges across enclosing loops when a register is defined before the loop and used inside
        for (const auto& sp : spans) {
            for (usize r = 0u; r < num_vregs; ++r) {
                if (has_use[r] && def_pc[r] < sp.begin_pc && last_use[r] >= sp.begin_pc && last_use[r] < sp.end_pc) {
                    last_use[r] = sp.end_pc;
                }
            }
        }

        // Deterministic linear scan onto physical virtual slots 0..31 (lowest free slot first)
        std::vector<u8> phys_slot(num_vregs, 0xFFu);
        std::array<u32, kMaxVirtualRegs> slot_owner{};
        u32 occupied_mask = 0u;

        auto expire_at = [&](u32 pc) {
            u32 mask = occupied_mask;
            while (mask != 0u) {
                const u32 slot = static_cast<u32>(std::countr_zero(mask));
                mask &= (mask - 1u);
                const u32 owner = slot_owner[slot];
                if (last_use[owner] <= pc) {
                    occupied_mask &= ~(1u << slot);
                }
            }
        };

        prog.code.reserve(n + 1u);
        for (u32 pc = 0u; pc < static_cast<u32>(n); ++pc) {
            const RawInst& ri = raw_[pc];

            // Resolve source operands BEFORE expiring/allocating dst
            const u8 s0 = ri.reads_src0 ? phys_slot[ri.src0] : 0u;
            const u8 s1 = ri.reads_src1 ? phys_slot[ri.src1] : 0u;
            u32 imm = ri.imm;
            if (ri.is_select) {
                imm = packSelectRegs(phys_slot[ri.sel_t], phys_slot[ri.sel_f]);
            }

            // Expire values whose last use is at this instruction (safe: VEX/NEON reads sources before writing dst)
            expire_at(pc);

            u8 d = 0u;
            if (ri.writes_dst) {
                // Allocate lowest free slot in 0..31
                const u32 free_mask = ~occupied_mask;
                if (free_mask == 0u) {
                    setError("KernelBuilder register pressure exceeded 32 live virtual registers");
                    prog.code.clear();
                    return prog;
                }
                const u32 slot = static_cast<u32>(std::countr_zero(free_mask));
                d = static_cast<u8>(slot);
                phys_slot[ri.dst] = d;
                if (last_use[ri.dst] > pc) {
                    occupied_mask |= (1u << slot);
                    slot_owner[slot] = ri.dst;
                }
            }

            prog.code.push_back(AeIrInst{ri.op, d, s0, s1, imm});
        }

        prog.code.push_back(AeIrInst{AeIrOp::RET, 0u, 0u, 0u, 0u});
        return prog;
    }

private:
    struct RawInst {
        AeIrOp op         = AeIrOp::NOP;
        bool   writes_dst = false;
        bool   reads_src0 = false;
        bool   reads_src1 = false;
        bool   is_select  = false;
        u32    dst        = 0u;
        u32    src0       = 0u;
        u32    src1       = 0u;
        u32    sel_t      = 0u;
        u32    sel_f      = 0u;
        u32    imm        = 0u;
    };

    void setError(const char* detail) noexcept {
        if (!has_error_) {
            has_error_ = true;
            error_detail_ = detail;
        }
    }

    void checkSameBuilder(const KernelBuilder* other) noexcept {
        if (other != this) {
            setError("KernelBuilder operand belongs to a different or null builder");
        }
    }

    u32 internConstBits(u32 bits) {
        for (u32 i = 0u; i < static_cast<u32>(consts_.size()); ++i) {
            if (std::bit_cast<u32>(consts_[i]) == bits) return i;
        }
        if (consts_.size() >= kMaxConstPoolEntries) {
            setError("KernelBuilder constant pool overflow");
            return 0u;
        }
        const u32 idx = static_cast<u32>(consts_.size());
        consts_.push_back(std::bit_cast<f32>(bits));
        return idx;
    }

    u32 allocTemp(bool is_i32) {
        const u32 id = static_cast<u32>(vreg_is_i32_.size());
        vreg_is_i32_.push_back(is_i32 ? 1u : 0u);
        return id;
    }

    void emitRaw(AeIrOp op, u32 dst, u32 src0, u32 src1, u32 imm) {
        RawInst ri{};
        ri.op   = op;
        ri.dst  = dst;
        ri.src0 = src0;
        ri.src1 = src1;
        ri.imm  = imm;
        switch (op) {
            case AeIrOp::LOAD_STATE:
            case AeIrOp::CONST_F32:
            case AeIrOp::LOAD_STATE_I32:
            case AeIrOp::CONST_I32:
                ri.writes_dst = true;
                break;
            case AeIrOp::STORE_STATE:
            case AeIrOp::STORE_STATE_I32:
                ri.reads_src0 = true;
                break;
            case AeIrOp::FSQRT:
            case AeIrOp::FABS:
            case AeIrOp::FNEG:
            case AeIrOp::CANON_FP:
            case AeIrOp::I32_TO_F32:
                ri.writes_dst = true;
                ri.reads_src0 = true;
                break;
            case AeIrOp::FADD:
            case AeIrOp::FSUB:
            case AeIrOp::FMUL:
            case AeIrOp::FDIV:
            case AeIrOp::FMIN:
            case AeIrOp::FMAX:
            case AeIrOp::IADD:
            case AeIrOp::ISUB:
            case AeIrOp::IMUL:
                ri.writes_dst = true;
                ri.reads_src0 = true;
                ri.reads_src1 = true;
                break;
            case AeIrOp::SLACK_LT:
                ri.reads_src0 = true;
                ri.reads_src1 = true;
                break;
            default:
                break;
        }
        raw_.push_back(ri);
    }

    void emitSelect(AeIrOp op, u32 dst, u32 s0, u32 s1, u32 rt, u32 rf) {
        RawInst ri{};
        ri.op         = op;
        ri.writes_dst = true;
        ri.reads_src0 = true;
        ri.reads_src1 = true;
        ri.is_select  = true;
        ri.dst        = dst;
        ri.src0       = s0;
        ri.src1       = s1;
        ri.sel_t      = rt;
        ri.sel_f      = rf;
        raw_.push_back(ri);
    }

    RegF32 emitBinF32(AeIrOp op, RegF32 a, RegF32 b) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        const u32 dst = allocTemp(false);
        emitRaw(op, dst, a.id(), b.id(), 0u);
        return RegF32(this, dst);
    }

    RegF32 emitUnF32(AeIrOp op, RegF32 a) {
        checkSameBuilder(a.builder());
        const u32 dst = allocTemp(false);
        emitRaw(op, dst, a.id(), 0u, 0u);
        return RegF32(this, dst);
    }

    RegI32 emitBinI32(AeIrOp op, RegI32 a, RegI32 b) {
        checkSameBuilder(a.builder());
        checkSameBuilder(b.builder());
        const u32 dst = allocTemp(true);
        emitRaw(op, dst, a.id(), b.id(), 0u);
        return RegI32(this, dst);
    }

    u32                  state_bytes_ = 0u;
    u32                  slack_slots_ = 0u;
    u32                  loop_depth_  = 0u;
    bool                 has_error_   = false;
    const char*          error_detail_ = "";
    std::vector<f32>     consts_;
    std::vector<u8>      vreg_is_i32_;
    std::vector<RawInst> raw_;
};

// =============================================================================
// Operator Overloads for Idiomatic C++23 Kernel Expression Authoring
// =============================================================================
[[nodiscard]] inline RegF32 operator+(RegF32 a, RegF32 b) { return a.builder()->add(a, b); }
[[nodiscard]] inline RegF32 operator-(RegF32 a, RegF32 b) { return a.builder()->sub(a, b); }
[[nodiscard]] inline RegF32 operator*(RegF32 a, RegF32 b) { return a.builder()->mul(a, b); }
[[nodiscard]] inline RegF32 operator/(RegF32 a, RegF32 b) { return a.builder()->div(a, b); }
[[nodiscard]] inline RegF32 operator-(RegF32 a)           { return a.builder()->neg(a); }

[[nodiscard]] inline RegF32 operator+(RegF32 a, f32 b) { return a.builder()->add(a, a.builder()->const_f32(b)); }
[[nodiscard]] inline RegF32 operator-(RegF32 a, f32 b) { return a.builder()->sub(a, a.builder()->const_f32(b)); }
[[nodiscard]] inline RegF32 operator*(RegF32 a, f32 b) { return a.builder()->mul(a, a.builder()->const_f32(b)); }
[[nodiscard]] inline RegF32 operator/(RegF32 a, f32 b) { return a.builder()->div(a, a.builder()->const_f32(b)); }

[[nodiscard]] inline RegF32 operator+(f32 a, RegF32 b) { return b.builder()->add(b.builder()->const_f32(a), b); }
[[nodiscard]] inline RegF32 operator-(f32 a, RegF32 b) { return b.builder()->sub(b.builder()->const_f32(a), b); }
[[nodiscard]] inline RegF32 operator*(f32 a, RegF32 b) { return b.builder()->mul(b.builder()->const_f32(a), b); }
[[nodiscard]] inline RegF32 operator/(f32 a, RegF32 b) { return b.builder()->div(b.builder()->const_f32(a), b); }

[[nodiscard]] inline RegI32 operator+(RegI32 a, RegI32 b) { return a.builder()->add(a, b); }
[[nodiscard]] inline RegI32 operator-(RegI32 a, RegI32 b) { return a.builder()->sub(a, b); }
[[nodiscard]] inline RegI32 operator*(RegI32 a, RegI32 b) { return a.builder()->mul(a, b); }

[[nodiscard]] inline RegI32 operator+(RegI32 a, i32 b) { return a.builder()->add(a, a.builder()->const_i32(b)); }
[[nodiscard]] inline RegI32 operator-(RegI32 a, i32 b) { return a.builder()->sub(a, a.builder()->const_i32(b)); }
[[nodiscard]] inline RegI32 operator*(RegI32 a, i32 b) { return a.builder()->mul(a, a.builder()->const_i32(b)); }

[[nodiscard]] inline RegI32 operator+(i32 a, RegI32 b) { return b.builder()->add(b.builder()->const_i32(a), b); }
[[nodiscard]] inline RegI32 operator-(i32 a, RegI32 b) { return b.builder()->sub(b.builder()->const_i32(a), b); }
[[nodiscard]] inline RegI32 operator*(i32 a, RegI32 b) { return b.builder()->mul(b.builder()->const_i32(a), b); }

} // namespace ae::jit
