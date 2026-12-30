#pragma once
// ae/jit/reify_ir.hpp — Reify-IR v1 fixed 8-byte deterministic linear SSA IR,
// static O(N) verifier proof structures, and binary serialization helpers.
// Zero external dependencies, pure C++23, -Wpadded clean, -ffast-math forbidden.

#include "ae/core/cow_arena.hpp"
#include "ae/core/types.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ae::jit {

using ae::core::f32;
using ae::core::i32;
using ae::core::u8;
using ae::core::u16;
using ae::core::u32;
using ae::core::u64;
using ae::core::usize;

inline constexpr u32 kReifyIrVersion        = 1u;
inline constexpr u32 kReifyIrBinaryMagic    = 0x52494652u; // "RFIR"
inline constexpr u32 kReifyIrBatchMagic     = 0x424D4652u; // "RFMB"
inline constexpr u32 kMaxVirtualRegs        = 32u;
inline constexpr u32 kMaxConstPoolEntries   = 256u;
inline constexpr u32 kMaxLoopTripCount      = 4096u;
inline constexpr u32 kMaxLoopNesting        = 2u;
inline constexpr u32 kDefaultMaxWcetOps     = 1048576u;
inline constexpr u32 kMaxStateBytes         = 64u * 1024u * 1024u; // 64 MiB (safe for 8x Wavefront i32 disp)
inline constexpr u32 kMaxSlackSlots         = 1024u;
inline constexpr u32 kCanonicalQNaNBits     = 0x7FC00000u;
inline constexpr u32 kCanonicalMxcsr        = 0x00001F80u; // RN-even, FTZ=0, DAZ=0, all exceptions masked
inline constexpr u32 kWavefrontWidthX86     = 8u;
inline constexpr u32 kWavefrontWidthArm64   = 4u;
inline constexpr u32 kPageMaskWords         = (kMaxStateBytes >> ae::core::kCowPageShift) / 64u; // 256 words = 16,384 x 4 KiB pages (full 64 MiB exact bitset)

// =============================================================================
// Reify-IR v1 Opcodes (Strictly Non-FMA, Ordered Compare+Select, Bounded Loops)
// =============================================================================
enum class AeIrOp : u8 {
    NOP             = 0,
    LOAD_STATE      = 1,  // dst(f32) = *(f32*)(state + loop_base + imm_byte_off)
    STORE_STATE     = 2,  // *(f32*)(state + loop_base + imm_byte_off) = src0(f32)
    CONST_F32       = 3,  // dst(f32) = const_pool[imm]
    FADD            = 4,  // dst = src0 + src1
    FSUB            = 5,  // dst = src0 - src1
    FMUL            = 6,  // dst = src0 * src1
    FDIV            = 7,  // dst = src0 / src1
    FSQRT           = 8,  // dst = canonical(ieee_sqrt(src0))
    FABS            = 9,  // dst = bits(src0) & 0x7FFFFFFF
    FNEG            = 10, // dst = bits(src0) ^ 0x80000000
    FMIN            = 11, // dst = (src0 < src1) ? src0 : src1
    FMAX            = 12, // dst = (src1 < src0) ? src0 : src1
    FSELECT_LT      = 13, // dst = (src0 < src1)  ? reg[imm & 0xFF] : reg[(imm >> 8) & 0xFF]
    FSELECT_EQ      = 14, // dst = (src0 == src1) ? reg[imm & 0xFF] : reg[(imm >> 8) & 0xFF]
    CANON_FP        = 15, // dst = (-0.0 -> +0.0, NaN -> 0x7FC00000)
    SLACK_LT        = 16, // d = |src0 - src1|; slack[imm] = (d < slack[imm]) ? d : slack[imm]
    FOR_BEGIN       = 17, // imm = (trip_count & 0xFFFF) | ((stride_bytes & 0xFFFF) << 16)
    FOR_END         = 18, // closes innermost FOR_BEGIN
    RET             = 19, // terminates kernel

    // Deterministic 32-bit two's complement integer ops (RegI32 support)
    LOAD_STATE_I32  = 20, // dst(i32) = *(i32*)(state + loop_base + imm_byte_off)
    STORE_STATE_I32 = 21, // *(i32*)(state + loop_base + imm_byte_off) = src0(i32)
    CONST_I32       = 22, // dst(i32) = bit_cast<i32>(const_pool[imm])
    IADD            = 23, // dst(i32) = wrap(src0 + src1)
    ISUB            = 24, // dst(i32) = wrap(src0 - src1)
    IMUL            = 25, // dst(i32) = wrap(src0 * src1)
    ISELECT_LT      = 26, // dst(i32) = (src0 < src1)  ? reg[imm & 0xFF] : reg[(imm >> 8) & 0xFF]
    ISELECT_EQ      = 27, // dst(i32) = (src0 == src1) ? reg[imm & 0xFF] : reg[(imm >> 8) & 0xFF]
    I32_TO_F32      = 28, // dst(f32) = (f32)src0(i32) (IEEE-754 RN-even, exact across all ISAs)
};

// Fixed 8-byte zero-padding binary instruction (serializable directly).
struct AeIrInst {
    AeIrOp op   = AeIrOp::NOP;
    u8     dst  = 0u;
    u8     src0 = 0u;
    u8     src1 = 0u;
    u32    imm  = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(AeIrInst);
static_assert(sizeof(AeIrInst) == 8, "AeIrInst must be exactly 8 bytes with zero implicit padding");

[[nodiscard]] inline constexpr u32 packSelectRegs(u8 r_true, u8 r_false) noexcept {
    return static_cast<u32>(r_true) | (static_cast<u32>(r_false) << 8u);
}

[[nodiscard]] inline constexpr u32 packForBeginImm(u16 trip_count, u16 stride_bytes) noexcept {
    return static_cast<u32>(trip_count) | (static_cast<u32>(stride_bytes) << 16u);
}

struct AeIrProgram {
    std::vector<AeIrInst> code;
    std::vector<f32>      consts;
    u32                   state_bytes = 0u;
    u32                   slack_slots = 0u;
};

// =============================================================================
// Static O(N) Verifier Proof & Error Taxonomy
// =============================================================================
enum class VerifyError : u32 {
    Ok = 0,
    EmptyProgram,
    InvalidOpcode,
    ConstPoolOverflow,
    ConstIndexOutOfBounds,
    InvalidStateSize,
    InvalidSlackSlots,
    RegisterOutOfRange,
    UndefinedRegister,
    RegisterTypeMismatch,
    UnalignedStateOffset,
    StateOffsetOutOfBounds,
    UnalignedLoopStride,
    InvalidLoopTripCount,
    LoopNestingExceeded,
    UnmatchedLoopEnd,
    UnclosedLoop,
    LoopTypeDivergence,
    SlackSlotOutOfBounds,
    WcetExceeded,
    MissingRet,
};

[[nodiscard]] const char* verifyErrorName(VerifyError err) noexcept;

struct VerifyOptions {
    u32 max_wcet_ops = kDefaultMaxWcetOps;
    u32 max_nesting  = kMaxLoopNesting;
    u32 max_trips    = kMaxLoopTripCount;
};

struct VerifyProof {
    const char*                 error_detail = "";
    u64                         read_page_mask  = 0u;  // 4 KiB pages 0..63 (CowRadixArena direct)
    u64                         write_page_mask = 0u;  // 4 KiB pages 0..63 (CowRadixArena direct)
    std::array<u64, kPageMaskWords> read_page_mask_ext{};  // 4 KiB pages 0..16383 (full 64 MiB)
    std::array<u64, kPageMaskWords> write_page_mask_ext{}; // 4 KiB pages 0..16383 (full 64 MiB)
    VerifyError                 error        = VerifyError::EmptyProgram;
    u32                         error_pc     = 0u;
    u32                         wcet_ops     = 0u;
    u32                         defined_mask = 0u;
    u32                         max_reg_used = 0u;
    u32                         max_nesting  = 0u;

    [[nodiscard]] constexpr bool ok() const noexcept { return error == VerifyError::Ok; }
    constexpr explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] constexpr bool isReadPageTouched(u32 page_index) const noexcept {
        if (page_index >= kPageMaskWords * 64u) return false;
        return (read_page_mask_ext[page_index >> 6u] & (1ULL << (page_index & 63u))) != 0u;
    }

    [[nodiscard]] constexpr bool isWritePageDirty(u32 page_index) const noexcept {
        if (page_index >= kPageMaskWords * 64u) return false;
        return (write_page_mask_ext[page_index >> 6u] & (1ULL << (page_index & 63u))) != 0u;
    }

    // Directly marks statically proven write pages into CowRadixArena's DirtyPageBitmap.
    void markWritePages(ae::core::DirtyPageBitmap& bitmap) const noexcept {
        for (u32 w = 0u; w < kPageMaskWords; ++w) {
            u64 bits = write_page_mask_ext[w];
            while (bits != 0u) {
                const u32 bit = static_cast<u32>(std::countr_zero(bits));
                bitmap.mark_dirty(w * 64u + bit);
                bits &= (bits - 1u);
            }
        }
    }
};

// Single-pass O(N) static verifier.
[[nodiscard]] VerifyProof verifyProgram(const AeIrProgram& prog,
                                        const VerifyOptions& opts = {}) noexcept;

// Canonical IEEE-754 scalar helpers (0-bit identical across all architectures & compilers).
[[nodiscard]] inline constexpr f32 canonicalizeNaNF32(f32 x) noexcept {
    const u32 b = std::bit_cast<u32>(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return std::bit_cast<f32>(kCanonicalQNaNBits);
    return x;
}

[[nodiscard]] inline constexpr f32 canonicalizeF32(f32 x) noexcept {
    const u32 b = std::bit_cast<u32>(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return std::bit_cast<f32>(kCanonicalQNaNBits);
    if ((b & 0x7FFFFFFFu) == 0u) return 0.0f;
    return x;
}

[[nodiscard]] inline constexpr f32 detAbsF32(f32 x) noexcept {
    return std::bit_cast<f32>(std::bit_cast<u32>(x) & 0x7FFFFFFFu);
}

[[nodiscard]] inline constexpr f32 detNegF32(f32 x) noexcept {
    return std::bit_cast<f32>(std::bit_cast<u32>(x) ^ 0x80000000u);
}

[[nodiscard]] inline constexpr f32 detMinF32(f32 a, f32 b) noexcept {
    return canonicalizeNaNF32((a < b) ? a : b);
}

[[nodiscard]] inline constexpr f32 detMaxF32(f32 a, f32 b) noexcept {
    return canonicalizeNaNF32((b < a) ? a : b);
}

// IEEE-754 exact-rounded single-precision sqrt + CANON_FP (hardware vsqrtss / fsqrt with
// 0-ULP pure-integer portable fallback, zero libm calls).
[[nodiscard]] f32 detSqrtIeeeF32Generic(f32 x) noexcept;
[[nodiscard]] f32 detSqrtIeeeF32(f32 x) noexcept;

// Binary serialization (little-endian, 0-padding, validated on deserialize).
[[nodiscard]] std::vector<u8> serializeProgram(const AeIrProgram& prog);
[[nodiscard]] bool deserializeProgram(const u8* data, usize size, AeIrProgram& out_prog) noexcept;
[[nodiscard]] std::vector<u8> serializeProgramBatch(const std::vector<AeIrProgram>& programs);
[[nodiscard]] bool deserializeProgramBatch(const u8* data, usize size, std::vector<AeIrProgram>& out_programs);

// Canonical 64-bit program identity hash (xxh3_64 over normalized binary encoding).
[[nodiscard]] u64 hashProgram(const AeIrProgram& prog);

} // namespace ae::jit
