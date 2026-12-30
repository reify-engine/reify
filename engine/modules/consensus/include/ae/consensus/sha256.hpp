#pragma once
// ae/consensus/sha256.hpp — Canonical FIPS 180-4 SHA-256 (0 external dependencies).
// Pure C++23 scalar reference + optional runtime-detected hardware acceleration (x86_64 SHA-NI / ARMv8 Crypto)
// guaranteed to produce 100% bit-identical 32-byte big-endian digests across all CPUs and compilers.

#include "ae/core/types.hpp"

#include <array>
#include <cstring>
#include <string>

namespace ae::consensus {

using ae::core::u8;
using ae::core::u32;
using ae::core::u64;
using ae::core::usize;

// Canonical 32-byte big-endian SHA-256 digest (zero implicit padding, deterministic POD).
struct Hash256 {
    std::array<u8, 32> bytes{};

    [[nodiscard]] bool operator==(const Hash256& other) const noexcept {
        return std::memcmp(bytes.data(), other.bytes.data(), 32u) == 0;
    }
    [[nodiscard]] bool operator!=(const Hash256& other) const noexcept {
        return !(*this == other);
    }
    [[nodiscard]] bool operator<(const Hash256& other) const noexcept {
        return std::memcmp(bytes.data(), other.bytes.data(), 32u) < 0;
    }
};
AE_ASSERT_DETERMINISTIC_POD(Hash256);
static_assert(sizeof(Hash256) == 32, "Hash256 must be 32 bytes with zero implicit padding");

// Streaming FIPS 180-4 SHA-256 hasher (zero heap allocation, zero exceptions).
class Sha256Hasher {
public:
    Sha256Hasher() noexcept { reset(); }

    void reset() noexcept;
    void update(const void* data, usize len) noexcept;
    void updateByte(u8 b) noexcept { update(&b, 1u); }
    void updateU32Le(u32 v) noexcept;
    void updateU64Le(u64 v) noexcept;

    [[nodiscard]] Hash256 finalize() noexcept;
    [[nodiscard]] Hash256 finalizeScalar() noexcept;

private:
    void finalizeImpl(bool force_scalar, Hash256& out) noexcept;

    u32   state_[8]{};
    u64   total_bytes_ = 0u;
    u8    buffer_[64]{};
    usize buf_len_     = 0u;
};

// One-shot FIPS 180-4 SHA-256 (runtime-dispatches to HW acceleration when supported, else scalar).
[[nodiscard]] Hash256 sha256(const void* data, usize len) noexcept;

// Explicit portable scalar FIPS 180-4 SHA-256 reference (for HW-vs-scalar 0-bit self-verification).
[[nodiscard]] Hash256 sha256Scalar(const void* data, usize len) noexcept;

// Returns true if runtime CPU feature detection enabled hardware SHA-256 acceleration on this host.
[[nodiscard]] bool sha256HardwareAccelerated() noexcept;

// Lowercase 64-character hexadecimal string representation of a 32-byte digest.
[[nodiscard]] std::string hash256ToHex(const Hash256& h);

// Parses a 64-character hex string into Hash256. Returns false on invalid length or non-hex char.
[[nodiscard]] bool hexToHash256(const std::string& hex, Hash256& out) noexcept;

} // namespace ae::consensus
