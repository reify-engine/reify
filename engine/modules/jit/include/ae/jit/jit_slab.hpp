#pragma once
// ae/jit/jit_slab.hpp — Single-mmap W^X executable code slab pool.
// Supports emitting thousands of verified native kernels into a single RW slab
// and flipping to RX with a single mprotect() (or Apple MAP_JIT write-protect + icache flush).

#include "ae/core/types.hpp"

#include <cstddef>
#include <cstdint>

namespace ae::jit {

using ae::core::u8;
using ae::core::usize;

class JitCodeSlab {
public:
    JitCodeSlab() noexcept = default;
    ~JitCodeSlab() noexcept;

    JitCodeSlab(const JitCodeSlab&) = delete;
    JitCodeSlab& operator=(const JitCodeSlab&) = delete;
    JitCodeSlab(JitCodeSlab&& other) noexcept;
    JitCodeSlab& operator=(JitCodeSlab&& other) noexcept;

    // Allocates an anonymous RW (or Apple MAP_JIT) slab rounded up to OS page size.
    [[nodiscard]] bool allocate(usize min_bytes) noexcept;

    // Transitions slab into writable mode (W^X). On Linux, calls mprotect(PROT_READ|PROT_WRITE).
    // On macOS ARM64 MAP_JIT, toggles pthread_jit_write_protect_np(0) for the calling thread.
    [[nodiscard]] bool beginWrite() noexcept;

    // Restores execute-only thread protection without marking the slab executable (safe abort path).
    // On macOS ARM64 MAP_JIT, unconditionally restores pthread_jit_write_protect_np(1).
    void endWrite() noexcept;

    // Reserves an aligned sub-region for emitting one kernel. Returns nullptr if full or not writable.
    [[nodiscard]] u8* reserve(usize bytes, usize align = 16u) noexcept;

    // Commits actual emitted byte length (<= reserved) so adjacent kernels pack tightly.
    void commit(u8* ptr, usize used_bytes, usize align = 16u) noexcept;

    // Transitions entire slab to Read+Execute (single mprotect on Linux, MAP_JIT + icache flush on Apple).
    [[nodiscard]] bool finalizeExecutable() noexcept;

    void reset() noexcept;

    [[nodiscard]] u8*   base() const noexcept { return base_; }
    [[nodiscard]] usize capacity() const noexcept { return capacity_; }
    [[nodiscard]] usize used() const noexcept { return used_; }
    [[nodiscard]] bool  isAllocated() const noexcept { return base_ != nullptr; }
    [[nodiscard]] bool  isWritable() const noexcept { return writable_; }
    [[nodiscard]] bool  isExecutable() const noexcept { return executable_; }

private:
    u8*   base_       = nullptr;
    usize capacity_   = 0u;
    usize used_       = 0u;
    bool  writable_   = false;
    bool  executable_ = false;
};

// RAII scope guard for W^X slab writing.
// Guarantees macOS ARM64 MAP_JIT thread write-protection (pthread_jit_write_protect_np(1))
// is ALWAYS restored on any early return, emission failure, or scope exit.
class JitWriteProtectScope {
public:
    explicit JitWriteProtectScope(JitCodeSlab& slab) noexcept;
    ~JitWriteProtectScope() noexcept;

    JitWriteProtectScope(const JitWriteProtectScope&) = delete;
    JitWriteProtectScope& operator=(const JitWriteProtectScope&) = delete;

    [[nodiscard]] bool isWritable() const noexcept { return active_; }
    [[nodiscard]] bool finalizeExecutable() noexcept;

private:
    JitCodeSlab* slab_   = nullptr;
    bool         active_ = false;
};

} // namespace ae::jit
