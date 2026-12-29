// engine/modules/jit/src/jit_slab.cpp
// W^X executable slab pool: single mmap + single mprotect(PROT_READ|PROT_EXEC) on Linux,
// MAP_JIT + pthread_jit_write_protect_np + sys_icache_invalidate on Apple Silicon ARM64.

#include "ae/jit/jit_slab.hpp"

#include <cstring>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

namespace ae::jit {

namespace {

usize osPageSize() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<usize>(ps) : 4096u;
#else
    return 4096u;
#endif
}

usize alignUp(usize v, usize align) noexcept {
    if (align <= 1u) return v;
    const usize mask = align - 1u;
    return (v + mask) & ~mask;
}

} // namespace

JitCodeSlab::~JitCodeSlab() noexcept {
    reset();
}

JitCodeSlab::JitCodeSlab(JitCodeSlab&& other) noexcept
    : base_(other.base_),
      capacity_(other.capacity_),
      used_(other.used_),
      writable_(other.writable_),
      executable_(other.executable_) {
    other.base_       = nullptr;
    other.capacity_   = 0u;
    other.used_       = 0u;
    other.writable_   = false;
    other.executable_ = false;
}

JitCodeSlab& JitCodeSlab::operator=(JitCodeSlab&& other) noexcept {
    if (this != &other) {
        reset();
        base_       = other.base_;
        capacity_   = other.capacity_;
        used_       = other.used_;
        writable_   = other.writable_;
        executable_ = other.executable_;
        other.base_       = nullptr;
        other.capacity_   = 0u;
        other.used_       = 0u;
        other.writable_   = false;
        other.executable_ = false;
    }
    return *this;
}

bool JitCodeSlab::allocate(usize min_bytes) noexcept {
    reset();
    if (min_bytes == 0u) return false;
    const usize ps = osPageSize();
    const usize bytes = alignUp(min_bytes, ps);

#if defined(__APPLE__) && defined(__aarch64__)
    void* mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (mem == MAP_FAILED) return false;
    base_       = static_cast<u8*>(mem);
    capacity_   = bytes;
    used_       = 0u;
    writable_   = false;
    executable_ = false;
    // Callers must enter write mode via JitWriteProtectScope (RAII) or beginWrite()/endWrite().
    return true;
#elif defined(__unix__) || defined(__APPLE__)
    void* mem = ::mmap(nullptr, bytes, PROT_READ,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return false;
    base_       = static_cast<u8*>(mem);
    capacity_   = bytes;
    used_       = 0u;
    writable_   = false;
    executable_ = false;
    return true;
#else
    (void)bytes;
    return false;
#endif
}

bool JitCodeSlab::beginWrite() noexcept {
    if (!base_) return false;
    if (writable_) return true;
#if defined(__APPLE__) && defined(__aarch64__)
    ::pthread_jit_write_protect_np(0);
    writable_   = true;
    executable_ = false;
    return true;
#elif defined(__unix__) || defined(__APPLE__)
    if (::mprotect(base_, capacity_, PROT_READ | PROT_WRITE) != 0) return false;
    writable_   = true;
    executable_ = false;
    return true;
#else
    return false;
#endif
}

void JitCodeSlab::endWrite() noexcept {
    if (!writable_) return;
#if defined(__APPLE__) && defined(__aarch64__)
    ::pthread_jit_write_protect_np(1);
#elif defined(__unix__) || defined(__APPLE__)
    if (base_ && capacity_ > 0u) {
        (void)::mprotect(base_, capacity_, PROT_READ);
    }
#endif
    writable_ = false;
}

u8* JitCodeSlab::reserve(usize bytes, usize align) noexcept {
    if (!base_ || !writable_ || bytes == 0u) return nullptr;
    const usize start = alignUp(used_, align);
    if (start > capacity_ || bytes > capacity_ - start) return nullptr;
    return base_ + start;
}

void JitCodeSlab::commit(u8* ptr, usize used_bytes, usize align) noexcept {
    if (!base_ || !ptr) return;
    const usize off = static_cast<usize>(ptr - base_);
    const usize end = alignUp(off + used_bytes, align);
    if (end <= capacity_ && end > used_) {
        used_ = end;
    }
}

bool JitCodeSlab::finalizeExecutable() noexcept {
    if (!base_) return false;
    if (executable_) return true;
#if defined(__APPLE__) && defined(__aarch64__)
    ::pthread_jit_write_protect_np(1);
    ::sys_icache_invalidate(base_, used_);
    writable_   = false;
    executable_ = true;
    return true;
#elif defined(__unix__) || defined(__APPLE__)
    if (::mprotect(base_, capacity_, PROT_READ | PROT_EXEC) != 0) return false;
#if defined(__aarch64__)
    __builtin___clear_cache(reinterpret_cast<char*>(base_), reinterpret_cast<char*>(base_ + used_));
#endif
    writable_   = false;
    executable_ = true;
    return true;
#else
    return false;
#endif
}

void JitCodeSlab::reset() noexcept {
    // Always restore thread MAP_JIT write-protection before unmapping if still in write mode.
    endWrite();
    if (base_) {
#if defined(__unix__) || defined(__APPLE__)
        ::munmap(base_, capacity_);
#endif
        base_ = nullptr;
    }
    capacity_   = 0u;
    used_       = 0u;
    writable_   = false;
    executable_ = false;
}

JitWriteProtectScope::JitWriteProtectScope(JitCodeSlab& slab) noexcept
    : slab_(&slab), active_(slab.beginWrite()) {}

JitWriteProtectScope::~JitWriteProtectScope() noexcept {
    if (active_ && slab_) {
        slab_->endWrite();
        active_ = false;
    }
}

bool JitWriteProtectScope::finalizeExecutable() noexcept {
    if (!slab_ || !active_) return false;
    const bool ok = slab_->finalizeExecutable();
    if (!ok) {
        slab_->endWrite();
    }
    active_ = false;
    return ok;
}

} // namespace ae::jit
