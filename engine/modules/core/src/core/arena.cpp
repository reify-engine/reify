#include "ae/core/arena.hpp"
#include <cstdlib>

namespace ae::core {

FrameArena::FrameArena(usize capacity_bytes) noexcept {
    if (capacity_bytes == 0) return;
    if (capacity_bytes > (static_cast<usize>(-1) - (kCacheLineBytes - 1))) return;
    const usize aligned_cap = (capacity_bytes + (kCacheLineBytes - 1)) & ~(kCacheLineBytes - 1);
    void* mem = std::aligned_alloc(kCacheLineBytes, aligned_cap);
    if (mem != nullptr) {
        base_       = static_cast<u8*>(mem);
        capacity_   = aligned_cap;
        owned_flag_ = 1;
    }
}

FrameArena::FrameArena(void* external_buffer, usize capacity_bytes) noexcept
    : base_(static_cast<u8*>(external_buffer)),
      capacity_(capacity_bytes),
      owned_flag_(0) {}

FrameArena::~FrameArena() noexcept {
    if (owned_flag_ != 0 && base_ != nullptr) {
        std::free(base_);
    }
}

FrameArena::FrameArena(FrameArena&& other) noexcept
    : base_(other.base_),
      capacity_(other.capacity_),
      offset_(other.offset_),
      high_water_(other.high_water_),
      overflows_(other.overflows_),
      alloc_count_(other.alloc_count_),
      owned_flag_(other.owned_flag_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
    other.owned_flag_ = 0;
}

FrameArena& FrameArena::operator=(FrameArena&& other) noexcept {
    if (this != &other) {
        if (owned_flag_ != 0 && base_ != nullptr) std::free(base_);
        base_        = other.base_;
        capacity_    = other.capacity_;
        offset_      = other.offset_;
        high_water_  = other.high_water_;
        overflows_   = other.overflows_;
        alloc_count_ = other.alloc_count_;
        owned_flag_  = other.owned_flag_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.owned_flag_ = 0;
    }
    return *this;
}

void* FrameArena::alloc_bytes(usize size, usize align) noexcept {
    if (base_ == nullptr || size == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) return nullptr;
    if (offset_ > capacity_) return nullptr;

    const usize cur_addr  = reinterpret_cast<usize>(base_) + offset_;
    const usize rem_mod   = cur_addr & (align - 1u);
    const usize pad       = (rem_mod == 0u) ? 0u : (align - rem_mod);
    const usize remaining = capacity_ - offset_;

    if (pad > remaining || size > (remaining - pad)) {
        ++overflows_;
        return nullptr;
    }

    const usize aligned_offset = offset_ + pad;
    offset_ = aligned_offset + size;
    if (offset_ > high_water_) high_water_ = offset_;
    ++alloc_count_;
    return static_cast<void*>(base_ + aligned_offset);
}

} // namespace ae::core
