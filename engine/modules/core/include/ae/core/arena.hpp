#pragma once
// Zero-allocation FrameArena: 64-byte aligned deterministic linear bump allocator.
// Zero implicit compiler padding (-Wpadded clean).

#include "ae/core/types.hpp"

namespace ae::core {

struct ArenaCheckpoint {
    usize offset = 0;
};
AE_ASSERT_DETERMINISTIC_POD(ArenaCheckpoint);

class FrameArena {
public:
    FrameArena() noexcept = default;
    explicit FrameArena(usize capacity_bytes) noexcept;
    FrameArena(void* external_buffer, usize capacity_bytes) noexcept;
    ~FrameArena() noexcept;

    FrameArena(const FrameArena&) = delete;
    FrameArena& operator=(const FrameArena&) = delete;
    FrameArena(FrameArena&& other) noexcept;
    FrameArena& operator=(FrameArena&& other) noexcept;

    [[nodiscard]] void* alloc_bytes(usize size, usize align = alignof(std::max_align_t)) noexcept;

    template <DeterministicPod T>
    [[nodiscard]] T* alloc(usize count = 1) noexcept {
        if (count == 0) return nullptr;
        if (count > (static_cast<usize>(-1) / sizeof(T))) {
            ++overflows_;
            return nullptr;
        }
        const usize bytes = sizeof(T) * count;
        return static_cast<T*>(alloc_bytes(bytes, alignof(T)));
    }

    [[nodiscard]] ArenaCheckpoint mark() const noexcept { return ArenaCheckpoint{offset_}; }
    void rewind(ArenaCheckpoint cp) noexcept {
        if (cp.offset <= offset_) offset_ = cp.offset;
    }
    void reset() noexcept { offset_ = 0; }

    [[nodiscard]] usize used_bytes() const noexcept { return offset_; }
    [[nodiscard]] usize capacity_bytes() const noexcept { return capacity_; }
    [[nodiscard]] usize high_water_bytes() const noexcept { return high_water_; }
    [[nodiscard]] u64 overflow_count() const noexcept { return overflows_; }
    [[nodiscard]] u64 alloc_count() const noexcept { return alloc_count_; }

private:
    u8*   base_        = nullptr;
    usize capacity_    = 0;
    usize offset_      = 0;
    usize high_water_  = 0;
    u64   overflows_   = 0;
    u64   alloc_count_ = 0;
    u64   owned_flag_  = 0; // Explicit u64 avoids 7B tail padding (-Wpadded clean)
};

} // namespace ae::core
