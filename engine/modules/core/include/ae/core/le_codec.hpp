#pragma once
// Explicit Little-Endian binary serializer/deserializer (P0-03).
// Eliminates raw struct memcpy & compiler padding leakage from state hashing and snapshots.

#include "ae/core/types.hpp"
#include <cstring>
#include <vector>

namespace ae::core {

class LeWriter {
public:
    explicit LeWriter(std::vector<u8>& out) noexcept : out_(&out) {}

    void write_u8(u8 v) { out_->push_back(v); }

    void write_u16(u16 v) {
        out_->push_back(static_cast<u8>(v & 0xFFu));
        out_->push_back(static_cast<u8>((v >> 8) & 0xFFu));
    }

    void write_u32(u32 v) {
        out_->push_back(static_cast<u8>(v & 0xFFu));
        out_->push_back(static_cast<u8>((v >> 8) & 0xFFu));
        out_->push_back(static_cast<u8>((v >> 16) & 0xFFu));
        out_->push_back(static_cast<u8>((v >> 24) & 0xFFu));
    }

    void write_u64(u64 v) {
        for (int s = 0; s < 64; s += 8) {
            out_->push_back(static_cast<u8>((v >> s) & 0xFFu));
        }
    }

    void write_i32(i32 v) { write_u32(static_cast<u32>(v)); }
    void write_i64(i64 v) { write_u64(static_cast<u64>(v)); }

    void write_f32(f32 v) { write_u32(f32_to_bits(canonical_zero(v))); }
    void write_f64(f64 v) { write_u64(f64_to_bits(canonical_zero_f64(v))); }

    void write_bytes(const void* data, usize len) {
        if (len == 0) return;
        const usize old_sz = out_->size();
        out_->resize(old_sz + len);
        std::memcpy(out_->data() + old_sz, data, len);
    }

    [[nodiscard]] usize size() const noexcept { return out_->size(); }

private:
    std::vector<u8>* out_;
};

class LeReader {
public:
    LeReader(const u8* data, usize size) noexcept : data_(data), size_(size) {}

    [[nodiscard]] bool read_u8(u8& out) noexcept {
        if (pos_ + 1 > size_) return false;
        out = data_[pos_++];
        return true;
    }

    [[nodiscard]] bool read_u16(u16& out) noexcept {
        if (pos_ + 2 > size_) return false;
        out = static_cast<u16>(static_cast<u16>(data_[pos_]) |
                               (static_cast<u16>(data_[pos_ + 1]) << 8));
        pos_ += 2;
        return true;
    }

    [[nodiscard]] bool read_u32(u32& out) noexcept {
        if (pos_ + 4 > size_) return false;
        out = static_cast<u32>(data_[pos_]) |
              (static_cast<u32>(data_[pos_ + 1]) << 8) |
              (static_cast<u32>(data_[pos_ + 2]) << 16) |
              (static_cast<u32>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return true;
    }

    [[nodiscard]] bool read_u64(u64& out) noexcept {
        if (pos_ + 8 > size_) return false;
        u64 v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<u64>(data_[pos_ + static_cast<usize>(i)]) << (i * 8);
        }
        pos_ += 8;
        out = v;
        return true;
    }

    [[nodiscard]] bool read_i32(i32& out) noexcept {
        u32 tmp = 0;
        if (!read_u32(tmp)) return false;
        out = static_cast<i32>(tmp);
        return true;
    }

    [[nodiscard]] bool read_i64(i64& out) noexcept {
        u64 tmp = 0;
        if (!read_u64(tmp)) return false;
        out = static_cast<i64>(tmp);
        return true;
    }

    [[nodiscard]] bool read_f32(f32& out) noexcept {
        u32 bits = 0;
        if (!read_u32(bits)) return false;
        out = bits_to_f32(bits);
        return true;
    }

    [[nodiscard]] bool read_f64(f64& out) noexcept {
        u64 bits = 0;
        if (!read_u64(bits)) return false;
        out = bits_to_f64(bits);
        return true;
    }

    [[nodiscard]] bool read_bytes(void* dst, usize len) noexcept {
        if (pos_ + len > size_) return false;
        if (len > 0) std::memcpy(dst, data_ + pos_, len);
        pos_ += len;
        return true;
    }

    [[nodiscard]] usize pos() const noexcept { return pos_; }
    [[nodiscard]] usize remaining() const noexcept { return size_ - pos_; }
    [[nodiscard]] bool  eof() const noexcept { return pos_ == size_; }

private:
    const u8* data_;
    usize     size_;
    usize     pos_ = 0;
};

} // namespace ae::core
