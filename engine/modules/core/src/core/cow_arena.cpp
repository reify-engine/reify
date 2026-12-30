#include "ae/core/cow_arena.hpp"
#include "ae/core/thread_pool.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace ae::core {

namespace {

inline void write_le64(u8* dst, u64 v) noexcept {
    for (int b = 0; b < 8; ++b) {
        dst[b] = static_cast<u8>((v >> (b * 8)) & 0xFFu);
    }
}

inline usize valid_page_bytes(usize state_bytes, u32 page_idx, u32 num_pages) noexcept {
    if (page_idx + 1u < num_pages) return kCowPageBytes;
    const usize rem = state_bytes - static_cast<usize>(page_idx) * kCowPageBytes;
    return (rem > kCowPageBytes) ? kCowPageBytes : rem;
}

inline u8* alloc_aligned_64(usize bytes) {
    const usize rounded = (bytes + 63u) & ~static_cast<usize>(63u);
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(rounded, 64u);
#else
    if (posix_memalign(&ptr, 64u, rounded) != 0) {
        ptr = nullptr;
    }
#endif
    if (!ptr) throw std::bad_alloc();
    return static_cast<u8*>(ptr);
}

inline void free_aligned_64(void* ptr) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

// =============================================================================
// Portable SIMD 4 KiB Page Comparison (AVX2 / ARM64 NEON / Scalar)
// =============================================================================

bool simd_page_equal_4k(const void* a, const void* b) noexcept {
    const auto* pa = static_cast<const u8*>(a);
    const auto* pb = static_cast<const u8*>(b);
#if defined(__AVX2__)
    for (usize off = 0u; off < kCowPageBytes; off += 128u) {
        const __m256i x0 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + off + 0u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + off + 0u)));
        const __m256i x1 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + off + 32u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + off + 32u)));
        const __m256i x2 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + off + 64u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + off + 64u)));
        const __m256i x3 = _mm256_xor_si256(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + off + 96u)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + off + 96u)));
        const __m256i acc = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
        if (!_mm256_testz_si256(acc, acc)) {
            return false;
        }
    }
    return true;
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (usize off = 0u; off < kCowPageBytes; off += 64u) {
        const uint8x16_t x0 = veorq_u8(vld1q_u8(pa + off + 0u),  vld1q_u8(pb + off + 0u));
        const uint8x16_t x1 = veorq_u8(vld1q_u8(pa + off + 16u), vld1q_u8(pb + off + 16u));
        const uint8x16_t x2 = veorq_u8(vld1q_u8(pa + off + 32u), vld1q_u8(pb + off + 32u));
        const uint8x16_t x3 = veorq_u8(vld1q_u8(pa + off + 48u), vld1q_u8(pb + off + 48u));
        const uint8x16_t acc = vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3));
        if (vmaxvq_u32(vreinterpretq_u32_u8(acc)) != 0u) {
            return false;
        }
    }
    return true;
#else
    return std::memcmp(pa, pb, kCowPageBytes) == 0;
#endif
}

bool simd_bytes_equal(const void* a, const void* b, usize len) noexcept {
    if (len == kCowPageBytes) return simd_page_equal_4k(a, b);
    if (len == 0u) return true;
    return std::memcmp(a, b, len) == 0;
}

PageFingerprint128 simd_page_fingerprint_4k(const void* page_data, usize valid_bytes) noexcept {
    if (valid_bytes != kCowPageBytes) {
        const u64 h0 = xxh3_64(page_data, valid_bytes, 0ULL);
        const u64 h1 = xxh3_64(page_data, valid_bytes, 0x9E3779B97F4A7C15ULL);
        return PageFingerprint128{h0, h1};
    }

    const auto* p = static_cast<const u8*>(page_data);
    alignas(64) u64 a[16];
    alignas(64) u64 b[16];

#if defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
    __m256i b2 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();

    for (usize off = 0u; off < kCowPageBytes; off += 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off +  0u));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off + 96u));
        a0 = _mm256_add_epi64(a0, v0);
        b0 = _mm256_add_epi64(b0, a0);
        a1 = _mm256_add_epi64(a1, v1);
        b1 = _mm256_add_epi64(b1, a1);
        a2 = _mm256_add_epi64(a2, v2);
        b2 = _mm256_add_epi64(b2, a2);
        a3 = _mm256_add_epi64(a3, v3);
        b3 = _mm256_add_epi64(b3, a3);
    }

    _mm256_store_si256(reinterpret_cast<__m256i*>(a +  0), a0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(a +  4), a1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(a +  8), a2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(a + 12), a3);
    _mm256_store_si256(reinterpret_cast<__m256i*>(b +  0), b0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(b +  4), b1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(b +  8), b2);
    _mm256_store_si256(reinterpret_cast<__m256i*>(b + 12), b3);
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint64x2_t va[8], vb[8];
    for (int i = 0; i < 8; ++i) {
        va[i] = vdupq_n_u64(0u);
        vb[i] = vdupq_n_u64(0u);
    }
    for (usize off = 0u; off < kCowPageBytes; off += 128u) {
        for (int i = 0; i < 8; ++i) {
            const uint64x2_t v = vreinterpretq_u64_u8(vld1q_u8(p + off + static_cast<usize>(i) * 16u));
            va[i] = vaddq_u64(va[i], v);
            vb[i] = vaddq_u64(vb[i], va[i]);
        }
    }
    for (int i = 0; i < 8; ++i) {
        vst1q_u64(a + i * 2, va[i]);
        vst1q_u64(b + i * 2, vb[i]);
    }
#else
    std::memset(a, 0, sizeof(a));
    std::memset(b, 0, sizeof(b));
    for (usize off = 0u; off < kCowPageBytes; off += 128u) {
        for (int j = 0; j < 16; ++j) {
            u64 v = 0u;
            std::memcpy(&v, p + off + static_cast<usize>(j) * 8u, sizeof(u64));
            a[j] += v;
            b[j] += a[j];
        }
    }
#endif

    u64 h0 = 0x243F6A8885A308D3ULL;
    u64 h1 = 0x13198A2E03707344ULL;
    for (int j = 0; j < 16; ++j) {
        h0 = (h0 ^ a[j]) * 0x9E3779B185EBCA87ULL;
        h1 = (h1 ^ b[j]) * 0xC2B2AE3D27D4EB4FULL;
    }
    h0 ^= (h0 >> 33) ^ h1;
    h1 ^= (h1 >> 31) ^ (h0 * 0x165667B19E3779F9ULL);
    return PageFingerprint128{h0, h1};
}

// =============================================================================
// DirtyPageBitmap
// =============================================================================

void DirtyPageBitmap::init(u32 total_pages) noexcept {
    num_pages   = (total_pages <= kCowMaxPages) ? total_pages : kCowMaxPages;
    dirty_count = 0u;
    overflowed  = 0u;
    const u32 words = (num_pages + 63u) >> 6u;
    if (words > 0u) {
        std::memset(bits, 0, static_cast<usize>(words) * sizeof(u64));
    }
}

void DirtyPageBitmap::reset() noexcept {
    if (dirty_count == 0u && overflowed == 0u) return;
    if (overflowed == 0u && dirty_count <= kInlineDirtyListCap) {
        for (u32 i = 0u; i < dirty_count; ++i) {
            bits[dirty_list[i] >> 6u] = 0ULL;
        }
    } else {
        const u32 words = (num_pages + 63u) >> 6u;
        if (words > 0u) {
            std::memset(bits, 0, static_cast<usize>(words) * sizeof(u64));
        }
    }
    dirty_count = 0u;
    overflowed  = 0u;
}

// =============================================================================
// IncrementalMerkleStateHasher
// =============================================================================

u64 IncrementalMerkleStateHasher::hashL1Group(const u64* leaf_hashes, u32 count, u32 group_index) noexcept {
    alignas(64) u8 le_buf[kCowL2Entries * 8u];
    const u32 clamped = (count <= kCowL2Entries) ? count : kCowL2Entries;
    for (u32 i = 0u; i < clamped; ++i) {
        write_le64(le_buf + static_cast<usize>(i) * 8u, leaf_hashes[i]);
    }
    return xxh3_64(le_buf, static_cast<usize>(clamped) * 8u, kMerkleL1SeedBase ^ static_cast<u64>(group_index));
}

MerkleRoot256 IncrementalMerkleStateHasher::hashRootFromL1(const u64* l1_hashes,
                                                           u32 num_l1,
                                                           usize state_bytes) noexcept {
    alignas(64) u8 le_buf[(kCowL1Entries + 1u) * 8u];
    const u32 clamped = (num_l1 <= kCowL1Entries) ? num_l1 : kCowL1Entries;
    for (u32 g = 0u; g < clamped; ++g) {
        write_le64(le_buf + static_cast<usize>(g) * 8u, l1_hashes[g]);
    }
    write_le64(le_buf + static_cast<usize>(clamped) * 8u, static_cast<u64>(state_bytes));
    const usize total_len = static_cast<usize>(clamped + 1u) * 8u;

    MerkleRoot256 root{};
    root.w[0] = xxh3_64(le_buf, total_len, kMerkleRootSeed0);
    root.w[1] = xxh3_64(le_buf, total_len, kMerkleRootSeed1);
    root.w[2] = xxh3_64(le_buf, total_len, kMerkleRootSeed2);
    root.w[3] = xxh3_64(le_buf, total_len, kMerkleRootSeed3);
    return root;
}

void IncrementalMerkleStateHasher::resetFromFullState(const void* state, usize state_bytes) {
    if (!state || state_bytes == 0u || state_bytes > static_cast<usize>(kCowMaxPages) * kCowPageBytes) {
        throw std::invalid_argument("IncrementalMerkleStateHasher: invalid state buffer or size");
    }
    state_bytes_ = state_bytes;
    num_pages_   = static_cast<u32>((state_bytes + kCowPageBytes - 1u) >> kCowPageShift);
    num_l1_      = (num_pages_ + kCowL2Entries - 1u) / kCowL2Entries;

    leaf_hashes_.resize(num_pages_);
    l1_hashes_.resize(num_l1_);
    std::memset(dirty_l1_bits_, 0, sizeof(dirty_l1_bits_));
    dirty_l1_count_ = 0u;

    const auto* base = static_cast<const u8*>(state);
    for (u32 p = 0u; p < num_pages_; ++p) {
        const usize len = valid_page_bytes(state_bytes_, p, num_pages_);
        leaf_hashes_[p] = hash_cow_page_4k(base + static_cast<usize>(p) * kCowPageBytes, len);
    }
    for (u32 g = 0u; g < num_l1_; ++g) {
        const u32 start = g * kCowL2Entries;
        const u32 cnt   = std::min<u32>(kCowL2Entries, num_pages_ - start);
        l1_hashes_[g]   = hashL1Group(&leaf_hashes_[start], cnt, g);
    }
    root_256_ = hashRootFromL1(l1_hashes_.data(), num_l1_, state_bytes_);
}

void IncrementalMerkleStateHasher::recomputeDirtyGroupsAndRoot() noexcept {
    if (dirty_l1_count_ == 0u) return;
    for (u32 i = 0u; i < dirty_l1_count_; ++i) {
        const u32 g     = dirty_l1_list_[i];
        const u32 start = g * kCowL2Entries;
        const u32 cnt   = std::min<u32>(kCowL2Entries, num_pages_ - start);
        l1_hashes_[g]   = hashL1Group(&leaf_hashes_[start], cnt, g);
        dirty_l1_bits_[g >> 6u] = 0ULL;
    }
    dirty_l1_count_ = 0u;
    root_256_ = hashRootFromL1(l1_hashes_.data(), num_l1_, state_bytes_);
}

u64 IncrementalMerkleStateHasher::updateDirtyPages(const void* state,
                                                   const u32* dirty_pages,
                                                   usize dirty_count) noexcept {
    if (!state || !dirty_pages || dirty_count == 0u || num_pages_ == 0u) {
        return root_256_.w[0];
    }
    const auto* base = static_cast<const u8*>(state);
    for (usize i = 0u; i < dirty_count; ++i) {
        const u32 p = dirty_pages[i];
        if (p >= num_pages_) continue;
        const usize len = valid_page_bytes(state_bytes_, p, num_pages_);
        const u64 h = hash_cow_page_4k(base + static_cast<usize>(p) * kCowPageBytes, len);
        if (h != leaf_hashes_[p]) {
            leaf_hashes_[p] = h;
            const u32 g = p / kCowL2Entries;
            const u64 mask = 1ULL << (g & 63u);
            if ((dirty_l1_bits_[g >> 6u] & mask) == 0u) {
                dirty_l1_bits_[g >> 6u] |= mask;
                dirty_l1_list_[dirty_l1_count_++] = g;
            }
        }
    }
    recomputeDirtyGroupsAndRoot();
    return root_256_.w[0];
}

u64 IncrementalMerkleStateHasher::updateDirtyPages(const void* state, const DirtyPageBitmap& dirty) noexcept {
    if (dirty.dirty_count == 0u) return root_256_.w[0];
    if (dirty.overflowed == 0u) {
        return updateDirtyPages(state, dirty.dirty_list, dirty.dirty_count);
    }
    const auto* base = static_cast<const u8*>(state);
    const u32 words = (num_pages_ + 63u) >> 6u;
    for (u32 w = 0u; w < words; ++w) {
        u64 bits = dirty.bits[w];
        while (bits != 0u) {
            const u32 bit = static_cast<u32>(__builtin_ctzll(bits));
            bits &= (bits - 1u);
            const u32 p = (w << 6u) + bit;
            if (p >= num_pages_) break;
            const usize len = valid_page_bytes(state_bytes_, p, num_pages_);
            const u64 h = hash_cow_page_4k(base + static_cast<usize>(p) * kCowPageBytes, len);
            if (h != leaf_hashes_[p]) {
                leaf_hashes_[p] = h;
                const u32 g = p / kCowL2Entries;
                const u64 mask = 1ULL << (g & 63u);
                if ((dirty_l1_bits_[g >> 6u] & mask) == 0u) {
                    dirty_l1_bits_[g >> 6u] |= mask;
                    dirty_l1_list_[dirty_l1_count_++] = g;
                }
            }
        }
    }
    recomputeDirtyGroupsAndRoot();
    return root_256_.w[0];
}

u64 IncrementalMerkleStateHasher::updateDirtyLeafHashes(const u32* dirty_pages,
                                                        const u64* leaf_hashes,
                                                        usize dirty_count) noexcept {
    if (!dirty_pages || !leaf_hashes || dirty_count == 0u || num_pages_ == 0u) {
        return root_256_.w[0];
    }
    for (usize i = 0u; i < dirty_count; ++i) {
        const u32 p = dirty_pages[i];
        if (p >= num_pages_) continue;
        const u64 h = leaf_hashes[i];
        if (h != leaf_hashes_[p]) {
            leaf_hashes_[p] = h;
            const u32 g = p / kCowL2Entries;
            const u64 mask = 1ULL << (g & 63u);
            if ((dirty_l1_bits_[g >> 6u] & mask) == 0u) {
                dirty_l1_bits_[g >> 6u] |= mask;
                dirty_l1_list_[dirty_l1_count_++] = g;
            }
        }
    }
    recomputeDirtyGroupsAndRoot();
    return root_256_.w[0];
}

MerkleRoot256 IncrementalMerkleStateHasher::computeFullRoot256(const void* state, usize state_bytes) noexcept {
    if (!state || state_bytes == 0u || state_bytes > static_cast<usize>(kCowMaxPages) * kCowPageBytes) {
        return MerkleRoot256{};
    }
    const u32 num_pages = static_cast<u32>((state_bytes + kCowPageBytes - 1u) >> kCowPageShift);
    const u32 num_l1    = (num_pages + kCowL2Entries - 1u) / kCowL2Entries;
    const auto* base    = static_cast<const u8*>(state);

    alignas(64) u64 l1_hashes[kCowL1Entries];
    alignas(64) u64 group_leaves[kCowL2Entries];

    for (u32 g = 0u; g < num_l1; ++g) {
        const u32 start = g * kCowL2Entries;
        const u32 cnt   = std::min<u32>(kCowL2Entries, num_pages - start);
        for (u32 j = 0u; j < cnt; ++j) {
            const u32 p = start + j;
            const usize len = valid_page_bytes(state_bytes, p, num_pages);
            group_leaves[j] = hash_cow_page_4k(base + static_cast<usize>(p) * kCowPageBytes, len);
        }
        l1_hashes[g] = hashL1Group(group_leaves, cnt, g);
    }
    return hashRootFromL1(l1_hashes, num_l1, state_bytes);
}

u64 IncrementalMerkleStateHasher::computeFullRoot64(const void* state, usize state_bytes) noexcept {
    return computeFullRoot256(state, state_bytes).w[0];
}

MerkleRoot256 IncrementalMerkleStateHasher::computeFullRoot256Parallel(const void* state,
                                                                       usize state_bytes,
                                                                       DeterministicThreadPool& pool,
                                                                       u32 threads) noexcept {
    if (!state || state_bytes == 0u || state_bytes > static_cast<usize>(kCowMaxPages) * kCowPageBytes) {
        return MerkleRoot256{};
    }
    const u32 num_pages = static_cast<u32>((state_bytes + kCowPageBytes - 1u) >> kCowPageShift);
    const u32 num_l1    = (num_pages + kCowL2Entries - 1u) / kCowL2Entries;
    const auto* base    = static_cast<const u8*>(state);

    alignas(64) u64 l1_hashes[kCowL1Entries];
    pool.parallel_for_fast(num_l1, threads, [&](u32 /*wid*/, usize g_idx) noexcept {
        const u32 g     = static_cast<u32>(g_idx);
        const u32 start = g * kCowL2Entries;
        const u32 cnt   = std::min<u32>(kCowL2Entries, num_pages - start);
        alignas(64) u64 group_leaves[kCowL2Entries];
        for (u32 j = 0u; j < cnt; ++j) {
            const u32 p = start + j;
            const usize len = valid_page_bytes(state_bytes, p, num_pages);
            group_leaves[j] = hash_cow_page_4k(base + static_cast<usize>(p) * kCowPageBytes, len);
        }
        l1_hashes[g] = hashL1Group(group_leaves, cnt, g);
    });
    return hashRootFromL1(l1_hashes, num_l1, state_bytes);
}

// =============================================================================
// CowRadixArena
// =============================================================================

CowRadixArena::CowRadixArena() {
    for (auto& c : page_payload_chunks_) c.store(nullptr, std::memory_order_relaxed);
    for (auto& c : page_meta_chunks_)    c.store(nullptr, std::memory_order_relaxed);
    for (auto& c : l2_chunks_)           c.store(nullptr, std::memory_order_relaxed);
    for (auto& c : snap_chunks_)         c.store(nullptr, std::memory_order_relaxed);
}

CowRadixArena::~CowRadixArena() noexcept {
    for (usize i = 0u; i < kMaxSnapChunks; ++i) {
        delete[] snap_chunks_[i].load(std::memory_order_relaxed);
    }
    for (usize i = 0u; i < kMaxL2Chunks; ++i) {
        delete[] l2_chunks_[i].load(std::memory_order_relaxed);
    }
    for (usize i = 0u; i < kMaxPageChunks; ++i) {
        delete[] page_meta_chunks_[i].load(std::memory_order_relaxed);
        free_aligned_64(page_payload_chunks_[i].load(std::memory_order_relaxed));
    }
}

u8* CowRadixArena::pagePayload(u32 page_id) const noexcept {
    u8* chunk = page_payload_chunks_[page_id >> kChunkShift].load(std::memory_order_acquire);
    return chunk + static_cast<usize>(page_id & kChunkMask) * kCowPageBytes;
}

CowRadixArena::PageMeta* CowRadixArena::pageMeta(u32 page_id) const noexcept {
    PageMeta* chunk = page_meta_chunks_[page_id >> kChunkShift].load(std::memory_order_acquire);
    return chunk + (page_id & kChunkMask);
}

CowRadixArena::L2Node* CowRadixArena::l2Node(u32 l2_id) const noexcept {
    L2Node* chunk = l2_chunks_[l2_id >> kChunkShift].load(std::memory_order_acquire);
    return chunk + (l2_id & kChunkMask);
}

CowRadixArena::SnapshotRecord* CowRadixArena::snapRecord(SnapshotId snap_id) const noexcept {
    if (snap_id == kCowInvalidId) return nullptr;
    const u32 gen = snapGenTag(snap_id);
    if (gen == 0u || gen > kSnapGenMax) return nullptr;
    const u32 slot = snapSlotIndex(snap_id);
    const u32 ci   = slot >> kChunkShift;
    if (ci >= kMaxSnapChunks) return nullptr;
    SnapshotRecord* chunk = snap_chunks_[ci].load(std::memory_order_acquire);
    if (!chunk) return nullptr;
    SnapshotRecord* rec = chunk + (slot & kChunkMask);
    if (rec->generation.load(std::memory_order_acquire) != gen) return nullptr;
    return rec;
}

void CowRadixArena::allocatePageIdsLocked(u32 count, u32* out_ids) {
    u32 got = 0u;
    while (got < count && !page_freelist_.empty()) {
        out_ids[got++] = page_freelist_.back();
        page_freelist_.pop_back();
        recycled_pages_.fetch_add(1u, std::memory_order_relaxed);
    }
    while (got < count) {
        const u32 ci = page_next_fresh_ >> kChunkShift;
        if (ci >= kMaxPageChunks) {
            throw std::bad_alloc();
        }
        if (ci >= page_chunks_allocated_) {
            u8* payload_mem    = alloc_aligned_64(static_cast<usize>(kChunkEntries) * kCowPageBytes);
            PageMeta* meta_mem = nullptr;
            try {
                meta_mem = new PageMeta[kChunkEntries];
            } catch (...) {
                free_aligned_64(payload_mem);
                throw;
            }
            page_payload_chunks_[ci].store(payload_mem, std::memory_order_release);
            page_meta_chunks_[ci].store(meta_mem, std::memory_order_release);
            page_chunks_allocated_ = ci + 1u;
        }
        out_ids[got++] = page_next_fresh_++;
    }
    live_pages_.fetch_add(count, std::memory_order_relaxed);
}

void CowRadixArena::allocateL2IdsLocked(u32 count, u32* out_ids) {
    u32 got = 0u;
    while (got < count && !l2_freelist_.empty()) {
        out_ids[got++] = l2_freelist_.back();
        l2_freelist_.pop_back();
        recycled_l2_nodes_.fetch_add(1u, std::memory_order_relaxed);
    }
    while (got < count) {
        const u32 ci = l2_next_fresh_ >> kChunkShift;
        if (ci >= kMaxL2Chunks) {
            throw std::bad_alloc();
        }
        if (ci >= l2_chunks_allocated_) {
            auto* mem = new L2Node[kChunkEntries];
            l2_chunks_[ci].store(mem, std::memory_order_release);
            l2_chunks_allocated_ = ci + 1u;
        }
        out_ids[got++] = l2_next_fresh_++;
    }
    live_l2_nodes_.fetch_add(count, std::memory_order_relaxed);
}

SnapshotId CowRadixArena::allocateSnapshotIdLocked() {
    u32 slot = 0u;
    if (!snap_freelist_.empty()) {
        slot = snap_freelist_.back();
        snap_freelist_.pop_back();
    } else {
        const u32 ci = snap_next_fresh_ >> kChunkShift;
        if (ci >= kMaxSnapChunks) {
            throw std::bad_alloc();
        }
        if (ci >= snap_chunks_allocated_) {
            auto* mem = new SnapshotRecord[kChunkEntries];
            snap_chunks_[ci].store(mem, std::memory_order_release);
            snap_chunks_allocated_ = ci + 1u;
        }
        slot = snap_next_fresh_++;
    }
    SnapshotRecord* chunk = snap_chunks_[slot >> kChunkShift].load(std::memory_order_relaxed);
    SnapshotRecord* rec   = chunk + (slot & kChunkMask);
    const u32 gen         = rec->generation.load(std::memory_order_relaxed);
    return makeSnapshotId(slot, gen);
}

void CowRadixArena::allocateBatch(u32 page_count,
                                  u32* out_pages,
                                  u32 l2_count,
                                  u32* out_l2,
                                  SnapshotId& out_snap) {
    std::lock_guard<std::mutex> lk(alloc_mutex_);
    if (page_count > 0u) allocatePageIdsLocked(page_count, out_pages);
    if (l2_count > 0u)   allocateL2IdsLocked(l2_count, out_l2);
    out_snap = allocateSnapshotIdLocked();
}

void CowRadixArena::reserve(u32 expected_pages, u32 expected_l2_nodes, u32 expected_snapshots) {
    std::lock_guard<std::mutex> lk(alloc_mutex_);
    const u32 page_chunks = std::min<u32>(
        static_cast<u32>(kMaxPageChunks), (expected_pages + kChunkEntries - 1u) >> kChunkShift);
    while (page_chunks_allocated_ < page_chunks) {
        const u32 ci = page_chunks_allocated_;
        u8* payload_mem = alloc_aligned_64(static_cast<usize>(kChunkEntries) * kCowPageBytes);
        // Pre-fault OS pages once during warm-up so hot branch waves incur 0 minor page faults.
        for (usize off = 0u; off < static_cast<usize>(kChunkEntries) * kCowPageBytes; off += kCowPageBytes) {
            payload_mem[off] = 0u;
        }
        PageMeta* meta_mem = nullptr;
        try {
            meta_mem = new PageMeta[kChunkEntries];
        } catch (...) {
            free_aligned_64(payload_mem);
            throw;
        }
        page_payload_chunks_[ci].store(payload_mem, std::memory_order_release);
        page_meta_chunks_[ci].store(meta_mem, std::memory_order_release);
        ++page_chunks_allocated_;
    }

    const u32 l2_chunks = std::min<u32>(
        static_cast<u32>(kMaxL2Chunks), (expected_l2_nodes + kChunkEntries - 1u) >> kChunkShift);
    while (l2_chunks_allocated_ < l2_chunks) {
        const u32 ci = l2_chunks_allocated_;
        auto* mem = new L2Node[kChunkEntries];
        l2_chunks_[ci].store(mem, std::memory_order_release);
        ++l2_chunks_allocated_;
    }

    const u32 snap_chunks = std::min<u32>(
        static_cast<u32>(kMaxSnapChunks), (expected_snapshots + kChunkEntries - 1u) >> kChunkShift);
    while (snap_chunks_allocated_ < snap_chunks) {
        const u32 ci = snap_chunks_allocated_;
        auto* mem = new SnapshotRecord[kChunkEntries];
        snap_chunks_[ci].store(mem, std::memory_order_release);
        ++snap_chunks_allocated_;
    }
}

void CowRadixArena::freePageIdLocked(u32 page_id) {
    page_freelist_.push_back(page_id);
    live_pages_.fetch_sub(1u, std::memory_order_relaxed);
}

void CowRadixArena::freeL2IdLocked(u32 l2_id) {
    l2_freelist_.push_back(l2_id);
    live_l2_nodes_.fetch_sub(1u, std::memory_order_relaxed);
}

SnapshotId CowRadixArena::createBaseSnapshot(const void* state, usize state_bytes, u64 tick) {
    if (!state || state_bytes == 0u || state_bytes > static_cast<usize>(kCowMaxPages) * kCowPageBytes) {
        throw std::invalid_argument("CowRadixArena::createBaseSnapshot: invalid state or size");
    }
    const u32 num_pages = static_cast<u32>((state_bytes + kCowPageBytes - 1u) >> kCowPageShift);
    const u32 num_l2    = (num_pages + kCowL2Entries - 1u) / kCowL2Entries;

    std::vector<u32> page_ids(num_pages);
    std::vector<u32> l2_ids(num_l2);
    SnapshotId snap_id = kCowInvalidId;
    allocateBatch(num_pages, page_ids.data(), num_l2, l2_ids.data(), snap_id);

    auto flat_leaves = std::make_unique<u64[]>(num_pages);
    auto flat_fps    = std::make_unique<PageFingerprint128[]>(num_pages);
    const auto* src = static_cast<const u8*>(state);

    for (u32 p = 0u; p < num_pages; ++p) {
        const u32 pid   = page_ids[p];
        const usize len = valid_page_bytes(state_bytes, p, num_pages);
        u8* dst         = pagePayload(pid);
        std::memcpy(dst, src + static_cast<usize>(p) * kCowPageBytes, len);
        if (len < kCowPageBytes) {
            std::memset(dst + len, 0, kCowPageBytes - len);
        }
        const u64 lh = hash_cow_page_4k(dst, len);
        flat_leaves[p] = lh;
        flat_fps[p]    = simd_page_fingerprint_4k(dst, len);

        PageMeta* pm   = pageMeta(pid);
        pm->leaf_xxh3  = lh;
        pm->epoch_tick = static_cast<u32>(tick);
    }

    alignas(64) u64 l1_hashes[kCowL1Entries];
    SnapshotRecord* rec = snapRecord(snap_id);
    rec->snap_id                = snap_id;
    rec->parent_id              = kCowInvalidId;
    rec->tick                   = tick;
    rec->state_bytes            = static_cast<u32>(state_bytes);
    rec->num_pages              = num_pages;
    rec->num_l2                 = num_l2;
    rec->dirty_count            = num_pages;
    rec->inline_owned_pages_cnt = 0u;
    rec->inline_owned_l2_cnt    = 0u;
    rec->heap_owned_pages       = std::move(page_ids);
    rec->heap_owned_l2          = std::move(l2_ids);

    for (u32 g = 0u; g < num_l2; ++g) {
        const u32 l2id  = rec->heap_owned_l2[g];
        L2Node* node    = l2Node(l2id);
        const u32 start = g * kCowL2Entries;
        const u32 cnt   = std::min<u32>(kCowL2Entries, num_pages - start);
        for (u32 j = 0u; j < cnt; ++j) {
            node->page_ids[j] = rec->heap_owned_pages[start + j];
        }
        for (u32 j = cnt; j < kCowL2Entries; ++j) {
            node->page_ids[j] = kCowInvalidId;
        }
        node->l1_merkle_hash = IncrementalMerkleStateHasher::hashL1Group(&flat_leaves[start], cnt, g);
        rec->l2_node_ids[g]  = l2id;
        l1_hashes[g]         = node->l1_merkle_hash;
    }

    rec->root_256         = IncrementalMerkleStateHasher::hashRootFromL1(l1_hashes, num_l2, state_bytes);
    rec->base_leaf_hashes = std::move(flat_leaves);
    rec->base_page_fps    = std::move(flat_fps);
    rec->ref_count.store(1u, std::memory_order_relaxed);
    rec->handle_alive.store(1u, std::memory_order_release);
    active_snapshots_.fetch_add(1u, std::memory_order_relaxed);
    return snap_id;
}

SnapshotId CowRadixArena::forkSnapshot(SnapshotId parent_id, u64 tick) {
    SnapshotRecord* parent = snapRecord(parent_id);
    if (!parent || parent->handle_alive.load(std::memory_order_acquire) == 0u) {
        throw std::invalid_argument("CowRadixArena::forkSnapshot: invalid parent snapshot");
    }
    SnapshotId snap_id = kCowInvalidId;
    allocateBatch(0u, nullptr, 0u, nullptr, snap_id);

    parent->ref_count.fetch_add(1u, std::memory_order_relaxed);

    SnapshotRecord* rec         = snapRecord(snap_id);
    rec->snap_id                = snap_id;
    rec->parent_id              = parent_id;
    rec->tick                   = tick;
    rec->root_256               = parent->root_256;
    rec->state_bytes            = parent->state_bytes;
    rec->num_pages              = parent->num_pages;
    rec->num_l2                 = parent->num_l2;
    rec->dirty_count            = 0u;
    rec->inline_owned_pages_cnt = 0u;
    rec->inline_owned_l2_cnt    = 0u;
    rec->heap_owned_pages.clear();
    rec->heap_owned_l2.clear();
    rec->base_leaf_hashes.reset();
    rec->base_page_fps.reset();

    std::memcpy(rec->l2_node_ids, parent->l2_node_ids, static_cast<usize>(parent->num_l2) * sizeof(u32));
    rec->ref_count.store(1u, std::memory_order_relaxed);
    rec->handle_alive.store(1u, std::memory_order_release);
    active_snapshots_.fetch_add(1u, std::memory_order_relaxed);
    return snap_id;
}

SnapshotId CowRadixArena::commitPreparedDirty(const SnapshotRecord& parent,
                                              const void* work_state,
                                              const u32* dirty_pages,
                                              const u64* precomputed_leaf_hashes,
                                              usize dirty_count,
                                              u64 tick) {
    if (dirty_count == 0u) {
        return forkSnapshot(parent.snap_id, tick);
    }

    const u32 num_pages   = parent.num_pages;
    const u32 num_l2      = parent.num_l2;
    const usize state_sz  = parent.state_bytes;
    const auto* src_bytes = static_cast<const u8*>(work_state);

    // 1. Deduplicate valid dirty page indices and collect touched L2 groups.
    constexpr usize kStackFastCap = kInlineOwnedCap;
    u32 stack_unique_pages[kStackFastCap];
    u64 stack_unique_hashes[kStackFastCap];
    u32 stack_page_ids[kStackFastCap];
    u32 stack_dirty_groups[kStackFastCap];
    u32 stack_l2_ids[kStackFastCap];
    std::vector<u32> heap_unique_pages;
    std::vector<u64> heap_unique_hashes;
    std::vector<u32> heap_page_ids;
    std::vector<u32> heap_dirty_groups;
    std::vector<u32> heap_l2_ids;

    u32* uniq_pages  = stack_unique_pages;
    u64* uniq_hashes = precomputed_leaf_hashes ? stack_unique_hashes : nullptr;
    if (dirty_count > kStackFastCap) {
        heap_unique_pages.resize(dirty_count);
        uniq_pages = heap_unique_pages.data();
        if (precomputed_leaf_hashes) {
            heap_unique_hashes.resize(dirty_count);
            uniq_hashes = heap_unique_hashes.data();
        }
    }

    usize uniq_count = 0u;
    if (dirty_count <= kStackFastCap) {
        for (usize i = 0u; i < dirty_count; ++i) {
            const u32 p = dirty_pages[i];
            if (p >= num_pages) continue;
            bool dup = false;
            for (usize j = 0u; j < uniq_count; ++j) {
                if (uniq_pages[j] == p) {
                    if (uniq_hashes) uniq_hashes[j] = precomputed_leaf_hashes[i];
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                uniq_pages[uniq_count] = p;
                if (uniq_hashes) uniq_hashes[uniq_count] = precomputed_leaf_hashes[i];
                ++uniq_count;
            }
        }
    } else {
        std::vector<u64> seen_bits((num_pages + 63u) >> 6u, 0ULL);
        for (usize i = 0u; i < dirty_count; ++i) {
            const u32 p = dirty_pages[i];
            if (p >= num_pages) continue;
            const u64 m = 1ULL << (p & 63u);
            if ((seen_bits[p >> 6u] & m) == 0u) {
                seen_bits[p >> 6u] |= m;
                uniq_pages[uniq_count] = p;
                if (uniq_hashes) uniq_hashes[uniq_count] = precomputed_leaf_hashes[i];
                ++uniq_count;
            }
        }
    }

    if (uniq_count == 0u) {
        return forkSnapshot(parent.snap_id, tick);
    }

    u32* new_page_ids = stack_page_ids;
    if (uniq_count > kStackFastCap) {
        heap_page_ids.resize(uniq_count);
        new_page_ids = heap_page_ids.data();
    }

    u64 touched_l2_bits[kCowL1Entries / 64u]{};
    u32 num_touched_l2 = 0u;
    u32* touched_groups = stack_dirty_groups;
    if (uniq_count > kStackFastCap) {
        heap_dirty_groups.resize(std::min<usize>(uniq_count, num_l2));
        touched_groups = heap_dirty_groups.data();
    }

    for (usize i = 0u; i < uniq_count; ++i) {
        const u32 g = uniq_pages[i] / kCowL2Entries;
        const u64 m = 1ULL << (g & 63u);
        if ((touched_l2_bits[g >> 6u] & m) == 0u) {
            touched_l2_bits[g >> 6u] |= m;
            touched_groups[num_touched_l2++] = g;
        }
    }

    u32* new_l2_ids = stack_l2_ids;
    if (num_touched_l2 > kStackFastCap) {
        heap_l2_ids.resize(num_touched_l2);
        new_l2_ids = heap_l2_ids.data();
    }

    // 2. Claim page IDs + L2 IDs + snapshot ID in ONE single brief lock (0 memcpy/hash under lock!)
    SnapshotId snap_id = kCowInvalidId;
    allocateBatch(static_cast<u32>(uniq_count), new_page_ids, num_touched_l2, new_l2_ids, snap_id);

    // Pin parent with ONE single atomic refcount bump (eliminates 1,136 shared page/L2 atomics!)
    snapRecord(parent.snap_id)->ref_count.fetch_add(1u, std::memory_order_relaxed);

    // 3. Copy dirty 4 KiB pages + hash leaves OUTSIDE any lock (100% parallel across workers!)
    for (usize i = 0u; i < uniq_count; ++i) {
        const u32 p     = uniq_pages[i];
        const u32 pid   = new_page_ids[i];
        const usize len = valid_page_bytes(state_sz, p, num_pages);
        u8* dst         = pagePayload(pid);
        std::memcpy(dst, src_bytes + static_cast<usize>(p) * kCowPageBytes, len);
        if (len < kCowPageBytes) {
            std::memset(dst + len, 0, kCowPageBytes - len);
        }
        const u64 lh = uniq_hashes ? uniq_hashes[i] : hash_cow_page_4k(dst, len);
        PageMeta* pm   = pageMeta(pid);
        pm->leaf_xxh3  = lh;
        pm->epoch_tick = static_cast<u32>(tick);
    }

    // 4. Populate SnapshotRecord & clone ONLY touched L2 nodes (zero shared refcount atomics!)
    SnapshotRecord* rec = snapRecord(snap_id);
    rec->snap_id        = snap_id;
    rec->parent_id      = parent.snap_id;
    rec->tick           = tick;
    rec->state_bytes    = parent.state_bytes;
    rec->num_pages      = num_pages;
    rec->num_l2         = num_l2;
    rec->dirty_count    = static_cast<u32>(uniq_count);
    rec->base_leaf_hashes.reset();
    rec->base_page_fps.reset();

    if (uniq_count <= kInlineOwnedCap) {
        rec->inline_owned_pages_cnt = static_cast<u32>(uniq_count);
        std::memcpy(rec->inline_owned_pages, new_page_ids, uniq_count * sizeof(u32));
        rec->heap_owned_pages.clear();
    } else {
        rec->inline_owned_pages_cnt = 0u;
        rec->heap_owned_pages.assign(new_page_ids, new_page_ids + uniq_count);
    }
    if (num_touched_l2 <= kInlineOwnedCap) {
        rec->inline_owned_l2_cnt = num_touched_l2;
        std::memcpy(rec->inline_owned_l2, new_l2_ids, static_cast<usize>(num_touched_l2) * sizeof(u32));
        rec->heap_owned_l2.clear();
    } else {
        rec->inline_owned_l2_cnt = 0u;
        rec->heap_owned_l2.assign(new_l2_ids, new_l2_ids + num_touched_l2);
    }

    std::memcpy(rec->l2_node_ids, parent.l2_node_ids, static_cast<usize>(num_l2) * sizeof(u32));

    for (u32 ti = 0u; ti < num_touched_l2; ++ti) {
        const u32 g          = touched_groups[ti];
        const u32 new_l2id   = new_l2_ids[ti];
        const L2Node* src_l2 = l2Node(parent.l2_node_ids[g]);
        L2Node* dst_l2       = l2Node(new_l2id);
        std::memcpy(dst_l2->page_ids, src_l2->page_ids, sizeof(dst_l2->page_ids));
        rec->l2_node_ids[g]  = new_l2id;
    }

    for (usize i = 0u; i < uniq_count; ++i) {
        const u32 p   = uniq_pages[i];
        const u32 g   = p / kCowL2Entries;
        const u32 off = p % kCowL2Entries;
        l2Node(rec->l2_node_ids[g])->page_ids[off] = new_page_ids[i];
    }

    alignas(64) u64 group_leaves[kCowL2Entries];
    for (u32 ti = 0u; ti < num_touched_l2; ++ti) {
        const u32 g      = touched_groups[ti];
        L2Node* dst_l2   = l2Node(rec->l2_node_ids[g]);
        const u32 start  = g * kCowL2Entries;
        const u32 cnt    = std::min<u32>(kCowL2Entries, num_pages - start);
        for (u32 j = 0u; j < cnt; ++j) {
            group_leaves[j] = pageMeta(dst_l2->page_ids[j])->leaf_xxh3;
        }
        dst_l2->l1_merkle_hash = IncrementalMerkleStateHasher::hashL1Group(group_leaves, cnt, g);
    }

    // 5. Compute exact 2-Level Merkle Root from L2 cached hashes
    alignas(64) u64 l1_hashes[kCowL1Entries];
    for (u32 g = 0u; g < num_l2; ++g) {
        l1_hashes[g] = l2Node(rec->l2_node_ids[g])->l1_merkle_hash;
    }
    rec->root_256 = IncrementalMerkleStateHasher::hashRootFromL1(l1_hashes, num_l2, state_sz);
    rec->ref_count.store(1u, std::memory_order_relaxed);
    rec->handle_alive.store(1u, std::memory_order_release);
    active_snapshots_.fetch_add(1u, std::memory_order_relaxed);
    return snap_id;
}

SnapshotId CowRadixArena::commitDirtySnapshot(SnapshotId parent_id,
                                              const void* work_state,
                                              const u32* dirty_pages,
                                              usize dirty_count,
                                              u64 tick) {
    const SnapshotRecord* parent = snapRecord(parent_id);
    if (!parent || parent->handle_alive.load(std::memory_order_acquire) == 0u || !work_state) {
        throw std::invalid_argument("CowRadixArena::commitDirtySnapshot: invalid arguments");
    }
    return commitPreparedDirty(*parent, work_state, dirty_pages, nullptr, dirty_count, tick);
}

SnapshotId CowRadixArena::commitDirtySnapshot(SnapshotId parent_id,
                                              const void* work_state,
                                              const DirtyPageBitmap& dirty,
                                              u64 tick) {
    if (dirty.dirty_count == 0u) {
        return forkSnapshot(parent_id, tick);
    }
    if (dirty.overflowed == 0u) {
        return commitDirtySnapshot(parent_id, work_state, dirty.dirty_list, dirty.dirty_count, tick);
    }
    const SnapshotRecord* parent = snapRecord(parent_id);
    if (!parent || parent->handle_alive.load(std::memory_order_acquire) == 0u || !work_state) {
        throw std::invalid_argument("CowRadixArena::commitDirtySnapshot: invalid arguments");
    }
    std::vector<u32> pages;
    pages.reserve(dirty.dirty_count);
    const u32 words = (parent->num_pages + 63u) >> 6u;
    for (u32 w = 0u; w < words; ++w) {
        u64 bits = dirty.bits[w];
        while (bits != 0u) {
            const u32 bit = static_cast<u32>(__builtin_ctzll(bits));
            bits &= (bits - 1u);
            const u32 p = (w << 6u) + bit;
            if (p < parent->num_pages) pages.push_back(p);
        }
    }
    return commitPreparedDirty(*parent, work_state, pages.data(), nullptr, pages.size(), tick);
}

SnapshotId CowRadixArena::commitOpaqueSnapshot(SnapshotId parent_id,
                                               const void* work_state,
                                               u64 tick,
                                               std::vector<u32>* out_dirty_pages,
                                               OpaqueScanMode mode) {
    const SnapshotRecord* parent = snapRecord(parent_id);
    if (!parent || parent->handle_alive.load(std::memory_order_acquire) == 0u || !work_state) {
        throw std::invalid_argument("CowRadixArena::commitOpaqueSnapshot: invalid arguments");
    }

    const u32 num_pages   = parent->num_pages;
    const u32 num_l2      = parent->num_l2;
    const usize state_sz  = parent->state_bytes;
    const auto* work_ptr  = static_cast<const u8*>(work_state);

    std::vector<u32> dirty_pages;
    std::vector<u64> dirty_hashes;
    dirty_pages.reserve(64u);
    dirty_hashes.reserve(64u);

    if (mode == OpaqueScanMode::SimdFastScan && parent->base_page_fps) {
        const PageFingerprint128* base_fps = parent->base_page_fps.get();
        for (u32 p = 0u; p < num_pages; ++p) {
            const usize len = valid_page_bytes(state_sz, p, num_pages);
            const u8* wp    = work_ptr + static_cast<usize>(p) * kCowPageBytes;
            if (simd_page_fingerprint_4k(wp, len) != base_fps[p]) {
                const u32 pid = l2Node(parent->l2_node_ids[p / kCowL2Entries])->page_ids[p % kCowL2Entries];
                if (!simd_bytes_equal(wp, pagePayload(pid), len)) {
                    dirty_pages.push_back(p);
                    dirty_hashes.push_back(hash_cow_page_4k(wp, len));
                }
            }
        }
    } else if (mode == OpaqueScanMode::SimdLeafHash && parent->base_leaf_hashes) {
        const u64* base_hashes = parent->base_leaf_hashes.get();
        const u32 full_pages   = (state_sz % kCowPageBytes == 0u) ? num_pages : (num_pages - 1u);
        for (u32 p = 0u; p < full_pages; ++p) {
            const u64 h = hash_cow_page_4k(work_ptr + static_cast<usize>(p) * kCowPageBytes, kCowPageBytes);
            if (h != base_hashes[p]) {
                dirty_pages.push_back(p);
                dirty_hashes.push_back(h);
            }
        }
        if (full_pages < num_pages) {
            const u32 p     = full_pages;
            const usize len = valid_page_bytes(state_sz, p, num_pages);
            const u64 h     = hash_cow_page_4k(work_ptr + static_cast<usize>(p) * kCowPageBytes, len);
            if (h != base_hashes[p]) {
                dirty_pages.push_back(p);
                dirty_hashes.push_back(h);
            }
        }
    } else if (mode == OpaqueScanMode::SimdLeafHash) {
        for (u32 g = 0u; g < num_l2; ++g) {
            const L2Node* l2 = l2Node(parent->l2_node_ids[g]);
            const u32 start  = g * kCowL2Entries;
            const u32 cnt    = std::min<u32>(kCowL2Entries, num_pages - start);
            for (u32 j = 0u; j < cnt; ++j) {
                const u32 p     = start + j;
                const usize len = valid_page_bytes(state_sz, p, num_pages);
                const u64 h     = hash_cow_page_4k(work_ptr + static_cast<usize>(p) * kCowPageBytes, len);
                if (h != pageMeta(l2->page_ids[j])->leaf_xxh3) {
                    dirty_pages.push_back(p);
                    dirty_hashes.push_back(h);
                }
            }
        }
    } else {
        for (u32 g = 0u; g < num_l2; ++g) {
            const L2Node* l2 = l2Node(parent->l2_node_ids[g]);
            const u32 start  = g * kCowL2Entries;
            const u32 cnt    = std::min<u32>(kCowL2Entries, num_pages - start);
            for (u32 j = 0u; j < cnt; ++j) {
                const u32 p       = start + j;
                const usize len   = valid_page_bytes(state_sz, p, num_pages);
                const u8* wp      = work_ptr + static_cast<usize>(p) * kCowPageBytes;
                const u8* bp      = pagePayload(l2->page_ids[j]);
                if (!simd_bytes_equal(wp, bp, len)) {
                    dirty_pages.push_back(p);
                    dirty_hashes.push_back(hash_cow_page_4k(wp, len));
                }
            }
        }
    }

    const SnapshotId sid = commitPreparedDirty(*parent,
                                               work_state,
                                               dirty_pages.data(),
                                               dirty_hashes.data(),
                                               dirty_pages.size(),
                                               tick);
    if (out_dirty_pages) {
        *out_dirty_pages = std::move(dirty_pages);
    }
    return sid;
}

SnapshotId CowRadixArena::commitAndRestoreOpaque(SnapshotId parent_id,
                                                 void* work_state,
                                                 u64 tick,
                                                 u32* out_dirty_count,
                                                 OpaqueScanMode mode) {
    std::vector<u32> dirty_pages;
    const SnapshotId sid = commitOpaqueSnapshot(parent_id, work_state, tick, &dirty_pages, mode);
    if (!dirty_pages.empty()) {
        restoreDirtyPages(parent_id, work_state, dirty_pages.data(), dirty_pages.size());
    }
    if (out_dirty_count) {
        *out_dirty_count = static_cast<u32>(dirty_pages.size());
    }
    return sid;
}

SnapshotId CowRadixArena::finalizePreallocatedDirty(const SnapshotRecord& parent,
                                                    const u32* unique_dirty_pages,
                                                    const u32* preallocated_page_ids,
                                                    usize dirty_count,
                                                    u64 tick) {
    if (dirty_count == 0u) {
        return forkSnapshot(parent.snap_id, tick);
    }

    const u32 num_pages  = parent.num_pages;
    const u32 num_l2     = parent.num_l2;
    const usize state_sz = parent.state_bytes;

    constexpr usize kStackFastCap = kInlineOwnedCap;
    u32 stack_dirty_groups[kStackFastCap];
    u32 stack_l2_ids[kStackFastCap];
    std::vector<u32> heap_dirty_groups;
    std::vector<u32> heap_l2_ids;

    u64 touched_l2_bits[kCowL1Entries / 64u]{};
    u32 num_touched_l2 = 0u;
    u32* touched_groups = stack_dirty_groups;
    if (dirty_count > kStackFastCap) {
        heap_dirty_groups.resize(std::min<usize>(dirty_count, num_l2));
        touched_groups = heap_dirty_groups.data();
    }

    for (usize i = 0u; i < dirty_count; ++i) {
        const u32 g = unique_dirty_pages[i] / kCowL2Entries;
        const u64 m = 1ULL << (g & 63u);
        if ((touched_l2_bits[g >> 6u] & m) == 0u) {
            touched_l2_bits[g >> 6u] |= m;
            touched_groups[num_touched_l2++] = g;
        }
    }

    u32* new_l2_ids = stack_l2_ids;
    if (num_touched_l2 > kStackFastCap) {
        heap_l2_ids.resize(num_touched_l2);
        new_l2_ids = heap_l2_ids.data();
    }

    SnapshotId snap_id = kCowInvalidId;
    allocateBatch(0u, nullptr, num_touched_l2, new_l2_ids, snap_id);
    snapRecord(parent.snap_id)->ref_count.fetch_add(1u, std::memory_order_relaxed);

    SnapshotRecord* rec = snapRecord(snap_id);
    rec->snap_id        = snap_id;
    rec->parent_id      = parent.snap_id;
    rec->tick           = tick;
    rec->state_bytes    = parent.state_bytes;
    rec->num_pages      = num_pages;
    rec->num_l2         = num_l2;
    rec->dirty_count    = static_cast<u32>(dirty_count);
    rec->base_leaf_hashes.reset();
    rec->base_page_fps.reset();

    if (dirty_count <= kInlineOwnedCap) {
        rec->inline_owned_pages_cnt = static_cast<u32>(dirty_count);
        std::memcpy(rec->inline_owned_pages, preallocated_page_ids, dirty_count * sizeof(u32));
        rec->heap_owned_pages.clear();
    } else {
        rec->inline_owned_pages_cnt = 0u;
        rec->heap_owned_pages.assign(preallocated_page_ids, preallocated_page_ids + dirty_count);
    }
    if (num_touched_l2 <= kInlineOwnedCap) {
        rec->inline_owned_l2_cnt = num_touched_l2;
        std::memcpy(rec->inline_owned_l2, new_l2_ids, static_cast<usize>(num_touched_l2) * sizeof(u32));
        rec->heap_owned_l2.clear();
    } else {
        rec->inline_owned_l2_cnt = 0u;
        rec->heap_owned_l2.assign(new_l2_ids, new_l2_ids + num_touched_l2);
    }

    std::memcpy(rec->l2_node_ids, parent.l2_node_ids, static_cast<usize>(num_l2) * sizeof(u32));

    for (u32 ti = 0u; ti < num_touched_l2; ++ti) {
        const u32 g          = touched_groups[ti];
        const u32 new_l2id   = new_l2_ids[ti];
        const L2Node* src_l2 = l2Node(parent.l2_node_ids[g]);
        L2Node* dst_l2       = l2Node(new_l2id);
        std::memcpy(dst_l2->page_ids, src_l2->page_ids, sizeof(dst_l2->page_ids));
        rec->l2_node_ids[g]  = new_l2id;
    }

    for (usize i = 0u; i < dirty_count; ++i) {
        const u32 p   = unique_dirty_pages[i];
        const u32 g   = p / kCowL2Entries;
        const u32 off = p % kCowL2Entries;
        l2Node(rec->l2_node_ids[g])->page_ids[off] = preallocated_page_ids[i];
    }

    alignas(64) u64 group_leaves[kCowL2Entries];
    for (u32 ti = 0u; ti < num_touched_l2; ++ti) {
        const u32 g     = touched_groups[ti];
        L2Node* dst_l2  = l2Node(rec->l2_node_ids[g]);
        const u32 start = g * kCowL2Entries;
        const u32 cnt   = std::min<u32>(kCowL2Entries, num_pages - start);
        for (u32 j = 0u; j < cnt; ++j) {
            group_leaves[j] = pageMeta(dst_l2->page_ids[j])->leaf_xxh3;
        }
        dst_l2->l1_merkle_hash = IncrementalMerkleStateHasher::hashL1Group(group_leaves, cnt, g);
    }

    alignas(64) u64 l1_hashes[kCowL1Entries];
    for (u32 g = 0u; g < num_l2; ++g) {
        l1_hashes[g] = l2Node(rec->l2_node_ids[g])->l1_merkle_hash;
    }
    rec->root_256 = IncrementalMerkleStateHasher::hashRootFromL1(l1_hashes, num_l2, state_sz);
    rec->ref_count.store(1u, std::memory_order_relaxed);
    rec->handle_alive.store(1u, std::memory_order_release);
    active_snapshots_.fetch_add(1u, std::memory_order_relaxed);
    return snap_id;
}

SnapshotId CowRadixArena::commitAndRestoreOpaqueParallel(SnapshotId parent_id,
                                                         void* work_state,
                                                         u64 tick,
                                                         DeterministicThreadPool& pool,
                                                         u32 threads,
                                                         u32* out_dirty_count,
                                                         OpaqueScanMode mode) {
    const SnapshotRecord* parent = snapRecord(parent_id);
    if (!parent || parent->handle_alive.load(std::memory_order_acquire) == 0u || !work_state) {
        throw std::invalid_argument("CowRadixArena::commitAndRestoreOpaqueParallel: invalid arguments");
    }

    const u32 num_pages  = parent->num_pages;
    const usize state_sz = parent->state_bytes;
    auto* work_ptr       = static_cast<u8*>(work_state);
    const u32 eff        = std::clamp<u32>(threads, 1u, std::min<u32>(kThreadPoolMaxWorkers, num_pages));
    if (eff <= 1u) {
        return commitAndRestoreOpaque(parent_id, work_state, tick, out_dirty_count, mode);
    }

    // Minimal POD per-worker buffer (0 vector ctors/dtors per call; rare >32/worker overflow uses shared vector).
    struct alignas(64) LocalDirtyBuf {
        enum : u32 { kCap = 32u };
        u32 count;
        u32 pages[kCap];
        u32 new_pids[kCap];
    };

    LocalDirtyBuf local_bufs[kThreadPoolMaxWorkers];
    std::vector<std::pair<u32, u32>> overflow_pairs;
    std::mutex overflow_mu;

    const u64* base_hashes = (mode == OpaqueScanMode::SimdLeafHash) ? parent->base_leaf_hashes.get() : nullptr;
    const PageFingerprint128* base_fps =
        (mode == OpaqueScanMode::SimdFastScan) ? parent->base_page_fps.get() : nullptr;
    const u32 full_pages = (state_sz % kCowPageBytes == 0u) ? num_pages : (num_pages - 1u);

    // Static L2/L3-affine striping: worker `wid` scans its L2-hot slice [b, e), and for every
    // dirty page immediately copies it to a claimed CoW page frame, hashes it while L1-hot,
    // and restores `work_state` from `parent` IN PARALLEL!
    pool.parallel_for_static_ranges(num_pages, eff, [&](u32 wid, usize b, usize e) {
        LocalDirtyBuf& lb = local_bufs[wid];
        lb.count = 0u;

        auto push_dirty = [&](u32 p, u32 new_pid) {
            if (lb.count < LocalDirtyBuf::kCap) {
                lb.pages[lb.count]    = p;
                lb.new_pids[lb.count] = new_pid;
                ++lb.count;
            } else {
                std::lock_guard<std::mutex> olk(overflow_mu);
                overflow_pairs.emplace_back(p, new_pid);
            }
        };

        auto handle_dirty = [&](u32 p, u8* wp, const u8* bp, usize len, u64 leaf_hash) {
            u32 new_pid = kCowInvalidId;
            {
                std::lock_guard<std::mutex> lk(alloc_mutex_);
                allocatePageIdsLocked(1u, &new_pid);
            }
            u8* dst = pagePayload(new_pid);
            std::memcpy(dst, wp, len);
            if (len < kCowPageBytes) {
                std::memset(dst + len, 0, kCowPageBytes - len);
            }
            PageMeta* pm   = pageMeta(new_pid);
            pm->leaf_xxh3  = leaf_hash;
            pm->epoch_tick = static_cast<u32>(tick);
            // Restore work_state back to parent immediately in parallel while cache line is hot!
            std::memcpy(wp, bp, len);
            push_dirty(p, new_pid);
        };

        if (mode == OpaqueScanMode::SimdFastScan && base_fps) {
            const usize fast_end = std::min<usize>(e, static_cast<usize>(full_pages));
            for (usize p_idx = b; p_idx < fast_end; ++p_idx) {
                const u32 p = static_cast<u32>(p_idx);
                u8* wp      = work_ptr + p_idx * kCowPageBytes;
                if (simd_page_fingerprint_4k(wp, kCowPageBytes) != base_fps[p]) {
                    const u32 g    = p / kCowL2Entries;
                    const u32 off  = p % kCowL2Entries;
                    const u32 bpid = l2Node(parent->l2_node_ids[g])->page_ids[off];
                    const u8* bp   = pagePayload(bpid);
                    if (!simd_page_equal_4k(wp, bp)) {
                        handle_dirty(p, wp, bp, kCowPageBytes, hash_cow_page_4k(wp, kCowPageBytes));
                    }
                }
            }
            for (usize p_idx = std::max<usize>(b, fast_end); p_idx < e; ++p_idx) {
                const u32 p     = static_cast<u32>(p_idx);
                const usize len = valid_page_bytes(state_sz, p, num_pages);
                u8* wp          = work_ptr + p_idx * kCowPageBytes;
                if (simd_page_fingerprint_4k(wp, len) != base_fps[p]) {
                    const u32 g     = p / kCowL2Entries;
                    const u32 off   = p % kCowL2Entries;
                    const u32 bpid  = l2Node(parent->l2_node_ids[g])->page_ids[off];
                    const u8* bp    = pagePayload(bpid);
                    if (!simd_bytes_equal(wp, bp, len)) {
                        handle_dirty(p, wp, bp, len, hash_cow_page_4k(wp, len));
                    }
                }
            }
        } else if (mode == OpaqueScanMode::SimdLeafHash && base_hashes) {
            for (usize p_idx = b; p_idx < e; ++p_idx) {
                const u32 p     = static_cast<u32>(p_idx);
                const usize len = valid_page_bytes(state_sz, p, num_pages);
                u8* wp          = work_ptr + p_idx * kCowPageBytes;
                const u64 h     = hash_cow_page_4k(wp, len);
                if (h != base_hashes[p]) {
                    const u32 g     = p / kCowL2Entries;
                    const u32 off   = p % kCowL2Entries;
                    const u32 bpid  = l2Node(parent->l2_node_ids[g])->page_ids[off];
                    handle_dirty(p, wp, pagePayload(bpid), len, h);
                }
            }
        } else if (mode == OpaqueScanMode::SimdLeafHash) {
            for (usize p_idx = b; p_idx < e; ++p_idx) {
                const u32 p     = static_cast<u32>(p_idx);
                const u32 g     = p / kCowL2Entries;
                const u32 off   = p % kCowL2Entries;
                const u32 bpid  = l2Node(parent->l2_node_ids[g])->page_ids[off];
                const usize len = valid_page_bytes(state_sz, p, num_pages);
                u8* wp          = work_ptr + p_idx * kCowPageBytes;
                const u64 h     = hash_cow_page_4k(wp, len);
                if (h != pageMeta(bpid)->leaf_xxh3) {
                    handle_dirty(p, wp, pagePayload(bpid), len, h);
                }
            }
        } else {
            for (usize p_idx = b; p_idx < e; ++p_idx) {
                const u32 p     = static_cast<u32>(p_idx);
                const u32 g     = p / kCowL2Entries;
                const u32 off   = p % kCowL2Entries;
                const u32 bpid  = l2Node(parent->l2_node_ids[g])->page_ids[off];
                const usize len = valid_page_bytes(state_sz, p, num_pages);
                u8* wp          = work_ptr + p_idx * kCowPageBytes;
                const u8* bp    = pagePayload(bpid);
                if (!simd_bytes_equal(wp, bp, len)) {
                    handle_dirty(p, wp, bp, len, hash_cow_page_4k(wp, len));
                }
            }
        }
    });

    u32 stack_pages[kInlineOwnedCap];
    u32 stack_pids[kInlineOwnedCap];
    std::vector<u32> heap_pages;
    std::vector<u32> heap_pids;

    usize total_dirty = overflow_pairs.size();
    for (u32 w = 0u; w < eff; ++w) {
        total_dirty += local_bufs[w].count;
    }

    u32* d_pages = stack_pages;
    u32* d_pids  = stack_pids;
    if (total_dirty > kInlineOwnedCap) {
        heap_pages.resize(total_dirty);
        heap_pids.resize(total_dirty);
        d_pages = heap_pages.data();
        d_pids  = heap_pids.data();
    }

    usize pos = 0u;
    if (overflow_pairs.empty()) {
        for (u32 w = 0u; w < eff; ++w) {
            const LocalDirtyBuf& lb = local_bufs[w];
            for (u32 i = 0u; i < lb.count; ++i) {
                d_pages[pos] = lb.pages[i];
                d_pids[pos]  = lb.new_pids[i];
                ++pos;
            }
        }
    } else {
        std::vector<std::pair<u32, u32>> merged;
        merged.reserve(total_dirty);
        for (u32 w = 0u; w < eff; ++w) {
            const LocalDirtyBuf& lb = local_bufs[w];
            for (u32 i = 0u; i < lb.count; ++i) {
                merged.emplace_back(lb.pages[i], lb.new_pids[i]);
            }
        }
        merged.insert(merged.end(), overflow_pairs.begin(), overflow_pairs.end());
        std::sort(merged.begin(), merged.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& kv : merged) {
            d_pages[pos] = kv.first;
            d_pids[pos]  = kv.second;
            ++pos;
        }
    }

    const SnapshotId sid = finalizePreallocatedDirty(*parent, d_pages, d_pids, total_dirty, tick);
    if (out_dirty_count) {
        *out_dirty_count = static_cast<u32>(total_dirty);
    }
    return sid;
}

bool CowRadixArena::restoreDirtyPagesChecked(SnapshotId target_id,
                                             void* work_state,
                                             const u32* dirty_pages,
                                             usize dirty_count) const noexcept {
    if (!work_state) return false;
    if (dirty_count > 0u && !dirty_pages) return false;
    const SnapshotRecord* target = snapRecord(target_id);
    if (!target || target->handle_alive.load(std::memory_order_acquire) == 0u) return false;

    const u32 num_pages  = target->num_pages;
    const usize state_sz = target->state_bytes;
    for (usize i = 0u; i < dirty_count; ++i) {
        if (dirty_pages[i] >= num_pages) return false;
    }

    auto* dst_base = static_cast<u8*>(work_state);
    for (usize i = 0u; i < dirty_count; ++i) {
        const u32 p     = dirty_pages[i];
        const u32 g     = p / kCowL2Entries;
        const u32 off   = p % kCowL2Entries;
        const u32 pid   = l2Node(target->l2_node_ids[g])->page_ids[off];
        const usize len = valid_page_bytes(state_sz, p, num_pages);
        std::memcpy(dst_base + static_cast<usize>(p) * kCowPageBytes, pagePayload(pid), len);
    }
    return true;
}

bool CowRadixArena::restoreDirtyPagesChecked(SnapshotId target_id,
                                             void* work_state,
                                             const DirtyPageBitmap& dirty) const noexcept {
    if (!work_state) return false;
    const SnapshotRecord* target = snapRecord(target_id);
    if (!target || target->handle_alive.load(std::memory_order_acquire) == 0u) return false;
    if (dirty.dirty_count == 0u) return true;
    if (dirty.overflowed == 0u) {
        constexpr usize kInlineListCap = sizeof(dirty.dirty_list) / sizeof(dirty.dirty_list[0]);
        if (dirty.dirty_count > kInlineListCap) return false;
        return restoreDirtyPagesChecked(target_id, work_state, dirty.dirty_list, dirty.dirty_count);
    }

    const u32 num_pages  = target->num_pages;
    const usize state_sz = target->state_bytes;
    const u32 words      = (num_pages + 63u) >> 6u;
    constexpr u32 kBitmapWords = static_cast<u32>(sizeof(dirty.bits) / sizeof(dirty.bits[0]));
    if (words > kBitmapWords) return false;

    for (u32 w = 0u; w < words; ++w) {
        u64 bits = dirty.bits[w];
        while (bits != 0u) {
            const u32 bit = static_cast<u32>(__builtin_ctzll(bits));
            bits &= (bits - 1u);
            if ((w << 6u) + bit >= num_pages) return false;
        }
    }
    for (u32 w = words; w < kBitmapWords; ++w) {
        if (dirty.bits[w] != 0u) return false;
    }

    auto* dst_base = static_cast<u8*>(work_state);
    for (u32 w = 0u; w < words; ++w) {
        u64 bits = dirty.bits[w];
        while (bits != 0u) {
            const u32 bit = static_cast<u32>(__builtin_ctzll(bits));
            bits &= (bits - 1u);
            const u32 p     = (w << 6u) + bit;
            const u32 g     = p / kCowL2Entries;
            const u32 off   = p % kCowL2Entries;
            const u32 pid   = l2Node(target->l2_node_ids[g])->page_ids[off];
            const usize len = valid_page_bytes(state_sz, p, num_pages);
            std::memcpy(dst_base + static_cast<usize>(p) * kCowPageBytes, pagePayload(pid), len);
        }
    }
    return true;
}

bool CowRadixArena::restoreFullStateChecked(SnapshotId target_id, void* work_state) const noexcept {
    if (!work_state) return false;
    const SnapshotRecord* target = snapRecord(target_id);
    if (!target || target->handle_alive.load(std::memory_order_acquire) == 0u) return false;

    const u32 num_pages  = target->num_pages;
    const u32 num_l2     = target->num_l2;
    const usize state_sz = target->state_bytes;
    auto* dst_base       = static_cast<u8*>(work_state);

    for (u32 g = 0u; g < num_l2; ++g) {
        const L2Node* l2 = l2Node(target->l2_node_ids[g]);
        const u32 start  = g * kCowL2Entries;
        const u32 cnt    = std::min<u32>(kCowL2Entries, num_pages - start);
        for (u32 j = 0u; j < cnt; ++j) {
            const u32 p     = start + j;
            const usize len = valid_page_bytes(state_sz, p, num_pages);
            std::memcpy(dst_base + static_cast<usize>(p) * kCowPageBytes, pagePayload(l2->page_ids[j]), len);
        }
    }
    return true;
}

void CowRadixArena::restoreDirtyPages(SnapshotId target_id,
                                      void* work_state,
                                      const u32* dirty_pages,
                                      usize dirty_count) const noexcept {
    (void)restoreDirtyPagesChecked(target_id, work_state, dirty_pages, dirty_count);
}

void CowRadixArena::restoreDirtyPages(SnapshotId target_id,
                                      void* work_state,
                                      const DirtyPageBitmap& dirty) const noexcept {
    (void)restoreDirtyPagesChecked(target_id, work_state, dirty);
}

void CowRadixArena::restoreFullState(SnapshotId target_id, void* work_state) const noexcept {
    (void)restoreFullStateChecked(target_id, work_state);
}

void CowRadixArena::decrefSnapshot(SnapshotId snap_id) {
    SnapshotId cur = snap_id;
    while (cur != kCowInvalidId) {
        SnapshotRecord* rec = snapRecord(cur);
        if (!rec) break;
        if (rec->ref_count.fetch_sub(1u, std::memory_order_acq_rel) != 1u) {
            break;
        }
        const SnapshotId parent_id = rec->parent_id;
        const u32        slot      = snapSlotIndex(cur);
        // Advance generation and clear owned metadata BEFORE returning slot to snap_freelist_.
        const u32 old_gen = rec->generation.load(std::memory_order_relaxed);
        rec->generation.store(nextSnapGen(old_gen), std::memory_order_release);
        rec->base_leaf_hashes.reset();
        rec->base_page_fps.reset();
        {
            std::lock_guard<std::mutex> lk(alloc_mutex_);
            for (u32 i = 0u; i < rec->inline_owned_pages_cnt; ++i) {
                freePageIdLocked(rec->inline_owned_pages[i]);
            }
            for (u32 pid : rec->heap_owned_pages) {
                freePageIdLocked(pid);
            }
            for (u32 i = 0u; i < rec->inline_owned_l2_cnt; ++i) {
                freeL2IdLocked(rec->inline_owned_l2[i]);
            }
            for (u32 lid : rec->heap_owned_l2) {
                freeL2IdLocked(lid);
            }
            rec->inline_owned_pages_cnt = 0u;
            rec->inline_owned_l2_cnt    = 0u;
            rec->heap_owned_pages.clear();
            rec->heap_owned_l2.clear();
            snap_freelist_.push_back(slot);
        }
        cur = parent_id;
    }
}

void CowRadixArena::releaseSnapshot(SnapshotId snap_id) {
    SnapshotRecord* rec = snapRecord(snap_id);
    if (!rec) return;
    u32 expected = 1u;
    if (!rec->handle_alive.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel)) {
        return;
    }
    active_snapshots_.fetch_sub(1u, std::memory_order_relaxed);
    decrefSnapshot(snap_id);
}

bool CowRadixArena::isValidSnapshot(SnapshotId snap_id) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    return rec != nullptr && rec->handle_alive.load(std::memory_order_acquire) != 0u;
}

u64 CowRadixArena::merkleRootHash64(SnapshotId snap_id) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    return (rec && rec->handle_alive.load(std::memory_order_acquire)) ? rec->root_256.w[0] : 0u;
}

MerkleRoot256 CowRadixArena::merkleRootHash256(SnapshotId snap_id) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    return (rec && rec->handle_alive.load(std::memory_order_acquire)) ? rec->root_256 : MerkleRoot256{};
}

usize CowRadixArena::snapshotStateBytes(SnapshotId snap_id) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    return (rec && rec->handle_alive.load(std::memory_order_acquire)) ? rec->state_bytes : 0u;
}

u32 CowRadixArena::snapshotNumPages(SnapshotId snap_id) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    return (rec && rec->handle_alive.load(std::memory_order_acquire)) ? rec->num_pages : 0u;
}

u32 CowRadixArena::snapshotDirtyCount(SnapshotId snap_id) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    return (rec && rec->handle_alive.load(std::memory_order_acquire)) ? rec->dirty_count : 0u;
}

bool CowRadixArena::readPage(SnapshotId snap_id,
                             u32 page_index,
                             void* out_buf,
                             usize max_bytes) const noexcept {
    const SnapshotRecord* rec = snapRecord(snap_id);
    if (!rec || rec->handle_alive.load(std::memory_order_acquire) == 0u || !out_buf || page_index >= rec->num_pages) {
        return false;
    }
    const usize len = valid_page_bytes(rec->state_bytes, page_index, rec->num_pages);
    if (max_bytes < len) return false;
    const u32 g   = page_index / kCowL2Entries;
    const u32 off = page_index % kCowL2Entries;
    const u32 pid = l2Node(rec->l2_node_ids[g])->page_ids[off];
    std::memcpy(out_buf, pagePayload(pid), len);
    return true;
}

CowArenaStats CowRadixArena::stats() const noexcept {
    CowArenaStats s{};
    std::lock_guard<std::mutex> lk(alloc_mutex_);
    s.active_snapshots      = active_snapshots_.load(std::memory_order_relaxed);
    s.allocated_pages       = static_cast<u64>(page_chunks_allocated_) * kChunkEntries;
    s.live_pages            = live_pages_.load(std::memory_order_relaxed);
    s.recycled_pages        = recycled_pages_.load(std::memory_order_relaxed);
    s.allocated_l2_nodes    = static_cast<u64>(l2_chunks_allocated_) * kChunkEntries;
    s.live_l2_nodes         = live_l2_nodes_.load(std::memory_order_relaxed);
    s.recycled_l2_nodes     = recycled_l2_nodes_.load(std::memory_order_relaxed);
    s.page_slab_bytes       = s.allocated_pages * kCowPageBytes;
    const u64 page_meta_b   = s.allocated_pages * sizeof(PageMeta);
    const u64 l2_b          = s.allocated_l2_nodes * sizeof(L2Node);
    const u64 snap_b        = static_cast<u64>(snap_chunks_allocated_) * kChunkEntries * sizeof(SnapshotRecord);
    s.metadata_bytes        = page_meta_b + l2_b + snap_b;
    s.total_allocated_bytes = s.page_slab_bytes + s.metadata_bytes;
    return s;
}

} // namespace ae::core
