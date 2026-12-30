#pragma once
// include/ae/core/cow_arena.hpp — Zero-Syscall Sparse Page-Diff / CoW Radix Arena
// & Incremental 2-Level 64-Way Merkle State Hasher (4 KiB logical pages, up to 256 MiB state).
//
// Guarantees:
//   - Zero OS syscalls (no mprotect / SIGSEGV / fork / userfaultfd) -> 0 TLB shootdowns, ASan/UBSan clean.
//   - Fast Path (DirtyPageBitmap): O(k) page commit, O(k) sparse restore, O(k) 2-level Merkle update.
//   - Opaque Fallback Path (no dirty hints): AVX2 / ARM64 NEON SIMD 4 KiB page diff/hash auto-detection.
//   - 0-bit identical Merkle 64-bit & 256-bit roots between Incremental, CoW Arena, and Full-Scan.
//   - Wait-free concurrent reads on immutable snapshots; atomic refcounting + freelist slab recycling.

#include "ae/core/hash.hpp"
#include "ae/core/types.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

namespace ae::core {

class DeterministicThreadPool;

inline constexpr u32   kCowPageShift       = 12u;
inline constexpr usize kCowPageBytes       = 4096u;
inline constexpr u32   kCowL2Entries       = 64u;     // 64 pages = 256 KiB per L2 radix & Merkle L1 node
inline constexpr u32   kCowL1Entries       = 1024u;   // 1024 * 256 KiB = 256 MiB max state (64 MiB+ supported)
inline constexpr u32   kCowMaxPages        = kCowL1Entries * kCowL2Entries; // 65,536 pages
inline constexpr u32   kCowInvalidId       = 0xFFFFFFFFu;

inline constexpr u64   kMerkleL1SeedBase   = 0x4D45524B4C454C31ULL; // "MERKLEL1"
inline constexpr u64   kMerkleRootSeed0    = 0x4D45524B4C455230ULL; // "MERKLER0"
inline constexpr u64   kMerkleRootSeed1    = 0x9E3779B97F4A7C15ULL ^ kMerkleRootSeed0;
inline constexpr u64   kMerkleRootSeed2    = 0xBF58476D1CE4E5B9ULL ^ kMerkleRootSeed0;
inline constexpr u64   kMerkleRootSeed3    = 0x94D049BB133111EBULL ^ kMerkleRootSeed0;

using SnapshotId = u32;

// 256-bit deterministic Merkle state root (zero implicit padding).
struct MerkleRoot256 {
    u64 w[4]{0u, 0u, 0u, 0u};

    [[nodiscard]] constexpr bool operator==(const MerkleRoot256& o) const noexcept {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    [[nodiscard]] constexpr bool operator!=(const MerkleRoot256& o) const noexcept {
        return !(*this == o);
    }
};
AE_ASSERT_DETERMINISTIC_POD(MerkleRoot256);
static_assert(sizeof(MerkleRoot256) == 32, "MerkleRoot256 must be 32B with zero implicit padding");

// 128-bit portable SIMD page fingerprint (16-lane Fletcher-64, 0-bit identical across AVX2/NEON/Scalar).
struct PageFingerprint128 {
    u64 lo = 0u;
    u64 hi = 0u;
    [[nodiscard]] constexpr bool operator==(const PageFingerprint128& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
    [[nodiscard]] constexpr bool operator!=(const PageFingerprint128& o) const noexcept {
        return !(*this == o);
    }
};
AE_ASSERT_DETERMINISTIC_POD(PageFingerprint128);
static_assert(sizeof(PageFingerprint128) == 16, "PageFingerprint128 must be 16B with zero implicit padding");

// Portable 0-bit exact SIMD 4 KiB page comparison & fast 128-bit fingerprint (AVX2 / ARM64 NEON / Scalar).
[[nodiscard]] bool               simd_page_equal_4k(const void* a, const void* b) noexcept;
[[nodiscard]] bool               simd_bytes_equal(const void* a, const void* b, usize len) noexcept;
[[nodiscard]] PageFingerprint128 simd_page_fingerprint_4k(const void* page_data, usize valid_bytes) noexcept;

// Canonical leaf hash of a single logical 4 KiB page (uses C06 SIMD xxh3_64 with seed=0).
[[nodiscard]] inline u64 hash_cow_page_4k(const void* page_data, usize valid_bytes) noexcept {
    return xxh3_64(page_data, valid_bytes, 0ULL);
}

// Zero-syscall per-worker dirty page hint bitmap (covers up to 256 MiB state).
struct alignas(64) DirtyPageBitmap {
    static constexpr usize kBitWords           = kCowMaxPages / 64u; // 1024 words = 8 KiB
    static constexpr usize kInlineDirtyListCap = 4096u;

    u32 num_pages   = 0u;
    u32 dirty_count = 0u;
    u32 overflowed  = 0u;
    u32 _pad0       = 0u;
    u64 bits[kBitWords]{};
    u32 dirty_list[kInlineDirtyListCap]{};

    void init(u32 total_pages) noexcept;
    void reset() noexcept;

    inline void mark_dirty(u32 page_index) noexcept {
        if (page_index >= num_pages) return;
        const u32 word = page_index >> 6u;
        const u64 mask = 1ULL << (page_index & 63u);
        if ((bits[word] & mask) != 0u) return;
        bits[word] |= mask;
        if (dirty_count < kInlineDirtyListCap) {
            dirty_list[dirty_count++] = page_index;
        } else {
            overflowed = 1u;
            ++dirty_count;
        }
    }

    inline void mark_dirty_range(usize byte_offset, usize byte_len) noexcept {
        if (byte_len == 0u || num_pages == 0u) return;
        const u32 first_page = static_cast<u32>(byte_offset >> kCowPageShift);
        const u32 last_page  = static_cast<u32>((byte_offset + byte_len - 1u) >> kCowPageShift);
        const u32 end_page   = (last_page < num_pages) ? last_page : (num_pages - 1u);
        for (u32 p = first_page; p <= end_page; ++p) {
            mark_dirty(p);
        }
    }

    [[nodiscard]] inline bool is_dirty(u32 page_index) const noexcept {
        if (page_index >= num_pages) return false;
        return (bits[page_index >> 6u] & (1ULL << (page_index & 63u))) != 0u;
    }
};

// =============================================================================
// Incremental 2-Level 64-Way Merkle State Hasher
// =============================================================================
class IncrementalMerkleStateHasher {
public:
    IncrementalMerkleStateHasher() = default;

    // Initializes leaf + L1 + root hashes from a full contiguous state buffer.
    void resetFromFullState(const void* state, usize state_bytes);

    // O(k) incremental update for dirty page indices (reads ONLY dirty 4 KiB pages).
    u64 updateDirtyPages(const void* state, const u32* dirty_pages, usize dirty_count) noexcept;
    u64 updateDirtyPages(const void* state, const DirtyPageBitmap& dirty) noexcept;

    // O(k) incremental update when caller already computed dirty leaf hashes.
    u64 updateDirtyLeafHashes(const u32* dirty_pages, const u64* leaf_hashes, usize dirty_count) noexcept;

    [[nodiscard]] u64           merkleRootHash64() const noexcept { return root_256_.w[0]; }
    [[nodiscard]] MerkleRoot256 merkleRootHash256() const noexcept { return root_256_; }
    [[nodiscard]] usize         stateBytes() const noexcept { return state_bytes_; }
    [[nodiscard]] u32           numPages() const noexcept { return num_pages_; }
    [[nodiscard]] u32           numL1Nodes() const noexcept { return num_l1_; }
    [[nodiscard]] u64           leafHash(u32 page_index) const noexcept {
        return (page_index < num_pages_) ? leaf_hashes_[page_index] : 0u;
    }

    // Stateless reference full-scan computations (100% 0-bit identical to incremental updates).
    [[nodiscard]] static u64           computeFullRoot64(const void* state, usize state_bytes) noexcept;
    [[nodiscard]] static MerkleRoot256 computeFullRoot256(const void* state, usize state_bytes) noexcept;
    [[nodiscard]] static MerkleRoot256 computeFullRoot256Parallel(const void* state,
                                                                  usize state_bytes,
                                                                  DeterministicThreadPool& pool,
                                                                  u32 threads) noexcept;

    // Shared 2-level folding helpers used identically by CowRadixArena and IncrementalMerkleStateHasher.
    [[nodiscard]] static u64           hashL1Group(const u64* leaf_hashes, u32 count, u32 group_index) noexcept;
    [[nodiscard]] static MerkleRoot256 hashRootFromL1(const u64* l1_hashes, u32 num_l1, usize state_bytes) noexcept;

private:
    void recomputeDirtyGroupsAndRoot() noexcept;

    usize            state_bytes_ = 0u;
    u32              num_pages_   = 0u;
    u32              num_l1_      = 0u;
    std::vector<u64> leaf_hashes_;
    std::vector<u64> l1_hashes_;
    u64              dirty_l1_bits_[kCowL1Entries / 64u]{}; // 16 words = 128B (covers up to 1024 L1 nodes)
    u32              dirty_l1_list_[kCowL1Entries]{};
    u32              dirty_l1_count_ = 0u;
    MerkleRoot256    root_256_{};
};

// =============================================================================
// Zero-Syscall Sparse Page-Diff / CoW Radix Arena
// =============================================================================
enum class OpaqueScanMode : u32 {
    SimdFastScan  = 0u, // 1-stream AVX2/NEON 16-lane Fletcher-128 scan + exact SIMD verify on dirty pages
    SimdLeafHash  = 1u, // 1-stream AVX2/NEON xxh3_64 per 4 KiB page vs cached leaf hashes
    SimdPageEqual = 2u, // 2-stream AVX2/NEON simd_page_equal_4k exact byte compare
};

struct CowArenaStats {
    u64 active_snapshots      = 0u;
    u64 allocated_pages       = 0u;
    u64 live_pages            = 0u;
    u64 recycled_pages        = 0u;
    u64 allocated_l2_nodes    = 0u;
    u64 live_l2_nodes         = 0u;
    u64 recycled_l2_nodes     = 0u;
    u64 total_allocated_bytes = 0u;
    u64 page_slab_bytes       = 0u;
    u64 metadata_bytes        = 0u;
};
AE_ASSERT_DETERMINISTIC_POD(CowArenaStats);
static_assert(sizeof(CowArenaStats) == 80, "CowArenaStats must have zero implicit padding");

class CowRadixArena {
public:
    CowRadixArena();
    ~CowRadixArena() noexcept;

    CowRadixArena(const CowRadixArena&) = delete;
    CowRadixArena& operator=(const CowRadixArena&) = delete;

    // Optional pre-allocation of slab chunks to eliminate cold OS page faults during hot branch waves.
    void reserve(u32 expected_pages, u32 expected_l2_nodes = 0u, u32 expected_snapshots = 0u);

    // Captures a full base snapshot into immutable 4 KiB page frames + 64-way L2 radix tree.
    [[nodiscard]] SnapshotId createBaseSnapshot(const void* state, usize state_bytes, u64 tick = 0u);

    // O(1) CoW Radix Fork (copies L1 directory + bumps L2 refcounts; 0 page copies).
    [[nodiscard]] SnapshotId forkSnapshot(SnapshotId parent_id, u64 tick);

    // Fast Path: commits ONLY the listed dirty 4 KiB pages into immutable page frames + clones
    // touched L2 radix nodes + computes exact incremental 2-level Merkle root. Thread-safe.
    [[nodiscard]] SnapshotId commitDirtySnapshot(SnapshotId parent_id,
                                                 const void* work_state,
                                                 const u32* dirty_pages,
                                                 usize dirty_count,
                                                 u64 tick);

    [[nodiscard]] SnapshotId commitDirtySnapshot(SnapshotId parent_id,
                                                 const void* work_state,
                                                 const DirtyPageBitmap& dirty,
                                                 u64 tick);

    // Opaque Fallback Path: auto-detects modified 4 KiB pages via SIMD without dirty hints,
    // commits ONLY changed pages into a new CoW snapshot, and optionally returns dirty page indices.
    [[nodiscard]] SnapshotId commitOpaqueSnapshot(SnapshotId parent_id,
                                                  const void* work_state,
                                                  u64 tick,
                                                  std::vector<u32>* out_dirty_pages = nullptr,
                                                  OpaqueScanMode mode = OpaqueScanMode::SimdFastScan);

    // Single-pass Opaque Fallback branch switch: detects changed 4 KiB pages via SIMD, commits
    // ONLY those pages into a new CoW snapshot, and immediately restores ONLY those changed pages
    // in `work_state` back to `parent_id`.
    [[nodiscard]] SnapshotId commitAndRestoreOpaque(SnapshotId parent_id,
                                                    void* work_state,
                                                    u64 tick,
                                                    u32* out_dirty_count = nullptr,
                                                    OpaqueScanMode mode = OpaqueScanMode::SimdFastScan);

    // L2/L3-cache-affine parallel Opaque Fallback branch switch: cooperatively SIMD-scans all 4 KiB
    // pages of a single L3-resident `work_state` across `threads` workers (keeping each worker's page
    // stripe hot in private L2/local CCD L3 cache instead of thrashing DRAM), commits ONLY changed pages
    // into a new CoW snapshot, and immediately restores ONLY those changed pages back to `parent_id`.
    [[nodiscard]] SnapshotId commitAndRestoreOpaqueParallel(SnapshotId parent_id,
                                                            void* work_state,
                                                            u64 tick,
                                                            DeterministicThreadPool& pool,
                                                            u32 threads,
                                                            u32* out_dirty_count = nullptr,
                                                            OpaqueScanMode mode = OpaqueScanMode::SimdFastScan);

    // Zero-syscall O(k) sparse page restore: overwrites ONLY `dirty_pages` in `work_state` from `target_id`.
    [[nodiscard]] bool restoreDirtyPagesChecked(SnapshotId target_id,
                                                void* work_state,
                                                const u32* dirty_pages,
                                                usize dirty_count) const noexcept;

    [[nodiscard]] bool restoreDirtyPagesChecked(SnapshotId target_id,
                                                void* work_state,
                                                const DirtyPageBitmap& dirty) const noexcept;

    // Full materialization of a snapshot into a contiguous buffer (for cold checkout / verification).
    [[nodiscard]] bool restoreFullStateChecked(SnapshotId target_id, void* work_state) const noexcept;

    void restoreDirtyPages(SnapshotId target_id,
                           void* work_state,
                           const u32* dirty_pages,
                           usize dirty_count) const noexcept;

    void restoreDirtyPages(SnapshotId target_id,
                           void* work_state,
                           const DirtyPageBitmap& dirty) const noexcept;

    void restoreFullState(SnapshotId target_id, void* work_state) const noexcept;

    // Releases a snapshot, decrementing atomic refcounts on L2 nodes and page frames and recycling freed slots.
    void releaseSnapshot(SnapshotId snap_id);

    // Read-only queries (wait-free on live immutable snapshots).
    [[nodiscard]] bool          isValidSnapshot(SnapshotId snap_id) const noexcept;
    [[nodiscard]] u64           merkleRootHash64(SnapshotId snap_id) const noexcept;
    [[nodiscard]] MerkleRoot256 merkleRootHash256(SnapshotId snap_id) const noexcept;
    [[nodiscard]] usize         snapshotStateBytes(SnapshotId snap_id) const noexcept;
    [[nodiscard]] u32           snapshotNumPages(SnapshotId snap_id) const noexcept;
    [[nodiscard]] u32           snapshotDirtyCount(SnapshotId snap_id) const noexcept;
    [[nodiscard]] bool          readPage(SnapshotId snap_id,
                                         u32 page_index,
                                         void* out_buf,
                                         usize max_bytes) const noexcept;

    [[nodiscard]] CowArenaStats stats() const noexcept;

private:
    static constexpr u32   kChunkShift     = 10u; // 1024 entries per chunk
    static constexpr u32   kChunkEntries   = 1u << kChunkShift;
    static constexpr u32   kChunkMask      = kChunkEntries - 1u;
    static constexpr usize kMaxPageChunks  = 1024u; // Up to 1,048,576 pages = 4 GiB
    static constexpr usize kMaxL2Chunks    = 1024u; // Up to 1,048,576 L2 nodes
    static constexpr usize kMaxSnapChunks  = 256u;  // Up to 262,144 snapshots

    // Generation-tagged SnapshotId layout: [31..18] = 14-bit generation (1..kSnapGenMax),
    // [17..0] = 18-bit slot index (0..262,143). Never collides with kCowInvalidId (0xFFFFFFFFu).
    static constexpr u32 kSnapSlotBits = 18u;
    static constexpr u32 kSnapSlotMask = (1u << kSnapSlotBits) - 1u;
    static constexpr u32 kSnapGenBits  = 32u - kSnapSlotBits;
    static constexpr u32 kSnapGenMax   = (1u << kSnapGenBits) - 2u;

    static constexpr u32 snapSlotIndex(SnapshotId id) noexcept { return id & kSnapSlotMask; }
    static constexpr u32 snapGenTag(SnapshotId id) noexcept    { return id >> kSnapSlotBits; }
    static constexpr SnapshotId makeSnapshotId(u32 slot, u32 gen) noexcept {
        return (gen << kSnapSlotBits) | (slot & kSnapSlotMask);
    }
    static constexpr u32 nextSnapGen(u32 gen) noexcept {
        return (gen >= kSnapGenMax) ? 1u : (gen + 1u);
    }

    struct PageMeta {
        u64 leaf_xxh3  = 0u;
        u32 epoch_tick = 0u;
        u32 _pad0      = 0u;
    };

    struct L2Node {
        u32 page_ids[kCowL2Entries]{};
        u64 l1_merkle_hash = 0u;
    };

    static constexpr u32 kInlineOwnedCap = 64u;

    struct SnapshotRecord {
        SnapshotId               snap_id                = kCowInvalidId;
        SnapshotId               parent_id              = kCowInvalidId;
        u64                      tick                   = 0u;
        MerkleRoot256            root_256{};
        u32                      state_bytes            = 0u;
        u32                      num_pages              = 0u;
        u32                      num_l2                 = 0u;
        u32                      dirty_count            = 0u;
        std::atomic<u32>         generation{1u};
        std::atomic<u32>         handle_alive{0u};
        std::atomic<u32>         ref_count{0u};
        u32                      inline_owned_pages_cnt = 0u;
        u32                      inline_owned_l2_cnt    = 0u;
        u32                      inline_owned_pages[kInlineOwnedCap]{};
        u32                      inline_owned_l2[kInlineOwnedCap]{};
        u32                      l2_node_ids[kCowL1Entries]{};
        std::vector<u32>                      heap_owned_pages;
        std::vector<u32>                      heap_owned_l2;
        std::unique_ptr<u64[]>                base_leaf_hashes; // Optional flat L2-cached leaf hashes on base snapshots
        std::unique_ptr<PageFingerprint128[]> base_page_fps;    // Optional flat L2-cached 128-bit fast fingerprints
    };

    [[nodiscard]] u8*             pagePayload(u32 page_id) const noexcept;
    [[nodiscard]] PageMeta*       pageMeta(u32 page_id) const noexcept;
    [[nodiscard]] L2Node*         l2Node(u32 l2_id) const noexcept;
    [[nodiscard]] SnapshotRecord* snapRecord(SnapshotId snap_id) const noexcept;

    void allocatePageIdsLocked(u32 count, u32* out_ids);
    void allocateL2IdsLocked(u32 count, u32* out_ids);
    SnapshotId allocateSnapshotIdLocked();
    void allocateBatch(u32 page_count, u32* out_pages, u32 l2_count, u32* out_l2, SnapshotId& out_snap);
    void freePageIdLocked(u32 page_id);
    void freeL2IdLocked(u32 l2_id);
    void decrefSnapshot(SnapshotId snap_id);

    SnapshotId commitPreparedDirty(const SnapshotRecord& parent,
                                   const void* work_state,
                                   const u32* dirty_pages,
                                   const u64* precomputed_leaf_hashes,
                                   usize dirty_count,
                                   u64 tick);

    SnapshotId finalizePreallocatedDirty(const SnapshotRecord& parent,
                                         const u32* unique_dirty_pages,
                                         const u32* preallocated_page_ids,
                                         usize dirty_count,
                                         u64 tick);

    // Wait-free stable chunk pointer tables (allocated lazily on demand, freed in ~CowRadixArena).
    std::array<std::atomic<u8*>,             kMaxPageChunks> page_payload_chunks_{};
    std::array<std::atomic<PageMeta*>,       kMaxPageChunks> page_meta_chunks_{};
    std::array<std::atomic<L2Node*>,         kMaxL2Chunks>   l2_chunks_{};
    std::array<std::atomic<SnapshotRecord*>, kMaxSnapChunks> snap_chunks_{};

    mutable std::mutex alloc_mutex_;
    u32                page_chunks_allocated_ = 0u;
    u32                page_next_fresh_       = 0u;
    std::vector<u32>   page_freelist_;

    u32                l2_chunks_allocated_   = 0u;
    u32                l2_next_fresh_         = 0u;
    std::vector<u32>   l2_freelist_;

    u32                snap_chunks_allocated_ = 0u;
    u32                snap_next_fresh_       = 0u;
    std::vector<u32>   snap_freelist_;

    std::atomic<u64>   active_snapshots_{0u};
    std::atomic<u64>   live_pages_{0u};
    std::atomic<u64>   recycled_pages_{0u};
    std::atomic<u64>   live_l2_nodes_{0u};
    std::atomic<u64>   recycled_l2_nodes_{0u};
};

} // namespace ae::core
