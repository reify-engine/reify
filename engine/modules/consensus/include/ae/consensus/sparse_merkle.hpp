#pragma once
// ae/consensus/sparse_merkle.hpp — Domain-Separated Binary Sparse Merkle State Tree.
//
// Fixed 4 KiB page granularity over 2^16 = 65,536 pages (256 MiB logical state space),
// matching ae::core::CowRadixArena::kCowMaxPages.
//
// Strict cryptographic domain separation (second-preimage & length-extension defense):
//   - Leaf hash:       SHA256(0x00 || u32_le(page_index) || page_bytes[4096])
//   - Internal hash:   SHA256(0x01 || left_hash[32] || right_hash[32])
//   - Empty leaf hash: SHA256(0x02 || u32_le(depth_zero))  (depth_zero == 0)

#include "ae/consensus/sha256.hpp"
#include "ae/core/cow_arena.hpp"

#include <array>
#include <utility>
#include <vector>

namespace ae::consensus {

inline constexpr u32   kPageBytes          = 4096u;
inline constexpr u32   kPageShift          = 12u;
inline constexpr u32   kTreeDepth          = 16u;
inline constexpr u32   kMaxPages           = 1u << kTreeDepth; // 65,536 pages = 256 MiB
inline constexpr u8    kDomainTagLeaf      = 0x00u;
inline constexpr u8    kDomainTagInternal  = 0x01u;
inline constexpr u8    kDomainTagEmptyLeaf = 0x02u;

static_assert(kPageBytes == ae::core::kCowPageBytes, "SparseMerkle page size must match CowRadixArena");
static_assert(kMaxPages == ae::core::kCowMaxPages, "SparseMerkle address space must match CowRadixArena");

enum class MerkleProofError : u32 {
    Ok = 0u,
    EmptyPageSet,
    PageIndexOutOfRange,
    DuplicateOrUnsortedPages,
    LeafCountMismatch,
    NonCanonicalSiblingCount,
    SiblingNodeIdMismatch,
    RootMismatch,
};

[[nodiscard]] const char* merkleProofErrorName(MerkleProofError err) noexcept;

// Domain-separated cryptographic node hash primitives.
[[nodiscard]] Hash256 hashEmptyLeaf(u32 depth_zero = 0u) noexcept;
[[nodiscard]] Hash256 hashLeafPage(u32 page_index, const u8* page_bytes_4096) noexcept;
[[nodiscard]] Hash256 hashInternalNode(const Hash256& left, const Hash256& right) noexcept;

// Canonical precomputed empty subtree hashes: [0] = empty leaf, [kTreeDepth] = empty tree root.
[[nodiscard]] const std::array<Hash256, kTreeDepth + 1u>& canonicalEmptyHashes() noexcept;

// Deduplicated binary multi-page Merkle proof (canonical bottom-up sibling ordering).
struct MultiPageMerkleProof {
    std::vector<u32>     page_indices;     // strictly ascending unique page indices in [0, kMaxPages)
    std::vector<u32>     sibling_node_ids; // canonical 1-based binary heap node IDs (root = 1)
    std::vector<Hash256> sibling_hashes;   // 1:1 with sibling_node_ids
};

// Validates page index list (non-empty, strictly ascending, unique, < kMaxPages)
// and computes the exact canonical sequence of required sibling heap node IDs.
[[nodiscard]] bool computeCanonicalSiblingNodeIds(const std::vector<u32>& sorted_unique_pages,
                                                  std::vector<u32>& out_sibling_ids,
                                                  MerkleProofError* out_err = nullptr);

// Stateless root reconstruction from leaf hashes + deduplicated multi-proof.
[[nodiscard]] bool computeRootFromMultiProof(const std::vector<u32>& page_indices,
                                             const std::vector<Hash256>& leaf_hashes,
                                             const MultiPageMerkleProof& proof,
                                             Hash256& out_root,
                                             MerkleProofError* out_err = nullptr);

// Stateless multi-proof verification against an authoritative expected root.
[[nodiscard]] bool verifyMultiProof(const Hash256& expected_root,
                                    const std::vector<u32>& page_indices,
                                    const std::vector<Hash256>& leaf_hashes,
                                    const MultiPageMerkleProof& proof,
                                    MerkleProofError* out_err = nullptr);

// Sparse binary Merkle tree storing only populated paths (O(k log N) incremental updates).
class SparseMerkleTree {
public:
    SparseMerkleTree();

    void reset();

    // Builds tree from a contiguous state buffer; pages [0, ceil(state_bytes/4096)) are populated
    // (partial final page zero-padded to 4096B) and pages [num_pages, kMaxPages) remain canonical empty.
    [[nodiscard]] bool buildFromBuffer(const void* state, usize state_bytes);

    // Builds tree directly from an immutable ae::core::CowRadixArena snapshot.
    [[nodiscard]] bool buildFromCowArena(const ae::core::CowRadixArena& arena, ae::core::SnapshotId snap_id);

    // O(k log N) incremental update for a dirty subset of pages from a contiguous state buffer.
    [[nodiscard]] bool updateDirtyPages(const void* state,
                                        usize state_bytes,
                                        const u32* dirty_pages,
                                        usize dirty_count);

    // O(k log N) incremental update using ae::core::DirtyPageBitmap directly.
    [[nodiscard]] bool updateDirtyPages(const void* state,
                                        usize state_bytes,
                                        const ae::core::DirtyPageBitmap& dirty);

    // O(k log N) incremental sparse update with explicit page pointers (nullptr clears page to empty).
    [[nodiscard]] bool updateDirtyPagePointers(const std::vector<std::pair<u32, const u8*>>& pages);

    [[nodiscard]] Hash256 root() const noexcept;
    [[nodiscard]] Hash256 leafHash(u32 page_index) const noexcept;
    [[nodiscard]] Hash256 nodeHash(u32 heap_node_id, u32 height) const noexcept;
    [[nodiscard]] u32     populatedPageCount() const noexcept { return populated_pages_; }

    // Generates a deduplicated canonical MultiPageMerkleProof for `page_indices`
    // (must be non-empty, strictly ascending, unique, and < kMaxPages).
    [[nodiscard]] bool generateMultiProof(const std::vector<u32>& page_indices,
                                          MultiPageMerkleProof& out_proof,
                                          MerkleProofError* out_err = nullptr) const;

private:
    struct TrieNode {
        Hash256 hash{};
        u32     child[2]{0u, 0u};
        u8      populated = 0u;
    };

    void setLeafAndPath(u32 page_index, const Hash256& h, bool is_populated);
    void recomputePathForPages(const std::vector<u32>& sorted_unique_pages);

    std::vector<TrieNode> nodes_;
    u32                   populated_pages_ = 0u;
};

} // namespace ae::consensus
