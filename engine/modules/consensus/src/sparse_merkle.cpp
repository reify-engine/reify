// engine/modules/consensus/src/sparse_merkle.cpp
// Domain-separated binary Sparse Merkle tree (4 KiB pages, depth 16 = 256 MiB address space).

#include "ae/consensus/sparse_merkle.hpp"

#include <algorithm>
#include <cstring>

namespace ae::consensus {

namespace {

inline void setErr(MerkleProofError* out_err, MerkleProofError e) noexcept {
    if (out_err) *out_err = e;
}

bool validateSortedUniquePages(const std::vector<u32>& pages, MerkleProofError* out_err) noexcept {
    if (pages.empty()) {
        setErr(out_err, MerkleProofError::EmptyPageSet);
        return false;
    }
    for (usize i = 0u; i < pages.size(); ++i) {
        if (pages[i] >= kMaxPages) {
            setErr(out_err, MerkleProofError::PageIndexOutOfRange);
            return false;
        }
        if (i > 0u && pages[i] <= pages[i - 1u]) {
            setErr(out_err, MerkleProofError::DuplicateOrUnsortedPages);
            return false;
        }
    }
    return true;
}

} // namespace

const char* merkleProofErrorName(MerkleProofError err) noexcept {
    switch (err) {
        case MerkleProofError::Ok:                       return "Ok";
        case MerkleProofError::EmptyPageSet:             return "EmptyPageSet";
        case MerkleProofError::PageIndexOutOfRange:      return "PageIndexOutOfRange";
        case MerkleProofError::DuplicateOrUnsortedPages: return "DuplicateOrUnsortedPages";
        case MerkleProofError::LeafCountMismatch:        return "LeafCountMismatch";
        case MerkleProofError::NonCanonicalSiblingCount: return "NonCanonicalSiblingCount";
        case MerkleProofError::SiblingNodeIdMismatch:    return "SiblingNodeIdMismatch";
        case MerkleProofError::RootMismatch:             return "RootMismatch";
    }
    return "Unknown";
}

Hash256 hashEmptyLeaf(u32 depth_zero) noexcept {
    u8 buf[5];
    buf[0] = kDomainTagEmptyLeaf;
    buf[1] = static_cast<u8>(depth_zero & 0xFFu);
    buf[2] = static_cast<u8>((depth_zero >> 8u) & 0xFFu);
    buf[3] = static_cast<u8>((depth_zero >> 16u) & 0xFFu);
    buf[4] = static_cast<u8>((depth_zero >> 24u) & 0xFFu);
    return sha256(buf, sizeof(buf));
}

Hash256 hashLeafPage(u32 page_index, const u8* page_bytes_4096) noexcept {
    Sha256Hasher h;
    const u8 hdr[5] = {
        kDomainTagLeaf,
        static_cast<u8>(page_index & 0xFFu),
        static_cast<u8>((page_index >> 8u) & 0xFFu),
        static_cast<u8>((page_index >> 16u) & 0xFFu),
        static_cast<u8>((page_index >> 24u) & 0xFFu),
    };
    h.update(hdr, sizeof(hdr));
    if (page_bytes_4096 != nullptr) {
        h.update(page_bytes_4096, kPageBytes);
    } else {
        alignas(16) static constexpr u8 kZeros[kPageBytes]{};
        h.update(kZeros, kPageBytes);
    }
    return h.finalize();
}

Hash256 hashInternalNode(const Hash256& left, const Hash256& right) noexcept {
    u8 buf[65];
    buf[0] = kDomainTagInternal;
    std::memcpy(buf + 1u, left.bytes.data(), 32u);
    std::memcpy(buf + 33u, right.bytes.data(), 32u);
    return sha256(buf, sizeof(buf));
}

const std::array<Hash256, kTreeDepth + 1u>& canonicalEmptyHashes() noexcept {
    static const std::array<Hash256, kTreeDepth + 1u> kEmpty = []() {
        std::array<Hash256, kTreeDepth + 1u> arr{};
        arr[0] = hashEmptyLeaf(0u);
        for (u32 h = 1u; h <= kTreeDepth; ++h) {
            arr[h] = hashInternalNode(arr[h - 1u], arr[h - 1u]);
        }
        return arr;
    }();
    return kEmpty;
}

bool computeCanonicalSiblingNodeIds(const std::vector<u32>& sorted_unique_pages,
                                    std::vector<u32>& out_sibling_ids,
                                    MerkleProofError* out_err) {
    out_sibling_ids.clear();
    if (!validateSortedUniquePages(sorted_unique_pages, out_err)) {
        return false;
    }

    std::vector<u32> cur;
    cur.reserve(sorted_unique_pages.size());
    for (u32 p : sorted_unique_pages) {
        cur.push_back(kMaxPages + p);
    }

    std::vector<u32> next;
    next.reserve(sorted_unique_pages.size());

    for (u32 level = 0u; level < kTreeDepth; ++level) {
        next.clear();
        usize i = 0u;
        while (i < cur.size()) {
            const u32 n   = cur[i];
            const u32 sib = n ^ 1u;
            if (i + 1u < cur.size() && cur[i + 1u] == sib) {
                next.push_back(n >> 1u);
                i += 2u;
            } else {
                out_sibling_ids.push_back(sib);
                next.push_back(n >> 1u);
                i += 1u;
            }
        }
        cur.swap(next);
    }

    setErr(out_err, MerkleProofError::Ok);
    return true;
}

bool computeRootFromMultiProof(const std::vector<u32>& page_indices,
                               const std::vector<Hash256>& leaf_hashes,
                               const MultiPageMerkleProof& proof,
                               Hash256& out_root,
                               MerkleProofError* out_err) {
    if (!validateSortedUniquePages(page_indices, out_err)) {
        return false;
    }
    if (leaf_hashes.size() != page_indices.size()) {
        setErr(out_err, MerkleProofError::LeafCountMismatch);
        return false;
    }
    if (proof.sibling_node_ids.size() != proof.sibling_hashes.size()) {
        setErr(out_err, MerkleProofError::NonCanonicalSiblingCount);
        return false;
    }

    std::vector<u32>     cur_ids;
    std::vector<Hash256> cur_h = leaf_hashes;
    cur_ids.reserve(page_indices.size());
    for (u32 p : page_indices) {
        cur_ids.push_back(kMaxPages + p);
    }

    std::vector<u32>     next_ids;
    std::vector<Hash256> next_h;
    next_ids.reserve(page_indices.size());
    next_h.reserve(page_indices.size());

    usize sib_cursor = 0u;
    for (u32 level = 0u; level < kTreeDepth; ++level) {
        next_ids.clear();
        next_h.clear();
        usize i = 0u;
        while (i < cur_ids.size()) {
            const u32 n   = cur_ids[i];
            const u32 sib = n ^ 1u;
            Hash256 left{};
            Hash256 right{};
            if (i + 1u < cur_ids.size() && cur_ids[i + 1u] == sib) {
                left  = cur_h[i];
                right = cur_h[i + 1u];
                i += 2u;
            } else {
                if (sib_cursor >= proof.sibling_node_ids.size()) {
                    setErr(out_err, MerkleProofError::NonCanonicalSiblingCount);
                    return false;
                }
                if (proof.sibling_node_ids[sib_cursor] != sib) {
                    setErr(out_err, MerkleProofError::SiblingNodeIdMismatch);
                    return false;
                }
                const Hash256& sh = proof.sibling_hashes[sib_cursor++];
                if ((n & 1u) == 0u) {
                    left  = cur_h[i];
                    right = sh;
                } else {
                    left  = sh;
                    right = cur_h[i];
                }
                i += 1u;
            }
            next_ids.push_back(n >> 1u);
            next_h.push_back(hashInternalNode(left, right));
        }
        cur_ids.swap(next_ids);
        cur_h.swap(next_h);
    }

    if (sib_cursor != proof.sibling_hashes.size() || cur_ids.size() != 1u || cur_ids[0] != 1u) {
        setErr(out_err, MerkleProofError::NonCanonicalSiblingCount);
        return false;
    }

    out_root = cur_h[0];
    setErr(out_err, MerkleProofError::Ok);
    return true;
}

bool verifyMultiProof(const Hash256& expected_root,
                      const std::vector<u32>& page_indices,
                      const std::vector<Hash256>& leaf_hashes,
                      const MultiPageMerkleProof& proof,
                      MerkleProofError* out_err) {
    Hash256 computed{};
    if (!computeRootFromMultiProof(page_indices, leaf_hashes, proof, computed, out_err)) {
        return false;
    }
    if (computed != expected_root) {
        setErr(out_err, MerkleProofError::RootMismatch);
        return false;
    }
    setErr(out_err, MerkleProofError::Ok);
    return true;
}

// =============================================================================
// SparseMerkleTree Implementation
// =============================================================================

SparseMerkleTree::SparseMerkleTree() {
    reset();
}

void SparseMerkleTree::reset() {
    nodes_.clear();
    TrieNode root_node{};
    root_node.hash = canonicalEmptyHashes()[kTreeDepth];
    nodes_.push_back(root_node);
    populated_pages_ = 0u;
}

void SparseMerkleTree::setLeafAndPath(u32 page_index, const Hash256& h, bool is_populated) {
    const auto& empty = canonicalEmptyHashes();
    u32 idx = 0u;
    for (u32 depth = 0u; depth < kTreeDepth; ++depth) {
        const u32 bit = (page_index >> (kTreeDepth - 1u - depth)) & 1u;
        u32 nxt = nodes_[idx].child[bit];
        if (nxt == 0u) {
            nxt = static_cast<u32>(nodes_.size());
            TrieNode child{};
            child.hash = empty[kTreeDepth - 1u - depth];
            nodes_.push_back(child);
            nodes_[idx].child[bit] = nxt;
        }
        idx = nxt;
    }
    const bool was_pop = (nodes_[idx].populated != 0u);
    if (!was_pop && is_populated) {
        ++populated_pages_;
    } else if (was_pop && !is_populated && populated_pages_ > 0u) {
        --populated_pages_;
    }
    nodes_[idx].populated = is_populated ? 1u : 0u;
    nodes_[idx].hash      = h;
}

void SparseMerkleTree::recomputePathForPages(const std::vector<u32>& sorted_unique_pages) {
    if (sorted_unique_pages.empty()) return;
    const auto& empty = canonicalEmptyHashes();

    std::vector<u32> cur;
    cur.reserve(sorted_unique_pages.size());
    for (u32 p : sorted_unique_pages) {
        cur.push_back(kMaxPages + p);
    }

    std::vector<u32> parents;
    parents.reserve(sorted_unique_pages.size());

    for (u32 height = 1u; height <= kTreeDepth; ++height) {
        parents.clear();
        for (u32 n : cur) {
            const u32 parent_id = n >> 1u;
            if (parents.empty() || parents.back() != parent_id) {
                parents.push_back(parent_id);
            }
        }

        const u32 steps = kTreeDepth - height;
        for (u32 parent_id : parents) {
            u32 idx = 0u;
            for (u32 d = 0u; d < steps; ++d) {
                const u32 bit = (parent_id >> (steps - 1u - d)) & 1u;
                idx = nodes_[idx].child[bit];
            }
            const u32 l_idx = nodes_[idx].child[0];
            const u32 r_idx = nodes_[idx].child[1];
            const Hash256& lh = (l_idx != 0u) ? nodes_[l_idx].hash : empty[height - 1u];
            const Hash256& rh = (r_idx != 0u) ? nodes_[r_idx].hash : empty[height - 1u];
            nodes_[idx].hash = hashInternalNode(lh, rh);
        }

        cur.swap(parents);
    }
}

bool SparseMerkleTree::buildFromBuffer(const void* state, usize state_bytes) {
    reset();
    if (state_bytes == 0u) return true;
    if (state == nullptr) return false;

    const usize num_pages_sz = (state_bytes + kPageBytes - 1u) / kPageBytes;
    if (num_pages_sz > kMaxPages) return false;

    const u32 num_pages = static_cast<u32>(num_pages_sz);
    nodes_.reserve(static_cast<usize>(num_pages) * 2u + 32u);

    const auto* bytes = static_cast<const u8*>(state);
    std::vector<u32> pages;
    pages.reserve(num_pages);

    alignas(16) u8 tail_buf[kPageBytes]{};
    for (u32 p = 0u; p < num_pages; ++p) {
        const usize off = static_cast<usize>(p) * kPageBytes;
        const usize rem = state_bytes - off;
        const u8*   ptr = nullptr;
        if (rem >= kPageBytes) {
            ptr = bytes + off;
        } else {
            std::memset(tail_buf, 0, kPageBytes);
            std::memcpy(tail_buf, bytes + off, rem);
            ptr = tail_buf;
        }
        setLeafAndPath(p, hashLeafPage(p, ptr), true);
        pages.push_back(p);
    }
    recomputePathForPages(pages);
    return true;
}

bool SparseMerkleTree::buildFromCowArena(const ae::core::CowRadixArena& arena, ae::core::SnapshotId snap_id) {
    reset();
    if (!arena.isValidSnapshot(snap_id)) return false;

    const usize state_bytes = arena.snapshotStateBytes(snap_id);
    if (state_bytes == 0u) return true;

    const u32 num_pages = arena.snapshotNumPages(snap_id);
    if (num_pages > kMaxPages) return false;

    nodes_.reserve(static_cast<usize>(num_pages) * 2u + 32u);
    std::vector<u32> pages;
    pages.reserve(num_pages);

    alignas(16) u8 page_buf[kPageBytes]{};
    for (u32 p = 0u; p < num_pages; ++p) {
        std::memset(page_buf, 0, kPageBytes);
        if (!arena.readPage(snap_id, p, page_buf, kPageBytes)) {
            reset();
            return false;
        }
        setLeafAndPath(p, hashLeafPage(p, page_buf), true);
        pages.push_back(p);
    }
    recomputePathForPages(pages);
    return true;
}

bool SparseMerkleTree::updateDirtyPages(const void* state,
                                        usize state_bytes,
                                        const u32* dirty_pages,
                                        usize dirty_count) {
    if (dirty_count == 0u) return true;
    if (dirty_pages == nullptr || (state_bytes > 0u && state == nullptr)) return false;

    const usize num_pages_sz = (state_bytes + kPageBytes - 1u) / kPageBytes;
    if (num_pages_sz > kMaxPages) return false;
    const u32 num_pages = static_cast<u32>(num_pages_sz);

    std::vector<u32> sorted(dirty_pages, dirty_pages + dirty_count);
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    // Pre-validate ALL page indices before mutating any leaf so errors leave the tree untouched.
    for (u32 p : sorted) {
        if (p >= num_pages) return false;
    }

    const auto* bytes = static_cast<const u8*>(state);
    alignas(16) u8 tail_buf[kPageBytes]{};
    for (u32 p : sorted) {
        const usize off = static_cast<usize>(p) * kPageBytes;
        const usize rem = state_bytes - off;
        const u8*   ptr = nullptr;
        if (rem >= kPageBytes) {
            ptr = bytes + off;
        } else {
            std::memset(tail_buf, 0, kPageBytes);
            std::memcpy(tail_buf, bytes + off, rem);
            ptr = tail_buf;
        }
        setLeafAndPath(p, hashLeafPage(p, ptr), true);
    }
    recomputePathForPages(sorted);
    return true;
}

bool SparseMerkleTree::updateDirtyPages(const void* state,
                                        usize state_bytes,
                                        const ae::core::DirtyPageBitmap& dirty) {
    if (dirty.dirty_count == 0u) return true;
    if (dirty.overflowed == 0u) {
        return updateDirtyPages(state, state_bytes, dirty.dirty_list, dirty.dirty_count);
    }
    std::vector<u32> pages;
    pages.reserve(dirty.dirty_count);
    for (u32 w = 0u; w < ae::core::DirtyPageBitmap::kBitWords; ++w) {
        u64 word = dirty.bits[w];
        while (word != 0u) {
            const u32 bit = static_cast<u32>(__builtin_ctzll(word));
            const u32 p   = (w << 6u) | bit;
            if (p < dirty.num_pages) {
                pages.push_back(p);
            }
            word &= (word - 1u);
        }
    }
    return updateDirtyPages(state, state_bytes, pages.data(), pages.size());
}

bool SparseMerkleTree::updateDirtyPagePointers(const std::vector<std::pair<u32, const u8*>>& pages) {
    if (pages.empty()) return true;
    std::vector<std::pair<u32, const u8*>> sorted = pages;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<u32> unique_pages;
    unique_pages.reserve(sorted.size());
    const auto& empty = canonicalEmptyHashes();

    // Pre-validate ALL page indices before mutating any leaf so errors leave the tree untouched.
    for (const auto& entry : sorted) {
        if (entry.first >= kMaxPages) return false;
    }

    for (usize i = 0u; i < sorted.size(); ++i) {
        const u32 p = sorted[i].first;
        // Keep last pointer if duplicate page index was provided
        if (i + 1u < sorted.size() && sorted[i + 1u].first == p) continue;
        const u8* ptr = sorted[i].second;
        if (ptr != nullptr) {
            setLeafAndPath(p, hashLeafPage(p, ptr), true);
        } else {
            setLeafAndPath(p, empty[0], false);
        }
        unique_pages.push_back(p);
    }
    recomputePathForPages(unique_pages);
    return true;
}

Hash256 SparseMerkleTree::root() const noexcept {
    return nodes_.empty() ? canonicalEmptyHashes()[kTreeDepth] : nodes_[0].hash;
}

Hash256 SparseMerkleTree::leafHash(u32 page_index) const noexcept {
    if (page_index >= kMaxPages) return canonicalEmptyHashes()[0];
    return nodeHash(kMaxPages + page_index, 0u);
}

Hash256 SparseMerkleTree::nodeHash(u32 heap_node_id, u32 height) const noexcept {
    if (height > kTreeDepth || nodes_.empty()) return canonicalEmptyHashes()[0];
    const u32 steps    = kTreeDepth - height;
    const u32 min_id   = 1u << steps;
    const u32 max_excl = min_id << 1u;
    if (heap_node_id < min_id || heap_node_id >= max_excl) {
        return canonicalEmptyHashes()[height];
    }

    u32 idx = 0u;
    for (u32 d = 0u; d < steps; ++d) {
        const u32 bit = (heap_node_id >> (steps - 1u - d)) & 1u;
        idx = nodes_[idx].child[bit];
        if (idx == 0u) {
            return canonicalEmptyHashes()[height];
        }
    }
    return nodes_[idx].hash;
}

bool SparseMerkleTree::generateMultiProof(const std::vector<u32>& page_indices,
                                          MultiPageMerkleProof& out_proof,
                                          MerkleProofError* out_err) const {
    out_proof = MultiPageMerkleProof{};
    if (!validateSortedUniquePages(page_indices, out_err)) {
        return false;
    }

    out_proof.page_indices = page_indices;

    std::vector<u32> cur;
    cur.reserve(page_indices.size());
    for (u32 p : page_indices) {
        cur.push_back(kMaxPages + p);
    }

    std::vector<u32> next;
    next.reserve(page_indices.size());

    for (u32 level = 0u; level < kTreeDepth; ++level) {
        next.clear();
        usize i = 0u;
        while (i < cur.size()) {
            const u32 n   = cur[i];
            const u32 sib = n ^ 1u;
            if (i + 1u < cur.size() && cur[i + 1u] == sib) {
                next.push_back(n >> 1u);
                i += 2u;
            } else {
                out_proof.sibling_node_ids.push_back(sib);
                out_proof.sibling_hashes.push_back(nodeHash(sib, level));
                next.push_back(n >> 1u);
                i += 1u;
            }
        }
        cur.swap(next);
    }

    setErr(out_err, MerkleProofError::Ok);
    return true;
}

} // namespace ae::consensus
