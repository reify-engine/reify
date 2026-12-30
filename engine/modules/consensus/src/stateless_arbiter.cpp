// engine/modules/consensus/src/stateless_arbiter.cpp
// 0-byte world RAM stateless transition verifier, isolated SparsePageOverlay, and bounds-checked binary codec.

#include "ae/consensus/stateless_arbiter.hpp"

#include <algorithm>
#include <cstring>

namespace ae::consensus {

namespace {

inline void setErr(WitnessVerifyError* out_err, WitnessVerifyError e) noexcept {
    if (out_err) *out_err = e;
}

void writeU32Le(std::vector<u8>& dst, u32 v) {
    dst.push_back(static_cast<u8>(v & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
    dst.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void writeU64Le(std::vector<u8>& dst, u64 v) {
    for (u32 i = 0u; i < 8u; ++i) {
        dst.push_back(static_cast<u8>((v >> (i * 8u)) & 0xFFu));
    }
}

bool readU32Le(const u8* data, usize len, usize& cursor, u32& out) noexcept {
    if (cursor > len || len - cursor < 4u) return false;
    out = static_cast<u32>(data[cursor + 0u]) |
          (static_cast<u32>(data[cursor + 1u]) << 8u) |
          (static_cast<u32>(data[cursor + 2u]) << 16u) |
          (static_cast<u32>(data[cursor + 3u]) << 24u);
    cursor += 4u;
    return true;
}

bool readU64Le(const u8* data, usize len, usize& cursor, u64& out) noexcept {
    if (cursor > len || len - cursor < 8u) return false;
    u64 v = 0u;
    for (u32 i = 0u; i < 8u; ++i) {
        v |= (static_cast<u64>(data[cursor + i]) << (i * 8u));
    }
    cursor += 8u;
    out = v;
    return true;
}

bool readBytesChecked(const u8* data, usize len, usize& cursor, u8* dst, usize count) noexcept {
    if (cursor > len || len - cursor < count) return false;
    if (count > 0u) {
        std::memcpy(dst, data + cursor, count);
    }
    cursor += count;
    return true;
}

WitnessVerifyError validatePacketStructure(const TransitionWitnessPacket& packet) {
    if (packet.input_frame.size() > kMaxInputFrameBytes) {
        return WitnessVerifyError::PacketLimitExceeded;
    }
    if (packet.page_indices.empty()) {
        return WitnessVerifyError::EmptyPageSet;
    }
    if (packet.page_indices.size() > kMaxWitnessPages) {
        return WitnessVerifyError::PacketLimitExceeded;
    }
    for (usize i = 0u; i < packet.page_indices.size(); ++i) {
        if (packet.page_indices[i] >= kMaxPages) {
            return WitnessVerifyError::PageIndexOutOfRange;
        }
        if (i > 0u && packet.page_indices[i] <= packet.page_indices[i - 1u]) {
            return WitnessVerifyError::DuplicateOrUnsortedPages;
        }
    }
    if (packet.pre_pages_raw.size() != packet.page_indices.size() * kPageBytes) {
        return WitnessVerifyError::PagePayloadSizeMismatch;
    }
    if (packet.pre_proof.page_indices != packet.page_indices) {
        return WitnessVerifyError::NonCanonicalProofNodeCount;
    }
    if (packet.pre_proof.sibling_node_ids.size() != packet.pre_proof.sibling_hashes.size()) {
        return WitnessVerifyError::NonCanonicalProofNodeCount;
    }
    std::vector<u32> expected_sibs;
    MerkleProofError mp_err = MerkleProofError::Ok;
    if (!computeCanonicalSiblingNodeIds(packet.page_indices, expected_sibs, &mp_err)) {
        return WitnessVerifyError::NonCanonicalProofNodeCount;
    }
    if (packet.pre_proof.sibling_node_ids != expected_sibs) {
        return WitnessVerifyError::NonCanonicalProofNodeCount;
    }
    return WitnessVerifyError::Ok;
}

} // namespace

const char* witnessVerifyErrorName(WitnessVerifyError err) noexcept {
    switch (err) {
        case WitnessVerifyError::Ok:                         return "Ok";
        case WitnessVerifyError::NullStepCallback:           return "NullStepCallback";
        case WitnessVerifyError::TickMismatch:               return "TickMismatch";
        case WitnessVerifyError::RulesDigestMismatch:        return "RulesDigestMismatch";
        case WitnessVerifyError::SessionIdMismatch:          return "SessionIdMismatch";
        case WitnessVerifyError::StateBytesMismatch:         return "StateBytesMismatch";
        case WitnessVerifyError::InputDigestMismatch:        return "InputDigestMismatch";
        case WitnessVerifyError::EmptyPageSet:               return "EmptyPageSet";
        case WitnessVerifyError::PageIndexOutOfRange:        return "PageIndexOutOfRange";
        case WitnessVerifyError::DuplicateOrUnsortedPages:   return "DuplicateOrUnsortedPages";
        case WitnessVerifyError::PagePayloadSizeMismatch:    return "PagePayloadSizeMismatch";
        case WitnessVerifyError::NonCanonicalProofNodeCount: return "NonCanonicalProofNodeCount";
        case WitnessVerifyError::PreRootMismatch:            return "PreRootMismatch";
        case WitnessVerifyError::UnwitnessedPageFault:       return "UnwitnessedPageFault";
        case WitnessVerifyError::UnusedWitnessPage:          return "UnusedWitnessPage";
        case WitnessVerifyError::StepExecutionFailed:        return "StepExecutionFailed";
        case WitnessVerifyError::PostRootMismatch:           return "PostRootMismatch";
        case WitnessVerifyError::PacketBadMagicOrVersion:    return "PacketBadMagicOrVersion";
        case WitnessVerifyError::PacketTruncated:            return "PacketTruncated";
        case WitnessVerifyError::PacketTrailingGarbage:      return "PacketTrailingGarbage";
        case WitnessVerifyError::PacketLimitExceeded:        return "PacketLimitExceeded";
    }
    return "Unknown";
}

// =============================================================================
// Binary Wire Codec (Canonical Little-Endian, Zero UB on Hostile Payloads)
// =============================================================================

bool serializeTransitionWitness(const TransitionWitnessPacket& packet,
                                std::vector<u8>& out_bytes,
                                WitnessVerifyError* out_err) {
    out_bytes.clear();
    const WitnessVerifyError verr = validatePacketStructure(packet);
    if (verr != WitnessVerifyError::Ok) {
        setErr(out_err, verr);
        return false;
    }

    const usize total_size =
        kWitnessWireHeaderBytes +
        packet.input_frame.size() +
        packet.page_indices.size() * 4u +
        packet.pre_pages_raw.size() +
        packet.pre_proof.sibling_node_ids.size() * 4u +
        packet.pre_proof.sibling_hashes.size() * 32u;

    out_bytes.reserve(total_size);
    writeU32Le(out_bytes, kWitnessWireMagic);
    writeU32Le(out_bytes, kWitnessWireVersion);
    writeU64Le(out_bytes, packet.pre_tick);
    writeU64Le(out_bytes, packet.rules_digest);
    writeU64Le(out_bytes, packet.session_id);
    writeU64Le(out_bytes, packet.state_bytes);
    out_bytes.insert(out_bytes.end(),
                     packet.claimed_post_root.bytes.begin(),
                     packet.claimed_post_root.bytes.end());
    writeU32Le(out_bytes, static_cast<u32>(packet.input_frame.size()));
    writeU32Le(out_bytes, static_cast<u32>(packet.page_indices.size()));
    writeU32Le(out_bytes, static_cast<u32>(packet.pre_proof.sibling_hashes.size()));

    if (!packet.input_frame.empty()) {
        out_bytes.insert(out_bytes.end(), packet.input_frame.begin(), packet.input_frame.end());
    }
    for (u32 p : packet.page_indices) {
        writeU32Le(out_bytes, p);
    }
    if (!packet.pre_pages_raw.empty()) {
        out_bytes.insert(out_bytes.end(), packet.pre_pages_raw.begin(), packet.pre_pages_raw.end());
    }
    for (u32 sid : packet.pre_proof.sibling_node_ids) {
        writeU32Le(out_bytes, sid);
    }
    for (const Hash256& sh : packet.pre_proof.sibling_hashes) {
        out_bytes.insert(out_bytes.end(), sh.bytes.begin(), sh.bytes.end());
    }

    setErr(out_err, WitnessVerifyError::Ok);
    return true;
}

bool deserializeTransitionWitness(const u8* data,
                                  usize len,
                                  TransitionWitnessPacket& out_packet,
                                  WitnessVerifyError* out_err) {
    out_packet = TransitionWitnessPacket{};
    if (data == nullptr || len < kWitnessWireHeaderBytes) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }

    usize cursor = 0u;
    u32 magic = 0u, version = 0u;
    if (!readU32Le(data, len, cursor, magic) || !readU32Le(data, len, cursor, version)) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }
    if (magic != kWitnessWireMagic || version != kWitnessWireVersion) {
        setErr(out_err, WitnessVerifyError::PacketBadMagicOrVersion);
        return false;
    }

    TransitionWitnessPacket pkt{};
    if (!readU64Le(data, len, cursor, pkt.pre_tick) ||
        !readU64Le(data, len, cursor, pkt.rules_digest) ||
        !readU64Le(data, len, cursor, pkt.session_id) ||
        !readU64Le(data, len, cursor, pkt.state_bytes) ||
        !readBytesChecked(data, len, cursor, pkt.claimed_post_root.bytes.data(), 32u)) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }

    u32 input_len = 0u, page_count = 0u, sibling_count = 0u;
    if (!readU32Le(data, len, cursor, input_len) ||
        !readU32Le(data, len, cursor, page_count) ||
        !readU32Le(data, len, cursor, sibling_count)) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }

    if (input_len > kMaxInputFrameBytes || page_count > kMaxWitnessPages || sibling_count > kMaxWitnessSiblings) {
        setErr(out_err, WitnessVerifyError::PacketLimitExceeded);
        return false;
    }
    if (page_count == 0u) {
        setErr(out_err, WitnessVerifyError::EmptyPageSet);
        return false;
    }

    // Overflow-safe exact payload size check BEFORE allocating large buffers
    const usize expected_body =
        static_cast<usize>(input_len) +
        static_cast<usize>(page_count) * (4u + kPageBytes) +
        static_cast<usize>(sibling_count) * (4u + 32u);
    const usize remaining = len - cursor;
    if (remaining < expected_body) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }
    if (remaining > expected_body) {
        setErr(out_err, WitnessVerifyError::PacketTrailingGarbage);
        return false;
    }

    pkt.input_frame.resize(input_len);
    if (!readBytesChecked(data, len, cursor, pkt.input_frame.data(), input_len)) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }

    pkt.page_indices.resize(page_count);
    for (u32 i = 0u; i < page_count; ++i) {
        if (!readU32Le(data, len, cursor, pkt.page_indices[i])) {
            setErr(out_err, WitnessVerifyError::PacketTruncated);
            return false;
        }
        if (pkt.page_indices[i] >= kMaxPages) {
            setErr(out_err, WitnessVerifyError::PageIndexOutOfRange);
            return false;
        }
        if (i > 0u && pkt.page_indices[i] <= pkt.page_indices[i - 1u]) {
            setErr(out_err, WitnessVerifyError::DuplicateOrUnsortedPages);
            return false;
        }
    }

    pkt.pre_pages_raw.resize(static_cast<usize>(page_count) * kPageBytes);
    if (!readBytesChecked(data, len, cursor, pkt.pre_pages_raw.data(), pkt.pre_pages_raw.size())) {
        setErr(out_err, WitnessVerifyError::PacketTruncated);
        return false;
    }

    pkt.pre_proof.page_indices = pkt.page_indices;
    pkt.pre_proof.sibling_node_ids.resize(sibling_count);
    for (u32 i = 0u; i < sibling_count; ++i) {
        if (!readU32Le(data, len, cursor, pkt.pre_proof.sibling_node_ids[i])) {
            setErr(out_err, WitnessVerifyError::PacketTruncated);
            return false;
        }
    }

    pkt.pre_proof.sibling_hashes.resize(sibling_count);
    for (u32 i = 0u; i < sibling_count; ++i) {
        if (!readBytesChecked(data, len, cursor, pkt.pre_proof.sibling_hashes[i].bytes.data(), 32u)) {
            setErr(out_err, WitnessVerifyError::PacketTruncated);
            return false;
        }
    }

    // Validate canonical sibling node structure immediately upon deserialization
    std::vector<u32> expected_sibs;
    MerkleProofError mp_err = MerkleProofError::Ok;
    if (!computeCanonicalSiblingNodeIds(pkt.page_indices, expected_sibs, &mp_err) ||
        pkt.pre_proof.sibling_node_ids != expected_sibs) {
        setErr(out_err, WitnessVerifyError::NonCanonicalProofNodeCount);
        return false;
    }

    out_packet = std::move(pkt);
    setErr(out_err, WitnessVerifyError::Ok);
    return true;
}

// =============================================================================
// SparsePageOverlay Implementation
// =============================================================================

void SparsePageOverlay::initFromWitness(const std::vector<u32>& sorted_unique_pages,
                                        const u8* pre_pages_raw,
                                        usize raw_len,
                                        usize state_bytes) {
    tracking_mode_       = false;
    faulted_             = false;
    fault_page_          = 0xFFFFFFFFu;
    full_state_          = nullptr;
    full_state_bytes_    = 0u;
    full_num_pages_      = 0u;
    witness_state_bytes_ = state_bytes;
    touched_pages_.clear();

    page_indices_ = sorted_unique_pages;
    page_storage_.assign(pre_pages_raw, pre_pages_raw + raw_len);
    dirty_flags_.assign(sorted_unique_pages.size(), 0u);
    accessed_flags_.assign(sorted_unique_pages.size(), 0u);
}

void SparsePageOverlay::initTrackingFullState(void* full_state, usize state_bytes) {
    tracking_mode_       = true;
    faulted_             = false;
    fault_page_          = 0xFFFFFFFFu;
    full_state_          = static_cast<u8*>(full_state);
    full_state_bytes_    = state_bytes;
    full_num_pages_      = static_cast<u32>((state_bytes + kPageBytes - 1u) / kPageBytes);
    witness_state_bytes_ = 0u;
    page_indices_.clear();
    page_storage_.clear();
    dirty_flags_.clear();
    accessed_flags_.clear();
    touched_pages_.clear();
}

usize SparsePageOverlay::findSlot(u32 page_index) const noexcept {
    auto it = std::lower_bound(page_indices_.begin(), page_indices_.end(), page_index);
    if (it == page_indices_.end() || *it != page_index) {
        return static_cast<usize>(-1);
    }
    return static_cast<usize>(it - page_indices_.begin());
}

void SparsePageOverlay::recordTouched(u32 page_index) {
    if (std::find(touched_pages_.begin(), touched_pages_.end(), page_index) == touched_pages_.end()) {
        touched_pages_.push_back(page_index);
    }
}

const u8* SparsePageOverlay::readPage(u32 page_index) noexcept {
    if (faulted_) return nullptr;
    if (tracking_mode_) {
        if (page_index >= full_num_pages_ || full_state_ == nullptr) {
            faulted_    = true;
            fault_page_ = page_index;
            return nullptr;
        }
        // Only return direct 4 KiB pointer when full 4 KiB is backed
        if ((static_cast<usize>(page_index) + 1u) * kPageBytes > full_state_bytes_) {
            faulted_    = true;
            fault_page_ = page_index;
            return nullptr;
        }
        recordTouched(page_index);
        return full_state_ + static_cast<usize>(page_index) * kPageBytes;
    }

    if (witness_state_bytes_ > 0u &&
        (static_cast<usize>(page_index) + 1u) * kPageBytes > witness_state_bytes_) {
        faulted_    = true;
        fault_page_ = page_index;
        return nullptr;
    }
    const usize slot = findSlot(page_index);
    if (slot == static_cast<usize>(-1)) {
        faulted_    = true;
        fault_page_ = page_index;
        return nullptr;
    }
    accessed_flags_[slot] = 1u;
    return page_storage_.data() + slot * kPageBytes;
}

u8* SparsePageOverlay::writePage(u32 page_index) noexcept {
    if (faulted_) return nullptr;
    if (tracking_mode_) {
        if (page_index >= full_num_pages_ || full_state_ == nullptr) {
            faulted_    = true;
            fault_page_ = page_index;
            return nullptr;
        }
        if ((static_cast<usize>(page_index) + 1u) * kPageBytes > full_state_bytes_) {
            faulted_    = true;
            fault_page_ = page_index;
            return nullptr;
        }
        recordTouched(page_index);
        return full_state_ + static_cast<usize>(page_index) * kPageBytes;
    }

    if (witness_state_bytes_ > 0u &&
        (static_cast<usize>(page_index) + 1u) * kPageBytes > witness_state_bytes_) {
        faulted_    = true;
        fault_page_ = page_index;
        return nullptr;
    }
    const usize slot = findSlot(page_index);
    if (slot == static_cast<usize>(-1)) {
        faulted_    = true;
        fault_page_ = page_index;
        return nullptr;
    }
    accessed_flags_[slot] = 1u;
    dirty_flags_[slot]    = 1u;
    return page_storage_.data() + slot * kPageBytes;
}

bool SparsePageOverlay::readBytes(usize byte_offset, void* dst, usize len) noexcept {
    if (faulted_) return false;
    if (len == 0u) return true;
    if (dst == nullptr || byte_offset + len < byte_offset) {
        faulted_    = true;
        fault_page_ = 0xFFFFFFFFu;
        return false;
    }

    const usize end_byte   = byte_offset + len - 1u;
    const usize first_page = byte_offset >> kPageShift;
    const usize last_page  = end_byte >> kPageShift;
    if (last_page >= kMaxPages) {
        faulted_    = true;
        fault_page_ = static_cast<u32>(last_page);
        return false;
    }

    if (tracking_mode_) {
        if (full_state_ == nullptr || byte_offset + len > full_state_bytes_) {
            faulted_    = true;
            fault_page_ = static_cast<u32>(last_page);
            return false;
        }
        for (usize p = first_page; p <= last_page; ++p) {
            recordTouched(static_cast<u32>(p));
        }
        std::memcpy(dst, full_state_ + byte_offset, len);
        return true;
    }

    if (witness_state_bytes_ > 0u && byte_offset + len > witness_state_bytes_) {
        faulted_    = true;
        fault_page_ = static_cast<u32>(last_page);
        return false;
    }

    auto* out = static_cast<u8*>(dst);
    usize cur_off = byte_offset;
    usize copied  = 0u;
    while (copied < len) {
        const u32   p     = static_cast<u32>(cur_off >> kPageShift);
        const usize in_pg = cur_off & (kPageBytes - 1u);
        const usize chunk = std::min<usize>(len - copied, kPageBytes - in_pg);
        const usize slot  = findSlot(p);
        if (slot == static_cast<usize>(-1)) {
            faulted_    = true;
            fault_page_ = p;
            return false;
        }
        accessed_flags_[slot] = 1u;
        std::memcpy(out + copied, page_storage_.data() + slot * kPageBytes + in_pg, chunk);
        cur_off += chunk;
        copied  += chunk;
    }
    return true;
}

bool SparsePageOverlay::writeBytes(usize byte_offset, const void* src, usize len) noexcept {
    if (faulted_) return false;
    if (len == 0u) return true;
    if (src == nullptr || byte_offset + len < byte_offset) {
        faulted_    = true;
        fault_page_ = 0xFFFFFFFFu;
        return false;
    }

    const usize end_byte   = byte_offset + len - 1u;
    const usize first_page = byte_offset >> kPageShift;
    const usize last_page  = end_byte >> kPageShift;
    if (last_page >= kMaxPages) {
        faulted_    = true;
        fault_page_ = static_cast<u32>(last_page);
        return false;
    }

    if (tracking_mode_) {
        if (full_state_ == nullptr || byte_offset + len > full_state_bytes_) {
            faulted_    = true;
            fault_page_ = static_cast<u32>(last_page);
            return false;
        }
        for (usize p = first_page; p <= last_page; ++p) {
            recordTouched(static_cast<u32>(p));
        }
        std::memcpy(full_state_ + byte_offset, src, len);
        return true;
    }

    if (witness_state_bytes_ > 0u && byte_offset + len > witness_state_bytes_) {
        faulted_    = true;
        fault_page_ = static_cast<u32>(last_page);
        return false;
    }

    // Atomic pre-check: ensure ALL spanned pages exist before mutating any byte
    for (usize p = first_page; p <= last_page; ++p) {
        if (findSlot(static_cast<u32>(p)) == static_cast<usize>(-1)) {
            faulted_    = true;
            fault_page_ = static_cast<u32>(p);
            return false;
        }
    }

    const auto* in = static_cast<const u8*>(src);
    usize cur_off  = byte_offset;
    usize copied   = 0u;
    while (copied < len) {
        const u32   p     = static_cast<u32>(cur_off >> kPageShift);
        const usize in_pg = cur_off & (kPageBytes - 1u);
        const usize chunk = std::min<usize>(len - copied, kPageBytes - in_pg);
        const usize slot  = findSlot(p);
        if (slot == static_cast<usize>(-1)) {
            faulted_    = true;
            fault_page_ = p;
            return false;
        }
        accessed_flags_[slot] = 1u;
        dirty_flags_[slot]    = 1u;
        std::memcpy(page_storage_.data() + slot * kPageBytes + in_pg, in + copied, chunk);
        cur_off += chunk;
        copied  += chunk;
    }
    return true;
}

const u8* SparsePageOverlay::pageDataBySlot(usize slot) const noexcept {
    if (slot >= page_indices_.size()) return nullptr;
    return page_storage_.data() + slot * kPageBytes;
}

bool SparsePageOverlay::isDirtySlot(usize slot) const noexcept {
    if (slot >= dirty_flags_.size()) return false;
    return dirty_flags_[slot] != 0u;
}

bool SparsePageOverlay::isAccessedSlot(usize slot) const noexcept {
    if (slot >= accessed_flags_.size()) return false;
    return accessed_flags_[slot] != 0u;
}

std::vector<u32> SparsePageOverlay::collectTouchedPages() const {
    std::vector<u32> out = touched_pages_;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// =============================================================================
// StatelessWitnessVerifier Implementation
// =============================================================================

WitnessVerifyResult StatelessWitnessVerifier::verify(const TransitionWitnessPacket& packet,
                                                     const OverlayStepFn& step_fn,
                                                     const Hash256* expected_input_digest) const {
    WitnessVerifyResult res{};

    if (!step_fn) {
        res.error = WitnessVerifyError::NullStepCallback;
        return res;
    }
    if (packet.pre_tick != anchor_.tick) {
        res.error = WitnessVerifyError::TickMismatch;
        return res;
    }
    if (packet.rules_digest != anchor_.rules_digest) {
        res.error = WitnessVerifyError::RulesDigestMismatch;
        return res;
    }
    if (packet.session_id != anchor_.session_id) {
        res.error = WitnessVerifyError::SessionIdMismatch;
        return res;
    }
    if (anchor_.state_bytes != 0u && packet.state_bytes != anchor_.state_bytes) {
        res.error = WitnessVerifyError::StateBytesMismatch;
        return res;
    }
    const u64 effective_state_bytes = (anchor_.state_bytes != 0u) ? anchor_.state_bytes : packet.state_bytes;
    if (effective_state_bytes > static_cast<u64>(kMaxPages) * kPageBytes) {
        res.error = WitnessVerifyError::StateBytesMismatch;
        return res;
    }
    if (expected_input_digest != nullptr) {
        const Hash256 actual_in = sha256(packet.input_frame.data(), packet.input_frame.size());
        if (actual_in != *expected_input_digest) {
            res.error = WitnessVerifyError::InputDigestMismatch;
            return res;
        }
    }

    const WitnessVerifyError struct_err = validatePacketStructure(packet);
    if (struct_err != WitnessVerifyError::Ok) {
        res.error = struct_err;
        return res;
    }

    // Validate logical state_bytes tail-page bounds consistently with prover tracking mode.
    if (effective_state_bytes > 0u) {
        const u64 num_pages = (effective_state_bytes + kPageBytes - 1u) / kPageBytes;
        for (usize i = 0u; i < packet.page_indices.size(); ++i) {
            if (static_cast<u64>(packet.page_indices[i]) >= num_pages) {
                res.error      = WitnessVerifyError::PageIndexOutOfRange;
                res.fault_page = packet.page_indices[i];
                return res;
            }
        }
        const usize tail_valid = static_cast<usize>(effective_state_bytes % kPageBytes);
        if (tail_valid != 0u) {
            const u32 tail_page = static_cast<u32>(num_pages - 1u);
            for (usize i = 0u; i < packet.page_indices.size(); ++i) {
                if (packet.page_indices[i] == tail_page) {
                    const u8* pg = packet.pre_pages_raw.data() + i * kPageBytes;
                    for (usize b = tail_valid; b < kPageBytes; ++b) {
                        if (pg[b] != 0u) {
                            res.error      = WitnessVerifyError::StateBytesMismatch;
                            res.fault_page = tail_page;
                            return res;
                        }
                    }
                    break;
                }
            }
        }
    }

    // Stage 1: Authenticate pre-state pages against authoritative 32-byte anchor.state_root
    const usize k = packet.page_indices.size();
    std::vector<Hash256> pre_leaves(k);
    for (usize i = 0u; i < k; ++i) {
        pre_leaves[i] = hashLeafPage(packet.page_indices[i],
                                     packet.pre_pages_raw.data() + i * kPageBytes);
    }

    MerkleProofError mp_err = MerkleProofError::Ok;
    if (!computeRootFromMultiProof(packet.page_indices, pre_leaves, packet.pre_proof,
                                   res.computed_pre_root, &mp_err)) {
        res.error = WitnessVerifyError::NonCanonicalProofNodeCount;
        return res;
    }
    if (res.computed_pre_root != anchor_.state_root) {
        res.error = WitnessVerifyError::PreRootMismatch;
        return res;
    }

    // Stage 2: Isolated deterministic replay over ONLY the authenticated witness pages
    SparsePageOverlay overlay;
    overlay.initFromWitness(packet.page_indices,
                            packet.pre_pages_raw.data(),
                            packet.pre_pages_raw.size(),
                            static_cast<usize>(effective_state_bytes));

    const bool step_ok = step_fn(overlay, packet.pre_tick,
                                 packet.input_frame.data(), packet.input_frame.size());

    // Unwitnessed page fault takes precedence so omission cheating always returns UnwitnessedPageFault
    if (overlay.hasFault()) {
        res.error      = WitnessVerifyError::UnwitnessedPageFault;
        res.fault_page = overlay.faultPage();
        return res;
    }
    if (!step_ok) {
        res.error = WitnessVerifyError::StepExecutionFailed;
        return res;
    }

    // Reject witness amplification DoS: every supplied page must have been read or written during step_fn.
    for (usize i = 0u; i < k; ++i) {
        if (!overlay.isAccessedSlot(i)) {
            res.error      = WitnessVerifyError::UnusedWitnessPage;
            res.fault_page = packet.page_indices[i];
            return res;
        }
    }

    // Stage 3: Incremental post-root computation using the exact same verified sibling hashes
    std::vector<Hash256> post_leaves(k);
    for (usize i = 0u; i < k; ++i) {
        if (overlay.isDirtySlot(i)) {
            post_leaves[i] = hashLeafPage(packet.page_indices[i], overlay.pageDataBySlot(i));
        } else {
            post_leaves[i] = pre_leaves[i];
        }
    }

    if (!computeRootFromMultiProof(packet.page_indices, post_leaves, packet.pre_proof,
                                   res.computed_post_root, &mp_err)) {
        res.error = WitnessVerifyError::NonCanonicalProofNodeCount;
        return res;
    }
    if (res.computed_post_root != packet.claimed_post_root) {
        res.error = WitnessVerifyError::PostRootMismatch;
        return res;
    }

    res.error = WitnessVerifyError::Ok;
    return res;
}

WitnessVerifyResult StatelessWitnessVerifier::verifyAndAdvance(const TransitionWitnessPacket& packet,
                                                               const OverlayStepFn& step_fn,
                                                               const Hash256* expected_input_digest) {
    const WitnessVerifyResult res = verify(packet, step_fn, expected_input_digest);
    if (res.ok()) {
        anchor_.tick       += 1u;
        anchor_.state_root  = res.computed_post_root;
    }
    return res;
}

WitnessVerifyResult StatelessWitnessVerifier::verifyAndAdvanceWire(const u8* wire_data,
                                                                   usize wire_len,
                                                                   const OverlayStepFn& step_fn,
                                                                   const Hash256* expected_input_digest) {
    TransitionWitnessPacket pkt{};
    WitnessVerifyError derr = WitnessVerifyError::Ok;
    if (!deserializeTransitionWitness(wire_data, wire_len, pkt, &derr)) {
        WitnessVerifyResult res{};
        res.error = derr;
        return res;
    }
    return verifyAndAdvance(pkt, step_fn, expected_input_digest);
}

// =============================================================================
// Client Prover Witness Builder
// =============================================================================

bool buildTransitionWitness(void* full_state,
                            usize state_bytes,
                            SparseMerkleTree& merkle_tree,
                            u64 pre_tick,
                            u64 rules_digest,
                            const std::vector<u8>& input_frame,
                            const OverlayStepFn& step_fn,
                            TransitionWitnessPacket& out_packet,
                            WitnessVerifyError* out_err,
                            u64 session_id) {
    out_packet = TransitionWitnessPacket{};
    if (!step_fn) {
        setErr(out_err, WitnessVerifyError::NullStepCallback);
        return false;
    }
    if (full_state == nullptr || state_bytes == 0u) {
        setErr(out_err, WitnessVerifyError::EmptyPageSet);
        return false;
    }

    // Run step on a staging copy in tracking mode so we capture pre-state pages cleanly
    std::vector<u8> staging(static_cast<const u8*>(full_state),
                            static_cast<const u8*>(full_state) + state_bytes);

    SparsePageOverlay tracker;
    tracker.initTrackingFullState(staging.data(), staging.size());

    const bool ok = step_fn(tracker, pre_tick, input_frame.data(), input_frame.size());
    if (tracker.hasFault()) {
        setErr(out_err, WitnessVerifyError::UnwitnessedPageFault);
        return false;
    }
    if (!ok) {
        setErr(out_err, WitnessVerifyError::StepExecutionFailed);
        return false;
    }

    const std::vector<u32> touched = tracker.collectTouchedPages();
    if (touched.empty()) {
        setErr(out_err, WitnessVerifyError::EmptyPageSet);
        return false;
    }

    TransitionWitnessPacket pkt{};
    pkt.pre_tick     = pre_tick;
    pkt.rules_digest = rules_digest;
    pkt.session_id   = session_id;
    pkt.state_bytes  = static_cast<u64>(state_bytes);
    pkt.input_frame  = input_frame;
    pkt.page_indices = touched;

    // Extract raw pre-state 4 KiB pages from untouched `full_state`
    pkt.pre_pages_raw.assign(touched.size() * kPageBytes, 0u);
    const auto* pre_bytes = static_cast<const u8*>(full_state);
    for (usize i = 0u; i < touched.size(); ++i) {
        const usize off  = static_cast<usize>(touched[i]) * kPageBytes;
        const usize copy = std::min<usize>(kPageBytes, state_bytes - off);
        std::memcpy(pkt.pre_pages_raw.data() + i * kPageBytes, pre_bytes + off, copy);
    }

    // Generate deduplicated pre-state Merkle multi-proof against pre-step tree
    MerkleProofError mp_err = MerkleProofError::Ok;
    if (!merkle_tree.generateMultiProof(touched, pkt.pre_proof, &mp_err)) {
        setErr(out_err, WitnessVerifyError::NonCanonicalProofNodeCount);
        return false;
    }

    // Commit staged post-state into `full_state` and incrementally update `merkle_tree` in O(k log N)
    std::memcpy(full_state, staging.data(), state_bytes);
    if (!merkle_tree.updateDirtyPages(full_state, state_bytes, touched.data(), touched.size())) {
        setErr(out_err, WitnessVerifyError::PageIndexOutOfRange);
        return false;
    }
    pkt.claimed_post_root = merkle_tree.root();

    out_packet = std::move(pkt);
    setErr(out_err, WitnessVerifyError::Ok);
    return true;
}

} // namespace ae::consensus
