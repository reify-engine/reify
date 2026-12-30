#pragma once
// ae/consensus/stateless_arbiter.hpp — 0-Byte World RAM Stateless Transition Verifier.
//
// The authoritative arbiter retains ONLY a 64-byte SessionAnchor per session:
//   { tick: u64, state_root: Hash256 (32B), rules_digest: u64, session_id: u64, state_bytes: u64 }
// Zero world state bytes live on the server.
//
// Every submitted TransitionWitnessPacket is verified in 3 fail-closed stages:
//   1. Session/tick/rules/state_bytes & pre-state Merkle multi-proof verification against anchor
//   2. Isolated SparsePageOverlay deterministic replay (any read/write outside witnessed pages
//      triggers UnwitnessedPageFault; any extraneous untouched witness page triggers UnusedWitnessPage)
//   3. Incremental post-state root computation checked bit-for-bit against claimed_post_root.

#include "ae/consensus/sparse_merkle.hpp"

#include <functional>
#include <vector>

namespace ae::consensus {

inline constexpr u32   kWitnessWireMagic       = 0x31574541u; // "AEW1" little-endian
inline constexpr u32   kWitnessWireVersion     = 2u;
inline constexpr usize kWitnessWireHeaderBytes = 84u;
inline constexpr usize kMaxInputFrameBytes     = 65536u;
inline constexpr u32   kMaxWitnessPages        = 4096u;
inline constexpr u32   kMaxWitnessSiblings     = 65536u;

// Authoritative per-session server state: EXACTLY 64 bytes (1 cache line, zero implicit padding).
struct SessionAnchor {
    u64     tick         = 0u; // 0..7
    Hash256 state_root{};      // 8..39
    u64     rules_digest = 0u; // 40..47
    u64     session_id   = 0u; // 48..55 (binds witness packets to a unique session)
    u64     state_bytes  = 0u; // 56..63 (0 = unspecified/page-aligned, >0 = exact logical state size)

    [[nodiscard]] bool operator==(const SessionAnchor& other) const noexcept {
        return tick == other.tick && state_root == other.state_root &&
               rules_digest == other.rules_digest && session_id == other.session_id &&
               state_bytes == other.state_bytes;
    }
    [[nodiscard]] bool operator!=(const SessionAnchor& other) const noexcept {
        return !(*this == other);
    }
};
AE_ASSERT_DETERMINISTIC_POD(SessionAnchor);
static_assert(sizeof(SessionAnchor) == 64, "SessionAnchor must be exactly 64 bytes with zero implicit padding");

enum class WitnessVerifyError : u32 {
    Ok = 0u,
    NullStepCallback,
    TickMismatch,
    RulesDigestMismatch,
    SessionIdMismatch,
    StateBytesMismatch,
    InputDigestMismatch,
    EmptyPageSet,
    PageIndexOutOfRange,
    DuplicateOrUnsortedPages,
    PagePayloadSizeMismatch,
    NonCanonicalProofNodeCount,
    PreRootMismatch,
    UnwitnessedPageFault,
    UnusedWitnessPage,
    StepExecutionFailed,
    PostRootMismatch,
    PacketBadMagicOrVersion,
    PacketTruncated,
    PacketTrailingGarbage,
    PacketLimitExceeded,
};

[[nodiscard]] const char* witnessVerifyErrorName(WitnessVerifyError err) noexcept;

// Transition witness packet submitted by a client/prover for a single deterministic tick.
struct TransitionWitnessPacket {
    u64                  pre_tick     = 0u;
    u64                  rules_digest = 0u;
    u64                  session_id   = 0u;
    u64                  state_bytes  = 0u; // 0 = unspecified, >0 = exact logical state size
    std::vector<u8>      input_frame;
    std::vector<u32>     page_indices;    // strictly ascending unique page indices
    std::vector<u8>      pre_pages_raw;   // page_indices.size() * kPageBytes
    MultiPageMerkleProof pre_proof;
    Hash256              claimed_post_root{};
};

// Canonical bounds-checked binary serialization & deserialization (zero UB on malformed/truncated input).
[[nodiscard]] bool serializeTransitionWitness(const TransitionWitnessPacket& packet,
                                              std::vector<u8>& out_bytes,
                                              WitnessVerifyError* out_err = nullptr);

[[nodiscard]] bool deserializeTransitionWitness(const u8* data,
                                                usize len,
                                                TransitionWitnessPacket& out_packet,
                                                WitnessVerifyError* out_err = nullptr);

// Isolated sparse page overlay for deterministic step execution.
// Any attempt to read or write a page not present in the witness latches UnwitnessedPageFault.
class SparsePageOverlay {
public:
    SparsePageOverlay() = default;

    // Initializes isolated overlay with verified witness pages (makes an internal mutable copy).
    // When state_bytes > 0, enforces the exact same tail-page bounds as tracking mode.
    void initFromWitness(const std::vector<u32>& sorted_unique_pages,
                         const u8* pre_pages_raw,
                         usize raw_len,
                         usize state_bytes = 0u);

    // Optional tracking mode for client-side prover: wraps a full contiguous state buffer
    // and automatically records every read/written page index (zero manual page listing).
    void initTrackingFullState(void* full_state, usize state_bytes);

    [[nodiscard]] const u8* readPage(u32 page_index) noexcept;
    [[nodiscard]] u8*       writePage(u32 page_index) noexcept;

    [[nodiscard]] bool readBytes(usize byte_offset, void* dst, usize len) noexcept;
    [[nodiscard]] bool writeBytes(usize byte_offset, const void* src, usize len) noexcept;

    [[nodiscard]] bool hasFault() const noexcept { return faulted_; }
    [[nodiscard]] u32  faultPage() const noexcept { return fault_page_; }
    [[nodiscard]] bool isTrackingMode() const noexcept { return tracking_mode_; }

    [[nodiscard]] const std::vector<u32>& pageIndices() const noexcept { return page_indices_; }
    [[nodiscard]] const u8*               pageDataBySlot(usize slot) const noexcept;
    [[nodiscard]] bool                    isDirtySlot(usize slot) const noexcept;
    [[nodiscard]] bool                    isAccessedSlot(usize slot) const noexcept;

    // In tracking mode, returns sorted unique page indices touched (read or written) during execution.
    [[nodiscard]] std::vector<u32> collectTouchedPages() const;

private:
    [[nodiscard]] usize findSlot(u32 page_index) const noexcept;
    void                recordTouched(u32 page_index);

    bool             tracking_mode_ = false;
    bool             faulted_       = false;
    u32              fault_page_    = 0xFFFFFFFFu;

    // Isolated witness mode storage
    std::vector<u32> page_indices_;
    std::vector<u8>  page_storage_;
    std::vector<u8>  dirty_flags_;
    std::vector<u8>  accessed_flags_;
    usize            witness_state_bytes_ = 0u;

    // Client tracking mode state
    u8*              full_state_       = nullptr;
    usize            full_state_bytes_ = 0u;
    u32              full_num_pages_   = 0u;
    std::vector<u32> touched_pages_;
};

// Deterministic step callback invoked identically on prover and stateless arbiter.
// Returns true on normal step completion, false on domain failure.
using OverlayStepFn = std::function<bool(SparsePageOverlay& overlay,
                                         u64 tick,
                                         const u8* input_data,
                                         usize input_len)>;

struct WitnessVerifyResult {
    WitnessVerifyError error         = WitnessVerifyError::Ok;
    u32                fault_page    = 0xFFFFFFFFu;
    Hash256            computed_pre_root{};
    Hash256            computed_post_root{};

    [[nodiscard]] bool ok() const noexcept { return error == WitnessVerifyError::Ok; }
};

// Stateless authoritative arbiter holding ONLY a 48-byte SessionAnchor (0 bytes world RAM).
class StatelessWitnessVerifier {
public:
    explicit StatelessWitnessVerifier(const SessionAnchor& initial_anchor) noexcept
        : anchor_(initial_anchor) {}

    [[nodiscard]] const SessionAnchor& anchor() const noexcept { return anchor_; }

    // Verifies packet against current anchor without mutating anchor.
    // If `expected_input_digest` is non-null, SHA256(packet.input_frame) must equal *expected_input_digest.
    [[nodiscard]] WitnessVerifyResult verify(const TransitionWitnessPacket& packet,
                                             const OverlayStepFn& step_fn,
                                             const Hash256* expected_input_digest = nullptr) const;

    // Fail-closed verify + atomic anchor advance (anchor is untouched on ANY error).
    [[nodiscard]] WitnessVerifyResult verifyAndAdvance(const TransitionWitnessPacket& packet,
                                                       const OverlayStepFn& step_fn,
                                                       const Hash256* expected_input_digest = nullptr);

    // Deserializes binary wire packet, verifies, and atomically advances anchor.
    [[nodiscard]] WitnessVerifyResult verifyAndAdvanceWire(const u8* wire_data,
                                                           usize wire_len,
                                                           const OverlayStepFn& step_fn,
                                                           const Hash256* expected_input_digest = nullptr);

private:
    SessionAnchor anchor_{};
};

// Client-side helper: runs `step_fn` on `full_state`, automatically records touched pages,
// updates `merkle_tree` incrementally in O(k log N), and produces a canonical TransitionWitnessPacket.
// `full_state` is advanced by 1 tick in-place only when execution succeeds.
[[nodiscard]] bool buildTransitionWitness(void* full_state,
                                          usize state_bytes,
                                          SparseMerkleTree& merkle_tree,
                                          u64 pre_tick,
                                          u64 rules_digest,
                                          const std::vector<u8>& input_frame,
                                          const OverlayStepFn& step_fn,
                                          TransitionWitnessPacket& out_packet,
                                          WitnessVerifyError* out_err = nullptr,
                                          u64 session_id = 0u);

} // namespace ae::consensus
