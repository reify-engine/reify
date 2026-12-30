#pragma once
// ae/consensus/rollback_timeline.hpp — 0-Line Game Code Automatic Rollback Netcode
// & CutDescV1 Observer Visibility Security Projection (Anti-Map-Hack).
//
// Design guarantees:
//   - Game simulation code contains ZERO rollback, prediction, or netcode branches.
//   - Backed by ae::core::CowRadixArena zero-syscall sparse page snapshots (O(k) rollback).
//   - Input Repeat Prediction for delayed/out-of-order remote peers; rewinds ONLY to earliest
//     divergent tick t_div and re-simulates to tip with 0-bit confirmed root parity vs zero-delay oracle.
//   - ObserverViewFilter validates AeCutDescV1 (cut_desc_v1.h) fail-closed and guarantees
//     information-theoretic non-interference (0 bits of unauthorized secret state or secret hashes leaked).

#include "ae/consensus/sparse_merkle.hpp"
#include "ae/cut_desc_v1.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace ae::consensus {

using ae::core::i32;

inline constexpr u32 kMaxRollbackPeers  = 16u;
inline constexpr u32 kMaxRollbackWindow = 256u;

// Fixed-size deterministic per-peer input payload (24 bytes, zero implicit padding).
struct PeerInput {
    u64 action_bits = 0u; // 0..7
    i32 axis_x      = 0;  // 8..11
    i32 axis_y      = 0;  // 12..15
    u32 param_a     = 0u; // 16..19
    u32 param_b     = 0u; // 20..23

    [[nodiscard]] constexpr bool operator==(const PeerInput& o) const noexcept {
        return action_bits == o.action_bits && axis_x == o.axis_x && axis_y == o.axis_y &&
               param_a == o.param_a && param_b == o.param_b;
    }
    [[nodiscard]] constexpr bool operator!=(const PeerInput& o) const noexcept {
        return !(*this == o);
    }
};
AE_ASSERT_DETERMINISTIC_POD(PeerInput);
static_assert(sizeof(PeerInput) == 24, "PeerInput must be 24 bytes with zero implicit padding");

// Pure deterministic game step callback (zero netcode/rollback logic inside).
using RollbackStepFn = std::function<void(void* state,
                                          usize state_bytes,
                                          u64 tick,
                                          const PeerInput* peer_inputs,
                                          u32 peer_count)>;

// Checked deterministic game step callback returning true on success, false on rule/step failure.
using RollbackCheckedStepFn = std::function<bool(void* state,
                                                 usize state_bytes,
                                                 u64 tick,
                                                 const PeerInput* peer_inputs,
                                                 u32 peer_count)>;
using CheckedStepFn = RollbackCheckedStepFn;

enum class RollbackError : u32 {
    Ok = 0u,
    InvalidConfig,
    InvalidPeerId,
    InputOutsideWindow,
    ConflictingConfirmedInput,
    SnapshotRestoreFailed,
    NotInitialized,
    RulesFailed,
};

[[nodiscard]] const char* rollbackErrorName(RollbackError err) noexcept;

struct RollbackSubmitResult {
    RollbackError error             = RollbackError::Ok;
    bool          rolled_back       = false;
    u64           divergent_tick    = 0u;
    u64           resimulated_ticks = 0u;

    [[nodiscard]] bool ok() const noexcept { return error == RollbackError::Ok; }
};

struct RollbackStats {
    u64 current_tick         = 0u;
    u64 confirmed_tick       = 0u;
    u64 rollback_count       = 0u;
    u64 resimulated_ticks    = 0u;
    u64 max_rollback_depth   = 0u;
    u64 prediction_hits      = 0u;
    u64 prediction_misses    = 0u;
};

struct RollbackConfig {
    u32 peer_count   = 2u;  // [1, kMaxRollbackPeers]
    u32 window_ticks = 64u; // [2, kMaxRollbackWindow]
    u64 base_tick    = 0u;  // Starting absolute tick (0 for fresh session, >0 for restored snapshot)
};

// Multi-peer automatic rollback timeline backed by CowRadixArena + SparseMerkleTree.
class RollbackTimeline {
public:
    RollbackTimeline() = default;
    ~RollbackTimeline() noexcept;

    RollbackTimeline(const RollbackTimeline&) = delete;
    RollbackTimeline& operator=(const RollbackTimeline&) = delete;

    // Initializes timeline with an arbitrary deterministic state buffer and void StepFn.
    // Starts at `config.base_tick` (default 0).
    [[nodiscard]] RollbackError init(const void* initial_state,
                                     usize state_bytes,
                                     const RollbackConfig& config,
                                     RollbackStepFn step_fn);

    // Initializes timeline at an explicit restored `base_tick` with a void StepFn.
    [[nodiscard]] RollbackError init(const void* initial_state,
                                     usize state_bytes,
                                     const RollbackConfig& config,
                                     RollbackStepFn step_fn,
                                     u64 base_tick);

    // Initializes timeline with a checked step callback that returns false on rule/step failure.
    // Any step or resimulation failure aborts atomically with RollbackError::RulesFailed without
    // advancing or confirming the failed tick or corrupting the last valid snapshot.
    [[nodiscard]] RollbackError initChecked(const void* initial_state,
                                            usize state_bytes,
                                            const RollbackConfig& config,
                                            RollbackCheckedStepFn step_fn);

    // Initializes timeline at an explicit restored `base_tick` with a checked step callback.
    [[nodiscard]] RollbackError initChecked(const void* initial_state,
                                            usize state_bytes,
                                            const RollbackConfig& config,
                                            RollbackCheckedStepFn step_fn,
                                            u64 base_tick);

    // Overload forwarding bool-returning callables directly to initChecked without ambiguity.
    template <typename Fn,
              std::enable_if_t<
                  std::is_invocable_r_v<bool, std::decay_t<Fn>&, void*, usize, u64, const PeerInput*, u32> &&
                      !std::is_same_v<std::invoke_result_t<std::decay_t<Fn>&, void*, usize, u64, const PeerInput*, u32>,
                                      void>,
                  int> = 0>
    [[nodiscard]] RollbackError init(const void* initial_state,
                                     usize state_bytes,
                                     const RollbackConfig& config,
                                     Fn&& checked_step_fn) {
        return initChecked(initial_state, state_bytes, config,
                           RollbackCheckedStepFn(std::forward<Fn>(checked_step_fn)));
    }

    template <typename Fn,
              std::enable_if_t<
                  std::is_invocable_r_v<bool, std::decay_t<Fn>&, void*, usize, u64, const PeerInput*, u32> &&
                      !std::is_same_v<std::invoke_result_t<std::decay_t<Fn>&, void*, usize, u64, const PeerInput*, u32>,
                                      void>,
                  int> = 0>
    [[nodiscard]] RollbackError init(const void* initial_state,
                                     usize state_bytes,
                                     const RollbackConfig& config,
                                     Fn&& checked_step_fn,
                                     u64 base_tick) {
        return initChecked(initial_state, state_bytes, config,
                           RollbackCheckedStepFn(std::forward<Fn>(checked_step_fn)),
                           base_tick);
    }

    // Resets an initialized timeline to a restored state buffer at `base_tick`, preserving config & step callback.
    // When resetting contiguously at the current confirmed or tip tick (`base_tick == confirmedTick()` or
    // `base_tick == currentTick()` with `base_tick > 0`), preserves each peer's repeat-prediction seed from
    // the immediately preceding tick (`base_tick - 1`) so delayed inputs match an uninterrupted timeline;
    // jumping to any unrelated tick resets repeat-prediction seeds to zeroed `PeerInput{}`.
    [[nodiscard]] RollbackError reset(const void* initial_state,
                                      usize state_bytes,
                                      u64 base_tick = 0u);

    // Submits authoritative input for (peer_id, tick). May arrive late or out of order.
    // Automatically detects earliest prediction divergence and re-simulates via CoW page snapshots.
    [[nodiscard]] RollbackSubmitResult submitPeerInput(u32 peer_id, u64 tick, const PeerInput& input);

    // Advances simulation by 1 tick using arrived actual inputs and Input Repeat Prediction
    // for any peer whose input for `current_tick` has not yet arrived.
    [[nodiscard]] RollbackError advanceTick();

    [[nodiscard]] u64     baseTick() const noexcept { return base_tick_; }
    [[nodiscard]] u64     currentTick() const noexcept { return current_tick_; }
    [[nodiscard]] u64     confirmedTick() const noexcept { return confirmed_tick_; }
    [[nodiscard]] Hash256 currentRoot() const;
    [[nodiscard]] Hash256 confirmedRoot() const noexcept { return confirmed_root_; }

    [[nodiscard]] const u8* stateBytesPtr() const noexcept { return work_state_.data(); }
    [[nodiscard]] usize     stateSize() const noexcept { return work_state_.size(); }

    // Copies the confirmed-tick authoritative state into `out_state`.
    [[nodiscard]] bool copyConfirmedState(std::vector<u8>& out_state) const;

    [[nodiscard]] RollbackStats stats() const noexcept { return stats_; }

private:
    struct TickSlot {
        bool                              valid      = false;
        u64                               tick       = 0u;
        ae::core::SnapshotId              pre_snap   = ae::core::kCowInvalidId;
        std::array<PeerInput, kMaxRollbackPeers> used_inputs{};
    };

    [[nodiscard]] PeerInput resolveInputForTick(u32 peer_id, u64 tick, bool& out_was_actual) const;
    [[nodiscard]] bool      executeStepChecked(u64 tick,
                                               std::array<PeerInput, kMaxRollbackPeers>& out_used_inputs);
    void                    advanceConfirmedWatermark();
    void                    releaseAllSnapshots() noexcept;

    struct AlignedStateBuffer {
        static constexpr usize kAlignment = 64u;
        u8*   ptr  = nullptr;
        usize len  = 0u;

        AlignedStateBuffer() = default;
        ~AlignedStateBuffer() noexcept { reset(); }
        AlignedStateBuffer(const AlignedStateBuffer&) = delete;
        AlignedStateBuffer& operator=(const AlignedStateBuffer&) = delete;

        void reset() noexcept {
            if (ptr != nullptr) {
                ::operator delete(ptr, std::align_val_t{kAlignment});
                ptr = nullptr;
                len = 0u;
            }
        }

        void assign(const u8* src, usize n) {
            if (n == 0u) {
                reset();
                return;
            }
            // Allocate and copy BEFORE releasing old storage so self-aliasing
            // (e.g. reset(tl.stateBytesPtr(), tl.stateSize(), tick)) is memory-safe.
            u8* next_ptr = static_cast<u8*>(::operator new(n, std::align_val_t{kAlignment}));
            if (src != nullptr) {
                std::memcpy(next_ptr, src, n);
            }
            reset();
            ptr = next_ptr;
            len = n;
        }

        [[nodiscard]] u8*       data() noexcept { return ptr; }
        [[nodiscard]] const u8* data() const noexcept { return ptr; }
        [[nodiscard]] usize     size() const noexcept { return len; }
    };

    bool                      initialized_    = false;
    RollbackConfig            config_{};
    RollbackCheckedStepFn     step_fn_{};
    ae::core::CowRadixArena   arena_{};
    AlignedStateBuffer        work_state_;

    u64                       base_tick_      = 0u;
    u64                       current_tick_   = 0u;
    u64                       confirmed_tick_ = 0u;
    ae::core::SnapshotId      confirmed_snap_ = ae::core::kCowInvalidId;
    ae::core::SnapshotId      tip_snap_       = ae::core::kCowInvalidId;
    Hash256                   confirmed_root_{};
    SparseMerkleTree          confirmed_tree_{};

    // Ring buffer of pre-tick snapshots & used inputs covering the active rollback window.
    std::vector<TickSlot>     ring_;

    // Authoritative received inputs per peer: tick -> PeerInput (ordered map for deterministic lookup).
    std::array<std::map<u64, PeerInput>, kMaxRollbackPeers> actual_inputs_;
    std::array<PeerInput, kMaxRollbackPeers>                last_confirmed_inputs_{};

    RollbackStats             stats_{};
};

// =============================================================================
// CutDescV1 Observer Visibility Security Projection (Anti-Map-Hack)
// =============================================================================
inline constexpr u32 kObserverWireMagic    = 0x31564F41u; // "AOV1" little-endian
inline constexpr u32 kObserverWireVersion  = 1u;
inline constexpr u32 kMaxObserverPages     = 4096u;
inline constexpr u32 kMaxObserverSiblings  = 65536u;

enum class ViewFilterError : u32 {
    Ok = 0u,
    InvalidCutDescriptor,
    StateSizeMismatch,
    PacketBadMagicOrVersion,
    PacketTruncated,
    PacketTrailingGarbage,
    PacketLimitExceeded,
    ProofVerificationFailed,
};

[[nodiscard]] const char* viewFilterErrorName(ViewFilterError err) noexcept;

struct ObserverByteRange {
    u32 offset = 0u;
    u32 length = 0u;
};

// Per-observer security visibility policy anchored to AeCutDescV1.
struct ObserverPolicy {
    u32                            observer_id = 0u;
    // Secret field IDs explicitly authorized for THIS observer (e.g., own private slot).
    std::vector<u32>               allowed_secret_field_ids;
    // If non-empty, ONLY these 4 KiB page indices are visible to this observer (e.g., fog-of-war mask).
    std::vector<u32>               allowed_page_indices;
    // Additional dynamic byte ranges explicitly redacted (always masked to 0x00).
    std::vector<ObserverByteRange> redacted_ranges;
    // Fail-closed default: bytes not covered by PUBLIC_VIEW or allowed_secret_field_ids are zero-masked.
    bool                           deny_unclassified_bytes = true;
};

// Observer-filtered synchronization packet with projected Merkle root & proof.
// Guaranteed to contain ZERO bytes or hash derivatives of unauthorized secret state.
struct ObserverSyncPacket {
    u64                  tick         = 0u;
    u32                  observer_id  = 0u;
    u32                  state_bytes  = 0u;
    u64                  rules_digest = 0u;
    Hash256              projected_view_root{};
    std::vector<u32>     page_indices;     // strictly ascending visible page indices
    std::vector<u8>      masked_pages_raw; // page_indices.size() * kPageBytes (hidden bytes strictly 0x00)
    MultiPageMerkleProof projected_proof;
};

class ObserverViewFilter {
public:
    ObserverViewFilter() = default;

    // Validates AeCutDescV1 strictly via ae_cut_v1_validate() (rejects malformed descriptors).
    [[nodiscard]] ViewFilterError init(const AeCutDescV1& cut_desc);

    [[nodiscard]] bool initialized() const noexcept { return initialized_; }

    // Projects authoritative full state through `policy`, masking all unauthorized bytes to 0x00,
    // excluding unauthorized pages, and generating a self-contained projected Merkle proof.
    [[nodiscard]] ViewFilterError projectState(const void* full_state,
                                               usize state_bytes,
                                               u64 tick,
                                               const ObserverPolicy& policy,
                                               ObserverSyncPacket& out_packet) const;

    // Verifies the integrity of a received ObserverSyncPacket against its projected_view_root.
    [[nodiscard]] static ViewFilterError verifyPacket(const ObserverSyncPacket& packet);

private:
    bool                           initialized_ = false;
    u32                            state_bytes_ = 0u;
    u64                            rules_digest_ = 0u;
    std::vector<AeStateFieldDescV1> fields_;
    std::vector<AeCutPortDescV1>    ports_;
};

// Canonical bounds-checked binary serialization for ObserverSyncPacket.
[[nodiscard]] bool serializeObserverSyncPacket(const ObserverSyncPacket& packet,
                                               std::vector<u8>& out_bytes,
                                               ViewFilterError* out_err = nullptr);

[[nodiscard]] bool deserializeObserverSyncPacket(const u8* data,
                                                 usize len,
                                                 ObserverSyncPacket& out_packet,
                                                 ViewFilterError* out_err = nullptr);

} // namespace ae::consensus
