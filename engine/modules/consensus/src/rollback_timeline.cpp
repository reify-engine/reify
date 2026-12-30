// engine/modules/consensus/src/rollback_timeline.cpp
// 0-line game code automatic rollback timeline (CowRadixArena + SparseMerkleTree)
// and CutDescV1 observer visibility security projection (anti-map-hack).

#include "ae/consensus/rollback_timeline.hpp"

#include <algorithm>
#include <cstring>

namespace ae::consensus {

namespace {

inline void setViewErr(ViewFilterError* out_err, ViewFilterError e) noexcept {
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

} // namespace

const char* rollbackErrorName(RollbackError err) noexcept {
    switch (err) {
        case RollbackError::Ok:                        return "Ok";
        case RollbackError::InvalidConfig:             return "InvalidConfig";
        case RollbackError::InvalidPeerId:             return "InvalidPeerId";
        case RollbackError::InputOutsideWindow:        return "InputOutsideWindow";
        case RollbackError::ConflictingConfirmedInput: return "ConflictingConfirmedInput";
        case RollbackError::SnapshotRestoreFailed:     return "SnapshotRestoreFailed";
        case RollbackError::NotInitialized:            return "NotInitialized";
        case RollbackError::RulesFailed:               return "RULES_FAILED";
    }
    return "Unknown";
}

const char* viewFilterErrorName(ViewFilterError err) noexcept {
    switch (err) {
        case ViewFilterError::Ok:                      return "Ok";
        case ViewFilterError::InvalidCutDescriptor:    return "InvalidCutDescriptor";
        case ViewFilterError::StateSizeMismatch:       return "StateSizeMismatch";
        case ViewFilterError::PacketBadMagicOrVersion: return "PacketBadMagicOrVersion";
        case ViewFilterError::PacketTruncated:         return "PacketTruncated";
        case ViewFilterError::PacketTrailingGarbage:   return "PacketTrailingGarbage";
        case ViewFilterError::PacketLimitExceeded:     return "PacketLimitExceeded";
        case ViewFilterError::ProofVerificationFailed: return "ProofVerificationFailed";
    }
    return "Unknown";
}

// =============================================================================
// RollbackTimeline Implementation
// =============================================================================

RollbackTimeline::~RollbackTimeline() noexcept {
    releaseAllSnapshots();
}

void RollbackTimeline::releaseAllSnapshots() noexcept {
    for (auto& slot : ring_) {
        if (slot.pre_snap != ae::core::kCowInvalidId) {
            arena_.releaseSnapshot(slot.pre_snap);
            slot.pre_snap = ae::core::kCowInvalidId;
        }
        slot.valid = false;
    }
    if (confirmed_snap_ != ae::core::kCowInvalidId) {
        arena_.releaseSnapshot(confirmed_snap_);
        confirmed_snap_ = ae::core::kCowInvalidId;
    }
    if (tip_snap_ != ae::core::kCowInvalidId) {
        arena_.releaseSnapshot(tip_snap_);
        tip_snap_ = ae::core::kCowInvalidId;
    }
}

RollbackError RollbackTimeline::init(const void* initial_state,
                                     usize state_bytes,
                                     const RollbackConfig& config,
                                     RollbackStepFn step_fn) {
    return init(initial_state, state_bytes, config, std::move(step_fn), config.base_tick);
}

RollbackError RollbackTimeline::init(const void* initial_state,
                                     usize state_bytes,
                                     const RollbackConfig& config,
                                     RollbackStepFn step_fn,
                                     u64 base_tick) {
    if (!step_fn) {
        releaseAllSnapshots();
        initialized_ = false;
        return RollbackError::InvalidConfig;
    }
    RollbackCheckedStepFn wrapped = [fn = std::move(step_fn)](void* state,
                                                              usize bytes,
                                                              u64 tick,
                                                              const PeerInput* peer_inputs,
                                                              u32 peer_count) -> bool {
        fn(state, bytes, tick, peer_inputs, peer_count);
        return true;
    };
    return initChecked(initial_state, state_bytes, config, std::move(wrapped), base_tick);
}

RollbackError RollbackTimeline::initChecked(const void* initial_state,
                                            usize state_bytes,
                                            const RollbackConfig& config,
                                            RollbackCheckedStepFn step_fn) {
    return initChecked(initial_state, state_bytes, config, std::move(step_fn), config.base_tick);
}

RollbackError RollbackTimeline::initChecked(const void* initial_state,
                                            usize state_bytes,
                                            const RollbackConfig& config,
                                            RollbackCheckedStepFn step_fn,
                                            u64 base_tick) {
    releaseAllSnapshots();
    initialized_ = false;

    if (initial_state == nullptr || state_bytes == 0u ||
        state_bytes > static_cast<usize>(kMaxPages) * kPageBytes ||
        config.peer_count == 0u || config.peer_count > kMaxRollbackPeers ||
        config.window_ticks < 2u || config.window_ticks > kMaxRollbackWindow ||
        base_tick > UINT64_MAX - static_cast<u64>(config.window_ticks) ||
        !step_fn) {
        return RollbackError::InvalidConfig;
    }

    config_           = config;
    config_.base_tick = base_tick;
    step_fn_          = std::move(step_fn);

    work_state_.assign(static_cast<const u8*>(initial_state), state_bytes);

    ring_.assign(config_.window_ticks, TickSlot{});
    for (auto& m : actual_inputs_) m.clear();
    for (auto& li : last_confirmed_inputs_) li = PeerInput{};

    base_tick_            = base_tick;
    current_tick_         = base_tick;
    confirmed_tick_       = base_tick;
    stats_                = RollbackStats{};
    stats_.current_tick   = current_tick_;
    stats_.confirmed_tick = confirmed_tick_;

    confirmed_snap_ = arena_.createBaseSnapshot(work_state_.data(), work_state_.size(), base_tick_);
    if (confirmed_snap_ == ae::core::kCowInvalidId) {
        return RollbackError::SnapshotRestoreFailed;
    }
    tip_snap_ = arena_.forkSnapshot(confirmed_snap_, base_tick_);
    if (tip_snap_ == ae::core::kCowInvalidId) {
        releaseAllSnapshots();
        return RollbackError::SnapshotRestoreFailed;
    }

    if (!confirmed_tree_.buildFromBuffer(work_state_.data(), work_state_.size())) {
        releaseAllSnapshots();
        return RollbackError::InvalidConfig;
    }
    confirmed_root_ = confirmed_tree_.root();

    initialized_ = true;
    return RollbackError::Ok;
}

RollbackError RollbackTimeline::reset(const void* initial_state,
                                      usize state_bytes,
                                      u64 base_tick) {
    if (!initialized_ || !step_fn_) {
        return RollbackError::NotInitialized;
    }
    const bool preserve_seeds =
        (base_tick > 0u) && (base_tick == confirmed_tick_ || base_tick == current_tick_);
    std::array<PeerInput, kMaxRollbackPeers> carried_seeds{};
    if (preserve_seeds) {
        for (u32 p = 0u; p < config_.peer_count; ++p) {
            bool was_actual = false;
            carried_seeds[p] = resolveInputForTick(p, base_tick - 1u, was_actual);
        }
    }
    RollbackConfig cfg = config_;
    cfg.base_tick      = base_tick;
    RollbackCheckedStepFn saved_fn = step_fn_;
    const RollbackError err = initChecked(initial_state, state_bytes, cfg, std::move(saved_fn), base_tick);
    if (err == RollbackError::Ok && preserve_seeds) {
        last_confirmed_inputs_ = carried_seeds;
    }
    return err;
}

PeerInput RollbackTimeline::resolveInputForTick(u32 peer_id, u64 tick, bool& out_was_actual) const {
    const auto& mp = actual_inputs_[peer_id];
    auto it = mp.find(tick);
    if (it != mp.end()) {
        out_was_actual = true;
        return it->second;
    }
    out_was_actual = false;
    // Input Repeat Prediction: use the most recent known actual input at tick' < tick
    auto ub = mp.lower_bound(tick);
    if (ub != mp.begin()) {
        --ub;
        return ub->second;
    }
    return last_confirmed_inputs_[peer_id];
}

bool RollbackTimeline::executeStepChecked(u64 tick,
                                          std::array<PeerInput, kMaxRollbackPeers>& out_used_inputs) {
    out_used_inputs.fill(PeerInput{});
    for (u32 p = 0u; p < config_.peer_count; ++p) {
        bool was_actual = false;
        out_used_inputs[p] = resolveInputForTick(p, tick, was_actual);
    }
    return step_fn_(work_state_.data(), work_state_.size(), tick, out_used_inputs.data(), config_.peer_count);
}

RollbackError RollbackTimeline::advanceTick() {
    if (!initialized_) return RollbackError::NotInitialized;
    if (current_tick_ == UINT64_MAX || current_tick_ - confirmed_tick_ >= config_.window_ticks) {
        return RollbackError::InputOutsideWindow;
    }

    const u64   t   = current_tick_;
    const usize idx = static_cast<usize>(t % config_.window_ticks);

    std::array<PeerInput, kMaxRollbackPeers> used_inputs{};
    if (!executeStepChecked(t, used_inputs)) {
        // Restore work_state_ atomically from last valid tip snapshot so no partial state leaks.
        (void)arena_.restoreFullStateChecked(tip_snap_, work_state_.data());
        return RollbackError::RulesFailed;
    }

    const ae::core::SnapshotId new_tip = arena_.commitOpaqueSnapshot(tip_snap_, work_state_.data(), t + 1u);
    if (new_tip == ae::core::kCowInvalidId) {
        (void)arena_.restoreFullStateChecked(tip_snap_, work_state_.data());
        return RollbackError::SnapshotRestoreFailed;
    }

    const ae::core::SnapshotId pre_snap = arena_.forkSnapshot(tip_snap_, t);
    if (pre_snap == ae::core::kCowInvalidId) {
        arena_.releaseSnapshot(new_tip);
        (void)arena_.restoreFullStateChecked(tip_snap_, work_state_.data());
        return RollbackError::SnapshotRestoreFailed;
    }

    TickSlot& slot = ring_[idx];
    if (slot.pre_snap != ae::core::kCowInvalidId) {
        arena_.releaseSnapshot(slot.pre_snap);
    }
    slot.pre_snap    = pre_snap;
    slot.tick        = t;
    slot.valid       = true;
    slot.used_inputs = used_inputs;

    arena_.releaseSnapshot(tip_snap_);
    tip_snap_ = new_tip;

    current_tick_       = t + 1u;
    stats_.current_tick = current_tick_;

    advanceConfirmedWatermark();
    return RollbackError::Ok;
}

RollbackSubmitResult RollbackTimeline::submitPeerInput(u32 peer_id, u64 tick, const PeerInput& input) {
    RollbackSubmitResult res{};
    if (!initialized_) {
        res.error = RollbackError::NotInitialized;
        return res;
    }
    if (peer_id >= config_.peer_count) {
        res.error = RollbackError::InvalidPeerId;
        return res;
    }
    if (tick < base_tick_) {
        res.error = RollbackError::InputOutsideWindow;
        return res;
    }

    auto& mp = actual_inputs_[peer_id];
    auto existing = mp.find(tick);
    if (existing != mp.end()) {
        if (existing->second == input) {
            res.error = RollbackError::Ok;
            return res; // Idempotent duplicate
        }
        // Equivocation: conflicting authoritative input for an already-recorded (peer_id, tick).
        res.error = RollbackError::ConflictingConfirmedInput;
        return res;
    } else if (tick < confirmed_tick_) {
        res.error = RollbackError::ConflictingConfirmedInput;
        return res;
    }

    if ((tick - confirmed_tick_) >= config_.window_ticks) {
        res.error = RollbackError::InputOutsideWindow;
        return res;
    }
    if (current_tick_ > config_.window_ticks && tick < current_tick_ - config_.window_ticks) {
        res.error = RollbackError::InputOutsideWindow;
        return res;
    }

    // Record authoritative input (rolled back on resimulation failure to keep timeline atomic).
    mp[tick] = input;

    // Future input (not yet simulated): stored cleanly for upcoming advanceTick()
    if (tick >= current_tick_) {
        res.error = RollbackError::Ok;
        return res;
    }

    // Inspect prediction hit/miss at `tick` (committed to stats_ only after rollback succeeds)
    bool has_pred_stat = false;
    bool pred_hit      = false;
    {
        const TickSlot& s = ring_[static_cast<usize>(tick % config_.window_ticks)];
        if (s.valid && s.tick == tick) {
            has_pred_stat = true;
            pred_hit      = (s.used_inputs[peer_id] == input);
        }
    }

    // Find earliest divergent tick t_div in [tick, current_tick_ - 1]
    bool has_div = false;
    u64  t_div   = 0u;
    for (u64 t = tick; t < current_tick_; ++t) {
        const TickSlot& s = ring_[static_cast<usize>(t % config_.window_ticks)];
        if (!s.valid || s.tick != t) {
            mp.erase(tick);
            res.error = RollbackError::InputOutsideWindow;
            return res;
        }
        bool was_actual = false;
        const PeerInput resolved = resolveInputForTick(peer_id, t, was_actual);
        if (resolved != s.used_inputs[peer_id]) {
            has_div = true;
            t_div   = t;
            break;
        }
    }

    if (has_div) {
        const usize div_idx = static_cast<usize>(t_div % config_.window_ticks);
        const ae::core::SnapshotId restore_id = ring_[div_idx].pre_snap;
        if (restore_id == ae::core::kCowInvalidId ||
            !arena_.restoreFullStateChecked(restore_id, work_state_.data())) {
            mp.erase(tick);
            (void)arena_.restoreFullStateChecked(tip_snap_, work_state_.data());
            res.error = RollbackError::SnapshotRestoreFailed;
            return res;
        }

        // Execute resimulation transactionally so any step failure leaves tip_snap_, ring_,
        // actual_inputs_, and work_state_ 100% intact at their pre-call values.
        ae::core::SnapshotId sim_snap = arena_.forkSnapshot(restore_id, t_div);
        if (sim_snap == ae::core::kCowInvalidId) {
            mp.erase(tick);
            (void)arena_.restoreFullStateChecked(tip_snap_, work_state_.data());
            res.error = RollbackError::SnapshotRestoreFailed;
            return res;
        }

        const u64 depth = current_tick_ - t_div;
        std::vector<TickSlot> pending_slots;
        pending_slots.reserve(static_cast<usize>(depth));

        auto abort_resim = [&]() noexcept {
            for (auto& ps : pending_slots) {
                if (ps.pre_snap != ae::core::kCowInvalidId) {
                    arena_.releaseSnapshot(ps.pre_snap);
                    ps.pre_snap = ae::core::kCowInvalidId;
                }
            }
            if (sim_snap != ae::core::kCowInvalidId) {
                arena_.releaseSnapshot(sim_snap);
                sim_snap = ae::core::kCowInvalidId;
            }
            mp.erase(tick);
            (void)arena_.restoreFullStateChecked(tip_snap_, work_state_.data());
        };

        for (u64 t = t_div; t < current_tick_; ++t) {
            TickSlot next_slot{};
            next_slot.valid = true;
            next_slot.tick  = t;

            if (!executeStepChecked(t, next_slot.used_inputs)) {
                abort_resim();
                res.error = RollbackError::RulesFailed;
                return res;
            }

            next_slot.pre_snap = arena_.forkSnapshot(sim_snap, t);
            if (next_slot.pre_snap == ae::core::kCowInvalidId) {
                abort_resim();
                res.error = RollbackError::SnapshotRestoreFailed;
                return res;
            }

            const ae::core::SnapshotId next_sim =
                arena_.commitOpaqueSnapshot(sim_snap, work_state_.data(), t + 1u);
            if (next_sim == ae::core::kCowInvalidId) {
                arena_.releaseSnapshot(next_slot.pre_snap);
                abort_resim();
                res.error = RollbackError::SnapshotRestoreFailed;
                return res;
            }

            arena_.releaseSnapshot(sim_snap);
            sim_snap = next_sim;
            pending_slots.push_back(next_slot);
        }

        // All resimulated ticks succeeded: commit ring slots and tip snapshot atomically.
        for (const TickSlot& ps : pending_slots) {
            const usize slot_idx = static_cast<usize>(ps.tick % config_.window_ticks);
            if (ring_[slot_idx].pre_snap != ae::core::kCowInvalidId) {
                arena_.releaseSnapshot(ring_[slot_idx].pre_snap);
            }
            ring_[slot_idx] = ps;
        }
        arena_.releaseSnapshot(tip_snap_);
        tip_snap_ = sim_snap;

        if (has_pred_stat) {
            if (pred_hit) ++stats_.prediction_hits;
            else ++stats_.prediction_misses;
        }
        ++stats_.rollback_count;
        stats_.resimulated_ticks += depth;
        if (depth > stats_.max_rollback_depth) {
            stats_.max_rollback_depth = depth;
        }

        res.rolled_back       = true;
        res.divergent_tick    = t_div;
        res.resimulated_ticks = depth;
    } else if (has_pred_stat) {
        if (pred_hit) ++stats_.prediction_hits;
        else ++stats_.prediction_misses;
    }

    advanceConfirmedWatermark();
    res.error = RollbackError::Ok;
    return res;
}

void RollbackTimeline::advanceConfirmedWatermark() {
    std::vector<u8> next_confirmed_buf;

    while (confirmed_tick_ < current_tick_) {
        bool all_arrived = true;
        for (u32 p = 0u; p < config_.peer_count; ++p) {
            if (actual_inputs_[p].find(confirmed_tick_) == actual_inputs_[p].end()) {
                all_arrived = false;
                break;
            }
        }
        if (!all_arrived) break;

        for (u32 p = 0u; p < config_.peer_count; ++p) {
            last_confirmed_inputs_[p] = actual_inputs_[p][confirmed_tick_];
        }

        // Release ring slot for the tick being retired below confirmed watermark
        const usize retired_idx = static_cast<usize>(confirmed_tick_ % config_.window_ticks);
        if (ring_[retired_idx].valid && ring_[retired_idx].tick == confirmed_tick_) {
            if (ring_[retired_idx].pre_snap != ae::core::kCowInvalidId) {
                arena_.releaseSnapshot(ring_[retired_idx].pre_snap);
                ring_[retired_idx].pre_snap = ae::core::kCowInvalidId;
            }
            ring_[retired_idx].valid = false;
        }

        ++confirmed_tick_;

        // Resolve the snapshot representing state AT the new confirmed_tick_
        ae::core::SnapshotId next_snap_src = ae::core::kCowInvalidId;
        if (confirmed_tick_ == current_tick_) {
            next_snap_src = tip_snap_;
        } else {
            const usize next_idx = static_cast<usize>(confirmed_tick_ % config_.window_ticks);
            if (ring_[next_idx].valid && ring_[next_idx].tick == confirmed_tick_) {
                next_snap_src = ring_[next_idx].pre_snap;
            }
        }

        if (next_snap_src != ae::core::kCowInvalidId) {
            const u32 num_pages = arena_.snapshotNumPages(next_snap_src);
            alignas(16) u8 old_pg[kPageBytes]{};
            alignas(16) u8 new_pg[kPageBytes]{};
            std::vector<u32> dirty_pages;

            for (u32 p = 0u; p < num_pages; ++p) {
                std::memset(old_pg, 0, kPageBytes);
                std::memset(new_pg, 0, kPageBytes);
                (void)arena_.readPage(confirmed_snap_, p, old_pg, kPageBytes);
                (void)arena_.readPage(next_snap_src, p, new_pg, kPageBytes);
                if (!ae::core::simd_page_equal_4k(old_pg, new_pg)) {
                    dirty_pages.push_back(p);
                }
            }

            if (!dirty_pages.empty()) {
                next_confirmed_buf.resize(work_state_.size());
                if (arena_.restoreFullStateChecked(next_snap_src, next_confirmed_buf.data())) {
                    (void)confirmed_tree_.updateDirtyPages(next_confirmed_buf.data(),
                                                           next_confirmed_buf.size(),
                                                           dirty_pages.data(),
                                                           dirty_pages.size());
                    confirmed_root_ = confirmed_tree_.root();
                }
            }

            const ae::core::SnapshotId forked = arena_.forkSnapshot(next_snap_src, confirmed_tick_);
            if (forked != ae::core::kCowInvalidId) {
                arena_.releaseSnapshot(confirmed_snap_);
                confirmed_snap_ = forked;
            }
        }

        stats_.confirmed_tick = confirmed_tick_;

        // Prune very old actual inputs beyond 2 * window_ticks to keep memory bounded
        const u64 prune_horizon = static_cast<u64>(config_.window_ticks) * 2u;
        if (confirmed_tick_ - base_tick_ > prune_horizon) {
            const u64 cutoff = confirmed_tick_ - prune_horizon;
            for (u32 p = 0u; p < config_.peer_count; ++p) {
                auto& mp = actual_inputs_[p];
                mp.erase(mp.begin(), mp.lower_bound(cutoff));
            }
        }
    }
}

Hash256 RollbackTimeline::currentRoot() const {
    if (!initialized_) return canonicalEmptyHashes()[kTreeDepth];
    SparseMerkleTree tree;
    (void)tree.buildFromBuffer(work_state_.data(), work_state_.size());
    return tree.root();
}

bool RollbackTimeline::copyConfirmedState(std::vector<u8>& out_state) const {
    if (!initialized_ || confirmed_snap_ == ae::core::kCowInvalidId) return false;
    out_state.resize(work_state_.size());
    return arena_.restoreFullStateChecked(confirmed_snap_, out_state.data());
}

// =============================================================================
// ObserverViewFilter Implementation (CutDescV1 Security Projection)
// =============================================================================

ViewFilterError ObserverViewFilter::init(const AeCutDescV1& cut_desc) {
    initialized_ = false;
    fields_.clear();
    ports_.clear();

    if (ae_cut_v1_validate(&cut_desc, nullptr) != AE_CUT_OK) {
        return ViewFilterError::InvalidCutDescriptor;
    }
    if (cut_desc.state_bytes == 0u ||
        cut_desc.state_bytes > static_cast<usize>(kMaxPages) * kPageBytes) {
        return ViewFilterError::InvalidCutDescriptor;
    }

    state_bytes_  = cut_desc.state_bytes;
    rules_digest_ = cut_desc.rules_identity_hash;
    if (cut_desc.field_count > 0u) {
        fields_.assign(cut_desc.fields, cut_desc.fields + cut_desc.field_count);
    }
    if (cut_desc.port_count > 0u) {
        ports_.assign(cut_desc.ports, cut_desc.ports + cut_desc.port_count);
    }

    initialized_ = true;
    return ViewFilterError::Ok;
}

ViewFilterError ObserverViewFilter::projectState(const void* full_state,
                                                 usize state_bytes,
                                                 u64 tick,
                                                 const ObserverPolicy& policy,
                                                 ObserverSyncPacket& out_packet) const {
    out_packet = ObserverSyncPacket{};
    if (!initialized_) return ViewFilterError::InvalidCutDescriptor;
    if (full_state == nullptr || state_bytes != state_bytes_) {
        return ViewFilterError::StateSizeMismatch;
    }

    std::vector<u8> public_mask(state_bytes, 0u);
    std::vector<u8> secret_allowed_mask(state_bytes, 0u);
    std::vector<u8> secret_denied_mask(state_bytes, 0u);

    auto isAllowedSecret = [&](u32 field_id) -> bool {
        return std::find(policy.allowed_secret_field_ids.begin(),
                         policy.allowed_secret_field_ids.end(),
                         field_id) != policy.allowed_secret_field_ids.end();
    };

    // Order-independent byte classification: any denied SECRET_STATE strictly dominates PUBLIC_VIEW
    // regardless of field declaration order in AeCutDescV1.
    for (const AeStateFieldDescV1& f : fields_) {
        const u32 elem_sz = ae_cut_v1_scalar_byte_size(f.scalar_type);
        if (elem_sz == 0u) continue;

        const bool is_secret = (f.flags & AE_FIELD_FLAG_SECRET_STATE) != 0u;
        const bool is_public = (f.flags & AE_FIELD_FLAG_PUBLIC_VIEW) != 0u;
        if (!is_secret && !is_public) continue;

        const bool secret_ok = is_secret && isAllowedSecret(f.field_id);
        for (u32 e = 0u; e < f.element_count; ++e) {
            const usize start = static_cast<usize>(f.byte_offset) +
                                static_cast<usize>(e) * static_cast<usize>(f.stride_bytes);
            for (u32 b = 0u; b < elem_sz; ++b) {
                if (start + b < state_bytes) {
                    const usize idx = start + b;
                    if (is_secret) {
                        if (secret_ok) {
                            secret_allowed_mask[idx] = 1u;
                        } else {
                            secret_denied_mask[idx] = 1u;
                        }
                    } else if (is_public) {
                        public_mask[idx] = 1u;
                    }
                }
            }
        }
    }

    const u8 default_vis = policy.deny_unclassified_bytes ? 0u : 1u;
    std::vector<u8> visible_mask(state_bytes, default_vis);
    for (usize i = 0u; i < state_bytes; ++i) {
        if (secret_denied_mask[i] != 0u) {
            visible_mask[i] = 0u;
        } else if (secret_allowed_mask[i] != 0u || public_mask[i] != 0u) {
            visible_mask[i] = 1u;
        }
    }

    // Apply explicit redacted ranges (always strictly zero-masked)
    for (const ObserverByteRange& r : policy.redacted_ranges) {
        if (r.offset >= state_bytes || r.length == 0u) continue;
        const usize end = std::min<usize>(state_bytes, static_cast<usize>(r.offset) + r.length);
        for (usize i = r.offset; i < end; ++i) {
            visible_mask[i] = 0u;
        }
    }

    const u32 num_pages = static_cast<u32>((state_bytes + kPageBytes - 1u) / kPageBytes);

    // Determine visible page list (strictly ascending unique)
    std::vector<u32> visible_pages;
    if (!policy.allowed_page_indices.empty()) {
        std::vector<u32> allowed = policy.allowed_page_indices;
        std::sort(allowed.begin(), allowed.end());
        allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
        for (u32 p : allowed) {
            if (p < num_pages) {
                visible_pages.push_back(p);
            }
        }
    } else {
        for (u32 p = 0u; p < num_pages; ++p) {
            const usize start = static_cast<usize>(p) * kPageBytes;
            const usize end   = std::min<usize>(state_bytes, start + kPageBytes);
            bool any_vis = false;
            for (usize i = start; i < end; ++i) {
                if (visible_mask[i] != 0u) {
                    any_vis = true;
                    break;
                }
            }
            if (any_vis) {
                visible_pages.push_back(p);
            }
        }
    }

    // Build masked page payloads (every hidden byte is strictly 0x00)
    const auto* src = static_cast<const u8*>(full_state);
    out_packet.tick         = tick;
    out_packet.observer_id  = policy.observer_id;
    out_packet.state_bytes  = state_bytes_;
    out_packet.rules_digest = rules_digest_;
    out_packet.page_indices = visible_pages;
    out_packet.masked_pages_raw.assign(visible_pages.size() * kPageBytes, 0u);

    std::vector<std::pair<u32, const u8*>> page_ptrs;
    page_ptrs.reserve(visible_pages.size());

    for (usize slot = 0u; slot < visible_pages.size(); ++slot) {
        const u32   p     = visible_pages[slot];
        const usize start = static_cast<usize>(p) * kPageBytes;
        const usize end   = std::min<usize>(state_bytes, start + kPageBytes);
        u8*         dst   = out_packet.masked_pages_raw.data() + slot * kPageBytes;
        for (usize i = start; i < end; ++i) {
            if (visible_mask[i] != 0u) {
                dst[i - start] = src[i];
            }
        }
        page_ptrs.emplace_back(p, dst);
    }

    // Build projected SparseMerkleTree strictly over ONLY the observer's masked visible pages
    // (0 bits of any secret byte or secret page hash can ever enter projected_view_root or proof!)
    SparseMerkleTree proj_tree;
    if (!page_ptrs.empty()) {
        (void)proj_tree.updateDirtyPagePointers(page_ptrs);
        MerkleProofError mp_err = MerkleProofError::Ok;
        if (!proj_tree.generateMultiProof(visible_pages, out_packet.projected_proof, &mp_err)) {
            return ViewFilterError::ProofVerificationFailed;
        }
    }
    out_packet.projected_view_root = proj_tree.root();

    return ViewFilterError::Ok;
}

ViewFilterError ObserverViewFilter::verifyPacket(const ObserverSyncPacket& packet) {
    if (packet.masked_pages_raw.size() != packet.page_indices.size() * kPageBytes) {
        return ViewFilterError::ProofVerificationFailed;
    }
    if (packet.page_indices.empty()) {
        if (!packet.projected_proof.sibling_hashes.empty() ||
            packet.projected_view_root != canonicalEmptyHashes()[kTreeDepth]) {
            return ViewFilterError::ProofVerificationFailed;
        }
        return ViewFilterError::Ok;
    }

    std::vector<Hash256> leaves(packet.page_indices.size());
    for (usize i = 0u; i < packet.page_indices.size(); ++i) {
        leaves[i] = hashLeafPage(packet.page_indices[i],
                                 packet.masked_pages_raw.data() + i * kPageBytes);
    }
    MerkleProofError mp_err = MerkleProofError::Ok;
    if (!verifyMultiProof(packet.projected_view_root, packet.page_indices, leaves,
                          packet.projected_proof, &mp_err)) {
        return ViewFilterError::ProofVerificationFailed;
    }
    return ViewFilterError::Ok;
}

// =============================================================================
// ObserverSyncPacket Binary Wire Codec
// =============================================================================

bool serializeObserverSyncPacket(const ObserverSyncPacket& packet,
                                 std::vector<u8>& out_bytes,
                                 ViewFilterError* out_err) {
    out_bytes.clear();
    if (ObserverViewFilter::verifyPacket(packet) != ViewFilterError::Ok) {
        setViewErr(out_err, ViewFilterError::ProofVerificationFailed);
        return false;
    }
    if (packet.page_indices.size() > kMaxObserverPages ||
        packet.projected_proof.sibling_hashes.size() > kMaxObserverSiblings) {
        setViewErr(out_err, ViewFilterError::PacketLimitExceeded);
        return false;
    }

    const usize total =
        72u +
        packet.page_indices.size() * (4u + kPageBytes) +
        packet.projected_proof.sibling_hashes.size() * (4u + 32u);
    out_bytes.reserve(total);

    writeU32Le(out_bytes, kObserverWireMagic);
    writeU32Le(out_bytes, kObserverWireVersion);
    writeU64Le(out_bytes, packet.tick);
    writeU32Le(out_bytes, packet.observer_id);
    writeU32Le(out_bytes, packet.state_bytes);
    writeU64Le(out_bytes, packet.rules_digest);
    out_bytes.insert(out_bytes.end(),
                     packet.projected_view_root.bytes.begin(),
                     packet.projected_view_root.bytes.end());
    writeU32Le(out_bytes, static_cast<u32>(packet.page_indices.size()));
    writeU32Le(out_bytes, static_cast<u32>(packet.projected_proof.sibling_hashes.size()));

    for (u32 p : packet.page_indices) writeU32Le(out_bytes, p);
    if (!packet.masked_pages_raw.empty()) {
        out_bytes.insert(out_bytes.end(),
                         packet.masked_pages_raw.begin(),
                         packet.masked_pages_raw.end());
    }
    for (u32 sid : packet.projected_proof.sibling_node_ids) writeU32Le(out_bytes, sid);
    for (const Hash256& sh : packet.projected_proof.sibling_hashes) {
        out_bytes.insert(out_bytes.end(), sh.bytes.begin(), sh.bytes.end());
    }

    setViewErr(out_err, ViewFilterError::Ok);
    return true;
}

bool deserializeObserverSyncPacket(const u8* data,
                                   usize len,
                                   ObserverSyncPacket& out_packet,
                                   ViewFilterError* out_err) {
    out_packet = ObserverSyncPacket{};
    if (data == nullptr || len < 72u) {
        setViewErr(out_err, ViewFilterError::PacketTruncated);
        return false;
    }

    usize cursor = 0u;
    u32 magic = 0u, version = 0u;
    if (!readU32Le(data, len, cursor, magic) || !readU32Le(data, len, cursor, version)) {
        setViewErr(out_err, ViewFilterError::PacketTruncated);
        return false;
    }
    if (magic != kObserverWireMagic || version != kObserverWireVersion) {
        setViewErr(out_err, ViewFilterError::PacketBadMagicOrVersion);
        return false;
    }

    ObserverSyncPacket pkt{};
    u32 page_count = 0u, sibling_count = 0u;
    if (!readU64Le(data, len, cursor, pkt.tick) ||
        !readU32Le(data, len, cursor, pkt.observer_id) ||
        !readU32Le(data, len, cursor, pkt.state_bytes) ||
        !readU64Le(data, len, cursor, pkt.rules_digest) ||
        !readBytesChecked(data, len, cursor, pkt.projected_view_root.bytes.data(), 32u) ||
        !readU32Le(data, len, cursor, page_count) ||
        !readU32Le(data, len, cursor, sibling_count)) {
        setViewErr(out_err, ViewFilterError::PacketTruncated);
        return false;
    }

    if (page_count > kMaxObserverPages || sibling_count > kMaxObserverSiblings) {
        setViewErr(out_err, ViewFilterError::PacketLimitExceeded);
        return false;
    }

    const usize expected_body =
        static_cast<usize>(page_count) * (4u + kPageBytes) +
        static_cast<usize>(sibling_count) * (4u + 32u);
    const usize remaining = len - cursor;
    if (remaining < expected_body) {
        setViewErr(out_err, ViewFilterError::PacketTruncated);
        return false;
    }
    if (remaining > expected_body) {
        setViewErr(out_err, ViewFilterError::PacketTrailingGarbage);
        return false;
    }

    pkt.page_indices.resize(page_count);
    for (u32 i = 0u; i < page_count; ++i) {
        if (!readU32Le(data, len, cursor, pkt.page_indices[i])) {
            setViewErr(out_err, ViewFilterError::PacketTruncated);
            return false;
        }
    }

    pkt.masked_pages_raw.resize(static_cast<usize>(page_count) * kPageBytes);
    if (!readBytesChecked(data, len, cursor, pkt.masked_pages_raw.data(), pkt.masked_pages_raw.size())) {
        setViewErr(out_err, ViewFilterError::PacketTruncated);
        return false;
    }

    pkt.projected_proof.page_indices = pkt.page_indices;
    pkt.projected_proof.sibling_node_ids.resize(sibling_count);
    for (u32 i = 0u; i < sibling_count; ++i) {
        if (!readU32Le(data, len, cursor, pkt.projected_proof.sibling_node_ids[i])) {
            setViewErr(out_err, ViewFilterError::PacketTruncated);
            return false;
        }
    }
    pkt.projected_proof.sibling_hashes.resize(sibling_count);
    for (u32 i = 0u; i < sibling_count; ++i) {
        if (!readBytesChecked(data, len, cursor, pkt.projected_proof.sibling_hashes[i].bytes.data(), 32u)) {
            setViewErr(out_err, ViewFilterError::PacketTruncated);
            return false;
        }
    }

    const ViewFilterError verr = ObserverViewFilter::verifyPacket(pkt);
    if (verr != ViewFilterError::Ok) {
        setViewErr(out_err, verr);
        return false;
    }

    out_packet = std::move(pkt);
    setViewErr(out_err, ViewFilterError::Ok);
    return true;
}

} // namespace ae::consensus
