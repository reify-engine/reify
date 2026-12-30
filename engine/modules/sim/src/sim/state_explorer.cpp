// src/sim/state_explorer.cpp — Wave 3 C14 Level-Synchronous Deterministic BFS State-Space Explorer.

#include "ae/sim/state_explorer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <queue>
#include <stdexcept>

namespace ae::sim {

namespace {

inline core::u64 mixKey64(const StateKey128& k) noexcept {
    core::u64 h = k.lo ^ (k.hi * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

class AlignedWorkBuf {
public:
    AlignedWorkBuf() = default;
    AlignedWorkBuf(core::usize bytes, core::usize align) { alloc(bytes, align); }
    ~AlignedWorkBuf() noexcept { freeBuf(); }

    AlignedWorkBuf(const AlignedWorkBuf&) = delete;
    AlignedWorkBuf& operator=(const AlignedWorkBuf&) = delete;
    AlignedWorkBuf(AlignedWorkBuf&& o) noexcept : ptr_(o.ptr_), size_(o.size_), align_(o.align_) {
        o.ptr_ = nullptr;
        o.size_ = 0u;
    }

    void alloc(core::usize bytes, core::usize align) {
        freeBuf();
        if (bytes == 0u) return;
        const core::usize eff = (align < 64u) ? 64u : align;
        const core::usize padded = ((bytes + eff - 1u) / eff) * eff;
        void* p = std::aligned_alloc(eff, padded);
        if (!p) throw std::bad_alloc();
        std::memset(p, 0, padded);
        ptr_   = static_cast<core::u8*>(p);
        size_  = bytes;
        align_ = eff;
    }

    void freeBuf() noexcept {
        if (ptr_) {
            std::free(ptr_);
            ptr_  = nullptr;
            size_ = 0u;
        }
    }

    core::u8*       data() noexcept { return ptr_; }
    const core::u8* data() const noexcept { return ptr_; }
    core::usize     size() const noexcept { return size_; }

private:
    core::u8*   ptr_   = nullptr;
    core::usize size_  = 0u;
    core::usize align_ = 64u;
};

struct ExploreNode {
    core::u32           node_id        = 0u;
    core::u32           parent_id      = VisitedStateSet::kNotFound;
    core::u32           action_idx     = 0u;
    core::u32           depth          = 0u;
    core::SnapshotId    snap_id        = core::kCowInvalidId;
    core::u64           state_hash_64  = 0u;
    core::u64           merkle_root_64 = 0u;
    AeStepSummaryV3     summary{};
    bool                is_terminal    = false;
    bool                is_target      = false;
    bool                is_violation   = false;
    bool                expanded       = false;
    bool                has_cut_edge   = false;
    std::string         violation_id;
    std::vector<core::u32> out_edges;
};

struct TransitionOut {
    core::u32        parent_frontier_idx = 0u;
    core::u32        action_idx          = 0u;
    StateKey128      dedup_key{};
    core::u64        merkle_root_64      = 0u;
    core::SnapshotId temp_snap           = core::kCowInvalidId;
    AeStepSummaryV3  summary{};
    int              step_rc             = AE_V3_OK;
    bool             step_failed         = false;
    bool             dedup_failed        = false;
    bool             is_terminal         = false;
    bool             is_target           = false;
    bool             is_violation        = false;
    bool             already_prev_seen   = false;
    std::string      violation_id;
    std::string      dedup_error;
};

struct WitnessTransition {
    bool            found          = false;
    core::u32       parent_node_id = VisitedStateSet::kNotFound;
    core::u32       action_idx     = 0u;
    core::u32       target_node_id = VisitedStateSet::kNotFound;
    core::u32       depth          = 0u;
    core::u64       merkle_root_64 = 0u;
    AeStepSummaryV3 summary{};
    std::string     detail;
};

bool computeDedupKey(const AeGameV3* api,
                     const void* state_buf,
                     core::usize state_bytes,
                     const AeStepSummaryV3& summary,
                     const StateExploreOptions& opts,
                     std::vector<AeEntityObsRecord>& scratch_entities,
                     std::vector<core::u8>& scratch_masked_state,
                     StateKey128& out_key,
                     core::u64& out_merkle_64,
                     std::string& out_error) noexcept {
    if (opts.dedup_mode == StateDedupMode::SummaryHash64) {
        const core::MerkleRoot256 m = core::IncrementalMerkleStateHasher::computeFullRoot256(state_buf, state_bytes);
        out_merkle_64 = m.w[0];
        core::u64 tag[3] = {summary.state_hash_64,
                            static_cast<core::u64>(summary.exec_state),
                            static_cast<core::u64>(summary.outcome_id)};
        out_key = StateKey128{
            core::xxh3_64(tag, sizeof(tag), 0x4558504C53554D31ULL),
            core::xxh3_64(tag, sizeof(tag), 0x4558504C53554D32ULL)
        };
        return true;
    }

    if (opts.dedup_mode == StateDedupMode::EntityQuantized) {
        if (api->extract_entities == nullptr) {
            out_error = "StateSpaceExplorer: EntityQuantized dedup requires extract_entities callback";
            return false;
        }
        const core::MerkleRoot256 m = core::IncrementalMerkleStateHasher::computeFullRoot256(state_buf, state_bytes);
        out_merkle_64 = m.w[0];
        AeEntityObsHeader hdr{};
        const core::u32 cap = static_cast<core::u32>(scratch_entities.size());
        const int rc = api->extract_entities(state_buf, &hdr, scratch_entities.data(), cap);
        if (rc != AE_V3_OK) {
            out_error = "StateSpaceExplorer: extract_entities failed with code " + std::to_string(rc);
            return false;
        }
        if (hdr.entity_count > cap) {
            out_error = "StateSpaceExplorer: extract_entities returned entity_count=" +
                        std::to_string(hdr.entity_count) + " exceeding capacity=" + std::to_string(cap);
            return false;
        }
        const core::u32 n = hdr.entity_count;
        core::u64 meta[4] = {
            static_cast<core::u64>(n),
            static_cast<core::u64>(summary.exec_state),
            static_cast<core::u64>(summary.outcome_id),
            summary.l3_event_mask
        };
        const core::u64 h_meta = core::xxh3_64(meta, sizeof(meta), 0x4558504C454E5431ULL);
        const core::u64 h_ent0 = (n > 0u)
            ? core::xxh3_64(scratch_entities.data(), static_cast<core::usize>(n) * sizeof(AeEntityObsRecord), h_meta)
            : h_meta;
        const core::u64 h_ent1 = (n > 0u)
            ? core::xxh3_64(scratch_entities.data(), static_cast<core::usize>(n) * sizeof(AeEntityObsRecord),
                            h_meta ^ 0x9E3779B97F4A7C15ULL)
            : (h_meta ^ 0xBF58476D1CE4E5B9ULL);
        out_key = StateKey128{h_ent0, h_ent1};
        return true;
    }

    // StateDedupMode::CowMerkle (default): 64-way 2-level IncrementalMerkleStateHasher root
    if (opts.ignore_byte_ranges.empty()) {
        const core::MerkleRoot256 m = core::IncrementalMerkleStateHasher::computeFullRoot256(state_buf, state_bytes);
        out_merkle_64 = m.w[0];
        out_key = StateKey128{m.w[0], m.w[1]};
        return true;
    }

    // Apply validated ignored byte ranges onto worker-local copy before Merkle hashing (leaves live state untouched).
    if (scratch_masked_state.size() != state_bytes) {
        scratch_masked_state.resize(state_bytes);
    }
    std::memcpy(scratch_masked_state.data(), state_buf, state_bytes);
    for (const auto& r : opts.ignore_byte_ranges) {
        if (r.length == 0u) continue;
        std::memset(scratch_masked_state.data() + r.offset, 0, r.length);
    }
    const core::MerkleRoot256 m = core::IncrementalMerkleStateHasher::computeFullRoot256(
        scratch_masked_state.data(), state_bytes);
    out_merkle_64 = m.w[0];
    out_key = StateKey128{m.w[0], m.w[1]};
    return true;
}

bool evaluateTarget(const void* state_buf,
                    core::usize state_bytes,
                    const AeStepSummaryV3& summary,
                    const StateExploreOptions& opts) {
    if (opts.custom_target_predicate) {
        return opts.custom_target_predicate(state_buf, state_bytes, summary);
    }
    if (opts.target_outcome_id != 0u && opts.target_l3_mask != 0ULL) {
        return (summary.outcome_id == opts.target_outcome_id) &&
               ((summary.l3_event_mask & opts.target_l3_mask) == opts.target_l3_mask);
    }
    if (opts.target_outcome_id != 0u) {
        return summary.outcome_id == opts.target_outcome_id;
    }
    if (opts.target_l3_mask != 0ULL) {
        return (summary.l3_event_mask & opts.target_l3_mask) == opts.target_l3_mask;
    }
    return opts.target_exec_finished && (summary.exec_state == AE_EXEC_FINISHED);
}

void buildCounterexampleFromActionPath(const std::vector<core::u32>& action_path,
                                       const std::vector<ExploreAction>& actions,
                                       ExploreFinding& out_finding) {
    out_finding.action_path = action_path;
    out_finding.counterexample_events.clear();
    out_finding.counterexample_payload.clear();
    out_finding.counterexample_events.reserve(action_path.size());

    for (core::usize t = 0u; t < action_path.size(); ++t) {
        const ExploreAction& act = actions[action_path[t]];
        AeInputEventV3 ev = act.event;
        ev.tick       = static_cast<core::u64>(t);
        ev.command_id = (act.event.command_id != 0u) ? act.event.command_id : static_cast<core::u32>(t + 1u);
        if (!act.payload.empty()) {
            ev.payload_offset = static_cast<core::u32>(out_finding.counterexample_payload.size());
            ev.payload_len    = static_cast<core::u32>(act.payload.size());
            out_finding.counterexample_payload.insert(
                out_finding.counterexample_payload.end(), act.payload.begin(), act.payload.end());
        } else {
            ev.payload_offset = 0u;
            ev.payload_len    = 0u;
        }
        out_finding.counterexample_events.push_back(ev);
    }
}

void buildCounterexampleFromNode(const std::vector<ExploreNode>& nodes,
                                 core::u32 target_node_id,
                                 const std::vector<ExploreAction>& actions,
                                 ExploreFinding& out_finding) {
    std::vector<core::u32> rev_actions;
    core::u32 cur = target_node_id;
    while (cur != VisitedStateSet::kNotFound && nodes[cur].parent_id != VisitedStateSet::kNotFound) {
        rev_actions.push_back(nodes[cur].action_idx);
        cur = nodes[cur].parent_id;
    }
    std::reverse(rev_actions.begin(), rev_actions.end());
    buildCounterexampleFromActionPath(rev_actions, actions, out_finding);
}

void buildCounterexampleFromTransition(const std::vector<ExploreNode>& nodes,
                                       core::u32 parent_node_id,
                                       core::u32 final_action_idx,
                                       const std::vector<ExploreAction>& actions,
                                       ExploreFinding& out_finding) {
    std::vector<core::u32> rev_actions;
    if (parent_node_id != VisitedStateSet::kNotFound) {
        rev_actions.push_back(final_action_idx);
        core::u32 cur = parent_node_id;
        while (cur != VisitedStateSet::kNotFound && nodes[cur].parent_id != VisitedStateSet::kNotFound) {
            rev_actions.push_back(nodes[cur].action_idx);
            cur = nodes[cur].parent_id;
        }
        std::reverse(rev_actions.begin(), rev_actions.end());
    }
    buildCounterexampleFromActionPath(rev_actions, actions, out_finding);
}

core::u64 foldLevelHash(const std::vector<core::u64>& hashes, core::u32 depth) noexcept {
    const core::u64 seed = 0x4558504C4C564C30ULL ^ (static_cast<core::u64>(depth) * 0x9E3779B97F4A7C15ULL);
    if (hashes.empty()) return core::xxh3_64(&seed, sizeof(seed), seed);
    return core::DeterministicThreadPool::reduce_ordered_xxh3(hashes.data(), hashes.size(), seed);
}

} // namespace

// =========================================================================
// VisitedStateSet
// =========================================================================
void VisitedStateSet::clear() noexcept {
    for (auto& s : slots_) {
        s.occupied = 0u;
        s.node_id  = kNotFound;
    }
    count_ = 0u;
}

void VisitedStateSet::reserve(core::usize expected_entries) {
    core::usize cap = 1024u;
    const core::usize needed = expected_entries * 2u;
    while (cap < needed) cap <<= 1u;
    if (cap > slots_.size()) {
        rehash(cap);
    }
}

void VisitedStateSet::rehash(core::usize new_cap) {
    std::vector<Slot> old = std::move(slots_);
    slots_.assign(new_cap, Slot{});
    mask_  = new_cap - 1u;
    count_ = 0u;
    for (const auto& s : old) {
        if (!s.occupied) continue;
        core::usize idx = static_cast<core::usize>(mixKey64(s.key)) & mask_;
        while (slots_[idx].occupied) {
            idx = (idx + 1u) & mask_;
        }
        slots_[idx] = s;
        ++count_;
    }
}

core::u32 VisitedStateSet::find(const StateKey128& key) const noexcept {
    if (slots_.empty()) return kNotFound;
    core::usize idx = static_cast<core::usize>(mixKey64(key)) & mask_;
    for (;;) {
        const Slot& s = slots_[idx];
        if (!s.occupied) return kNotFound;
        if (s.key == key) return s.node_id;
        idx = (idx + 1u) & mask_;
    }
}

bool VisitedStateSet::insert(const StateKey128& key, core::u32 node_id, core::u32* out_existing) {
    if (slots_.empty()) {
        rehash(1024u);
    } else if ((count_ + 1u) * 10u >= slots_.size() * 6u) {
        rehash(slots_.size() * 2u);
    }
    core::usize idx = static_cast<core::usize>(mixKey64(key)) & mask_;
    for (;;) {
        Slot& s = slots_[idx];
        if (!s.occupied) {
            s.key      = key;
            s.node_id  = node_id;
            s.occupied = 1u;
            ++count_;
            return true;
        }
        if (s.key == key) {
            if (out_existing) *out_existing = s.node_id;
            return false;
        }
        idx = (idx + 1u) & mask_;
    }
}

// =========================================================================
// StateSpaceExplorer
// =========================================================================
std::vector<ExploreAction> StateSpaceExplorer::buildDefaultActionSpace(core::u32 action_count,
                                                                       bool include_noop) {
    std::vector<ExploreAction> out;
    const core::u32 start = include_noop ? 0u : 1u;
    out.reserve(action_count + (include_noop ? 1u : 0u));
    for (core::u32 a = start; a <= action_count; ++a) {
        ExploreAction ea{};
        ea.event.source = 1u;
        ea.event.action = a;
        ea.label        = (a == 0u) ? "noop" : ("action_" + std::to_string(a));
        out.push_back(std::move(ea));
    }
    return out;
}

StateExploreResult StateSpaceExplorer::explore(const AeGameV3* api, const StateExploreOptions& opts) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    StateExploreResult res{};
    res.num_threads = std::max<core::u32>(1u, std::min<core::u32>(opts.num_threads, core::kThreadPoolMaxWorkers));

    if (!ae_v3_validate_table(api)) {
        res.error_message = "StateSpaceExplorer: invalid ABI v3 plugin table";
        return res;
    }
    if (opts.action_space.empty()) {
        res.error_message = "StateSpaceExplorer: action_space must contain at least 1 action";
        return res;
    }

    const core::usize state_bytes = api->state_bytes;
    const core::usize state_align = api->state_align;
    const core::u32   max_states  = std::max<core::u32>(1u, opts.max_unique_states);
    const core::u32   num_actions = static_cast<core::u32>(opts.action_space.size());

    // Validate ignore_byte_ranges strictly against state_bytes before searching (A095).
    for (core::usize i = 0u; i < opts.ignore_byte_ranges.size(); ++i) {
        const auto& r = opts.ignore_byte_ranges[i];
        if (static_cast<core::usize>(r.offset) > state_bytes ||
            static_cast<core::usize>(r.length) > (state_bytes - static_cast<core::usize>(r.offset)) ||
            (r.length > 0u && static_cast<core::usize>(r.offset) == state_bytes)) {
            res.error_message = "StateSpaceExplorer: ignore_byte_ranges[" + std::to_string(i) +
                                "] (" + std::to_string(r.offset) + ":" + std::to_string(r.length) +
                                ") exceeds state_bytes=" + std::to_string(state_bytes);
            return res;
        }
    }
    if (opts.dedup_mode == StateDedupMode::EntityQuantized && api->extract_entities == nullptr) {
        res.error_message = "StateSpaceExplorer: EntityQuantized dedup requires extract_entities callback";
        return res;
    }

    // Initialize root state
    AlignedWorkBuf root_buf(state_bytes, state_align);
    const int rc_create = api->create_v3(
        opts.seed,
        opts.config_bytes.empty() ? nullptr : opts.config_bytes.data(),
        static_cast<core::u32>(opts.config_bytes.size()),
        opts.data_pack_bytes.empty() ? nullptr : opts.data_pack_bytes.data(),
        static_cast<core::u32>(opts.data_pack_bytes.size()),
        root_buf.data());
    if (rc_create != AE_V3_OK) {
        res.error_message = "StateSpaceExplorer: create_v3 failed with code " + std::to_string(rc_create);
        return res;
    }
    struct RootBufGuard {
        const AeGameV3* api  = nullptr;
        void*           data = nullptr;
        ~RootBufGuard() {
            if (api && api->destroy && data) {
                api->destroy(data);
            }
        }
    } root_guard{api, root_buf.data()};

    core::CowRadixArena arena;
    const core::u32 pages_per_state = static_cast<core::u32>((state_bytes + core::kCowPageBytes - 1u) >> core::kCowPageShift);
    const core::u32 reserve_snaps   = std::min<core::u32>(max_states, 4096u);
    arena.reserve(std::min<core::u32>(reserve_snaps * std::max<core::u32>(1u, pages_per_state), 32768u),
                  reserve_snaps,
                  reserve_snaps);

    const core::SnapshotId root_snap = arena.createBaseSnapshot(root_buf.data(), state_bytes, 0u);

    std::vector<AeEntityObsRecord> root_entities(std::max<core::u32>(api->max_entities, 16u));
    std::vector<core::u8>          root_masked;
    AeStepSummaryV3 root_summary{};
    root_summary.exec_state = AE_EXEC_RUNNING;
    StateKey128 root_key{};
    core::u64 root_merkle64 = 0u;
    std::string root_dedup_err;
    if (!computeDedupKey(api, root_buf.data(), state_bytes, root_summary, opts,
                         root_entities, root_masked, root_key, root_merkle64, root_dedup_err)) {
        arena.releaseSnapshot(root_snap);
        res.error_message = root_dedup_err;
        return res;
    }

    VisitedStateSet visited(std::min<core::usize>(max_states, 65536u));
    std::vector<ExploreNode> nodes;
    nodes.reserve(std::min<core::usize>(max_states, 65536u));

    ExploreNode root_node{};
    root_node.node_id        = 0u;
    root_node.parent_id      = VisitedStateSet::kNotFound;
    root_node.depth          = 0u;
    root_node.snap_id        = root_snap;
    root_node.merkle_root_64 = root_merkle64;
    root_node.summary        = root_summary;
    root_node.is_target      = opts.detect_target &&
                               evaluateTarget(root_buf.data(), state_bytes, root_summary, opts);
    nodes.push_back(std::move(root_node));
    visited.insert(root_key, 0u);

    std::vector<core::u32> frontier;
    if (!nodes[0].is_target) {
        frontier.push_back(0u);
    }

    const AeHostSpeedV3 host_speed = ae_host_speed_v3_make(1u, 1u);
    std::vector<core::u64> level_hashes;
    WitnessTransition first_invariant{};
    WitnessTransition first_target{};
    if (nodes[0].is_target) {
        first_target.found          = true;
        first_target.parent_node_id = VisitedStateSet::kNotFound;
        first_target.target_node_id = 0u;
        first_target.depth          = 0u;
        first_target.merkle_root_64 = root_merkle64;
        first_target.summary        = root_summary;
    }

    auto& pool = core::shared_deterministic_pool(res.num_threads);

    // Pre-allocate per-worker thread-local scratch buffers once across all levels.
    struct WorkerScratch {
        AlignedWorkBuf                 work_buf;
        std::vector<AeEntityObsRecord> entities;
        std::vector<core::u8>          masked_state;
        core::SnapshotId               last_parent_snap = core::kCowInvalidId;
        bool                           touched          = false;
    };
    std::vector<WorkerScratch> workers(res.num_threads);
    const core::u32 entity_cap = std::max<core::u32>(api->max_entities, 16u);
    for (auto& w : workers) {
        w.work_buf.alloc(state_bytes, state_align);
        w.entities.resize(entity_cap);
    }
    struct WorkerScratchGuard {
        const AeGameV3*             api = nullptr;
        std::vector<WorkerScratch>& workers;
        ~WorkerScratchGuard() {
            if (!api || !api->destroy) return;
            for (auto& w : workers) {
                if (w.touched && w.work_buf.data() != nullptr) {
                    api->destroy(w.work_buf.data());
                    w.touched = false;
                }
            }
        }
    } worker_guard{api, workers};

    bool frontier_truncated = false;
    bool stopped_early      = false;

    for (core::u32 depth = 0u; depth < opts.max_depth && !frontier.empty(); ++depth) {
        if (opts.stop_on_invariant && first_invariant.found) {
            stopped_early = true;
            break;
        }
        if (opts.detect_target && opts.stop_on_target && first_target.found) {
            stopped_early = true;
            break;
        }

        const core::usize frontier_cnt = std::min<core::usize>(frontier.size(), opts.max_frontier_per_level);
        if (frontier_cnt < frontier.size()) {
            frontier_truncated     = true;
            res.hit_frontier_limit = true;
        }
        const core::usize job_count    = frontier_cnt * static_cast<core::usize>(num_actions);
        std::vector<TransitionOut> trans(job_count);

        // Parallel Phase: read-only on `visited` and parent CoW snapshots; zero lock contention on `trans[j]`.
        pool.parallel_for_fast(job_count, res.num_threads, [&](core::u32 wid, core::usize j) {
            WorkerScratch& ws = workers[wid];
            const core::usize p_idx = j / num_actions;
            const core::u32   a_idx = static_cast<core::u32>(j % num_actions);
            const ExploreNode& parent = nodes[frontier[p_idx]];
            const ExploreAction& act  = opts.action_space[a_idx];

            arena.restoreFullState(parent.snap_id, ws.work_buf.data());
            ws.touched = true;

            AeInputEventV3 ev = act.event;
            ev.tick           = static_cast<core::u64>(depth);
            ev.command_id     = (act.event.command_id != 0u) ? act.event.command_id : static_cast<core::u32>(depth + 1u);
            ev.payload_offset = 0u;
            ev.payload_len    = static_cast<core::u32>(act.payload.size());

            AeStepSummaryV3   curr_summary{};
            AeCommandResultV3 cmd_res{};
            core::u32         cmd_res_cnt = 1u;
            const int rc = api->step_v3(
                ws.work_buf.data(),
                &ev,
                1u,
                act.payload.empty() ? nullptr : act.payload.data(),
                static_cast<core::u32>(act.payload.size()),
                &host_speed,
                &curr_summary,
                &cmd_res,
                &cmd_res_cnt);

            TransitionOut& out      = trans[j];
            out.parent_frontier_idx = static_cast<core::u32>(p_idx);
            out.action_idx          = a_idx;
            out.summary             = curr_summary;
            out.step_rc             = rc;

            // Always process execution errors before optional invariant checks (A093).
            if (rc != AE_V3_OK) {
                out.step_failed = true;
                out.is_terminal = true;
                if (opts.detect_invariants) {
                    out.is_violation = true;
                    out.violation_id = "STEP_ERROR_" + std::to_string(rc);
                }
            } else if (opts.detect_invariants) {
                if (api->check_invariants != nullptr) {
                    char vbuf[128]{};
                    const AeStepSummaryV3* prev_ptr = (depth == 0u) ? nullptr : &parent.summary;
                    if (api->check_invariants(ws.work_buf.data(), prev_ptr, &curr_summary, vbuf, sizeof(vbuf)) != 0) {
                        out.is_violation = true;
                        out.violation_id = (vbuf[0] != '\0') ? std::string(vbuf) : "INVARIANT_VIOLATION";
                    }
                }
                if (!out.is_violation && curr_summary.exec_state == AE_EXEC_ERROR) {
                    const char* err  = api->get_last_error ? api->get_last_error(ws.work_buf.data()) : nullptr;
                    out.is_violation = true;
                    out.violation_id = (err && err[0] != '\0') ? ("EXEC_ERROR:" + std::string(err)) : "EXEC_ERROR";
                }
            }

            out.is_terminal = out.step_failed || out.is_violation ||
                              curr_summary.exec_state == AE_EXEC_FINISHED ||
                              curr_summary.exec_state == AE_EXEC_ERROR;
            out.is_target   = opts.detect_target && !out.step_failed && !out.is_violation &&
                              evaluateTarget(ws.work_buf.data(), state_bytes, curr_summary, opts);

            if (!out.step_failed || opts.detect_invariants) {
                if (!computeDedupKey(api, ws.work_buf.data(), state_bytes, curr_summary, opts,
                                     ws.entities, ws.masked_state, out.dedup_key, out.merkle_root_64,
                                     out.dedup_error)) {
                    out.dedup_failed = true;
                    return;
                }
                // Fast read-only check against prior levels: skip CoW snapshot allocation on known duplicates!
                if (visited.contains(out.dedup_key)) {
                    out.already_prev_seen = true;
                } else if (!out.is_terminal && !out.is_target) {
                    out.temp_snap = arena.commitOpaqueSnapshot(parent.snap_id, ws.work_buf.data(), depth + 1u);
                }
            }
        });

        // Deterministic Merge Barrier (strict index order j = 0 .. job_count - 1 -> 1T == 8T 0-bit exact!)
        // First check for unrecoverable step errors (when detect_invariants == false) or dedup extraction errors.
        std::string fatal_error;
        for (core::usize j = 0u; j < job_count; ++j) {
            const TransitionOut& tr = trans[j];
            if (tr.step_failed && !opts.detect_invariants) {
                fatal_error = "StateSpaceExplorer: step_v3 failed with code " + std::to_string(tr.step_rc) +
                              " at depth " + std::to_string(depth);
                break;
            }
            if (tr.dedup_failed) {
                fatal_error = tr.dedup_error;
                break;
            }
        }
        if (!fatal_error.empty()) {
            for (auto& tr : trans) {
                if (tr.temp_snap != core::kCowInvalidId) {
                    arena.releaseSnapshot(tr.temp_snap);
                    tr.temp_snap = core::kCowInvalidId;
                }
            }
            for (core::u32 nid : frontier) {
                if (nodes[nid].snap_id != core::kCowInvalidId) {
                    arena.releaseSnapshot(nodes[nid].snap_id);
                    nodes[nid].snap_id = core::kCowInvalidId;
                }
            }
            res.error_message = std::move(fatal_error);
            return res;
        }

        ExploreLevelStats lvl{};
        lvl.depth                 = depth;
        lvl.frontier_size         = static_cast<core::u32>(frontier_cnt);
        lvl.transitions_evaluated = static_cast<core::u64>(job_count);

        std::vector<core::u32> next_frontier;
        std::vector<core::u64> trans_hashes;
        trans_hashes.reserve(job_count);

        for (core::usize p = 0u; p < frontier_cnt; ++p) {
            nodes[frontier[p]].expanded = true;
            nodes[frontier[p]].out_edges.reserve(num_actions);
        }

        for (core::usize j = 0u; j < job_count; ++j) {
            TransitionOut& tr = trans[j];
            const core::u32 parent_node_id = frontier[tr.parent_frontier_idx];
            trans_hashes.push_back(tr.merkle_root_64 ^ (static_cast<core::u64>(tr.summary.exec_state) << 56));

            // Record transition-level invariant violations and targets BEFORE deduplication & capacity pruning (A092).
            const bool capture_inv = tr.is_violation && !first_invariant.found;
            if (capture_inv) {
                first_invariant.found          = true;
                first_invariant.parent_node_id = parent_node_id;
                first_invariant.action_idx     = tr.action_idx;
                first_invariant.target_node_id = parent_node_id;
                first_invariant.depth          = depth + 1u;
                first_invariant.merkle_root_64 = tr.merkle_root_64;
                first_invariant.summary        = tr.summary;
                first_invariant.detail         = tr.violation_id;
            }
            const bool capture_tgt = opts.detect_target && tr.is_target && !first_target.found;
            if (capture_tgt) {
                first_target.found          = true;
                first_target.parent_node_id = parent_node_id;
                first_target.action_idx     = tr.action_idx;
                first_target.target_node_id = parent_node_id;
                first_target.depth          = depth + 1u;
                first_target.merkle_root_64 = tr.merkle_root_64;
                first_target.summary        = tr.summary;
            }

            core::u32 existing_id = VisitedStateSet::kNotFound;
            const bool can_add    = nodes.size() < max_states;
            if (!can_add) {
                existing_id = visited.find(tr.dedup_key);
                if (existing_id != VisitedStateSet::kNotFound) {
                    nodes[parent_node_id].out_edges.push_back(existing_id);
                    if (capture_inv) first_invariant.target_node_id = existing_id;
                    if (capture_tgt) first_target.target_node_id    = existing_id;
                    ++lvl.pruned_duplicates;
                } else {
                    nodes[parent_node_id].has_cut_edge = true;
                    res.hit_state_limit = true;
                }
                if (tr.temp_snap != core::kCowInvalidId) {
                    arena.releaseSnapshot(tr.temp_snap);
                    tr.temp_snap = core::kCowInvalidId;
                }
                continue;
            }

            const core::u32 candidate_id = static_cast<core::u32>(nodes.size());
            if (visited.insert(tr.dedup_key, candidate_id, &existing_id)) {
                ExploreNode child{};
                child.node_id        = candidate_id;
                child.parent_id      = parent_node_id;
                child.action_idx     = tr.action_idx;
                child.depth          = depth + 1u;
                child.snap_id        = tr.temp_snap;
                child.state_hash_64  = tr.summary.state_hash_64;
                child.merkle_root_64 = tr.merkle_root_64;
                child.summary        = tr.summary;
                child.is_terminal    = tr.is_terminal;
                child.is_target      = tr.is_target;
                child.is_violation   = tr.is_violation;
                child.violation_id   = std::move(tr.violation_id);
                tr.temp_snap         = core::kCowInvalidId;

                if (capture_inv) first_invariant.target_node_id = candidate_id;
                if (capture_tgt) first_target.target_node_id    = candidate_id;
                if (!child.is_terminal && !child.is_target) {
                    next_frontier.push_back(candidate_id);
                }
                nodes.push_back(std::move(child));
                nodes[parent_node_id].out_edges.push_back(candidate_id);
                ++lvl.new_unique_states;
            } else {
                // Already visited (earlier depth or earlier job j' < j in this same level)
                if (tr.temp_snap != core::kCowInvalidId) {
                    arena.releaseSnapshot(tr.temp_snap);
                    tr.temp_snap = core::kCowInvalidId;
                }
                if (capture_inv) first_invariant.target_node_id = existing_id;
                if (capture_tgt) first_target.target_node_id    = existing_id;
                nodes[parent_node_id].out_edges.push_back(existing_id);
                ++lvl.pruned_duplicates;
            }
        }

        // Release parent-level CoW snapshots now that next_frontier owns its own CoW snapshots.
        const core::CowArenaStats st = arena.stats();
        res.cow_peak_active_snapshots = std::max(res.cow_peak_active_snapshots, st.active_snapshots);
        res.cow_total_allocated_bytes = std::max(res.cow_total_allocated_bytes, st.total_allocated_bytes);

        for (core::u32 nid : frontier) {
            if (nodes[nid].snap_id != core::kCowInvalidId) {
                arena.releaseSnapshot(nodes[nid].snap_id);
                nodes[nid].snap_id = core::kCowInvalidId;
            }
        }

        lvl.level_frontier_hash = foldLevelHash(trans_hashes, depth);
        level_hashes.push_back(lvl.level_frontier_hash);
        res.total_transitions += lvl.transitions_evaluated;
        res.duplicates_pruned += lvl.pruned_duplicates;
        res.max_depth_reached  = depth + 1u;
        res.levels.push_back(lvl);

        frontier = std::move(next_frontier);
        if (res.hit_state_limit) break;
    }

    // Release remaining frontier snapshots cleanly (0 leaks under ASan/LSan).
    for (core::u32 nid : frontier) {
        if (nodes[nid].snap_id != core::kCowInvalidId) {
            arena.releaseSnapshot(nodes[nid].snap_id);
            nodes[nid].snap_id = core::kCowInvalidId;
        }
    }

    res.exhausted_state_space = frontier.empty() && !res.hit_state_limit && !frontier_truncated && !stopped_early;
    res.unique_states_visited = static_cast<core::u64>(nodes.size());
    res.aggregate_frontier_hash = core::DeterministicThreadPool::reduce_ordered_xxh3(
        level_hashes.empty() ? nullptr : level_hashes.data(),
        level_hashes.size(),
        0x4558504C41474731ULL);

    // 1. Emit shortest INVARIANT_VIOLATION finding
    if (opts.detect_invariants && first_invariant.found) {
        ExploreFinding f{};
        f.kind           = ExploreFindingKind::InvariantViolation;
        f.depth          = first_invariant.depth;
        f.node_id        = first_invariant.target_node_id;
        f.state_hash_64  = first_invariant.summary.state_hash_64;
        f.merkle_root_64 = first_invariant.merkle_root_64;
        f.outcome_id     = first_invariant.summary.outcome_id;
        f.exec_state     = first_invariant.summary.exec_state;
        f.detail         = first_invariant.detail;
        buildCounterexampleFromTransition(nodes, first_invariant.parent_node_id,
                                          first_invariant.action_idx, opts.action_space, f);
        res.found_invariant_violation = true;
        res.findings.push_back(std::move(f));
    }

    // 2. Graph-Exact Reverse-Reachability + Bounded Progress Horizon SOFTLOCK_DEAD_END detector (A089, A091)
    if (opts.detect_softlocks && !nodes.empty()) {
        const core::usize N = nodes.size();
        constexpr core::u32 kInfDist = 0xFFFFFFFFu;
        std::vector<std::vector<core::u32>> rev_edges(N);
        std::vector<core::u32> dist_to_escape(N, kInfDist);
        std::queue<core::u32> q;

        auto is_escape_seed = [](const ExploreNode& nu) noexcept -> bool {
            return nu.is_target ||
                   (nu.summary.exec_state == AE_EXEC_FINISHED && !nu.is_violation) ||
                   (!nu.expanded && !nu.is_terminal) ||
                   nu.has_cut_edge;
        };

        for (core::usize u = 0u; u < N; ++u) {
            const ExploreNode& nu = nodes[u];
            for (core::u32 v : nu.out_edges) {
                if (v < N) rev_edges[v].push_back(static_cast<core::u32>(u));
            }
            if (is_escape_seed(nu)) {
                dist_to_escape[u] = 0u;
                q.push(static_cast<core::u32>(u));
            }
        }
        while (!q.empty()) {
            const core::u32 cur = q.front();
            q.pop();
            const core::u32 next_d = dist_to_escape[cur] + 1u;
            for (core::u32 prev : rev_edges[cur]) {
                if (dist_to_escape[prev] == kInfDist) {
                    dist_to_escape[prev] = next_d;
                    q.push(prev);
                }
            }
        }

        // Phase A: Exact inescapable closed-trap softlocks (dist_to_escape == INF).
        // Canonical BFS order guarantees the first expanded non-terminal, non-target, non-cut node
        // with no path of any length to an escape seed is the exact shortest-path trap entry.
        for (core::usize u = 0u; u < N; ++u) {
            const ExploreNode& nu = nodes[u];
            if (!nu.expanded || nu.is_terminal || nu.is_target || nu.has_cut_edge ||
                dist_to_escape[u] != kInfDist) {
                continue;
            }
            std::vector<core::u8> in_trap(N, 0u);
            std::queue<core::u32> fq;
            in_trap[u] = 1u;
            fq.push(static_cast<core::u32>(u));
            core::u32 trap_sz = 0u;
            while (!fq.empty()) {
                const core::u32 x = fq.front();
                fq.pop();
                ++trap_sz;
                for (core::u32 y : nodes[x].out_edges) {
                    if (y < N && !in_trap[y]) {
                        in_trap[y] = 1u;
                        fq.push(y);
                    }
                }
            }
            ExploreFinding f{};
            f.kind                = ExploreFindingKind::SoftlockDeadEnd;
            f.depth               = nu.depth;
            f.node_id             = nu.node_id;
            f.state_hash_64       = nu.state_hash_64;
            f.merkle_root_64      = nu.merkle_root_64;
            f.outcome_id          = nu.summary.outcome_id;
            f.exec_state          = nu.summary.exec_state;
            f.trap_component_size = trap_sz;
            f.detail              = "CLOSED_TRAP_NO_ESCAPE_TO_GOAL(component_states=" +
                                    std::to_string(trap_sz) + ",horizon=" +
                                    std::to_string(opts.deadlock_horizon) + ")";
            buildCounterexampleFromNode(nodes, nu.node_id, opts.action_space, f);
            res.found_softlock = true;
            res.findings.push_back(std::move(f));
            break;
        }

        // Phase B: Bounded progress horizon (`deadlock_horizon > 0`) when no exact closed trap was found.
        // Flags the earliest expanded non-terminal state from which neither an escape seed nor any
        // new progress milestone (new L3 event bit / outcome change) is reachable within `deadlock_horizon` steps.
        if (!res.found_softlock && opts.deadlock_horizon > 0u) {
            const core::u32 horizon = opts.deadlock_horizon;
            std::vector<core::u32> visit_stamp(N, 0u);
            core::u32 stamp = 0u;
            for (core::usize u = 0u; u < N; ++u) {
                const ExploreNode& nu = nodes[u];
                if (!nu.expanded || nu.is_terminal || nu.is_target || nu.has_cut_edge) continue;
                if (dist_to_escape[u] <= horizon) continue;

                ++stamp;
                if (stamp == 0u) {
                    std::fill(visit_stamp.begin(), visit_stamp.end(), 0u);
                    stamp = 1u;
                }
                std::queue<std::pair<core::u32, core::u32>> fq;
                visit_stamp[u] = stamp;
                fq.push({static_cast<core::u32>(u), 0u});
                bool made_progress = false;
                core::u32 reachable_sz = 0u;
                const core::u64 base_l3 = nu.summary.l3_event_mask;
                const core::u32 base_outcome = nu.summary.outcome_id;

                while (!fq.empty()) {
                    const auto [x, d] = fq.front();
                    fq.pop();
                    ++reachable_sz;
                    const ExploreNode& nx = nodes[x];
                    if (is_escape_seed(nx) ||
                        ((nx.summary.l3_event_mask & ~base_l3) != 0ULL) ||
                        (nx.summary.outcome_id != base_outcome)) {
                        made_progress = true;
                        break;
                    }
                    if (d >= horizon) continue;
                    for (core::u32 y : nx.out_edges) {
                        if (y < N && visit_stamp[y] != stamp) {
                            visit_stamp[y] = stamp;
                            fq.push({y, d + 1u});
                        }
                    }
                }
                if (!made_progress) {
                    ExploreFinding f{};
                    f.kind                = ExploreFindingKind::SoftlockDeadEnd;
                    f.depth               = nu.depth;
                    f.node_id             = nu.node_id;
                    f.state_hash_64       = nu.state_hash_64;
                    f.merkle_root_64      = nu.merkle_root_64;
                    f.outcome_id          = nu.summary.outcome_id;
                    f.exec_state          = nu.summary.exec_state;
                    f.trap_component_size = reachable_sz;
                    f.detail              = "HORIZON_STALL_NO_PROGRESS(horizon=" +
                                            std::to_string(horizon) + ",reachable_in_horizon=" +
                                            std::to_string(reachable_sz) + ")";
                    buildCounterexampleFromNode(nodes, nu.node_id, opts.action_space, f);
                    res.found_softlock = true;
                    res.findings.push_back(std::move(f));
                    break;
                }
            }
        }
    }

    // 3. Emit shortest TARGET_REACHABILITY finding
    if (opts.detect_target && first_target.found) {
        ExploreFinding f{};
        f.kind           = ExploreFindingKind::TargetReachability;
        f.depth          = first_target.depth;
        f.node_id        = first_target.target_node_id;
        f.state_hash_64  = first_target.summary.state_hash_64;
        f.merkle_root_64 = first_target.merkle_root_64;
        f.outcome_id     = first_target.summary.outcome_id;
        f.exec_state     = first_target.summary.exec_state;
        f.detail         = "TARGET_REACHED(outcome_id=" + std::to_string(first_target.summary.outcome_id) + ")";
        if (first_target.parent_node_id == VisitedStateSet::kNotFound) {
            buildCounterexampleFromNode(nodes, 0u, opts.action_space, f);
        } else {
            buildCounterexampleFromTransition(nodes, first_target.parent_node_id,
                                              first_target.action_idx, opts.action_space, f);
        }
        res.found_target = true;
        res.findings.push_back(std::move(f));
    }

    const auto t_end = Clock::now();
    res.elapsed_ms     = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.states_per_sec = (res.elapsed_ms > 0.0)
        ? (static_cast<double>(res.unique_states_visited) * 1000.0 / res.elapsed_ms)
        : 0.0;
    res.ok = true;
    return res;
}

} // namespace ae::sim
