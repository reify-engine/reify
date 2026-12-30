// engine/modules/verify/src/cli/consensus_cli.cpp
// Self-registering `reify consensus` CLI subcommand (`reify.consensus/1`).
// Provides --self-test, --tamper-audit, and --rollback-sim modes backed by ae::consensus.
// Zero edits to main.cpp (registers automatically via CliCommandRegistrar).
// When built without ae_consensus, cleanly emits CONSENSUS_MODULE_UNAVAILABLE JSON and returns 2.

#include "ae/verify/cli_registry.hpp"
#include "ae/verify/cli_parse.hpp"
#include "ae/json.hpp"

#if defined(AE_CLI_HAS_CONSENSUS)
#include "ae/consensus/consensus.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::verify {

namespace {

#if defined(AE_CLI_HAS_CONSENSUS)

using ae::core::u8;
using ae::core::u32;
using ae::core::u64;
using ae::core::i32;
using ae::core::usize;

// Deterministic genre-neutral sparse tick kernel touching `pages` based on input_frame bytes.
ae::consensus::OverlayStepFn makeDeterministicSparseKernel(const std::vector<u32>& target_pages) {
    return [target_pages](ae::consensus::SparsePageOverlay& ov,
                          u64 tick,
                          const u8* input_data,
                          usize input_len) -> bool {
        u64 mix = 0x9E3779B97F4A7C15ULL ^ (tick * 0xBF58476D1CE4E5B9ULL);
        for (usize i = 0u; i < input_len; ++i) {
            mix ^= static_cast<u64>(input_data[i]) << ((i & 7u) * 8u);
            mix *= 0x94D049BB133111EBULL;
            mix ^= (mix >> 31u);
        }
        for (u32 p : target_pages) {
            const u8* rptr = ov.readPage(p);
            if (!rptr) return false;
            u8* wptr = ov.writePage(p);
            if (!wptr) return false;
            for (u32 w = 0u; w < 64u; ++w) {
                u32 cur = 0u;
                std::memcpy(&cur, wptr + w * 4u, 4u);
                mix ^= mix >> 12u;
                mix ^= mix << 25u;
                mix ^= mix >> 27u;
                const u32 delta = static_cast<u32>((mix * 0x2545F4914F6CDD1DULL) >> 32u);
                const u32 next  = cur ^ (delta + w * 1664525u + p * 1013904223u);
                std::memcpy(wptr + w * 4u, &next, 4u);
            }
        }
        return true;
    };
}

std::vector<u8> makeDeterministicWorld(u32 num_pages, u64 seed) {
    std::vector<u8> world(static_cast<usize>(num_pages) * ae::consensus::kPageBytes, 0u);
    u64 s = seed ^ 0x1337C0DECAFEBABEULL;
    for (usize i = 0u; i < world.size(); i += 8u) {
        s ^= s >> 12u;
        s ^= s << 25u;
        s ^= s >> 27u;
        const u64 val = s * 0x2545F4914F6CDD1DULL;
        std::memcpy(world.data() + i, &val, 8u);
    }
    return world;
}

std::vector<u32> pickDeterministicPages(u32 num_pages, u32 dirty_k, u64 seed) {
    const u32 k = std::min<u32>(dirty_k, num_pages);
    std::vector<u32> pages;
    pages.reserve(k);
    u64 prng = seed ^ 0xDEADBEEFCAFE0000ULL ^ k;
    while (pages.size() < k) {
        prng = prng * 6364136223846793005ULL + 1442695040888963407ULL;
        const u32 p = static_cast<u32>((prng >> 32u) % num_pages);
        if (std::find(pages.begin(), pages.end(), p) == pages.end()) {
            pages.push_back(p);
        }
    }
    std::sort(pages.begin(), pages.end());
    return pages;
}

Json runSelfTest(u32 num_pages, u32 dirty_k, u32 iters, u64 seed) {
    using namespace ae::consensus;
    using Clock = std::chrono::steady_clock;

    const Hash256 empty_h  = sha256("", 0u);
    const Hash256 empty_sc = sha256Scalar("", 0u);
    const Hash256 abc_h    = sha256("abc", 3u);
    const Hash256 abc_sc   = sha256Scalar("abc", 3u);
    const bool fips_ok =
        (hash256ToHex(empty_h) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") &&
        (hash256ToHex(abc_h) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") &&
        (empty_h == empty_sc) && (abc_h == abc_sc);

    std::vector<u8> world = makeDeterministicWorld(num_pages, seed);
    SparseMerkleTree tree;
    (void)tree.buildFromBuffer(world.data(), world.size());
    const Hash256 pre_root = tree.root();

    const std::vector<u32> pages = pickDeterministicPages(num_pages, dirty_k, seed);
    const OverlayStepFn kernel   = makeDeterministicSparseKernel(pages);

    const u64 rules_digest = 0x5245494659563033ULL;
    const u64 session_id   = seed ^ 0x5E551041D0000001ULL;
    const std::vector<u8> input_frame = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u};

    std::vector<u8> world_copy = world;
    SparseMerkleTree tree_copy = tree;
    TransitionWitnessPacket pkt{};
    WitnessVerifyError build_err = WitnessVerifyError::Ok;

    const auto t_gen0 = Clock::now();
    const bool built = buildTransitionWitness(world_copy.data(), world_copy.size(), tree_copy,
                                              0u, rules_digest, input_frame, kernel, pkt, &build_err,
                                              session_id);
    const auto t_gen1 = Clock::now();
    const double gen_us = std::chrono::duration<double, std::micro>(t_gen1 - t_gen0).count();

    std::vector<u8> wire;
    WitnessVerifyError ser_err = WitnessVerifyError::Ok;
    const bool serialized = built && serializeTransitionWitness(pkt, wire, &ser_err);

    const SessionAnchor init_anchor{0u, pre_root, rules_digest, session_id, world.size()};
    const Hash256 expected_in = sha256(input_frame.data(), input_frame.size());

    u32 pass_count = 0u;
    WitnessVerifyResult last_res{};
    const u32 bench_iters = std::max<u32>(1u, iters);
    const auto t_ver0 = Clock::now();
    for (u32 it = 0u; it < bench_iters; ++it) {
        StatelessWitnessVerifier verifier(init_anchor);
        last_res = verifier.verifyAndAdvance(pkt, kernel, &expected_in);
        if (last_res.ok() && verifier.anchor().tick == 1u &&
            verifier.anchor().state_root == pkt.claimed_post_root) {
            ++pass_count;
        }
    }
    const auto t_ver1 = Clock::now();
    const double ver_us = std::chrono::duration<double, std::micro>(t_ver1 - t_ver0).count() / bench_iters;

    Json out = Json::object();
    out["protocol"]              = "reify.consensus/1";
    out["mode"]                  = "self-test";
    out["ok"]                    = fips_ok && built && serialized && (pass_count == bench_iters);
    out["sha256_fips_ok"]        = fips_ok;
    out["sha256_hw_accel"]       = sha256HardwareAccelerated();
    out["anchor_bytes"]          = static_cast<uint64_t>(sizeof(SessionAnchor));
    out["num_pages"]             = static_cast<uint64_t>(num_pages);
    out["dirty_pages_k"]         = static_cast<uint64_t>(pages.size());
    out["proof_sibling_count"]   = static_cast<uint64_t>(pkt.pre_proof.sibling_hashes.size());
    out["witness_wire_bytes"]    = static_cast<uint64_t>(wire.size());
    out["witness_gen_us"]        = gen_us;
    out["stateless_verify_us"]   = ver_us;
    out["verify_iters"]          = static_cast<uint64_t>(bench_iters);
    out["verify_pass_count"]     = static_cast<uint64_t>(pass_count);
    out["pre_root_sha256"]       = hash256ToHex(pre_root);
    out["post_root_sha256"]      = hash256ToHex(last_res.computed_post_root);
    return out;
}

Json runTamperAudit(u32 num_pages, u32 dirty_k, u64 seed) {
    using namespace ae::consensus;

    std::vector<u8> world = makeDeterministicWorld(num_pages, seed);
    SparseMerkleTree tree;
    (void)tree.buildFromBuffer(world.data(), world.size());
    const Hash256 pre_root = tree.root();

    const std::vector<u32> pages = pickDeterministicPages(num_pages, std::max<u32>(2u, dirty_k), seed);
    const OverlayStepFn kernel   = makeDeterministicSparseKernel(pages);
    const u64 rules_digest       = 0x5245494659563033ULL;
    const u64 session_id         = seed ^ 0x5E551041D0000002ULL;
    const std::vector<u8> input_frame = {0xAAu, 0xBBu, 0xCCu, 0xDDu, 0x01u, 0x02u, 0x03u, 0x04u};
    const Hash256 expected_in    = sha256(input_frame.data(), input_frame.size());

    std::vector<u8> world_post = world;
    SparseMerkleTree tree_post = tree;
    TransitionWitnessPacket valid_pkt{};
    (void)buildTransitionWitness(world_post.data(), world_post.size(), tree_post,
                                 0u, rules_digest, input_frame, kernel, valid_pkt, nullptr, session_id);

    std::vector<u8> valid_wire;
    (void)serializeTransitionWitness(valid_pkt, valid_wire);

    const SessionAnchor init_anchor{0u, pre_root, rules_digest, session_id, world.size()};

    struct AttackRecord {
        std::string        name;
        WitnessVerifyError expected;
        WitnessVerifyError actual;
        bool               rejected;
        bool               anchor_preserved;
    };
    std::vector<AttackRecord> records;

    auto runAttack = [&](const std::string& name,
                         WitnessVerifyError expected,
                         const TransitionWitnessPacket& bad_pkt,
                         const Hash256* exp_in) {
        StatelessWitnessVerifier v(init_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(bad_pkt, kernel, exp_in);
        records.push_back(AttackRecord{
            name, expected, r.error, !r.ok() && (r.error == expected), v.anchor() == init_anchor});
    };

    // 1. State 1-bit tamper
    {
        TransitionWitnessPacket bad = valid_pkt;
        bad.pre_pages_raw[17u] ^= 0x01u;
        runAttack("state_1bit_tamper", WitnessVerifyError::PreRootMismatch, bad, &expected_in);
    }

    // 2. Input forgery (caught both by InputDigestMismatch with expected digest & PostRootMismatch without)
    {
        TransitionWitnessPacket bad = valid_pkt;
        bad.input_frame[0] ^= 0x80u;
        runAttack("input_forgery_digest", WitnessVerifyError::InputDigestMismatch, bad, &expected_in);
        runAttack("input_forgery_post_root", WitnessVerifyError::PostRootMismatch, bad, nullptr);
    }

    // 3. Claimed post_root 1-bit tamper
    {
        TransitionWitnessPacket bad = valid_pkt;
        bad.claimed_post_root.bytes[31] ^= 0x01u;
        runAttack("post_root_1bit_tamper", WitnessVerifyError::PostRootMismatch, bad, &expected_in);
    }

    // 4. Omission cheating: drop one required read/write page -> UnwitnessedPageFault
    {
        std::vector<u32> subset(pages.begin(), pages.end() - 1);
        TransitionWitnessPacket bad = valid_pkt;
        bad.page_indices = subset;
        bad.pre_pages_raw.resize(subset.size() * kPageBytes);
        (void)tree.generateMultiProof(subset, bad.pre_proof);
        runAttack("omitted_read_page", WitnessVerifyError::UnwitnessedPageFault, bad, &expected_in);
    }

    // 5. Sibling hash forgery
    {
        TransitionWitnessPacket bad = valid_pkt;
        bad.pre_proof.sibling_hashes[0].bytes[0] ^= 0x01u;
        runAttack("sibling_hash_forgery", WitnessVerifyError::PreRootMismatch, bad, &expected_in);
    }

    // 6. Wire deserialization corruption (truncated + duplicate page indices)
    {
        StatelessWitnessVerifier v(init_anchor);
        const WitnessVerifyResult r =
            v.verifyAndAdvanceWire(valid_wire.data(), valid_wire.size() - 5u, kernel, &expected_in);
        records.push_back(AttackRecord{
            "wire_truncated", WitnessVerifyError::PacketTruncated, r.error,
            !r.ok() && r.error == WitnessVerifyError::PacketTruncated, v.anchor() == init_anchor});
    }
    {
        std::vector<u8> dup_wire = valid_wire;
        // Overwrite page_indices[1] with page_indices[0] in wire buffer
        const usize idx0_off = kWitnessWireHeaderBytes + valid_pkt.input_frame.size();
        std::memcpy(dup_wire.data() + idx0_off + 4u, dup_wire.data() + idx0_off, 4u);
        StatelessWitnessVerifier v(init_anchor);
        const WitnessVerifyResult r =
            v.verifyAndAdvanceWire(dup_wire.data(), dup_wire.size(), kernel, &expected_in);
        records.push_back(AttackRecord{
            "wire_duplicate_page_index", WitnessVerifyError::DuplicateOrUnsortedPages, r.error,
            !r.ok() && r.error == WitnessVerifyError::DuplicateOrUnsortedPages, v.anchor() == init_anchor});
    }

    u32 rejected_cnt = 0u;
    u32 false_accepts = 0u;
    Json arr = Json::array();
    for (const auto& rec : records) {
        if (rec.rejected && rec.anchor_preserved) ++rejected_cnt;
        else ++false_accepts;
        Json o = Json::object();
        o["attack"]           = rec.name;
        o["expected_error"]   = witnessVerifyErrorName(rec.expected);
        o["actual_error"]     = witnessVerifyErrorName(rec.actual);
        o["rejected"]         = rec.rejected;
        o["anchor_preserved"] = rec.anchor_preserved;
        arr.push(std::move(o));
    }

    Json out = Json::object();
    out["protocol"]           = "reify.consensus/1";
    out["mode"]               = "tamper-audit";
    out["ok"]                 = (false_accepts == 0u) && (rejected_cnt == records.size());
    out["attacks_tested"]     = static_cast<uint64_t>(records.size());
    out["attacks_rejected"]   = static_cast<uint64_t>(rejected_cnt);
    out["false_accepts"]      = static_cast<uint64_t>(false_accepts);
    out["rejection_rate_pct"] = records.empty() ? 0.0
                                                : (100.0 * static_cast<double>(rejected_cnt) /
                                                   static_cast<double>(records.size()));
    out["results"]            = std::move(arr);
    return out;
}

// Genre-neutral deterministic 2-peer state layout (2 pages = 8192B):
//   Page 0: public channels + per-observer secret slot
//   Page 1: sector-1 private coordinates (fog-of-war / masked page)
struct SimStateLayout {
    u64 tick_counter;
    i32 peer_pos_x[2];
    i32 peer_pos_y[2];
    u32 public_checksum;
    u32 _pad0;
    u32 secret_slot_peer0[4]; // AE_FIELD_FLAG_SECRET_STATE (field_id = 10)
    u32 secret_slot_peer1[4]; // AE_FIELD_FLAG_SECRET_STATE (field_id = 11)
    u8  _pad_page0[ae::consensus::kPageBytes - 64u];
    u32 hidden_sector_data[8]; // Page 1: hidden sector page (field_id = 12)
    u8  _pad_page1[ae::consensus::kPageBytes - 32u];
};
static_assert(sizeof(SimStateLayout) == 2u * ae::consensus::kPageBytes, "SimStateLayout must be 2 pages");

void simStepPure(void* state, usize state_bytes, u64 tick,
                 const ae::consensus::PeerInput* inputs, u32 peer_count) {
    if (state_bytes < sizeof(SimStateLayout) || peer_count < 2u) return;
    auto* st = static_cast<SimStateLayout*>(state);
    st->tick_counter = tick + 1u;
    for (u32 p = 0u; p < 2u; ++p) {
        st->peer_pos_x[p] += inputs[p].axis_x + static_cast<i32>(inputs[p].action_bits & 3u);
        st->peer_pos_y[p] += inputs[p].axis_y - static_cast<i32>((inputs[p].action_bits >> 2u) & 3u);
    }
    const i32 dx = st->peer_pos_x[0] - st->peer_pos_x[1];
    const i32 dy = st->peer_pos_y[0] - st->peer_pos_y[1];
    st->public_checksum = (st->public_checksum * 1664525u + 1013904223u) ^
                          static_cast<u32>(dx * 31 + dy * 17) ^
                          static_cast<u32>(inputs[0].param_a + inputs[1].param_b);
    st->secret_slot_peer0[tick & 3u] ^= static_cast<u32>(inputs[0].action_bits ^ 0x5A3C19E7u);
    st->secret_slot_peer1[tick & 3u] ^= static_cast<u32>(inputs[1].action_bits ^ 0xA5C3E618u);
    st->hidden_sector_data[tick & 7u] += static_cast<u32>(dx + dy + 7);
}

Json runRollbackSim(u32 total_ticks, u64 seed) {
    using namespace ae::consensus;

    SimStateLayout init{};
    init.public_checksum      = 0x12345678u;
    init.secret_slot_peer0[0] = 0xDEADBEEFu;
    init.secret_slot_peer0[1] = 0xCAFEBABEu;
    init.secret_slot_peer1[0] = 0x5EC4E701u;
    init.secret_slot_peer1[1] = 0x5EC4E702u;
    init.hidden_sector_data[0] = 0xBADF00D1u;
    init.hidden_sector_data[1] = 0xBADF00D2u;

    // Generate deterministic input tape for 2 peers across `total_ticks`
    std::vector<std::array<PeerInput, 2>> tape(total_ticks);
    u64 prng = seed ^ 0x0123456789ABCDEFULL;
    for (u32 t = 0u; t < total_ticks; ++t) {
        for (u32 p = 0u; p < 2u; ++p) {
            prng = prng * 6364136223846793005ULL + 1442695040888963407ULL;
            PeerInput in{};
            in.action_bits = (prng >> 16u) & 0x0Fu;
            in.axis_x      = static_cast<i32>((prng >> 24u) % 7u) - 3;
            in.axis_y      = static_cast<i32>((prng >> 32u) % 7u) - 3;
            in.param_a     = static_cast<u32>((prng >> 40u) & 0xFFu);
            in.param_b     = static_cast<u32>((prng >> 48u) & 0xFFu);
            tape[t][p]     = in;
        }
    }

    RollbackConfig cfg{};
    cfg.peer_count   = 2u;
    cfg.window_ticks = 64u;

    RollbackTimeline oracle, peer_a, peer_b;
    (void)oracle.init(&init, sizeof(init), cfg, simStepPure);
    (void)peer_a.init(&init, sizeof(init), cfg, simStepPure);
    (void)peer_b.init(&init, sizeof(init), cfg, simStepPure);

    struct Delivery {
        u32       arrival_tick;
        u32       input_tick;
        PeerInput input;
    };
    std::vector<Delivery> to_a, to_b;
    to_a.reserve(total_ticks);
    to_b.reserve(total_ticks);

    // Asymmetric delayed + out-of-order network schedules
    for (u32 t = 0u; t < total_ticks; ++t) {
        const u32 delay_a = 1u + ((t * 5u + 3u) % 6u);
        const u32 delay_b = 2u + ((t * 7u + 1u) % 7u);
        to_a.push_back(Delivery{t + delay_a, t, tape[t][1]});
        to_b.push_back(Delivery{t + delay_b, t, tape[t][0]});
    }

    for (u32 t = 0u; t < total_ticks; ++t) {
        // Oracle gets zero-delay inputs
        (void)oracle.submitPeerInput(0u, t, tape[t][0]);
        (void)oracle.submitPeerInput(1u, t, tape[t][1]);
        (void)oracle.advanceTick();

        // Peer A gets local input 0 immediately + delayed/out-of-order peer 1 inputs
        (void)peer_a.submitPeerInput(0u, t, tape[t][0]);
        for (const auto& d : to_a) {
            if (d.arrival_tick == t) {
                (void)peer_a.submitPeerInput(1u, d.input_tick, d.input);
            }
        }
        (void)peer_a.advanceTick();

        // Peer B gets local input 1 immediately + delayed/out-of-order peer 0 inputs
        (void)peer_b.submitPeerInput(1u, t, tape[t][1]);
        for (const auto& d : to_b) {
            if (d.arrival_tick == t) {
                (void)peer_b.submitPeerInput(0u, d.input_tick, d.input);
            }
        }
        (void)peer_b.advanceTick();
    }

    // Drain all remaining in-flight remote packets after simulation tip
    for (const auto& d : to_a) {
        if (d.arrival_tick >= total_ticks) {
            (void)peer_a.submitPeerInput(1u, d.input_tick, d.input);
        }
    }
    for (const auto& d : to_b) {
        if (d.arrival_tick >= total_ticks) {
            (void)peer_b.submitPeerInput(0u, d.input_tick, d.input);
        }
    }

    const bool zero_bit_match =
        (oracle.confirmedTick() == total_ticks) &&
        (peer_a.confirmedTick() == total_ticks) &&
        (peer_b.confirmedTick() == total_ticks) &&
        (peer_a.confirmedRoot() == oracle.confirmedRoot()) &&
        (peer_b.confirmedRoot() == oracle.confirmedRoot());

    // CutDescV1 observer visibility non-interference verification
    const AeStateFieldDescV1 fields[5] = {
        {1u, static_cast<u32>(offsetof(SimStateLayout, tick_counter)),       1u, 8u, AE_SCALAR_U64, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
        {2u, static_cast<u32>(offsetof(SimStateLayout, peer_pos_x)),         2u, 4u, AE_SCALAR_I32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
        {3u, static_cast<u32>(offsetof(SimStateLayout, public_checksum)),    1u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
        {10u, static_cast<u32>(offsetof(SimStateLayout, secret_slot_peer0)), 4u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_SECRET_STATE, 0.0f, 0.0f},
        {11u, static_cast<u32>(offsetof(SimStateLayout, secret_slot_peer1)), 4u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_SECRET_STATE, 0.0f, 0.0f},
    };
    const AeCutPortDescV1 ports[1] = {
        {1u, AE_CUT_CHANNEL_NET_PROJECTION, AE_CUT_ZONE_A, AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE, 16666667u, 1000u, 50000u},
    };
    AeCutDescV1 desc{};
    desc.cut_version         = AE_CUT_DESC_VERSION_1;
    desc.struct_size         = static_cast<u32>(sizeof(AeCutDescV1));
    desc.layout_hash         = ae_cut_v1_compute_layout_hash();
    desc.v3_layout_hash      = ae_abi_v3_compute_layout_hash();
    desc.rules_identity_hash = 0x5245494659563033ULL;
    desc.state_schema_version = 1u;
    desc.state_bytes         = static_cast<u32>(sizeof(SimStateLayout));
    desc.field_count         = 5u;
    desc.port_count          = 1u;
    desc.default_confidence  = AE_CUT_CONF_PROVED;
    desc.fields              = fields;
    desc.ports               = ports;

    ObserverViewFilter filter;
    const bool filter_ok = (filter.init(desc) == ViewFilterError::Ok);

    std::vector<u8> state_v1, state_v2;
    (void)oracle.copyConfirmedState(state_v1);
    state_v2 = state_v1;
    // Mutate peer1's secret slot & page 1 hidden sector in state_v2
    auto* st2 = reinterpret_cast<SimStateLayout*>(state_v2.data());
    for (u32 i = 0u; i < 4u; ++i) st2->secret_slot_peer1[i] ^= 0xFFFFFFFFu;
    for (u32 i = 0u; i < 8u; ++i) st2->hidden_sector_data[i] ^= 0xAAAAAAAAu;

    ObserverPolicy pol0{};
    pol0.observer_id              = 0u;
    pol0.allowed_secret_field_ids = {10u};
    pol0.allowed_page_indices     = {0u};

    ObserverSyncPacket p1{}, p2{};
    std::vector<u8> w1, w2;
    const bool proj_ok =
        filter_ok &&
        (filter.projectState(state_v1.data(), state_v1.size(), total_ticks, pol0, p1) == ViewFilterError::Ok) &&
        (filter.projectState(state_v2.data(), state_v2.size(), total_ticks, pol0, p2) == ViewFilterError::Ok) &&
        serializeObserverSyncPacket(p1, w1) &&
        serializeObserverSyncPacket(p2, w2);

    const bool non_interference = proj_ok && (w1 == w2) && (p1.projected_view_root == p2.projected_view_root);

    const RollbackStats sa = peer_a.stats();
    const RollbackStats sb = peer_b.stats();

    Json out = Json::object();
    out["protocol"]                     = "reify.consensus/1";
    out["mode"]                         = "rollback-sim";
    out["ok"]                           = zero_bit_match && non_interference;
    out["ticks"]                        = static_cast<uint64_t>(total_ticks);
    out["peer_a_rollbacks"]             = static_cast<uint64_t>(sa.rollback_count);
    out["peer_b_rollbacks"]             = static_cast<uint64_t>(sb.rollback_count);
    out["peer_a_resim_ticks"]           = static_cast<uint64_t>(sa.resimulated_ticks);
    out["peer_b_resim_ticks"]           = static_cast<uint64_t>(sb.resimulated_ticks);
    out["oracle_confirmed_root_sha256"] = hash256ToHex(oracle.confirmedRoot());
    out["peer_a_confirmed_root_sha256"] = hash256ToHex(peer_a.confirmedRoot());
    out["peer_b_confirmed_root_sha256"] = hash256ToHex(peer_b.confirmedRoot());
    out["zero_bit_match"]               = zero_bit_match;
    out["observer_non_interference_ok"] = non_interference;
    out["observer_secret_bytes_leaked"] = static_cast<uint64_t>(non_interference ? 0u : 1u);
    out["observer_packet_wire_bytes"]   = static_cast<uint64_t>(w1.size());
    return out;
}

#endif // AE_CLI_HAS_CONSENSUS

int handleConsensusCommand(const CliCommandContext& ctx) {
#if !defined(AE_CLI_HAS_CONSENSUS)
    (void)ctx;
    Json err = Json::object();
    err["protocol"]   = "reify.consensus/1";
    err["ok"]         = false;
    err["error_code"] = "CONSENSUS_MODULE_UNAVAILABLE";
    std::cout << err.dump(2) << "\n";
    return 2;
#else
    bool        mode_self_test   = false;
    bool        mode_tamper      = false;
    bool        mode_rollback    = false;
    std::string out_path;
    u32         num_pages        = 256u;
    u32         dirty_k          = 4u;
    u32         iters            = 50u;
    u32         ticks            = 64u;
    u64         seed             = 1337u;

    for (int i = 2; i < ctx.argc; ++i) {
        const std::string a = ctx.argv[i];
        auto needVal = [&](const char* flag) -> std::string {
            if (i + 1 >= ctx.argc) throw std::runtime_error(std::string("consensus: missing value for ") + flag);
            return ctx.argv[++i];
        };
        if (a == "-h" || a == "--help") {
            std::cout << "Usage: reify consensus (--self-test | --tamper-audit | --rollback-sim) "
                         "[--pages N] [--dirty-k K] [--iters I] [--ticks T] [--seed S] [--out <report.json>]\n";
            return 0;
        } else if (a == "--self-test")    mode_self_test = true;
        else if (a == "--tamper-audit")   mode_tamper    = true;
        else if (a == "--rollback-sim")   mode_rollback  = true;
        else if (a == "--out")            out_path       = needVal("--out");
        else if (a == "--pages")          num_pages      = parseStrictU32Range(needVal("--pages"), "consensus", "--pages", 2u, 4096u);
        else if (a == "--dirty-k")        dirty_k        = parseStrictU32Range(needVal("--dirty-k"), "consensus", "--dirty-k", 1u, 4096u);
        else if (a == "--iters")          iters          = parseStrictU32Range(needVal("--iters"), "consensus", "--iters", 1u, 100000u);
        else if (a == "--ticks")          ticks          = parseStrictU32Range(needVal("--ticks"), "consensus", "--ticks", 4u, 512u);
        else if (a == "--seed")           seed           = parseStrictU64Range(needVal("--seed"), "consensus", "--seed", 0u, std::numeric_limits<uint64_t>::max());
        else {
            throw std::runtime_error("consensus: unknown argument: " + a);
        }
    }

    const int selected = (mode_self_test ? 1 : 0) + (mode_tamper ? 1 : 0) + (mode_rollback ? 1 : 0);
    if (selected != 1) {
        throw std::runtime_error("consensus: specify exactly one of --self-test, --tamper-audit, or --rollback-sim");
    }

    if (dirty_k > num_pages) {
        throw std::runtime_error("consensus: --dirty-k (" + std::to_string(dirty_k) +
                                 ") exceeds --pages (" + std::to_string(num_pages) + ")");
    }

    Json doc = Json::object();
    if (mode_self_test) {
        doc = runSelfTest(num_pages, dirty_k, iters, seed);
    } else if (mode_tamper) {
        doc = runTamperAudit(num_pages, dirty_k, seed);
    } else {
        doc = runRollbackSim(ticks, seed);
    }

    const std::string txt = doc.dump(2) + "\n";
    if (!out_path.empty()) {
        std::ofstream of(out_path, std::ios::binary);
        if (!of) throw std::runtime_error("consensus: failed to write --out: " + out_path);
        of << txt;
    }
    std::cout << txt;
    return doc.at("ok").asBool() ? 0 : 1;
#endif
}

const CliCommandRegistrar kRegConsensus(
    "consensus",
    "Stateless Merkle-Witness consensus verifier, tamper audit, and transport-agnostic in-memory rollback state kernel (reify.consensus/1)",
    "reify consensus (--self-test | --tamper-audit | --rollback-sim) [--pages N] [--dirty-k K] [--ticks T] [--out <report.json>]",
    handleConsensusCommand);

} // namespace

} // namespace ae::verify
