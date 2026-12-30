// tests/consensus/ae_v03_consensus_net_test.cpp
// Comprehensive exit-gate suite for ae::consensus (v0.3 Track C):
//   1. FIPS 180-4 SHA-256 official test vectors + HW accel == scalar 0-bit parity
//   2. Domain-separated binary Sparse Merkle tree (4 KiB pages, depth 16 = 256 MiB)
//      + O(k log N) dirty updates + CowRadixArena integration + deduplicated multi-proofs
//   3. 64B SessionAnchor StatelessWitnessVerifier: 100% valid transition acceptance
//      + 100% exact rejection across all 6 cheating/corruption attack classes (0 false accepts)
//   4. 0-line game code RollbackTimeline under asymmetric delayed/out-of-order inputs
//      (0-bit confirmed root parity: Peer A == Peer B == Zero-Delay Oracle)
//   5. CutDescV1 ObserverViewFilter anti-map-hack & information-theoretic non-interference (0B leaked)
//   6. `reify consensus` CLI (--self-test / --tamper-audit / --rollback-sim) end-to-end verification
//      + canonical cross-compiler 0-bit seal summary output.

#include "ae/consensus/consensus.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ae::consensus;
using ae::core::u8;
using ae::core::u32;
using ae::core::u64;
using ae::core::i32;
using ae::core::usize;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

#if defined(AE_CONSENSUS_TEST_HAS_CLI)
std::string readTextFile(const std::filesystem::path& p) {
    std::ifstream f(p);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int runShellCmd(const std::string& cmd) {
    const int rc = std::system(cmd.c_str());
    return rc;
}
#endif

bool containsSubsequence(const std::vector<u8>& haystack, const u8* needle, usize needle_len) {
    if (needle_len == 0u || haystack.size() < needle_len) return false;
    for (usize i = 0u; i + needle_len <= haystack.size(); ++i) {
        if (std::memcmp(haystack.data() + i, needle, needle_len) == 0) return true;
    }
    return false;
}

// =============================================================================
// Test 1: FIPS 180-4 SHA-256 Official Test Vectors & HW == Scalar Parity
// =============================================================================
void testSha256FipsVectors() {
    std::printf("[Test 1] FIPS 180-4 SHA-256 vectors & HW==Scalar 0-bit parity (hw_accel=%s)...\n",
                sha256HardwareAccelerated() ? "true" : "false");

    struct Vec {
        const char* input;
        const char* expected_hex;
    };
    const Vec vectors[] = {
        {"",
         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc",
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
         "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
    };

    for (const auto& v : vectors) {
        const usize len = std::strlen(v.input);
        const Hash256 h_auto   = sha256(v.input, len);
        const Hash256 h_scalar = sha256Scalar(v.input, len);
        CHECK(hash256ToHex(h_auto) == v.expected_hex, "SHA-256 FIPS vector mismatch (auto)");
        CHECK(hash256ToHex(h_scalar) == v.expected_hex, "SHA-256 FIPS vector mismatch (scalar)");
        CHECK(h_auto == h_scalar, "SHA-256 HW accel must match scalar 0-bit identically");

        // Hex roundtrip
        Hash256 parsed{};
        CHECK(hexToHash256(v.expected_hex, parsed) && parsed == h_auto, "hexToHash256 roundtrip failed");
    }

    // 1,000,000 repetitions of 'a' (NIST official long multi-block vector)
    {
        std::string million_a(1000000u, 'a');
        const Hash256 h_auto   = sha256(million_a.data(), million_a.size());
        const Hash256 h_scalar = sha256Scalar(million_a.data(), million_a.size());
        const std::string exp = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
        CHECK(hash256ToHex(h_auto) == exp, "SHA-256 1M 'a' vector mismatch (auto)");
        CHECK(h_auto == h_scalar, "SHA-256 1M 'a' HW != scalar");

        // Streaming chunked consistency across odd boundary splits (1, 7, 63, 64, 65, 137)
        Sha256Hasher st;
        const usize splits[] = {1u, 7u, 63u, 64u, 65u, 137u, 4096u};
        usize pos = 0u;
        usize si  = 0u;
        while (pos < million_a.size()) {
            const usize step = std::min<usize>(splits[si % 7u], million_a.size() - pos);
            st.update(million_a.data() + pos, step);
            pos += step;
            ++si;
        }
        CHECK(st.finalize() == h_auto, "Streaming SHA-256 chunked mismatch");
    }
}

// =============================================================================
// Test 2: Domain-Separated Binary Sparse Merkle Tree & CowRadixArena Parity
// =============================================================================
Hash256 testSparseMerkleTree() {
    std::printf("[Test 2] Domain-separated Binary Sparse Merkle Tree (depth 16 = 256 MiB)...\n");

    const auto& empty = canonicalEmptyHashes();
    SparseMerkleTree empty_tree;
    CHECK(empty_tree.root() == empty[kTreeDepth], "Empty tree root must equal canonicalEmptyHashes[16]");
    CHECK(empty_tree.leafHash(0u) == empty[0], "Unpopulated leaf must equal empty leaf hash");

    // Verify strict domain separation between 0x00 leaf, 0x01 internal, 0x02 empty leaf
    alignas(16) u8 zero_page[kPageBytes]{};
    const Hash256 leaf0   = hashLeafPage(0u, zero_page);
    const Hash256 leaf1   = hashLeafPage(1u, zero_page);
    const Hash256 empty0  = hashEmptyLeaf(0u);
    const Hash256 intern0 = hashInternalNode(empty0, empty0);
    CHECK(leaf0 != empty0, "Populated zero page must differ from empty leaf (domain tag 0x00 vs 0x02)");
    CHECK(leaf0 != leaf1, "Same payload at different page_index must produce different leaf hash");
    CHECK(intern0 != empty0 && intern0 != leaf0, "Internal hash domain tag 0x01 must be distinct");

    // Build 16 MiB world (4,096 x 4 KiB pages)
    constexpr u32 kNumPages = 4096u;
    std::vector<u8> world(static_cast<usize>(kNumPages) * kPageBytes, 0u);
    u64 seed = 0x1337C0DECAFEBABEULL;
    for (usize i = 0u; i < world.size(); i += 8u) {
        seed ^= seed >> 12u;
        seed ^= seed << 25u;
        seed ^= seed >> 27u;
        const u64 v = seed * 0x2545F4914F6CDD1DULL;
        std::memcpy(world.data() + i, &v, 8u);
    }

    SparseMerkleTree tree;
    CHECK(tree.buildFromBuffer(world.data(), world.size()), "buildFromBuffer 16 MiB failed");
    CHECK(tree.populatedPageCount() == kNumPages, "populatedPageCount mismatch");
    const Hash256 genesis_root = tree.root();

    // Parity with CowRadixArena snapshot
    ae::core::CowRadixArena arena;
    const ae::core::SnapshotId snap0 = arena.createBaseSnapshot(world.data(), world.size(), 0u);
    SparseMerkleTree cow_tree;
    CHECK(cow_tree.buildFromCowArena(arena, snap0), "buildFromCowArena failed");
    CHECK(cow_tree.root() == genesis_root, "CowRadixArena Merkle root must match buffer root 0-bit");
    arena.releaseSnapshot(snap0);

    // Mutate 4 scattered pages and compare O(k log N) incremental update vs full rebuild
    const std::vector<u32> dirty = {11u, 513u, 1890u, 3777u};
    ae::core::DirtyPageBitmap bm{};
    bm.init(kNumPages);
    for (u32 p : dirty) {
        world[static_cast<usize>(p) * kPageBytes + 73u] ^= 0x5Au;
        bm.mark_dirty(p);
    }

    CHECK(tree.updateDirtyPages(world.data(), world.size(), bm), "Incremental DirtyPageBitmap update failed");

    SparseMerkleTree full_rebuilt;
    CHECK(full_rebuilt.buildFromBuffer(world.data(), world.size()), "Full rebuild failed");
    CHECK(tree.root() == full_rebuilt.root(), "O(k log N) incremental root != full rebuild root");
    CHECK(tree.root() != genesis_root, "Dirty mutation must change root");

    // Verify sparse high-index page (page 65535 = top of 256 MiB address space)
    SparseMerkleTree sparse_hi;
    std::vector<u8> hi_page(kPageBytes, 0x3Cu);
    CHECK(sparse_hi.updateDirtyPagePointers({{65535u, hi_page.data()}}), "High sparse page 65535 failed");
    MultiPageMerkleProof hi_proof{};
    CHECK(sparse_hi.generateMultiProof({65535u}, hi_proof), "MultiProof for page 65535 failed");
    CHECK(hi_proof.sibling_hashes.size() == kTreeDepth, "Single page proof must have exactly 16 siblings");
    CHECK(verifyMultiProof(sparse_hi.root(), {65535u}, {hashLeafPage(65535u, hi_page.data())}, hi_proof),
          "MultiProof verify for page 65535 failed");

    // Deduplicated multi-proof for k = 4 scattered pages
    MultiPageMerkleProof mp{};
    CHECK(tree.generateMultiProof(dirty, mp), "generateMultiProof k=4 failed");
    CHECK(mp.sibling_hashes.size() < 4u * kTreeDepth, "Deduplicated multi-proof must compress shared ancestors");
    std::vector<Hash256> leaves;
    for (u32 p : dirty) {
        leaves.push_back(hashLeafPage(p, world.data() + static_cast<usize>(p) * kPageBytes));
    }
    CHECK(verifyMultiProof(tree.root(), dirty, leaves, mp), "verifyMultiProof k=4 failed");

    std::printf("  [OK] 16 MiB genesis_root=%s, k=4 siblings=%zu\n",
                hash256ToHex(genesis_root).c_str(), mp.sibling_hashes.size());
    return tree.root();
}

// =============================================================================
// Test 3: StatelessWitnessVerifier + 6 Adversarial Attack Classes
// =============================================================================
struct ArbiterBenchMetrics {
    Hash256 final_root{};
    usize   wire_bytes = 0u;
    double  verify_us  = 0.0;
};

ArbiterBenchMetrics testStatelessArbiterAndAttacks() {
    std::printf("[Test 3] StatelessWitnessVerifier (64B anchor) & 6 cheating/corruption attacks...\n");
    static_assert(sizeof(SessionAnchor) == 64u, "SessionAnchor must be 64 bytes");

    constexpr u32 kNumPages    = 4096u; // 16 MiB world
    constexpr u64 kRulesDigest = 0x563033434F4E5345ULL;

    std::vector<u8> world(static_cast<usize>(kNumPages) * kPageBytes, 0u);
    u64 seed = 0xABCDEF0123456789ULL;
    for (usize i = 0u; i < world.size(); i += 8u) {
        seed ^= seed >> 12u;
        seed ^= seed << 25u;
        seed ^= seed >> 27u;
        const u64 v = seed * 0x2545F4914F6CDD1DULL;
        std::memcpy(world.data() + i, &v, 8u);
    }

    SparseMerkleTree client_tree;
    CHECK(client_tree.buildFromBuffer(world.data(), world.size()), "Client tree build failed");

    const std::vector<u32> touched_pages = {11u, 513u, 1890u, 3777u};
    OverlayStepFn step_fn = [touched_pages](SparsePageOverlay& ov,
                                            u64 tick,
                                            const u8* in_data,
                                            usize in_len) -> bool {
        u64 mix = 0x9E3779B97F4A7C15ULL ^ (tick * 0xBF58476D1CE4E5B9ULL);
        for (usize i = 0u; i < in_len; ++i) {
            mix ^= static_cast<u64>(in_data[i]) << ((i & 7u) * 8u);
            mix *= 0x94D049BB133111EBULL;
            mix ^= mix >> 31u;
        }
        // Read page[0] as read-only dependency and mutate remaining pages
        u32 read_word = 0u;
        if (!ov.readBytes(static_cast<usize>(touched_pages[0]) * kPageBytes, &read_word, 4u)) {
            return false;
        }
        mix ^= read_word;
        for (usize idx = 1u; idx < touched_pages.size(); ++idx) {
            const u32 p = touched_pages[idx];
            u8* pg = ov.writePage(p);
            if (!pg) return false;
            for (u32 w = 0u; w < 64u; ++w) {
                u32 cur = 0u;
                std::memcpy(&cur, pg + w * 4u, 4u);
                mix ^= mix >> 12u;
                mix ^= mix << 25u;
                mix ^= mix >> 27u;
                const u32 delta = static_cast<u32>((mix * 0x2545F4914F6CDD1DULL) >> 32u);
                const u32 next  = cur ^ (delta + w * 1664525u + p);
                std::memcpy(pg + w * 4u, &next, 4u);
            }
        }
        return true;
    };

    const SessionAnchor genesis_anchor{0u, client_tree.root(), kRulesDigest};
    StatelessWitnessVerifier arbiter(genesis_anchor);

    TransitionWitnessPacket sample_pkt{};
    std::vector<u8> sample_wire;
    Hash256 sample_in_digest{};
    SessionAnchor pre_sample_anchor{};

    // Multi-tick chain (10 valid consecutive ticks via binary wire protocol)
    for (u64 t = 0u; t < 10u; ++t) {
        const std::vector<u8> input = {
            static_cast<u8>(t & 0xFFu),
            static_cast<u8>((t * 37u + 13u) & 0xFFu),
            0x5Au, 0xC3u, 0x11u, 0x22u, 0x33u, 0x44u
        };
        const Hash256 in_digest = sha256(input.data(), input.size());
        const SessionAnchor before_tick = arbiter.anchor();

        TransitionWitnessPacket pkt{};
        WitnessVerifyError berr = WitnessVerifyError::Ok;
        CHECK(buildTransitionWitness(world.data(), world.size(), client_tree,
                                     t, kRulesDigest, input, step_fn, pkt, &berr),
              "buildTransitionWitness failed");
        CHECK(pkt.page_indices == touched_pages, "Tracking overlay must discover exact touched pages");

        std::vector<u8> wire;
        WitnessVerifyError serr = WitnessVerifyError::Ok;
        CHECK(serializeTransitionWitness(pkt, wire, &serr), "serializeTransitionWitness failed");

        if (t == 0u) {
            sample_pkt        = pkt;
            sample_wire       = wire;
            sample_in_digest  = in_digest;
            pre_sample_anchor = before_tick;
        }

        const WitnessVerifyResult vres =
            arbiter.verifyAndAdvanceWire(wire.data(), wire.size(), step_fn, &in_digest);
        CHECK(vres.ok(), "Stateless arbiter rejected valid wire witness");
        CHECK(arbiter.anchor().tick == t + 1u, "Arbiter tick did not advance");
        CHECK(arbiter.anchor().state_root == client_tree.root(),
              "Arbiter state_root must match client Merkle root 0-bit");
    }

    // Measure stateless verification latency on k=4 dirty pages over 16 MiB world
    using Clock = std::chrono::steady_clock;
    constexpr u32 kBenchIters = 50u;
    const auto t0 = Clock::now();
    for (u32 it = 0u; it < kBenchIters; ++it) {
        StatelessWitnessVerifier v(pre_sample_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(sample_pkt, step_fn, &sample_in_digest);
        CHECK(r.ok(), "Bench verify must succeed");
    }
    const auto t1 = Clock::now();
    const double ver_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kBenchIters;

    // -------------------------------------------------------------------------
    // 6 Adversarial Cheating / Corruption Attacks (MUST reject 100%, 0 false accepts)
    // -------------------------------------------------------------------------

    // Attack (1): State 1-bit tamper
    {
        TransitionWitnessPacket bad = sample_pkt;
        bad.pre_pages_raw[99u] ^= 0x01u;
        StatelessWitnessVerifier v(pre_sample_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, &sample_in_digest);
        CHECK(!r.ok() && r.error == WitnessVerifyError::PreRootMismatch,
              "Attack 1 (state 1-bit tamper) must reject with PreRootMismatch");
        CHECK(v.anchor() == pre_sample_anchor, "Anchor must not mutate on Attack 1");
    }

    // Attack (2): Input forgery (both with expected digest AND self-contained post_root mismatch)
    {
        TransitionWitnessPacket bad = sample_pkt;
        bad.input_frame[1] ^= 0x01u;
        {
            StatelessWitnessVerifier v(pre_sample_anchor);
            const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, &sample_in_digest);
            CHECK(!r.ok() && r.error == WitnessVerifyError::InputDigestMismatch,
                  "Attack 2a (input forgery with digest) must reject with InputDigestMismatch");
            CHECK(v.anchor() == pre_sample_anchor, "Anchor must not mutate on Attack 2a");
        }
        {
            StatelessWitnessVerifier v(pre_sample_anchor);
            const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, nullptr);
            CHECK(!r.ok() && r.error == WitnessVerifyError::PostRootMismatch,
                  "Attack 2b (input forgery without digest) must reject with PostRootMismatch");
            CHECK(v.anchor() == pre_sample_anchor, "Anchor must not mutate on Attack 2b");
        }
    }

    // Attack (3): Claimed post_root 1-bit tamper
    {
        TransitionWitnessPacket bad = sample_pkt;
        bad.claimed_post_root.bytes[0] ^= 0x80u;
        StatelessWitnessVerifier v(pre_sample_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, &sample_in_digest);
        CHECK(!r.ok() && r.error == WitnessVerifyError::PostRootMismatch,
              "Attack 3 (post_root 1-bit tamper) must reject with PostRootMismatch");
        CHECK(v.anchor() == pre_sample_anchor, "Anchor must not mutate on Attack 3");
    }

    // Attack (4): Omission cheating — omit read page `touched_pages[0]` -> UnwitnessedPageFault!
    {
        // Reconstruct pre-tick-0 tree to build a valid proof for ONLY pages[1..3] (omitting read page[0]!)
        std::vector<u8> world0(static_cast<usize>(kNumPages) * kPageBytes, 0u);
        u64 s0 = 0xABCDEF0123456789ULL;
        for (usize i = 0u; i < world0.size(); i += 8u) {
            s0 ^= s0 >> 12u; s0 ^= s0 << 25u; s0 ^= s0 >> 27u;
            const u64 val = s0 * 0x2545F4914F6CDD1DULL;
            std::memcpy(world0.data() + i, &val, 8u);
        }
        SparseMerkleTree tree0;
        CHECK(tree0.buildFromBuffer(world0.data(), world0.size()), "tree0 build failed");
        CHECK(tree0.root() == pre_sample_anchor.state_root, "tree0 root mismatch");

        const std::vector<u32> omitted_pages(touched_pages.begin() + 1, touched_pages.end());
        TransitionWitnessPacket bad = sample_pkt;
        bad.page_indices = omitted_pages;
        bad.pre_pages_raw.assign(omitted_pages.size() * kPageBytes, 0u);
        for (usize i = 0u; i < omitted_pages.size(); ++i) {
            std::memcpy(bad.pre_pages_raw.data() + i * kPageBytes,
                        world0.data() + static_cast<usize>(omitted_pages[i]) * kPageBytes,
                        kPageBytes);
        }
        CHECK(tree0.generateMultiProof(omitted_pages, bad.pre_proof), "omitted subset proof gen failed");

        StatelessWitnessVerifier v(pre_sample_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, &sample_in_digest);
        CHECK(!r.ok() && r.error == WitnessVerifyError::UnwitnessedPageFault,
              "Attack 4 (omitted read page) must reject with UnwitnessedPageFault");
        CHECK(r.fault_page == touched_pages[0], "Attack 4 must report exact omitted page index");
        CHECK(v.anchor() == pre_sample_anchor, "Anchor must not mutate on Attack 4");
    }

    // Attack (5): Sibling hash forgery & sibling node ID tampering
    {
        TransitionWitnessPacket bad = sample_pkt;
        bad.pre_proof.sibling_hashes[0].bytes[15] ^= 0x04u;
        StatelessWitnessVerifier v(pre_sample_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, &sample_in_digest);
        CHECK(!r.ok() && r.error == WitnessVerifyError::PreRootMismatch,
              "Attack 5a (sibling hash 1-bit forgery) must reject with PreRootMismatch");
        CHECK(v.anchor() == pre_sample_anchor, "Anchor must not mutate on Attack 5a");
    }
    {
        TransitionWitnessPacket bad = sample_pkt;
        bad.pre_proof.sibling_hashes.pop_back();
        bad.pre_proof.sibling_node_ids.pop_back();
        StatelessWitnessVerifier v(pre_sample_anchor);
        const WitnessVerifyResult r = v.verifyAndAdvance(bad, step_fn, &sample_in_digest);
        CHECK(!r.ok() && r.error == WitnessVerifyError::NonCanonicalProofNodeCount,
              "Attack 5b (non-canonical sibling count) must reject with NonCanonicalProofNodeCount");
    }

    // Attack (6): Malformed / truncated / duplicate / out-of-range wire deserialization
    {
        const usize trunc_lens[] = {0u, 3u, 67u, 68u, 72u, sample_wire.size() / 2u, sample_wire.size() - 1u};
        for (usize tl : trunc_lens) {
            TransitionWitnessPacket out{};
            WitnessVerifyError derr = WitnessVerifyError::Ok;
            const bool ok = deserializeTransitionWitness(sample_wire.data(), tl, out, &derr);
            CHECK(!ok && derr == WitnessVerifyError::PacketTruncated,
                  "Attack 6a (truncated wire packet) must reject with PacketTruncated");
        }

        // Duplicate page index
        {
            std::vector<u8> dup = sample_wire;
            const usize pg_off = kWitnessWireHeaderBytes + sample_pkt.input_frame.size();
            std::memcpy(dup.data() + pg_off + 4u, dup.data() + pg_off, 4u);
            StatelessWitnessVerifier v(pre_sample_anchor);
            const WitnessVerifyResult r = v.verifyAndAdvanceWire(dup.data(), dup.size(), step_fn, &sample_in_digest);
            CHECK(!r.ok() && r.error == WitnessVerifyError::DuplicateOrUnsortedPages,
                  "Attack 6b (duplicate page index) must reject with DuplicateOrUnsortedPages");
        }

        // Out-of-range page index (>= 65536)
        {
            std::vector<u8> oob = sample_wire;
            const usize pg_off = kWitnessWireHeaderBytes + sample_pkt.input_frame.size();
            const u32 bad_idx  = kMaxPages + 7u;
            oob[pg_off + 0u] = static_cast<u8>(bad_idx & 0xFFu);
            oob[pg_off + 1u] = static_cast<u8>((bad_idx >> 8u) & 0xFFu);
            oob[pg_off + 2u] = static_cast<u8>((bad_idx >> 16u) & 0xFFu);
            oob[pg_off + 3u] = static_cast<u8>((bad_idx >> 24u) & 0xFFu);
            TransitionWitnessPacket out{};
            WitnessVerifyError derr = WitnessVerifyError::Ok;
            CHECK(!deserializeTransitionWitness(oob.data(), oob.size(), out, &derr) &&
                  derr == WitnessVerifyError::PageIndexOutOfRange,
                  "Attack 6c (OOB page index) must reject with PageIndexOutOfRange");
        }

        // Trailing garbage byte
        {
            std::vector<u8> extra = sample_wire;
            extra.push_back(0x99u);
            TransitionWitnessPacket out{};
            WitnessVerifyError derr = WitnessVerifyError::Ok;
            CHECK(!deserializeTransitionWitness(extra.data(), extra.size(), out, &derr) &&
                  derr == WitnessVerifyError::PacketTrailingGarbage,
                  "Attack 6d (trailing garbage) must reject with PacketTrailingGarbage");
        }

        // Bad magic
        {
            std::vector<u8> badm = sample_wire;
            badm[0] ^= 0xFFu;
            TransitionWitnessPacket out{};
            WitnessVerifyError derr = WitnessVerifyError::Ok;
            CHECK(!deserializeTransitionWitness(badm.data(), badm.size(), out, &derr) &&
                  derr == WitnessVerifyError::PacketBadMagicOrVersion,
                  "Attack 6e (bad magic) must reject with PacketBadMagicOrVersion");
        }

        // Excessive count DoS in header (page_count at bytes 76..79 = 0xFFFFFFFF)
        {
            std::vector<u8> dos = sample_wire;
            dos[76] = 0xFFu; dos[77] = 0xFFu; dos[78] = 0xFFu; dos[79] = 0xFFu;
            TransitionWitnessPacket out{};
            WitnessVerifyError derr = WitnessVerifyError::Ok;
            CHECK(!deserializeTransitionWitness(dos.data(), dos.size(), out, &derr) &&
                  derr == WitnessVerifyError::PacketLimitExceeded,
                  "Attack 6f (excessive page_count) must reject with PacketLimitExceeded");
        }

        // Non-canonical sibling node ID in wire payload
        {
            std::vector<u8> bads = sample_wire;
            const usize sib_id_off = kWitnessWireHeaderBytes + sample_pkt.input_frame.size() +
                                     sample_pkt.page_indices.size() * (4u + kPageBytes);
            bads[sib_id_off] ^= 0x01u;
            TransitionWitnessPacket out{};
            WitnessVerifyError derr = WitnessVerifyError::Ok;
            CHECK(!deserializeTransitionWitness(bads.data(), bads.size(), out, &derr) &&
                  derr == WitnessVerifyError::NonCanonicalProofNodeCount,
                  "Attack 6g (non-canonical sibling node ID) must reject with NonCanonicalProofNodeCount");
        }
    }

    std::printf("  [OK] 10 valid ticks accepted, all 6 attack classes rejected 100%%, wire=%zu B, verify=%.2f us\n",
                sample_wire.size(), ver_us);
    return ArbiterBenchMetrics{arbiter.anchor().state_root, sample_wire.size(), ver_us};
}

// =============================================================================
// Test 4 & 5: 0-Line RollbackTimeline + CutDescV1 ObserverViewFilter Non-Interference
// =============================================================================
struct TestMultiPeerState {
    u64 tick_num;               // 0..7   (PUBLIC)
    i32 coord_x[2];             // 8..15  (PUBLIC)
    i32 coord_y[2];             // 16..23 (PUBLIC)
    u32 shared_accum;           // 24..27 (PUBLIC)
    u32 _unclassified_pad;      // 28..31 (UNCLASSIFIED -> denied by fail-closed filter)
    u8  secret_peer0[16];       // 32..47 (SECRET field 100)
    u8  secret_peer1[16];       // 48..63 (SECRET field 101)
    u8  _rest_page0[kPageBytes - 64u];
    u8  hidden_sector_page1[kPageBytes]; // Page 1: hidden sector (excluded by allowed_page_indices)
};
static_assert(sizeof(TestMultiPeerState) == 2u * kPageBytes, "TestMultiPeerState must be 2 pages");

void pureDeterministicMultiPeerStep(void* state, usize state_bytes, u64 tick,
                                    const PeerInput* inputs, u32 peer_count) {
    if (state_bytes < sizeof(TestMultiPeerState) || peer_count < 2u) return;
    auto* st = static_cast<TestMultiPeerState*>(state);
    st->tick_num = tick + 1u;
    for (u32 p = 0u; p < 2u; ++p) {
        st->coord_x[p] += inputs[p].axis_x * 3 + static_cast<i32>(inputs[p].action_bits & 7u);
        st->coord_y[p] += inputs[p].axis_y * 2 - static_cast<i32>((inputs[p].action_bits >> 3u) & 7u);
    }
    const i32 dx = st->coord_x[0] - st->coord_x[1];
    const i32 dy = st->coord_y[0] - st->coord_y[1];
    st->shared_accum = (st->shared_accum * 1664525u + 1013904223u) ^
                       static_cast<u32>(dx * 131 + dy * 97) ^
                       (inputs[0].param_a ^ (inputs[1].param_b << 8u));
    st->hidden_sector_page1[tick % 64u] ^= static_cast<u8>((st->shared_accum >> 16u) & 0xFFu);
}

Hash256 testRollbackAndObserverFilter() {
    std::printf("[Test 4] 0-line RollbackTimeline (asymmetric delayed/out-of-order) & CutDescV1 ObserverViewFilter...\n");

    TestMultiPeerState init{};
    init.shared_accum      = 0x2468ACE0u;
    init._unclassified_pad = 0x99887766u;
    const u8 canary_p0[16] = {0x10,0x20,0x30,0x40,0x50,0x60,0x70,0x80,0x91,0xA2,0xB3,0xC4,0xD5,0xE6,0xF7,0x08};
    const u8 canary_p1[16] = {0xDE,0xAD,0xBE,0xEF,0xCA,0xFE,0xBA,0xBE,0x5E,0xC4,0xE7,0x11,0x22,0x33,0x44,0x55};
    const u8 canary_pg1[8] = {0xFA,0xCE,0xB0,0x0C,0xFE,0xED,0xF0,0x0D};
    std::memcpy(init.secret_peer0, canary_p0, 16u);
    std::memcpy(init.secret_peer1, canary_p1, 16u);
    std::memcpy(init.hidden_sector_page1 + 128u, canary_pg1, 8u);

    constexpr u32 kTotalTicks = 120u;
    std::vector<std::array<PeerInput, 2>> tape(kTotalTicks);
    u64 prng = 0x777788889999AAAAULL;
    for (u32 t = 0u; t < kTotalTicks; ++t) {
        for (u32 p = 0u; p < 2u; ++p) {
            prng = prng * 6364136223846793005ULL + 1442695040888963407ULL;
            PeerInput in{};
            in.action_bits = (prng >> 12u) & 0x3Fu;
            in.axis_x      = static_cast<i32>((prng >> 20u) % 9u) - 4;
            in.axis_y      = static_cast<i32>((prng >> 28u) % 9u) - 4;
            in.param_a     = static_cast<u32>((prng >> 36u) & 0xFFu);
            in.param_b     = static_cast<u32>((prng >> 44u) & 0xFFu);
            tape[t][p]     = in;
        }
    }

    RollbackConfig cfg{};
    cfg.peer_count   = 2u;
    cfg.window_ticks = 64u;

    RollbackTimeline oracle, peer_a, peer_b;
    CHECK(oracle.init(&init, sizeof(init), cfg, pureDeterministicMultiPeerStep) == RollbackError::Ok, "oracle init");
    CHECK(peer_a.init(&init, sizeof(init), cfg, pureDeterministicMultiPeerStep) == RollbackError::Ok, "peer_a init");
    CHECK(peer_b.init(&init, sizeof(init), cfg, pureDeterministicMultiPeerStep) == RollbackError::Ok, "peer_b init");

    struct Delivery {
        u32       arrive_tick;
        u32       input_tick;
        PeerInput in;
    };
    std::vector<Delivery> net_to_a, net_to_b;
    for (u32 t = 0u; t < kTotalTicks; ++t) {
        // Deliberate asymmetric delays + out-of-order swaps!
        const u32 da = (t % 5u == 0u) ? 7u : (1u + (t * 3u) % 5u);
        const u32 db = (t % 4u == 1u) ? 8u : (2u + (t * 5u) % 6u);
        net_to_a.push_back(Delivery{t + da, t, tape[t][1]});
        net_to_b.push_back(Delivery{t + db, t, tape[t][0]});
    }

    for (u32 t = 0u; t < kTotalTicks; ++t) {
        // Zero-delay oracle
        CHECK(oracle.submitPeerInput(0u, t, tape[t][0]).ok(), "oracle p0");
        CHECK(oracle.submitPeerInput(1u, t, tape[t][1]).ok(), "oracle p1");
        CHECK(oracle.advanceTick() == RollbackError::Ok, "oracle advance");

        // Peer A
        CHECK(peer_a.submitPeerInput(0u, t, tape[t][0]).ok(), "peer_a local");
        for (const auto& d : net_to_a) {
            if (d.arrive_tick == t) {
                CHECK(peer_a.submitPeerInput(1u, d.input_tick, d.in).ok(), "peer_a remote");
                // Test idempotent duplicate arrival
                if (d.input_tick % 11u == 0u) {
                    const auto dup = peer_a.submitPeerInput(1u, d.input_tick, d.in);
                    CHECK(dup.ok() && !dup.rolled_back, "Duplicate identical input must be idempotent");
                }
            }
        }
        CHECK(peer_a.advanceTick() == RollbackError::Ok, "peer_a advance");

        // Peer B
        CHECK(peer_b.submitPeerInput(1u, t, tape[t][1]).ok(), "peer_b local");
        for (const auto& d : net_to_b) {
            if (d.arrive_tick == t) {
                CHECK(peer_b.submitPeerInput(0u, d.input_tick, d.in).ok(), "peer_b remote");
            }
        }
        CHECK(peer_b.advanceTick() == RollbackError::Ok, "peer_b advance");
    }

    // Drain remaining in-flight packets
    for (const auto& d : net_to_a) {
        if (d.arrive_tick >= kTotalTicks) {
            CHECK(peer_a.submitPeerInput(1u, d.input_tick, d.in).ok(), "peer_a drain");
        }
    }
    for (const auto& d : net_to_b) {
        if (d.arrive_tick >= kTotalTicks) {
            CHECK(peer_b.submitPeerInput(0u, d.input_tick, d.in).ok(), "peer_b drain");
        }
    }

    CHECK(oracle.confirmedTick() == kTotalTicks, "oracle confirmedTick");
    CHECK(peer_a.confirmedTick() == kTotalTicks, "peer_a confirmedTick");
    CHECK(peer_b.confirmedTick() == kTotalTicks, "peer_b confirmedTick");
    CHECK(peer_a.stats().rollback_count > 10u, "peer_a must have executed rollbacks");
    CHECK(peer_b.stats().rollback_count > 10u, "peer_b must have executed rollbacks");

    CHECK(peer_a.confirmedRoot() == oracle.confirmedRoot(),
          "Peer A confirmedRoot MUST match zero-delay Oracle 0-bit!");
    CHECK(peer_b.confirmedRoot() == oracle.confirmedRoot(),
          "Peer B confirmedRoot MUST match zero-delay Oracle 0-bit!");
    CHECK(peer_a.currentRoot() == oracle.currentRoot() && peer_b.currentRoot() == oracle.currentRoot(),
          "Peer tip roots must match Oracle 0-bit after drain");

    std::vector<u8> st_oracle, st_a, st_b;
    CHECK(oracle.copyConfirmedState(st_oracle) && peer_a.copyConfirmedState(st_a) && peer_b.copyConfirmedState(st_b),
          "copyConfirmedState failed");
    CHECK(st_oracle == st_a && st_oracle == st_b, "Confirmed state bytes must match 0-bit across all peers");

    // Verify conflicting input for already-confirmed tick is rejected explicitly
    {
        PeerInput forged = tape[kTotalTicks - 1u][1];
        forged.action_bits ^= 0xFFu;
        const auto bad = peer_a.submitPeerInput(1u, kTotalTicks - 1u, forged);
        CHECK(!bad.ok() && bad.error == RollbackError::ConflictingConfirmedInput,
              "Conflicting confirmed input must reject explicitly");
    }

    // -------------------------------------------------------------------------
    // CutDescV1 ObserverViewFilter Security Projection & Non-Interference Proof
    // -------------------------------------------------------------------------
    {
        // Invalid descriptor must fail-closed
        AeCutDescV1 bad_desc{};
        ObserverViewFilter bad_f;
        CHECK(bad_f.init(bad_desc) == ViewFilterError::InvalidCutDescriptor,
              "Invalid AeCutDescV1 must fail-closed");

        const AeStateFieldDescV1 fields[6] = {
            {1u,   static_cast<u32>(offsetof(TestMultiPeerState, tick_num)),     1u,  8u, AE_SCALAR_U64, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
            {2u,   static_cast<u32>(offsetof(TestMultiPeerState, coord_x)),      2u,  4u, AE_SCALAR_I32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
            {3u,   static_cast<u32>(offsetof(TestMultiPeerState, coord_y)),      2u,  4u, AE_SCALAR_I32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
            {4u,   static_cast<u32>(offsetof(TestMultiPeerState, shared_accum)), 1u,  4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f},
            {100u, static_cast<u32>(offsetof(TestMultiPeerState, secret_peer0)), 16u, 1u, AE_SCALAR_U8,  0u, AE_FIELD_FLAG_SECRET_STATE, 0.0f, 0.0f},
            {101u, static_cast<u32>(offsetof(TestMultiPeerState, secret_peer1)), 16u, 1u, AE_SCALAR_U8,  0u, AE_FIELD_FLAG_SECRET_STATE, 0.0f, 0.0f},
        };
        const AeCutPortDescV1 ports[1] = {
            {1u, AE_CUT_CHANNEL_NET_PROJECTION, AE_CUT_ZONE_A, AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE,
             16666667u, 1000u, 50000u},
        };

        AeCutDescV1 desc{};
        desc.cut_version          = AE_CUT_DESC_VERSION_1;
        desc.struct_size          = static_cast<u32>(sizeof(AeCutDescV1));
        desc.layout_hash          = ae_cut_v1_compute_layout_hash();
        desc.v3_layout_hash       = ae_abi_v3_compute_layout_hash();
        desc.rules_identity_hash  = 0x563033434F4E5345ULL;
        desc.state_schema_version = 1u;
        desc.state_bytes          = static_cast<u32>(sizeof(TestMultiPeerState));
        desc.field_count          = 6u;
        desc.port_count           = 1u;
        desc.default_confidence   = AE_CUT_CONF_PROVED;
        desc.fields               = fields;
        desc.ports                = ports;

        ObserverViewFilter filter;
        CHECK(filter.init(desc) == ViewFilterError::Ok, "Valid AeCutDescV1 init failed");

        ObserverPolicy pol_obs0{};
        pol_obs0.observer_id              = 0u;
        pol_obs0.allowed_secret_field_ids = {100u}; // Peer 0 may see own secret 100, NOT peer 1's 101
        pol_obs0.allowed_page_indices     = {0u};   // Page 1 hidden sector completely excluded!

        ObserverSyncPacket pkt_obs0{};
        CHECK(filter.projectState(st_oracle.data(), st_oracle.size(), kTotalTicks, pol_obs0, pkt_obs0) ==
              ViewFilterError::Ok,
              "projectState for observer 0 failed");
        CHECK(ObserverViewFilter::verifyPacket(pkt_obs0) == ViewFilterError::Ok,
              "ObserverSyncPacket self-verification failed");

        std::vector<u8> wire_obs0;
        CHECK(serializeObserverSyncPacket(pkt_obs0, wire_obs0), "serializeObserverSyncPacket failed");

        // Verify 0 secret canary bytes from Peer 1 or Page 1 appear anywhere in serialized wire packet!
        CHECK(!containsSubsequence(wire_obs0, canary_p1, sizeof(canary_p1)),
              "SECURITY LEAK: Peer 1 secret canary found in Observer 0 wire packet!");
        CHECK(!containsSubsequence(wire_obs0, canary_pg1, sizeof(canary_pg1)),
              "SECURITY LEAK: Hidden sector Page 1 canary found in Observer 0 wire packet!");
        // Verify Peer 0 DOES receive own authorized secret bytes!
        CHECK(containsSubsequence(wire_obs0, canary_p0, sizeof(canary_p0)),
              "Observer 0 must receive own authorized secret field 100");
        // Verify secret_peer1 slice in masked page 0 is strictly 0x00
        const usize p1_off = offsetof(TestMultiPeerState, secret_peer1);
        bool all_zero_p1 = true;
        for (usize b = 0u; b < 16u; ++b) {
            if (pkt_obs0.masked_pages_raw[p1_off + b] != 0u) all_zero_p1 = false;
        }
        CHECK(all_zero_p1, "Unauthorized secret_peer1 bytes must be strictly zeroed");

        // Information-theoretic Non-Interference: mutate ALL unauthorized bytes & page 1 ->
        // serialized packet & projected_view_root MUST be 0-bit identical!
        std::vector<u8> alt_world = st_oracle;
        auto* alt = reinterpret_cast<TestMultiPeerState*>(alt_world.data());
        alt->_unclassified_pad ^= 0xFFFFFFFFu;
        for (usize i = 0u; i < 16u; ++i) alt->secret_peer1[i] ^= 0xA5u;
        for (usize i = 0u; i < kPageBytes; ++i) alt->hidden_sector_page1[i] ^= 0x5Au;

        ObserverSyncPacket pkt_alt{};
        std::vector<u8> wire_alt;
        CHECK(filter.projectState(alt_world.data(), alt_world.size(), kTotalTicks, pol_obs0, pkt_alt) ==
              ViewFilterError::Ok,
              "projectState alt world failed");
        CHECK(serializeObserverSyncPacket(pkt_alt, wire_alt), "serialize alt failed");
        CHECK(pkt_obs0.projected_view_root == pkt_alt.projected_view_root,
              "Non-interference violation: projected_view_root changed when secret state changed!");
        CHECK(wire_obs0 == wire_alt,
              "Non-interference violation: serialized ObserverSyncPacket bytes changed when secret state changed!");

        // Wire deserialization roundtrip & tamper rejection
        ObserverSyncPacket decoded{};
        ViewFilterError derr = ViewFilterError::Ok;
        CHECK(deserializeObserverSyncPacket(wire_obs0.data(), wire_obs0.size(), decoded, &derr),
              "deserializeObserverSyncPacket roundtrip failed");
        CHECK(decoded.projected_view_root == pkt_obs0.projected_view_root, "decoded root mismatch");

        std::vector<u8> bad_obs_wire = wire_obs0;
        bad_obs_wire.back() ^= 0x01u;
        CHECK(!deserializeObserverSyncPacket(bad_obs_wire.data(), bad_obs_wire.size(), decoded, &derr) &&
              derr == ViewFilterError::ProofVerificationFailed,
              "Tampered ObserverSyncPacket must reject with ProofVerificationFailed");
    }

    std::printf("  [OK] 120-tick rollback 0-bit match (rollbacks A=%llu B=%llu), 0 secret bytes leaked, root=%s\n",
                static_cast<unsigned long long>(peer_a.stats().rollback_count),
                static_cast<unsigned long long>(peer_b.stats().rollback_count),
                hash256ToHex(oracle.confirmedRoot()).c_str());
    return oracle.confirmedRoot();
}

// =============================================================================
// Test 6: `reify consensus` CLI End-to-End Test
// =============================================================================
#if defined(AE_CONSENSUS_TEST_HAS_CLI)
void testConsensusCli(const std::string& reify_bin) {
    std::printf("[Test 5] `reify consensus` CLI end-to-end (--self-test / --tamper-audit / --rollback-sim)...\n");

    const auto tmp_dir = std::filesystem::temp_directory_path() / "ae_v03_consensus_cli_test";
    std::filesystem::create_directories(tmp_dir);
    const auto out_self = tmp_dir / "self_test.json";
    const auto out_tamp = tmp_dir / "tamper_audit.json";
    const auto out_roll = tmp_dir / "rollback_sim.json";

    const std::string c1 = "\"" + reify_bin + "\" consensus --self-test --pages 256 --dirty-k 4 --iters 20 --out \"" +
                           out_self.string() + "\" > /dev/null";
    const std::string c2 = "\"" + reify_bin + "\" consensus --tamper-audit --pages 256 --dirty-k 4 --out \"" +
                           out_tamp.string() + "\" > /dev/null";
    const std::string c3 = "\"" + reify_bin + "\" consensus --rollback-sim --ticks 64 --out \"" +
                           out_roll.string() + "\" > /dev/null";

    CHECK(runShellCmd(c1) == 0, "reify consensus --self-test exit 0");
    CHECK(runShellCmd(c2) == 0, "reify consensus --tamper-audit exit 0");
    CHECK(runShellCmd(c3) == 0, "reify consensus --rollback-sim exit 0");

    const std::string j1 = readTextFile(out_self);
    const std::string j2 = readTextFile(out_tamp);
    const std::string j3 = readTextFile(out_roll);

    CHECK(j1.find("\"protocol\": \"reify.consensus/1\"") != std::string::npos, "self-test protocol");
    CHECK(j1.find("\"ok\": true") != std::string::npos, "self-test ok");
    CHECK(j1.find("\"anchor_bytes\": 64") != std::string::npos, "self-test anchor_bytes == 64");

    CHECK(j2.find("\"mode\": \"tamper-audit\"") != std::string::npos, "tamper-audit mode");
    CHECK(j2.find("\"ok\": true") != std::string::npos, "tamper-audit ok");
    CHECK(j2.find("\"false_accepts\": 0") != std::string::npos, "tamper-audit 0 false accepts");

    CHECK(j3.find("\"mode\": \"rollback-sim\"") != std::string::npos, "rollback-sim mode");
    CHECK(j3.find("\"ok\": true") != std::string::npos, "rollback-sim ok");
    CHECK(j3.find("\"zero_bit_match\": true") != std::string::npos, "rollback-sim zero_bit_match");
    CHECK(j3.find("\"observer_secret_bytes_leaked\": 0") != std::string::npos, "rollback-sim 0 leaked");

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}
#endif

// =============================================================================
// Test 7: SparseMerkle Atomic OOB, Unused Witness Page DoS, Tail Bounds & Session Binding
// =============================================================================
void testConsensusHardeningRegressions() {
    std::printf("[Test 7] SparseMerkle atomic OOB, UnusedWitnessPage DoS, tail-page bounds & session_id binding...\n");

    // 7a. SparseMerkleTree::updateDirtyPages must be atomic on OOB page index (0 partial mutations!)
    {
        std::vector<u8> buf(4u * kPageBytes, 0x11u);
        SparseMerkleTree tree;
        CHECK(tree.buildFromBuffer(buf.data(), buf.size()), "Atomic test tree build failed");
        const Hash256 root_before = tree.root();
        const Hash256 leaf1_before = tree.leafHash(1u);

        buf[kPageBytes + 0u] ^= 0xFFu; // Mutate page 1 in backing buffer
        const u32 bad_pages[2] = {1u, 99u}; // Page 1 valid, page 99 out-of-range!
        const bool ok = tree.updateDirtyPages(buf.data(), buf.size(), bad_pages, 2u);
        CHECK(!ok, "updateDirtyPages with OOB page index must return false");
        CHECK(tree.root() == root_before && tree.leafHash(1u) == leaf1_before,
              "updateDirtyPages failure must leave tree 100% unmodified (atomic pre-validation)");
    }

    // 7b. UnusedWitnessPage DoS rejection, non-page-aligned state_bytes tail checks & session_id binding
    {
        constexpr usize kStateBytes  = kPageBytes + 128u; // Non-page-aligned: 2 pages, tail valid = 128 bytes
        constexpr u64   kRulesDigest = 0x123456789ABCDEF0ULL;
        constexpr u64   kSessionA    = 0xAAAABBBBCCCCDDDDULL;
        constexpr u64   kSessionB    = 0x1111222233334444ULL;

        std::vector<u8> world(kStateBytes, 0x2Au);
        SparseMerkleTree tree;
        CHECK(tree.buildFromBuffer(world.data(), world.size()), "Non-aligned tree build failed");

        OverlayStepFn step_fn = [](SparsePageOverlay& ov, u64 tick, const u8*, usize) -> bool {
            // Reads/writes only page 0 and valid tail bytes of page 1
            u8* p0 = ov.writePage(0u);
            if (!p0) return false;
            p0[0] ^= static_cast<u8>(tick + 1u);
            u32 tail_val = 0u;
            if (!ov.readBytes(kPageBytes + 120u, &tail_val, 4u)) return false;
            tail_val += 7u;
            return ov.writeBytes(kPageBytes + 120u, &tail_val, 4u);
        };

        const SessionAnchor anchor_a{0u, tree.root(), kRulesDigest, kSessionA, static_cast<u64>(kStateBytes)};
        std::vector<u8> world_copy = world;
        SparseMerkleTree tree_copy = tree;

        TransitionWitnessPacket pkt{};
        WitnessVerifyError berr = WitnessVerifyError::Ok;
        CHECK(buildTransitionWitness(world_copy.data(), world_copy.size(), tree_copy,
                                     0u, kRulesDigest, {0x01u}, step_fn, pkt, &berr, kSessionA),
              "buildTransitionWitness with non-aligned state_bytes & session_id failed");

        // Valid verification succeeds
        {
            StatelessWitnessVerifier v(anchor_a);
            const auto r = v.verifyAndAdvance(pkt, step_fn);
            CHECK(r.ok() && v.anchor().session_id == kSessionA && v.anchor().state_bytes == kStateBytes,
                  "Valid non-aligned session-bound witness must pass");
        }

        // Wrong session_id must reject with SessionIdMismatch
        {
            SessionAnchor anchor_b = anchor_a;
            anchor_b.session_id    = kSessionB;
            StatelessWitnessVerifier v(anchor_b);
            const auto r = v.verifyAndAdvance(pkt, step_fn);
            CHECK(!r.ok() && r.error == WitnessVerifyError::SessionIdMismatch,
                  "Cross-session witness replay must reject with SessionIdMismatch");
        }

        // Non-zero tail-padding byte beyond state_bytes must reject with StateBytesMismatch
        {
            TransitionWitnessPacket bad_tail = pkt;
            bad_tail.pre_pages_raw[kPageBytes + 200u] = 0x55u; // Byte 200 > 128 valid tail bytes!
            StatelessWitnessVerifier v(anchor_a);
            const auto r = v.verifyAndAdvance(bad_tail, step_fn);
            CHECK(!r.ok() && r.error == WitnessVerifyError::StateBytesMismatch && r.fault_page == 1u,
                  "Non-zero tail padding beyond state_bytes must reject with StateBytesMismatch");
        }

        // Extra untouched page supplied in witness packet must reject with UnusedWitnessPage (anti-DoS!)
        {
            std::vector<u8> big_world(8u * kPageBytes, 0x33u);
            SparseMerkleTree big_tree;
            CHECK(big_tree.buildFromBuffer(big_world.data(), big_world.size()), "big_tree build");
            const SessionAnchor big_anchor{0u, big_tree.root(), kRulesDigest, kSessionA, big_world.size()};

            OverlayStepFn p0_only = [](SparsePageOverlay& ov, u64, const u8*, usize) -> bool {
                u8* p0 = ov.writePage(0u);
                if (!p0) return false;
                p0[0] ^= 0x01u;
                return true;
            };

            // Construct a witness packet with pages {0, 5} even though step_fn ONLY touches page 0!
            TransitionWitnessPacket bloated{};
            bloated.pre_tick     = 0u;
            bloated.rules_digest = kRulesDigest;
            bloated.session_id   = kSessionA;
            bloated.state_bytes  = big_world.size();
            bloated.input_frame  = {0x01u};
            bloated.page_indices = {0u, 5u};
            bloated.pre_pages_raw.resize(2u * kPageBytes);
            std::memcpy(bloated.pre_pages_raw.data(), big_world.data(), kPageBytes);
            std::memcpy(bloated.pre_pages_raw.data() + kPageBytes, big_world.data() + 5u * kPageBytes, kPageBytes);
            CHECK(big_tree.generateMultiProof(bloated.page_indices, bloated.pre_proof), "bloated proof gen");
            big_world[0] ^= 0x01u;
            const u32 d0 = 0u;
            CHECK(big_tree.updateDirtyPages(big_world.data(), big_world.size(), &d0, 1u), "bloated post root");
            bloated.claimed_post_root = big_tree.root();

            StatelessWitnessVerifier v(big_anchor);
            const auto r = v.verifyAndAdvance(bloated, p0_only);
            CHECK(!r.ok() && r.error == WitnessVerifyError::UnusedWitnessPage && r.fault_page == 5u,
                  "Witness packet supplying untouched page 5 must reject with UnusedWitnessPage");
        }
    }

    // 7c. RollbackTimeline 64-byte state alignment, window upper/lower bounds, and unconfirmed equivocation rejection
    {
        TestMultiPeerState init{};
        init.shared_accum = 0x13579BDFu;
        RollbackConfig cfg{};
        cfg.peer_count   = 2u;
        cfg.window_ticks = 8u;

        bool step_ptr_aligned_64 = true;
        RollbackTimeline tl;
        CHECK(tl.init(&init, sizeof(init), cfg,
                      [&](void* st, usize bytes, u64 tick, const PeerInput* in, u32 peers) {
                          if ((reinterpret_cast<uintptr_t>(st) % 64u) != 0u) {
                              step_ptr_aligned_64 = false;
                          }
                          pureDeterministicMultiPeerStep(st, bytes, tick, in, peers);
                      }) == RollbackError::Ok,
              "RollbackTimeline hardening init failed");
        CHECK((reinterpret_cast<uintptr_t>(tl.stateBytesPtr()) % 64u) == 0u,
              "RollbackTimeline stateBytesPtr() must be 64-byte aligned");

        // Reject far-future input outside [confirmed_tick_, confirmed_tick_ + window_ticks)
        PeerInput p0_t0{}; p0_t0.action_bits = 1u;
        const auto oob_hi = tl.submitPeerInput(0u, cfg.window_ticks, p0_t0);
        CHECK(!oob_hi.ok() && oob_hi.error == RollbackError::InputOutsideWindow,
              "Input at tick >= confirmed_tick + window_ticks must reject with InputOutsideWindow");
        const auto oob_far = tl.submitPeerInput(0u, 1000000u, p0_t0);
        CHECK(!oob_far.ok() && oob_far.error == RollbackError::InputOutsideWindow,
              "Far-future input must reject with InputOutsideWindow");

        // Advance tick 0 with only peer 0 confirmed (peer 1 unconfirmed -> confirmed_tick_ remains 0)
        CHECK(tl.submitPeerInput(0u, 0u, p0_t0).ok(), "peer 0 tick 0 submit failed");
        CHECK(tl.advanceTick() == RollbackError::Ok, "advanceTick 0 failed");
        CHECK(tl.confirmedTick() == 0u, "confirmed_tick must remain 0 while peer 1 is missing");

        // Advance tick 1 with peer 0 input; then submit peer 1 input for tick 1 (still unconfirmed since tick 0 missing)
        PeerInput p0_t1{}; p0_t1.action_bits = 2u;
        PeerInput p1_t1_a{}; p1_t1_a.action_bits = 0x05u; p1_t1_a.axis_x = 3;
        PeerInput p1_t1_b{}; p1_t1_b.action_bits = 0x0Au; p1_t1_b.axis_x = -3;
        CHECK(tl.submitPeerInput(0u, 1u, p0_t1).ok(), "peer 0 tick 1 submit failed");
        CHECK(tl.advanceTick() == RollbackError::Ok, "advanceTick 1 failed");
        CHECK(tl.submitPeerInput(1u, 1u, p1_t1_a).ok(), "peer 1 tick 1 first authoritative input failed");
        const Hash256 root_after_a = tl.currentRoot();

        // Identical duplicate is idempotent
        const auto dup_a = tl.submitPeerInput(1u, 1u, p1_t1_a);
        CHECK(dup_a.ok() && !dup_a.rolled_back, "Identical duplicate unconfirmed input must be idempotent");

        // Conflicting second payload for SAME (peer 1, tick 1) while STILL unconfirmed MUST reject (equivocation!)
        const auto equiv = tl.submitPeerInput(1u, 1u, p1_t1_b);
        CHECK(!equiv.ok() && equiv.error == RollbackError::ConflictingConfirmedInput,
              "Conflicting remote input for same (peer, tick) in unconfirmed window must reject equivocation");
        CHECK(tl.currentRoot() == root_after_a,
              "Rejected equivocation must not mutate timeline state");
        CHECK(step_ptr_aligned_64, "step_fn state pointer must remain 64-byte aligned across all steps/rollbacks");
    }

    // 7d. timeline_step_failure_stops_confirm: checked step callback failure aborts advance & rollback atomically
    {
        TestMultiPeerState init{};
        init.shared_accum = 0x55AA1234u;
        RollbackConfig cfg{};
        cfg.peer_count   = 2u;
        cfg.window_ticks = 16u;

        // (i) Advance failure at tick 2: callback mutates state before returning false -> must abort atomically
        u64 fail_tick = 2u;
        RollbackTimeline tl;
        auto checked_step = [&](void* st, usize bytes, u64 tick, const PeerInput* in, u32 peers) -> bool {
            pureDeterministicMultiPeerStep(st, bytes, tick, in, peers);
            if (tick == fail_tick) {
                static_cast<TestMultiPeerState*>(st)->shared_accum ^= 0xDEADBEEFu;
                return false;
            }
            return true;
        };
        CHECK(tl.init(&init, sizeof(init), cfg, checked_step) == RollbackError::Ok,
              "Checked step init failed");
        CHECK(std::strcmp(rollbackErrorName(RollbackError::RulesFailed), "RULES_FAILED") == 0,
              "RulesFailed error name must be RULES_FAILED");

        for (u64 t = 0u; t < 2u; ++t) {
            PeerInput p0{}; p0.axis_x = static_cast<i32>(t + 1u);
            PeerInput p1{}; p1.axis_y = static_cast<i32>(t + 2u);
            CHECK(tl.submitPeerInput(0u, t, p0).ok(), "submit p0 pre-fail");
            CHECK(tl.submitPeerInput(1u, t, p1).ok(), "submit p1 pre-fail");
            CHECK(tl.advanceTick() == RollbackError::Ok, "advance pre-fail");
        }
        CHECK(tl.currentTick() == 2u && tl.confirmedTick() == 2u, "Ticks 0..1 must be confirmed before failure");
        const Hash256 root_at_2      = tl.currentRoot();
        const Hash256 confirmed_at_2 = tl.confirmedRoot();
        std::vector<u8> bytes_at_2(tl.stateBytesPtr(), tl.stateBytesPtr() + tl.stateSize());

        PeerInput p0_t2{}; p0_t2.axis_x = 3;
        PeerInput p1_t2{}; p1_t2.axis_y = -1;
        CHECK(tl.submitPeerInput(0u, 2u, p0_t2).ok(), "submit p0 tick 2");
        CHECK(tl.submitPeerInput(1u, 2u, p1_t2).ok(), "submit p1 tick 2");

        // Repeated failing advanceTick() calls must return RulesFailed and NEVER advance/confirm tick 2
        for (int attempt = 0; attempt < 3; ++attempt) {
            const RollbackError err = tl.advanceTick();
            CHECK(err == RollbackError::RulesFailed, "Failing checked step must return RollbackError::RulesFailed");
            CHECK(tl.currentTick() == 2u && tl.confirmedTick() == 2u,
                  "Step failure must stop advance and confirmation atomically");
            CHECK(tl.currentRoot() == root_at_2 && tl.confirmedRoot() == confirmed_at_2,
                  "Step failure must preserve exact pre-failure roots");
            CHECK(std::memcmp(tl.stateBytesPtr(), bytes_at_2.data(), bytes_at_2.size()) == 0,
                  "Step failure must restore work state atomically without partial mutation");
        }

        // (ii) Resimulation failure during late peer rollback must abort atomically without corrupting state
        fail_tick = UINT64_MAX;
        RollbackTimeline tl_resim;
        u64 fail_on_param_a = 0xCAFEu;
        auto resim_checked_step = [&](void* st, usize bytes, u64 tick, const PeerInput* in, u32 peers) -> bool {
            pureDeterministicMultiPeerStep(st, bytes, tick, in, peers);
            if (tick == 3u && in[1].param_a == fail_on_param_a) {
                static_cast<TestMultiPeerState*>(st)->shared_accum = 0xBAD00BADu;
                return false;
            }
            return true;
        };
        CHECK(tl_resim.initChecked(&init, sizeof(init), cfg, resim_checked_step) == RollbackError::Ok,
              "Resim checked init failed");

        for (u64 t = 0u; t < 5u; ++t) {
            PeerInput p0{}; p0.axis_x = static_cast<i32>(t + 1u);
            CHECK(tl_resim.submitPeerInput(0u, t, p0).ok(), "resim p0 submit");
            if (t == 0u) {
                CHECK(tl_resim.submitPeerInput(1u, 0u, PeerInput{}).ok(), "resim p1 tick 0");
            }
            CHECK(tl_resim.advanceTick() == RollbackError::Ok, "resim advance");
        }
        const Hash256 pre_fail_root = tl_resim.currentRoot();
        const u64 pre_fail_confirm  = tl_resim.confirmedTick();
        const u64 pre_fail_rb_cnt   = tl_resim.stats().rollback_count;
        std::vector<u8> pre_fail_state(tl_resim.stateBytesPtr(), tl_resim.stateBytesPtr() + tl_resim.stateSize());

        // Late remote input at tick 1 whose repeated prediction causes tick 3 resimulation to fail
        PeerInput bad_p1{}; bad_p1.axis_x = 4; bad_p1.param_a = fail_on_param_a;
        const auto bad_rb = tl_resim.submitPeerInput(1u, 1u, bad_p1);
        CHECK(!bad_rb.ok() && bad_rb.error == RollbackError::RulesFailed && !bad_rb.rolled_back,
              "Failing resimulation must return RulesFailed with rolled_back=false");
        CHECK(tl_resim.currentTick() == 5u && tl_resim.confirmedTick() == pre_fail_confirm &&
              tl_resim.stats().rollback_count == pre_fail_rb_cnt,
              "Failed resimulation must leave tick watermarks and rollback stats unchanged");
        CHECK(tl_resim.currentRoot() == pre_fail_root &&
              std::memcmp(tl_resim.stateBytesPtr(), pre_fail_state.data(), pre_fail_state.size()) == 0,
              "Failed resimulation must restore exact pre-rollback state");

        // Submitting a valid input for the same (peer 1, tick 1) afterward must succeed (rejected input was rolled back)
        PeerInput good_p1{}; good_p1.axis_x = 4; good_p1.param_a = 7u;
        const auto ok_rb = tl_resim.submitPeerInput(1u, 1u, good_p1);
        CHECK(ok_rb.ok() && ok_rb.rolled_back && ok_rb.divergent_tick == 1u,
              "Valid input after aborted resimulation must succeed and roll back cleanly");
    }

    // 7e. timeline_starts_at_restored_tick: restored base_tick > 0 matches uninterrupted timeline 0-bit
    {
        TestMultiPeerState init{};
        init.shared_accum = 0x10203040u;

        constexpr u64 kBaseTick  = 4u;
        constexpr u64 kTotalTick = 12u;
        std::vector<std::array<PeerInput, 2>> inputs(static_cast<usize>(kTotalTick));
        for (u64 t = 0u; t < kTotalTick; ++t) {
            inputs[static_cast<usize>(t)][0].action_bits = (t * 7u + 1u) & 0x3Fu;
            inputs[static_cast<usize>(t)][0].axis_x      = static_cast<i32>((t % 5u)) - 2;
            inputs[static_cast<usize>(t)][1].action_bits = (t * 11u + 3u) & 0x3Fu;
            inputs[static_cast<usize>(t)][1].axis_y      = static_cast<i32>((t % 7u)) - 3;
            inputs[static_cast<usize>(t)][0].param_a     = static_cast<u32>(t + 10u);
            inputs[static_cast<usize>(t)][1].param_b     = static_cast<u32>(t + 20u);
        }

        // Uninterrupted baseline run 0..12 capturing snapshot at tick 4
        RollbackConfig base_cfg{};
        base_cfg.peer_count   = 2u;
        base_cfg.window_ticks = 16u;
        RollbackTimeline unbroken;
        CHECK(unbroken.init(&init, sizeof(init), base_cfg, pureDeterministicMultiPeerStep) == RollbackError::Ok,
              "unbroken init");

        std::vector<u8> snap_at_4;
        for (u64 t = 0u; t < kTotalTick; ++t) {
            CHECK(unbroken.submitPeerInput(0u, t, inputs[static_cast<usize>(t)][0]).ok(), "unbroken p0");
            CHECK(unbroken.submitPeerInput(1u, t, inputs[static_cast<usize>(t)][1]).ok(), "unbroken p1");
            CHECK(unbroken.advanceTick() == RollbackError::Ok, "unbroken advance");
            if (t + 1u == kBaseTick) {
                CHECK(unbroken.copyConfirmedState(snap_at_4), "capture snapshot at tick 4");
            }
        }
        CHECK(unbroken.confirmedTick() == kTotalTick && snap_at_4.size() == sizeof(init),
              "unbroken baseline tick 12");

        // Restored timeline starting at base_tick = 4 with delayed remote inputs & rollbacks
        RollbackConfig restored_cfg = base_cfg;
        restored_cfg.base_tick      = kBaseTick;
        u64 first_seen_tick         = UINT64_MAX;
        RollbackTimeline restored;
        auto track_checked = [&](void* st, usize bytes, u64 tick, const PeerInput* in, u32 peers) -> bool {
            if (first_seen_tick == UINT64_MAX) first_seen_tick = tick;
            pureDeterministicMultiPeerStep(st, bytes, tick, in, peers);
            return true;
        };
        CHECK(restored.init(snap_at_4.data(), snap_at_4.size(), restored_cfg, track_checked) == RollbackError::Ok,
              "restored init at base_tick=4");
        CHECK(restored.baseTick() == kBaseTick &&
              restored.currentTick() == kBaseTick &&
              restored.confirmedTick() == kBaseTick,
              "Restored timeline must initialize base/current/confirmed ticks to base_tick");

        // Inputs strictly below base_tick must be rejected cleanly with InputOutsideWindow
        for (u64 pre_t = 0u; pre_t < kBaseTick; ++pre_t) {
            const auto pre_res = restored.submitPeerInput(0u, pre_t, inputs[static_cast<usize>(pre_t)][0]);
            CHECK(!pre_res.ok() && pre_res.error == RollbackError::InputOutsideWindow,
                  "Peer input below base_tick must reject with InputOutsideWindow");
        }

        // Step ticks 4..11 delivering peer 1 inputs 2 ticks late so rollback executes above base_tick
        for (u64 t = kBaseTick; t < kTotalTick; ++t) {
            CHECK(restored.submitPeerInput(0u, t, inputs[static_cast<usize>(t)][0]).ok(), "restored p0");
            if (t >= kBaseTick + 2u) {
                const u64 late_t = t - 2u;
                CHECK(restored.submitPeerInput(1u, late_t, inputs[static_cast<usize>(late_t)][1]).ok(),
                      "restored late p1");
            }
            CHECK(restored.advanceTick() == RollbackError::Ok, "restored advance");
        }
        // Drain final 2 delayed remote inputs
        for (u64 late_t = kTotalTick - 2u; late_t < kTotalTick; ++late_t) {
            CHECK(restored.submitPeerInput(1u, late_t, inputs[static_cast<usize>(late_t)][1]).ok(),
                  "restored drain p1");
        }

        CHECK(first_seen_tick == kBaseTick, "First step callback tick must equal restored base_tick (4)");
        CHECK(restored.confirmedTick() == kTotalTick && restored.currentTick() == kTotalTick,
              "Restored timeline must confirm exact absolute tick 12");
        CHECK(restored.confirmedRoot() == unbroken.confirmedRoot() &&
              restored.currentRoot() == unbroken.currentRoot(),
              "Restored timeline root must match uninterrupted 0..12 run 0-bit");

        std::vector<u8> unbroken_final, restored_final;
        CHECK(unbroken.copyConfirmedState(unbroken_final) && restored.copyConfirmedState(restored_final),
              "copyConfirmedState final");
        CHECK(unbroken_final == restored_final,
              "Restored timeline confirmed state bytes must match uninterrupted 0..12 run 0-bit");

        // Verify reset(..., base_tick) re-anchors cleanly at another restored tick
        CHECK(restored.reset(snap_at_4.data(), snap_at_4.size(), 100u) == RollbackError::Ok,
              "reset at base_tick=100 failed");
        CHECK(restored.baseTick() == 100u && restored.currentTick() == 100u && restored.confirmedTick() == 100u,
              "reset must update base/current/confirmed ticks to 100");
        CHECK(restored.submitPeerInput(0u, 99u, PeerInput{}).error == RollbackError::InputOutsideWindow,
              "Input below reset base_tick 100 must reject with InputOutsideWindow");

        // Self-aliasing reset(tl.stateBytesPtr(), tl.stateSize(), ...) must copy before freeing (0 UAF under ASan)
        const Hash256 pre_alias_root = restored.confirmedRoot();
        CHECK(restored.reset(restored.stateBytesPtr(), restored.stateSize(), 200u) == RollbackError::Ok,
              "self-aliasing reset(stateBytesPtr(), stateSize(), 200) must succeed without UAF");
        CHECK(restored.baseTick() == 200u && restored.currentTick() == 200u && restored.confirmedTick() == 200u,
              "self-aliasing reset must update base/current/confirmed ticks to 200");
        CHECK(restored.confirmedRoot() == pre_alias_root,
              "self-aliasing reset must preserve state bytes and Merkle root 0-bit identically");
        std::vector<u8> self_alias_bytes;
        CHECK(restored.copyConfirmedState(self_alias_bytes) && self_alias_bytes == snap_at_4,
              "self-aliasing reset must retain exact state payload bytes");

        // Contiguous checkpoint reset(stateBytesPtr(), stateSize(), current_tick) must preserve repeat-prediction seeds
        {
            RollbackConfig one_cfg{};
            one_cfg.peer_count   = 1u;
            one_cfg.window_ticks = 16u;

            TestMultiPeerState s0{};
            RollbackTimeline tl_cont, tl_rst;
            CHECK(tl_cont.init(&s0, sizeof(s0), one_cfg, pureDeterministicMultiPeerStep) == RollbackError::Ok,
                  "1-peer unbroken init");
            CHECK(tl_rst.init(&s0, sizeof(s0), one_cfg, pureDeterministicMultiPeerStep) == RollbackError::Ok,
                  "1-peer reset init");

            PeerInput in0{};
            in0.axis_x = 5;
            CHECK(tl_cont.submitPeerInput(0u, 0u, in0).ok() && tl_cont.advanceTick() == RollbackError::Ok,
                  "1-peer unbroken tick 0");
            CHECK(tl_rst.submitPeerInput(0u, 0u, in0).ok() && tl_rst.advanceTick() == RollbackError::Ok,
                  "1-peer reset tick 0");

            // Contiguous reset at tick 1 must preserve last_confirmed_inputs_[0] == {axis_x=5}
            CHECK(tl_rst.reset(tl_rst.stateBytesPtr(), tl_rst.stateSize(), 1u) == RollbackError::Ok,
                  "1-peer contiguous reset at tick 1");

            // Advance tick 1 WITHOUT submitting tick-1 input (relies on RepeatLastConfirmed predicting axis_x=5!)
            CHECK(tl_cont.advanceTick() == RollbackError::Ok && tl_rst.advanceTick() == RollbackError::Ok,
                  "1-peer predicted tick 1 advance");
            CHECK(tl_rst.currentRoot() == tl_cont.currentRoot(),
                  "contiguous reset at current_tick must preserve repeat-prediction seed 0-bit");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    testSha256FipsVectors();
    const Hash256 merkle_seal   = testSparseMerkleTree();
    const ArbiterBenchMetrics m = testStatelessArbiterAndAttacks();
    const Hash256 rollback_seal = testRollbackAndObserverFilter();
    testConsensusHardeningRegressions();

#if defined(AE_CONSENSUS_TEST_HAS_CLI)
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        testConsensusCli(argv[1]);
    }
#else
    (void)argc;
    (void)argv;
#endif

    // Deterministic cross-compiler 0-bit seal digest combining all 3 pillars
    Sha256Hasher seal;
    seal.update(merkle_seal.bytes.data(), 32u);
    seal.update(m.final_root.bytes.data(), 32u);
    seal.update(rollback_seal.bytes.data(), 32u);
    const Hash256 combined_seal = seal.finalize();

    std::printf("[SEAL] merkle=%s arbiter=%s rollback=%s combined=%s wire_k4_bytes=%zu verify_k4_us=%.2f\n",
                hash256ToHex(merkle_seal).c_str(),
                hash256ToHex(m.final_root).c_str(),
                hash256ToHex(rollback_seal).c_str(),
                hash256ToHex(combined_seal).c_str(),
                m.wire_bytes,
                m.verify_us);

    if (g_failures != 0) {
        std::fprintf(stderr, "ae_v03_consensus_net_test FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ae_v03_consensus_net_test PASSED (0 failures)\n");
    return 0;
}
