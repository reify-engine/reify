// Comprehensive verification:
//   - C++23 ABI v2 layout hash, 64B aligned state allocation
//   - 1,024-entity (1,000+) AeEntityObsHeader + AeEntityObsRecord lossless LE roundtrip
//   - AeRulesToV2Adapter wrapping unmodified main tests/toy/toy.cpp (ae_rules_get) .so

#include "ae/abi_v2.h"
#include "ae/core/hash.hpp"
#include "ae/rules_v2_adapter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ae::core;
using namespace ae::abi;

int main(int argc, char** argv) {
    std::string toy_so_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--toy-so") == 0 && i + 1 < argc) {
            toy_so_path = argv[++i];
        }
    }

    bool all_ok = true;
    const u64 layout_hash = ae_abi_v2_compute_layout_hash();

    // -------------------------------------------------------------------------
    // 1. 1,024-entity (>1,000) variable observation lossless LE roundtrip
    // -------------------------------------------------------------------------
    constexpr u32 kEntityCount = 1024u;
    std::vector<AeEntityObsRecord> src_recs(kEntityCount);
    for (u32 i = 0; i < kEntityCount; ++i) {
        AeEntityObsRecord& r = src_recs[i];
        r.entity_id   = 10000u + i;
        r.generation  = (i % 17u) + 1u;
        r.flags       = (i * 2654435761u) & 0xFFFFu;
        r.group_id    = static_cast<u16>(i % 8u);
        r.state_code  = static_cast<u16>(i % 12u);
        // Deliberately exceed 32-bit um range (+/- 2,147m) to prove 64-bit um precision!
        r.pos_um[0]   = (static_cast<i64>(i) - 512LL) * 10000000LL; // +/- 5,120 m in um
        r.pos_um[1]   = static_cast<i64>(i % 50u) * 500000LL;
        r.pos_um[2]   = -(static_cast<i64>(i) * 5000000LL);
        r.rot_xyzw[0] = 0.0f;
        r.rot_xyzw[1] = 0.0f;
        r.rot_xyzw[2] = 0.0f;
        r.rot_xyzw[3] = 1.0f;
        r.vel_mm_s[0] = static_cast<i32>(i) - 500;
        r.vel_mm_s[1] = 0;
        r.vel_mm_s[2] = static_cast<i32>(i % 31u) * 100;
        r.health      = 100 + static_cast<i32>(i % 900u);
        r.max_health  = 1000;
        r.status_bits = i ^ 0xA5A5u;
    }

    AeEntityObsHeader src_hdr{};
    src_hdr.magic            = AE_ENTITY_OBS_MAGIC;
    src_hdr.version          = AE_ENTITY_OBS_VERSION;
    src_hdr.record_stride    = sizeof(AeEntityObsRecord);
    src_hdr.entity_count     = kEntityCount;
    src_hdr.entity_capacity  = kEntityCount;
    src_hdr.coord_handedness = AE_HANDEDNESS_RIGHT;
    src_hdr.coord_up_axis    = AE_AXIS_POS_Y;
    src_hdr.coord_cam_fwd    = AE_AXIS_NEG_Z;
    src_hdr.tick             = 1234ULL;
    src_hdr.state_hash_64    = 0x1122334455667788ULL;

    std::vector<u8> wire;
    const bool enc_ok = serialize_entity_obs_le(src_hdr, src_recs.data(), wire);
    AeEntityObsHeader dst_hdr{};
    std::vector<AeEntityObsRecord> dst_recs;
    const bool dec_ok = enc_ok && deserialize_entity_obs_le(wire.data(), wire.size(), dst_hdr, dst_recs);

    u32 entity_mismatches = 0;
    if (!dec_ok || dst_recs.size() != kEntityCount) {
        entity_mismatches = kEntityCount;
        all_ok = false;
    } else {
        for (u32 i = 0; i < kEntityCount; ++i) {
            if (std::memcmp(&src_recs[i], &dst_recs[i], sizeof(AeEntityObsRecord)) != 0) {
                ++entity_mismatches;
            }
        }
        if (entity_mismatches != 0) all_ok = false;
    }

    // Corruption check on 1,024-entity wire buffer (payload bit flip)
    std::vector<u8> bad_wire = wire;
    bad_wire[sizeof(AeEntityObsHeader) + 400] ^= 0x80u;
    AeEntityObsHeader bad_hdr{};
    std::vector<AeEntityObsRecord> bad_recs;
    const bool obs_corrupt_rejected = !deserialize_entity_obs_le(bad_wire.data(), bad_wire.size(), bad_hdr, bad_recs);
    if (!obs_corrupt_rejected) all_ok = false;

    // Exhaustive 64/64 header single-bit mutation check (covers offsets 0..63 including offsets 17,20,24,28,56!)
    u32 header_64_rejected = 0;
    for (size_t off = 0; off < sizeof(AeEntityObsHeader); ++off) {
        std::vector<u8> mut = wire;
        mut[off] ^= 0x04u; // single bit flip (e.g. byte 17 bit2 -> capacity 0, byte 20/24/28 -> invalid enums)
        AeEntityObsHeader mh{};
        std::vector<AeEntityObsRecord> mr;
        if (!deserialize_entity_obs_le(mut.data(), mut.size(), mh, mr)) {
            ++header_64_rejected;
        }
    }
    // Also specifically test targeted header bit flips (0x80 on 20/24/28 -> 129/130/133, 0x04 on 17 -> cap 0, 0x01 on 56)
    bool targeted_5_header_flips_rejected = true;
    const std::pair<size_t, u8> targeted_flips[] = {{17, 0x04}, {20, 0x80}, {24, 0x80}, {28, 0x80}, {56, 0x01}};
    for (auto [off, mask] : targeted_flips) {
        std::vector<u8> mut = wire;
        mut[off] ^= mask;
        AeEntityObsHeader mh{};
        std::vector<AeEntityObsRecord> mr;
        if (deserialize_entity_obs_le(mut.data(), mut.size(), mh, mr)) {
            targeted_5_header_flips_rejected = false;
        }
    }
    // Encode with capacity=1, count=1024 MUST be rejected!
    AeEntityObsHeader cap1_hdr = src_hdr;
    cap1_hdr.entity_capacity = 1u;
    std::vector<u8> cap1_wire;
    const bool cap1_encode_rejected = !encodeEntityObservation(cap1_hdr, src_recs.data(), cap1_wire);
    // Encode with invalid coord enums (129/130/133, collinear axes) MUST be rejected!
    AeEntityObsHeader bad_enum_hdr = src_hdr;
    bad_enum_hdr.coord_up_axis = 130u;
    std::vector<u8> bad_enum_wire;
    const bool bad_enum_encode_rejected = !encodeEntityObservation(bad_enum_hdr, src_recs.data(), bad_enum_wire);
    AeEntityObsHeader col_hdr = src_hdr;
    col_hdr.coord_cam_fwd = AE_AXIS_NEG_Y; // collinear with up_axis=POS_Y
    const bool collinear_encode_rejected = !encodeEntityObservation(col_hdr, src_recs.data(), bad_enum_wire);

    if (header_64_rejected != 64u || !targeted_5_header_flips_rejected ||
        !cap1_encode_rejected || !bad_enum_encode_rejected || !collinear_encode_rejected) {
        all_ok = false;
    }

    // -------------------------------------------------------------------------
    // 2. AeRulesToV2Adapter wrapping real unmodified tests/toy/toy.cpp .so
    // -------------------------------------------------------------------------
    bool adapter_tested = false;
    bool adapter_ok     = true;
    i64  toy_final_x_um = 0;
    u64  toy_hash_cont  = 0;
    u64  toy_hash_rb    = 0;
    bool toy_corrupt_atomic_ok = false;

    if (!toy_so_path.empty()) {
        adapter_tested = true;
        AeRulesToV2Adapter adapter;
        std::string err;
        if (!adapter.load_shared_library(toy_so_path, err)) {
            std::fprintf(stderr, "FAIL: AeRulesToV2Adapter load failed: %s\n", err.c_str());
            adapter_ok = false;
        } else {
            const AeGameV2* tbl = adapter.v2_table();
            if (!ae_v2_validate_table(tbl) || tbl->state_align < 64u) {
                adapter_ok = false;
            } else {
                void* state = ae_v2_alloc_state(tbl->state_bytes, tbl->state_align);
                if (!state || (reinterpret_cast<uintptr_t>(state) % tbl->state_align) != 0u) {
                    adapter_ok = false;
                } else {
                    if (tbl->create(42ULL, state, tbl->state_bytes, tbl->state_align) != 0) {
                        adapter_ok = false;
                    } else {
                        // Step 5 ticks: Push(force=50) on tick 0, coast ticks 1..4, save snapshot at tick 2
                        std::vector<u8> snap_buf(4096);
                        uint32_t snap_len = static_cast<uint32_t>(snap_buf.size());
                        AeStepSummaryV2 sum{};

                        for (u32 t = 0; t < 5; ++t) {
                            AeInputFrameV2 in{};
                            in.tick = t;
                            uint32_t in_cnt = 0;
                            if (t == 0) {
                                in.code = 1; // Push
                                in.args[0] = 50;
                                in_cnt = 1;
                            }
                            if (tbl->step(state, &in, in_cnt, &sum) != 0) adapter_ok = false;
                            if (t == 1) {
                                snap_len = static_cast<uint32_t>(snap_buf.size());
                                if (tbl->snapshot_save(state, snap_buf.data(), &snap_len) != 0) adapter_ok = false;
                            }
                        }
                        toy_hash_cont = sum.state_hash_64;

                        // Legacy ae_rules ABI 1 does not expose a structured entity schema -> must report unsupported.
                        AeEntityObsHeader eh{};
                        AeEntityObsRecord er{};
                        if (tbl->extract_entities(state, &eh, &er, 1u) == 0) adapter_ok = false;

                        std::vector<u8> snap_before(4096);
                        uint32_t snap_before_len = static_cast<uint32_t>(snap_before.size());
                        if (tbl->snapshot_save(state, snap_before.data(), &snap_before_len) != 0) adapter_ok = false;
                        snap_before.resize(snap_before_len);

                        // Corrupted snapshot MUST fail atomically without modifying live state
                        std::vector<u8> bad_snap(snap_buf.begin(), snap_buf.begin() + snap_len);
                        bad_snap.back() ^= 0xFFu;
                        const int bad_rc = tbl->snapshot_load(state, bad_snap.data(), static_cast<uint32_t>(bad_snap.size()));
                        std::vector<u8> snap_after(4096);
                        uint32_t snap_after_len = static_cast<uint32_t>(snap_after.size());
                        const int save_after_rc = tbl->snapshot_save(state, snap_after.data(), &snap_after_len);
                        snap_after.resize(save_after_rc == 0 ? snap_after_len : 0u);
                        toy_corrupt_atomic_ok = (bad_rc != 0) && (save_after_rc == 0) && (snap_after == snap_before);
                        if (!toy_corrupt_atomic_ok) adapter_ok = false;

                        // Valid rollback to tick 2 and replay ticks 2..4 -> bit-exact hash match!
                        if (tbl->snapshot_load(state, snap_buf.data(), snap_len) != 0) adapter_ok = false;
                        for (u32 t = 2; t < 5; ++t) {
                            AeInputFrameV2 in{};
                            in.tick = t;
                            if (tbl->step(state, &in, 0, &sum) != 0) adapter_ok = false;
                        }
                        toy_hash_rb = sum.state_hash_64;
                        toy_final_x_um = 0;
                        if (toy_hash_rb != toy_hash_cont) adapter_ok = false;

                        tbl->destroy(state);
                    }
                    ae_v2_free_state(state);
                }
            }
        }
        if (!adapter_ok) all_ok = false;
    }

    std::printf(
        "{\"test\":\"test_abi_v2\","
        "\"layout_hash\":\"0x%016llx\","
        "\"entity_count\":%u,"
        "\"entity_wire_bytes\":%zu,"
        "\"entity_mismatches\":%u,"
        "\"obs_corrupt_rejected\":%s,"
        "\"header_64_rejected\":%u,"
        "\"targeted_5_header_flips_rejected\":%s,"
        "\"cap1_encode_rejected\":%s,"
        "\"bad_enum_encode_rejected\":%s,"
        "\"collinear_encode_rejected\":%s,"
        "\"adapter_tested\":%s,"
        "\"adapter_ok\":%s,"
        "\"toy_final_x_um\":%lld,"
        "\"toy_hash_cont\":\"0x%016llx\","
        "\"toy_hash_rb\":\"0x%016llx\","
        "\"toy_corrupt_atomic_ok\":%s,"
        "\"ok\":%s}\n",
        static_cast<unsigned long long>(layout_hash),
        kEntityCount, wire.size(), entity_mismatches,
        obs_corrupt_rejected ? "true" : "false",
        header_64_rejected,
        targeted_5_header_flips_rejected ? "true" : "false",
        cap1_encode_rejected ? "true" : "false",
        bad_enum_encode_rejected ? "true" : "false",
        collinear_encode_rejected ? "true" : "false",
        adapter_tested ? "true" : "false",
        adapter_ok ? "true" : "false",
        static_cast<long long>(toy_final_x_um),
        static_cast<unsigned long long>(toy_hash_cont),
        static_cast<unsigned long long>(toy_hash_rb),
        toy_corrupt_atomic_ok ? "true" : "false",
        all_ok ? "true" : "false"
    );
    return all_ok ? 0 : 1;
}
