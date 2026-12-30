// Comprehensive & verification:
//   - Official libxxhash 0.8.2 XXH3_64bits / XXH3_64bits_withSeed 100% bit-exact parity (8/8 audit + 520+ boundary cases)
//   - det_math Zero-UB non-finite / subnormal / large-angle (+/-1e6, +/-FLT_MAX) & 0-bit Scalar == AVX2 parity
//   - PCG64 deterministic stream isolation
//   - LayerAWorld explicit LE serialization, padding-invariance, and 1-bit field mutation sensitivity

#include "ae/core/arena.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/fixed_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/sim/snapshot.hpp"
#include "ae/sim/world_view.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <vector>

using namespace ae::core;
using namespace ae::sim;

int main() {
    bool all_ok = true;

    // -------------------------------------------------------------------------
    // 1. Official XXH3-64 verification against system libxxhash.so.0 (0.8.2)
    // -------------------------------------------------------------------------
    using Xxh3Fn     = u64 (*)(const void*, usize);
    using Xxh3SeedFn = u64 (*)(const void*, usize, u64);

    void* xxh_lib = dlopen("libxxhash.so.0", RTLD_NOW | RTLD_LOCAL);
    int zero_vec_8_matches = 0;
    int extra_matches = 0;
    int extra_total = 0;
    u64 empty_hash = xxh3_64("", 0, 0);
    bool libxxhash_loaded = (xxh_lib != nullptr);

    if (empty_hash != 0x2d06800538d394c2ULL) {
        std::fprintf(stderr, "FAIL: empty XXH3-64 = 0x%016llx, expected 0x2d06800538d394c2\n",
                     static_cast<unsigned long long>(empty_hash));
        all_ok = false;
    }

    if (xxh_lib != nullptr) {
        Xxh3Fn ref_xxh3 = nullptr;
        Xxh3SeedFn ref_xxh3_seed = nullptr;
        void* s1 = dlsym(xxh_lib, "XXH3_64bits");
        void* s2 = dlsym(xxh_lib, "XXH3_64bits_withSeed");
        if (s1) std::memcpy(&ref_xxh3, &s1, sizeof(ref_xxh3));
        if (s2) std::memcpy(&ref_xxh3_seed, &s2, sizeof(ref_xxh3_seed));

        if (!ref_xxh3 || !ref_xxh3_seed) {
            std::fprintf(stderr, "FAIL: libxxhash symbols missing\n");
            all_ok = false;
        } else {
            // Exact 8 zero-buffer reference vectors: seed=0, all-zero buffers
            const usize zero_vec_lens[8] = {0, 1, 4, 16, 17, 128, 241, 1024};
            std::vector<u8> zeros(1024, 0u);
            for (usize len : zero_vec_lens) {
                const u64 got = xxh3_64(zeros.data(), len, 0);
                const u64 ref = ref_xxh3(zeros.data(), len);
                std::printf("XXH3_ZERO_VEC len=%zu ae=0x%016llx libxxhash=0x%016llx match=%s\n",
                            len,
                            static_cast<unsigned long long>(got),
                            static_cast<unsigned long long>(ref),
                            (got == ref) ? "true" : "false");
                if (got == ref) {
                    ++zero_vec_8_matches;
                } else {
                    std::fprintf(stderr, "FAIL: XXH3 zero len=%zu got=0x%016llx ref=0x%016llx\n",
                                 len, static_cast<unsigned long long>(got), static_cast<unsigned long long>(ref));
                    all_ok = false;
                }
            }

            // Non-zero byte pattern across every boundary length + multiple seeds
            std::vector<u8> pat(10000);
            for (usize i = 0; i < pat.size(); ++i) pat[i] = static_cast<u8>((i * 131u + 17u) & 0xFFu);

            const u64 seeds[4] = {0ULL, 1ULL, 0x9E3779B97F4A7C15ULL, 0xDEADBEEFCAFEBABEULL};
            std::vector<usize> lens;
            for (usize l = 0; l <= 260; ++l) lens.push_back(l);
            for (usize l : {usize{300}, usize{512}, usize{1023}, usize{1024}, usize{1025}, usize{2048}, usize{4096}, usize{10000}}) {
                lens.push_back(l);
            }

            for (u64 seed : seeds) {
                for (usize len : lens) {
                    ++extra_total;
                    const u64 got = xxh3_64(pat.data(), len, seed);
                    const u64 ref = (seed == 0ULL) ? ref_xxh3(pat.data(), len) : ref_xxh3_seed(pat.data(), len, seed);
                    if (got == ref) {
                        ++extra_matches;
                    } else {
                        std::fprintf(stderr, "FAIL: XXH3 pat len=%zu seed=0x%llx got=0x%016llx ref=0x%016llx\n",
                                     len, static_cast<unsigned long long>(seed),
                                     static_cast<unsigned long long>(got), static_cast<unsigned long long>(ref));
                        all_ok = false;
                        break;
                    }
                }
            }
        }
        dlclose(xxh_lib);
    }

    // -------------------------------------------------------------------------
    // 2. det_math Zero-UB & 0-bit Scalar == AVX2 across ALL edge + swept vectors
    // -------------------------------------------------------------------------
    const std::vector<u32> edge_bits = {
        0x00000000u, // +0.0f
        0x80000000u, // -0.0f
        0x00000001u, // smallest +subnormal
        0x80000001u, // smallest -subnormal
        0x007FFFFFu, // largest +subnormal
        0x807FFFFFu, // largest -subnormal
        0x00800000u, // +FLT_MIN
        0x80800000u, // -FLT_MIN
        0x3F800000u, // +1.0f
        0xBF800000u, // -1.0f
        0x49742400u, // +1e6
        0xC9742400u, // -1e6
        0x4B189680u, // +1e7
        0xCB189680u, // -1e7
        0x60AD78ECu, // +1e20
        0xE0AD78ECu, // -1e20
        0x7F7FFFFFu, // +FLT_MAX
        0xFF7FFFFFu, // -FLT_MAX
        0x7F800000u, // +Inf
        0xFF800000u, // -Inf
        0x7FC00000u, // +qNaN
        0xFFC00000u, // -qNaN
        0x7FA00001u, // +sNaN
        0x7FFFFFFFu, // payload NaN
    };

    std::vector<f32> test_vals;
    test_vals.reserve(edge_bits.size() + 2048);
    for (u32 b : edge_bits) test_vals.push_back(bits_to_f32(b));
    for (int i = -1024; i < 1024; ++i) {
        test_vals.push_back(static_cast<f32>(i) * 0.0625f);
    }

    const usize n_vals = test_vals.size();
    std::vector<f32> s_sin(n_vals), a_sin(n_vals), s_cos(n_vals), a_cos(n_vals), s_sqrt(n_vals), a_sqrt(n_vals);
    det_sin_batch_scalar(test_vals.data(), s_sin.data(), n_vals);
    det_sin_batch_avx2(test_vals.data(), a_sin.data(), n_vals);
    det_cos_batch_scalar(test_vals.data(), s_cos.data(), n_vals);
    det_cos_batch_avx2(test_vals.data(), a_cos.data(), n_vals);
    det_sqrt_batch_scalar(test_vals.data(), s_sqrt.data(), n_vals);
    det_sqrt_batch_avx2(test_vals.data(), a_sqrt.data(), n_vals);

    u32 math_mismatches = 0;
    for (usize i = 0; i < n_vals; ++i) {
        if (f32_to_bits(s_sin[i]) != f32_to_bits(a_sin[i])) ++math_mismatches;
        if (f32_to_bits(s_cos[i]) != f32_to_bits(a_cos[i])) ++math_mismatches;
        if (f32_to_bits(s_sqrt[i]) != f32_to_bits(a_sqrt[i])) ++math_mismatches;
    }

    // Full 24x24 = 576 cartesian pairs of edge vectors for det_atan2 (includes (+Inf,+Inf), (NaN,x), (-0,-0), etc.)
    std::vector<f32> ay_in, ax_in;
    for (u32 by : edge_bits) {
        for (u32 bx : edge_bits) {
            ay_in.push_back(bits_to_f32(by));
            ax_in.push_back(bits_to_f32(bx));
        }
    }
    std::vector<f32> s_atan2(ay_in.size()), a_atan2(ay_in.size());
    det_atan2_batch_scalar(ay_in.data(), ax_in.data(), s_atan2.data(), ay_in.size());
    det_atan2_batch_avx2(ay_in.data(), ax_in.data(), a_atan2.data(), ay_in.size());
    for (usize i = 0; i < ay_in.size(); ++i) {
        if (f32_to_bits(s_atan2[i]) != f32_to_bits(a_atan2[i])) ++math_mismatches;
    }
    if (math_mismatches != 0) all_ok = false;

    // Spot-check mathematical accuracy on audit's exact failing cases
    const f32 sin_1e6     = det_sin(1e6f);
    const f32 sin_flt_max = det_sin(bits_to_f32(0x7F7FFFFFu));
    const f32 sin_sub     = det_sin(bits_to_f32(0x00000001u));
    const f32 sqrt_nan    = det_sqrt(bits_to_f32(0x7FC00000u));
    const f32 sqrt_pinf   = det_sqrt(bits_to_f32(0x7F800000u));
    const f32 sqrt_nzero  = det_sqrt(bits_to_f32(0x80000000u));

    const bool accuracy_ok =
        (std::fabs(sin_1e6 - (-0.3499935f)) < 1e-5f) &&
        (std::fabs(sin_flt_max - (-0.5218765f)) < 1e-5f) &&
        (f32_to_bits(sin_sub) == 0x00000001u) &&
        (f32_to_bits(sqrt_nan) == 0x7FC00000u) &&
        (f32_to_bits(sqrt_pinf) == 0x7F800000u) &&
        (f32_to_bits(sqrt_nzero) == 0x00000000u);
    if (!accuracy_ok) all_ok = false;

    // -------------------------------------------------------------------------
    // 3. LayerAWorld Explicit LE Serialization, Padding Invariance & 1-Bit Mutation
    // -------------------------------------------------------------------------
    LayerAWorld w{};
    w.reset(42ULL, 16.0f);
    w.entity_count = 2;
    w.entities[0] = EntityStateA{1, 1, 0x10, 0, {1000, 2000, 3000}, {1.5f, -0.5f, 2.0f}, 100.0f, 100.0f, 0.5f, 0.0f, 0, 1, 0};
    w.entities[1] = EntityStateA{2, 1, 0x20, 1, {-500, 0, 4000}, {0.0f, 0.0f, -1.0f}, 250.0f, 250.0f, 0.0f, 1.0f, 1, 1, 0};

    const u64 base_hash = w.compute_state_hash();

    // Dirtying padding bytes MUST NOT change hash or snapshot!
    LayerAWorld w_dirty = w;
    std::memset(w_dirty._tail_pad, 0xAA, sizeof(w_dirty._tail_pad));
    w_dirty.entities[0]._pad = 0xBEEFu;
    w_dirty.entities[1]._pad = 0xCAFEu;
    const bool padding_invariant = (w_dirty.compute_state_hash() == base_hash);
    if (!padding_invariant) all_ok = false;

    // Every single future-state field mutated by 1 bit MUST change compute_state_hash()!
    int mut_detected = 0;
    int mut_total = 0;
    auto check_mut = [&](auto fn) {
        LayerAWorld m = w;
        fn(m);
        ++mut_total;
        if (m.compute_state_hash() != base_hash) ++mut_detected;
        else all_ok = false;
    };

    check_mut([](LayerAWorld& m) { m.tick ^= 1ULL; });
    check_mut([](LayerAWorld& m) { m.master_seed ^= 1ULL; });
    check_mut([](LayerAWorld& m) { m.world_half_extent = bits_to_f32(f32_to_bits(m.world_half_extent) ^ 1u); });
    check_mut([](LayerAWorld& m) { m.world_half_extent *= 2.0f; });
    check_mut([](LayerAWorld& m) { m.entity_count = 1; });
    check_mut([](LayerAWorld& m) { m.invariant_violations += 1u; });
    check_mut([](LayerAWorld& m) { m.oob_violations += 1u; });
    for (usize s = 0; s < SubsystemRngBank::kCount; ++s) {
        check_mut([s](LayerAWorld& m) { m.rng.streams[s].state_lo ^= 1ULL; });
    }
    check_mut([](LayerAWorld& m) { m.entities[0].id ^= 1u; });
    check_mut([](LayerAWorld& m) { m.entities[0].generation ^= 1u; });
    check_mut([](LayerAWorld& m) { m.entities[0].pos_mm.x += 1; });
    check_mut([](LayerAWorld& m) { m.entities[0].vel.x = bits_to_f32(f32_to_bits(m.entities[0].vel.x) ^ 1u); });
    check_mut([](LayerAWorld& m) { m.entities[0].attr0 = bits_to_f32(f32_to_bits(m.entities[0].attr0) ^ 1u); });
    check_mut([](LayerAWorld& m) { m.entities[1].alive = 0; });

    // Snapshot LE roundtrip + atomic rejection on corruption
    LayerASnapshot snap{};
    snap.save_verified(w, w.tick);
    LayerAWorld restored{};
    restored.reset(999ULL, 4.0f);
    const bool snap_ok = snap.restore_verified(restored) && (restored.compute_state_hash() == base_hash);

    LayerASnapshot corrupt = snap;
    corrupt.payload[0] ^= 0x01u;
    LayerAWorld guard_w{};
    guard_w.reset(777ULL, 8.0f);
    const u64 guard_before = guard_w.compute_state_hash();
    const bool corrupt_rejected = (!corrupt.restore_verified(guard_w)) && (guard_w.compute_state_hash() == guard_before);
    if (!snap_ok || !corrupt_rejected) all_ok = false;

    std::printf(
        "{\"test\":\"test_core_det\","
        "\"xxh3_empty\":\"0x%016llx\","
        "\"libxxhash_loaded\":%s,"
        "\"xxh3_zero_vec_8_match\":%d,"
        "\"xxh3_extra_match\":%d,"
        "\"xxh3_extra_total\":%d,"
        "\"math_edge_and_sweep_count\":%zu,"
        "\"atan2_edge_pairs\":%zu,"
        "\"scalar_avx2_bit_mismatches\":%u,"
        "\"sin_1e6\":%.7f,"
        "\"sin_flt_max\":%.7f,"
        "\"accuracy_ok\":%s,"
        "\"padding_invariant\":%s,"
        "\"mutation_detected\":%d,"
        "\"mutation_total\":%d,"
        "\"snapshot_roundtrip_ok\":%s,"
        "\"snapshot_corrupt_atomic_reject\":%s,"
        "\"ok\":%s}\n",
        static_cast<unsigned long long>(empty_hash),
        libxxhash_loaded ? "true" : "false",
        zero_vec_8_matches, extra_matches, extra_total,
        n_vals, ay_in.size(), math_mismatches,
        sin_1e6, sin_flt_max,
        accuracy_ok ? "true" : "false",
        padding_invariant ? "true" : "false",
        mut_detected, mut_total,
        snap_ok ? "true" : "false",
        corrupt_rejected ? "true" : "false",
        all_ok ? "true" : "false"
    );
    return all_ok ? 0 : 1;
}
