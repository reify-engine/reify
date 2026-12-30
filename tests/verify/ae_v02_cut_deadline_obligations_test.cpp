// tests/verify/ae_v02_cut_deadline_obligations_test.cpp
// Stage 1 Worker B (`omega-v02-cut-deadline`) Exit-Gate Suite:
//   (1) `cut_desc_v1.h` zero-padding POD verification (C23 == C++23 -Wpadded clean, layout hash parity,
//       validation edge cases) & `abi_v3.h` immutability.
//   (2) `PhaseSocketBinding` (auto tangent sample 69 vs explicit 0 tangent sample 86) & multi-channel
//       Audio/State/Socket bottleneck deadline back-calculation (`L_safe`, `L_limit`, real ABI v3 plugin).
//   (3) Future-distinction save-pair verifier: `matched`, save-migration `lost_distinction` (4-run old vs new),
//       pre-reveal `leak_detected`, real ABI v3 plugin save/load, and Deterministic Greedy Set-Cover
//       with lexicographical tie-breaking.
//   (4) CLI `reify deadline` and `reify obligations` self-registration, strict RFC 8259 JSON,
//       0% value scoring, and deterministic 0-bit output hashes (Clang 18 == GCC 13).

#include "ae/abi_v3.h"
#include "ae/anim/kinematics.hpp"
#include "ae/core/canonical_timeline.hpp"
#include "ae/core/hash.hpp"
#include "ae/cut_desc_v1.h"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"
#include "ae/verify/deadline_analyzer.hpp"
#include "ae/verify/obligations_verifier.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace ae;
using namespace ae::verify;

namespace {

// Compile-time zero-padding & exact byte-layout guarantees
static_assert(sizeof(AeStateFieldDescV1) == 32u, "AeStateFieldDescV1 must be 32B");
static_assert(alignof(AeStateFieldDescV1) == 16u, "AeStateFieldDescV1 align must be 16");
static_assert(sizeof(AeCutPortDescV1) == 32u, "AeCutPortDescV1 must be 32B");
static_assert(alignof(AeCutPortDescV1) == 16u, "AeCutPortDescV1 align must be 16");
static_assert(sizeof(AeCutKernelDescV1) == 64u, "AeCutKernelDescV1 must be 64B");
static_assert(alignof(AeCutKernelDescV1) == 16u, "AeCutKernelDescV1 align must be 16");
static_assert(sizeof(AeCutDescV1) == 64u + 3u * sizeof(void*), "AeCutDescV1 zero implicit padding");
static_assert(alignof(AeCutDescV1) == 8u, "AeCutDescV1 align must be 8");

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

struct CmdResult {
    int         rc = -1;
    std::string out;
};

CmdResult runCmd(const std::vector<std::string>& argv) {
    CmdResult r;
#if defined(_WIN32)
    (void)argv;
    require(false, "POSIX subprocess helper required");
#else
    int pipefd[2]{-1, -1};
    require(::pipe(pipefd) == 0, "pipe() failed");
    pid_t pid = ::fork();
    require(pid >= 0, "fork() failed");
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n <= 0) break;
        r.out.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) r.rc = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) r.rc = 128 + WTERMSIG(status);
#endif
    return r;
}

std::vector<uint8_t> strBytes(const std::string& s) {
    return std::vector<uint8_t>(s.begin(), s.end());
}

std::vector<uint8_t> u32Bytes(uint32_t v) {
    return {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu)
    };
}

// =========================================================================
// Test 1: `cut_desc_v1.h` zero-padding, C23 == C++23 layout hash & validation
// =========================================================================
void testCutDescV1(const fs::path& repo_root, const std::string& c_compiler, const fs::path& tmp_dir) {
    std::cout << "[1/4] Verifying cut_desc_v1.h zero-padding, C23 parity & validation...\n";

    const uint64_t cpp_cut_hash = ae_cut_v1_compute_layout_hash();
    const uint64_t cpp_v3_hash  = ae_abi_v3_compute_layout_hash();
    require(cpp_cut_hash != 0ULL, "ae_cut_v1_compute_layout_hash must be non-zero");
    require(cpp_v3_hash != 0ULL, "ae_abi_v3_compute_layout_hash must be non-zero");

    // Build a valid descriptor and verify ae_cut_v1_validate()
    AeStateFieldDescV1 fields[2]{};
    fields[0].field_id      = 1u;
    fields[0].byte_offset   = 0u;
    fields[0].element_count = 4u;
    fields[0].stride_bytes  = 4u;
    fields[0].scalar_type   = AE_SCALAR_F32;
    fields[0].quant_shift   = 8u;
    fields[0].flags         = AE_FIELD_FLAG_PUBLIC_VIEW | AE_FIELD_FLAG_DIFF_SENSITIVE;
    fields[0].inv_min       = -100.0f;
    fields[0].inv_max       = 100.0f;

    fields[1].field_id      = 2u;
    fields[1].byte_offset   = 16u;
    fields[1].element_count = 1u;
    fields[1].stride_bytes  = 8u;
    fields[1].scalar_type   = AE_SCALAR_U64;
    fields[1].quant_shift   = 0u;
    fields[1].flags         = AE_FIELD_FLAG_SECRET_STATE;
    fields[1].inv_min       = 0.0f;
    fields[1].inv_max       = 1.0f;

    AeCutPortDescV1 ports[2]{};
    ports[0].port_id      = 0u;
    ports[0].channel_kind = AE_CUT_CHANNEL_STATE_FIELD;
    ports[0].zone         = AE_CUT_ZONE_A;
    ports[0].flags        = AE_CUT_PORT_FLAG_WCET_PROVED | AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE;
    ports[0].deadline_ns  = 0ULL;
    ports[0].wcet_min_ns  = 100000ULL;
    ports[0].wcet_max_ns  = 500000ULL;

    ports[1].port_id      = 1u;
    ports[1].channel_kind = AE_CUT_CHANNEL_AUDIO_PCM;
    ports[1].zone         = AE_CUT_ZONE_D;
    ports[1].flags        = AE_CUT_PORT_FLAG_WCET_PROVED | AE_CUT_PORT_FLAG_EXTERNAL_COMMIT;
    ports[1].deadline_ns  = 8000000ULL;
    ports[1].wcet_min_ns  = 500000ULL;
    ports[1].wcet_max_ns  = 2000000ULL;

    AeCutKernelDescV1 kernels[1]{};
    kernels[0].kernel_id          = 7u;
    kernels[0].flags              = AE_CUT_KERNEL_FLAG_HAS_ABSENCE_QUERY | AE_CUT_KERNEL_FLAG_BOUNDED_WCET;
    kernels[0].read_page_mask_lo  = 0x3ULL;
    kernels[0].read_page_mask_hi  = 0ULL;
    kernels[0].write_page_mask_lo = 0x1ULL;
    kernels[0].write_page_mask_hi = 0ULL;
    kernels[0].wcet_ops_bound     = 1024ULL;
    kernels[0].body_identity_hash = 0xCAFEBABE12345678ULL;
    kernels[0].confidence_level   = AE_CUT_CONF_PROVED;
    kernels[0].port_mask          = 0x3u;

    AeCutDescV1 desc{};
    desc.cut_version           = AE_CUT_DESC_VERSION_1;
    desc.struct_size           = sizeof(AeCutDescV1);
    desc.layout_hash           = cpp_cut_hash;
    desc.v3_layout_hash        = cpp_v3_hash;
    desc.rules_identity_hash   = 0x1122334455667788ULL;
    desc.compiler_profile_hash = 0xAABBCCDDEEFF0011ULL;
    desc.state_schema_version  = 2u;
    desc.state_bytes           = 64u;
    desc.field_count           = 2u;
    desc.port_count            = 2u;
    desc.kernel_count          = 1u;
    desc.default_confidence    = AE_CUT_CONF_PROVED;
    desc.fields                = fields;
    desc.ports                 = ports;
    desc.kernels               = kernels;

    AeGameV3 mock_game{};
    mock_game.state_schema_version = 2u;
    mock_game.state_bytes          = 64u;

    require(ae_cut_v1_validate(&desc, &mock_game) == AE_CUT_OK, "valid AeCutDescV1 must validate OK");
    require(ae_cut_v1_validate(nullptr, &mock_game) == AE_CUT_ERR_NULL, "null desc must fail");

    AeCutDescV1 bad = desc;
    bad.cut_version = 99u;
    require(ae_cut_v1_validate(&bad, &mock_game) == AE_CUT_ERR_VERSION, "bad version must fail");

    bad = desc;
    bad.layout_hash ^= 1ULL;
    require(ae_cut_v1_validate(&bad, &mock_game) == AE_CUT_ERR_LAYOUT_HASH, "bad layout hash must fail");

    bad = desc;
    bad.v3_layout_hash ^= 1ULL;
    require(ae_cut_v1_validate(&bad, &mock_game) == AE_CUT_ERR_V3_LAYOUT_MISMATCH, "bad v3 hash must fail");

    bad = desc;
    bad.state_schema_version = 3u;
    require(ae_cut_v1_validate(&bad, &mock_game) == AE_CUT_ERR_SCHEMA_MISMATCH, "schema mismatch must fail");

    AeStateFieldDescV1 oob_field = fields[1];
    oob_field.byte_offset = 60u; // 60 + 8 = 68 > 64
    bad = desc;
    bad.field_count = 1u;
    bad.fields = &oob_field;
    require(ae_cut_v1_validate(&bad, &mock_game) == AE_CUT_ERR_FIELD_BOUNDS, "field OOB must fail");

    AeCutPortDescV1 bad_port = ports[0];
    bad_port.wcet_min_ns = 900000ULL;
    bad_port.wcet_max_ns = 100000ULL;
    bad = desc;
    bad.port_count = 1u;
    bad.ports = &bad_port;
    require(ae_cut_v1_validate(&bad, &mock_game) == AE_CUT_ERR_PORT_BOUNDS, "wcet_min > wcet_max must fail");

    // Duplicate field_id must fail
    {
        AeStateFieldDescV1 dup_fields[2] = {fields[0], fields[1]};
        dup_fields[1].field_id = dup_fields[0].field_id;
        AeCutDescV1 bad_dup = desc;
        bad_dup.fields = dup_fields;
        require(ae_cut_v1_validate(&bad_dup, &mock_game) == AE_CUT_ERR_FIELD_BOUNDS,
                "duplicate field_id must fail ae_cut_v1_validate");
    }
    // Overlapping contiguous fields of the same visibility class must fail
    {
        AeStateFieldDescV1 ov_fields[2] = {fields[0], fields[0]};
        ov_fields[1].field_id    = 99u;
        ov_fields[1].byte_offset = 4u; // Overlaps fields[0] [0..16) with same PUBLIC visibility
        AeCutDescV1 bad_ov = desc;
        bad_ov.fields = ov_fields;
        require(ae_cut_v1_validate(&bad_ov, &mock_game) == AE_CUT_ERR_FIELD_BOUNDS,
                "overlapping same-visibility contiguous fields must fail ae_cut_v1_validate");
    }
    // Duplicate port_id must fail
    {
        AeCutPortDescV1 dup_ports[2] = {ports[0], ports[1]};
        dup_ports[1].port_id = dup_ports[0].port_id;
        AeCutDescV1 bad_dp = desc;
        bad_dp.ports = dup_ports;
        require(ae_cut_v1_validate(&bad_dp, &mock_game) == AE_CUT_ERR_PORT_BOUNDS,
                "duplicate port_id must fail ae_cut_v1_validate");
    }
    // Intentional SECRET_STATE carve-out inside a PUBLIC_VIEW span must still validate OK
    {
        AeStateFieldDescV1 carve[2] = {fields[0], fields[1]};
        carve[1].byte_offset = 8u; // Inside carve[0] [0..16), but SECRET_STATE vs PUBLIC_VIEW
        AeCutDescV1 ok_carve = desc;
        ok_carve.fields = carve;
        require(ae_cut_v1_validate(&ok_carve, &mock_game) == AE_CUT_OK,
                "SECRET_STATE carve-out inside PUBLIC_VIEW span must remain valid");
    }

    // Pure C23 compilation with -Wall -Wextra -Werror -Wpadded & exact hash parity check
    if (!c_compiler.empty()) {
        const fs::path c_src = tmp_dir / "cut_desc_c23_check.c";
        const fs::path c_bin = tmp_dir / "cut_desc_c23_check";
        {
            std::ofstream ofs(c_src, std::ios::binary | std::ios::trunc);
            ofs << "#include \"ae/cut_desc_v1.h\"\n"
                << "#include <inttypes.h>\n"
                << "#include <stdio.h>\n"
                << "int main(void) {\n"
                << "  printf(\"%\" PRIx64 \" %\" PRIx64 \"\\n\", ae_cut_v1_compute_layout_hash(), ae_abi_v3_compute_layout_hash());\n"
                << "  return 0;\n"
                << "}\n";
        }
        const std::string inc_core = (repo_root / "engine" / "modules" / "core" / "include").string();
        const CmdResult compile_res = runCmd({
            c_compiler, "-std=c2x", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-O2",
            "-I", inc_core, c_src.string(), "-o", c_bin.string()
        });
        require(compile_res.rc == 0, "C23 -Wpadded compile of cut_desc_v1.h failed:\n" + compile_res.out);

        const CmdResult run_res = runCmd({c_bin.string()});
        require(run_res.rc == 0, "C23 cut_desc_c23_check execution failed:\n" + run_res.out);

        uint64_t c23_cut_hash = 0ULL;
        uint64_t c23_v3_hash  = 0ULL;
        std::istringstream iss(run_res.out);
        iss >> std::hex >> c23_cut_hash >> c23_v3_hash;
        require(c23_cut_hash == cpp_cut_hash, "C23 cut_desc_v1 layout_hash must equal C++23 0-bit");
        require(c23_v3_hash == cpp_v3_hash, "C23 abi_v3 layout_hash must equal C++23 0-bit");
    }

    std::cout << "  PASS: cut_desc_v1.h 0-padding C23==C++23 layout_hash=" << hexU64(cpp_cut_hash) << "\n";
}

// =========================================================================
// Test 2: PhaseSocketBinding (69 vs 86) + multi-channel bottleneck + plugin
// =========================================================================
ae::anim::PhaseSocketBinding makeChoiceSocketBinding(bool explicit_zero_tangent) {
    ae::anim::PhaseSocketBinding s{};
    s.bindingWorldFrame.position = {0.0f, 1.0f, 0.0f};
    for (int k = 0; k < 16; ++k) {
        ae::anim::SocketTrackKeyframe key{};
        key.u                  = static_cast<float>(k) / 15.0f;
        key.hasExplicitTangent = explicit_zero_tangent;
        key.posTangent         = {0.0f, 0.0f, 0.0f};
        require(s.drivenTrack.addKeyframe(key), "addKeyframe failed");
    }
    ae::anim::EffectorSocketDesc e{};
    e.effectorBone = 1;
    require(s.addEffector(e), "addEffector failed");
    return s;
}

std::vector<float> sampleSocketY(const ae::anim::PhaseSocketBinding& s) {
    constexpr int kN = 256;
    std::vector<float> out(kN, 0.0f);
    for (int i = 0; i < kN; ++i) {
        const auto r = ae::anim::evaluatePhaseSocket(s, static_cast<float>(i) / static_cast<float>(kN - 1));
        require(r.effectorCount == 1u && r.effectors[0].active, "evaluatePhaseSocket inactive");
        out[static_cast<size_t>(i)] = r.effectors[0].targetWorld.position.y;
    }
    return out;
}

void testDeadlineAnalyzer(const std::string& game_so) {
    std::cout << "[2/4] Verifying PhaseSocketBinding (69 vs 86) & multi-channel bottleneck deadline...\n";

    // 2a. Track 4 §4.1 PhaseSocketBinding exact witness (a = 16, b = -19 on keys 6 and 7)
    constexpr int64_t kSamplePeriodNs = 1000000; // 1 ms per phase sample
    constexpr int64_t kCMinNs         = 1000000; // 1 ms
    constexpr int64_t kCMaxNs         = 3000000; // 3 ms

    auto runSocketCase = [&](bool explicit_zero_tangent, int a_num, int b_num) -> DeadlineAnalysisResult {
        ae::anim::PhaseSocketBinding base = makeChoiceSocketBinding(explicit_zero_tangent);
        ae::anim::PhaseSocketBinding pert = makeChoiceSocketBinding(explicit_zero_tangent);
        pert.drivenTrack.keys[6].transform.position.y = static_cast<float>(a_num) / 128.0f;
        pert.drivenTrack.keys[7].transform.position.y = static_cast<float>(b_num) / 128.0f;

        const std::vector<float> base_y = sampleSocketY(base);
        const std::vector<float> pert_y = sampleSocketY(pert);

        // Sanity-check Track 4 §4.1 exact witness condition at sample 102 (+125 mm) & 110 (±1 mm)
        require(pert_y[102] - base_y[102] >= 0.125f, "socket sample 102 must rise >= 125mm");
        require(std::abs(pert_y[110] - base_y[110]) <= 0.001f, "socket sample 110 must return within 1mm");

        ChannelTimingConfig tc{};
        tc.port_id          = 10u;
        tc.channel_name     = explicit_zero_tangent ? "socket_explicit_zero_tangent" : "socket_auto_tangent";
        tc.channel_kind     = AE_CUT_CHANNEL_KINEMATIC_SOCKET;
        tc.zone             = AE_CUT_ZONE_B;
        tc.base_deadline_ns = 0;
        tc.sample_period_ns = kSamplePeriodNs;
        tc.submit_lead_ns   = 0;
        tc.c_min_ns         = kCMinNs;
        tc.c_max_ns         = kCMaxNs;
        tc.wcet_proved      = true;

        DeadlineAnalysisOptions opts{};
        opts.confidence = AE_CUT_CONF_EXHAUSTED_FINITE;
        return DeadlineAnalyzer::analyzeStreams(
            {ChannelStreamPair::makeFloat32Channel(tc, base_y, pert_y)}, opts);
    };

    const DeadlineAnalysisResult res_auto = runSocketCase(false, 18, -21);
    const DeadlineAnalysisResult res_zero = runSocketCase(true, 16, -19);

    require(res_auto.ok && res_auto.has_divergence, "auto tangent must diverge");
    require(res_zero.ok && res_zero.has_divergence, "explicit zero tangent must diverge");
    require(res_auto.channels[0].first_diff_sample == 69ULL,
            "auto tangent first_diff_sample must be 69, got " + std::to_string(res_auto.channels[0].first_diff_sample));
    require(res_auto.channels[0].last_diff_sample == 152ULL,
            "auto tangent last_diff_sample must be 152, got " + std::to_string(res_auto.channels[0].last_diff_sample));
    require(res_zero.channels[0].first_diff_sample == 86ULL,
            "explicit 0 tangent first_diff_sample must be 86, got " + std::to_string(res_zero.channels[0].first_diff_sample));
    require(res_zero.channels[0].last_diff_sample == 135ULL,
            "explicit 0 tangent last_diff_sample must be 135, got " + std::to_string(res_zero.channels[0].last_diff_sample));
    require(res_auto.l_safe_ns == 69 * kSamplePeriodNs - kCMaxNs, "auto L_safe mismatch");
    require(res_auto.l_limit_ns == 69 * kSamplePeriodNs - kCMinNs, "auto L_limit mismatch");
    require(res_zero.l_safe_ns == 86 * kSamplePeriodNs - kCMaxNs, "explicit L_safe mismatch");
    require(res_zero.l_limit_ns == 86 * kSamplePeriodNs - kCMinNs, "explicit L_limit mismatch");
    require(res_zero.l_safe_ns - res_auto.l_safe_ns == 17 * kSamplePeriodNs,
            "explicit 0 tangent must gain exactly 17 samples of deadline slack");

    // 2b. Multi-channel dominant bottleneck test:
    // Pose identical through tick 13 (diverges at tick 14), state diverges at tick 12,
    // audio ring block diverges earlier at tick 11 with higher submission lead!
    {
        constexpr int64_t kTickNs = 16666667; // 60 Hz
        std::vector<float> pose_a(20, 1.0f), pose_b(20, 1.0f);
        for (size_t i = 14u; i < 20u; ++i) pose_b[i] = 1.25f;

        std::vector<std::vector<uint8_t>> state_a(20, u32Bytes(100u)), state_b(20, u32Bytes(100u));
        for (size_t i = 12u; i < 20u; ++i) state_b[i] = u32Bytes(101u);

        std::vector<std::vector<uint8_t>> audio_a(20, u32Bytes(0u)), audio_b(20, u32Bytes(0u));
        for (size_t i = 11u; i < 20u; ++i) audio_b[i] = u32Bytes(0x3F000000u);

        ChannelTimingConfig tc_pose{};
        tc_pose.port_id          = 1u;
        tc_pose.channel_name     = "pose_socket";
        tc_pose.channel_kind     = AE_CUT_CHANNEL_KINEMATIC_SOCKET;
        tc_pose.zone             = AE_CUT_ZONE_B;
        tc_pose.base_deadline_ns = 0;
        tc_pose.sample_period_ns = kTickNs;
        tc_pose.submit_lead_ns   = 2000000; // 2 ms
        tc_pose.c_min_ns         = 1000000; // 1 ms
        tc_pose.c_max_ns         = 3000000; // 3 ms
        tc_pose.wcet_proved      = true;

        ChannelTimingConfig tc_state{};
        tc_state.port_id          = 0u;
        tc_state.channel_name     = "authoritative_state";
        tc_state.channel_kind     = AE_CUT_CHANNEL_STATE_FIELD;
        tc_state.zone             = AE_CUT_ZONE_A;
        tc_state.base_deadline_ns = 0;
        tc_state.sample_period_ns = kTickNs;
        tc_state.submit_lead_ns   = 0;
        tc_state.c_min_ns         = 500000;
        tc_state.c_max_ns         = 1500000;
        tc_state.wcet_proved      = true;

        ChannelTimingConfig tc_audio{};
        tc_audio.port_id          = 2u;
        tc_audio.channel_name     = "audio_ring_block";
        tc_audio.channel_kind     = AE_CUT_CHANNEL_AUDIO_PCM;
        tc_audio.zone             = AE_CUT_ZONE_D;
        tc_audio.base_deadline_ns = 0;
        tc_audio.sample_period_ns = kTickNs;
        tc_audio.submit_lead_ns   = 8000000; // 8 ms ring lead
        tc_audio.c_min_ns         = 500000;  // 0.5 ms
        tc_audio.c_max_ns         = 2000000; // 2.0 ms
        tc_audio.wcet_proved      = true;

        const std::vector<ChannelStreamPair> streams = {
            ChannelStreamPair::makeFloat32Channel(tc_pose, pose_a, pose_b),
            ChannelStreamPair{tc_state, state_a, state_b},
            ChannelStreamPair{tc_audio, audio_a, audio_b},
        };

        const int64_t expected_l_safe  = 11 * kTickNs - 8000000 - 2000000;
        const int64_t expected_l_limit = 11 * kTickNs - 8000000 - 500000;

        DeadlineAnalysisOptions opts{};
        opts.target_decision_ns = expected_l_safe;
        const DeadlineAnalysisResult r1 = DeadlineAnalyzer::analyzeStreams(streams, opts);
        require(r1.ok && r1.has_divergence, "multi-channel must diverge");
        require(r1.dominant_bottleneck_safe_channel == "audio_ring_block", "audio must dominate L_safe");
        require(r1.dominant_bottleneck_safe_sample == 11ULL, "audio bottleneck sample must be 11");
        require(r1.dominant_bottleneck_limit_channel == "audio_ring_block", "audio must dominate L_limit");
        require(r1.l_safe_ns == expected_l_safe, "multi-channel L_safe exact mismatch");
        require(r1.l_limit_ns == expected_l_limit, "multi-channel L_limit exact mismatch");
        require(r1.l_safe_status == "guaranteed", "WCET proved must yield guaranteed");
        require(r1.target_verdict == "feasible_guaranteed", "target == L_safe must be feasible_guaranteed");

        // Target in (L_safe, L_limit] -> indeterminate_margin
        opts.target_decision_ns = expected_l_safe + 500000;
        const DeadlineAnalysisResult r2 = DeadlineAnalyzer::analyzeStreams(streams, opts);
        require(r2.target_verdict == "indeterminate_margin", "target in (L_safe, L_limit] must be indeterminate_margin");

        // Target > L_limit -> impossible_past_limit
        opts.target_decision_ns = expected_l_limit + 1;
        const DeadlineAnalysisResult r3 = DeadlineAnalyzer::analyzeStreams(streams, opts);
        require(r3.target_verdict == "impossible_past_limit", "target > L_limit must be impossible_past_limit");
    }

    // 2c. Track 4 §3 Axis A numeric example: screen D=40ms C=[1,3]ms vs audio D=32ms C=[0.5,2]ms
    {
        ChannelTimingConfig screen{};
        screen.port_id               = 1u;
        screen.channel_name          = "screen_frame";
        screen.channel_kind          = AE_CUT_CHANNEL_FRAME_DRAW;
        screen.zone                  = AE_CUT_ZONE_B;
        screen.explicit_deadlines_ns = {40000000};
        screen.c_min_ns              = 1000000;
        screen.c_max_ns              = 3000000;
        screen.wcet_proved           = true;

        ChannelTimingConfig audio{};
        audio.port_id               = 2u;
        audio.channel_name          = "audio_mix";
        audio.channel_kind          = AE_CUT_CHANNEL_AUDIO_PCM;
        audio.zone                  = AE_CUT_ZONE_D;
        audio.explicit_deadlines_ns = {32000000};
        audio.c_min_ns              = 500000;
        audio.c_max_ns              = 2000000;
        audio.wcet_proved           = true;

        const DeadlineAnalysisResult r = DeadlineAnalyzer::analyzeStreams({
            ChannelStreamPair{screen, {u32Bytes(1u)}, {u32Bytes(2u)}},
            ChannelStreamPair{audio,  {u32Bytes(1u)}, {u32Bytes(2u)}},
        });
        require(r.l_safe_ns == 30000000, "Axis A example L_safe must be 30 ms");
        require(r.l_limit_ns == 31500000, "Axis A example L_limit must be 31.5 ms");
        require(r.dominant_bottleneck_safe_channel == "audio_mix", "Axis A example dominant must be audio_mix");
    }

    // 2d. Real ABI v3 plugin (`game_v3_full`) with branched input tape at tick 5
    {
        GamePlugin plugin;
        plugin.load(game_so);

        InputTapeV3Data tape_a{};
        tape_a.header.seed       = 20261227ULL;
        tape_a.header.tick_count = 12u;
        tape_a.header.speed_num  = 1u;
        tape_a.header.speed_den  = 1u;

        AeInputEventV3 alt{};
        alt.source     = 1u;
        alt.command_id = 77u;
        alt.action     = 1u; // increment counter by v[0]
        alt.v[0]       = 50;
        const InputTapeV3Data tape_b = DeadlineAnalyzer::makeBranchedTape(tape_a, 5ULL, alt);

        PluginDeadlineRunOptions popts{};
        popts.max_ticks          = 12u;
        popts.audio_block_frames = 128u;
        popts.frame_c_min_ns     = 1000000;
        popts.frame_c_max_ns     = 2000000;
        popts.audio_submit_lead_ns = 4000000;
        popts.audio_c_min_ns     = 500000;
        popts.audio_c_max_ns     = 1500000;

        const DeadlineAnalysisResult pr = DeadlineAnalyzer::analyzePluginTapes(plugin, tape_a, tape_b, popts);
        require(pr.ok && pr.has_divergence, "game_v3_full branched run must diverge");
        require(pr.channels.size() >= 2u, "game_v3_full must capture state and frame channels");
        require(pr.channels[0].channel_name == "authoritative_state", "channel 0 must be authoritative_state");
        require(pr.channels[0].diverged && pr.channels[0].first_diff_sample == 5ULL,
                "authoritative_state must diverge at tick 5, got " + std::to_string(pr.channels[0].first_diff_sample));
    }

    // 2e. Tied minimum L_safe channel-order invariance (symmetric AND on wcet_proved!)
    {
        ChannelTimingConfig ch_z{};
        ch_z.port_id               = 1u;
        ch_z.channel_name          = "z_unproved";
        ch_z.channel_kind          = AE_CUT_CHANNEL_STATE_FIELD;
        ch_z.zone                  = AE_CUT_ZONE_A;
        ch_z.explicit_deadlines_ns = {30000000};
        ch_z.c_min_ns              = 1000000;
        ch_z.c_max_ns              = 2000000;
        ch_z.wcet_proved           = false;

        ChannelTimingConfig ch_a{};
        ch_a.port_id               = 2u;
        ch_a.channel_name          = "a_proved";
        ch_a.channel_kind          = AE_CUT_CHANNEL_FRAME_DRAW;
        ch_a.zone                  = AE_CUT_ZONE_B;
        ch_a.explicit_deadlines_ns = {30000000};
        ch_a.c_min_ns              = 1000000;
        ch_a.c_max_ns              = 2000000;
        ch_a.wcet_proved           = true;

        const ChannelStreamPair sz{ch_z, {u32Bytes(1u)}, {u32Bytes(2u)}};
        const ChannelStreamPair sa{ch_a, {u32Bytes(1u)}, {u32Bytes(2u)}};

        const DeadlineAnalysisResult r_za = DeadlineAnalyzer::analyzeStreams({sz, sa});
        const DeadlineAnalysisResult r_az = DeadlineAnalyzer::analyzeStreams({sa, sz});
        require(r_za.ok && r_az.ok, "tied-channel analysis must succeed");
        require(r_za.l_safe_ns == 28000000 && r_az.l_safe_ns == 28000000, "L_safe must match");
        require(!r_za.all_bottleneck_wcet_proved && !r_az.all_bottleneck_wcet_proved,
                "if ANY tied bottleneck channel lacks WCET proof, overall must be unproved regardless of order");
        require(r_za.l_safe_status == "unverified_wcet" && r_az.l_safe_status == "unverified_wcet",
                "l_safe_status must be unverified_wcet in both orders");
        require(r_za.dominant_bottleneck_safe_channel == r_az.dominant_bottleneck_safe_channel &&
                r_za.dominant_bottleneck_safe_channel == "a_proved",
                "dominant bottleneck tie-break must be deterministic and order-independent");
    }

    // 2f. 0/1 paused timescale & host speed-change event fidelity in DeadlineAnalyzer
    {
        GamePlugin plugin;
        plugin.load(game_so);

        // (i) Paused 0/1 tape must NOT be overwritten to 1/1 -> 0 game steps, 0 divergence even with event at tick 2!
        InputTapeV3Data paused_a{};
        paused_a.header.seed       = 20261227ULL;
        paused_a.header.tick_count = 8u;
        paused_a.header.speed_num  = 0u;
        paused_a.header.speed_den  = 1u;

        AeInputEventV3 alt{};
        alt.source     = 1u;
        alt.command_id = 77u;
        alt.action     = 1u;
        alt.v[0]       = 50;
        const InputTapeV3Data paused_b = DeadlineAnalyzer::makeBranchedTape(paused_a, 2ULL, alt);

        PluginDeadlineRunOptions popts{};
        popts.max_ticks = 8u;
        const DeadlineAnalysisResult pr_paused = DeadlineAnalyzer::analyzePluginTapes(plugin, paused_a, paused_b, popts);
        require(pr_paused.ok && !pr_paused.has_divergence,
                "0/1 paused tape must halt cleanly without fabricating 1/1 ticks");

        // (ii) Tape starting paused 0/1 with host-control resume event (1/1 at tick 0) must advance & diverge!
        InputTapeV3Data resume_a = paused_a;
        AeInputEventV3 spd_ev{};
        spd_ev.tick   = 0ULL;
        spd_ev.source = ae::core::kTapeSourceHostControl;
        spd_ev.action = ae::core::kTapeHostActionSpeed;
        spd_ev.v[0]   = 1;
        spd_ev.v[1]   = 1;
        resume_a.events.push_back(spd_ev);
        resume_a.header.event_count = 1u;
        const InputTapeV3Data resume_b = DeadlineAnalyzer::makeBranchedTape(resume_a, 3ULL, alt);

        const DeadlineAnalysisResult pr_resumed = DeadlineAnalyzer::analyzePluginTapes(plugin, resume_a, resume_b, popts);
        require(pr_resumed.ok && pr_resumed.has_divergence &&
                pr_resumed.channels[0].first_diff_sample == 3ULL,
                "host-control speed event (0/1 -> 1/1) must be honored, not dropped");
    }

    std::cout << "  PASS: PhaseSocketBinding 69 vs 86 (+17 samples), audio bottleneck, and game_v3_full verified.\n";
}

// =========================================================================
// Test 3: Obligations Verifier (matched, lost_distinction, leak_detected, Greedy Set-Cover)
// =========================================================================
void testObligationsVerifier(const std::string& game_so) {
    std::cout << "[3/4] Verifying save-pair obligations (leak_detected, lost_distinction, greedy set-cover)...\n";

    // 3a, 3b, 3c: 3 RPG save pairs in 4-run cross-version mode
    const std::vector<SetCoverPolicyCost> policies = {
        {"question_witness", 4ULL},
        {"inspect_door",     2ULL},
    };

    // Pair 1: `matched` — pre-reveal public view & frame 0-bit identical; witness diverges in both old & new
    CanonicalPairObservation p_matched{};
    p_matched.pair_id       = "promise_bridge_ok";
    p_matched.four_run_mode = true;
    p_matched.keep_a[ProjectionChannelKind::PublicView] = {strBytes("door_closed"), strBytes("npc_greeting")};
    p_matched.keep_b[ProjectionChannelKind::PublicView] = {strBytes("door_closed"), strBytes("npc_greeting")};
    p_matched.keep_a[ProjectionChannelKind::FrameDraw]  = {u32Bytes(0xABCDu), u32Bytes(0xABCEu)};
    p_matched.keep_b[ProjectionChannelKind::FrameDraw]  = {u32Bytes(0xABCDu), u32Bytes(0xABCEu)};

    p_matched.old_policy_traces["question_witness"].trace_a[ProjectionChannelKind::PublicView] = {
        strBytes("idle"), strBytes("witness_ally")};
    p_matched.old_policy_traces["question_witness"].trace_b[ProjectionChannelKind::PublicView] = {
        strBytes("idle"), strBytes("witness_hostile")};
    p_matched.new_policy_traces["question_witness"] = p_matched.old_policy_traces["question_witness"];

    p_matched.old_policy_traces["inspect_door"].trace_a[ProjectionChannelKind::PublicView] = {strBytes("wood_door")};
    p_matched.old_policy_traces["inspect_door"].trace_b[ProjectionChannelKind::PublicView] = {strBytes("wood_door")};
    p_matched.new_policy_traces["inspect_door"] = p_matched.old_policy_traces["inspect_door"];

    // Pair 2: `lost_distinction` — save migration dropped promise bit in new version!
    CanonicalPairObservation p_lost{};
    p_lost.pair_id       = "promise_migration_bug";
    p_lost.four_run_mode = true;
    p_lost.keep_a[ProjectionChannelKind::PublicView] = {strBytes("door_closed"), strBytes("npc_greeting")};
    p_lost.keep_b[ProjectionChannelKind::PublicView] = {strBytes("door_closed"), strBytes("npc_greeting")};

    p_lost.old_policy_traces["question_witness"].trace_a[ProjectionChannelKind::PublicView] = {
        strBytes("idle"), strBytes("witness_ally")};
    p_lost.old_policy_traces["question_witness"].trace_b[ProjectionChannelKind::PublicView] = {
        strBytes("idle"), strBytes("witness_hostile")};
    // Buggy migration: both migrated saves answer "witness_default"
    p_lost.new_policy_traces["question_witness"].trace_a[ProjectionChannelKind::PublicView] = {
        strBytes("idle"), strBytes("witness_default")};
    p_lost.new_policy_traces["question_witness"].trace_b[ProjectionChannelKind::PublicView] = {
        strBytes("idle"), strBytes("witness_default")};

    p_lost.old_policy_traces["inspect_door"].trace_a[ProjectionChannelKind::PublicView] = {strBytes("wood_door")};
    p_lost.old_policy_traces["inspect_door"].trace_b[ProjectionChannelKind::PublicView] = {strBytes("wood_door")};
    p_lost.new_policy_traces["inspect_door"] = p_lost.old_policy_traces["inspect_door"];

    // Pair 3: `leak_detected` — hidden promise bit leaks into pre-reveal public view at tick 1!
    CanonicalPairObservation p_leak{};
    p_leak.pair_id       = "promise_early_leak";
    p_leak.four_run_mode = true;
    p_leak.keep_a[ProjectionChannelKind::PublicView] = {strBytes("door_closed"), strBytes("hud_badge_0")};
    p_leak.keep_b[ProjectionChannelKind::PublicView] = {strBytes("door_closed"), strBytes("hud_badge_1")};
    p_leak.old_policy_traces["question_witness"] = p_matched.old_policy_traces["question_witness"];
    p_leak.new_policy_traces["question_witness"] = p_matched.new_policy_traces["question_witness"];
    p_leak.old_policy_traces["inspect_door"]     = p_matched.old_policy_traces["inspect_door"];
    p_leak.new_policy_traces["inspect_door"]     = p_matched.new_policy_traces["inspect_door"];

    const ObligationsVerifyResult r = ObligationsVerifier::verifyCanonicalObservations(
        {p_matched, p_lost, p_leak}, policies);

    require(!r.ok, "violations must produce ok=false");
    require(r.four_run_mode, "must report four_run_mode=true");
    require(r.matched_count == 1ULL, "matched_count must be 1");
    require(r.lost_distinction_count == 1ULL, "lost_distinction_count must be 1");
    require(r.leak_detected_count == 1ULL, "leak_detected_count must be 1");

    require(r.pairs[0].verdict == ObligationVerdict::Matched, "pair 0 must be matched");
    require(r.pairs[1].verdict == ObligationVerdict::LostDistinction, "pair 1 must be lost_distinction");
    require(r.pairs[1].cross_version_regression, "pair 1 must flag cross_version_regression");
    require(r.pairs[2].verdict == ObligationVerdict::LeakDetected, "pair 2 must be leak_detected");
    require(r.pairs[2].leak_witness.found && r.pairs[2].leak_witness.tick == 1ULL,
            "pair 2 leak witness must pinpoint tick 1");
    require(r.pairs[2].leak_witness.byte_offset == 10ULL,
            "pair 2 leak witness byte_offset must pinpoint differing char index 10 ('0' vs '1')");

    // 3d. Deterministic Greedy Set-Cover with exact integer ratio & lexicographical tie-breaking
    {
        auto makeRow = [](const std::string& pid, bool retired, const std::vector<std::string>& dist_pols) {
            PairVerificationResult pr{};
            pr.pair_id = pid;
            pr.retired = retired;
            for (const auto& pol : dist_pols) {
                MatrixCellResult c{};
                c.pair_id   = pid;
                c.policy_id = pol;
                c.status    = MatrixCellStatus::Distinguishes;
                pr.cells.push_back(std::move(c));
            }
            return pr;
        };

        // Ratios at step 1:
        //   pol_z: cost 4 / gain 4 = 1.0
        //   pol_b: cost 2 / gain 2 = 1.0
        //   pol_a: cost 2 / gain 2 = 1.0  <-- exact 1.0 tie, `pol_a` wins lexicographically!
        //   pol_c: cost 3 / gain 3 = 1.0  <-- ties 1.0, loses lex to `pol_a`
        //   pol_d: cost 5 / gain 1 = 5.0
        // After step 1 selects `pol_a` (covers p1, p2):
        //   pol_z: cost 4 / gain 2 = 2.0 (p3, p4)
        //   pol_c: cost 3 / gain 3 = 1.0 (p3, p4, p5) <-- wins step 2!
        //   pol_d: cost 5 / gain 1 = 5.0 (p6)
        // After step 2 selects `pol_c` (covers p3, p4, p5):
        //   pol_d: cost 5 / gain 1 = 5.0 (p6) <-- wins step 3!
        // Uncovered: p_unsep (0 distinguishing policies); p_retired excluded from active pairs.
        const std::vector<PairVerificationResult> matrix = {
            makeRow("p1",        false, {"pol_a", "pol_b", "pol_z"}),
            makeRow("p2",        false, {"pol_a", "pol_b", "pol_z"}),
            makeRow("p3",        false, {"pol_c", "pol_z"}),
            makeRow("p4",        false, {"pol_c", "pol_z"}),
            makeRow("p5",        false, {"pol_c"}),
            makeRow("p6",        false, {"pol_d"}),
            makeRow("p_unsep",   false, {}),
            makeRow("p_retired", true,  {"pol_d"}),
        };
        const std::vector<SetCoverPolicyCost> costs = {
            {"pol_z", 4ULL},
            {"pol_b", 2ULL},
            {"pol_a", 2ULL},
            {"pol_c", 3ULL},
            {"pol_d", 5ULL},
        };

        const GreedySetCoverResult sc = ObligationsVerifier::solveGreedySetCover(matrix, costs);
        require(sc.total_active_pairs == 7ULL, "active pairs must exclude retired");
        require(sc.covered_pair_count == 6ULL, "covered pairs must be 6");
        require(!sc.all_obligations_covered, "p_unsep must remain uncovered");
        require(sc.uncovered_pairs.size() == 1u && sc.uncovered_pairs[0] == "p_unsep", "uncovered must be p_unsep");
        require(sc.selected_policy_ids == std::vector<std::string>({"pol_a", "pol_c", "pol_d"}),
                "greedy set-cover order must respect exact integer ratio + lex tie-break");
        require(sc.total_selected_cost == 10ULL, "total selected cost must be 2+3+5=10");
    }

    // 3e. Real ABI v3 plugin 4-run save+load obligations test on `game_v3_full`
    {
        GamePlugin plugin;
        plugin.load(game_so);

        ObligationPairSpec pair{};
        pair.pair_id       = "v3_full_counter_distinction";
        pair.history_ticks = 4u;
        pair.override_seed = true;
        pair.seed          = 20261227ULL;

        pair.history_a.header.seed       = 20261227ULL;
        pair.history_a.header.tick_count = 4u;
        pair.history_a.header.speed_num  = 1u;
        pair.history_a.header.speed_den  = 1u;

        pair.history_b = pair.history_a;
        AeInputEventV3 ev{};
        ev.tick       = 2ULL;
        ev.source     = 1u;
        ev.command_id = 10u;
        ev.action     = 1u; // modifies internal counter
        ev.v[0]       = 100;
        pair.history_b.events.push_back(ev);
        pair.history_b.header.event_count = 1u;

        // Public view (first 16 bytes: magic/schema/exec_state/outcome_id) must stay identical;
        // Full state diverges.
        pair.keep.enabled    = true;
        pair.keep.keep_ticks = 2u;
        pair.keep.channels   = {ProjectionChannelKind::StateMask};
        pair.keep.state_mask = {ObligationByteRange{0u, 16u}};

        pair.separate.enabled       = true;
        pair.separate.horizon_ticks = 4u;
        pair.separate.channels      = {ProjectionChannelKind::StateMask}; // empty mask => full state

        FollowUpPolicySpec idle{};
        idle.policy_id = "idle_4_ticks";
        idle.cost      = 4ULL;

        const ObligationsVerifyResult vr = ObligationsVerifier::verifyPlugins(
            plugin, &plugin, {pair}, {idle});
        require(vr.ok, "game_v3_full 4-run save/load obligation must pass");
        require(vr.four_run_mode && vr.matched_count == 1ULL, "must match in 4-run mode");
        require(vr.minimal_verification_set.all_obligations_covered, "set cover must cover all obligations");

        // 3f. Both `keep` runs failing must NEVER falsely return Matched!
        {
            ObligationPairSpec bad_pair = pair;
            bad_pair.pair_id = "v3_keep_exec_failure";
            // Inject invalid host-control speed event (speed_den == 0) into keep pre_reveal_tape
            AeInputEventV3 bad_spd{};
            bad_spd.tick   = 0ULL;
            bad_spd.source = ae::core::kTapeSourceHostControl;
            bad_spd.action = ae::core::kTapeHostActionSpeed;
            bad_spd.v[0]   = 1;
            bad_spd.v[1]   = 0; // invalid denominator -> triggers execution error on BOTH branches!
            bad_pair.keep.pre_reveal_tape.header.speed_num = 1u;
            bad_pair.keep.pre_reveal_tape.header.speed_den = 1u;
            bad_pair.keep.pre_reveal_tape.events.push_back(bad_spd);
            bad_pair.keep.pre_reveal_tape.header.event_count = 1u;

            const ObligationsVerifyResult vr_fail = ObligationsVerifier::verifyPlugins(
                plugin, &plugin, {bad_pair}, {idle});
            require(!vr_fail.ok, "keep execution failure must produce ok=false");
            require(vr_fail.matched_count == 0ULL && vr_fail.unreachable_count == 1ULL,
                    "failed keep runs must NOT silently pass as Matched");
            require(vr_fail.pairs[0].verdict == ObligationVerdict::Unreachable &&
                    !vr_fail.pairs[0].unreachable_reason.empty(),
                    "failed keep runs must report Unreachable with explicit reason");
        }

        // 3g. separate.enabled=false and enforce_old_separation policy options honored!
        {
            // (i) separate.enabled = false with identical keep must pass as Matched (NOT LostDistinction)
            ObligationPairSpec keep_only = pair;
            keep_only.pair_id          = "keep_only_no_separate";
            keep_only.separate.enabled = false;
            const ObligationsVerifyResult vr_ko = ObligationsVerifier::verifyPlugins(
                plugin, &plugin, {keep_only}, {idle});
            require(vr_ko.ok && vr_ko.matched_count == 1ULL && vr_ko.lost_distinction_count == 0ULL,
                    "pair with separate.enabled=false must pass as Matched when keep passes");
            require(!vr_ko.pairs[0].separate_checked && vr_ko.pairs[0].separate_ok,
                    "separate_checked must be false and separate_ok true when separate disabled");
            require(vr_ko.minimal_verification_set.all_obligations_covered,
                    "greedy set-cover must skip pairs with separate disabled");

            // (ii) enforce_old_separation in 4-run mode when new separates but old does NOT
            CanonicalPairObservation obs{};
            obs.pair_id          = "old_unsep_new_sep";
            obs.four_run_mode    = true;
            obs.separate_enabled = true;
            obs.keep_a[ProjectionChannelKind::PublicView] = {strBytes("same")};
            obs.keep_b[ProjectionChannelKind::PublicView] = {strBytes("same")};
            // Old version did NOT separate; new version DOES separate
            obs.old_policy_traces["question_witness"].trace_a[ProjectionChannelKind::PublicView] = {strBytes("same")};
            obs.old_policy_traces["question_witness"].trace_b[ProjectionChannelKind::PublicView] = {strBytes("same")};
            obs.new_policy_traces["question_witness"].trace_a[ProjectionChannelKind::PublicView] = {strBytes("ally")};
            obs.new_policy_traces["question_witness"].trace_b[ProjectionChannelKind::PublicView] = {strBytes("foe")};

            const ObligationsVerifyResult r_lenient = ObligationsVerifier::verifyCanonicalObservations(
                {obs}, {{"question_witness", 4ULL}}, false);
            const ObligationsVerifyResult r_strict = ObligationsVerifier::verifyCanonicalObservations(
                {obs}, {{"question_witness", 4ULL}}, true);
            require(r_lenient.ok && r_lenient.pairs[0].verdict == ObligationVerdict::Matched,
                    "enforce_old_separation=false allows new-only separation");
            require(!r_strict.ok && r_strict.pairs[0].verdict == ObligationVerdict::LostDistinction,
                    "enforce_old_separation=true must reject pair where old fails to separate");
        }

        // 3h. 0/1 paused history tape in ObligationsVerifier halts cleanly
        {
            ObligationPairSpec paused_pair = pair;
            paused_pair.pair_id                    = "v3_paused_history";
            paused_pair.history_a.header.speed_num = 0u;
            paused_pair.history_a.header.speed_den = 1u;
            paused_pair.history_b.header.speed_num = 0u;
            paused_pair.history_b.header.speed_den = 1u;
            // While paused 0/1, history_b's tick-2 event never executes -> states stay identical -> cannot separate!
            const ObligationsVerifyResult vr_p = ObligationsVerifier::verifyPlugins(
                plugin, nullptr, {paused_pair}, {idle});
            require(!vr_p.ok && vr_p.lost_distinction_count == 1ULL,
                    "0/1 paused history must not fabricate 1/1 ticks in ObligationsVerifier");
        }

        // 3i. obligations_rejects_foreign_config_hash: reject foreign config_hash, data_pack_hash, game_id & tick_hz
        {
            const std::vector<uint8_t> cfg_a = {'c', 'f', 'g', '_', 'a'};
            const std::vector<uint8_t> dp_a  = {'p', 'a', 'c', 'k', '_', 'a'};
            const uint64_t cfg_a_hash = ae::core::xxh3_64(cfg_a.data(), cfg_a.size(), 0ULL);
            const uint64_t dp_a_hash  = ae::core::xxh3_64(dp_a.data(), dp_a.size(), 0ULL);

            auto makeV3Tape = [&](uint64_t cfg_h, uint64_t dp_h, uint32_t tick_hz,
                                  const std::string& gid, const std::vector<AeInputEventV3>& evs) {
                const auto raw = serializeInputTapeV3(
                    20261227ULL, tick_hz, gid, cfg_h, dp_h, 1u, 1u, 4u, evs, {});
                InputTapeV3Data td{};
                readInputTapeV3FromBytes(raw.data(), raw.size(), "mem_tape", td);
                return td;
            };

            const std::string gid = plugin.v3Spec().game_id;
            const uint32_t hz     = plugin.tickHz();
            ObligationPairSpec pinned_pair = pair;
            pinned_pair.pair_id   = "pinned_hashes_ok";
            pinned_pair.history_a = makeV3Tape(cfg_a_hash, dp_a_hash, hz, gid, {});
            pinned_pair.history_b = makeV3Tape(cfg_a_hash, dp_a_hash, hz, gid, {ev});

            FollowUpPolicySpec pinned_idle = idle;
            pinned_idle.tape = makeV3Tape(cfg_a_hash, dp_a_hash, hz, gid, {});

            ObligationsRunOptions ropts{};
            ropts.config_bytes    = cfg_a;
            ropts.data_pack_bytes = dp_a;

            // Matching hashes must pass
            const ObligationsVerifyResult ok_res = ObligationsVerifier::verifyPlugins(
                plugin, &plugin, {pinned_pair}, {pinned_idle}, ropts);
            require(ok_res.ok && ok_res.matched_count == 1ULL,
                    "Matching config_hash and data_pack_hash traces must pass obligations");

            // Foreign config_hash on history_a must reject with CONFIG_HASH_MISMATCH
            {
                ObligationPairSpec bad_cfg = pinned_pair;
                bad_cfg.history_a = makeV3Tape(cfg_a_hash ^ 0x1234ULL, dp_a_hash, hz, gid, {});
                const ObligationsVerifyResult r_cfg = ObligationsVerifier::verifyPlugins(
                    plugin, nullptr, {bad_cfg}, {pinned_idle}, ropts);
                require(!r_cfg.ok && r_cfg.error_code == "CONFIG_HASH_MISMATCH",
                        "Foreign config_hash on history_a must reject with CONFIG_HASH_MISMATCH, got: " + r_cfg.error_code);
            }

            // Foreign config_hash when opts.config_bytes is empty (0 vs non-zero) must reject with CONFIG_HASH_MISMATCH
            {
                const ObligationsVerifyResult r_empty = ObligationsVerifier::verifyPlugins(
                    plugin, nullptr, {pinned_pair}, {pinned_idle}, ObligationsRunOptions{});
                require(!r_empty.ok && r_empty.error_code == "CONFIG_HASH_MISMATCH",
                        "Non-zero tape config_hash against empty runtime config must reject with CONFIG_HASH_MISMATCH");
            }

            // Foreign data_pack_hash on policy_tape must reject with DATAPACK_HASH_MISMATCH
            {
                FollowUpPolicySpec bad_dp = pinned_idle;
                bad_dp.tape = makeV3Tape(cfg_a_hash, dp_a_hash ^ 0x5678ULL, hz, gid, {});
                const ObligationsVerifyResult r_dp = ObligationsVerifier::verifyPlugins(
                    plugin, nullptr, {pinned_pair}, {bad_dp}, ropts);
                require(!r_dp.ok && r_dp.error_code == "DATAPACK_HASH_MISMATCH",
                        "Foreign data_pack_hash on policy_tape must reject with DATAPACK_HASH_MISMATCH, got: " + r_dp.error_code);
            }

            // Resumed tail tape with non-zero base tick (header._pad0 != 0) must fail closed
            {
                ObligationPairSpec bad_base = pinned_pair;
                bad_base.history_a.header._pad0 = 4u;
                const ObligationsVerifyResult r_base = ObligationsVerifier::verifyPlugins(
                    plugin, nullptr, {bad_base}, {pinned_idle}, ropts);
                require(!r_base.ok && r_base.error_code == "NONZERO_BASE_TICK_UNSUPPORTED",
                        "Resumed tail tape with non-zero base tick must reject with NONZERO_BASE_TICK_UNSUPPORTED, got: " +
                            r_base.error_code);
            }

            // Foreign game_id must reject with GAME_ID_MISMATCH
            {
                ObligationPairSpec bad_gid = pinned_pair;
                bad_gid.history_b = makeV3Tape(cfg_a_hash, dp_a_hash, hz, "foreign_game_id", {ev});
                const ObligationsVerifyResult r_gid = ObligationsVerifier::verifyPlugins(
                    plugin, nullptr, {bad_gid}, {pinned_idle}, ropts);
                require(!r_gid.ok && r_gid.error_code == "GAME_ID_MISMATCH",
                        "Foreign game_id must reject with GAME_ID_MISMATCH, got: " + r_gid.error_code);
            }

            // Foreign tick_hz must reject with TICK_HZ_MISMATCH
            {
                ObligationPairSpec bad_hz = pinned_pair;
                bad_hz.history_a = makeV3Tape(cfg_a_hash, dp_a_hash, hz + 30u, gid, {});
                const ObligationsVerifyResult r_hz = ObligationsVerifier::verifyPlugins(
                    plugin, nullptr, {bad_hz}, {pinned_idle}, ropts);
                require(!r_hz.ok && r_hz.error_code == "TICK_HZ_MISMATCH",
                        "Foreign tick_hz must reject with TICK_HZ_MISMATCH, got: " + r_hz.error_code);
            }
        }
    }

    std::cout << "  PASS: matched, lost_distinction (4-run), leak_detected, greedy set-cover & game_v3_full verified.\n";
}

// =========================================================================
// Test 3b: CutDescV1 SECRET > PUBLIC Precedence on Overlapping Byte Intervals
// =========================================================================
void testOverlappingPublicSecretPrecedence(const std::string& reify_bin,
                                           const fs::path& repo_root,
                                           const std::string& c_compiler,
                                           const fs::path& tmp_dir) {
    if (c_compiler.empty()) return;
    std::cout << "[3b/4] Verifying CutDescV1 SECRET > PUBLIC precedence on overlapping byte intervals...\n";

    const std::string inc_core = (repo_root / "engine" / "modules" / "core" / "include").string();
#if defined(__APPLE__)
    const std::string so_ext = ".dylib";
#else
    const std::string so_ext = ".so";
#endif

    // Compile two tiny C23 plugins identical except for field declaration order in AeCutDescV1:
    //   order 0: PUBLIC [0..16) declared BEFORE SECRET [4..12)
    //   order 1: SECRET [4..12) declared BEFORE PUBLIC [0..16)
    for (int order = 0; order < 2; ++order) {
        const fs::path c_src = tmp_dir / ("cut_overlap_plugin_" + std::to_string(order) + ".c");
        const fs::path so_p  = tmp_dir / ("libcut_overlap_" + std::to_string(order) + so_ext);
        {
            std::ofstream ofs(c_src, std::ios::binary | std::ios::trunc);
            ofs << "#include \"ae/abi_v3.h\"\n"
                << "#include \"ae/cut_desc_v1.h\"\n"
                << "#include <string.h>\n"
                << "typedef struct OverlapState {\n"
                << "    alignas(64) uint32_t pub_head;\n"    // bytes 0..3   (PUBLIC)
                << "    uint32_t sec_lo;\n"                  // bytes 4..7   (SECRET carve-out)
                << "    uint32_t sec_hi;\n"                  // bytes 8..11  (SECRET carve-out)
                << "    uint32_t pub_tail;\n"                // bytes 12..15 (PUBLIC)
                << "    uint64_t tick;\n"                    // bytes 16..23
                << "    uint8_t  pad[40];\n"                 // total 64 bytes
                << "} OverlapState;\n"
                << "static void get_spec(AeGameSpecV3* out) {\n"
                << "    memset(out, 0, sizeof(*out));\n"
                << "    out->abi_version = AE_ABI_VERSION_3;\n"
                << "    out->struct_size = (uint32_t)sizeof(AeGameSpecV3);\n"
                << "    out->layout_hash = ae_abi_v3_compute_layout_hash();\n"
                << "    out->state_schema_version = 1u;\n"
                << "    out->state_bytes = (uint32_t)sizeof(OverlapState);\n"
                << "    out->state_align = 64u;\n"
                << "    out->default_seed = 1ULL;\n"
                << "    out->max_entities = 4u;\n"
                << "    out->max_hud_slots = 4u;\n"
                << "    out->max_events_per_tick = 16u;\n"
                << "    out->hash_algorithm = AE_HASH_ALGO_XXH3_64;\n"
                << "    out->endianness = AE_ENDIAN_LITTLE;\n"
                << "    out->coords = ae_coord_contract_default();\n"
                << "    out->clock = ae_clock_init_60hz_48khz(0ULL);\n"
                << "    memcpy(out->game_id, \"cut_overlap_test\", 17);\n"
                << "    memcpy(out->version, \"1.0.0\", 6);\n"
                << "}\n"
                << "static int create_v3(uint64_t seed, const uint8_t* cfg, uint32_t cfg_len,\n"
                << "                     const uint8_t* dp, uint32_t dp_len, void* st) {\n"
                << "    (void)seed; (void)cfg; (void)cfg_len; (void)dp; (void)dp_len;\n"
                << "    memset(st, 0, sizeof(OverlapState));\n"
                << "    return AE_V3_OK;\n"
                << "}\n"
                << "static void destroy_v3(void* st) { (void)st; }\n"
                << "static int step_v3(void* state, const AeInputEventV3* evs, uint32_t n,\n"
                << "                   const uint8_t* pl, uint32_t pl_len, const AeHostSpeedV3* spd,\n"
                << "                   AeStepSummaryV3* sum, AeCommandResultV3* cr, uint32_t* cr_n) {\n"
                << "    (void)pl; (void)pl_len; (void)cr;\n"
                << "    OverlapState* s = (OverlapState*)state;\n"
                << "    for (uint32_t i = 0; i < n; ++i) {\n"
                << "        if (evs[i].action == 1u) { s->sec_lo = (uint32_t)evs[i].v[0]; s->sec_hi = (uint32_t)evs[i].v[1]; }\n"
                << "        else if (evs[i].action == 2u) { s->pub_tail = s->sec_lo ^ s->sec_hi; }\n"
                << "        else if (evs[i].action == 3u) { s->pub_head = (uint32_t)evs[i].v[0]; }\n"
                << "    }\n"
                << "    if (!spd || spd->speed_num > 0u) ++s->tick;\n"
                << "    if (cr_n) *cr_n = 0u;\n"
                << "    if (sum) {\n"
                << "        memset(sum, 0, sizeof(*sum));\n"
                << "        sum->tick = s->tick;\n"
                << "        sum->elapsed_ms = (int32_t)((s->tick * 1000ULL) / 60ULL);\n"
                << "        sum->state_hash_64 = ((uint64_t)s->pub_head << 32) ^ (uint64_t)s->pub_tail ^ (uint64_t)s->sec_lo ^ ((uint64_t)s->sec_hi << 16);\n"
                << "        sum->exec_state = 1u;\n"
                << "        sum->entity_count = 1u;\n"
                << "    }\n"
                << "    return AE_V3_OK;\n"
                << "}\n"
                << "static int build_frame_v3(const void* cur, const void* prev, double alpha,\n"
                << "                          const AeFrameRecorderV3* rec, void* ctx) {\n"
                << "    (void)cur; (void)prev; (void)alpha; (void)rec; (void)ctx;\n"
                << "    return AE_V3_OK;\n"
                << "}\n"
                << "static int extract_entities_v3(const void* st, AeEntityObsHeader* hdr,\n"
                << "                               AeEntityObsRecord* recs, uint32_t cap) {\n"
                << "    (void)recs; (void)cap;\n"
                << "    const OverlapState* s = (const OverlapState*)st;\n"
                << "    memset(hdr, 0, sizeof(*hdr));\n"
                << "    hdr->tick = s->tick;\n"
                << "    return AE_V3_OK;\n"
                << "}\n"
                << "static int save_v3(const void* st, uint8_t* out, uint32_t cap, uint32_t* out_len) {\n"
                << "    *out_len = (uint32_t)sizeof(OverlapState);\n"
                << "    if (!out || cap < sizeof(OverlapState)) return AE_V3_ERR_BUFFER_TOO_SMALL;\n"
                << "    memcpy(out, st, sizeof(OverlapState));\n"
                << "    return AE_V3_OK;\n"
                << "}\n"
                << "static int load_v3(void* st, const uint8_t* in, uint32_t len) {\n"
                << "    if (len != sizeof(OverlapState)) return AE_V3_ERR_INVALID_ARG;\n"
                << "    memcpy(st, in, sizeof(OverlapState));\n"
                << "    return AE_V3_OK;\n"
                << "}\n"
                << "static const char* outcome_name_v3(uint32_t id) { (void)id; return \"running\"; }\n"
                << "static AeGameV3 g_game;\n"
                << "__attribute__((visibility(\"default\"))) const AeGameV3* ae_game_v3_entry(void) {\n"
                << "    memset(&g_game, 0, sizeof(g_game));\n"
                << "    g_game.abi_version = AE_ABI_VERSION_3;\n"
                << "    g_game.struct_size = (uint32_t)sizeof(AeGameV3);\n"
                << "    g_game.layout_hash = ae_abi_v3_compute_layout_hash();\n"
                << "    g_game.state_bytes = (uint32_t)sizeof(OverlapState);\n"
                << "    g_game.state_align = 64u;\n"
                << "    g_game.state_schema_version = 1u;\n"
                << "    g_game.max_entities = 4u;\n"
                << "    g_game.max_events_per_tick = 16u;\n"
                << "    g_game.get_spec = get_spec;\n"
                << "    g_game.create_v3 = create_v3;\n"
                << "    g_game.destroy = destroy_v3;\n"
                << "    g_game.step_v3 = step_v3;\n"
                << "    g_game.build_frame = build_frame_v3;\n"
                << "    g_game.extract_entities = extract_entities_v3;\n"
                << "    g_game.save_state = save_v3;\n"
                << "    g_game.load_state = load_v3;\n"
                << "    g_game.get_outcome_name = outcome_name_v3;\n"
                << "    return &g_game;\n"
                << "}\n"
                << "static AeStateFieldDescV1 g_fields[2];\n"
                << "static AeCutPortDescV1 g_ports[1];\n"
                << "static AeCutDescV1 g_cut;\n"
                << "__attribute__((visibility(\"default\"))) const AeCutDescV1* ae_cut_v1_entry(void) {\n"
                << "    memset(g_fields, 0, sizeof(g_fields));\n"
                << "    memset(g_ports, 0, sizeof(g_ports));\n"
                << "    memset(&g_cut, 0, sizeof(g_cut));\n"
                << "    AeStateFieldDescV1 f_pub = {1u, 0u, 4u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_PUBLIC_VIEW, 0.0f, 0.0f};\n"
                << "    AeStateFieldDescV1 f_sec = {2u, 4u, 2u, 4u, AE_SCALAR_U32, 0u, AE_FIELD_FLAG_SECRET_STATE, 0.0f, 0.0f};\n";
            if (order == 0) {
                ofs << "    g_fields[0] = f_pub; g_fields[1] = f_sec;\n";
            } else {
                ofs << "    g_fields[0] = f_sec; g_fields[1] = f_pub;\n";
            }
            ofs << "    g_ports[0].port_id = 0u;\n"
                << "    g_ports[0].channel_kind = AE_CUT_CHANNEL_STATE_FIELD;\n"
                << "    g_ports[0].zone = AE_CUT_ZONE_A;\n"
                << "    g_ports[0].flags = AE_CUT_PORT_FLAG_PUBLIC_OBSERVABLE;\n"
                << "    g_cut.cut_version = AE_CUT_DESC_VERSION_1;\n"
                << "    g_cut.struct_size = sizeof(AeCutDescV1);\n"
                << "    g_cut.layout_hash = ae_cut_v1_compute_layout_hash();\n"
                << "    g_cut.v3_layout_hash = ae_abi_v3_compute_layout_hash();\n"
                << "    g_cut.rules_identity_hash = 0x51525354ULL;\n"
                << "    g_cut.state_schema_version = 1u;\n"
                << "    g_cut.state_bytes = sizeof(OverlapState);\n"
                << "    g_cut.field_count = 2u;\n"
                << "    g_cut.port_count = 1u;\n"
                << "    g_cut.default_confidence = AE_CUT_CONF_PROVED;\n"
                << "    g_cut.fields = g_fields;\n"
                << "    g_cut.ports = g_ports;\n"
                << "    return &g_cut;\n"
                << "}\n";
        }

        const CmdResult cres = runCmd({
            c_compiler, "-std=c2x", "-shared", "-fPIC", "-O2",
            "-I", inc_core, c_src.string(), "-o", so_p.string()
        });
        require(cres.rc == 0, "Failed compiling overlapping CutDescV1 test plugin:\n" + cres.out);

        GamePlugin plug;
        plug.load(so_p.string());

        // Case A: Histories differ ONLY in secret carve-out [4..12); reveal copies secret into pub_tail [12..16).
        // With SECRET > PUBLIC precedence, keep MUST pass (no leak) and reveal MUST separate (Matched)!
        ObligationPairSpec secret_pair{};
        secret_pair.pair_id       = "overlapping_secret_ok";
        secret_pair.history_ticks = 2u;
        secret_pair.history_a.header.tick_count = 2u;
        secret_pair.history_a.header.speed_num  = 1u;
        secret_pair.history_a.header.speed_den  = 1u;
        secret_pair.history_b = secret_pair.history_a;

        AeInputEventV3 set_sec_a{}; set_sec_a.tick = 0ULL; set_sec_a.action = 1u; set_sec_a.v[0] = 111; set_sec_a.v[1] = 7;
        AeInputEventV3 set_sec_b{}; set_sec_b.tick = 0ULL; set_sec_b.action = 1u; set_sec_b.v[0] = 222; set_sec_b.v[1] = 9;
        secret_pair.history_a.events.push_back(set_sec_a);
        secret_pair.history_a.header.event_count = 1u;
        secret_pair.history_b.events.push_back(set_sec_b);
        secret_pair.history_b.header.event_count = 1u;

        // Default keep & separate channels use cut_public_ranges automatically!
        secret_pair.keep.enabled    = true;
        secret_pair.keep.keep_ticks = 1u;
        secret_pair.separate.enabled       = true;
        secret_pair.separate.horizon_ticks = 2u;

        FollowUpPolicySpec reveal{};
        reveal.policy_id = "reveal_secret";
        reveal.cost      = 2ULL;
        reveal.tape.header.tick_count = 2u;
        reveal.tape.header.speed_num  = 1u;
        reveal.tape.header.speed_den  = 1u;
        AeInputEventV3 rev_ev{}; rev_ev.tick = 0ULL; rev_ev.action = 2u;
        reveal.tape.events.push_back(rev_ev);
        reveal.tape.header.event_count = 1u;

        const ObligationsVerifyResult r_ok = ObligationsVerifier::verifyPlugins(
            plug, nullptr, {secret_pair}, {reveal});
        require(r_ok.ok && r_ok.matched_count == 1ULL && r_ok.leak_detected_count == 0ULL,
                "SECRET carve-out inside PUBLIC_VIEW span must NOT trigger false leak_detected (order=" +
                std::to_string(order) + ")");

        // Case B: Histories differ in non-carved public prefix [0..4) -> MUST trigger LeakDetected!
        ObligationPairSpec pub_leak = secret_pair;
        pub_leak.pair_id = "overlapping_public_leak";
        AeInputEventV3 leak_ev{}; leak_ev.tick = 1ULL; leak_ev.action = 3u; leak_ev.v[0] = 999;
        pub_leak.history_b.events.push_back(leak_ev);
        pub_leak.history_b.header.event_count = 2u;

        const ObligationsVerifyResult r_leak = ObligationsVerifier::verifyPlugins(
            plug, nullptr, {pub_leak}, {reveal});
        require(!r_leak.ok && r_leak.leak_detected_count == 1ULL &&
                r_leak.pairs[0].verdict == ObligationVerdict::LeakDetected,
                "Public bytes outside SECRET carve-out must still detect leaks (order=" +
                std::to_string(order) + ")");

        // Case C: Queued paused command on apply_paused_command == NULL plugin MUST propagate from
        // executeHistoryToCheckpoint into runFollowUpFromCheckpoint across BOTH 2-run and 4-run save+migrate,
        // and via CLI `reify obligations`.
        if (order == 0) {
            ObligationPairSpec pq_pair{};
            pq_pair.pair_id = "paused_queue_propagate_leak";
            pq_pair.history_ticks = 1u;
            pq_pair.history_a.header.tick_count = 1u;
            pq_pair.history_a.header.speed_num  = 0u;
            pq_pair.history_a.header.speed_den  = 1u;
            pq_pair.history_b = pq_pair.history_a;

            AeInputEventV3 pq_ev{};
            pq_ev.tick   = 0ULL;
            pq_ev.source = 1u;
            pq_ev.action = 3u;
            pq_ev.v[0]   = 999;
            pq_ev.flags  = ae::core::kTapeFlagWhilePaused;
            pq_pair.history_b.events.push_back(pq_ev);
            pq_pair.history_b.header.event_count = 1u;

            pq_pair.keep.enabled    = true;
            pq_pair.keep.keep_ticks = 1u;
            pq_pair.keep.pre_reveal_tape.header.tick_count = 1u;
            pq_pair.keep.pre_reveal_tape.header.speed_num  = 1u;
            pq_pair.keep.pre_reveal_tape.header.speed_den  = 1u;
            pq_pair.keep.channels   = {ProjectionChannelKind::StateMask};
            pq_pair.keep.state_mask = {ObligationByteRange{0u, 4u}};
            pq_pair.separate.enabled = false;

            const ObligationsVerifyResult r_pq_2run = ObligationsVerifier::verifyPlugins(
                plug, nullptr, {pq_pair}, {});
            require(!r_pq_2run.ok && r_pq_2run.leak_detected_count == 1ULL &&
                    r_pq_2run.pairs[0].verdict == ObligationVerdict::LeakDetected,
                    "2-run obligations must propagate queued paused command into keep follow-up and detect LEAK_DETECTED");

            const ObligationsVerifyResult r_pq_4run = ObligationsVerifier::verifyPlugins(
                plug, &plug, {pq_pair}, {});
            require(!r_pq_4run.ok && r_pq_4run.leak_detected_count == 1ULL &&
                    r_pq_4run.pairs[0].verdict == ObligationVerdict::LeakDetected,
                    "4-run save+migrate obligations must propagate queued paused command into keep follow-up and detect LEAK_DETECTED");

            // CLI `reify obligations` parity with apply_paused_command == NULL plugin
            const fs::path pq_ha  = tmp_dir / "pq_ha.aei3";
            const fs::path pq_hb  = tmp_dir / "pq_hb.aei3";
            const fs::path pq_pol = tmp_dir / "pq_pol.aei3";
            writeInputTapeV3(pq_ha.string(),  123ULL, 60u, "cut_overlap_test", 0ULL, 0ULL, 0u, 1u, 1u, {},      {});
            writeInputTapeV3(pq_hb.string(),  123ULL, 60u, "cut_overlap_test", 0ULL, 0ULL, 0u, 1u, 1u, {pq_ev}, {});
            writeInputTapeV3(pq_pol.string(), 123ULL, 60u, "cut_overlap_test", 0ULL, 0ULL, 1u, 1u, 1u, {},      {});

            const CmdResult cli_sep = runCmd({
                reify_bin, "obligations", "--game", so_p.string(),
                "--history-a", pq_ha.string(), "--history-b", pq_hb.string(),
                "--policy-tape", pq_pol.string(), "--horizon", "1", "--keep-ticks", "0"
            });
            require(cli_sep.rc == 0,
                    "CLI obligations on apply_paused_command==NULL plugin must separate queued write (rc=0): " +
                    cli_sep.out);

            const CmdResult cli_leak = runCmd({
                reify_bin, "obligations", "--game", so_p.string(),
                "--history-a", pq_ha.string(), "--history-b", pq_hb.string(),
                "--policy-tape", pq_pol.string(), "--horizon", "1", "--keep-ticks", "1"
            });
            require(cli_leak.rc == 1 &&
                    Json::parse(cli_leak.out).at("error_code").asString() == "LEAK_DETECTED",
                    "CLI obligations with --keep-ticks 1 must detect LEAK_DETECTED (rc=1): " + cli_leak.out);
        }
    }
    std::cout << "  PASS: CutDescV1 SECRET > PUBLIC precedence verified in both field declaration orders.\n";
}

// =========================================================================
// Test 4: CLI `reify deadline` & `reify obligations` + Deterministic JSON
// =========================================================================
void testCliEndToEnd(const std::string& reify_bin, const std::string& game_so, const fs::path& tmp_dir) {
    std::cout << "[4/4] Verifying CLI self-registration (`reify deadline`, `reify obligations`) & 0-bit JSON...\n";

    // 4a. Verify `reify --list-commands` includes both self-registered subcommands (0 edits to main.cpp)
    {
        const CmdResult cr = runCmd({reify_bin, "--list-commands"});
        require(cr.rc == 0, "reify --list-commands failed:\n" + cr.out);
        const Json doc = Json::parse(cr.out);
        bool saw_deadline = false;
        bool saw_obligations = false;
        for (const auto& c : doc.at("commands").asArray()) {
            const std::string& name = c.at("name").asString();
            if (name == "deadline") {
                require(c.at("source").asString() == "registry", "deadline must be self-registered via registry");
                saw_deadline = true;
            }
            if (name == "obligations") {
                require(c.at("source").asString() == "registry", "obligations must be self-registered via registry");
                saw_obligations = true;
            }
        }
        require(saw_deadline && saw_obligations, "both deadline and obligations must appear in reify --list-commands");
    }

    // 4b. `reify deadline --spec` deterministic JSON + repeated-run 0-bit identity
    const fs::path dl_spec_path = tmp_dir / "deadline_spec.json";
    {
        Json spec = Json::object();
        spec["target_decision_ns"] = static_cast<int64_t>(29000000);
        spec["confidence"]         = "proved";

        Json ch_screen = Json::object();
        ch_screen["port_id"]               = 1;
        ch_screen["channel_name"]          = "screen_draw";
        ch_screen["channel_kind"]          = "frame_draw";
        ch_screen["zone"]                  = "zone_b";
        ch_screen["explicit_deadlines_ns"] = Json::Array{Json(static_cast<int64_t>(40000000))};
        ch_screen["c_min_ns"]              = static_cast<int64_t>(1000000);
        ch_screen["c_max_ns"]              = static_cast<int64_t>(3000000);
        ch_screen["wcet_proved"]           = true;
        ch_screen["samples_a_hex"]         = Json::Array{Json("0x01020304")};
        ch_screen["samples_b_hex"]         = Json::Array{Json("0x0102ff04")};

        Json ch_audio = Json::object();
        ch_audio["port_id"]               = 2;
        ch_audio["channel_name"]          = "audio_ring";
        ch_audio["channel_kind"]          = "audio_pcm";
        ch_audio["zone"]                  = "zone_d";
        ch_audio["explicit_deadlines_ns"] = Json::Array{Json(static_cast<int64_t>(32000000))};
        ch_audio["c_min_ns"]              = static_cast<int64_t>(500000);
        ch_audio["c_max_ns"]              = static_cast<int64_t>(2000000);
        ch_audio["wcet_proved"]           = true;
        ch_audio["samples_a_hex"]         = Json::Array{Json("0x00000000")};
        ch_audio["samples_b_hex"]         = Json::Array{Json("0x3f800000")};

        spec["channels"] = Json::Array{std::move(ch_screen), std::move(ch_audio)};
        std::ofstream ofs(dl_spec_path, std::ios::binary | std::ios::trunc);
        ofs << spec.dump(2) << "\n";
    }

    const CmdResult dl1 = runCmd({reify_bin, "deadline", "--spec", dl_spec_path.string()});
    const CmdResult dl2 = runCmd({reify_bin, "deadline", "--spec", dl_spec_path.string()});
    require(dl1.rc == 0 && dl2.rc == 0, "reify deadline --spec failed:\n" + dl1.out);
    require(dl1.out == dl2.out, "reify deadline --spec must be 0-bit deterministic across runs");
    const Json dl_doc = Json::parse(dl1.out);
    require(dl_doc.at("protocol").asString() == "reify.deadline/1", "deadline protocol mismatch");
    require(dl_doc.at("value_scoring").asString() == "none", "deadline value_scoring must be none");
    require(dl_doc.at("l_safe_ns").asInt() == 30000000, "CLI deadline l_safe_ns mismatch");
    require(dl_doc.at("l_limit_ns").asInt() == 31500000, "CLI deadline l_limit_ns mismatch");
    require(dl_doc.at("dominant_bottleneck_safe").at("channel").asString() == "audio_ring",
            "CLI dominant bottleneck must be audio_ring");
    const std::string dl_sha = Sha256::hex(dl1.out);

    // 4c. `reify deadline --game` with `.aei3` tape + `--branch-tick`
    const fs::path tape_a_path = tmp_dir / "tape_a.aei3";
    {
        writeInputTapeV3(tape_a_path.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL, 0ULL, 1u, 1u, 10u, {}, {});
    }
    const CmdResult dl_plug = runCmd({
        reify_bin, "deadline", "--game", game_so,
        "--tape-a", tape_a_path.string(),
        "--branch-tick", "4", "--alt-action", "1", "--alt-v0", "42",
        "--ticks", "10"
    });
    require(dl_plug.rc == 0, "reify deadline --game failed:\n" + dl_plug.out);
    const Json dl_plug_doc = Json::parse(dl_plug.out);
    require(dl_plug_doc.at("has_divergence").asBool(), "CLI plugin deadline must detect divergence");
    const std::string dl_plug_sha = Sha256::hex(dl_plug.out);

    // 4d. `reify obligations --spec` deterministic JSON + repeated-run 0-bit identity
    const fs::path ob_spec_path = tmp_dir / "obligations_spec.json";
    {
        Json spec = Json::object();
        Json p_a = Json::object(); p_a["policy_id"] = "pol_a"; p_a["cost"] = 2;
        Json p_b = Json::object(); p_b["policy_id"] = "pol_b"; p_b["cost"] = 2;
        Json p_c = Json::object(); p_c["policy_id"] = "pol_c"; p_c["cost"] = 3;
        spec["policies"] = Json::Array{std::move(p_a), std::move(p_b), std::move(p_c)};

        auto makeTrace = [](const std::string& a, const std::string& b) {
            Json pt = Json::object();
            pt["applicable"] = true;
            Json ta = Json::object(); ta["public_view"] = Json::Array{Json(a)};
            Json tb = Json::object(); tb["public_view"] = Json::Array{Json(b)};
            pt["trace_a"] = std::move(ta);
            pt["trace_b"] = std::move(tb);
            return pt;
        };

        Json pair1 = Json::object();
        pair1["pair_id"] = "pair_bridge";
        Json ka1 = Json::object(); ka1["public_view"] = Json::Array{Json("same_door")};
        Json kb1 = Json::object(); kb1["public_view"] = Json::Array{Json("same_door")};
        pair1["keep_a"] = std::move(ka1);
        pair1["keep_b"] = std::move(kb1);
        Json npt1 = Json::object();
        npt1["pol_a"] = makeTrace("ally", "foe");
        npt1["pol_b"] = makeTrace("ally", "foe");
        npt1["pol_c"] = makeTrace("same", "same");
        pair1["new_policy_traces"] = std::move(npt1);

        Json pair2 = Json::object();
        pair2["pair_id"] = "pair_vault";
        Json ka2 = Json::object(); ka2["public_view"] = Json::Array{Json("same_vault")};
        Json kb2 = Json::object(); kb2["public_view"] = Json::Array{Json("same_vault")};
        pair2["keep_a"] = std::move(ka2);
        pair2["keep_b"] = std::move(kb2);
        Json npt2 = Json::object();
        npt2["pol_a"] = makeTrace("same", "same");
        npt2["pol_b"] = makeTrace("same", "same");
        npt2["pol_c"] = makeTrace("open", "locked");
        pair2["new_policy_traces"] = std::move(npt2);

        spec["pairs"] = Json::Array{std::move(pair1), std::move(pair2)};
        std::ofstream ofs(ob_spec_path, std::ios::binary | std::ios::trunc);
        ofs << spec.dump(2) << "\n";
    }

    const CmdResult ob1 = runCmd({reify_bin, "obligations", "--spec", ob_spec_path.string()});
    const CmdResult ob2 = runCmd({reify_bin, "obligations", "--spec", ob_spec_path.string()});
    require(ob1.rc == 0 && ob2.rc == 0, "reify obligations --spec failed:\n" + ob1.out);
    require(ob1.out == ob2.out, "reify obligations --spec must be 0-bit deterministic across runs");
    const Json ob_doc = Json::parse(ob1.out);
    require(ob_doc.at("protocol").asString() == "reify.obligations/1", "obligations protocol mismatch");
    require(ob_doc.at("value_scoring").asString() == "none", "obligations value_scoring must be none");
    require(ob_doc.at("matched_count").asInt() == 2, "obligations matched_count must be 2");
    const auto& sel = ob_doc.at("minimal_verification_set").at("selected_policy_ids").asArray();
    require(sel.size() == 2u && sel[0].asString() == "pol_a" && sel[1].asString() == "pol_c",
            "CLI greedy set-cover must pick [pol_a, pol_c] via lex tie-break");
    const std::string ob_sha = Sha256::hex(ob1.out);

    std::cout << "  PASS: CLI JSON sha256 deadline_spec=" << dl_sha
              << " deadline_plugin=" << dl_plug_sha
              << " obligations_spec=" << ob_sha << "\n";

    // 4e. Anti-spoofing regressions for `reify deadline` & `reify obligations`
    {
        // (i) CLI --state-cmax-ns override must NEVER emit feasible_guaranteed (guaranteed=false, feasible_unverified_wcet)
        const CmdResult dl_ov = runCmd({
            reify_bin, "deadline", "--game", game_so,
            "--tape-a", tape_a_path.string(),
            "--branch-tick", "4", "--alt-action", "1", "--alt-v0", "42",
            "--ticks", "10", "--target-decision-ns", "10000000", "--state-cmax-ns", "500000"
        });
        require(dl_ov.rc == 0, "reify deadline with --state-cmax-ns should exit 0:\n" + dl_ov.out);
        const Json dl_ov_doc = Json::parse(dl_ov.out);
        require(dl_ov_doc.at("target_verdict").asString() != "feasible_guaranteed",
                "Unverified CLI --state-cmax-ns override must NEVER output feasible_guaranteed");
        require(!dl_ov_doc.at("guaranteed").asBool() &&
                dl_ov_doc.at("l_safe_status").asString() != "guaranteed",
                "Unverified CLI --state-cmax-ns override must emit guaranteed=false");

        // (ii) Unsigned external --wcet-cert JSON must NEVER emit feasible_guaranteed
        const fs::path wcet_cert_path = tmp_dir / "unsigned_wcet_cert.json";
        {
            std::ofstream ofs(wcet_cert_path, std::ios::binary | std::ios::trunc);
            ofs << R"({"state_wcet_ns": 500000, "frame_wcet_ns": 1000000, "audio_wcet_ns": 500000})";
        }
        const CmdResult dl_cert = runCmd({
            reify_bin, "deadline", "--game", game_so,
            "--tape-a", tape_a_path.string(),
            "--branch-tick", "4", "--alt-action", "1", "--alt-v0", "42",
            "--ticks", "10", "--target-decision-ns", "10000000", "--wcet-cert", wcet_cert_path.string()
        });
        require(dl_cert.rc == 0, "reify deadline with --wcet-cert should exit 0:\n" + dl_cert.out);
        const Json dl_cert_doc = Json::parse(dl_cert.out);
        require(dl_cert_doc.at("target_verdict").asString() != "feasible_guaranteed" &&
                !dl_cert_doc.at("guaranteed").asBool() &&
                dl_cert_doc.at("l_safe_status").asString() != "guaranteed",
                "Unsigned --wcet-cert JSON must NEVER spoof feasible_guaranteed");

        // (iii) Negative c_min_ns / c_max_ns in deadline --spec must be rejected (rc != 0)
        const fs::path neg_dl_spec = tmp_dir / "neg_deadline_spec.json";
        {
            std::ofstream ofs(neg_dl_spec, std::ios::binary | std::ios::trunc);
            ofs << R"({
  "target_decision_ns": 10000000,
  "channels": [{
    "port_id": 1, "channel_name": "neg_ch", "channel_kind": "state_field", "zone": "zone_a",
    "explicit_deadlines_ns": [20000000],
    "c_min_ns": -100, "c_max_ns": 500, "wcet_proved": true,
    "samples_a_hex": ["0x01"], "samples_b_hex": ["0x02"]
  }]
})";
        }
        const CmdResult dl_neg = runCmd({reify_bin, "deadline", "--spec", neg_dl_spec.string()});
        require(dl_neg.rc != 0, "Negative c_min_ns in deadline --spec must fail closed (rc != 0)");

        // (iv) Invalid/corrupt .aei3 tape header in deadline --game must be rejected (rc != 0)
        const fs::path bad_tape = tmp_dir / "bad_header.aei3";
        {
            std::ofstream ofs(bad_tape, std::ios::binary | std::ios::trunc);
            ofs << "BAD_MAGIC_TAPE_BYTES";
        }
        const CmdResult dl_bad_tape = runCmd({
            reify_bin, "deadline", "--game", game_so,
            "--tape-a", bad_tape.string(),
            "--branch-tick", "4", "--alt-action", "1", "--ticks", "10"
        });
        require(dl_bad_tape.rc != 0, "Invalid .aei3 tape header must fail closed in deadline");

        // (v) Empty pairs in obligations --spec must fail closed (rc != 0)
        const fs::path empty_ob_spec = tmp_dir / "empty_obligations.json";
        {
            std::ofstream ofs(empty_ob_spec, std::ios::binary | std::ios::trunc);
            ofs << R"({"policies": [{"policy_id": "p0", "cost": 1}], "pairs": []})";
        }
        const CmdResult ob_empty = runCmd({reify_bin, "obligations", "--spec", empty_ob_spec.string()});
        require(ob_empty.rc != 0, "Empty pairs in obligations --spec must fail closed (rc != 0)");

        // (vi) Missing trace_b in obligations --spec must fail closed (rc != 0)
        const fs::path missing_tb_spec = tmp_dir / "missing_trace_b.json";
        {
            std::ofstream ofs(missing_tb_spec, std::ios::binary | std::ios::trunc);
            ofs << R"({
  "policies": [{"policy_id": "p0", "cost": 1}],
  "pairs": [{
    "pair_id": "missing_b",
    "keep_a": {"public_view": ["same"]},
    "keep_b": {"public_view": ["same"]},
    "new_policy_traces": {
      "p0": {"applicable": true, "trace_a": {"public_view": ["only_a"]}}
    }
  }]
})";
        }
        const CmdResult ob_mtb = runCmd({reify_bin, "obligations", "--spec", missing_tb_spec.string()});
        require(ob_mtb.rc != 0, "Missing trace_b in obligations --spec must fail closed (rc != 0)");

        // (vii) CLI `reify obligations --game` rejects foreign config_hash & data_pack_hash with exact error_code
        {
            const fs::path ha_ok   = tmp_dir / "ob_ha_ok.aei3";
            const fs::path hb_ok   = tmp_dir / "ob_hb_ok.aei3";
            const fs::path ha_bad  = tmp_dir / "ob_ha_bad_cfg.aei3";
            const fs::path pol_ok  = tmp_dir / "ob_pol_ok.aei3";
            const fs::path pol_bdp = tmp_dir / "ob_pol_bad_dp.aei3";

            AeInputEventV3 ev{};
            ev.tick       = 1ULL;
            ev.source     = 1u;
            ev.command_id = 10u;
            ev.action     = 1u;
            ev.v[0]       = 77;

            writeInputTapeV3(ha_ok.string(),   20261227ULL, 60u, "v3_full_contract", 0ULL,       0ULL,       1u, 1u, 4u, {},   {});
            writeInputTapeV3(hb_ok.string(),   20261227ULL, 60u, "v3_full_contract", 0ULL,       0ULL,       1u, 1u, 4u, {ev}, {});
            writeInputTapeV3(ha_bad.string(),  20261227ULL, 60u, "v3_full_contract", 0x1234ULL,  0ULL,       1u, 1u, 4u, {},   {});
            writeInputTapeV3(pol_ok.string(),  20261227ULL, 60u, "v3_full_contract", 0ULL,       0ULL,       1u, 1u, 2u, {},   {});
            writeInputTapeV3(pol_bdp.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL,       0x5678ULL,  1u, 1u, 2u, {},   {});

            const CmdResult ob_cfg_bad = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_bad.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_cfg_bad.rc == 2,
                    "CLI obligations must reject foreign config_hash tape with exit code 2, got " +
                        std::to_string(ob_cfg_bad.rc));
            const Json ob_cfg_doc = Json::parse(ob_cfg_bad.out);
            require(!ob_cfg_doc.at("ok").asBool() &&
                    ob_cfg_doc.at("error_code").asString() == "CONFIG_HASH_MISMATCH",
                    "CLI obligations foreign config_hash must emit CONFIG_HASH_MISMATCH");

            const CmdResult ob_dp_bad = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_ok.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_bdp.string(), "--horizon", "2"
            });
            require(ob_dp_bad.rc == 2,
                    "CLI obligations must reject foreign data_pack_hash tape with exit code 2, got " +
                        std::to_string(ob_dp_bad.rc));
            const Json ob_dp_doc = Json::parse(ob_dp_bad.out);
            require(!ob_dp_doc.at("ok").asBool() &&
                    ob_dp_doc.at("error_code").asString() == "DATAPACK_HASH_MISMATCH",
                    "CLI obligations foreign data_pack_hash must emit DATAPACK_HASH_MISMATCH");

            // Non-zero base tick (_pad0 != 0) resumed tail tape must reject with exit code 2
            const fs::path ha_resumed = tmp_dir / "ob_ha_resumed.aei3";
            {
                std::ifstream ifs(ha_ok, std::ios::binary);
                std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                require(raw.size() >= sizeof(AeInputTapeHeaderV3), "ha_ok tape too short");
                AeInputTapeHeaderV3 hdr{};
                std::memcpy(&hdr, raw.data(), sizeof(hdr));
                hdr._pad0 = 4u;
                std::memcpy(raw.data(), &hdr, sizeof(hdr));
                std::ofstream ofs(ha_resumed, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            }
            const CmdResult ob_base_bad = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_resumed.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_base_bad.rc == 2,
                    "CLI obligations must reject non-zero base tick tape with exit code 2, got " +
                        std::to_string(ob_base_bad.rc));
            const Json ob_base_doc = Json::parse(ob_base_bad.out);
            require(!ob_base_doc.at("ok").asBool() &&
                    ob_base_doc.at("error_code").asString() == "NONZERO_BASE_TICK_UNSUPPORTED",
                    "CLI obligations non-zero base tick must emit NONZERO_BASE_TICK_UNSUPPORTED");

            // Obligation verdict failure (LEAK_DETECTED) must still exit with code 1
            const fs::path leak_spec = tmp_dir / "ob_leak_spec.json";
            {
                std::ofstream ofs(leak_spec, std::ios::binary | std::ios::trunc);
                ofs << R"({
  "policies": [{"policy_id": "p0", "cost": 1}],
  "pairs": [{
    "pair_id": "leak_pair",
    "keep_a": {"public_view": ["door_closed", "hud_badge_0"]},
    "keep_b": {"public_view": ["door_closed", "hud_badge_1"]},
    "new_policy_traces": {
      "p0": {"applicable": true, "trace_a": {"public_view": ["a"]}, "trace_b": {"public_view": ["b"]}}
    }
  }]
})";
            }
            const CmdResult ob_leak = runCmd({reify_bin, "obligations", "--spec", leak_spec.string()});
            require(ob_leak.rc == 1,
                    "CLI obligations LEAK_DETECTED verdict failure must exit 1, got " + std::to_string(ob_leak.rc));
            const Json ob_leak_doc = Json::parse(ob_leak.out);
            require(!ob_leak_doc.at("ok").asBool() &&
                    ob_leak_doc.at("error_code").asString() == "LEAK_DETECTED",
                    "CLI obligations leak spec must emit LEAK_DETECTED");

            // (viii) Unpinned tape (config_hash=0) paired with non-empty --config must exit 2 CONFIG_HASH_MISMATCH
            const fs::path nonEmptyCfg = tmp_dir / "nonempty.cfg";
            {
                std::ofstream ofs(nonEmptyCfg, std::ios::binary | std::ios::trunc);
                ofs << "cfg=1";
            }
            const CmdResult ob_unpin_cfg = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--config", nonEmptyCfg.string(),
                "--history-a", ha_ok.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_unpin_cfg.rc == 2,
                    "CLI obligations unpinned tape + non-empty --config must exit 2, got " +
                        std::to_string(ob_unpin_cfg.rc));
            require(Json::parse(ob_unpin_cfg.out).at("error_code").asString() == "CONFIG_HASH_MISMATCH",
                    "Expected CONFIG_HASH_MISMATCH for unpinned tape with non-empty --config");

            // (ix) Ordinary event at ev.tick == header.tick_count must exit 2 TAPE_DAMAGED
            const fs::path ha_oob = tmp_dir / "ob_ha_oob.aei3";
            {
                AeInputEventV3 oob{};
                oob.tick       = 4ULL; // == tick_count (4)
                oob.source     = 1u;
                oob.command_id = 99u;
                oob.action     = 1u;
                oob.v[0]       = 1;
                writeInputTapeV3(ha_oob.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL, 0ULL, 1u, 1u, 4u, {oob}, {});
            }
            const CmdResult ob_oob = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_oob.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_oob.rc == 2 &&
                        Json::parse(ob_oob.out).at("error_code").asString() == "TAPE_DAMAGED",
                    "CLI obligations event at ev.tick == tick_count must exit 2 TAPE_DAMAGED: " + ob_oob.out);

            // (x) Invalid host speed event (speed_den == 0) propagates CLOCK_INVALID (exit 2), not UNREACHABLE_SAVE_PAIR
            const fs::path ha_bad_spd = tmp_dir / "ob_ha_bad_spd.aei3";
            {
                AeInputEventV3 badSpd{};
                badSpd.tick   = 1ULL;
                badSpd.source = ae::core::kTapeSourceHostControl;
                badSpd.action = ae::core::kTapeHostActionSpeed;
                badSpd.v[0]   = 1;
                badSpd.v[1]   = 0; // invalid speed_den
                writeInputTapeV3(ha_bad_spd.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL, 0ULL, 1u, 1u, 4u, {badSpd}, {});
            }
            const CmdResult ob_bad_spd = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_bad_spd.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_bad_spd.rc == 2 &&
                        Json::parse(ob_bad_spd.out).at("error_code").asString() == "CLOCK_INVALID",
                    "CLI obligations invalid speed event must exit 2 CLOCK_INVALID: " + ob_bad_spd.out);

            // (xi) Post-finish input in history tape must exit 2 INPUT_AFTER_FINISH
            const fs::path ha_post_fin = tmp_dir / "ob_ha_post_fin.aei3";
            {
                AeInputEventV3 finEv{};
                finEv.tick       = 1ULL;
                finEv.source     = 1u;
                finEv.command_id = 1u;
                finEv.action     = 4u; // finishes game_v3_full
                finEv.v[0]       = 1;
                AeInputEventV3 lateEv{};
                lateEv.tick       = 2ULL;
                lateEv.source     = 1u;
                lateEv.command_id = 2u;
                lateEv.action     = 1u;
                lateEv.v[0]       = 1;
                writeInputTapeV3(ha_post_fin.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL, 0ULL, 1u, 1u, 4u, {finEv, lateEv}, {});
            }
            const CmdResult ob_post_fin = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_post_fin.string(), "--history-b", hb_ok.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_post_fin.rc == 2 &&
                        Json::parse(ob_post_fin.out).at("error_code").asString() == "INPUT_AFTER_FINISH",
                    "CLI obligations post-finish input must exit 2 INPUT_AFTER_FINISH: " + ob_post_fin.out);

            // (xii) Paused command (kTapeFlagWhilePaused) at 0/1 speed is applied before halting
            const fs::path ha_paused = tmp_dir / "ob_ha_paused.aei3";
            const fs::path hb_paused = tmp_dir / "ob_hb_paused.aei3";
            {
                AeInputEventV3 pev{};
                pev.tick       = 0ULL;
                pev.source     = 1u;
                pev.command_id = 11u;
                pev.action     = 1u;
                pev.v[0]       = 55;
                pev.flags      = ae::core::kTapeFlagWhilePaused;
                writeInputTapeV3(ha_paused.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL, 0ULL, 0u, 1u, 1u, {},    {});
                writeInputTapeV3(hb_paused.string(), 20261227ULL, 60u, "v3_full_contract", 0ULL, 0ULL, 0u, 1u, 1u, {pev}, {});
            }
            const CmdResult ob_paused = runCmd({
                reify_bin, "obligations", "--game", game_so,
                "--history-a", ha_paused.string(), "--history-b", hb_paused.string(),
                "--policy-tape", pol_ok.string(), "--horizon", "2"
            });
            require(ob_paused.rc == 0 || ob_paused.rc == 1,
                    "CLI obligations paused 0/1 command must execute cleanly (rc 0 or 1, never operational error 2): " +
                        ob_paused.out);
            const Json jPaused = Json::parse(ob_paused.out);
            require(jPaused.has("pair_id") || jPaused.has("ok"),
                    "CLI obligations paused 0/1 command must emit structured report");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: ae_v02_cut_deadline_obligations_test <reify> <game_v3_full.so> <repo_root> [c_compiler] [cxx_compiler]\n";
        return 2;
    }
    const std::string reify_bin    = argv[1];
    const std::string game_so      = argv[2];
    const fs::path    repo_root    = argv[3];
    const std::string c_compiler   = (argc >= 5) ? argv[4] : "";

    const fs::path tmp_dir = fs::temp_directory_path() /
                             ("ae_v02_cut_deadline_test_" + std::to_string(static_cast<uint64_t>(::getpid())));
    fs::create_directories(tmp_dir);

    testCutDescV1(repo_root, c_compiler, tmp_dir);
    testDeadlineAnalyzer(game_so);
    testObligationsVerifier(game_so);
    testOverlappingPublicSecretPrecedence(reify_bin, repo_root, c_compiler, tmp_dir);
    testCliEndToEnd(reify_bin, game_so, tmp_dir);

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    std::cout << "[PASS] ae_v02_cut_deadline_obligations_test: ALL 4 EXIT-GATE SUITES PASSED.\n";
    return 0;
}
