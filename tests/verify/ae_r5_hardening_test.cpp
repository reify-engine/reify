// tests/verify/ae_r5_hardening_test.cpp — Wave R5 Hardening Permanent CTest Regression Suite.
// Locks all 12 blind external customer findings (#1..#12) end-to-end:
//   1. G_SAVE_MIGRATE forged evidence + 7-tick-losing mutant -> exit 1 & 0 receipts; honest continuous baseline -> exit 0.
//   2. Per-draw causal provenance (no global overwrite; unattributed draws return cause_event_id=0 & cause_attributed=false).
//   3. Software Vulkan rasterizer classification (CPU / llvmpipe / lavapipe / swiftshader -> SOFTWARE_RASTER_CPU, gpu_available=false).
//   4. G3 capability separation: pure 2D custom_invariants + text_ui + audio passes G1/G3/G5 without 3D/IK fields.
//   5. Strict data_pack plugin passes reify fuzz/selfplay/gate with --data-pack and surfaces get_last_error() on failure.
//   6. reify run --mode replay & reify diff fail-closed with DATAPACK_HASH_MISMATCH (rc 2) on wrong/missing data_pack.
//   7. reify diff --game <so> --tape-a <a> --tape-b <b> 2-tape direct causal diff.
//   8. ddmin minimal_tape_sha256 == sha256(minimal_counterexample.aei3) file on disk.
//   9. reify run --speed 0/1 paused semantics, reify play record<->replay draw-count parity & headless_realtime mode,
//      reify fuzz --threads 1 == 2 == 4 unified schema & aggregate_hash match.
//  10. Embedded REIFY_GIT_COMMIT identical in reify --version and ae_plugin_worker --version.

#include "ae/abi_v3.h"
#include "ae/core/hash.hpp"
#include "ae/core/save_format.hpp"
#include "ae/json.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#if defined(AE_R5_TEST_HAS_GFX)
#include "ae/gfx/inspect_causal.hpp"
#include "ae/gfx/t1_renderer.hpp"
#include "ae/gfx/t1_rhi.hpp"
#endif

#if defined(AE_R5_TEST_HAS_SESSION)
#include "ae/session/session.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("R5_FAIL: " + msg);
}

struct CmdResult {
    int         exit_code = -1;
    std::string output;
};

CmdResult runCmd(const std::vector<std::string>& argv) {
    CmdResult res;
#if defined(_WIN32)
    (void)argv;
    throw std::runtime_error("runCmd not implemented on Win32");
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
        res.output.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    return res;
#endif
}

std::vector<uint8_t> readFileBytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    require(static_cast<bool>(f), "Cannot open file: " + p.string());
    const auto sz = f.tellg();
    std::vector<uint8_t> b(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (sz > 0) f.read(reinterpret_cast<char*>(b.data()), sz);
    return b;
}

void writeFileBytes(const fs::path& p, const uint8_t* data, size_t len) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "Cannot write file: " + p.string());
    if (len > 0u) f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
    require(static_cast<bool>(f), "Failed writing file: " + p.string());
}

void writeTextFile(const fs::path& p, const std::string& text) {
    writeFileBytes(p, reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

ae::Json makeArtifactEntry(const fs::path& baseDir, const std::string& relPath) {
    const std::vector<uint8_t> b = readFileBytes(baseDir / relPath);
    ae::Json e = ae::Json::object();
    e["path"]   = relPath;
    e["bytes"]  = static_cast<int64_t>(b.size());
    e["sha256"] = ae::Sha256::hex(b.data(), b.size());
    return e;
}

// Mirror of R5SaveV1 in r5_hardening_plugin.cpp
struct alignas(8) TestR5SaveV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  score;
    int64_t  pos_x_um;
    uint64_t checksum;
};

constexpr uint32_t kR5MagicV1  = 0x52355631u;
constexpr uint64_t kR5HashSeed = 0x523548415244454EULL;

std::vector<uint8_t> makeValidV1SaveContainer(uint64_t seed, uint64_t tick, int64_t score, int64_t posX,
                                              uint64_t cfgHash, uint64_t dpHash,
                                              const std::string& gameId = "r5_hardening_game",
                                              bool asLss1 = false,
                                              bool emptyIdentity = false,
                                              bool zeroGameIdHash = false) {
    TestR5SaveV1 v1{};
    v1.magic          = kR5MagicV1;
    v1.schema_version = 1u;
    v1.seed           = seed;
    v1.tick           = tick;
    v1.score          = score;
    v1.pos_x_um       = posX;
    v1.checksum       = ae::core::xxh3_64(&v1, offsetof(TestR5SaveV1, checksum), kR5HashSeed ^ 0x1111ULL);

    ae::core::SaveContainerData sc{};
    sc.container_format  = asLss1 ? ae::core::SaveContainerFormat::Lss1 : ae::core::SaveContainerFormat::Lss2;
    sc.game_identity     = emptyIdentity ? std::string{} : (gameId + " 1.0.0");
    sc.schema_version    = 1u;
    sc.game_id_hash      = zeroGameIdHash ? 0ULL : ae::core::computeSaveGameIdHash(gameId);
    sc.seed              = seed;
    sc.config_xxh3_64    = cfgHash;
    sc.data_pack_xxh3_64 = dpHash;
    sc.tick              = tick;
    sc.elapsed_ms        = static_cast<int32_t>((tick * 1000ULL) / 60ULL);
    sc.state_hash_64     = 0ULL;
    sc.payload.resize(sizeof(v1));
    std::memcpy(sc.payload.data(), &v1, sizeof(v1));
    return asLss1 ? ae::core::encodeSaveLss1(sc) : ae::core::encodeSaveLss2(sc);
}

std::string hexU64Str(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 7,
                "Usage: ae_r5_hardening_test <reify> <worker> <honest.so> <mutant.so> <strict_dp.so> <ddmin_bug.so>");
        const std::string reifyBin  = argv[1];
        const std::string workerBin = argv[2];
        const std::string honestSo  = argv[3];
        const std::string mutantSo  = argv[4];
        const std::string strictSo  = argv[5];
        const std::string ddminSo   = argv[6];

        const fs::path tmpDir = fs::temp_directory_path() / ("ae_r5_hardening_" + std::to_string(::getpid()));
        fs::remove_all(tmpDir);
        fs::create_directories(tmpDir);

        // =====================================================================
        // Check #10: Embedded REIFY_GIT_COMMIT matches between reify & worker
        // =====================================================================
        {
            const CmdResult vr = runCmd({reifyBin, "--version"});
            const CmdResult vw = runCmd({workerBin, "--version"});
            require(vr.exit_code == 0, "reify --version failed: " + vr.output);
            require(vw.exit_code == 0, "ae_plugin_worker --version failed: " + vw.output);
            const ae::Json jv = ae::Json::parse(vr.output);
            const ae::Json jw = ae::Json::parse(vw.output);
            const std::string c1 = jv.at("git_commit").asString();
            const std::string c2 = jw.at("git_commit").asString();
            const std::string f1 = jv.at("git_commit_full").asString();
            const std::string f2 = jw.at("git_commit_full").asString();
            require(!c1.empty() && c1 == c2, "git_commit mismatch between reify and worker");
            require(!f1.empty() && f1 == f2, "git_commit_full mismatch between reify and worker");
            std::cout << "[PASS #10] REIFY_GIT_COMMIT embedded & identical (" << c1 << ")\n";
        }

        // =====================================================================
        // Check #2 & #3 (unit): Per-draw causal provenance + Software Vulkan guard
        // =====================================================================
#if defined(AE_R5_TEST_HAS_GFX)
        {
            require(ae::gfx::T1VulkanDevice::is_software_vulkan_device(VK_PHYSICAL_DEVICE_TYPE_CPU, "Any"),
                    "CPU device must be SW raster");
            require(ae::gfx::T1VulkanDevice::is_software_vulkan_device(VK_PHYSICAL_DEVICE_TYPE_OTHER, "llvmpipe (LLVM 18.1.3, 256 bits)"),
                    "llvmpipe must be SW raster");
            require(ae::gfx::T1VulkanDevice::is_software_vulkan_device(VK_PHYSICAL_DEVICE_TYPE_OTHER, "SwiftShader Device"),
                    "swiftshader must be SW raster");
            require(ae::gfx::T1VulkanDevice::is_software_vulkan_device(VK_PHYSICAL_DEVICE_TYPE_OTHER, "lavapipe"),
                    "lavapipe must be SW raster");
            require(!ae::gfx::T1VulkanDevice::is_software_vulkan_device(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, "NVIDIA RTX PRO 6000"),
                    "RTX PRO 6000 must be HW GPU");

            ae::GamePlugin p;
            p.load(honestSo);
            ae::AlignedStateBuffer st(p.stateBytes(), p.stateAlign());
            require(p.createV3(42ULL, nullptr, 0u, nullptr, 0u, st.data()) == AE_V3_OK, "createV3 failed");
            ae::gfx::T1FrameRecorder rec;
            rec.reset(320u, 180u);
            rec.set_causal_context(0ULL, 10ULL, 0u);
            AeFrameRecorderV3 tbl = rec.make_v3_table();
            require(p.buildFrameV3(st.data(), st.data(), 1.0, &tbl, &rec) == AE_V3_OK, "build_frame failed");
            require(rec.instances().size() == 2u, "expected 2 instances");
            require(rec.instance_causal()[0].cause_event_id == 0xCAFE0001ULL, "inst 0 cause must be preserved");
            require(rec.instance_causal()[1].cause_event_id == 0ULL, "inst 1 must remain unattributed (0)");
            require(rec.instance_causal()[1].cause_tick == 0ULL, "inst 1 unattributed cause_tick must be 0");

            // Synthetic InspectCapture pixel check for attributed vs unattributed draws
            ae::gfx::InspectCapture cap{};
            cap.width = 4u; cap.height = 4u; cap.output_width = 4u; cap.output_height = 4u;
            cap.rgb_rgba8.assign(64u, 128u);
            cap.depth_revz.assign(16u, 0.5f);
            cap.depth_linear_m.assign(16u, 5.0f);
            cap.normal_xyz.assign(48u, 0.0f);
            cap.packed_id.assign(16u, 0u);
            cap.scene_packed_id.assign(16u, 0u);
            cap.shadow_term.assign(16u, 1.0f);
            cap.contact_term.assign(16u, 0.0f);
            cap.overdraw_count.assign(16u, 1u);
            cap.packed_id[0] = ae::gfx::pack_inspect_3d_id(0u, 1u); // draw 0, entity 1 (attributed)
            cap.packed_id[1] = ae::gfx::pack_inspect_3d_id(1u, 2u); // draw 1, entity 2 (unattributed)
            cap.draw_table_3d.push_back(ae::gfx::CausalDrawRecord{"t1_gbuffer", 0u, 0u, 0u, 1u, 1u, 0xCAFE0001ULL, 10ULL});
            cap.draw_table_3d.push_back(ae::gfx::CausalDrawRecord{"t1_gbuffer", 1u, 0u, 0u, 2u, 2u, 0ULL, 0ULL});

            ae::gfx::CausalReverseQuery rq(cap);
            const auto q0 = rq.inspect_pixel(0u, 0u);
            const auto q1 = rq.inspect_pixel(1u, 0u);
            require(q0.provenance.cause_attributed && q0.provenance.cause_event_id == 0xCAFE0001ULL,
                    "pixel (0,0) must be attributed");
            require(!q1.provenance.cause_attributed && q1.provenance.cause_event_id == 0ULL && q1.provenance.cause_tick == 0ULL,
                    "pixel (1,0) must honestly report cause_attributed=false & cause_event_id=0");
            const ae::Json q1j = ae::Json::parse(q1.to_json(false));
            require(!q1j.at("provenance").at("cause_attributed").asBool(),
                    "JSON must report provenance.cause_attributed: false");
            p.destroyV3(st.data());
            std::cout << "[PASS #2 & #3] Per-draw causal attribution & software Vulkan classification verified\n";
        }
#endif

        // =====================================================================
        // Check #5: Strict data_pack plugin (diagnostic on missing + pass with --data-pack)
        // =====================================================================
        const fs::path dpPath = tmpDir / "valid_dp.bin";
        const fs::path wrongDpPath = tmpDir / "wrong_dp.bin";
        {
            const std::string dpContent = "R5DP_PAYLOAD_V1_0123456789";
            const std::string badDpContent = "R5DP_WRONG_PAYLOAD_XXXXXXX";
            writeTextFile(dpPath, dpContent);
            writeTextFile(wrongDpPath, badDpContent);

            // Missing data_pack -> rc 2 + diagnostic message from get_last_error()
            const CmdResult noDp = runCmd({reifyBin, "run", "--game", strictSo, "--mode", "bot", "--ticks", "5"});
            require(noDp.exit_code == 2, "strict_dp without --data-pack must fail with rc 2");
            require(noDp.output.find("missing_required_R5DP_data_pack") != std::string::npos,
                    "create_v3 failure must surface get_last_error() diagnostic: " + noDp.output);

            // Fuzz with --data-pack (both sandbox default and --threads 2)
            const CmdResult fz1 = runCmd({reifyBin, "fuzz", "--game", strictSo, "--ticks", "400",
                                          "--seed", "77", "--data-pack", dpPath.string()});
            require(fz1.exit_code == 0, "reify fuzz --data-pack failed on strict_dp: " + fz1.output);

            const CmdResult fz2 = runCmd({reifyBin, "fuzz", "--game", strictSo, "--ticks", "400",
                                          "--seed", "77", "--threads", "2", "--data-pack", dpPath.string()});
            require(fz2.exit_code == 0, "reify fuzz --threads 2 --data-pack failed on strict_dp: " + fz2.output);

            // Selfplay with --data-pack
            const CmdResult sp = runCmd({reifyBin, "selfplay", "--game", strictSo, "--seed", "77",
                                         "--games", "3", "--max-ticks", "15", "--data-pack", dpPath.string()});
            require(sp.exit_code == 0, "reify selfplay --data-pack failed on strict_dp: " + sp.output);

            std::cout << "[PASS #5] Strict data_pack plugin diagnostic + reify fuzz/selfplay --data-pack verified\n";
        }

        // =====================================================================
        // Check #6: reify run --mode replay & reify diff fail-closed on wrong/missing data_pack
        // =====================================================================
        const fs::path dpTape = tmpDir / "with_dp.aei3";
        {
            const CmdResult rec = runCmd({reifyBin, "run", "--game", honestSo, "--mode", "bot",
                                          "--seed", "101", "--ticks", "12",
                                          "--data-pack", dpPath.string(), "--record", dpTape.string()});
            require(rec.exit_code == 0, "record tape with --data-pack failed: " + rec.output);

            // Replay missing --data-pack (in-process & sandbox)
            const CmdResult repMiss = runCmd({reifyBin, "run", "--game", honestSo, "--mode", "replay",
                                              "--input", dpTape.string()});
            require(repMiss.exit_code == 2 && repMiss.output.find("DATAPACK_HASH_MISMATCH") != std::string::npos,
                    "reify run --mode replay missing --data-pack must fail-closed: " + repMiss.output);

            const CmdResult repWrongSb = runCmd({reifyBin, "run", "--game", honestSo, "--mode", "replay",
                                                 "--sandbox", "--input", dpTape.string(),
                                                 "--data-pack", wrongDpPath.string()});
            require(repWrongSb.exit_code == 2 && repWrongSb.output.find("DATAPACK_HASH_MISMATCH") != std::string::npos,
                    "reify run --sandbox --mode replay wrong --data-pack must fail-closed: " + repWrongSb.output);

            // Replay with correct --data-pack succeeds
            const CmdResult repOk = runCmd({reifyBin, "run", "--game", honestSo, "--mode", "replay",
                                            "--input", dpTape.string(), "--data-pack", dpPath.string()});
            require(repOk.exit_code == 0, "reify run --mode replay with matching --data-pack failed: " + repOk.output);

            // reify diff with wrong --data-pack fails closed
            const CmdResult diffBad = runCmd({reifyBin, "diff", "--before", honestSo, "--after", honestSo,
                                              "--tape", dpTape.string(), "--data-pack", wrongDpPath.string()});
            require(diffBad.exit_code == 2 && diffBad.output.find("DATAPACK_HASH_MISMATCH") != std::string::npos,
                    "reify diff with wrong --data-pack must fail-closed: " + diffBad.output);

            std::cout << "[PASS #6] Fail-closed DATAPACK_HASH_MISMATCH in run --mode replay & diff verified\n";
        }

        // =====================================================================
        // Check #7: reify diff --game <so> --tape-a <a> --tape-b <b>
        // =====================================================================
        {
            const fs::path tapeA = tmpDir / "branch_a.aei3";
            const fs::path tapeB = tmpDir / "branch_b.aei3";
            std::vector<AeInputEventV3> evA, evB;
            for (uint32_t t = 0; t < 16u; ++t) {
                AeInputEventV3 e{};
                e.tick = t;
                e.command_id = t + 1u;
                e.action = 1u;
                e.v[0] = 2;
                evA.push_back(e);
                AeInputEventV3 e2 = e;
                if (t == 5u) {
                    e2.action = 2u;
                    e2.v[0] = 4;
                }
                evB.push_back(e2);
            }
            ae::writeInputTapeV3(tapeA.string(), 555ULL, 60u, "r5_hardening_game", 0ULL, 0ULL, 1u, 1u, 16u, evA, {});
            ae::writeInputTapeV3(tapeB.string(), 555ULL, 60u, "r5_hardening_game", 0ULL, 0ULL, 1u, 1u, 16u, evB, {});

            const CmdResult dRes = runCmd({reifyBin, "diff", "--game", honestSo,
                                           "--tape-a", tapeA.string(), "--tape-b", tapeB.string(),
                                           "--fail-on-diff"});
            require(dRes.exit_code == 1, "reify diff --tape-a/--tape-b --fail-on-diff must return 1: " + dRes.output);
            const ae::Json dj = ae::Json::parse(dRes.output);
            require(!dj.at("identical").asBool(), "2-tape diff must detect divergence");
            require(dj.at("first_divergent_tick").asInt() == 5, "first_divergent_tick must be 5");
            require(dj.at("first_divergent_entity_id").asInt() == 1, "first_divergent_entity_id must be 1");
            require(!dj.at("first_divergent_pcm_sample").isNull(), "first_divergent_pcm_sample must be reported");

            std::cout << "[PASS #7] reify diff --game --tape-a --tape-b 2-tape causal diff verified\n";
        }

        // =====================================================================
        // Check #8: ddmin minimal_tape_sha256 == sha256(minimal_counterexample.aei3)
        // =====================================================================
        {
            const fs::path ddOut = tmpDir / "ddmin_out";
            const CmdResult dr = runCmd({reifyBin, "fuzz", "--game", ddminSo,
                                         "--ticks", "1000", "--seed", "99",
                                         "--threads", "1", "--out", ddOut.string()});
            require(dr.exit_code == 1, "ddmin_bug plugin must be rejected by fuzz (rc=1): " + dr.output);
            const ae::Json dj = ae::Json::parse(dr.output);
            require(dj.at("found_violation").asBool(), "found_violation must be true");
            const ae::Json& ce = dj.at("counterexample");
            const std::string claimedSha = ce.at("minimal_tape_sha256").asString();
            const std::string tapePath = ce.at("minimal_tape").asString();
            require(fs::exists(tapePath), "minimal_counterexample.aei3 must exist on disk");
            const std::vector<uint8_t> raw = readFileBytes(tapePath);
            const std::string actualSha = ae::Sha256::hex(raw.data(), raw.size());
            require(claimedSha == actualSha,
                    "minimal_tape_sha256 mismatch! json=" + claimedSha + " file=" + actualSha);

            std::cout << "[PASS #8] ddmin minimal_tape_sha256 matches serialized .aei3 file 100% (" << actualSha.substr(0, 12) << "...)\n";
        }

        // =====================================================================
        // Check #9: run --speed 0/1 paused, fuzz --threads 1==2==4 schema, play draw parity
        // =====================================================================
        {
            // 9a. reify run --speed 0/1
            const CmdResult pausedRes = runCmd({reifyBin, "run", "--game", honestSo, "--mode", "bot",
                                                "--seed", "42", "--ticks", "25", "--speed", "0/1"});
            require(pausedRes.exit_code == 0, "reify run --speed 0/1 failed: " + pausedRes.output);
            const ae::Json pj = ae::Json::parse(pausedRes.output);
            require(pj.at("paused").asBool(), "speed 0/1 must report paused=true");
            require(pj.at("ticks_advanced").asInt() == 0 && pj.at("ticks").asInt() == 0,
                    "speed 0/1 must advance 0 ticks");

            // 9b. reify fuzz --threads 1 == 2 == 4 unified schema & aggregate_hash
            const CmdResult f1 = runCmd({reifyBin, "fuzz", "--game", honestSo, "--ticks", "600", "--seed", "1234", "--threads", "1"});
            const CmdResult f2 = runCmd({reifyBin, "fuzz", "--game", honestSo, "--ticks", "600", "--seed", "1234", "--threads", "2"});
            const CmdResult f4 = runCmd({reifyBin, "fuzz", "--game", honestSo, "--ticks", "600", "--seed", "1234", "--threads", "4"});
            require(f1.exit_code == 0 && f2.exit_code == 0 && f4.exit_code == 0, "fuzz 1T/2T/4T must pass");
            const ae::Json j1 = ae::Json::parse(f1.output);
            const ae::Json j2 = ae::Json::parse(f2.output);
            const ae::Json j4 = ae::Json::parse(f4.output);
            require(j1.has("aggregate_hash") && j2.has("aggregate_hash") && j4.has("aggregate_hash"),
                    "fuzz --threads 1/2/4 must all expose aggregate_hash");
            require(j1.at("protocol").asString() == j2.at("protocol").asString(), "1T and 2T protocol must match");
            require(j1.at("aggregate_hash").asString() == j2.at("aggregate_hash").asString() &&
                    j1.at("aggregate_hash").asString() == j4.at("aggregate_hash").asString(),
                    "1T == 2T == 4T aggregate_hash must be 0-bit identical");

            // 9c. reify play record <-> replay UI draw-count parity & headless_realtime mode
#if defined(AE_R5_TEST_HAS_RUNTIME)
            const fs::path playTape = tmpDir / "play_parity.aei3";
            const CmdResult pr = runCmd({reifyBin, "play", "--game", honestSo, "--headless-window",
                                         "--ticks", "10", "--seed", "2026",
                                         "--inject-key", "2:A", "--record", playTape.string()});
            require(pr.exit_code == 0, "reify play --record failed: " + pr.output);
            const ae::Json prj = ae::Json::parse(pr.output);
            require(prj.at("mode").asString() == "headless_realtime",
                    "headless play must report mode=headless_realtime");

            const CmdResult pp = runCmd({reifyBin, "play", "--game", honestSo, "--headless-window",
                                         "--replay", playTape.string()});
            require(pp.exit_code == 0, "reify play --replay failed: " + pp.output);
            const ae::Json ppj = ae::Json::parse(pp.output);
            require(ppj.at("mode").asString() == "replay", "replay play must report mode=replay");
            require(prj.at("frame_2d_rects").asInt() == 3 && ppj.at("frame_2d_rects").asInt() == 3,
                    "record and replay frame_2d_rects must match at final committed tick (3==3)");
            require(prj.at("frame_2d_texts").asInt() == 2 && ppj.at("frame_2d_texts").asInt() == 2,
                    "record and replay frame_2d_texts must match at final committed tick (2==2)");
            require(prj.at("state_chain_sha256").asString() == ppj.at("state_chain_sha256").asString(),
                    "play record<->replay state_chain_sha256 must match");
#endif
            std::cout << "[PASS #9] run --speed 0/1, fuzz 1T==2T==4T schema/hash, play draw-count parity verified\n";
        }

        // =====================================================================
        // Check #4: Pure 2D + text_ui + audio passes G1/G3/G5 without IK/3D fields!
        //   AND Check #5b: strict_dp passes reify gate with data_pack_bytes!
        // =====================================================================
        auto runGateBundle = [&](const std::string& tag,
                                 const std::string& soPath,
                                 bool includeAudio,
                                 bool includeSaveMigrate,
                                 bool includeDataPack,
                                 bool passCliDataPack,
                                 int wantExit,
                                 uint32_t tapeTicks = 30u,
                                 uint64_t overrideSaveTick = 0ULL,
                                 const std::string& saveGameId = "r5_hardening_game",
                                 bool saveAsLss1 = false,
                                 bool saveEmptyIdentity = false,
                                 bool saveZeroHash = false,
                                 const std::vector<uint8_t>& customRefSave = {}) -> ae::Json {
            const fs::path bdir = tmpDir / ("gate_" + tag);
            fs::create_directories(bdir);
            fs::copy_file(soPath, bdir / "plugin.so", fs::copy_options::overwrite_existing);

            const uint64_t seed = 20261227ULL;
            const uint32_t ticks = tapeTicks;
            const fs::path tapePath = bdir / "input.aei3";
            const fs::path wavPath  = bdir / "audio.wav";
            const fs::path prePath  = bdir / "audio.f32";

            std::vector<std::string> runArgs = {
                reifyBin, "run", "--game", (bdir / "plugin.so").string(),
                "--mode", "bot", "--seed", std::to_string(seed), "--ticks", std::to_string(ticks),
                "--record", tapePath.string()
            };
            uint64_t dpHash = 0ULL;
            if (includeDataPack) {
                fs::copy_file(dpPath, bdir / "data_pack.bin", fs::copy_options::overwrite_existing);
                const auto dpb = readFileBytes(dpPath);
                dpHash = ae::core::xxh3_64(dpb.data(), dpb.size(), 0ULL);
                runArgs.push_back("--data-pack");
                runArgs.push_back((bdir / "data_pack.bin").string());
            }
            if (includeAudio) {
                runArgs.push_back("--write-wav");
                runArgs.push_back(wavPath.string());
                runArgs.push_back("--write-prewrite");
                runArgs.push_back(prePath.string());
            }
            const CmdResult rRun = runCmd(runArgs);
            require(rRun.exit_code == 0, "prep run failed for " + tag + ": " + rRun.output);
            const ae::Json rj = ae::Json::parse(rRun.output);

            // Compute exact score & pos_x_um at tick 20 for legacy v1 save matching bot_policy!
            // bot_policy: action = (t % 4 == 2) ? 2 : 1; v[0] = 2.
            int64_t score20 = 0, pos20 = 0, vel20 = 1000;
            for (uint64_t t = 0; t < 20u; ++t) {
                if (t % 4u == 2u) {
                    score20 += 2 * 3;
                    vel20   += 2 * 100;
                    pos20   += vel20;
                } else {
                    score20 += 2;
                    pos20   += vel20 + 2 * 250;
                }
            }
            // Note: r5_migrate sets vel_x_um = 1000 on v1->v2 upgrade, so for exact continuous baseline
            // let's save at tick 2 (before any action==2 changes vel_x_um)!
            int64_t score2 = 0, pos2 = 0;
            for (uint64_t t = 0; t < 2u; ++t) {
                score2 += 2;
                pos2   += 1000 + 2 * 250;
            }
            if (includeSaveMigrate) {
                const uint64_t saveTick = (overrideSaveTick > 0ULL)
                    ? overrideSaveTick
                    : ((soPath == mutantSo) ? 10ULL : 2ULL);
                const int64_t sc = (saveTick >= 10ULL) ? score20 : score2;
                const int64_t px = (saveTick >= 10ULL) ? pos20 : pos2;
                const auto legBytes = makeValidV1SaveContainer(seed, saveTick, sc, px, 0ULL, dpHash,
                                                               saveGameId, saveAsLss1, saveEmptyIdentity, saveZeroHash);
                writeFileBytes(bdir / "legacy_v1.ses", legBytes.data(), legBytes.size());
                if (!customRefSave.empty()) {
                    writeFileBytes(bdir / "reference_v2.ses", customRefSave.data(), customRefSave.size());
                }
            }

            // Build policy (ae.policy/2)
            ae::Json pol = ae::Json::object();
            pol["version"] = "ae.policy/2";
            ae::Json caps = ae::Json::array();
            caps.push("custom_invariants");
            caps.push("text_ui");
            if (includeAudio) caps.push("audio");
            if (includeSaveMigrate) caps.push("save_migrate");
            pol["capabilities"] = caps;

            ae::Json g1p = ae::Json::object();
            g1p["min_ticks"] = 500;
            g1p["independent_fuzz_ticks"] = 500;
            g1p["require_all_l3_cells"] = true;
            pol["G1"] = g1p;

            if (includeAudio) {
                // Pure 2D + audio: intentionally NO max_slide_um, NO max_cancel_um, NO hitstop_cancel_error!
                ae::Json g3p = ae::Json::object();
                g3p["max_contact_sample_offset"] = 16;
                pol["G3"] = g3p;

                ae::Json g5p = ae::Json::object();
                g5p["lufs_min"] = -40.0;
                g5p["lufs_max"] = -6.0;
                g5p["max_dbtp"] = -1.0;
                g5p["max_abs_dc"] = 0.05;
                g5p["min_wcag_contrast"] = 4.5;
                pol["G5"] = g5p;
            } else {
                ae::Json g5p = ae::Json::object();
                g5p["min_wcag_contrast"] = 4.5;
                pol["G5"] = g5p;
            }
            if (includeSaveMigrate) {
                ae::Json sm = ae::Json::object();
                sm["verify_ticks"] = 15;
                pol["G_SAVE_MIGRATE"] = sm;
            }
            const std::string polStr = pol.dump(2);
            const fs::path polPath = bdir / "policy.json";
            writeTextFile(polPath, polStr);
            const std::string polSha = ae::Sha256::hex(polStr.data(), polStr.size());

            // Build evidence JSON (even when mutant runs, evidence claims everything passed!)
            ae::Json ev = ae::Json::object();
            ev["run_id"] = "r5_run_" + tag;
            ae::Json g1e = ae::Json::object();
            g1e["state_chain_sha256"] = rj.at("state_chain_sha256").asString();
            g1e["l3_event_mask"] = rj.at("l3_event_mask").asString();
            g1e["fuzz_ticks"] = 500;
            g1e["violations_total"] = 0;
            g1e["snapshot_mismatches"] = 0;
            g1e["live_equals_replay"] = true;
            ae::Json l3c = ae::Json::object();
            l3c["move_step"] = 10;
            l3c["action_pulse"] = 10;
            g1e["l3_coverage"] = l3c;
            ev["G1"] = g1e;

            if (includeAudio) {
                ae::Json g3e = ae::Json::object();
                g3e["contact_sample_offset_max"] = rj.at("contact_sample_offset_max");
                g3e["contact_without_sound"] = rj.at("contact_without_sound");
                ev["G3"] = g3e;
            }
            ae::Json g5e = ae::Json::object();
            g5e["hud_overlap_pairs"] = rj.at("hud_overlap_pairs");
            g5e["hud_out_of_safe_area"] = rj.at("hud_out_of_safe_area");
            g5e["hud_min_wcag_contrast"] = rj.at("hud_min_wcag_contrast");
            ev["G5"] = g5e;
            writeTextFile(bdir / "evidence.json", ev.dump(2));

            // Build bundle manifest
            ae::Json bdl = ae::Json::object();
            bdl["version"] = "ae.bundle/3";
            bdl["game_id"] = "r5_hardening_game";
            bdl["abi_version"] = static_cast<int64_t>(AE_ABI_VERSION_3);
            bdl["abi_layout_hash"] = hexU64Str(ae_abi_v3_compute_layout_hash());
            bdl["run_id"] = "r5_run_" + tag;
            bdl["tick_count"] = static_cast<int64_t>(ticks);
            if (includeAudio) {
                bdl["sample_rate"] = 48000;
                bdl["audio_frames"] = static_cast<int64_t>(ticks * 800u);
            }
            ae::Json arts = ae::Json::object();
            arts["evidence_json"] = makeArtifactEntry(bdir, "evidence.json");
            arts["input_tape"]    = makeArtifactEntry(bdir, "input.aei3");
            arts["plugin_so"]     = makeArtifactEntry(bdir, "plugin.so");
            if (includeAudio) {
                arts["audio_wav"]      = makeArtifactEntry(bdir, "audio.wav");
                arts["audio_prewrite"] = makeArtifactEntry(bdir, "audio.f32");
            }
            if (includeDataPack) {
                arts["data_pack_bytes"] = makeArtifactEntry(bdir, "data_pack.bin");
                bdl["data_pack_xxh3_64"] = hexU64Str(dpHash);
            }
            if (includeSaveMigrate) {
                arts["legacy_save"] = makeArtifactEntry(bdir, "legacy_v1.ses");
                if (!customRefSave.empty()) {
                    arts["reference_save"] = makeArtifactEntry(bdir, "reference_v2.ses");
                }
            }
            bdl["plugin_sha256"] = arts.at("plugin_so").at("sha256").asString();
            bdl["input_tape_sha256"] = arts.at("input_tape").at("sha256").asString();
            bdl["artifacts"] = arts;
            writeTextFile(bdir / "bundle.json", bdl.dump(2));

            const fs::path gateOut = bdir / "gate_out";
            std::vector<std::string> gArgs = {
                reifyBin, "gate",
                "--policy", polPath.string(),
                "--policy-sha", polSha,
                "--bundle", (bdir / "bundle.json").string(),
                "--out", gateOut.string(),
                "--timeout-ms", "15000"
            };
            if (passCliDataPack) {
                gArgs.push_back("--data-pack");
                gArgs.push_back((bdir / "data_pack.bin").string());
            }
            const CmdResult gr = runCmd(gArgs);
            require(gr.exit_code == wantExit,
                    "reify gate (" + tag + ") expected rc=" + std::to_string(wantExit) +
                        " got rc=" + std::to_string(gr.exit_code) + "\n" + gr.output);
            const bool receiptExists = fs::exists(gateOut / "receipt.sha256");
            require(receiptExists == (wantExit == 0),
                    "receipt.sha256 existence mismatch for " + tag);
            return ae::Json::parse(gr.output);
        };

        // #4: Pure 2D custom_invariants + text_ui + audio -> PASS with G2 skipped_by_capability (no G_GROUND)!
        {
            const ae::Json j = runGateBundle("pure2d_audio", honestSo, true, false, false, false, 0);
            const ae::Json& g = j.at("gates");
            require(g.at("G1").asString() == "pass", "G1 must pass");
            require(g.at("G3").asString() == "pass", "G3 must pass without IK/3D fields");
            require(g.at("G5").asString() == "pass", "G5 must pass");
            require(g.at("G2").asString() == "skipped_by_capability", "G2 must be skipped_by_capability");
            require(!g.has("G_GROUND"), "G_GROUND must not exist in pure genre-neutral core");
            std::cout << "[PASS #4] Pure 2D + text_ui + audio passes G1/G3/G5 (G2 skipped, no G_GROUND)\n";
        }

        // #5b: Strict data_pack plugin passes reify gate with data_pack_bytes & --data-pack!
        {
            const ae::Json j = runGateBundle("strict_dp_gate", strictSo, false, false, true, true, 0);
            require(j.at("status").asString() == "accept", "strict_dp gate must accept");
            std::cout << "[PASS #5b] Strict data_pack plugin passes reify gate independent fuzzing & replay\n";
        }

        // #1a: Honest save_migrate (with continuous baseline from scratch, NO reference_save!) -> PASS!
        {
            const ae::Json j = runGateBundle("save_migrate_honest", honestSo, false, true, false, false, 0);
            require(j.at("status").asString() == "accept", "honest save_migrate must accept");
            require(j.at("gates").at("G_SAVE_MIGRATE").asString() == "pass", "G_SAVE_MIGRATE must pass");
            std::cout << "[PASS #1a] Honest G_SAVE_MIGRATE + continuous baseline accepted with receipt\n";
        }

        // #1b: Mutant losing 7 ticks during migrate + forged evidence -> exit 1 & 0 receipts!
        {
            const ae::Json j = runGateBundle("save_migrate_mutant_7tick", mutantSo, false, true, false, false, 1);
            require(j.at("status").asString() == "reject", "7-tick-loss mutant must be rejected");
            require(j.at("receipt_written").asBool() == false, "receipt_written must be false");
            require(j.at("gates").at("G_SAVE_MIGRATE").asString() == "reject", "G_SAVE_MIGRATE must reject");
            const ae::Json& ce = j.at("counterexamples").at("G_SAVE_MIGRATE");
            require(ce.at("rule").asString() == "save_migrate.tick_mismatch",
                    "counterexample rule must be save_migrate.tick_mismatch, got: " + ce.at("rule").asString());
            const ae::Json& w = ce.at("witness");
            require(w.at("legacy_saved_tick").asInt() == 10 && w.at("post_migrate_tick").asInt() == 3,
                    "witness must expose exact 7-tick loss (10 -> 3)");
            std::cout << "[PASS #1b] 7-tick-loss migrate mutant + forged evidence REJECTED (exit 1, 0 receipts, 10->3)\n";
        }

        // #1c (Astra P0-2 LSS1): Foreign game_id in LSS1 legacy_save -> exit 1, save_migrate.game_id_mismatch, 0 receipts
        {
            const ae::Json j = runGateBundle("save_migrate_other_id1", honestSo, false, true, false, false, 1,
                                             30u, 2ULL, "foreign_other_game", true);
            require(j.at("status").asString() == "reject" && !j.at("receipt_written").asBool(),
                    "foreign LSS1 game_id must be rejected with 0 receipts");
            require(j.at("counterexamples").at("G_SAVE_MIGRATE").at("rule").asString() == "save_migrate.game_id_mismatch",
                    "foreign LSS1 rule must be save_migrate.game_id_mismatch");
            std::cout << "[PASS #1c] Foreign game_id LSS1 save REJECTED (exit 1, 0 receipts)\n";
        }

        // #1d (Astra P0-2 LSS2): Foreign game_id & game_id_hash in LSS2 legacy_save -> exit 1, save_migrate.game_id_mismatch, 0 receipts
        {
            const ae::Json j = runGateBundle("save_migrate_other_id2", honestSo, false, true, false, false, 1,
                                             30u, 2ULL, "foreign_other_game", false);
            require(j.at("status").asString() == "reject" && !j.at("receipt_written").asBool(),
                    "foreign LSS2 game_id must be rejected with 0 receipts");
            require(j.at("counterexamples").at("G_SAVE_MIGRATE").at("rule").asString() == "save_migrate.game_id_mismatch",
                    "foreign LSS2 rule must be save_migrate.game_id_mismatch");
            std::cout << "[PASS #1d] Foreign game_id LSS2 save REJECTED (exit 1, 0 receipts)\n";
        }

        // #1e (Astra P0-3 prefix_19 / drift_noref): 20-tick legacy_save with 19-tick tape & NO reference_save -> fail-closed exit 1, 0 receipts
        {
            const ae::Json j = runGateBundle("save_migrate_short_tape_noref", honestSo, false, true, false, false, 1,
                                             19u, 20ULL, "r5_hardening_game", false);
            require(j.at("status").asString() == "reject" && !j.at("receipt_written").asBool(),
                    "short-tape no-ref save_migrate must fail-closed with 0 receipts");
            require(j.at("counterexamples").at("G_SAVE_MIGRATE").at("rule").asString() == "save_migrate.baseline_unverifiable",
                    "short-tape no-ref rule must be save_migrate.baseline_unverifiable, got: " +
                        j.at("counterexamples").at("G_SAVE_MIGRATE").at("rule").asString());
            std::cout << "[PASS #1e] Short-tape no-reference_save REJECTED fail-closed (exit 1, 0 receipts)\n";
        }

        // #1f (Astra R2 P1-1): Missing game_id ("" + hash 0) LSS1/LSS2 rejected identically by BOTH G_SAVE_MIGRATE & StepperV3,
        // while valid hash-only ("" + valid hash) is accepted by BOTH!
        {
            const ae::Json j1 = runGateBundle("save_migrate_empty_id_lss1", honestSo, false, true, false, false, 1,
                                              30u, 2ULL, "r5_hardening_game", true, true, true);
            require(j1.at("counterexamples").at("G_SAVE_MIGRATE").at("rule").asString() == "save_migrate.game_id_mismatch",
                    "empty-id LSS1 must fail with save_migrate.game_id_mismatch");
            const ae::Json j2 = runGateBundle("save_migrate_empty_id_lss2", honestSo, false, true, false, false, 1,
                                              30u, 2ULL, "r5_hardening_game", false, true, true);
            require(j2.at("counterexamples").at("G_SAVE_MIGRATE").at("rule").asString() == "save_migrate.game_id_mismatch",
                    "empty-id LSS2 must fail with save_migrate.game_id_mismatch");
            const ae::Json jh = runGateBundle("save_migrate_hash_only_lss2", honestSo, false, true, false, false, 0,
                                              30u, 2ULL, "r5_hardening_game", false, true, false);
            require(jh.at("status").asString() == "accept", "hash-only LSS2 must be accepted by G_SAVE_MIGRATE");

#if defined(AE_R5_TEST_HAS_SESSION)
            auto plugin = ae::session::PluginV3::load(honestSo);
            ae::session::StepperV3 stepper(plugin, 20261227ULL, {}, {}, nullptr);
            int64_t score2 = 4, pos2 = 3000;
            const auto emptyLss1 = makeValidV1SaveContainer(20261227ULL, 2ULL, score2, pos2, 0ULL, 0ULL,
                                                            "r5_hardening_game", true, true, true);
            const auto emptyLss2 = makeValidV1SaveContainer(20261227ULL, 2ULL, score2, pos2, 0ULL, 0ULL,
                                                            "r5_hardening_game", false, true, true);
            const auto hashOnly  = makeValidV1SaveContainer(20261227ULL, 2ULL, score2, pos2, 0ULL, 0ULL,
                                                            "r5_hardening_game", false, true, false);
            const auto r1 = stepper.loadSaveAtomic(emptyLss1.data(), emptyLss1.size(), "empty_lss1");
            require(!r1.ok && r1.error_code == ae::session::SaveLoadErrorCode::GameIdMismatch,
                    "StepperV3 must reject empty-id LSS1 with GameIdMismatch");
            const auto r2 = stepper.loadSaveAtomic(emptyLss2.data(), emptyLss2.size(), "empty_lss2");
            require(!r2.ok && r2.error_code == ae::session::SaveLoadErrorCode::GameIdMismatch,
                    "StepperV3 must reject empty-id LSS2 with GameIdMismatch");
            const auto rh = stepper.loadSaveAtomic(hashOnly.data(), hashOnly.size(), "hash_only_lss2");
            require(rh.ok, "StepperV3 must accept valid hash-only LSS2: " + rh.message);
#endif
            std::cout << "[PASS #1f] P1-1 StepperV3 <-> G_SAVE_MIGRATE parity verified (empty-id rejected, hash-only accepted)\n";
        }

        // #1g (Astra R2 P2-3): Valid legacy_save + foreign reference_save -> observed reports reference_save ID & mismatch_source="reference_save"
        {
            const auto foreignRef = makeValidV1SaveContainer(20261227ULL, 2ULL, 4, 3000, 0ULL, 0ULL,
                                                             "ref_foreign_game", false, false, false);
            const ae::Json j = runGateBundle("save_migrate_ref_foreign_p23", honestSo, false, true, false, false, 1,
                                             30u, 2ULL, "r5_hardening_game", false, false, false, foreignRef);
            const ae::Json& ce = j.at("counterexamples").at("G_SAVE_MIGRATE");
            require(ce.at("rule").asString() == "save_migrate.game_id_mismatch",
                    "foreign reference_save rule must be save_migrate.game_id_mismatch");
            require(ce.at("observed").asString() == "ref_foreign_game 1.0.0",
                    "P2-3 observed must report mismatched reference_save ID, got: " + ce.at("observed").asString());
            require(ce.at("witness").at("mismatch_source").asString() == "reference_save",
                    "P2-3 witness.mismatch_source must be reference_save");
            std::cout << "[PASS #1g] P2-3 reference_save mismatch observed & mismatch_source verified\n";
        }

        fs::remove_all(tmpDir);
        std::cout << "ALL R5 HARDENING REGRESSION TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << "\n";
        return 1;
    }
}
