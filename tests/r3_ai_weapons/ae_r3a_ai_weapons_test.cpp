// tests/r3_ai_weapons/ae_r3a_ai_weapons_test.cpp — Permanent Verification Suite for Track R3-A AI Weapons.
// Verifies:
//   Weapon 1: `reify diff` (identical=true, tick-17 entity #42 coord + audio + pixel simultaneous diff,
//             external PNG bbox diff, --fail-on-diff exit code, reify.diff/1 schema)
//   Weapon 2: Real ABI v3 Parallel Branching Worlds & Multi-Threaded Fuzzer (1T == 8T == 32T 0-bit parity,
//             honest ticks/sec measurement, ddmin minimal counterexample shrinking & 100% standalone .aei3 replay)
//   Weapon 3: 300 Normal (FP == 0) / 100 Defect (FN <= 5, target 0) Statistical Audit with full confusion matrix.

#include "ae/abi_v3.h"
#include "ae/audit_stats.hpp"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/core/prng.hpp"
#include "ae/core/save_format.hpp"
#include "ae/diff.hpp"
#include "ae/fuzzer_v3_mt.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ae;

namespace {

constexpr uint64_t kR3AHashSeed  = 0x5233415245465633ULL;
constexpr uint32_t kR3AMagicV1   = 0x52335331u;

struct alignas(8) R3ALegacySaveV1 {
    uint32_t magic;
    uint32_t schema_version;
    uint64_t seed;
    uint64_t tick;
    int64_t  counter;
    uint64_t rng;
    uint64_t checksum;
};

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

struct ProcOut {
    int exit_code = -1;
    std::string stdout_str;
};

ProcOut runCmd(const std::vector<std::string>& argv) {
    int p[2];
    if (::pipe(p) != 0) throw std::runtime_error("pipe() failed");
    pid_t pid = ::fork();
    if (pid < 0) throw std::runtime_error("fork() failed");
    if (pid == 0) {
        ::dup2(p[1], STDOUT_FILENO);
        ::close(p[0]);
        ::close(p[1]);
        std::vector<char*> cargs;
        cargs.reserve(argv.size() + 1u);
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        ::execvp(cargs[0], cargs.data());
        _exit(127);
    }
    ::close(p[1]);
    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(p[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
    ::close(p[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    return {WIFEXITED(st) ? WEXITSTATUS(st) : -1, std::move(out)};
}

std::vector<uint8_t> makeCfg(uint8_t mode, uint8_t a0 = 0, uint8_t a1 = 0,
                             uint8_t a2 = 0, uint8_t a3 = 0, uint8_t a4 = 0, uint8_t a5 = 0) {
    return {0xD3u, mode, a0, a1, a2, a3, a4, a5};
}

// Build high-density closed watertight UV sphere (> 5,000 tris) or low-poly cube/sphere in .aemesh bytes
std::vector<uint8_t> encodeAemeshBytes(const SimpleMesh& m, const fs::path& tmp_path) {
    writeAemesh(tmp_path.string(), m);
    std::ifstream f(tmp_path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

SimpleMesh makeClosedSphere(uint32_t stacks, uint32_t slices) {
    SimpleMesh m;
    const float R = 1.0f;
    m.vertices.insert(m.vertices.end(), {0.0f, +R, 0.0f, 0.0f, -R, 0.0f});
    for (uint32_t r = 1u; r < stacks; ++r) {
        const float phi = ae::core::kPi * static_cast<float>(r) / static_cast<float>(stacks);
        const float sp  = ae::core::det_sin(phi);
        const float cp  = ae::core::det_cos(phi);
        for (uint32_t j = 0u; j < slices; ++j) {
            const float theta = ae::core::kTwoPi * static_cast<float>(j) / static_cast<float>(slices);
            m.vertices.push_back(R * sp * ae::core::det_cos(theta));
            m.vertices.push_back(R * cp);
            m.vertices.push_back(R * sp * ae::core::det_sin(theta));
        }
    }
    auto ringIdx = [&](uint32_t r, uint32_t j) -> uint32_t {
        return 2u + (r - 1u) * slices + (j % slices);
    };
    for (uint32_t j = 0u; j < slices; ++j) {
        m.indices.push_back(0u); m.indices.push_back(ringIdx(1u, j + 1u)); m.indices.push_back(ringIdx(1u, j));
    }
    for (uint32_t r = 1u; r + 1u < stacks; ++r) {
        for (uint32_t j = 0u; j < slices; ++j) {
            const uint32_t a = ringIdx(r, j), b = ringIdx(r, j + 1u);
            const uint32_t c = ringIdx(r + 1u, j), d = ringIdx(r + 1u, j + 1u);
            m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
            m.indices.push_back(b); m.indices.push_back(d); m.indices.push_back(c);
        }
    }
    for (uint32_t j = 0u; j < slices; ++j) {
        m.indices.push_back(1u); m.indices.push_back(ringIdx(stacks - 1u, j)); m.indices.push_back(ringIdx(stacks - 1u, j + 1u));
    }
    return m;
}

SimpleMesh make12TriCube() {
    SimpleMesh m;
    m.vertices = {
        -0.5f,-0.5f,-0.5f,  0.5f,-0.5f,-0.5f,  0.5f,0.5f,-0.5f, -0.5f,0.5f,-0.5f,
        -0.5f,-0.5f, 0.5f,  0.5f,-0.5f, 0.5f,  0.5f,0.5f, 0.5f, -0.5f,0.5f, 0.5f
    };
    m.indices = {
        0,2,1, 0,3,2, 4,5,6, 4,6,7, 0,1,5, 0,5,4,
        2,3,7, 2,7,6, 0,4,7, 0,7,3, 1,2,6, 1,6,5
    };
    return m;
}

FrameImage makeCheckerFrame(uint32_t w, uint32_t h, int32_t cx, int32_t cy,
                            int32_t r_in, bool with_disc, uint8_t tone_shift) {
    FrameImage img;
    img.width = w; img.height = h; img.channels = 3u; img.bit_depth = 8u;
    img.rgb.resize(size_t(w) * h * 3u, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const int32_t dx = static_cast<int32_t>(x) - cx;
            const int32_t dy = static_cast<int32_t>(y) - cy;
            const bool inside = (dx * dx + dy * dy <= r_in * r_in);
            const uint8_t tex = static_cast<uint8_t>(((x / 4u + y / 4u) & 1u) ? 14u : 0u);
            uint8_t base = static_cast<uint8_t>(165u + (tone_shift % 20u) + tex);
            if (with_disc && inside) {
                base = static_cast<uint8_t>(base * 55u / 100u);
            }
            const size_t off = (size_t(y) * w + x) * 3u;
            img.rgb[off + 0] = base;
            img.rgb[off + 1] = static_cast<uint8_t>(base > 6u ? base - 6u : base);
            img.rgb[off + 2] = static_cast<uint8_t>(base > 12u ? base - 12u : base);
        }
    }
    return img;
}

FrameImage makeLinearGradientFrame(uint32_t w, uint32_t h, uint8_t base_shift) {
    FrameImage img;
    img.width = w; img.height = h; img.channels = 3u; img.bit_depth = 8u;
    img.rgb.resize(size_t(w) * h * 3u, 0u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t g = static_cast<uint8_t>(20u + (base_shift % 20u) + (x * 160u) / std::max(1u, w - 1u));
            const size_t off = (size_t(y) * w + x) * 3u;
            img.rgb[off + 0] = g;
            img.rgb[off + 1] = g;
            img.rgb[off + 2] = g;
        }
    }
    return img;
}

FrameImage makeSolidFrame(uint32_t w, uint32_t h, uint8_t gray) {
    FrameImage img;
    img.width = w; img.height = h; img.channels = 3u; img.bit_depth = 8u;
    img.rgb.assign(size_t(w) * h * 3u, gray);
    return img;
}

std::vector<uint8_t> buildValidV1Lss2Save(const std::string& game_id,
                                          uint64_t seed, uint32_t at_tick,
                                          const std::vector<uint8_t>& cfg_bytes,
                                          const std::vector<uint8_t>& dp_bytes) {
    int64_t counter = 0;
    uint64_t rng = seed ? seed : 1ULL;
    for (uint32_t rt = 0; rt < at_tick; ++rt) {
        counter += static_cast<int64_t>((rt % 5u) + 1u);
        ae::core::SplitMix64 sm(rng ^ (static_cast<uint64_t>(rt) * 0x9E3779B97F4A7C15ULL));
        rng = sm.next_u64();
    }
    R3ALegacySaveV1 v1{};
    v1.magic          = kR3AMagicV1;
    v1.schema_version = 1u;
    v1.seed           = seed;
    v1.tick           = at_tick;
    v1.counter        = counter;
    v1.rng            = rng;
    v1.checksum       = ae::core::xxh3_64(&v1, offsetof(R3ALegacySaveV1, checksum),
                                          kR3AHashSeed ^ 0x8877665544332211ULL);

    ae::core::SaveContainerData sdata;
    sdata.container_format  = ae::core::SaveContainerFormat::Lss2;
    sdata.game_identity     = game_id + " 3.1.0";
    sdata.schema_version    = 1u;
    sdata.game_id_hash      = ae::core::computeSaveGameIdHash(game_id);
    sdata.config_xxh3_64    = cfg_bytes.empty() ? 0ULL : ae::core::xxh3_64(cfg_bytes.data(), cfg_bytes.size(), 0ULL);
    sdata.data_pack_xxh3_64 = dp_bytes.empty()  ? 0ULL : ae::core::xxh3_64(dp_bytes.data(), dp_bytes.size(), 0ULL);
    sdata.seed              = seed;
    sdata.tick              = at_tick;
    sdata.state_hash_64     = v1.checksum;
    const auto* raw = reinterpret_cast<const uint8_t*>(&v1);
    sdata.payload.assign(raw, raw + sizeof(v1));
    return ae::core::encodeSaveLss2(sdata);
}

std::vector<AeInputEventV3> makeEvents(uint64_t seed, uint32_t ticks, bool include_forbidden_cmd = false) {
    ae::core::SplitMix64 sm(seed ^ 0x123456789ABCDEF0ULL);
    std::vector<AeInputEventV3> evs;
    evs.reserve(ticks + (include_forbidden_cmd ? 1u : 0u));
    for (uint32_t t = 0; t < ticks; ++t) {
        AeInputEventV3 ev{};
        ev.tick       = t;
        ev.command_id = t + 1u;
        ev.action     = static_cast<uint32_t>((sm.next_u64() % 3ULL) + 1ULL); // actions 1,2,3 (includes contact)
        ev.v[0]       = static_cast<int64_t>((sm.next_u64() % 5ULL) + 1ULL);
        ev.flags      = static_cast<uint32_t>(sm.next_u64() & 3ULL);
        evs.push_back(ev);
    }
    if (include_forbidden_cmd && ticks >= 4u) {
        AeInputEventV3 bad{};
        bad.tick       = 3u;
        bad.command_id = 9999u;
        bad.action     = 99u; // forbidden action that must be rejected with code & diag
        evs.push_back(bad);
    }
    return evs;
}

} // namespace

int main(int argc, char** argv) {
    std::string reify_bin, ref_so, mut_so, bug_so, out_json;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--reify" && i + 1 < argc)      reify_bin = argv[++i];
        else if (a == "--ref-plugin" && i + 1 < argc) ref_so = argv[++i];
        else if (a == "--mut-plugin" && i + 1 < argc) mut_so = argv[++i];
        else if (a == "--bug-plugin" && i + 1 < argc) bug_so = argv[++i];
        else if (a == "--out-json" && i + 1 < argc)   out_json = argv[++i];
    }
    if (reify_bin.empty() || ref_so.empty() || mut_so.empty() || bug_so.empty()) {
        std::cerr << "Usage: ae_r3a_ai_weapons_test --reify <bin> --ref-plugin <so> "
                     "--mut-plugin <so> --bug-plugin <so> [--out-json <path>]\n";
        return 2;
    }

    const fs::path work_dir = fs::temp_directory_path() / ("reify_r3a_test_" + std::to_string(::getpid()));
    fs::remove_all(work_dir);
    fs::create_directories(work_dir);

    Json metrics = Json::object();
    metrics["protocol"] = "reify.r3a_test_metrics/1";

    // =========================================================================
    // WEAPON 1: `reify diff` — Identical + Tick-17 Entity #42 Coord/Audio/Pixel Diff
    // =========================================================================
    {
        std::cout << "=== [Weapon 1] reify diff ===\n";
        const fs::path tape_path = work_dir / "diff_tape.aei3";
        const auto evs = makeEvents(20261227ULL, 40u, true);
        writeInputTapeV3(tape_path.string(), 20261227ULL, 60u, "r3a_ref_v3", 0ULL, 0ULL, 1u, 1u, 40u, evs, {});

        // 1A. Identical builds -> identical=true, first_divergent_tick=null, exit=0 (even with --fail-on-diff)
        const fs::path diff_same_json = work_dir / "diff_same.json";
        ProcOut r_same = runCmd({
            reify_bin, "diff",
            "--before", ref_so,
            "--after", ref_so,
            "--tape", tape_path.string(),
            "--out", diff_same_json.string(),
            "--fail-on-diff"
        });
        require(r_same.exit_code == 0, "diff identical exit != 0: " + r_same.stdout_str);
        Json jsame = Json::parse(r_same.stdout_str);
        require(jsame.at("protocol").asString() == "reify.diff/1", "diff protocol mismatch");
        require(jsame.at("identical").asBool() == true, "identical builds must return identical=true");
        require(jsame.at("first_divergent_tick").isNull(), "identical builds must have first_divergent_tick=null");
        require(jsame.at("first_divergent_entity_id").isNull(), "identical builds must have first_divergent_entity_id=null");
        require(jsame.at("first_divergent_pcm_sample").isNull(), "identical builds must have first_divergent_pcm_sample=null");
        require(fs::exists(diff_same_json), "diff_same.json not written");

        // 1B. Mutated build (tick 17, entity #42 coord + audio + pixel simultaneous divergence)
        const fs::path diff_mut_json = work_dir / "diff_mut.json";
        ProcOut r_mut = runCmd({
            reify_bin, "diff",
            "--before", ref_so,
            "--after", mut_so,
            "--tape", tape_path.string(),
            "--out", diff_mut_json.string()
        });
        require(r_mut.exit_code == 0, "diff mutated without --fail-on-diff must exit 0: " + r_mut.stdout_str);
        Json jmut = Json::parse(r_mut.stdout_str);
        require(jmut.at("protocol").asString() == "reify.diff/1", "diff mut protocol mismatch");
        require(jmut.at("identical").asBool() == false, "mutated build must return identical=false");
        require(jmut.at("first_divergent_tick").asInt() == 17,
                "expected first_divergent_tick=17, got " + jmut.at("first_divergent_tick").dump());
        require(jmut.at("first_divergent_entity_id").asInt() == 42,
                "expected first_divergent_entity_id=42, got " + jmut.at("first_divergent_entity_id").dump());
        require(jmut.at("cause_event_id").asU64() == 0xDEAD0017ULL,
                "expected cause_event_id=0xDEAD0017, got " + jmut.at("cause_event_id").dump());
        require(jmut.at("first_divergent_pcm_sample").asInt() == 17 * 800,
                "expected first_divergent_pcm_sample=13600, got " + jmut.at("first_divergent_pcm_sample").dump());
        require(!jmut.at("draw_cmd_diff").isNull(), "expected draw_cmd_diff to capture entity #42 3D transform shift");
        require(!jmut.at("pixel_diff_bbox").isNull(), "expected pixel_diff_bbox from CPU raster");
        const auto& pbox = jmut.at("pixel_diff_bbox");
        require(pbox.at("changed_pixels").asInt() > 0, "expected pixel_diff_bbox.changed_pixels > 0");
        require(pbox.at("w").asInt() > 0 && pbox.at("h").asInt() > 0, "expected positive pixel_diff_bbox w,h");
        require(pbox.at("max_abs_diff").asInt() > 0, "expected pixel_diff_bbox.max_abs_diff > 0");
        require(pbox.at("tick").asInt() == 17, "expected pixel_diff_bbox.tick == 17");

        // Verify --fail-on-diff exits 1 on mutated pair
        ProcOut r_fail = runCmd({
            reify_bin, "diff",
            "--before", ref_so,
            "--after", mut_so,
            "--tape", tape_path.string(),
            "--fail-on-diff"
        });
        require(r_fail.exit_code == 1, "diff --fail-on-diff on divergent pair must exit 1");

        // 1C. External PNG --before-frame / --after-frame exact pixel bbox test
        FrameImage png_a = makeCheckerFrame(128, 96, 64, 48, 8, true, 0);
        FrameImage png_b = png_a;
        for (uint32_t y = 25; y < 35; ++y) {
            for (uint32_t x = 40; x < 52; ++x) {
                const size_t o = (size_t(y) * 128u + x) * 3u;
                png_b.rgb[o + 0] = static_cast<uint8_t>(png_b.rgb[o + 0] ^ 0x5Au);
            }
        }
        const fs::path pa_path = work_dir / "before.png";
        const fs::path pb_path = work_dir / "after.png";
        writePngRgb24(pa_path.string(), 128, 96, png_a.rgb.data());
        writePngRgb24(pb_path.string(), 128, 96, png_b.rgb.data());
        ProcOut r_png = runCmd({
            reify_bin, "diff",
            "--before", ref_so,
            "--after", ref_so,
            "--ticks", "5",
            "--seed", "101",
            "--before-frame", pa_path.string(),
            "--after-frame", pb_path.string()
        });
        require(r_png.exit_code == 0, "diff external PNG exit != 0");
        Json jpng = Json::parse(r_png.stdout_str);
        require(jpng.at("identical").asBool() == false, "external PNG diff must mark identical=false");
        const auto& ep = jpng.at("pixel_diff_bbox");
        require(ep.at("x").asInt() == 40 && ep.at("y").asInt() == 25 &&
                ep.at("w").asInt() == 12 && ep.at("h").asInt() == 10 &&
                ep.at("changed_pixels").asInt() == 120 &&
                ep.at("source").asString() == "external_frames",
                "external PNG pixel_diff_bbox mismatch: " + ep.dump());

        Json w1 = Json::object();
        w1["identical_pass"]             = true;
        w1["mutated_first_tick"]         = jmut.at("first_divergent_tick");
        w1["mutated_first_entity_id"]    = jmut.at("first_divergent_entity_id");
        w1["mutated_cause_event_id_hex"] = jmut.at("cause_event_id_hex");
        w1["mutated_first_pcm_sample"]   = jmut.at("first_divergent_pcm_sample");
        w1["mutated_pixel_diff_bbox"]    = jmut.at("pixel_diff_bbox");
        w1["mutated_state_chain_before_sha256"] = jmut.at("state_chain_before_sha256");
        w1["mutated_state_chain_after_sha256"]  = jmut.at("state_chain_after_sha256");
        w1["mutated_before_pcm_sha256"]  = jmut.at("before_pcm_sha256");
        w1["mutated_after_pcm_sha256"]   = jmut.at("after_pcm_sha256");
        w1["external_png_bbox"]          = ep;
        metrics["weapon_1_diff"] = w1;
        std::cout << "[PASS] Weapon 1 reify diff (identical=true, tick=17 entity=#42 audio=13600 pixel_bbox="
                  << pbox.at("w").asInt() << "x" << pbox.at("h").asInt()
                  << " changed=" << pbox.at("changed_pixels").asInt() << ")\n";
    }

    // =========================================================================
    // WEAPON 2: Real V3 Parallel Branching Worlds & Fuzzer (1T / 8T / 32T) + ddmin
    // =========================================================================
    GamePlugin ref_plugin, bug_plugin;
    ref_plugin.load(ref_so);
    bug_plugin.load(bug_so);
    {
        std::cout << "=== [Weapon 2] Real V3 Parallel Branching Worlds & Fuzzer (1T/8T/32T) + ddmin ===\n";

        // 2A. Branching Worlds from V3 snapshot: 1T vs 8T vs 32T (1024 branches x 200 ticks = 204,800 ticks)
        const uint32_t thread_counts[3] = {1u, 8u, 32u};
        std::vector<BranchWorldsV3Summary> bw_runs;
        for (uint32_t nt : thread_counts) {
            BranchWorldsV3Options bopts;
            bopts.seed         = 20261227ULL;
            bopts.num_threads  = nt;
            bopts.trunk_ticks  = 20u;
            bopts.num_branches = 1024u;
            bopts.branch_ticks = 200u;
            auto s = runBranchWorldsV3Parallel(ref_plugin, bopts);
            require(s.snapshot_loads == 1024u && s.snapshot_load_failures == 0u,
                    "branch worlds snapshot_loads mismatch");
            require(s.total_ticks == 204800u, "branch worlds total_ticks != 204800");
            std::cout << "  [BranchWorlds " << nt << "T] ticks=" << s.total_ticks
                      << " elapsed_ms=" << s.elapsed_ms
                      << " ticks_per_sec=" << s.ticks_per_sec
                      << " xxh3=" << hexU64(s.aggregate_xxh3_64) << "\n";
            bw_runs.push_back(std::move(s));
        }
        // Strict 1T == 8T == 32T 0-bit parity
        for (size_t i = 1; i < bw_runs.size(); ++i) {
            require(bw_runs[i].aggregate_xxh3_64 == bw_runs[0].aggregate_xxh3_64,
                    "BranchWorlds aggregate_xxh3_64 mismatch between 1T and " + std::to_string(bw_runs[i].num_threads) + "T");
            require(bw_runs[i].aggregate_sha256 == bw_runs[0].aggregate_sha256,
                    "BranchWorlds aggregate_sha256 mismatch");
            require(bw_runs[i].trunk_snapshot_xxh3 == bw_runs[0].trunk_snapshot_xxh3,
                    "BranchWorlds trunk_snapshot_xxh3 mismatch");
            require(bw_runs[i].l3_covered_cells == bw_runs[0].l3_covered_cells,
                    "BranchWorlds l3_covered_cells mismatch");
        }

        // 2B. Clean V3 Parallel Fuzzer Throughput Benchmark: 1T vs 8T vs 32T (153,600 ticks)
        std::vector<ParallelFuzzSummary> fz_clean;
        for (uint32_t nt : thread_counts) {
            ParallelFuzzOptions fopts;
            fopts.seed              = 7772026ULL;
            fopts.num_threads       = nt;
            fopts.target_ticks      = 153600ULL;
            fopts.max_ticks_per_run = 240u;
            fopts.wave_size         = 64u;
            fopts.snapshot_interval = 60u;
            fopts.require_l3        = true;
            auto s = runFuzzerV3Parallel(ref_plugin, fopts);
            require(!s.found_violation, "clean ref plugin must not violate invariants");
            require(s.snapshot_mismatches == 0u, "clean ref plugin snapshot mismatches != 0");
            require(s.l3_uncovered_required == 0u, "clean ref plugin L3 required cells uncovered");
            std::cout << "  [FuzzClean " << nt << "T] ticks=" << s.ticks_executed
                      << " runs=" << s.runs_executed
                      << " elapsed_ms=" << s.elapsed_ms
                      << " ticks_per_sec=" << s.ticks_per_sec
                      << " xxh3=" << hexU64(s.aggregate_xxh3_64) << "\n";
            fz_clean.push_back(std::move(s));
        }
        for (size_t i = 1; i < fz_clean.size(); ++i) {
            require(fz_clean[i].aggregate_xxh3_64 == fz_clean[0].aggregate_xxh3_64, "FuzzClean xxh3 parity mismatch");
            require(fz_clean[i].aggregate_sha256 == fz_clean[0].aggregate_sha256, "FuzzClean sha256 parity mismatch");
            require(fz_clean[i].ticks_executed == fz_clean[0].ticks_executed, "FuzzClean ticks parity mismatch");
            require(fz_clean[i].runs_executed == fz_clean[0].runs_executed, "FuzzClean runs parity mismatch");
        }

        // 2C. Buggy V3 Parallel Fuzzer + `ddmin` Minimal Counterexample Shrink + Standalone .aei3 Replay (1T == 8T == 32T)
        std::vector<ParallelFuzzSummary> fz_bug;
        for (uint32_t nt : thread_counts) {
            ParallelFuzzOptions fopts;
            fopts.seed              = 9912345ULL;
            fopts.num_threads       = nt;
            fopts.target_ticks      = 300000ULL;
            fopts.max_ticks_per_run = 280u;
            fopts.wave_size         = 64u;
            fopts.snapshot_interval = 0u;
            fopts.enable_shrink     = true;
            fopts.out_dir           = (work_dir / ("ddmin_" + std::to_string(nt) + "t")).string();
            auto s = runFuzzerV3Parallel(bug_plugin, fopts);
            require(s.found_violation, "buggy plugin must trigger invariant violation");
            require(s.violation_id == "COMBO_STATE_OVERFLOW",
                    "expected COMBO_STATE_OVERFLOW, got " + s.violation_id);
            require(s.original_len >= 50u && s.original_len <= 280u,
                    "expected original_len in [50,280], got " + std::to_string(s.original_len));
            require(s.minimal_len <= 8u && s.minimal_len < s.original_len,
                    "expected ddmin minimal_len <= 8, got " + std::to_string(s.minimal_len));
            require(s.minimal_replay_verified, "standalone .aei3 minimal replay failed!");
            // Double-check standalone replay directly from written .aei3 file
            uint32_t rep_tick = 0u;
            require(verifyMinimalTapeReplayV3(bug_plugin, s.minimal_tape_path, {}, {}, s.violation_id, &rep_tick),
                    "external standalone tape replay check failed!");
            std::cout << "  [FuzzDdmin " << nt << "T] orig_len=" << s.original_len
                      << " -> minimal_len=" << s.minimal_len
                      << " (active=" << s.minimal_active_events << ")"
                      << " shrink_ms=" << s.shrink_ms
                      << " tape_sha256=" << s.minimal_tape_sha256.substr(0, 16) << "...\n";
            fz_bug.push_back(std::move(s));
        }
        for (size_t i = 1; i < fz_bug.size(); ++i) {
            require(fz_bug[i].aggregate_xxh3_64 == fz_bug[0].aggregate_xxh3_64, "FuzzDdmin xxh3 parity mismatch");
            require(fz_bug[i].failing_run_id == fz_bug[0].failing_run_id, "FuzzDdmin failing_run_id mismatch");
            require(fz_bug[i].failing_seed == fz_bug[0].failing_seed, "FuzzDdmin failing_seed mismatch");
            require(fz_bug[i].failing_tick == fz_bug[0].failing_tick, "FuzzDdmin failing_tick mismatch");
            require(fz_bug[i].original_len == fz_bug[0].original_len, "FuzzDdmin original_len mismatch");
            require(fz_bug[i].minimal_len == fz_bug[0].minimal_len, "FuzzDdmin minimal_len mismatch");
            require(fz_bug[i].minimal_tape_sha256 == fz_bug[0].minimal_tape_sha256, "FuzzDdmin minimal_tape_sha256 mismatch");
        }

        // 2D. Verify CLI `reify fuzz --threads 8` works end-to-end
        ProcOut r_cli_fz = runCmd({
            reify_bin, "fuzz",
            "--game", ref_so,
            "--ticks", "15360",
            "--seed", "4242",
            "--threads", "8",
            "--require-l3"
        });
        require(r_cli_fz.exit_code == 0, "reify fuzz --threads 8 failed: " + r_cli_fz.stdout_str);
        Json jcli = Json::parse(r_cli_fz.stdout_str);
        require(jcli.at("num_threads").asInt() == 8 && jcli.at("status").asString() == "pass",
                "reify fuzz --threads 8 bad JSON");

        Json w2 = Json::object();
        w2["branch_worlds_1t"]  = branchWorldsV3ToJson(bw_runs[0]);
        w2["branch_worlds_8t"]  = branchWorldsV3ToJson(bw_runs[1]);
        w2["branch_worlds_32t"] = branchWorldsV3ToJson(bw_runs[2]);
        w2["branch_worlds_0bit_parity_1t_8t_32t"] = true;
        w2["fuzz_clean_1t"]     = parallelFuzzV3ToJson(fz_clean[0]);
        w2["fuzz_clean_8t"]     = parallelFuzzV3ToJson(fz_clean[1]);
        w2["fuzz_clean_32t"]    = parallelFuzzV3ToJson(fz_clean[2]);
        w2["fuzz_clean_0bit_parity_1t_8t_32t"] = true;
        w2["fuzz_ddmin_1t"]     = parallelFuzzV3ToJson(fz_bug[0]);
        w2["fuzz_ddmin_8t"]     = parallelFuzzV3ToJson(fz_bug[1]);
        w2["fuzz_ddmin_32t"]    = parallelFuzzV3ToJson(fz_bug[2]);
        w2["fuzz_ddmin_0bit_parity_1t_8t_32t"] = true;
        metrics["weapon_2_v3_mt_fuzzer_ddmin"] = w2;
        std::cout << "[PASS] Weapon 2 V3 Parallel BranchWorlds/Fuzzer (1T==8T==32T 0-bit match) + ddmin ("
                  << fz_bug[0].original_len << " -> " << fz_bug[0].minimal_len << " ticks, 100% replay)\n";
    }

    // =========================================================================
    // WEAPON 3: 300 Normal (FP == 0) / 100 Defect (FN <= 5) Statistical Audit
    // =========================================================================
    {
        std::cout << "=== [Weapon 3] 300 Normal / 100 Defect Statistical FP/FN Audit ===\n";

        // Pre-encode reusable valid & invalid .aemesh buffers once (fast across all 400 samples)
        const std::vector<uint8_t> good_mesh_bytes =
            encodeAemeshBytes(makeClosedSphere(52u, 52u), work_dir / "good_sphere.aemesh");
        const std::vector<uint8_t> lowpoly_cube_bytes =
            encodeAemeshBytes(make12TriCube(), work_dir / "lowpoly_cube.aemesh");
        const std::vector<uint8_t> lowpoly_sphere_bytes =
            encodeAemeshBytes(makeClosedSphere(10u, 10u), work_dir / "lowpoly_sphere.aemesh");
        SimpleMesh deg_mesh = makeClosedSphere(52u, 52u);
        // Inject degenerate zero-area triangle
        deg_mesh.indices[0] = deg_mesh.indices[1] = deg_mesh.indices[2] = 0u;
        const std::vector<uint8_t> deg_mesh_bytes =
            encodeAemeshBytes(deg_mesh, work_dir / "deg_sphere.aemesh");

        const std::vector<uint8_t> clean_cfg = makeCfg(0u);
        AuditConfusionReport report;

        // ---------------------------------------------------------------------
        // A. 300 DISTINCT NORMAL SAMPLES (5 capability profiles x 60 = 300)
        // ---------------------------------------------------------------------
        // Profile 1: 60 Management / UI samples (mesh-free, audio-free, ground-free)
        for (uint32_t i = 0; i < 60u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id                 = "norm_mgmt_ui_" + std::to_string(i);
            sc.category                  = "normal_management_ui";
            sc.capability_flags          = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff       = true;
            sc.check_cmd_reject_contract = true;
            sc.seed                      = 10000ULL + i * 37ULL;
            sc.ticks                     = 20u + (i % 15u);
            sc.speed_num                 = (i % 3u == 0u) ? 2u : 1u;
            sc.speed_den                 = 1u;
            sc.baseline_config           = clean_cfg;
            sc.candidate_config          = clean_cfg;
            sc.data_pack                 = {0x10u, static_cast<uint8_t>(i)};
            sc.events                    = makeEvents(sc.seed, sc.ticks, true);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), false);
        }

        // Profile 2: 60 2D Action samples (UI + causal Audio + varied speeds)
        for (uint32_t i = 0; i < 60u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id                 = "norm_2d_action_" + std::to_string(i);
            sc.category                  = "normal_2d_action";
            sc.capability_flags          = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff       = true;
            sc.check_cmd_reject_contract = true;
            sc.seed                      = 20000ULL + i * 53ULL;
            sc.ticks                     = 18u + (i % 12u);
            sc.speed_num                 = (i % 4u == 0u) ? 4u : ((i % 2u == 0u) ? 2u : 1u);
            sc.speed_den                 = 1u;
            sc.baseline_config           = clean_cfg;
            sc.candidate_config          = clean_cfg;
            sc.data_pack                 = {0x20u, static_cast<uint8_t>(i)};
            sc.events                    = makeEvents(sc.seed, sc.ticks, true);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), false);
        }

        // Profile 3: 60 3D Scene samples (3D watertight >5000-tri mesh + non-flat CPU frame + Audio + UI)
        for (uint32_t i = 0; i < 60u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id                 = "norm_3d_scene_" + std::to_string(i);
            sc.category                  = "normal_3d_scene";
            sc.capability_flags          = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_TEXT_UI |
                                           AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff       = true;
            sc.check_cmd_reject_contract = false;
            sc.seed                      = 30000ULL + i * 71ULL;
            sc.ticks                     = 15u + (i % 10u);
            sc.baseline_config           = clean_cfg;
            sc.candidate_config          = clean_cfg;
            sc.data_pack                 = {0x30u, static_cast<uint8_t>(i)};
            sc.events                    = makeEvents(sc.seed, sc.ticks, false);
            sc.mesh_aemesh_bytes         = good_mesh_bytes;
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), false);
        }

        // Profile 4: 60 3D Multi-Speed Watertight + Structured Frame samples (genre-neutral 3D + Audio + UI)
        for (uint32_t i = 0; i < 60u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id                 = "norm_3d_multispeed_" + std::to_string(i);
            sc.category                  = "normal_3d_multispeed";
            sc.capability_flags          = AE_CAP_BIT_3D_SCENE |
                                           AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff       = true;
            sc.seed                      = 40000ULL + i * 89ULL;
            sc.ticks                     = 12u + (i % 8u);
            sc.speed_num                 = (i % 3u == 0u) ? 2u : 1u;
            sc.speed_den                 = 1u;
            sc.baseline_config           = clean_cfg;
            sc.candidate_config          = clean_cfg;
            sc.data_pack                 = {0x40u, static_cast<uint8_t>(i)};
            sc.events                    = makeEvents(sc.seed, sc.ticks, false);
            sc.mesh_aemesh_bytes         = good_mesh_bytes;
            sc.has_override_frame        = true;
            sc.override_frame            = makeCheckerFrame(128u, 128u,
                                                            48 + static_cast<int32_t>(i % 32u),
                                                            48 + static_cast<int32_t>((i * 3u) % 32u),
                                                            6, true, static_cast<uint8_t>(i));
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), false);
        }

        // Profile 5: 60 Save Migration (LSS2 v1->v2 atomic) samples
        for (uint32_t i = 0; i < 60u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id                 = "norm_save_migrate_" + std::to_string(i);
            sc.category                  = "normal_save_migrate";
            sc.capability_flags          = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_save_migrate        = true;
            sc.seed                      = 50000ULL + i * 101ULL;
            sc.ticks                     = 16u;
            sc.baseline_config           = clean_cfg;
            sc.candidate_config          = clean_cfg;
            sc.data_pack                 = {0x50u, static_cast<uint8_t>(i)};
            sc.events                    = makeEvents(sc.seed, sc.ticks, false);
            sc.save_expected_tick        = 8u + (i % 12u);
            sc.save_post_migrate_ticks   = 15u;
            sc.save_file_bytes           = buildValidV1Lss2Save("r3a_ref_v3", sc.seed, sc.save_expected_tick,
                                                                sc.candidate_config, sc.data_pack);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), false);
        }

        // ---------------------------------------------------------------------
        // B. 100 DISTINCT DEFECT SAMPLES (10 categories x 10 variations = 100)
        // ---------------------------------------------------------------------
        // Cat 1: Subtle logic regression (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id           = "def_logic_reg_" + std::to_string(i);
            sc.category            = "defect_logic_regression";
            sc.capability_flags    = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff = true;
            sc.seed                = 60100ULL + i * 13ULL;
            sc.ticks               = 25u;
            sc.baseline_config     = clean_cfg;
            sc.candidate_config    = makeCfg(1u, static_cast<uint8_t>(3u + i * 2u), static_cast<uint8_t>(i));
            sc.events              = makeEvents(sc.seed, sc.ticks, false);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 2: 1-tick delayed input (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id           = "def_input_delay_" + std::to_string(i);
            sc.category            = "defect_input_delay_1tick";
            sc.capability_flags    = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff = true;
            sc.seed                = 60200ULL + i * 17ULL;
            sc.ticks               = 20u + i;
            sc.baseline_config     = clean_cfg;
            sc.candidate_config    = makeCfg(2u, static_cast<uint8_t>(i));
            sc.events              = makeEvents(sc.seed, sc.ticks, false);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 3: Single-entity coordinate drift (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id           = "def_entity_drift_" + std::to_string(i);
            sc.category            = "defect_entity_coord_drift";
            sc.capability_flags    = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff = true;
            sc.seed                = 60300ULL + i * 19ULL;
            sc.ticks               = 25u;
            sc.baseline_config     = clean_cfg;
            sc.candidate_config    = makeCfg(3u,
                                             static_cast<uint8_t>(1u + i * 6u),   // entity_id 1..55
                                             static_cast<uint8_t>(2u + i * 2u),   // tick 2..20
                                             static_cast<uint8_t>(i % 3u),        // axis x/y/z
                                             static_cast<uint8_t>(i * 5u));       // delta_um (+1um .. +45001um)
            sc.events              = makeEvents(sc.seed, sc.ticks, false);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 4: Nondeterminism leak (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id           = "def_nondet_leak_" + std::to_string(i);
            sc.category            = "defect_nondeterminism_leak";
            sc.capability_flags    = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_baseline_diff = false; // Caught purely by self-replay determinism!
            sc.seed                = 60400ULL + i * 23ULL;
            sc.ticks               = 20u;
            sc.baseline_config     = clean_cfg;
            sc.candidate_config    = makeCfg(4u, static_cast<uint8_t>(2u + i));
            sc.events              = makeEvents(sc.seed, sc.ticks, false);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 5: Missing command rejection code / diagnostics (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id                 = "def_cmd_reject_" + std::to_string(i);
            sc.category                  = "defect_missing_cmd_reject_code";
            sc.capability_flags          = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_cmd_reject_contract = true;
            sc.seed                      = 60500ULL + i * 29ULL;
            sc.ticks                     = 15u;
            sc.baseline_config           = clean_cfg;
            sc.candidate_config          = makeCfg(5u, static_cast<uint8_t>(i % 3u), static_cast<uint8_t>(i));
            sc.events                    = makeEvents(sc.seed, sc.ticks, true);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 6: Audio clipping / silence / causal mismatch (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id        = "def_audio_" + std::to_string(i);
            sc.category         = "defect_audio_clip_silence_causal";
            sc.capability_flags = AE_CAP_BIT_AUDIO | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.seed             = 60600ULL + i * 31ULL;
            sc.ticks            = 16u;
            sc.baseline_config  = clean_cfg;
            const uint8_t sub   = (i < 4u) ? 0u : ((i < 7u) ? 1u : ((i < 9u) ? 2u : 3u));
            sc.candidate_config = makeCfg(6u, sub, static_cast<uint8_t>(i));
            sc.events           = makeEvents(sc.seed, sc.ticks, false);
            if (sub == 3u) {
                // Guarantee a contact event on tick 2 so contact_without_sound fires
                sc.events[2].action = 2u;
            }
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 7: HUD overlap / out-of-safe-area / low WCAG contrast (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id        = "def_hud_" + std::to_string(i);
            sc.category         = "defect_hud_overlap_contrast";
            sc.capability_flags = AE_CAP_BIT_TEXT_UI | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.seed             = 60700ULL + i * 37ULL;
            sc.ticks            = 12u;
            sc.baseline_config  = clean_cfg;
            const uint8_t sub   = (i < 4u) ? 0u : ((i < 7u) ? 1u : 2u);
            sc.candidate_config = makeCfg(7u, sub, static_cast<uint8_t>(i));
            sc.events           = makeEvents(sc.seed, sc.ticks, false);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 8: Corrupt save / migration failure / post-migrate drift (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id               = "def_save_mig_" + std::to_string(i);
            sc.category                = "defect_corrupt_save_migrate";
            sc.capability_flags        = AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.check_save_migrate      = true;
            sc.seed                    = 60800ULL + i * 41ULL;
            sc.ticks                   = 12u;
            sc.baseline_config         = clean_cfg;
            sc.candidate_config        = (i >= 8u) ? makeCfg(8u, static_cast<uint8_t>(i - 8u)) : clean_cfg;
            sc.data_pack               = {0x80u, static_cast<uint8_t>(i)};
            sc.events                  = makeEvents(sc.seed, sc.ticks, false);
            sc.save_expected_tick      = 10u;
            sc.save_post_migrate_ticks = 15u;
            sc.save_file_bytes         = buildValidV1Lss2Save("r3a_ref_v3", sc.seed, sc.save_expected_tick,
                                                              sc.candidate_config, sc.data_pack);
            if (i < 2u) {
                sc.save_file_bytes[0] = 'X'; // bad magic
            } else if (i < 4u) {
                sc.save_file_bytes.back() ^= 0x01u; // 1-bit payload checksum flip
            } else if (i < 6u) {
                sc.save_file_bytes.resize(sc.save_file_bytes.size() - 12u); // truncated
            } else if (i < 8u) {
                // Re-encode with unsupported schema_version = 99
                ae::core::SaveContainerData bad_s;
                bad_s.container_format  = ae::core::SaveContainerFormat::Lss2;
                bad_s.game_identity     = "r3a_ref_v3 3.1.0";
                bad_s.schema_version    = 99u;
                bad_s.game_id_hash      = ae::core::computeSaveGameIdHash("r3a_ref_v3");
                bad_s.config_xxh3_64    = ae::core::xxh3_64(sc.candidate_config.data(), sc.candidate_config.size(), 0ULL);
                bad_s.data_pack_xxh3_64 = ae::core::xxh3_64(sc.data_pack.data(), sc.data_pack.size(), 0ULL);
                bad_s.seed              = sc.seed;
                bad_s.tick              = 10u;
                bad_s.payload.assign(16u, 0xABu);
                sc.save_file_bytes      = ae::core::encodeSaveLss2(bad_s);
            }
            // i == 8, 9 use kModeMigrateDrift -> valid LSS2 container, but post-migrate state drifts!
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 9: Genre-neutral 3D mesh topology & degenerate/NaN/Inf frame integrity defects (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id        = "def_geo_frame_" + std::to_string(i);
            sc.category         = "defect_geo_and_frame_integrity";
            sc.capability_flags = AE_CAP_BIT_3D_SCENE | AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.seed             = 60900ULL + i * 43ULL;
            sc.ticks            = 10u;
            sc.baseline_config  = clean_cfg;
            sc.candidate_config = clean_cfg;
            sc.events           = makeEvents(sc.seed, sc.ticks, false);

            if (i == 0u) {
                sc.mesh_aemesh_bytes = lowpoly_cube_bytes; // 12-tri cube
            } else if (i == 1u) {
                sc.mesh_aemesh_bytes = lowpoly_sphere_bytes; // < 5000 tris
            } else if (i == 2u) {
                sc.mesh_aemesh_bytes = deg_mesh_bytes; // degenerate triangle
            } else if (i < 5u) {
                // Solid degenerate frames (CE-1 black/white/gray)
                sc.mesh_aemesh_bytes  = good_mesh_bytes;
                sc.has_override_frame = true;
                sc.override_frame     = makeSolidFrame(128u, 128u, (i == 3u) ? 0u : 255u);
            } else if (i < 8u) {
                // Linear gradient degenerate frames (CE-1)
                sc.mesh_aemesh_bytes  = good_mesh_bytes;
                sc.has_override_frame = true;
                sc.override_frame     = makeLinearGradientFrame(128u, 128u, static_cast<uint8_t>(i * 3u));
            } else {
                // Non-finite NaN/Inf pixel telemetry
                sc.mesh_aemesh_bytes  = good_mesh_bytes;
                sc.has_override_frame = true;
                sc.override_frame     = makeCheckerFrame(128u, 128u, 64, 64, 6, true, static_cast<uint8_t>(i));
                if (i == 8u) sc.override_frame.nan_pixels = 3u;
                else         sc.override_frame.inf_pixels = 2u;
            }
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        // Cat 10: Invariant violation / AE_EXEC_ERROR / broken snapshot restore (10)
        for (uint32_t i = 0; i < 10u; ++i) {
            AuditSampleConfig sc;
            sc.sample_id        = "def_inv_exec_snap_" + std::to_string(i);
            sc.category         = "defect_invariant_exec_error";
            sc.capability_flags = AE_CAP_BIT_CUSTOM_INVARIANTS;
            sc.seed             = 61000ULL + i * 47ULL;
            sc.ticks            = 16u;
            sc.baseline_config  = clean_cfg;
            const uint8_t sub   = (i < 4u) ? 0u : ((i < 7u) ? 1u : 2u);
            sc.candidate_config = makeCfg(9u, sub, static_cast<uint8_t>(3u + (i % 8u)));
            sc.events           = makeEvents(sc.seed, sc.ticks, false);
            report.record(evaluateAuditSample(ref_plugin, ref_plugin, sc), true);
        }

        report.finalize();
        std::cout << "  [Audit 300/100] total=" << report.total_samples
                  << " normal=" << report.normal_total << " (TN=" << report.tn << ", FP=" << report.fp << ")"
                  << " defect=" << report.defect_total << " (TP=" << report.tp << ", FN=" << report.fn << ")"
                  << " FP_rate=" << (report.fp_rate * 100.0) << "% FN_rate=" << (report.fn_rate * 100.0) << "%"
                  << " total_ms=" << report.total_ms
                  << " verdicts_sha256=" << report.verdicts_sha256.substr(0, 16) << "...\n";

        require(report.total_samples == 400u, "expected 400 total samples");
        require(report.normal_total == 300u, "expected 300 normal samples");
        require(report.defect_total == 100u, "expected 100 defect samples");
        require(report.fp == 0u, "FALSE POSITIVE > 0! count=" + std::to_string(report.fp));
        require(report.fn <= 5u, "FALSE NEGATIVE > 5! count=" + std::to_string(report.fn));

        metrics["weapon_3_audit_300_100"] = report.toJson();
        std::cout << "[PASS] Weapon 3 Statistical Audit (FP=" << report.fp << "/300 [0.0%], FN="
                  << report.fn << "/100 [" << (report.fn_rate * 100.0) << "%])\n";
    }

    if (!out_json.empty()) {
        fs::path op(out_json);
        if (op.has_parent_path()) fs::create_directories(op.parent_path());
        std::ofstream f(op, std::ios::binary | std::ios::trunc);
        f << metrics.dump(2) << "\n";
        require(static_cast<bool>(f), "failed writing --out-json: " + out_json);
    }

    fs::remove_all(work_dir);
    std::cout << "ALL_R3A_AI_WEAPONS_PASSED=1\n";
    return 0;
}
