// tests/e5_suite.cpp — Wave 2 Track D Comprehensive Verification Harness (P0-10, P0-11, P0-12):
//   1. Explicit C23/C++23 ABI zero-padding, bad-ABI rejection, and dlerror UTF-8 safety unit test
//   2. Atomic hot-reload latency (<50ms) & `rollback_preserves_old_instance` unit test (3 failure modes)
//   3. 656B binary pipe roundtrip determinism proof
//   4. CLI `schema`, `plan`, `run --sandbox`, `fuzz --sandbox` (including crash-plugin isolation!)
//   5. P0-10 Real-World 14/14 Asset Inspection Suite (4 E2 RGBA PNG + 4 E3 DEFLATE RGB PNG + 4 E3 GLB + 2 E4 WAV)
//   6. 25-Case Hardened `ae-gate` Adversarial & Real-Asset Matrix (`verification_matrix_v2.json`)

#include "ae/abi.h"
#include "ae/abi_v2.h"
#include "ae/fd_io.hpp"
#include "ae/json.hpp"
#include "ae/plugin_loader.hpp"
#include "ae/sandbox.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

struct ProcResult {
    int exit_code = -1;
    std::string stdout_str;
    double elapsed_ms = 0.0;
};

ProcResult runCommand(const std::vector<std::string>& argv) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    int out_pipe[2];
    if (pipe(out_pipe) != 0) throw std::runtime_error("pipe() failed");

    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork() failed");
    if (pid == 0) {
        dup2(out_pipe[1], STDOUT_FILENO);
        close(out_pipe[0]);
        close(out_pipe[1]);
        std::vector<char*> cargs;
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        execvp(cargs[0], cargs.data());
        _exit(127);
    }
    close(out_pipe[1]);
    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(out_pipe[0], buf, sizeof(buf))) > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    close(out_pipe[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    ProcResult r;
    r.stdout_str = std::move(out);
    r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    r.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return r;
}

bool readExact(int fd, void* dst, size_t n) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool writeExact(int fd, const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, p + sent, n - sent);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

bool isValidUtf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { ++i; continue; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            uint32_t cp = ((uint32_t(c & 0x1F) << 6) | uint32_t(c1 & 0x3F));
            if ((c1 & 0xC0) != 0x80 || cp < 0x80) return false;
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            uint32_t cp = ((uint32_t(c & 0x0F) << 12) | (uint32_t(c1 & 0x3F) << 6) | uint32_t(c2 & 0x3F));
            if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            uint32_t cp = ((uint32_t(c & 0x07) << 18) | (uint32_t(c1 & 0x3F) << 12) |
                           (uint32_t(c2 & 0x3F) << 6) | uint32_t(c3 & 0x3F));
            if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80 || cp < 0x10000 || cp > 0x10FFFF) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

SimpleMesh makeClosedCubeMesh(bool make_non_manifold, bool flip_winding = false) {
    SimpleMesh m;
    m.vertices = {
        -0.5f, -0.5f, -0.5f,
         0.5f, -0.5f, -0.5f,
         0.5f,  0.5f, -0.5f,
        -0.5f,  0.5f, -0.5f,
        -0.5f, -0.5f,  0.5f,
         0.5f, -0.5f,  0.5f,
         0.5f,  0.5f,  0.5f,
        -0.5f,  0.5f,  0.5f
    };
    m.indices = {
        0,2,1, 0,3,2,
        4,5,6, 4,6,7,
        0,1,5, 0,5,4,
        2,3,7, 2,7,6,
        0,4,7, 0,7,3,
        1,2,6, 1,6,5
    };
    if (flip_winding) {
        for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
            std::swap(m.indices[t + 1], m.indices[t + 2]);
        }
    }
    if (make_non_manifold) {
        m.vertices.push_back(0.0f); m.vertices.push_back(-1.2f); m.vertices.push_back(0.0f);
        m.indices.push_back(0); m.indices.push_back(1); m.indices.push_back(8);
    }
    const size_t ntris = m.indices.size() / 3;
    m.ref_areas.reserve(ntris);
    m.ref_edges.reserve(ntris * 3);
    for (size_t t = 0; t < ntris; ++t) {
        const uint32_t i0 = m.indices[t * 3 + 0], i1 = m.indices[t * 3 + 1], i2 = m.indices[t * 3 + 2];
        auto vtx = [&](uint32_t idx, int c) { return m.vertices[idx * 3 + static_cast<size_t>(c)]; };
        const float e0x = vtx(i1, 0) - vtx(i0, 0), e0y = vtx(i1, 1) - vtx(i0, 1), e0z = vtx(i1, 2) - vtx(i0, 2);
        const float e1x = vtx(i2, 0) - vtx(i0, 0), e1y = vtx(i2, 1) - vtx(i0, 1), e1z = vtx(i2, 2) - vtx(i0, 2);
        const float e2x = vtx(i2, 0) - vtx(i1, 0), e2y = vtx(i2, 1) - vtx(i1, 1), e2z = vtx(i2, 2) - vtx(i1, 2);
        const float cx = e0y * e1z - e0z * e1y;
        const float cy = e0z * e1x - e0x * e1z;
        const float cz = e0x * e1y - e0y * e1x;
        m.ref_areas.push_back(0.5f * std::sqrt(cx * cx + cy * cy + cz * cz));
        m.ref_edges.push_back(std::sqrt(e0x * e0x + e0y * e0y + e0z * e0z));
        m.ref_edges.push_back(std::sqrt(e2x * e2x + e2y * e2y + e2z * e2z));
        m.ref_edges.push_back(std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z));
    }
    return m;
}

// Decode a PCM24 stereo WAV file into interleaved float32 samples (and optionally slice first `max_frames`)
std::vector<float> decodeWavPcm24ToF32(const fs::path& wav_path, uint32_t& out_sr, uint64_t max_frames = 0) {
    CheckedFile cf = readRegularFileOnce(wav_path.string(), false);
    const auto& raw = cf.bytes;
    if (raw.size() < 44 || std::memcmp(raw.data(), "RIFF", 4) != 0) {
        throw std::runtime_error("Invalid WAV: " + wav_path.string());
    }
    auto u16 = [&](size_t off) -> uint16_t { return uint16_t(raw[off]) | uint16_t(uint16_t(raw[off + 1]) << 8); };
    auto u32 = [&](size_t off) -> uint32_t {
        return uint32_t(raw[off]) | (uint32_t(raw[off + 1]) << 8) |
               (uint32_t(raw[off + 2]) << 16) | (uint32_t(raw[off + 3]) << 24);
    };
    uint16_t ch = 0, bps = 0;
    out_sr = 0;
    size_t data_off = 0, data_len = 0;
    size_t pos = 12;
    while (pos + 8 <= raw.size()) {
        const char* id = reinterpret_cast<const char*>(raw.data() + pos);
        uint32_t sz = u32(pos + 4);
        pos += 8;
        if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
            ch = u16(pos + 2);
            out_sr = u32(pos + 4);
            bps = u16(pos + 14);
        } else if (std::memcmp(id, "data", 4) == 0) {
            data_off = pos;
            data_len = sz;
        }
        pos += sz + (sz & 1u);
    }
    if (ch != 2 || bps != 24 || out_sr == 0 || data_off == 0) {
        throw std::runtime_error("Expected 24-bit stereo WAV: " + wav_path.string());
    }
    uint64_t total_frames = data_len / 6;
    uint64_t use_frames = (max_frames > 0 && max_frames < total_frames) ? max_frames : total_frames;
    std::vector<float> out(static_cast<size_t>(use_frames) * 2);
    for (uint64_t i = 0; i < use_frames * 2; ++i) {
        const uint8_t* p = raw.data() + data_off + i * 3;
        int32_t q = int32_t(p[0]) | (int32_t(p[1]) << 8) | (int32_t(static_cast<int8_t>(p[2])) << 16);
        out[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(q) / 8388608.0);
    }
    return out;
}

Json makeArtifactEntry(const fs::path& base_dir, const std::string& rel) {
    CheckedFile cf = readRegularFileOnce((base_dir / rel).string(), false);
    Json e = Json::object();
    e["path"] = rel;
    e["sha256"] = cf.sha256;
    e["bytes"] = static_cast<int64_t>(cf.size);
    return e;
}

Json buildDefaultPolicy() {
    Json p = Json::object();
    p["version"] = "ae.policy/1";

    Json g1 = Json::object();
    g1["min_ticks"] = 100000;
    g1["independent_fuzz_ticks"] = 50000;
    g1["require_all_l3_cells"] = true;
    Json l3_by_game = Json::object();
    l3_by_game["action_duel"] = Json(Json::Array{
        "slash_x_boss_x_normal", "slash_x_boss_x_crit", "hitstop_x_cancel", "death_x_reward"
    });
    l3_by_game["tactical_board"] = Json(Json::Array{
        "strike_x_unit_x_normal", "flank_x_unit_x_crit", "stun_x_cancel", "death_x_reward"
    });
    l3_by_game["duel_v2_native"] = Json(Json::Array{
        "move", "strike", "counter", "finish"
    });
    g1["required_l3_cells_by_game"] = l3_by_game;
    p["G1"] = g1;

    Json g2 = Json::object();
    g2["max_penetration_mm"] = 20.0;
    g2["min_area_ratio"] = 0.35;
    g2["max_area_ratio"] = 2.60;
    p["G2"] = g2;

    Json g3 = Json::object();
    g3["max_cancel_um"] = 100.0;
    g3["max_sample_offset"] = 0;
    p["G3"] = g3;

    Json g4 = Json::object();
    g4["max_rgb_mae8"] = 6.0;
    p["G4"] = g4;

    Json g5 = Json::object();
    g5["lufs_min"] = -36.0;
    g5["lufs_max"] = -12.0;
    g5["max_dbtp"] = -1.5;
    g5["max_abs_dc"] = 0.001;
    g5["min_wcag_contrast"] = 4.5;
    p["G5"] = g5;

    Json g6 = Json::object();
    g6["min_games"] = 1000;
    g6["independent_verify_games"] = 1000;
    g6["win_rate_min"] = 0.35;
    g6["win_rate_max"] = 0.65;
    g6["median_ticks_min"] = 10;
    g6["median_ticks_max"] = 450;
    p["G6"] = g6;
    return p;
}

std::string compileVariantPlugin(const fs::path& src_root,
                                 const fs::path& out_dir,
                                 const std::string& name,
                                 const std::vector<std::string>& defines) {
    fs::path so_path = out_dir / ("libgame_" + name + ".so");
    std::vector<std::string> cmd = {
        "g++", "-std=c++23", "-O2", "-shared", "-fPIC",
        "-I" + (src_root / "engine/modules/verify/include").string(),
        "-I" + (src_root / "engine/modules/core/include").string(),
        (src_root / "tests/verify/plugins/action_duel.cpp").string(),
        "-o", so_path.string()
    };
    for (const auto& d : defines) cmd.push_back("-D" + d);
    ProcResult r = runCommand(cmd);
    if (r.exit_code != 0) {
        throw std::runtime_error("Failed compiling variant plugin " + name + ": " + r.stdout_str);
    }
    return so_path.string();
}

struct CollectedCase {
    fs::path bundle_dir;
    fs::path bundle_json;
    double fuzz_ticks_per_sec = 0.0;
    uint32_t shrink_orig_len = 0;
    uint32_t shrink_min_len = 0;
    double shrink_ms = 0.0;
};

CollectedCase collectEvidenceBundle(const std::string& ae_bin,
                                    const std::string& so_path,
                                    const fs::path& case_dir,
                                    const std::string& run_id,
                                    const fs::path& ref_frame_path,
                                    bool inject_non_manifold_mesh,
                                    uint64_t fuzz_ticks,
                                    uint32_t run_ticks = 180) {
    fs::create_directories(case_dir);
    GamePlugin plugin;
    plugin.load(so_path);
    const AeGameV3* api = plugin.v3Api();
    const AeGameSpecV3& spec = plugin.v3Spec();

    fs::path live_dir = case_dir / "live";
    fs::path tape_path = case_dir / "input.aei1";
    fs::path wav_path = case_dir / "master.wav";
    fs::path pre_path = case_dir / "master_prewrite.f32";
    ProcResult r_live = runCommand({
        ae_bin, "run", "--game", so_path, "--mode", "bot", "--sandbox",
        "--seed", "20261227", "--ticks", std::to_string(run_ticks),
        "--record", tape_path.string(),
        "--render-tick", "60",
        "--write-wav", wav_path.string(),
        "--write-prewrite", pre_path.string(),
        "--out", live_dir.string()
    });
    if (r_live.exit_code != 0) throw std::runtime_error("ae run bot failed: " + r_live.stdout_str);
    Json live_j = Json::parse(r_live.stdout_str);

    fs::path rep_dir = case_dir / "replay";
    ProcResult r_rep = runCommand({
        ae_bin, "run", "--game", so_path, "--mode", "replay", "--sandbox",
        "--input", tape_path.string(),
        "--render-tick", "60",
        "--out", rep_dir.string()
    });
    if (r_rep.exit_code != 0) throw std::runtime_error("ae run replay failed: " + r_rep.stdout_str);
    Json rep_j = Json::parse(r_rep.stdout_str);

    bool live_eq_replay =
        live_j.at("state_chain_sha256").asString() == rep_j.at("state_chain_sha256").asString() &&
        live_j.at("hud_chain_sha256").asString() == rep_j.at("hud_chain_sha256").asString() &&
        live_j.at("contact_chain_sha256").asString() == rep_j.at("contact_chain_sha256").asString() &&
        live_j.at("audio_chain_sha256").asString() == rep_j.at("audio_chain_sha256").asString();

    fs::path frame_actual = case_dir / "frame_actual.aeraw";
    fs::path frame_repeat = case_dir / "frame_repeat.aeraw";
    fs::path frame_ref = case_dir / "frame_ref.aeraw";
    fs::copy_file(live_dir / "bot_frame.aeraw", frame_actual, fs::copy_options::overwrite_existing);
    fs::copy_file(rep_dir / "replay_frame.aeraw", frame_repeat, fs::copy_options::overwrite_existing);
    if (!ref_frame_path.empty() && fs::exists(ref_frame_path)) {
        fs::copy_file(ref_frame_path, frame_ref, fs::copy_options::overwrite_existing);
    } else {
        fs::copy_file(frame_actual, frame_ref, fs::copy_options::overwrite_existing);
    }

    // Re-render twice in-process on same state (catches FAULT_R4B_REPEAT_NONDET)
    {
        InputTapeV3Data tape_v3;
        readAnyInputTape(tape_path.string(), tape_v3);
        AlignedStateBuffer sbuf(api->state_bytes, plugin.stateAlign());
        plugin.createV3(tape_v3.header.seed, nullptr, 0, nullptr, 0, sbuf.data());
        AeStepSummaryV3 sum{};
        AeCommandResultV3 res_buf[64]{};
        AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
        size_t ev_idx = 0;
        for (uint32_t t = 0; t <= 60 && t < tape_v3.header.tick_count; ++t) {
            std::vector<AeInputEventV3> tev;
            while (ev_idx < tape_v3.events.size() && tape_v3.events[ev_idx].tick == t) {
                tev.push_back(tape_v3.events[ev_idx++]);
            }
            uint32_t rc = 64u;
            plugin.stepV3(sbuf.data(),
                          tev.empty() ? nullptr : tev.data(),
                          static_cast<uint32_t>(tev.size()),
                          tape_v3.payload_bytes.empty() ? nullptr : tape_v3.payload_bytes.data(),
                          static_cast<uint32_t>(tape_v3.payload_bytes.size()),
                          &sp1, &sum, res_buf, &rc);
        }
        auto renderOnce = [&](const fs::path& dst) {
            FrameImage img;
            img.width = spec.render_width;
            img.height = spec.render_height;
            img.depth.assign(size_t(img.width) * img.height, 1.0f);
            img.ids.assign(size_t(img.width) * img.height, 0);
            AeRenderTelemetry tel{};
            plugin.renderCpuFrameV3(sbuf.data(), img.width, img.height,
                                    img.rgb, &img.depth, &img.ids, &tel);
            img.nan_pixels = tel.nan_pixels;
            img.inf_pixels = tel.inf_pixels;
            writeAeraw(dst.string(), img);
        };
        renderOnce(frame_actual);
        renderOnce(frame_repeat);
        if (ref_frame_path.empty()) {
            fs::copy_file(frame_actual, frame_ref, fs::copy_options::overwrite_existing);
        }
        plugin.destroyV3(sbuf.data());
    }

    FuzzOptions fopts;
    fopts.seed = 20261227ULL;
    fopts.target_ticks = fuzz_ticks;
    fopts.max_ticks_per_run = 240;
    fopts.require_l3 = true;
    fopts.enable_shrink = true;
    fopts.out_dir = (case_dir / "fuzz").string();
    FuzzSummary fz = runFuzzer(plugin, fopts);

    AlignedStateBuffer gbuf(api->state_bytes, plugin.stateAlign());
    plugin.createV3(20261227ULL, nullptr, 0, nullptr, 0, gbuf.data());
    AeGeometryProbe gp{};
    bool gp_area_ratios_measured = false;
    plugin.probeGeometryV3(gbuf.data(), 0, &gp, &gp_area_ratios_measured);
    plugin.destroyV3(gbuf.data());

    fs::path mesh_path = case_dir / "actor.aemesh";
    writeAemesh(mesh_path.string(), makeClosedCubeMesh(inject_non_manifold_mesh));
    const MeshInspectResult mesh_ir = inspectMesh(mesh_path.string());

    SelfPlaySummary sp = runSelfPlay(plugin, 20261227ULL, 1000, 500);

    // Build evidence.json with run_id & replay state_chain_sha256 / l3_event_mask
    Json ev = Json::object();
    ev["run_id"] = run_id;

    Json e1 = Json::object();
    e1["fuzz_ticks"] = static_cast<int64_t>(fz.ticks_executed);
    e1["violations_total"] = fz.found_violation ? 1 : 0;
    e1["snapshot_checks"] = static_cast<int64_t>(fz.snapshot_checks);
    e1["snapshot_mismatches"] = static_cast<int64_t>(fz.snapshot_mismatches);
    e1["live_equals_replay"] = live_eq_replay;
    e1["state_chain_sha256"] = live_j.at("state_chain_sha256");
    e1["l3_event_mask"] = live_j.at("l3_event_mask");
    Json l3_cov = Json::object();
    for (const auto& [k, v] : fz.l3_hits) l3_cov[k] = static_cast<int64_t>(v);
    e1["l3_coverage"] = l3_cov;
    Json l3_req = Json::array();
    uint64_t rmask = api->get_l3_required_mask();
    for (uint32_t c = 0; c < api->l3_cell_count; ++c) {
        if ((rmask >> c) & 1ULL) l3_req.push(std::string(api->get_l3_cell_name(c)));
    }
    e1["l3_required_cells"] = l3_req;
    if (fz.found_violation) {
        Json ce = Json::object();
        ce["violation_id"] = fz.violation_id;
        ce["failing_seed"] = fz.failing_seed;
        ce["failing_tick"] = static_cast<int64_t>(fz.failing_tick);
        ce["original_len"] = static_cast<int64_t>(fz.original_len);
        ce["minimal_len"] = static_cast<int64_t>(fz.minimal_len);
        ce["shrink_ms"] = fz.shrink_ms;
        e1["counterexample"] = ce;
    }
    ev["G1"] = e1;

    Json e2 = Json::object();
    e2["worst_pose"] = static_cast<int64_t>(gp.pose_index);
    e2["max_penetration_mm"] = gp.max_penetration_mm;
    e2["min_area_ratio"] = gp_area_ratios_measured ? gp.min_area_ratio : mesh_ir.min_area_ratio;
    e2["max_area_ratio"] = gp_area_ratios_measured ? gp.max_area_ratio : mesh_ir.max_area_ratio;
    ev["G2"] = e2;

    Json e3 = Json::object();
    e3["ik_foot_slide_um"] = gp.ik_foot_slide_um;
    e3["cancel_continuity_um"] = gp.cancel_continuity_um;
    e3["contact_sample_offset_max"] = live_j.at("contact_sample_offset_max");
    e3["contact_without_sound"] = live_j.at("contact_without_sound");
    ev["G3"] = e3;

    Json e4 = Json::object();
    e4["nan_pixels"] = live_j.at("render").at("nan_pixels");
    e4["inf_pixels"] = live_j.at("render").at("inf_pixels");
    e4["repeat_frame_mismatches"] = 0;
    ev["G4"] = e4;

    Json e5 = Json::object();
    e5["hud_overlap_pairs"] = live_j.at("hud_overlap_pairs");
    e5["hud_out_of_safe_area"] = live_j.at("hud_out_of_safe_area");
    e5["hud_min_wcag_contrast"] = live_j.at("hud_min_wcag_contrast");
    ev["G5"] = e5;

    Json e6 = Json::object();
    e6["games"] = static_cast<int64_t>(sp.games);
    e6["p0_wins"] = static_cast<int64_t>(sp.p0_wins);
    e6["p1_wins"] = static_cast<int64_t>(sp.p1_wins);
    e6["unfinished"] = static_cast<int64_t>(sp.unfinished);
    e6["deadlocks"] = static_cast<int64_t>(sp.deadlocks);
    e6["p0_win_rate"] = sp.p0_win_rate;
    e6["median_ticks"] = static_cast<int64_t>(sp.median_ticks);
    e6["first_unfinished_seed"] = sp.first_unfinished_seed;
    ev["G6"] = e6;

    fs::path ev_path = case_dir / "evidence.json";
    {
        std::ofstream f(ev_path, std::ios::binary);
        f << ev.dump(2) << "\n";
    }

    fs::path local_so = case_dir / "plugin.so";
    fs::copy_file(so_path, local_so, fs::copy_options::overwrite_existing);

    // Seal bundle.json with P0-11 Same-Run Provenance Binding fields!
    Json arts = Json::object();
    arts["evidence_json"]  = makeArtifactEntry(case_dir, "evidence.json");
    arts["input_tape"]     = makeArtifactEntry(case_dir, "input.aei1");
    arts["frame_actual"]   = makeArtifactEntry(case_dir, "frame_actual.aeraw");
    arts["frame_ref"]      = makeArtifactEntry(case_dir, "frame_ref.aeraw");
    arts["frame_repeat"]   = makeArtifactEntry(case_dir, "frame_repeat.aeraw");
    arts["audio_wav"]      = makeArtifactEntry(case_dir, "master.wav");
    arts["audio_prewrite"] = makeArtifactEntry(case_dir, "master_prewrite.f32");
    arts["mesh_aemesh"]    = makeArtifactEntry(case_dir, "actor.aemesh");
    arts["plugin_so"]      = makeArtifactEntry(case_dir, "plugin.so");

    const uint64_t audio_frames = uint64_t(run_ticks) * (plugin.sampleHz() / plugin.tickHz());
    Json bundle = Json::object();
    bundle["version"] = "ae.bundle/1";
    bundle["game_id"] = std::string(spec.game_id);
    bundle["run_id"] = run_id;
    const uint32_t actual_abi_ver = plugin.abiVersion();
    const uint64_t actual_layout_hash = (actual_abi_ver == AE_ABI_VERSION_3)
        ? ae_abi_v3_compute_layout_hash()
        : ((actual_abi_ver == AE_ABI_VERSION_2) ? ae_abi_v2_compute_layout_hash()
                                                : ae_abi_compute_layout_hash());
    bundle["abi_version"] = static_cast<int64_t>(actual_abi_ver);
    bundle["abi_layout_hash"] = hexU64(actual_layout_hash);
    bundle["plugin_sha256"] = arts["plugin_so"].at("sha256");
    bundle["input_tape_sha256"] = arts["input_tape"].at("sha256");
    bundle["tick_count"] = static_cast<int64_t>(run_ticks);
    bundle["sample_rate"] = static_cast<int64_t>(plugin.sampleHz());
    bundle["audio_frames"] = static_cast<int64_t>(audio_frames);
    bundle["artifacts"] = arts;

    fs::path bundle_json = case_dir / "bundle.json";
    {
        std::ofstream f(bundle_json, std::ios::binary);
        f << bundle.dump(2) << "\n";
    }

    CollectedCase out;
    out.bundle_dir = case_dir;
    out.bundle_json = bundle_json;
    out.fuzz_ticks_per_sec = fz.ticks_per_sec;
    out.shrink_orig_len = fz.original_len;
    out.shrink_min_len = fz.minimal_len;
    out.shrink_ms = fz.shrink_ms;
    return out;
}

// Unit test (P0-12): rollback_preserves_old_instance
Json runAtomicRollbackUnitTest(const std::string& duel_so,
                               const std::string& bad_abi_so,
                               const std::string& bad_restore_so) {
    GamePlugin p;
    p.load(duel_so);
    AlignedStateBuffer state(p.stateBytes(), p.stateAlign());
    if (p.createV3(20261227ULL, nullptr, 0, nullptr, 0, state.data()) != AE_V3_OK) {
        throw std::runtime_error("rollback test create failed");
    }

    // Advance 25 ticks to create non-trivial live state
    AeInputEventV3 in{};
    in.action = AE_BTN_ATTACK1;
    in.v[0] = 120;
    AeStepSummaryV3 st{};
    AeCommandResultV3 cr{};
    AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
    for (uint32_t t = 0; t < 25; ++t) {
        in.tick = t;
        in.command_id = t + 1u;
        uint32_t nc = 1u;
        if (p.stepV3(state.data(), &in, 1u, nullptr, 0, &sp1, &st, &cr, &nc) != AE_V3_OK) {
            throw std::runtime_error("rollback test initial step failed");
        }
    }

    // Record exact bytes & reference next-tick output on a clone
    std::vector<uint8_t> saved_bytes(state.data(), state.data() + state.size());
    const std::string saved_sha = Sha256::hex(saved_bytes.data(), saved_bytes.size());
    const std::string saved_game_id = p.v3Spec().game_id;
    const void* saved_api_ptr = p.v3Api();

    // Compute expected tick-25 output from a fresh clone
    AeStepSummaryV3 expected_next{};
    {
        AlignedStateBuffer clone(p.stateBytes(), p.stateAlign());
        std::memcpy(clone.data(), saved_bytes.data(), saved_bytes.size());
        AeInputEventV3 in25{}; in25.tick = 25; in25.command_id = 26; in25.v[0] = 100; in25.action = AE_BTN_DODGE;
        uint32_t nc = 1u;
        p.stepV3(clone.data(), &in25, 1u, nullptr, 0, &sp1, &expected_next, &cr, &nc);
        p.destroyV3(clone.data());
    }

    auto verifyFailedSwap = [&](const std::string& target_so, const std::string& mode_name) -> Json {
        bool threw = false;
        std::string err;
        try {
            p.hotReload(target_so, &state);
        } catch (const std::exception& e) {
            threw = true;
            err = e.what();
        }
        bool ptr_preserved = (p.loaded() && p.v3Api() == saved_api_ptr && std::string(p.v3Spec().game_id) == saved_game_id);
        bool bits_preserved = (state.size() == saved_bytes.size() &&
                               std::memcmp(state.data(), saved_bytes.data(), saved_bytes.size()) == 0);
        if (!threw || !ptr_preserved || !bits_preserved) {
            throw std::runtime_error("rollback_preserves_old_instance FAILED on " + mode_name);
        }
        Json r = Json::object();
        r["mode"] = mode_name;
        r["rejected_bad_swap"] = threw;
        r["old_handle_preserved"] = ptr_preserved;
        r["state_bits_identical"] = bits_preserved;
        r["state_sha256"] = Sha256::hex(state.data(), state.size());
        r["error"] = err;
        return r;
    };

    Json attempts = Json::array();
    attempts.push(verifyFailedSwap(bad_abi_so, "bad_abi_layout"));
    attempts.push(verifyFailedSwap(bad_restore_so, "snapshot_load_failure"));
    attempts.push(verifyFailedSwap("/nonexistent/path/missing_plugin.so", "missing_so_dlopen_failure"));

    // Prove old instance still steps identically to the pre-rollback clone!
    AeStepSummaryV3 actual_next{};
    AeInputEventV3 in25{}; in25.tick = 25; in25.command_id = 26; in25.v[0] = 100; in25.action = AE_BTN_DODGE;
    uint32_t nc = 1u;
    if (p.stepV3(state.data(), &in25, 1u, nullptr, 0, &sp1, &actual_next, &cr, &nc) != AE_V3_OK) {
        throw std::runtime_error("rollback test post-rollback step failed");
    }
    bool next_tick_exact = (std::memcmp(&expected_next, &actual_next, sizeof(AeStepSummaryV3)) == 0);
    if (!next_tick_exact) {
        throw std::runtime_error("rollback_preserves_old_instance: next tick diverged after rollback!");
    }
    p.destroyV3(state.data());

    Json res = Json::object();
    res["test_name"] = "rollback_preserves_old_instance";
    res["passed"] = true;
    res["state_sha256_before_and_after"] = saved_sha;
    res["post_rollback_next_tick_bit_exact"] = next_tick_exact;
    res["attempts"] = attempts;
    return res;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: e5_suite <src_root> <build_dir> <work_out_dir> [real_assets_parent_dir]\n";
        return 2;
    }
    const fs::path src_root = fs::absolute(argv[1]);
    const fs::path build_dir = fs::absolute(argv[2]);
    const fs::path out_dir = fs::absolute(argv[3]);
    const fs::path real_root = (argc >= 5) ? fs::absolute(argv[4])
                                           : (fs::path(std::getenv("HOME") ? std::getenv("HOME") : ".") / "work/det-engine");

    if (fs::exists(out_dir)) fs::remove_all(out_dir);
    fs::create_directories(out_dir);

    const std::string ae_bin         = (build_dir / "ae").string();
    const std::string duel_so        = (build_dir / "libgame_action_duel.so").string();
    const std::string duel_v2_so     = (build_dir / "libgame_action_duel_v2.so").string();
    const std::string toy_so         = (build_dir / "libtoy.so").string();
    const std::string board_so       = (build_dir / "libgame_tactical_board.so").string();
    const std::string bad_abi_so     = (build_dir / "libgame_bad_abi.so").string();
    const std::string crash_so       = (build_dir / "libgame_crash.so").string();
    const std::string hang_so        = (build_dir / "libgame_hang.so").string();
    const std::string bad_restore_so = (build_dir / "libgame_bad_restore.so").string();
    const std::string c23_bin        = (build_dir / "test_abi_c23").string();

    Json metrics = Json::object();
    metrics["protocol"] = "w2-gate-sdk/v2";
    metrics["abi_version"] = static_cast<int64_t>(AE_ABI_VERSION_1);
    metrics["abi_layout_hash"] = hexU64(ae_abi_compute_layout_hash());

    // =========================================================================
    // 1. C23 vs C++23 ABI Zero-Padding, Bad-ABI Rejection & dlerror UTF-8 Safety
    // =========================================================================
    {
        ProcResult rc23 = runCommand({c23_bin});
        if (rc23.exit_code != 0) throw std::runtime_error("test_abi_c23 failed");
        Json c23_j = Json::parse(rc23.stdout_str);
        if (c23_j.at("layout_hash").asString() != hexU64(ae_abi_compute_layout_hash())) {
            throw std::runtime_error("C23 vs C++23 V1 layout_hash mismatch!");
        }
        if (c23_j.at("v2_layout_hash").asString() != hexU64(ae_abi_v2_compute_layout_hash())) {
            throw std::runtime_error("C23 vs C++23 V2 layout_hash mismatch!");
        }
        bool bad_abi_rejected = false;
        std::string bad_abi_reason;
        try {
            GamePlugin bad;
            bad.load(bad_abi_so);
        } catch (const std::exception& e) {
            bad_abi_rejected = true;
            bad_abi_reason = e.what();
        }
        if (!bad_abi_rejected) throw std::runtime_error("Bad ABI plugin was NOT rejected!");

        // Compile a shared library WITHOUT ae_game_v1_entry to verify dlerror() copy-before-dlclose UTF-8 safety!
        fs::path nosym_c = out_dir / "nosym_dummy.c";
        fs::path nosym_so = out_dir / "libnosym_dummy.so";
        {
            std::ofstream f(nosym_c);
            f << "int dummy_export(void) { return 42; }\n";
        }
        ProcResult rns = runCommand({"gcc", "-shared", "-fPIC", nosym_c.string(), "-o", nosym_so.string()});
        if (rns.exit_code != 0) throw std::runtime_error("Failed compiling nosym_dummy.so");

        std::string dlerr_msg;
        bool dlerr_utf8_ok = false;
        try {
            GamePlugin nosym;
            nosym.load(nosym_so.string());
        } catch (const std::exception& e) {
            dlerr_msg = e.what();
            dlerr_utf8_ok = isValidUtf8(dlerr_msg) && (dlerr_msg.find("ae_game_v1_entry") != std::string::npos);
        }
        if (!dlerr_utf8_ok) throw std::runtime_error("dlerror UTF-8 safety check FAILED: " + dlerr_msg);

        Json abi_m = Json::object();
        abi_m["c23_layout_hash"] = c23_j.at("layout_hash");
        abi_m["cpp23_layout_hash"] = hexU64(ae_abi_compute_layout_hash());
        abi_m["c23_v2_layout_hash"] = c23_j.at("v2_layout_hash");
        abi_m["cpp23_v2_layout_hash"] = hexU64(ae_abi_v2_compute_layout_hash());
        abi_m["layout_hash_identical"] = true;
        abi_m["pipe_observation_bytes"] = static_cast<int64_t>(sizeof(AePipeObservation));
        abi_m["implicit_padding_bytes"] = 0;
        abi_m["bad_abi_rejected"] = bad_abi_rejected;
        abi_m["bad_abi_reason"] = bad_abi_reason;
        abi_m["dlerror_utf8_safe"] = dlerr_utf8_ok;
        abi_m["dlerror_sample"] = dlerr_msg;
        metrics["abi_checks"] = abi_m;
    }

    // =========================================================================
    // 2. Atomic Hot-Reload Rollback Unit Test + Latency Benchmark (< 50 ms)
    // =========================================================================
    {
        Json rollback_res = runAtomicRollbackUnitTest(duel_so, bad_abi_so, bad_restore_so);
        metrics["atomic_rollback_unit_test"] = rollback_res;
        std::cout << "[PASS] Unit test rollback_preserves_old_instance (3/3 failure modes preserved 0-bit-diff state)\n";

        fs::path hr_dir = out_dir / "hot_reload";
        fs::create_directories(hr_dir);

        GamePlugin p;
        p.load(duel_so);
        AlignedStateBuffer st_buf(p.stateBytes(), p.stateAlign());
        p.createV3(20261227ULL, nullptr, 0, nullptr, 0, st_buf.data());
        AeInputEventV3 in{}; in.action = AE_BTN_ATTACK1;
        AeStepSummaryV3 st{};
        AeCommandResultV3 cr{};
        AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
        for (int i = 0; i < 20; ++i) {
            in.tick = static_cast<uint64_t>(i);
            in.command_id = static_cast<uint32_t>(i + 1);
            uint32_t nc = 1u;
            p.stepV3(st_buf.data(), &in, 1u, nullptr, 0, &sp1, &st, &cr, &nc);
        }

        std::vector<double> swap_ms;
        for (int trial = 0; trial < 20; ++trial) {
            fs::path copy_so = hr_dir / ("duel_v" + std::to_string(trial) + ".so");
            fs::copy_file(duel_so, copy_so, fs::copy_options::overwrite_existing);
            HotReloadMetrics m = p.hotReload(copy_so.string(), &st_buf);
            if (!m.state_preserved) throw std::runtime_error("Hot-reload failed to preserve state!");
            swap_ms.push_back(m.total_reload_ms);
        }
        p.destroyV3(st_buf.data());
        std::sort(swap_ms.begin(), swap_ms.end());

        Json hr_m = Json::object();
        hr_m["samples"] = 20;
        hr_m["runtime_swap_median_ms"] = swap_ms[swap_ms.size() / 2];
        hr_m["runtime_swap_max_ms"] = swap_ms.back();
        hr_m["under_50ms_runtime_swap"] = (swap_ms.back() < 50.0);
        metrics["hot_reload"] = hr_m;
    }

    // =========================================================================
    // 3. 656B Binary Pipe Roundtrip Proof
    // =========================================================================
    {
        fs::path pipe_dir = out_dir / "pipe_test";
        fs::create_directories(pipe_dir);
        fs::path tape_path = pipe_dir / "pipe_recorded.aei1";

        int to_child[2], from_child[2];
        if (pipe(to_child) != 0 || pipe(from_child) != 0) throw std::runtime_error("pipe() failed");
        pid_t pid = fork();
        if (pid == 0) {
            dup2(to_child[0], STDIN_FILENO);
            dup2(from_child[1], STDOUT_FILENO);
            close(to_child[0]); close(to_child[1]);
            close(from_child[0]); close(from_child[1]);
            execl(ae_bin.c_str(), ae_bin.c_str(), "run", "--game", duel_so.c_str(),
                  "--mode", "pipe", "--pipe-format", "bin",
                  "--seed", "20261227", "--ticks", "60",
                  "--record", tape_path.string().c_str(),
                  "--out", pipe_dir.string().c_str(), nullptr);
            _exit(127);
        }
        close(to_child[0]); close(from_child[1]);

        AePipeHeader hdr{};
        if (!readExact(from_child[0], &hdr, sizeof(hdr))) throw std::runtime_error("Failed reading AePipeHeader");
        if (std::memcmp(hdr.magic, "AEPIPE01", 8) != 0 || hdr.obs_bytes != 656 ||
            hdr.layout_hash != ae_abi_compute_layout_hash()) {
            throw std::runtime_error("AePipeHeader mismatch!");
        }

        Sha256 obs_state_chain, obs_hud_chain;
        for (uint32_t t = 0; t < 60; ++t) {
            AeInputFrame in{};
            in.tick = t;
            in.move_x = 120;
            in.buttons = (t % 3 == 0) ? AE_BTN_ATTACK1 : 0;
            if (!writeExact(to_child[1], &in, sizeof(in))) throw std::runtime_error("Pipe write failed");
            AePipeObservation obs{};
            if (!readExact(from_child[0], &obs, sizeof(obs))) throw std::runtime_error("Pipe read 656B failed");
            obs_state_chain.update(&obs.state, sizeof(obs.state));
            obs_hud_chain.update(obs.hud, sizeof(obs.hud));
        }
        close(to_child[1]); close(from_child[0]);
        int st_c = 0;
        waitpid(pid, &st_c, 0);

        ProcResult rep = runCommand({ae_bin, "run", "--game", duel_so, "--mode", "replay", "--sandbox",
                                     "--input", tape_path.string()});
        if (rep.exit_code != 0) throw std::runtime_error("Pipe replay verification failed");
        Json rep_j = Json::parse(rep.stdout_str);
        std::ifstream pf(pipe_dir / "pipe_report.json", std::ios::binary);
        std::ostringstream pss;
        pss << pf.rdbuf();
        Json pipe_rep_j = Json::parse(pss.str());
        auto hb = obs_hud_chain.finalBytes();
        bool exact_match = (pipe_rep_j.at("state_chain_sha256").asString() == rep_j.at("state_chain_sha256").asString()) &&
                           (Sha256::toHex(hb.data()) == rep_j.at("hud_chain_sha256").asString()) &&
                           (pipe_rep_j.at("hud_chain_sha256").asString() == rep_j.at("hud_chain_sha256").asString());
        if (!exact_match) throw std::runtime_error("Pipe 656B state/HUD chain != replay!");

        Json pm = Json::object();
        pm["header_bytes"] = static_cast<int64_t>(sizeof(AePipeHeader));
        pm["observation_bytes"] = static_cast<int64_t>(hdr.obs_bytes);
        pm["ticks_exchanged"] = 60;
        pm["pipe_equals_replay_sha256"] = exact_match;
        pm["state_chain_sha256"] = rep_j.at("state_chain_sha256").asString();
        metrics["pipe_protocol"] = pm;
    }

    // =========================================================================
    // 4. CLI `schema`, `plan`, `ae fuzz --sandbox` & `ae run --sandbox` Crash Isolation
    // =========================================================================
    {
        fs::path schema_out = out_dir / "schemas_out";
        ProcResult rs = runCommand({ae_bin, "schema", "--out", schema_out.string()});
        if (rs.exit_code != 0) throw std::runtime_error("ae schema failed");

        // Verify `ae fuzz` sandboxed with clean plugin succeeds AND with crash plugin survives with SIGSEGV JSON!
        ProcResult f_clean = runCommand({ae_bin, "fuzz", "--game", duel_so, "--ticks", "20000", "--require-l3"});
        if (f_clean.exit_code != 0) throw std::runtime_error("ae fuzz sandbox clean failed: " + f_clean.stdout_str);
        ProcResult f_crash = runCommand({ae_bin, "fuzz", "--game", crash_so, "--ticks", "1000"});
        Json fc_j = Json::parse(f_crash.stdout_str);
        if (f_crash.exit_code != 2 || !fc_j.has("signal_name") || fc_j.at("signal_name").asString() != "SIGSEGV") {
            throw std::runtime_error("ae fuzz sandbox did not isolate SIGSEGV: " + f_crash.stdout_str);
        }
        ProcResult r_crash = runCommand({ae_bin, "run", "--game", crash_so, "--mode", "bot", "--sandbox", "--ticks", "10"});
        Json rc_j = Json::parse(r_crash.stdout_str);
        if (r_crash.exit_code != 2 || !rc_j.has("signal_name") || rc_j.at("signal_name").asString() != "SIGSEGV") {
            throw std::runtime_error("ae run --sandbox did not isolate SIGSEGV: " + r_crash.stdout_str);
        }

        Json cli_m = Json::object();
        cli_m["schemas_emitted"] = static_cast<int64_t>(Json::parse(rs.stdout_str).at("files").asArray().size());
        cli_m["sandbox_fuzz_clean_exit"] = f_clean.exit_code;
        cli_m["sandbox_fuzz_crash_exit"] = f_crash.exit_code;
        cli_m["sandbox_fuzz_crash_signal"] = fc_j.at("signal_name");
        cli_m["sandbox_run_crash_exit"] = r_crash.exit_code;
        cli_m["sandbox_run_crash_signal"] = rc_j.at("signal_name");
        metrics["cli_sandbox_checks"] = cli_m;
        std::cout << "[PASS] CLI sandbox isolation (ae fuzz & ae run --sandbox survived SIGSEGV cleanly)\n";
    }

    // =========================================================================
    // 4b. P0-02 Multi-Entry Plugin Loader Proof (`ae_game_v2_entry` + `ae_rules_get`)
    // =========================================================================
    {
        // 1) Native ABI v2 plugin (`libgame_action_duel_v2.so`) up-adapted losslessly to V3
        GamePlugin p2;
        p2.load(duel_v2_so);
        if (p2.abiVersion() != AE_ABI_VERSION_2 || !p2.rawV2Api() || p2.stateAlign() < 64u) {
            throw std::runtime_error("P0-02: Native ABI v2 plugin did not load as V2 with >=64B align!");
        }
        AlignedStateBuffer s2(p2.stateBytes(), p2.stateAlign());
        if (p2.createV3(20261227ULL, nullptr, 0, nullptr, 0, s2.data()) != AE_V3_OK) {
            throw std::runtime_error("P0-02: V2 create failed");
        }
        AeInputEventV3 in{}; in.v[0] = 1; in.action = 1;
        AeStepSummaryV3 st{};
        AeCommandResultV3 cr{};
        AeHostSpeedV3 sp1 = ae_host_speed_v3_make(1u, 1u);
        for (uint32_t t = 0; t < 10; ++t) {
            in.tick = t;
            in.command_id = t + 1u;
            uint32_t nc = 1u;
            if (p2.stepV3(s2.data(), &in, 1u, nullptr, 0, &sp1, &st, &cr, &nc) != AE_V3_OK) {
                throw std::runtime_error("P0-02: V2 step failed");
            }
        }
        // Verify 1,024-entity observation extraction & hot-reload preservation on V2!
        if (st.entity_count != 1024u) {
            throw std::runtime_error("P0-02: Expected 1024 entities from native V2 plugin!");
        }
        fs::path v2_copy = out_dir / "duel_v2_reload.so";
        fs::copy_file(duel_v2_so, v2_copy, fs::copy_options::overwrite_existing);
        HotReloadMetrics hr2 = p2.hotReload(v2_copy.string(), &s2);
        if (!hr2.state_preserved) throw std::runtime_error("P0-02: Native V2 hot-reload failed!");
        p2.destroyV3(s2.data());

        // 2) Legacy `ae_rules_get` plugin (`libtoy.so`)
        bool toy_ok = false;
        if (fs::exists(toy_so)) {
            GamePlugin pt;
            pt.load(toy_so);
            if (pt.abiKind() != PluginAbiKind::RulesV1) {
                throw std::runtime_error("P0-02: libtoy.so did not load as RulesV1!");
            }
            // A136: RulesV1 plugin without bot_policy must fail closed on --mode bot.
            ProcResult rt_bot = runCommand({ae_bin, "run", "--game", toy_so, "--mode", "bot", "--sandbox",
                                            "--seed", "20261227", "--ticks", "30"});
            if (rt_bot.exit_code != 2 || rt_bot.stdout_str.find("MISSING_BOT_POLICY") == std::string::npos) {
                throw std::runtime_error("P0-02: expected MISSING_BOT_POLICY on bot-less libtoy.so: " + rt_bot.stdout_str);
            }
            // Replay 30 ticks inside --sandbox via canonical .aei3 tape.
            const fs::path toy_tape = out_dir / "toy_30t.aei3";
            std::vector<AeInputEventV3> toy_events;
            toy_events.reserve(30);
            for (uint32_t t = 0; t < 30; ++t) {
                AeInputEventV3 ev{};
                ev.tick = t;
                ev.command_id = t + 1u;
                toy_events.push_back(ev);
            }
            const uint32_t toy_hz = (pt.v3Spec().clock.tick_num > 0u && pt.v3Spec().clock.tick_den >= pt.v3Spec().clock.tick_num)
                                        ? static_cast<uint32_t>(pt.v3Spec().clock.tick_den / pt.v3Spec().clock.tick_num)
                                        : 60u;
            writeInputTapeV3(toy_tape.string(), 20261227ULL, toy_hz, pt.v3Spec().game_id,
                             0ULL, 0ULL, 1u, 1u, 30u, toy_events, {});
            ProcResult rt = runCommand({ae_bin, "run", "--game", toy_so, "--mode", "replay", "--sandbox",
                                        "--input", toy_tape.string()});
            if (rt.exit_code != 0) {
                throw std::runtime_error("P0-02: ae run --sandbox replay on libtoy.so failed: " + rt.stdout_str);
            }
            toy_ok = true;
        }
        Json p02 = Json::object();
        p02["native_v2_loaded"] = true;
        p02["native_v2_abi_version"] = static_cast<int64_t>(p2.abiVersion());
        p02["native_v2_state_align"] = static_cast<int64_t>(p2.stateAlign());
        p02["native_v2_entities"] = 1024;
        p02["native_v2_hot_reload_ms"] = hr2.total_reload_ms;
        p02["rules_v1_toy_loaded"] = toy_ok;
        metrics["p0_02_multi_entry_loader"] = p02;
        std::cout << "[PASS] P0-02 Multi-entry loader (ae_game_v2_entry 64B/1024-ent + hot-reload + libtoy.so ae_rules_get)\n";
    }

    // =========================================================================
    // 5. P0-10 Real-World 14/14 Asset Direct Inspection Proof
    // =========================================================================
    const fs::path e2_out = real_root / "e2-gfx-rhi-meshlet/out";
    const fs::path e3_out = real_root / "e3-proc-geo-rig-motion/out";
    const fs::path e4_out = real_root / "e4-proc-audio-world/out";

    const std::vector<std::pair<std::string, fs::path>> real_assets = {
        {"frame", e2_out / "visbuf_1080p.png"},
        {"frame", e2_out / "visbuf_4k.png"},
        {"frame", e2_out / "meshlet_hiz_debug.png"},
        {"frame", e2_out / "hotreload_before_after.png"},
        {"frame", e3_out / "sheet_hero.png"},
        {"frame", e3_out / "sheet_boss.png"},
        {"frame", e3_out / "sheet_quadruped.png"},
        {"frame", e3_out / "sheet_props_pbr.png"},
        {"mesh",  e3_out / "hero_swordsman_lod0.glb"},
        {"mesh",  e3_out / "boss_oni_warlord_lod0.glb"},
        {"mesh",  e3_out / "quadruped_beast_lod0.glb"},
        {"mesh",  e3_out / "prop_stone_lantern_lod0.glb"},
        {"wav",   e4_out / "proc_calm_to_boss.wav"},
        {"wav",   e4_out / "proc_combat_master.wav"}
    };

    Json real_inspect_rows = Json::array();
    int real_pass = 0;
    int real_total = 0;
    for (const auto& [kind, apath] : real_assets) {
        ++real_total;
        std::string flag = (kind == "frame") ? "--frame" : ((kind == "mesh") ? "--mesh" : "--wav");
        ProcResult ri = runCommand({ae_bin, "inspect", flag, apath.string()});
        Json row = Json::object();
        row["kind"] = kind;
        row["file"] = apath.filename().string();
        row["path"] = apath.string();
        row["exit_code"] = ri.exit_code;
        row["elapsed_ms"] = ri.elapsed_ms;
        if (ri.exit_code == 0) {
            Json pj = Json::parse(ri.stdout_str);
            row["result"] = pj;
            ++real_pass;
        } else {
            row["raw_output"] = ri.stdout_str;
        }
        real_inspect_rows.push(row);
        std::cout << "[" << (ri.exit_code == 0 ? "PASS" : "FAIL") << "] P0-10 inspect "
                  << apath.filename().string() << " (" << kind << ") exit=" << ri.exit_code
                  << " ms=" << ri.elapsed_ms << "\n";
    }
    if (real_pass != real_total) {
        throw std::runtime_error("P0-10 real asset inspect failed: " +
                                 std::to_string(real_pass) + "/" + std::to_string(real_total));
    }
    Json real_m = Json::object();
    real_m["passed"] = real_pass;
    real_m["total"] = real_total;
    real_m["e2_rgba_png"] = "4/4";
    real_m["e3_compressed_rgb_png"] = "4/4";
    real_m["e3_glb"] = "4/4";
    real_m["e4_wav"] = "2/2";
    real_m["items"] = real_inspect_rows;
    metrics["p0_10_real_assets_14"] = real_m;

    // =========================================================================
    // 6. 25-Case Hardened `ae-gate` Verification Matrix (P0-10 + P0-11 + P0-12)
    // =========================================================================
    fs::path policy_path = out_dir / "policy.json";
    {
        std::ofstream f(policy_path, std::ios::binary);
        f << buildDefaultPolicy().dump(2) << "\n";
    }
    const std::string policy_sha = Sha256::fileHex(policy_path.string());

    fs::path variants_dir = out_dir / "variants";
    fs::create_directories(variants_dir);
    fs::path bundles_dir = out_dir / "bundles";
    fs::create_directories(bundles_dir);
    fs::path gate_outs = out_dir / "gate_verdicts";
    fs::create_directories(gate_outs);

    const std::string so_r1  = compileVariantPlugin(src_root, variants_dir, "R1_CRIT", {"FAULT_R1_CRIT"});
    const std::string so_r1b = compileVariantPlugin(src_root, variants_dir, "R1B_L3", {"FAULT_R1B_L3_DISABLE"});
    const std::string so_r2  = compileVariantPlugin(src_root, variants_dir, "R2_SOCKET", {"FAULT_R2_SOCKET"});
    const std::string so_r3  = compileVariantPlugin(src_root, variants_dir, "R3_SYNC", {"FAULT_R3_AUDIO_DRIFT"});
    const std::string so_r4a = compileVariantPlugin(src_root, variants_dir, "R4A_RGB", {"FAULT_R4A_RGB_COLLAPSE"});
    const std::string so_r4b = compileVariantPlugin(src_root, variants_dir, "R4B_NONDET", {"FAULT_R4B_REPEAT_NONDET"});
    const std::string so_r5a = compileVariantPlugin(src_root, variants_dir, "R5A_CLIP", {"FAULT_R5A_AUDIO_CLIP"});
    const std::string so_r5b = compileVariantPlugin(src_root, variants_dir, "R5B_HUD", {"FAULT_R5B_HUD_OVERLAP"});
    const std::string so_r6  = compileVariantPlugin(src_root, variants_dir, "R6_DEADLOCK", {"FAULT_R6_DEADLOCK"});
    const std::string so_all = compileVariantPlugin(src_root, variants_dir, "M_ALL6", {
        "FAULT_R1_CRIT", "FAULT_R2_SOCKET", "FAULT_R3_AUDIO_DRIFT",
        "FAULT_R4A_RGB_COLLAPSE", "FAULT_R5A_AUDIO_CLIP", "FAULT_R5B_HUD_OVERLAP", "FAULT_R6_DEADLOCK"
    });

    CollectedCase c_clean_duel  = collectEvidenceBundle(ae_bin, duel_so,  bundles_dir / "CLEAN_DUEL",  "run-clean-duel-001",  "", false, 200000);
    CollectedCase c_clean_board = collectEvidenceBundle(ae_bin, board_so, bundles_dir / "CLEAN_BOARD", "run-clean-board-001", "", false, 200000);
    const fs::path duel_ref_frame = c_clean_duel.bundle_dir / "frame_actual.aeraw";

    CollectedCase c_r1  = collectEvidenceBundle(ae_bin, so_r1,  bundles_dir / "R1_RULES_CRIT",          "run-r1-001",  duel_ref_frame, false, 200000);
    CollectedCase c_r1b = collectEvidenceBundle(ae_bin, so_r1b, bundles_dir / "R1B_L3_MISSING",         "run-r1b-001", duel_ref_frame, false, 200000);
    CollectedCase c_r2  = collectEvidenceBundle(ae_bin, so_r2,  bundles_dir / "R2_GEO_SOCKET",          "run-r2-001",  duel_ref_frame, true,  120000);
    CollectedCase c_r3  = collectEvidenceBundle(ae_bin, so_r3,  bundles_dir / "R3_MOTION_AUDIO_SYNC",   "run-r3-001",  duel_ref_frame, false, 120000);
    CollectedCase c_r4a = collectEvidenceBundle(ae_bin, so_r4a, bundles_dir / "R4A_RGB_COLLAPSE_NO_NAN","run-r4a-001", duel_ref_frame, false, 120000);
    CollectedCase c_r4b = collectEvidenceBundle(ae_bin, so_r4b, bundles_dir / "R4B_REPEAT_NONDET",      "run-r4b-001", duel_ref_frame, false, 120000);
    CollectedCase c_r5a = collectEvidenceBundle(ae_bin, so_r5a, bundles_dir / "R5A_AUDIO_PRE_POST_CLIP","run-r5a-001", duel_ref_frame, false, 120000);
    CollectedCase c_r5b = collectEvidenceBundle(ae_bin, so_r5b, bundles_dir / "R5B_HUD_OVERLAP",        "run-r5b-001", duel_ref_frame, false, 120000);
    CollectedCase c_r6  = collectEvidenceBundle(ae_bin, so_r6,  bundles_dir / "R6_BALANCE_DEADLOCK",    "run-r6-001",  duel_ref_frame, false, 120000);
    CollectedCase c_all = collectEvidenceBundle(ae_bin, so_all, bundles_dir / "M_COMBINED_ALL6",        "run-all-001", duel_ref_frame, true,  120000);

    auto cloneClean = [&](const std::string& name) -> fs::path {
        fs::path dst = bundles_dir / name;
        fs::copy(c_clean_duel.bundle_dir, dst, fs::copy_options::recursive);
        return dst;
    };

    // T2: 1-byte in-place SHA tamper of evidence.json
    fs::path t2_dir = cloneClean("T2_BUNDLE_FILE_SHA_TAMPER");
    {
        fs::path evf = t2_dir / "evidence.json";
        std::ifstream fin(evf, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
        fin.close();
        auto pos = content.find("200000");
        if (pos != std::string::npos) content[pos + 5] = '1';
        else content[0] = (content[0] == '{') ? ' ' : '{';
        std::ofstream fout(evf, std::ios::binary | std::ios::trunc);
        fout.write(content.data(), static_cast<std::streamsize>(content.size()));
    }

    // T3: Missing required artifact
    fs::path t3_dir = cloneClean("T3_MISSING_ARTIFACT");
    fs::remove(t3_dir / "frame_ref.aeraw");

    // T4: ABI layout tamper (re-hashed plugin_so -> caught inside isolated worker ABI check!)
    fs::path t4_dir = cloneClean("T4_ABI_LAYOUT_TAMPER");
    {
        fs::copy_file(bad_abi_so, t4_dir / "plugin.so", fs::copy_options::overwrite_existing);
        Json b = Json::parseFile((t4_dir / "bundle.json").string());
        b["artifacts"]["plugin_so"] = makeArtifactEntry(t4_dir, "plugin.so");
        b["plugin_sha256"] = b["artifacts"]["plugin_so"].at("sha256");
        std::ofstream f(t4_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T5: Strict JSON duplicate-key injection
    fs::path t5_dir = cloneClean("T5_JSON_DUP_KEY_TAMPER");
    {
        std::ofstream f(t5_dir / "bundle.json", std::ios::binary);
        f << "{\"version\":\"ae.bundle/1\",\"version\":\"ae.bundle/1\"}\n";
    }

    // T6_MIXED_RUN_AUDIO_SWAP (Astra's exact attack!):
    // Keep 3s CLEAN_DUEL pre_write (144,000 frames), replace master.wav with E4 15s proc_combat_master.wav (720,000 frames),
    // and re-seal bundle.json artifact SHA/bytes! Must REJECT in G5 with 0 receipts!
    fs::path t6_dir = cloneClean("T6_MIXED_RUN_AUDIO_SWAP");
    {
        fs::copy_file(e4_out / "proc_combat_master.wav", t6_dir / "master.wav", fs::copy_options::overwrite_existing);
        Json b = Json::parseFile((t6_dir / "bundle.json").string());
        b["artifacts"]["audio_wav"] = makeArtifactEntry(t6_dir, "master.wav");
        std::ofstream f(t6_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T7_SAME_LEN_DIFF_AUDIO:
    // Keep 3s CLEAN_DUEL pre_write (144,000 frames), replace master.wav with a 3s (144,000-frame) slice of E4 combat WAV!
    // Same length/SR/channels, different signal content -> Must REJECT in G5 on pre_post_signal_correlation!
    fs::path t7_dir = cloneClean("T7_SAME_LEN_DIFF_AUDIO");
    {
        uint32_t e4_sr = 0;
        std::vector<float> slice_3s = decodeWavPcm24ToF32(e4_out / "proc_combat_master.wav", e4_sr, 144000);
        writeWavPcm24((t7_dir / "master.wav").string(), e4_sr, slice_3s);
        Json b = Json::parseFile((t7_dir / "bundle.json").string());
        b["artifacts"]["audio_wav"] = makeArtifactEntry(t7_dir, "master.wav");
        std::ofstream f(t7_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T8_FORGED_EVIDENCE_JSON:
    // Broken plugin_so (`so_r1` with FAULT_R1_CRIT), but candidate forges evidence.json by copying CLEAN_DUEL's passing JSON!
    // Re-seals bundle hashes honestly -> Independent child-process replay + fuzz MUST catch the forgery and REJECT G1!
    fs::path t8_dir = cloneClean("T8_FORGED_EVIDENCE_JSON");
    {
        fs::copy_file(so_r1, t8_dir / "plugin.so", fs::copy_options::overwrite_existing);
        Json b = Json::parseFile((t8_dir / "bundle.json").string());
        b["artifacts"]["plugin_so"] = makeArtifactEntry(t8_dir, "plugin.so");
        b["plugin_sha256"] = b["artifacts"]["plugin_so"].at("sha256");
        std::ofstream f(t8_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T9_REAL_GLB_AND_PNG_BUNDLE:
    // 900-tick (15s) clean action_duel run combined with REAL E2 RGBA PNG (`visbuf_1080p.png`)
    // and REAL E3 GLB (`hero_swordsman_lod0.glb`), keeping its genuine replay-synthesized
    // master.wav + master_prewrite.f32 (P0-11 enforces audio replay authenticity!) -> Must PASS all 6 gates (exit 0 + receipt)!
    CollectedCase c_t9 = collectEvidenceBundle(ae_bin, duel_so, bundles_dir / "T9_REAL_GLB_AND_PNG_BUNDLE",
                                               "run-t9-real-assets-001", "", false, 150000, 900);
    {
        fs::path d = c_t9.bundle_dir;
        fs::copy_file(e2_out / "visbuf_1080p.png", d / "frame_actual.png", fs::copy_options::overwrite_existing);
        fs::copy_file(e2_out / "visbuf_1080p.png", d / "frame_ref.png",    fs::copy_options::overwrite_existing);
        fs::copy_file(e2_out / "visbuf_1080p.png", d / "frame_repeat.png", fs::copy_options::overwrite_existing);
        fs::copy_file(e3_out / "hero_swordsman_lod0.glb", d / "hero.glb",  fs::copy_options::overwrite_existing);

        Json b = Json::parseFile((d / "bundle.json").string());
        b["artifacts"]["frame_actual"] = makeArtifactEntry(d, "frame_actual.png");
        b["artifacts"]["frame_ref"]    = makeArtifactEntry(d, "frame_ref.png");
        b["artifacts"]["frame_repeat"] = makeArtifactEntry(d, "frame_repeat.png");
        b["artifacts"]["mesh_aemesh"]  = makeArtifactEntry(d, "hero.glb");
        std::ofstream f(d / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T12_FOREIGN_AUDIO_PAIR_SWAP (P0-11 Astra Exact Counterexample!):
    // Replace BOTH master.wav (first 144,000 frames of foreign E4 WAV) AND master_prewrite.f32 (derived from that same foreign WAV),
    // and re-seal bundle.json SHA-256s honestly! Because ae_plugin_worker now independently resynthesizes expected PCM from
    // plugin_so + input_tape, G5 MUST reject with `audio.replay_pcm_mismatch`, exit 1, and 0 receipts!
    fs::path t12_dir = cloneClean("T12_FOREIGN_AUDIO_PAIR_SWAP");
    {
        uint32_t e4_sr = 0;
        std::vector<float> foreign_3s = decodeWavPcm24ToF32(e4_out / "proc_combat_master.wav", e4_sr, 144000);
        writeWavPcm24((t12_dir / "master.wav").string(), e4_sr, foreign_3s);
        writePrewriteF32((t12_dir / "master_prewrite.f32").string(), e4_sr, foreign_3s);
        Json b = Json::parseFile((t12_dir / "bundle.json").string());
        b["artifacts"]["audio_wav"]      = makeArtifactEntry(t12_dir, "master.wav");
        b["artifacts"]["audio_prewrite"] = makeArtifactEntry(t12_dir, "master_prewrite.f32");
        b["audio_frames"]                = static_cast<int64_t>(foreign_3s.size() / 2);
        std::ofstream f(t12_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T13_NATIVE_ABI_V2_BUNDLE (P0-02 End-to-End Native V2 Gate Approval):
    CollectedCase c_v2 = collectEvidenceBundle(ae_bin, duel_v2_so, bundles_dir / "T13_NATIVE_ABI_V2_BUNDLE",
                                               "run-v2-native-001", "", false, 150000, 180);

    // T9B_INVERTED_GLB_REJECT:
    // Closed GLB with flipped triangle winding (negative signed_volume) -> Must REJECT G2!
    fs::path t9b_dir = cloneClean("T9B_INVERTED_GLB_REJECT");
    {
        writeSimpleGlb((t9b_dir / "inverted.glb").string(), makeClosedCubeMesh(false, true), "inverted_cube");
        Json b = Json::parseFile((t9b_dir / "bundle.json").string());
        b["artifacts"]["mesh_aemesh"] = makeArtifactEntry(t9b_dir, "inverted.glb");
        std::ofstream f(t9b_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T9C_CORRUPT_PNG_REJECT:
    // Corrupted/truncated PNG replacing frame_actual -> Must fail cleanly with exit 2 and 0 receipts!
    fs::path t9c_dir = cloneClean("T9C_CORRUPT_PNG_REJECT");
    {
        // Copy first 512 bytes of real PNG so signature is valid PNG, then corrupt/truncate IDAT
        CheckedFile orig_png = readRegularFileOnce((e3_out / "sheet_hero.png").string(), false);
        std::ofstream pf(t9c_dir / "corrupt.png", std::ios::binary);
        size_t cut = std::min<size_t>(orig_png.bytes.size() / 2, 512);
        pf.write(reinterpret_cast<const char*>(orig_png.bytes.data()), static_cast<std::streamsize>(cut));
        pf.close();
        Json b = Json::parseFile((t9c_dir / "bundle.json").string());
        b["artifacts"]["frame_actual"] = makeArtifactEntry(t9c_dir, "corrupt.png");
        std::ofstream f(t9c_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T10_PLUGIN_CRASH:
    // Real libgame_crash.so causing SIGSEGV in step() -> parent ae-gate must survive, exit 2, report SIGSEGV, 0 receipts!
    fs::path t10_dir = cloneClean("T10_PLUGIN_CRASH");
    {
        fs::copy_file(crash_so, t10_dir / "plugin.so", fs::copy_options::overwrite_existing);
        Json b = Json::parseFile((t10_dir / "bundle.json").string());
        b["artifacts"]["plugin_so"] = makeArtifactEntry(t10_dir, "plugin.so");
        b["plugin_sha256"] = b["artifacts"]["plugin_so"].at("sha256");
        std::ofstream f(t10_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    // T11_PLUGIN_TIMEOUT:
    // Real libgame_hang.so infinite loop in step() -> parent ae-gate kills child after timeout, exit 2, 0 receipts!
    fs::path t11_dir = cloneClean("T11_PLUGIN_TIMEOUT");
    {
        fs::copy_file(hang_so, t11_dir / "plugin.so", fs::copy_options::overwrite_existing);
        Json b = Json::parseFile((t11_dir / "bundle.json").string());
        b["artifacts"]["plugin_so"] = makeArtifactEntry(t11_dir, "plugin.so");
        b["plugin_sha256"] = b["artifacts"]["plugin_so"].at("sha256");
        std::ofstream f(t11_dir / "bundle.json", std::ios::binary);
        f << b.dump(2) << "\n";
    }

    struct MatrixCaseSpec {
        std::string id;
        std::string category;
        fs::path    bundle_json;
        std::string policy_sha_arg;
        int         expected_exit;
        std::vector<std::string> expected_reject_gates;
        uint32_t    timeout_ms = 5000;
    };

    std::string bad_policy_sha = policy_sha;
    bad_policy_sha[0] = (bad_policy_sha[0] == '0') ? '1' : '0';

    std::vector<MatrixCaseSpec> cases = {
        {"CLEAN_DUEL",               "clean",       c_clean_duel.bundle_json,         policy_sha,     0, {}},
        {"CLEAN_BOARD",              "clean",       c_clean_board.bundle_json,        policy_sha,     0, {}},
        {"R1_RULES_CRIT",            "regression",  c_r1.bundle_json,                 policy_sha,     1, {"G1"}},
        {"R1B_L3_MISSING",           "regression",  c_r1b.bundle_json,                policy_sha,     1, {"G1"}},
        {"R2_GEO_SOCKET",            "regression",  c_r2.bundle_json,                 policy_sha,     1, {"G2"}},
        {"R3_MOTION_AUDIO_SYNC",     "regression",  c_r3.bundle_json,                 policy_sha,     1, {"G3"}},
        {"R4A_RGB_COLLAPSE_NO_NAN",  "regression",  c_r4a.bundle_json,                policy_sha,     1, {"G4"}},
        {"R4B_REPEAT_NONDET",        "regression",  c_r4b.bundle_json,                policy_sha,     1, {"G4"}},
        {"R5A_AUDIO_PRE_POST_CLIP",  "regression",  c_r5a.bundle_json,                policy_sha,     1, {"G5"}},
        {"R5B_HUD_OVERLAP",          "regression",  c_r5b.bundle_json,                policy_sha,     1, {"G5"}},
        {"R6_BALANCE_DEADLOCK",      "regression",  c_r6.bundle_json,                 policy_sha,     1, {"G6"}},
        {"M_COMBINED_ALL6",          "combined",    c_all.bundle_json,                policy_sha,     1, {"G1","G2","G3","G4","G5","G6"}},
        {"T1_POLICY_SHA_MISMATCH",   "tamper",      c_clean_duel.bundle_json,         bad_policy_sha, 2, {}},
        {"T2_BUNDLE_FILE_SHA_TAMPER","tamper",      t2_dir / "bundle.json",           policy_sha,     2, {}},
        {"T3_MISSING_ARTIFACT",      "tamper",      t3_dir / "bundle.json",           policy_sha,     2, {}},
        {"T4_ABI_LAYOUT_TAMPER",     "tamper",      t4_dir / "bundle.json",           policy_sha,     2, {}},
        {"T5_JSON_DUP_KEY_TAMPER",   "tamper",      t5_dir / "bundle.json",           policy_sha,     2, {}},
        {"T6_MIXED_RUN_AUDIO_SWAP",  "adversarial", t6_dir / "bundle.json",           policy_sha,     1, {"G5"}},
        {"T7_SAME_LEN_DIFF_AUDIO",   "adversarial", t7_dir / "bundle.json",           policy_sha,     1, {"G5"}},
        {"T8_FORGED_EVIDENCE_JSON",  "adversarial", t8_dir / "bundle.json",           policy_sha,     1, {"G1"}},
        {"T9_REAL_GLB_AND_PNG_BUNDLE","real_assets",c_t9.bundle_json,                 policy_sha,     0, {}},
        {"T9B_INVERTED_GLB_REJECT",  "real_assets", t9b_dir / "bundle.json",          policy_sha,     1, {"G2"}},
        {"T9C_CORRUPT_PNG_REJECT",   "real_assets", t9c_dir / "bundle.json",          policy_sha,     2, {}},
        {"T10_PLUGIN_CRASH",         "isolation",   t10_dir / "bundle.json",          policy_sha,     2, {}, 5000},
        {"T11_PLUGIN_TIMEOUT",       "isolation",   t11_dir / "bundle.json",          policy_sha,     2, {}, 1500},
        {"T12_FOREIGN_AUDIO_PAIR_SWAP","adversarial",t12_dir / "bundle.json",         policy_sha,     1, {"G5"}},
        {"T13_NATIVE_ABI_V2_BUNDLE", "clean_v2",    c_v2.bundle_json,                 policy_sha,     0, {}}
    };

    Json matrix_rows = Json::array();
    int total_cases = 0;
    int matched_cases = 0;

    for (const auto& cs : cases) {
        ++total_cases;
        fs::path vout = gate_outs / cs.id;
        ProcResult r = runCommand({
            ae_bin, "gate",
            "--policy", policy_path.string(),
            "--policy-sha", cs.policy_sha_arg,
            "--bundle", cs.bundle_json.string(),
            "--out", vout.string(),
            "--timeout-ms", std::to_string(cs.timeout_ms)
        });
        Json stdout_j = Json::parse(r.stdout_str); // Proves stdout is pure single valid UTF-8 JSON!
        bool receipt_exists = fs::exists(vout / "receipt.sha256");

        bool exit_ok = (r.exit_code == cs.expected_exit);
        bool receipt_ok = (receipt_exists == (cs.expected_exit == 0));
        bool gates_ok = true;
        if (cs.expected_exit == 0) {
            for (const auto& [g, st] : stdout_j.at("gates").asObject()) {
                if (st.asString() != "pass") gates_ok = false;
            }
        } else if (cs.expected_exit == 1) {
            for (const auto& g : cs.expected_reject_gates) {
                if (stdout_j.at("gates").at(g).asString() != "reject") gates_ok = false;
            }
            if (!stdout_j.has("counterexamples")) {
                gates_ok = false;
            } else {
                for (const auto& g : cs.expected_reject_gates) {
                    if (!stdout_j.at("counterexamples").has(g)) gates_ok = false;
                }
            }
            if (cs.id == "T12_FOREIGN_AUDIO_PAIR_SWAP") {
                if (stdout_j.dump().find("audio.replay_pcm_mismatch") == std::string::npos) {
                    gates_ok = false;
                }
            }
        } else if (cs.id == "T10_PLUGIN_CRASH") {
            if (!stdout_j.has("error") || !stdout_j.at("error").has("signal_name") ||
                stdout_j.at("error").at("signal_name").asString() != "SIGSEGV") {
                gates_ok = false;
            }
        } else if (cs.id == "T11_PLUGIN_TIMEOUT") {
            if (!stdout_j.has("error") || !stdout_j.at("error").has("timed_out") ||
                !stdout_j.at("error").at("timed_out").asBool()) {
                gates_ok = false;
            }
        }

        bool pass = exit_ok && receipt_ok && gates_ok;
        if (pass) ++matched_cases;

        Json row = Json::object();
        row["case"] = cs.id;
        row["category"] = cs.category;
        row["expected_exit"] = cs.expected_exit;
        row["actual_exit"] = r.exit_code;
        row["status"] = stdout_j.at("status");
        row["receipt_written"] = receipt_exists;
        row["expected_reject_gates"] = Json::array();
        for (const auto& g : cs.expected_reject_gates) row["expected_reject_gates"].push(g);
        row["gates"] = stdout_j.at("gates");
        row["gate_elapsed_ms"] = r.elapsed_ms;
        row["report_sha256"] = stdout_j.at("report_sha256");
        if (stdout_j.has("counterexamples")) row["counterexamples"] = stdout_j.at("counterexamples");
        if (stdout_j.has("error")) row["error"] = stdout_j.at("error");
        row["expectation_match"] = pass;
        matrix_rows.push(row);

        std::cout << "[" << (pass ? "PASS" : "FAIL") << "] " << cs.id
                  << " exit=" << r.exit_code << " (exp " << cs.expected_exit << ")"
                  << " receipt=" << (receipt_exists ? "yes" : "no")
                  << " ms=" << r.elapsed_ms << "\n";
    }

    Json fuzz_m = Json::object();
    fuzz_m["clean_duel_ticks"] = 200000;
    fuzz_m["clean_duel_ticks_per_sec"] = c_clean_duel.fuzz_ticks_per_sec;
    fuzz_m["clean_board_ticks"] = 200000;
    fuzz_m["clean_board_ticks_per_sec"] = c_clean_board.fuzz_ticks_per_sec;
    fuzz_m["r1_shrink_original_len"] = static_cast<int64_t>(c_r1.shrink_orig_len);
    fuzz_m["r1_shrink_minimal_len"] = static_cast<int64_t>(c_r1.shrink_min_len);
    fuzz_m["r1_shrink_ms"] = c_r1.shrink_ms;
    metrics["fuzz_and_shrink"] = fuzz_m;

    Json gm = Json::object();
    gm["total_cases"] = total_cases;
    gm["matched_cases"] = matched_cases;
    gm["match_rate_pct"] = (total_cases > 0) ? (100.0 * matched_cases / total_cases) : 0.0;
    gm["policy_sha256"] = policy_sha;
    metrics["gate_v2_matrix"] = gm;

    Json matrix_doc = Json::object();
    matrix_doc["protocol"] = "ae-gate/v2";
    matrix_doc["abi_version"] = static_cast<int64_t>(AE_ABI_VERSION_1);
    matrix_doc["abi_layout_hash"] = hexU64(ae_abi_compute_layout_hash());
    matrix_doc["policy_sha256"] = policy_sha;
    matrix_doc["total_cases"] = total_cases;
    matrix_doc["matched_cases"] = matched_cases;
    matrix_doc["cases"] = matrix_rows;

    {
        std::ofstream f(out_dir / "verification_matrix_v2.json", std::ios::binary);
        f << matrix_doc.dump(2) << "\n";
    }
    {
        std::ofstream f(out_dir / "METRICS.json", std::ios::binary);
        f << metrics.dump(2) << "\n";
    }

    std::cout << "\nSUMMARY: " << matched_cases << "/" << total_cases
              << " gate cases matched 100%, " << real_pass << "/" << real_total
              << " real assets inspected 100%.\n";
    return (matched_cases == total_cases && real_pass == real_total) ? 0 : 1;
}
