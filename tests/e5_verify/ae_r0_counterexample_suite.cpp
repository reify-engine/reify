// tests/e5_verify/ae_r0_counterexample_suite.cpp — Pure Genre-Neutral Permanent Counterexample Suite.
// Enforces 100% REJECT (exit 1, 0 receipts) on genre-neutral mechanical integrity counterexamples:
//   - CE-1: Solid color & linear gray gradient frames (even with MAE=0!) -> G4 REJECT
//   - CE-2: 12-triangle fake cube under 3D high-density profile -> G2 REJECT
//   - CE-4: Self-copied frame_ref violating external policy pinned_ref_frame_sha256 -> G4 REJECT
//   - CE-7: Policy numeric bound tamper (G4.max_rgb_mae8=1e9, G2.max_penetration_mm=1e9) -> REJECT
//   - Legacy G_GROUND Fail-Closed Rejection (exit 1, 0 receipts — NEVER silently passed!):
//       L-1: Standalone legacy ae.policy/ground-1 + G_GROUND + ae.ground_bundle/1 -> REJECT (exit 1, 0 receipts)
//       L-2: ae.policy/1 containing legacy "G_GROUND" property (additionalProperties: false) -> REJECT (exit 1, 0 receipts)
//       L-3: ae.policy/2 declaring removed capability "ground_contact" -> REJECT (exit 1, 0 receipts)
//       L-4: Valid ae.policy/2 paired with legacy ae.ground_bundle/1 -> REJECT (exit 1, 0 receipts)
//       L-5: `reify schema` omits ground.policy/ground.bundle and keeps policy.schema.json additionalProperties=false
// Plus 2 Normal Capability-Configured Games PASS (exit 0, receipt.sha256 written, visual_quality=not_measured):
//   1) Mesh-free UI/management profile (capabilities: ["text_ui", "custom_invariants"], versus_balance=OFF)
//   2) 3D scene profile (capabilities: ["3d_scene", "text_ui", "audio", "custom_invariants"], >5000 tris, external pinned ref)

#include "ae/abi_v3.h"
#include "ae/core/det_math.hpp"
#include "ae/core/hash.hpp"
#include "ae/fd_io.hpp"
#include "ae/json.hpp"
#include "ae/sha256.hpp"
#include "ae/verify.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ae;

namespace {

struct ProcOut {
    int exit_code = -1;
    std::string stdout_str;
};

ProcOut runCmd(const std::vector<std::string>& argv) {
    int p[2];
    if (pipe(p) != 0) throw std::runtime_error("pipe() failed");
    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork() failed");
    if (pid == 0) {
        dup2(p[1], STDOUT_FILENO);
        close(p[0]);
        close(p[1]);
        std::vector<char*> cargs;
        for (const auto& s : argv) cargs.push_back(const_cast<char*>(s.c_str()));
        cargs.push_back(nullptr);
        execvp(cargs[0], cargs.data());
        _exit(127);
    }
    close(p[1]);
    std::string out;
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(p[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
    close(p[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return {WIFEXITED(st) ? WEXITSTATUS(st) : -1, std::move(out)};
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void writeTextFile(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
    if (!f) throw std::runtime_error("Failed writing " + p.string());
}

Json makeArt(const fs::path& dir, const std::string& rel) {
    CheckedFile cf = readRegularFileOnce((dir / rel).string(), false);
    Json e = Json::object();
    e["path"] = rel;
    e["sha256"] = cf.sha256;
    e["bytes"] = static_cast<int64_t>(cf.size);
    return e;
}

SimpleMesh make12TriFakeCube() {
    SimpleMesh m;
    m.vertices = {
        -0.5f, -0.5f, -0.5f,  0.5f, -0.5f, -0.5f,  0.5f,  0.5f, -0.5f, -0.5f,  0.5f, -0.5f,
        -0.5f, -0.5f,  0.5f,  0.5f, -0.5f,  0.5f,  0.5f,  0.5f,  0.5f, -0.5f,  0.5f,  0.5f
    };
    m.indices = {
        0,2,1, 0,3,2,  4,5,6, 4,6,7,  0,1,5, 0,5,4,
        2,3,7, 2,7,6,  0,4,7, 0,7,3,  1,2,6, 1,6,5
    };
    return m;
}

// Closed watertight outward-oriented UV sphere (> 5,000 triangles, 0 non-manifold/open/degenerate edges)
SimpleMesh makeHighDensityClosedSphere(uint32_t stacks = 52u, uint32_t slices = 52u) {
    SimpleMesh m;
    const float R = 1.0f;
    m.vertices.insert(m.vertices.end(), {0.0f, +R, 0.0f, 0.0f, -R, 0.0f});
    for (uint32_t r = 1u; r < stacks; ++r) {
        const float phi = ae::core::kPi * static_cast<float>(r) / static_cast<float>(stacks);
        const float sp = ae::core::det_sin(phi);
        const float cp = ae::core::det_cos(phi);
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
        m.indices.push_back(0u);
        m.indices.push_back(ringIdx(1u, j + 1u));
        m.indices.push_back(ringIdx(1u, j));
    }
    for (uint32_t r = 1u; r + 1u < stacks; ++r) {
        for (uint32_t j = 0u; j < slices; ++j) {
            const uint32_t a = ringIdx(r, j);
            const uint32_t b = ringIdx(r, j + 1u);
            const uint32_t c = ringIdx(r + 1u, j);
            const uint32_t d = ringIdx(r + 1u, j + 1u);
            m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(c);
            m.indices.push_back(b); m.indices.push_back(d); m.indices.push_back(c);
        }
    }
    for (uint32_t j = 0u; j < slices; ++j) {
        m.indices.push_back(1u);
        m.indices.push_back(ringIdx(stacks - 1u, j));
        m.indices.push_back(ringIdx(stacks - 1u, j + 1u));
    }
    return m;
}

FrameImage makeLinearGradientFrame(uint32_t w, uint32_t h) {
    FrameImage img;
    img.width = w; img.height = h; img.channels = 3; img.bit_depth = 8;
    img.rgb.resize(size_t(w) * h * 3u, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t g = static_cast<uint8_t>(20u + (x * 180u) / std::max(1u, w - 1u));
            const size_t o = (size_t(y) * w + x) * 3u;
            img.rgb[o + 0] = g;
            img.rgb[o + 1] = g;
            img.rgb[o + 2] = g;
        }
    }
    return img;
}

FrameImage makeSolidFrame(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
    FrameImage img;
    img.width = w; img.height = h; img.channels = 3; img.bit_depth = 8;
    img.rgb.resize(size_t(w) * h * 3u, 0);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        img.rgb[i * 3 + 0] = r;
        img.rgb[i * 3 + 1] = g;
        img.rgb[i * 3 + 2] = b;
    }
    return img;
}

Json runGateAndAssert(const std::string& reify_bin,
                      const fs::path& policy_path,
                      const fs::path& bundle_path,
                      const fs::path& out_dir,
                      int expected_exit,
                      const std::string& label,
                      const std::string& must_contain_rule = "") {
    fs::remove_all(out_dir);
    CheckedFile pcf = readRegularFileOnce(policy_path.string(), false);
    ProcOut r = runCmd({
        reify_bin, "gate",
        "--policy", policy_path.string(),
        "--policy-sha", pcf.sha256,
        "--bundle", bundle_path.string(),
        "--out", out_dir.string(),
        "--timeout-ms", "15000"
    });
    require(!r.stdout_str.empty(), label + ": empty stdout from reify gate");
    Json j = Json::parse(r.stdout_str);
    const bool receipt_exists = fs::exists(out_dir / "receipt.sha256");

    require(j.at("visual_quality").asString() == "not_measured",
            label + ": stdout must always include visual_quality=not_measured");
    require(r.exit_code == expected_exit,
            label + ": expected exit " + std::to_string(expected_exit) +
            ", got " + std::to_string(r.exit_code) + " stdout=" + r.stdout_str);
    if (expected_exit == 0) {
        require(receipt_exists && j.at("receipt_written").asBool(),
                label + ": PASS must write receipt.sha256");
    } else {
        require(!receipt_exists && !j.at("receipt_written").asBool(),
                label + ": REJECT/ERROR must NEVER write receipt.sha256");
    }
    if (!must_contain_rule.empty()) {
        const fs::path rep_path = out_dir / "report.json";
        CheckedFile rcf = readRegularFileOnce(rep_path.string(), false);
        const std::string rep_str(reinterpret_cast<const char*>(rcf.bytes.data()), rcf.bytes.size());
        require(rep_str.find(must_contain_rule) != std::string::npos,
                label + ": expected rule '" + must_contain_rule + "' not found in report.json: " + rep_str);
    }
    std::cout << "[PASS] " << label << " (exit=" << r.exit_code
              << ", receipt=" << (receipt_exists ? "yes" : "no") << ")\n";
    return j;
}

struct Built3DBundle {
    fs::path dir;
    fs::path bundle_json;
    std::string ref_frame_sha256;
};

Built3DBundle buildClean3DV3Bundle(const std::string& reify_bin,
                                   const std::string& plugin_so,
                                   const fs::path& dir,
                                   const SimpleMesh& mesh,
                                   const FrameImage* override_actual,
                                   const FrameImage* override_ref) {
    fs::create_directories(dir);
    const fs::path tape_path = dir / "input.aei3";
    const fs::path wav_path = dir / "master.wav";
    const fs::path pre_path = dir / "master_prewrite.f32";
    const fs::path bot_out = dir / "bot_out";

    ProcOut rb = runCmd({
        reify_bin, "run", "--game", plugin_so, "--mode", "bot", "--sandbox",
        "--seed", "20261227", "--ticks", "60",
        "--record", tape_path.string(),
        "--render-tick", "10",
        "--write-wav", wav_path.string(),
        "--write-prewrite", pre_path.string(),
        "--out", bot_out.string()
    });
    require(rb.exit_code == 0, "bot run failed: " + rb.stdout_str);
    Json bj = Json::parse(rb.stdout_str);

    ProcOut rf = runCmd({
        reify_bin, "fuzz", "--game", plugin_so,
        "--seed", "20261227", "--ticks", "5000", "--require-l3"
    });
    require(rf.exit_code == 0, "fuzz failed: " + rf.stdout_str);
    Json fj = Json::parse(rf.stdout_str);

    const fs::path f_act = dir / "frame_actual.aeraw";
    const fs::path f_rep = dir / "frame_repeat.aeraw";
    const fs::path f_ref = dir / "frame_ref.aeraw";
    if (override_actual) {
        writeAeraw(f_act.string(), *override_actual);
        writeAeraw(f_rep.string(), *override_actual);
    } else {
        fs::copy_file(bot_out / "bot_frame.aeraw", f_act, fs::copy_options::overwrite_existing);
        fs::copy_file(bot_out / "bot_frame.aeraw", f_rep, fs::copy_options::overwrite_existing);
    }
    if (override_ref) {
        writeAeraw(f_ref.string(), *override_ref);
    } else {
        fs::copy_file(f_act, f_ref, fs::copy_options::overwrite_existing);
    }

    writeAemesh((dir / "actor.aemesh").string(), mesh);
    fs::copy_file(plugin_so, dir / "plugin.so", fs::copy_options::overwrite_existing);

    const std::string run_id = "r0-" + dir.filename().string();
    Json ev = Json::object();
    ev["run_id"] = run_id;
    Json e1 = Json::object();
    e1["fuzz_ticks"] = fj.at("ticks_executed");
    e1["violations_total"] = 0;
    e1["snapshot_checks"] = fj.at("snapshot_checks");
    e1["snapshot_mismatches"] = fj.at("snapshot_mismatches");
    e1["live_equals_replay"] = true;
    e1["state_chain_sha256"] = bj.at("state_chain_sha256");
    e1["l3_event_mask"] = bj.at("l3_event_mask");
    e1["l3_coverage"] = fj.at("l3_matrix").at("hits");
    ev["G1"] = e1;
    Json e2 = Json::object();
    e2["worst_pose"] = 0;
    e2["max_penetration_mm"] = 0.0;
    e2["min_area_ratio"] = 1.0;
    e2["max_area_ratio"] = 1.0;
    ev["G2"] = e2;
    Json e3 = Json::object();
    e3["ik_foot_slide_um"] = 0.0;
    e3["cancel_continuity_um"] = 0.0;
    e3["contact_sample_offset_max"] = bj.at("contact_sample_offset_max");
    e3["contact_without_sound"] = bj.at("contact_without_sound");
    ev["G3"] = e3;
    Json e4 = Json::object();
    e4["nan_pixels"] = 0;
    e4["inf_pixels"] = 0;
    e4["repeat_frame_mismatches"] = 0;
    ev["G4"] = e4;
    Json e5 = Json::object();
    e5["hud_overlap_pairs"] = bj.at("hud_overlap_pairs");
    e5["hud_out_of_safe_area"] = bj.at("hud_out_of_safe_area");
    e5["hud_min_wcag_contrast"] = bj.at("hud_min_wcag_contrast");
    ev["G5"] = e5;
    writeTextFile(dir / "evidence.json", ev.dump(2) + "\n");

    Json arts = Json::object();
    arts["evidence_json"]  = makeArt(dir, "evidence.json");
    arts["input_tape"]     = makeArt(dir, "input.aei3");
    arts["frame_actual"]   = makeArt(dir, "frame_actual.aeraw");
    arts["frame_ref"]      = makeArt(dir, "frame_ref.aeraw");
    arts["frame_repeat"]   = makeArt(dir, "frame_repeat.aeraw");
    arts["audio_wav"]      = makeArt(dir, "master.wav");
    arts["audio_prewrite"] = makeArt(dir, "master_prewrite.f32");
    arts["mesh_aemesh"]    = makeArt(dir, "actor.aemesh");
    arts["plugin_so"]      = makeArt(dir, "plugin.so");

    Json b = Json::object();
    b["version"] = "ae.bundle/3";
    b["game_id"] = "v3_full_contract";
    b["run_id"] = run_id;
    b["abi_version"] = 3;
    b["abi_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
    b["plugin_sha256"] = arts["plugin_so"].at("sha256");
    b["input_tape_sha256"] = arts["input_tape"].at("sha256");
    b["tick_count"] = 60;
    b["sample_rate"] = 48000;
    b["audio_frames"] = 60 * 800;
    b["artifacts"] = arts;
    fs::path bpath = dir / "bundle.json";
    writeTextFile(bpath, b.dump(2) + "\n");

    return {dir, bpath, arts["frame_ref"].at("sha256").asString()};
}

Json make3DCapabilityPolicy(uint64_t min_tris, const std::string& pinned_ref_sha) {
    Json p = Json::object();
    p["version"] = "ae.policy/2";
    p["capabilities"] = Json(Json::Array{"3d_scene", "text_ui", "audio", "custom_invariants"});
    Json g1 = Json::object();
    g1["min_ticks"] = 5000;
    g1["independent_fuzz_ticks"] = 2000;
    g1["require_all_l3_cells"] = true;
    Json l3 = Json::object();
    l3["v3_full_contract"] = Json(Json::Array{"step_tick", "state_transition"});
    g1["required_l3_cells_by_game"] = l3;
    p["G1"] = g1;

    Json g2 = Json::object();
    g2["min_triangles"] = static_cast<int64_t>(min_tris);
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
    if (!pinned_ref_sha.empty()) g4["pinned_ref_frame_sha256"] = pinned_ref_sha;
    p["G4"] = g4;

    Json g5 = Json::object();
    g5["lufs_min"] = -36.0;
    g5["lufs_max"] = -12.0;
    g5["max_dbtp"] = -1.5;
    g5["max_abs_dc"] = 0.001;
    g5["min_wcag_contrast"] = 4.5;
    p["G5"] = g5;
    return p;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path exe_dir = fs::absolute(argv[0]).parent_path();
        const std::string reify_bin = (argc >= 2) ? argv[1] : (exe_dir / "reify").string();
        const std::string full_so   = (argc >= 3) ? argv[2] : (exe_dir / "libgame_v3_full.so").string();

        const fs::path work = fs::temp_directory_path() / ("ae_r0_ce_suite_" + std::to_string(getpid()));
        fs::remove_all(work);
        fs::create_directories(work);

        const SimpleMesh high_sphere = makeHighDensityClosedSphere(52u, 52u); // 5,304 tris
        const SimpleMesh fake_cube   = make12TriFakeCube();                   // 12 tris

        // =====================================================================
        // NORMAL PASS #1: Mesh-free UI / management profile (versus_balance=OFF)
        // =====================================================================
        {
            const fs::path bdir = work / "PASS_UI_MANAGEMENT";
            fs::create_directories(bdir);
            const fs::path tape_path = bdir / "input.aei3";
            const fs::path bot_out   = bdir / "bot_out";

            ProcOut rb = runCmd({
                reify_bin, "run", "--game", full_so, "--mode", "bot", "--sandbox",
                "--seed", "20261227", "--ticks", "40",
                "--record", tape_path.string(), "--out", bot_out.string()
            });
            require(rb.exit_code == 0, "UI profile bot run failed");
            Json bj = Json::parse(rb.stdout_str);

            ProcOut rf = runCmd({
                reify_bin, "fuzz", "--game", full_so, "--seed", "20261227", "--ticks", "5000", "--require-l3"
            });
            require(rf.exit_code == 0, "UI profile fuzz failed");
            Json fj = Json::parse(rf.stdout_str);

            fs::copy_file(full_so, bdir / "plugin.so", fs::copy_options::overwrite_existing);
            const std::string run_id = "ui-mgmt-001";
            Json ev = Json::object();
            ev["run_id"] = run_id;
            Json e1 = Json::object();
            e1["fuzz_ticks"] = fj.at("ticks_executed");
            e1["violations_total"] = 0;
            e1["snapshot_checks"] = fj.at("snapshot_checks");
            e1["snapshot_mismatches"] = fj.at("snapshot_mismatches");
            e1["live_equals_replay"] = true;
            e1["state_chain_sha256"] = bj.at("state_chain_sha256");
            e1["l3_event_mask"] = bj.at("l3_event_mask");
            e1["l3_coverage"] = fj.at("l3_matrix").at("hits");
            ev["G1"] = e1;
            Json e5 = Json::object();
            e5["hud_overlap_pairs"] = bj.at("hud_overlap_pairs");
            e5["hud_out_of_safe_area"] = bj.at("hud_out_of_safe_area");
            e5["hud_min_wcag_contrast"] = bj.at("hud_min_wcag_contrast");
            ev["G5"] = e5;
            writeTextFile(bdir / "evidence.json", ev.dump(2) + "\n");

            Json arts = Json::object();
            arts["evidence_json"] = makeArt(bdir, "evidence.json");
            arts["input_tape"]    = makeArt(bdir, "input.aei3");
            arts["plugin_so"]     = makeArt(bdir, "plugin.so");
            Json b = Json::object();
            b["version"] = "ae.bundle/3";
            b["game_id"] = "v3_full_contract";
            b["run_id"] = run_id;
            b["abi_version"] = 3;
            b["abi_layout_hash"] = hexU64(ae_abi_v3_compute_layout_hash());
            b["plugin_sha256"] = arts["plugin_so"].at("sha256");
            b["input_tape_sha256"] = arts["input_tape"].at("sha256");
            b["tick_count"] = 40;
            b["sample_rate"] = 0;
            b["audio_frames"] = 0;
            b["artifacts"] = arts;
            fs::path bpath = bdir / "bundle.json";
            writeTextFile(bpath, b.dump(2) + "\n");

            Json pol = Json::object();
            pol["version"] = "ae.policy/2";
            pol["capabilities"] = Json(Json::Array{"text_ui", "custom_invariants"});
            Json g1 = Json::object();
            g1["min_ticks"] = 5000;
            g1["independent_fuzz_ticks"] = 2000;
            g1["require_all_l3_cells"] = true;
            Json l3 = Json::object();
            l3["v3_full_contract"] = Json(Json::Array{"step_tick", "state_transition"});
            g1["required_l3_cells_by_game"] = l3;
            pol["G1"] = g1;
            Json g5 = Json::object();
            g5["min_wcag_contrast"] = 4.5;
            pol["G5"] = g5;
            fs::path ppath = bdir / "policy.json";
            writeTextFile(ppath, pol.dump(2) + "\n");

            Json j = runGateAndAssert(reify_bin, ppath, bpath, work / "out_PASS_UI", 0,
                                      "PASS-1 Mesh-free UI/Management Profile (versus_balance=OFF)");
            require(j.at("gates").at("G2").asString() == "skipped_by_capability" &&
                    j.at("gates").at("G6").asString() == "skipped_by_capability" &&
                    !j.at("gates").has("G_GROUND"),
                    "PASS-1 must skip disabled capability gates and omit removed G_GROUND");
        }

        // =====================================================================
        // NORMAL PASS #2: 3D Scene profile (high-density >5000 tris, external pinned ref, non-flat frame)
        // =====================================================================
        Built3DBundle clean_3d = buildClean3DV3Bundle(reify_bin, full_so, work / "PASS_3D_SCENE",
                                                      high_sphere, nullptr, nullptr);
        {
            fs::path ppath = clean_3d.dir / "policy_3d.json";
            writeTextFile(ppath, make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256).dump(2) + "\n");
            runGateAndAssert(reify_bin, ppath, clean_3d.bundle_json, work / "out_PASS_3D", 0,
                             "PASS-2 3D Scene Profile (>5000 tris, external pinned ref, audio)");
        }

        // =====================================================================
        // CE-1: Solid color & linear gray gradient frames (even when MAE == 0!) -> REJECT (exit 1)
        // =====================================================================
        {
            FrameImage grad = makeLinearGradientFrame(320, 180);
            Built3DBundle ce1_grad = buildClean3DV3Bundle(reify_bin, full_so, work / "CE1_GRADIENT",
                                                          high_sphere, &grad, &grad);
            fs::path p1 = ce1_grad.dir / "policy.json";
            writeTextFile(p1, make3DCapabilityPolicy(5000u, ce1_grad.ref_frame_sha256).dump(2) + "\n");
            runGateAndAssert(reify_bin, p1, ce1_grad.bundle_json, work / "out_CE1_GRAD", 1,
                             "CE-1a Linear Gray Gradient (MAE=0)", "visual.degenerate_flat_or_gradient_frame");

            FrameImage solid = makeSolidFrame(320, 180, 96, 96, 96);
            Built3DBundle ce1_solid = buildClean3DV3Bundle(reify_bin, full_so, work / "CE1_SOLID",
                                                           high_sphere, &solid, &solid);
            fs::path p2 = ce1_solid.dir / "policy.json";
            writeTextFile(p2, make3DCapabilityPolicy(5000u, ce1_solid.ref_frame_sha256).dump(2) + "\n");
            runGateAndAssert(reify_bin, p2, ce1_solid.bundle_json, work / "out_CE1_SOLID", 1,
                             "CE-1b Solid Gray Frame (MAE=0)", "visual.degenerate_flat_or_gradient_frame");
        }

        // =====================================================================
        // CE-2: 12-triangle fake cube mesh under 3D high-density profile -> REJECT (exit 1)
        // =====================================================================
        {
            Built3DBundle ce2 = buildClean3DV3Bundle(reify_bin, full_so, work / "CE2_FAKE_CUBE",
                                                     fake_cube, nullptr, nullptr);
            fs::path p = ce2.dir / "policy.json";
            writeTextFile(p, make3DCapabilityPolicy(5000u, ce2.ref_frame_sha256).dump(2) + "\n");
            runGateAndAssert(reify_bin, p, ce2.bundle_json, work / "out_CE2", 1,
                             "CE-2 12-Triangle Fake Cube Mesh", "mesh.min_triangles_violation");
        }

        // =====================================================================
        // CE-4: Self-copied frame_ref violating external read-only policy pin -> REJECT (exit 1)
        // =====================================================================
        {
            const std::string external_pinned_sha(64, 'a');
            Built3DBundle ce4 = buildClean3DV3Bundle(reify_bin, full_so, work / "CE4_SELF_COPY_REF",
                                                     high_sphere, nullptr, nullptr);
            fs::path p = ce4.dir / "policy.json";
            writeTextFile(p, make3DCapabilityPolicy(5000u, external_pinned_sha).dump(2) + "\n");
            runGateAndAssert(reify_bin, p, ce4.bundle_json, work / "out_CE4", 1,
                             "CE-4 Self-Copied frame_ref (Policy Pin Mismatch)", "visual.ref_frame_pin_mismatch");
        }

        // =====================================================================
        // CE-7: Genre-neutral policy numeric upper-bound tamper -> REJECT (exit 1, 0 receipts)
        // =====================================================================
        {
            Json p_mae = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
            p_mae["G4"]["max_rgb_mae8"] = 1e9;
            fs::path pm = work / "CE7_MAE_TAMPER/policy.json";
            writeTextFile(pm, p_mae.dump(2) + "\n");
            runGateAndAssert(reify_bin, pm, clean_3d.bundle_json, work / "out_CE7_MAE", 1,
                             "CE-7a Policy Upper-Bound Tamper (G4.max_rgb_mae8=1e9)",
                             "policy.max_rgb_mae8_out_of_bounds");

            Json p_pen = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
            p_pen["G2"]["max_penetration_mm"] = 1e9;
            fs::path pp = work / "CE7_PEN_TAMPER/policy.json";
            writeTextFile(pp, p_pen.dump(2) + "\n");
            runGateAndAssert(reify_bin, pp, clean_3d.bundle_json, work / "out_CE7_PEN", 1,
                             "CE-7b Policy Upper-Bound Tamper (G2.max_penetration_mm=1e9)",
                             "policy.max_penetration_mm_out_of_bounds");
        }

        // =====================================================================
        // LEGACY G_GROUND FAIL-CLOSED REGRESSION SUITE (exit 1, 0 receipts, NEVER silent pass!)
        // =====================================================================
        {
            // L-1: Standalone legacy ae.policy/ground-1 + G_GROUND + ae.ground_bundle/1 -> FAIL-CLOSED exit 1
            const fs::path l1_dir = work / "LEGACY_L1_STANDALONE";
            Json l1_pol = Json::object();
            l1_pol["version"] = "ae.policy/ground-1";
            Json gg = Json::object();
            gg["max_float_mm"] = 5.0;
            gg["max_sink_mm"] = 25.0;
            gg["max_slip_mm"] = 2.0;
            gg["min_actor_tris"] = 5000;
            gg["min_active_bones"] = 16;
            gg["min_contact_shadow_attenuation"] = 0.15;
            gg["pinned_terrain_object_ids"] = Json(Json::Array{1});
            gg["pinned_actor_object_ids"] = Json(Json::Array{10});
            l1_pol["G_GROUND"] = gg;
            fs::path l1_pp = l1_dir / "ground_policy.json";
            writeTextFile(l1_pp, l1_pol.dump(2) + "\n");

            Json l1_bnd = Json::object();
            l1_bnd["version"] = "ae.ground_bundle/1";
            l1_bnd["game_id"] = "legacy_ground_game";
            l1_bnd["run_id"] = "legacy-run-1";
            l1_bnd["scene_layout_hash"] = "0xdd55abc5503b9d68";
            l1_bnd["artifacts"] = Json::object();
            fs::path l1_bp = l1_dir / "ground_bundle.json";
            writeTextFile(l1_bp, l1_bnd.dump(2) + "\n");

            runGateAndAssert(reify_bin, l1_pp, l1_bp, work / "out_LEGACY_L1", 1,
                             "LEGACY-L1 Standalone ae.policy/ground-1 + G_GROUND Fail-Closed Reject",
                             "policy.additional_property_rejected");

            // L-2: ae.policy/1 with additional property "G_GROUND" -> FAIL-CLOSED exit 1
            Json l2_pol = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
            l2_pol["version"] = "ae.policy/1";
            l2_pol.asObject().erase("capabilities");
            l2_pol["G_GROUND"] = gg;
            fs::path l2_pp = work / "LEGACY_L2_POL1/policy.json";
            writeTextFile(l2_pp, l2_pol.dump(2) + "\n");
            runGateAndAssert(reify_bin, l2_pp, clean_3d.bundle_json, work / "out_LEGACY_L2", 1,
                             "LEGACY-L2 ae.policy/1 with G_GROUND Fail-Closed Reject",
                             "policy.additional_property_rejected");

            // L-3: ae.policy/2 declaring removed capability "ground_contact" -> FAIL-CLOSED exit 1
            Json l3_pol = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
            l3_pol["capabilities"] = Json(Json::Array{"3d_scene", "ground_contact", "text_ui", "audio", "custom_invariants"});
            fs::path l3_pp = work / "LEGACY_L3_CAP/policy.json";
            writeTextFile(l3_pp, l3_pol.dump(2) + "\n");
            runGateAndAssert(reify_bin, l3_pp, clean_3d.bundle_json, work / "out_LEGACY_L3", 1,
                             "LEGACY-L3 ae.policy/2 with ground_contact capability Fail-Closed Reject",
                             "policy.unknown_capability");

            // L-4: Valid ae.policy/2 paired with legacy ae.ground_bundle/1 -> FAIL-CLOSED exit 1
            fs::path l4_pp = work / "LEGACY_L4_BUNDLE/policy.json";
            writeTextFile(l4_pp, make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256).dump(2) + "\n");
            runGateAndAssert(reify_bin, l4_pp, l1_bp, work / "out_LEGACY_L4", 1,
                             "LEGACY-L4 Legacy ae.ground_bundle/1 Fail-Closed Reject",
                             "bundle.unsupported_version");

            // L-5: `reify schema` omits ground.policy/ground.bundle and keeps policy.schema.json additionalProperties=false
            const fs::path sch_dir = work / "LEGACY_L5_SCHEMAS";
            ProcOut r_sch = runCmd({reify_bin, "schema", "--out", sch_dir.string()});
            require(r_sch.exit_code == 0, "reify schema failed: " + r_sch.stdout_str);
            require(!fs::exists(sch_dir / "ground.policy.schema.json"),
                    "ground.policy.schema.json must not be emitted by reify schema");
            require(!fs::exists(sch_dir / "ground.bundle.schema.json"),
                    "ground.bundle.schema.json must not be emitted by reify schema");
            Json pol_sch = Json::parseFile((sch_dir / "policy.schema.json").string());
            require(pol_sch.at("additionalProperties").asBool() == false,
                    "policy.schema.json must enforce additionalProperties=false");
            require(!pol_sch.at("properties").has("G_GROUND"),
                    "policy.schema.json must not contain G_GROUND");
            for (const auto& c : pol_sch.at("properties").at("capabilities").at("items").at("enum").asArray()) {
                require(c.asString() != "ground_contact" && c.asString() != "grounded_actor",
                        "policy.schema.json capabilities enum must not contain removed ground capability");
            }
            std::cout << "[PASS] LEGACY-L5 reify schema purity & policy.schema.json additionalProperties=false\n";
        }

        // =====================================================================
        // PURE-CORE CONTRACT LOCKS (P0-1, P0-2, P1-1, P1-2, P1-3, P2-2)
        // =====================================================================
        {
            auto cloneClean3D = [&](const std::string& tag) -> fs::path {
                const fs::path dst = work / tag;
                fs::create_directories(dst);
                for (const auto& entry : fs::directory_iterator(clean_3d.dir)) {
                    if (!entry.is_regular_file()) continue;
                    fs::copy_file(entry.path(), dst / entry.path().filename(),
                                  fs::copy_options::overwrite_existing);
                }
                return dst;
            };
            const fs::path p_clean = work / "PURE_LOCKS_POLICY/policy.json";
            writeTextFile(p_clean, make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256).dump(2) + "\n");

            // LOCK-P0-1a: Bundle game_id spoofed to bypass per-game L3 coverage -> REJECT (exit 1, 0 receipts)
            {
                const fs::path d = cloneClean3D("LOCK_P0_1A_BUNDLE_GID");
                Json b = Json::parseFile((d / "bundle.json").string());
                b["game_id"] = "spoofed_other_game";
                writeTextFile(d / "bundle.json", b.dump(2) + "\n");
                Json pol = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                pol["G1"]["required_l3_cells_by_game"]["spoofed_other_game"] = Json(Json::Array{"step_tick"});
                const fs::path pp = d / "policy.json";
                writeTextFile(pp, pol.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp, d / "bundle.json", work / "out_LOCK_P0_1A", 1,
                                 "LOCK-P0-1a Bundle game_id vs Plugin game_id Mismatch",
                                 "gate.game_id_mismatch");
            }

            // LOCK-P0-1b: Tape header game_id mutated to foreign game -> REJECT (exit 1, 0 receipts)
            {
                const fs::path d = cloneClean3D("LOCK_P0_1B_TAPE_GID");
                InputTapeV3Data td;
                readInputTapeV3((d / "input.aei3").string(), td);
                writeInputTapeV3((d / "input.aei3").string(),
                                 td.header.seed, td.header.tick_hz, "foreign_game_id",
                                 td.header.config_xxh3_64, td.header.data_pack_xxh3_64,
                                 td.header.speed_num, td.header.speed_den,
                                 td.header.tick_count, td.events, td.payload_bytes);
                Json b = Json::parseFile((d / "bundle.json").string());
                b["artifacts"]["input_tape"] = makeArt(d, "input.aei3");
                b["input_tape_sha256"] = b["artifacts"]["input_tape"].at("sha256");
                writeTextFile(d / "bundle.json", b.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d / "bundle.json", work / "out_LOCK_P0_1B", 1,
                                 "LOCK-P0-1b Tape game_id vs Plugin game_id Mismatch",
                                 "gate.tape_game_id_mismatch");
            }

            // LOCK-P0-2a: V3 tape pins config_xxh3_64 != 0, but bundle & CLI omit config -> REJECT (exit 1, 0 receipts)
            {
                const fs::path d = cloneClean3D("LOCK_P0_2A_CFG_MISSING");
                InputTapeV3Data td;
                readInputTapeV3((d / "input.aei3").string(), td);
                writeInputTapeV3((d / "input.aei3").string(),
                                 td.header.seed, td.header.tick_hz, "v3_full_contract",
                                 0x1122334455667788ULL, td.header.data_pack_xxh3_64,
                                 td.header.speed_num, td.header.speed_den,
                                 td.header.tick_count, td.events, td.payload_bytes);
                Json b = Json::parseFile((d / "bundle.json").string());
                b["artifacts"]["input_tape"] = makeArt(d, "input.aei3");
                b["input_tape_sha256"] = b["artifacts"]["input_tape"].at("sha256");
                writeTextFile(d / "bundle.json", b.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d / "bundle.json", work / "out_LOCK_P0_2A", 1,
                                 "LOCK-P0-2a V3 Tape config_xxh3_64 Missing Fail-Closed Reject",
                                 "provenance.tape_config_xxh3_64_mismatch");
            }

            // LOCK-P0-2b: V3 tape pins data_pack_xxh3_64 != 0, but bundle & CLI omit data_pack -> REJECT (exit 1, 0 receipts)
            {
                const fs::path d = cloneClean3D("LOCK_P0_2B_DP_MISSING");
                InputTapeV3Data td;
                readInputTapeV3((d / "input.aei3").string(), td);
                writeInputTapeV3((d / "input.aei3").string(),
                                 td.header.seed, td.header.tick_hz, "v3_full_contract",
                                 td.header.config_xxh3_64, 0x8877665544332211ULL,
                                 td.header.speed_num, td.header.speed_den,
                                 td.header.tick_count, td.events, td.payload_bytes);
                Json b = Json::parseFile((d / "bundle.json").string());
                b["artifacts"]["input_tape"] = makeArt(d, "input.aei3");
                b["input_tape_sha256"] = b["artifacts"]["input_tape"].at("sha256");
                writeTextFile(d / "bundle.json", b.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d / "bundle.json", work / "out_LOCK_P0_2B", 1,
                                 "LOCK-P0-2b V3 Tape data_pack_xxh3_64 Missing Fail-Closed Reject",
                                 "provenance.tape_data_pack_xxh3_64_mismatch");
            }

            // LOCK-P1-1a/b/c: Bundle abi_version mismatch (V1/V2 on V3 plugin) & tape tick_hz mismatch (60 -> 30)
            {
                const fs::path d1 = cloneClean3D("LOCK_P1_1A_ABI_V1");
                Json b1 = Json::parseFile((d1 / "bundle.json").string());
                b1["abi_version"] = 1;
                b1["abi_layout_hash"] = hexU64(ae_abi_compute_layout_hash());
                writeTextFile(d1 / "bundle.json", b1.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d1 / "bundle.json", work / "out_LOCK_P1_1A", 1,
                                 "LOCK-P1-1a Bundle abi_version=1 on V3 Plugin Reject",
                                 "gate.abi_version_mismatch");

                const fs::path d2 = cloneClean3D("LOCK_P1_1B_ABI_V2");
                Json b2 = Json::parseFile((d2 / "bundle.json").string());
                b2["abi_version"] = 2;
                b2["abi_layout_hash"] = hexU64(ae_abi_v2_compute_layout_hash());
                writeTextFile(d2 / "bundle.json", b2.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d2 / "bundle.json", work / "out_LOCK_P1_1B", 1,
                                 "LOCK-P1-1b Bundle abi_version=2 on V3 Plugin Reject",
                                 "gate.abi_version_mismatch");

                const fs::path d3 = cloneClean3D("LOCK_P1_1C_TAPE_HZ");
                InputTapeV3Data td;
                readInputTapeV3((d3 / "input.aei3").string(), td);
                writeInputTapeV3((d3 / "input.aei3").string(),
                                 td.header.seed, 30u, "v3_full_contract",
                                 td.header.config_xxh3_64, td.header.data_pack_xxh3_64,
                                 td.header.speed_num, td.header.speed_den,
                                 td.header.tick_count, td.events, td.payload_bytes);
                Json b3 = Json::parseFile((d3 / "bundle.json").string());
                b3["artifacts"]["input_tape"] = makeArt(d3, "input.aei3");
                b3["input_tape_sha256"] = b3["artifacts"]["input_tape"].at("sha256");
                writeTextFile(d3 / "bundle.json", b3.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d3 / "bundle.json", work / "out_LOCK_P1_1C", 1,
                                 "LOCK-P1-1c Tape tick_hz 30 vs Plugin 60 Mismatch Reject",
                                 "gate.tape_tick_hz_mismatch");
            }

            // LOCK-P1-2: Object capabilities, min_ticks=0, missing capabilities, artifact extra prop, empty artifact
            {
                Json p_obj = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                Json caps_obj = Json::object();
                caps_obj["custom_invariants"] = false;
                caps_obj["text_ui"] = false;
                p_obj["capabilities"] = caps_obj;
                const fs::path pp_obj = work / "LOCK_P1_2A/policy.json";
                writeTextFile(pp_obj, p_obj.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_obj, clean_3d.bundle_json, work / "out_LOCK_P1_2A", 1,
                                 "LOCK-P1-2a Object capabilities Rejected (blocks zero-gate pass)",
                                 "policy.missing_or_invalid_capabilities");

                Json p_zt = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                p_zt["G1"]["min_ticks"] = 0;
                const fs::path pp_zt = work / "LOCK_P1_2B/policy.json";
                writeTextFile(pp_zt, p_zt.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_zt, clean_3d.bundle_json, work / "out_LOCK_P1_2B", 1,
                                 "LOCK-P1-2b G1.min_ticks=0 Rejected",
                                 "policy.G1.invalid_min_ticks");

                Json p_nc = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                p_nc.asObject().erase("capabilities");
                const fs::path pp_nc = work / "LOCK_P1_2C/policy.json";
                writeTextFile(pp_nc, p_nc.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_nc, clean_3d.bundle_json, work / "out_LOCK_P1_2C", 1,
                                 "LOCK-P1-2c ae.policy/2 Missing capabilities Rejected",
                                 "policy.missing_or_invalid_capabilities");

                const fs::path d_mal = cloneClean3D("LOCK_P1_2D_ART_EXTRA");
                Json b_mal = Json::parseFile((d_mal / "bundle.json").string());
                b_mal["artifacts"]["plugin_so"]["obsolete"] = true;
                writeTextFile(d_mal / "bundle.json", b_mal.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d_mal / "bundle.json", work / "out_LOCK_P1_2D", 1,
                                 "LOCK-P1-2d Bundle Artifact Extra Property Rejected",
                                 "bundle.artifact_additional_property_rejected");

                const fs::path d_emp = cloneClean3D("LOCK_P1_2E_ART_EMPTY");
                Json b_emp = Json::parseFile((d_emp / "bundle.json").string());
                b_emp["artifacts"]["unknown_artifact"] = Json::object();
                writeTextFile(d_emp / "bundle.json", b_emp.dump(2) + "\n");
                runGateAndAssert(reify_bin, p_clean, d_emp / "bundle.json", work / "out_LOCK_P1_2E", 1,
                                 "LOCK-P1-2e Bundle Empty Artifact Rejected",
                                 "bundle.artifact_missing_or_invalid_path");
            }

            // LOCK-P1-3: Footless rigged_character (no ik_foot_slide_um, no hitstop_cancel_error) -> PASS (0/1)
            {
                const fs::path d_rig = cloneClean3D("LOCK_P1_3_FOOTLESS_RIG");
                Json ev = Json::parseFile((d_rig / "evidence.json").string());
                ev["G3"].asObject().erase("ik_foot_slide_um");
                writeTextFile(d_rig / "evidence.json", ev.dump(2) + "\n");
                Json b = Json::parseFile((d_rig / "bundle.json").string());
                b["artifacts"]["evidence_json"] = makeArt(d_rig, "evidence.json");
                writeTextFile(d_rig / "bundle.json", b.dump(2) + "\n");

                Json p_rig = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                p_rig["capabilities"].push("rigged_character");
                const fs::path pp_rig = d_rig / "policy.json";
                writeTextFile(pp_rig, p_rig.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_rig, d_rig / "bundle.json", work / "out_LOCK_P1_3", 0,
                                 "LOCK-P1-3 Footless rigged_character G3 Pass (no biped/fighting hardcoding)");
            }

            // LOCK-P2-2: reify inspect out-of-bounds pixel returns structured error (valid=false, clamped=false, rc=1)
            {
                ProcOut r_oob = runCmd({
                    reify_bin, "inspect", "--game", (clean_3d.dir / "plugin.so").string(), "--no-gpu",
                    "--width", "320", "--height", "180", "--pixel", "640,360"
                });
                require(r_oob.exit_code == 1,
                        "LOCK-P2-2 expected exit 1 for OOB pixel, got " + std::to_string(r_oob.exit_code));
                Json j = Json::parse(r_oob.stdout_str);
                require(j.has("valid") && j.at("valid").asBool() == false, "LOCK-P2-2 valid must be false");
                require(j.at("error_code").asString() == "INSPECT_PIXEL_OUT_OF_BOUNDS", "LOCK-P2-2 error_code mismatch");
                require(j.at("clamped").asBool() == false, "LOCK-P2-2 clamped must be false");
                require(j.at("requested_pixel").asArray()[0].asInt() == 640 &&
                        j.at("requested_pixel").asArray()[1].asInt() == 360, "LOCK-P2-2 requested_pixel mismatch");
                require(j.at("frame_dims").asArray()[0].asInt() == 320 &&
                        j.at("frame_dims").asArray()[1].asInt() == 180, "LOCK-P2-2 frame_dims mismatch");
                std::cout << "[PASS] LOCK-P2-2 reify inspect OOB pixel returns structured error (valid=false, clamped=false, rc=1)\n";
            }

            // LOCK-P1-A: play --replay & diff --game MUST reject foreign game_id & mismatched tick_hz tapes
            {
                InputTapeV3Data td;
                readInputTapeV3((clean_3d.dir / "input.aei3").string(), td);
                const fs::path foreign_tape = work / "LOCK_P1_A_foreign.aei3";
                const fs::path hz_tape = work / "LOCK_P1_A_hz30.aei3";
                writeInputTapeV3(foreign_tape.string(),
                                 td.header.seed, td.header.tick_hz, "foreign_game_id",
                                 td.header.config_xxh3_64, td.header.data_pack_xxh3_64,
                                 td.header.speed_num, td.header.speed_den,
                                 td.header.tick_count, td.events, td.payload_bytes);
                writeInputTapeV3(hz_tape.string(),
                                 td.header.seed, 30u, "v3_full_contract",
                                 td.header.config_xxh3_64, td.header.data_pack_xxh3_64,
                                 td.header.speed_num, td.header.speed_den,
                                 td.header.tick_count, td.events, td.payload_bytes);
                const std::string pso = (clean_3d.dir / "plugin.so").string();
                const std::string clean_tape = (clean_3d.dir / "input.aei3").string();

                ProcOut p_for = runCmd({reify_bin, "play", "--game", pso, "--headless-window", "--replay", foreign_tape.string()});
                require(p_for.exit_code != 0, "LOCK-P1-A play foreign tape must fail");
                require(Json::parse(p_for.stdout_str).at("error_code").asString() == "GAME_ID_MISMATCH",
                        "LOCK-P1-A play foreign tape error_code mismatch");

                ProcOut p_hz = runCmd({reify_bin, "play", "--game", pso, "--headless-window", "--replay", hz_tape.string()});
                require(p_hz.exit_code != 0, "LOCK-P1-A play 30Hz tape must fail");
                require(Json::parse(p_hz.stdout_str).at("error_code").asString() == "TICK_HZ_MISMATCH",
                        "LOCK-P1-A play 30Hz tape error_code mismatch");

                ProcOut d_for = runCmd({reify_bin, "diff", "--game", pso, "--tape-a", clean_tape, "--tape-b", foreign_tape.string(), "--fail-on-diff"});
                require(d_for.exit_code != 0, "LOCK-P1-A diff foreign tape must fail");
                require(Json::parse(d_for.stdout_str).at("error_code").asString() == "GAME_ID_MISMATCH",
                        "LOCK-P1-A diff foreign tape error_code mismatch");

                ProcOut d_hz = runCmd({reify_bin, "diff", "--game", pso, "--tape-a", clean_tape, "--tape-b", hz_tape.string(), "--fail-on-diff"});
                require(d_hz.exit_code != 0, "LOCK-P1-A diff 30Hz tape must fail");
                require(Json::parse(d_hz.stdout_str).at("error_code").asString() == "TICK_HZ_MISMATCH",
                        "LOCK-P1-A diff 30Hz tape error_code mismatch");
                std::cout << "[PASS] LOCK-P1-A play --replay & diff --game reject foreign game_id & 30Hz tapes\n";
            }

            // LOCK-P1-B: Nested policy.schema.json constraints (G1 array map & G5 min_wcag_contrast=0) -> REJECT (1/0)
            {
                Json p_g1arr = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                p_g1arr["G1"]["required_l3_cells_by_game"] = Json(Json::Array{"step_ok"});
                const fs::path pp_g1arr = work / "LOCK_P1_B1/policy.json";
                writeTextFile(pp_g1arr, p_g1arr.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_g1arr, clean_3d.bundle_json, work / "out_LOCK_P1_B1", 1,
                                 "LOCK-P1-B1 G1 required_l3_cells_by_game Array Rejected",
                                 "policy.G1.invalid_required_l3_cells_by_game");

                Json p_g5c = make3DCapabilityPolicy(5000u, clean_3d.ref_frame_sha256);
                p_g5c["G5"]["min_wcag_contrast"] = 0.0;
                const fs::path pp_g5c = work / "LOCK_P1_B2/policy.json";
                writeTextFile(pp_g5c, p_g5c.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_g5c, clean_3d.bundle_json, work / "out_LOCK_P1_B2", 1,
                                 "LOCK-P1-B2 G5 min_wcag_contrast=0 Rejected",
                                 "policy.G5.invalid_min_wcag_contrast");
            }

            // LOCK-P1-C: rigged_character-only policy without G3.max_cancel_um applies default 100um (6000um REJECT, 0um PASS)
            {
                Json p_rig_only = Json::object();
                p_rig_only["version"] = "ae.policy/2";
                p_rig_only["capabilities"] = Json(Json::Array{"rigged_character"});
                const fs::path pp_rig_only = work / "LOCK_P1_C/policy.json";
                writeTextFile(pp_rig_only, p_rig_only.dump(2) + "\n");

                const fs::path d_hi = cloneClean3D("LOCK_P1_C_HI");
                Json ev_hi = Json::parseFile((d_hi / "evidence.json").string());
                ev_hi["G3"]["cancel_continuity_um"] = 6000.0;
                writeTextFile(d_hi / "evidence.json", ev_hi.dump(2) + "\n");
                Json b_hi = Json::parseFile((d_hi / "bundle.json").string());
                b_hi["artifacts"]["evidence_json"] = makeArt(d_hi, "evidence.json");
                writeTextFile(d_hi / "bundle.json", b_hi.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_rig_only, d_hi / "bundle.json", work / "out_LOCK_P1_C_HI", 1,
                                 "LOCK-P1-C1 rigged_character-only (no max_cancel_um) Rejects 6000um",
                                 "cancel_continuity_um");

                const fs::path d_lo = cloneClean3D("LOCK_P1_C_LO");
                Json ev_lo = Json::parseFile((d_lo / "evidence.json").string());
                ev_lo["G3"]["cancel_continuity_um"] = 0.0;
                writeTextFile(d_lo / "evidence.json", ev_lo.dump(2) + "\n");
                Json b_lo = Json::parseFile((d_lo / "bundle.json").string());
                b_lo["artifacts"]["evidence_json"] = makeArt(d_lo, "evidence.json");
                writeTextFile(d_lo / "bundle.json", b_lo.dump(2) + "\n");
                runGateAndAssert(reify_bin, pp_rig_only, d_lo / "bundle.json", work / "out_LOCK_P1_C_LO", 0,
                                 "LOCK-P1-C2 rigged_character-only (no max_cancel_um) Accepts 0um");
            }

            // LOCK-P2-B: Early preflight abort (config mismatch) MUST report unexecuted active G5 as "not_run" (NEVER "pass")
            {
                Json rpt_p02 = Json::parseFile((work / "out_LOCK_P0_2A/report.json").string());
                const std::string g5_st = rpt_p02.at("gates").at("G5").asString();
                require(g5_st == "not_run",
                        "LOCK-P2-B expected unexecuted active G5 == 'not_run' on early abort, got '" + g5_st + "'");
                std::cout << "[PASS] LOCK-P2-B Early preflight abort reports unexecuted active G5 as 'not_run'\n";
            }
        }

        fs::remove_all(work);
        std::cout << "\nALL GENRE-NEUTRAL COUNTEREXAMPLES & LEGACY G_GROUND FAIL-CLOSED LOCKS PASSED!\n";
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "ERROR: " << exc.what() << "\n";
        return 1;
    }
}
