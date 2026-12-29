#!/usr/bin/env python3
"""
End-to-end single-run_id `reify gate` verification driver for a native ABI v2 game plugin
(`ae_game_v2_entry` + `AeGameV2Ext`).
Exercises strictly via the `reify`/`ae` CLI:
  1. `reify abi` (live V1/V2/V3 layout hash)
  2. `reify run --mode bot --sandbox` & `reify run --mode replay --sandbox` (`bot == replay`)
  3. `reify fuzz` (L1 invariants + L3 coverage + snapshot checks)
  4. `reify selfplay` (1,000 games deterministic balance)
  5. `reify gate` (G1..G6 verification in isolated worker + atomic `receipt.sha256`)

Requires independent `--ref-frame` and `--actor-mesh` inputs; fails closed rather than
copying the actual rendered frame as its own reference or fabricating a synthetic mesh.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_json(cmd, check=True):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p.returncode, json.loads(p.stdout), p.stderr


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_entry(base: Path, name: str) -> dict:
    p = base / name
    return {"path": name, "sha256": sha256_file(p), "bytes": p.stat().st_size}


def require_existing_file(raw_path: str, flag_name: str) -> Path:
    p = Path(raw_path).resolve()
    if not p.is_file():
        raise RuntimeError(f"Missing required independent artifact for {flag_name}: {p}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae-bin", required=True)
    ap.add_argument("--plugin-so", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--ref-frame",
        required=True,
        help="Path to an independent reference .aeraw/.png frame (must not be copied from the live run)",
    )
    ap.add_argument(
        "--actor-mesh",
        required=True,
        help="Path to a real exported actor .aemesh/.glb asset (synthetic cube fabrication is forbidden)",
    )
    ap.add_argument("--run-id", default="game-v2-gate-g5-main")
    ap.add_argument("--game-id", default="game_v2_native")
    ap.add_argument("--ticks", type=int, default=180)
    ap.add_argument("--fuzz-ticks", type=int, default=150000)
    args = ap.parse_args()

    if args.ticks <= 0:
        raise RuntimeError(f"--ticks must be > 0, got {args.ticks}")
    if args.fuzz_ticks <= 0:
        raise RuntimeError(f"--fuzz-ticks must be > 0, got {args.fuzz_ticks}")

    plugin_path = require_existing_file(args.plugin_so, "--plugin-so")
    ref_frame_src = require_existing_file(args.ref_frame, "--ref-frame")
    actor_mesh_src = require_existing_file(args.actor_mesh, "--actor-mesh")

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    bundle_dir = out_dir / "bundle"
    bot_dir = bundle_dir / "bot"
    rep_dir = bundle_dir / "replay"
    fuzz_dir = bundle_dir / "fuzz"
    gate_out = out_dir / "gate_verdict"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    _, abi_j, _ = run_json([args.ae_bin, "abi"])

    tape_path = bundle_dir / "input.aei1"
    wav_path = bundle_dir / "master.wav"
    pre_path = bundle_dir / "master_prewrite.f32"
    render_tick = min(60, args.ticks)

    _, bot_j, _ = run_json([
        args.ae_bin, "run", "--game", str(plugin_path), "--mode", "bot", "--sandbox",
        "--seed", "20261227", "--ticks", str(args.ticks),
        "--record", str(tape_path),
        "--render-tick", str(render_tick),
        "--write-wav", str(wav_path),
        "--write-prewrite", str(pre_path),
        "--out", str(bot_dir),
    ])

    _, rep_j, _ = run_json([
        args.ae_bin, "run", "--game", str(plugin_path), "--mode", "replay", "--sandbox",
        "--input", str(tape_path),
        "--render-tick", str(render_tick),
        "--out", str(rep_dir),
    ])

    bot_eq_replay = (
        bot_j["state_chain_sha256"] == rep_j["state_chain_sha256"]
        and bot_j["hud_chain_sha256"] == rep_j["hud_chain_sha256"]
        and bot_j["contact_chain_sha256"] == rep_j["contact_chain_sha256"]
        and bot_j["audio_chain_sha256"] == rep_j["audio_chain_sha256"]
    )
    if not bot_eq_replay:
        raise RuntimeError(f"bot != replay on {plugin_path.name}")

    bot_frame_src = bot_dir / "bot_frame.aeraw"
    rep_frame_src = rep_dir / "replay_frame.aeraw"
    if not bot_frame_src.is_file() or not rep_frame_src.is_file():
        raise RuntimeError(
            f"Expected rendered frames missing: bot={bot_frame_src.exists()} replay={rep_frame_src.exists()}"
        )

    actual_sha = sha256_file(bot_frame_src)
    repeat_sha = sha256_file(rep_frame_src)
    ref_sha = sha256_file(ref_frame_src)
    if ref_sha == actual_sha:
        raise RuntimeError(
            "Independent --ref-frame is byte-identical to bot_frame.aeraw; self-copied reference frames are rejected"
        )
    repeat_frame_mismatches = 0 if actual_sha == repeat_sha else 1

    shutil.copy2(bot_frame_src, bundle_dir / "frame_actual.aeraw")
    shutil.copy2(rep_frame_src, bundle_dir / "frame_repeat.aeraw")
    shutil.copy2(ref_frame_src, bundle_dir / "frame_ref.aeraw")
    shutil.copy2(actor_mesh_src, bundle_dir / "actor.aemesh")
    shutil.copy2(plugin_path, bundle_dir / "plugin.so")

    _, fuzz_j, _ = run_json([
        args.ae_bin, "fuzz", "--game", str(plugin_path),
        "--seed", "20261227", "--ticks", str(args.fuzz_ticks),
        "--require-l3", "--out", str(fuzz_dir),
    ])

    _, sp_j, _ = run_json([
        args.ae_bin, "selfplay", "--game", str(plugin_path),
        "--seed", "20261227", "--games", "1000", "--max-ticks", "500",
    ])

    _, mesh_inspect_j, _ = run_json([
        args.ae_bin, "inspect", "--mesh", str(bundle_dir / "actor.aemesh"),
    ])

    l3_cells = [
        "thermal_mode_switch",
        "drill_rate_shift",
        "vent_damper_toggle",
        "colony_horizon_resolve",
    ]
    g2_evidence = {}
    for key in ("worst_pose", "max_penetration_mm", "min_area_ratio", "max_area_ratio"):
        if key in mesh_inspect_j:
            g2_evidence[key] = mesh_inspect_j[key]

    g3_evidence = {
        "contact_sample_offset_max": bot_j["contact_sample_offset_max"],
        "contact_without_sound": bot_j["contact_without_sound"],
    }
    if "ik_foot_slide_um" in bot_j:
        g3_evidence["ik_foot_slide_um"] = bot_j["ik_foot_slide_um"]
    if "cancel_continuity_um" in bot_j:
        g3_evidence["cancel_continuity_um"] = bot_j["cancel_continuity_um"]

    evidence = {
        "run_id": args.run_id,
        "G1": {
            "fuzz_ticks": fuzz_j["ticks_executed"],
            "violations_total": 1 if fuzz_j.get("found_violation") else 0,
            "snapshot_checks": fuzz_j["snapshot_checks"],
            "snapshot_mismatches": fuzz_j["snapshot_mismatches"],
            "live_equals_replay": bot_eq_replay,
            "state_chain_sha256": bot_j["state_chain_sha256"],
            "l3_event_mask": bot_j["l3_event_mask"],
            "l3_coverage": fuzz_j["l3_matrix"]["hits"],
            "l3_required_cells": l3_cells,
        },
        "G2": g2_evidence,
        "G3": g3_evidence,
        "G4": {
            "nan_pixels": bot_j["render"]["nan_pixels"],
            "inf_pixels": bot_j["render"]["inf_pixels"],
            "repeat_frame_mismatches": repeat_frame_mismatches,
        },
        "G5": {
            "hud_overlap_pairs": bot_j["hud_overlap_pairs"],
            "hud_out_of_safe_area": bot_j["hud_out_of_safe_area"],
            "hud_min_wcag_contrast": bot_j["hud_min_wcag_contrast"],
        },
        "G6": {
            "games": sp_j["games"],
            "p0_wins": sp_j["p0_wins"],
            "p1_wins": sp_j["p1_wins"],
            "unfinished": sp_j["unfinished"],
            "deadlocks": sp_j["deadlocks"],
            "p0_win_rate": sp_j["p0_win_rate"],
            "median_ticks": sp_j["median_ticks"],
            "first_unfinished_seed": sp_j.get("first_unfinished_seed", 0),
        },
    }
    (bundle_dir / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    arts = {
        "evidence_json": artifact_entry(bundle_dir, "evidence.json"),
        "input_tape": artifact_entry(bundle_dir, "input.aei1"),
        "frame_actual": artifact_entry(bundle_dir, "frame_actual.aeraw"),
        "frame_ref": artifact_entry(bundle_dir, "frame_ref.aeraw"),
        "frame_repeat": artifact_entry(bundle_dir, "frame_repeat.aeraw"),
        "audio_wav": artifact_entry(bundle_dir, "master.wav"),
        "audio_prewrite": artifact_entry(bundle_dir, "master_prewrite.f32"),
        "mesh_aemesh": artifact_entry(bundle_dir, "actor.aemesh"),
        "plugin_so": artifact_entry(bundle_dir, "plugin.so"),
    }
    bundle = {
        "version": "ae.bundle/1",
        "game_id": args.game_id,
        "run_id": args.run_id,
        "abi_version": 1,
        "abi_layout_hash": abi_j["layout_hash"],
        "plugin_sha256": arts["plugin_so"]["sha256"],
        "input_tape_sha256": arts["input_tape"]["sha256"],
        "tick_count": args.ticks,
        "sample_rate": 48000,
        "audio_frames": args.ticks * 800,
        "artifacts": arts,
    }
    bundle_json = bundle_dir / "bundle.json"
    bundle_json.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")

    policy = {
        "version": "ae.policy/1",
        "G1": {
            "min_ticks": 100000,
            "independent_fuzz_ticks": 50000,
            "require_all_l3_cells": True,
            "required_l3_cells_by_game": {args.game_id: l3_cells},
        },
        "G2": {"max_penetration_mm": 20.0, "min_area_ratio": 0.35, "max_area_ratio": 2.60},
        "G3": {"max_slide_um": 100.0, "max_cancel_um": 100.0, "max_sample_offset": 0},
        "G4": {"max_rgb_mae8": 6.0},
        "G5": {"lufs_min": -36.0, "lufs_max": -12.0, "max_dbtp": -1.5, "max_abs_dc": 0.001, "min_wcag_contrast": 4.5},
        "G6": {
            "min_games": 1000,
            "independent_verify_games": 1000,
            "win_rate_min": 0.35,
            "win_rate_max": 0.65,
            "median_ticks_min": 10,
            "median_ticks_max": 450,
        },
    }
    policy_path = out_dir / "policy.json"
    policy_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    policy_sha = sha256_file(policy_path)

    rc, gate_j, gate_err = run_json([
        args.ae_bin, "gate",
        "--policy", str(policy_path),
        "--policy-sha", policy_sha,
        "--bundle", str(bundle_json),
        "--out", str(gate_out),
        "--timeout-ms", "60000",
    ], check=False)

    receipt_path = gate_out / "receipt.sha256"
    summary = {
        "run_id": args.run_id,
        "gate_exit_code": rc,
        "receipt_written": receipt_path.exists(),
        "receipt_sha256": receipt_path.read_text(encoding="utf-8").strip() if receipt_path.exists() else "",
        "bot_equals_replay": bot_eq_replay,
        "repeat_frame_mismatches": repeat_frame_mismatches,
        "state_chain_sha256": bot_j["state_chain_sha256"],
        "fuzz_ticks": fuzz_j["ticks_executed"],
        "selfplay_games": sp_j["games"],
        "selfplay_p0_win_rate": sp_j["p0_win_rate"],
        "selfplay_median_ticks": sp_j["median_ticks"],
        "gate_verdict": gate_j,
    }
    print(json.dumps(summary, indent=2))
    if rc != 0 or not receipt_path.exists():
        print("GATE STDERR:", gate_err, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
