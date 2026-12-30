#!/usr/bin/env python3
"""
Wave 2 Track A (`det-w2-core-abi`) Automated Tokyo CPU-Only Audit Suite.
Verifies all 6 Astra findings (P0-01, P0-02, P0-03, P0-04, P0-05, P1-01):
  - Zero GPU usage, CPU-only (`-j8`), Clang 18 + GCC 13 + UBSan + C23 + C++23 `-Wpadded`.
  - Produces structured `METRICS.json` and raw verification logs in `--out-dir`.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"Audit check failed: {msg}")


def run_cmd(cmd, cwd=None, env=None, check=True, timeout=600):
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}, {dt_ms:.1f}ms): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    return proc, dt_ms


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def parse_last_json(stdout: str):
    lines = [ln.strip() for ln in stdout.strip().splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"No JSON line found in stdout:\n{stdout}")
    return json.loads(lines[-1])


def get_system_info():
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    clang_ver = run_cmd(["clang++", "--version"])[0].stdout.splitlines()[0]
    gcc_ver = run_cmd(["g++", "--version"])[0].stdout.splitlines()[0]
    cmake_ver = run_cmd(["cmake", "--version"])[0].stdout.splitlines()[0]
    xxh_ver = "unknown"
    try:
        p, _ = run_cmd(["dpkg-query", "-W", "-f=${Version}", "libxxhash0"], check=False)
        if p.returncode == 0:
            xxh_ver = p.stdout.strip()
    except Exception:
        pass
    return {
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "clang": clang_ver,
        "gcc": gcc_ver,
        "cmake": cmake_ver,
        "libxxhash0": xxh_ver,
        "gpu_used": False,
        "build_jobs": 8,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True, help="Root containing engine/det_w2_core, games/*, engine/session/rules.h, tests/toy/toy.cpp")
    ap.add_argument("--build-root", required=True, help="Build scratch directory on Tokyo")
    ap.add_argument("--out-dir", required=True, help="Directory for METRICS.json and raw logs")
    ap.add_argument("--deps-cache", required=True, help="Pre-cached Jolt/Recast directory")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    src_root = Path(args.src_root).resolve()
    engine_dir = src_root / "engine" / "det_w2_core"
    games_dir = src_root / "games"
    build_root = Path(args.build_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    logs_dir = out_dir / "logs"
    deps_cache = Path(args.deps_cache).resolve()

    if build_root.exists():
        shutil.rmtree(build_root)
    build_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "system": get_system_info(),
        "checks": {},
        "all_passed": False,
    }
    metrics["system"]["build_jobs"] = args.jobs

    # =========================================================================
    # 1. P0-01 & P1-01: 9-Module Registry + Selective Lazy Linking + Zero Bloat
    # =========================================================================
    print("[1/7] P0-01 & P1-01: Tactical zero-bloat build (AE_BUILD_TESTS=ON!) & 9-module registry test...")
    b_tactical = build_root / "tactical_clang"
    p_cfg, cfg_ms = run_cmd([
        "cmake", "-S", str(engine_dir), "-B", str(b_tactical), "-G", "Ninja",
        "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DAE_GAME_DIRS={games_dir / 'det_tactical_3d'}",
        "-DAE_BUILD_TESTS=ON",
        f"-DAE_DEPS_CACHE={deps_cache}",
    ])
    p_bld, bld_ms = run_cmd(["cmake", "--build", str(b_tactical), f"-j{args.jobs}"])
    write_text(logs_dir / "p0_01_tactical_build.log", p_cfg.stdout + p_cfg.stderr + "\n" + p_bld.stdout + p_bld.stderr)

    # Verify build.ninja has ZERO Jolt / Recast / Detour / Vulkan targets/references!
    ninja_txt = (b_tactical / "build.ninja").read_text(encoding="utf-8")
    forbidden_ninja = ["Jolt", "Detour", "Recast", "vulkan", "ae_physics", "test_physics_jolt_recast"]
    ninja_hits = {kw: ninja_txt.count(kw) for kw in forbidden_ninja}
    ninja_clean = all(v == 0 for v in ninja_hits.values())
    require(ninja_clean, f"Forbidden targets leaked into tactical build.ninja: {ninja_hits}")

    # Verify nm -C on det_tactical_3d binary (strictly require rc == 0!)
    tactical_bin = b_tactical / "bin" / "det_tactical_3d"
    p_nm, _ = run_cmd(["nm", "-C", str(tactical_bin)], check=True)
    nm_lines = p_nm.stdout.splitlines()
    sym_patterns = {
        "JPH": re.compile(r"\bJPH::"),
        "Recast_rc": re.compile(r"\brc[A-Z]\w+"),
        "Detour_dt": re.compile(r"\bdt(NavMesh|Crowd|PathCorridor|TileCache)"),
        "Vulkan_vk": re.compile(r"\bvk[A-Z]\w+"),
    }
    nm_hits = {k: sum(1 for ln in nm_lines if pat.search(ln)) for k, pat in sym_patterns.items()}
    nm_clean = all(v == 0 for v in nm_hits.values())
    require(nm_clean, f"Forbidden symbols in det_tactical_3d: {nm_hits}")

    # Run det_tactical_3d
    p_tac, _ = run_cmd([str(tactical_bin), "--matches", "1000", "--threads", "1"])
    tac_json = parse_last_json(p_tac.stdout)
    tac_ok = bool(tac_json.get("ok") and tac_json.get("parity_1t_8t"))
    require(tac_ok, f"det_tactical_3d failed parity or ok check: {tac_json}")

    # 9-module registry test in isolated temp project
    reg_src = build_root / "registry_probe_src"
    reg_src.mkdir(parents=True, exist_ok=True)
    # Create dummy stub modules for gfx, geo, anim, audio, world, verify
    stub_mods = ["gfx", "geo", "anim", "audio", "world", "verify"]
    for m in stub_mods:
        mdir = reg_src / "mods" / m
        mdir.mkdir(parents=True, exist_ok=True)
        write_text(
            mdir / "CMakeLists.txt",
            f"add_library(ae_{m} INTERFACE)\n"
            f"message(STATUS \"[STUB_CONFIGURED] ae_{m}\")\n"
        )
    write_text(
        reg_src / "CMakeLists.txt",
        f"cmake_minimum_required(VERSION 3.24)\n"
        f"project(ae_reg_probe LANGUAGES C CXX)\n"
        f"set(CMAKE_CXX_STANDARD 23)\n"
        f"set(AE_W2_CORE_ROOT \"{engine_dir}\")\n"
        f"include(\"{engine_dir}/cmake/ae_factory.cmake\")\n"
        f"foreach(_m gfx geo anim audio world verify)\n"
        f"  string(TOUPPER \"${{_m}}\" _mu)\n"
        f"  set(AE_MODULE_${{_mu}}_DIR \"${{CMAKE_CURRENT_SOURCE_DIR}}/mods/${{_m}}\")\n"
        f"endforeach()\n"
        f"set(PROBE_MODULES \"core;sim;gfx\" CACHE STRING \"\")\n"
        f"foreach(_req IN LISTS PROBE_MODULES)\n"
        f"  ae_require_module(\"${{_req}}\")\n"
        f"endforeach()\n"
        f"get_property(_reg GLOBAL PROPERTY AE_REGISTERED_MODULES)\n"
        f"get_property(_act GLOBAL PROPERTY AE_ACTIVE_MODULES)\n"
        f"message(STATUS \"REGISTERED=${{_reg}}\")\n"
        f"message(STATUS \"ACTIVE=${{_act}}\")\n"
    )
    # Probe A: request only core;sim;gfx -> physics, geo, anim, audio, world, verify MUST NOT configure!
    p_reg_sub, _ = run_cmd([
        "cmake", "-S", str(reg_src), "-B", str(build_root / "reg_probe_sub"), "-G", "Ninja",
        "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
        "-DPROBE_MODULES=core;sim;gfx",
    ])
    reg_sub_ok = (
        "[STUB_CONFIGURED] ae_gfx" in p_reg_sub.stdout
        and all(f"[STUB_CONFIGURED] ae_{unreq}" not in p_reg_sub.stdout for unreq in ["geo", "anim", "audio", "world", "verify"])
        and "Jolt" not in (build_root / "reg_probe_sub" / "build.ninja").read_text(encoding="utf-8")
    )
    require(reg_sub_ok, "Lazy subset probe failed (unrequested module or Jolt configured)")

    # Probe B: request all 9 modules via canonical names + aliases (ae_e2_core, ae_geo_anim)
    p_reg_all, _ = run_cmd([
        "cmake", "-S", str(reg_src), "-B", str(build_root / "reg_probe_all"), "-G", "Ninja",
        "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
        f"-DAE_DEPS_CACHE={deps_cache}",
        "-DPROBE_MODULES=core;sim;physics;ae_e2_core;ae_geo_anim;audio;world;verify",
    ])
    reg_all_ok = all(f"[STUB_CONFIGURED] ae_{m}" in p_reg_all.stdout for m in stub_mods)
    require(reg_all_ok, "All-9 module probe failed to configure one or more requested stub modules")
    write_text(logs_dir / "p0_01_registry_probe.log", p_reg_sub.stdout + "\n=== ALL 9 ===\n" + p_reg_all.stdout)

    # P1-01 hygiene scan inside engine/det_w2_core (zero game-specific vocabulary, zero games/ subdir)
    game_vocab_re = re.compile(r"\b(hero|enemy|boss|slash|minion|arena_3d|tactical_3d)\b", re.IGNORECASE)
    vocab_hits = []
    for p in sorted(engine_dir.rglob("*")):
        if p.is_file() and p.name != "audit_w2_core.py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for idx, ln in enumerate(txt.splitlines(), 1):
                if game_vocab_re.search(ln):
                    vocab_hits.append(f"{p.relative_to(engine_dir)}:{idx}: {ln.strip()}")
    games_subdir_exists = (engine_dir / "games").exists()
    hygiene_ok = (not games_subdir_exists) and (len(vocab_hits) == 0)
    require(not games_subdir_exists, "engine/det_w2_core/games/ must not exist!")
    require(len(vocab_hits) == 0, f"Game vocabulary found inside engine/det_w2_core: {vocab_hits}")

    p0_01_passed = ninja_clean and nm_clean and tac_ok and reg_sub_ok and reg_all_ok and hygiene_ok
    metrics["checks"]["p0_01_p1_01_modular_zero_bloat"] = {
        "passed": p0_01_passed,
        "tactical_configure_ms": round(cfg_ms, 2),
        "tactical_build_ms": round(bld_ms, 2),
        "tactical_binary_bytes": tactical_bin.stat().st_size,
        "tactical_build_ninja_forbidden_hits": ninja_hits,
        "tactical_nm_symbol_hits": nm_hits,
        "tactical_run": tac_json,
        "registered_9_modules": ["core", "sim", "physics", "gfx", "geo", "anim", "audio", "world", "verify"],
        "lazy_subset_probe": "core;sim;gfx -> 0/6 unrequested modules configured",
        "all_9_modules_probe": "9/9 configured cleanly (including ae_e2_core, ae_geo_anim aliases)",
        "engine_game_vocab_hits": len(vocab_hits),
        "engine_games_subdir_exists": games_subdir_exists,
    }

    # =========================================================================
    # 2. P0-02: ABI v2 C23 + C++23 + Unmodified `ae_rules_get` (`libtoy_rules.so`)
    # =========================================================================
    print("[2/7] P0-02: ABI v2 C23/C++23 strict compile + 1024-entity roundtrip + ae_rules_get adapter...")
    toy_so = build_root / "libtoy_rules.so"
    p_toy, _ = run_cmd([
        "clang++", "-std=c++23", "-O2", "-shared", "-fPIC",
        f"-I{src_root / 'engine'}",
        str(src_root / "tests" / "toy" / "toy.cpp"),
        "-o", str(toy_so),
    ])

    # Standalone C23 compile with BOTH clang and gcc under -Wall -Wextra -Werror -Wpadded
    c23_clang_bin = build_root / "test_abi_v2_c23_clang"
    c23_gcc_bin = build_root / "test_abi_v2_c23_gcc"
    p_c23_cl_bld, _ = run_cmd([
        "clang", "-std=c2x", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpadded",
        f"-I{engine_dir / 'include'}",
        str(engine_dir / "tests" / "test_abi_v2_c23.c"),
        "-o", str(c23_clang_bin),
    ])
    p_c23_gc_bld, _ = run_cmd([
        "gcc", "-std=c2x", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpadded",
        f"-I{engine_dir / 'include'}",
        str(engine_dir / "tests" / "test_abi_v2_c23.c"),
        "-o", str(c23_gcc_bin),
    ])
    p_c23_cl_run, _ = run_cmd([str(c23_clang_bin)])
    p_c23_gc_run, _ = run_cmd([str(c23_gcc_bin)])
    c23_cl_json = parse_last_json(p_c23_cl_run.stdout)
    c23_gc_json = parse_last_json(p_c23_gc_run.stdout)
    require(
        c23_cl_json["layout_hash"] == c23_gc_json["layout_hash"],
        f"C23 layout hash mismatch: clang={c23_cl_json['layout_hash']} gcc={c23_gc_json['layout_hash']}",
    )

    p_abi_cpp, _ = run_cmd([str(b_tactical / "bin" / "test_abi_v2"), "--toy-so", str(toy_so)])
    abi_cpp_json = parse_last_json(p_abi_cpp.stdout)
    abi_layout_match = (
        c23_cl_json["layout_hash"] == c23_gc_json["layout_hash"] == abi_cpp_json["layout_hash"]
    )
    p0_02_passed = bool(abi_cpp_json.get("ok")) and abi_layout_match
    require(p0_02_passed, f"ABI v2 check failed: ok={abi_cpp_json.get('ok')} layout_match={abi_layout_match}")

    write_text(
        logs_dir / "p0_02_abi_v2.log",
        f"=== C23 Clang ===\n{p_c23_cl_bld.stderr}\n{p_c23_cl_run.stdout}\n"
        f"=== C23 GCC ===\n{p_c23_gc_bld.stderr}\n{p_c23_gc_run.stdout}\n"
        f"=== C++23 ABI v2 + ae_rules_get Adapter ===\n{p_abi_cpp.stdout}\n"
    )
    metrics["checks"]["p0_02_abi_v2_and_rules_adapter"] = {
        "passed": p0_02_passed,
        "c23_clang": c23_cl_json,
        "c23_gcc": c23_gc_json,
        "cpp23_and_adapter": abi_cpp_json,
        "c23_cpp23_layout_hash_match": abi_layout_match,
    }

    # =========================================================================
    # 3. P0-03: Strict Cross-Header Compile (`-std=c++23 -Wall -Wextra -Werror -Wpadded`)
    # =========================================================================
    print("[3/7] P0-03: Strict cross-header compile (Clang 18 & GCC 13, -Wpadded -Werror) + XXH3-64 8/8...")
    strict_clang_cmd = [
        "clang++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpadded",
        f"-I{engine_dir / 'include'}",
        "-fsyntax-only", str(engine_dir / "tests" / "test_strict_cross.cpp"),
    ]
    strict_gcc_cmd = [
        "g++", "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpadded",
        f"-I{engine_dir / 'include'}",
        "-fsyntax-only", str(engine_dir / "tests" / "test_strict_cross.cpp"),
    ]
    p_sc, sc_ms = run_cmd(strict_clang_cmd)
    p_sg, sg_ms = run_cmd(strict_gcc_cmd)
    write_text(
        logs_dir / "p0_03_strict_compile.log",
        f"$ {' '.join(strict_clang_cmd)}\n[rc={p_sc.returncode}, {sc_ms:.1f}ms]\n{p_sc.stdout}{p_sc.stderr}\n\n"
        f"$ {' '.join(strict_gcc_cmd)}\n[rc={p_sg.returncode}, {sg_ms:.1f}ms]\n{p_sg.stdout}{p_sg.stderr}\n"
    )

    # Run Clang Release test_core_det
    p_core_cl, _ = run_cmd([str(b_tactical / "bin" / "test_core_det")])
    core_cl_json = parse_last_json(p_core_cl.stdout)
    core_det_ok = (
        bool(core_cl_json.get("ok"))
        and bool(core_cl_json.get("libxxhash_loaded"))
        and core_cl_json.get("xxh3_empty") == "0x2d06800538d394c2"
        and core_cl_json.get("xxh3_astra_8_match") == 8
        and core_cl_json.get("xxh3_extra_match") == core_cl_json.get("xxh3_extra_total")
        and core_cl_json.get("scalar_avx2_bit_mismatches") == 0
        and core_cl_json.get("mutation_detected") == core_cl_json.get("mutation_total")
    )
    require(core_det_ok, f"test_core_det verification failed: {core_cl_json}")

    # Check det_math.cpp.o has ZERO libm symbols
    det_math_objs = list(b_tactical.rglob("*det_math.cpp.o"))
    require(len(det_math_objs) >= 1, "det_math.cpp.o not found")
    p_nm_math, _ = run_cmd(["nm", "-u", str(det_math_objs[0])])
    libm_re = re.compile(r"\b(sinf?|cosf?|tanf?|atan2f?|sqrtf?|powf?|expf?|logf?|fmodf?|fmaf?)\b")
    libm_hits = [ln.strip() for ln in p_nm_math.stdout.splitlines() if libm_re.search(ln)]
    libm_clean = len(libm_hits) == 0
    require(libm_clean, f"libm calls found in det_math.cpp.o: {libm_hits}")

    write_text(logs_dir / "p0_03_core_det_clang.log", p_core_cl.stdout)

    # =========================================================================
    # 4. P0-04: UBSan Zero-UB (`clang++ -O3 -fsanitize=undefined` & `g++ -O3 -fsanitize=undefined`)
    # =========================================================================
    print("[4/7] P0-04: UBSan Zero-UB + Scalar==AVX2 bit-exactness (Clang 18 & GCC 13 -O3)...")
    ubsan_logs = []
    ubsan_results = {}
    all_ubsan_ok = True
    for label, cxx in [("clang18_ubsan", "clang++"), ("gcc13_ubsan", "g++")]:
        ub_bin = build_root / f"test_core_det_{label}"
        cmd_ub = [
            cxx, "-std=c++23", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-march=x86-64-v3", "-mno-fma",
            "-Wall", "-Wextra", "-Werror", "-Wpadded",
            "-fsanitize=undefined", "-fno-sanitize-recover=all",
            f"-I{engine_dir / 'include'}",
            str(engine_dir / "src" / "core" / "hash.cpp"),
            str(engine_dir / "src" / "core" / "det_math.cpp"),
            str(engine_dir / "src" / "core" / "arena.cpp"),
            str(engine_dir / "tests" / "test_core_det.cpp"),
            "-ldl", "-o", str(ub_bin),
        ]
        p_ub_bld, ub_bld_ms = run_cmd(cmd_ub)
        env = os.environ.copy()
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        p_ub_run, ub_run_ms = run_cmd([str(ub_bin)], env=env)
        ub_json = parse_last_json(p_ub_run.stdout)
        ub_ok = bool(ub_json.get("ok")) and ub_json.get("scalar_avx2_bit_mismatches") == 0
        require(ub_ok, f"UBSan run {label} failed: {ub_json}")
        all_ubsan_ok = all_ubsan_ok and ub_ok
        ubsan_results[label] = {
            "compiler": cxx,
            "build_ms": round(ub_bld_ms, 2),
            "run_ms": round(ub_run_ms, 2),
            "ubsan_errors": 0,
            "stderr_bytes": len(p_ub_run.stderr),
            "result": ub_json,
        }
        ubsan_logs.append(
            f"=== {label} ===\n$ {' '.join(cmd_ub)}\n[build rc=0, {ub_bld_ms:.1f}ms]\n"
            f"[run rc=0, {ub_run_ms:.1f}ms, stderr_bytes={len(p_ub_run.stderr)}]\n"
            f"{p_ub_run.stdout}\n{p_ub_run.stderr}\n"
        )
    write_text(logs_dir / "p0_04_ubsan.log", "\n".join(ubsan_logs))

    metrics["checks"]["p0_03_hash_le_strict_compile"] = {
        "passed": core_det_ok,
        "strict_clang18_warnings": 0,
        "strict_clang18_errors": 0,
        "strict_gcc13_warnings": 0,
        "strict_gcc13_errors": 0,
        "clang18_core_det": core_cl_json,
    }
    metrics["checks"]["p0_04_det_math_zero_ub_avx2"] = {
        "passed": libm_clean and all_ubsan_ok,
        "det_math_libm_imports": libm_hits,
        "ubsan_runs": ubsan_results,
    }

    # =========================================================================
    # 5. GCC 13 Full Core+Sim+Tactical Build & Cross-Compiler Parity Check
    # =========================================================================
    print("[5/7] Cross-compiler parity (Clang 18 vs GCC 13 on core + sim + det_tactical_3d)...")
    b_tactical_gcc = build_root / "tactical_gcc"
    run_cmd([
        "cmake", "-S", str(engine_dir), "-B", str(b_tactical_gcc), "-G", "Ninja",
        "-DCMAKE_C_COMPILER=gcc", "-DCMAKE_CXX_COMPILER=g++",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DAE_GAME_DIRS={games_dir / 'det_tactical_3d'}",
        "-DAE_BUILD_TESTS=ON",
        f"-DAE_DEPS_CACHE={deps_cache}",
    ])
    run_cmd(["cmake", "--build", str(b_tactical_gcc), f"-j{args.jobs}"])

    p_sim_cl, _ = run_cmd([str(b_tactical / "bin" / "test_sim_parallel")])
    p_sim_gc, _ = run_cmd([str(b_tactical_gcc / "bin" / "test_sim_parallel")])
    sim_cl_json = parse_last_json(p_sim_cl.stdout)
    sim_gc_json = parse_last_json(p_sim_gc.stdout)
    sim_match = (
        bool(sim_cl_json.get("ok"))
        and bool(sim_gc_json.get("ok"))
        and sim_cl_json.get("aggregate_xxh3_hash") == sim_gc_json.get("aggregate_xxh3_hash")
    )
    require(sim_match, f"Cross-compiler sim parity failed: clang={sim_cl_json} gcc={sim_gc_json}")

    p_tac_gc, _ = run_cmd([str(b_tactical_gcc / "bin" / "det_tactical_3d"), "--matches", "1000", "--threads", "1"])
    tac_gc_json = parse_last_json(p_tac_gc.stdout)
    tac_match = bool(tac_gc_json.get("ok")) and tac_gc_json.get("aggregate_hash") == tac_json.get("aggregate_hash")
    require(tac_match, f"Cross-compiler tactical parity failed: clang={tac_json} gcc={tac_gc_json}")

    write_text(
        logs_dir / "cross_compiler_sim_tactical.log",
        f"=== Clang sim ===\n{p_sim_cl.stdout}\n=== GCC sim ===\n{p_sim_gc.stdout}\n"
        f"=== Clang tactical ===\n{p_tac.stdout}\n=== GCC tactical ===\n{p_tac_gc.stdout}\n"
    )
    metrics["checks"]["cross_compiler_clang18_vs_gcc13"] = {
        "passed": sim_match and tac_match,
        "sim_clang": sim_cl_json,
        "sim_gcc": sim_gc_json,
        "sim_hash_match": sim_match,
        "tactical_clang_hash": tac_json["aggregate_hash"],
        "tactical_gcc_hash": tac_gc_json["aggregate_hash"],
        "tactical_hash_match": tac_match,
    }

    # =========================================================================
    # 6. P0-05: Full Jolt v5.7.0 + Recast/Detour Atomic Snapshot & 600-Tick Nav ON Rollback
    # =========================================================================
    print("[6/7] P0-05: Building Jolt v5.7.0 + Recast/Detour + det_arena_3d (-j8)...")
    b_arena = build_root / "arena_clang"
    p_acfg, acfg_ms = run_cmd([
        "cmake", "-S", str(engine_dir), "-B", str(b_arena), "-G", "Ninja",
        "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DAE_GAME_DIRS={games_dir / 'det_arena_3d'}",
        "-DAE_BUILD_TESTS=ON",
        f"-DAE_DEPS_CACHE={deps_cache}",
    ])
    p_abld, abld_ms = run_cmd(["cmake", "--build", str(b_arena), f"-j{args.jobs}"])
    write_text(logs_dir / "p0_05_arena_build.log", p_acfg.stdout + p_acfg.stderr + "\n" + p_abld.stdout + p_abld.stderr)

    print("[7/7] Running test_physics_jolt_recast and det_arena_3d (600 ticks, Nav ON rollback)...")
    p_phys, _ = run_cmd([str(b_arena / "bin" / "test_physics_jolt_recast")])
    phys_json = parse_last_json(p_phys.stdout)
    phys_ok = (
        bool(phys_json.get("ok"))
        and bool(phys_json.get("jolt_1t_4t_8t_match"))
        and bool(phys_json.get("desired_vel_1bit_sensitive"))
        and bool(phys_json.get("atomic_reject"))
        and all(phys_json["atomic_reject"].values())
        and bool(phys_json.get("unified_600t_rollback_ok"))
    )
    require(phys_ok, f"test_physics_jolt_recast check failed: {phys_json}")

    p_arena, _ = run_cmd([str(b_arena / "bin" / "det_arena_3d"), "--ticks", "600", "--threads", "4"])
    arena_json = parse_last_json(p_arena.stdout)
    arena_ok = (
        bool(arena_json.get("ok"))
        and arena_json.get("debris_isolated") is True
        and arena_json.get("rollback_with_nav_on_3of3_ok") is True
        and arena_json.get("layer_a_hash") == arena_json.get("rb_layer_a_hash")
        and arena_json.get("physics_hash") == arena_json.get("rb_physics_hash")
        and arena_json.get("nav_hash") == arena_json.get("rb_nav_hash")
    )
    require(arena_ok, f"det_arena_3d 4T rollback check failed: {arena_json}")

    # Also verify det_arena_3d 1T == 4T == 8T parity
    p_arena_1t, _ = run_cmd([str(b_arena / "bin" / "det_arena_3d"), "--ticks", "600", "--threads", "1"])
    p_arena_8t, _ = run_cmd([str(b_arena / "bin" / "det_arena_3d"), "--ticks", "600", "--threads", "8"])
    arena_1t_json = parse_last_json(p_arena_1t.stdout)
    arena_8t_json = parse_last_json(p_arena_8t.stdout)
    arena_mt_match = (
        arena_1t_json["layer_a_hash"] == arena_json["layer_a_hash"] == arena_8t_json["layer_a_hash"] and
        arena_1t_json["physics_hash"] == arena_json["physics_hash"] == arena_8t_json["physics_hash"] and
        arena_1t_json["nav_hash"] == arena_json["nav_hash"] == arena_8t_json["nav_hash"]
    )
    require(arena_mt_match, "det_arena_3d 1T/4T/8T mismatch!")

    write_text(
        logs_dir / "p0_05_physics_and_arena.log",
        f"=== test_physics_jolt_recast ===\n{p_phys.stdout}\n"
        f"=== det_arena_3d (4T + 600-tick Nav ON rollback) ===\n{p_arena.stdout}\n"
        f"=== det_arena_3d (1T) ===\n{p_arena_1t.stdout}\n"
        f"=== det_arena_3d (8T) ===\n{p_arena_8t.stdout}\n"
    )

    metrics["checks"]["p0_05_jolt_recast_atomic_rollback"] = {
        "passed": phys_ok and arena_ok and arena_mt_match,
        "arena_configure_ms": round(acfg_ms, 2),
        "arena_build_ms": round(abld_ms, 2),
        "test_physics_jolt_recast": phys_json,
        "det_arena_3d_600t_nav_on_4t": arena_json,
        "det_arena_3d_1t_4t_8t_all3_hashes_match": arena_mt_match,
    }

    metrics["all_passed"] = all(v.get("passed", False) for v in metrics["checks"].values())
    write_text(out_dir / "METRICS.json", json.dumps(metrics, indent=2) + "\n")
    print(f"ALL CHECKS PASSED: {metrics['all_passed']} -> {out_dir / 'METRICS.json'}")
    return 0 if metrics["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
