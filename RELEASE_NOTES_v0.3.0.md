# Reify v0.3.0 — Pure Deterministic C++23 Game Engine for AI Agents

**Reify v0.3.0** expands the AI-agent-only deterministic C++23 engine to **18 unified selective-link CMake modules** (`15` Core Production + `3` Standalone / Experimental), **29 `reify` CLI subcommands**, and **29 1:1 `reify-mcp` stdio tools**, while keeping frozen **`ABI v3` (`ae/abi_v3.h`, `0x2aef63a7477ad85e`) 100% unchanged (`0` bytes diff)**.

---

## Highlights of v0.3.0

### 1. Per-Instance Rig Pose & Morph Sidecar (`ae/rig_pose_v1.h`, `ae_core`)
- **Zero-Padding Additive Contract**: Independent C23/C++23 sidecar header (`ae_rig_pose_v1_entry`, layout hash `0xad869175ef14be0f`, `-Wpadded -Werror` clean) allowing multiple actors sharing a single skinned `mesh_id` to supply independent Dual-Quaternion bone palettes (`curr`/`prev`), `(clip_index, phase_q32)` overrides, and morph target weight vectors on both Linux Vulkan and macOS Metal without modifying `ae/abi_v3.h`.

### 2. Native macOS Apple Silicon Metal Visual CLI (`play`, `inspect`, `why-invisible`, `vision-sheet`)
- **Live GPU Pixel Observation on Apple Silicon**: `reify play`, `reify inspect`, `reify why-invisible`, and `reify vision-sheet` now observe live Metal GPU pixels (`gpu_pixels_observed=true`) natively on macOS ARM64 with shared-mesh `rig_pose_v1.h` Dual-Quaternion skinning and morph target support.
- **Explicit Platform Parity Disclosure**: macOS Metal `reify inspect` captures and hashes **4 GPU channels** (`rgba8`, `depth`, `object_id`, `shadow_mask`) and writes `inspect_rgb.png` + `inspect_report.json`. Linux Vulkan additionally exposes `Normal`, `Contact`, `Overdraw`, `inspect_6ch_sheet.png`, and GPU `scan`/`sweep`/`fork-patch`; macOS `reify scan` runs CPU-only and explicitly reports `"asset_binding": "CPU_ONLY_NO_GPU"`.

### 3. New Standalone / Experimental Modules & 29 CLI Subcommands (29 1:1 MCP Tools)
- **`ae::continuum` (`Reify::ae_continuum` / `Reify::continuum`, `reify continuum`)**: Sparse Morton `8x8x8` brick-mapped SDF `MatterVolume` with watertight blade/sphere cleavage (`nm=0`, `open=0`), checkerboard saddle resolution, fragment assembly, and 5-stage KCL `ElementalField` conservation propagation (`reify.continuum/1`).
- **`ae::sim::chrono` & `ae::sim::crowd` (`ae_sim`, `reify chrono-crowd`)**:
  - `ae::sim::chrono`: Exact zero-byte-history time reversal strictly for conservative modular integer symplectic dynamics in `Z / 2^64 Z` (lossy or branching game logic uses explicit snapshots / COW checkpoints).
  - `ae::sim::crowd`: Tile-parallel deterministic anti-diagonal Fast-Sweeping Eikonal flow-field solver (`|grad T| = C`) with 8-octant surround occupancy and dynamic breach rerouting (`1T == 8T == 16T` 0-bit parity; scales to `100,000` CPU agents, while GPU T1 rendering defaults to `2,048` instances / `65,536` ceiling).
- **`ae::consensus` (`Reify::ae_consensus` / `Reify::consensus`, `reify consensus`)**: Transport-agnostic in-memory rollback state kernel (`RollbackTimeline`), compact `SessionAnchor` Merkle-Witness verifier (`StatelessWitnessVerifier`), and `CutDescV1`-driven `ObserverViewFilter` enforcing 0-bit secret state isolation (`reify.consensus/1`). No OS socket or network transport layer is bundled.
- **`reify-mcp` v0.3.0 (`adapters/mcp/`)**: Exposes all **29** `reify` CLI subcommands 1:1 as MCP stdio tools, collects actual `reify gate` `report.json` + **SHA-256 tamper-evident receipt (`receipt.sha256`)**, and forwards `--config`, `--seed`, `--font`, and `--relative-mouse`.

### 4. 100% SDK Universality, Pure Core & Documentation Completeness
- **0% Bundled Regional Fonts**: Prebuilt SDKs bundle **0** `.ttf`/`.otf` font files (`NanumGothic.ttf` is strictly a repository test-only fixture). `ae::ui::FontAtlas` includes a zero-file embedded ASCII fallback; pass any UTF-8 `.ttf` via `--font <path.ttf>`, `scene_manifest.json` (`font.path`), or `$REIFY_FONT_PATH`.
- **152/152 Documented Public Headers**: Legacy transition headers (`combat_feel.hpp`, `legacy_rules_abi.h`, `rules_v2_adapter.hpp`) are excluded from installed SDKs, and all public SDK headers are documented and verified against `examples/v3_playable_3d/` (a pure out-of-tree `AeGameV3` full-stack 3D reference sample).
- **Tamper-Evident Gate Receipts**: `reify gate` writes deterministic `report.json` and SHA-256 tamper-evident receipt (`receipt.sha256`) digests for automated verification pipelines.

---

## Verified 4-Way Cross-ISA & 74/74 CTest Matrix

> Full hardware specs, workloads, sample counts (`n`), and explicit unmeasured boundaries are published in [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md).

- **Deterministic Math Lint**: `bash tools/lint_det_math.sh` PASS — **`0` `libm` transcendental calls across `237` files**.
- **3-Configuration Clean Matrix (Linux `x86_64`, GCP `g4-standard-48`, AMD EPYC 9B45 48 vCPU, NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM, Ubuntu 24.04, 18 modules)**:
  - `Clang 18.1.3 Release`: **`74/74` CTest PASS (`100%`, `0` warnings under `-Werror`)**.
  - `GCC 13.3.0 Release`: **`74/74` CTest PASS (`100%`, `0` warnings under `-Werror`)**.
  - `Clang 18.1.3 ASan+UBSan`: **`74/74` CTest PASS (`100%`, `0` engine leaks, `0` UB)**.
- **4-Way 0-Bit Cross-ISA Parity (`x86_64` Clang 18 == `x86_64` GCC 13 == `x86_64` ASan+UBSan == Apple M4 Max `ARM64`, `19/19` checks, `0` mismatches)**: Verified across `test_core_det`, `ae_v012_platform_audio_test` (`n=100,000` blocks @ 48 kHz), `ae_v014_anim_kinematics_test`, `ae_v02_viscera_test`, `ae_v02_cut_deadline_obligations_test`, `ae_v02_jit_wavefront_test`, `ae_v02_prove_ledger_test`, `ae_v03_continuum_test`, `ae_v03_chrono_crowd_test`, `ae_v03_consensus_net_test`, and `examples/v3_playable_3d` (`n=120` ticks bot == replay).
- **macOS `ARM64` Signing Status**: `macos-arm64` release binaries are signed with `Developer ID Application` (Hardened Runtime, RFC3161 timestamp, `com.apple.security.cs.allow-jit` for `MAP_JIT`, and `com.apple.security.cs.disable-library-validation` for user plugin `dlopen`), verified with `codesign --verify --deep --strict` and live `reify multiverse --synthetic-bench` + native Metal `reify play` / `reify inspect` smoke tests. Online Apple notarization is not enabled for this release (disclosed in `docs/UNMEASURED_v0.3.0.md`).

---

## Release Assets & Verification

| File | Description |
|---|---|
| `reify-v0.3.0-source.tar.gz` / `reify-v0.3.0-source.tar.zst` | Clean reproducible source archive (`git archive v0.3.0`) |
| `reify-v0.3.0-linux-x86_64-sdk.tar.gz` / `reify-v0.3.0-linux-x86_64-sdk.tar.zst` | Relocatable precompiled Linux `x86_64` SDK (all 18 modules + Vulkan T1/T2/T3, 0 bundled `.ttf` fonts) |
| `reify-v0.3.0-macos-arm64-sdk.tar.gz` / `reify-v0.3.0-macos-arm64-sdk.tar.zst` | Relocatable precompiled macOS `ARM64` SDK (Developer ID signed with `allow-jit`, Native Metal T1 + all 18 modules, 0 bundled `.ttf` fonts) |
| `SHA256SUMS.txt` | Cryptographic SHA-256 checksums for all release artifacts |
| `PROVENANCE.tsv` | Complete third-party dependency pin and SHA-256 provenance registry |
| `UNMEASURED_v0.3.0.md` | Platform capability matrix and explicit unmeasured boundaries |

Verify the complete download set before extraction:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

---

## Creator & License

Created by **Moonsun Kim ([@moonsunkim](https://github.com/moonsunkim))** and Reify Contributors. Dual-licensed under **Apache-2.0 OR MIT** (`LICENSE-APACHE`, `LICENSE-MIT`, `COPYRIGHT`). All third-party dependencies are permissively licensed (`0` GPL/LGPL/AGPL/SSPL engine dependencies); see `THIRD_PARTY_NOTICES.md` and `PROVENANCE.tsv`.
