# Reify 0.3.2 — Measured Evidence, Platform Capability Matrix & Unmeasured Boundaries (`UNMEASURED_v0.3.2`)

`Reify` 0.3.2 enforces a strict engineering invariant: **every measured claim attaches hardware, load, and sample count; every unmeasured domain is explicitly declared "Not measured"; every binary `MiB` figure equals `bytes / 1,048,576` with raw bytes (`B`) alongside; and cross-platform feature gaps and subsystem scope boundaries are disclosed with 0% exaggeration.**

---

## 1. Measured & Verified Scope (Reify 0.3.2)

### 1.1 CI-Verified Scope on `main` (Reify 0.3.2)
- **Automated 2-Tier CI Matrix (`.github/workflows/ci.yml`)**:
  - **`lint` (`ubuntu-24.04`)**:
    - `bash scripts/scrub_oss_check.sh --root .` (`0` leaks / hygiene violations).
    - Commit identity & private-email guard.
    - `bash tools/lint_det_math.sh`: `0` `libm` transcendental calls across `240` files and `0` Zone-A `sqrt`/`cbrt`/`hypot` calls across `153` files.
    - Static Gate 1 Zero-Cheat audit (`scripts/gate1_zero_cheat.sh --repo-root .`).
    - Draft 2020-12 JSON Schema validation (`engine/modules/verify/schemas/*.schema.json`, including `modules.schema.json`), `tests/mutants/registry.json` validation, and canonical `PROVENANCE.tsv` == `engine/PROVENANCE.tsv` SHA-256 verification.
    - Mechanical PR size & monolith-growth cap (`scripts/check_pr_size_cap.py`).
  - **`linux-x86_64` (`ubuntu-24.04`, `GCC 13` Release, `-Werror -ffp-contract=off -fno-fast-math`, GPU-less runner)**:
    - Full CPU/runtime CTest suite (`--label-exclude gpu`, `skipped == 0`, floor `>= 65`).
    - Gate 1 Zero-Cheat symbol audit (`nm -u` Zone-A `libm` == `0`).
    - Vulkan + SPIR-V (`core;gfx;vfx`) compile-only build under `-Werror`.
    - `SUPPORTED_MODULES.json` <-> `reify --list-commands` (`29`) <-> `docs/REIFY_SDK.md` parity.
    - Twin Mutant suite (`6/6` PASS) plus `/usr/bin/false` fail-closed negative check.
    - Deterministic SDK tarball packaging (`scripts/pack_deterministic.sh`), Gate 2 cleanroom tarball smoke (`scripts/gate2_cleanroom_smoke.sh` + `adapters/mcp`), and fresh-process `LSS2` snapshot save/resume 0-bit parity (`30 + 30 == 60` ticks).
  - **`asan-ubsan` (`ubuntu-24.04`, `Clang 18` RelWithDebInfo ASan+UBSan, `-Werror`)**:
    - Full CPU/runtime CTest suite under `detect_leaks=1:abort_on_error=1:strict_string_checks=1` and `UBSAN_OPTIONS=halt_on_error=1` (`skipped == 0`, floor `>= 65`), plus sanitizer SDK install guard fail-closed check.
  - **`macos-arm64` (`macos-15` ARM64, AppleClang Release, all `18` modules incl. Metal, `-Werror`)**:
    - Hardened Runtime ad-hoc signing + entitlement bitmask verification + `MAP_JIT` negative-probe invocation (`scripts/sign_macos_release.sh --allow-sip-disabled-ci --verify-negative-probe`, which defers verified runtime denial on SIP-disabled hosted CI runners per `scripts/sign_macos_release.sh:279-281`; verified runtime denial on SIP-enabled physical macOS hardware is gated on Stage 2 RC).
    - macOS ARM64 CTest suite (`--label-exclude gpu`, `skipped == 0`, floor `>= 65`), relative-path `reify run`, and Hardened Runtime `reify multiverse` execution.
  - **`bare-headers-and-modular-sdk` (`ubuntu-24.04`, minimal runner without Vulkan/PNG/OpenSSL/SDL3 packages; explicitly verifies absence of `<vulkan/vulkan.h>`)**:
    - Standalone syntax-only `-Wall -Wextra -Werror` compile of every installed public `.hpp` (C++23) and `.h` (C23) header (`>= 140` headers), plus external pure-C23 and pure-C++23 `find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)` consumer builds with zero unrelated package probes and zero `ae_sim` link leaks.
  - **`gate/merge` Cross-ISA Fan-In Verification**:
    - 3-way native Zone-A 0-bit digest parity (`GCC 13 x86_64 == Clang 18 ASan x86_64 == AppleClang ARM64` across all `8` Zone-A fields) plus extended cross-ISA parity (`audio_10min`, `geo_op`, `acoustics`, `vfx`).
    - Zone-B 600-tick cross-ISA physics parity (`4/4` streams × `600/600` ticks 0-bit identical across `linux-x86_64` and `macos-arm64`).

### 1.2 New `v0.3.2` Code Additions (CI Build & Non-GPU Test Coverage)
- **Frozen ABI v3 + Sidecar Contracts (`ae_core`)**: `ae/abi_v3.h` remains unchanged (`0` bytes diff since ABI v3 freeze, layout hash `0x2aef63a7477ad85e`). Added independent pure C23/C++23 `ae/vfx_batch_v1.h` sidecar ABI (`ae_vfx_batch_v1_entry`, 64 B particle / 64 B ribbon vertex / 192 B decal structs, enforced by compile-time `sizeof`/`alignof`/`offsetof` `static_assert`s and verified by standalone C23/C++23 `-Wall -Wextra -Werror` header compilation in CI).
- **Deterministic Rig Bridge (`ae_anim`, `ae_geo`, `ae/anim/rig_bridge.hpp`)**: Added stateless, zero-allocation `ae::anim` bridge functions (`GltfAnimPlayer <-> Pose64 <-> ae/rig_pose_v1.h`) with aligned `64`-bone skinning and `64`-morph caps, non-finite keyframe guards, root `unitScale` alignment, and fail-closed scale/shear/reflection checks.
- **GPU Asset Lifecycle & Metal 3-Pass VFX (`ae_gfx`, `ae_vfx`)**: Added 32-bit generational GPU asset handles, 3-frame deferred GPU reclaim with refcounted cloned skinned/morph GPU leases, copy-on-write mesh and atomic UI texture replacement, and staged strict velocity cuts (**CI build-verified**; the dedicated `gpu`-labelled lifecycle test `ae_v012_skin8_morph_vkcustom_test` is excluded from headless CI via `--label-exclude gpu` and runs on physical Vulkan/Metal hardware in Stage 2 RC). Added Apple Metal 3-pass `VfxMetalRenderer`, compiled and unit/parity-tested in macOS CI via unlabelled `ae_c22_vfx_test` (physical GPU/Metal RC visual & frame-time benchmarks pending Stage 2).
- **Session, Replay, Save WAL & Verification Hardening (`ae_session`, `ae_physics`, `ae_verify`, `ae_consensus`, `ae_continuum`)**: Hardened `LSS2` v2/v3 metadata validation, stepper fencing, Layer-B physics rollback isolation, `diff`/`fork-patch`/`obligations` contracts, and fail-closed CLI error handling.

### 1.3 Prior Sealed Physical-GPU Hardware Baseline (`v0.3.0` Reference Ledger)
- Physical NVIDIA RTX PRO 6000 Blackwell (`g4-standard-48`, offscreen headless Vulkan 1.4, `74/74` CTest across Clang 18 / GCC 13 / ASan+UBSan) and physical Apple M4 Max (`macOS 26.6.2`, `600/600` live `CAMetalLayer` WSI frames, `19/19` 4-way 0-bit cross-ISA matches) measurements remain archived verbatim in [`docs/UNMEASURED_v0.3.0.md`](https://github.com/reify-engine/reify/blob/v0.3.0/docs/UNMEASURED_v0.3.0.md) (offline SDK copy installed alongside `UNMEASURED_v0.3.2.md` at `<SDK>/docs/UNMEASURED_v0.3.0.md`). The accompanying `v0.3.0` `1080p` offscreen Vulkan `p50 1.271 ms` frame timing is recorded separately in `README.md` at tag `v0.3.0` (`README.md:141`).
- **Honesty disclosure**: Those physical-GPU hardware runs were sealed on `v0.3.0` and have **not yet been re-executed on physical GPU/Metal hardware for `v0.3.2`** (tracked explicitly in Section 3 below pending Stage 2 release-candidate validation).

---

## 2. Honest Platform Capability Matrix (0% Exaggeration)

| Capability / Module | Linux x86_64 (Offscreen Headless Vulkan 1.3/1.4) | macOS ARM64 (Native Metal) | Windows x64 |
|---|---|---|---|
| **Zone A Deterministic CPU Core** (`core`, `sim` incl. `chrono`/`crowd`, `ui`, `audio`, `scene`, `anim` incl. `rig_bridge.hpp`/`kinematics`/`viscera`, `geo`, `session`, `world`, `verify`, `continuum`, `consensus`) | **Supported & CI-Verified** (`GCC 13` Release & `Clang 18` ASan+UBSan) | **Supported & CI-Verified** (AppleClang ARM64 Release, 3-way 0-bit Zone-A parity) | **Not measured** (`_WIN32` header syntax audit only) |
| **Deterministic Silicon JIT (`ae::jit`, `Reify-IR v1`, `Reify-Wavefront`, `Reify-Slack`)** | **Supported & CI-Verified** (`x86_64` 8-wide AVX2 + `mprotect` W^X, 0-bit == Interpreter) | **Supported & CI-Verified** (`ARM64` 4-wide NEON + `MAP_JIT` W^X, 0-bit == x86_64 & Interpreter) | **Not measured** |
| **CLI Subcommands (`29` total incl. `continuum`, `chrono-crowd`, `consensus`)** | **29-Command Registry/Doc Parity + CPU CLI Subcommands CI-Verified** (Linux CI builds CLI with `REIFY_CPU_MODULES` omitting `gfx`; GPU subcommands `sweep`, `why-invisible`, and `vision-sheet` require a `gfx`-enabled build on physical Vulkan GPU — **Not measured on `v0.3.2` until Stage 2 RC**) | **CTest CLI Registry Floor (`>=12` commands) + Core CPU/CLI Subcommands CI-Verified** (all 18 modules built incl. Metal; full 29-name registry/doc parity is verified in the Linux CI job, while macOS CI verifies the CTest CLI registry floor and core CPU/CLI subcommands; GPU CLI commands remain pending Stage 2 physical Metal verification; Vulkan-only GPU tiers noted below) | **Not measured** |
| **Physics & Navigation** (`physics`: Jolt v5.7.0 + Recast/Detour, Layer-B rollback isolation & dynamic topology rebuild snapshots) | **Supported & CI-Verified** (600-tick Zone-B cross-ISA parity) | **Supported & CI-Verified** (600-tick Zone-B cross-ISA parity) | **Not measured** |
| **GFX `T1` PBR + CSM + Local Shadow Atlas + 64-Bone Skinning + 64 Morphs (`rig_pose_v1.h`, `rig_bridge.hpp`) + Deferred Asset Reclaim + Custom Shaders** | **CI Build-Verified** (Vulkan/SPIR-V `-Werror` compile-only; `gpu`-labelled lifecycle test `ae_v012_skin8_morph_vkcustom_test` excluded from CI via `--label-exclude gpu`; `v0.3.2` physical RTX PRO 6000 RC validation **Not measured — Stage 2 pending**) | **CI Build-Verified** (Metal 3-Ring TBDR + Memoryless + `CAMetalLayer` WSI + deferred asset lifecycle compiled under `-Werror`; `gpu`-labelled tests `ae_v012_skin8_morph_vkcustom_test` and `ae_c11_metal_3ring_wsi_test` excluded from CI via `--label-exclude gpu`; `v0.3.2` physical M-series live GPU/WSI RC validation **Not measured — Stage 2 pending**) | **Not measured** |
| **VFX Sidecar (`ae/vfx_batch_v1.h`) + 3-Pass GPU VFX (Billboards, Ribbons, Reversed-Z Decals)** | **CI Compile & CPU SIMD Verified** (Vulkan WBOIT pass `-Werror`; `v0.3.2` physical Vulkan GPU visual/perf validation **Not measured — Stage 2 pending**) | **CI Build & Unit-Verified (`ae_c22_vfx_test`)** (Native Metal 3-pass `VfxMetalRenderer` + CPU SIMD verified in macOS CI; `v0.3.2` physical Metal GPU visual/perf validation **Not measured — Stage 2 pending**) | **Not measured** |
| **AI-Native Visual CLI (`inspect`, `why-invisible`, `vision-sheet`, `play --assets`)** | **Supported** (Offscreen Headless Vulkan 1.4, 6-channel inspect + `inspect_6ch_sheet.png`; `v0.3.2` physical GPU RC re-measurement pending Stage 2) | **Supported** (Native Apple Silicon Metal, 4-channel inspect `rgba8`/`depth`/`object_id`/`shadow_mask` + `inspect_rgb.png`; `v0.3.2` physical Metal RC re-measurement pending Stage 2) | **Not measured** |
| **GFX `T2` Mesh-Shader Visibility Buffer, `T3` Hybrid RT, `rt_gfx` RTGI, GPU `sweep` / GPU `scan` / GPU `fork-patch`** | **Supported** (Offscreen Headless Vulkan 1.4, including `fork-patch --patch-shader`; `v0.3.2` physical GPU RC re-measurement pending Stage 2) | **Partial — Metal GPU `fork-patch` (`--before`/`--after` & `--patch-cpp`) Supported** via `AE_CLI_HAS_METAL_GFX` (`v0.3.2` physical Metal GPU visual verification pending Stage 2 RC); **`T2`/`T3`/`rt_gfx`, GPU `sweep`, GPU `scan`, and `fork-patch --patch-shader` Not Supported** (Linux Vulkan only; macOS `scan` runs CPU-only and honestly emits `"asset_binding": "CPU_ONLY_NO_GPU"`; CPU `explore` and `fork-patch --no-gpu` are supported) | **Not measured** |
| **Live Desktop Window WSI Swapchain** | **Not measured** (Headless server GPU only) | **Baseline Measured on `v0.3.0`** (`gpu`-labelled `ae_c11_metal_3ring_wsi_test` excluded from CI; `v0.3.2` physical M-series live WSI RC validation pending Stage 2) | **Not measured** |

Consult `<SDK>/share/reify/SUPPORTED_MODULES.json` or run `reify modules --sdk <SDK>` for the machine-readable capability manifest of any installed SDK prefix.

---

## 3. Unmeasured Boundaries (Honest Public Disclosure)

| Domain | Status | Exact Boundary of What Was Measured vs. Not Measured |
|---|---|---|
| **`v0.3.2` Physical Linux Vulkan GPU Validation (Stage 2 RC)** | **Not measured (Stage 2 pending)** | `v0.3.2` CI verifies CPU/runtime CTest, Gate 1/2, cross-ISA Zone-A/B parity, and Vulkan+SPIR-V `-Werror` compilation on GPU-less runners (`gpu`-labelled `ae_v012_skin8_morph_vkcustom_test` is excluded from CI). Live physical Vulkan GPU execution (NVIDIA RTX PRO 6000 Blackwell) of 3-frame deferred GPU reclaim, CoW mesh/UI texture replacement, `ae/vfx_batch_v1.h`, 64-bone/64-morph rig poses, GPU CLI subcommands (`sweep`, `why-invisible`, `vision-sheet`, `fork-patch`), and `1080p` frame timings is **Not measured** yet for `v0.3.2` and is gated on Stage 2 RC physical-GPU validation. |
| **`v0.3.2` Physical Apple Silicon Metal GPU & Live WSI Validation (Stage 2 RC)** | **Not measured (Stage 2 pending)** | `v0.3.2` CI builds all 18 modules including Metal and runs non-GPU CTest (including `ae_c22_vfx_test`) + Hardened Runtime signing (`--allow-sip-disabled-ci`) on `macos-15`, while `gpu`-labelled lifecycle (`ae_v012_skin8_morph_vkcustom_test`) and WSI (`ae_c11_metal_3ring_wsi_test`) tests are excluded via `--label-exclude gpu`. Live physical Apple Silicon execution of 3-frame deferred GPU reclaim, CoW mesh/UI texture replacement, `VfxMetalRenderer` 3-pass visual/perf parity, Metal GPU `fork-patch`, live `CAMetalLayer` WSI endurance, and SIP-enabled `MAP_JIT` negative-probe denial for `v0.3.2` are **Not measured** yet and are gated on Stage 2 RC validation. |
| **Downstream Production Game Workloads** | **Not measured** | Sustained multi-hour downstream production game sessions exercising `ae/anim/rig_bridge.hpp`, 3-frame deferred GPU reclaim, dynamic CoW mesh/UI texture churn, and `ae/vfx_batch_v1.h` under real player workloads have not been measured. |
| **Arbitrary lossy game-logic zero-byte reversal** | **Not supported / Out of scope** | `ae::sim::chrono` zero-byte reversal applies strictly to conservative modular `Z / 2^64 Z` integer symplectic systems; lossy/dissipative/branching game logic requires explicit snapshots or COW checkpoints. |
| **Physical speaker / microphone air-conducted acoustics** | **Not measured** | Only headless 48 kHz deterministic SPSC ring buffers, stereo `f32` PCM waveforms, LUFS/dBTP/DC metering, FDN/HRTF/IR spectra, and WAV/prewrite correlation are measured. |
| **Unowned external hardware: Windows MSVC / D3D12 / Vulkan / Win32 JIT** | **Not measured** | Only `#if defined(_WIN32)` header isolation checks were run; native Windows builds and execution are **Not measured**. |
| **Unowned external hardware: Mobile (iOS / Android) & Consoles / Steam Deck** | **Not measured** | Zero builds or executions performed on mobile, Steam Deck, or console hardware. |
| **Human player fun, gameplay feel & subjective visual aesthetics** | **Not measured** | All visual diagnostic commands emit `"visual_quality": "not_measured"`; `deadline`/`obligations` perform 0% aesthetic or value scoring. |
| **Store distribution, code-signing notarization & platform packaging** | **Not measured** | Storefront SDKs, online OS notarization, and installer packaging live in external adapters outside `engine/`. |
| **Physical monitor optical latency & Linux desktop WSI swapchain presentation** | **Not measured** | Linux Vulkan was measured strictly via offscreen headless rendering on a server GPU (`v0.3.0`); Linux desktop compositor presentation (X11/Wayland) and optical photon latency are **Not measured**. |
| **Cross-model AI agent productivity A/B studies** | **Not measured** | No controlled cross-model productivity A/B study was conducted. |

---

## 4. Permanently Excluded Domains (Pure Core Invariants)

- **Zero human-facing editors, debug windows, consoles, or approval wizards** inside `engine/`.
- **Zero genre-specific rules, test-input special cases, or semantic value scorers** inside `engine/`.
- **Zero third-party GPL/LGPL/AGPL, Unity, Unreal, Blender, Sonniss, or Steam contamination** inside `engine/` (audited in `PROVENANCE.tsv` and `engine/PROVENANCE.tsv`).
