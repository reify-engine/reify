# Reify 0.2.0 — Measured Evidence, Platform Capability Matrix & Unmeasured Boundaries (`UNMEASURED_v0.2.0`)

`Reify` 0.2.0 enforces a strict engineering invariant: **every measured claim attaches hardware, load, and sample count; every unmeasured domain is explicitly declared "Not measured"; every binary `MiB` figure equals `bytes / 1,048,576` with raw bytes (`B`) alongside; and cross-platform feature gaps are disclosed with 0% exaggeration.**

---

## 1. Measured & Verified Scope (Reify 0.2.0)

### 1.1 Linux x86_64 + Offscreen Headless Vulkan 1.4 Reference Host (Reference Host)
- **Hardware**: GCP `g4-standard-48` · AMD EPYC 9B45 (48 vCPU, `x86_64`) · NVIDIA RTX PRO 6000 Blackwell Server Edition (`103,079,215,104 B` / `96 GiB` VRAM) · Ubuntu 24.04 · Offscreen Headless Vulkan 1.4 (NVIDIA ICD).
- **3-Configuration Clean Matrix (empty `HOME`, 16 unified modules `core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit`, `REIFY_GLB_SAMPLES_DIR` real GLB samples enabled)**:
  - `Clang 18.1.3 Release`, `GCC 13.3.0 Release`, and `Clang 18.1.3 ASan+UBSan` (`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:protect_shadow_gap=0`, `UBSAN_OPTIONS=halt_on_error=1`) — `0` compiler warnings (`-Werror`), **`68/68` full CTest PASS (`100%`) across all 3 configurations** (including all v0.2.0 suites: `ae_v014_anim_kinematics_test`, `ae_v02_viscera_test`, `ae_v02_cut_deadline_obligations_test`, `ae_v02_jit_wavefront_test`, `ae_v02_prove_ledger_test`, plus all 7 unified `ae_purity_*` suites), embedded vs file JSON Schema `0`-line diff (`13` files), `0` host/temp path leaks in installed SDK, and byte-identical 2-build SDK install reproducibility (`diff -qr` == `0`).
- **Reify v0.2.0 New Modules & Subsystems (Measured across Clang 18 Release, GCC 13 Release, Clang 18 ASan+UBSan, and Apple M4 Max AppleClang)**:
  - **`ae/cut_desc_v1.h` (`ae_core`)**: Frozen `ae/abi_v3.h` unchanged (`0` bytes diff vs `v0.1.0`, layout hash `0x2aef63a7477ad85e`); C23 + C++23 `-Wpadded -Werror` clean with 0-bit cross-compiler/cross-ISA layout hash parity.
  - **`ae::anim::kinematics` & `ae::anim::viscera` (`ae_anim`)**: Proportional retargeting, 3-axis asymmetric swing-twist limits, 6-DOF analytical 2-bone swivel IK, phase-synchronized multi-effector sockets, `SubframeInputIntegrator`, `TransitionWindowAutomaton`, `MomentumConservingHitstop`, `InertialCameraImpulse6D`, and `ActiveRagdollImpedance` verified 0-bit cross-ISA (`x86_64` Clang 18 == GCC 13 == `ARM64` AppleClang) with `0` `libm` calls and `0` hot-path heap allocations.
  - **`ae::jit` (`Reify-IR v1` Silicon Compiler, `Reify-Wavefront`, `Reify-Slack`, `reify multiverse`)**: Pure C++23 (0 external compiler/JIT dependencies); W^X `JitCodeSlab` (`mprotect` on Linux `x86_64` 8-wide AVX2; `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on Apple Silicon `ARM64` 4-wide NEON); 0-bit parity verified across `Interpreter == PortableSimd == NativeScalar == NativeWave` and across `x86_64` == `ARM64`.
  - **Formal & Causal CLI (`reify deadline`, `reify obligations`, `reify multiverse`, `reify prove`, `reify query-causal`; 26 total CLI commands)**: Verified end-to-end with 0-bit cross-ISA determinism (`reify prove` ULP affine branch-and-prune certificates, `reify query-causal` `.aelg` columnar ledger temporal onset/sensitivity/bifurcation queries, `reify deadline` `L_safe`/`L_limit`, `reify obligations` save-pair hyperproperty greedy set-cover).
- **Graphics, Skinning/Morphs, Custom Shaders & AI-Native Visual Tooling (Offscreen Headless Vulkan 1.4, inherited & re-verified on 0.2.0)**:
  - `T1` GPU-Driven PBR + CSM + Adaptive Local Light Shadow Atlas (`4096×4096` `D32_SFLOAT`, `67,108,864 B` / `64.00 MiB`), `T2` Mesh-Shader Visibility Buffer + 2-Pass Hi-Z, `T3` Hybrid RT Reflections/AO + Translucent Provenance, 8-bone vertex skinning + up to 64 deterministic morph targets, and runtime custom GLSL material & fullscreen shaders verified in offscreen headless mode (`0` NaN/Inf). Linux desktop windowing (WSI swapchain presentation) is **Not measured** (server is headless).
- **Composite Endurance Benchmark (RTX PRO 6000, Offscreen Headless Vulkan 1.4, regression test `ae_c24_composite_endurance_test` verified PASS on 0.2.0 across all 3 configurations)**:
  - **CPU Endurance (`n=100,000` ticks, 3,072 active entities)**: `0` violations, `80,000,000` stereo 48 kHz audio samples (`0` NaN/Inf, `0` clip, `0` audio heap allocs), `0`-bit `Clang 18 == GCC 13` parity (`final_state_xxh3=0xbd438c0da18c7bf6`, `chain_sha256=fadd1124ab9e7d972cea58d5dce43245ef510879e3080b430e87a1687677022a`).

### 1.2 Cross-ISA & Cross-Compiler 0-Bit Zone A Parity
- **Platforms Verified**: AMD EPYC `x86_64` (`Clang 18.1.3` == `GCC 13.3.0`) == Apple M4 Max `ARM64` (`AppleClang 21.0.0`), compiled with `-ffp-contract=off -fno-fast-math` (and `-mno-fma` on x86_64).
- **Deterministic Math Static Lint**: `tools/lint_det_math.sh` PASS — `0` `libm` transcendental calls across `157` files in `engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx,jit}`.
- **Verified 0-Bit Exact Domains**:
  - Core ABI v3 (`abi_v3.h` SHA-256 `f98d7d339aa6fb1a33fc0a48f8de6f0b88cfec02b55ee8f00035299285c55117`, layout hash `0x2aef63a7477ad85e`, `0` implicit padding bytes), `cut_desc_v1.h`, & Scene ABI (`0xdd55abc5503b9d68`).
  - Procedural watertight SDF/DC geometry (`geo::op`), Surface bytecode & BC7 codec (`surf`), Physics-coupled procedural motion (`motion`, `kinematics`, `viscera`), Deterministic VFX CPU simulation (`vfx`), Deterministic Silicon JIT (`jit` `Reify-IR v1` Wavefront/Interpreter), and Formal/Causal verification (`affine_prover`, `spacetime_ledger`, `deadline_analyzer`, `obligations_verifier`).
  - **Audio Live Voice DSP (`ae_v012_platform_audio_test`, `n=100,000` blocks @ 48 kHz)**: **0-bit cross-ISA PCM SHA-256**: `7a70b69f76ddc87cafe488e247153b480fe631d52d427650361e7a7ec943fb73` (`Clang 18 x86_64` == `GCC 13 x86_64` == `AppleClang 21 ARM64`).

### 1.3 Apple Silicon Native Metal & ARM64 `MAP_JIT` NEON (Apple M4 Max)
- **Hardware**: Apple M4 Max (16-core `ARM64`, unified memory) · macOS `26.6.2` · `AppleClang 21.0.0` · Native Metal (`t1_metal.mm`, macOS Apple Silicon Metal-only 3-Ring TBDR Memoryless + live `CAMetalLayer` WSI) + ARM64 `MAP_JIT` NEON (`ae_jit`).
- **Clean Release SDK Build & Independent Consumer Verification**:
  - All 16 unified modules (`core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit`) built in Release (`-Werror`) with `0` compiler warnings, `0` build-temp path leaks, and external empty-`HOME` consumer tests (`find_package(Reify CONFIG REQUIRED COMPONENTS core jit anim)` + `bin/reify --version`, `--list-commands` 26 commands, `multiverse`, `prove`, `deadline`) `100%` PASS.
  - Native Metal `T1` 3-Ring TBDR (`ae_r4b_metal_t1_test`, `ae_c11_metal_3ring_wsi_test` 600-frame live `CAMetalLayer` WSI resize, `ae_v012_skin8_morph_vkcustom_test`, `ae_v012_gfx_light_bsdf_aa_test`, `ae_purity_lane4a_test`) baseline measured on Apple M4 Max under `MTL_DEBUG_LAYER=1` (`0` Metal validation errors, `0` NaN/Inf).

---

## 2. Honest Platform Capability Matrix (0% Exaggeration)

| Capability / Module | Linux x86_64 (Offscreen Headless Vulkan 1.3/1.4) | macOS ARM64 (Native Metal) | Windows x64 |
|---|---|---|---|
| **Zone A Deterministic CPU Core** (`core`, `sim`, `ui`, `audio`, `scene`, `anim` incl. `kinematics`/`viscera`, `geo`, `session`, `world`, `verify`) | **Supported & Measured** (Clang 18 / GCC 13 / ASan+UBSan) | **Supported & Measured** (AppleClang 21, 0-bit cross-ISA parity) | **Not measured** (`_WIN32` header syntax audit only) |
| **Deterministic Silicon JIT (`ae::jit`, `Reify-IR v1`, `Reify-Wavefront`, `Reify-Slack`)** | **Supported & Measured** (`x86_64` 8-wide AVX2 + `mprotect` W^X, 0-bit == Interpreter) | **Supported & Measured** (`ARM64` 4-wide NEON + `MAP_JIT` W^X, 0-bit == x86_64 & Interpreter) | **Not measured** (native Win32 `VirtualAlloc` W^X execution Not measured) |
| **Formal & Causal CLI (`deadline`, `obligations`, `multiverse`, `prove`, `query-causal`)** | **Supported & Measured** (Clang 18 / GCC 13 / ASan+UBSan) | **Supported & Measured** (AppleClang 21, 0-bit cross-ISA parity) | **Not measured** |
| **Physics & Navigation** (`physics`: Jolt v5.7.0 + Recast/Detour) | **Supported & Measured** (same-ISA 0-bit replay) | **Supported & Measured** (same-ISA 0-bit replay) | **Not measured** |
| **Audio Device & Platform Window** (`audio_device` miniaudio, `platform` SDL3, `WheelDevice::Trackpad`) | **Supported & Measured** (headless ring / fake device; Linux desktop WSI **Not measured**) | **Supported & Measured** (headless ring / live `CAMetalLayer` WSI + trackpad vs mouse wheel) | **Not measured** |
| **GFX `T1` GPU-Driven PBR + CSM + Adaptive Local Shadow Atlas + Area Lights + 16-tap PCSS** | **Supported & Measured** (Offscreen Headless Vulkan 1.4; `T1`/`T2`/`T3`) | **Supported & Measured** (macOS Metal 3-Ring TBDR + Memoryless + 16,384 Argument Buffer bindless + `MTLCounterSampleBuffer` timings) | **Not measured** |
| **8-Bone Skinning (`joints[8]`, `weights[8]`) + Morph Targets (up to 64, GLB `JOINTS_1`/`WEIGHTS_1` + `targets`)** | **Supported & Measured** (Single-pass pre-skinning compute -> shadow/shading coupling) | **Supported & Measured** (Single-pass pre-skinning compute -> shadow/shading coupling) | **Not measured** |
| **Runtime Custom Material Shaders (`1..16`, `SurfacePbr`/`UnlitColor`/`CustomBsdf`) & Custom Fullscreen Pass (Standard + Extended)** | **Supported & Measured** (GLSL 460 -> SPIR-V 1.6 via `shaderc` across `T1`/`T2`/`T3`, fail-closed) | **Supported & Measured** (MSL runtime compilation, fail-closed, `AlphaBlend`/`WeightedOit` + `Fxaa`/`Taa`) | **Not measured** |
| **Live Desktop Window WSI Swapchain** | **Not measured** (Headless server only; no desktop compositor measured) | **Supported & Measured** (macOS Apple Silicon Metal-only `CAMetalLayer` 600-frame live resize) | **Not measured** |
| **GFX `T2` Mesh-Shader Visibility Buffer + 2-Pass Hi-Z** | **Supported & Measured** (Offscreen Headless Vulkan 1.4) | **Not Supported** (Linux Vulkan backend only) | **Not measured** |
| **GFX `T3` Hybrid RT Reflections/AO + Translucent OIT** | **Supported & Measured** (Offscreen Headless Vulkan 1.4) | **Not Supported** (Linux Vulkan backend only) | **Not measured** |
| **`rt_gfx` HW RTGI + Temporal SVGF + TAA** | **Supported & Measured** (Offscreen Headless Vulkan 1.4) | **Not Supported** (Linux Vulkan backend only) | **Not measured** |
| **VFX (`ae::vfx`) CPU 100k SIMD Particles / Ribbons / Decals** | **Supported & Measured** (`SIMD == Scalar` 0-bit) | **Supported & Measured** (`SIMD == Scalar` 0-bit) | **Not measured** |
| **VFX (`ae::vfx`) GPU WBOIT Vulkan Render Pass** | **Supported & Measured** (Offscreen Headless Vulkan 1.4) | **Not Supported** (Linux Vulkan backend only) | **Not measured** |
| **AI-Native GPU CLI** (`inspect`, `why-invisible`, `sweep`, `vision-sheet`, Tier-B GPU `scan`, GPU `fork-patch`) | **Supported & Measured** (Offscreen Headless Vulkan 1.4; honest `asset_binding` emitted) | **Non-Vulkan (`!AE_CLI_HAS_GFX_INSPECT`)**: see exact 6-command behavior table below. CPU-only `explore`, `why-silent`, `why-ignored`, `fork-patch --no-gpu`, `deadline`, `obligations`, `multiverse`, `prove`, `query-causal`, `gate`, `fuzz`, `diff`, `run`, `play --no-gpu` all supported. | **Not measured** |

### 2.1 Exact Non-Vulkan (`!AE_CLI_HAS_GFX_INSPECT`) 6-CLI Behavior Table

> **Measurement Scope (Honest Disclosure)**: The 6 rows below were directly measured on a **Linux `x86_64` non-gfx build** (`Clang 18.1.3`, `-DAE_ENABLED_MODULES="core;sim;verify;session;scene;audio;ui"`). Separate runtime execution of these 6 non-Vulkan CLI paths on macOS ARM64 or Windows x64 non-gfx builds is **Not measured**, though macOS and Windows compile the identical `#if !defined(AE_CLI_HAS_GFX_INSPECT)` branches.

| Subcommand | Exit Code | Exact Observed Output (`!AE_CLI_HAS_GFX_INSPECT`) |
|---|---|---|
| `reify inspect` | `0` | `real_render_inspect.gpu_available = false`, `real_render_inspect.diagnostic.code = "GFX_INSPECT_GPU_UNAVAILABLE"` |
| `reify fork-patch` (`.so` pair, default GPU requested) | `0` | `ok = true`, `render_source = "UNOBSERVED"` (CPU state & causal divergence comparison runs; GPU render observation omitted) |
| `reify why-invisible` | `2` | `status = "error"`, `reason = "GFX_INSPECT_UNAVAILABLE"` |
| `reify sweep` | `2` | `error_code = "GFX_SWEEP_UNAVAILABLE"` |
| `reify vision-sheet` | `1` | `error_code = "GFX_UNAVAILABLE"` |
| `reify scan` | `0` | `ok = true`, `gpu_enabled = false` (CPU + audio Tier-A trajectory scan executes normally) |

Consult `<SDK>/share/reify/SUPPORTED_MODULES.json` or run `reify modules --sdk <SDK>` for the machine-readable capability manifest of any installed SDK prefix.

---

## 3. Unmeasured Boundaries (Honest Public Disclosure)

| Domain | Status | Exact Boundary of What Was Measured vs. Not Measured |
|---|---|---|
| **Physical speaker / microphone air-conducted acoustics** | **Not measured** | Only headless 48 kHz deterministic SPSC ring buffers, stereo `f32` PCM waveforms, LUFS/dBTP/DC metering, FDN/HRTF/IR spectra, and WAV/prewrite correlation are measured. Real DAC/speaker playback, microphone acoustic recording, room acoustics, and human hearing are **Not measured**. |
| **Unowned external hardware: Windows MSVC / D3D12 / Vulkan / Win32 JIT** | **Not measured** | Only `#if defined(_WIN32)` header isolation and `-D_WIN32 -Wpadded -Wall -Wextra -Werror -fsyntax-only` ABI header checks were run. Native Windows hardware compilation, MSVC ABI linking, Win32 W^X JIT allocation, and Windows D3D12/Vulkan driver execution are **Not measured**. |
| **Unowned external hardware: Mobile (iOS / Android) & Consoles / Steam Deck** | **Not measured** | Zero builds or executions have been performed on iOS, Android, Steam Deck, or console hardware (**Not measured**). |
| **Human player fun, gameplay feel & subjective visual aesthetics** | **Not measured** | Engine scope ends at deterministic physics, kinematics/viscera math, rendering invariants, formal/causal diagnostics, and schema validation. Visual sheet, comparison, and radar diagnostic JSON outputs (`inspect`, `vision-sheet`, `sweep`, `scan`, `fork-patch`) explicitly emit `"visual_quality": "not_measured"`, and `deadline`/`obligations` perform 0% aesthetic or value scoring. Human enjoyment, pacing, ergonomics, and artistic taste are **Not measured**. |
| **Store distribution, Apple `notarytool` notarization & platform packaging** | **Not measured** | Storefront SDKs (Steam, App Store, Epic, consoles) and packaging remain outside `engine/`. For `v0.2.0`, `macos-arm64` release binaries are signed with `Developer ID Application` (Hardened Runtime, RFC3161 timestamp, `com.apple.security.cs.allow-jit`, and `com.apple.security.cs.disable-library-validation`); Apple `notarytool` online notarization is pending `APPLE_API_ISSUER_ID` configuration (**Not measured**). |
| **Physical monitor optical latency & Linux desktop swapchain presentation (WSI)** | **Not measured** | macOS Apple Silicon Metal `CAMetalLayer` WSI measured 600 live resize frames presented (`0` dropped, `0` null drawables). Linux Vulkan was measured strictly via offscreen headless rendering on a server GPU; Linux desktop window presentation (WSI / X11 / Wayland VSync jitter) and physical display optical photon latency are **Not measured**. |
| **Cross-model AI agent productivity A/B studies** | **Not measured** | Independent blind SDK completion runs verify zero-source-access usability and expose SDK friction, not controlled A/B productivity comparisons across AI models (**Not measured**). |

---

## 4. Permanently Excluded Domains (Pure Core Invariants)

- **Zero human-facing editors, debug windows, consoles, or approval wizards** inside `engine/` (finished games own their own window, input, display, and sound).
- **Zero genre-specific rules or semantic scorers** inside `engine/` (`policy.schema.json` enforces `additionalProperties: false`; `game.spec.schema.json` `/genre` is an open genre-neutral identifier string).
- **Zero third-party GPL/LGPL/AGPL, Unity, Unreal, Blender, Sonniss, or Steam contamination** inside `engine/` (audited in `PROVENANCE.tsv` and `engine/PROVENANCE.tsv`).
