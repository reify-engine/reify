# Reify 0.1.0 — Measured Evidence, Platform Capability Matrix & Unmeasured Boundaries (`UNMEASURED_v0.1.0`)

`Reify` 0.1.0 enforces a strict engineering invariant: **every measured claim attaches hardware, load, and sample count; every unmeasured domain is explicitly declared "Not measured"; every binary `MiB` figure equals `bytes / 1,048,576` with raw bytes (`B`) alongside; and cross-platform feature gaps are disclosed with 0% exaggeration.**

---

## 1. Measured & Verified Scope (Reify 0.1.0)

### 1.1 Linux x86_64 + Offscreen Headless Vulkan 1.4 Reference Host (Tokyo Server)
- **Hardware**: GCP `g4-standard-48` · AMD EPYC 9B45 (48 vCPU, `x86_64`) · NVIDIA RTX PRO 6000 Blackwell Server Edition (`103,079,215,104 B` / `96 GiB` VRAM) · Ubuntu 24.04 · Offscreen Headless Vulkan 1.4 (NVIDIA ICD).
- **3-Configuration Clean Matrix (empty `HOME`)**: `Clang 18.1.3 Release`, `GCC 13.3.0 Release`, and `Clang 18.1.3 ASan+UBSan` (`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:protect_shadow_gap=0`, `UBSAN_OPTIONS=halt_on_error=1`) — `0` compiler warnings (`-Werror`), **`64/64` full CTest PASS (`100%`) across all 3 configurations** (including all 8 `ae_purity_*` regression suites: `ae_purity_lane1_test`, `ae_purity_platform_test`, `ae_purity_lane2_test`, `ae_purity_lane3_test`, `ae_purity_vfx_test`, `ae_purity_rt_gfx_test`, `ae_purity_lane4a_test`, `ae_purity_lane4b_test`), `e5_suite` `27/27` & `14/14` pass across all 3 configurations, `AE_VK_VALIDATION=1` `0` errors, `0`-bit exact `Clang 18 == GCC 13` parity on `ae_v012_platform_audio_test` (`7a70b69f76ddc87cafe488e247153b480fe631d52d427650361e7a7ec943fb73`), `ae_r4a_cross_isa_zone_a_test` (`det_math_2048_xxh3=0x66b49e2181a7179d`, `replay_final_state_hash=0xb14b67b1c9da7ee7`, `state_chain_sha256=a6f91313991baacdce8de02fe4c1ff76daa3386bd530c08c4d8ff592afade380`, `reference_pcm_sha256=62ceec26b04c5975b06a297abd2a2a39b8b0aae8acab4329aa03d9e0bce124b4`), `ae_v012_gfx_light_bsdf_aa_test` (T1 `33fb89a2df009aa9`, T2 `6922d2eb4cb47789`, T3 `3d43a44b50bae00e`), and `ae_v012_skin8_morph_vkcustom_test` (Gate A `27e4e593406d13df`, Gate B `5ef6147bb2ae4ddb`, Gate C3 LDR `1da669818bd2fd5b`, HDR `74f2b0743f921260`), embedded vs file JSON Schema `0`-line diff (`13` files), `0` host/temp path leaks in installed SDK, and byte-identical 2-build SDK install reproducibility (`diff -qr` == `0`).
- **Graphics, Skinning/Morphs, Custom Shaders & AI-Native Visual Tooling (Offscreen Headless Vulkan 1.4, `AE_VK_VALIDATION=1` `0/0` errors)**:
  - `T1` GPU-Driven PBR + CSM + Adaptive Local Light Shadow Atlas (`4096×4096` `D32_SFLOAT`, `67,108,864 B` / `64.00 MiB`, 4×4 `1024px` or 8×8 `512px` tiles, `0.01 m` default `shadow_near` + per-light `shadow_near_m`, physical inverse-square/area falloff for Sphere/Disk/Tube/Rect area lights + 16-tap Vogel PCSS, `T1SceneAtmosphere{}` `0.0f` dark-room default + `outdoor_preset()`), `T2` Mesh-Shader Visibility Buffer + 2-Pass Hi-Z + Local Shadow Atlas, `T3` Hybrid RT Reflections/AO + Local Shadow Atlas + Translucent Provenance, and `rt_gfx` HW RTGI + Temporal SVGF + TAA verified in offscreen headless mode (`0` Vulkan validation errors, `0` NaN/Inf). Linux desktop windowing (WSI swapchain presentation) is **Not measured** (server is headless).
  - **8-Bone Vertex Skinning (`T1SkinBindVertex8`, `joints[8]`, `weights[8]`) + Deterministic Morph Targets (up to 64 targets, single-pass pre-skinning compute evaluation + glTF/GLB `JOINTS_1`/`WEIGHTS_1` & `targets`/`weights` import)**: verified on `ae_v012_skin8_morph_vkcustom_test` (`n=2` repeat determinism): 8-bone antipodal skinning `MAE(8-bone vs 4-bone)=24.71`, `NaN=0`, 0-bit repeat `sha256=27e4e593406d13df`; 3 morph targets surface shading `dLuma=18.63` (`7,000 px`) + cast PCSS shadow silhouette expansion (`7,369` newly shadowed receiver wall pixels), 0-bit repeat `sha256=5ef6147bb2ae4ddb`.
  - **Linux Vulkan Runtime Custom GLSL Material Shaders (`1..16`, `SurfacePbr` / `UnlitColor` / `CustomBsdf` with `T1LightSample::shadow_vis` & `thickness_m`) + Custom Full-Screen Post-Process Pass (`PostTonemapBeforeUi` / `PreTonemapHdr`, standard + `use_extended_context` `eval_custom_fullscreen_ex` sampling `local_shadow_atlas`)**: compiled via `shaderc` with fail-closed diagnostics (`out_error` + `last_error()`), verified across `T1`/`T2`/`T3` with `AE_VK_VALIDATION=1` `0/0` errors and exact unmodified 2D UI overlay (`(224.0, 32.0, 0.0)`).
  - `ae_c02_scene_manifest_ledger_test`: 0-bit exact parity between Direct C++ `T1Renderer` and CLI `reify inspect --assets scene_manifest.json` with synchronized `0.0f` `SceneManifestAtmosphere` dark-room defaults.
  - `reify why-invisible`, `reify sweep`, `reify vision-sheet`, `reify scan`, `reify explore`, `reify fork-patch`, `ae::vfx`, and entry-boundary `custom_invariants` / unified `G1` activation verified.
- **Composite Endurance Benchmark (RTX PRO 6000, Offscreen Headless Vulkan 1.4, regression test `ae_c24_composite_endurance_test` verified PASS across all 3 configurations)**:
  - **CPU Endurance (`n=100,000` ticks, 3,072 active entities)**: `0` violations, `80,000,000` stereo 48 kHz audio samples (`0` NaN/Inf, `0` clip, `0` audio heap allocs), `0`-bit `Clang 18 == GCC 13` parity (`final_state_xxh3=0xbd438c0da18c7bf6`, `chain_sha256=fadd1124ab9e7d972cea58d5dce43245ef510879e3080b430e87a1687677022a`).
  - **Steady-State Memory Slopes (`n=3` late OLS `50k..100k`)**: `engine_bytes` `-0.013040 B/tick` (fixed `+0.000000 B/tick`), `anonRSS` `+0.000000 B/tick` (Clang 18) / `+0.081920 B/tick` (GCC 13), `heapLive` `+0.042240 B/tick` (Clang 18) / `+0.031680 B/tick` (GCC 13).

### 1.2 Cross-ISA & Cross-Compiler 0-Bit Zone A Parity
- **Platforms Verified**: AMD EPYC `x86_64` (`Clang 18.1.3` == `GCC 13.3.0`) == Apple M4 Max `ARM64` (`AppleClang 21.0.0`), compiled with `-ffp-contract=off -fno-fast-math` (and `-mno-fma` on x86_64).
- **Deterministic Math Static Lint**: `tools/lint_det_math.sh` PASS — `0` `libm` transcendental calls across `138` files in `engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx}`.
- **Verified 0-Bit Exact Domains**:
  - Core ABI v3 (`abi_v3.h` SHA-256 `f98d7d339aa6fb1a33fc0a48f8de6f0b88cfec02b55ee8f00035299285c55117`, layout hash `0x2aef63a7477ad85e`, `0` implicit padding bytes) & Scene ABI (`0xdd55abc5503b9d68`).
  - Procedural watertight SDF/DC geometry (`geo::op`), Surface bytecode & BC7 codec (`surf`), Physics-coupled procedural motion (`motion`), Deterministic VFX CPU simulation (`vfx`).
  - **Audio Live Voice DSP (`ae_v012_platform_audio_test`, `n=100,000` blocks @ 48 kHz)**: 4-pole zero-libm per-sample parameter smoothing (`60 Hz` gain modulation `>1 kHz` zipper `<= -80 dBFS`, `>=200 Hz` `<= -80 dBc` @ 12 ms / 16 ms), `PanLaw::{NaturalSpatial, EqualPower, Linear}`, `DistanceLaw::{InverseSquarePhysical, InverseClamped, Linear, None}`, live Cytomic TPT SVF `set_voice_lpf` (`>= 24 dB` attenuation @ 350 Hz / 6 kHz tone, `0` step clicks), `set_voice_reverb_send`, `startOffset` sample-exact playback, `0` heap allocs, `0` buffer pool growth, `0` NaN/Inf, **0-bit cross-ISA PCM SHA-256**: `7a70b69f76ddc87cafe488e247153b480fe631d52d427650361e7a7ec943fb73` (`Clang 18 x86_64` == `GCC 13 x86_64` == `AppleClang 21 ARM64`).

### 1.3 Apple Silicon Native Metal (Apple M4 Max — 3-Ring TBDR + Memoryless + Live `CAMetalLayer` WSI)
- **Hardware**: Apple M4 Max (16-core `ARM64`, unified memory) · macOS `26.6.2` · `AppleClang 21.0.0` · Native Metal (`t1_metal.mm`, macOS Apple Silicon Metal-only 3-Ring TBDR Memoryless + live `CAMetalLayer` WSI).
- **Clean Build**: All 15 unified modules (`core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx`) built in Release (`-Werror`, empty `HOME`) with `0` compiler warnings and `0` errors.
- **`ae_v012_skin8_morph_vkcustom_test` (`MTL_DEBUG_LAYER=1`, Apple M4 Max)**:
  - `PASS`, `0` Metal validation errors, `0` NaN/Inf: GLB `JOINTS_1`/`WEIGHTS_1` + 3 morph targets + default weights import PASS; Gate A 8-bone antipodal skinning `MAE(8-bone vs 4-bone)=24.70`, 0-bit repeat `sha256=7b8821bb50e482b9`; Gate B 3 morph targets surface shading `dLuma=18.66` (`7,000 px`) + cast PCSS shadow silhouette expansion (`7,369` newly shadowed wall pixels), 0-bit repeat `sha256=fc238fe293062a30`.
- **`ae_v012_gfx_light_bsdf_aa_test` (`MTL_DEBUG_LAYER=1`, Apple M4 Max)**:
  - `PASS`, `0` Metal validation errors, `0` NaN/Inf: 16,384-slot Metal Argument Buffer bindless textures (tested up to `#1023`), `0.01 m` `shadow_near` + per-light `shadow_near_m` (`1.5 cm` close shadow), inverse-square/area falloff + 16-tap Vogel PCSS (`contact_penumbra_px=0`, `elevated_penumbra_px=7`), real per-pass `MTLCounterSampleBuffer` GPU timings (sync & async), `T1SceneAtmosphere{}` dark-room default (`0.00`) vs `outdoor_preset()` (`142.04`), `CustomBsdf` hair anisotropy & skin SSS (`thickness_m`), `eval_custom_fullscreen_ex` sampling `local_shadow_atlas`, translucent `AlphaBlend` & `WeightedOit`, and `Fxaa`/`Taa` anti-aliasing with crisp unmodified 2D UI (`(255, 0, 0)`).
- **`ae_r4b_metal_t1_test` (`MTL_DEBUG_LAYER=1`, `n=360` 1080p frames)**:
  - `all_ok=1`, `0` Metal validation errors, `det_0bit=1`, `nan_inf=0`; GPU 1080p (`n=360`, `MTL_DEBUG_LAYER=1`): `mean=2.659 ms`, `median=2.551 ms`, `p95=3.483 ms`, `p99=3.748 ms`, `max=4.016 ms`; `engine_metal=254,431,968 B (242.65 MiB)`, `saved_memoryless=49,766,400 B (47.46 MiB)`.
- **`ae_c11_metal_3ring_wsi_test` (`MTL_DEBUG_LAYER=1`, 50,000 instances + 2,048 lights + 64-view local shadow atlas + 4,096 UI, `n=300` 1080p + `n=300` 1440p + `n=600` live `CAMetalLayer` WSI resize)**:
  - `failures=0`, `0` Metal validation errors, `sync_waits=0`, `max_in_flight=3`, `cpu_draws=132`, `nan_inf=0`, `3x` repeat `0bit_match=1`; 1080p `wall_ms_per_frame=5.137 ms`, `engine_mem=216,867,680 B (206.82 MiB)`, `memoryless_saved=49,766,400 B (47.46 MiB)`; 1440p `wall_ms_per_frame=7.485 ms`, `engine_mem=247,260,000 B (235.81 MiB)`, `memoryless_saved=88,473,600 B (84.38 MiB)`; Live WSI `frames_presented=600`, `null_drawables=0`, `frames_dropped=0`.
- **`ae_purity_lane4a_test` (`MTL_DEBUG_LAYER=1`, Apple M4 Max)**:
  - `PASS` (`0` failures, `0` Metal validation errors): GLTF importer purity (`B1-23`, `B1-26` UV1, `B2-08`) + Apple Silicon Metal purity (`SurfProgram256`, backface culling, linear-HDR SSCS, orthographic/clay/silhouette modes, TAA motion vectors, custom shader slots).
- **macOS Full CTest Suite (Apple M4 Max, shared desktop workload)**:
  - `55/57` non-debug-layer CTests PASS directly (all 7 macOS `ae_purity_*` suites PASS, all `sandbox.cpp` worker suites PASS, `w2_tests` PASS, `ae_c04_leak_seal_test` PASS with `engine_delta_bytes=0`); `ae_c11_metal_3ring_wsi_test` PASS (`failures=0`, `0` Metal validation errors) under `MTL_DEBUG_LAYER=1`; `ae_c07_cow_merkle_test` passed all functional & 1T==8T==16T 0-bit determinism proofs (`fast_switch_restore_us_avg=1.612 us`, `236.49x` incremental Merkle speedup), while its 32 MiB opaque fallback scan wall-clock microbudget (`<= 40 us`) is enforced on the dedicated 48-core Linux server (`64/64` PASS) and exceeded `40 us` (`122-130 us`) on shared-desktop 16-core M4 Max.
- **Out-of-Tree Installed SDK & Example Verification (Apple M4 Max)**:
  - `share/reify/examples/macos_metal_minimal`: `0` warnings, `--headless-frames 10 --mute` -> `frames=10`, `exit 0`.
  - `reify new-game` + `reify build` (`.dylib`) + `verify.py`: `exit 0`.

---

## 2. Honest Platform Capability Matrix (0% Exaggeration)

| Capability / Module | Linux x86_64 (Offscreen Headless Vulkan 1.3/1.4) | macOS ARM64 (Native Metal) | Windows x64 |
|---|---|---|---|
| **Zone A Deterministic CPU Core** (`core`, `sim`, `ui`, `audio`, `scene`, `anim`, `geo`, `session`, `world`, `verify`) | **Supported & Measured** (Clang 18 / GCC 13 / ASan+UBSan) | **Supported & Measured** (AppleClang 21, 0-bit cross-ISA parity) | **Not measured** (`_WIN32` header syntax audit only) |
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
| **AI-Native GPU CLI** (`inspect`, `why-invisible`, `sweep`, `vision-sheet`, Tier-B GPU `scan`, GPU `fork-patch`) | **Supported & Measured** (Offscreen Headless Vulkan 1.4; honest `asset_binding` emitted) | **Non-Vulkan (`!AE_CLI_HAS_GFX_INSPECT`)**: see exact 6-command behavior table below. CPU-only `explore`, `why-silent`, `why-ignored`, `fork-patch --no-gpu`, `gate`, `fuzz`, `diff`, `run`, `play --no-gpu` all supported. | **Not measured** |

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
| **Unowned external hardware: Windows MSVC / D3D12 / Vulkan** | **Not measured** | Only `#if defined(_WIN32)` header isolation and `-D_WIN32 -Wpadded -Wall -Wextra -Werror -fsyntax-only` ABI header checks were run. Native Windows hardware compilation, MSVC ABI linking, and Windows D3D12/Vulkan driver execution are **Not measured**. |
| **Unowned external hardware: Mobile (iOS / Android) & Consoles / Steam Deck** | **Not measured** | Zero builds or executions have been performed on iOS, Android, Steam Deck, or console hardware (**Not measured**). |
| **Human player fun, gameplay feel & subjective visual aesthetics** | **Not measured** | Engine scope ends at deterministic physics, rendering invariants, causal diagnostics, and schema validation. Visual sheet, comparison, and radar diagnostic JSON outputs (`inspect`, `vision-sheet`, `sweep`, `scan`, `fork-patch`) explicitly emit `"visual_quality": "not_measured"`, and the engine computes zero aesthetic scores. Human enjoyment, pacing, ergonomics, and artistic taste are **Not measured**. |
| **Store distribution, code-signing, notarization & platform packaging** | **Not measured** | Storefront SDKs (Steam, App Store, Epic, consoles), OS code signing, notarization, and installer packaging are explicitly separated into external adapters outside `engine/` (**Not measured**). |
| **Physical monitor optical latency & Linux desktop swapchain presentation (WSI)** | **Not measured** | macOS Apple Silicon Metal `CAMetalLayer` WSI measured 600 live resize frames presented (`0` dropped, `0` null drawables). Linux Vulkan was measured strictly via offscreen headless rendering on a server GPU; Linux desktop window presentation (WSI / X11 / Wayland VSync jitter) and physical display optical photon latency are **Not measured**. |
| **Cross-model AI agent productivity A/B studies** | **Not measured** | Independent blind SDK completion runs verify zero-source-access usability and expose SDK friction, not controlled A/B productivity comparisons across AI models (**Not measured**). |

---

## 4. Permanently Excluded Domains (Pure Core Invariants)

- **Zero human-facing editors, debug windows, consoles, or approval wizards** inside `engine/` (finished games own their own window, input, display, and sound).
- **Zero genre-specific rules or semantic scorers** inside `engine/` (`policy.schema.json` enforces `additionalProperties: false`; `game.spec.schema.json` `/genre` is an open genre-neutral identifier string).
- **Zero third-party GPL/LGPL/AGPL, Unity, Unreal, Blender, Sonniss, or Steam contamination** inside `engine/` (audited in `PROVENANCE.tsv` and `engine/PROVENANCE.tsv`).
