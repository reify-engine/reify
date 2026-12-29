# Reify v0.1.0 — Pure Deterministic C++23 Game Engine for AI Agents

**Reify v0.1.0** is the inaugural public open-source release of a pure-engineering, zero-bloat C++23 game engine built **exclusively for AI Agents** — with **0% human-facing GUI editors**, **0-bit cross-ISA simulation parity (`x86_64` == `ARM64`)**, **GPU-driven Vulkan 1.4 / Apple Metal rendering**, **pure-math procedural 3D/DSP/VFX**, and a **frozen zero-padding C23/C++23 ABI (`ABI v3`)**.

---

## Highlights of v0.1.0

### 1. Frozen Zero-Padding ABI & Zero-Bloat Selective Linking
- **Frozen C23/C++23 ABI (`ae/abi_v3.h`)**: Layout hash `0x2aef63a7477ad85e`, `0` implicit padding bytes (`-Wpadded -Werror`), verified across C23 and C++23 compilers. Scene ABI (`ae/scene/scene_abi.h`) layout hash `0xdd55abc5503b9d68`.
- **15 Unified Selective-Link Modules (+ Optional `rt_gfx`)**: `core`, `sim`, `physics`, `gfx`, `geo`, `anim`, `scene`, `audio`, `audio_device`, `world`, `verify`, `ui`, `platform`, `session`, `vfx`, and optional `rt_gfx`. Requesting `find_package(Reify 0.1 CONFIG REQUIRED COMPONENTS core)` executes **0** external package probes for Vulkan, Shaderc, PNG, OpenSSL, SDL3, or Jolt.
- **Single-Source Dual-Binding (`dev_plugin` <-> `AE_LINK_MODE_MONOLITHIC`)**: Develop with zero-copy `.so`/`.dylib` hot-swap and ship static monolithic executables with **0-bit 100k-tick parity**.
- **Relocatable Precompiled SDK**: Byte-identical 2-build SDK install reproducibility (`379/379` files on Linux `x86_64`, `225` files on macOS `ARM64`, `diff -qr == 0`) with **0** embedded host paths.
- **Zero-Silent-Fallback Core Purity**: All 14 runtime modules hardened against silent fallbacks, unvalidated indices, NaN/Inf propagation, and hidden implicit defaults (`320`-item purity audit sealed with 8 dedicated `ae_purity_*` CTest suites).

### 2. Silicon-Grade Determinism & Copy-on-Write Parallel Branching
- **Zero `libm` Transcendentals**: `tools/lint_det_math.sh` enforces `0` `libm` transcendental calls across `138` files in `engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx}`.
- **Portable 0-Bit SIMD (`x86_64 AVX2` == `ARM64 NEON` == `Scalar`)**: Compiled with `-ffp-contract=off -fno-fast-math` (and `-mno-fma` on `x86_64`). Verified across AMD EPYC (`Clang 18.1.3` == `GCC 13.3.0`) and Apple M4 Max (`AppleClang 21.0.0`).
- **Sparse Page-Diff / CoW Radix Arena + 2-Level Merkle State Hashing**: Persistent work-stealing thread pool, zero-trap 4 KiB immutable page slabs, and `1T == 8T == 16T` 0-bit deterministic aggregation.
- **20,000-Entity SIMD Spatial Kernel (`ae::sim::spatial`)**: Uniform grid, radius/cone queries, integer DDA Line-of-Sight / Fog-of-War, and planar ORCA crowd avoidance in `<= 1.0 ms` per tick (8T).

### 3. GPU-Driven Rendering (`Vulkan 1.4` & Native `Apple Metal`)
- **Linux Offscreen Headless Vulkan 1.4 (`T1` / `T2` / `T3` / `rt_gfx`)**: 64 MiB Slab+TLSF GPU suballocator (`<= 32` `vkAllocateMemory` calls across 5,000 buffers + 2,000 textures), 50,000 GPU-culled/instanced objects, clustered 2,048 lights, 2-level UI binning, `T2` mesh-shader Visibility Buffer + 2-pass Hi-Z, `T3` hybrid RT reflections/AO + translucent provenance, and optional `rt_gfx` HW RTGI + Temporal SVGF + TAA.
- **Adaptive Local Shadow Atlas, Area Lights, 8-Bone Skinning & Custom Shaders (Vulkan & Metal)**: `4096×4096` `D32_SFLOAT` (`64.00 MiB`) 64-tile local light shadow atlas (4×4 `1024px` or 8×8 `512px` tiles, `0.01 m` default `shadow_near` + per-light `shadow_near_m`), physical `Sphere` / `Disk` / `Tube` / `Rect` area lights + 16-tap Vogel PCSS, dark-room `0.0f` `T1SceneAtmosphere{}` default (`outdoor_preset()` opt-in), 8-bone vertex skinning (`T1SkinBindVertex8`) + up to 64 deterministic pre-skinning morph targets (with glTF/GLB `JOINTS_1`/`WEIGHTS_1` & `targets` import), and runtime custom material shaders (`1..16`, `SurfacePbr` / `UnlitColor` / `CustomBsdf`) + custom full-screen post-process hooks (GLSL via `shaderc` on Linux Vulkan, MSL on macOS Metal, fail-closed).
- **Apple Silicon Native Metal (`t1_metal.mm`)**: Asynchronous 3-Ring TBDR + Memoryless pass (`47.46 MiB` saved at 1080p, `84.38 MiB` at 1440p) + 16,384-slot Metal Argument Buffer bindless textures + real `MTLCounterSampleBuffer` GPU timings + `AlphaBlend`/`WeightedOit` & `Fxaa`/`Taa` + live `CAMetalLayer` WSI verified across 600 live resize frames (`0` dropped frames, `0` null drawables, `0` Metal API validation errors under `MTL_DEBUG_LAYER=1`).
- **Zero Silent Submission Drops**: Fail-closed `SubmissionLedger` ensures capacity overflows never silently disappear.

### 4. AI-Native Reverse Causal Diagnostics & Surgical CLI (`reify`)
- **`reify why-invisible`**: 2-stage reverse causal non-visibility tracker reporting exact failure causes (15+ categories), ranked occluder entity IDs, and simulation ground-truth presence — `0 B / 0 ms` overhead when off.
- **`reify why-silent` & `reify why-ignored`**: Opt-in trace rings diagnosing silent audio events and every ignored input (7 causes including `ACCEPTED_NO_STATE_DIFF`).
- **`reify scan` & `reify explore`**: Full-trajectory CPU/GPU physical anomaly radar + CoW/Merkle BFS state-space reachability & softlock prover outputting minimal counterexample tapes.
- **`reify inspect --sheet`, `reify sweep` & `reify fork-patch`**: Buttonless 8-tile turntable / motion-strip renders, single-pass 16–64 candidate GPU variant contact sheets, and mid-tick parallel surgical diffs (`Before | After | 4x dRGB | dDepth+dID`).
- **`reify gate` & `reify fuzz`**: Isolated sandbox child worker (`ae_plugin_worker`), Draft 2020-12 JSON Schema validation, `ddmin` minimal counterexample shrinking, and versioned `LSS2` save/WAL migration verification.

### 5. Pure-Math Procedural Craft (0 External Media Required)
- **`ae::geo::op`**: Orthogonal CSG/SDF operator DAG + sparse-brick `256^3` Dual Contouring + crease-preserving normals + one-shot meshlet extraction (`nm=0, open=0, invN=0`).
- **`ae::surf`**: 256-byte object-local surface bytecode (zero texture swim under rotation), anisotropic Gabor/curvature wear/wetness, and pure C++23 deterministic BC7 encoder (`PSNR >= 36 dB`).
- **`ae::motion`**: Generalized 64-bone skeletons, closed-form critically damped springs, multi-layer `PhysicsWorld` terrain raycasts, Raibert locomotion + constrained FABRIK, and impulse-driven 360-degree hit reactions.
- **`ae::acoustics`**: `ContactEvent`-driven Hertzian modal impact, Stick-Slip friction, micro-grain debris synthesis, 24-tap early reflections, dynamic Sabine 8-channel FDN reverb, and generation-safe looping `VoiceHandle` live shaping (4-pole zero-libm per-sample parameter smoothing, `PanLaw`/`DistanceLaw`, Cytomic TPT SVF live LPF `set_voice_lpf`, `set_voice_reverb_send`, sample-exact `startOffset`, `0` audio-callback heap allocations, 0-bit cross-ISA 100k-block PCM parity).
- **`ae::vfx`**: 100,000-particle deterministic CPU SIMD simulation + spline ribbon trails + projected decals + Vulkan WBOIT render pass.

---

## Verified Endurance & Benchmark Summary

> Full hardware specs, sample counts (`n`), binary `MiB = bytes / 1,048,576`, and explicit unmeasured boundaries are published in [`docs/UNMEASURED_v0.1.0.md`](docs/UNMEASURED_v0.1.0.md).

- **3-Configuration Clean Matrix (Linux `x86_64`, empty `HOME`)**: `Clang 18.1.3 Release`, `GCC 13.3.0 Release`, and `Clang 18.1.3 ASan+UBSan` — `0` warnings (`-Werror`), **`64/64` CTest PASS** (including all 8 `ae_purity_*` regression suites), `e5_suite` `27/27` & `14/14` PASS across all 3 configurations, and `0`-bit cross-ISA 100k-block live audio PCM parity (`Clang 18 == GCC 13 == AppleClang 21`).
- **100,000-Tick Composite Endurance (3,072 entities, 80,000,000 48 kHz audio samples, 1,811,763 physics contacts)**:
  - **0-bit exact parity** between `Clang 18` and `GCC 13` (`final_state_xxh3 = 0xbd438c0da18c7bf6`, `chain_sha256 = fadd1124...`).
  - **Step latency (`n=100,000`)**: Clang 18 `mean = 0.7922 ms` (`p99 = 1.0265 ms`); GCC 13 `mean = 0.8183 ms` (`p99 = 1.0668 ms`).
  - **Memory leak convergence**: `engine_fixed` OLS slope = `+0.000000 B/tick`; `engine_bytes` 3-point late steady-state OLS = `-0.013040 B/tick`; `RssAnon` slope = `+0.081920 B/tick` (Clang) / `+0.000000 B/tick` (GCC).
- **Offscreen Realtime Vulkan 1.4 Composite (`531,148` DC256 triangles, `5,549` meshlets, `1,024` lights, RTX PRO 6000)**:
  - **1080p (`n=600`)**: `GPU p50 = 0.671 ms` (`p99 = 0.721 ms`), `CPU submit p50 = 1.189 ms` (Clang 18).
  - **1440p (`n=120`)**: `GPU p50 = 1.035 ms` (`p99 = 1.075 ms`), `CPU submit p50 = 1.571 ms` (Clang 18).
- **Apple M4 Max Native Metal (`MTL_DEBUG_LAYER=1`, `n=360` 1080p frames)**:
  - `det_0bit = 1`, `0` Metal validation errors, `GPU p50 = 1.209 ms` (`p95 = 1.667 ms`), `engine_metal = 150.61 MiB`.

---

## Honest Unmeasured Boundaries

Reify enforces zero exaggeration. The following domains are explicitly **not measured** in v0.1.0 (see `docs/UNMEASURED_v0.1.0.md` for full details):
- **Windows x64** native MSVC / D3D12 / Vulkan builds and execution (`_WIN32` ABI header syntax audit only).
- **Mobile (iOS / Android), Steam Deck, and Console** hardware builds.
- **Linux desktop swapchain presentation (WSI / X11 / Wayland)** and physical display optical photon latency (Linux Vulkan was verified strictly via offscreen headless rendering; live desktop WSI was verified on macOS Apple Silicon `CAMetalLayer`).
- **Physical speaker / microphone air-conducted acoustics** (all audio QA is measured on headless 48 kHz deterministic PCM buffers).
- **Human gameplay enjoyment & subjective aesthetics** (diagnostic JSONs emit `"visual_quality": "not_measured"`).
- **Storefront packaging, code signing, and notarization** (permanently outside `engine/`).

---

## Release Assets & Verification

| File | Description |
|---|---|
| `reify-v0.1.0-source.tar.gz` / `reify-v0.1.0-source.tar.zst` | Clean reproducible source archive (`git archive v0.1.0`) |
| `reify-v0.1.0-linux-x86_64-sdk.tar.gz` / `reify-v0.1.0-linux-x86_64-sdk.tar.zst` | Relocatable precompiled Linux `x86_64` SDK (`bin/`, `include/`, `lib/`, `share/`, `docs/`, `schemas/`) |
| `reify-v0.1.0-macos-arm64-sdk.tar.gz` / `reify-v0.1.0-macos-arm64-sdk.tar.zst` | Relocatable precompiled macOS `ARM64` SDK (Apple Silicon Metal T1 + all 15 modules) |
| `SHA256SUMS.txt` | Cryptographic SHA-256 checksums for all release artifacts |
| `PROVENANCE.tsv` | Complete third-party dependency pin and SHA-256 provenance registry |
| `UNMEASURED_v0.1.0.md` | Platform capability matrix and explicit unmeasured boundaries |

Each SDK archive has a single top-level directory named after the archive without its compression and tar suffixes. The installer and Homebrew use the gzip variant. Verify the complete download set before extraction.

```bash
shasum -a 256 -c SHA256SUMS.txt
```

---

## Creator & License

Created by **Moonsun Kim ([@moonsunkim](https://github.com/moonsunkim))** and Reify Contributors. Dual-licensed under **Apache-2.0 OR MIT** (`LICENSE-APACHE`, `LICENSE-MIT`, `COPYRIGHT`). All third-party dependencies are permissively licensed (`0` GPL/LGPL/AGPL/SSPL engine dependencies); see `THIRD_PARTY_NOTICES.md` and `PROVENANCE.tsv`.
