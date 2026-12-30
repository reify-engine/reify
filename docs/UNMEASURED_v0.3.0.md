# Reify 0.3.0 — Measured Evidence, Platform Capability Matrix & Unmeasured Boundaries (`UNMEASURED_v0.3.0`)

`Reify` 0.3.0 enforces a strict engineering invariant: **every measured claim attaches hardware, load, and sample count; every unmeasured domain is explicitly declared "Not measured"; every binary `MiB` figure equals `bytes / 1,048,576` with raw bytes (`B`) alongside; and cross-platform feature gaps and subsystem scope boundaries are disclosed with 0% exaggeration.**

---

## 1. Measured & Verified Scope (Reify 0.3.0)

### 1.1 Linux x86_64 + Offscreen Headless Vulkan 1.4 Reference Host (Tokyo Server)
- **Hardware**: GCP `g4-standard-48` · AMD EPYC 9B45 (48 vCPU, `x86_64`) · NVIDIA RTX PRO 6000 Blackwell Server Edition (`103,079,215,104 B` / `96 GiB` VRAM) · Ubuntu 24.04 · Offscreen Headless Vulkan 1.4 (NVIDIA ICD).
- **3-Configuration Clean Matrix (18 unified modules `core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus`, `REIFY_GLB_SAMPLES_DIR` real GLB samples enabled)**:
  - `Clang 18.1.3 Release`: `74/74` full CTest PASS (`100%`, `0` compiler warnings under `-Werror`).
  - `GCC 13.3.0 Release`: `74/74` full CTest PASS (`100%`, `0` compiler warnings under `-Werror`).
  - `Clang 18.1.3 ASan+UBSan` (`ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:protect_shadow_gap=0`, `UBSAN_OPTIONS=halt_on_error=1`): `74/74` full CTest PASS (`100%`, `0` engine leaks, `0` UB).
  - Embedded vs file JSON Schema `0`-line diff, `0` host/temp path leaks in installed SDK, and byte-identical 2-build SDK install reproducibility (`diff -qr` == `0` bytes).
- **Reify v0.3.0 New Modules, Sidecar Contracts & Subsystems (Measured across Clang 18 Release, GCC 13 Release, Clang 18 ASan+UBSan, and Apple M4 Max AppleClang)**:
  - **Frozen ABI v3 + Sidecar Contracts (`ae_core`)**: `ae/abi_v3.h` unchanged (`0` bytes diff since ABI v3 freeze, layout hash `0x2aef63a7477ad85e`); `ae/cut_desc_v1.h` unchanged; new `ae/rig_pose_v1.h` (`ae_rig_pose_v1_entry`, layout hash `0xad869175ef14be0f`, C23 + C++23 `-Wpadded -Werror` clean) enabling per-instance Dual-Quaternion bone palettes and morph weights for multiple actors sharing a single skinned `mesh_id` across both Linux Vulkan and macOS Metal.
  - **`ae::continuum` (`ae_continuum`)**: Sparse brick-mapped SDF `MatterVolume` with watertight blade/sphere cleave (`nm=0`, `open=0`), checkerboard saddle resolution, fragment assembly, and 5-stage KCL `ElementalField` propagation (`reify continuum`).
  - **`ae::sim::chrono` & `ae::sim::crowd` (`ae_sim`, `reify chrono-crowd`)**:
    - **`ae::sim::chrono` Exact Scope Boundary**: `SymplecticReversibleSystem` achieves exact zero-byte-history time reversal **strictly for conservative modular integer symplectic dynamics in `Z / 2^64 Z`** (velocity-Verlet / kick-drift-kick steps with invertible integer forces). **It does NOT claim zero-byte reversal for arbitrary lossy, branching, dissipative, or irreversible game logic** (which continues to use explicit snapshots/COW Merkle checkpoints via `ae::session` / `ae::sim`).
    - **`ae::sim::crowd`**: Tile-parallel deterministic anti-diagonal Fast-Sweeping Eikonal solver (`|grad T| = C`) with 8-octant surround occupancy and dynamic breach rerouting (`1T == 8T == 16T` 0-bit parity).
  - **`ae::consensus` (`ae_consensus`, `reify consensus`)**: Deterministic `RollbackTimeline` with late-input rollback/resimulation, 64-byte binary `StatelessWitnessVerifier` anchor proofs (`tick`, `state_root`, `rules_digest`, `session_id`, `state_bytes`), and `CutDescV1`-driven `ObserverViewFilter` enforcing 0-bit secret state isolation.
  - **Playable Full-Stack SDK Reference Sample (`examples/v3_playable_3d/`, `ae_v03_playable_example_sdk_test`)**: Pure out-of-tree `AeGameV3` consumer (0 game-specific lines in `engine/modules/`) combining `WASD` continuous movement + smooth stop/diagonal partial release, `Space` jump, `1` dynamic `PhysicsWorld` sphere fire with lifetime `remove_body` cleanup (0 leaks), `R` `MatterVolume` barrier cleave + `EikonalCrowdWorld` pursuer rerouting, dual shared-mesh `rig_pose_v1.h` actors, zero-`libm` live `synth_audio_block`, `cut_desc_v1.h` `SECRET_STATE` isolation, non-overlapping 2D MSDF HUD (`0` `ui_overlap` anomalies), `reify play` relative `--game` path, mid-flight save/resume 0-bit match, `reify fuzz`, `reify inspect` + `reify why-invisible` (`gpu_pixels_observed=true`), and `reify obligations` PASS.

### 1.2 4-Way Cross-ISA & Cross-Compiler 0-Bit Zone A Parity
- **Platforms Verified**: AMD EPYC `x86_64` (`Clang 18.1.3 Release` == `GCC 13.3.0 Release` == `Clang 18.1.3 ASan+UBSan`) == Apple M4 Max `ARM64` (`AppleClang 21.0.0 Release`), compiled with `-ffp-contract=off -fno-fast-math` (and `-mno-fma` on `x86_64`).
- **Deterministic Math Static Lint**: `bash tools/lint_det_math.sh` PASS — `0` `libm` transcendental calls across `237` files.
- **4-Way 0-Bit Verified Suites** (exact measured hashes recorded in Section 1.4 after final sealed run):
  1. `test_core_det`
  2. `ae_v012_platform_audio_test` (100,000 blocks @ 48 kHz live voice DSP PCM)
  3. `ae_v014_anim_kinematics_test`
  4. `ae_v02_viscera_test`
  5. `ae_v02_cut_deadline_obligations_test`
  6. `ae_v02_jit_wavefront_test`
  7. `ae_v02_prove_ledger_test`
  8. `ae_v03_continuum_test`
  9. `ae_v03_chrono_crowd_test`
  10. `ae_v03_consensus_net_test`
  11. `examples/v3_playable_3d` (`reify run --mode bot` -> `reify run --mode replay` state chain, audio chain, and final state hash)

### 1.3 Apple Silicon Native Metal & Full AI-Native Visual CLI (Apple M4 Max)
- **Hardware**: Apple M4 Max (16-core `ARM64`, unified memory) · macOS `26.6.2` · `AppleClang 21.0.0` · Native Metal (`t1_metal.mm`, 3-Ring TBDR Memoryless + live `CAMetalLayer` WSI) + ARM64 `MAP_JIT` NEON (`ae_jit`).
- **v0.3.0 macOS Metal Expansion**: `reify inspect`, `reify why-invisible`, `reify vision-sheet`, and `reify play` now observe live GPU pixels (`gpu_pixels_observed=true`) natively on Apple Silicon Metal with shared-mesh `rig_pose_v1.h` Dual-Quaternion skinning & morph targets, matching Linux Vulkan semantics (`reify.why_missing/1`, `reify.inspect_render/1`).
  - **macOS Metal `reify inspect` Channel Set Disclosure**: Native Apple Silicon Metal `reify inspect` captures and hashes **4 GPU channels** (`rgb_sha256` / `rgba8`, `depth_sha256`, `packed_id_sha256` / `object_id`, and `shadow_sha256` / `shadow_mask`) and exports `inspect_rgb.png` + `inspect_report.json`. The additional 3 Vulkan G-Buffer diagnostic channels (`Normal`, `Contact`, `Overdraw`) and the 2×3 `inspect_6ch_sheet.png` contact sheet are Linux Vulkan only.
  - **macOS `reify scan` Capability Disclosure**: On macOS, `reify scan` runs strictly on the deterministic CPU exploration path (`"asset_binding": "CPU_ONLY_NO_GPU"`); GPU compute-radar scanning (`scan_gpu_radar`) is Linux Vulkan only.
- **Clean Release SDK Build & Independent Consumer Verification**: All 18 unified modules built in Release (`-Werror`, `-j4`), `0` path leaks, empty-`HOME` out-of-tree consumer builds of `core`, `core+jit+anim+continuum+consensus`, `share/reify/examples/macos_metal_minimal`, and `share/reify/examples/v3_playable_3d` (with relative `--game` path and live native Metal windowed `reify play` `rc=0`, `frames_presented > 0`).

### 1.4 Sealed v0.3.0 Measurement Ledger (4-Way 0-Bit Cross-ISA & Cross-Compiler)
- **Linux x86_64 Reference Host (`g4-standard-48`, AMD EPYC 9B45 48 vCPU, NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM, Ubuntu 24.04, 18 modules)**:
  - `Clang 18.1.3 Release`: **`74/74` CTest PASS (`100%`, `117.77 s`)**
  - `GCC 13.3.0 Release`: **`74/74` CTest PASS (`100%`, `118.42 s`)**
  - `Clang 18.1.3 ASan+UBSan`: **`74/74` CTest PASS (`100%`, `282.71 s`, `0` engine leaks, `0` UB)**
- **Apple M4 Max (`ARM64`, macOS `26.6.2`, `AppleClang 21.0.0 Release`, `-j4`, 18 modules)**:
  - All functional, deterministic, Metal rendering, `ae_v03_playable_example_sdk_test` (`24/24`), and `ae_c23_modular_sdk_test` (`0` failures, `0` path leaks) suites PASS; busy-host wall-clock micro-timing thresholds on `ae_c07_cow_merkle_test` (`131 us` vs `40 us`) and `ae_c11_metal_3ring_wsi_test` (`p95 12.74 ms` vs `10.0 ms`, `600/600` WSI frames presented, `0` dropped, `0` NaN/Inf, `0bit_match=1`) are disclosed transparently without relaxing thresholds.
- **4-Way 0-Bit Hash Table (`x86_64 Clang 18 == GCC 13 == ASan+UBSan == Apple M4 Max ARM64`, `19/19` checks, `0` mismatches)**:
  - `test_core_det`: `xxh3_empty=0x2d06800538d394c2`, `sin(1e6)=-0.3499935`
  - `ae_v012_platform_audio_test` (`n=100,000` blocks @ 48 kHz): `sha256_v012_100k=7a70b69f76ddc87cafe488e247153b480fe631d52d427650361e7a7ec943fb73`
  - `ae_v014_anim_kinematics_test`: `COMBINED_SHA256=871e8c0d99b1362f21dee7a1335b122ef861226bd521f9eca53d6cd41fe83222`
  - `ae_v02_viscera_test`: `MASTER_STATE_HASH_64=0x0d1753787fa7f79e`
  - `ae_v02_cut_deadline_obligations_test`: `layout_hash=0x00b785ba8dc37f7a`, `deadline_spec=55d028eb5b1ef1393c821de56c275f27b53c68c0f982d90cdea0c496bde93f50`, `obligations_spec=2086fecf91e75625db8d34ca748eda3b76dc5fd2ae084211c3cf0dc1dde66f17`
  - `ae_v02_jit_wavefront_test`: `MULTIVERSE_8192_STATE_HASH=0x541b18bf45e6fab0`, `MULTIVERSE_8192_SLACK_HASH=0x91ca7f852a49788c`
  - `ae_v02_prove_ledger_test`: `combined_hash_64=0x671cf62349e50632`
  - `ae_v03_continuum_test`: `CONTINUUM_SEAL_HASH=0x1f151823c113c93d` (`MATTER=0x0f5c06eabe48acf5`, `FIELD_CHAIN=0x52360254e8674fe5`)
  - `ae_v03_chrono_crowd_test`: `hash_fwd_8t=0xf360da394af7d5cc`, `hash_rev_8t=0xf7772b458a65a41c`, `state_hash_8t=0xd1051a0c0c1d3d8a`
  - `ae_v03_consensus_net_test`: `combined=4c28f70fee3d3c5eda54b6458b63dcd16b0c04c56b3558bf3c10c2a8a7adf15f`
  - `examples/v3_playable_3d` (`seed=20261230`, `n=120` ticks bot == replay): `bot_state_chain_sha256=1661371ec37979814d0d77d7e8b01d532a9b12c998a16a1f9b4244a8741f3b5e`, `bot_audio_chain_sha256=f23201a24cc2e90a7d2a5a28b2244d9ef95647377ff28df98ada9760a58915cd`, `bot_final_state_hash_64=0x23a38a576e547ca7`

---

## 2. Honest Platform Capability Matrix (0% Exaggeration)

| Capability / Module | Linux x86_64 (Offscreen Headless Vulkan 1.3/1.4) | macOS ARM64 (Native Metal) | Windows x64 |
|---|---|---|---|
| **Zone A Deterministic CPU Core** (`core`, `sim` incl. `chrono`/`crowd`, `ui`, `audio`, `scene`, `anim` incl. `kinematics`/`viscera`, `geo`, `session`, `world`, `verify`, `continuum`, `consensus`) | **Supported & Measured** (Clang 18 / GCC 13 / ASan+UBSan) | **Supported & Measured** (AppleClang 21, 4-Way 0-bit cross-ISA parity) | **Not measured** (`_WIN32` header syntax audit only) |
| **Deterministic Silicon JIT (`ae::jit`, `Reify-IR v1`, `Reify-Wavefront`, `Reify-Slack`)** | **Supported & Measured** (`x86_64` 8-wide AVX2 + `mprotect` W^X, 0-bit == Interpreter) | **Supported & Measured** (`ARM64` 4-wide NEON + `MAP_JIT` W^X, 0-bit == x86_64 & Interpreter) | **Not measured** |
| **CLI Subcommands (`29` total incl. `continuum`, `chrono-crowd`, `consensus`)** | **Supported & Measured** (all 29 commands) | **Supported & Measured** (all 29 commands; Vulkan-only GPU tiers noted below) | **Not measured** |
| **Physics & Navigation** (`physics`: Jolt v5.7.0 + Recast/Detour, dynamic topology rebuild snapshots) | **Supported & Measured** | **Supported & Measured** (0-bit cross-ISA verified on `v3_playable_3d` bot replay) | **Not measured** |
| **GFX `T1` PBR + CSM + Local Shadow Atlas + 8-Bone Skinning + Morphs + `rig_pose_v1.h` + Custom Shaders** | **Supported & Measured** (Offscreen Headless Vulkan 1.4) | **Supported & Measured** (macOS Metal 3-Ring TBDR + Memoryless + live `CAMetalLayer` WSI) | **Not measured** |
| **AI-Native Visual CLI (`inspect`, `why-invisible`, `vision-sheet`, `play --assets`)** | **Supported & Measured** (Offscreen Headless Vulkan 1.4, 6-channel inspect + `inspect_6ch_sheet.png`, `gpu_pixels_observed=true`) | **Supported & Measured** (Native Apple Silicon Metal, 4-channel inspect `rgba8`/`depth`/`object_id`/`shadow_mask` + `inspect_rgb.png`, `gpu_pixels_observed=true`) | **Not measured** |
| **GFX `T2` Mesh-Shader Visibility Buffer, `T3` Hybrid RT, `rt_gfx` RTGI, VFX GPU WBOIT, GPU `sweep` / GPU `scan` / GPU `fork-patch`** | **Supported & Measured** (Offscreen Headless Vulkan 1.4) | **Not Supported** (Linux Vulkan backend only; macOS `scan` runs CPU-only and honestly emits `"asset_binding": "CPU_ONLY_NO_GPU"`; CPU `explore` and `fork-patch --no-gpu` are supported) | **Not measured** |
| **Live Desktop Window WSI Swapchain** | **Not measured** (Headless server GPU only) | **Supported & Measured** (Live `CAMetalLayer` WSI + live windowed `reify play`) | **Not measured** |

Consult `<SDK>/share/reify/SUPPORTED_MODULES.json` or run `reify modules --sdk <SDK>` for the machine-readable capability manifest of any installed SDK prefix.

---

## 3. Unmeasured Boundaries (Honest Public Disclosure)

| Domain | Status | Exact Boundary of What Was Measured vs. Not Measured |
|---|---|---|
| **Arbitrary lossy game-logic zero-byte reversal** | **Not supported / Out of scope** | `ae::sim::chrono` zero-byte reversal applies strictly to conservative modular `Z / 2^64 Z` integer symplectic systems; lossy/dissipative/branching game logic requires explicit snapshots or COW checkpoints. |
| **Physical speaker / microphone air-conducted acoustics** | **Not measured** | Only headless 48 kHz deterministic SPSC ring buffers, stereo `f32` PCM waveforms, LUFS/dBTP/DC metering, FDN/HRTF/IR spectra, and WAV/prewrite correlation are measured. |
| **Unowned external hardware: Windows MSVC / D3D12 / Vulkan / Win32 JIT** | **Not measured** | Only `#if defined(_WIN32)` header isolation checks were run; native Windows builds and execution are **Not measured**. |
| **Unowned external hardware: Mobile (iOS / Android) & Consoles / Steam Deck** | **Not measured** | Zero builds or executions performed on mobile, Steam Deck, or console hardware. |
| **Human player fun, gameplay feel & subjective visual aesthetics** | **Not measured** | All visual diagnostic commands emit `"visual_quality": "not_measured"`; `deadline`/`obligations` perform 0% aesthetic or value scoring. |
| **Store distribution, code-signing, notarization & platform packaging** | **Not measured** | Storefront SDKs, OS signing/notarization, and installer packaging live in external adapters outside `engine/`. |
| **Physical monitor optical latency & Linux desktop WSI swapchain presentation** | **Not measured** | Linux Vulkan was measured strictly via offscreen headless rendering on a server GPU; Linux desktop compositor presentation (X11/Wayland) and optical photon latency are **Not measured**. |
| **Cross-model AI agent productivity A/B studies** | **Not measured** | No controlled cross-model productivity A/B study was conducted. |

---

## 4. Permanently Excluded Domains (Pure Core Invariants)

- **Zero human-facing editors, debug windows, consoles, or approval wizards** inside `engine/`.
- **Zero genre-specific rules, test-input special cases, or semantic value scorers** inside `engine/`.
- **Zero third-party GPL/LGPL/AGPL, Unity, Unreal, Blender, Sonniss, or Steam contamination** inside `engine/` (audited in `PROVENANCE.tsv` and `engine/PROVENANCE.tsv`).
