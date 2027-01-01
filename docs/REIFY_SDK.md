# Reify v0.3.2 Official AI-Only Precompiled SDK & Engine Contract (ABI v3 Frozen)

> **AI-Only Zero-Source-Edit Guarantee**: External AI agents and automation pipelines build, play, record, replay, diff, fuzz, inspect, and gate games strictly through the **relocatable precompiled SDK** (`<SDK_PREFIX>/include/`, `<SDK_PREFIX>/lib/`, Linux `<SDK_PREFIX>/share/reify/shaders/`, `<SDK_PREFIX>/bin/reify`), **frozen C23/C++23 zero-padding ABIs** (`ae/abi_v3.h`, `ae/scene/scene_abi.h`), **JSON Schemas** (`reify schema`), and **component-isolated selective CMake linking** (`find_package(Reify CONFIG REQUIRED COMPONENTS core sim ui audio)` — requesting only `core` or `core sim geo session` performs zero unrelated probes for Vulkan, Shaderc, PNG, OpenSSL, SDL3, or Jolt, and pure C23 projects can link `Reify::ae_core` / `Reify::core`). **You never need engine source files.**
> **SDK Universality**: Installed SDKs do **not** bundle language-specific font files (`NanumGothic.ttf` is strictly a repository test-only fixture and is excluded from distributed SDK installs). Core UI keeps only its embedded zero-file ASCII fallback, while games supply any UTF-8 `.ttf` font via `scene_manifest.json` (`font.path`), `--font`, or `$REIFY_FONT_PATH`. Legacy/internal transition headers (`combat_feel.hpp`, `legacy_rules_abi.h`, `rules_v2_adapter.hpp`) are excluded from the public SDK install surface.

---

## 1. Relocatable Precompiled SDK Layout

A distributed Reify SDK directory (`<SDK_PREFIX>`, e.g., `reify-r5-sdk-public`) is 100% self-contained and relocatable (`0` embedded host paths):

```text
<SDK_PREFIX>/
├── REIFY_SDK_VERSION.json    # Authoritative SDK provenance (`git_commit`, `git_commit_full`, ABI layout hashes, compiler, active modules)
├── bin/
│   ├── reify                 # Official CLI (29 commands: 12 built-in + 17 registered incl. `continuum`, `chrono-crowd`, `consensus`, `deadline`, `obligations`, `multiverse`, `prove`, `query-causal`)
│   ├── ae                    # Backward-compatible CLI alias
│   └── ae_plugin_worker      # Isolated sandbox child worker used by `reify run/fuzz/gate` (supports `--version`)
├── include/
│   └── ae/
│       ├── abi_v3.h          # Frozen ABI v3 contract (`0x2aef63a7477ad85e`, 0 implicit padding)
│       ├── abi_v2.h          # Rational clock, coordinate contract, entity/HUD/contact structs + HUD color conversion helpers
│       ├── cut_desc_v1.h     # Independent zero-padding relational state & channel boundary descriptor (`ae_cut_v1_entry`, 0 changes to `abi_v3.h`)
│       ├── rig_pose_v1.h     # Independent zero-padding per-instance DQ skin pose & morph weight sidecar (`ae_rig_pose_v1_entry`, `0xad869175ef14be0f`, 0 changes to `abi_v3.h`)
│       ├── core/             # `det_math.hpp` (0 libm), `hash.hpp` (`xxh3_64`), `save_format.hpp` (`LSS2`), `diagnostics.hpp` (`reify.diagnostics/1`), `types.hpp`
│       ├── platform/         # `window.hpp` (SDL3 window/IME/input, ZERO SDL_GPU), `action_map.hpp`, `ui_bridge.hpp`
│       ├── session/          # `session.hpp` (`SessionV3`, `StepperV3`, `TapeV3`, `replayTapeV3`, `recoverV3`, `proveBranchCausality`)
│       ├── audio/            # `mixer.hpp`, `dsp_sfx.hpp`, `proc_music.hpp`, `acoustics.hpp`, `room_acoustics.hpp`, `audio_qa.hpp`, `device.hpp` (`AudioRingBuffer`, `TickAudioPipeline`, `FakeSound`, `systemSound`, `Speaker`)
│       ├── ui/               # `font_atlas.hpp` (embedded zero-file ASCII fallback + UTF-8 TrueType MSDF/SDF), `layout.hpp`, `draw_cmd.hpp`, `det_util.hpp`, `input_ui.hpp`, `frame_bridge.hpp`, `utf8.hpp`
│       ├── gfx/              # `t1_types.hpp` (`QualityTier` T1/T2/T3), `t1_rhi.hpp`, `t1_renderer.hpp`, `inspect_causal.hpp` (`InspectCapture`, `CausalReverseQuery`), `rhi.hpp`, `scene.hpp`
│       ├── shade/            # `hot_reload.hpp` (PIMPL-decoupled GLSL->SPIR-V hot-reload & `DeferredPipelineQueue`; compiles cleanly without `shaderc` headers)
│       ├── geo/              # SDF, glTF 2.0/GLB PBR importer (`gltf_importer.hpp`), `png_loader.hpp` (`loadPngRgba8`), `ktx2_loader.hpp`, `gltf_anim_player.hpp`, `content_asset_cache.hpp` (multiprocess atomic), rigging, mesh export
│       ├── anim/             # 32/64-bone DQS, inertialization, Foot-Lock IK, XPBD cloth, `kinematics.hpp` (retarget, asymmetric swing-twist, 6-DOF 2-bone IK, phase sockets), `viscera.hpp` (subframe integrator, transition windows, hitstop, 6-DOF inertial impulse, active ragdoll impedance)
│       ├── scene/            # `scene_abi.h` (`0xdd55abc5503b9d68`), `ground_field.hpp`, `skinned_actor.hpp`, `frame_packet.hpp`, `renderer_bridge.hpp`
│       ├── sim/              # Snapshot serialization, `parallel_worlds.hpp`, `v3_branch_pool.hpp` (`V3SnapshotBlob`), `chrono.hpp` (reversible integer symplectic subsystem), `eikonal_crowd.hpp` (tile-parallel Eikonal surround crowd)
│       ├── physics/          # Deterministic Jolt (with atomic dynamic topology rebuild on snapshot restore) + Recast/Detour wrapper
│       ├── world/            # Procedural worldgen, `.aepak`, streaming
│       ├── vfx/              # Deterministic 100k SIMD particles, Catmull-Rom ribbons, Reversed-Z decals, WBOIT translucency
│       ├── jit/              # `jit.hpp`, `reify_ir.hpp`, `kernel_builder.hpp`, `compiler.hpp`, `jit_slab.hpp`, `interpreter.hpp`, `emit_x86_64.hpp`, `emit_arm64.hpp` (Reify-IR v1 + Wavefront AVX2/NEON + Slack)
│       ├── continuum/        # `continuum.hpp`, `brick_grid.hpp` (Morton 8×8×8 sparse brick grid), `matter_cleave.hpp` (surgical watertight SDF cleave), `elemental_field.hpp` (scriptless KCL multiphysics field)
│       ├── consensus/        # `consensus.hpp`, `sha256.hpp` (FIPS 180-4 HW/scalar), `sparse_merkle.hpp`, `stateless_arbiter.hpp` (Merkle-Witness), `rollback_timeline.hpp` (rollback netcode & CutDescV1 observer filter)
│       └── verify/           # Verification library headers (includes `diff`, V3 parallel fuzzer + `ddmin`, `save_migrate` gate, `deadline_analyzer.hpp`, `obligations_verifier.hpp`, `affine_prover.hpp`, `spacetime_ledger.hpp`)
├── lib/
│   ├── libae_*.a             # Precompiled static module archives (18 unified modules incl. `libae_jit.a`, `libae_continuum.a`, `libae_consensus.a`, zero-bloat selective linking)
│   ├── reify_third_party/    # Precompiled pinned third-party static libs (SDL3-static, Jolt, Recast, ae_meshopt, fastgltf, ...)
│   └── cmake/Reify/
│       ├── ReifyConfig.cmake # Relocatable component-isolated `find_package(Reify CONFIG REQUIRED COMPONENTS ...)` entry point (`AE_SHADER_SPV_DIR`; zero bundled fonts — built-in ASCII SDF default, explicit `--font` / `REIFY_FONT_PATH` / manifest `font.path` for project fonts)
│       ├── ReifyTargets.cmake
│       └── ae_factory.cmake  # `reify_game(...)`, `reify_game_plugin(...)`, `ae_apply_det_flags(...)`
├── docs/
│   ├── REIFY_SDK.md          # Authoritative AI-only SDK reference
│   ├── CHANGELOG.md          # Version release notes (`v0.3.2`)
│   ├── UNMEASURED.md         # Measured guarantees vs. unmeasured boundaries (tracks current `main`; may diverge after post-release changes)
│   ├── UNMEASURED_v0.3.2.md  # Frozen `v0.3.2` release disclosure snapshot
│   ├── SUPPORTED_MODULES.md  # Auto-generated platform module & external system dependency matrix
│   ├── SUPPORTED_MODULES.json
│   └── schemas/              # All Draft 2020-12 `.schema.json` files + `abi.layout.json`
├── schemas/                  # Canonical top-level mirror of all `.schema.json` files
└── share/reify/
    ├── SUPPORTED_MODULES.json # Auto-generated installed module & backend manifest
    ├── examples/
    │   ├── macos_metal_minimal/ # Self-contained macOS Metal + SDL3 Window + FontAtlas + RealtimeMixer example
    │   └── v3_playable_3d/      # Pure SDK-consumer playable 3D AeGameV3 reference game (physics, continuum cleave, Eikonal crowd, dual rigged actors, live PCM audio, CutDescV1)
    └── shaders/              # Linux Vulkan SDKs only (macOS Apple Silicon SDKs compile embedded MSL directly in `libae_gfx.a`)
        └── gfx/
            ├── src/          # GLSL sources (T1/T2/T3 + local shadow atlas + `*_inspect` channels + shared `t1_common.glsl`)
            └── spv/          # Precompiled SPIR-V shaders (T1 baseline, local shadow atlas, T2 VisBuf/Hi-Z, T3 Hybrid RT, 6-channel inspect)
```

> **Relocatable Assets (`0` Host Path Leaks)**:
> - **Linux Vulkan SDKs**: Linking `Reify::ae_gfx` automatically sets `AE_SHADER_SPV_DIR` and `AE_SHADER_SRC_DIR` relative to the relocated SDK prefix (`<SDK_PREFIX>/share/reify/shaders/gfx/{spv,src}`); `reify inspect` also resolves `../share/reify/shaders/gfx/spv` relative to the running executable.
> - **macOS Apple Silicon SDKs**: `T1MetalRenderer` compiles its embedded Metal Shading Language (MSL) pipelines directly inside `libae_gfx.a`, so macOS SDK installs intentionally do not ship a `share/reify/shaders/` directory.
> - **Fonts (Strict SDK Universality)**: Distributed SDKs intentionally do **not** ship `share/reify/fonts/NanumGothic.ttf` (`NanumGothic.ttf` is a repository test-only fixture). `ae::ui::FontAtlas` provides an embedded zero-file ASCII fallback, and games supply any desired UTF-8 `.ttf` font via `scene_manifest.json` (`font.path`), `--font <path.ttf>`, or `$REIFY_FONT_PATH`.

---

## 2. Selective-Link Module Registry (13 Canonical + 6 Optional; 18 Unified SDK Modules + standalone `rt_gfx`)

External games link **only** the modules they declare (`-ffunction-sections -fdata-sections` + `-Wl,--gc-sections` / `-Wl,-dead_strip`). Unrequested modules emit **0** symbols into the output binary.

| Module Name | Imported CMake Target | Direct Deps | Compile Defines | Responsibility |
|---|---|---|---|---|
| `core` | `Reify::ae_core` | *(none)* | `AE_HAS_CORE=1`, `AE_ABI_V2=1`, `AE_ABI_V3=1` | Bit-exact `ae::core::det_math` (0 `libm`), `ae::core::xxh3_64`, frozen `ae/abi_v3.h`, `ae/abi_v2.h`, `ae/cut_desc_v1.h`, `LSS2` versioned save/migrate (`save_format.hpp`), structured `reify.diagnostics/1` (`diagnostics.hpp`) |
| `sim` | `Reify::ae_sim` | `core` | `AE_HAS_SIM=1` | Deterministic snapshot serialization, parallel multi-world stepper (`1T == 8T`), `V3SnapshotBlob` / `v3_branch_pool.hpp` |
| `physics` | `Reify::ae_physics` | `core` | `AE_HAS_PHYSICS=1` | Deterministic Jolt rigid-body/mesh/convex/heightfield/raycast & Recast/Detour navmesh (Zone B cross-ISA verified) |
| `gfx` | `Reify::ae_gfx` *(alias `ae_e2_core`)* | `core` | `AE_HAS_GFX=1`, `AE_SHADER_SPV_DIR=...` | Unified **T1 / T2 / T3** Vulkan renderer (`T1VulkanDevice`, `T1Renderer`, `QualityTier`, 8-bone GPU DQS + 64 morph targets, 3-Cascade CSM+SSCS, T2 Meshlet+Hi-Z VisBuf, T3 Hybrid RT), macOS Metal-T1 3-Ring TBDR, 6-channel `InspectCapture`, `CausalReverseQuery` (`reify.inspect_pixel/1`) |
| `geo` | `Reify::ae_geo` | `core` | `AE_HAS_GEO=1`, `AE_HAS_FASTGLTF=1` | SDF graph, dual contouring, manifold retopo, glTF 2.0/GLB PBR importer, `Ktx2Loader` (KTX2/BC7/Zstd), `GltfAnimPlayer` (TRS + deterministic pose sampling), `ContentAssetCache` (SHA-256 content-addressed cache), rigging, GLB export |
| `anim` | `Reify::ae_anim` *(alias `ae_geo_anim`)* | `core`, `geo` | `AE_HAS_ANIM=1` | 32/64-bone DQS (`AE-RIG-26+6`), C2 quintic inertialization, Foot-Lock IK, XPBD cloth, `kinematics.hpp` (proportional retargeting, asymmetric swing-twist, 6-DOF 2-bone IK, phase sockets), `viscera.hpp` (subframe input, transition windows, momentum-conserving hitstop, 6-DOF inertial impulse, active ragdoll impedance) |
| `scene` | `Reify::ae_scene` | `core`, `geo`, `anim` | `AE_HAS_SCENE=1` | Multi-layer `GroundField::query_surface`, `AeSupportContact`, `SkinnedActorInstance`, `SceneFramePacket` (`0xdd55abc5503b9d68`, 0 Vulkan deps, 0 `libm`) |
| `audio` | `Reify::ae_audio` | `core` | `AE_HAS_AUDIO=1` | Pure CPU deterministic 48 kHz / 128-sample DSP SFX, procedural music, `RealtimeMixer` (144-frame lookahead limiter), LUFS/dBTP QA (0 `libm`) |
| `audio_device` *(optional)* | `Reify::ae_audio_device` | `core`, `audio` | `AE_HAS_AUDIO_DEVICE=1` | Lock-free SPSC `AudioRingBuffer`, `TickAudioPipeline` (6-6-6-7 tick cadence + 1:1 `cause_event_id`), `FakeSound`, `systemSound()`, hotplug `Speaker` |
| `world` | `Reify::ae_world` | `core` | `AE_HAS_WORLD=1` | Procedural world generation, `.aepak` container, streaming loader, spatial director |
| `verify` | `Reify::ae_verify` | `core` | `AE_HAS_VERIFY=1`, `AE_HAS_LIBPNG=1`, `AE_HAS_FASTGLTF=1` | Verification library (`reify` CLI 29 commands, `ae`, `ae_plugin_worker`, `diff`, V3 parallel fuzzer + `ddmin`, `save_migrate` gate, `deadline_analyzer`, `obligations_verifier`, `affine_prover`, `spacetime_ledger`, `continuum`, `chrono-crowd`, `consensus`) |
| `ui` | `Reify::ae_ui` | `core` | `AE_HAS_UI=1` | Deterministic pure-C++23 TrueType UTF-8 MSDF/SDF `FontAtlas` (embedded zero-file ASCII fallback; games supply any UTF-8 `.ttf`), `UiTree` layout, `AeUiDrawList`, `UiInputState`/`ImeTextBuffer`, `UiFrameRecorderBridge` (0 SDL3 deps, 0 `libm`) |
| `platform` | `Reify::ae_platform` | `core` | `AE_HAS_PLATFORM=1` | SDL3 OS `Window`, physical input, UTF-8 Korean IME (`imeActive` guard), focus-lost release, Vulkan surface / Metal layer extraction (ZERO `SDL_GPUDevice`), `AeActionMap`, `dispatchHappenToUi` |
| `session` | `Reify::ae_session` | `core` | `AE_HAS_SESSION=1` | ABI v3 `PluginV3`, `StepperV3`, `SessionV3`, 1 MiB mmap WAL (`Tail`), atomic `SaveV3`, `TapeV3`, `replayTapeV3`, `recoverV3`, `proveBranchCausality` |
| `vfx` *(optional)* | `Reify::ae_vfx` | `core` | `AE_HAS_VFX=1` | Deterministic 100k SIMD CPU particles (`SIMD == Scalar` 0-bit), Catmull-Rom ribbons, Reversed-Z decals, Linux Vulkan WBOIT render pass, `why_invisible_vfx` |
| `jit` *(optional)* | `Reify::ae_jit` | `core` | `AE_HAS_JIT=1` | Pure C++23 deterministic silicon compiler (0 external compiler deps): `Reify-IR v1` SSA verifier, `KernelBuilder`, `Reify-Wavefront` SIMD (`x86_64` 8-wide AVX2 / `ARM64` 4-wide NEON + `MAP_JIT` W^X), `Reify-Slack` budget, 0-bit Interpreter == Native parity |
| `continuum` *(optional)* | `Reify::ae_continuum` | `core` | `AE_HAS_CONTINUUM=1` | Morton `8×8×8` sparse brick grid (`brick_grid.hpp`), watertight surgical SDF matter cleave (`matter_cleave.hpp`), scriptless KCL multiphysics elemental field (`elemental_field.hpp`) |
| `consensus` *(optional)* | `Reify::ae_consensus` | `core` | `AE_HAS_CONSENSUS=1` | FIPS 180-4 SHA-256 (`sha256.hpp`), depth-16 sparse Merkle tree (`sparse_merkle.hpp`), stateless Merkle-Witness transition arbiter (`stateless_arbiter.hpp`), deterministic rollback timeline & `CutDescV1` observer filter (`rollback_timeline.hpp`) |
| `rt_gfx` *(optional)* | `Reify::ae_rt_gfx` | *(standalone)* | `AE_RT_GFX_SHADER_DIR=...` | Optional standalone Vulkan 1.4 ray-traced GI static library (Linux Vulkan only) |

### 2.1 Module Maturity & Scope Tiering

To keep architectural boundaries transparent, Reify v0.3.2 explicitly separates **Core Production Modules** (hardened for full game loops and end-to-end verification) from **Standalone / Experimental Primitives** (scoped deterministic algorithms and offline/research tools):

| Tier | Modules / Subsystems | Scope & Operational Limits |
|---|---|---|
| **Core Production Modules** | `core`, `sim` (snapshots & `V3SnapshotBlob`), `physics` (`PhysicsWorld` / `NavWorld`), `gfx` (`T1`/`T2`/`T3` Vulkan + Apple Silicon Metal `T1`, `65,536` GPU instance cap), `geo`, `anim` (`DQS`, `kinematics`), `scene`, `audio` (`RealtimeMixer`, `acoustics`), `audio_device`, `world`, `ui`, `platform`, `session`, `vfx`, `verify` (`run`, `play`, `diff`, `fuzz`, `selfplay`, `inspect`, `why-silent`, `why-ignored`, `why-invisible`, `vision-sheet`, `fork-patch`, `gate`, `build`, `schema`) | Production ABI v3 game runtime, deterministic recording/replay, cross-ISA Zone A/B parity, GPU rendering (`T1` on both Linux Vulkan & macOS Metal; `T2`/`T3`/GPU WBOIT/GPU scan on Linux Vulkan), and fail-closed verification gates. |
| **Standalone / Experimental Primitives** | `jit` (`Reify-IR v1` / Wavefront), `sim::chrono` (`SymplecticReversibleSystem`), `sim::crowd` (`EikonalCrowdWorld`), `continuum` (`MatterVolume`, `ElementalField`), `anim::viscera`, `consensus` (`SparseMerkleTree`, `StatelessWitnessVerifier`, `RollbackTimeline`), `verify` (`deadline`, `obligations`, `prove`, `query-causal`, `multiverse`, `continuum`, `chrono-crowd`, `consensus`) | Self-contained deterministic building blocks with explicit mathematical scope boundaries:<br>• `jit`: bounded SSA numerical kernels (`64 MiB` max state, AVX2/NEON + Interpreter 0-bit parity).<br>• `sim::chrono`: 0-byte history reversal applies **only** to conservative modular `Z / 2^64 Z` integer symplectic dynamics (`TimeDilationBubble` records boundary crossings); general game state requires `LSS2` snapshots.<br>• `sim::crowd`: CPU tile-parallel Eikonal steering/crowd solver (distinct from the `65,536`-instance GPU draw ceiling in `ae::gfx`).<br>• `continuum`: sparse `8×8×8` brick SDF cleavage & finite-volume KCL fields with explicit brick-capacity & CFL guards.<br>• `consensus`: transport-agnostic deterministic state/witness/rollback library (no UDP/socket/encryption transport layer included).<br>• `prove` / `query-causal` / `deadline` / `obligations`: standalone formal/causal analyzers (unverified CLI WCET overrides report `feasible_unverified_wcet`, never `feasible_guaranteed`). |

---

## 3. Out-of-Tree CMake Usage (`reify_game_plugin` & `reify_game`)

`reify new-game` generates a clean out-of-tree `CMakeLists.txt` that uses **only** component-isolated `find_package(Reify CONFIG REQUIRED COMPONENTS ...)` (zero `REIFY_ENGINE_ROOT` or source-tree fallback branches).

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_game LANGUAGES C CXX)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Component-isolated discovery: requesting only `core` (or `core sim geo session`) performs
# ZERO external package probes for Vulkan, Shaderc, PNG, OpenSSL, SDL3, or Jolt!
# Pure C23 projects (`project(my_c_app LANGUAGES C)`) can also link `Reify::ae_core` / `Reify::core`.
find_package(Reify CONFIG REQUIRED COMPONENTS core sim ui audio)

# 1. Shared ABI v3 plugin -> build/bin/libmy_game.so
#    Keep MODULES minimal for zero bloat (e.g. `core` or `core sim ui audio`).
reify_game_plugin(
  NAME my_game
  MODULES core sim ui audio
  SOURCES src/game_v3.cpp
)

# 2. Optional standalone playable executable -> build/bin/my_game_app
reify_game(
  NAME my_game_app
  MODULES core sim platform session audio audio_device ui gfx
  SOURCES src/main.cpp
)

# 3. Single-Source Monolithic Static Binary -> build/bin/my_game_mono
#    Zero game source edits, zero dlopen/PLT/GOT tax, 0-bit identical to `libmy_game.so`!
reify_game_monolithic(
  NAME my_game_mono
  MODULES core sim
  GAME_SOURCES src/game_v3.cpp
  HOST_SOURCES src/mono_runner.cpp
)
```

---

## 4. `reify` CLI Command Reference

Official binary: `<SDK_PREFIX>/bin/reify`. Every subcommand emits machine-readable JSON on `stdout`.

### Exit Code Contract
- **`0` (PASS)**: Command succeeded. For `reify gate`, all enabled capability gates passed, `promotion_authorized: true`, `"visual_quality": "not_measured"`, and `receipt.sha256` was atomically written (`receipt_written: true`).
- **`1` (REJECT / BUILD FAILURE)**: Policy violation, capability gate failure, telemetry forgery, degenerate frame, ref pin mismatch, unverified render source, diff divergence with `--fail-on-diff`, or `reify build` compile/link failure (`0` receipts).
- **`2` (ERROR / TAMPER)**: Missing/tampered artifact, non-fresh `--out` dir, `--policy-sha` mismatch, ABI mismatch, sandbox crash/timeout, or invalid CLI flags (including removed `--mode live`).

### Subcommands (Exact Flags & Outputs)

| Command | Key Flags | Purpose & Output |
|---|---|---|
| `reify --version` | *(none)* | Prints `Reify 0.3.2`, embedded `git_commit` (12-char) & `git_commit_full` (40-char) matching `ae_plugin_worker --version` and `<SDK>/REIFY_SDK_VERSION.json`, ABI v3 (`0x2aef63a7477ad85e`), scene ABI (`0xdd55abc5503b9d68`), `implicit_padding_bytes: 0`. |
| `reify abi` | *(none)* | Live ABI introspection JSON (`abi_version: 3`, `abi_v3_layout_hash`, `scene_abi_layout_hash`, all struct `sizeof`/`alignof`/`offsets`). |
| `reify --list-commands` | *(none)* | Lists all built-in and `CliCommandRegistry`-registered subcommands as structured JSON (`reify.cli_commands/1`). |
| `reify schema` | `[--out <dir>]` / `--validate <file.json> --schema <name>` | Dumps all JSON Schemas (Draft 2020-12: `game.spec`, `policy`, `bundle`, `gate.verdict`, `abi.layout`, `modules`, `scene_manifest`) OR validates a JSON document against the single entry-point schema validator (`exit 0` on pass, `exit 1` with `SCHEMA_VIOLATION` / `issues` on failure). |
| `reify new-game` | `--name <id> --out <dir> [--modules 'core;sim;ui;audio']` | Scaffolds minimal ABI v3 project (`CMakeLists.txt` with pure component-isolated `find_package(Reify CONFIG REQUIRED COMPONENTS core sim ui audio)` — zero unrelated package probes, `src/game_v3.cpp`, honest `policy.json`, `game.spec.json`, `verify.py`). Generated `game.spec.json` and `policy.json` pass `reify schema --validate` with 0 edits and 0 violations; first run passes `reify build` + `verify.py`. |
| `reify modules` | `[--sdk <prefix>]` | Registered via `CliCommandRegistry`. Emits module registry, dependency DAG, platform/backend info, and installed SDK capabilities strictly conforming to `modules.schema.json`. |
| `reify build` | `--project <dir> [--sdk <prefix>] [--build-dir <dir>] [--config Release] [--jobs 4] [--cflags <f>] [--cxxflags <f>] [--ldflags <f>] [--c-compiler <cc>] [--cxx-compiler <cxx>] [--force]` | Accurate content-fingerprinted incremental CMake+Ninja build against the precompiled SDK (`v2` fingerprint hashes plugin sources, transitive local `#include` headers, SDK `ae/abi_v3.h` & referenced engine public headers, compiler version & compile/link flags, and linked engine `.a` libraries). Emits `reify-build/v1` JSON with `cache_hit`, `recompiled_count`, `rebuild_reason`, and `fingerprint`. |
| `reify play` | `--game <lib.so> [--record <tape.aei3>] [--replay <tape.aei3>] [--resume-save <save.lss2>] [--save-out <save.lss2>] [--assets <manifest.json>] [--tier T1\|T2\|T3] [--ticks <n>] [--seed <u64>] [--speed <num/den>] [--config <file>] [--data-pack <file>] [--out <wal_dir>] [--width 1280] [--height 720] [--late-ms 8] [--headless-window] [--quiet-window] [--audio-backend auto\|headless\|system\|none] [--no-gpu] [--validate] [--inject-key '<tick>:<key>[:<action>]']... [--inject-mouse '<tick>:<x>,<y>,<button>[,down\|up\|click\|move]']... [--inject-cmd '<tick>:<action>[:<hex_or_int_payload>]']...` | Real-time playable runtime (`SessionV3` generation-tagged read-only committed snapshot pairs + SDL3 `Window` + unified `AeActionMap` + per-frame `T1Renderer`/`UiFrameRecorderBridge` + `TickAudioPipeline`). Supports `--audio-backend headless` (deterministic headless ring with zero hardware audio probe) and `--quiet-window` (non-intrusive background OS window without stealing desktop focus). Always distinguishes **`"mode": "realtime"`** (OS window), **`"mode": "headless_realtime"`** (`--headless-window`), **`"mode": "replay"`** (`--replay`), and **`"mode": "save_wal_replay"`** (`--resume-save <save.lss2> --replay <wal.aei3>`, atomic `LSS2` restore + `.aei3` WAL tail canonical replay with 0-bit parity against continuous runs and 0-byte mutation on corrupt/foreign saves or WALs). Reports honest per-frame & device telemetry: `frames_rendered`, `frames_presented` (`0` when offscreen headless), `audio_backend` (`"system_speaker"` \| `"headless_ring"` \| `"none"`), `audio_frames_queued`, `audio_frames_consumed`, `quiet_window`, `asset_binding` (`"MANIFEST_VERIFIED"` \| `"FALLBACK_UNIT_CUBE"` \| `"UI_ONLY"`), `paused`, `advanced_ticks`, and `final_frame_sha256`. `--headless-window --speed 0/1` without resume exits deterministically (`rc 0`, `paused: true`, `advanced_ticks: 0`). Plugin `create_v3()` failures immediately print structured error JSON + `stderr` diagnostics and exit non-zero. |
| `reify run` | `--game <lib.so> --mode bot\|replay\|pipe --seed <u64> --ticks <n> [--config <f>] [--data-pack <f>] [--speed <num/den>] [--sandbox] [--record <.aei3>] [--input <.aei3>] [--render-tick <t>] [--write-wav <.wav>] [--write-prewrite <.f32>] [--out <dir>]` | Headless deterministic 60 Hz execution (`--mode live` rejected with exit `2`). `--mode replay` enforces fail-closed `CONFIG_HASH_MISMATCH` / `DATAPACK_HASH_MISMATCH` (`rc 2`) against `.aei3` header hashes. `--speed 0/1` pauses simulation honestly (`paused: true`, `ticks_advanced: 0`, `ticks: 0`). Emits `input_source`, `visual_quality: "not_measured"`, `state_chain_sha256`, `hud_chain_sha256`, `contact_chain_sha256`, `audio_chain_sha256`, HUD WCAG/overlap stats. |
| `reify diff` | `(--before <lib_a.so> --after <lib_b.so> \| --game <lib.so>) [--snapshot <save.lss2\|blob.v3snap>] [--window <n>] [--tape <.aei3> \| --tape-a <a.aei3> --tape-b <b.aei3>] [--ticks <n>] [--seed <u64>] [--speed <num/den>] [--config <f>] [--data-pack <f>] [--before-frame <.png\|.aeraw>] [--after-frame <.png\|.aeraw>] [--render-tick <t>] [--out <diff.json>] [--fail-on-diff]` | Causal binary diff between two plugin builds OR between two input tapes (`--game` + `--tape-a`/`--tape-b`), optionally forked in 2-thread parallel from a mid-tick `LSS2`/`V3SnapshotBlob` snapshot (`--snapshot` + `--window`). Reports `first_divergent_tick`, `first_divergent_entity_id`, `first_divergent_pcm_sample`, and detailed `draw_diff` (`first_diff_instance_idx`, `diff_fields`, `camera_changed`, `light_diff_idx`, `ui_diff_idx`). |
| `reify fork-patch` | `--snapshot <save.lss2\|blob.v3snap> (--before <lib_before.so> --after <lib_after.so> \| --before <lib_before.so> --patch-cpp <patched.cpp> \| --game <lib.so> --patch-shader <[slot=]file.glsl>) [--tape <f.aei3>] [--assets <manifest.json>] [--window 60] [--render-tick <t>] [--config <f>] [--data-pack <f>] [--width 1024] [--height 512] [--no-gpu] [--no-cache] [--validate] [--out <dir>]` | Registered via `CliCommandRegistry` (`--help` supported). Live mid-tick parallel fork surgical diff & 2×2 `2048×1024` `fork_diff_sheet.png` generator (`[TL]` BEFORE, `[TR]` AFTER, `[BL]` AMPLIFIED `\|ΔRGB\|×4` + red BBox, `[BR]` STRUCTURAL DIFF `ΔObjectID`=RED / `ΔDepth>5mm`=YELLOW / `ΔRGB-only`=CYAN). Emits `reify.fork_patch/1` JSON (`"visual_quality": "not_measured"`, `"asset_binding": "MANIFEST_VERIFIED" \| "FALLBACK_UNIT_CUBE" \| "NONE"`, validated by `fork_patch.schema.json`) with exact `draw_diff`, `pixel_diff_bbox`, `mae_rgb8`, `changed_object_id_pixels`, `changed_depth_pixels`, and stage `timing_ms`. |
| `reify fuzz` | `--game <lib.so> --ticks <n> [--seed <u64>] [--config <f>] [--data-pack <f>] [--threads <k>] [--max-ticks-per-run <n>] [--sandbox\|--in-process] [--require-l3] [--no-shrink] [--golden <f>] [--out <dir>]` | L1-L4 invariant fuzzer + snapshot round-trip checker + L3 coverage matrix + `ddmin` counterexample shrinker (`minimal_counterexample.aei3`, with `minimal_tape_sha256 == sha256(file)`). `--threads <k>` (including `--threads 1`) uses a unified JSON schema (`aggregate_hash == aggregate_sha256`, `aggregate_xxh3_64`) with 0-bit `1T == 2T == 8T` parity. |
| `reify selfplay` | `--game <lib.so> --seed <u64> --games <n> [--max-ticks <t>] [--config <f>] [--data-pack <f>]` | Multi-seed bot self-play separating `exec_state` from game-defined `outcome_id` counts/names. |
| `reify inspect` | **Live 6-Channel GPU + Causal Reverse Query**: `--game <lib.so> [--assets <manifest.json>] [--max-instances <n>] [--tier T1\|T2\|T3] [--tick <n>] [--seed <u64>] [--tape <.aei3>] [--config <f>] [--data-pack <f>] [--width 1280] [--height 720] [--pixel <x,y>]... [--out <dir>] [--shader-dir <dir>] [--font <.ttf>] [--validate] [--no-gpu]`<br>**Zero-Button AI Vision Sheets (`reify.vision_sheet/1`)**: `--game <lib.so> --sheet turntable\|motion-strip [--assets <manifest.json>] [--entity <id>] [--tick <n>] [--ticks <t0..t1>] [--samples 8] [--clip <name>] [--phase <0..1>] [--out <dir>] [--validate]`<br>**Audio / Input Reverse Causal Query**: `--game <lib.so> [--tape <.aei3>] (--why-silent <tick\|tick:cause_id\|cause:id\|cue:id> \| --why-ignored <tick\|tick:cmd_id\|tick:key>) [opts]`<br>**Offline Artifact Inspect**: `[--frame <.aeraw\|.png>] [--ref-frame <.aeraw\|.png>] [--wav <.wav>] [--prewrite-f32 <.f32>] [--mesh <.aemesh\|.glb\|.gltf>]` | Renders real Vulkan frame with `enable_inspect=true` and `strict_submission=true`, dumps 6 inspect channels, emits `submission_ledger`, and answers `--pixel x,y` with honest per-draw `reify.inspect_pixel/1`. Passing `--sheet turntable` generates a `2048×1024` 8-tile (`4×2`) auto-AABB-framed turntable sheet (4 PBR perspective views, 3 true Reversed-Z orthographic views with 0.000 foreshortening, and 1 Silhouette\|Clay split view) in a single Vulkan command buffer; `--sheet motion-strip --ticks <t0..t1> --samples 8` generates a `2048×1024` sheet with 8 top keyframes and a `2048×512` onion-skin + 3D trajectory hero panel (`0%` GUI chrome, `"visual_quality": "not_measured"`). Passing `--why-silent` or `--why-ignored` runs the opt-in zero-allocation reverse causal audio/input tracer and prints a deterministic single-line JSON verdict (`reify.why_silent/1` or `reify.why_ignored/1`). Passing `--assets <manifest.json>` (`reify.scene_manifest/1`) binds real static and skinned GLB (`skinned: true`, `default_clip`, `clip_fps`, `loop`, `phase`, `skin_index`), KTX2/PNG/PBR/UI/font assets fail-closed (`"asset_binding": "MANIFEST_VERIFIED"` + `"manifest_sha256"`); omitting `--assets` uses legacy unit-cube fallback and honestly emits `"asset_binding": "FALLBACK_UNIT_CUBE"`. Any invalid `mesh_id`/`material_id`, capacity overflow, non-finite transform, or UI texture slot OOB fails closed (`exit 1`, `"error_code": "SUBMISSION_LEDGER_DROPPED"`). Software Vulkan rasterizers (`VK_PHYSICAL_DEVICE_TYPE_CPU`, `llvmpipe`/`lavapipe`/`swiftshader`) are honestly tagged `"render_source": "SOFTWARE_RASTER_CPU"`, `"gpu_available": false`, `"device_type": "CPU"`. Hardware GPUs report `"render_source": "GPU_REAL"`, `"gpu_available": true`. |
| `reify vision-sheet` | `--game <lib.so> --sheet turntable\|motion-strip [--assets <manifest.json>] [--entity <id>] [--tick <n>] [--ticks <t0..t1>] [--samples 8] [--clip <name>] [--phase <0..1>] [--seed <u64>] [--tape <.aei3>] [--config <f>] [--data-pack <f>] [--out <dir>] [--shader-dir <dir>] [--font <.ttf>] [--validate]` | Registered via `CliCommandRegistry`. Standalone entrypoint for zero-button AI vision sheets (`reify.vision_sheet/1`, `"visual_quality": "not_measured"`) producing `2048×1024` turntable or onion-skin motion-strip sheets on Linux Vulkan and macOS Metal. |
| `reify why-invisible` | `--game <lib.so> --target <entity:ID\|draw:IDX\|ui:IDX> [--assets <manifest.json>] [--tier T1\|T2\|T3] [--tick <n>] [--seed <u64>] [--tape <.aei3>] [--config <f>] [--data-pack <f>] [--width <w>] [--height <h>] [--max-instances <n>] [--font <.ttf>] [--out <file.json>] [--validate]` | Registered via `CliCommandRegistry`. 2-stage reverse causal visual non-visibility tracker (`reify.why_missing/1`, Linux Vulkan & macOS Metal) distinguishing frustum cull, backface/zero-coverage, depth occlusion, and UI occlusion without silent fallback. |
| `reify scan` | `--game <lib.so> [--tape <.aei3>] [--ticks <n>] [--seed <u64>] [--config <f>] [--data-pack <f>] [--assets <manifest.json>] [--top-k <k>] [--gpu-stride <n>] [--gpu-ticks <csv>] [--max-gpu-bursts <n>] [--no-gpu] [--no-audio] [--validate] [--emit-strip <dir>] [--sheet-out <.png>] [--out <report.json>]` | Registered via `CliCommandRegistry`. 2-tier temporal physical anomaly radar (`reify.scan/1`, 0% value judgment) combining deterministic CPU/audio anomaly scoring with targeted GPU burst inspection. |
| `reify explore` | `--game <lib.so> [--seed <u64>] [--config <f>] [--data-pack <f>] [--threads <T>] [--max-depth <D>] [--max-states <N>] [--deadlock-horizon <H>] [--actions <K> \| --action-list <csv>] [--include-noop] [--dedup cow_merkle\|entity_quantized\|summary_hash64] [--ignore-bytes <off:len,...>] [--target-outcome <id>] [--target-l3 <mask>] [--stop-on-invariant] [--stop-on-target] [--out-dir <dir>] [--out <report.json>]` | Registered via `CliCommandRegistry`. CoW+Merkle state-hash deduplicated deterministic BFS reachability & softlock verifier (`reify.explore/1`) emitting witness `.aei3` tapes and structured findings. |
| `reify sweep` | `(--spec <spec.json> \| --grid <key=min:max:steps>...) --game <lib.so> [--assets <manifest.json>] [--tier T1\|T2\|T3] [--path auto\|fast\|full] [--tick <n>] [--seed <u64>] [--atlas-size <px>] [--sheet-out <.png>] [--out <report.json>] [--timing-out <timing.json>] [--reverse] [--no-labels] [--validate]` | Registered via `CliCommandRegistry`. Single-pass 16..64 candidate parallel GPU variant explorer (`reify.sweep/1`, 0% value scoring) with 64/64 order-reversal 0-bit tile parity. |
| `reify why-silent` | `--game <lib.so> [--tape <.aei3>] [--tick <t>] [--cause-event-id <u64>] [--cue-id <u32>] [--seed <u64>] [--config <f>] [--data-pack <f>] [--sfx-gain <lin>] [--master-gain <lin>] [--cull-radius <m>] [--listener <x,y,z>] [--ring-capacity <frames>] [--no-drain-ring]` | Registered via `CliCommandRegistry`. Reverse causal audio silence/drop tracer (`AudioTraceRing`, 256 fixed POD slots, 0 heap allocs when disabled and 0 allocs in tick/mixer loop when enabled). Emits deterministic single-line `reify.why_silent/1` JSON identifying `NO_EVENT_EMITTED`, `STALE_OR_FUTURE_TICK`, `EVENT_QUEUE_OVERFLOW`, `VOICE_STOLEN`, `POLYPHONY_CAP`, `DISTANCE_ATTENUATED_ZERO`, `ZERO_GAIN_OR_MUTED`, `DEVICE_RING_DROP`, or `AUDIBLE` with honest physical `voice_peak_dbfs` and `mix_rms_dbfs`. |
| `reify why-ignored` | `--game <lib.so> [--tape <.aei3>] [--tick <t>] [--command-id <u32>] [--key <name>] [--mouse <x,y[,btn]>] [--speed <num/den>] [--seed <u64>] [--config <f>] [--data-pack <f>] [--unfocused] [--ime-active] [--ui-rect <id,x,y,w,h>] [--ui-focused]` | Registered via `CliCommandRegistry`. Reverse causal 7-stage input fate tracer (`InputFateRing`, 256 fixed POD slots, 0 heap allocs when disabled and 0 allocs in tick loop when enabled). Emits deterministic single-line `reify.why_ignored/1` JSON identifying `WINDOW_UNFOCUSED`, `IME_COMPOSING_GUARD`, `UNBOUND_INPUT`, `CONSUMED_BY_UI`, `QUEUED_WHILE_PAUSED`, `PLUGIN_REJECTED_COMMAND`, `ACCEPTED_NO_STATE_DIFF` (direct & counterfactual 0-bit diff), or `APPLIED_STATE_CHANGED`. |
| `reify gate` | `--policy <policy.json> --policy-sha <sha256> --bundle <bundle.json> --out <fresh_dir> [--gates <G1,G2,...>] [--config <f>] [--data-pack <f>] [--timeout-ms <ms>] [--mem-limit-mb <mb>]` | Independent zero-TOCTOU verifier inside isolated child `ae_plugin_worker`. Runs single entry-point Draft 2020-12 JSON Schema validation against canonical `policy.schema.json` and `bundle.schema.json` (`additionalProperties: false`), immediately rejecting unregistered gate names (`UNKNOWN_GATE`) and zero-check/empty obligations (`ZERO_CHECKS_REJECT`) while marking unexecuted gates `"not_run"` and reporting per-gate `checks_run`. Forwards bundle/CLI `config_bytes` & `data_pack_bytes` to independent replay, fuzzing, selfplay, and `G_SAVE_MIGRATE`. |
| `reify plan` | `--spec <game.spec.json> [--prev-hashes <file.json>] [--sdk <prefix>] [--config Release] [--cflags <f>] [--cxxflags <f>] [--ldflags <f>] [--c-compiler <cc>] [--cxx-compiler <cxx>]` | Topological module DAG & v2 SHA-256 invalidation planner covering transitive local headers, `ae/abi_v3.h` & engine public headers, compiler/flags, and linked engine libraries. |
| `reify deadline` | `--spec <spec.json> \| --game <lib.so> (--tape-a <a.aei3> --tape-b <b.aei3> \| --branch-tick <t> --alt-action <a>) [--ticks <n>] [--state-cmax-ns <ns>] [--wcet-cert <cert.json>] [--out <out.json>]` | Registered via `CliCommandRegistry`. Latest-feasible-decision deadline back-calculator (`reify.deadline/1`) computing `L_safe` and `L_limit` across deterministic branch forks via `ae/cut_desc_v1.h` (`0%` aesthetic/value scoring); unverified CLI overrides (`--state-cmax-ns`, unsigned `--wcet-cert`) clear `wcet_proved` and report `feasible_unverified_wcet` (`guaranteed: false`), while negative or inverted WCET bounds fail closed (`rc != 0`). |
| `reify obligations` | `--spec <spec.json> \| --game <new.so> [--old-game <old.so>] --history-a <a.aei3> --history-b <b.aei3> --policy-tape <p.aei3> [--public-mask <off:len>] [--exclude-keep-channel <ch>] [--out <out.json>]` | Registered via `CliCommandRegistry`. Future-distinction save-pair hyperproperty verifier & deterministic greedy set-cover (`reify.obligations/1`, `0%` value scoring). Defaults to public observation channels (`PublicView`, `FrameDraw`, `AudioPcm` + `ae_cut_v1_entry` public fields; never unmasked raw full-state bytes), keeps `AudioPcm`/`FrameDraw` in `keep` channels unless explicitly excluded, and rejects empty pairs or missing `trace_b`. |
| `reify multiverse` | `[--spec <spec.json> \| --batch-bin <batch.rfmb>] [--variants <N>] [--universes <M>] [--ticks <T>] [--backend auto\|wavefront\|scalar\|interpreter\|portable_simd] [--threads <K>] [--out <out.json>]` | Registered via `CliCommandRegistry`. Compiles and executes `N` `Reify-IR v1` code variants × `M` parallel universes using `ae::jit` (`Reify-Wavefront` AVX2/NEON + `Reify-Slack` budget, `reify.multiverse/1`), guaranteeing 0-bit parity between native JIT and reference interpreter. |
| `reify prove` | `(--model <name> \| --spec <file.json>) [--max-boxes <n>] [--domain <lo:hi,...>] [--out <cert.json>]` | Registered via `CliCommandRegistry`. Runs cross-ISA 0-bit ULP Affine Smear Branch-and-Prune continuous formal verification (`reify.prove/1`), rejecting `--model` combined with custom constraints and emitting full-precision (`%.17g`) proof certificates (`PROVED` exit `0` / `VIOLATED` exit `1` / `UNDETERMINED` exit `2`). |
| `reify query-causal` | `(--ledger <file.aelg> \| --input <file.json> \| --demo-multiverse) [--onset <p>] [--min-lag <k>] [--within-ticks <d>] [--target <p>] [--window <W>] [--out <out.json>]` | Registered via `CliCommandRegistry`. Sub-millisecond temporal causal queries (`--min-lag 0` supports same-tick co-occurrence; unknown predicates fail closed with `rc != 0`), variance-safe `O(1)` pre-window sensitivity rankings, and parallel-universe bifurcation maps on binary columnar spacetime ledgers (`.aelg`, `reify.query_causal/1`), reporting both `compressed_stream_bytes` and `total_resident_ram_bytes`. |
| `reify continuum` | `(--cleave-check \| --field-chain \| --field-check \| --all) [--spec <spec.json>] [--threads <K>] [--out <report.json>]` | Registered via `CliCommandRegistry`. Verifies surgical watertight SDF cleavage (`brick_cap_exhausted`, vertex-pinch manifoldness, centroid-shifted inertia), 5-stage scriptless KCL elemental multiphysics chain (`--field-chain` with `--field-check` alias), and cross-thread/cross-ISA determinism (`reify.continuum/1`). |
| `reify chrono-crowd` | `(--verify-reversal \| --verify-crowd) [--bodies <N>] [--agents <N>] [--ticks <T>] [--grid <W>] [--threads <K>] [--seed <u64>] [--out <report.json>]` | Registered via `CliCommandRegistry`. Verifies zero-byte-history reversible integer symplectic time reversal (`ae::sim::chrono`, scoped to conservative integer symplectic dynamics) and tile-parallel Eikonal geodesic surround crowds (`ae::sim::crowd`, `reify.chrono_crowd/1`). |
| `reify consensus` | `(--self-test \| --tamper-audit \| --rollback-sim) [--pages <N>] [--dirty-k <K>] [--ticks <T>] [--seed <u64>] [--out <report.json>]` | Registered via `CliCommandRegistry`. Runs stateless Merkle-Witness verification, cryptographic tamper audit, and transport-agnostic in-memory rollback state kernel + `CutDescV1` observer visibility projection (`reify.consensus/1`). |

---

## 5. Frozen ABI v3 Contract (`ae/abi_v3.h`) & Critical Conventions

- **ABI v3 Layout Hash**: `0x2aef63a7477ad85e` (`implicit_padding_bytes: 0`, frozen — guaranteed invariant).
- **Scene ABI Layout Hash**: `0xdd55abc5503b9d68` (`implicit_padding_bytes: 0`, frozen).
- Every ABI v3 plugin exports a single C symbol: `extern "C" const AeGameV3* ae_game_v3_entry(void);`.

### 5.1 Tick Indexing & `ae_clock_event_sample` Contract: `AeInputEventV3.tick` (0-based) vs `AeStepSummaryV3.tick` (1-based)

> **CRITICAL**: Do NOT confuse input scheduling ticks with post-step summary ticks!
> - **`AeInputEventV3.tick` is 0-based (pre-step)**: an input scheduled at `tape.tick = T` is delivered into the `step_v3()` invocation that advances state from tick `T` to tick `T + 1`.
> - **`AeStepSummaryV3.tick` is 1-based (post-step)**: that exact `step_v3()` call increments state and outputs `step_summary.tick = T + 1`.
> - **`ae_clock_event_sample(&clk, tick, subsample)` (`ae/abi_v2.h`) takes a 0-based `tick`**:
>   - `ae_clock_event_sample_checked(&clk, tick, subsample, &out)` computes `audio_epoch_sample + tick * samples_per_tick + subsample` (overflow-checked).
>   - `ae_clock_output_sample_checked(&clk, tick, subsample, &out)` adds `clk->audio_lookahead_frames` to the event sample.
>   - Thus at 60 Hz / 48 kHz (`samples_per_tick = 800`, `audio_epoch_sample = 0`): `tick = 0` maps to sample **`0`** (start of the first tick), `tick = 8` maps to sample **`6400`** (start of tick 8), and passing the post-step 1-based `state->tick` (e.g. `9`) gives the end-of-tick sample cursor **`7200`**.
> - **Concrete Worked Example (`tape.tick = 8`)**:
>   1. `--inject-key '8:A'` (or a tape entry with `ev.tick = 8`, `ev.command_id = 1`) is delivered to `step_v3()` when `state->tick == 8`.
>   2. `step_v3()` processes `ev`, advances `state->tick` to **`9`**, and emits `step_summary.tick = 9`.
>   3. Any causal audio event emitted during/after this step binds `cause_event_id = (9ULL << 32) | command_id` (and `ae_clock_event_sample(&clk, 8, 0) == 6400` marks the start of that tick, while `ae_clock_event_sample(&clk, 9, 0) == 7200` marks the end-of-step `audio_sample_cursor`).
>   4. `proveBranchCausality` comparing a tape with `'8:A'` vs `'8:D'` therefore reports 0-based `firstStateDiffTick == 8` (`summaries[8].tick == 9`).

### 5.2 Color Byte-Order Contract: `ae::ui::rgba8_pack` vs `AeHudSlotV2`

Two color packing orders exist across frozen ABI structs — always use the built-in conversion helpers so UI rendering and `reify run` / `reify gate` WCAG checks agree 100%:

| Struct / API | Bit Layout (`uint32_t`) | Channel Extract | Little-Endian Memory Bytes |
|---|---|---|---|
| `ae::ui::rgba8_pack(r, g, b, a)`, `AeUiDrawCmd`, `AeFrame2DRectV3`, `AeFrame2DTextV3`, `t1_ui_overlay.comp` | **`0xAABBGGRR`** | `R = c & 0xFF`, `G = (c>>8)&0xFF`, `B = (c>>16)&0xFF`, `A = (c>>24)&0xFF` | `[R, G, B, A]` |
| `AeHudSlotV2` (`fg_rgba8`, `bg_rgba8`), `AeHudSlot`, `reify run/gate` `inspectHudSlots` WCAG | **`0xRRGGBBAA`** | `R = (c>>24)&0xFF`, `G = (c>>16)&0xFF`, `B = (c>>8)&0xFF`, `A = c & 0xFF` | `[A, B, G, R]` |

**Conversion Helpers (zero ABI impact, `ae/abi_v2.h` & `ae/ui/det_util.hpp` / `ae/ui/draw_cmd.hpp`)**:
- C/C++ (`ae/abi_v2.h`):
  - `ae_hud_rgba8_pack(r, g, b, a)` -> packs directly as `AeHudSlotV2` `0xRRGGBBAA`
  - `ae_ui_rgba8_to_hud_rgba8(ui_rgba8)` / alias `ae_hud_rgba_to_argb(ui_rgba8)` -> converts `ae::ui` `0xAABBGGRR` -> `AeHudSlotV2` `0xRRGGBBAA`
  - `ae_hud_rgba8_to_ui_rgba8(hud_rgba8)` -> converts `AeHudSlotV2` `0xRRGGBBAA` -> `ae::ui` `0xAABBGGRR`
- C++ (`ae/ui/det_util.hpp`, re-exported in `ae/ui/draw_cmd.hpp`):
  - `ae::ui::rgba8_to_hud_rgba8(ui_rgba8)` / alias `ae::ui::rgba8_to_hud_argb8888(ui_rgba8)` -> converts `ae::ui::rgba8_pack(...)` to `AeHudSlotV2` format
  - `ae::ui::hud_rgba8_to_rgba8(hud_rgba8)` -> converts `AeHudSlotV2` format back to `ae::ui` `0xAABBGGRR`

> *Naming note*: `ae_hud_rgba_to_argb()` and `ae::ui::rgba8_to_hud_argb8888()` are provided as ergonomic compatibility aliases for `ae_ui_rgba8_to_hud_rgba8()` / `ae::ui::rgba8_to_hud_rgba8()` and perform the exact `0xAABBGGRR -> 0xRRGGBBAA` conversion consumed by `inspectHudSlots` WCAG luminance verification.

### 5.3 `config_blob`, `data_pack` Pinning, State POD Rule & Failure Diagnostics
- **Immutable State Buffer Rule (POD / `memcpy` Only)**: Your plugin's state struct (`state_bytes`, `state_align >= 64` power-of-2) MUST be trivially copyable POD containing **ZERO** raw heap pointers, `std::string`, `std::vector`, or non-relocatable self-pointers. The host snapshots, clones, and atomically stages state buffers via `memcpy` and `save_state`/`load_state`.
- **`game_id` Length (Single Source of Truth = 23 Bytes)**: Both `AeGameSpecV3::game_id` and `AeInputTapeHeaderV3::game_id` in frozen `ae/abi_v3.h` are **`char[24]`** (max **`23`** UTF-8/ASCII bytes + NUL terminator; `ae::kMaxGameIdBytes == sizeof(AeGameSpecV3::game_id) - 1 == 23`). `game.spec.schema.json`, `bundle.schema.json`, `reify new-game`, `reify schema --validate`, `reify plan`, and `reify gate` all enforce the exact same `maxLength: 23` boundary (23 bytes passes, 24 bytes fails closed).
- **`config_blob` & `data_pack` Pinning**: Pass immutable configuration and data-pack bytes into `create_v3(seed, cfg, cfg_len, dp, dp_len, out_state)`, hash both with `ae::core::xxh3_64(ptr, len, 0ULL)` (or `0ULL` when empty), and echo them in `AeStepSummaryV3::{config_xxh3_64, data_pack_xxh3_64}`. `reify play`, `reify run`, `reify fuzz`, `reify selfplay`, `reify diff`, `reify inspect`, and `reify gate` all accept `--config` and `--data-pack`. Replaying an `.aei3` tape with missing or mismatched bytes fails closed with `CONFIG_HASH_MISMATCH` / `DATAPACK_HASH_MISMATCH` (`exit 2`).
- **`create_v3` / `step_v3` Error Diagnostics (`get_last_error`)**: When `create_v3()` returns a non-zero error code (e.g. `AE_V3_ERR_INVALID_ARG`), write a NUL-terminated diagnostic string into a fixed char buffer inside `out_state` and return it from `AeGameV3::get_last_error(const void* state)`. The CLI and `ae_plugin_worker` automatically format `rc=<N>: <get_last_error(state)>` in JSON error output.

---

## 6. Wave R2, R3, R4 & R5 Engine Subsystems

### 6.1 Versioned Save/Load/Migrate (`LSS2`, `ae/core/save_format.hpp`) & `save_migrate` Gate
- **`LSS2` Binary Container**: **`96`-byte** little-endian fixed header (`kSaveLss2Header == 96`, `magic = "LSS2"`, `format_version = 2 | 3`, `total_size`, `header_size = 96`, `state_schema_version`, `game_id_hash`, `config_hash`, `data_pack_hash`, `seed`, `tick`, `state_hash_64`, `elapsed_ms`, `flags`, `payload_xxh3_64`, `header_xxh3_64`) followed by length-prefixed `game_identity` UTF-8 and opaque plugin state payload (plus backward-compatible `LSS1` reader). Unbound `AE_EXEC_RUNNING` saves encode `format_version = 2` with `flags = 0` (backward-compatible with v0.3.0 readers; non-zero `flags` on v2 fail closed with `UnsupportedFormat`). Saves with non-zero metadata `flags` encode `format_version = 3` (`0x1` = companion `.hostcp` checkpoint binding with an 8-byte `host_checkpoint_binding_hash` trailer covered by `header_xxh3_64`, `0x2` = `AE_EXEC_PAUSED`, `0x4` = `AE_EXEC_FINISHED`; `flags == 0` or unknown flag bits on v3 fail closed with `UnsupportedFormat`).
- **`AeGameV3::migrate` (exact 4-argument signature)**:
  ```c
  int (*migrate)(uint32_t from_version,
                 const uint8_t* src, uint32_t src_len,
                 void* dst_state);
  ```
  `ae_v3_load_or_migrate_atomic()` runs `migrate()` into an isolated staging buffer and swaps into live state only on `AE_V3_OK` (0-byte live mutation on any failure).
- **Independent `G_SAVE_MIGRATE` Verification (`reify gate`)**: `ae_plugin_worker` independently parses `legacy_save` (`LSS1` or `LSS2`), enforces exact container `game_id` & `game_id_hash` compatibility matching `StepperV3::loadSaveFileAtomic` (rejecting both foreign-game saves AND anonymous saves where `game_identity` is empty and `game_id_hash == 0` with `save_migrate.game_id_mismatch` and accurate `mismatch_source: "legacy_save" | "reference_save" | "both"`, while allowing valid hash-only saves), checks `config_xxh3_64` and `data_pack_xxh3_64` match, executes `migrate()` inside the sandbox, verifies post-migrate tick continuity (`post_migrate_tick == legacy_saved_tick` and monotonic `+1` stepping via `extract_entities`/`step_v3`), verifies 0 post-migrate invariant violations, verifies 5 corrupt save classes cause 0-byte mutation, and **mandatorily** verifies 0-bit post-migrate state equivalence against at least one independent baseline: either (1) a compatible `reference_save` (matching `game_id`/`config`/`data_pack`/`seed`/`tick`) OR (2) a continuous from-scratch replay of `input_tape` (`seed` match and `tape_ticks >= legacy_saved_tick`). If neither independent baseline is available, `G_SAVE_MIGRATE` fails closed with `exit 1` (`save_migrate.baseline_unverifiable`) and `0` receipts. Any tick loss, game ID mismatch, or state divergence fails closed with `exit 1` (`save_migrate.tick_mismatch` / `save_migrate.game_id_mismatch` / `save_migrate.state_divergence`) and `0` receipts regardless of `evidence_json` claims.

### 6.2 Structured Diagnostics (`reify.diagnostics/1`, `ae/core/diagnostics.hpp`)
- Machine-readable diagnostics with scoped CPU/GPU pass timers (`ScopedPassTimer`), per-module memory/entity/draw budget counters (`BudgetDomain`), lock-free ring `CrashTailLog`, and async-signal-safe atomic JSON dump conforming to schema `"reify.diagnostics/1"`.
- Also emitted by `reify inspect --game <lib.so> --no-gpu` (or when no Vulkan device is present) with `"gpu_available": false`, `"render_source": "UNOBSERVED"`.

### 6.3 Asset Pipeline (`ae/geo/`: `ktx2_loader.hpp`, `gltf_anim_player.hpp`, `content_asset_cache.hpp`)
- **`Ktx2Loader`**: parses KTX2 headers, DFD color/transfer info, Zstd supercompression, mip chains, and GPU-ready BC7/ASTC/RGBA8 formats (`Ktx2LoadResult`).
- **`GltfAnimPlayer`**: deterministic `det_math`-only keyframe TRS sampler (`AnimSamplePose`) feeding directly into 32-bone DQS (`ae::anim`).
- **`ContentAssetCache`**: SHA-256 content-addressed disk/memory cache (`CacheAssetKind`, `CacheLookupResult`, `CacheMetrics`) preventing duplicate asset transcode/upload across runs.

### 6.4 Universal Font Loading (`ae::ui::FontAtlas`)
- **Strict SDK Universality**: Installed SDKs do **not** bundle `NanumGothic.ttf` (which remains strictly a repository test-only fixture). `ae::ui::FontAtlas` includes a zero-file embedded ASCII fallback so pure SDK consumers work out of the box with zero external font files.
- For full Unicode/CJK/Hangul typography, games supply any `.ttf` font file via `scene_manifest.json` (`"font": { "path": "assets/MyFont.ttf" }`), CLI `--font <path.ttf>`, or environment variable `$REIFY_FONT_PATH`:
  ```cpp
  ae::ui::FontAtlas atlas;
  const std::string font_path = ae::ui::FontAtlas::default_sdk_font_path(); // resolves $REIFY_FONT_PATH -> OS fallback
  if (!font_path.empty()) {
      atlas.build_from_ttf_file(font_path, codepoints, fcfg);
  }
  ```

### 6.5 Tiered Vulkan Renderer (`T1` / `T2` / `T3`) + 6-Channel Inspect + Causal Pixel Reverse Query
- **Shared Scene/Material/Shade Core (`ae/gfx/t1_renderer.hpp`, `t1_types.hpp`)**:
  - `QualityTier::T1`: Non-mesh-shader indexed raster + 32-bone GPU DQS + 3-Cascade CSM & SSCS + MSDF Hangul UI overlay.
  - `QualityTier::T2`: Layered over T1 with meshlet culling, Hi-Z occlusion pyramid, and Visibility Buffer (`T2MeshletGpu`, `T2CullStatsGpu`).
  - `QualityTier::T3`: Layered over T1/T2 with Hybrid Ray-Traced shadows/reflections (`T3RtInstanceMetaGpu`, graceful fallback to T2/T1 when RT extensions are absent).
  - Configure via `T1RendererConfig::{max_tier, active_tier, enable_inspect}`.
- **External Game 3D Mesh, PBR Material & 2D Image Registration -> `AeFrameRecorderV3` ID Mapping**:
  Host apps register GPU assets once via `T1Renderer` and pass the returned numeric IDs through `AeFrameRecorderV3` inside `build_frame()`. Pay careful attention to the exact initial ID numbering:
  - `register_static_mesh()` / `register_skinned_mesh()`: **0-based** (`0, 1, 2, ...`).
  - `upload_material_texture_rgba8()` / `upload_material_texture_bc7()`: **0-based** (`0..16383`, bindless capacity `T1_MAX_BINDLESS_TEXTURES = 16384` via Metal Argument Buffer and Vulkan descriptor indexing; query live hardware capacity via `max_bindless_textures()` and check `last_error()` / `out_error` on any `T1_INVALID_INDEX` failure).
  - `register_material()`: **1-based** (`1, 2, ...`) because `T1Renderer::init()` pre-populates a built-in default neutral `T1PbrMaterial` at slot **`0`**. To customize slot `0`, call `renderer.update_material(0u, mat)`; to append new materials, call `renderer.register_material(mat)`.
  - `upload_ui_font_atlas_rgb8()` / `upload_ui_texture_rgba8()` / `upload_ui_texture_bc7()`: explicit UI texture slots **`0..15`** (`T1_MAX_UI_TEXTURES = 16`). Out-of-range UI texture IDs (`>= 16`) are rejected and recorded in `SubmissionLedger::dropped_ui_tex_oob` (never silently clamped to slot 15).
  ```cpp
  // REIFY_SDK_DOC_SNIPPET: section_6_5_asset_registration
  // 1. Register assets once on T1Renderer
  //    - register_static_mesh / upload_material_texture_rgba8 start at ID 0
  //    - register_material starts at ID 1 (slot 0 is pre-seeded default neutral; use update_material(0u, ...) to override)
  uint32_t mesh_id = renderer.register_static_mesh(verts, vert_count, indices, index_count);
  // (or register_skinned_mesh(bind_verts, vcount, indices, icount, bone_count))
  uint32_t mat_tex = renderer.upload_material_texture_rgba8(albedo_rgba8, tex_w, tex_h, "hero_albedo");
  ae::gfx::T1PbrMaterial mat{};
  mat.tex_indices[0] = mat_tex; // [0]=albedo, [1]=normal, [2]=orm, [3]=emissive (T1_INVALID_INDEX if unused)
  uint32_t mat_id  = renderer.register_material(mat); // First call returns 1 (slot 0 is built-in neutral)
  renderer.upload_ui_font_atlas_rgb8(0u, atlas.pixels().data(), atlas.width(), atlas.height(), "hud_font"); // font_id = 0
  renderer.upload_ui_texture_rgba8(1u, icon_rgba8, icon_w, icon_h, "hud_icon");                           // image_id = 1..15

  // 2. Inside AeGameV3::build_frame(..., const AeFrameRecorderV3* rec, void* ctx):
  AeFrameInstance3DV3 inst{};
  inst.instance_id = 1u;        // ObjectID written to R32_UINT ObjectID target
  inst.mesh_id     = mesh_id;   // Exact 0-based ID returned by register_static_mesh / register_skinned_mesh
  inst.material_id = mat_id;    // Exact ID returned by register_material (1..N, or 0 for default / update_material(0u))
  ae_frame_instance_3d_set_cause(&inst, cause_event_id); // Optional per-draw causal tag (0 = unattributed)
  rec->push_instance_3d(ctx, &inst);

  AeFrame2DImageV3 img{};
  img.elem_id  = 10u;
  img.image_id = 1u;            // Exact UI texture slot [0..15] uploaded via upload_ui_texture_rgba8(1u, ...)
  ae_frame_2d_image_set_cause(&img, cause_event_id);     // Optional per-draw causal tag (0 = unattributed)
  rec->push_2d_image(ctx, &img);
  // REIFY_SDK_DOC_SNIPPET_END
  ```
  - **Window Surface Clear & Swapchain Presentation Responsibility**: `ae::platform::Window` provides OS window management, physical input, Korean IME, and Vulkan/Metal surface extraction **only** (it intentionally creates zero `SDL_Renderer` and zero `SDL_GPUDevice`, so it never clears or paints the window surface on its own). Standalone playable apps must attach a Vulkan swapchain (`T1DeviceConfig::enable_swapchain = true` + `Window::createVulkanSurface`) or native Metal layer and invoke `T1Renderer::render_frame(..., /*present_to_swapchain=*/true, ...)` every frame; `T1Renderer` owns G-Buffer/depth clears (`VK_ATTACHMENT_LOAD_OP_CLEAR`), sky/atmosphere shading, 2D UI compositing, and swapchain blit/present.
  - **Declarative Asset Binding for `reify inspect` (`--assets <manifest.json>`, `reify.scene_manifest/1`)**:
    To inspect a game plugin with its real GLB meshes, KTX2/PNG textures, PBR materials, UI textures, Hangul TTF font, and atmosphere (with 0-bit parity against direct `T1Renderer` C++ registration and 0-byte ABI v3 changes), pass `--assets <manifest.json>` conforming to `scene_manifest.schema.json` (`reify schema --out <dir>`):
    ```sh
    "$SDK/bin/reify" inspect --game build/bin/libmy_game.so \
      --assets assets/scene_manifest.json --tier T1 --tick 4 --pixel 160,90 --validate --out /tmp/inspect_out
    ```
    - With `--assets`: every declared GLB/KTX2/PNG/TTF file is strictly validated and bound (any missing/corrupt file, schema violation, or unknown property fails closed with `exit 1` and `"asset_binding": "MANIFEST_ERROR"`). Success emits `"asset_binding": "MANIFEST_VERIFIED"` and `"manifest_sha256"`. In `materials`, IDs may start at `0` (overriding slot `0` via `update_material(0u)`) or `1` (keeping built-in neutral slot `0`, matching `register_material()`).
    - **Skinned GLB & Animation Clip Binding (`reify.scene_manifest/1`)**: A `meshes[]` entry with `"source": "glb"` may set `"skinned": true` (plus optional `"skin_index": 0`, `"default_clip": "<clip_name>"`, `"clip_fps": 60.0`, `"loop": true`, `"phase": 0.0..1.0`). The CLI registers the skeleton via `T1Renderer::register_skinned_mesh()`, samples `ae::geo::GltfAnimPlayer` deterministically at the simulation tick (or explicit `--clip` / `--phase <0..1>`), and submits Dual-Quaternion bone palettes directly to GPU DQS skinning with zero ABI v3 changes.
    - **Zero-Button AI Vision Sheets (`reify.vision_sheet/1`)**:
      ```sh
      # 8-tile 2048x1024 turntable (4 Persp PBR + 3 True Ortho + 1 Silhouette|Clay split)
      "$SDK/bin/reify" inspect --game build/bin/libmy_game.so --assets assets/scene_manifest.json \
        --sheet turntable --tick 20 [--entity <id>] --out /tmp/vision_tt

      # 8-keyframe + 2048x512 onion-skin + 3D trajectory motion strip
      "$SDK/bin/reify" inspect --game build/bin/libmy_game.so --assets assets/scene_manifest.json \
        --sheet motion-strip --ticks 0..60 --samples 8 [--entity <id>] --out /tmp/vision_ms
      ```
      Emits `turntable_sheet.png` or `motion_strip_sheet.png` (`2048×1024`, `0%` GUI buttons/chrome) alongside deterministic `vision_sheet.json` (`"protocol": "reify.vision_sheet/1"`, `"visual_quality": "not_measured"`, per-tile fill ratio/luma/depth/`tile_sha256`). Also accessible as the `CliCommandRegistry` subcommand `reify vision-sheet`.
    - Without `--assets`: legacy unit-cube fallback remains available for smoke checks, and the CLI honestly tags `"asset_binding": "FALLBACK_UNIT_CUBE"` at top-level and inside `real_render_inspect`.
    - **Zero Silent Drops (`SubmissionLedger`)**: `T1Renderer` records every frame's `SubmissionLedger` (`submitted_3d`, `accepted_3d`, `dropped_instance_cap`, `dropped_invalid_mesh`, `dropped_invalid_material`, `dropped_non_finite_transform`, `dropped_meshlet_cap`, `dropped_skin_oob`, `submitted_2d`, `dropped_ui_cap`, `dropped_ui_tex_oob`, `first_error`). `reify inspect` runs with `strict_submission = true`, so any unregistered `mesh_id`/`material_id`, capacity overflow (configurable via `--max-instances <n>`), NaN/Inf transform, or UI texture slot `>= 16` immediately fails closed (`exit 1`, `"error_code": "SUBMISSION_LEDGER_DROPPED"`) rather than silently dropping objects or substituting fallback boxes.
  - **Per-Draw Causal Attribution**: Use `ae_frame_instance_3d_set_cause()`, `ae_frame_2d_image_set_cause()`, and `ae_frame_2d_text_set_cause()` (zero ABI impact; packed into reserved `_pad0`/`_pad1`). Draws without an explicit tag honestly report `"cause_event_id": 0`, `"cause_attributed": false` in `reify inspect --pixel` (the CLI never overwrites unattributed objects with the last global command).
- **6-Channel Real-Render Inspect & `CausalReverseQuery` (`ae/gfx/inspect_causal.hpp`)**:
  - When `enable_inspect = true`, `T1Renderer::render_frame(..., &readback, &inspect_capture)` captures 6 synchronized real-render channels (`Depth`, `Normal`, `ObjectID`, `Shadow`, `Contact`, `Overdraw`) with per-channel SHA-256 digests (`InspectChannelHashes`) and PNG / 2x3 contact-sheet export.
  - `CausalReverseQuery::inspect_pixel(x, y)` traces any pixel `(x, y)` back through `ObjectID` / `DrawCallID` -> `EntityID` -> `CauseEventID` -> `Tick`, serializing to **`reify.inspect_pixel/1`** JSON.
  - Software Vulkan rasterizers (`VK_PHYSICAL_DEVICE_TYPE_CPU`, `llvmpipe`, `lavapipe`, `swiftshader`) are explicitly reported as `"render_source": "SOFTWARE_RASTER_CPU"`, `"gpu_available": false`, `"device_type": "CPU"`.
  - Out-of-bounds `--pixel x,y` coordinates outside `[0, width) x [0, height)` are NEVER silently clamped; `reify inspect` returns exit code `1` with structured JSON (`valid=false`, `error_code="INSPECT_PIXEL_OUT_OF_BOUNDS"`, `requested_pixel=[x, y]`, `frame_dims=[width, height]`, `clamped=false`).
  - CLI one-liner (default scaffold resolution `320x180`; pass `--width 1280 --height 720` when querying larger coordinates):
    ```sh
    "$SDK/bin/reify" inspect --game build/bin/libmy_game.so \
      --tier T1 --tick 4 --pixel 160,90 --pixel 40,38 --validate --out /tmp/inspect_out
    ```

### 6.6 `reify play` Headless Real-Time Rendering (`--assets`) & Input Injection (`--inject-key`, `--inject-mouse`, `--inject-cmd`)
Inject exact-tick keyboard, mouse, and parameterized action commands directly into the headless SDL3 / ABI v3 pipeline without writing any custom C++ harness, or bind a `reify.scene_manifest/1` asset manifest for live per-frame GPU offscreen rendering:
```sh
# Record branch A (keyboard + mouse click + parameterized command payload)
"$SDK/bin/reify" play --game build/bin/libmy_game.so --headless-window \
  --ticks 24 --seed 20261227 \
  --inject-key '4:A' \
  --inject-mouse '8:640,360,left,down' \
  --inject-mouse '9:640,360,left,up' \
  --inject-cmd '12:7:42,-3' \
  --inject-cmd '16:9:hex:deadbeef' \
  --record /tmp/branch_a.aei3

# Replay with `reify run --mode replay` or `reify play --replay` (0-bit match across state, audio, and final_frame_sha256)
"$SDK/bin/reify" run --game build/bin/libmy_game.so --mode replay --input /tmp/branch_a.aei3
"$SDK/bin/reify" play --game build/bin/libmy_game.so --headless-window --replay /tmp/branch_a.aei3

# Live per-frame GPU offscreen rendering with a scene manifest (`frames_rendered > 0`, `frames_presented == 0`, `asset_binding: "MANIFEST_VERIFIED"`)
"$SDK/bin/reify" play --game build/bin/libmy_game.so --headless-window \
  --assets assets/scene_manifest.json --ticks 20 --seed 20261227

# Paused start (`--speed 0/1`) exits immediately and deterministically (`rc 0`, `paused: true`, `advanced_ticks: 0`)
"$SDK/bin/reify" play --game build/bin/libmy_game.so --headless-window --ticks 60 --speed 0/1
```
- **Unified `AeActionMap` (Zero Implicit `action 1` Fallback)**: Both the live window loop and `--inject-key`/`--inject-mouse` use the exact same `AeActionMap`. Unmapped SDL keys emit `0` events (never a synthetic `action 1`).
  - **Default `reify play` `AeActionMap` Bindings**:
    | Key / Event | Action ID | Source ID | Press `v[0..3]` | Notes |
    |---|---|---|---|---|
    | `A` / `Left` | `1` | `0` | `{-1, 0, tag, 0}` | `emitOnRelease=true`, live 2D directional axis group `1` |
    | `D` / `Right` | `2` | `0` | `{+1, 0, tag, 0}` | `emitOnRelease=true`, live 2D directional axis group `1` |
    | `W` / `Up` | `1` | `0` | `{0, +1, tag, 0}` | `emitOnRelease=true`, live 2D directional axis group `1` |
    | `S` / `Down` | `2` | `0` | `{0, -1, tag, 0}` | `emitOnRelease=true`, live 2D directional axis group `1` |
    | `Space` | `7` | `0` | `{1, 0, 0, 0}` | `emitOnRelease=true` |
    | `Enter` | `8` | `0` | `{1, 0, 0, 0}` | `emitOnRelease=true` |
    | `Escape` | `9` | `0` | `{1, 0, 0, 0}` | `emitOnRelease=true`, `bypassImeGuard=true` |
    | `E` / `Q` | `4` / `6` | `0` | `{1, 0, 0, 0}` | `emitOnRelease=true` |
    | `LeftShift` / `RightShift` | `14` | `0` | `{1, 0, 0, 0}` | `emitOnRelease=true` |
    | `Tab` / `R` | `15` / `16` | `0` | `{1, 0, 0, 0}` | `emitOnRelease=true` |
    | `1` / `2` / `3` | `1` / `2` / `3` | `0` | `{1..3, 0, 0, 0}` | `emitOnRelease=true` |
    | `MouseLeft` / `MouseRight` / `MouseMiddle` | `10` / `11` / `12` | `1` | `{1..3, 0, x_milli, y_milli}` | `emitOnRelease=true` |
    | Text Commit / Pointer Motion / Wheel | `5` / `13` / `17` | `0` / `1` / `1` | UTF-8 payload / `(x,y)` / `(wx,wy)` | `bindTextCommit`, `bindPointerMotion`, `bindWheel` |
- **`--inject-key '<tick>:<key>[:<action>]'`**: Standard keyboard tokens `A`, `D`, `W`, `S`, `Left`, `Right`, `Up`, `Down`, `Space`, `Enter`, `E`, `Q`, `1`, `2`, `3`, plus mouse button tokens `MOUSE_LEFT` (`MouseLeft`), `MOUSE_RIGHT` (`MouseRight`), `MOUSE_MIDDLE` (`MouseMiddle`) (optional `:action_id` suffix overrides the mapped `AeActionMap` action id).
- **`--inject-mouse '<tick>:<x>,<y>,<button>[,down|up|click|move]'`**: Injects real SDL3 mouse button/motion events at pixel coordinates `(x, y)` with `<button>` in `{left|MOUSE_LEFT, right|MOUSE_RIGHT, middle|MOUSE_MIDDLE, move|none}`. Normalized window coordinates are recorded deterministically into `ev.v[2]` and `ev.v[3]` in milli-units (`[0..1000]`).
- **`--inject-cmd '<tick>:<action>[:<hex_or_int_payload>]'`**: Injects a direct `AeInputEventV3` with arbitrary `action` id and either:
  - Up to 4 comma-separated signed 64-bit integer arguments (`v0[,v1[,v2[,v3]]]`, e.g., `12:7:42,-3`), or
  - Raw hex byte payload (`hex:<even-hex>` or `0x<even-hex>`, e.g., `16:9:hex:deadbeef` or `16:9:0xdeadbeef`) stored in `.aei3` `payload_bytes` (with `ev.v[0]` also populated when `<= 8` bytes).

### 6.7 V3 Parallel Fuzzer (`--threads`), `V3SnapshotBlob`, & `reify diff`
- `reify fuzz --game <lib.so> --ticks 50000 --threads 4 --require-l3` fans out deterministic multi-threaded V3 branch fuzzing (`ae::sim::V3SnapshotBlob`) with guaranteed `1T == kT` determinism and automatic `ddmin` minimal counterexample shrinking.
- `reify diff --before <old.so> --after <new.so> --tape <run.aei3> --fail-on-diff` pinpoints the exact `first_diff_tick` and causal entity/HUD/audio/frame delta between two game builds.

### 6.8 Reverse Causal Audio & Input Tracers (`Why-Silent` & `Why-Ignored`)
- **Zero-Overhead Opt-In Design**: Both `ae::audio::AudioTraceRing` (`ae/audio/audio_trace.hpp`, fixed 256 POD slots) and `ae::session::InputFateRing` (`ae/session/input_fate.hpp`, fixed 256 POD slots) default to disabled (`nullptr`, **0 B / 0 heap allocs**, 1 null check). Once enabled, neither allocates inside the mixer block loop, audio ring push/pull, or simulation tick loop (**0 heap allocs**).
- **`reify.why_silent/1`** (`reify why-silent` / `reify inspect --why-silent`): Distinguishes `NO_EVENT_EMITTED`, `STALE_OR_FUTURE_TICK` (past rejection or future pending), `EVENT_QUEUE_OVERFLOW`, `VOICE_STOLEN` (with `stealer_id`, `stealer_gain`), `POLYPHONY_CAP`, `DISTANCE_ATTENUATED_ZERO` (cull radius or `<-72 dBFS` floor), `ZERO_GAIN_OR_MUTED`, `DEVICE_RING_DROP` (overrun/underrun), and `AUDIBLE`, always reporting honest physical `voice_peak_dbfs` and `mix_rms_dbfs`.
- **`reify.why_ignored/1`** (`reify why-ignored` / `reify inspect --why-ignored`): Traces all 7 input pipeline loss causes — `WINDOW_UNFOCUSED`, `IME_COMPOSING_GUARD`, `UNBOUND_INPUT`, `CONSUMED_BY_UI` (with `ui_widget_id`), `QUEUED_WHILE_PAUSED`, `PLUGIN_REJECTED_COMMAND` (with `reject_code`, `diag_field`, `diag_msg`), and `ACCEPTED_NO_STATE_DIFF` (catches `AE_CMD_ACCEPTED` with 0-bit state delta via both direct hash equality and 1-tick counterfactual shadow step).
- **Cross-Compiler Determinism**: Fixed-precision canonical float formatting (`-ffp-contract=off`, zero `libm` transcendentals) guarantees 0-bit identical single-line JSON output across `Clang 18 Release` and `GCC 13 Release`.

### 6.9 Live Mid-Tick Surgical Diff (`reify fork-patch`), Atomic Plugin Hot-Swap & Monolithic Dual-Binding (`AE_LINK_MODE_MONOLITHIC`)
- **Host-Owned Plugin Hot-Swap**: `GamePlugin::hotReload()` (`ae/plugin_loader.hpp`) and `SessionV3::hotReload()` / `StepperV3::hotReload()` (`ae/session/session.hpp`) retain host-owned immutable copies of `(seed, config_bytes, data_pack_bytes)` and always stage incoming binaries to content-addressed paths (`fork_<sha12>.so`, never overwriting an active `.so` in place).
  - `GamePlugin::hotReload(new_so_path, AlignedStateBuffer*)`: when the incoming V3 plugin matches `(game_id, state_schema_version, state_bytes, alignment)`, it hands the live `state_buf->data()` in place (running `ae_game_v3_on_hot_reload` if exported, with preimage rollback on failure) and reports `zero_copy_handoff = true` (the `std::vector<uint8_t>*` copying wrapper reports `zero_copy_handoff = false`). On schema upgrades, layout changes, or legacy adapters, it runs atomic `save_state -> create_v3(preserved_cfg, preserved_dp) -> load_state`/`migrate` with `zero_copy_handoff = false`.
  - `SessionV3::hotReload()` / `StepperV3::hotReload()`: preserves immutable committed snapshots for concurrent render/save readers. Same-schema plugins exporting `ae_game_v3_on_hot_reload` copy into a fresh candidate slot (`zero_copy_handoff = false`) before invoking the hook; same-schema plugins without `on_hot_reload` and schema-version upgrades run atomic `save_state -> create_v3(preserved_cfg, preserved_dp) -> load_state`/`migrate` (`zero_copy_handoff = false`), rolling back with 0-byte live mutation on any failure.
- **Zero-Downtime GLSL Shader Hot-Swap (`T1Renderer::hot_swap_shader`)**: Recompiles individual GLSL pipeline slots (`T1_RASTER_FRAG`, `T1_SHADE_SSCS_COMP`, `T1_UI_OVERLAY_COMP`, `T2_RESOLVE_COMP`, `T3_SHADE_HDR_COMP`) in memory via `shaderc` + `VkPipelineCache`, retires superseded pipelines through a frame-fenced `DeferredPipelineQueue`, and rolls back to the active pipeline with `0` Vulkan Validation errors on any GLSL syntax error.
- **Mid-Tick Parallel Surgical Diff (`reify fork-patch`, `reify.fork_patch/1`)**:
  ```sh
  # 1. Precompiled before/after plugin pair forked from a tick-10,000 save
  "$SDK/bin/reify" fork-patch --snapshot /tmp/tick10000.lss2 \
    --before build/bin/libgame_v1.so --after build/bin/libgame_v2.so \
    --window 60 --out /tmp/fork_so

  # 2. Single C++ TU incremental compile + parallel 60-tick fork + 2x2 diff sheet
  "$SDK/bin/reify" fork-patch --snapshot /tmp/tick10000.lss2 \
    --before build/bin/libgame_v1.so --patch-cpp src/game_patched.cpp \
    --window 60 --out /tmp/fork_cpp

  # 3. Live GLSL shader hot-swap before/after comparison on a single T1Renderer
  "$SDK/bin/reify" fork-patch --snapshot /tmp/tick10000.lss2 \
    --before build/bin/libgame_v1.so --patch-shader T1_SHADE_SSCS_COMP=patch.comp \
    --window 0 --out /tmp/fork_shader
  ```
  Generates a deterministic `2048×1024` 2×2 `fork_diff_sheet.png` (`[TL]` BEFORE, `[TR]` AFTER, `[BL]` AMPLIFIED `|ΔRGB|×4` + red BBox, `[BR]` STRUCTURAL DIFF where `ΔObjectID`=RED, `ΔDepth>5mm`=YELLOW, `ΔRGB only`=CYAN) and `fork_patch.json` (`reify.fork_patch/1`, validated by `fork_patch.schema.json`, `"visual_quality": "not_measured"`).
- **Single-Source Dual-Binding (`ae/abi_v3_dispatch.hpp` + `reify_game_monolithic`)**:
  Include `ae/abi_v3_dispatch.hpp` and mark `ae_game_v3_entry()` with `AE_GAME_V3_EXPORT`. The exact same game C++ file builds both as a hot-swappable plugin (`reify_game_plugin`) during iteration and as a zero-PLT/GOT static single binary (`reify_game_monolithic`, `-DAE_LINK_MODE_MONOLITHIC=1 -ffp-contract=off -fno-fast-math -fno-lto`) for high-throughput headless rollouts and shipping, with **0-bit identical** state and draw hashes across 100,000+ ticks.

### 6.10 Direct RGBA8 PNG Loader (`ae::geo::loadPngRgba8`) & Multiprocess Atomic Asset Cache
- **Direct Transparent RGBA8 PNG Loading (`ae/geo/png_loader.hpp`)**: External SDK consumers can load UI icons and transparent sprites directly to straight-alpha RGBA8 without routing through `.glb`:
  ```cpp
  #include "ae/geo/png_loader.hpp"
  ae::geo::Rgba8Image img = ae::geo::loadPngRgba8("assets/icon.png");
  // img.ok, img.width, img.height, img.pixels (width * height * 4 RGBA8 bytes, alpha preserved)
  ```
  Pure C++23 RFC 1950/1951 Inflate + RFC 2083 decoder (`0` external deps, `0` `libm` calls, supports Gray/RGB/Indexed PLTE+tRNS/Gray+Alpha/RGBA8/16 and Adam7). Companion `decodePngRgba8()`, `encodePngRgba8()`, and `writePngRgba8()` are provided in the same header.
- **Multiprocess Atomic `ContentAssetCache` (`ae/geo/content_asset_cache.hpp`)**: Writes to hidden process/thread-unique temp files (`.<hash>.tmp.<pid>.<tid>.<nonce>` with `O_CREAT|O_EXCL`), flushes with `fsync`, and publishes via atomic `rename`, validating and reusing any concurrent winner on contention (`0` partial reads, `0` corrupt files, `0` leftover `.tmp` files across concurrent processes).

### 6.11 Local Shadow Atlas, Custom Metal Shaders, Zero-Implicit-Sun, Mouse Wheel, Live Audio Voices & macOS Metal Example

1. **Unified Clustered Local Light Shadow Atlas (`ae/gfx/t1_types.hpp`, `ae/gfx/t1_metal.hpp`, `ae/gfx/t1_renderer.hpp`)**:
   - Both macOS `T1MetalRenderer` and Linux Vulkan `T1Renderer` (`QualityTier::T1`, `T2`, `T3`) render a deterministic single-pass `4096×4096` `D32_FLOAT` shadow atlas (`T1_LOCAL_SHADOW_ATLAS_RES = 4096`, `8×8` grid of `512×512` tiles = `T1_LOCAL_SHADOW_MAX_VIEWS = 64` views; configurable via `local_shadow_atlas_res`, `local_shadow_tile_res`, `max_local_shadow_views` on `T1MetalConfig` / `T1RendererConfig`).
   - **Point lights (`light_type == 1`)** allocate `6` `90°` cubemap-face perspective views (`+X, -X, +Y, -Y, +Z, -Z`); **Spot lights (`light_type == 2`)** allocate `1` perspective view fitted tightly to `cos_outer` and `[z_near, range]`.
   - **Default Casting & Opt-Out**: Local Point and Spot lights with `intensity > 0` and `range > 0` cast shadows by default through both `AeFrameRecorderV3::push_light` and `push_light(light, true)`. Opt out per light via `T1MetalFrameRecorder::push_light(const AeFrameLightV3& light, bool cast_shadows = true)` / `T1FrameRecorder::push_light(const AeFrameLightV3& light, bool cast_shadows = true)` or by setting `T1LightGpu::flags |= T1_LIGHT_FLAG_NO_SHADOW` on zero-copy `set_lights_gpu_span` submissions; toggle globally per frame via `set_local_shadows_enabled(bool)`. When shadow-casting views exceed the 64-tile budget, views are deterministically assigned to the top-ranked visible lights by luminous power and stable light index.

2. **Zero-Implicit-Sun Default (`ae/gfx/t1_types.hpp`, `T1MetalRenderer`, `T1Renderer`)**:
   - `T1FrameUbo::sun_dir[3]` now defaults to **`0.0f`** (previously `3.0f`). When no directional light (`light_type == 0`) is submitted in a frame, direct directional sun contribution and sun-disc sky term evaluate to `0.0f` without requiring a dummy zero-intensity directional light.

3. **`T1MetalRenderer` Custom Material Shader Slots & Custom Full-Screen Post-Process Pass (`ae/gfx/t1_types.hpp`, `ae/gfx/t1_metal.hpp`)**:
   - **Custom Material Shader Slots (`1..16`; slot `0` = built-in PBR)**:
     ```cpp
     // ae/gfx/t1_types.hpp
     enum class T1CustomMaterialMode : uint32_t { SurfacePbr = 0u, UnlitColor = 1u };
     struct T1CustomMaterialShaderDesc {
         std::string          msl_source;
         T1CustomMaterialMode mode         = T1CustomMaterialMode::SurfacePbr;
         bool                 alpha_mask   = false;
         bool                 double_sided = false;
         std::string          label;
     };
     struct alignas(16) T1CustomUserParamsGpu { float user_params[16][4] = {}; }; // 256B

     // ae/gfx/t1_metal.hpp (all fail-closed: invalid MSL returns false, fills out_error, preserves active PSOs)
     bool set_custom_material_shader(uint32_t slot_id, const T1CustomMaterialShaderDesc& desc, std::string* out_error = nullptr);
     void clear_custom_material_shader(uint32_t slot_id);
     bool has_custom_material_shader(uint32_t slot_id) const noexcept;
     void set_material_custom_params(uint32_t mat_id, const void* data, size_t bytes);
     ```
     Bind a slot on `T1PbrMaterial::{custom_shader_slot, custom_tex_index, custom_params[16]}`. User MSL must define:
     ```metal
     T1CustomSurface eval_custom_surface(
         T1CustomVertexIn in,                 // world_pos, world_normal, world_tangent, uv, color, instance_id, material_id, front_facing
         constant T1FrameUbo& frame_ubo,
         constant T1CustomUserParams& params, // float4 user_params[16]; [0..3] mirror T1PbrMaterial::custom_params[0..15]
         texture2d<float> custom_tex,
         sampler custom_samp);                // returns T1CustomSurface{albedo, normal, roughness, metallic, emissive, ao, alpha}
     ```
     `SurfacePbr` writes directly into the TBDR G-Buffer so custom materials participate in clustered lighting, CSM, and local shadow atlas casting/receiving; `UnlitColor` outputs direct linear color.
   - **Custom Full-Screen Post-Process Pass (Strictly Before 2D UI Overlay)**:
     ```cpp
     // ae/gfx/t1_types.hpp
     enum class T1CustomFullscreenStage : uint32_t { PostTonemapBeforeUi = 0u, PreTonemapHdr = 1u };
     struct T1CustomFullscreenPassDesc {
         std::string             msl_source;
         T1CustomFullscreenStage stage = T1CustomFullscreenStage::PostTonemapBeforeUi;
         std::string             label;
     };

     // ae/gfx/t1_metal.hpp (fail-closed with out_error; supports live hot-swap)
     bool set_custom_fullscreen_pass(const T1CustomFullscreenPassDesc& desc, std::string* out_error = nullptr);
     void clear_custom_fullscreen_pass();
     bool has_custom_fullscreen_pass() const noexcept;
     void set_custom_fullscreen_params(const void* data, size_t bytes);
     ```
     User MSL must define:
     ```metal
     float4 eval_custom_fullscreen(
         float2 uv,
         texture2d<float, access::sample> source_color,
         texture2d<float, access::sample> depth_tex,
         sampler linear_samp,
         constant T1FrameUbo& frame_ubo,
         constant T1CustomUserParams& params);
     ```
     Executes after 3D lighting (post-tonemap LDR or pre-tonemap linear HDR) and **before** Pass 4 2D UI/MSDF text compositing so 2D UI remains unmodified and razor-sharp.

4. **`ae::platform::Window` Mouse Wheel & `AeActionMap::bindWheel` (`ae/platform/window.hpp`, `ae/platform/action_map.hpp`)**:
   - `ae::platform::Happen::Wheel` (with alias `Happen::MouseWheel`) populates sign-normalized `wheelX`, `wheelY` (`SDL_MOUSEWHEEL_FLIPPED` normalized so `+wheelY` is scroll away / zoom-in and `+wheelX` is right), integer `wheelStepsX`, `wheelStepsY`, cursor `mouseX`, `mouseY` (plus normalized `[0,1]` `x`, `y`), and `wheelFlipped`.
   - Automated/headless injection: `Window::injectMouseWheel(float wheel_x, float wheel_y, float px_x = 0.0f, float px_y = 0.0f, bool flipped = false)` (and explicit integer-step overload).
   - Action translation: `AeActionMap::bindWheel(uint32_t actionId, uint32_t sourceId = 1u, int32_t scale = 1000)` / `clearWheel()` encodes wheel events into `AeInputEventV3` (`v[0]=wheelX*scale`, `v[1]=wheelY*scale`, `v[2]=x*1000`, `v[3]=y*1000`, `flags=16`).

5. **`ae::audio::RealtimeMixer` Generation-Safe Live Voice Control & Seamless Looping (`ae/audio/mixer.hpp`)**:
   - POD generation-safe `VoiceHandle { uint32_t slot; uint32_t generation; bool valid() const noexcept; }` and `VoiceStartParams { Vec3 worldPos; float gain; float pitch; float reverbSend; bool loop; size_t loopStart; size_t loopEnd; ... }`.
   - Start voices:
     - `VoiceHandle start_buffer_voice(const std::vector<float>& mono, const VoiceStartParams& params, ScheduleStatus* outStatus = nullptr)` (and raw `const float* monoData, size_t monoFrames` overload)
     - `VoiceHandle start_realtime_voice(const SfxParams& p, const Vec3& worldPos, bool triggerDuck = true, uint64_t causeEventId = 0, uint32_t cueId = 0, uint64_t sourceTick = 0, float gain = 1.0f)`
   - Lock-free, zero-allocation live control (SPSC ring drained atomically in `renderBlock`, per-sample gain/pitch ramping, safe `false` no-op on stale/completed handles):
     - `bool set_voice_position(VoiceHandle h, const Vec3& pos_m) noexcept` (and `(h, x, y, z)` overload)
     - `bool set_voice_gain(VoiceHandle h, float gain) noexcept`
     - `bool set_voice_pitch(VoiceHandle h, float pitch_ratio) noexcept`
     - `bool stop_voice(VoiceHandle h, float fade_out_sec = 0.010f) noexcept`
     - `bool is_voice_active(VoiceHandle h) const noexcept`

6. **Self-Contained macOS Interactive Metal SDK Example (`<SDK_PREFIX>/share/reify/examples/macos_metal_minimal/`)**:
   - Ships ready to copy and build out-of-tree against an installed macOS SDK (`cmake -S . -B build -DCMAKE_PREFIX_PATH=<SDK_PREFIX>`): wires `ae::platform::Window` (`vulkanSurface = false`, `createMetalLayer()`, `Happen::Wheel`), `T1MetalRenderer` (shadow-casting Point & Spot lights + optional `PostTonemapBeforeUi` custom full-screen pass), `ae::ui::FontAtlas::default_sdk_font_path()`, and `ae::audio::Speaker` + `RealtimeMixer` live looping `VoiceHandle` control, plus `--headless-frames <N>` and `--mute` CLI flags.

### 6.12 Platform & Audio API Additions (Trackpad Indicator, Zipper-Free $C^3$ Smoothing, Spatial Laws, Live LPF/Reverb, Start Offset)

1. **`ae::platform::Happen` Trackpad vs Discrete Mouse Wheel Indicator (`ae/platform/window.hpp`)**:
   - Added `enum class WheelDevice : uint8_t { Mouse = 0, Trackpad = 1 };` and `Happen::{wheelTrackpad, wheelDevice}` populated on every `Happen::Wheel` event.
   - On macOS, hooks Cocoa `scrollWheel:` directly on the window view to read `[NSEvent hasPreciseScrollingDeltas]`, distinguishing continuous pixel/trackpad scroll from discrete notched mouse wheels even when both produce `wheelY == 1.0f`. Cross-platform non-Cocoa backends use `SDL_TOUCH_MOUSEID` with fractional-delta fallback.
   - Extended `Window::injectMouseWheel(...)` overloads with `bool trackpad = false` (default `false`, 100% source-compatible with existing callers).

2. **`ae::audio::RealtimeMixer` Continuous $C^3$ Zipper-Free Parameter Smoothing (`ae/audio/common.hpp`, `ae/audio/mixer.hpp`)**:
   - Replaced single-block linear ramp-then-hold parameter stepping with a continuous cross-block 4-pole cascaded 1-pole per-sample smoother (`SmoothParam`, $C^3$-smooth, strictly monotonic, zero overshoot, zero `libm` calls, denormal-safe), initialized directly to initial values at `t = 0` for instant zero-lag attacks.
   - Applied across voice `gain`, stereo spatial `gainL`/`gainR`, head-shadow `alphaL`/`alphaR`, ITD delay, `pitch`, `reverbSend`, and `lpf` cutoff transitions; eliminates 60 Hz gain modulation zipper distortion (residual `<= -80 dB`).
   - Configurable 90% settling time via `VoiceStartParams::smoothingTimeMs` (default `12.0f` ms), `set_voice_smoothing_ms(VoiceHandle, float)`, and `setDefaultSmoothingTimeMs(float)`.

3. **Selectable Stereo `PanLaw` & `DistanceLaw` + Fixing `90°` Contralateral Ear Silence (`ae/audio/common.hpp`, `ae/audio/mixer.hpp`)**:
   - `enum class PanLaw : uint8_t { NaturalSpatial = 0, EqualPower = 1, Linear = 2 };` — defaults to `PanLaw::NaturalSpatial` (spherical-head diffraction bounds lateral ILD so at `±90°` azimuth the ipsilateral ear receives `~0.975` and the contralateral ear retains `~0.222` / `-12.9 dB` while preserving exact constant total power $g_L^2 + g_R^2 = 1$). `EqualPower` and `Linear` remain selectable for explicit studio hard-panning.
   - `enum class DistanceLaw : uint8_t { InverseSquarePhysical = 0, InverseClamped = 1, Linear = 2, None = 3 };` plus `VoiceSpatialParams { panLaw, distanceLaw, refDistance = 1.0f, maxDistance = 50.0f, rolloff = 1.0f }`.
   - Configure per voice on `VoiceStartParams` or live via `set_voice_spatial_params(VoiceHandle, ...)` (lock-free, zero-alloc), or mixer-wide via `setDefaultSpatialParams(VoiceSpatialParams)` / `makeVoiceStartParams()`.

4. **Live Voice Brightness (`LPF`), Live Reverb Send & Initial Playback Offset (`ae/audio/mixer.hpp`)**:
   - Per-voice 2-pole (`12 dB/oct`) Butterworth Cytomic TPT SVF low-pass filter (unconditionally stable under modulation, zero `libm` calls, exact unity bypass when `cutoff >= 19900 Hz`): configure on `VoiceStartParams::lpfCutoffHz = 20000.0f` and update live via `bool set_voice_lpf(VoiceHandle h, float cutoff_hz) noexcept` (clamped `[40.0f, 20000.0f]`).
   - Live wet send control via `bool set_voice_reverb_send(VoiceHandle h, float reverb_send) noexcept` (clamped `[0.0f, 2.0f]`, smoothed per-sample into the early-reflection + FDN room bus).
   - Initial buffer playback offset via `VoiceStartParams::startOffset = 0u` (wraps modulo `frame_count` when `loop == true`, clamps to `frame_count` when `loop == false`).

### 6.13 Graphics, 8-Bone Skinning, Morph Targets & Vulkan Custom Shaders API Additions

1. **16,384 Bindless Material Textures & Explicit Resource Diagnostics (`ae/gfx/t1_types.hpp`, `ae/gfx/t1_metal.hpp`, `ae/gfx/t1_renderer.hpp`)**:
   - Raised `T1_MAX_BINDLESS_TEXTURES` to `16384u` on both macOS Metal (Tier-2 Argument Buffer) and Linux Vulkan (`VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT` + `PARTIALLY_BOUND_BIT`).
   - Added `max_bindless_textures()`, `last_error()`, `clear_last_error()`, `resource_error_count()`, and optional `std::string* out_error = nullptr` on mesh/material/texture registration methods so `T1_INVALID_INDEX` failures always report exact root causes.

2. **Physical Local-Light Falloff, `0.01 m` Shadow Near-Plane & Zero-Ambient Dark-Room Defaults (`ae/gfx/t1_types.hpp`, `ae/verify/scene_manifest.hpp`)**:
   - `T1SceneAtmosphere{}` and `SceneManifestAtmosphere{}` now default to `0.0f` unsolicited ambient/sky/cloud/fog/disc values for physically dark rooms; call `T1SceneAtmosphere::outdoor_preset()` for explicit outdoor daylight atmosphere.
   - Local shadow projection near-plane lowered to `0.01 m` (`T1_LOCAL_SHADOW_DEFAULT_NEAR = 0.01f`) with per-light `shadow_near_m` override via `push_light(light, cast_shadows, shadow_near_m)` and `T1LightExtDesc::shadow_near_m`.
   - `AeFrameLightV3::radius` maps to physical inverse-square attenuation `1 / max(d^2, max(r^2, 1e-4))` with $C^1$ range windowing (`0` bias hacks).

3. **Hardware Metal GPU Pass Timings (`ae/gfx/t1_metal.hpp`, `ae/gfx/t1_types.hpp`)**:
   - `T1MetalRenderer` samples hardware `MTLCounterSampleBuffer` stage boundaries across GPU passes and populates `T1FrameStats::{cull_gpu_ms, skin_gpu_ms, cluster_gpu_ms, csm_gpu_ms, raster_gpu_ms, shade_gpu_ms, ui_gpu_ms, total_gpu_ms}` (with wall-clock GPU completion fallback only when counter sampling is unsupported).

4. **Physical Area Lights (Sphere / Disk / Tube / Rect) + 16-Tap Vogel PCSS + Adaptive Shadow Tiles (`ae/gfx/t1_types.hpp`, `t1_metal.hpp`, `t1_renderer.hpp`)**:
   - Added `enum class T1AreaLightShape : uint8_t { Sphere = 0, Disk = 1, Tube = 2, Rect = 3 };` and `struct T1LightExtDesc { bool cast_shadows = true; float shadow_near_m = 0.0f; T1AreaLightShape area_shape = T1AreaLightShape::Sphere; float area_width_m = 0.0f; float area_height_m = 0.0f; float area_tangent[3] = {1.0f, 0.0f, 0.0f}; };`.
   - Submit via `push_area_light(const AeFrameLightV3& light, const T1LightExtDesc& ext)` on both `T1MetalFrameRecorder` and `T1FrameRecorder`.
   - Implements Karis Most-Representative-Point (MRP) specular + Frostbite horizon-wrapped area diffuse + deterministic 16-tap golden-angle Vogel-disk PCSS blocker search & variable-penumbra filtering, plus adaptive `1024×1024` shadow atlas tiles when active local shadow views `<= 16`.

5. **Custom Surface & Custom BSDF Shaders (`SurfacePbr` / `UnlitColor` / `CustomBsdf`) — Metal + Linux Vulkan Parity (`ae/gfx/t1_types.hpp`, `t1_metal.hpp`, `t1_renderer.hpp`)**:
   - `T1CustomMaterialShaderDesc` carries both `std::string msl_source;` (macOS Metal) and `std::string glsl_source;` (Linux Vulkan GLSL 460 compiled at runtime via `shaderc` to SPIR-V 1.6), `T1CustomMaterialMode::{SurfacePbr, UnlitColor, CustomBsdf}`, `T1BlendMode::{Opaque, AlphaMask, AlphaBlend, WeightedOit}`, `alpha_mask`, `double_sided`, and `label`.
   - Both `T1MetalRenderer` and `T1Renderer` (T1/T2/T3) expose identical C++ APIs:
     ```cpp
     void set_material_custom_params(uint32_t mat_id, const void* data, size_t bytes);
     bool set_custom_material_shader(uint32_t slot_id, const T1CustomMaterialShaderDesc& desc, std::string* out_error = nullptr);
     void clear_custom_material_shader(uint32_t slot_id);
     bool has_custom_material_shader(uint32_t slot_id) const noexcept;
     ```
   - **MSL Contract (`desc.msl_source`)**:
     ```metal
     T1CustomSurface eval_custom_surface(T1CustomVertexIn vin, constant T1FrameUbo& ubo,
                                         constant T1CustomUserParams& params,
                                         texture2d<float, access::sample> custom_tex, sampler samp);
     // Required when mode == T1CustomMaterialMode::CustomBsdf:
     float3 eval_custom_bsdf(T1CustomVertexIn vin, T1CustomSurface s, T1LightSample light,
                             float3 V, constant T1FrameUbo& ubo, constant T1CustomUserParams& params);
     ```
   - **GLSL 460 Contract (`desc.glsl_source`, Linux Vulkan)**:
     ```glsl
     // Helper `t1_default_custom_surface()` initializes all T1CustomSurface fields.
     T1CustomSurface eval_custom_surface(T1CustomVertexIn vin, T1FrameUbo ubo,
                                         T1CustomUserParams params, sampler2D custom_tex);
     // Required when mode == T1CustomMaterialMode::CustomBsdf:
     // `light` provides L, L_spec, radiance, shadow_vis, thickness_m, source_radius_m, dist_m, is_directional.
     vec3 eval_custom_bsdf(T1CustomVertexIn vin, T1CustomSurface s, T1LightSample light,
                           vec3 V, T1FrameUbo ubo, T1CustomUserParams params);
     ```
   - Optional `#define T1_HAS_CUSTOM_AMBIENT 1` + `eval_custom_ambient(...)` overrides hemisphere ambient on both backends. Invalid MSL/GLSL fails closed (`return false`), writes exact compiler diagnostics to `*out_error` and `last_error()`, preserves active pipelines, and emits `0` GPU validation errors.

6. **Extended Custom Full-Screen Post-Process Pass (`use_extended_context`), Translucent `AlphaBlend`/`WeightedOit`, & Anti-Aliasing (`Fxaa`/`Taa`) (`ae/gfx/t1_types.hpp`, `t1_metal.hpp`, `t1_renderer.hpp`)**:
   - `T1CustomFullscreenPassDesc` supports both `msl_source` and `glsl_source`, `T1CustomFullscreenStage::{PostTonemapBeforeUi, PreTonemapHdr}`, and `bool use_extended_context = false;`.
   - Both `T1MetalRenderer` and `T1Renderer` (T1/T2/T3) expose `set_custom_fullscreen_pass`, `clear_custom_fullscreen_pass`, `has_custom_fullscreen_pass`, and `set_custom_fullscreen_params`, always executing **before** Pass 4 2D UI compositing so UI glyphs stay unmodified and razor-sharp.
   - **GLSL 460 Fullscreen Contract (`desc.glsl_source`, Linux Vulkan)**:
     - Standard (`use_extended_context == false`): `vec4 eval_custom_fullscreen(vec2 uv, sampler2D source_color, sampler2D depth_tex, T1FrameUbo ubo, T1CustomUserParams params)`
     - Extended (`use_extended_context == true`): `vec4 eval_custom_fullscreen_ex(T1FullscreenContext ctx, T1FrameUbo ubo, T1CustomUserParams params)` with `source_color`, `depth_tex`, `local_shadow_atlas`, `sun_shadow_tex`, `local_shadow_views[]`, `ls_light_map[]`, `ls_header`, `lights[]`, `ubo`, and `user_params` in scope.
   - **MSL Extended Fullscreen Contract (`desc.msl_source`, macOS Metal)**: `float4 eval_custom_fullscreen_ex(T1FullscreenContext ctx, constant T1FrameUbo& ubo, constant T1CustomUserParams& params)` where `ctx` provides `uv`, `source_color`, `depth_tex`, `local_shadow_atlas`, `sun_shadow_tex`, `local_shadow_views`, `local_shadow_view_count`, `local_shadow_table`, `lights`, `light_count`, `linear_samp`, `nearest_samp`.
   - **Metal Translucent & Anti-Aliasing**: `T1MetalRendererConfig::aa_mode` (`T1AntiAliasingMode::{None, Fxaa, Taa}`) and `set_aa_mode(...)`, plus `T1BlendMode::{AlphaBlend, WeightedOit}` translucent rendering on Metal (`T1PbrMaterial::blend_mode` / `T1CustomMaterialShaderDesc::blend_mode`).

7. **8-Bone Vertex Skinning & Deterministic Morph Targets / Blendshapes (`ae/gfx/t1_types.hpp`, `t1_metal.hpp`, `t1_renderer.hpp`, `ae/geo/gltf_importer.hpp`)**:
   - **8-Bone Skinning**: `T1SkinBindVertex8` (128B, `alignas(16)`, `joints[4]` + `joints_hi[4]`, `weights[4]` + `weights_hi[4]`, `T1SkinBindVertex8::from_4bone(...)`) registered via:
     ```cpp
     uint32_t register_skinned_mesh_8(const T1SkinBindVertex8* bind_verts, uint32_t vert_count,
                                      const uint32_t* indices, uint32_t index_count,
                                      uint32_t bone_count, std::string* out_error = nullptr);
     ```
     Existing 4-bone `register_skinned_mesh(...)` remains 100% source-compatible and 0-bit DQS identical (`weights_hi == 0`). GPU compute normalizes non-zero weights (`sum > 1e-8`), selects the highest-weight joint as the reference quaternion hemisphere, aligns all 8 dual quaternions to avoid antipodal collapse, and orthonormalizes the blended dual quaternion.
   - **Morph Targets / Blendshapes (Up to `T1_MAX_MORPH_TARGETS = 64` per Mesh)**:
     ```cpp
     // T1MorphDelta (48B, alignas(16)): delta_pos[4], delta_normal[4], delta_tangent[4]
     // T1MorphTargetDesc: const T1MorphDelta* deltas; uint32_t vertex_count;
     bool     set_mesh_morph_targets(uint32_t mesh_id, const T1MorphTargetDesc* targets,
                                     uint32_t target_count, std::string* out_error = nullptr);
     uint32_t mesh_morph_target_count(uint32_t mesh_id) const noexcept;
     // Per-frame weights on T1MetalFrameRecorder / T1FrameRecorder:
     void     set_skinned_morph_weights(uint32_t mesh_id, const float* weights, uint32_t count);
     void     set_skinned_morph_weights(uint32_t mesh_id, std::span<const float> weights);
     ```
     Active morph targets (`abs(w_m) > 1e-7`) are evaluated in single-pass GPU compute **immediately before** 8-bone DQS into the unified deformed `ReifyVertex` buffer, so CSM shadows, local 64-tile PCSS shadows, PBR / `CustomBsdf`, translucent passes, and `vision-sheet` / `why-invisible` automatically reflect facial/blendshape deformations with zero duplicate passes.
   - **glTF 2.0 / GLB Import (`ae::geo::importGltfFile`)**: Automatically parses optional `JOINTS_1` + `WEIGHTS_1` (joint 8-weight sum normalization + bounds checks) and primitive `targets` (`POSITION`, `NORMAL`, `TANGENT` + mesh default `weights`), remapping them losslessly through `meshoptimizer` and binding them directly in `scene_manifest` skinned GLB loading.

### 6.14 Pure Mathematical Kinematics API (`ae/anim/kinematics.hpp`)

All five kinematics primitives live in `ae::anim` (`#include "ae/anim/kinematics.hpp"`, linked via `ae_anim`), use zero `libm` transcendental calls (`ae::core::det_math` / `ae::anim::det*` only), perform zero heap allocations in hot-path solvers, and guarantee 0-bit cross-ISA determinism (`x86_64` Clang 18 / GCC 13 == `ARM64` AppleClang).

1. **Root-Motion Trajectory, Contact-Phase Intervals & Proportional Limb Retargeting (`MotionClip`, `RetargetProfile`, `Retargeter`, `retargetPose`)**:
   - `MotionClip` stores deterministic root trajectory samples (`RootMotionSample`: `timeSec`, 3D `position`, `yawRad`), end-effector contact-phase windows (`ContactPhaseInterval`: `effectorBone`, `[tStartSec, tEndSec]`, $C^1$ `blendInSec`/`blendOutSec` ramps, `localAnchorOffset`), and up-to-64-bone `MotionClipKeyframe` poses.
   - `RetargetProfile::buildFromRigs(sourceRig, targetRig, limbSpecs, limbCount, maxBoneStretchRatio)` computes exact proportional segment ratios (`rootTranslationScaleXZ`, `pelvisHeightScale`, per-limb `limbScaleRatio`) across arbitrary skeleton proportions (e.g. `0.80x .. 1.25x`).
   - `retargetPose(sourceRig, targetRig, profile, clip, timeSec, state, outLocal, outWorld)` scales root motion and pelvis travel proportionally while pinning planted end-effectors during active contact phases (`<= 0.01 mm` contact slip) and preserving exact target bone lengths (`0` stretch when `maxBoneStretchRatio == 0.0f`).

2. **3-Axis Asymmetric Swing-Twist Joint Limits (`SwingTwistLimit`, `decomposeSwingTwist`, `clampSwingTwist`)**:
   - Decomposes any local joint rotation $q = q_{\text{swing}} \cdot q_{\text{twist}}$ around an orthonormal local frame `(twistAxis, swingAxisY, twistAxis x swingAxisY)` with exact antipodal $180^\circ$ singularity handling (`0` NaN).
   - Clamps signed axial twist to `[twistMinRad, twistMaxRad]` and swing tangent coordinates $(s_y, s_z)$ to a convex 4-quadrant asymmetric elliptical cone defined by `[swingYNegRad, swingYPosRad]` and `[swingZNegRad, swingZPosRad]` (degenerating cleanly to exact asymmetric 1-DOF hinges such as `[0, 2.5 rad]` or pure-twist joints).
   - `SwingTwistClampResult` reports `clampedQuat`, `wasClamped`, and exact geodesic `excessAngleRad` (`0.0f` when inside limits; exact $SO(3)$ clamped delta in radians when outside), and is idempotent (`< 1e-5 rad` delta on re-clamp).

3. **6-DOF End-Effector Locked Minimum-Twist Analytical 2-Bone Swivel Solver (`solveTwoBoneIk6Dof`)**:
   - Analytically solves 2-bone chains $(A \to B \to C)$ for locked 6-DOF end-effector targets `(targetWorldPos, targetWorldRot)` with pole/swivel angle control (`poleRefWorld`, `swivelAngleRad`, optional deterministic `optimizeSwivelForLimits`), smooth lower-segment axial twist distribution (`lowerTwistShare`, returning `lowerTwistShareLocalRot`), and per-joint `SwingTwistLimit`s (`rootLimit`, `midLimit`, `tipLimit`).
   - Provides both a standalone struct API `solveTwoBoneIk6Dof(const TwoBoneIk6DofInput&)` and a `RigTopology64` / `Pose64` convenience overload. Handles unreachable, collinear, zero-distance, and zero-length inputs with zero `NaN` and exact `positionErrorM` / `orientationErrorRad` diagnostics.

4. **Generalized Multi-Effector Phase-Synchronized Kinematic Socket Primitive (`PhaseSocketBinding`, `SocketTrack`, `evaluatePhaseSocket`)**:
   - Binds a reference world anchor (`bindingWorldFrame`), actor root alignment (`standAnchor` + optional `rootTrack`), a coupled articulated rigid-body trajectory (`drivenLocalTransform(u)`), and $1..8$ end-effector target sockets (`EffectorSocketDesc`: `effectorBone`, active phase window `[u0, u1]`, $C^1$/$C^2$ blend ramps, keyframed cubic Hermite / minimum-jerk or exact analytic arc `SocketTrack`).
   - `evaluatePhaseSocket(binding, u)` evaluates synchronized actor root world pose, driven rigid-body transform, and per-effector 6-DOF world IK targets with continuous $C^1$/$C^2$ transitions at any normalized phase $u \in [0, 1]$.

5. **Read-Only Kinematic Continuity & Alignment Telemetry (`KinematicDiagnostics`, `measurePoseSequence`, `motion-strip` JSON)**:
   - `measurePoseSequence(frames, frameCount, config)` accumulates pure read-only measurements over a pose/socket sequence with zero heap allocations:
     - `max_socket_gap_mm`: active-phase effector-to-socket Euclidean distance in mm.
     - `max_joint_limit_excess_rad`: worst `SwingTwistLimit` angular violation in radians.
     - `max_support_penetration_mm`: signed penetration below a support plane or height callback (`SupportHeightFn`) in mm.
     - `max_frame_snap_m_per_tick` / `max_angular_snap_rad_per_tick`: frame-to-frame linear/angular velocity discontinuity spikes.
   - `reify inspect --sheet motion-strip` emits an optional non-breaking read-only `"kinematic_diagnostics"` object in `vision_sheet.json` (`"read_only": true`) whenever skinned pose tracks are inspected. Per Reify core-purity rules, these metrics are strictly observational telemetry and never add pass/fail thresholds to `reify gate`.

### 6.15 Cut/Viscera/JIT/Formal & Causal CLI Subsystems (`cut_desc_v1.h`, `ae::anim::viscera`, `ae::jit`)

1. **Zero-Padding Relational State & Boundary Descriptor (`ae/cut_desc_v1.h`, `ae_core`)**:
   - Exposes optional plugin symbol `ae_cut_v1_entry` (`AE_CUT_DESC_VERSION_1`) describing typed state fields (`AeStateFieldDescV1`), causal channels (`AeCutChannelKindV1`), and observation ports without modifying frozen `ae/abi_v3.h` (`0` bytes changed, layout hash `0x2aef63a7477ad85e`).
   - Compiles with `-Wall -Wextra -Werror -Wpadded` clean in both C23 and C++23 with 0-bit cross-compiler/cross-ISA layout hash parity; plugins omitting `ae_cut_v1_entry` degrade honestly to `AE_CUT_CONF_OPAQUE`.

2. **Genre-Neutral Kinesthetic & Viscera Dynamics (`ae/anim/viscera.hpp`, `ae_anim`)**:
   - Five pure-math, zero-`libm`, zero-heap-allocation hot-path dynamics primitives in `ae::anim::viscera`:
     - `SubframeInputIntegrator`: Q32 subframe timestamp pre-integration `((1 - theta) * dt)`.
     - `TransitionWindowAutomaton`: Pure phase `u in [0, 1]` 64-bit channel masks, priority arbitration, and `InputHorizonBuffer` with zero-frame-latency cancel firing and `C2` inertializer sync.
     - `MomentumConservingHitstop`: Asymmetric local time-scale curves `alpha_A(s)` / `alpha_B(s)`, normal-projected damped oscillation, and exact momentum-conserving release kernel (`integral(F_release dt) == J`).
     - `InertialCameraImpulse6D`: Physics-driven 6-DOF `(J, r x J)` nonlinear asymmetric spring-damper (`zeta >= 1.0` return, `0` overshoot).
     - `ActiveRagdollImpedance`: `SO(3)` PD-impedance torque sharing `kinematics.hpp` 3-axis asymmetric `clampSwingTwist` (`0` NaN, `0` inversion).

3. **Deterministic Silicon JIT Compiler & Wavefront Multiverse (`ae/jit/jit.hpp`, `ae_jit`, `reify multiverse`)**:
   - 100% pure C++23 with **zero** external compiler/JIT dependencies (no LLVM, Cranelift, AsmJit, or WASM).
   - `Reify-IR v1` (`reify_ir.hpp`), C++23 `KernelBuilder` (`kernel_builder.hpp`), static SSA verifier (`verifier.cpp`), single-slab W^X `JitCodeSlab` (`mprotect` on Linux x86_64; `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on Apple Silicon ARM64), `Reify-Wavefront` native SIMD (`x86_64` 8-wide AVX2 / `ARM64` 4-wide NEON), and `Reify-Slack` budget tracking.
   - `CompiledBatch::compile()` + `runMultiverse()` guarantee 0-bit identical state hashes across `Interpreter`, `PortableSimd`, `NativeScalar`, and `NativeWave`, and across `x86_64` Clang 18 / GCC 13 and `ARM64` AppleClang.
   - Consumed cleanly via `find_package(Reify CONFIG REQUIRED COMPONENTS core jit)` with zero GPU/PNG/OpenSSL package probes (`Threads` only).

4. **Formal Verification & Algebraic Spacetime Causal Tools (`ae/verify/{deadline_analyzer,obligations_verifier,affine_prover,spacetime_ledger}.hpp`)**:
   - `reify deadline` (`deadline_analyzer.hpp`): Back-calculates latest feasible decision ticks (`L_safe`, `L_limit`) against deterministic branch forks with zero value scoring and positive WCET provenance checks.
   - `reify obligations` (`obligations_verifier.hpp`): Verifies future-distinction save-pair hyperproperties across history pairs and policy tapes with deterministic greedy set-cover.
   - `reify prove` (`affine_prover.hpp`): Cross-ISA 0-bit ULP Affine Smear Branch-and-Prune continuous interval prover emitting verifiable `PROVED` (exit `0`) / `VIOLATED` (exit `1`) / `UNDETERMINED` (exit `2`) JSON certificates.
   - `reify query-causal` (`spacetime_ledger.hpp`): Columnar binary spacetime ledger (`.aelg`) supporting sub-millisecond temporal onset queries, `O(1)` pre-window sensitivity rankings, and parallel-universe bifurcation maps.

### 6.16 Reify v0.3.0 Subsystems (`ae_continuum`, `ae_consensus`, `ae::sim::{chrono,crowd}`, `rig_pose_v1.h`)

1. **Continuum Substrate (`ae_continuum`, `Reify::ae_continuum` / `Reify::continuum`, `reify continuum`)**:
   - Morton-ordered `8×8×8` sparse brick grid (`brick_grid.hpp`), watertight surgical SDF matter cleavage with connected-component separation & exact mass/inertia calculation (`matter_cleave.hpp`), and scriptless KCL electrical/thermal/phase-change elemental multiphysics (`elemental_field.hpp`).
2. **Stateless Merkle-Witness Consensus & Rollback Netcode (`ae_consensus`, `Reify::ae_consensus` / `Reify::consensus`, `reify consensus`)**:
   - FIPS 180-4 SHA-256 (`sha256.hpp`), depth-16 sparse Merkle state tree (`sparse_merkle.hpp`), 3-stage fail-closed `TransitionWitnessPacket` stateless arbiter (`stateless_arbiter.hpp`), deterministic rollback timeline (`rollback_timeline.hpp`), and `CutDescV1`-driven `ObserverViewFilter` enforcing zero secret-page leakage.
3. **Reversible Integer Symplectic Time Field & Tile-Parallel Eikonal Crowd (`ae::sim::chrono`, `ae::sim::crowd`, `reify chrono-crowd`)**:
   - **`ae::sim::chrono` (`ae/sim/chrono.hpp`)**: Modular `Z / 2^64 Z` integer symplectic shear integrator with spatial `TimeDilationField` bubbles (`Sphere`/`Box`) and `ElasticSpring` couplings achieving `history_bytes() == 0` bit-exact time reversal **within its conservative integer symplectic subsystem** (arbitrary lossy/irreversible game logic still uses explicit `LSS2` snapshots or WAL tapes).
   - **`ae::sim::crowd` (`ae/sim/eikonal_crowd.hpp`)**: Deterministic tile-parallel Eikonal geodesic field + 8-sector anisotropic surround crowd (`1T == 8T == 16T` 0-bit identical).
4. **Per-Instance Rig Pose & Morph Sidecar (`ae/rig_pose_v1.h`, `0xad869175ef14be0f`) & Full-Stack Runtime Hardening**:
   - Optional plugin symbol `ae_rig_pose_v1_entry` lets multiple 3D instances share one skinned `mesh_id` while submitting independent Dual-Quaternion bone palettes and morph weights across Vulkan (`T1Renderer`) and Apple Silicon Metal (`T1MetalRenderer`) in `reify play`, `reify inspect`, and `reify vision-sheet`.
   - `PhysicsWorld::restore_snapshot` supports atomic dynamic topology rebuild (zero bytes mutated on reject) across dynamically spawned/removed bodies and characters; `TickAudioPipeline` mixes live plugin `synth_audio_block` PCM alongside cue events; `reify play` handles continuous held-key release (`WASD` / diagonal release) cleanly and resolves relative `--game` paths on both Linux and macOS.

### 6.17 Additional Public Module APIs (`ae::physics`, `ae::vfx`, `ae::world`, `ae::acoustics`, `ae::shade`)

1. **Deterministic Physics & Navigation (`ae/physics/physics_world.hpp`, `ae/physics/nav_world.hpp`, `ae_physics`)**:
   - **Strict Header Isolation**: Zero Jolt or Recast/Detour headers are exposed to game translation units; all bodies/characters use generation-tagged 8-byte POD handles (`BodyHandle`, `CharHandle`) and zero-padding POD structs (`BodyTransform`, `SweepHit`, `SurfaceHit`, `PhysicsContactEvent`, `PhysicsWorldConfig`).
   - **`PhysicsWorld`**: Call `init_physics_runtime()` once at process startup, initialize via `world.init(cfg)`, populate static geometry (`add_static_box`, `add_static_triangle_mesh`, `add_static_convex_hull`, `add_static_heightfield`, `try_build_perimeter_walls`), dynamic/kinematic bodies (`add_dynamic_box`, `add_dynamic_sphere`, `add_kinematic_box`, `remove_body`), and characters (`add_character`, `remove_character`, `try_set_character_velocity`), then step deterministically via `try_step(dt)` and inspect deterministic sorted contacts via `poll_contact_events()` / `contact_events()` or multi-hit queries via `raycast_all()` / `query_surface_multi()` / `cast_capsule_sweep()`.
   - **`NavWorld`**: Bake Recast/Detour navigation meshes via `bake_from_mesh(verts_xyz, num_verts, tris_ijk, num_tris, cfg)`, initialize deterministic `dtCrowd` via `init_crowd(max_agents)`, manage agents (`add_agent`, `set_agent_target`, `step_crowd(dt)`), and fingerprint navmesh/crowd states via `navmesh_hash_64()` / `compute_crowd_hash()`.
   - **Recommended Deterministic Snapshot Pattern**:
     ```cpp
     // Bind navmesh fingerprint so snapshot validation fails closed against topology/navmesh mismatches
     physics.set_bound_navmesh_hash(nav.navmesh_hash_64());

     // Capture unified Schema v4 snapshot (Jolt Layer A bodies + CharacterVirtual + desired_vel + dtCrowd)
     ae::physics::PhysicsSnapshot snap{};
     bool saved = physics.save_snapshot(snap, &nav);

     // Atomic restore: allow_topology_rebuild=true rebuilds added/removed bodies/characters atomically
     // with 0-bit parity; any corruption or navmesh mismatch leaves live physics & nav 100% unmodified.
     bool restored = physics.restore_snapshot(snap, &nav, /*allow_topology_rebuild=*/true);
     ```

2. **Deterministic CPU SIMD VFX (`ae/vfx/vfx_sim.hpp`, `vfx_types.hpp`, `vfx_renderer.hpp`, `vfx_why.hpp`, `ae_vfx`)**:
   - `ParticleSystemSoA`: 100,000-particle SoA pool (`add_emitter`, `update_emitter`, `trigger_burst`, `set_force_field`, `step(dt, num_threads, pool)`) with 0 runtime heap allocations per tick, 0 `libm` calls, `SIMD == Scalar` and `1T == 8T` 0-bit parity, and `state_xxh3()` fingerprinting.
   - Includes 256 Catmull-Rom/Hermite spline ribbon trails with automatic teleport discontinuity cuts, 4,096 OBB projected decals with causal provenance tags, Linux Vulkan WBOIT render pass (`vfx_renderer.hpp`), and `why_invisible_vfx` diagnostics (`vfx_why.hpp`).

3. **Procedural World Generation, `.aepak` Packaging & Streaming (`ae/world/{world_gen,aepak,streamer,spatial_index}.hpp`, `ae_world`)**:
   - `WorldGenConfig` / `GeneratedWorld` / `ZoneData` generate deterministic multi-archetype worlds (`ZoneArchetype::{Dungeon, Terraced, OutdoorArena}`) with heightfield sampling (`trySampleHeightLocal`), portal ramps, entity placement, and automated topology/slope/occlusion QA (`WorldTopologyQaReport`, `topologyHash`).
   - `.aepak` container serialization (`aepak.hpp`), spatial query index (`spatial_index.hpp`), and chunk streaming (`streamer.hpp`) provide deterministic world persistence and streaming.

4. **Physical Contact & Room Acoustics (`ae/audio/acoustics.hpp`, `ae/audio/room_acoustics.hpp`, `ae_audio`)**:
   - Namespace `ae::acoustics`: 64-byte POD `AcousticMaterial` (`tryMakeAcousticMaterial`, `makeMaterialSteel`/`Stone`/`Glass`/`Ceramic`/`Wood`/`Soil`/`Rubber`), Hertzian contact pulse excitation, dual-body 16-mode coupled-form modal resonator bank, stick-slip scrape/roll friction, 64-slot zero-allocation `MicroGrainPool`, and physics bridge (`physics_contact_bridge.hpp`, mapping `PhysicsContactEvent` -> `AcousticContactEvent`).
   - `RoomAcousticsProcessor` (`room_acoustics.hpp`): 24-tap Image-Source Early Reflections + dynamic Eyring-Sabine 8-channel unitary Hadamard FDN (`trySetRoom`, `processBlock`, `renderImpulseResponse`, `computeEyringSabineRt60`, `measureSchroederRt60`) with zero FFT, zero `libm`, and zero heap allocations in `processBlock`.

5. **In-Process Shader Hot-Reload (`ae/shade/hot_reload.hpp`, `ae_gfx`)**:
   - `ae::shade::ShaderHotReloader` compiles GLSL sources in-process to SPIR-V (`compile_glsl(name, source, ShaderStage::Compute)`), tracks transitive `#include` SHA-256 content dependencies, analyzes static SPIR-V metrics (`analyze_spirv`), and safely swaps compute `VkPipeline`s via frame-fenced `DeferredPipelineQueue`.
   - The public header `ae/shade/hot_reload.hpp` uses PIMPL and guards Vulkan/shaderc declarations so external macOS and Linux SDK consumers can `#include "ae/shade/hot_reload.hpp"` cleanly without `shaderc` headers installed.

---

## 7. 4-Zone Determinism Support Matrix (Wave R4-A Verified)

Reify enforces explicit, measured determinism boundaries across architectures and subsystems rather than making blanket claims:

| Zone | Scope & Modules | Guarantee | Measured Cross-ISA / Platform Status |
|---|---|---|---|
| **Zone A (Bit-Exact Cross-ISA)** | `core` (`det_math`, `xxh3_64`, `LSS2`, `cut_desc_v1`), `sim` (`1T == 8T`, `V3SnapshotBlob`), `ui` (`FontAtlas`, `UiTree`), `audio` (`DSP`, `RealtimeMixer`), `scene` (`GroundField`), `anim` (`DQS`, `kinematics`, `viscera`), `session` (`StepperV3`, `TapeV3`), `jit` (`Reify-IR v1` Wavefront/Interpreter), `verify` (`affine_prover`, `spacetime_ledger`, `deadline`, `obligations`) | **0-bit identical** across compilers (Clang 18, GCC 13, AppleClang), thread counts, and CPUs (zero `libm` transcendentals, `-fno-fast-math -ffp-contract=off`) | Linux x86_64 (Clang 18 / GCC 13) == macOS ARM64 (Apple M4 Max) **0-bit verified**; `_WIN32` POSIX header isolation audited (0 unguarded POSIX headers; native Windows hardware execution Not measured) |
| **Zone B (Bounded Physics/Nav Cross-ISA)** | `physics` (Jolt rigid-body/mesh/convex/heightfield + Recast/Detour navmesh) | **0-bit identical** on same ISA + compiler; bounded deterministic parity across x86_64 <-> ARM64 | 600-tick cross-ISA Jolt + Recast parity suite verified (`r4a-arm64-physics-win32`): same-ISA 0-bit match; cross-ISA drift bounded within explicit tolerance thresholds |
| **Zone C (Same-GPU Deterministic Real Render)** | `gfx` (`T1`/`T2`/`T3` Vulkan renderer + Apple Silicon native Metal `T1` backend `R4-B`, 6-channel `InspectCapture`, `CausalReverseQuery`) | **0-bit identical** across repeated renders on the same GPU/driver (`3x` repeat verified); cross-GPU differences bounded by `G4` MAE/PSNR | NVIDIA RTX PRO 6000 Vulkan 1.4 (`T1`/`T2`/`T3` + 6-channel inspect) & Apple M4 Max native Metal `T1` (`R4-B`, merged in `r5-merged`): `0` Validation errors/warnings, 3x repeat 0-bit match |
| **Zone D (OS / Wall-Clock Boundary)** | `platform` (SDL3 OS window, IME, focus), `audio_device` (`Speaker` hotplug), wall-clock pacing (`SessionV3`) | Non-deterministic OS timing is **strictly quarantined** at the input/ring boundary; once normalized into `TapeV3` (`.aei3`) + `TickAudioPipeline`, replay re-enters **Zone A (0-bit)** | Headless `--headless-window --inject-key` + `--record`/`--replay` 0-bit verified across all 5 hashes |

---

## 8. Capability-Driven Verification Policies (`ae.policy/2`) & Bundles (`ae.bundle/3`)

`reify gate` never trusts self-reported candidate claims; it independently verifies SHA-256 bindings and replays/fuzzes the plugin inside isolated `ae_plugin_worker`. Every verdict unconditionally records `"visual_quality": "not_measured"`.

### Available Capabilities (`ae.policy/2`)
`["3d_scene", "text_ui", "audio", "versus_balance", "custom_invariants", "save_migrate", "rigged_character", "3d_character"]`
- Disabled capability gates automatically report `"skipped_by_capability"`.
- **`G3` Pure Genre-Neutral Separation**: Declaring `"rigged_character"` evaluates genre-neutral motion continuity (`cancel_continuity_um <= max_cancel_um`) without requiring biped foot-slide (`ik_foot_slide_um`) or fighting-game (`hitstop_cancel_error`) fields—non-biped/non-fighting rigged games pass `G3` without genre pollution (games needing foot or combat rules enforce them via `custom_invariants`). Declaring `"audio"` without `"rigged_character"` evaluates ONLY genre-neutral audio sample-time sync (`contact_sample_offset_max`, plus `G5` LUFS/dBTP/clip/prewrite provenance) with zero combat-genre `"damage > 0 requires contact SFX"` assumptions—non-combat games with resource/score deductions and 0 audio events are never falsely rejected. Pure 2D / card / board games with `["custom_invariants", "text_ui", "audio"]` pass `G1` + `G3` + `G5` with `G2` skipped.
- Policy numeric sanity bounds are hard-enforced (`max_rgb_mae8 <= 32`, `max_penetration_mm <= 50`, `min_area_ratio in [0.01, 1.0]`, `max_area_ratio in [1.0, 10.0]`, `max_cancel_um <= 5000`, `max_sample_offset <= 480`), `G1.min_ticks >= 1`, `ae.policy/2` requires a non-empty `capabilities` array, and zero-gate policies (all gates skipped) fail closed (`gate.no_gates_executed`, `exit 1`, `0` receipts).
- **Pure Core Design Boundary (Removal of `G_GROUND`)**: `G_GROUND` (scene-semantic foot-grounding scoring) was permanently removed to preserve engine core purity and genre neutrality; AI game-building agents verify grounding, lighting, and framing directly via `reify inspect` 6-channel capture, causal reverse query (`reify.inspect_pixel/1`), `reify diff`, and rendered frames. `policy.schema.json` enforces `"additionalProperties": false`, so any legacy `G_GROUND` policy (`ae.policy/ground-1`, `"G_GROUND"` property, `"ground_contact"` capability) or `ae.ground_bundle/1` bundle is unconditionally **Fail-Closed rejected (`exit 1`, `0` receipts)**.

### Bundle Artifact Keys Reference (`ae.bundle/3` `artifacts` object)

| Artifact Key | Required When | Format & Role |
|---|---|---|
| `evidence_json` | Always | Candidate evidence JSON (`run_id`, `G1`..`G6` metrics, `state_chain_sha256`) |
| `input_tape` | Always | `.aei3` (or legacy `.aei1`) input tape replayed independently in `ae_plugin_worker` |
| `plugin_so` | Always | Compiled ABI v3 shared library (`.so` / `.dylib`), SHA-256 pinned to `plugin_sha256` |
| `config_bytes` | Optional (pinned if present) | Immutable config binary passed to `create_v3`, fuzzing, selfplay, and `G_SAVE_MIGRATE` |
| `data_pack_bytes` | Optional (pinned if present) | Immutable data-pack binary passed to `create_v3`, fuzzing, selfplay, and `G_SAVE_MIGRATE` |
| `legacy_save` | `"save_migrate"` enabled | Older-schema `LSS2` (96B header) or `LSS1` save migrated and checked for tick/state integrity |
| `reference_save` | Required with `"save_migrate"` unless `input_tape` covers `[0..legacy_saved_tick)` with matching `seed` | Native current-schema save (matching `game_id`, `config`, `data_pack`, `tick`, `seed`) for 0-bit post-migrate baseline verification; omitting both valid `reference_save` and full-prefix `input_tape` fails closed (`save_migrate.baseline_unverifiable`) |
| `frame_actual` | `"3d_scene"` enabled | Rendered frame (`.png` / `.aeraw`) verified against `frame_ref`, `frame_repeat`, and flat/gradient CE-1 |
| `frame_ref` | `"3d_scene"` enabled | Pinned reference frame (`.png` / `.aeraw`) verified against `G4.pinned_ref_frame_sha256` |
| `frame_repeat` | `"3d_scene"` enabled | Repeat-rendered frame (`.png` / `.aeraw`) required to match `frame_actual` 0-bit |
| `mesh_aemesh` | `"3d_scene"` enabled | Geometry asset (`.aemesh` / `.glb` / `.gltf`) verified for manifoldness, triangle count, skinning |
| `audio_wav` | `"audio"` enabled | 24-bit / 16-bit / 32f stereo `.wav` verified for LUFS, dBTP, DC offset, and correlation with `audio_prewrite` |
| `audio_prewrite` | `"audio"` enabled | `AEPCM32F` pre-write stereo float32 PCM verified against independent plugin replay synthesis |

### Candidate `artifacts.evidence_json` Schema & Concrete Example

`artifacts.evidence_json` carries the candidate's self-reported measurements that `reify gate` cross-checks against independent sandboxed `ae_plugin_worker` replay, fuzzing, self-play, mesh/frame/audio analysis, and HUD WCAG inspection. Only gate sections enabled by `policy.capabilities` are read, and `run_id` MUST exactly match `bundle.run_id`.

```json
{
  "run_id": "run_20261228_001",
  "G1": {
    "fuzz_ticks": 5000,
    "violations_total": 0,
    "snapshot_checks": 16,
    "snapshot_mismatches": 0,
    "live_equals_replay": true,
    "state_chain_sha256": "<64-hex sha256 from reify run --mode replay>",
    "l3_event_mask": "0x0000000000000003",
    "l3_coverage": {
      "cell_name_0": 12,
      "cell_name_1": 7
    }
  },
  "G2": {
    "max_penetration_mm": 0.0,
    "min_area_ratio": 1.0,
    "max_area_ratio": 1.0,
    "worst_pose": "bind_pose"
  },
  "G3": {
    "cancel_continuity_um": 0.0,
    "contact_sample_offset_max": 0
  },
  "G4": {
    "nan_pixels": 0,
    "inf_pixels": 0,
    "repeat_frame_mismatches": 0
  },
  "G5": {
    "hud_overlap_pairs": 0,
    "hud_out_of_safe_area": 0,
    "hud_min_wcag_contrast": 12.6
  },
  "G6": {
    "games": 32,
    "unfinished": 0,
    "deadlocks": 0,
    "p0_win_rate": 0.5,
    "median_ticks": 120
  }
}
```

- **Unconditional Root Contract**: `artifacts.evidence_json` MUST parse to a JSON object with a non-empty string `run_id` matching `bundle.run_id` regardless of `--gates` filtering or `policy.capabilities`. Every active gate (`G1..G6`) requires its corresponding non-null JSON object section in `evidence.json` with all required fields present, exact JSON types, and finite non-negative 64-bit bounds (no silent fallbacks).
- **`G1` (always active when `custom_invariants` is required by policy, declared by plugin, or a non-null `check_invariants` hook is present)**: `state_chain_sha256` (64-hex) and `l3_event_mask` (`0x`+16-hex) must match `reify run` / independent worker replay 0-bit; `l3_coverage` maps each required L3 cell name to its non-negative integer hit count (required when `policy.G1.require_all_l3_cells: true`). Policy ceilings: `G1.min_ticks` and `G1.independent_fuzz_ticks` in `[1, 100000000]`.
  - **Custom Invariants Hook Contract (Fail-Closed)**: Any plugin declaring `AE_CAP_BIT_CUSTOM_INVARIANTS` in `spec.capability_flags`, or any gate run whose `gate_policy.json` requires `"custom_invariants"`, MUST provide a non-null `AeGameV3::check_invariants` function pointer; otherwise `reify fuzz`, `ae_plugin_worker`, and `reify gate` fail closed immediately with `MISSING_CUSTOM_INVARIANTS_HOOK` (`G1 = fail`, `promotion_authorized = false`, `0` receipts).
  - **First-Step `prev` Calling Convention**: On the very first committed step (`0-based tick == 0`, producing `curr->tick == 1`), all Reify hosts (`reify fuzz`, `ae_plugin_worker`, `reify gate`, and endurance harnesses) pass `prev = nullptr` to `check_invariants(state, prev, curr, ...)`; from the second step onward (`curr->tick >= 2`), `prev` points to the immediately preceding committed `AeStepSummaryV3`.
- **`G2` (`3d_scene`)**: `max_penetration_mm` (finite `>= 0`), `worst_pose` (non-empty string or non-negative integer), and optional finite positive `min_area_ratio`/`max_area_ratio` (evaluated separately alongside independent mesh & plugin geometry probe bounds).
- **`G3` (`rigged_character` and/or `audio`)**: `cancel_continuity_um` (finite `>= 0`, required when `rigged_character` is enabled) and `contact_sample_offset_max` (non-negative integer, required when `audio` is enabled).
- **`G4` (`3d_scene`)**: `nan_pixels`, `inf_pixels`, `repeat_frame_mismatches` (evaluated separately in 64-bit against independent frame analyzer counts; zero 32-bit narrowing or wrap-summing).
- **`G5` (`text_ui` and/or `audio`)**: `audio` and `text_ui` are independently gated (`audio`-only policies require `G5.{lufs_min,lufs_max,max_dbtp,max_abs_dc}` and verify `audio_wav` + `audio_prewrite` independently without requiring `min_wcag_contrast`; `text_ui` policies require `G5.min_wcag_contrast` and check candidate + independent `hud_overlap_pairs`, `hud_out_of_safe_area`, and `hud_min_wcag_contrast` separately).
- **`G6` (`versus_balance`)**: `games`, `unfinished`, `deadlocks`, `p0_win_rate` (`[0, 1]`), and `median_ticks` (all policy bounds enforced separately against both candidate evidence and independent worker `selfplay`). Policy ceilings: `G6.min_games` and `G6.independent_verify_games` in `[1, 1000000]`; `G6.median_ticks_min/max` in `[1, 100000000]`.
- **`G_SAVE_MIGRATE` (`save_migrate`)**: Verified independently against `legacy_save` and `reference_save` (or continuous tape). Policy ceiling: `G_SAVE_MIGRATE.verify_ticks` in `[1, 10000000]`.

### Honest Asset Binding Transparency Across GPU CLI Subcommands

Every GPU-capable CLI subcommand (`reify inspect`, `reify vision-sheet`, `reify why-invisible`, `reify scan`, `reify sweep`, `reify fork-patch`, `reify play`) explicitly reports `"asset_binding"` in its JSON output so synthetic unit-cube fallbacks never masquerade as real verified scene manifests:
- `"MANIFEST_VERIFIED"` (or `"SCENE_MANIFEST"` in `reify sweep`): `--assets <manifest.json>` was parsed, schema-validated, and bound fail-closed.
- `"SYNTHETIC_UNIT_CUBE_NO_MANIFEST"` (`reify why-invisible`, `reify scan`) / `"FALLBACK_UNIT_CUBE"` (`reify inspect`, `reify vision-sheet`, `reify sweep`, `reify fork-patch`): `--assets` was omitted and synthetic unit-cube geometry was substituted strictly for diagnostic/unit-test use.
- `"NO_3D_DRAWS"` / `"UI_ONLY"` / `"CPU_ONLY_NO_GPU"` / `"NONE"`: no 3D GPU meshes were bound.

### Permanent Adversarial Counterexample Rules (Always Enforced by `reify gate`)
- **CE-1**: Solid/linear-gradient frames rejected (`visual.degenerate_flat_or_gradient_frame`) even when MAE == 0.
- **CE-2**: Low-poly cube below `G2.min_triangles` rejected (`mesh.min_triangles_violation`).
- **CE-4**: Self-copied `frame_ref` rejected against `G4.pinned_ref_frame_sha256` (`visual.ref_frame_pin_mismatch`).
- **CE-7**: Out-of-bounds policy thresholds rejected (`policy.*_out_of_bounds`).
- **Strict Fail-Closed Policy/Bundle Schema (`additionalProperties: false`)**: Any unknown policy/bundle key (including removed legacy `G_GROUND` policies, `ae.policy/ground-1`, `"ground_contact"` capability, or `ae.ground_bundle/1`) fails closed with `exit 1` and `0` receipts (`policy.additional_property_rejected`, `policy.unsupported_version`, `policy.unknown_capability`, `bundle.unsupported_version`).

---

## 9. Complete Installed Public Header Index (`include/ae/**`)

Every public header installed into `<SDK_PREFIX>/include/ae/**` is accounted for 1:1 in this index (excluding legacy/internal CLI-only headers stripped at install time: `combat_feel.hpp`, `legacy_rules_abi.h`, `rules_v2_adapter.hpp`, `ae/anim/runtime.hpp`, `ae/fd_io.hpp`, `ae/scaffolder.hpp`, `ae/verify/cli_parse.hpp`, `ae/verify/cli_registry.hpp`, `ae/verify/fork_patch.hpp`, `ae/verify/scene_manifest_gfx.hpp`, `ae/verify/sdk_build_fingerprint.hpp`, `ae/verify/sweep_cli.hpp`, `ae/verify/vision_sheet.hpp`, `ae/verify/why_causal_cli.hpp`, `ae/verify/why_invisible.hpp`):

- **`ae_core` (`Reify::core`)**:
  - `ae/abi_v2.h` — rational clock, coordinate contract, entity/HUD/contact structs, and HUD color conversion helpers.
  - `ae/abi_v3.h` — frozen ABI v3 contract (`0x2aef63a7477ad85e`, 0 implicit padding).
  - `ae/abi_v3_dispatch.hpp` — C++23 typed ABI v3 plugin dispatch and safety wrappers.
  - `ae/cut_desc_v1.h` — zero-padding relational state & channel boundary descriptor (`ae_cut_v1_entry`).
  - `ae/rig_pose_v1.h` — zero-padding per-instance DQ skin pose & morph weight sidecar (`ae_rig_pose_v1_entry`).
  - `ae/core/arena.hpp` — 64-byte aligned bump/linear arena allocator (`Arena`).
  - `ae/core/canonical_timeline.hpp` — deterministic tick/timestamp ordering and timeline cursor helpers.
  - `ae/core/cow_arena.hpp` — `CowRadixArena` zero-syscall 4 KiB sparse copy-on-write page snapshots with generation-tagged `SnapshotId` handles.
  - `ae/core/det_math.hpp` — bit-exact deterministic transcendental math (0 `libm` calls).
  - `ae/core/diagnostics.hpp` — structured diagnostics emitter (`reify.diagnostics/1`).
  - `ae/core/fixed_math.hpp` — Q16.16 / Q32.32 fixed-point arithmetic and overflow-safe saturating helpers.
  - `ae/core/ground_pass_encoding.hpp` — deterministic ground/surface pass attribute bit-packing helpers.
  - `ae/core/hash.hpp` — deterministic `xxh3_64` content hashing.
  - `ae/core/le_codec.hpp` — bounds-checked little-endian binary reader/writer (`LeReader` / `LeWriter`).
  - `ae/core/prng.hpp` — cross-ISA deterministic PCG/SplitMix64 PRNG streams.
  - `ae/core/save_format.hpp` — `LSS2` versioned save container & atomic migrate helpers.
  - `ae/core/thread_pool.hpp` — deterministic bounded-worker thread pool (`shared_deterministic_pool`, `kThreadPoolMaxWorkers = 64`).
  - `ae/core/types.hpp` — core fixed-width integer and scalar aliases.
- **`ae_sim` (`Reify::sim`)**:
  - `ae/sim/chrono.hpp` — reversible modular integer symplectic subsystem (`SymplecticReversibleSystem`).
  - `ae/sim/eikonal_crowd.hpp` — tile-parallel Eikonal geodesic surround crowd solver (`EikonalCrowdWorld`).
  - `ae/sim/parallel_worlds.hpp` — deterministic multi-world parallel stepper (`1T == 8T`).
  - `ae/sim/snapshot.hpp` — deterministic binary state snapshot ring and hash-verified save/restore helpers.
  - `ae/sim/spatial.hpp` — deterministic broad-phase grid / spatial hash queries.
  - `ae/sim/state_explorer.hpp` — `StateSpaceExplorer` parallel branch exploration with safe scratch plugin lifecycle cleanup.
  - `ae/sim/v3_branch_pool.hpp` — `V3SnapshotBlob` branch fork & parallel world pool.
  - `ae/sim/world_view.hpp` — read-only typed projection views over simulation state buffers.
- **`ae_physics` (`Reify::physics`)**:
  - `ae/physics/nav_world.hpp` — deterministic Recast/Detour navmesh and crowd wrapper.
  - `ae/physics/physics_world.hpp` — deterministic Jolt rigid-body, convex, heightfield, and raycast world.
  - `ae/physics/state_recorder.hpp` — deterministic Jolt physics snapshot/replay recorder with persistent `BodyID` mapping.
- **`ae_anim` (`Reify::anim`)**:
  - `ae/anim/anim_math.hpp` — deterministic quaternion, dual-quaternion, and TRS matrix primitives (`0` `libm` calls).
  - `ae/anim/ik_ground.hpp` — deterministic foot/surface IK target projection helpers.
  - `ae/anim/inertialize.hpp` — dead-blending / inertialization pose transition filters.
  - `ae/anim/kinematics.hpp` — proportional retargeting, asymmetric swing-twist, 6-DOF 2-bone IK, and phase sockets.
  - `ae/anim/motion.hpp` — `MotionClip` keyframe sampling, root motion extraction, and clip playback cursors.
  - `ae/anim/motion_sheet.hpp` — motion-strip diagnostic keyframe extraction and velocity continuity metrics.
  - `ae/anim/physics_contact_bridge.hpp` — deterministic animation-to-physics contact/impulse bridge.
  - `ae/anim/skeleton.hpp` — `Skeleton` hierarchy, bind-pose inverse matrices, and descendant forward kinematics.
  - `ae/anim/viscera.hpp` — subframe integrator, transition windows, hitstop, and active ragdoll impedance.
- **`ae_audio` (`Reify::audio`) & `ae_audio_device` (`Reify::audio_device`)**:
  - `ae/audio/acoustics.hpp` — deterministic distance attenuation, occlusion, and spatial acoustics.
  - `ae/audio/acoustics_sheet.hpp` — deterministic audio impulse/room-acoustics diagnostic sheet generators.
  - `ae/audio/audio_qa.hpp` — LUFS, dBTP true-peak, and DC-offset QA analyzers.
  - `ae/audio/audio_trace.hpp` — zero-allocation reverse causal `AudioTraceRing` (`reify why-silent`).
  - `ae/audio/common.hpp` — shared audio frame, bus, and sample-rate constants.
  - `ae/audio/device.hpp` — lock-free `AudioRingBuffer`, `TickAudioPipeline`, `FakeSound`, `systemSound()`, and `Speaker`.
  - `ae/audio/dsp_sfx.hpp` — pure-CPU deterministic procedural DSP sound effects synthesizer.
  - `ae/audio/mixer.hpp` — deterministic 48 kHz `RealtimeMixer` with 144-frame lookahead limiter.
  - `ae/audio/physics_contact_bridge.hpp` — deterministic physics-contact-to-audio cue bridge.
  - `ae/audio/proc_music.hpp` — deterministic procedural music sequencer and synth.
  - `ae/audio/room_acoustics.hpp` — deterministic early-reflection and room reverb solver.
- **`ae_geo` (`Reify::geo`)**:
  - `ae/geo/bc7_encoder.hpp` — deterministic CPU BC7 block compression.
  - `ae/geo/content_asset_cache.hpp` — multiprocess atomic SHA-256 content-addressed asset cache.
  - `ae/geo/cpu_renderer.hpp` — reference deterministic CPU software rasterizer for mesh/UI unit diagnostics.
  - `ae/geo/dual_contour.hpp` — sparse-brick Dual Contouring (`8x8x8` bricks, QEF solver, watertight extraction).
  - `ae/geo/geo_op.hpp` — orthogonal sculpting CSG/mesh operation DAG (`GeoOp`).
  - `ae/geo/glb_export.hpp` — deterministic binary glTF 2.0 (`.glb`) exporter.
  - `ae/geo/gltf_anim_player.hpp` — deterministic glTF TRS animation sampler and pose player.
  - `ae/geo/gltf_importer.hpp` — glTF 2.0 / GLB PBR mesh, skin, morph, and material importer.
  - `ae/geo/ktx2_loader.hpp` — KTX2 / BC7 / Zstd compressed texture loader.
  - `ae/geo/manifold_retopo.hpp` — watertight manifold validation, edge-collapse decimation, and retopology.
  - `ae/geo/math.hpp` — deterministic geometry vector, matrix, and AABB helpers.
  - `ae/geo/png_loader.hpp` — deterministic PNG RGBA8 image loader (`loadPngRgba8`).
  - `ae/geo/qa_gate.hpp` — deterministic mesh manifoldness, triangle count, and bounding-box QA evaluators.
  - `ae/geo/rigging.hpp` — deterministic skin-weight normalization, bone-palette validation, and morph target builders.
  - `ae/geo/sdf_graph.hpp` — declarative signed-distance-field evaluation DAG.
  - `ae/geo/surf_program.hpp` — deterministic procedural surface/PBR texture synthesis programs.
  - `ae/geo/uv_pbr.hpp` — deterministic UV unwrapping (`xatlas`) and PBR channel baking.
- **`ae_gfx` (`Reify::gfx`)**:
  - `ae/gfx/gpu_suballocator.hpp` — GPU TLSF suballocator for buffer/staging arenas (Vulkan-guarded).
  - `ae/gfx/inspect_causal.hpp` — `InspectCapture` and `CausalReverseQuery` (`reify.inspect_pixel/1`).
  - `ae/gfx/rhi.hpp` — zero-virtual backend-agnostic RHI device concepts and resource descriptors.
  - `ae/gfx/rhi_metal_abi.hpp` — Apple Silicon Metal T1 RHI ABI structures and command descriptors.
  - `ae/gfx/rhi_vulkan.hpp` — Linux Vulkan RHI device, queue, buffer, and image wrappers (Vulkan-guarded).
  - `ae/gfx/scene.hpp` — GPU scene packet and vertex/material layout structs.
  - `ae/gfx/sweep_renderer.hpp` — multi-view batched GPU sweep renderer (`reify sweep`, Vulkan-guarded).
  - `ae/gfx/t1_metal.hpp` — PIMPL Apple Silicon Metal T1 TBDR renderer (`T1MetalRenderer`).
  - `ae/gfx/t1_renderer.hpp` — unified Vulkan T1/T2/T3 renderer (`T1Renderer`, Vulkan-guarded).
  - `ae/gfx/t1_rhi.hpp` — generational-slot Vulkan RHI device (`T1VulkanDevice`, Vulkan-guarded).
  - `ae/gfx/t1_types.hpp` — shared `QualityTier`, `ReifyVertex`, material, light, and submission ledger types.
  - `ae/gfx/why_invisible.hpp` — GPU submission audit & occlusion/frustum root-cause classifier (`reify why-invisible`).
  - `ae/hud/sdf_hud.hpp` — SDF HUD overlay layout and GPU command bridge (`ae_gfx` HUD primitives).
  - `ae/shade/hot_reload.hpp` — PIMPL GLSL-to-SPIR-V hot-reloader and frame-fenced `DeferredPipelineQueue`.
- **`ae_scene` (`Reify::scene`)**:
  - `ae/scene/frame_packet.hpp` — pure-CPU deterministic `SceneFramePacket` builder.
  - `ae/scene/ground_field.hpp` — multi-layer `GroundField::query_surface` and `AeSupportContact`.
  - `ae/scene/renderer_bridge.hpp` — backend-neutral `SceneFramePacket` to `AeFrameRecorderV3` bridge.
  - `ae/scene/scene_abi.h` — frozen Scene ABI contract (`0xdd55abc5503b9d68`).
  - `ae/scene/skinned_actor.hpp` — deterministic `SkinnedActorInstance` pose evaluation helper.
- **`ae_ui` (`Reify::ui`)**:
  - `ae/ui/det_util.hpp` — deterministic UI color-packing (`0xAABBGGRR` / `0xRRGGBBAA`) and math helpers.
  - `ae/ui/draw_cmd.hpp` — `AeUiDrawList` and GPU-compatible 2D UI draw commands.
  - `ae/ui/font_atlas.hpp` — embedded zero-file ASCII fallback + UTF-8 TrueType MSDF/SDF `FontAtlas`.
  - `ae/ui/frame_bridge.hpp` — `UiFrameRecorderBridge` for `AeFrameRecorderV3` 2D UI submission.
  - `ae/ui/input_ui.hpp` — `UiInputState` and UTF-8 `ImeTextBuffer`.
  - `ae/ui/ksx1001.hpp` — KS X 1001 Hangul codepoint range and glyph-set tables for user-supplied fonts.
  - `ae/ui/layout.hpp` — deterministic `UiTree` box/flex layout engine.
  - `ae/ui/ui_qa.hpp` — HUD overlap, safe-area margin, and WCAG 2.1 contrast ratio evaluators.
  - `ae/ui/utf8.hpp` — bounds-checked UTF-8 decoder/encoder utilities.
- **`ae_platform` (`Reify::platform`)**:
  - `ae/platform/action_map.hpp` — deterministic physical key/mouse/gamepad `AeActionMap`.
  - `ae/platform/ui_bridge.hpp` — `dispatchHappenToUi` platform-event-to-UI adapter.
  - `ae/platform/window.hpp` — SDL3 OS `Window` (supports `headless` and `quiet` non-focus-stealing modes).
- **`ae_session` (`Reify::session`)**:
  - `ae/session/input_fate.hpp` — zero-allocation 7-stage `InputFateRing` (`reify why-ignored`).
  - `ae/session/session.hpp` — `PluginV3`, `StepperV3`, `SessionV3`, `TapeV3`, `replayTapeV3`, `recoverV3`, `proveBranchCausality`.
- **`ae_world` (`Reify::world`)**:
  - `ae/world/aepak.hpp` — deterministic `.aepak` asset container reader/writer.
  - `ae/world/common.hpp` — shared world chunk coordinate and seed types.
  - `ae/world/spatial_index.hpp` — deterministic chunk spatial index and director queries.
  - `ae/world/streamer.hpp` — deterministic chunk streaming loader.
  - `ae/world/world_gen.hpp` — deterministic chunked world and procedural terrain/placement generators.
- **`ae_vfx` (`Reify::vfx`)**:
  - `ae/vfx/vfx_renderer.hpp` — Vulkan WBOIT/decal VFX render pass (`VfxRenderer`, Vulkan-guarded).
  - `ae/vfx/vfx_sim.hpp` — deterministic 100k SIMD CPU particle, ribbon, and decal simulation (`VfxWorld`).
  - `ae/vfx/vfx_types.hpp` — GPU/CPU shared VFX particle, ribbon, and decal descriptors.
  - `ae/vfx/vfx_why.hpp` — VFX causal visibility diagnostics (`why_invisible_vfx`).
- **`ae_jit` (`Reify::jit`)**:
  - `ae/jit/compiler.hpp` — `Reify-IR v1` compiler pipeline (`x86_64` AVX2 / `ARM64` NEON + `MAP_JIT`).
  - `ae/jit/emit_arm64.hpp` — deterministic ARM64 NEON machine code emitter.
  - `ae/jit/emit_x86_64.hpp` — deterministic x86_64 AVX2 machine code emitter.
  - `ae/jit/interpreter.hpp` — bit-exact `Reify-IR v1` reference interpreter.
  - `ae/jit/jit.hpp` — top-level `ae::jit` facade and Wavefront/Slack runner.
  - `ae/jit/jit_slab.hpp` — W^X executable JIT memory slab allocator.
  - `ae/jit/kernel_builder.hpp` — typed SSA `KernelBuilder` API.
  - `ae/jit/reify_ir.hpp` — `Reify-IR v1` SSA instruction set and verifier.
- **`ae_continuum` (`Reify::continuum`)**:
  - `ae/continuum/brick_grid.hpp` — Morton `8×8×8` sparse brick grid.
  - `ae/continuum/continuum.hpp` — top-level `ae::continuum` facade.
  - `ae/continuum/elemental_field.hpp` — scriptless KCL multiphysics elemental conservation field.
  - `ae/continuum/matter_cleave.hpp` — watertight surgical SDF matter cleavage (`MatterVolume`).
- **`ae_consensus` (`Reify::consensus`)**:
  - `ae/consensus/consensus.hpp` — top-level `ae::consensus` facade.
  - `ae/consensus/rollback_timeline.hpp` — transport-agnostic in-memory rollback state kernel & `CutDescV1` observer filter.
  - `ae/consensus/sha256.hpp` — FIPS 180-4 hardware/scalar SHA-256.
  - `ae/consensus/sparse_merkle.hpp` — depth-16 sparse Merkle tree.
  - `ae/consensus/stateless_arbiter.hpp` — stateless Merkle-Witness transition arbiter.
- **`ae_verify` (`Reify::verify`)**:
  - `ae/abi.h` — ABI v1/v2/v3 compatibility aggregate header for verification tools.
  - `ae/audit_stats.hpp` — deterministic statistical summaries and latency percentiles for verification reports.
  - `ae/diff.hpp` — multi-channel causal diff engine (`reify diff`, including `ae_rig_pose_v1` comparison).
  - `ae/fuzzer_v3_mt.hpp` — multithreaded deterministic ABI v3 fuzzer (`1T == 8T == 32T`) and `ddmin` shrinker.
  - `ae/json.hpp` — deterministic strict JSON parser/serializer (`ae::Json`).
  - `ae/plugin_loader.hpp` — dynamic ABI v3 plugin loader and symbol validator.
  - `ae/sandbox.hpp` — OS resource-bounded worker process sandbox launcher (`--timeout-ms`, `--mem-limit-mb`).
  - `ae/sha256.hpp` — verification SHA-256 file/buffer digest helper.
  - `ae/verify.hpp` — core verification runner, plugin loader, and `reify gate` policy/bundle evaluators.
  - `ae/verify/affine_prover.hpp` — ULP affine smear branch-and-prune continuous prover (`reify prove`).
  - `ae/verify/anomaly_scanner.hpp` — GPU/CPU rendering anomaly scanner (`reify scan`).
  - `ae/verify/deadline_analyzer.hpp` — latest-feasible-decision deadline back-calculator (`reify deadline`).
  - `ae/verify/obligations_verifier.hpp` — future-distinction save-pair hyperproperty verifier (`reify obligations`).
  - `ae/verify/scene_manifest.hpp` — `reify.scene_manifest/1` schema loader and validator.
  - `ae/verify/spacetime_ledger.hpp` — binary columnar `.aelg` spacetime causal ledger (`reify query-causal`).

---

## 10. End-to-End Blind Agent Quickstart (Zero Engine Source Required)

```sh
SDK=/path/to/reify-r5-sdk-public

# 1. Inspect frozen ABI v3 layout & JSON schemas directly from the SDK binary
"$SDK/bin/reify" abi
"$SDK/bin/reify" schema --out /tmp/my_schemas

# 2. Scaffold a new ABI v3 project (pure component-isolated find_package, 0 source refs)
# Requesting only `core` (or `core sim geo session`) performs ZERO external package probes
# for Vulkan, Shaderc, PNG, OpenSSL, SDL3, or Jolt; pure C23 projects can link `Reify::core`.
"$SDK/bin/reify" new-game --name my_game --out /tmp/my_game --modules 'core;sim;ui;audio'

# 3. One-command build against the relocated precompiled SDK (< 3s, zero engine recompile)
"$SDK/bin/reify" build --project /tmp/my_game --sdk "$SDK" --jobs 4

# 4. Run real-time session with CLI key injection, record .aei3 tape, and verify 0-bit replay
"$SDK/bin/reify" play --game /tmp/my_game/build/bin/libmy_game.so \
  --headless-window --ticks 24 --seed 20261227 --inject-key '8:A' \
  --record /tmp/my_game/play.aei3
"$SDK/bin/reify" play --game /tmp/my_game/build/bin/libmy_game.so \
  --headless-window --replay /tmp/my_game/play.aei3

# 5. Run capability-driven verification & sealed `reify gate` receipt generation (first run PASS!)
python3 /tmp/my_game/verify.py \
  --build-dir /tmp/my_game/build \
  --reify-bin "$SDK/bin/reify" \
  --out-dir /tmp/my_game/verify_out

# 6. Inspect real Vulkan 6-channel capture + pixel causal reverse query (default 320x180; or --no-gpu diagnostics)
"$SDK/bin/reify" inspect --game /tmp/my_game/build/bin/libmy_game.so \
  --tier T1 --tick 4 --pixel 40,38 --out /tmp/my_game/inspect_out
```
