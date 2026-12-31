# Reify Changelog

## [0.3.2] - 2026-12-31

Built Exclusively for AI Agents — Frozen C ABI v3 (`0x2aef63a7477ad85e`, 0 bytes changed).

### Determinism, Runtime, Verification & CLI Hardening
- **Deterministic Math & Boundary Enforcement (`ae_core`, `tools/lint_det_math.sh`)**: Eliminated remaining Zone-A `libm` `sqrt`/`cbrt`/`hypot` calls (`0` transcendental calls across `240` files and `0` Zone-A `sqrt`/`cbrt`/`hypot` calls across `153` files) and hardened the Zone-A link-time math gate.
- **Session, Replay, Save WAL & Physics Rollback (`ae_session`, `ae_physics`, `ae_core`)**: Enforced `LSS2` v2/v3 metadata split (`AE_EXEC_PAUSED`/`AE_EXEC_FINISHED` and `.hostcp` checkpoint binding fail-closed validation), stepper fencing and atomicity, pre-reserved `SessionV3` event/ring buffers, unified replay planning, immutable hot-reload, save-before-record semantics, Layer-B visual physics body isolation with contact/metadata restoration on same-topology rollback, and exact `reify play --resume-save` tick accounting.
- **Verification & CLI Contracts (`ae_verify`, `ae_consensus`, `ae_continuum`)**: Hardened `reify diff` snapshot capture and zero-step `render_tick` handling, `reify fork-patch`, `reify obligations` hash pinning and separated `state_bytes` channel, rollback step/base-tick soundness, continuum hash purity, zero-font macOS Metal `reify inspect`, and fail-closed CLI error handling across modules.

### Animation Rig Bridge (`ae_anim`, `ae_geo`)
- **Single Deterministic Rig Bridge (`ae/anim/rig_bridge.hpp`, `ae::anim`)**: Added stateless, zero-heap-allocation algebraic bridge connecting `GltfAnimPlayer` <-> `Pose64` <-> `ae/rig_pose_v1.h` (`AeRigDualQuatV1`/`AeRigFrameDescV1`), aligned `64`-bone skinning and `64`-morph caps across CPU/GPU pipelines, guarded non-finite keyframe times, aligned root `unitScale`, and enforced fail-closed validation for non-uniform scale, shear, reflection, and limit overflows.

### GPU Asset Lifecycle, VFX Sidecar ABI & Metal 3-Pass VFX Parity (`ae_gfx`, `ae_vfx`, `ae_core`)
- **Generational GPU Asset Lifecycle (`ae_gfx`)**: Added 32-bit generational GPU asset handles, 3-frame deferred GPU resource reclaim with refcounted cloned skinned/morph GPU leases, copy-on-write mesh updates, atomic UI texture replacement, and staged strict velocity cuts.
- **Pure C23 VFX Batch Sidecar (`ae/vfx_batch_v1.h`)**: Added independent zero-padding C23/C++23 sidecar contract (`ae_vfx_batch_v1_entry`, 64 B particle / 64 B ribbon vertex / 192 B decal structs) with zero changes to frozen `ae/abi_v3.h`.
- **Apple Metal 3-Pass `VfxMetalRenderer`**: Implemented native Apple Silicon Metal 3-pass VFX rendering (billboards, Catmull-Rom ribbons, Reversed-Z decals) achieving structural parity with the Linux Vulkan VFX pipeline.

### CI & Engineering Guardrails
- **Mechanical PR Size & Monolith-Growth Cap (`scripts/check_pr_size_cap.py`)**: Enforced merge-base core net LOC (`<= 1000`) and monolith-file growth (`<= 300` net lines for files `> 150 KiB`) caps in CI `lint`, alongside 2-tier `gate/merge` verification and the 6-case twin-mutant verifier suite.

## v0.3.0 (2026-12-30)

Built Exclusively for AI Agents — Frozen C ABI v3 (`0x2aef63a7477ad85e`, 0 bytes changed vs `v0.2.0`).

### New Engine Modules, Sidecar Contracts & Subsystems (18 Unified SDK Modules)
- **Per-Instance Rig Pose & Morph Sidecar (`ae/rig_pose_v1.h`, `ae_core`)**: Independent zero-padding C23/C++23 sidecar contract (`ae_rig_pose_v1_entry`, layout hash `0xad869175ef14be0f`, `-Wpadded -Werror` clean) enabling multiple actors sharing a single skinned `mesh_id` to submit independent Dual-Quaternion bone palettes (`curr`/`prev`), `(clip_index, phase_q32)` overrides, and morph target weight vectors on both Linux Vulkan and macOS Metal.
- **Native macOS Apple Silicon Metal Visual CLI (`ae_gfx`, `ae_verify`)**: `reify play`, `reify inspect` (4 GPU channels: `rgba8`, `depth`, `object_id`, `shadow_mask`), `reify why-invisible`, and `reify vision-sheet` now observe live GPU pixels (`gpu_pixels_observed=true`) natively on macOS Metal with `ae/rig_pose_v1.h` skinning and morph support. (Linux Vulkan adds `Normal`, `Contact`, `Overdraw` channels, `inspect_6ch_sheet.png`, and GPU `scan`/`sweep`/`fork-patch`; macOS `reify scan` reports `"asset_binding": "CPU_ONLY_NO_GPU"`.)
- **`ae::continuum` (`Reify::ae_continuum` / `Reify::continuum`, Standalone/Experimental)**: Morton `8x8x8` sparse brick-mapped SDF `MatterVolume` with watertight blade/sphere cleavage (`nm=0`, `open=0`), checkerboard saddle resolution, fragment assembly, and 5-stage KCL `ElementalField` conservation propagation (`reify continuum`).
- **`ae::sim::chrono` & `ae::sim::crowd` (`ae_sim`, `reify chrono-crowd`)**:
  - `ae::sim::chrono` (Standalone/Experimental): Exact zero-byte-history time reversal strictly for conservative modular integer symplectic dynamics in `Z / 2^64 Z` (does not apply to arbitrary lossy or branching game logic).
  - `ae::sim::crowd`: Tile-parallel deterministic anti-diagonal Fast-Sweeping Eikonal flow-field solver (`|grad T| = C`) with 8-octant surround occupancy and dynamic breach rerouting (`1T == 8T == 16T` 0-bit parity; scales to `100,000` CPU agents, while GPU T1 rendering defaults to `2,048` instances / `65,536` `--max-instances` ceiling).
- **`ae::consensus` (`Reify::ae_consensus` / `Reify::consensus`, Standalone/Experimental)**: Transport-agnostic in-memory rollback state kernel (`RollbackTimeline`), compact `SessionAnchor` Merkle-Witness verifier (`StatelessWitnessVerifier`), and `CutDescV1`-driven `ObserverViewFilter` enforcing 0-bit secret state isolation (`reify consensus`). No OS socket or network transport layer is bundled.
- **Playable Full-Stack SDK Reference Sample (`examples/v3_playable_3d/`)**: Pure out-of-tree `AeGameV3` consumer exercising `WASD`/`Space`/`1`/`R` live play, `PhysicsWorld` snapshot persistence + lifetime `remove_body`, `MatterVolume` cleavage + `EikonalCrowdWorld` rerouting, shared-mesh `rig_pose_v1.h` actors, zero-`libm` live `synth_audio_block`, `cut_desc_v1.h` `SECRET_STATE` isolation, and WCAG-passing 2D HUD.

### New CLI Subcommands (29 Total: 12 Built-in + 17 Registered)
- `reify continuum`: Morton `8x8x8` sparse continuum surgical cleavage (`--cleave-check`) and 5-stage KCL conservation field (`--field-chain`, `reify.continuum/1`).
- `reify chrono-crowd`: Reversible modular symplectic verification (`--verify-reversal`) and deterministic Eikonal surround crowd verification (`--verify-crowd`).
- `reify consensus`: Stateless Merkle-Witness self-test (`--self-test`), tamper audit (`--tamper-audit`), and in-memory rollback simulation (`--rollback-sim`, `reify.consensus/1`).

### SDK Universality, Input & Verification Hardening
- **100% SDK Universality (Zero Bundled Fonts)**: Excluded `NanumGothic.ttf` (repository test-only fixture) and legacy transition headers (`combat_feel.hpp`, `legacy_rules_abi.h`, `rules_v2_adapter.hpp`) from installed SDKs. `ae::ui::FontAtlas` provides a zero-file embedded ASCII fallback; pass any UTF-8 `.ttf` via `--font <path.ttf>`, `scene_manifest.json` (`font.path`), or `$REIFY_FONT_PATH`.
- **Expanded Input & CLI Controls**: Added `--relative-mouse` and canonical `Shift`/`RShift` + Gamepad (`PadSouth`..`PadRightTrigger`) default `AeActionMap` bindings in `reify play`, plus `--config`/`--seed` forwarding across causal diagnostics.
- **MCP Adapter (`adapters/mcp/`)**: Bumped to `0.3.0`, fixed `reify gate` receipt collection (`report.json` + `receipt.sha256`), wired `--config`, `--seed`, `--font`, and `--relative-mouse`, and exposed all 29 CLI subcommands 1:1 as 29 MCP tools.
- **Verification Matrix**: `74/74` CTest PASS across Clang 18 Release, GCC 13 Release, and Clang 18 ASan+UBSan on Linux `x86_64`, `0` `libm` transcendental calls across `237` Zone A files (`tools/lint_det_math.sh`), and `19/19` 4-way 0-bit cross-ISA hash matches against Apple M4 Max `ARM64` (`docs/UNMEASURED_v0.3.0.md`).

## v0.2.0 (2026-12-29)

Built Exclusively for AI Agents — Frozen C ABI v3 (`0x2aef63a7477ad85e`, 0 bytes changed).

### New Engine Module & Subsystems (16 Unified SDK Modules)
- **`ae::jit` (`Reify::ae_jit` / `Reify::jit`, `include/ae/jit/*.hpp`, `lib/libae_jit.a`)**: Pure C++23 deterministic silicon JIT compiler with zero external compiler dependencies (no LLVM, Cranelift, AsmJit, or WASM). Ships `Reify-IR v1` SSA verifier, C++23 `KernelBuilder`, single-slab W^X `JitCodeSlab` (`mprotect` on Linux x86_64; `MAP_JIT` + icache invalidation on Apple Silicon ARM64), `Reify-Wavefront` native SIMD (`x86_64` 8-wide AVX2 / `ARM64` 4-wide NEON), and `Reify-Slack` budget accounting with 0-bit parity between `Interpreter`, `PortableSimd`, `NativeScalar`, and `NativeWave`.
- **`ae/cut_desc_v1.h` (`ae_core`)**: Independent zero-padding C23/C++23 relational state & channel boundary descriptor (`layout_hash = 0x00b785ba8dc37f7a`) exposed via optional `ae_cut_v1_entry` symbol (0 modifications to frozen `ae/abi_v3.h`).
- **`ae::anim::kinematics` (`ae/anim/kinematics.hpp`, `ae_anim`)**: Pure mathematical kinematics primitives — root-motion & contact-phase proportional limb retargeting, 3-axis asymmetric swing-twist joint limits, 6-DOF end-effector locked analytical 2-bone swivel IK, generalized multi-effector phase-synchronized kinematic sockets, and read-only kinematic continuity telemetry for `motion-strip`.
- **`ae::anim::viscera` (`ae/anim/viscera.hpp`, `ae_anim`)**: Five genre-neutral, zero-`libm`, zero-heap-allocation hot-path dynamics primitives (`SubframeInputIntegrator`, `TransitionWindowAutomaton`, `MomentumConservingHitstop`, `InertialCameraImpulse6D`, `ActiveRagdollImpedance`).

### New CLI Subcommands (26 Total: 12 Built-in + 14 Registered)
- `reify deadline` (`ae/verify/deadline_analyzer.hpp`): Latest-feasible-decision deadline back-calculator (`L_safe`, `L_limit`, `reify.deadline/1`, 0% value scoring).
- `reify obligations` (`ae/verify/obligations_verifier.hpp`): Future-distinction save-pair hyperproperty verifier & greedy set-cover (`reify.obligations/1`, 0% value scoring).
- `reify multiverse` (`ae::jit`): Compiles and executes `N` `Reify-IR v1` code variants x `M` parallel universes via `Reify-Wavefront` + `Reify-Slack` (`reify.multiverse/1`).
- `reify prove` (`ae/verify/affine_prover.hpp`): Cross-ISA 0-bit ULP Affine Smear Branch-and-Prune continuous formal verifier (`reify.prove/1`).
- `reify query-causal` (`ae/verify/spacetime_ledger.hpp`): Sub-millisecond temporal causal queries, `O(1)` pre-window sensitivity rankings, and parallel-universe bifurcation maps on binary columnar spacetime ledgers (`.aelg`, `reify.query_causal/1`).

### SDK & Verification
- Unified `ReifyConfig.cmake`, `ae_factory.cmake`, `reify modules`, `reify new-game`, `reify plan`, `reify build`, `modules.schema.json`, and `game.spec.schema.json` to recognize `jit` (`Reify::ae_jit` / `Reify::jit`) with component-isolated `Threads`-only discovery (0 Vulkan/PNG/OpenSSL probes for `core` or `core jit`).
- Expanded `tools/lint_det_math.sh` to enforce 0 `libm` transcendental calls across `157` files in `engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx,jit}`.
- Verified `68/68` CTest PASS across Clang 18 Release, GCC 13 Release, and Clang 18 ASan+UBSan plus 4-way 0-bit cross-ISA parity (`x86_64` x3 == Apple Silicon `ARM64`).

## v0.1.0 (2026-12-29)
- Initial open-source relocatable precompiled AI-only SDK release with frozen C ABI v3 (`0x2aef63a7477ad85e`), 15 unified selective-link modules, 8-bone skinning + 64 morph targets, runtime custom GLSL/MSL shaders, adaptive local shadow atlas + area lights + 16-tap PCSS, live voice DSP shaping, and cross-ISA Zone A 0-bit determinism.
