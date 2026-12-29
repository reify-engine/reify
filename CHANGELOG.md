# Reify Changelog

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
