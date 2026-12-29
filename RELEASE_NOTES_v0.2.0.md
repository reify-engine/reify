# Reify v0.2.0 — Pure Deterministic C++23 Game Engine for AI Agents

**Reify v0.2.0** expands the AI-agent-only deterministic C++23 engine from 15 to **16 unified selective-link modules** and from 21 to **26 CLI commands**, while keeping frozen **`ABI v3` (`ae/abi_v3.h`, `0x2aef63a7477ad85e`) 100% unchanged (`0` bytes diff)**.

---

## Highlights of v0.2.0

### 1. Deterministic Silicon JIT (`ae::jit`, `Reify::ae_jit` / `Reify::jit`, `reify multiverse`)
- **Zero External Compiler Dependencies**: Pure C++23 `Reify-IR v1` SSA verifier, `KernelBuilder`, and single-slab W^X `JitCodeSlab` (`mprotect` on Linux `x86_64` 8-wide AVX2; `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on Apple Silicon `ARM64` 4-wide NEON) with **0** LLVM, Cranelift, AsmJit, or WASM dependencies.
- **Reify-Wavefront & Reify-Slack**: Compiles and executes `N` code variants across `M` parallel universes with canonicalized NaN outputs (`0x7FC00000u`) and **0-bit cross-ISA parity** across `Interpreter == PortableSimd == NativeScalar == NativeWave` and across `x86_64` Clang 18 == `x86_64` GCC 13 == `x86_64` ASan+UBSan == Apple Silicon `ARM64` (`MULTIVERSE_8192_STATE_HASH = 0x541b18bf45e6fab0`, `MULTIVERSE_8192_SLACK_HASH = 0x91ca7f852a49788c`).
- **Component-Isolated CMake**: `find_package(Reify 0.2 CONFIG REQUIRED COMPONENTS core jit)` probes `Threads` only (`0` Vulkan, PNG, OpenSSL, SDL3, or Jolt probes).

### 2. Pure Mathematical Kinematics & Hot-Path Dynamics (`ae::anim::kinematics`, `ae::anim::viscera`)
- **`ae::anim::kinematics`**: Root-motion and contact-phase proportional limb retargeting, 3-axis asymmetric swing-twist joint limits, 6-DOF end-effector locked analytical 2-bone swivel IK (cumulative world-scale exact), generalized multi-effector phase-synchronized sockets, and read-only kinematic telemetry for `motion-strip` (`COMBINED_SHA256 = 871e8c0d99b1362f21dee7a1335b122ef861226bd521f9eca53d6cd41fe83222`, 4-way 0-bit match).
- **`ae::anim::viscera`**: Five genre-neutral, zero-`libm`, zero-heap-allocation hot-path dynamics primitives — `SubframeInputIntegrator`, `TransitionWindowAutomaton`, `MomentumConservingHitstop`, `InertialCameraImpulse6D`, and `ActiveRagdollImpedance` (`MASTER_STATE_HASH_64 = 0x0d1753787fa7f79e`, 4-way 0-bit match).

### 3. Additive Cut Boundary Contract (`ae/cut_desc_v1.h`) & Formal / Causal CLI (26 Total Commands)
- **`ae/cut_desc_v1.h` (`ae_core`)**: Zero-padding C23/C++23 relational state & channel boundary descriptor (`layout_hash = 0x00b785ba8dc37f7a`) exposed via optional `ae_cut_v1_entry` symbol (`0` changes to frozen `ae/abi_v3.h`).
- **`reify deadline`**: Latest-feasible-decision deadline back-calculator (`L_safe`, `L_limit`, `reify.deadline/1`, 0% aesthetic/value scoring).
- **`reify obligations`**: Future-distinction save-pair hyperproperty verifier & greedy set-cover (`reify.obligations/1`, 0% value scoring).
- **`reify multiverse`**: Compiles and executes `N` `Reify-IR v1` variants x `M` universes via `Reify-Wavefront` + `Reify-Slack` (`reify.multiverse/1`).
- **`reify prove`**: Cross-ISA 0-bit ULP Affine Smear Branch-and-Prune continuous formal verifier (`reify.prove/1`) with per-op IEEE-754 rounding bounds and certified trig domain guards.
- **`reify query-causal`**: Sub-millisecond temporal causal queries, `O(1)` pre-window sensitivity rankings, and parallel-universe bifurcation maps on binary columnar `.aelg` spacetime ledgers (`reify.query_causal/1`).

---

## Verified 4-Way Cross-ISA & 68/68 CTest Matrix

> Full hardware specs, sample counts, and explicit unmeasured boundaries are published in [`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md).

- **Deterministic Math Lint**: `tools/lint_det_math.sh` PASS — **`0` `libm` calls across `157` files** (`engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx,jit}`).
- **3-Configuration Clean Matrix (Linux `x86_64`, empty `HOME`, 16 modules)**: `Clang 18.1.3 Release`, `GCC 13.3.0 Release`, and `Clang 18.1.3 ASan+UBSan` — `0` warnings (`-Werror`), **`68/68` CTest PASS (`100%`)** across all 3 configurations.
- **4-Way 0-Bit Parity (`x86_64` Clang 18 == `x86_64` GCC 13 == `x86_64` ASan+UBSan == Apple M4 Max `ARM64`)**: 100% bit-exact hashes verified across `ae::jit` (`SPECIAL_FP_HASH`, `NAN_CANON_HASH`, `MULTIVERSE_8192_STATE_HASH`, `MULTIVERSE_8192_SLACK_HASH`), `ae::anim::viscera`, `ae::anim::kinematics`, `cut_desc_v1.h`, `reify deadline`, `reify obligations`, and `reify prove` + `reify query-causal` (`combined_hash_64 = 0xa9335239474cfe67`).
- **macOS `ARM64` Signing Status**: `macos-arm64` release binaries are signed with `Developer ID Application` (Hardened Runtime, RFC3161 timestamp, `com.apple.security.cs.allow-jit` for `MAP_JIT`, and `com.apple.security.cs.disable-library-validation` for user plugin `dlopen`), verified with `codesign --verify --deep --strict` and live `reify multiverse --synthetic-bench` smoke tests. Apple `notarytool` online notarization is pending `APPLE_API_ISSUER_ID` configuration (honestly disclosed in `docs/UNMEASURED_v0.2.0.md`).

---

## Release Assets & Verification

| File | Description |
|---|---|
| `reify-v0.2.0-source.tar.gz` / `reify-v0.2.0-source.tar.zst` | Clean reproducible source archive (`git archive v0.2.0`) |
| `reify-v0.2.0-linux-x86_64-sdk.tar.gz` / `reify-v0.2.0-linux-x86_64-sdk.tar.zst` | Relocatable precompiled Linux `x86_64` SDK (all 16 modules + Vulkan T1/T2/T3) |
| `reify-v0.2.0-macos-arm64-sdk.tar.gz` / `reify-v0.2.0-macos-arm64-sdk.tar.zst` | Relocatable precompiled macOS `ARM64` SDK (Developer ID signed with `allow-jit`, Native Metal T1 + all 16 modules) |
| `SHA256SUMS.txt` | Cryptographic SHA-256 checksums for all release artifacts |
| `PROVENANCE.tsv` | Complete third-party dependency pin and SHA-256 provenance registry |
| `UNMEASURED_v0.2.0.md` | Platform capability matrix and explicit unmeasured boundaries |

Verify the complete download set before extraction:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

---

## Creator & License

Created by **Moonsun Kim ([@moonsunkim](https://github.com/moonsunkim))** and Reify Contributors. Dual-licensed under **Apache-2.0 OR MIT** (`LICENSE-APACHE`, `LICENSE-MIT`, `COPYRIGHT`). All third-party dependencies are permissively licensed (`0` GPL/LGPL/AGPL/SSPL engine dependencies); see `THIRD_PARTY_NOTICES.md` and `PROVENANCE.tsv`.
