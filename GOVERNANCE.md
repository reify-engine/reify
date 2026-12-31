# Reify Project Charter & Governance

Reify is a **pure engineering, 100% deterministic, zero-GUI C++23 game engine** built so that any external AI agent — regardless of model family — can materialize a game specification into an optimized native executable and verify every physical, behavioral, and regression invariant mechanically.

This document defines Reify's **non-negotiable scope boundaries**, **4-Zone Determinism contract**, and **RFC & maintainer governance protocol**.

---

## 1. The Five Constitutional Axioms

Every architectural decision, pull request, and RFC is evaluated against five immutable axioms:

1. **AI-Agent-Only User Axiom (0% Human Authoring GUI)**
   - The sole user of the Reify engine is an AI agent operating through deterministic CLI commands, frozen C23/C++23 ABIs, and JSON Schemas.
   - `engine/` contains **zero** human-facing authoring tools: no GUI editors, scene viewports, property inspectors, interactive debug consoles, or manual approval wizards.
   - *Finished games* built with Reify are played by humans — player-facing windows (`ae::platform`), real-time rendering (`ae::gfx`), 48 kHz audio (`ae::audio_device`), and UTF-8/Hangul UI (`ae::ui`) remain first-class runtime modules.
2. **Model-Agnostic Pure Substrate (Engine as Tool, Not AI)**
   - Reify is a deterministic tool invoked by AI agents, never an AI system itself.
   - Zero LLM SDKs, model routers, prompt templates, or multi-agent orchestrators live inside Reify. Any model or external automation pipeline must get identical bit-exact results for identical inputs.
3. **Bit-Exact Determinism & Mechanical Extremal Optimization First**
   - Pure computer-science optimization (memory layout, lock-free/work-stealing parallelism, CoW branching, GPU-driven rendering, deterministic DSP/geometry/VFX, strict IEEE-754 arithmetic) takes absolute priority over wrapping stochastic generative models.
4. **Zero-Bloat Selective Modularity & Single-Source Parity**
   - External games link strictly the modules they declare (`find_package(Reify 0.2 CONFIG REQUIRED COMPONENTS ...)`), emitting `0` symbols from unrequested modules.
   - Preview sheets, headless replays, hot-swapped plugins (`.so`/`.dylib`), and static monolithic shipping binaries (`AE_LINK_MODE_MONOLITHIC=1`) execute the exact same materials, shaders, and rule code with `0-bit` state parity.
5. **Value Lives Outside the Engine; Invariants Are Enforced Inside**
   - Fun, aesthetics, pacing, and artistic taste are decided outside Reify. All diagnostic outputs unconditionally emit `"visual_quality": "not_measured"`.
   - Once contracts, invariants, and numeric gates are specified in `ae.policy/2`, `reify gate` enforces them mechanically in an isolated worker (`ae_plugin_worker`) and rejects violations with `ddmin`-minimized `.aei3` counterexamples.

---

## 2. Explicit Out-of-Scope Cut List (Permanently Excluded from `engine/`)

To prevent feature creep and legacy bloat, the following categories are **permanently out of scope** for the Reify core repository:

| Excluded Category | Rationale |
|---|---|
| **Human Authoring GUIs & Editors** | Editors, gizmos, node-graph UIs, debug overlays, and approval wizards violate Axiom 1. |
| **LLM Orchestrators & Model Wrappers** | Agent loops, model routing, and prompt pipelines belong in external caller systems (Axiom 2). |
| **Generative-AI Post-Processing Wrappers** | Non-deterministic mesh/texture/audio patch-up wrappers undermine determinism and pure procedural/PBR engineering (Axiom 3). |
| **AI Convenience "Training Wheels"** | High-level room/camera/layout preset helpers (e.g., `ae_layout_kit`-style wrappers) become liabilities as AI models improve. Core exposes composable low-level primitives instead. |
| **Genre-Hardcoded Rules & Aesthetic Graders** | Semantic/taste scorers (such as foot-grounding graders, combat-only `"damage > 0 requires SFX"` checks, or hardcoded fantasy weapon/material presets) violate genre neutrality. |
| **Storefront SDKs & Platform Packaging Bloat** | Store APIs (Steam, App Store, consoles), notarization, and installer builders belong in external release adapters outside `engine/`. |
| **Copyleft / Proprietary Engine Contamination** | Zero GPL/LGPL/AGPL third-party dependencies, zero Unity/Unreal/Blender code or compatibility layers, and zero unverified assets (`PROVENANCE.tsv` audited in CI). |

---

## 3. Four-Zone Determinism Specification

Reify replaces vague "global determinism" claims with four explicit, measured zones (see `docs/REIFY_SDK.md` Section 7 and `docs/UNMEASURED_v0.3.2.md`):

| Zone | Modules & Scope | Guarantee | Enforcement |
|---|---|---|---|
| **Zone A — Bit-Exact Cross-ISA CPU** | `core` (`det_math`, `xxh3_64`, `LSS2`, `cut_desc_v1.h`), `sim` (`CowRadixArena`, `IncrementalMerkleStateHasher`, `ae::sim::spatial`), `ui`, `audio` (48 kHz DSP, `ae::acoustics`), `scene`, `anim` (`ae::motion`, `ae::anim::kinematics`, `ae::anim::viscera`), `session` (`StepperV3`, `TapeV3`), `geo::op` & runtime loaders (`gltf`/`ktx2`/`png`), `vfx` CPU SIMD, `jit` (`Reify-IR v1` Wavefront/Slack), `verify` (`affine_prover`, `spacetime_ledger`, `deadline_analyzer`, `obligations_verifier`) | **0-bit identical** across `x86_64 AVX2 (-mno-fma)` and `ARM64 NEON`, across `Clang` and `GCC`, across `1T` and `N-T`, and between dynamic plugins and `AE_LINK_MODE_MONOLITHIC=1`. | CI blocks merge on `tools/lint_det_math.sh` (`0` `libm` calls across `157` files) and cross-ISA Linux `x86_64` GCC 13 vs macOS `ARM64` Clang hash manifest comparison. |
| **Zone B — Physics/Nav & Container Integrity** | `physics` (`JoltPhysics v5.7.0` + `Recast/Detour`), `LSS2` + WAL save/migrate, `.aepak` v5 streaming | **0-bit identical** on same ISA + compiler (and rollback/multithreaded parity); cross-ISA tick parity tracked via `ae_r4a_physics_tick_parity`. Corrupt/truncated containers guarantee **0-byte live state mutation**. | Automated CTest (`ae_r4a_physics_tick_parity`, `ae_c05_schema_wal_test`, `w2_tests`, `G_SAVE_MIGRATE`). |
| **Zone C — Same-GPU Deterministic Render** | `gfx` (`T1`/`T2`/`T3` Vulkan 1.3/1.4 & Apple Silicon Native Metal `T1`), `vfx` WBOIT pass, `InspectCapture` (6-channel), `reify sweep` | **0-bit identical** across repeated renders on the same GPU & driver (`3x` repeat verified, `0` NaN/Inf, `0` Validation/Debug Layer errors). Cross-vendor GPU deltas bounded by `G4` MAE/PSNR tolerances. | GPU validation suites (`--validate` / `MTL_DEBUG_LAYER=1`) and `SubmissionLedger` strict fail-closed checks. |
| **Zone D — Wall-Clock, OS & Async I/O** | `platform` (SDL3 OS window/IME/focus), `audio_device` (`Speaker` hotplug), wall-clock pacing, disk `fsync`/`pread` latency, GPU frame times | **Strictly quarantined** from Zone A gates. Reported solely as empirical distributions (`p50`/`p95`/`p99`/`max`) with hardware, load, and sample count (`n`). Once normalized into `.aei3` tapes, replay re-enters Zone A. | Isolated timing/endurance benchmarks; unmeasured hardware explicitly listed in `docs/UNMEASURED_v0.3.2.md`. |

---

## 4. Roles, Maintainers & Decision Protocol

### Roles
- **Creator & Project Lead**: **Moonsun Kim ([@moonsunkim](https://github.com/moonsunkim))** — original creator of Reify and final steward of the Five Constitutional Axioms and `ABI v3` charter.
- **Contributors (Human & AI Agents)**: Submit bug reports, deterministic counterexamples, PRs, and RFCs following `CONTRIBUTING.md`.
- **Module Reviewers**: Domain engineers responsible for reviewing changes within specific subsystems (`core/sim/session`, `gfx/vfx/metal`, `geo/anim/scene/audio`, `verify/cmake/schemas`).
- **Core Maintainers**: Hold merge authority on `main`, steward ABI v3 stability, and ratify RFCs and releases.

### Change & RFC Process
1. **Bug Fixes, Performance Improvements & Tests**: Open a PR directly with passing CI, zero sanitizer errors, and empirical verification evidence.
2. **New Modules, CLI Subcommands, Schema Changes, or Architectural Shifts**:
   - Open an `[RFC]` issue at https://github.com/reify-engine/reify/issues/new?template=04_core_proposal.yml (using `.github/ISSUE_TEMPLATE/04_core_proposal.yml`) answering all **5 Constitutional Gates**.
   - Architectural Q&A prior to drafting an RFC may be started in https://github.com/reify-engine/reify/discussions.
   - An RFC requires explicit sign-off from at least one Core Maintainer and zero unresolved Constitutional Gate objections before implementation PRs are merged.
3. **ABI v3 Compatibility Policy**:
   - Within the `0.2.x` line (and through `1.0`), `ae/abi_v3.h` (`0x2aef63a7477ad85e`) and `ae/scene/scene_abi.h` (`0xdd55abc5503b9d68`) are **strictly frozen** (`0` implicit padding bytes).
   - Extensions must be additive via sidecar contracts (such as `ae/cut_desc_v1.h` layout hash `0x00b785ba8dc37f7a`, `reify.scene_manifest/1`, or reserved causal slots without altering struct layout) or deferred to a versioned `ABI v4` RFC with atomic migration support.
4. **Honest Measurement Standard**:
   - Maintainers will reject any PR, release note, or benchmark claim that mixes Accelerated Headless (`ticks/s`) and Realtime (`ms`) metrics, omits sample counts/hardware, or claims untested platforms without updating `docs/UNMEASURED_v0.3.2.md`.
5. **Official Repository Language Policy**:
   - All commits, issues, pull requests, RFCs, code comments, and technical documentation in `reify-engine/reify` are conducted **strictly in English**. Localized entry READMEs are maintained at `README.{ko,ja,zh-CN}.md`.
