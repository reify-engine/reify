<p align="center">
  <img src="docs/assets/reify-hero.png" alt="Reify — A deterministic C++23 game engine for AI agents. Humans only play the game." width="100%">
</p>

<p align="center">
  <em>An engine no human ever opens — built so humans only have to open the finished game.</em>
</p>

<div align="center">

[English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

</div>

<p align="center">
  <a href="https://reify-engine.dev">reify-engine.dev</a> ·
  <a href="https://reify-engine.dev/docs/">Docs &amp; CLI Reference</a> ·
  <a href="https://reify-engine.dev/llms.txt"><code>llms.txt</code></a> ·
  <a href="https://github.com/reify-engine/reify/discussions">Discussions</a> ·
  <a href="https://x.com/moonsunkim_1234">X (@moonsunkim_1234)</a>
</p>

---

## The Spark — Why Take the Mouse Out of the Engine?

Crack open a modern `30 GB` game engine and almost everything inside was shaped around two human constraints: eyes refreshing at `60 Hz` and a wrist clicking a mouse at `2 Hz`. Viewports, translation gizmos, inspector docks, node graphs, and forgiving floating-point math are genuinely great ergonomic tools built so human hands can sculpt a `3D` world.

Asking an AI coding agent to build a game through that furniture adds friction at every step. Software that reasons natively in state machines, memory layouts, and exit codes ends up guessing from PNG screenshots whether a mesh clipped a wall or a cue dropped.

> *What if no human ever opens the engine — and humans only open the finished game?*

---

## The Concept — 208 Bytes on One Side, a Native Window on the Other

That inversion is the whole premise of Reify **`v0.3.0`**. Every authoring window, gizmo, and inspector panel is removed (`0%` human GUI), and zero LLMs, prompt routers, or agent frameworks live inside the engine (`0%` embedded AI). What remains is a clean mechanical boundary: upstream, any coding agent drives a frozen `208-byte` C ABI (`ae/abi_v3.h`, layout hash `0x2aef63a7477ad85e`, plus optional zero-padding sidecars `ae/cut_desc_v1.h` and `ae/rig_pose_v1.h`) and a **`29`-command `reify` CLI** across **`18` selective-link CMake modules**; downstream, a human player opens a native OS window with `Vulkan` (Linux) or `Metal` (macOS Apple Silicon) rendering and `48 kHz` audio.

```text
             AI Agent  (any model · C23 / C++23 / Rust / Zig)
                                    ▼  208-byte C ABI v3 · 29 CLI Commands · JSON Schemas
  ┌─────────────────────────────────┴───────────────────────────────────────┐
  │  Reify v0.3.0 C++23 Core  (0% Authoring GUI · 0% Embedded LLM · 0-bit)  │
  │  15 Core Modules + 3 Standalone/Experimental Modules · sandboxed `gate` │
  └─────────────────────────────────┬───────────────────────────────────────┘
                                    ▼  Vulkan 1.3/1.4 (Linux) · Metal (macOS) · 48 kHz Audio
             Human Player  (native OS window · keyboard / mouse / gamepad / IME)
```

---

## Principles & Philosophy

### 1. Causality Over Screenshots

Guessing physics defects from rendered PNGs is slow and unreliable. When a mesh vanishes, a sound cue goes quiet, or a key press does nothing in Reify, the agent queries physical causality directly (`reify why-invisible`, `why-silent`, `why-ignored`, `fork-patch`, `scan`, `query-causal`):

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

In `v0.3.0`, `reify play`, `reify inspect`, `reify why-invisible`, and `reify vision-sheet` observe real GPU pixels (`gpu_pixels_observed=true`) natively on **both** Linux Vulkan and macOS Apple Silicon Metal (on macOS, `inspect` captures 4 GPU channels: `rgba8`, `depth`, `object_id`, `shadow_mask`; Vulkan adds `Normal`, `Contact`, `Overdraw` and `inspect_6ch_sheet.png`). When diagnostic probes are off during normal play, they cost **`0 bytes`** of memory and **`0 ms`** on the frame clock.

### 2. Exit Codes Over Polite Prompts

Prompt reminders degrade across multi-session edits; mechanical gates do not. `reify gate` evaluates a policy and bundle inside an isolated sandbox (`ae_plugin_worker`), fails closed on ABI/replay/invariant/audio/HUD violations, shrinks failing fuzz traces to minimal counterexamples, and writes a **SHA-256 tamper-evident receipt (`receipt.sha256`)** alongside `report.json` (plain SHA-256 digest verification — no asymmetric cryptographic signing is claimed).

### 3. Time as a Value You Can Fork

Standard `<cmath>` (`libm`) can diverge by 1–2 ULPs across `x86_64` and `ARM64`. Reify enforces `0` `libm` transcendental calls across **`237` Zone A source files** (`bash tools/lint_det_math.sh`) and compiles with `-ffp-contract=off -fno-fast-math` (`-mno-fma` on `x86_64`), delivering **`0-bit` drift** across `4` toolchains (`x86_64` Clang 18 Release == GCC 13 Release == Clang 18 ASan+UBSan == Apple M4 Max `ARM64` AppleClang 21 Release, **`19/19` cross-ISA hash checks, `0` mismatches**).

Copy-on-write state arenas fork parallel timelines (`1.89 µs` branch switch and `3.40M ticks/s` headless CPU throughput on AMD EPYC 9B45 48 vCPU, Clang 18 Release, `32 MiB` state, `4,096` timelines), enabling `reify explore` BFS reachability/softlock proofs and `reify diff` causal regression localization.

### 4. Assets Optional & 100% SDK Universality (`0` Bundled Fonts)

- **Bring your own assets or start from `0` bytes**: Load `GLB` characters (8-bone skinning, 64 morph targets, per-instance `ae/rig_pose_v1.h` poses), `KTX2`/`PNG` textures, and any UTF-8 `.ttf` font via `reify.scene_manifest/1` — or synthesize meshes (`ae::geo::op`), `256-byte` procedural PBR surfaces (`ae::surf`), clip-free locomotion (`ae::motion`, `ae::anim::kinematics`), standalone `48 kHz` deterministic modal/FDN room DSP (`ae::acoustics` — external WAV/OGG/MP3 file decoding is not bundled in `v0.3.0`), and `100,000`-particle deterministic VFX (`ae::vfx`) straight from C++ parameters.
- **100% SDK Universality**: Prebuilt SDKs bundle **`0` regional `.ttf` fonts** (`NanumGothic.ttf` is strictly a repository test-only fixture and is excluded from distributed SDK installs). `ae::ui::FontAtlas` includes a built-in zero-file ASCII fallback, and games supply any UTF-8 `.ttf` font via `--font <path.ttf>`, `scene_manifest.json` (`font.path`), or `$REIFY_FONT_PATH`.

---

## Module Architecture (`18` Selective-Link CMake Modules)

Request only what you use (`find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)` probes `Threads` only — `0` GPU, audio, physics, or PNG dependencies):

- **Core Production Modules (`15`)**: `core`, `sim`, `session`, `physics` (Jolt v5.7.0 + Recast/Detour), `gfx` (Linux Vulkan 1.3/1.4 + macOS Metal T1), `geo`, `anim`, `scene`, `audio` (standalone deterministic 48 kHz mixer & `ae::acoustics` DSP), `audio_device` (`miniaudio`), `ui`, `platform` (`SDL3` window/input/gamepad/IME), `verify`, `vfx`, `world` (plus optional Linux Vulkan `rt_gfx`).
  - Note on `ae::sim::crowd` (inside `sim`): the tile-parallel deterministic Eikonal flow-field solver scales to `100,000` CPU agents (`1T == 8T == 16T` 0-bit parity), while the GPU T1 renderer defaults to `2,048` instances per frame (`--max-instances` ceiling: `65,536`).
- **Standalone / Experimental Primitives (`3` modules + optional verification tools)**:
  - `jit` (`ae::jit`, `reify multiverse`): pure C++23 `Reify-IR v1` SSA verifier + native AVX2/NEON `Reify-Wavefront` JIT (`0` LLVM dependencies).
  - `continuum` (`ae::continuum`, `reify continuum`): Morton `8x8x8` sparse SDF `MatterVolume` surgical cleavage & 5-stage KCL `ElementalField`.
  - `consensus` (`ae::consensus`, `reify consensus`): transport-agnostic in-memory rollback state kernel (`RollbackTimeline`), compact `SessionAnchor` Merkle-Witness verifier (`StatelessWitnessVerifier`), and `CutDescV1` observer secret-state filter. **No OS socket or network transport layer is bundled.**
  - Additional standalone primitives: `reify prove` (ULP affine branch-and-prune), `reify query-causal` (`.aelg` spacetime ledger queries), `ae::sim::chrono` (exact zero-byte reversal strictly for conservative modular `Z / 2^64 Z` integer symplectic systems — not arbitrary lossy game logic), and `ae::anim::viscera`.

---

## Try It in 30 Seconds

Install the prebuilt CLI and relocatable SDK on macOS (Apple Silicon) or Linux (`x86_64`):

```sh
# Homebrew (macOS Apple Silicon & Linux x86_64)
brew install reify-engine/tap/reify

# Or the SHA-256-verified standalone installer
curl -fsSL https://reify-engine.dev/install.sh | sh
```

Scaffold a plugin, build it, record a deterministic run, and pass `verify.py` (which mints `report.json` + `receipt.sha256`):

```sh
reify new-game --name my_game --out ./my_game --modules 'core;sim;ui;audio'
reify build --project ./my_game --jobs 4
EXT=$([ "$(uname -s)" = Darwin ] && echo dylib || echo so)
reify run --game "./my_game/build/bin/libmy_game.${EXT}" --mode bot --seed 42 --ticks 180 --record ./run.aei3
python3 ./my_game/verify.py
```

<details>
<summary>Prefer building from source? (C++23, CMake 3.24+, Ninja)</summary>

```sh
git clone --branch v0.3.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

- **For AI Agents (zero HTML, single fetch)**: `curl -fsSL https://reify-engine.dev/llms.txt` — or pull the entire CLI, schema, and C ABI contract in one shot via [`llms-full.txt`](https://reify-engine.dev/llms-full.txt).
- **For Humans**: Browse all **`29` CLI commands**, the **`18`-module** CMake guide, and `C23 / C++23 / Rust / Zig` `ABI v3` bindings at **[reify-engine.dev/docs](https://reify-engine.dev/docs/)** (or [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) offline).

---

## Measured Evidence & What Reify Isn't (Yet)

Reify is **`v0.3.0`** — every measured claim attaches hardware, workload, and sample count, and every unmeasured domain is explicitly disclosed in [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md):

- **Verified Linux `x86_64` Matrix**: `GCP g4-standard-48` (AMD EPYC 9B45 48 vCPU, NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM, Ubuntu 24.04, offscreen headless Vulkan 1.4, all 18 modules) — **`74/74` CTest PASS** across `Clang 18.1.3 Release` (`117.77 s`), `GCC 13.3.0 Release` (`118.42 s`), and `Clang 18.1.3 ASan+UBSan` (`282.71 s`, `0` engine leaks, `0` UB). Offscreen `1080p` Vulkan frame GPU `p50 1.271 ms` (`0.157 ms` CPU submit `p50`).
- **Verified macOS `ARM64` Matrix**: Apple M4 Max (`16`-core `ARM64`, macOS `26.6.2`, `AppleClang 21.0.0 Release`, all 18 modules) — native Metal `reify play`, `reify inspect` (4 GPU channels), `reify why-invisible`, and `reify vision-sheet`; `600/600` live `CAMetalLayer` WSI frames (`0` dropped, `0` NaN/Inf); `24/24` `ae_v03_playable_example_sdk_test` PASS; `19/19` 4-way 0-bit cross-ISA hash matches against Linux `x86_64`.
- **Not a visual editor, AI wrapper, or art critic**: `0%` human authoring GUI permanently, `0%` embedded LLMs, and `0%` aesthetic scoring (`"visual_quality": "not_measured"`).
- **Explicitly unmeasured in `v0.3.0`**: Native Windows (`MSVC` / `DX12`), mobile (`iOS`/`Android`), consoles, Linux desktop X11/Wayland WSI swapchain presentation, physical speaker-to-microphone room acoustics, external WAV/OGG/MP3 decoding, OS network sockets, and cross-model AI productivity A/B studies ([`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md)).
- **Two clocks, never mixed**: Offline headless simulation throughput (`3.40M ticks/s`, AMD EPYC 9B45, Clang 18 Release, `32 MiB` state) and real-time GPU frame rendering (`1.271 ms` GPU `p50` at `1080p` offscreen, RTX PRO 6000) live on separate clocks and are never conflated.

---

## Links & License

- **Website & Docs** — [reify-engine.dev](https://reify-engine.dev) · [Docs & CLI Reference](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **Repository Specs** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **Community** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

Created by **[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — dual-licensed under **[Apache-2.0](LICENSE-APACHE)** or **[MIT](LICENSE-MIT)**.
