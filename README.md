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

Crack open a modern `30 GB` game engine and almost everything inside was shaped around two biological constraints: human eyes refreshing at `60 Hz`, and a human wrist clicking a mouse at `2 Hz`. Viewports, translation gizmos, inspector docks, node graphs, forgiving floating-point math — forty years of genuinely great ergonomic furniture built so human hands can sculpt a `3D` world.

Watching an AI coding agent try to build a game through that furniture is quietly comical. We take software that thinks natively in state machines and memory layouts, and ask it to nudge viewport gizmos — or squint at a PNG screenshot like an art appraiser trying to guess whether a character's boot sank `5 cm` into the stairs. When we actually tested vision-only inspection across `36` spotless frames, a top model earnestly reported imaginary visual bugs on `17` of them.

> *What if no human ever opens the engine — and humans only open the finished game?*

---

## The Concept — 208 Bytes on One Side, 120 fps on the Other

That small, slightly stubborn inversion is the whole premise of Reify. We stripped out every authoring window, gizmo, and inspector panel (`0%` human GUI), and resisted putting any LLM, prompt router, or agent framework inside (`0%` embedded AI). What remains is a clean mechanical boundary: upstream, any coding agent drives a frozen `208-byte` C ABI (`+ cut_desc_v1.h`) and a `26`-command `reify` CLI; downstream, a human player gets a native OS window, `Vulkan` or `Metal` rendering, and `48 kHz` spatial audio.

```text
             AI Agent  (any model · C23 / C++23 / Rust / Zig)
                                    ▼  208-byte C ABI v3 · 26 CLI Commands · JSON Schemas
  ┌─────────────────────────────────┴───────────────────────────────────────┐
  │  Reify C++23 Core  (0% Authoring GUI · 0% Embedded LLM · 0-bit Drift)   │
  │  ae::jit Wavefront · ULP prove · spacetime ledger · sandboxed `gate`    │
  └─────────────────────────────────┬───────────────────────────────────────┘
                                    ▼  Vulkan 1.3/1.4 · Metal · 48 kHz Audio
             Human Player  (native window · 60–120+ fps · keyboard / IME)
```

---

## Principles & Philosophy

### 1. Causality Over Screenshots

Playing twenty questions with a vision model over rendered PNGs is an expensive way to debug physics. When a mesh vanishes, a sound cue goes quiet, or a key press does nothing in Reify, the agent asks the pipeline for physical causality directly (`reify why-invisible`, `why-silent`, `why-ignored`, `fork-patch`, `query-causal`):

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

No squinting, no guessing — `reify query-causal` even queries `.aelg` spacetime ledgers for onset causality, sensitivity, and universe bifurcations, and when probes are off during normal play, they cost strictly **`0 bytes`** of memory and **`0 ms`** on the frame clock.

### 2. Exit Codes Over Polite Prompts

Before writing Reify, we ran **`1,397` blind coding sessions** (`Opus 5.6` and `GPT-6.3 Astra`). Building a playable combat simulation from a blank folder was the easy part (`0/19` errors). Multi-session edits were the cliff: whenever an architectural rule lived in an unread corner of the spec, agents broke it **`44/44` times** — and never once mentioned they hadn't read the whole file.

Asking an agent to "please be careful" stops working by session `2`. Instead, `reify gate` runs in an isolated sandbox, `reify deadline` and `reify obligations` enforce `cut_desc_v1.h` timing and save-pair hyperproperties, `reify prove` certifies continuous bounds via ULP affine branch-and-prune, and `reify gate` shrinks a `158`-tick bug down to a **`5`-tick counterexample in `< 1 ms`**.

### 3. Time as a Value You Can Fork

Standard `<cmath>` (`libm`) quietly disagrees by a bit or two between `x86_64` and Apple Silicon, turning cross-machine bug replays into ghost stories. Reify bans `libm` across **`157` simulation files**, giving **`0-bit` drift** across `4` toolchains (`x86_64` Clang 18 / GCC 13 / ASan+UBSan == `ARM64` AppleClang) whether you run on `1` thread or `32`.

Once time stops drifting, it behaves like an immutable value you can branch and compile. Copy-on-write arenas fork **`4,096` parallel timelines (`1.89 µs` switch)**, while `ae::jit` (`Reify-IR v1` + `Reify-Wavefront` AVX2/NEON + `Reify-Slack`, `0` LLVM deps) runs `reify multiverse` across `8,192` universes with `0-bit` cross-ISA parity.

### 4. Assets Optional (`0` Bytes Welcome)

Have `GLB` characters, `KTX2` textures, and `TTF` fonts? Load them the ordinary way. Starting in an empty folder with no Blender install and no `.wav` packs? Deterministic math and physics kernels synthesize watertight `3D` meshes, `256-byte` procedural surfaces, physics-solved locomotion (`ae::motion`, `ae::anim::kinematics`, `ae::anim::viscera`), contact-driven `48 kHz` room acoustics, and `100,000` particles straight from plain parameters.

To keep ourselves honest, we handed a fresh agent session nothing but the installed public SDK and a broken game hiding `5` compound bugs — `0` engine source reads and `0` human hints across `46` tool calls. Using the CLI probes and `reify gate`, it diagnosed and fixed all `5` and minted a signed passing receipt in **`12 min 36 s`**.

---

## Try It in 30 Seconds

Install the prebuilt CLI and relocatable SDK on macOS (Apple Silicon) or Linux (`x86_64`):

```sh
# Homebrew (macOS Apple Silicon & Linux x86_64)
brew install reify-engine/tap/reify

# Or the SHA-256-verified standalone installer
curl -fsSL https://reify-engine.dev/install.sh | sh
```

Scaffold a plugin, build it in under `1 s`, record a deterministic run, and pass the gate:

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
git clone --branch v0.2.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

A README is a front door, not a reference manual — so we put the full specs where both agents and humans can read them without friction:

- **For AI Agents (zero HTML, single fetch)**: `curl -fsSL https://reify-engine.dev/llms.txt` — or pull the entire CLI, schema, and C ABI contract in one shot via [`llms-full.txt`](https://reify-engine.dev/llms-full.txt).
- **For Humans**: Browse all `26` CLI commands (including `deadline`, `obligations`, `multiverse`, `prove`, `query-causal`), the selective `16`-module CMake guide (`COMPONENTS core` or `core jit` links `0` GPU, audio, or physics libraries), and `C23 / C++23 / Rust / Zig` `ABI v3` bindings at **[reify-engine.dev/docs](https://reify-engine.dev/docs/)** (or [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) offline).

---

## What Reify Isn't (Yet)

Reify is **`v0.2.0`** — a small, stubborn wrench built for one specific job, and very far from doing everything:

- **Not a visual editor for human artists**: If your workflow revolves around viewport gizmos, timelines, and material graphs, Unreal, Unity, and Godot are genuinely wonderful tools shaped by decades of craft — use them! Reify will stay `0%` human authoring GUI permanently.
- **Not an AI wrapper or an art critic**: Reify ships `0%` embedded LLMs and `0%` aesthetic scoring (`"visual_quality": "not_measured"`). It can prove a frame has zero NaNs and a jump never clips a wall; whether the sunset is moving or the jump feels joyful is still up to you and your agent.
- **Modest `v0.2.0` platform footprint**: Tested hard on Linux `x86_64` (`Vulkan 1.3/1.4` offscreen, `68/68` CTest suites across Clang 18 / GCC 13 / ASan+UBSan) and macOS Apple Silicon (native `Metal` + live windowing + `MAP_JIT` NEON, 4-way 0-bit parity). Native Windows (`MSVC` / `DX12`), mobile, consoles, Linux desktop windowing, and physical speaker-to-microphone room acoustics are **not built or measured yet** ([`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md)).
- **Two clocks, never mixed**: Offline headless simulation throughput (`3.40M ticks/s`) and real-time frame rendering live on separate clocks and are never conflated in our numbers.

---

## Links & License

- **Website & Docs** — [reify-engine.dev](https://reify-engine.dev) · [Docs & CLI Reference](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **Repository Specs** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **Community** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

Created by **[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — dual-licensed under **[Apache-2.0](LICENSE-APACHE)** or **[MIT](LICENSE-MIT)**.
