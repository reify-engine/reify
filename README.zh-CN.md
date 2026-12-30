<p align="center">
  <img src="docs/assets/reify-hero.png" alt="Reify — 面向 AI 智能体的确定性 C++23 游戏引擎。人类只管玩游戏。" width="100%">
</p>

<p align="center">
  <em>一款人类永远不必打开的游戏引擎 — 人类只管打开做好的游戏。</em>
</p>

<div align="center">

[English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

</div>

<p align="center">
  <a href="https://reify-engine.dev">reify-engine.dev</a> ·
  <a href="https://reify-engine.dev/docs/">文档与 CLI 参考</a> ·
  <a href="https://reify-engine.dev/llms.txt"><code>llms.txt</code></a> ·
  <a href="https://github.com/reify-engine/reify/discussions">Discussions</a> ·
  <a href="https://x.com/moonsunkim_1234">X (@moonsunkim_1234)</a>
</p>

---

## 缘起 — 为什么要把鼠标请出 30 GB 的游戏引擎？

拆开一套现代 `30 GB` 游戏引擎，几乎所有部件都围绕人类的两条生理约束长出来：以 `60 Hz` 刷新画面的眼睛，和以 `2 Hz` 点击鼠标的手腕。视口、位移 Gizmo、属性面板、节点图与宽容误差的浮点运算，都是为了让人类双手雕琢 `3D` 世界而打磨的优秀人体工学工具。

但让 AI 编程智能体隔着这套 UI 去构建游戏，每一步都在制造额外摩擦。天生擅长状态机、内存布局与退出码的软件，最终却不得不盯着 PNG 截图猜测网格是否穿模或音效为何丢失。

> *“如果人类永远不必打开引擎 — 而只管打开做好的游戏呢？”*

---

## 概念 — 一端是 208 字节，另一端是原生窗口

这次倒转就是 Reify **`v0.3.0`** 的全部前提。我们拆掉了全部创作窗口、Gizmo 与属性面板（`0%` 人类 GUI），也不往引擎内塞任何 LLM、提示词路由或智能体框架（`0%` 内置 AI）。留下来的是一道干净的机械边界：上游，任何编程智能体通过冻结的 `208-byte` C ABI（`ae/abi_v3.h`，布局哈希 `0x2aef63a7477ad85e`，外加可选零填充旁路契约 `ae/cut_desc_v1.h` 与 `ae/rig_pose_v1.h`）、**`29` 条命令的 `reify` CLI** 与 **`18` 个按需链接 CMake 模块**驱动一切；下游，人类玩家只面对 `Vulkan`（Linux）或 `Metal`（macOS Apple Silicon）原生系统窗口与 `48 kHz` 音频。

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

## 原理与哲学

### 1. 直接追问物理因果，而不是对着截图瞎猜

靠 PNG 截图排查物理缺陷既慢又不可靠。在 Reify 里，当模型消失、音效静默或按键无响应时，智能体直接向管线查询物理因果（`reify why-invisible`、`why-silent`、`why-ignored`、`fork-patch`、`scan`、`query-causal`）：

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

在 `v0.3.0` 中，除 Linux Vulkan 外，**macOS Apple Silicon Metal** 也原生支持 `reify play`、`reify inspect`、`reify why-invisible` 与 `reify vision-sheet` 观测真实 GPU 像素（`gpu_pixels_observed=true`；macOS `inspect` 采集 `rgba8`、`depth`、`object_id`、`shadow_mask` 4 个 GPU 通道，`Normal`/`Contact`/`Overdraw` 与 `inspect_6ch_sheet.png` 为 Linux Vulkan 专有）。正常游玩关闭探针时，额外内存为 **`0 bytes`**，帧耗时为 **`0 ms`**。

### 2. 用退出码代替客气的提示词

跨多轮会话后，提示词里的叮嘱会逐渐失效，而机械门禁不会。`reify gate` 在隔离沙箱（`ae_plugin_worker`）中依据策略和发布包执行 fail-closed 裁决，自动缩减模糊测试最小反例，并在通过时输出 `report.json` 与 **SHA-256 防篡改回执（`receipt.sha256`）**（仅作 SHA-256 摘要校验，不宣称非对称密码学数字签名）。

### 3. 把时间当作可以分叉的不可变值

标准 `<cmath>`（`libm`）在 `x86_64` 与 `ARM64` 间可能出现 1–2 ULP 偏差。Reify 在全部 **`237` 个 Zone A 仿真源文件**中禁用 `libm` 超越函数（`bash tools/lint_det_math.sh`），配合 `-ffp-contract=off -fno-fast-math`（`x86_64` 追加 `-mno-fma`），在 `4` 套工具链（`x86_64` Clang 18 Release == GCC 13 Release == Clang 18 ASan+UBSan == Apple M4 Max `ARM64` AppleClang 21 Release）上实现 **`19/19` 跨 ISA 哈希完全一致（`0` 不一致，`0-bit` 漂移）**。

写时复制状态内存池可高速分叉并行时间线（AMD EPYC 9B45 48 vCPU、Clang 18 Release、`32 MiB` 状态、`4,096` 条时间线：分支切换 `1.89 µs`，无头 CPU 吞吐 `3.40M ticks/s`），支撑 `reify explore` BFS 可达性与死锁验证以及 `reify diff` 因果回归定位。

### 4. 资产可选 & 100% SDK 通用性（`0` 个内置区域字体）

- **自带资产或零字节开局皆可**：可通过 `reify.scene_manifest/1` 加载 `GLB` 角色（8 骨骼蒙皮、64 变形目标、逐实例 `ae/rig_pose_v1.h` 姿态）、`KTX2`/`PNG` 纹理与任意 UTF-8 `.ttf` 字体；也可仅凭 C++ 参数合成网格（`ae::geo::op`）、`256-byte` 程序化 PBR 表面（`ae::surf`）、无片段步态（`ae::motion`、`ae::anim::kinematics`）、独立确定性 `48 kHz` 模态/FDN 室内声学 DSP（`ae::acoustics` — `v0.3.0` 不内置外部 WAV/OGG/MP3 文件解码器）与 `100,000` 确定性粒子（`ae::vfx`）。
- **100% SDK 通用性**：预编译 SDK 安装包内置 **`0` 个区域性 `.ttf` 字体**（`NanumGothic.ttf` 仅作为仓库内部测试夹具，不包含在发布版 SDK 中）。`ae::ui::FontAtlas` 自带零文件内置 ASCII 回退，游戏可通过 `--font <path.ttf>`、`scene_manifest.json`（`font.path`）或 `$REIFY_FONT_PATH` 传入任意 UTF-8 字体。

---

## 模块架构（`18` 个按需链接 CMake 模块）

按需声明组件（`find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)` 仅探测 `Threads`，不引入任何 GPU、音频、物理或 PNG 依赖）：

- **核心生产模块（`15` 个）**：`core`、`sim`、`session`、`physics`（Jolt v5.7.0 + Recast/Detour）、`gfx`（Linux Vulkan 1.3/1.4 + macOS Metal T1）、`geo`、`anim`、`scene`、`audio`（独立确定性 48 kHz 混音与 `ae::acoustics` DSP）、`audio_device`（`miniaudio`）、`ui`、`platform`（`SDL3` 窗口/输入/手柄/IME）、`verify`、`vfx`、`world`（另含 Linux Vulkan 可选模块 `rt_gfx`）。
  - `ae::sim::crowd`（位于 `sim`）说明：分块并行确定性 Eikonal 流场求解器支持 CPU 上 `100,000` 个智能体（`1T == 8T == 16T` 0 比特一致），而 GPU T1 渲染器的单帧实例上限默认为 `2,048`（`--max-instances` 上限为 `65,536`）。
- **独立 / 实验性原语（`3` 个模块 + 可选验证工具）**：
  - `jit`（`ae::jit`、`reify multiverse`）：零 LLVM 依赖的纯 C++23 `Reify-IR v1` SSA 校验器 + 原生 AVX2/NEON `Reify-Wavefront` JIT。
  - `continuum`（`ae::continuum`、`reify continuum`）：Morton `8x8x8` 稀疏 SDF `MatterVolume` 切割与 5 阶段 KCL `ElementalField`。
  - `consensus`（`ae::consensus`、`reify consensus`）：传输无关的内存回滚状态内核（`RollbackTimeline`）、固定长度 `SessionAnchor` 默克尔见证校验器（`StatelessWitnessVerifier`）与 `CutDescV1` 秘密状态过滤器。**不内置 OS 套接字或网络传输层。**
  - 其余独立原语：`reify prove`（ULP 仿射分支定界）、`reify query-causal`（`.aelg` 时空账本查询）、`ae::sim::chrono`（仅面向保守 `Z / 2^64 Z` 整数辛动力学的零字节时间逆转，不适用于任意有损游戏逻辑）、`ae::anim::viscera`。

---

## 30 秒上手体验

在 macOS（Apple Silicon）或 Linux（`x86_64`）上安装预编译 CLI 与可重定位 SDK：

```sh
# Homebrew（macOS Apple Silicon 与 Linux x86_64）
brew install reify-engine/tap/reify

# 或带 SHA-256 校验的独立安装脚本
curl -fsSL https://reify-engine.dev/install.sh | sh
```

生成插件脚手架、编译、录制确定性运行并通过 `verify.py`（输出 `report.json` 与 `receipt.sha256`）：

```sh
reify new-game --name my_game --out ./my_game --modules 'core;sim;ui;audio'
reify build --project ./my_game --jobs 4
EXT=$([ "$(uname -s)" = Darwin ] && echo dylib || echo so)
reify run --game "./my_game/build/bin/libmy_game.${EXT}" --mode bot --seed 42 --ticks 180 --record ./run.aei3
python3 ./my_game/verify.py
```

<details>
<summary>更习惯从源码编译？（C++23, CMake 3.24+, Ninja）</summary>

```sh
git clone --branch v0.3.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

- **面向 AI 智能体（`0` 个 HTML 标签，单次拉取）**：`curl -fsSL https://reify-engine.dev/llms.txt` — 完整 CLI、Schema 与 C ABI 契约见 [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)。
- **面向人类开发者**：全部 **`29` 条 CLI 命令**、**`18` 模块** CMake 指南及 `C23 / C++23 / Rust / Zig` `ABI v3` 绑定见 **[reify-engine.dev/docs](https://reify-engine.dev/docs/)**（离线版见 [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)）。

---

## 实测证据与坦诚边界

Reify 当前为 **`v0.3.0`** — 所有实测数字均附带硬件、负载与样本量，未测量领域均在 [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md) 透明披露：

- **已验证 Linux `x86_64` 矩阵**：`GCP g4-standard-48`（AMD EPYC 9B45 48 vCPU、NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM、Ubuntu 24.04、离屏无头 Vulkan 1.4、全部 18 模块）— `Clang 18.1.3 Release`（`117.77 s`）、`GCC 13.3.0 Release`（`118.42 s`）与 `Clang 18.1.3 ASan+UBSan`（`282.71 s`，引擎泄漏 `0`，UB `0`）均 **`74/74` CTest 通过**。离屏 `1080p` Vulkan 帧 GPU `p50 1.271 ms`（CPU 提交 `p50 0.157 ms`）。
- **已验证 macOS `ARM64` 矩阵**：Apple M4 Max（`16` 核 `ARM64`、macOS `26.6.2`、`AppleClang 21.0.0 Release`、全部 18 模块）— 原生 Metal `reify play`、`reify inspect`（4 个 GPU 通道）、`reify why-invisible`、`reify vision-sheet`；实时 `CAMetalLayer` WSI `600/600` 帧（`0` 丢帧、`0` NaN/Inf）；`ae_v03_playable_example_sdk_test` `24/24` 通过；与 Linux `x86_64` 4 路 0 比特跨 ISA 哈希 `19/19` 一致。
- **不是可视化编辑器、AI 包装壳或审美裁判**：永久保持 `0%` 人类创作 GUI、`0%` 内置 LLM 与 `0%` 审美打分（`"visual_quality": "not_measured"`）。
- **`v0.3.0` 明确未测量范围**：原生 Windows（`MSVC` / `DX12`）、移动端（`iOS`/`Android`）、主机、Linux 桌面 X11/Wayland WSI 交换链呈现、真实扬声器到麦克风空气声学、外部 WAV/OGG/MP3 解码、OS 网络套接字以及跨模型 AI 生产力 A/B 研究（[`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md)）。
- **两块表绝不混看**：离线无头仿真吞吐（`3.40M ticks/s`，AMD EPYC 9B45，Clang 18 Release，`32 MiB` 状态）与实时 GPU 渲染耗时（`1080p` 离屏 GPU `p50 1.271 ms`，RTX PRO 6000）处于不同时钟，绝不混为一谈。

---

## 链接与开源许可

- **官网与文档** — [reify-engine.dev](https://reify-engine.dev) · [文档与 CLI 参考](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **仓库规约** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **社区交流** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

由 **[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 创建 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — 采用 **[Apache-2.0](LICENSE-APACHE)** 或 **[MIT](LICENSE-MIT)** 双重开源许可。
