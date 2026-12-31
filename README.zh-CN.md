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
  <a href="https://reify-engine.dev/play/">在线 Web 演示 (<code>/play/</code>)</a> ·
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

这次倒转就是 Reify **`v0.3.2`** 的全部前提。我们拆掉了全部创作窗口、Gizmo 与属性面板（`0%` 人类 GUI），也不往引擎内塞任何 LLM、提示词路由或智能体框架（`0%` 内置 AI）。留下来的是一道干净的机械边界：上游，任何编程智能体通过冻结的 `208-byte` C ABI（`ae/abi_v3.h`，布局哈希 `0x2aef63a7477ad85e`，外加可选零填充旁路契约 `ae/cut_desc_v1.h`、`ae/rig_pose_v1.h` 与 `ae/vfx_batch_v1.h`）、**`29` 条命令的 `reify` CLI** 与 **`18` 个按需链接 CMake 模块**驱动一切；下游，人类玩家只面对 `Vulkan`（Linux）或 `Metal`（macOS Apple Silicon）原生系统窗口与 `48 kHz` 音频。

```text
             AI Agent  (any model · C23 / C++23 / Rust / Zig)
                                    ▼  208-byte C ABI v3 · 29 CLI Commands · JSON Schemas
  ┌─────────────────────────────────┴───────────────────────────────────────┐
  │  Reify v0.3.2 C++23 Core  (0% Authoring GUI · 0% Embedded LLM · 0-bit)  │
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
reify why-invisible --game "$GAME" --target entity:513 --tier T3 --tick 122 --assets ./scene.json
# -> entity 513: 0 visible pixels — DEPTH_OCCLUDED (19,994 frags; entity 523 covers 54.8% at 1.79 m gap)
```

<p align="center">
  <img src="docs/assets/reify-causal-proof.png" alt="Reify v0.3.0 实机因果观测证物板：左侧为包含 1,032 次 3D 绘制与 34 种 PBR 材质的真实 1080p Vulkan T3 画面；右侧为 reify inspect 多通道 GPU 缓冲（Depth D32F Rev-Z、Packed ObjectID、Contact/Shadow）以及 reify why-invisible 原文 JSON 输出，证明实体 513 可见像素为 0 且被前方 1.7859 米处的实体 523 100% 深度遮挡（休眠时显存与帧耗时均为 0 B / 0 ms）。" width="100%">
</p>

在 `v0.3.0` 中，除 Linux Vulkan 外，**macOS Apple Silicon Metal** 也原生支持 `reify play`、`reify inspect`、`reify why-invisible` 与 `reify vision-sheet` 观测真实 GPU 像素（`gpu_pixels_observed=true`；macOS `inspect` 采集 `rgba8`、`depth`、`object_id`、`shadow_mask` 4 个 GPU 通道，`Normal`/`Contact`/`Overdraw` 与 `inspect_6ch_sheet.png` 为 Linux Vulkan 专有）。正常游玩关闭探针时，额外内存为 **`0 bytes`**，帧耗时为 **`0 ms`**。

### 2. 用退出码代替客气的提示词

跨多轮会话后，提示词里的叮嘱会逐渐失效，而机械门禁不会。`reify gate` 在隔离沙箱（`ae_plugin_worker`）中依据策略和发布包执行 fail-closed 裁决，自动缩减模糊测试最小反例，并在通过时输出 `report.json` 与 **SHA-256 防篡改回执（`receipt.sha256`）**（仅作 SHA-256 摘要校验，不宣称非对称密码学数字签名）。

### 3. 把时间当作可以分叉的不可变值

标准 `<cmath>`（`libm`）在 `x86_64` 与 `ARM64` 间可能出现 1–2 ULP 偏差。Reify 在全部 **`237` 个 Zone A 仿真源文件**中禁用 `libm` 超越函数（`bash tools/lint_det_math.sh`），配合 `-ffp-contract=off -fno-fast-math`（`x86_64` 追加 `-mno-fma`），在 `4` 套工具链（`x86_64` Clang 18 Release == GCC 13 Release == Clang 18 ASan+UBSan == Apple M4 Max `ARM64` AppleClang 21 Release）上实现 **`19/19` 跨 ISA 哈希完全一致（`0` 不一致，`0-bit` 漂移）**。

写时复制状态内存池可高速分叉并行时间线（AMD EPYC 9B45 48 vCPU、Clang 18 Release、`32 MiB` 状态、`4,096` 条时间线：分支切换 `1.89 µs`，无头 CPU 吞吐 `3.40M ticks/s`），支撑 `reify explore` BFS 可达性与死锁验证以及 `reify diff` 因果回归定位。

### 4. 资产可选 & 100% SDK 通用性（`0` 个内置区域字体）

- **自带资产或零字节开局皆可**：可通过 `reify.scene_manifest/1` 加载 `GLB` 角色（8 骨骼蒙皮、64 变形目标、逐实例 `ae/rig_pose_v1.h` 姿态）、`KTX2`/`PNG` 纹理与任意 UTF-8 `.ttf` 字体；也可仅凭 C++ 参数合成网格（`ae::geo::op`）、`256-byte` 程序化 PBR 表面（`ae::surf`）、无片段步态（`ae::motion`、`ae::anim::kinematics`）、独立确定性 `48 kHz` 模态/FDN 室内声学 DSP（`ae::acoustics` — `v0.3.2` 不内置外部 WAV/OGG/MP3 文件解码器）与 `100,000` 确定性粒子（`ae::vfx`）。
- **100% SDK 通用性**：预编译 SDK 安装包内置 **`0` 个区域性 `.ttf` 字体**（`NanumGothic.ttf` 仅作为仓库内部测试夹具，不包含在发布版 SDK 中）。`ae::ui::FontAtlas` 自带零文件内置 ASCII 回退，游戏可通过 `--font <path.ttf>`、`scene_manifest.json`（`font.path`）或 `$REIFY_FONT_PATH` 传入任意 UTF-8 字体。

---

## 为什么拿掉商业包装壳 — 以及为什么单靠裸写代码还不够

**非对称难度 — 刻意省略商业便利层与商店向导的原因。** 传统 `30 GB` 引擎的大半体积都是服务人类眼手的认知义肢：属性停靠栏、可视化状态图、`.meta` 资产数据库与一键上架打包向导。对 AI 编程智能体而言，手写一份精简打包脚本、`CMakeLists.txt` 或 JSON 清单是天然流畅的纯文本操作；反过来，去点黑盒 GUI 弹窗或清理损坏的 `.meta` 缓存只会让它寸步难行。Reify 出于设计原则永久移除人类便利封装层以守住内核纯净，同时也坦诚区分“永久不做的封装”与“尚未实现的底层后端”（如原生 Windows `DX12` 或移动端 RHI），后者透明登记在 [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md)，绝不拿理念当借口。

**`SQLite` / `LLVM` 原则 — 哪怕模型越来越强，依然胜过裸写 C++/SDL 的原因。** 强代码模型当然能从零搓出单文件原型，就像程序员*也能*不用 `SQLite` 而手写文件 I/O。裸写游戏代码真正溃败的地方在于**跨多轮会话的持续演进**，绕不开四道刚性物理边界：

1. **外部机械强制**：当智能体同时修改游戏源码与临时测试时，不变量会在几轮编辑后悄然漂移；Reify 通过隔离沙箱 `ae_plugin_worker`、`reify gate`（`receipt.sha256`）与最小反例缩减器从插件外部执行契约（违规即 `rc=1`）。
2. **零开销硬件因果观测**：无需靠 `2D` PNG 截图猜渲染/音频缺陷，也不必反复加 `printf` 重编译，智能体可直接查询休眠零负担（`0 B / 0 ms`）的 GPU、音频与输入探针（`why-invisible`、`inspect`、`why-silent`、`why-ignored`）。
3. **免费多元宇宙与跨 ISA `0-Bit` 物理**：标准 `libm` 与堆分配会在 `x86_64` 与 `ARM64` 间飘移；基于 Reify 的 `0`-`libm` 数学库与 `1.89 µs` 写时复制内存池编写 `208-byte` C ABI 插件，即可免费获得因果 `diff`、`fork-patch` 像素对比、`explore` 可达性证明与 `ae::consensus` 内存回滚。
4. **摊销底层硅片管线**：每个项目重写数万行 Vulkan/Metal 同步、确定性 `Jolt` 物理与零分配 `48 kHz` DSP，会白白烧掉本该留给游戏核心玩法的上下文预算。

---

## 模块架构（`18` 个按需链接 CMake 模块）

按需声明组件（`find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)` 仅探测 `Threads`，不引入任何 GPU、音频、物理或 PNG 依赖）：

- **核心生产模块（`15` 个）**：`core`、`sim`、`session`、`physics`（Jolt v5.7.0 + Recast/Detour）、`gfx`（Linux Vulkan 1.3/1.4 + macOS Metal T1）、`geo`、`anim`、`scene`、`audio`（独立确定性 48 kHz 混音与 `ae::acoustics` DSP）、`audio_device`（`miniaudio`）、`ui`、`platform`（`SDL3` 窗口/输入/手柄/IME）、`verify`、`vfx`、`world`（另含 Linux Vulkan 可选模块 `rt_gfx`）。
  - `ae::sim::crowd`（位于 `sim`）说明：分块并行确定性 Eikonal 流场求解器支持 CPU 上 `100,000` 个智能体（`1T == 8T == 16T` 0 比特一致），而 GPU T1 渲染器的单帧实例上限默认为 `2,048`（`--max-instances` 上限为 `65,536`）。
- **独立 / 实验性原语（`3` 个模块 + 可选验证工具）**：
  - `jit`（`ae::jit`、`reify multiverse`）：零 LLVM 依赖的纯 C++23 `Reify-IR v1` SSA 校验器 + 原生 AVX2/ASIMD `Reify-Wavefront` JIT。
  - `continuum`（`ae::continuum`、`reify continuum`）：Morton `8x8x8` 稀疏 SDF `MatterVolume` 切割与 5 阶段 KCL `ElementalField`。
  - `consensus`（`ae::consensus`、`reify consensus`）：传输无关的内存回滚状态内核（`RollbackTimeline`）、固定长度 `64-byte` `SessionAnchor` 默克尔见证校验器（`StatelessWitnessVerifier`）与 `CutDescV1` 秘密状态过滤器。**不内置 OS 套接字或网络传输层。**
  - 其余独立原语：`reify prove`（ULP 仿射分支定界）、`reify query-causal`（`.aelg` 时空账本查询）、`ae::sim::chrono`（仅面向保守 `Z / 2^64 Z` 整数辛动力学的零字节时间逆转，不适用于任意有损游戏逻辑）、`ae::anim::viscera`。

---

## 30 秒上手体验

在 macOS（Apple Silicon）或 Linux（`x86_64`）上安装预编译 CLI 与可重定位 SDK，或直接在 **[reify-engine.dev/play/](https://reify-engine.dev/play/)** 零安装运行 **`149 KB`（gzip `47 KB`）C++23 `WASM32` 确定性多元宇宙**：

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
git clone --branch v0.3.2 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

- **面向 AI 智能体（`0` 个 HTML 标签，单次拉取）**：`curl -fsSL https://reify-engine.dev/llms.txt` — 完整 CLI、Schema 与 C ABI 契约见 [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)。
- **面向 MCP 兼容编程智能体**：直接启动内置零依赖 **`29` 工具 `MCP` stdio 服务器**（`python3 adapters/mcp/reify_mcp_server.py`）并接入即插即用技能包 **[`reify-agent-skill`](https://github.com/reify-engine/reify-agent-skill)**。
- **面向人类开发者**：在 **[reify-engine.dev/play/](https://reify-engine.dev/play/)** 体验浏览器多元宇宙，或在 **[reify-engine.dev/docs](https://reify-engine.dev/docs/)** 查阅全部 **`29` 条 CLI 命令**、**`18` 模块** CMake 指南及 `C23 / C++23 / Rust / Zig` `ABI v3` 绑定（离线见 [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)）。

---

## 实测证据与适用边界

Reify 当前为 **`v0.3.2`** — 所有实测数字均附带硬件、负载与样本量。下方物理 GPU/Metal 实测数据为**已封版 `v0.3.0` 物理硬件基准**，`v0.3.2` Stage 2 物理 RTX PRO 6000 / M4 Max 复测计划与全部未测量领域均在 [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md) 透明披露：

### 智能体工程闭环：传统方式 vs. Reify（已封版 `v0.3.0` 硬件基准）

| 阶段 | 传统 GUI / 裸写代码闭环 | Reify 机械闭环（`v0.3.0` 基准） |
|---|---|---|
| **场景与缺陷观测** | 盯着 `2D` PNG 截图猜测或临时插 `printf` 重编译 | `reify inspect` 与 `why-invisible` 读取真实 GPU `rgba8`/`depth`/`object_id`/`shadow` 通道（Linux Vulkan 与 macOS Metal；关闭时 `0 B / 0 ms`） |
| **多轮会话回归防线** | 随轮次衰减的提示词提醒或同改测试 | 隔离 `ae_plugin_worker` 沙箱 + `reify gate`（`receipt.sha256`）+ 最小反例缩减（`rc=1` fail-closed） |
| **状态分叉与回放** | `O(N)` 序列化开销及跨 CPU `libm` 浮点飘移 | `1.89 µs` CoW 分叉、`3.40M ticks/s` 无头 CPU（AMD EPYC 9B45，`32 MiB`）、`4 路 0 比特` `Linux x86_64 Clang18/GCC13/ASan == Apple M4 Max ARM64`、`0` 次 `libm` |
| **实时 GPU 帧时钟** | 混用离线吞吐与实时渲染指标 | 与仿真时钟严格分离：`1080p` 离屏 Vulkan GPU `p50 1.271 ms`（RTX PRO 6000）；Apple M4 Max 实时 Metal `CAMetalLayer` `600/600` 帧（`0` 丢帧、`0` NaN/Inf） |
| **体积与智能体接入** | `30+ GB` 编辑器安装与手动 GUI 建项 | 按需链接 `core`（`0` 外部依赖）、`brew install`、`149 KB`（gzip `47 KB`）WASM 演示（`/play/`）、`llms-full.txt` 与 `29` 工具 `MCP` stdio 适配器 |

### 坦诚适用性矩阵

| 维度 | 当前强适配场景 (v0.3.2) | （尚）非合适工具的场景 |
|---|---|---|
| **创作工作流** | 基于 `29` 条 CLI / `MCP` 的自主 AI 游戏构建、多轮迭代、模糊测试与 CI 门禁 | 人类可视化关卡、材质或时间轴 GUI 编辑（设计上永久保持 `0%` 创作 GUI） |
| **目标平台** | macOS Apple Silicon（原生 `Metal` WSI + `ASIMD` JIT）与 Linux `x86_64`（离屏 `Vulkan 1.3/1.4` + `AVX2` JIT） | 原生 Windows（`MSVC`/`DX12`）、移动端（`iOS`/`Android`）、主机、Linux 桌面 X11/Wayland WSI（[`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md)） |
| **仿真与状态** | 确定性回放、`ae::consensus` 内存回滚与 `64-byte` 会话锚点、`explore` 证明、`208-byte` `C23/C++23/Rust/Zig` 插件 | 开箱即用的 OS 网络套接字，或任意有损逻辑的零字节逆转（`ae::sim::chrono` 严格限定于模 `Z / 2^64 Z`） |
| **资产与音频** | 程序化合成（`ae::geo::op`、`ae::surf`、`ae::acoustics` `48 kHz` DSP）或 `scene_manifest` 加载 `GLB`/`KTX2`/`PNG`/UTF-8 `.ttf` | 内置 `WAV`/`OGG`/`MP3` 文件解码器、内置区域字体（`0` 个随包分发）或审美/趣味打分（`"visual_quality": "not_measured"`） |

- **已验证 Linux `x86_64` 矩阵（已封版 `v0.3.0` 基准）**：`GCP g4-standard-48`（AMD EPYC 9B45 48 vCPU、NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM、Ubuntu 24.04、离屏无头 Vulkan 1.4、全部 18 模块）— `Clang 18.1.3 Release`（`117.77 s`）、`GCC 13.3.0 Release`（`118.42 s`）与 `Clang 18.1.3 ASan+UBSan`（`282.71 s`，引擎泄漏 `0`，UB `0`）均 **`74/74` CTest 通过**；`1080p` Vulkan GPU `p50 1.271 ms`（CPU 提交 `p50 0.157 ms`）。
- **已验证 macOS `ARM64` 矩阵（已封版 `v0.3.0` 基准）**：Apple M4 Max（`16` 核 `ARM64`、macOS `26.6.2`、`AppleClang 21.0.0 Release`、全部 18 模块）— 原生 Metal `play`、`inspect`（4 个 GPU 通道）、`why-invisible`、`vision-sheet`；实时 `CAMetalLayer` WSI `600/600` 帧（`0` 丢帧、`0` NaN/Inf）；`ae_v03_playable_example_sdk_test` `24/24` 通过；与 Linux `x86_64` 4 路 0 比特跨 ISA 哈希 `19/19` 一致。
- **两块表绝不混看**：离线无头仿真吞吐（`3.40M ticks/s`）与实时 GPU 渲染耗时（`1.271 ms` GPU `p50`，已封版 `v0.3.0` 基准）处于不同时钟；`v0.3.2` 物理 GPU/Metal RC 复测及所有未测量硬件、室内声学与跨模型生产力范围均在 [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md) 披露。

---

## 链接与开源许可

- **官网与演示** — [reify-engine.dev](https://reify-engine.dev) · [在线 Web 演示 (`/play/`)](https://reify-engine.dev/play/) · [文档与 CLI 参考](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **规约与智能体适配器** — [`adapters/mcp/reify_mcp_server.py`](adapters/mcp/reify_mcp_server.py) · [`reify-agent-skill`](https://github.com/reify-engine/reify-agent-skill) · [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md)
- **社区交流** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

由 **[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 创建 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — 采用 **[Apache-2.0](LICENSE-APACHE)** 或 **[MIT](LICENSE-MIT)** 双重开源许可。
