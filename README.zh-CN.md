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

拆开一套现代 `30 GB` 商业游戏引擎，里面几乎所有部件都是围绕两条生理约束长出来的：以 `60 Hz` 刷新画面的人眼，和每秒只能点两下鼠标（`2 Hz`）的人手腕。视口、位移 Gizmo、属性面板、节点图、宽容误差的浮点运算 — 这是四十年来为了让人类双手捏出一个 `3D` 世界而打磨出的精良人体工学家具。

可一旦让 AI 编程智能体隔着这套家具去做游戏，场面就变得有点冷幽默了。我们让一个天生用状态机和内存布局思考的程序去拽手腕用的手柄，或者塞给它一张渲染好的 PNG 截图，让它像艺术品鉴定师一样眯着眼猜角色的靴子是不是陷进了台阶 `5 cm`。当我们真的拿 `36` 张毫无瑕疵的干净画面做纯视觉盲测时，连顶尖模型都一本正经地在其中 `17` 张里指认出了子虚乌有的画面 Bug。

> *“如果人类永远不必打开引擎 — 而只管打开做好的游戏呢？”*

---

## 概念 — 一端是 208 字节，另一端是 120 帧

这次不大却有点固执的倒转，就是 Reify 的全部前提。我们拆掉了所有创作窗口、Gizmo 与属性面板（`0%` 人类 GUI），也忍住没往引擎里塞任何 LLM、提示词路由或智能体框架（`0%` 内置 AI）。留下来的是一道干净的机械边界：上游，任何编程智能体通过冻结的 `208-byte` C ABI（`+ cut_desc_v1.h`）与 `26` 条命令的 `reify` CLI 驱动一切；下游，人类玩家只面对原生系统窗口、`Vulkan` / `Metal` 画面与 `48 kHz` 空间音频。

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

## 原理与哲学

### 1. 别对着截图玩二十个问题，直接追问物理因果

把渲染出的 PNG 塞给视觉模型来回猜谜，是排查物理问题最昂贵的绕路方式。在 Reify 里，当模型消失、音效静默或按键石沉大海时，智能体直接向管线查询物理因果（`reify why-invisible`、`why-silent`、`why-ignored`、`fork-patch`、`query-causal`）：

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

不用眯眼看图，也不用瞎猜 — `reify query-causal` 还能直接在 `.aelg` 时空账本上查询触发因果、敏感度与分岔图，而在关闭探针的正常游玩过程中，开销严格为 **`0 bytes`** 内存与 **`0 ms`** 帧耗时。

### 2. 客气的提示词活不过第二轮会话，退出码却不会忘事

动笔写 Reify 之前，我们先跑了 **`1,397` 轮盲测编程会话**（`Opus 5.6` 与 `GPT-6.3 Astra`）。从空文件夹写出整套可玩战斗仿真并不难（`0/19` 错误）；真正的悬崖在跨会话持续修改：只要某条架构不变量落在规约里没被读到的角落，智能体在 **`44/44` 次**修改中无一例外全部破坏 — 而且从头到尾没提过一句自己没读完文件。

指望靠一句“请仔细阅读文档”来约束多轮修改，通常撑不过第 `2` 轮会话。于是 `reify gate` 在隔离沙箱中机械裁决，`reify deadline` 与 `reify obligations` 校核 `cut_desc_v1.h` 截止时间与存档对超性质，`reify prove` 以 ULP 仿射分支定界证明连续边界，`reify gate` 在 **`< 1 ms` 内把 `158` 帧故障缩减成 `5` 帧最小反例**。

### 3. 把时间当作可以分叉的不可变值

标准 `<cmath>`（`libm`）会在 `x86_64` 与 Apple Silicon 之间悄无声息地差上一两个比特，让昨天的复现录像变成今天的悬案。Reify 在全部 **`157` 个仿真源文件**中彻底禁用 `libm`，保证跨 `4` 套工具链（`x86_64` Clang 18 / GCC 13 / ASan+UBSan == `ARM64` AppleClang）无论 `1` 线程还是 `32` 线程都实现 **`0-bit` 漂移**。

一旦时间不再漂移，它就像代码一样可以分叉并编译。写时复制内存池可分叉 **`4,096` 条并行时间线（`1.89 µs` 切换）**，`ae::jit`（`Reify-IR v1` + `Reify-Wavefront` AVX2/NEON + `Reify-Slack`，`0` LLVM 依赖）则通过 `reify multiverse` 以 `0-bit` 跨 ISA 一致性并行推演 `8,192` 个宇宙。

### 4. 资产丰俭由人 — 空文件夹（`0` 字节）也能开局

手头有现成的 `GLB` 角色、`KTX2` 纹理和 `TTF` 字体？按常规方式直接加载即可。要是智能体在既没装 Blender 也没有 `.wav` 音效包的空文件夹里白手起家，确定性数学与物理内核仅靠普通数值参数就能合成水密 `3D` 网格、`256-byte` 程序化材质、物理解算步态（`ae::motion`、`ae::anim::kinematics`、`ae::anim::viscera`）、碰撞驱动的 `48 kHz` 室内声学与 `100,000` 个粒子。

为了检验这套设计离了作者的内部经验是否照样管用，我们给一个全新智能体会话只发了公开 SDK 和一款藏着 `5` 处复合缺陷的故障游戏 — 全程 `46` 次工具调用中 `0` 次读引擎源码、`0` 次人工提示，它仅凭 CLI 探针与 `reify gate` 就修完所有 `5` 个问题，并在 **`12 分 36 秒`**内拿到了签名通过回执。

---

## 30 秒上手体验

在 macOS（Apple Silicon）或 Linux（`x86_64`）上安装预编译 CLI 与可重定位 SDK：

```sh
# Homebrew（macOS Apple Silicon 与 Linux x86_64）
brew install reify-engine/tap/reify

# 或使用带 SHA-256 校验的独立安装脚本
curl -fsSL https://reify-engine.dev/install.sh | sh
```

生成插件脚手架、`1 s` 内完成编译、录制确定性运行并跑通门禁：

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
git clone --branch v0.2.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

README 只是一扇门，不该写成厚字典 — 我们把完整手册按智能体和人类各自最省力的方式放在了官网上：

- **面向 AI 智能体（`0` 个 HTML 标签，单次拉取）**：`curl -fsSL https://reify-engine.dev/llms.txt` — 若要一次性读取完整 CLI、Schema 与 C ABI 契约，请直接拉取 [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)。
- **面向人类开发者**：全部 `26` 条 CLI 命令参考（含 `deadline`、`obligations`、`multiverse`、`prove`、`query-causal`）、按需裁剪的 `16` 模块 CMake 指南（仅请求 `COMPONENTS core` 或 `core jit` 时链接 `0` 个 GPU、音频或物理库），以及 `C23 / C++23 / Rust / Zig` `ABI v3` 绑定指南见 **[reify-engine.dev/docs](https://reify-engine.dev/docs/)**（离线版见 [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)）。

---

## 坦诚的边界 — Reify（还）不是什么

Reify 当前为 **`v0.2.0`** — 一把只为拧好一颗螺丝的固执小扳手，离包办一切差得很远：

- **不是给人类美术师用的可视化编辑器**：如果你的工作流围绕视口 Gizmo、时间轴与材质节点图展开，历经数十年匠心打磨的 Unreal、Unity 和 Godot 是真正出色的工具 — 请放心选用它们！Reify 会永久保持 `0%` 人类创作 GUI。
- **不是 AI 包装壳，也不是审美裁判**：Reify 内部 `0%` 内置大模型、`0%` 审美打分器（`"visual_quality": "not_measured"`）。它能从机械上证明画面没有 NaN、跳跃不会穿墙；但晚霞动不动人、起跳手感爽不爽，依然由你和你的智能体说了算。
- **克制的 `v0.2.0` 平台版图**：已在 Linux `x86_64`（`Vulkan 1.3/1.4` 离屏，Clang 18 / GCC 13 / ASan+UBSan 三套配置均 `68/68` CTest 通过）与 macOS Apple Silicon（原生 `Metal` + 实机窗口 + `MAP_JIT` NEON，4 路 0 比特一致）上严苛验证；原生 Windows（`MSVC` / `DX12`）、移动端、主机、Linux 桌面窗口呈现以及真实扬声器到麦克风的空气声学**尚未构建或测量**（[`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md)）。
- **两块表绝不混看**：离线无头仿真吞吐（`3.40M ticks/s`）与实时画面帧率运行在两套独立的时钟上，任何指标中都绝不混为一谈。

---

## 链接与开源许可

- **官网与文档** — [reify-engine.dev](https://reify-engine.dev) · [文档与 CLI 参考](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **仓库规约** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **社区交流** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

由 **[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 创建 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — 采用 **[Apache-2.0](LICENSE-APACHE)** 或 **[MIT](LICENSE-MIT)** 双重开源许可。
