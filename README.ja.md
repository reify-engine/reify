<p align="center">
  <img src="docs/assets/reify-hero.png" alt="Reify — AI エージェントのための決定論 C++23 ゲームエンジン。人間は完成したゲームだけを遊ぶ。" width="100%">
</p>

<p align="center">
  <em>人間が一度も開かないゲームエンジン — 人間は完成したゲームだけを開けばいい。</em>
</p>

<div align="center">

[English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

</div>

<p align="center">
  <a href="https://reify-engine.dev">reify-engine.dev</a> ·
  <a href="https://reify-engine.dev/docs/">ドキュメント &amp; CLI リファレンス</a> ·
  <a href="https://reify-engine.dev/llms.txt"><code>llms.txt</code></a> ·
  <a href="https://github.com/reify-engine/reify/discussions">Discussions</a> ·
  <a href="https://x.com/moonsunkim_1234">X (@moonsunkim_1234)</a>
</p>

---

## 発想 — なぜ 30 GB のエンジンからマウスを外したのか

現代の `30 GB` 級ゲームエンジンを開いてみると、中身の大半はふたつの身体的制約に合わせて作られています。`60 Hz` で画面を追う人間の目と、`2 Hz` でマウスをクリックする人間の手首です。ビューポート、移動ギズモ、インスペクタ、ノードグラフ、寛容な浮動小数点演算まで — 人間の手で `3D` 世界をこしらえるために磨かれた見事な人間工学ツールです。

しかし AI コーディングエージェントがその UI 越しにゲームを作ろうとすると、あらゆる段階で摩擦が生じます。状態機械・メモリ配置・終了コードで直接思考するソフトウェアが、PNG スクリーンショットから壁のめり込みや音の欠落を推測する羽目になるからです。

> *「もし人間がエンジンを一度も開かず、完成したゲームだけを開くとしたら？」*

---

## コンセプト — エージェントには 208 バイト、プレイヤーにはネイティブウィンドウ

この発想の逆転が Reify **`v0.3.0`** のすべてです。オーサリング用のウィンドウ・ギズモ・インスペクタはすべて取り払い（人間向け GUI `0%`）、エンジン内部への LLM やプロンプトルータの組み込みも行いません（内蔵 AI `0%`）。残るのはクリーンな機械的境界ひとつだけです。上流ではコーディングエージェントが凍結された `208-byte` C ABI（`ae/abi_v3.h`、レイアウトハッシュ `0x2aef63a7477ad85e`、選択的ゼロパディングサイドカー `ae/cut_desc_v1.h`・`ae/rig_pose_v1.h`）と **`29` コマンドの `reify` CLI**、**`18` 個の選択リンク CMake モジュール**を駆動し、下流では人間のプレイヤーが `Vulkan`（Linux）または `Metal`（macOS Apple Silicon）のネイティブ OS ウィンドウと `48 kHz` オーディオだけを受け取ります。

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

## 原理と哲学

### 1. スクリーンショット推測ではなく因果を直接尋ねる

描画された PNG から物理不具合を推測するのは遅く不確実です。Reify ではメッシュの消失・無音・入力無視が起きたとき、エージェントがパイプラインへ物理的な因果を直接問い合わせます（`reify why-invisible`、`why-silent`、`why-ignored`、`fork-patch`、`scan`、`query-causal`）。

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

`v0.3.0` では Linux Vulkan に加え **macOS Apple Silicon Metal** でも `reify play`、`reify inspect`、`reify why-invisible`、`reify vision-sheet` がネイティブ GPU ピクセル（`gpu_pixels_observed=true`）を観測します（macOS の `inspect` は `rgba8`・`depth`・`object_id`・`shadow_mask` の 4 GPU チャネルを出力し、`Normal`・`Contact`・`Overdraw` および `inspect_6ch_sheet.png` は Linux Vulkan 専用です）。プローブ無効時の通常プレイではメモリ **`0 bytes`**、フレーム時間 **`0 ms`** です。

### 2. 丁寧なお願いより終了コード

セッションを重ねるほどプロンプト上の注意は風化しますが、機械的なゲートは揺らぎません。`reify gate` は隔離サンドボックス（`ae_plugin_worker`）でポリシーとバンドルを評価し、ABI・リプレイ・不変条件・オーディオ・HUD 違反を fail-closed で拒否し、ファズ反例を最小ティックへ縮約した上で `report.json` と **SHA-256 改ざん検知レシート（`receipt.sha256`）** を出力します（純粋な SHA-256 ダイジェスト検証であり、公開鍵暗号署名は主張しません）。

### 3. 時間をフォークできる不変値として扱う

標準 `<cmath>`（`libm`）は `x86_64` と `ARM64` のあいだで 1〜2 ULP ずれることがあります。Reify は **`237` 個の Zone A ソースファイル**すべてで `libm` 超越関数呼び出し `0` 件を強制し（`bash tools/lint_det_math.sh`）、`-ffp-contract=off -fno-fast-math`（`x86_64` は `-mno-fma` 追加）でビルドすることで、`4` ツールチェーン（`x86_64` Clang 18 Release == GCC 13 Release == Clang 18 ASan+UBSan == Apple M4 Max `ARM64` AppleClang 21 Release）にわたり **`19/19` クロス ISA ハッシュ完全一致（`0` 不一致、`0-bit` ドリフト）**を実証しています。

Copy-on-Write 状態アリーナにより並列タイムラインを分岐でき（AMD EPYC 9B45 48 vCPU、Clang 18 Release、`32 MiB` 状態、`4,096` タイムラインで分岐切替 `1.89 µs`、ヘッドレス CPU 処理量 `3.40M ticks/s`）、`reify explore` の BFS 到達性・詰み検証や `reify diff` の因果回帰特定が可能です。

### 4. アセット任意 & 100% SDK 汎用性（バンドルフォント `0` 個）

- **外部アセットも空フォルダ（`0` バイト）も歓迎**：`reify.scene_manifest/1` で `GLB` キャラクター（8 ボーン・スキニング、64 モーフターゲット、インスタンス毎の `ae/rig_pose_v1.h` ポーズ）、`KTX2`/`PNG` テクスチャ、任意の UTF-8 `.ttf` フォントを読み込めるほか、C++ パラメータのみからメッシュ（`ae::geo::op`）、`256-byte` プロシージャル PBR 表面（`ae::surf`）、クリップ不要の歩行（`ae::motion`、`ae::anim::kinematics`）、独立決定論 `48 kHz` モーダル/FDN 室内音響 DSP（`ae::acoustics` — `v0.3.0` に外部 WAV/OGG/MP3 ファイルデコーダは同梱されません）、`100,000` 粒子の決定論 VFX（`ae::vfx`）を合成できます。
- **100% SDK 汎用性**：配布 SDK には特定地域向け `.ttf` フォントを **`0` 個**しか同梱しません（`NanumGothic.ttf` はリポジトリ内テスト専用フィクスチャであり配布 SDK から除外）。`ae::ui::FontAtlas` は外部ファイル不要の組込 ASCII フォールバックを備え、任意の UTF-8 文字は `--font <path.ttf>`、`scene_manifest.json`（`font.path`）、または `$REIFY_FONT_PATH` で指定します。

---

## モジュール構成（`18` 個の選択リンク CMake モジュール）

必要なモジュールだけを指定してください（`find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)` は `Threads` のみを探索し、GPU・音響・物理・PNG 依存は `0` 個です）：

- **コアプロダクションモジュール（`15`）**：`core`、`sim`、`session`、`physics`（Jolt v5.7.0 + Recast/Detour）、`gfx`（Linux Vulkan 1.3/1.4 + macOS Metal T1）、`geo`、`anim`、`scene`、`audio`（独立決定論 48 kHz ミキサ & `ae::acoustics` DSP）、`audio_device`（`miniaudio`）、`ui`、`platform`（`SDL3` ウィンドウ・入力・ゲームパッド・IME）、`verify`、`vfx`、`world`（および Linux Vulkan 選択モジュール `rt_gfx`）。
  - `ae::sim::crowd`（`sim` 内）補足：タイル並列決定論 Eikonal フローフィールドソルバは CPU で `100,000` エージェントを扱いますが（`1T == 8T == 16T` 0 ビット一致）、GPU T1 レンダラの 1 フレーム当たりインスタンス上限はデフォルト `2,048`（`--max-instances` 最大 `65,536`）です。
- **独立 / 実験的プリミティブ（`3` モジュール + 選択検証ツール）**：
  - `jit`（`ae::jit`、`reify multiverse`）：LLVM 依存 `0` の純 C++23 `Reify-IR v1` SSA 検証器 + ネイティブ AVX2/NEON `Reify-Wavefront` JIT。
  - `continuum`（`ae::continuum`、`reify continuum`）：Morton `8x8x8` 疎 SDF `MatterVolume` 切断および 5 段 KCL `ElementalField`。
  - `consensus`（`ae::consensus`、`reify consensus`）：トランスポート非依存インメモリ・ロールバック状態カーネル（`RollbackTimeline`）、固定長 `SessionAnchor` マークル証人検証器（`StatelessWitnessVerifier`）、`CutDescV1` 秘匿状態フィルタ。**OS ソケットやネットワーク転送層は同梱されません。**
  - その他の独立プリミティブ：`reify prove`（ULP アフィン分枝限定）、`reify query-causal`（`.aelg` 時空間台帳クエリ）、`ae::sim::chrono`（保存的 `Z / 2^64 Z` 整数シンプレクティック力学に限定した 0 バイト逆行 — 汎用損失ゲームロジック対象外）、`ae::anim::viscera`。

---

## 30 秒で試す

macOS（Apple Silicon）または Linux（`x86_64`）にビルド済み CLI と再配置可能 SDK をインストールします。

```sh
# Homebrew（macOS Apple Silicon & Linux x86_64）
brew install reify-engine/tap/reify

# または SHA-256 検証付き単体インストーラ
curl -fsSL https://reify-engine.dev/install.sh | sh
```

プラグインを作成・ビルドし、決定論実行を記録して `verify.py`（`report.json` + `receipt.sha256` 出力）を通します。

```sh
reify new-game --name my_game --out ./my_game --modules 'core;sim;ui;audio'
reify build --project ./my_game --jobs 4
EXT=$([ "$(uname -s)" = Darwin ] && echo dylib || echo so)
reify run --game "./my_game/build/bin/libmy_game.${EXT}" --mode bot --seed 42 --ticks 180 --record ./run.aei3
python3 ./my_game/verify.py
```

<details>
<summary>ソースコードから直接ビルドする場合（C++23, CMake 3.24+, Ninja）</summary>

```sh
git clone --branch v0.3.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

- **AI エージェント向け（HTML `0` 個・単一取得）**：`curl -fsSL https://reify-engine.dev/llms.txt` — 全 CLI・スキーマ・C ABI 契約は [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)。
- **人間向け**：全 **`29` CLI コマンド**、**`18` モジュール** CMake ガイド、`C23 / C++23 / Rust / Zig` `ABI v3` ガイドは **[reify-engine.dev/docs](https://reify-engine.dev/docs/)**（オフラインは [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)）。

---

## 実測根拠と Reify が（まだ）目指さないこと

Reify は **`v0.3.0`** です。すべての実測値にハードウェア・負荷・サンプル数を明記し、未計測領域は [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md) に開示しています。

- **検証済み Linux `x86_64` マトリクス**：`GCP g4-standard-48`（AMD EPYC 9B45 48 vCPU、NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM、Ubuntu 24.04、オフスクリーン・ヘッドレス Vulkan 1.4、全 18 モジュール）— `Clang 18.1.3 Release`（`117.77 s`）、`GCC 13.3.0 Release`（`118.42 s`）、`Clang 18.1.3 ASan+UBSan`（`282.71 s`、エンジンリーク `0`、UB `0`）のすべてで **`74/74` CTest 合格**。オフスクリーン `1080p` Vulkan GPU `p50 1.271 ms`（CPU submit `p50 0.157 ms`）。
- **検証済み macOS `ARM64` マトリクス**：Apple M4 Max（`16` コア `ARM64`、macOS `26.6.2`、`AppleClang 21.0.0 Release`、全 18 モジュール）— ネイティブ Metal `reify play`、`reify inspect`（4 GPU チャネル）、`reify why-invisible`、`reify vision-sheet`；実 `CAMetalLayer` WSI `600/600` フレーム（ドロップ `0`、NaN/Inf `0`）；`ae_v03_playable_example_sdk_test` `24/24` 合格；Linux `x86_64` との 4-Way 0 ビット交差 ISA ハッシュ `19/19` 一致。
- **視覚エディタ・AI ラッパー・審美採点器ではありません**：オーサリング GUI 恒久 `0%`、内蔵 LLM `0%`、美的採点 `0%`（`"visual_quality": "not_measured"`）。
- **`v0.3.0` で明示的に未計測の領域**：ネイティブ Windows（`MSVC` / `DX12`）、モバイル（`iOS`/`Android`）、コンソール、Linux デスクトップ X11/Wayland WSI スワップチェーン表示、実スピーカー〜マイク間の空気伝播室内音響、外部 WAV/OGG/MP3 デコード、OS ネットワークソケット、モデル横断 AI 生産性 A/B 研究（[`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md)）。
- **ふたつの時計を混ぜません**：オフライン・ヘッドレス計算速度（`3.40M ticks/s`、AMD EPYC 9B45、Clang 18 Release、`32 MiB` 状態）とリアルタイム GPU 描画時間（`1080p` オフスクリーン GPU `p50 1.271 ms`、RTX PRO 6000）は別の時計であり、混同しません。

---

## リンク・ライセンス

- **Web サイト & 公式ドキュメント** — [reify-engine.dev](https://reify-engine.dev) · [ドキュメント & CLI リファレンス](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **リポジトリ仕様** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **コミュニティ** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

**[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 制作 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — **[Apache-2.0](LICENSE-APACHE)** または **[MIT](LICENSE-MIT)** のデュアルライセンスで提供されます。
