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

現代の `30 GB` 級ゲームエンジンを開いてみると、中身の大半はふたつの身体的な制約に合わせて作られています。`60 Hz` で画面を追う人間の目と、せいぜい `2 Hz` でマウスをクリックする人間の手首です。ビューポート、移動ギズモ、インスペクタ、ノードグラフ、多少の誤差を大目に見てくれる浮動小数点演算まで — どれも人間の手で `3D` 世界をこしらえるために 40 年かけて磨かれた、本当に見事な人間工学の家具です。

ところが AI コーディングエージェントにその家具越しでゲームを作らせてみると、どこか微笑ましい光景になります。状態機械とメモリ配置で直接考えるソフトウェアに手首用のギズモをつまませたり、描画した PNG スクリーンショットを 1 枚渡して、美術鑑定士のように目を細めながらキャラクターのブーツが階段に `5 cm` 沈んでいないか当てさせたりしているからです。実際、欠陥のまったくない綺麗な画面 `36` 枚で視覚検品を試したところ、最上位モデルでさえそのうち `17` 枚で存在しない描画バグを大真面目に報告してきました。

> *「もし人間がエンジンを一度も開かず、完成したゲームだけを開くとしたら？」*

---

## コンセプト — エージェントには 208 バイト、プレイヤーには 120 fps

このささやかで少し頑固な発想の逆転が、Reify のすべてです。オーサリング用のウィンドウやギズモ、インスペクタは残らず取り払い（人間向け GUI `0%`）、エンジン内部に LLM やプロンプトルータを組み込みたい誘惑も同じく手放しました（内蔵 AI `0%`）。残ったのは、すっきりした機械的な境界線ひとつだけです。上流ではあらゆるコーディングエージェントが凍結された `208-byte` C ABI（`+ cut_desc_v1.h`）と `26` コマンドの `reify` CLI を叩き、下流では人間のプレイヤーがネイティブ OS ウィンドウ、`Vulkan` / `Metal` 描画、`48 kHz` 空間音響だけを受け取ります。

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

## 原理と哲学

### 1. スクリーンショットで二十の扉をせず、因果を直接尋ねる

描画された PNG をビジョンモデルに投げて二十の扉をするのは、物理バグを追うには高くつく遠回りです。Reify ではメッシュが消えたり、効果音が鳴らなかったり、キー入力が無視されたりしたとき、エージェントがパイプラインへ物理的な因果を直接尋ねます（`reify why-invisible`、`why-silent`、`why-ignored`、`fork-patch`、`query-causal`）。

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

目を細めて勘に頼る必要はありません。`reify query-causal` は `.aelg` 時空間台帳から発火因果・感度・分岐マップを即座に照会でき、プローブを切った通常のプレイ中はメモリ **`0 bytes`**、フレーム時間 **`0 ms`** で一切の負荷を残しません。

### 2. 丁寧なお願いは 2 セッション目で風化するが、終了コードは残る

Reify を書き始める前に、まず **`1,397` 回のブラインドコーディングセッション**（`Opus 5.6` と `GPT-6.3 Astra`）を計測しました。空のフォルダから遊べる戦闘シミュレーションを一から書き上げるのは簡単でした（`0/19` エラー）。本当の崖はセッションをまたぐ改修でした。設計上の不変条件が仕様書の未読箇所にあると、エージェントは **`44/44` 回すべて**でその規約を破り、全文を読んでいないと打ち明けたことは一度もありませんでした。

「どうか気をつけて読んでください」という丁寧なプロンプトは、たいてい `2` セッション目を越えられません。代わりに `reify gate` が隔離サンドボックスで検証し、`reify deadline` と `reify obligations` が `cut_desc_v1.h` 締切・セーブ対不変条件を検査し、`reify prove` が ULP アフィン分枝限定で連続境界を証明し、`reify gate` が `158` ティックの不具合を **`1 ms` 未満で `5` ティックの最小反例**へ縮約します。

### 3. 時間をフォークできる不変値として扱う

標準の `<cmath>`（`libm`）は `x86_64` と Apple Silicon のあいだで静かに 1〜2 ビットずれ、昨日の再現テープを今日の幽霊話に変えてしまいます。Reify は **`157` 個のシミュレーションファイル**すべてで `libm` を禁じ、`4` 種のツールチェーン（`x86_64` Clang 18 / GCC 13 / ASan+UBSan == `ARM64` AppleClang）で `1` スレッドでも `32` スレッドでも **`0-bit` ドリフト**を保証します。

時間がぶれなくなれば、コードと同じように枝分かれさせてコンパイルできます。Copy-on-Write アリーナが **`4,096` 本の並列タイムライン（`1.89 µs` 切替）**を分岐し、`ae::jit`（`Reify-IR v1` + `Reify-Wavefront` AVX2/NEON + `Reify-Slack`、LLVM 依存 `0`）が `reify multiverse` で `8,192` 宇宙を `0-bit` クロス ISA 一致で実行します。

### 4. アセットは任意 — 空のフォルダ（`0` バイト）から始めてもいい

手元に `GLB` キャラクター、`KTX2` テクスチャ、`TTF` フォントがあるなら、普段どおり読み込めます。逆に Blender も `.wav` 素材集もない空のフォルダから出発するときは、決定論的な数学・物理カーネルが素の数値パラメータから水密 `3D` メッシュ、`256-byte` プロシージャル表面、物理ベースの歩行（`ae::motion`、`ae::anim::kinematics`、`ae::anim::viscera`）、接触連動の `48 kHz` 室内音響、`100,000` パーティクルをその場で合成します。

作者だけの暗黙知がなくても本当に機能するのか確かめるため、まっさらなエージェントセッションに公開 SDK と `5` 種の複合バグを潜ませた壊れたゲームだけを渡してみました。全 `46` 回のツール呼出のあいだ、エンジン内部ソースの閲覧 `0` 回・人間のヒント `0` 回でしたが、CLI プローブと `reify gate` だけで 5 つすべてを修正し、署名済みの合格レシートを **`12 分 36 秒`**で発行しました。

---

## 30 秒で試す

macOS（Apple Silicon）または Linux（`x86_64`）にビルド済み CLI と再配置可能な SDK をインストールします。

```sh
# Homebrew（macOS Apple Silicon & Linux x86_64）
brew install reify-engine/tap/reify

# または SHA-256 検証付きの単体インストーラ
curl -fsSL https://reify-engine.dev/install.sh | sh
```

プラグインの雛形を作り、`1 s` 未満でビルドし、決定論実行を記録してゲートを通してみます。

```sh
reify new-game --name my_game --out ./my_game --modules 'core;sim;ui;audio'
reify build --project ./my_game --jobs 4
EXT=$([ "$(uname -s)" = Darwin ] && echo dylib || echo so)
reify run --game "./my_game/build/bin/libmy_game.${EXT}" --mode bot --seed 42 --ticks 180 --record ./run.aei3
python3 ./my_game/verify.py
```

<details>
<summary>ソースコードから直接ビルドしたい場合（C++23, CMake 3.24+, Ninja）</summary>

```sh
git clone --branch v0.2.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

README は玄関であって辞書ではないため、詳細なリファレンスはエージェントと人間の双方が迷わず読める形で Web サイトに用意してあります。

- **AI エージェント向け（HTML タグ `0` 個・`1` 回で取得）**：`curl -fsSL https://reify-engine.dev/llms.txt` — CLI・スキーマ・C ABI 契約の全文を一括で渡すなら [`llms-full.txt`](https://reify-engine.dev/llms-full.txt) をそのまま指定してください。
- **人間向け**：全 `26` コマンドの CLI リファレンス（`deadline`、`obligations`、`multiverse`、`prove`、`query-causal` を含む）、必要な分だけリンクする `16` モジュールの CMake ガイド（`COMPONENTS core` または `core jit` のみなら GPU・音響・物理ライブラリへのリンクは `0` 個）、`C23 / C++23 / Rust / Zig` `ABI v3` ガイドは **[reify-engine.dev/docs](https://reify-engine.dev/docs/)**（オフラインは [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)）にあります。

---

## Reify が（まだ）目指さないこと

Reify は **`v0.2.0`** — ひとつの仕事だけに頑固に絞った小さなレンチであり、何でもこなせる万能箱ではありません。

- **人間のアーティスト向け視覚エディタではありません**：ビューポートのギズモ、タイムライン、マテリアルグラフを中心に制作するなら、何十年もの職人技が詰まった Unreal、Unity、Godot が本当に素晴らしい選択肢です — ぜひそちらを使ってください。Reify は今後も恒久的に人間向けオーサリング GUI `0%` を貫きます。
- **AI ラッパーでも、美意識の審判でもありません**：エンジン内部に LLM も美的採点器も `0%` です（`"visual_quality": "not_measured"`）。フレームに NaN がなくジャンプが壁を突き抜けないことは機械的に証明できますが、夕焼けが美しいか、ジャンプの手触りが心地よいかは、これからもあなたとエージェントの領域です。
- **まだ小さな `v0.2.0` の対応範囲**：Linux `x86_64`（`Vulkan 1.3/1.4` オフスクリーン、Clang 18 / GCC 13 / ASan+UBSan の 3 構成すべてで `68/68` CTest 合格）と macOS Apple Silicon（ネイティブ `Metal` + 実ウィンドウ描画 + `MAP_JIT` NEON、4-Way 0 ビット一致）では徹底的に検証しましたが、ネイティブ Windows（`MSVC` / `DX12`）、モバイル、コンソール、Linux デスクトップのウィンドウ表示、実スピーカーとマイク間の室内空気伝播音響は**まだ未実装または未計測**です（[`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md)）。
- **ふたつの時計を決して混ぜません**：オフラインのヘッドレスシミュレーション速度（`3.40M ticks/s`）とリアルタイム描画フレームレートは別の時計であり、数値上で混同することは一切ありません。

---

## リンク・ライセンス

- **Web サイト & 公式ドキュメント** — [reify-engine.dev](https://reify-engine.dev) · [ドキュメント & CLI リファレンス](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **リポジトリ仕様** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **コミュニティ** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

**[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 制作 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — **[Apache-2.0](LICENSE-APACHE)** または **[MIT](LICENSE-MIT)** のデュアルライセンスで提供されます。
