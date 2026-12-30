<p align="center">
  <img src="docs/assets/reify-hero.png" alt="Reify — AI 에이전트를 위한 결정론 C++23 게임 엔진. 사람은 완성된 게임만 플레이합니다." width="100%">
</p>

<p align="center">
  <em>사람은 단 한 번도 열지 않는 게임 엔진 — 사람은 완성된 게임만 열면 됩니다.</em>
</p>

<div align="center">

[English](README.md) | [한국어](README.ko.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

</div>

<p align="center">
  <a href="https://reify-engine.dev">reify-engine.dev</a> ·
  <a href="https://reify-engine.dev/docs/">문서 &amp; CLI 레퍼런스</a> ·
  <a href="https://reify-engine.dev/llms.txt"><code>llms.txt</code></a> ·
  <a href="https://github.com/reify-engine/reify/discussions">Discussions</a> ·
  <a href="https://x.com/moonsunkim_1234">X (@moonsunkim_1234)</a>
</p>

---

## 발상 — 왜 30GB짜리 엔진에서 마우스부터 뺐을까

요즘 쓰이는 `30 GB`짜리 상용 게임 엔진을 열어 보면, 그 안의 거의 모든 장치는 두 가지 신체 조건에 맞춰 빚어져 있습니다. `60 Hz`로 화면을 쫓는 사람의 눈, 그리고 `2 Hz` 속도로 마우스를 클릭하는 사람의 손목입니다. 뷰포트, 이동 기즈모, 인스펙터 창, 노드 그래프, 관대한 부동소수점 연산까지 — 사람의 손으로 `3D` 세계를 빚기 위해 쌓아 올린 훌륭한 인체공학 도구들입니다.

하지만 AI 코딩 에이전트에게 그 UI를 거쳐 게임을 만들게 하면 모든 단계에서 마찰이 생깁니다. 상태 기계, 메모리 레이아웃, 종료 코드로 직접 사고하는 소프트웨어에게 렌더링된 PNG 스크린샷을 보고 벽 관통이나 사운드 누락을 짐작하라고 요구하게 되기 때문입니다.

> *"사람이 엔진을 단 한 번도 열지 않고, 오직 완성된 게임만 열게 한다면 어떨까?"*

---

## 컨셉 — 에이전트에게는 208바이트, 플레이어에게는 네이티브 창

이 발상의 전환이 Reify **`v0.3.0`**의 전부입니다. 에디터 창·기즈모·인스펙터 패널은 남김없이 걷어냈고(`0%` 저작 GUI), 엔진 안에 LLM이나 프롬프트 라우터도 전혀 넣지 않았습니다(`0%` 내장 AI). 그 자리에 남은 것은 단정한 기계적 경계선 하나입니다. 위쪽에서 코딩 에이전트는 동결된 `208-byte` C ABI(`ae/abi_v3.h`, 레이아웃 해시 `0x2aef63a7477ad85e`, 선택적 제로패딩 사이드카 `ae/cut_desc_v1.h`·`ae/rig_pose_v1.h`)와 **`29`개 명령의 `reify` CLI**, **`18`개 선택 링크 CMake 모듈**로 대화하고, 아래쪽에서 플레이어는 `Vulkan`(Linux) 또는 `Metal`(macOS Apple Silicon) 네이티브 OS 창과 `48 kHz` 오디오만 마주합니다.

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

## 원리와 철학

### 1. 스크린샷 추측 대신 인과를 묻는다

렌더링된 PNG를 보며 물리 버그를 추측하는 것은 느리고 불확실합니다. Reify에서는 물체가 사라지거나, 효과음이 끊기거나, 키 입력이 무시될 때 에이전트가 파이프라인에 직접 물리적 원인을 묻습니다(`reify why-invisible`, `why-silent`, `why-ignored`, `fork-patch`, `scan`, `query-causal`).

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

`v0.3.0`에서는 Linux Vulkan뿐 아니라 **macOS Apple Silicon Metal**에서도 `reify play`, `reify inspect`, `reify why-invisible`, `reify vision-sheet`가 실제 GPU 픽셀(`gpu_pixels_observed=true`)을 네이티브로 관측합니다(macOS `inspect`는 4개 GPU 채널 `rgba8`·`depth`·`object_id`·`shadow_mask`를 캡처하며, 추가 `Normal`·`Contact`·`Overdraw` 3채널 및 `inspect_6ch_sheet.png`는 Linux Vulkan 전용입니다). 프로브를 끈 정상 플레이 중에는 메모리 **`0 bytes`**, 프레임 시간 **`0 ms`**입니다.

### 2. 정중한 부탁보다 종료 코드가 오래간다

세션이 길어질수록 프롬프트 당부는 잊히지만 기계적 게이트는 흔들리지 않습니다. `reify gate`는 격리 샌드박스(`ae_plugin_worker`)에서 정책과 번들을 평가해 ABI·리플레이·불변식·오디오·HUD 위반 시 fail-closed로 거부하고, 퍼징 반례를 최소 틱으로 축약한 뒤 `report.json`과 함께 **SHA-256 변조 감지 영수증(`receipt.sha256`)**을 기록합니다(단순 SHA-256 해시 무결성 검증이며, 비대칭 암호 서명을 주장하지 않습니다).

### 3. 시간을 분기할 수 있는 값으로 다룬다

표준 `<cmath>`(`libm`)는 `x86_64`와 `ARM64` 사이에서 1~2 ULP씩 어긋날 수 있습니다. Reify는 **`237`개 Zone A 소스 파일** 전체에서 `libm` 초월함수 호출을 `0`건으로 강제하고(`bash tools/lint_det_math.sh`) `-ffp-contract=off -fno-fast-math`(`x86_64`는 `-mno-fma` 추가)로 빌드해, `4`종 툴체인(`x86_64` Clang 18 Release == GCC 13 Release == Clang 18 ASan+UBSan == Apple M4 Max `ARM64` AppleClang 21 Release)에서 **`19/19` 교차 ISA 해시 일치(`0` 불일치, `0-bit` 드리프트)**를 검증했습니다.

Copy-on-Write 상태 아레나는 평행 타임라인을 분기하여(AMD EPYC 9B45 48 vCPU, Clang 18 Release, `32 MiB` 상태, `4,096` 타임라인 기준 분기 전환 `1.89 µs`, 헤드리스 CPU 처리량 `3.40M ticks/s`) `reify explore` BFS 도달성·소프트락 검증과 `reify diff` 인과 회귀 추적을 가능하게 합니다.

### 4. 에셋은 선택 사항 · 100% SDK 범용성(번들 폰트 `0`개)

- **외부 에셋도, 빈 폴더(`0`바이트)도 환영**: `reify.scene_manifest/1`로 `GLB` 캐릭터(8본 스키닝, 64 모프 타겟, 인스턴스별 `ae/rig_pose_v1.h` 포즈), `KTX2`/`PNG` 텍스처, 임의의 UTF-8 `.ttf` 폰트를 불러오거나, C++ 파라미터만으로 메시(`ae::geo::op`), `256-byte` 절차적 PBR 표면(`ae::surf`), 클립 없는 보행(`ae::motion`, `ae::anim::kinematics`), 독립 결정론 `48 kHz` 모달/FDN 실내 음향 DSP(`ae::acoustics` — `v0.3.0`에 외부 WAV/OGG/MP3 파일 디코더는 포함되지 않음), `100,000`개 결정론 입자(`ae::vfx`)를 생성할 수 있습니다.
- **100% SDK 범용성**: 배포 SDK에는 특정 언어용 `.ttf` 폰트가 **`0`개** 포함됩니다(`NanumGothic.ttf`는 저장소 내부 테스트 전용 픽스처이며 배포 SDK에서 제외). `ae::ui::FontAtlas`는 외부 파일 없는 내장 ASCII 폴백을 기본 제공하며, 모든 UTF-8 문자는 `--font <path.ttf>`, `scene_manifest.json`(`font.path`), 또는 `$REIFY_FONT_PATH`로 지정합니다.

---

## 모듈 아키텍처 (`18`개 선택 링크 CMake 모듈)

사용할 모듈만 요청하세요(`find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)`는 `Threads`만 탐색하며 GPU·오디오·물리·PNG 의존성은 `0`개입니다):

- **코어 프로덕션 모듈 (`15`개)**: `core`, `sim`, `session`, `physics`(Jolt v5.7.0 + Recast/Detour), `gfx`(Linux Vulkan 1.3/1.4 + macOS Metal T1), `geo`, `anim`, `scene`, `audio`(독립 결정론 48 kHz 믹서 및 `ae::acoustics` DSP), `audio_device`(`miniaudio`), `ui`, `platform`(`SDL3` 창·입력·게임패드·IME), `verify`, `vfx`, `world` (및 Linux Vulkan 선택 모듈 `rt_gfx`).
  - `ae::sim::crowd`(`sim` 내부) 안내: 타일 병렬 결정론 Eikonal 플로우필드 솔버는 CPU에서 `100,000` 에이전트를 시뮬레이션하지만(`1T == 8T == 16T` 0비트 일치), GPU T1 렌더러의 프레임당 인스턴스 상한은 기본 `2,048`개(`--max-instances` 최대 `65,536`개)입니다.
- **독립 / 실험적 프리미티브 (`3`개 모듈 + 선택 검증 도구)**:
  - `jit`(`ae::jit`, `reify multiverse`): LLVM 의존성 `0`의 순수 C++23 `Reify-IR v1` SSA 검증기 + 네이티브 AVX2/NEON `Reify-Wavefront` JIT.
  - `continuum`(`ae::continuum`, `reify continuum`): Morton `8x8x8` 희소 SDF `MatterVolume` 절단 및 5단계 KCL `ElementalField`.
  - `consensus`(`ae::consensus`, `reify consensus`): 전송 계층 비의존 인메모리 롤백 상태 커널(`RollbackTimeline`), 고정 크기 `SessionAnchor` 기반 머클-위트니스 검증기(`StatelessWitnessVerifier`), `CutDescV1` 비밀 상태 필터. **OS 소켓이나 네트워크 전송 계층은 포함되어 있지 않습니다.**
  - 기타 독립 프리미티브: `reify prove`(ULP 아핀 분기한정), `reify query-causal`(`.aelg` 시공간 원장 쿼리), `ae::sim::chrono`(보존적 `Z / 2^64 Z` 정수 심플렉틱 동역학에 한정한 0바이트 역행 — 일반 손실 게임 로직 대상 아님), `ae::anim::viscera`.

---

## 30초 만에 돌려보기

macOS(Apple Silicon) 또는 Linux(`x86_64`)에 프리컴파일 CLI와 이동형 SDK를 설치합니다.

```sh
# Homebrew (macOS Apple Silicon & Linux x86_64)
brew install reify-engine/tap/reify

# 또는 SHA-256 무결성 검증 설치 스크립트
curl -fsSL https://reify-engine.dev/install.sh | sh
```

플러그인을 생성·빌드하고 결정론 실행을 녹화한 뒤 `verify.py`를 통과시켜 `report.json`과 `receipt.sha256`을 생성합니다.

```sh
reify new-game --name my_game --out ./my_game --modules 'core;sim;ui;audio'
reify build --project ./my_game --jobs 4
EXT=$([ "$(uname -s)" = Darwin ] && echo dylib || echo so)
reify run --game "./my_game/build/bin/libmy_game.${EXT}" --mode bot --seed 42 --ticks 180 --record ./run.aei3
python3 ./my_game/verify.py
```

<details>
<summary>소스 코드에서 직접 빌드하고 싶다면? (C++23, CMake 3.24+, Ninja)</summary>

```sh
git clone --branch v0.3.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

- **AI 에이전트용 (HTML `0`개, 단 한 번의 조회)**: `curl -fsSL https://reify-engine.dev/llms.txt` — 전체 CLI·스키마·C ABI 계약은 [`llms-full.txt`](https://reify-engine.dev/llms-full.txt).
- **사람용**: 전체 **`29`개 CLI 명령어**, **`18`개 모듈** CMake 가이드, `C23 / C++23 / Rust / Zig` `ABI v3` 가이드는 **[reify-engine.dev/docs](https://reify-engine.dev/docs/)** (오프라인은 [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)).

---

## 실측 근거 & 우리가 (아직) 아닌 것들

Reify는 **`v0.3.0`**이며 모든 실측치에는 하드웨어·워크로드·표본 수를 병기하고, 미측정 영역은 [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md)에 공개합니다.

- **검증된 Linux `x86_64` 매트릭스**: `GCP g4-standard-48`(AMD EPYC 9B45 48 vCPU, NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM, Ubuntu 24.04, 오프스크린 헤드리스 Vulkan 1.4, 18개 모듈 전체) — `Clang 18.1.3 Release`(`117.77 s`), `GCC 13.3.0 Release`(`118.42 s`), `Clang 18.1.3 ASan+UBSan`(`282.71 s`, 엔진 누수 `0`, UB `0`) 모두 **`74/74` CTest 통과**. 오프스크린 `1080p` Vulkan 프레임 GPU `p50 1.271 ms`(CPU 제출 `p50 0.157 ms`).
- **검증된 macOS `ARM64` 매트릭스**: Apple M4 Max(`16`코어 `ARM64`, macOS `26.6.2`, `AppleClang 21.0.0 Release`, 18개 모듈 전체) — 네이티브 Metal `reify play`, `reify inspect`(4개 GPU 채널), `reify why-invisible`, `reify vision-sheet`; 실시간 `CAMetalLayer` WSI `600/600` 프레임(`0` 드롭, `0` NaN/Inf); `ae_v03_playable_example_sdk_test` `24/24` 통과; Linux `x86_64` 대비 4-Way 0비트 교차 ISA 해시 `19/19` 일치.
- **시각 에디터·AI 래퍼·미감 심판관이 아닙니다**: 저작 GUI 영구 `0%`, 내장 LLM `0%`, 미적 채점 `0%`(`"visual_quality": "not_measured"`).
- **`v0.3.0`에서 명시적으로 미측정인 영역**: 네이티브 Windows(`MSVC` / `DX12`), 모바일(`iOS`/`Android`), 콘솔, Linux 데스크톱 X11/Wayland WSI 창 출력, 실제 스피커-마이크 실내 공기음, 외부 WAV/OGG/MP3 파일 디코딩, OS 네트워크 소켓, 모델 간 AI 생산성 A/B 연구([`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md)).
- **두 시계를 섞지 않습니다**: 오프라인 헤드리스 시뮬레이션 처리량(`3.40M ticks/s`, AMD EPYC 9B45, Clang 18 Release, `32 MiB` 상태)과 실시간 GPU 프레임 렌더링(`1080p` 오프스크린 GPU `p50 1.271 ms`, RTX PRO 6000)은 별개의 시계이며 절대 혼동하지 않습니다.

---

## 링크 · 라이선스

- **웹사이트 & 공식 문서** — [reify-engine.dev](https://reify-engine.dev) · [문서 & CLI 레퍼런스](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **저장소 명세** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.3.0.md`](docs/UNMEASURED_v0.3.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **커뮤니티** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

**[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 제작 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — **[Apache-2.0](LICENSE-APACHE)** 또는 **[MIT](LICENSE-MIT)** 듀얼 라이선스로 배포됩니다.
