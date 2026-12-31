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
  <a href="https://reify-engine.dev/play/">실시간 웹 데모 (<code>/play/</code>)</a> ·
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

이 발상의 전환이 Reify **`v0.3.2`**의 전부입니다. 에디터 창·기즈모·인스펙터 패널은 남김없이 걷어냈고(`0%` 저작 GUI), 엔진 안에 LLM이나 프롬프트 라우터도 전혀 넣지 않았습니다(`0%` 내장 AI). 그 자리에 남은 것은 단정한 기계적 경계선 하나입니다. 위쪽에서 코딩 에이전트는 동결된 `208-byte` C ABI(`ae/abi_v3.h`, 레이아웃 해시 `0x2aef63a7477ad85e`, 선택적 제로패딩 사이드카 `ae/cut_desc_v1.h`·`ae/rig_pose_v1.h`·`ae/vfx_batch_v1.h`)와 **`29`개 명령의 `reify` CLI**, **`18`개 선택 링크 CMake 모듈**로 대화하고, 아래쪽에서 플레이어는 `Vulkan`(Linux) 또는 `Metal`(macOS Apple Silicon) 네이티브 OS 창과 `48 kHz` 오디오만 마주합니다.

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

## 원리와 철학

### 1. 스크린샷 추측 대신 인과를 묻는다

렌더링된 PNG를 보며 물리 버그를 추측하는 것은 느리고 불확실합니다. Reify에서는 물체가 사라지거나, 효과음이 끊기거나, 키 입력이 무시될 때 에이전트가 파이프라인에 직접 물리적 원인을 묻습니다(`reify why-invisible`, `why-silent`, `why-ignored`, `fork-patch`, `scan`, `query-causal`).

```sh
reify why-invisible --game "$GAME" --target entity:513 --tier T3 --tick 122 --assets ./scene.json
# -> entity 513: 0 visible pixels — DEPTH_OCCLUDED (19,994 frags; entity 523 covers 54.8% at 1.79 m gap)
```

<p align="center">
  <img src="docs/assets/reify-causal-proof.png" alt="Reify v0.3.0 실엔진 인과 관측 증빙: 왼쪽은 3D 드로우 1,032개·PBR 머티리얼 34개의 실제 1080p Vulkan T3 프레임, 오른쪽은 reify inspect 다중 GPU 채널(Depth D32F Rev-Z, Packed ObjectID, Contact/Shadow)과 entity 513이 0픽셀이며 1.7859m 앞의 entity 523에 의해 100% DEPTH_OCCLUDED되었음을 밝히는 reify why-invisible 실제 JSON 출력(비활성 시 0 B VRAM · 0 ms)." width="100%">
</p>

`v0.3.0`에서는 Linux Vulkan뿐 아니라 **macOS Apple Silicon Metal**에서도 `reify play`, `reify inspect`, `reify why-invisible`, `reify vision-sheet`가 실제 GPU 픽셀(`gpu_pixels_observed=true`)을 네이티브로 관측합니다(macOS `inspect`는 4개 GPU 채널 `rgba8`·`depth`·`object_id`·`shadow_mask`를 캡처하며, 추가 `Normal`·`Contact`·`Overdraw` 3채널 및 `inspect_6ch_sheet.png`는 Linux Vulkan 전용입니다). 프로브를 끈 정상 플레이 중에는 메모리 **`0 bytes`**, 프레임 시간 **`0 ms`**입니다.

### 2. 정중한 부탁보다 종료 코드가 오래간다

세션이 길어질수록 프롬프트 당부는 잊히지만 기계적 게이트는 흔들리지 않습니다. `reify gate`는 격리 샌드박스(`ae_plugin_worker`)에서 정책과 번들을 평가해 ABI·리플레이·불변식·오디오·HUD 위반 시 fail-closed로 거부하고, 퍼징 반례를 최소 틱으로 축약한 뒤 `report.json`과 함께 **SHA-256 변조 감지 영수증(`receipt.sha256`)**을 기록합니다(단순 SHA-256 해시 무결성 검증이며, 비대칭 암호 서명을 주장하지 않습니다).

### 3. 시간을 분기할 수 있는 값으로 다룬다

표준 `<cmath>`(`libm`)는 `x86_64`와 `ARM64` 사이에서 1~2 ULP씩 어긋날 수 있습니다. Reify는 **`237`개 Zone A 소스 파일** 전체에서 `libm` 초월함수 호출을 `0`건으로 강제하고(`bash tools/lint_det_math.sh`) `-ffp-contract=off -fno-fast-math`(`x86_64`는 `-mno-fma` 추가)로 빌드해, `4`종 툴체인(`x86_64` Clang 18 Release == GCC 13 Release == Clang 18 ASan+UBSan == Apple M4 Max `ARM64` AppleClang 21 Release)에서 **`19/19` 교차 ISA 해시 일치(`0` 불일치, `0-bit` 드리프트)**를 검증했습니다.

Copy-on-Write 상태 아레나는 평행 타임라인을 분기하여(AMD EPYC 9B45 48 vCPU, Clang 18 Release, `32 MiB` 상태, `4,096` 타임라인 기준 분기 전환 `1.89 µs`, 헤드리스 CPU 처리량 `3.40M ticks/s`) `reify explore` BFS 도달성·소프트락 검증과 `reify diff` 인과 회귀 추적을 가능하게 합니다.

### 4. 에셋은 선택 사항 · 100% SDK 범용성(번들 폰트 `0`개)

- **외부 에셋도, 빈 폴더(`0`바이트)도 환영**: `reify.scene_manifest/1`로 `GLB` 캐릭터(8본 스키닝, 64 모프 타겟, 인스턴스별 `ae/rig_pose_v1.h` 포즈), `KTX2`/`PNG` 텍스처, 임의의 UTF-8 `.ttf` 폰트를 불러오거나, C++ 파라미터만으로 메시(`ae::geo::op`), `256-byte` 절차적 PBR 표면(`ae::surf`), 클립 없는 보행(`ae::motion`, `ae::anim::kinematics`), 독립 결정론 `48 kHz` 모달/FDN 실내 음향 DSP(`ae::acoustics` — `v0.3.2`에 외부 WAV/OGG/MP3 파일 디코더는 포함되지 않음), `100,000`개 결정론 입자(`ae::vfx`)를 생성할 수 있습니다.
- **100% SDK 범용성**: 배포 SDK에는 특정 언어용 `.ttf` 폰트가 **`0`개** 포함됩니다(`NanumGothic.ttf`는 저장소 내부 테스트 전용 픽스처이며 배포 SDK에서 제외). `ae::ui::FontAtlas`는 외부 파일 없는 내장 ASCII 폴백을 기본 제공하며, 모든 UTF-8 문자는 `--font <path.ttf>`, `scene_manifest.json`(`font.path`), 또는 `$REIFY_FONT_PATH`로 지정합니다.

---

## 왜 상용 편의 래퍼는 뺐는가 — 그리고 왜 날것의 코드만으로는 부족한가

**비대칭 난이도 — 상용 편의 기능과 스토어 마법사를 의도적으로 비운 이유.** `30 GB`짜리 기존 엔진의 상당 부분은 사람의 손과 눈을 돕는 인지 보조 장치입니다. 인스펙터 도크, 비주얼 상태 그래프, `.meta` 에셋 데이터베이스, 원클릭 스토어 패키징 마법사가 대표적입니다. 얇은 패키징 스크립트나 `CMakeLists.txt`, JSON 매니페스트를 텍스트로 쓰는 일은 AI 코딩 에이전트에게 숨 쉬듯 자연스럽지만, 불투명한 GUI 모달을 클릭하거나 꼬인 `.meta` 캐시를 푸는 일은 에이전트를 마비시킵니다. Reify는 코어를 순수하게 유지하기 위해 이런 사람용 편의 래퍼를 설계상 영구히 제외합니다. 반면 아직 구축하지 않은 저수준 OS·그래픽스 백엔드(네이티브 Windows `DX12`, 모바일 RHI 등)는 변명하지 않고 [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md)에 투명하게 구분해 기록합니다.

**`SQLite` / `LLVM` 원칙 — 더 똑똑해진 에이전트도 맨바닥 C++/SDL 대신 엔진을 쓰는 이유.** 뛰어난 코딩 모델이라면 단일 파일 프로토타입쯤은 맨바닥에서 짤 수 있습니다. 개발자가 `SQLite`를 안 쓰고 직접 파일 I/O를 짤 수 있는 것과 같습니다. 하지만 날것의 코드는 **다중 세션 반복 개발**에 들어서는 순간, 넘기 어려운 네 가지 물리적 경계에서 무너집니다.

1. **외부의 기계적 집행**: 에이전트가 게임 코드와 임시 테스트를 한꺼번에 고치면 불변식이 조용히 흘러내립니다. Reify의 격리 샌드박스(`ae_plugin_worker`), `reify gate`(`receipt.sha256`), 반례 축약기는 플러그인 바깥에서 계약을 강제합니다(위반 시 `rc=1`).
2. **오버헤드 `0`의 하드웨어 인과 관측**: `2D` PNG 스크린샷으로 버그를 추측하거나 디버그 `printf`를 다시 컴파일하는 대신, 비활성 시 `0 B / 0 ms`인 GPU·오디오·입력 프로브(`why-invisible`, `inspect`, `why-silent`, `why-ignored`)에 직접 묻습니다.
3. **공짜 멀티버스와 교차 ISA `0-Bit` 물리**: 표준 `libm`과 힙 할당은 `x86_64`와 `ARM64` 사이에서 드리프트합니다. Reify의 `0`-`libm` 수학과 `1.89 µs` Copy-on-Write 아레나 위에 `208-byte` C ABI 플러그인을 얹으면 인과 `diff`, `fork-patch` 전후 픽셀 비교, `explore` 도달성 증명, `ae::consensus` 인메모리 롤백이 따라옵니다.
4. **실리콘 배관의 상각**: 프로젝트마다 Vulkan/Metal 동기화, 결정론 `Jolt` 물리, 무할당 `48 kHz` DSP를 수만 줄씩 다시 짜는 일은 정작 게임 메커닉에 써야 할 컨텍스트 예산을 소모합니다.

---

## 모듈 아키텍처 (`18`개 선택 링크 CMake 모듈)

사용할 모듈만 요청하세요(`find_package(Reify 0.3 CONFIG REQUIRED COMPONENTS core)`는 `Threads`만 탐색하며 GPU·오디오·물리·PNG 의존성은 `0`개입니다):

- **코어 프로덕션 모듈 (`15`개)**: `core`, `sim`, `session`, `physics`(Jolt v5.7.0 + Recast/Detour), `gfx`(Linux Vulkan 1.3/1.4 + macOS Metal T1), `geo`, `anim`, `scene`, `audio`(독립 결정론 48 kHz 믹서 및 `ae::acoustics` DSP), `audio_device`(`miniaudio`), `ui`, `platform`(`SDL3` 창·입력·게임패드·IME), `verify`, `vfx`, `world` (및 Linux Vulkan 선택 모듈 `rt_gfx`).
  - `ae::sim::crowd`(`sim` 내부) 안내: 타일 병렬 결정론 Eikonal 플로우필드 솔버는 CPU에서 `100,000` 에이전트를 시뮬레이션하지만(`1T == 8T == 16T` 0비트 일치), GPU T1 렌더러의 프레임당 인스턴스 상한은 기본 `2,048`개(`--max-instances` 최대 `65,536`개)입니다.
- **독립 / 실험적 프리미티브 (`3`개 모듈 + 선택 검증 도구)**:
  - `jit`(`ae::jit`, `reify multiverse`): LLVM 의존성 `0`의 순수 C++23 `Reify-IR v1` SSA 검증기 + 네이티브 AVX2/ASIMD `Reify-Wavefront` JIT.
  - `continuum`(`ae::continuum`, `reify continuum`): Morton `8x8x8` 희소 SDF `MatterVolume` 절단 및 5단계 KCL `ElementalField`.
  - `consensus`(`ae::consensus`, `reify consensus`): 전송 계층 비의존 인메모리 롤백 상태 커널(`RollbackTimeline`), 고정 크기 `64-byte` `SessionAnchor` 머클-위트니스 검증기(`StatelessWitnessVerifier`), `CutDescV1` 비밀 상태 필터. **OS 소켓이나 네트워크 전송 계층은 포함되어 있지 않습니다.**
  - 기타 독립 프리미티브: `reify prove`(ULP 아핀 분기한정), `reify query-causal`(`.aelg` 시공간 원장 쿼리), `ae::sim::chrono`(보존적 `Z / 2^64 Z` 정수 심플렉틱 동역학에 한정한 0바이트 역행 — 일반 손실 게임 로직 대상 아님), `ae::anim::viscera`.

---

## 30초 만에 돌려보기

macOS(Apple Silicon) 또는 Linux(`x86_64`)에 프리컴파일 CLI와 이동형 SDK를 설치하거나, 무설치 **`149 KB`(gzip `47 KB`) C++23 `WASM32` 결정론 멀티버스**를 **[reify-engine.dev/play/](https://reify-engine.dev/play/)**에서 바로 실행해 보세요.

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
git clone --branch v0.3.2 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

- **AI 에이전트용 (HTML `0`개, 단 한 번의 조회)**: `curl -fsSL https://reify-engine.dev/llms.txt` — 전체 CLI·스키마·C ABI 계약은 [`llms-full.txt`](https://reify-engine.dev/llms-full.txt).
- **MCP 호환 코딩 에이전트용**: 외부 의존성 없는 내장 **`29`-도구 `MCP` stdio 서버**(`python3 adapters/mcp/reify_mcp_server.py`)와 드롭인 스킬 팩 **[`reify-agent-skill`](https://github.com/reify-engine/reify-agent-skill)**을 바로 연결할 수 있습니다.
- **사람용**: **[reify-engine.dev/play/](https://reify-engine.dev/play/)**에서 브라우저 멀티버스를 체험하거나, 전체 **`29`개 CLI 명령어**, **`18`개 모듈** CMake 가이드, `C23 / C++23 / Rust / Zig` `ABI v3` 바인딩을 **[reify-engine.dev/docs](https://reify-engine.dev/docs/)**에서 확인하세요(오프라인: [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md)).

---

## 실측 근거 & 적합성

Reify는 **`v0.3.2`**이며 모든 실측치에는 하드웨어·워크로드·표본 수를 병기합니다. 아래 물리 GPU/Metal 실측치는 **봉인된 `v0.3.0` 물리 하드웨어 기준선**이며, `v0.3.2` Stage 2 물리 RTX PRO 6000 / M4 Max 재측정 계획과 모든 미측정 영역은 [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md)에 공개합니다.

### 에이전트 엔지니어링 루프: 기존 방식 vs. Reify (봉인된 `v0.3.0` 하드웨어 기준선)

| 단계 | 기존 GUI / 맨바닥 코드 루프 | Reify 기계적 루프 (`v0.3.0` 기준선) |
|---|---|---|
| **장면·버그 관측** | `2D` PNG 스크린샷 추측 또는 임시 `printf` 재컴파일 | `reify inspect`·`why-invisible` 실제 GPU `rgba8`/`depth`/`object_id`/`shadow` 채널(Linux Vulkan & macOS Metal; 비활성 시 `0 B / 0 ms`) |
| **다중 세션 회귀 방어** | 세션마다 흐려지는 프롬프트 당부·함께 수정되는 테스트 | 격리 `ae_plugin_worker` 샌드박스 + `reify gate`(`receipt.sha256`) + 최소 반례 축약(`rc=1` fail-closed) |
| **상태 분기·리플레이** | `O(N)` 직렬화 비용 및 CPU 간 `libm` 부동소수점 드리프트 | `1.89 µs` CoW 타임라인 분기, `3.40M ticks/s` 헤드리스 CPU(AMD EPYC 9B45, `32 MiB`), `4-way 0-bit` `Linux x86_64 Clang18/GCC13/ASan == Apple M4 Max ARM64`, `libm` `0`회 |
| **실시간 GPU 프레임 시계** | 오프라인 수치와 실시간 프레임 시간을 혼용 | 시뮬레이션 시계와 엄격 분리: `1080p` 오프스크린 Vulkan GPU `p50 1.271 ms`(RTX PRO 6000); Apple M4 Max 실시간 Metal `CAMetalLayer` `600/600` 프레임(`0` 드롭, `0` NaN/Inf) |
| **용량·에이전트 온보딩** | `30+ GB` 에디터 설치 및 수동 GUI 프로젝트 구성 | 선택 링크 `core`(외부 의존 `0`), `brew install`, `149 KB`(gzip `47 KB`) WASM 데모(`/play/`), `llms-full.txt`, `29`-도구 `MCP` stdio 어댑터 |

### 솔직한 적합성 매트릭스

| 구분 | 지금 잘 맞는 용도 (v0.3.2) | (아직) 맞지 않는 용도 |
|---|---|---|
| **저작 워크플로** | `29`개 CLI / `MCP` 기반 자율 AI 게임 제작·반복 수정·퍼징·CI 게이팅 | 사람의 시각적 레벨·머티리얼·타임라인 GUI 편집(설계상 저작 GUI 영구 `0%`) |
| **대상 플랫폼** | macOS Apple Silicon(네이티브 `Metal` WSI + `ASIMD` JIT) & Linux `x86_64`(오프스크린 `Vulkan 1.3/1.4` + `AVX2` JIT) | 네이티브 Windows(`MSVC`/`DX12`), 모바일(`iOS`/`Android`), 콘솔, Linux 데스크톱 X11/Wayland WSI([`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md)) |
| **시뮬레이션·상태** | 결정론 리플레이, `ae::consensus` 인메모리 롤백 및 `64-byte` 세션 앵커, `explore` 증명, `208-byte` `C23/C++23/Rust/Zig` 플러그인 | 완제품 멀티플레이 OS 네트워크 소켓, 또는 임의 손실 로직의 0바이트 역행(`ae::sim::chrono`는 모듈러 `Z / 2^64 Z` 한정) |
| **에셋·오디오** | 절차적 합성(`ae::geo::op`, `ae::surf`, `ae::acoustics` `48 kHz` DSP) 또는 `scene_manifest` 기반 `GLB`/`KTX2`/`PNG`/UTF-8 `.ttf` | 번들 `WAV`/`OGG`/`MP3` 파일 디코더, 번들 지역 폰트(`0`개 배포), 미감/재미 자동 채점(`"visual_quality": "not_measured"`) |

- **검증된 Linux `x86_64` 매트릭스 (봉인된 `v0.3.0` 기준선)**: `GCP g4-standard-48`(AMD EPYC 9B45 48 vCPU, NVIDIA RTX PRO 6000 Blackwell 96 GiB VRAM, Ubuntu 24.04, 오프스크린 헤드리스 Vulkan 1.4, 18개 모듈 전체) — `Clang 18.1.3 Release`(`117.77 s`), `GCC 13.3.0 Release`(`118.42 s`), `Clang 18.1.3 ASan+UBSan`(`282.71 s`, 엔진 누수 `0`, UB `0`) 모두 **`74/74` CTest 통과**; `1080p` Vulkan GPU `p50 1.271 ms`(CPU 제출 `p50 0.157 ms`).
- **검증된 macOS `ARM64` 매트릭스 (봉인된 `v0.3.0` 기준선)**: Apple M4 Max(`16`코어 `ARM64`, macOS `26.6.2`, `AppleClang 21.0.0 Release`, 18개 모듈 전체) — 네이티브 Metal `play`, `inspect`(4개 GPU 채널), `why-invisible`, `vision-sheet`; 실시간 `CAMetalLayer` WSI `600/600` 프레임(`0` 드롭, `0` NaN/Inf); `ae_v03_playable_example_sdk_test` `24/24` 통과; Linux `x86_64` 대비 4-Way 0비트 교차 ISA 해시 `19/19` 일치.
- **두 시계를 섞지 않습니다**: 오프라인 헤드리스 시뮬레이션 처리량(`3.40M ticks/s`)과 실시간 GPU 프레임 렌더링(`1.271 ms` GPU `p50`, 봉인된 `v0.3.0` 기준선)은 별개의 시계이며, `v0.3.2` 물리 GPU/Metal RC 재측정 및 미측정 하드웨어·실내 공기음·모델 간 생산성 영역은 [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md)에 공개합니다.

---

## 링크 · 라이선스

- **웹사이트 & 데모** — [reify-engine.dev](https://reify-engine.dev) · [실시간 웹 데모 (`/play/`)](https://reify-engine.dev/play/) · [문서 & CLI 레퍼런스](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **명세 & 에이전트 어댑터** — [`adapters/mcp/reify_mcp_server.py`](adapters/mcp/reify_mcp_server.py) · [`reify-agent-skill`](https://github.com/reify-engine/reify-agent-skill) · [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.3.2.md`](docs/UNMEASURED_v0.3.2.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md)
- **커뮤니티** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

**[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 제작 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — **[Apache-2.0](LICENSE-APACHE)** 또는 **[MIT](LICENSE-MIT)** 듀얼 라이선스로 배포됩니다.
