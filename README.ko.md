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

요즘 쓰이는 `30 GB`짜리 상용 게임 엔진을 열어 보면, 그 안의 거의 모든 장치는 두 가지 신체 조건에 맞춰 빚어져 있습니다. `60 Hz`로 화면을 쫓는 사람의 눈, 그리고 고작 `2 Hz` 속도로 마우스를 딸깍이는 사람의 손목입니다. 뷰포트, 이동 기즈모, 인스펙터 창, 노드 그래프, 적당히 눈감아 주는 부동소수점 연산까지 — 지난 40년간 사람의 손으로 `3D` 세계를 만지기 위해 쌓아 올린 훌륭한 인체공학 가구들입니다.

그런데 AI 코딩 에이전트에게 그 가구들 사이로 게임을 만들라고 시켜 보면 묘하게 우스꽝스러운 장면이 연출됩니다. 상태 기계와 메모리 구조로 곧장 사고하는 프로그램에게 손목용 기즈모를 끌게 하거나, 렌더링된 PNG 스크린샷 한 장을 쥐여 주고 캐릭터 장화가 계단에 `5 cm`쯤 파묻혔는지 눈대중으로 맞혀 보라고 시키는 꼴이니까요. 실제로 아무 결함 없는 깨끗한 화면 `36`장을 두고 시각 검수를 시켜 봤더니, 최상위 모델조차 그중 `17`장에서 있지도 않은 그래픽 버그를 사뭇 진지하게 찾아냈습니다.

> *"사람이 엔진을 단 한 번도 열지 않고, 오직 완성된 게임만 열게 한다면 어떨까?"*

---

## 컨셉 — 에이전트에게는 208바이트, 플레이어에게는 120프레임

이 작고 약간은 고집스러운 발상의 전환이 Reify의 전부입니다. 에디터 창과 기즈모, 인스펙터 패널은 남김없이 걷어냈고(`0%` 저작 GUI), 엔진 안에 LLM이나 프롬프트 라우터를 끼워 넣으려는 유혹도 똑같이 덜어냈습니다(`0%` 내장 AI). 그 자리에 남은 것은 단정한 기계적 경계선 하나입니다. 위쪽에서 코딩 에이전트는 동결된 `208-byte` C ABI(`+ cut_desc_v1.h`)와 `26`개 명령의 `reify` CLI로 대화하고, 아래쪽에서 플레이어는 네이티브 OS 창과 `Vulkan` · `Metal` 화면, `48 kHz` 공간 음향만 마주합니다.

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

## 원리와 철학

### 1. 스크린샷 스무고개 대신 인과를 묻는다

렌더링된 PNG를 비전 모델에 넣고 스무고개를 하는 건 물리 버그를 잡는 꽤 비싼 우회로입니다. Reify에서는 물체가 사라지거나, 효과음이 씹히거나, 키 입력이 먹히지 않을 때 에이전트가 파이프라인에 직접 물리적 원인을 묻습니다(`reify why-invisible`, `why-silent`, `why-ignored`, `fork-patch`, `query-causal`).

```sh
reify why-invisible --game "$GAME" --target entity:42 --tier T1 --tick 1 --assets ./scene.json
# -> entity 42: 0 visible pixels — occluded 100% by entity 99 (1.54 m closer to camera)
```

실눈을 뜨고 어림짐작할 필요가 없습니다. `reify query-causal`은 `.aelg` 시공간 원장에서 발현 인과·민감도·분기 지도를 바로 조회하며, 프로브를 끈 실제 플레이 중에는 메모리 **`0 bytes`**, 프레임 시간 **`0 ms`**로 비용이 전혀 남지 않습니다.

### 2. 정중한 부탁보다 종료 코드가 오래간다

Reify를 설계하기 전, 먼저 **`1,397`회의 블라인드 코딩 세션**(`Opus 5.6`, `GPT-6.3 Astra`)을 돌려 보았습니다. 빈 폴더에서 플레이 가능한 전투 시뮬레이션을 처음 짜내는 일은 오히려 쉬웠습니다(`0/19` 오류). 진짜 절벽은 세션을 거듭하는 수정이었습니다. 아키텍처 규칙이 명세서의 안 읽은 구석에 적혀 있으면 에이전트는 **`44/44`번 모두** 그 규칙을 깨뜨렸고, 문서를 끝까지 읽지 않았다고 실토한 적은 단 한 번도 없었습니다.

에이전트에게 "제발 꼼꼼히 읽어 달라"고 당부하는 프롬프트는 대개 `2`번째 세션을 넘기지 못합니다. 대신 `reify gate`가 격리 샌드박스에서 검증하고, `reify deadline`과 `reify obligations`가 `cut_desc_v1.h` 마감·세이브 쌍 불변식을 검사하며, `reify prove`가 ULP 아핀 분기한정으로 연속 경계를 증명하고, `reify gate`가 `158`틱 버그를 **`1 ms` 미만에 `5`틱 최소 반례**로 압축합니다.

### 3. 시간을 분기할 수 있는 값으로 다룬다

표준 `<cmath>`(`libm`)는 `x86_64`와 Apple Silicon 사이에서 소리 없이 한두 비트씩 어긋나며, 어제 잡은 재현 테이프를 오늘의 미궁으로 만들곤 합니다. Reify는 **`157`개 시뮬레이션 파일** 전체에서 `libm` 호출을 금지해, `4`종 툴체인(`x86_64` Clang 18 / GCC 13 / ASan+UBSan == `ARM64` AppleClang)에서 `1`스레드든 `32`스레드든 **`0-bit` 드리프트**를 보장합니다.

시간이 흔들리지 않으면 코드처럼 가지를 치고 컴파일할 수 있습니다. Copy-on-Write 아레나가 **`4,096`개 평행 타임라인(`1.89 µs` 전환)**을 분기하고, `ae::jit`(`Reify-IR v1` + `Reify-Wavefront` AVX2/NEON + `Reify-Slack`, LLVM 의존성 `0`)은 `reify multiverse`로 `8,192`개 우주를 `0-bit` 교차 ISA 일치로 실행합니다.

### 4. 에셋은 선택 사항 — 빈 폴더(`0`바이트)도 환영한다

준비된 `GLB` 캐릭터, `KTX2` 텍스처, `TTF` 폰트가 있다면 평소처럼 그대로 불러오면 됩니다. 반대로 Blender도 `.wav` 효과음 팩도 없는 텅 빈 폴더에서 출발하더라도, 결정론 수학·물리 커널이 평범한 숫자 파라미터만으로 닫힌 `3D` 메시, `256-byte` 절차적 표면, 물리 기반 보행(`ae::motion`, `ae::anim::kinematics`, `ae::anim::viscera`), 충돌 직결 `48 kHz` 공간 잔향, `100,000`개 입자를 직접 빚어냅니다.

만든 사람만 아는 암묵지 없이도 정말 굴러가는지 확인하려고, 새 에이전트 세션에 설치된 공개 SDK와 복합 버그 `5`개가 숨은 고장 난 게임만 건네 보았습니다. 전체 `46`회 도구 호출 동안 엔진 내부 소스 열람 `0`회, 사람 힌트 `0`회였지만, CLI 프로브와 `reify gate`만으로 다섯 가지를 모두 고치고 서명된 통과 증명까지 **`12분 36초`** 만에 받아 냈습니다.

---

## 30초 만에 돌려보기

macOS(Apple Silicon) 또는 Linux(`x86_64`)에 프리컴파일 CLI와 이동형 SDK를 설치합니다.

```sh
# Homebrew (macOS Apple Silicon & Linux x86_64)
brew install reify-engine/tap/reify

# 또는 SHA-256 무결성 검증 설치 스크립트
curl -fsSL https://reify-engine.dev/install.sh | sh
```

플러그인을 생성하고 `1 s` 안에 빌드한 뒤, 결정론 실행을 녹화하고 게이트까지 통과시켜 봅니다.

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
git clone --branch v0.2.0 https://github.com/reify-engine/reify.git && cd reify
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit' \
  -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.reify"
cmake --build build --target install
export PATH="$HOME/.reify/bin:$PATH"
```

</details>

README는 현관문이지 백과사전이 아니기에, 상세 레퍼런스는 에이전트와 사람 각자에게 가장 편한 형태로 홈페이지에 따로 마련해 두었습니다.

- **AI 에이전트용 (HTML 태그 `0`개, 단 한 번의 조회)**: `curl -fsSL https://reify-engine.dev/llms.txt` — 전체 CLI · 스키마 · C ABI 계약을 한 번에 읽히려면 [`llms-full.txt`](https://reify-engine.dev/llms-full.txt) 주소를 바로 넘겨주세요.
- **사람용**: 전체 `26`개 CLI 명령어(`deadline`, `obligations`, `multiverse`, `prove`, `query-causal` 포함), 필요한 것만 골라 묶는 `16`개 CMake 모듈 가이드(`COMPONENTS core` 또는 `core jit` 요청 시 GPU · 오디오 · 물리 라이브러리 링크 `0`개), `C23 / C++23 / Rust / Zig` `ABI v3` 가이드는 **[reify-engine.dev/docs](https://reify-engine.dev/docs/)**(오프라인은 [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md))에 정리되어 있습니다.

---

## 우리가 (아직) 아닌 것들

Reify는 이제 **`v0.2.0`**입니다. 만능 공구함이 아니라 한 가지 일에만 고집스럽게 맞춘 작은 공구이기에, 우리가 하지 않는 일과 아직 못 해본 일을 솔직하게 적어 둡니다.

- **아티스트를 위한 시각 에디터가 아닙니다**: 뷰포트 기즈모와 타임라인, 머티리얼 그래프가 중심인 작업이라면 수십 년간 장인정신으로 다듬어진 Unreal, Unity, Godot가 정말 훌륭한 도구들입니다 — 기꺼이 그 엔진들을 쓰시길 권합니다. Reify는 앞으로도 영구히 저작 GUI `0%`로 남습니다.
- **AI 래퍼도, 미감 심판관도 아닙니다**: 엔진 안에는 내장 LLM도, 미적 채점기도 `0%`입니다(`"visual_quality": "not_measured"`). 프레임에 NaN이 없고 점프가 벽을 뚫지 않는다는 사실은 기계적으로 증명해 주지만, 노을이 아름다운지 점프 손맛이 좋은지는 여전히 당신과 에이전트의 몫입니다.
- **아직 조촐한 `v0.2.0` 플랫폼 범위**: Linux `x86_64`(`Vulkan 1.3/1.4` 오프스크린, Clang 18 / GCC 13 / ASan+UBSan 3종 구성 `68/68` CTest 통과)와 macOS Apple Silicon(네이티브 `Metal` + 실시간 창 출력 + `MAP_JIT` NEON, 4-Way 0비트 일치)에서는 혹독하게 검증했지만, 네이티브 Windows(`MSVC` / `DX12`), 모바일, 콘솔, Linux 데스크톱 창 출력, 실제 스피커·마이크 사이 실내 공기음은 **아직 구현하거나 측정하지 않았습니다**([`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md)).
- **두 시계를 섞어 부풀리지 않습니다**: 오프라인 헤드리스 시뮬레이션 처리량(`3.40M ticks/s`)과 실시간 프레임 렌더링은 서로 다른 시계 위에서 돌아가며, 어떤 수치에서도 두 시계를 섞어 쓰지 않습니다.

---

## 링크 · 라이선스

- **웹사이트 & 공식 문서** — [reify-engine.dev](https://reify-engine.dev) · [문서 & CLI 레퍼런스](https://reify-engine.dev/docs/) · [`llms.txt`](https://reify-engine.dev/llms.txt) · [`llms-full.txt`](https://reify-engine.dev/llms-full.txt)
- **저장소 명세** — [`docs/REIFY_SDK.md`](docs/REIFY_SDK.md) · [`docs/UNMEASURED_v0.2.0.md`](docs/UNMEASURED_v0.2.0.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`GOVERNANCE.md`](GOVERNANCE.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **커뮤니티** — [GitHub Discussions](https://github.com/reify-engine/reify/discussions) · [Issues](https://github.com/reify-engine/reify/issues) · [X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)

**[Moonsun Kim (@moonsunkim)](https://github.com/moonsunkim)** 제작 · **[X (@moonsunkim_1234)](https://x.com/moonsunkim_1234)** — **[Apache-2.0](LICENSE-APACHE)** 또는 **[MIT](LICENSE-MIT)** 듀얼 라이선스로 배포됩니다.
