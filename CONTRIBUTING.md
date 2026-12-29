# Contributing to Reify v0.1.0

Welcome! Reify is a **100% deterministic, zero-GUI C++23 game engine** designed to be driven by any external AI agent (Claude, Gemini, Codex/GPT, or open-weight agents) through unambiguous contracts (`ae/abi_v3.h`, JSON Schemas, and the `reify` CLI) — and engineered by both **autonomous AI coding agents** and **human C++23 systems engineers**.

Before opening a pull request or RFC, read [`GOVERNANCE.md`](GOVERNANCE.md) to verify your change complies with Reify's 5 Constitutional Axioms and Out-of-Scope Cut List.

## Official Repository Language Policy

All commits, tags, release notes, issues, pull requests, RFCs, code comments, diagnostic messages, and technical documentation in `reify-engine/reify` are conducted **strictly in English** so global engineers and AI agents share a single canonical engineering channel. Localized entry READMEs are maintained exclusively at `README.ko.md`, `README.ja.md`, and `README.zh-CN.md`.

---

## 1. Quick Build & Verification Presets

Reify uses **zero-bloat selective module compilation** (`AE_ENABLED_MODULES`). CMake resolves requested modules and their dependencies. Enabling `gfx` also enables `vfx`.

### Prerequisites
- **Linux (Ubuntu 24.04)**: `cmake >= 3.24`, `ninja-build`, `clang-18` and/or `g++-13`, `python3`, `libpng-dev`, `zlib1g-dev`.
  - For Vulkan (`gfx`, `vfx`, `rt_gfx`): `libvulkan-dev`, `glslang-tools` (`glslangValidator`), `libshaderc-dev`, `libssl-dev`.
  - For SDL3 (`platform`): `pkg-config`, `libx11-dev`, `libxext-dev`, `libxrandr-dev`, `libxcursor-dev`, `libxi-dev`, `libxfixes-dev`, `libxkbcommon-dev`, `libwayland-dev`, `wayland-protocols`.
- **macOS (Apple Silicon ARM64)**: Xcode Command Line Tools (`AppleClang`), `brew install cmake ninja libpng openssl@3`.
- **Offline / Cached Third-Party Sources**: Pinned third-party dependencies (`JoltPhysics v5.7.0`, `RecastNavigation`, `meshoptimizer v1.3`, `fastgltf`, `xatlas`, `SDL3 3.4.22`) are fetched lazily via `cmake/ae_third_party.cmake`. For offline builds, supply all source trees and transitive dependencies, including simdjson and simdutf. Use `-DREIFY_THIRD_PARTY_CACHE=/path/to/cache -DAE_FETCH_THIRD_PARTY=OFF`.

### Standard Build Presets

Clone the official repository first:

```sh
git clone https://github.com/reify-engine/reify.git
cd reify
```

```sh
# 1. Core + Sim minimal zero-bloat build (default when AE_ENABLED_MODULES is omitted)
cmake -S . -B build-minimal -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-minimal --parallel
ctest --test-dir build-minimal --output-on-failure

# 2. Full CPU + Runtime suite (Clang 18 + ASan + UBSan + -Werror)
cmake -S . -B build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_C_FLAGS="-Werror -fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_CXX_FLAGS="-Werror -fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DAE_ENABLED_MODULES="core;sim;physics;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx" \
  -DAE_BUILD_TESTS=ON
cmake --build build-asan --parallel
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
  ctest --test-dir build-asan --output-on-failure --label-exclude gpu

# 3. Full Release + Vulkan 1.3/1.4 (`gfx`) on Linux GPU hosts (GCC 13)
cmake -S . -B build-gcc -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_C_FLAGS="-Werror" \
  -DCMAKE_CXX_FLAGS="-Werror -ffp-contract=off -fno-fast-math" \
  -DAE_ENABLED_MODULES="core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx" \
  -DAE_BUILD_TESTS=ON -DAE_ENABLE_VULKAN_CTEST=ON
cmake --build build-gcc --parallel
ctest --test-dir build-gcc --output-on-failure

# 4. Apple Silicon macOS (All 15 modules including Native Metal T1)
cmake -S . -B build-macos -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-Werror" \
  -DCMAKE_CXX_FLAGS="-Werror -ffp-contract=off -fno-fast-math" \
  -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)" \
  -DAE_ENABLED_MODULES="core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx" \
  -DAE_BUILD_TESTS=ON
cmake --build build-macos --parallel
ctest --test-dir build-macos --output-on-failure
```

> **Sanitizer SDK Install Guard**: `cmake --install` refuses sanitizer-instrumented builds by default (to prevent shipping sanitizer runtimes or host-path `.rodata`). Build a clean `Release` tree before installing an SDK prefix.

---

## 2. Mandatory Pre-PR Verification Gates

Run all four checks locally before submitting a PR:

1. **Deterministic Math Lint (`0` violations)**:
   ```sh
   bash tools/lint_det_math.sh
   ```
   Enforces zero `libm` transcendental calls (`sin`, `cos`, `pow`, `exp`, `log`, `atan2`, `fmod`, etc.) across `engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx}`.
2. **OSS Hygiene & Leak Scrub (`0` leaks)**:
   ```sh
   # Scan a clean checkout before building. Use out-of-tree builds.
   bash scripts/scrub_oss_check.sh --root .
   ```
   Verifies zero hardcoded user/host paths, private network addresses, or non-public tokens in source, schemas, or docs.
3. **JSON Schema Sync & Validation**:
   Ensure `engine/modules/verify/schemas/*.json` matches embedded CLI schemas (`reify schema --validate <doc.json> --schema <name>`).
4. **Independent Capability Gate (`reify gate`)** *(for ABI v3 game/plugin or verification changes)*:
   ```sh
   ./build-gcc/bin/reify gate \
     --policy policy.json \
     --policy-sha "$(sha256sum policy.json | awk '{print $1}')" \
     --bundle bundle.json \
     --out /tmp/reify_gate_out
   ```
   Must exit `0` with `promotion_authorized: true`, `"visual_quality": "not_measured"`, and an atomically written `receipt.sha256`.

---

## 3. Non-Negotiable C++23 Engineering Invariants

### 3.1 Strict Floating-Point & Zero `libm` in Zone A
- Always compile deterministic targets via `ae_apply_det_flags(<target>)`:
  `-ffp-contract=off -fno-fast-math -fno-associative-math -fno-reciprocal-math -fno-unsafe-math-optimizations` (plus `-msse4.2 -mavx2 -mno-fma` on `x86_64`).
- Never call `<cmath>` transcendentals (`std::sin`, `std::pow`, `std::exp`, etc.) in Zone A modules; use `ae::core::det_sin` and other deterministic functions (`include/ae/core/det_math.hpp`).
- Any SIMD kernel must prove `0-bit` equality across `x86_64 AVX2 == ARM64 NEON == Scalar` over edge cases (`-0.0f`, `+0.0f`, subnormals, large inputs).

### 3.2 Frozen ABI v3 & Zero Implicit Padding
- `engine/modules/core/include/ae/abi_v3.h` (`0x2aef63a7477ad85e`) and `engine/modules/scene/include/ae/scene/scene_abi.h` (`0xdd55abc5503b9d68`) are **frozen** for `0.1.x`.
- No C++ exceptions, RTTI, STL containers, or virtual tables may cross the C ABI boundary.
- Every ABI struct must compile cleanly under both C23 (`-std=c2x -Wall -Wextra -Werror -Wpadded`) and C++23 (`-Wall -Wextra -Werror -Wpadded`) with explicit padding fields and `static_assert(sizeof(...))` / `offsetof(...)` layout guards (`test_abi_v3_c23`, `test_abi_v3_cpp23`).
- Plugin state buffers must remain trivially-copyable POD (`state_align >= 64`, zero raw heap pointers) so `CowRadixArena`, `LSS2`, and `StepperV3` can snapshot/restore safely.

### 3.3 Bounded Memory & Zero Callback Heap Allocations
- Hot simulation, audio mixer/ring, and per-frame rendering callbacks must perform **0 heap allocations** (prefer fixed slabs, ring buffers, and arenas over unbounded `std::vector` growth).
- GPU allocations must route through the `64 MiB` Slab+TLSF suballocator (`gpu_suballocator.cpp`) — never 1:1 `vkAllocateMemory` per resource.
- Long-run memory endurance tests must converge (`engine_bytes <= 1.0 B/tick`, `RssAnon <= 4.0 B/tick` across `>= 100,000` ticks).

### 3.4 Fail-Closed Diagnostics & Zero Silent Drops
- Fix defects at their earliest data, state, or I/O boundary. Never paper over errors with silent `continue` statements, clamped out-of-bounds indices, or synthetic fallback values.
- Capacity overflows and invalid handles must record into `SubmissionLedger` and fail closed under `strict_submission = true`.
- Unexecuted gates must report `"not_run"`, never `"pass"`; unknown gate names must return `UNKNOWN_GATE`.
- Opt-in tracers (`enable_inspect`, `AudioTraceRing`, `InputFateRing`) must incur **`0 B / 0 ms`** overhead when disabled.

### 3.5 Zero-Bloat Selective Linking & Module Isolation
- `engine/` and root `CMakeLists.txt` must **never** reference `games/`.
- Requesting `find_package(Reify 0.1 CONFIG REQUIRED COMPONENTS core)` in an empty `HOME` must never trigger `find_package` probes for Vulkan, Shaderc, PNG, OpenSSL, SDL3, Jolt, or Recast.
- Any new external dependency requires a permissive non-copyleft license (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `zlib`, `Unlicense`, `OFL-1.1`), exact commit/SHA-256 pinning in `cmake/ae_third_party.cmake`, and an entry in `PROVENANCE.tsv` (`0` GPL/LGPL/AGPL).

---

## 4. Guidance for Autonomous AI Coding Agents

AI agents contributing to Reify should follow the same disciplined workflow as human principal engineers:
1. **Inspect before editing**: Read the exact CMake target, ABI header, and schema (`engine/modules/verify/schemas/`) before modifying code.
2. **Preserve single-source dual binding**: Game plugin code using `AE_GAME_V3_EXPORT` (`ae/abi_v3_dispatch.hpp`) must compile identically for both `reify_game_plugin` (`.so`/`.dylib`) and `reify_game_monolithic` (`AE_LINK_MODE_MONOLITHIC=1`) with `0-bit` state parity.
3. **Report empirical evidence only**: Cite exact `file:line` references, commands executed, hardware, sample counts (`n`), and raw SHA-256 / `xxh3_64` digests. Never extrapolate unmeasured platforms or fabricate visual/acoustic quality scores (`"visual_quality": "not_measured"`).
4. **Update `docs/UNMEASURED_v0.1.0.md`**: Any newly added platform capability or unmeasured boundary must be documented honestly.

---

## 5. Dual-License Inbound = Outbound Policy

Reify is dual-licensed under **Apache-2.0 OR MIT**.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in Reify by you (as defined in the Apache-2.0 license) shall be dual-licensed as **Apache-2.0 OR MIT**, without any additional terms or conditions.
