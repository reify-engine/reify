# AE Engine Contract (`ae` CLI · C23/C++23 ABI v1 · `ae-gate v1`)

> **AI-Neutrality Guarantee**: This engine has zero awareness of Claude, GPT, Gemini, or any LLM vendor, prompt format, or agent framework. Any AI agent or automation script controls the engine strictly through `--help`, machine-readable JSON Schemas (`ae schema`), explicit C23/C++23 binary layouts (`include/ae/abi.h`), and deterministic exit codes.

---

## 1. Explicit Binary ABI (`include/ae/abi.h`, Version `1`)

- **Standard**: C23 (`-std=c23` / `-std=c2x`) and C++23 (`-std=c++23`), `-Wall -Wextra -Werror -Wpadded` clean under both GCC 13.3 and Clang 18.1.
- **Zero Implicit Padding**: Every public struct uses explicit `alignas(...)`, explicit `_pad*` fields, and `static_assert` checks on `sizeof(...)`, `alignof(...)`, and `offsetof(...)` for every member.
- **Layout Fingerprint**: `ae_abi_compute_layout_hash()` computes a 64-bit FNV-1a digest over `AE_ABI_VERSION_1` plus every struct size, alignment, and key field offset. Current verified value across GCC C23, Clang C23, GCC C++23, and Clang C++23:
  - `AE_ABI_VERSION_1 = 1`
  - `AE_ABI_LAYOUT_HASH = 0x7d9d27e92d5d7337`

| Struct | `sizeof` (B) | `alignof` (B) | Implicit Padding (B) | Key Contract |
|---|---:|---:|---:|---|
| `AeGameSpec` | 128 | 16 | 0 | Game metadata, `tick_hz=60`, `sample_hz=48000`, `layout_hash` |
| `AeInputFrame` | 16 | 8 | 0 | Per-tick deterministic input (`tick`, `move_x/z`, `buttons`, `cursor_x/y`, `action_arg`) |
| `AeStateFrame` | 272 | 16 | 0 | Deterministic integer-µm state, `rng_state`, `l3_event_mask`, explicit 16B tail `_pad_tail` |
| `AeContact` | 48 | 16 | 0 | Contact event `id=(tick<<32)\|ord`, `point_mm[3]`, `damage`, `flags` |
| `AeAudioEvent` | 64 | 16 | 0 | Audio trigger `id`, `sample_offset` (must equal `tick * 800`), `cue`, `bus`, `gain` |
| `AeHudSlot` | 64 | 16 | 0 | Normalized `rect_xywh[4]`, `fg_rgba8`, `bg_rgba8` (for overlap & WCAG 2.1 contrast) |
| `AeRenderTelemetry` | 96 | 16 | 0 | `nan_pixels`, `inf_pixels`, `fixed_rgb_mae8`, `repeat_frame_mismatches`, `frame_sha256` |
| `AeGateVerdict` | 128 | 16 | 0 | `exit_code`, `gate_status[6]`, `promotion_authorized`, `report_sha256`, `policy_sha256` |
| `AePipeHeader` | 48 | 16 | 0 | `"AEPIPE01"` pipe handshake carrying `obs_bytes=656` and `layout_hash` |
| `AePipeObservation` | 656 | 16 | 0 | `AeStateFrame` (0..272) + `AeHudSlot[6]` (272..656); **0B gap** (eliminates W2B 648B/656B bug) |
| `AeInputTapeHeader` | 96 | 8 | 0 | `"AEI1"` tape header carrying `seed`, `tick_count`, `layout_hash`, `inputs_sha256` |
| `AeGeometryProbe` | 80 | 8 | 0 | Manifold/penetration/area-edge ratios + `ik_foot_slide_um` + `cancel_continuity_um` |
| `AeGameV1` | 136 | 8 | 0 | Dynamic plugin C ABI dispatch table (`abi_version`, `struct_size`, `layout_hash`, 14 fn ptrs) |

---

## 2. Dynamic Hot-Reload Game Plugin ABI (`ae_game_v1`)

Any shared library (`.so` / `.dylib`) compiled from C23, C++23, Rust, or Zig exports a single C symbol:

```c
const AeGameV1* ae_game_v1_entry(void);
```

### Mandatory Loader Checks (`dlopen(..., RTLD_NOW | RTLD_LOCAL)`)
1. `entry->abi_version == AE_ABI_VERSION_1`
2. `entry->struct_size == sizeof(AeGameV1)`
3. `entry->layout_hash == ae_abi_compute_layout_hash()`
4. All 14 function pointers non-null (`get_spec`, `create`, `destroy`, `step`, `snapshot_save`, `snapshot_load`, `check_invariants`, `get_l3_cell_name`, `get_l3_required_mask`, `generate_fuzz_input`, `bot_policy`, `render_cpu_frame`, `synth_audio_block`, `probe_geometry`).
5. `spec.abi_version == AE_ABI_VERSION_1 && spec.layout_hash == ae_abi_compute_layout_hash()`.

### Safe Atomic Hot-Reload Protocol (`P0-12`)
- **Never overwrite an actively mapped `.so` file in-place** (causes `SIGBUS`/`SIGSEGV` on Linux/POSIX). Always emit a versioned artifact path (e.g., `game_v2.so`).
- Sequence: `snapshot_save(old)` -> load candidate into temporary `GamePlugin` (validating ABI, `state_bytes`, `tick_hz`, `sample_hz`, `block_frames`) -> `create(temp)` in 64B-aligned buffer -> `snapshot_load(temp)` -> **only after all steps succeed**, destroy/unload old and commit swap. On any failure, the existing plugin and live state remain bit-identical.
- `dlerror()` is always copied into `std::string` and UTF-8 sanitized **before** calling `dlclose()`.

---

## 3. Unified CLI (`ae`) Command Contract

All commands emit **strict RFC 8259 JSON** (no NaN/Inf, no duplicate keys) on `stdout`.

| Command | Purpose | Key Flags | Exit Codes |
|---|---|---|---|
| `ae abi` | Print live `abi_version`, `layout_hash`, and all struct `sizeof`/`alignof`/`offsetof` | *(none)* | `0` ok, `2` error |
| `ae schema` | Emit all JSON Schemas (`game.spec`, `policy`, `bundle`, `gate.verdict`, `abi.layout`) | `[--out <dir>]` | `0` ok, `2` error |
| `ae plan` | Compute topological module DAG, content hashes, and invalidated build nodes | `--spec <spec.json> [--prev-hashes <json>]` | `0` ok, `2` error |
| `ae run` | Deterministic 60Hz execution in `live`, `replay`, or `pipe` mode | `--game <.so> --mode live\|replay\|pipe --seed <u64> --ticks <n> [--record <.aei1>] [--input <.aei1>] [--pipe-format bin\|jsonl] [--render-tick <t>] [--write-wav <.wav>] [--write-prewrite <.f32>] [--out <dir>]` | `0` ok, `2` error |
| `ae fuzz` | L1-L4 invariant fuzzer + snapshot check + L3 interaction matrix + `ddmin` shrinker | `--game <.so> --ticks <n> [--seed <u64>] [--require-l3] [--golden <json>] [--out <dir>]` | `0` pass, `1` violation/L3 gap, `2` error |
| `ae selfplay` | Deterministic G6 multi-seed bot self-play balance & deadlock probe | `--game <.so> --seed <u64> --games <n> [--max-ticks <t>]` | `0` ok, `2` error |
| `ae inspect` | Machine-readable pixel RGB/RGBA/alpha/color-space/MAE/Depth/ID (`.aeraw`, standard PNG via `libpng`), PCM LUFS-I/dBTP/DC/pre-write signal correlation (`.wav`, `.f32`), mesh manifold & glTF skin validator (`.aemesh`, `.glb`/`.gltf` via MIT `fastgltf`) | `[--frame <.aeraw\|.png>] [--ref-frame <...>] [--wav <.wav>] [--prewrite-f32 <.f32>] [--mesh <.aemesh\|.glb\|.gltf>]` | `0` ok, `2` error |
| `ae gate` | Strengthened `ae-gate v1` independent verifier with child-process plugin sandbox (`ae_plugin_worker`) & same-run provenance binding (1 pure JSON object on `stdout`) | `--policy <policy.json> --policy-sha <sha256> --bundle <bundle.json> [--out <new_dir>] [--timeout-ms <ms>] [--mem-limit-mb <mb>]` | `0` accept + receipt, `1` reject, `2` error/tamper |

---

## 4. External Controller Pipe Protocol (`ae run --mode pipe`)

### Binary Mode (`--pipe-format bin`)
1. Engine writes `AePipeHeader` (48 bytes exact) to `stdout` and flushes. Controller MUST verify `magic == "AEPIPE01"`, `abi_version == 1`, `obs_bytes == 656`, `input_bytes == 16`, and `layout_hash == 0x7d9d27e92d5d7337`.
2. For each tick `0 .. ticks-1`:
   - Controller writes `AeInputFrame` (16 bytes exact) to `stdin`.
   - Engine steps simulation and writes `AePipeObservation` (656 bytes exact = `AeStateFrame` 272B + `AeHudSlot[6]` 384B) to `stdout` and flushes.

### JSONL Mode (`--pipe-format jsonl`)
1. Engine writes 1 header line: `{"type":"header","abi_version":1,"layout_hash":"0x...","obs_bytes":656,"input_bytes":16,"seed":...,"tick_hz":60}`.
2. For each tick: controller writes 1 JSON line (`{"move_x":0,"move_z":0,"buttons":1}`) and reads 1 observation JSON line (`{"type":"obs","tick":...,"state_sha256":"...","hud":[...]}`).

---

## 5. Strengthened `ae-gate v1` Verification Contract

1. **Pre-Gate Integrity & Zero-TOCTOU Provenance (Exit `2`, No Receipt)**:
   - `--out` must be a non-existent fresh directory (prevents receipt overwrite).
   - Strict JSON parsing rejects duplicate keys, NaN/Inf, and trailing tokens; output JSON sanitizes all non-UTF-8 bytes.
   - `sha256(policy.json) == --policy-sha`.
   - `bundle.abi_version == 1` and `bundle.abi_layout_hash == 0x7d9d27e92d5d7337`.
   - Mandatory same-run provenance fields: `run_id`, `plugin_sha256`, `input_tape_sha256`, `tick_count`, `sample_rate`, `audio_frames` (must match `artifacts.plugin_so`, `artifacts.input_tape`, and `evidence.json`).
   - Every required artifact (`evidence_json`, `input_tape`, `frame_actual`, `frame_ref`, `frame_repeat`, `audio_wav`, `audio_prewrite`, `mesh_aemesh` [`.aemesh` or `.glb`], **`plugin_so`**) is opened once (`O_RDONLY | O_NOFOLLOW`), verified via `fstat` + single-fd SHA-256, and parsed directly from the verified memory buffer or inherited fd (zero path reopen TOCTOU).
   - `plugin_so` is NEVER `dlopen()`-ed inside `ae-gate`; it is executed exclusively inside an isolated `fork()`+`exec` child process (`ae_plugin_worker`) with `setrlimit` (`RLIMIT_CORE=0`, `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`) and a wall-clock `poll()` watchdog (`SIGKILL`). Candidate crashes (`SIGSEGV`/`SIGABRT`) or hangs return structured JSON rejection (`exit 1` or `2`) with 0 receipts.
2. **Unconditional 6-Gate Evaluation & Independent Replay Cross-Check (Exit `1` on Any Reject, No Receipt)**:
   - **G1 (Rules & L3)**: Independent worker replays `input_tape` and runs L1-L3 fuzzing; cross-checks `state_chain_sha256`, `l3_event_mask`, `violations_total == 0`, `snapshot_mismatches == 0`, `live_equals_replay == true`, and policy-pinned `required_l3_cells_by_game`.
   - **G2 (Geometry)**: Independent `.aemesh` or `.glb` re-inspection (`non_manifold_edges == 0`, `open_boundary_edges == 0`, `degenerate_triangles == 0`, `inverted_triangles == 0`, closed-mesh positive `signed_volume`, glTF skin joint-index bounds) + independent worker `probe_geometry` cross-check.
   - **G3 (Motion & Audio Sync)**: Independent worker replay verifies `ik_foot_slide_um <= budget`, `cancel_continuity_um <= budget`, `contact_sample_offset_max == 0` (`tick * 800`), `contact_without_sound == 0`.
   - **G4 (Visual & Repeat Determinism)**: Independent `.aeraw`/standard PNG (`libpng` RGB/RGBA/DEFLATE) re-inspection: `nan_pixels == 0`, `inf_pixels == 0`, `black_frames == 0`, `white_frames == 0`, **`fixed_rgb_mae8 <= max_rgb_mae8`**, AND **`repeat_frame_mismatches == 0`**.
   - **G5 (Audio Same-Run Signal Correlation & HUD)**: Independent WAV + pre-write `f32` re-inspection: **`channels`/`sample_hz`/`total_frames` exact match**, **sample-level quantization correlation (`max |clamp(pre,-1,1) - post| <= eps`)**, **`pre_write_clips == 0`**, **`post_write_near_fullscale == 0`**, `lufs_i` in range, `dbtp <= max_dbtp`, `pre_write_dbtp <= max_dbtp`, `|DC| <= max_abs_dc`, and independent worker HUD overlap/safe-area/WCAG `>= 4.5` cross-check.
   - **G6 (Balance & Deadlock)**: Candidate selfplay stats + independent worker self-play cross-check (`games >= min_games`, `unfinished == 0`, `deadlocks == 0`, `p0_win_rate` and `median_ticks` in range).
3. **Atomic Receipt (Exit `0` Only)**:
   - Only when all 6 gates pass, `ae gate` writes `report.json` and atomically creates `receipt.sha256` via `receipt.tmp -> rename`.
