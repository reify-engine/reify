# Reify `scan` & `explore` Contract (`reify.scan/1`, `reify.explore/1`)

Reify provides two pure physical-truth verification commands registered via `CliCommandRegistry`:

1. **`reify scan` (`reify.scan/1`)**: 2-tier temporal physical anomaly radar with 0% value judgment (`"mode": "physical_anomaly_radar"`, `"visual_quality": "not_measured"`).
2. **`reify explore` (`reify.explore/1`)**: Level-synchronous deterministic BFS reachability & softlock verifier backed by `CowRadixArena` + persistent `DeterministicThreadPool` + `IncrementalMerkleStateHasher`.

---

## 1. `reify scan` (`reify.scan/1`)

```sh
reify scan --game <lib.so> [--tape <in.aei3>] [--ticks <N>] [--seed <u64>]
           [--assets <scene_manifest.json>] [--top-k <K>]
           [--gpu-stride <S>] [--gpu-ticks <t1,t2,...>] [--max-gpu-bursts <M>]
           [--no-gpu] [--no-audio] [--budget-ms <ms>] [--validate]
           [--emit-strip <dir>] [--sheet-out <png>] [--out <json>]
```

### Non-Judgmental Physical Radar Principle
- No `pass`/`fail` verdict, no aesthetic/visual-quality score.
- Every report embeds `"mode": "physical_anomaly_radar"` and `"visual_quality": "not_measured"`.
- Only Top-K (`--top-k`, default `8`) physical discontinuity events per channel are returned in `anomalies[]`.

### 7 Physical Anomaly Channels

| Tier | Channel | Physical Signal |
|---|---|---|
| Tier-A (CPU, every tick) | `kinematics_snap` | 3-tick `[t-1, t, t+1]` second-difference acceleration & quaternion rotation jump against 64-tick sliding Median+MAD (`z_mad`) |
| Tier-A (CPU, every tick) | `camera_snap` | `AeFrameCameraV3` eye jump, look-angle jump, `fov_y_deg` jump, non-finite values, `z_near >= z_far` |
| Tier-A (CPU, every tick) | `ui_layout_anomaly` | Submitted `AeFrame2DRectV3/ImageV3/TextV3` sudden overlap (`overlap_px2`), 1-frame coordinate jitter, viewport clipping |
| Tier-A (CPU, every tick) | `frame_time_spike` | Per-frame timing above budget or 64-tick sliding MAD spike (`z_mad`) |
| Tier-A (CPU, every tick) | `audio_pcm_anomaly` | 48 kHz PCM 2nd-difference MAD 1-sample step click (across block/tick boundaries), 512-sample L/R phase inversion (`r < -0.5`), NaN/Inf/clipping, abrupt silence cut |
| Tier-B (GPU `640x360` compute reduction) | `z_fighting` | `[t-1, t, t+1]` `id[t-1] == id[t+1] && id[t] != id[t-1]` AND linear depth gap `< eps_z(d)` coplanar pixel cluster (`entity_id`, `entity_b`, `pixel_bbox`, `osc_pixels`, `depth_gap_mm`) |
| Tier-B (GPU `640x360` compute reduction) | `skin_vertex_explosion` & `render_nan_or_flicker` | Skinned vertex AABB expansion/non-finite vertex explosion (`scan_skin_bounds.comp`) and `nan_inf_count > 0` / 1-frame blackout or white flash (`scan_gpu_anomalies.comp`) |

### Visual Sheet Output (`scan_anomalies_sheet.png`)
- When `--emit-strip <dir>` (or `--sheet-out <png>`) is passed, renders a single `2048x1152` RGB24 PNG containing up to 4 anomaly strips (`[t-1 | t | t+1]` cropped frames with anomaly `pixel_bbox` highlight, or stereo L/R PCM waveforms for `audio_pcm_anomaly`), with deterministic 0-bit identical SHA-256 across repeated runs.

---

## 2. `reify explore` (`reify.explore/1`)

```sh
reify explore --game <lib.so> [--seed <u64>] [--threads <T>]
              [--max-depth <D>] [--max-states <N>] [--deadlock-horizon <H>]
              [--actions <N> | --action-list <a1,a2,...>] [--include-noop]
              [--dedup cow_merkle|entity_quantized|summary_hash64]
              [--ignore-bytes <off:len,...>] [--target-outcome <id>]
              [--target-l3 <mask>] [--out-dir <dir>] [--out <json>]
```

### Architecture & Determinism Guarantee
- **Level-Synchronous Parallel BFS** (`ae::sim::StateSpaceExplorer`):
  - Expands all `(parent, action)` transitions for the current depth in parallel on `DeterministicThreadPool` using zero-trap 4 KiB CoW forks (`CowRadixArena`) and incremental 64-way `IncrementalMerkleStateHasher` state keys.
  - Serializes deduplication merges in canonical `(parent_idx, action_idx)` order into `VisitedStateSet`, guaranteeing **0-bit identical** `unique_states_visited`, `duplicates_pruned`, `levels[].level_frontier_hash`, `aggregate_frontier_hash`, and `.aei3` `tape_sha256` across thread counts (`1T == 8T`) and compilers (`Clang 18 == GCC 13`).
  - Releases parent-level CoW snapshots immediately after each level merge.
- **Finding Types & Shortest `.aei3` Counterexamples**:
  - `INVARIANT_VIOLATION` (`invariant_counterexample.aei3`): first `check_invariants != 0` state in BFS order.
  - `SOFTLOCK_DEAD_END` (`softlock_counterexample.aei3`): graph-exact reverse-reachability closed trap (non-terminal, non-target expanded state with zero path to any goal or unexpanded frontier).
  - `TARGET_REACHABILITY` (`target_witness.aei3`): shortest input sequence reaching `--target-outcome` / `--target-l3` / `AE_EXEC_FINISHED`.

## 3. Schemas
- Embedded in `engine/modules/verify/src/cli/schemas.cpp` and synced 0-line diff with:
  - `engine/modules/verify/schemas/scan.schema.json`
  - `engine/modules/verify/schemas/explore.schema.json`
