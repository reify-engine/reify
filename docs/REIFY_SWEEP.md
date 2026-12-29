# `reify sweep` — Single-Pass 16–64 Candidate Parallel Variant Explorer

`reify sweep` renders 16 to 64 scene/lighting/material/camera/pose candidates in a **single CLI or C++ API call** into one `2048×2048` contact sheet PNG (`4×4` at `512×512`/tile or `8×8` at `256×256`/tile) plus a pure physical metrics JSON report (`reify.sweep/1`, `"visual_quality": "not_measured"`).

## Dual Execution Paths (`SweepRenderer`)

`ae::gfx::SweepRenderer::classify_candidates()` automatically selects the fastest valid path (overrideable via `--path fast|full`):

1. **Fast-Path** (fixed camera, fixed geometry, fixed CSM sun direction):
   - Supports lighting color/intensity, `exposure`, `fog_density`, `fog_color`, `ambient_ground`, `ambient_sky`, `ambient_intensity`, `sky_horizon`, `sky_zenith`, `sscs_strength`, `csm_enabled`, `sscs_enabled`, `shade_mode`, and PBR material overrides (`roughness_override`, `metallic_override`, `roughness_scale`, `metallic_scale`, `base_color_tint`, `base_color_override`).
   - Rasterizes the G-Buffer and 3-cascade CSM **once** at tile resolution (`256×256` or `512×512`).
   - Uploads `T1SweepCandidateGpu[64]` (160 B/candidate) and shades all tiles simultaneously in **one** `t1_shade_sweep.comp` compute dispatch into the `2048×2048` atlas (with `#00..#63` bitmap badges composited on the labeled atlas).
   - Target budget (RTX PRO 6000, 64 candidates end-to-end incl. GPU reduction + readback + PNG): **`< 0.20 s`**.

2. **Full-Path** (camera position/target/yaw/pitch/distance/FOV/ortho, `sun_dir` / `sun_azimuth_deg` / `sun_elevation_deg`, `tick`, `anim_phase`, or scene/transform overrides):
   - Uploads geometry & textures **once**; zero pipeline recreations (`VK_DYNAMIC_STATE_VIEWPORT` / `VK_DYNAMIC_STATE_SCISSOR`).
   - Records all `k = 0..N-1` candidates into **one `VkCommandBuffer`**, executing with **one `vkQueueSubmit`**, **one fence wait**, and **one readback**.
   - Target budget (RTX PRO 6000, T1/T2 64 candidates end-to-end): **`< 0.50 s`**.
   - Tier caps: `T1`/`T2` up to **64 candidates**; `T3` (Hybrid RT) fail-closed cap at **16 candidates** (`SWEEP_T3_CANDIDATE_CAP_EXCEEDED`).

## Pure Physical Metrics (`reify.sweep/1`) & 0-Bit Order-Reversal Invariance

- `sweep_metrics_reduce.comp` runs one `16×16` workgroup per candidate tile using exact 8-bit fixed-point Rec.709 luminance (`(54*R + 183*G + 19*B + 128) >> 8`) and a 256-bin shared integer histogram over **pure unlabeled tile pixels** (`rt_sweep_pure_`):
  - `mean_luma`, `p05_luma`, `p50_luma`, `p95_luma` (normalized `[0, 1]`)
  - `clipped_white_pct` (`luma8 >= 254`), `crushed_black_pct` (`luma8 <= 4`)
  - `dynamic_range_stops` (`det_log2(p95 / max(p05, 1e-4))`)
  - `shadow_coverage_pct` (fraction of foreground pixels with `sun_vis < 0.5`)
  - `silhouette_fill_pct` (fraction of foreground pixels `ObjectID > 0`)
  - `nan_inf_count`, `tile_sha256` (pure unlabeled RGBA8), `labeled_tile_sha256` (after `#00..#63` badge)
- Every tile is rasterized in tile-local coordinates `(0, 0, tile_w, tile_h)` and uses tile-local pixel coordinates for SSCS IGN jitter, guaranteeing **64/64 tile 0-bit Order-Reversal Parity** (`[C_0..C_63]` vs `[C_63..C_0]`).
- Aesthetic/taste scoring is permanently prohibited (`"visual_quality": "not_measured"`).

## CLI Usage

```sh
# 1. Fast-Path 64-candidate lighting/exposure/fog/PBR sweep from JSON spec
reify sweep --assets scene_manifest.json --spec fast64.json \
  --sheet-out sweep_fast_64_sheet.png --out sweep_fast_64.json

# 2. Full-Path 64-candidate camera/sun/pose sweep via declarative CLI grid
reify sweep --game libgame.so --assets scene_manifest.json \
  --grid camera_yaw_deg=-56:56:8 --grid sun_azimuth_deg=0:315:8 \
  --sheet-out sweep_full_64_sheet.png --out sweep_full_64.json

# 3. Validate output against embedded Draft 2020-12 schema
reify schema --validate sweep_fast_64.json --schema sweep.schema.json
```

## Key Files

- GPU core: `engine/modules/gfx/include/ae/gfx/sweep_renderer.hpp`, `engine/modules/gfx/src/sweep_renderer.cpp`
- Shaders: `engine/modules/gfx/shaders/t1_shade_sweep.comp`, `engine/modules/gfx/shaders/sweep_metrics_reduce.comp`
- CLI & schema: `engine/modules/verify/include/ae/verify/sweep_cli.hpp`, `engine/modules/verify/src/cli/sweep_cli.cpp`, `engine/modules/verify/schemas/sweep.schema.json`
- Exit-gate suite: `tests/gfx_geo/ae_c16_sweep_test.cpp`
