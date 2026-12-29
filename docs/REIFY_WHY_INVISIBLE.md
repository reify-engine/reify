# Reify `Why-Invisible` & 32-Bit Causal Pixel Provenance

`Why-Invisible` (`reify.why_missing/1`, `domain: "visual"`) is a 2-stage reverse causal diagnostic tracker for AI agents. Given any entity, 3D draw, or 2D UI element that is missing from the rendered image, it determines the exact pipeline stage, failure reason, quantitative metrics, and top occluders in a single query — with **zero overhead on the normal rendering path** (`enable_inspect == false` allocates `0 B` extra VRAM and executes `0` extra passes/dispatches).

## 1. Lossless 32-Bit Pixel Provenance (`B6`), T3 Translucent Provenance (`B4`), & 2D UI Sidecar Causal Mapping

- **32-bit `PackedID` (0-byte `abi_v3.h` change)**:
  - Bit 31 (`0x80000000u`): `1` = 2D UI overlay pass (`ui_packed_id`), `0` = 3D scene pass (`scene_packed_id` / `trans_packed_id`).
  - Bits `0..30` (`0x7FFFFFFFu`): `(draw_index + 1u)` (`0` = empty/background). Supports up to `2,147,483,646` 3D instances and 2D UI commands with zero 16-bit truncation or collision (verified past `65,536+` draws).
  - `CausalReverseQuery::inspect_pixel(x, y)` resolves `draw_index` against `draw_table_3d` / `draw_table_ui` to return full 32-bit `entity_id`, `mesh_id`, `material_id`, `cause_event_id`, `cause_tick`, and `ui_cmd_index`.
- **T3 Translucent Top-Layer Provenance (`B4`)**:
  - Under `#ifdef AE_INSPECT`, `t3_translucent.vert` passes `draw_index` and `t3_translucent.frag` writes `(draw_index + 1u) & 0x7FFFFFFFu` to `rt_inspect_trans_packed_id_` (`R32_UINT`).
  - `CausalReverseQuery::inspect_pixel(x, y)` returns the underlying opaque `provenance` AND (when a translucent surface covers `(x, y)`) `has_translucent: true` with `translucent_provenance` (`entity_id`, `draw_index`, `mesh_id`, `material_id`, `cause_event_id`, `cause_tick`), preserving full JSON backward compatibility.
- **2D Rect / Image / Text Individual Causal Mapping (0-byte `AeFrame2DRectV3` change)**:
  - `AeFrame2DRectV3` stays frozen (`abi_v3_layout_hash` immutable).
  - Sidecar APIs on `ae::gfx::T1FrameRecorder`:
    - `bind_ui_elem_causal(elem_id, entity_id, cause_event_id, cause_tick)`
    - `bind_ui_cmd_causal_slot(ui_cmd_index, entity_id, cause_event_id, cause_tick)`
    - `push_2d_rect_with_causal(rect, entity_id, cause_event_id, cause_tick)`
    - `push_2d_image_with_causal(img, entity_id, cause_event_id, cause_tick)`
  - Declarative manifest support via optional `ui_causal` array in `reify.scene_manifest/1`:
    ```json
    "ui_causal": [
      { "elem_id": 101, "entity_id": 9001, "cause_event_id": 777001, "cause_tick": 42 },
      { "ui_cmd_index": 2, "entity_id": 9002, "cause_event_id": 777002, "cause_tick": 42 }
    ]
    ```
  - Inspecting any 2D UI pixel returns `provenance.is_ui_pass: true`, exact `ui_cmd_index`, `entity_id`, `cause_event_id`, and `cause_tick`.

## 2. Two-Stage Reverse Non-Visibility Tracker (`reify.why_missing/1`)

### Stage A — CPU Submission, 6-Plane Reversed-Z Frustum, and 2D UI Audit (`SubmissionAuditLog`)
Populated only when `inspect_active == true`:

| Reason | Stage | Key Metrics |
|---|---|---|
| `NOT_SUBMITTED` | `SUBMISSION` | `submitted_draws: 0`, `entity_present_in_sim`, `sim_pos_m` |
| `INSTANCE_CAP_TRUNCATED` | `SUBMISSION` | `submitted_index`, `max_instances` |
| `INVALID_MESH_ID` | `SUBMISSION` | `mesh_id`, `registered_mesh_count`, `mesh_index_count` |
| `INVALID_MATERIAL_ID` | `SUBMISSION` | `material_id`, `registered_material_count` |
| `NON_FINITE_OR_ZERO_TRANSFORM` | `SUBMISSION` | `det_3x3`, `axis_scales[3]`, `has_nan_inf` |
| `MATERIAL_ALPHA_ZERO` | `SUBMISSION` | `effective_alpha`, `alpha_cutoff` |
| `SKIN_POSE_MISSING_OR_OOB` | `SUBMISSION` | `skin_pose_offset`, `bone_count`, `submitted_bones` |
| `T2_MESHLET_BUDGET_EXCEEDED` | `SUBMISSION` | `meshlet_count`, `meshlet_budget_used`, `max_global_meshlets` |
| `OUT_OF_FRUSTUM` | `FRUSTUM_CULL` | `failed_frustum_planes` (`LEFT\|RIGHT\|TOP\|BOTTOM\|NEAR\|FAR`), `signed_distance_m`, `angle_from_cam_fwd_deg`, `world_pos_m`, `cam_pos_m` |
| `UI_CLIPPED_OR_OUT_OF_VIEWPORT` | `UI_OVERLAY` | `rect_px`, `clip_rect_px`, `viewport_px` |
| `UI_ALPHA_ZERO` | `UI_OVERLAY` | `fill_rgba8`, `border_rgba8` |
| `UI_TEXTURE_SLOT_OOB` | `UI_SUBMISSION` / `UI_OVERLAY` | `image_id`, `max_ui_textures`, `ui_slot_uploaded` |
| `UI_CMD_CAP_TRUNCATED` | `UI_SUBMISSION` | `submitted_index`, `max_ui_cmds` |
| `UI_OCCLUDED_BY_UI` | `UI_OVERLAY` | `occluders[..]` (covering UI `entity_id`, `draw_index`, `share`) |

### Stage B — T2/T3 GPU Culling Bitmask & Dedicated Hardware Raster Occlusion Probe
Executed on demand only when Stage A accepts a 3D draw inside the frustum yet `visible_pixels == 0`:

1. **T2/T3 GPU Culling Flags (`buf_inspect_cull_flags_`, `#ifdef AE_INSPECT`)**:
   - `T2_GPU_CONE_CULLED` (`stage: "GPU_CULL"`) when all meshlets are rejected by backface normal-cone culling.
   - `T2_GPU_HIZ_CULLED` (`stage: "GPU_CULL"`) when all meshlets are rejected by the 2-pass Hi-Z pyramid, with top occluders (`occluder_entity_id`, `draw_index`, `mesh_id`, `occluded_frags`, `share`, `mean_depth_gap_m`).
2. **Single-Pass Hardware Raster Probe (`why_invisible_probe.vert` / `why_invisible_probe.frag`, T1/T2/T3 shared)**:
   - Zero-attachment render pass (`colorWrite = OFF`, `depthTestEnable = VK_FALSE`, `cullMode = VK_CULL_MODE_NONE`) that rasterizes only the queried `draw_index` and reads `uSceneDepth` (Reversed-Z) + `uScenePackedId` into `WhyProbeResultGpu` SSBO:
   - `DEGENERATE_OR_SUBPIXEL` (`stage: "RASTER"`): `in_frustum == true` and `rasterized_frags == 0`.
   - `ALL_BACKFACING_WINDING` (`stage: "RASTER"`): `rasterized_frags > 0`, `front_facing_frags == 0`, single-sided material.
   - `ALPHA_MASK_DISCARDED` (`stage: "FRAGMENT_ALPHA"`): `rasterized_frags > 0`, `surviving_alpha_frags == 0`.
   - `DEPTH_OCCLUDED` (`stage: "DEPTH_TEST"`): `surviving_alpha_frags > 0`, `depth_failed_frags > 0`, returning deterministic top 4 `occluders[]` sorted by `(occluded_frags DESC, scene_packed_id ASC)`.

## 3. CLI Usage

```bash
# Dedicated subcommand
reify why-invisible --game <plugin.so> --target entity:42 --tier T1 --tick 1 [--assets scene.json] [--validate]
reify why-invisible --game <plugin.so> --target draw:7 --tier T2 --tick 1
reify why-invisible --game <plugin.so> --target ui:3 --tier T1 --tick 1

# Integrated flag on `reify inspect`
reify inspect --game <plugin.so> --why-invisible entity:42 --tier T1 --tick 1 [--assets scene.json]
```

Schema file: [`engine/modules/verify/schemas/why_missing.schema.json`](../engine/modules/verify/schemas/why_missing.schema.json) (`reify schema --name why_missing`).
