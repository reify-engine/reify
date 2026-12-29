# Reify `ae::vfx` — Deterministic SIMD Particles, Spline Ribbons, Projected Decals & WBOIT

Independent optional module `engine/modules/vfx` (`ae_vfx`). Zero game-specific vocabulary, zero `libm` transcendental calls (`tools/lint_det_math.sh` enforced), zero runtime heap allocations per tick.

## 1. Selective Linking & Module Boundary

- **CPU-only builds** (`-DAE_ENABLED_MODULES="core;vfx"`): compiles pure deterministic simulation (`vfx_sim`, `vfx_why`) with zero Vulkan/GPU dependencies (works on Linux `x86_64` and Apple Silicon `ARM64`).
- **Full GPU builds** (when `ae_gfx` is active on non-Apple targets): automatically compiles SPIR-V shaders (`vfx_*.spv` + `_inspect` variants) and `VfxRenderer` linking `ae_gfx`.

## 2. Deterministic CPU Simulation (`ae/vfx/vfx_sim.hpp`)

- **`ParticleSystemSoA` (100,000 particles)**:
  - Portable 0-bit-identical SIMD (`SimdAvx2` 8-wide / `SimdNeon` 4-wide / `SimdScalar` 1-wide, `-ffp-contract=off -mno-fma`, zero FMA, zero `libm`).
  - SplitMix64/PCG64 seeded emitters (`Point`, `Sphere`, `Cone`, `Box`), gravity, linear drag, tangential/centripetal vortex, analytic divergence-free 3D Hermite curl-noise, floor bounce, 4-stop color/alpha/size life curves, deterministic ascending-index slot recycling.
  - Fixed-chunk (`kParticleChunkSize = 1024`) `DeterministicThreadPool::parallel_for_static_ranges` guarantees `1T == 8T` **0-bit parity** and `x86_64 == ARM64` **0-bit parity**.
- **`RibbonTrailPool` (256 trails)**:
  - Ring-buffer control points sampled directly from skeletal `ae::core::Mat3x4` bone matrices or projectile trajectories, subdivided with Catmull-Rom cubic splines (`subdivisions` 1..6) and automatic teleport discontinuity cuts (`teleport_break_m`).
- **`ProjectedDecalPool` (4,096 OBB volumes)**:
  - Analytic `world_from_decal` / `world_to_decal` OBB matrices, normal-angle fade threshold (`normal_fade_cos`), lifetime fade-out, deterministic ring recycling, and `(entity_id, cause_event_id, cause_tick)` provenance tags.

## 3. Vulkan GPU Render Pass (`ae/vfx/vfx_renderer.hpp`)

Consumes `T1Renderer::external_target_handles()` (`color_out`, Reversed-Z `D32_SFLOAT` `depth`, `normal_rough`, `inspect_trans_id`) with zero geometry re-uploads and zero modification to `T1Renderer`'s opaque pipeline:

1. **Pass 1 — Reversed-Z Depth-Projected Decals** (`vfx_decal.vert/frag`): front-face-culled unit OBB cubes reconstruct exact world coordinates from `D32_SFLOAT` depth, apply normal-angle attenuation (suppressing vertical wall stretching), and output premultiplied albedo/emissive + roughness modulation.
2. **Pass 2 — Order-Independent WBOIT + Soft Particles** (`vfx_particle.vert/frag`, `vfx_ribbon.vert/frag`): McGuire & Bavoil bounded FP16-safe `accum` (`RGBA16F`, `ONE + ONE`) + additive log-revealage (`R16F`, `ONE + ONE`, $\sum -\ln(1-\alpha_i)$, composited via $\exp(-\text{sum}) = \prod(1-\alpha_i)$ with zero `independentBlend` requirement) and C1 Reversed-Z linear-depth soft-particle fade (`soft_fade = smoothstep((d_scene - d_part) / soft_radius)`). Zero CPU distance sorting.
3. **Pass 3 — Single-Pass Fullscreen Composite** (`vfx_wboit_comp.comp`): merges decals and WBOIT onto `rt_color_out_`, and when `inspect_active == true` writes deterministic front-most `(base_vfx_draw_index + slot + 1)` via `imageAtomicMax` into `rt_inspect_trans_packed_id_`.

## 4. `Why-Invisible` & Translucent Pixel Provenance (`ae/vfx/vfx_why.hpp`)

When `inspect_active == true`, `VfxRenderer::render_on_t1` appends VFX `CausalDrawRecord` entries (`pass_name`: `"vfx_particle"`, `"vfx_ribbon"`, `"vfx_decal"`) to `ae::gfx::InspectCapture::draw_table_3d` and updates `trans_packed_id` so `ae::gfx::CausalReverseQuery::inspect_pixel(x, y)` directly returns `has_translucent: true` with exact `entity_id` and `cause_event_id`.

`query_vfx_why_invisible_with_capture(vfx_log, capture, entity_id)` diagnoses missing VFX entities in `reify.why_missing/1` JSON format:
- `VFX_NOT_FOUND` (`SUBMISSION`)
- `VFX_ZERO_PARTICLES` (`SIMULATION`)
- `VFX_ALPHA_ZERO` (`MATERIAL`)
- `VFX_OUT_OF_FRUSTUM` (`FRUSTUM_CULL`)
- `VFX_DEPTH_OCCLUDED` (`DEPTH_TEST`, with top opaque occluder `entity_id`s from `capture.scene_packed_id`)
- `VFX_SOFT_OR_NORMAL_FADED` (`FRAGMENT_ALPHA`)
