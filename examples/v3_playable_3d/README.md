# `v3_playable_3d` — Reify v0.3.0 Full-Stack Playable 3D Reference Sample

A pure SDK-consumer `AeGameV3` plugin built strictly against an installed Reify `0.3.0` SDK via `find_package(Reify 0.3.0 CONFIG REQUIRED COMPONENTS core sim physics continuum)` with zero engine source access.

## Demonstrated Subsystems
- **Windowed & Headless `reify play` (Linux Vulkan & macOS Metal)**: Continuous `WASD` movement (smooth release stop + diagonal partial release), `Space` jump, `1` dynamic physics projectile (`ae::physics::PhysicsWorld::add_dynamic_sphere` + lifetime `remove_body` cleanup with 0 body leaks), and `R` surgical barrier cleavage (`ae::continuum::matter::MatterVolume` + `ae::sim::crowd::EikonalCrowdWorld` pursuer re-routing through the new opening).
- **Per-Instance Rig Pose & Morph Sidecar (`ae/rig_pose_v1.h`)**: Two 3D actors share `mesh_id = 0` (`actor_rig8.glb`) while driving independent 8-bone Dual-Quaternion poses and 3 morph target weights via `ae_rig_pose_v1_entry`.
- **Live Deterministic Audio (`synth_audio_block`)**: Zero-`libm` 48 kHz stereo PCM waveforms for footsteps, projectile shots, barrier cleavage, and impacts routed directly to `TickAudioPipeline`.
- **Zero-Overlap 2D MSDF HUD**: Disjoint status text and bar rectangles (`0` `reify scan` `ui_overlap` anomalies).
- **Relational State Boundary (`ae/cut_desc_v1.h`)**: Exports `ae_cut_v1_entry` separating `PUBLIC_VIEW` gameplay state from `SECRET_STATE` hidden arena seed/trap state for `reify obligations` and `ae::consensus`.

## Build & Play

```sh
SDK=/path/to/reify-v0.3.0-sdk
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$SDK"
cmake --build build -j4

# Interactive windowed play (relative --game path)
"$SDK/bin/reify" play --game ./build/libv3_playable_3d.dylib --assets ./scene.json   # macOS Metal
"$SDK/bin/reify" play --game ./build/libv3_playable_3d.so    --assets ./scene.json   # Linux Vulkan

# Headless deterministic bot + replay + save/resume + fuzz + inspect
"$SDK/bin/reify" run --game ./build/libv3_playable_3d.so --mode bot --seed 20261230 --ticks 120 --record bot.aei3
"$SDK/bin/reify" run --game ./build/libv3_playable_3d.so --mode replay --input bot.aei3
"$SDK/bin/reify" fuzz --game ./build/libv3_playable_3d.so --ticks 2000 --seed 20261230
"$SDK/bin/reify" inspect --game ./build/libv3_playable_3d.so --assets ./scene.json --tick 45 --width 1280 --height 720 --out inspect_out
```
