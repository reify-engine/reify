# Security Policy

Reify is a native C23/C++23 deterministic game engine designed to execute, fuzz, replay, and gate untrusted game plugins, input tapes, save files, and 3D/image assets inside automated AI-agent pipelines. Security and memory safety at every binary parsing and plugin boundary are first-class engineering requirements.

---

## 1. Supported Versions

| Version | Security Support | ABI Contract |
|---|---|---|
| `0.2.x` | **Supported** (active fixes) | Frozen `ABI v3` (`0x2aef63a7477ad85e`) / `Scene ABI` (`0xdd55abc5503b9d68`) / `cut_desc_v1` (`0x00b785ba8dc37f7a`) |
| `0.1.x` | Security fixes only (upgrade to `0.2.x`) | Frozen `ABI v3` (`0x2aef63a7477ad85e`) / `Scene ABI` (`0xdd55abc5503b9d68`) |
| `< 0.1.0` | End of life (unsupported) | Pre-freeze legacy revisions |

---

## 2. Security & Trust-Boundary Model

Reify treats all external binary artifacts and dynamically loaded game plugins as **potentially malformed or adversarial** and enforces strict fail-closed invariants across four primary boundaries:

### 2.1 Untrusted Replay Tapes (`.aei3`)
- `TapeV3::read()` and the canonical timeline iterator validate magic bytes (`AE_INPUT_TAPE_V3_MAGIC`), version, `layout_hash`, `game_id` (`<= 23` bytes + NUL), `tick_hz`, `config_xxh3_64`, `data_pack_xxh3_64`, event counts, and `payload_offset + payload_len` bounds against the physical file size.
- Mismatched config/data-pack hashes fail closed (`CONFIG_HASH_MISMATCH` / `DATAPACK_HASH_MISMATCH`, exit code `2`). Out-of-bounds offsets or truncated payloads are rejected before stepping.

### 2.2 Save Files (`LSS2` / `LSS1`) & Write-Ahead Logs (WAL)
- `LSS2` enforces a fixed `96`-byte little-endian header with independent `header_xxh3_64` and `payload_xxh3_64` checksums, explicit `total_size`/`header_size` bounds, `game_id` / `game_id_hash` ownership validation (rejecting foreign and anonymous saves), and config/data-pack pinning.
- **0-Byte Mutation Invariant**: `StepperV3::loadSaveFileAtomic()` and `ae_v3_load_or_migrate_atomic()` stage deserialization and `migrate()` into an isolated buffer and swap into live state **only** on `AE_V3_OK`. Corrupt, truncated, bit-flipped, version-mismatched, or rejected saves/WAL tails guarantee **0 bytes of live state or on-disk mutation**.

### 2.3 Asset & Manifest Parsers (`reify.scene_manifest/1`, `.glb`/`.gltf`, `.ktx2`, `.png`, `.ttf`, `.aepak`)
- `reify.scene_manifest/1`, `policy.json`, and `bundle.json` pass through a single entry-point Draft 2020-12 JSON Schema validator (`additionalProperties: false`) before asset loading or gate execution.
- Native parsers (`fastgltf`, `Ktx2Loader`, pure-C++23 `loadPngRgba8` RFC 1950/1951/2083 Inflate decoder, TrueType `FontAtlas`, `.aepak` v5 container reader) validate dimensions, mip chains, buffer lengths, and checksums to prevent out-of-bounds reads, integer overflows, or decompression bombs.
- `SubmissionLedger` rejects invalid `mesh_id`/`material_id`, NaN/Inf transforms, capacity overflows, and out-of-range UI texture slots (`>= 16`) fail-closed (`SUBMISSION_LEDGER_DROPPED`).
- `ContentAssetCache` uses exclusive temp files (`O_CREAT | O_EXCL`), `fsync`, and atomic `rename` to prevent symlink/race corruption across concurrent processes.

### 2.4 Dynamic Plugin Isolation (`ae_plugin_worker`)
- `reify gate`, `reify run --sandbox`, and `reify fuzz --sandbox` execute third-party ABI v3 plugins (`.so`/`.dylib`) inside an isolated child worker process (`ae_plugin_worker`) with configurable wall-clock timeout (`--timeout-ms`), memory limits (`--mem-limit-mb`), and zero-TOCTOU SHA-256 verification of plugin binaries and policy/bundle artifacts.
- **Important Scope Note**: `ae_plugin_worker` provides crash/hang/OOM fault containment and artifact integrity verification, **not** an OS-level kernel/VM security sandbox against intentionally malicious native machine code. Running completely untrusted native `.so`/`.dylib` binaries from unknown authors should additionally be wrapped in an OS container, seccomp/AppArmor profile, or microVM.

---

## 3. Reporting a Vulnerability

**Please do NOT report security vulnerabilities via public GitHub Issues or Pull Requests.**

Instead, report vulnerabilities privately through **GitHub Security Advisories** at:

- https://github.com/reify-engine/reify/security/advisories/new

### What to Include
- Affected subsystem and commit SHA (`reify --version`).
- Attack vector or malformed input class (e.g., crafted `.aei3`, `.lss2`, `.glb`, `.ktx2`, `.png`, `.aepak`, or `scene_manifest.json`).
- Minimal reproduction case (ideally verified under Clang 18 `ASan+UBSan` with `UBSAN_OPTIONS=halt_on_error=1`).
- Impact assessment (memory corruption, state mutation on corrupt input, TOCTOU bypass in `reify gate`, infinite loop/OOM DoS).

### Response Targets
- **Acknowledgement**: Within **3 business days**.
- **Triage & Severity Classification**: Within **7 business days**.
- **Fix & Coordinated Disclosure**: Patches for P0 memory safety or gate-integrity bypasses are prioritized for immediate `0.2.x` release along with a permanent regression test in CTest (ASan+UBSan verified). We coordinate disclosure timing with reporters and credit researchers upon request.
