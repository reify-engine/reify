## Summary & Root-Cause Boundary

<!-- Describe what changed and why. Fixes must address the root cause at the data, state, or I/O boundary — never mask defects with fallback defaults, silent `continue` drops, or fake pass values. -->

- **Witness**:
  - **Fixes (`F`) / Additions (`N`)**: Executable failing repro command on the shipped SDK (or repository/CI check for workflow/documentation fixes) + frozen expected vs. actual output.
  - **Deletions (`D`)**: Removal target and removed symbol, file, or dependency edge (existing tests stay green without modification).
- **Modules Touched** (`engine/modules/...`, `cmake/...`, `tests/...`, `docs/...`):
- **Related Issue / RFC**: Closes #

---

## Constitutional & Mechanical Verification Checklist

Every applicable item below must be directly verified with command output before merge.

- [ ] **0-Bit Cross-ISA Determinism (Zone A)**: Verified `x86_64 AVX2 (-mno-fma) == ARM64 NEON == Scalar` and `1T == N-T` bit-exact state/PCM/mesh hashes (`ae_r4a_cross_isa_zone_a_test`, `ae_c06_simd_stepper_test`, `ae_c07_cow_merkle_test`); `-ffp-contract=off -fno-fast-math` preserved on all modified targets.
- [ ] **Deterministic Math Lint (`0` Violations)**: `bash tools/lint_det_math.sh` passes with `0` `libm` transcendental calls across `engine/modules/{core,sim,anim,audio,scene,ui,geo,vfx}`.
- [ ] **ABI v3 & Schema Integrity**: Frozen `abi_v3_layout_hash` (`0x2aef63a7477ad85e`) and `scene_abi_layout_hash` (`0xdd55abc5503b9d68`) unchanged with `0` implicit padding (`-Wpadded -Werror`), and `engine/modules/verify/schemas/*.json` matches embedded CLI schemas with `0`-line diff (`reify schema --validate`).
- [ ] **Zero Silent Drops (`SubmissionLedger` & Fail-Closed Gates)**: Capacity overflows, invalid mesh/material/UI handles, corrupt `LSS2`/WAL files (`0`-byte mutation), and unrun gates surface explicit structured error codes (`SUBMISSION_LEDGER_DROPPED`, `not_run`, `UNKNOWN_GATE`) — never silent `continue` or `0x0` fake passes.
- [ ] **Sanitizers & Zero-Leak Endurance**: Clang 18 ASan+UBSan (`UBSAN_OPTIONS=halt_on_error=1`) reports `0` errors; hot tick/audio/render callbacks perform `0` heap allocations; long-run leak slope remains within gate (`engine_bytes <= 1.0 B/tick`, `RssAnon <= 4.0 B/tick`).
- [ ] **Modular SDK Isolation**: Installed SDK builds an external `find_package(Reify 0.1 CONFIG REQUIRED COMPONENTS core)` consumer in an empty `HOME` with `0` Vulkan/Shaderc/PNG/OpenSSL/SDL3/Jolt package probes (`ae_c23_modular_sdk_test`).
- [ ] **OSS Hygiene & Measured/Unmeasured Honesty**: `bash scripts/scrub_oss_check.sh --root .` passes with `0` leaks; `PROVENANCE.tsv` updated for any third-party change (`0` GPL/LGPL/AGPL); Accelerated (`ticks/s`) vs Realtime (`ms`) metrics strictly separated; unmeasured platforms/domains explicitly disclosed in `docs/UNMEASURED_v0.1.0.md` (never extrapolated or fabricated).
- [ ] **English-Only Channel Policy**: All commit messages, PR descriptions, code comments, and technical documentation in this PR are written strictly in English (excluding localized entry READMEs `README.{ko,ja,zh-CN}.md`).

---

## Verification Evidence

Paste exact commands run, compiler versions, hardware, sample counts (`n`), and key hashes/pass counts:

```text
# Toolchain & Hardware:
# Commands & Results:
# Key Hashes (if Zone A/B/C affected):
```
