#!/usr/bin/env bash
# Reify macOS Release Code-Signing & Apple Notarization Helper
#
# Zero hardcoded identities, personal names, Key IDs, or Team IDs.
# Controlled strictly via CLI flags and runtime environment variables:
#
#   Mode 1 (production): --mode notarize (or REIFY_MACOS_SIGN_MODE=notarize)
#     Signs Mach-O executables with Hardened Runtime + RFC3161 timestamp +
#     `scripts/macos_entitlements.plist` (`com.apple.security.cs.disable-library-validation`
#     and `com.apple.security.cs.allow-jit`), signs Mach-O `.dylib` libraries with
#     Hardened Runtime + timestamp, verifies Hardened Runtime via bitmask
#     `((flags & 0x10000) != 0)`, zips ONLY the signed Mach-O files preserving relative
#     paths, submits via `xcrun notarytool submit --wait`, and verifies `status == Accepted`
#     + `codesign --verify --deep --strict`.
#     Note: Standalone Mach-O binaries distributed inside `.tar.gz` cannot be `stapler staple`d
#     (Apple supports stapling only `.app`, `.dmg`, and `.pkg`); `notarytool` registers each
#     Mach-O's CDHash with Apple's online Gatekeeper servers.
#     Requires:
#       - APPLE_DEVELOPER_ID_IDENTITY  (e.g. "Developer ID Application: <Entity> (<TEAMID>)")
#       - Either APPLE_NOTARY_KEYCHAIN_PROFILE
#         OR all three of: APPLE_API_KEY_ID, APPLE_API_ISSUER_ID, APPLE_API_KEY_PATH
#
#   Mode 2 (sign only): --mode sign (or REIFY_MACOS_SIGN_MODE=sign)
#     Signs Mach-O executables & `.dylib`s with Developer ID + Hardened Runtime +
#     `macos_entitlements.plist` + RFC3161 timestamp and runs strict `codesign --verify`
#     + Hardened Runtime bitmask verification without submitting to Apple Notary Service.
#
#   Mode 3 (CI/fork fallback): --mode adhoc (default when no identity is provided)
#     Signs Mach-O executables & `.dylib`s with `codesign --force --options runtime --sign -`,
#     verifies `codesign --verify --verbose=2`, Hardened Runtime bitmask `((flags & 0x10000) != 0)`
#     (handles `flags=0x10002(adhoc,runtime)`), and entitlements on executables.
#
#   Negative Hardened Runtime probe: --verify-negative-probe
#     Compiles a temporary MAP_JIT probe, signs it with `--options runtime` WITHOUT
#     `com.apple.security.cs.allow-jit` and verifies MAP_JIT fails (non-zero exit / signal),
#     then re-signs it WITH `--options runtime --entitlements <plist>` and verifies MAP_JIT
#     allocation + execution succeeds (exit 0).
#
# Usage:
#   scripts/sign_macos_release.sh --target <binary_or_sdk_dir> [--mode notarize|sign|adhoc] [--entitlements <plist>] [--verify-negative-probe] [--allow-sip-disabled-ci]
#   scripts/sign_macos_release.sh --verify-negative-probe [--entitlements <plist>] [--allow-sip-disabled-ci]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
TARGET_PATH=""
SIGN_MODE="${REIFY_MACOS_SIGN_MODE:-adhoc}"
ENTITLEMENTS_PLIST="${REIFY_MACOS_ENTITLEMENTS:-${SCRIPT_DIR}/macos_entitlements.plist}"
RUN_NEGATIVE_PROBE=0
ALLOW_SIP_DISABLED_CI=0

usage() {
  cat <<'USAGE'
Usage: sign_macos_release.sh [--target <binary_or_sdk_dir>] [--mode notarize|sign|adhoc] [--entitlements <plist>] [--verify-negative-probe] [--allow-sip-disabled-ci]

Options:
  --target <path>                 Mach-O executable or installed SDK directory to sign
  --mode <notarize|sign|adhoc>    Signing mode (default: $REIFY_MACOS_SIGN_MODE or adhoc)
  --entitlements <plist>          Entitlements plist for Hardened Runtime executables
                                  (default: scripts/macos_entitlements.plist)
  --verify-negative-probe         Verify that --options runtime WITHOUT allow-jit rejects MAP_JIT
                                  and WITH entitlements plist allows MAP_JIT execution
  --allow-sip-disabled-ci         Opt-in for --mode adhoc ONLY on hosted CI VMs where csrutil
                                  literally reports SIP disabled (rejected for non-adhoc modes)
  -h, --help                      Show this help message
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      [[ $# -ge 2 ]] || { echo "[sign_macos_release] ERROR: --target requires a path" >&2; exit 2; }
      TARGET_PATH="$2"; shift 2 ;;
    --mode)
      [[ $# -ge 2 ]] || { echo "[sign_macos_release] ERROR: --mode requires notarize, sign, or adhoc" >&2; exit 2; }
      SIGN_MODE="$2"; shift 2 ;;
    --entitlements)
      [[ $# -ge 2 ]] || { echo "[sign_macos_release] ERROR: --entitlements requires a plist path" >&2; exit 2; }
      ENTITLEMENTS_PLIST="$2"; shift 2 ;;
    --verify-negative-probe)
      RUN_NEGATIVE_PROBE=1; shift ;;
    --allow-sip-disabled-ci)
      ALLOW_SIP_DISABLED_CI=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[sign_macos_release] ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[sign_macos_release] ERROR: This script runs only on macOS (Darwin)." >&2
  exit 2
fi

if [[ -z "$TARGET_PATH" && "$RUN_NEGATIVE_PROBE" -eq 0 ]]; then
  echo "[sign_macos_release] ERROR: Provide --target <path> and/or --verify-negative-probe." >&2
  exit 2
fi

if [[ -n "$TARGET_PATH" && ! -e "$TARGET_PATH" ]]; then
  echo "[sign_macos_release] ERROR: Target path does not exist: $TARGET_PATH" >&2
  exit 2
fi

if [[ "$ALLOW_SIP_DISABLED_CI" -eq 1 && "$SIGN_MODE" != "adhoc" ]]; then
  echo "[sign_macos_release] ERROR: --allow-sip-disabled-ci is only permitted with --mode adhoc (refused for --mode ${SIGN_MODE})." >&2
  exit 2
fi

if [[ "$SIGN_MODE" != "notarize" && "$SIGN_MODE" != "sign" && "$SIGN_MODE" != "adhoc" ]]; then
  echo "[sign_macos_release] ERROR: Invalid mode '$SIGN_MODE' (expected 'notarize', 'sign', or 'adhoc')." >&2
  exit 2
fi

# Verify CS_RUNTIME (0x10000) via bitmask rather than brittle literal string matching
# (e.g. ad-hoc hardened runtime reports `flags=0x10002(adhoc,runtime)`).
verify_hardened_runtime_bitmask() {
  local bin="$1"
  local cs_out
  cs_out="$(codesign -dv --verbose=4 "$bin" 2>&1)"
  if ! printf '%s\n' "$cs_out" | python3 -c '
import re, sys
txt = sys.stdin.read()
m = re.search(r"flags=0x([0-9a-fA-F]+)", txt)
if not m:
    print("missing flags=0x... in codesign output", file=sys.stderr)
    sys.exit(1)
flags = int(m.group(1), 16)
if (flags & 0x10000) == 0:
    print(f"hardened runtime bit 0x10000 not set (flags=0x{flags:x})", file=sys.stderr)
    sys.exit(1)
print(f"flags=0x{flags:x}")
'; then
    echo "[sign_macos_release] ERROR: Hardened Runtime bitmask verification failed for $bin" >&2
    exit 1
  fi
}

verify_exec_entitlements() {
  local bin="$1"
  if ! codesign -d --entitlements - --xml "$bin" 2>/dev/null | python3 -c 'import plistlib, sys; d=plistlib.loads(sys.stdin.buffer.read()); sys.exit(not (d.get("com.apple.security.cs.disable-library-validation") is True and d.get("com.apple.security.cs.allow-jit") is True))'; then
    echo "[sign_macos_release] ERROR: Missing disable-library-validation or allow-jit entitlement on $bin" >&2
    exit 1
  fi
}

run_negative_map_jit_probe() {
  echo "[sign_macos_release] Running Hardened Runtime negative probes (CS_RUNTIME + DYLD_INSERT_LIBRARIES + MAP_JIT)..."
  local csr_status
  csr_status="$(csrutil status 2>&1 || true)"
  local host_sip_disabled=0
  if printf '%s\n' "$csr_status" | grep -Fxq "System Integrity Protection status: disabled."; then
    host_sip_disabled=1
  fi
  local sip_disabled_ci_allowed=0
  if [[ "$SIGN_MODE" == "adhoc" && "$ALLOW_SIP_DISABLED_CI" -eq 1 && "$host_sip_disabled" -eq 1 ]]; then
    sip_disabled_ci_allowed=1
  fi

  echo "[sign_macos_release] Host diagnostics:"
  sw_vers 2>&1 | sed 's/^/[sign_macos_release]   /' || true
  echo "[sign_macos_release]   arch=$(uname -m) kern.osrelease=$(sysctl -n kern.osrelease 2>/dev/null || echo unknown)"
  printf '%s\n' "$csr_status" | sed 's/^/[sign_macos_release]   /'

  local probe_dir
  probe_dir="$(mktemp -d "${TMPDIR:-/tmp}/reify-hr-probe.XXXXXX")"
  local probe_c="${probe_dir}/map_jit_probe.c"
  local probe_bin="${probe_dir}/map_jit_probe"
  local inject_c="${probe_dir}/hr_inject.c"
  local inject_dylib="${probe_dir}/libhr_inject.dylib"

  cleanup_probe() {
    if [[ -n "${probe_dir:-}" ]]; then
      rm -rf "$probe_dir"
    fi
  }
  trap cleanup_probe EXIT

  cat > "$inject_c" <<'EOF'
#include <stdio.h>
__attribute__((constructor)) static void reify_hr_injected(void) {
    fprintf(stderr, "DYLD_INJECTED=1\n");
}
EOF

  cat > "$probe_c" <<'EOF'
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
extern int csops(pid_t pid, unsigned int ops, void* useraddr, size_t usersize);
#define REIFY_CS_OPS_STATUS 0u
#define REIFY_CS_RUNTIME    0x00010000u
#endif

int main(void) {
#if defined(__APPLE__)
    uint32_t csflags = 0;
    int cs_rc = csops(getpid(), REIFY_CS_OPS_STATUS, &csflags, sizeof(csflags));
    fprintf(stderr, "CSOPS rc=%d csflags=0x%08x CS_RUNTIME=%u\n",
            cs_rc, csflags, (csflags & REIFY_CS_RUNTIME) ? 1u : 0u);
#endif
    void* p = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (p == MAP_FAILED) {
        fprintf(stderr, "MAP_JIT_DENIED errno=%d\n", errno);
        abort();
    }
#if defined(__aarch64__)
    pthread_jit_write_protect_np(0);
    uint32_t* code = (uint32_t*)p;
    code[0] = 0x52800540u; /* mov w0, #42 */
    code[1] = 0xd65f03c0u; /* ret */
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(p, 8);
#elif defined(__x86_64__)
    uint8_t* code = (uint8_t*)p;
    code[0] = 0xb8u; code[1] = 42u; code[2] = 0u; code[3] = 0u; code[4] = 0u; /* mov eax, 42 */
    code[5] = 0xc3u; /* ret */
#endif
    typedef int (*jit_fn_t)(void);
    jit_fn_t fn = (jit_fn_t)p;
    int rc = fn();
    munmap(p, 4096);
    if (rc != 42) {
        fprintf(stderr, "MAP_JIT_BAD_RESULT rc=%d\n", rc);
        return 3;
    }
    fprintf(stderr, "MAP_JIT_OK result=%d\n", rc);
    return 0;
}
EOF

  clang -shared -O2 -Wall -Wextra -Werror "$inject_c" -o "$inject_dylib"
  clang -O2 -Wall -Wextra -Werror "$probe_c" -o "$probe_bin"

  # Control check (unhardened linker-signed binary): DYLD_INSERT_LIBRARIES MUST inject and CS_RUNTIME MUST be 0.
  local ctrl_out
  ctrl_out="$(DYLD_INSERT_LIBRARIES="$inject_dylib" "$probe_bin" 2>&1)"
  if ! printf '%s\n' "$ctrl_out" | grep -q "DYLD_INJECTED=1" || ! printf '%s\n' "$ctrl_out" | grep -q "CS_RUNTIME=0"; then
    echo "[sign_macos_release] ERROR: Unhardened control probe did not behave as expected (out=${ctrl_out})" >&2
    exit 1
  fi
  echo "[sign_macos_release] PASS (control probe): unhardened binary had CS_RUNTIME=0 and loaded DYLD_INSERT_LIBRARIES"

  # Negative probe: signed with --options runtime WITHOUT entitlements.
  codesign --force --options runtime --sign - "$probe_bin" >/dev/null 2>&1
  codesign --verify --verbose=2 "$probe_bin" >/dev/null 2>&1
  local neg_flags
  neg_flags="$(verify_hardened_runtime_bitmask "$probe_bin")"
  set +e
  local neg_out
  neg_out="$(DYLD_INSERT_LIBRARIES="$inject_dylib" "$probe_bin" 2>&1)"
  local neg_rc=$?
  set -e

  # Unconditional kernel csops CS_RUNTIME=1 verification (even when host SIP is disabled).
  if ! printf '%s\n' "$neg_out" | grep -q "CS_RUNTIME=1"; then
    echo "[sign_macos_release] ERROR: Kernel csops did NOT activate CS_RUNTIME=1 on --options runtime binary! (${neg_flags}, out=${neg_out})" >&2
    exit 1
  fi

  local dyld_loaded=0
  if printf '%s\n' "$neg_out" | grep -q "DYLD_INJECTED=1"; then
    dyld_loaded=1
  fi

  if [[ "$dyld_loaded" -eq 0 && "$neg_rc" -ne 0 ]]; then
    echo "[sign_macos_release] PASS (negative dyld/csops probe): kernel CS_RUNTIME=1 active and DYLD_INSERT_LIBRARIES blocked (${neg_flags})"
    echo "[sign_macos_release] PASS (negative MAP_JIT probe): --options runtime without allow-jit blocked MAP_JIT (${neg_flags}, rc=${neg_rc})"
  elif [[ "$sip_disabled_ci_allowed" -eq 1 ]]; then
    echo "[sign_macos_release] PASS (kernel csops probe): CS_RUNTIME=0->1 transition verified (${neg_flags})"
    echo "[sign_macos_release] NOTE: Host SIP is disabled (hosted CI VM); verified kernel csops CS_RUNTIME=0->1 transition, Mach-O 0x10000, entitlements, and positive MAP_JIT; SIP-enforced DYLD/MAP_JIT denial runs strictly on SIP-enabled Stage 2 macOS host."
  else
    if [[ "$dyld_loaded" -eq 1 ]]; then
      echo "[sign_macos_release] ERROR: Hardened Runtime failed to block DYLD_INSERT_LIBRARIES! (${neg_flags}, out=${neg_out})" >&2
      exit 1
    fi
    if [[ "$neg_rc" -eq 0 ]]; then
      echo "[sign_macos_release] ERROR: Negative MAP_JIT probe unexpectedly SUCCEEDED without allow-jit entitlement! (${neg_flags}, out=${neg_out})" >&2
      exit 1
    fi
  fi

  # Positive companion check (unconditional on every host): re-signed WITH entitlements plist -> MUST SUCCEED!
  if [[ ! -f "$ENTITLEMENTS_PLIST" ]]; then
    echo "[sign_macos_release] ERROR: Entitlements plist not found for positive MAP_JIT probe: $ENTITLEMENTS_PLIST" >&2
    exit 1
  fi
  plutil -lint "$ENTITLEMENTS_PLIST" >/dev/null
  codesign --force --options runtime --entitlements "$ENTITLEMENTS_PLIST" --sign - "$probe_bin" >/dev/null 2>&1
  codesign --verify --verbose=2 "$probe_bin" >/dev/null 2>&1
  local pos_flags
  pos_flags="$(verify_hardened_runtime_bitmask "$probe_bin")"
  verify_exec_entitlements "$probe_bin"
  local pos_out
  if ! pos_out="$("$probe_bin" 2>&1)"; then
    echo "[sign_macos_release] ERROR: Positive MAP_JIT probe FAILED even with allow-jit entitlement! (${pos_flags}, out=${pos_out})" >&2
    exit 1
  fi
  if ! printf '%s\n' "$pos_out" | grep -q "MAP_JIT_OK result=42" || ! printf '%s\n' "$pos_out" | grep -q "CS_RUNTIME=1"; then
    echo "[sign_macos_release] ERROR: Positive MAP_JIT probe output missing expected markers (${pos_flags}, out=${pos_out})" >&2
    exit 1
  fi
  echo "[sign_macos_release] PASS (positive probe): --options runtime with allow-jit executed MAP_JIT (${pos_flags}, MAP_JIT_OK result=42)"

  cleanup_probe
  trap - EXIT
}

if [[ -z "$TARGET_PATH" ]]; then
  run_negative_map_jit_probe
  exit 0
fi

# Collect ONLY Mach-O executables and dynamically linked shared libraries (skip .a static archives and .o objects).
MACH_O_FILES=()
MACH_O_TYPES=()
if [[ -f "$TARGET_PATH" ]]; then
  desc="$(file -b "$TARGET_PATH")"
  if echo "$desc" | grep -Eq "Mach-O.*(executable|dynamically linked shared library)"; then
    MACH_O_FILES+=("$TARGET_PATH")
    if echo "$desc" | grep -q "executable"; then
      MACH_O_TYPES+=("exec")
    else
      MACH_O_TYPES+=("dylib")
    fi
  fi
else
  while IFS= read -r -d '' f; do
    desc="$(file -b "$f")"
    if echo "$desc" | grep -Eq "Mach-O.*(executable|dynamically linked shared library)"; then
      MACH_O_FILES+=("$f")
      if echo "$desc" | grep -q "executable"; then
        MACH_O_TYPES+=("exec")
      else
        MACH_O_TYPES+=("dylib")
      fi
    fi
  done < <(find "$TARGET_PATH" -type f ! -name '*.a' ! -name '*.o' -print0 | LC_ALL=C sort -z)
fi

if [[ ${#MACH_O_FILES[@]} -eq 0 ]]; then
  echo "[sign_macos_release] ERROR: No Mach-O executables or dynamic libraries found under $TARGET_PATH" >&2
  exit 1
fi

if [[ "$SIGN_MODE" == "adhoc" ]]; then
  echo "[sign_macos_release] Mode=adhoc: signing ${#MACH_O_FILES[@]} Mach-O binary(ies) with Hardened Runtime (--options runtime)"
  if [[ -f "$ENTITLEMENTS_PLIST" ]]; then
    plutil -lint "$ENTITLEMENTS_PLIST" >/dev/null
  fi
  for i in "${!MACH_O_FILES[@]}"; do
    bin="${MACH_O_FILES[$i]}"
    kind="${MACH_O_TYPES[$i]}"
    if [[ "$kind" == "exec" && -f "$ENTITLEMENTS_PLIST" ]]; then
      codesign --force --options runtime --entitlements "$ENTITLEMENTS_PLIST" --sign - "$bin"
    else
      codesign --force --options runtime --sign - "$bin"
    fi
    codesign --verify --verbose=2 "$bin"
    hr_flags="$(verify_hardened_runtime_bitmask "$bin")"
    echo "[sign_macos_release] Verified Hardened Runtime (${hr_flags}) on $bin"
    if [[ "$kind" == "exec" && -f "$ENTITLEMENTS_PLIST" ]]; then
      verify_exec_entitlements "$bin"
    fi
  done
  if [[ "$RUN_NEGATIVE_PROBE" -eq 1 ]]; then
    run_negative_map_jit_probe
  fi
  echo "[sign_macos_release] PASS: Ad-hoc Hardened Runtime signing and verification complete."
  exit 0
fi

# Modes 'sign' and 'notarize' require Developer ID identity + valid entitlements plist.
if [[ -z "${APPLE_DEVELOPER_ID_IDENTITY:-}" ]]; then
  echo "[sign_macos_release] ERROR: APPLE_DEVELOPER_ID_IDENTITY is required when mode=${SIGN_MODE}." >&2
  exit 1
fi

if [[ ! -f "$ENTITLEMENTS_PLIST" ]]; then
  echo "[sign_macos_release] ERROR: Entitlements plist not found: $ENTITLEMENTS_PLIST" >&2
  exit 1
fi
plutil -lint "$ENTITLEMENTS_PLIST" >/dev/null

echo "[sign_macos_release] Mode=${SIGN_MODE}: signing ${#MACH_O_FILES[@]} Mach-O binary(ies) with Hardened Runtime + RFC3161 timestamp"
for i in "${!MACH_O_FILES[@]}"; do
  bin="${MACH_O_FILES[$i]}"
  kind="${MACH_O_TYPES[$i]}"
  if [[ "$kind" == "exec" ]]; then
    codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS_PLIST" --sign "$APPLE_DEVELOPER_ID_IDENTITY" "$bin"
    codesign --verify --deep --strict --verbose=2 "$bin"
    hr_flags="$(verify_hardened_runtime_bitmask "$bin")"
    echo "[sign_macos_release] Verified Hardened Runtime (${hr_flags}) on $bin"
    verify_exec_entitlements "$bin"
  else
    codesign --force --options runtime --timestamp --sign "$APPLE_DEVELOPER_ID_IDENTITY" "$bin"
    codesign --verify --deep --strict --verbose=2 "$bin"
    hr_flags="$(verify_hardened_runtime_bitmask "$bin")"
    echo "[sign_macos_release] Verified Hardened Runtime (${hr_flags}) on $bin"
  fi
done

if [[ "$SIGN_MODE" == "sign" ]]; then
  if [[ "$RUN_NEGATIVE_PROBE" -eq 1 ]]; then
    run_negative_map_jit_probe
  fi
  echo "[sign_macos_release] PASS: Developer ID signing, entitlements, and strict codesign verification complete (timestamped sign-only mode)."
  exit 0
fi

# Mode == notarize: validate notarytool credentials, zip ONLY the signed Mach-O files, and submit.
NOTARY_AUTH_ARGS=()
if [[ -n "${APPLE_NOTARY_KEYCHAIN_PROFILE:-}" ]]; then
  NOTARY_AUTH_ARGS=(--keychain-profile "$APPLE_NOTARY_KEYCHAIN_PROFILE")
elif [[ -n "${APPLE_API_KEY_ID:-}" && -n "${APPLE_API_ISSUER_ID:-}" && -n "${APPLE_API_KEY_PATH:-}" ]]; then
  [[ -f "$APPLE_API_KEY_PATH" ]] || { echo "[sign_macos_release] ERROR: APPLE_API_KEY_PATH not found: $APPLE_API_KEY_PATH" >&2; exit 1; }
  NOTARY_AUTH_ARGS=(--key "$APPLE_API_KEY_PATH" --key-id "$APPLE_API_KEY_ID" --issuer "$APPLE_API_ISSUER_ID")
else
  echo "[sign_macos_release] ERROR: Provide APPLE_NOTARY_KEYCHAIN_PROFILE or (APPLE_API_KEY_ID, APPLE_API_ISSUER_ID, APPLE_API_KEY_PATH)." >&2
  exit 1
fi

TMPWORK="$(mktemp -d "${TMPDIR:-/tmp}/reify-notarize.XXXXXX")"
trap 'rm -rf "$TMPWORK"' EXIT INT TERM

NOTARY_STAGE="${TMPWORK}/macho-only"
SUBMIT_ZIP="${TMPWORK}/reify-notary-payload.zip"
NOTARY_JSON="${TMPWORK}/notary-result.json"
mkdir -p "$NOTARY_STAGE"

if [[ -f "$TARGET_PATH" ]]; then
  cp -p "$TARGET_PATH" "${NOTARY_STAGE}/$(basename "$TARGET_PATH")"
else
  TARGET_ABS="$(cd "$TARGET_PATH" && pwd -P)"
  for bin in "${MACH_O_FILES[@]}"; do
    bin_abs="$(cd "$(dirname "$bin")" && pwd -P)/$(basename "$bin")"
    rel="${bin_abs#"${TARGET_ABS}/"}"
    mkdir -p "${NOTARY_STAGE}/$(dirname "$rel")"
    cp -p "$bin_abs" "${NOTARY_STAGE}/${rel}"
  done
fi

ditto -c -k "$NOTARY_STAGE" "$SUBMIT_ZIP"
echo "[sign_macos_release] Submitting Mach-O-only archive (${#MACH_O_FILES[@]} binary(ies)) to Apple Notary Service..."
if ! xcrun notarytool submit "$SUBMIT_ZIP" "${NOTARY_AUTH_ARGS[@]}" --wait --output-format json > "$NOTARY_JSON"; then
  echo "[sign_macos_release] ERROR: notarytool submit failed." >&2
  cat "$NOTARY_JSON" >&2 || true
  exit 1
fi

SUBMISSION_ID="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("id",""))' "$NOTARY_JSON")"
NOTARY_STATUS="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status",""))' "$NOTARY_JSON")"
echo "[sign_macos_release] Notary submission ${SUBMISSION_ID}: status=${NOTARY_STATUS}"

if [[ "$NOTARY_STATUS" != "Accepted" ]]; then
  echo "[sign_macos_release] ERROR: Notarization was not accepted (status=${NOTARY_STATUS}). Fetching log..." >&2
  if [[ -n "$SUBMISSION_ID" ]]; then
    xcrun notarytool log "$SUBMISSION_ID" "${NOTARY_AUTH_ARGS[@]}" >&2 || true
  fi
  exit 1
fi

echo "[sign_macos_release] Re-verifying strict codesign and Hardened Runtime bitmask on all signed Mach-O binaries..."
for bin in "${MACH_O_FILES[@]}"; do
  codesign --verify --deep --strict --verbose=2 "$bin"
  hr_flags="$(verify_hardened_runtime_bitmask "$bin")"
  echo "[sign_macos_release] Verified Hardened Runtime (${hr_flags}) on $bin"
done

if [[ "$RUN_NEGATIVE_PROBE" -eq 1 ]]; then
  run_negative_map_jit_probe
fi

echo "[sign_macos_release] NOTE: Standalone Mach-O binaries inside .tar.gz cannot be stapled via stapler (Apple supports stapling only .app/.dmg/.pkg); CDHashes are registered online with Apple Gatekeeper."
echo "[sign_macos_release] PASS: Developer ID signing, entitlements, and Apple Notarization complete."
