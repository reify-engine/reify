#!/usr/bin/env bash
# Reify macOS Release Code-Signing & Apple Notarization Helper
#
# Zero hardcoded identities, personal names, Key IDs, or Team IDs.
# Controlled strictly via CLI flags and runtime environment variables:
#
#   Mode 1 (production): --mode notarize (or REIFY_MACOS_SIGN_MODE=notarize)
#     Signs Mach-O executables with Hardened Runtime + RFC3161 timestamp +
#     `scripts/macos_entitlements.plist` (`com.apple.security.cs.disable-library-validation`
#     so notarized `reify` can `dlopen()` user-compiled ad-hoc `.dylib` game plugins),
#     signs Mach-O `.dylib` libraries with Hardened Runtime + timestamp, zips ONLY the
#     signed Mach-O files preserving relative paths, submits via `xcrun notarytool submit --wait`,
#     and verifies `status == Accepted` + `codesign --verify --deep --strict`.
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
#     without submitting to Apple Notary Service.
#
#   Mode 3 (CI/fork fallback): --mode adhoc (default when no identity is provided)
#     Signs Mach-O executables & `.dylib`s with `codesign --force --sign -` and verifies
#     with `codesign --verify --verbose=2`.
#
# Usage:
#   scripts/sign_macos_release.sh --target <binary_or_sdk_dir> [--mode notarize|sign|adhoc] [--entitlements <plist>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
TARGET_PATH=""
SIGN_MODE="${REIFY_MACOS_SIGN_MODE:-adhoc}"
ENTITLEMENTS_PLIST="${REIFY_MACOS_ENTITLEMENTS:-${SCRIPT_DIR}/macos_entitlements.plist}"

usage() {
  cat <<'USAGE'
Usage: sign_macos_release.sh --target <binary_or_sdk_dir> [--mode notarize|sign|adhoc] [--entitlements <plist>]

Options:
  --target <path>                 Mach-O executable or installed SDK directory to sign
  --mode <notarize|sign|adhoc>    Signing mode (default: $REIFY_MACOS_SIGN_MODE or adhoc)
  --entitlements <plist>          Entitlements plist for Hardened Runtime executables
                                  (default: scripts/macos_entitlements.plist)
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
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "[sign_macos_release] ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [[ -z "$TARGET_PATH" || ! -e "$TARGET_PATH" ]]; then
  echo "[sign_macos_release] ERROR: Target path does not exist: $TARGET_PATH" >&2
  exit 2
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[sign_macos_release] ERROR: This script runs only on macOS (Darwin)." >&2
  exit 2
fi

if [[ "$SIGN_MODE" != "notarize" && "$SIGN_MODE" != "sign" && "$SIGN_MODE" != "adhoc" ]]; then
  echo "[sign_macos_release] ERROR: Invalid mode '$SIGN_MODE' (expected 'notarize', 'sign', or 'adhoc')." >&2
  exit 2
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
  echo "[sign_macos_release] Mode=adhoc: signing ${#MACH_O_FILES[@]} Mach-O binary(ies)"
  if [[ -f "$ENTITLEMENTS_PLIST" ]]; then
    plutil -lint "$ENTITLEMENTS_PLIST" >/dev/null
  fi
  for i in "${!MACH_O_FILES[@]}"; do
    bin="${MACH_O_FILES[$i]}"
    kind="${MACH_O_TYPES[$i]}"
    if [[ "$kind" == "exec" && -f "$ENTITLEMENTS_PLIST" ]]; then
      codesign --force --entitlements "$ENTITLEMENTS_PLIST" --sign - "$bin"
    else
      codesign --force --sign - "$bin"
    fi
    codesign --verify --verbose=2 "$bin"
  done
  echo "[sign_macos_release] PASS: Ad-hoc signing and verification complete."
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
    if ! codesign -d --entitlements - --xml "$bin" 2>/dev/null | python3 -c 'import plistlib, sys; d=plistlib.loads(sys.stdin.buffer.read()); sys.exit(not (d.get("com.apple.security.cs.disable-library-validation") is True and d.get("com.apple.security.cs.allow-jit") is True))'; then
      echo "[sign_macos_release] ERROR: Missing disable-library-validation or allow-jit entitlement on $bin" >&2
      exit 1
    fi
  else
    codesign --force --options runtime --timestamp --sign "$APPLE_DEVELOPER_ID_IDENTITY" "$bin"
    codesign --verify --deep --strict --verbose=2 "$bin"
  fi
done

if [[ "$SIGN_MODE" == "sign" ]]; then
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

echo "[sign_macos_release] Re-verifying strict codesign on all signed Mach-O binaries..."
for bin in "${MACH_O_FILES[@]}"; do
  codesign --verify --deep --strict --verbose=2 "$bin"
done

echo "[sign_macos_release] NOTE: Standalone Mach-O binaries inside .tar.gz cannot be stapled via stapler (Apple supports stapling only .app/.dmg/.pkg); CDHashes are registered online with Apple Gatekeeper."
echo "[sign_macos_release] PASS: Developer ID signing, entitlements, and Apple Notarization complete."
