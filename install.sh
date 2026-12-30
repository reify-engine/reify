#!/bin/sh
# Reify Official One-Line Verified Installer (POSIX /bin/sh)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/reify-engine/reify/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/reify-engine/reify/main/install.sh | sh -s -- --version v0.3.0 --prefix "$HOME/.reify"
#
# Environment Overrides:
#   REIFY_VERSION           Release tag to install (e.g. v0.3.0)
#   REIFY_PREFIX            SDK install prefix (default: $HOME/.reify)
#   REIFY_BIN_DIR           Symlink directory for reify CLI (default: $HOME/.local/bin)
#   REIFY_RELEASE_BASE_URL  Optional base URL (https://, http://, file://, or local dir) for offline/mirror installs

set -eu
unset CDPATH

REPO="reify-engine/reify"
DEFAULT_VERSION="v0.3.0"
VERSION="${REIFY_VERSION:-}"
PREFIX="${REIFY_PREFIX:-$HOME/.reify}"
BIN_DIR="${REIFY_BIN_DIR:-$HOME/.local/bin}"
BASE_URL="${REIFY_RELEASE_BASE_URL:-}"
TMPWORK=""
TRANSACTION=""

usage() {
  cat <<'USAGE'
Reify Official Verified CLI & SDK Installer

Usage:
  install.sh [--version <tag>] [--prefix <dir>] [--bin-dir <dir>] [-h|--help]

Options:
  --version <tag>   Release tag to install (e.g. v0.3.0; default: latest GitHub release)
  --prefix <dir>    SDK install prefix (default: $HOME/.reify)
  --bin-dir <dir>   Directory for the reify CLI symlink (default: $HOME/.local/bin)
  -h, --help        Show this help message

Environment:
  REIFY_VERSION, REIFY_PREFIX, REIFY_BIN_DIR, REIFY_RELEASE_BASE_URL
USAGE
}

log() {
  printf '[reify-install] %s\n' "$*"
}

die() {
  printf '[reify-install] ERROR: %s\n' "$*" >&2
  exit 1
}

cleanup() {
  if [ -n "$TRANSACTION" ] && [ -d "$TRANSACTION" ]; then
    if [ -d "$TRANSACTION/previous" ] && [ ! -e "$PREFIX" ]; then
      mv "$TRANSACTION/previous" "$PREFIX" || return 1
    fi
    if [ ! -e "$TRANSACTION/previous" ]; then rm -rf "$TRANSACTION"; fi
  fi
  if [ -n "$TMPWORK" ] && [ -d "$TMPWORK" ]; then
    rm -rf "$TMPWORK"
  fi
}

trap cleanup EXIT
trap 'exit 1' INT TERM

while [ $# -gt 0 ]; do
  case "$1" in
    --version)
      [ $# -ge 2 ] || die "--version requires a value"
      VERSION="$2"
      shift 2
      ;;
    --prefix)
      [ $# -ge 2 ] || die "--prefix requires a directory path"
      PREFIX="$2"
      shift 2
      ;;
    --bin-dir)
      [ $# -ge 2 ] || die "--bin-dir requires a directory path"
      BIN_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1 (run with --help for usage)"
      ;;
  esac
done

fetch_to_file() {
  src_url="$1"
  dst_file="$2"
  case "$src_url" in
    /*)
      [ -f "$src_url" ] || die "Local release artifact not found: $src_url"
      cp "$src_url" "$dst_file"
      return 0
      ;;
    file://*)
      local_path="${src_url#file://}"
      [ -f "$local_path" ] || die "Local file:// release artifact not found: $local_path"
      cp "$local_path" "$dst_file"
      return 0
      ;;
  esac
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$src_url" -o "$dst_file"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$dst_file" "$src_url"
  else
    die "Neither curl nor wget is installed; cannot download $src_url"
  fi
}

compute_sha256() {
  target_file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$target_file" | awk '{print tolower($1)}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$target_file" | awk '{print tolower($1)}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$target_file" | awk '{print tolower($NF)}'
  else
    die "No SHA-256 tool found (requires sha256sum, shasum, or openssl)"
  fi
}

detect_target() {
  os_name="$(uname -s)"
  arch_name="$(uname -m)"
  case "${os_name}:${arch_name}" in
    Darwin:arm64|Darwin:aarch64)
      printf '%s' "macos-arm64"
      ;;
    Linux:x86_64|Linux:amd64)
      printf '%s' "linux-x86_64"
      ;;
    *)
      cat >&2 <<EOF
[reify-install] ERROR: No prebuilt SDK tarball is published for ${os_name}/${arch_name}.
Build from source instead:
  git clone https://github.com/${REPO}.git && cd reify
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \\
    -DAE_ENABLED_MODULES='core;sim;physics;gfx;geo;anim;scene;audio;audio_device;world;verify;ui;platform;session;vfx;jit;continuum;consensus' \\
    -DAE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="\$HOME/.reify"
  cmake --build build --target install
EOF
      exit 1
      ;;
  esac
}

resolve_version() {
  if [ -n "$VERSION" ]; then
    case "$VERSION" in
      v*) ;;
      *) VERSION="v${VERSION}" ;;
    esac
    return 0
  fi

  if [ -n "$BASE_URL" ]; then
    VERSION="$DEFAULT_VERSION"
    return 0
  fi

  api_url="https://api.github.com/repos/${REPO}/releases/latest"
  api_json="$TMPWORK/latest.json"
  if fetch_to_file "$api_url" "$api_json" 2>/dev/null; then
    resolved="$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$api_json" | head -n 1)"
    if [ -n "$resolved" ]; then
      VERSION="$resolved"
      return 0
    fi
  fi

  log "Could not resolve latest tag from GitHub API; falling back to ${DEFAULT_VERSION}"
  VERSION="$DEFAULT_VERSION"
}

# Never replace a shared directory, a symlink, or a manually installed SDK.
[ -n "$PREFIX" ] && [ -n "$BIN_DIR" ] || die "Use nonempty installation paths"
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
case "$BIN_DIR" in /*) ;; *) BIN_DIR="$PWD/$BIN_DIR" ;; esac
while [ "$PREFIX" != / ] && [ "${PREFIX%/}" != "$PREFIX" ]; do PREFIX="${PREFIX%/}"; done
case "$PREFIX" in /|*/.|*/..) die "Choose a dedicated Reify prefix" ;; esac
[ ! -L "$PREFIX" ] || die "Prefix must not be a symlink"
mkdir -p "$(dirname "$PREFIX")"
PREFIX="$(cd "$(dirname "$PREFIX")" && pwd -P)/$(basename "$PREFIX")"
if [ -e "$PREFIX" ]; then
  [ -d "$PREFIX" ] || die "Prefix is not a directory"
  contents="$(ls -A "$PREFIX")" || die "Cannot read prefix"
  if [ -n "$contents" ]; then
    [ -f "$PREFIX/.reify-installer" ] && [ -x "$PREFIX/bin/reify" ] &&
      [ -f "$PREFIX/REIFY_SDK_VERSION.json" ] || die "Refusing to replace an unmanaged prefix: $PREFIX"
  fi
fi
TARGET="$(detect_target)"
TMPWORK="$(mktemp -d "${TMPDIR:-/tmp}/reify-install.XXXXXX")"
resolve_version
printf '%s\n' "$VERSION" | grep -Eq '^v[0-9]+\.[0-9]+\.[0-9]+$' || die "Invalid release version"
if [ -d "$BASE_URL" ]; then BASE_URL="$(cd "$BASE_URL" && pwd -P)"; fi

if [ -n "$BASE_URL" ]; then
  BASE_URL="${BASE_URL%/}"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TARBALL="reify-${VERSION}-${TARGET}-sdk.tar.gz"
TARBALL_PATH="${TMPWORK}/${TARBALL}"
SUMS_PATH="${TMPWORK}/SHA256SUMS.txt"

log "Installing Reify ${VERSION} (${TARGET}) into ${PREFIX}"
log "Fetching ${TARBALL} and SHA256SUMS.txt from ${BASE_URL}"
fetch_to_file "${BASE_URL}/${TARBALL}" "$TARBALL_PATH" || die "Failed to download ${TARBALL}"
fetch_to_file "${BASE_URL}/SHA256SUMS.txt" "$SUMS_PATH" || die "Failed to download SHA256SUMS.txt"

EXPECTED_SHA="$(awk -v name="$TARBALL" '
  {
    file = $2
    sub(/^\*/, "", file)
    sub(/^\.\//, "", file)
    if (file == name) {
      print tolower($1)
    }
  }
' "$SUMS_PATH")"

[ -n "$EXPECTED_SHA" ] || die "SHA256SUMS.txt does not contain an entry for ${TARBALL}"
case "$EXPECTED_SHA" in
  *[!0-9a-f]*) die "Invalid SHA-256 format in SHA256SUMS.txt for ${TARBALL}" ;;
esac
[ "${#EXPECTED_SHA}" -eq 64 ] || die "Unexpected SHA-256 digest length in SHA256SUMS.txt for ${TARBALL}"

ACTUAL_SHA="$(compute_sha256 "$TARBALL_PATH")"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  printf '[reify-install] ERROR: SHA-256 checksum mismatch for %s!\n' "$TARBALL" >&2
  printf '  expected: %s\n' "$EXPECTED_SHA" >&2
  printf '  actual:   %s\n' "$ACTUAL_SHA" >&2
  exit 1
fi
log "Verified SHA-256: ${ACTUAL_SHA}"

EXTRACT_DIR="${TMPWORK}/extract"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$TARBALL_PATH" -C "$EXTRACT_DIR"

PAYLOAD_ROOT="$EXTRACT_DIR/${TARBALL%.tar.gz}"
for item in bin/reify bin/ae bin/ae_plugin_worker; do
  [ -x "$PAYLOAD_ROOT/$item" ] || die "Missing executable $item in ${TARBALL%.tar.gz}"
done
for item in REIFY_SDK_VERSION.json lib/cmake/Reify/ReifyConfig.cmake include/ae/abi_v3.h share/reify/SUPPORTED_MODULES.json; do
  [ -f "$PAYLOAD_ROOT/$item" ] || die "Missing SDK file $item"
done

TRANSACTION="$(mktemp -d "$PREFIX.staging.XXXXXX")"
mkdir "$TRANSACTION/new"
cp -R "$PAYLOAD_ROOT/." "$TRANSACTION/new/"
printf '%s\n' "$VERSION" > "$TRANSACTION/new/.reify-installer"
log "Checking the staged SDK before replacing the current installation"
"$TRANSACTION/new/bin/reify" --version

mkdir -p "$BIN_DIR"
BIN_DIR="$(cd "$BIN_DIR" && pwd -P)"
case "$BIN_DIR" in "$PREFIX/bin") ;; "$PREFIX"|"$PREFIX"/*) die "Set --bin-dir outside the SDK or use its bin directory" ;; esac
LINK="$BIN_DIR/reify"
if [ "$BIN_DIR" != "$PREFIX/bin" ]; then
  if [ -L "$LINK" ]; then
    [ "$(readlink "$LINK")" = "$PREFIX/bin/reify" ] || die "Refusing to replace an unrelated link: $LINK"
  elif [ -e "$LINK" ]; then
    die "Refusing to replace an existing command: $LINK"
  else
    ln -s "$PREFIX/bin/reify" "$LINK"
  fi
fi
if [ -e "$PREFIX" ]; then mv "$PREFIX" "$TRANSACTION/previous"; fi
mv "$TRANSACTION/new" "$PREFIX"
if [ -d "$TRANSACTION/previous" ]; then rm -rf "$TRANSACTION/previous"; fi

cat <<EOF

[reify-install] SUCCESS: Reify ${VERSION} installed to ${PREFIX}
  CLI binary:        ${PREFIX}/bin/reify
  CLI symlink:       ${BIN_DIR}/reify
  CMake package dir: ${PREFIX}/lib/cmake/Reify

Add ${BIN_DIR} to your PATH if not already present:
  export PATH="${BIN_DIR}:\$PATH"

Quickstart ('reify new-game' and 'reify build' resolve the SDK and ae_plugin_worker automatically via symlink — no --sdk flag required):
  reify new-game --name my_game --out ./my_game --modules 'core;sim;ui;audio'
  reify build --project ./my_game --jobs 4

For direct raw CMake invocations outside 'reify build', pass:
  -DCMAKE_PREFIX_PATH="${PREFIX}"   # SDK fallback if auto-detection fails: REIFY_SDK_PREFIX="${PREFIX}"
EOF
