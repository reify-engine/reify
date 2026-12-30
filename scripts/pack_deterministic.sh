#!/usr/bin/env bash
# Cross-platform 0-bit deterministic `.tar.gz` packer for Linux GNU tar and macOS bsdtar.
# Usage: pack_deterministic.sh <stage_dir> <top_dir_name> <output_tar_gz> [source_date_epoch]

set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 <stage_dir> <top_dir_name> <output_tar_gz> [source_date_epoch]" >&2
  exit 2
fi

STAGE_DIR="$1"
TOP_DIR_NAME="$2"
OUTPUT_TAR_GZ="$3"
EPOCH="${4:-${SOURCE_DATE_EPOCH:-1767052800}}"

if [[ ! -d "$STAGE_DIR" ]]; then
  echo "error: stage_dir does not exist or is not a directory: ${STAGE_DIR}" >&2
  exit 2
fi

if [[ -z "$TOP_DIR_NAME" || "$TOP_DIR_NAME" == *"/"* || "$TOP_DIR_NAME" == "." || "$TOP_DIR_NAME" == ".." ]]; then
  echo "error: top_dir_name must be a single valid directory name: ${TOP_DIR_NAME}" >&2
  exit 2
fi

if [[ ! "$EPOCH" =~ ^[0-9]+$ ]]; then
  echo "error: source_date_epoch must be a non-negative integer: ${EPOCH}" >&2
  exit 2
fi

STAGE_DIR_ABS="$(cd "$STAGE_DIR" && pwd)"
OUT_PARENT="$(dirname "$OUTPUT_TAR_GZ")"
OUT_BASE="$(basename "$OUTPUT_TAR_GZ")"
mkdir -p "$OUT_PARENT"
OUT_PARENT_ABS="$(cd "$OUT_PARENT" && pwd)"
OUTPUT_ABS="${OUT_PARENT_ABS}/${OUT_BASE}"

WORK_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

export LC_ALL=C
export TZ=UTC
export COPYFILE_DISABLE=1

TARGET_ROOT="${WORK_DIR}/${TOP_DIR_NAME}"
mkdir -p "$TARGET_ROOT"
cp -Rp "${STAGE_DIR_ABS}/." "${TARGET_ROOT}/"

OUT_TMP="${WORK_DIR}/archive.tar.gz"

if tar --version 2>/dev/null | grep -qi "GNU tar"; then
  tar -C "$WORK_DIR" \
    --format=ustar \
    --sort=name \
    --mtime="@${EPOCH}" \
    --owner=0 \
    --group=0 \
    --numeric-owner \
    -cf - \
    "$TOP_DIR_NAME" | gzip -n -9 > "$OUT_TMP"
else
  # macOS / BSD tar path (0-bit reproducible without requiring brew install gnu-tar)
  TOUCH_TS="$(date -u -r "$EPOCH" +%Y%m%d%H%M.%S 2>/dev/null || python3 -c "import datetime,sys; print(datetime.datetime.fromtimestamp(int(sys.argv[1]), datetime.timezone.utc).strftime('%Y%m%d%H%M.%S'))" "$EPOCH")"

  # Normalize mtime on every entry (files, symlinks, and directories) depth-first
  find "$TARGET_ROOT" -depth -exec env TZ=UTC touch -h -t "$TOUCH_TS" {} +

  MANIFEST="${WORK_DIR}/manifest.txt"
  (cd "$WORK_DIR" && find "$TOP_DIR_NAME" -print | LC_ALL=C sort) > "$MANIFEST"

  COPYFILE_DISABLE=1 tar -C "$WORK_DIR" \
    --format ustar \
    --no-mac-metadata \
    --no-xattrs \
    --no-acls \
    --no-fflags \
    --uid 0 \
    --gid 0 \
    --uname "" \
    --gname "" \
    --no-recursion \
    -T "$MANIFEST" \
    -cf - | gzip -n -9 > "$OUT_TMP"
fi

mv -f "$OUT_TMP" "$OUTPUT_ABS"
