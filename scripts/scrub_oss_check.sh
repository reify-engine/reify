#!/usr/bin/env bash
# Reify Public Repository Security, Hygiene & 100% English Channel Gate (scrub_oss_check.sh)
#
# Deterministic pre-release and CI scanner that rejects:
#   R01_LOCAL_PATH          - Hardcoded local user / mount paths
#   R02_PRIVATE_IP_OR_PORT  - Tailscale CGNAT, RFC1918 private IPs, internal viewer ports
#   R03_INTERNAL_INFRA_ID   - Internal orchestration/bot/cloud IDs (+ REIFY_SCRUB_EXTRA_PATTERNS)
#   R04_SECRETS_AND_KEYS    - Private keys, cloud/VCS tokens, Bearer credentials
#   R05_FORBIDDEN_ARTIFACTS - OS junk, build/object/shader binaries, blobs > 5 MiB
#   R06_NON_ENGLISH_PROSE - Non-English scripts outside localized READMEs & reviewed glyph literals
#
#   R07_STALE_PRODUCT_VERSION - Superseded product labels, document paths and package requests
#
# Usage:
#   scripts/scrub_oss_check.sh --root <repo_root> [--max-binary-mib 5]
#                              [--allow-spv-dir <rel_dir>]...
#                              [--extra-patterns-file <file>]
#
# Optional Environment:
#   REIFY_SCRUB_EXTRA_PATTERNS  Newline-separated regex patterns checked under R03_INTERNAL_INFRA_ID
#
# Exit Codes:
#   0  - PASS (0 violations)
#   1  - FAIL (>= 1 violations)
#   2  - Usage / invocation error

set -euo pipefail

ROOT_DIR="."
MAX_BINARY_MIB="5"
EXTRA_PATTERNS_FILE=""
ALLOW_SPV_DIRS=()

usage() {
  cat <<'USAGE'
Usage: scrub_oss_check.sh [options]
  --root <path>                  Repository root directory to scan (default: .)
  --max-binary-mib <int>         Maximum allowed binary file size in MiB (default: 5)
  --allow-spv-dir <rel_prefix>   Relative directory prefix allowed to contain .spv files (repeatable)
  --extra-patterns-file <path>   File with newline-separated extra regexes (R03_INTERNAL_INFRA_ID)
  -h, --help                     Show this help message
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)
      [[ $# -ge 2 ]] || { echo "[scrub_oss_check] ERROR: --root requires an argument" >&2; exit 2; }
      ROOT_DIR="$2"
      shift 2
      ;;
    --max-binary-mib)
      [[ $# -ge 2 ]] || { echo "[scrub_oss_check] ERROR: --max-binary-mib requires an argument" >&2; exit 2; }
      MAX_BINARY_MIB="$2"
      shift 2
      ;;
    --allow-spv-dir)
      [[ $# -ge 2 ]] || { echo "[scrub_oss_check] ERROR: --allow-spv-dir requires an argument" >&2; exit 2; }
      ALLOW_SPV_DIRS+=("$2")
      shift 2
      ;;
    --extra-patterns-file)
      [[ $# -ge 2 ]] || { echo "[scrub_oss_check] ERROR: --extra-patterns-file requires an argument" >&2; exit 2; }
      EXTRA_PATTERNS_FILE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[scrub_oss_check] ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "$ROOT_DIR" ]]; then
  echo "[scrub_oss_check] ERROR: Root directory does not exist: $ROOT_DIR" >&2
  exit 2
fi

if ! [[ "$MAX_BINARY_MIB" =~ ^[0-9]+$ ]]; then
  echo "[scrub_oss_check] ERROR: --max-binary-mib must be a non-negative integer: $MAX_BINARY_MIB" >&2
  exit 2
fi

if [[ -n "$EXTRA_PATTERNS_FILE" && ! -f "$EXTRA_PATTERNS_FILE" ]]; then
  echo "[scrub_oss_check] ERROR: --extra-patterns-file not found: $EXTRA_PATTERNS_FILE" >&2
  exit 2
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "[scrub_oss_check] ERROR: python3 is required to run scrub_oss_check.sh" >&2
  exit 2
fi

ALLOW_SPV_JOINED=""
if [[ ${#ALLOW_SPV_DIRS[@]} -gt 0 ]]; then
  IFS=$'\n' ALLOW_SPV_JOINED="${ALLOW_SPV_DIRS[*]}"
fi


export _REIFY_SCRUB_ROOT="$ROOT_DIR"
export _REIFY_SCRUB_MAX_MIB="$MAX_BINARY_MIB"
export _REIFY_SCRUB_EXTRA_FILE="$EXTRA_PATTERNS_FILE"
export _REIFY_SCRUB_ALLOW_SPV="$ALLOW_SPV_JOINED"

python3 - <<'PY'
import os
import hashlib
import subprocess
import re
import sys

root_dir = os.path.abspath(os.environ["_REIFY_SCRUB_ROOT"])
max_binary_bytes = int(os.environ["_REIFY_SCRUB_MAX_MIB"]) * 1024 * 1024
extra_file = os.environ.get("_REIFY_SCRUB_EXTRA_FILE", "")
allow_spv_raw = os.environ.get("_REIFY_SCRUB_ALLOW_SPV", "")

allow_spv_prefixes = [
    p.strip().strip("/").replace("\\", "/")
    for p in allow_spv_raw.splitlines()
    if p.strip()
]

# SHA-256 of the ordered UTF-8 lines containing reviewed glyph/IME literals.
# Any change to a non-English line, including a new comment, requires review.
GLYPH_LINES = {
    "README.md": "3a14de549e7d9f8c9d977e347710f1fa3c95dd546e7335ac8e3889f89bb93b52",
    "tests/gfx_geo/ae_r1b_t1_vulkan_test.cpp": "55fa07c47825367fb2dd1dc626788aaece4d63820bb6a8124a5d488520f10f1e",
    "tests/gfx_geo/ae_r2b_tier_vulkan_test.cpp": "ed280ca16fdb715644655ee550ca910e35da419d18e2b61003fdff0ecd5eae50",
    "tests/gfx_geo/ae_r3b_inspect_causal_test.cpp": "dd29e7a0fda7db524a2a2d20765b0310ff121f19f2e8c911cb037fd46a7b5f6f",
    "tests/r4_platform/ae_r4a_cross_isa_zone_a_test.cpp": "763e594f02051543aa4200c2de078f9b0601080dc00f582724b8e16d386d3a9d",
    "tests/r4_platform/ae_r4b_metal_t1_test.cpp": "462adb8ec1a82d18bbe28d7a2461a4333e87220bba503c4afbdf959b3373951d",
    "tests/runtime/ae_r1a_realtime_replay_test.cpp": "e7615558c2338c5320b2f8f224a7ca7b70c0e5b56690faa57cc67f73b74004fe",
    "tests/runtime/game_r1a_runtime.cpp": "5ac94feab2746e36be8e68393056cb70f380a99fc0a8b720bdb0fd710cebc81a",
    "tests/ui/test_ui_hangul.cpp": "74b35e81b45ca25dfbfc3fd69ca1830cbf0036af0e2318829d7f836b685b76b3",
    "tests/verify/ae_c01_canonical_timeline_test.cpp": "f8fd41bf26a34844ee18892485d1b8f4d7adfc67de73e0a8b56a9fd0410be3db",
    "tests/verify/c24_composite_gpu.hpp": "097509942c9670daf7b9931089720f2c3f79fcd97a7022136e9ecd5c6ac9d9a6",
    "tests/verify/plugins/game_c02_manifest.cpp": "71f3142ac73cbadf329ff81cecf48245b6c01f495a3f0fd803a38b62601d0c3d",
}

LOCALIZED = {"README.ko.md", "README.ja.md", "README.zh-CN.md"}

# Salted SHA-256 digests of non-public operator identifiers/handles checked under R03_INTERNAL_INFRA_ID.
# Public Founder identity (Moonsun Kim / @moonsunkim) is intentionally allowed; private handles,
# local mount labels, and literal signing Team IDs remain strictly blocked without embedding literals.
_IDENTITY_DIGEST_SALT = "reify-oss-scrub-v1:"
FORBIDDEN_IDENTITY_DIGESTS = {
    "e812a8fa03f270ef5568b70e02c0777e74d1f92ebdf31a9086dc8acf2d9d7039",
    "0f9334ab77cb8619b8f332519c1f1584ac1a63ef868995f46455340260c9773f",
    "8d5c61b31fbdd29dbf6e049cddc69d207088e5bd0f5918858b6db3dd22f2cfd2",
    "1b5301f0f9e42defffb7de942530912dd38ffe29bdbe71e9a1bd4b78838beae0",
}
_IDENT_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
_IDENT_ALPHA_RE = re.compile(r"[A-Za-z]+")

# Salted SHA-256 allowlist for explicitly approved official X/Twitter profile references.
# Digests avoid embedding literal handles in the public scanner source.
_X_ALLOW_SALT = "reify-oss-scrub-x-allow-v1:"
ALLOWED_X_HANDLE_DIGESTS = {
    "1be0d96ef87f7b5122015ce82f239054bbe966e0e6e385956965f32e3f300dbc",
}
_X_REF_RE = re.compile(
    r"(?i)(?:(?<![A-Za-z0-9.-])(?:https?://)?(?:www\.)?(?:x|twitter)\.com/|(?<![A-Za-z0-9._%+])(?:@|%40))([A-Za-z0-9_]+)(?![A-Za-z0-9_])"
)


def mask_allowed_x_handle(text: str) -> str:
    def _repl(match: re.Match) -> str:
        handle = match.group(1).lower()
        if hashlib.sha256((_X_ALLOW_SALT + handle).encode("utf-8")).hexdigest() in ALLOWED_X_HANDLE_DIGESTS:
            return ""
        return match.group(0)
    return _X_REF_RE.sub(_repl, text)


def _digest_hit(candidate: str) -> bool:
    return hashlib.sha256((_IDENTITY_DIGEST_SALT + candidate).encode("utf-8")).hexdigest() in FORBIDDEN_IDENTITY_DIGESTS


def has_forbidden_identity_digest(text: str) -> bool:
    lowered = text.lower()
    seen = set()
    for regex in (_IDENT_ALNUM_RE, _IDENT_ALPHA_RE):
        for tok in regex.findall(lowered):
            if len(tok) < 5 or tok in seen:
                continue
            seen.add(tok)
            if _digest_hit(tok):
                return True
    words = _IDENT_ALPHA_RE.findall(lowered)
    n = len(words)
    for i in range(n):
        if i + 1 < n and _digest_hit(f"{words[i]} {words[i + 1]}"):
            return True
        if i + 2 < n and _digest_hit(f"{words[i]} {words[i + 1]} {words[i + 2]}"):
            return True
    return False

# Forbidden exact filenames (case-sensitive + case-insensitive Windows junk)
FORBIDDEN_EXACT_NAMES = {
    ".DS_Store", ".env", ".env.local", "CMakeCache.txt", "build.ninja",
    "Thumbs.db",
    "thumbs.db",
    "Desktop.ini",
    "desktop.ini",
}
CORE_DUMP_RE = re.compile(r"^(?:core(?:\.[0-9]+)?|.*\.(?:core|dmp|mdmp))$")

# Forbidden binary/compiled artifact extensions
FORBIDDEN_ARTIFACT_EXTS = {
    ".o",
    ".obj",
    ".a",
    ".lib",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".pdb",
    ".ilk",
    ".spv",
    ".pack",
    ".ysf", ".pyc", ".air", ".metallib", ".aepak", ".class", ".wasm", ".zip", ".tar", ".gz", ".zst", ".xz", ".7z", ".key", ".p12", ".pfx",
}

# Known non-text binary extensions (audited for R05 size/extension, skipped for text regex scan)
KNOWN_BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tga", ".ktx2",
    ".ttf", ".otf", ".woff", ".woff2",
    ".wav", ".ogg", ".mp3", ".flac",
    ".glb", ".fbx", ".bin", ".aei3", ".lss2", ".ses",
    ".zip", ".tar", ".gz", ".zst", ".xz", ".bz2", ".7z", ".pdf",
}

# ---------------------------------------------------------------------------
# Compiled Text Rules (constructed cleanly so this script passes self-scan)
# ---------------------------------------------------------------------------
_OCT = r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"

TEXT_RULES = [
    (
        "R07_STALE_PRODUCT_VERSION",
        re.compile(
            r"(?i)(?:\b(?:reify[\x60* _-]+v?|(?:release_notes|unmeasured)_v)(?:2\.0(?:\.0)?|0\.1\.[123])\b"
            r"|\bfind_package\s*\(\s*reify\s+2\b"
            r"|\bproject\s*\(\s*reify\s+version\s+(?:2|0\.1\.[123])\b"
            r"|\bversion\s+0\.1\.[123]\b"
            r"|\breify_version_string\s+\"0\.1\.[123]\""
            r"|\bv2\.0\.0\b|^v2\.0(?:$|[\s+-]))"
        ),
    ),
    (
        "R07_STALE_PRODUCT_VERSION",
        re.compile(
            r"(?i)(?:\bfor\s+" + "front" + "ier" + r"\b"
            + r"|\b" + "front" + "ier" + r"[\s-]+(?:ai|model|agent|lab|engine|llm)s?\b)"
            + "|" + "\ud504\ub860\ud2f0\uc5b4|\u30d5\u30ed\u30f3\u30c6\u30a3\u30a2|\u524d\u6cbf"
        ),
    ),
    (
        "R01_LOCAL_PATH",
        re.compile(
            r"/(?:"
            + "U" + "sers|"
            + "V" + "olumes|"
            + "h" + "ome"
            + r")/(?!<|\$)[\w.-]+"
        ),
    ),
    (
        "R01_LOCAL_PATH",
        re.compile(
            r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\]+"
            + "U" + "sers"
            + r"[/\\]+(?!<|\$|%)[\w.-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "R02_PRIVATE_IP_OR_PORT",
        re.compile(
            r"(?<![0-9.])(?:"
            r"100\.(?:6[4-9]|[7-9][0-9]|1[0-1][0-9]|12[0-7])\." + _OCT + r"\." + _OCT
            + r"|10\." + _OCT + r"\." + _OCT + r"\." + _OCT
            + r"|192\.168\." + _OCT + r"\." + _OCT
            + r"|172\.(?:1[6-9]|2[0-9]|3[0-1])\." + _OCT + r"\." + _OCT
            + r")(?![0-9.])"
        ),
    ),
    (
        "R02_PRIVATE_IP_OR_PORT",
        re.compile(r":" + "4799" + r"[0-9]\b"),
    ),
    (
        "R03_INTERNAL_INFRA_ID",
        re.compile(
            r"\b(?:"
            + "orca_" + r"session_id\b"
            + r"|" + "struct" + r"worker_[A-Za-z0-9_]*"
            + r"|" + "bot" + r"-[0-9]{1,3}\b"
            + r"|" + "ctx" + r"_[0-9a-f]{8,}\b"
            + r"|" + "task" + r"_[0-9a-f]{8,}\b"
            + r"|(?:engine|internal|staging|dev)-" + "gpu" + r"-[a-z0-9-]+\b"
            + r"|[a-z]{3,}-[a-z]{3,}-[0-9]{6}(?:-[a-z][0-9])?\b"
            + r")"
        ),
    ),
    (
        "R03_INTERNAL_INFRA_ID",
        re.compile(
            r"(?:(?<![A-Za-z0-9_])\.o" + r"rca[/\\]+"
            + r"|\bgcloud\s+compute\s+(?:ssh|scp|instances)\b"
            + r"|(?:--project|project[_-]?id|GOOGLE_CLOUD_PROJECT)[\"']?[\s:=]+[\"']?[a-z][a-z0-9-]{4,28}[a-z0-9]\b"
            + r"|\b[a-z0-9.-]+\.(?:internal|ts\.net)\b|(?:engine|lab|internal)-gpu\b"
            + r"|\bssh\s+(?:-[A-Za-z0-9]+\s+)*(?:[A-Za-z0-9._-]+@)?(?:engine|internal|lab|gpu|bot)-[A-Za-z0-9._-]+\b"
            + r"|(?i:(?<![A-Za-z0-9._%+-])(?!mackron@)[A-Za-z0-9._%+-]+@gm" + r"ail\.com\b))"
        ),
    ),
    (
        "R04_SECRETS_AND_KEYS",
        re.compile(
            r"\b" + "BEGIN " + r"(?:RSA |OPENSSH |EC |DSA |PGP |ENCRYPTED )?" + "PRIVATE " + r"KEY\b"
            + r"|\b" + "gh" + r"[pousr]_[A-Za-z0-9]{20,}\b"
            + r"|\b" + "github_" + r"pat_[A-Za-z0-9_]{20,}\b"
            + r"|(?i:\b(?:api[_-]?key|access[_-]?token|password|client[_-]?secret)[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_+/=.-]{16,})"
            + r"|(?:sk-(?:proj-)?[A-Za-z0-9_-]{24,}|ASIA[0-9A-Z]{16})\b"
            + r"|\b" + "AK" + r"IA[0-9A-Z]{16}\b"
            + r"|\b" + "AI" + r"za[0-9A-Za-z_-]{35}\b"
            + r"|\b" + "xo" + r"x[baprs]-[0-9A-Za-z-]{10,}\b"
        ),
    ),
    (
        "R04_SECRETS_AND_KEYS",
        re.compile(
            r"(?i)\bAuthorization\s*:\s*" + "Bea" + r"rer\s+(?!<|\$|YOUR_|EXAMPLE|TOKEN)[A-Za-z0-9._~+/=-]{16,}"
            + r"|\b" + "Bea" + r"rer\s+(?:eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}|[A-Za-z0-9._~+/-]{28,}=*)"
        ),
    ),
]

# Script detection is a mechanical floor. Review natural language separately.
NON_ENGLISH = re.compile(r"[\u0400-\u052f\u0530-\u08ff\u0900-\u11ff\u3040-\u31ff\u3400-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\uff66-\uffdc\U00020000-\U000323af]")

# Load optional external denylist patterns (env var + optional file) under R03_INTERNAL_INFRA_ID
extra_raw_lines = []
env_extra = os.environ.get("REIFY_SCRUB_EXTRA_PATTERNS", "")
if env_extra:
    extra_raw_lines.extend(env_extra.splitlines())
if extra_file:
    with open(extra_file, "r", encoding="utf-8") as ef:
        extra_raw_lines.extend(ef.read().splitlines())

for raw_pat in extra_raw_lines:
    pat = raw_pat.strip()
    if not pat or pat.startswith("#"):
        continue
    try:
        TEXT_RULES.append(("R03_INTERNAL_INFRA_ID", re.compile(pat)))
    except re.error as exc:
        print(f"[scrub_oss_check] ERROR: Invalid extra regex '{pat}': {exc}", file=sys.stderr)
        sys.exit(2)


def is_spv_allowed(rel_path: str) -> bool:
    for prefix in allow_spv_prefixes:
        if rel_path == prefix or rel_path.startswith(prefix + "/"):
            return True
    return False


def is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


violations = []
scanned_files = 0
scanned_text_files = 0
scanned_binary_files = 0

for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, followlinks=False, onerror=sys.exit):
    # Prune ignored directories deterministically
    for d in sorted(dirnames):
        folder = os.path.join(dirpath, d)
        if os.path.islink(folder):
            violations.append((os.path.relpath(folder, root_dir), 0, "R05_FORBIDDEN_ARTIFACTS", "symlink"))
    dirnames[:] = sorted(d for d in dirnames if d != ".git")
    filenames.sort()

    for fname in filenames:
        if fname == ".git":
            continue
        full_path = os.path.join(dirpath, fname)
        if os.path.islink(full_path):
            violations.append((os.path.relpath(full_path, root_dir), 0, "R05_FORBIDDEN_ARTIFACTS", "symlink"))
            continue
        rel_path = os.path.relpath(full_path, root_dir).replace(os.sep, "/")
        scanned_files += 1
        if NON_ENGLISH.search(rel_path):
            violations.append((rel_path, 0, "R06_NON_ENGLISH_PROSE", "non-English path"))
        if has_forbidden_identity_digest(rel_path):
            violations.append((rel_path, 0, "R03_INTERNAL_INFRA_ID", "path match redacted"))
        for rule_id, regex in TEXT_RULES:
            if regex.search(rel_path):
                violations.append((rel_path, 0, rule_id, "path match"))

        try:
            st = os.stat(full_path)
            fsize = st.st_size
        except OSError as exc:
            violations.append((rel_path, 0, "R05_FORBIDDEN_ARTIFACTS", f"unreadable file: {exc}"))
            continue

        _, ext = os.path.splitext(fname)
        ext_lower = ext.lower()

        # R05: Exact forbidden filenames & core dumps
        if fname in FORBIDDEN_EXACT_NAMES or CORE_DUMP_RE.match(fname) or re.search(r"\.so(?:\.\d+)+$", fname):
            violations.append((
                rel_path, 0, "R05_FORBIDDEN_ARTIFACTS",
                f"forbidden artifact filename '{fname}' ({fsize} bytes)"
            ))
            scanned_binary_files += 1
            continue

        # R05: Forbidden compiled/object/shader extensions
        if ext_lower in FORBIDDEN_ARTIFACT_EXTS:
            if not (ext_lower == ".spv" and is_spv_allowed(rel_path)):
                violations.append((
                    rel_path, 0, "R05_FORBIDDEN_ARTIFACTS",
                    f"forbidden artifact extension '{ext_lower}' ({fsize} bytes)"
                ))
            scanned_binary_files += 1
            continue

        # Check binary status (by extension or NUL byte probe)
        try:
            with open(full_path, "rb") as f:
                raw_head = f.read(8192)
            if raw_head.startswith((b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"!<arch>\n")) or (is_binary_bytes(raw_head) and ext_lower not in KNOWN_BINARY_EXTS):
                violations.append((rel_path, 0, "R05_FORBIDDEN_ARTIFACTS", "executable or unknown binary"))
            is_bin = is_binary_bytes(raw_head)
        except OSError as exc:
            violations.append((rel_path, 0, "R05_FORBIDDEN_ARTIFACTS", f"read error: {exc}"))
            continue

        if is_bin:
            scanned_binary_files += 1
            if fsize > max_binary_bytes:
                mib = fsize / (1024.0 * 1024.0)
                violations.append((
                    rel_path, 0, "R05_FORBIDDEN_ARTIFACTS",
                    f"binary blob exceeds {max_binary_bytes // (1024 * 1024)} MiB limit ({mib:.2f} MiB, {fsize} bytes)"
                ))
            continue

        # Text file scan (R01..R04 + R06 + R07)
        scanned_text_files += 1
        try:
            with open(full_path, encoding="utf-8") as f:
                foreign = []
                for lineno, line in enumerate(f, 1):
                    scrub_line = mask_allowed_x_handle(line)
                    if has_forbidden_identity_digest(scrub_line):
                        violations.append((rel_path, lineno, "R03_INTERNAL_INFRA_ID", "match redacted"))
                    for rule_id, regex in TEXT_RULES:
                        if regex.search(scrub_line):
                            violations.append((rel_path, lineno, rule_id, "match redacted"))
                    if rel_path not in LOCALIZED and NON_ENGLISH.search(line):
                        foreign.append((lineno, line.rstrip("\n")))
                if foreign:
                    digest = hashlib.sha256("\n".join(x for _, x in foreign).encode()).hexdigest()
                    if digest != GLYPH_LINES.get(rel_path):
                        violations.extend((rel_path, n, "R06_NON_ENGLISH_PROSE", "unreviewed text") for n, _ in foreign)
        except (OSError, UnicodeError) as exc:
            violations.append((rel_path, 0, "R05_FORBIDDEN_ARTIFACTS", f"text read error: {exc}"))

if os.path.isdir(os.path.join(root_dir, ".git")):
    for command in (
        ["log", "--all", "--format=%an %ae %cn %ce%n%B"],
        ["tag", "--format=%(refname:short) %(taggername) %(taggeremail) %(contents)"],
    ):
        metadata = subprocess.check_output(["git", "--no-optional-locks", "-C", root_dir, *command], encoding="utf-8")
        for n, line in enumerate(metadata.splitlines(), 1):
            if NON_ENGLISH.search(line):
                violations.append((command[0], n, "R06_NON_ENGLISH_PROSE", "unreviewed text"))
            if has_forbidden_identity_digest(line):
                violations.append((command[0], n, "R03_INTERNAL_INFRA_ID", "match redacted"))
            for rule_id, regex in TEXT_RULES:
                if regex.search(line):
                    violations.append((command[0], n, rule_id, "match redacted"))

# Deduplicate and sort deterministically by (file, line, rule_id, snippet)
violations = sorted(set(violations), key=lambda x: (x[0], x[1], x[2], x[3]))

for rel_path, lineno, rule_id, snippet in violations:
    print(f"{rel_path}:{lineno}: [{rule_id}] {snippet}")

summary = (
    f"[scrub_oss_check] {'PASS' if not violations else 'FAIL'}: "
    f"{len(violations)} violation(s) across {scanned_files} files "
    f"({scanned_text_files} text, {scanned_binary_files} binary/artifact) in {root_dir}"
)
if violations:
    print(summary, file=sys.stderr)
    sys.exit(1)

print(summary)
sys.exit(0)
PY
