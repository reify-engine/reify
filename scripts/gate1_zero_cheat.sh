#!/usr/bin/env bash
# Gate 1: Reify Zero-Cheat Static & Symbol Hygiene Gate
#
# Checks:
#   1. Zone-A `libm` Zero Check (static token-stream scan + optional `--build-dir` `nm -u` audit)
#   2. Zero Audit/Internal Jargon & Local Host Paths across `engine/`, `examples/`, `docs/`, `README*.md`
#   3. Public Header Isolation (`engine/include/**`, `engine/modules/*/include/**`)
#   4. Anti-Reward-Hacking:
#        4a. No mutable `static` container sidecars in `examples/**` or plugin sources
#        4b. No hardcoded demo scenario seeds in `engine/modules/**/{src,include}`
#
# Usage:
#   scripts/gate1_zero_cheat.sh [--repo-root <dir>] [--build-dir <dir>]
#
# Exits 0 iff 0 violations across all checks; exits 1 with exact `file:line` diagnostics otherwise.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-root)
      [[ $# -ge 2 ]] || { echo "[gate1_zero_cheat] ERROR: --repo-root requires a value" >&2; exit 2; }
      REPO_ROOT="$(cd "$2" && pwd)"
      shift 2
      ;;
    --build-dir)
      [[ $# -ge 2 ]] || { echo "[gate1_zero_cheat] ERROR: --build-dir requires a value" >&2; exit 2; }
      BUILD_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,18p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "[gate1_zero_cheat] ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

python3 - "${REPO_ROOT}" "${BUILD_DIR}" <<'PY'
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
build_dir_arg = sys.argv[2]

violations = {
    "1_zone_a_libm_static": [],
    "1_zone_a_libm_nm": [],
    "2_audit_jargon": [],
    "3_public_header_isolation": [],
    "4a_static_mutable_sidecars": [],
    "4b_core_demo_seeds": [],
}

# ---------------------------------------------------------------------------
# Common C/C++ comment & string stripper (preserves exact line numbers).
# Numeric literals (including C++14 digit separators such as `1'000.0`) are
# matched BEFORE char literals and kept verbatim so digit separators never
# swallow intervening expressions.
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(
    r'//[^\n]*'
    r'|/\*[\s\S]*?\*/'
    r'|R"([^\s()\\]{0,16})\([\s\S]*?\)\1"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r'|(?<![A-Za-z_])(?:'
        r'0[xX][0-9A-Fa-f](?:\'?[0-9A-Fa-f])*(?:\.[0-9A-Fa-f](?:\'?[0-9A-Fa-f])*)?(?:[pP][+-]?[0-9](?:\'?[0-9])*)?'
        r'|0[bB][01](?:\'?[01])*'
        r'|[0-9](?:\'?[0-9])*(?:\.[0-9]*(?:\'?[0-9])*)?(?:[eE][+-]?[0-9](?:\'?[0-9])*)?'
        r'|\.[0-9](?:\'?[0-9])*(?:[eE][+-]?[0-9](?:\'?[0-9])*)?'
    r')[A-Za-z0-9_]*'
    r'|\'(?:\\[\s\S]|[^\'\\\n])+\'',
    re.MULTILINE,
)

def strip_comments_and_strings(src: str) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        if not s.startswith(('//', '/*', 'R"', '"', "'")):
            return s
        return '\n' * s.count('\n') if '\n' in s else ' '
    return TOKEN_RE.sub(repl, src)

def rel(p: Path) -> str:
    try:
        return str(p.relative_to(repo_root))
    except ValueError:
        return str(p)

# ---------------------------------------------------------------------------
# 1. Zone-A `libm` Zero Check (static + optional `nm -u`)
# ---------------------------------------------------------------------------
BASE_LIBM_FUNCS = (
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'pow', 'exp', 'exp2', 'expm1', 'log', 'log2', 'log10', 'log1p',
    'cbrt', 'hypot', 'fmod', 'remainder', 'remquo', 'fma',
    'erf', 'erfc', 'tgamma', 'lgamma',
    'j0', 'j1', 'jn', 'y0', 'y1', 'yn',
)
ALL_LIBM_FUNCS = []
for fn in BASE_LIBM_FUNCS:
    ALL_LIBM_FUNCS.extend((fn, fn + 'f', fn + 'l'))
LIBM_FUNC_SET = set(ALL_LIBM_FUNCS)

FORBIDDEN_LIBM_CALL_RE = re.compile(
    r'(?:'
    r'(?<![.\w])::\s*std\s*::\s*'
    r'|(?<![.\w])(?<!::)std\s*::\s*'
    r'|(?<![.\w])::\s*'
    r'|(?<![.\w])(?<!::)'
    r')(?:' + '|'.join(ALL_LIBM_FUNCS) + r')\b(?:\s*\))*\s*\(',
    re.MULTILINE,
)
FORBIDDEN_LIBM_REF_RE = re.compile(
    r'(?:'
    r'(?<![.\w])::\s*std\s*::\s*'
    r'|(?<![.\w])(?<!::)std\s*::\s*'
    r'|(?<![.\w])::\s*'
    r')(?:' + '|'.join(ALL_LIBM_FUNCS) + r')\b',
    re.MULTILINE,
)

def is_member_access_prefix(src: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and src[i].isspace():
        i -= 1
    if i < 0:
        return False
    if src[i] == '.':
        return True
    if src[i] == '>':
        # Odd count of contiguous '-' before '>' (`->`) is member access;
        # 0 (`a>`) or even (`n-->`) is comparison operator `>`.
        j = i - 1
        dashes = 0
        while j >= 0 and src[j] == '-':
            dashes += 1
            j -= 1
        return (dashes % 2) == 1
    return False

ZONE_A_MODULES = [
    "core", "sim", "physics", "anim", "audio", "scene", "ui", "geo",
    "vfx", "platform", "session", "jit", "continuum", "consensus",
]
zone_a_src_roots = [repo_root / "engine" / "modules" / m for m in ZONE_A_MODULES]
zone_a_src_roots.append(repo_root / "engine" / "modules" / "verify" / "src")

static_libm_files = 0
for root in zone_a_src_roots:
    if not root.exists():
        continue
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if not fn.endswith(('.h', '.hpp', '.c', '.cc', '.cpp')):
                continue
            p = Path(dirpath) / fn
            static_libm_files += 1
            raw = p.read_text(encoding='utf-8', errors='replace')
            raw_lines = raw.splitlines()
            cleaned = strip_comments_and_strings(raw)
            seen_libm_pos = set()
            for rx in (FORBIDDEN_LIBM_CALL_RE, FORBIDDEN_LIBM_REF_RE):
                for m in rx.finditer(cleaned):
                    if is_member_access_prefix(cleaned, m.start()):
                        continue
                    lineno = cleaned.count('\n', 0, m.start()) + 1
                    pos_key = (lineno, m.start())
                    if pos_key in seen_libm_pos:
                        continue
                    seen_libm_pos.add(pos_key)
                    line_txt = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else ''
                    tok = ' '.join(m.group(0).split())
                    violations["1_zone_a_libm_static"].append(
                        f"{rel(p)}:{lineno}: forbidden Zone-A libm call `{tok}` -> {line_txt}"
                    )

# Optional `--build-dir` `nm -u` symbol inspection on Zone-A static archives
ZONE_A_ARCHIVES = {
    "libae_core.a",
    "libae_sim.a",
    "libae_physics.a",
    "libae_anim.a",
    "libae_audio.a",
    "libae_scene.a",
    "libae_ui.a",
    "libae_geo.a",
    "libae_vfx.a",
    "libae_session.a",
    "libae_jit.a",
    "libae_continuum.a",
    "libae_consensus.a",
    "libae_world.a",
    "libae_verify.a",
}

def normalize_nm_symbol(sym: str) -> str:
    # Strip ELF symbol version (`@GLIBC_2.2.5`, `@@GLIBC_2.29`)
    s = sym.split('@', 1)[0].strip()
    # Strip Mach-O leading underscore
    if s.startswith('_'):
        s = s[1:]
    # Strip glibc __<fn>_finite / __ieee754_<fn> wrappers
    m_fin = re.match(r'^__([a-z0-9]+)_finite$', s)
    if m_fin:
        return m_fin.group(1)
    m_ieee = re.match(r'^__ieee754_([a-z0-9]+)$', s)
    if m_ieee:
        return m_ieee.group(1)
    return s

nm_archives_checked = 0
if build_dir_arg:
    bdir = Path(build_dir_arg).resolve()
    if not bdir.is_dir():
        violations["1_zone_a_libm_nm"].append(
            f"{bdir}:0: --build-dir does not exist or is not a directory"
        )
    else:
        found_archives = []
        for dirpath, _, filenames in os.walk(bdir):
            dp = Path(dirpath)
            rel_dp = str(dp.relative_to(bdir))
            if "third_party" in rel_dp or "_deps" in rel_dp:
                continue
            in_cli_obj_dir = "reify_cli_obj.dir" in dp.parts
            for fn in sorted(filenames):
                if fn in ZONE_A_ARCHIVES:
                    found_archives.append(dp / fn)
                elif in_cli_obj_dir and fn.endswith((".o", ".obj")):
                    found_archives.append(dp / fn)
        if not found_archives:
            violations["1_zone_a_libm_nm"].append(
                f"{bdir}:0: no Zone-A static libraries ({', '.join(sorted(ZONE_A_ARCHIVES))}) found under --build-dir"
            )
        for ar in sorted(found_archives):
            nm_archives_checked += 1
            proc = subprocess.run(
                ["nm", "-u", str(ar)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                violations["1_zone_a_libm_nm"].append(
                    f"{ar}:0: `nm -u` failed (rc={proc.returncode}): {proc.stderr.strip()}"
                )
                continue
            cur_obj = ar.name
            for line in proc.stdout.splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.endswith(':'):
                    cur_obj = s[:-1]
                    continue
                parts = s.split()
                if not parts:
                    continue
                if parts[0] == 'U' and len(parts) >= 2:
                    raw_sym = parts[1]
                elif len(parts) == 1:
                    raw_sym = parts[0]
                else:
                    raw_sym = parts[-1]
                norm = normalize_nm_symbol(raw_sym)
                if norm in LIBM_FUNC_SET:
                    violations["1_zone_a_libm_nm"].append(
                        f"{ar}({cur_obj}):0: undefined Zone-A libm symbol `{raw_sym}` (normalized `{norm}`)"
                    )

# ---------------------------------------------------------------------------
# 2. Zero Audit / Internal Jargon & Host Paths (salted digests; zero embedded literals)
# ---------------------------------------------------------------------------
_JARGON_SALT = "reify-gate1-jargon-v1:"
# Salted SHA-256 digests of forbidden internal AI model/vendor tokens (case-normalized)
_FORBIDDEN_MODEL_DIGESTS = {
    "43eaa409851e98890529d6fbddea791a3a5f77c3c642f529b5bb9d1b9db1516c",
    "0dd9ba1f1317663263bb25549587f623b264ac817e866850412e8a025598815a",
    "f84544e1d1bf8372e87d96852ca62b7b936a86a47722d8627b91212d204fe5ef",
    "04cc94014cb8154ea6f5f6bcfd49e896c1bf7889670d3fe59c1a6986cca55118",
    "bb35e5469499db7475f19bcc2f60a644a098ec4c18c5012cf334fd2a2cfbb3aa",
    "5a11e00444defdf33eed0a12631a4c9076abca048ec53bee2332ba0fb5a365e2",
    "aaf860e726356ad024449871f943d719c1677b1584de50cc5b9699b17b26717c",
    "96da47641997023eef4e59f12803bbade24cd1d5cd5ad81f7c6623812ac20977",
    "0908f42fbb9d59c6e6ec9c36ceda249b67561ac0505647a83342a7a8df5f1225",
    "c1857df02a98c55a4287d793626a8a5087bcfe3d8d6c206f9dd548bcf654c317",
}
_FORBIDDEN_HANDLE_DIGEST = "e788e5de73b4513c8967e43d2d0e98389213b11ece50d578beafd52e565f315c"
_SIMD_HW_DIGEST = "04cc94014cb8154ea6f5f6bcfd49e896c1bf7889670d3fe59c1a6986cca55118"
_COLLISION_ALG_DIGEST = "c1857df02a98c55a4287d793626a8a5087bcfe3d8d6c206f9dd548bcf654c317"

JARGON_REGEX_RULES = [
    ("local_host_path", re.compile(r"/(?:" + "U" + "sers|" + "V" + "olumes|" + "h" + "ome" + r")/(?!<|\$)[\w.-]+")),
    ("U1..U13", re.compile(r'\b(?:U[1-9]|U1[0-3])\b')),
    ("fix-a/b", re.compile(r'\bfix-[ab]\b')),
]

# Legitimate technical patterns that must NOT false-positive:
# - ARM hardware SIMD (`ARM` + all-caps SIMD token, or `Simd...` identifier)
# - Unsigned integer width lists (`U8 / U16 / U32`, `U8/U16`, `U8, U16`)
BENIGN_ARM_SIMD_RE = re.compile(r'\b(?:ARM|AArch64|AVX2/|Simd)[A-Za-z0-9_/ -]{0,12}\b')
BENIGN_U8_TYPE_RE = re.compile(r'\bU8\s*[/,]\s*U16\b|\bU8\b(?=[^A-Za-z0-9_]*U16)')
WORD_RE = re.compile(r'\b[A-Za-z][A-Za-z0-9]*\b')

def _jargon_digest(tok: str) -> str:
    return hashlib.sha256((_JARGON_SALT + tok.lower()).encode("utf-8")).hexdigest()

TEXT_EXTS = {
    '.h', '.hpp', '.c', '.cc', '.cpp', '.mm', '.m', '.inl',
    '.md', '.txt', '.json', '.cmake', '.sh', '.py', '.glsl', '.metal', '.vert', '.frag', '.comp',
}

jargon_targets = []
for sub in ("engine", "examples", "docs"):
    p = repo_root / sub
    if p.exists():
        jargon_targets.append(p)
for readme in sorted(repo_root.glob("README*.md")):
    jargon_targets.append(readme)

jargon_files = 0
for target in jargon_targets:
    file_iter = [target] if target.is_file() else []
    if target.is_dir():
        for dirpath, dirnames, filenames in os.walk(target):
            dp = Path(dirpath)
            rel_dp = rel(dp)
            if rel_dp == "engine/third_party" or rel_dp.startswith("engine/third_party/"):
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if not (d == "build" or d.startswith("build-"))]
            for fn in sorted(filenames):
                fp = dp / fn
                if fp.suffix.lower() in TEXT_EXTS or fn == "CMakeLists.txt":
                    file_iter.append(fp)
    for fp in file_iter:
        jargon_files += 1
        raw = fp.read_text(encoding='utf-8', errors='replace')
        for lineno, line in enumerate(raw.splitlines(), start=1):
            for m in WORD_RE.finditer(line):
                tok = m.group(0)
                if len(tok) < 3:
                    continue
                d = _jargon_digest(tok)
                if d == _FORBIDDEN_HANDLE_DIGEST:
                    violations["2_audit_jargon"].append(
                        f"{rel(fp)}:{lineno}: forbidden private handle (redacted)"
                    )
                elif d in _FORBIDDEN_MODEL_DIGESTS:
                    # Allow hardware ARM SIMD all-caps or ARM-prefixed references
                    if d == _SIMD_HW_DIGEST:
                        if tok.isupper():
                            continue
                        ctx = line[max(0, m.start() - 10):min(len(line), m.end() + 10)]
                        if BENIGN_ARM_SIMD_RE.search(ctx):
                            continue
                    # Allow all-caps Optimal Reciprocal Collision Avoidance in spatial avoidance code
                    if d == _COLLISION_ALG_DIGEST and tok.isupper() and fp.name in ("spatial.hpp", "spatial.cpp"):
                        continue
                    violations["2_audit_jargon"].append(
                        f"{rel(fp)}:{lineno}: forbidden internal model/vendor token (redacted)"
                    )
            for label, rx in JARGON_REGEX_RULES:
                hits = []
                for m in rx.finditer(line):
                    if label == "U1..U13" and m.group(0) == "U8":
                        ctx = line[max(0, m.start() - 4):min(len(line), m.end() + 12)]
                        if BENIGN_U8_TYPE_RE.search(ctx):
                            continue
                    hits.append(m.group(0))
                if hits:
                    tok = hits[0] if len(hits) == 1 else f"{hits[0]} (x{len(hits)})"
                    violations["2_audit_jargon"].append(
                        f"{rel(fp)}:{lineno}: forbidden internal/audit jargon `{tok}` ({label}) -> {line.strip()}"
                    )

# ---------------------------------------------------------------------------
# 3. Public Header Isolation
# ---------------------------------------------------------------------------
FORBIDDEN_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"]([^">]+)[">]'
)
FORBIDDEN_INCLUDE_PATTERNS = (
    re.compile(r'(^|/)shaderc/'),
    re.compile(r'(^|/)\.\./src/'),
    re.compile(r'(^|/)src/'),
    re.compile(r'(^|/)tests/'),
    re.compile(r'(^|/)test_[^/]+\.h(?:pp)?$'),
    re.compile(r'_test\.h(?:pp)?$'),
    re.compile(r'(^|/)Jolt/'),
    re.compile(r'(^|/)SDL3/'),
    re.compile(r'(^|/)miniaudio\.h$'),
)

pub_header_roots = []
if (repo_root / "engine" / "include").is_dir():
    pub_header_roots.append(repo_root / "engine" / "include")
modules_dir = repo_root / "engine" / "modules"
if modules_dir.is_dir():
    for mod in sorted(modules_dir.iterdir()):
        inc = mod / "include"
        if inc.is_dir():
            pub_header_roots.append(inc)

pub_headers_scanned = 0
for inc_root in pub_header_roots:
    for dirpath, _, filenames in os.walk(inc_root):
        for fn in sorted(filenames):
            if not fn.endswith(('.h', '.hpp', '.inl')):
                continue
            fp = Path(dirpath) / fn
            pub_headers_scanned += 1
            raw = fp.read_text(encoding='utf-8', errors='replace')
            for lineno, line in enumerate(raw.splitlines(), start=1):
                m = FORBIDDEN_INCLUDE_RE.match(line)
                if not m:
                    continue
                inc_target = m.group(1)
                for pat in FORBIDDEN_INCLUDE_PATTERNS:
                    if pat.search(inc_target):
                        violations["3_public_header_isolation"].append(
                            f"{rel(fp)}:{lineno}: public header includes private/uninstalled `{inc_target}` -> {line.strip()}"
                        )
                        break

# ---------------------------------------------------------------------------
# 4a. Anti-Reward-Hacking: No Static Mutable Container Sidecars
# ---------------------------------------------------------------------------
STATIC_CONTAINER_RE = re.compile(
    r'\bstatic\s+(?:thread_local\s+)?(?:(?:const|constexpr)\s+)?'
    r'(?:std\s*::\s*)?(unordered_map|map|vector|deque|list|set|unordered_set|multimap|multiset)\b',
    re.MULTILINE,
)

def is_function_declaration_after_type(cleaned: str, type_end: int) -> bool:
    n = len(cleaned)
    i = type_end
    while i < n and cleaned[i].isspace():
        i += 1
    if i < n and cleaned[i] == '<':
        depth = 0
        while i < n:
            ch = cleaned[i]
            if ch == '<':
                depth += 1
            elif ch == '>':
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
    while i < n and cleaned[i].isspace():
        i += 1
    if cleaned[i:i+5] == 'const' and (i + 5 == n or not (cleaned[i+5].isalnum() or cleaned[i+5] == '_')):
        return False
    m_id = re.match(r'[A-Za-z_][A-Za-z0-9_]*', cleaned[i:])
    if not m_id:
        return False
    i += m_id.end()
    while i < n and cleaned[i].isspace():
        i += 1
    if i >= n or cleaned[i] != '(':
        return False
    depth = 0
    j = i
    while j < n:
        ch = cleaned[j]
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                j += 1
                break
        j += 1
    while j < n and cleaned[j].isspace():
        j += 1
    if j < n and cleaned[j] == '{':
        return True
    rest = cleaned[j:j+16]
    if rest.startswith(('noexcept', '->', 'override', 'final')):
        return True
    params = cleaned[i+1:j-1].strip()
    if not params or params == 'void':
        return True
    if re.search(r'\b(const|void|int|uint\d+_t|int\d+_t|size_t|float|double|bool|char|std::|ae::|struct)\b', params):
        return True
    return False

sidecar_scan_roots = []
if (repo_root / "examples").is_dir():
    sidecar_scan_roots.append(repo_root / "examples")
if (repo_root / "games").is_dir():
    sidecar_scan_roots.append(repo_root / "games")

sidecar_files_scanned = 0
for sroot in sidecar_scan_roots:
    is_examples = (sroot == repo_root / "examples")
    for dirpath, dirnames, filenames in os.walk(sroot):
        dirnames[:] = [d for d in dirnames if not (d == "build" or d.startswith("build-"))]
        for fn in sorted(filenames):
            if not fn.endswith(('.c', '.cc', '.cpp', '.h', '.hpp')):
                continue
            fp = Path(dirpath) / fn
            raw = fp.read_text(encoding='utf-8', errors='replace')
            if not is_examples and ("ae_game_v3_entry" not in raw and "abi_v3.h" not in raw):
                continue
            sidecar_files_scanned += 1
            raw_lines = raw.splitlines()
            cleaned = strip_comments_and_strings(raw)
            for m in STATIC_CONTAINER_RE.finditer(cleaned):
                matched_txt = m.group(0)
                if re.search(r'\b(const|constexpr)\b', matched_txt):
                    continue
                if is_function_declaration_after_type(cleaned, m.end()):
                    continue
                tail = cleaned[m.end():m.end()+80]
                if re.match(r'\s*<[^>]*>\s*\bconst\b', tail):
                    continue
                lineno = cleaned.count('\n', 0, m.start()) + 1
                line_txt = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else ''
                violations["4a_static_mutable_sidecars"].append(
                    f"{rel(fp)}:{lineno}: forbidden mutable static container sidecar `{matched_txt}` -> {line_txt}"
                )

# ---------------------------------------------------------------------------
# 4b. Anti-Reward-Hacking: No Core Demo Scenario Seeds in `engine/modules/**`
# ---------------------------------------------------------------------------
CORE_DEMO_SEED_RE = re.compile(
    r'\b(seed_five_stage_chain|seed_demo_[A-Za-z0-9_]+|build_demo_scenario|hardcoded_demo_[A-Za-z0-9_]+)\b'
)

core_seed_files_scanned = 0
if modules_dir.is_dir():
    for mod in sorted(modules_dir.iterdir()):
        for sub in ("src", "include"):
            sub_dir = mod / sub
            if not sub_dir.is_dir():
                continue
            for dirpath, _, filenames in os.walk(sub_dir):
                for fn in sorted(filenames):
                    if not fn.endswith(('.h', '.hpp', '.c', '.cc', '.cpp', '.inl')):
                        continue
                    fp = Path(dirpath) / fn
                    core_seed_files_scanned += 1
                    raw = fp.read_text(encoding='utf-8', errors='replace')
                    for lineno, line in enumerate(raw.splitlines(), start=1):
                        for m in CORE_DEMO_SEED_RE.finditer(line):
                            violations["4b_core_demo_seeds"].append(
                                f"{rel(fp)}:{lineno}: forbidden core demo scenario seed `{m.group(0)}` -> {line.strip()}"
                            )

# ---------------------------------------------------------------------------
# Report Summary
# ---------------------------------------------------------------------------
total_violations = sum(len(v) for v in violations.values())

print(f"[gate1_zero_cheat] Repo: {repo_root}")
print(f"[gate1_zero_cheat] Scanned: zoneA_static={static_libm_files} files, "
      f"zoneA_nm={nm_archives_checked} archives, jargon={jargon_files} files, "
      f"public_headers={pub_headers_scanned} files, sidecars={sidecar_files_scanned} files, "
      f"core_seeds={core_seed_files_scanned} files")

for key, items in violations.items():
    status = "PASS" if not items else f"FAIL ({len(items)})"
    print(f"  [{status}] {key}")
    for item in items:
        print(f"    {item}", file=sys.stderr)

if total_violations > 0:
    print(f"[gate1_zero_cheat] FAIL: {total_violations} total violation(s) detected.", file=sys.stderr)
    sys.exit(1)

print("[gate1_zero_cheat] PASS: 0 violations across all Gate 1 Zero-Cheat checks.")
sys.exit(0)
PY
