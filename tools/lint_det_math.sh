#!/usr/bin/env bash
# CI Lint: Enforce 0 libm transcendental calls across engine/modules/{core,sim,physics,anim,audio,scene,ui,geo,vfx,platform,session,jit,continuum,consensus,verify/src},
# 0 bare/std sqrt/cbrt/hypot calls across Zone-A modules (core,sim,anim,audio,continuum,consensus,jit,verify/src/verify,verify/src/cli),
# and (with --build-dir <dir>) 0 undefined libm symbols in Zone-A static archives via `nm -u`.
# Strips C/C++ comments and string literals before scanning the full token stream (catching multiline calls).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR=""

usage() {
  cat <<'USAGE'
Usage: lint_det_math.sh [--build-dir <dir>]
  --build-dir <dir>   Optional CMake build or SDK lib directory; runs `nm -u` across
                      Zone-A static archives (libae_{core,sim,anim,audio,continuum,consensus,jit}.a)
                      and fails closed if any forbidden libm symbol appears.
  -h, --help          Show this help message.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      [[ $# -ge 2 ]] || { echo "[lint_det_math] FAIL: --build-dir requires a directory argument." >&2; exit 2; }
      BUILD_DIR="$2"
      shift 2
      ;;
    --build-dir=*)
      BUILD_DIR="${1#--build-dir=}"
      [[ -n "$BUILD_DIR" ]] || { echo "[lint_det_math] FAIL: --build-dir requires a non-empty directory." >&2; exit 2; }
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[lint_det_math] FAIL: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TRANS_TARGETS=(
  "${ROOT_DIR}/engine/modules/core"
  "${ROOT_DIR}/engine/modules/sim"
  "${ROOT_DIR}/engine/modules/physics"
  "${ROOT_DIR}/engine/modules/anim"
  "${ROOT_DIR}/engine/modules/audio"
  "${ROOT_DIR}/engine/modules/scene"
  "${ROOT_DIR}/engine/modules/ui"
  "${ROOT_DIR}/engine/modules/geo"
  "${ROOT_DIR}/engine/modules/vfx"
  "${ROOT_DIR}/engine/modules/platform"
  "${ROOT_DIR}/engine/modules/session"
  "${ROOT_DIR}/engine/modules/jit"
  "${ROOT_DIR}/engine/modules/continuum"
  "${ROOT_DIR}/engine/modules/consensus"
  "${ROOT_DIR}/engine/modules/verify/src"
)

ZONE_A_SQRT_TARGETS=(
  "${ROOT_DIR}/engine/modules/core"
  "${ROOT_DIR}/engine/modules/sim"
  "${ROOT_DIR}/engine/modules/anim"
  "${ROOT_DIR}/engine/modules/audio"
  "${ROOT_DIR}/engine/modules/continuum"
  "${ROOT_DIR}/engine/modules/consensus"
  "${ROOT_DIR}/engine/modules/jit"
  "${ROOT_DIR}/engine/modules/verify/src/verify"
  "${ROOT_DIR}/engine/modules/verify/src/cli"
)

export _AE_LINT_BUILD_DIR="$BUILD_DIR"
export _AE_LINT_TRANS_TARGETS
_AE_LINT_TRANS_TARGETS="$(printf '%s\n' "${TRANS_TARGETS[@]}")"
export _AE_LINT_SQRT_TARGETS
_AE_LINT_SQRT_TARGETS="$(printf '%s\n' "${ZONE_A_SQRT_TARGETS[@]}")"

python3 - <<'PY'
import os
import re
import shutil
import subprocess
import sys

TRANS_BASE_FUNCS = (
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'pow', 'exp', 'exp2', 'expm1', 'log', 'log2', 'log10', 'log1p',
    'cbrt', 'hypot', 'fmod', 'remainder', 'remquo', 'fma',
    'erf', 'erfc', 'tgamma', 'lgamma',
    'j0', 'j1', 'jn', 'y0', 'y1', 'yn',
)
SQRT_BASE_FUNCS = ('sqrt', 'cbrt', 'hypot')

NM_BASE_FUNCS = (
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'pow', 'exp', 'exp2', 'expm1', 'log', 'log2', 'log10', 'log1p',
    'sqrt', 'cbrt', 'hypot',
    'fmod', 'remainder', 'remquo', 'fma',
    'erf', 'erfc', 'tgamma', 'lgamma',
    'j0', 'j1', 'jn', 'y0', 'y1', 'yn',
)

def expand_suffixes(base_funcs):
    out = []
    for fn in base_funcs:
        out.append(fn)
        out.append(fn + 'f')
        out.append(fn + 'l')
    return out

TRANS_FUNCS = expand_suffixes(TRANS_BASE_FUNCS)
SQRT_FUNCS = expand_suffixes(SQRT_BASE_FUNCS)

NM_FORBIDDEN_SYMS = set()
for fn in expand_suffixes(NM_BASE_FUNCS):
    NM_FORBIDDEN_SYMS.add(fn)
    NM_FORBIDDEN_SYMS.add('__ieee754_' + fn)
    NM_FORBIDDEN_SYMS.add('__' + fn + '_finite')

# Full-file token-stream regexes:
#  1) Call regex catches multiline calls like `std::sqrt\n(x)`, `sqrt /* comment */ (x)`,
#     and parenthesized callees like `(std::expm1)(x)` or `(::sqrt)(x)`.
#  2) Qualified reference regex catches non-call function-pointer / address references like
#     `float (*p)(float) = std::sqrt;` or `auto f = ::expm1;`.
# Both exclude identifiers ending in `_sqrt` (e.g. `det_sqrt`), member access (`.` / `->`),
# and scoped non-std calls (e.g. `Fixed32_32::sqrt`).
def make_call_regex(funcs):
    alt = '|'.join(funcs)
    # Match qualified (`std::fn`, `::std::fn`, global `::fn`) and unqualified (`fn`) calls,
    # including after single-colon ternary/label tokens (`x>0?x:std::sqrt(-x)`, `x>0?x:sqrt(-x)`)
    # and parenthesized callees (`(std::sqrt)(x)`), while excluding member access (`.` / `->` via
    # `is_member_access_prefix`), scoped non-std helpers (`Fixed32_32::sqrt`), and `_sqrt` suffixes.
    return re.compile(
        r'(?:'
        r'(?<![.\w])::\s*std\s*::\s*'
        r'|(?<![.\w])(?<!::)std\s*::\s*'
        r'|(?<![.\w])::\s*'
        r'|(?<![.\w])(?<!::)'
        r')(?:' + alt + r')\b(?:\s*\))*\s*\(',
        re.MULTILINE,
    )

def make_qualified_ref_regex(funcs):
    alt = '|'.join(funcs)
    return re.compile(
        r'(?:'
        r'(?<![.\w])::\s*std\s*::\s*'
        r'|(?<![.\w])(?<!::)std\s*::\s*'
        r'|(?<![.\w])::\s*'
        r')(?:' + alt + r')\b',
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
        # Count contiguous '-' immediately preceding '>'.
        # Odd count (`->`) is member access; 0 (`a>`) or even (`n-->`) is comparison `>`.
        j = i - 1
        dashes = 0
        while j >= 0 and src[j] == '-':
            dashes += 1
            j -= 1
        return (dashes % 2) == 1
    return False

FORBIDDEN_TRANS = make_call_regex(TRANS_FUNCS)
FORBIDDEN_TRANS_REF = make_qualified_ref_regex(TRANS_FUNCS)
FORBIDDEN_SQRT = make_call_regex(SQRT_FUNCS)
FORBIDDEN_SQRT_REF = make_qualified_ref_regex(SQRT_FUNCS)

# C/C++ keywords that may legally precede an unqualified function call expression.
CALL_PRECEDING_KEYWORDS = {
    'return', 'co_return', 'else', 'throw', 'case', 'delete', 'new',
    'co_await', 'co_yield', 'and', 'or', 'not', 'xor', 'bitor', 'bitand',
    'compl', 'not_eq', 'and_eq', 'or_eq', 'xor_eq',
}
PREV_IDENT_RE = re.compile(r'([A-Za-z_]\w*)\s*$')

# Strips C/C++ comments, raw string literals, normal string literals, and char literals while preserving newlines.
# Numeric literals (including C++14 digit separators such as `1'000.0` or `0xFF'AA`) are matched BEFORE char
# literals and returned verbatim so two digit separators on the same line never swallow code between them.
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

def collect_files(targets):
    missing_or_empty = []
    files = []
    for target in targets:
        if os.path.isfile(target):
            target_files = [target]
        elif os.path.isdir(target):
            target_files = []
            for dirpath, _, filenames in os.walk(target):
                for fn in sorted(filenames):
                    if fn.endswith(('.h', '.hpp', '.c', '.cc', '.cpp')):
                        target_files.append(os.path.join(dirpath, fn))
        else:
            missing_or_empty.append(f"{target} (missing path)")
            continue
        if not target_files:
            missing_or_empty.append(f"{target} (0 C/C++ files)")
        files.extend(target_files)
    return files, missing_or_empty

def scan_files(files, call_regex, ref_regex, label):
    violations = []
    for path in files:
        with open(path, 'r', encoding='utf-8') as f:
            raw = f.read()
        raw_lines = raw.splitlines()
        cleaned = strip_comments_and_strings(raw)
        seen_positions = set()
        for regex, is_ref in ((call_regex, False), (ref_regex, True)):
            for m in regex.finditer(cleaned):
                # Reject member calls like `obj->sqrt(` or `obj.sqrt(` across whitespace,
                # while keeping comparison operators like `a>std::sqrt(b)` and `n-->std::sin(x)`.
                if is_member_access_prefix(cleaned, m.start()):
                    continue
                tok = ' '.join(m.group(0).split())
                # Reject unqualified method/function declarations like `Fixed32_32 sqrt(Fixed32_32 v)`.
                if not is_ref and not (tok.startswith('std::') or tok.startswith('::')):
                    prev_m = PREV_IDENT_RE.search(cleaned[max(0, m.start() - 64):m.start()])
                    if prev_m and prev_m.group(1) not in CALL_PRECEDING_KEYWORDS:
                        continue
                lineno = cleaned.count('\n', 0, m.start()) + 1
                pos_key = (lineno, m.start())
                if pos_key in seen_positions:
                    continue
                seen_positions.add(pos_key)
                src_line = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else ''
                violations.append((label, path, lineno, tok, src_line))
    return violations

trans_targets = [p for p in os.environ.get('_AE_LINT_TRANS_TARGETS', '').splitlines() if p]
sqrt_targets = [p for p in os.environ.get('_AE_LINT_SQRT_TARGETS', '').splitlines() if p]
build_dir = os.environ.get('_AE_LINT_BUILD_DIR', '')

trans_files, trans_missing = collect_files(trans_targets)
sqrt_files, sqrt_missing = collect_files(sqrt_targets)

missing_all = trans_missing + sqrt_missing
if missing_all or not trans_files or not sqrt_files:
    print("[lint_det_math] FAIL: target directory guard tripped:", file=sys.stderr)
    for item in missing_all:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(2)

violations = []
violations.extend(scan_files(trans_files, FORBIDDEN_TRANS, FORBIDDEN_TRANS_REF, "libm-transcendental"))
violations.extend(scan_files(sqrt_files, FORBIDDEN_SQRT, FORBIDDEN_SQRT_REF, "libm-sqrt"))

if violations:
    print(
        f"[lint_det_math] FAIL: {len(violations)} forbidden libm call(s) found "
        f"(transcendental scan: {len(trans_files)} files, Zone-A sqrt scan: {len(sqrt_files)} files):",
        file=sys.stderr,
    )
    for label, path, lineno, tok, src_line in violations:
        print(f"  [{label}] {path}:{lineno}: {tok}  -->  {src_line}", file=sys.stderr)
    sys.exit(1)

nm_checked_archives = 0
if build_dir:
    if not os.path.isdir(build_dir):
        print(f"[lint_det_math] FAIL: --build-dir does not exist: {build_dir}", file=sys.stderr)
        sys.exit(2)
    nm_bin = shutil.which('nm') or shutil.which('llvm-nm')
    if not nm_bin:
        print("[lint_det_math] FAIL: nm / llvm-nm not found in PATH.", file=sys.stderr)
        sys.exit(2)

    expected_archives = (
        'libae_core.a',
        'libae_sim.a',
        'libae_anim.a',
        'libae_audio.a',
        'libae_continuum.a',
        'libae_consensus.a',
        'libae_jit.a',
    )
    found_archives = {}
    for dirpath, dirnames, filenames in os.walk(build_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in ('CMakeFiles', '_deps', '.git'))
        for fn in sorted(filenames):
            if fn in expected_archives and fn not in found_archives:
                found_archives[fn] = os.path.join(dirpath, fn)

    missing_archives = [name for name in expected_archives if name not in found_archives]
    if missing_archives:
        print(
            f"[lint_det_math] FAIL: missing Zone-A static archive(s) in {build_dir}: "
            + ', '.join(missing_archives),
            file=sys.stderr,
        )
        sys.exit(2)

    nm_targets = [(name, found_archives[name]) for name in expected_archives]
    # Also inspect verify archive and CLI object files (`reify_cli_obj.dir/**/*.o`) when built under build_dir.
    for dirpath, dirnames, filenames in os.walk(build_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in ('_deps', '.git'))
        path_parts = dirpath.split(os.sep)
        in_cli_obj_dir = 'reify_cli_obj.dir' in path_parts
        for fn in sorted(filenames):
            if fn == 'libae_verify.a' and 'CMakeFiles' not in path_parts:
                nm_targets.append((fn, os.path.join(dirpath, fn)))
            elif in_cli_obj_dir and fn.endswith(('.o', '.obj')):
                rel_obj = os.path.relpath(os.path.join(dirpath, fn), build_dir)
                nm_targets.append((f'reify_cli_obj/{rel_obj}', os.path.join(dirpath, fn)))

    nm_violations = []
    for name, archive_path in nm_targets:
        nm_checked_archives += 1
        proc = subprocess.run(
            [nm_bin, '-u', archive_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(
                f"[lint_det_math] FAIL: `{nm_bin} -u {archive_path}` failed (rc={proc.returncode}): {proc.stderr.strip()}",
                file=sys.stderr,
            )
            sys.exit(2)

        cur_obj = name
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.endswith(':'):
                cur_obj = line[:-1]
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[-2] in ('U', 'u', 'w', 'W'):
                sym = parts[-1]
            elif len(parts) == 1:
                sym = parts[0]
            else:
                continue
            # Strip glibc symbol version (e.g. sqrt@GLIBC_2.2.5) and optional macOS leading underscore.
            base = sym.split('@', 1)[0]
            if base.startswith('_') and not base.startswith('__'):
                base = base[1:]
            if base in NM_FORBIDDEN_SYMS:
                nm_violations.append((name, cur_obj, sym))

    if nm_violations:
        print(
            f"[lint_det_math] FAIL: {len(nm_violations)} forbidden undefined libm symbol(s) "
            f"in Zone-A static archives under {build_dir}:",
            file=sys.stderr,
        )
        for name, cur_obj, sym in nm_violations:
            print(f"  [nm -u] {name} ({cur_obj}): {sym}", file=sys.stderr)
        sys.exit(1)

if build_dir:
    print(
        f"[lint_det_math] PASS: 0 libm transcendental calls ({len(trans_files)} files), "
        f"0 Zone-A sqrt/cbrt/hypot calls ({len(sqrt_files)} files), "
        f"0 undefined libm symbols across {nm_checked_archives} Zone-A static archives in {build_dir}."
    )
else:
    print(
        f"[lint_det_math] PASS: 0 libm transcendental calls ({len(trans_files)} files) and "
        f"0 Zone-A sqrt/cbrt/hypot calls ({len(sqrt_files)} files)."
    )
PY
