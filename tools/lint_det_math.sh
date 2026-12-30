#!/usr/bin/env bash
# CI Lint: Enforce 0 libm transcendental calls in engine/modules/{core,sim,physics,anim,audio,scene,ui,geo,vfx,platform,session,jit,continuum,consensus}.
# Strips C/C++ comments and string literals before scanning the full token stream (catching multiline calls).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGETS=(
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

python3 - "${TARGETS[@]}" <<'PY'
import os
import re
import sys

BASE_FUNCS = (
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'pow', 'exp', 'exp2', 'expm1', 'log', 'log2', 'log10', 'log1p',
    'cbrt', 'hypot', 'fmod', 'remainder', 'remquo', 'fma',
    'erf', 'erfc', 'tgamma', 'lgamma',
    'j0', 'j1', 'jn', 'y0', 'y1', 'yn',
)
ALL_FUNCS = []
for fn in BASE_FUNCS:
    ALL_FUNCS.append(fn)
    ALL_FUNCS.append(fn + 'f')
    ALL_FUNCS.append(fn + 'l')

# Full-file token-stream regex (catches multiline calls like `std::sin\n(x)` or `sin /* comment */ (x)`).
# Excludes member access (`.` / `->`) and scoped custom calls other than `std::` / global `::`.
FORBIDDEN = re.compile(
    r'(?<![.\w>])(?:(?:::)?std\s*::\s*|::\s*)?(?:' + '|'.join(ALL_FUNCS) + r')\b\s*\(',
    re.MULTILINE,
)

# Strips C/C++ comments, raw string literals, normal string literals, and char literals while preserving newlines.
TOKEN_RE = re.compile(
    r'//[^\n]*'
    r'|/\*[\s\S]*?\*/'
    r'|R"([^\s()\\]{0,16})\([\s\S]*?\)\1"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r'|\'(?:\\[\s\S]|[^\'\\])*\'',
    re.MULTILINE,
)


def strip_comments_and_strings(src: str) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        return '\n' * s.count('\n') if '\n' in s else ' '
    return TOKEN_RE.sub(repl, src)


if len(sys.argv) <= 1:
    print("[lint_det_math] FAIL: no target directories supplied.", file=sys.stderr)
    sys.exit(2)

violations = []
scanned_files = 0
missing_or_empty_targets = []

for target in sys.argv[1:]:
    if os.path.isfile(target):
        file_list = [target]
    elif os.path.isdir(target):
        file_list = []
        for dirpath, _, filenames in os.walk(target):
            for fn in sorted(filenames):
                if fn.endswith(('.h', '.hpp', '.c', '.cc', '.cpp')):
                    file_list.append(os.path.join(dirpath, fn))
    else:
        missing_or_empty_targets.append(f"{target} (missing path)")
        continue
    target_files = 0
    for path in file_list:
        target_files += 1
        scanned_files += 1
        with open(path, 'r', encoding='utf-8') as f:
            raw = f.read()
        raw_lines = raw.splitlines()
        cleaned = strip_comments_and_strings(raw)
        for m in FORBIDDEN.finditer(cleaned):
            # Reject member calls like `obj->sin(` or `obj.sin(` if preceded by `.` or `->` across whitespace.
            prefix = cleaned[max(0, m.start() - 8):m.start()].rstrip()
            if prefix.endswith('.') or prefix.endswith('->'):
                continue
            lineno = cleaned.count('\n', 0, m.start()) + 1
            src_line = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else ''
            tok = ' '.join(m.group(0).split())
            violations.append((path, lineno, tok, src_line))
    if target_files == 0:
        missing_or_empty_targets.append(f"{target} (0 C/C++ files)")

if missing_or_empty_targets or scanned_files == 0:
    print("[lint_det_math] FAIL: target directory guard tripped:", file=sys.stderr)
    for item in missing_or_empty_targets:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(2)

if violations:
    print(f"[lint_det_math] FAIL: {len(violations)} forbidden libm transcendental call(s) found across {scanned_files} files:", file=sys.stderr)
    for path, lineno, tok, src_line in violations:
        print(f"  {path}:{lineno}: {tok}  -->  {src_line}", file=sys.stderr)
    sys.exit(1)

print(f"[lint_det_math] PASS: 0 libm transcendental calls across {scanned_files} files in engine/modules/{{core,sim,physics,anim,audio,scene,ui,geo,vfx,platform,session,jit,continuum,consensus,verify/src}}.")
PY
