#!/usr/bin/env bash
# Reify Twin Mutant Harness Runner (`scripts/run_twin_mutants.sh`)
#
# Enforces 3-way validation on every verifier/CLI mutant in `tests/mutants/registry.json`:
#   1. Hostile mutant MUST exit with exact `rc == 1` (exit 0, exit 2 crash/usage error, or signal FAILS).
#   2. Hostile mutant stdout/stderr MUST contain the declared `expected_error_code` (substituting `/usr/bin/false` FAILS).
#   3. Clean twin MUST exit with exact `rc == 0` (and contain `expected_clean_marker` when specified).
#
# Usage:
#   scripts/run_twin_mutants.sh --reify-bin <path/to/reify> [--registry <tests/mutants/registry.json>] [--out <report.json>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REIFY_BIN=""
REGISTRY="${REPO_ROOT}/tests/mutants/registry.json"
OUT_JSON=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reify-bin)
      [[ $# -ge 2 ]] || { echo "[run_twin_mutants] ERROR: --reify-bin requires a path" >&2; exit 2; }
      REIFY_BIN="$2"; shift 2 ;;
    --registry)
      [[ $# -ge 2 ]] || { echo "[run_twin_mutants] ERROR: --registry requires a path" >&2; exit 2; }
      REGISTRY="$2"; shift 2 ;;
    --out)
      [[ $# -ge 2 ]] || { echo "[run_twin_mutants] ERROR: --out requires a path" >&2; exit 2; }
      OUT_JSON="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "${BASH_SOURCE[0]}"
      exit 0 ;;
    *)
      echo "[run_twin_mutants] ERROR: unknown argument: $1" >&2
      exit 2 ;;
  esac
done

if [[ -z "$REIFY_BIN" ]]; then
  echo "[run_twin_mutants] ERROR: --reify-bin <path> is required" >&2
  exit 2
fi
if [[ ! -x "$REIFY_BIN" ]]; then
  echo "[run_twin_mutants] ERROR: --reify-bin is not executable: $REIFY_BIN" >&2
  exit 2
fi
if [[ ! -f "$REGISTRY" ]]; then
  echo "[run_twin_mutants] ERROR: registry not found: $REGISTRY" >&2
  exit 2
fi

python3 - "$REIFY_BIN" "$REGISTRY" "$OUT_JSON" <<'PY'
import json
import subprocess
import sys
import tempfile
from pathlib import Path

reify_bin = sys.argv[1]
registry_path = Path(sys.argv[2]).resolve()
out_json_path = sys.argv[3]

reg = json.loads(registry_path.read_text(encoding="utf-8"))
mutants = reg.get("mutants", [])
if not isinstance(mutants, list) or not mutants:
    print("[run_twin_mutants] ERROR: registry contains zero mutants", file=sys.stderr)
    sys.exit(2)

results = []
passed = 0
failed = 0

with tempfile.TemporaryDirectory(prefix="reify-twin-mutants-") as tmp_root:
    root = Path(tmp_root)
    for entry in mutants:
        mid = str(entry["id"])
        exp_code = str(entry["expected_error_code"])
        clean_marker = str(entry.get("expected_clean_marker", ""))
        workdir = root / mid
        workdir.mkdir(parents=True, exist_ok=True)

        for fname, content in entry.get("files", {}).items():
            fpath = workdir / fname
            fpath.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, (dict, list)):
                fpath.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
            else:
                fpath.write_text(str(content), encoding="utf-8")

        def expand_args(raw_args):
            return [str(a).replace("{WORKDIR}", str(workdir)) for a in raw_args]

        hostile_cmd = [reify_bin, *expand_args(entry["hostile_args"])]
        clean_cmd = [reify_bin, *expand_args(entry["clean_args"])]

        p_hostile = subprocess.run(hostile_cmd, capture_output=True, text=True, timeout=60, check=False)
        hostile_combined = (p_hostile.stdout or "") + "\n" + (p_hostile.stderr or "")

        p_clean = subprocess.run(clean_cmd, capture_output=True, text=True, timeout=60, check=False)
        clean_combined = (p_clean.stdout or "") + "\n" + (p_clean.stderr or "")

        reasons = []
        # Rule 1: Hostile mutant MUST exit strictly rc == 1
        if p_hostile.returncode != 1:
            reasons.append(f"rule1_hostile_rc: expected 1, got {p_hostile.returncode}")
        # Rule 2: Hostile stdout/stderr MUST contain expected_error_code
        if not exp_code or exp_code not in hostile_combined:
            reasons.append(f"rule2_error_code: missing '{exp_code}' in hostile output")
        # Rule 3: Clean twin MUST exit strictly rc == 0 (and match optional marker)
        if p_clean.returncode != 0:
            reasons.append(f"rule3_clean_rc: expected 0, got {p_clean.returncode}")
        if clean_marker and clean_marker not in clean_combined:
            reasons.append(f"rule3_clean_marker: missing '{clean_marker}' in clean output")

        ok = len(reasons) == 0
        if ok:
            passed += 1
            print(f"  [PASS] {mid}: hostile_rc={p_hostile.returncode} ({exp_code}), clean_rc={p_clean.returncode}")
        else:
            failed += 1
            print(f"  [FAIL] {mid}: {'; '.join(reasons)}", file=sys.stderr)

        results.append({
            "id": mid,
            "ok": ok,
            "hostile_rc": p_hostile.returncode,
            "expected_error_code": exp_code,
            "error_code_matched": bool(exp_code and exp_code in hostile_combined),
            "clean_rc": p_clean.returncode,
            "clean_marker_matched": (not clean_marker) or (clean_marker in clean_combined),
            "failures": reasons,
        })

report = {
    "protocol": "reify.twin_mutants_report/1",
    "reify_bin": reify_bin,
    "registry": str(registry_path),
    "total": len(results),
    "passed": passed,
    "failed": failed,
    "ok": failed == 0,
    "results": results,
}

if out_json_path:
    Path(out_json_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

if failed > 0:
    print(f"[run_twin_mutants] FAIL: {passed}/{len(results)} passed, {failed} failed.", file=sys.stderr)
    sys.exit(1)

print(f"[run_twin_mutants] PASS: {passed}/{len(results)} twin mutants verified (3-way contract).")
sys.exit(0)
PY
