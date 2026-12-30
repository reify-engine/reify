#!/usr/bin/env bash
# Gate 2: Reify Cleanroom Tarball Blackbox Smoke Verifier (macOS ARM64 & Linux x86_64)
#
# Usage:
#   scripts/gate2_cleanroom_smoke.sh \
#     --tarball <path-to-sdk.tar.gz> \
#     [--expected-sha <40-hex-or-prefix>] \
#     [--expected-version <semver>] \
#     [--mcp-dir <adapters/mcp>] \
#     [--with-metal-window]
#
# Extracts the packaged SDK tarball into an isolated /tmp directory with repo env vars
# cleared and HOME sandboxed, runs legal/universality/version/binary hygiene checks,
# executes the relative-path cleanroom workflow (`new-game -> build -> run/save/resume ->
# fuzz -> gate`), plus optional MCP & macOS Metal window/inspect smoke checks.
#
# Exits 0 iff ALL checks pass; exits 1 with exact diagnostics otherwise.

set -euo pipefail

TARBALL=""
EXPECTED_SHA=""
EXPECTED_VERSION=""
MCP_DIR=""
WITH_METAL_WINDOW=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tarball)
      [[ $# -ge 2 ]] || { echo "[gate2_cleanroom] ERROR: --tarball requires a value" >&2; exit 2; }
      TARBALL="$2"
      shift 2
      ;;
    --expected-sha)
      [[ $# -ge 2 ]] || { echo "[gate2_cleanroom] ERROR: --expected-sha requires a value" >&2; exit 2; }
      EXPECTED_SHA="$2"
      shift 2
      ;;
    --expected-version)
      [[ $# -ge 2 ]] || { echo "[gate2_cleanroom] ERROR: --expected-version requires a value" >&2; exit 2; }
      EXPECTED_VERSION="$2"
      shift 2
      ;;
    --mcp-dir)
      [[ $# -ge 2 ]] || { echo "[gate2_cleanroom] ERROR: --mcp-dir requires a value" >&2; exit 2; }
      MCP_DIR="$(cd "$2" && pwd)"
      shift 2
      ;;
    --with-metal-window)
      WITH_METAL_WINDOW=1
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "[gate2_cleanroom] ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${TARBALL}" ]]; then
  echo "[gate2_cleanroom] ERROR: --tarball <path-to-sdk.tar.gz> is required" >&2
  exit 2
fi
if [[ ! -f "${TARBALL}" ]]; then
  echo "[gate2_cleanroom] ERROR: tarball not found: ${TARBALL}" >&2
  exit 2
fi
TARBALL_ABS="$(cd "$(dirname "${TARBALL}")" && pwd)/$(basename "${TARBALL}")"

# Isolate cleanroom environment
TMP_CLEAN="$(mktemp -d /tmp/reify-gate2-XXXXXX)"
trap 'rm -rf "${TMP_CLEAN}"' EXIT

mkdir -p "${TMP_CLEAN}/extract" "${TMP_CLEAN}/home" "${TMP_CLEAN}/work"

# Clear any ambient repo / SDK environment variables
unset REIFY_ENGINE_ROOT REIFY_SDK_PREFIX REIFY_SHADER_SPV_DIR AE_REPO_ROOT \
      CMAKE_PREFIX_PATH LD_LIBRARY_PATH DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH || true
export HOME="${TMP_CLEAN}/home"

# Extract tarball
tar -xzf "${TARBALL_ABS}" -C "${TMP_CLEAN}/extract"

# Locate SDK root (supports flat archive or single wrapper top-level directory)
SDK_ROOT=""
if [[ -x "${TMP_CLEAN}/extract/bin/reify" ]]; then
  SDK_ROOT="${TMP_CLEAN}/extract"
else
  for cand in "${TMP_CLEAN}/extract"/*; do
    if [[ -d "${cand}" && -x "${cand}/bin/reify" ]]; then
      SDK_ROOT="${cand}"
      break
    fi
  done
fi

if [[ -z "${SDK_ROOT}" ]]; then
  echo "[gate2_cleanroom] FAIL: extracted tarball does not contain bin/reify" >&2
  exit 1
fi

REIFY_BIN="${SDK_ROOT}/bin/reify"
UNAME_S="$(uname -s)"
if [[ "${UNAME_S}" == "Darwin" ]]; then
  LIB_EXT="dylib"
else
  LIB_EXT="so"
fi

# Preserve standard system tools while prioritizing extracted SDK bin/
export PATH="${SDK_ROOT}/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"

FAILURES=0
fail() {
  echo "  [FAIL] $1" >&2
  FAILURES=$((FAILURES + 1))
}
pass() {
  echo "  [PASS] $1"
}

echo "[gate2_cleanroom] Tarball : ${TARBALL_ABS}"
echo "[gate2_cleanroom] CleanDir: ${TMP_CLEAN}"
echo "[gate2_cleanroom] SDKRoot : ${SDK_ROOT}"
echo "[gate2_cleanroom] HostOS  : ${UNAME_S} (plugin ext: .${LIB_EXT})"

# ---------------------------------------------------------------------------
# 1. Legal Notice Files (all 4 must exist and be > 100 bytes)
# ---------------------------------------------------------------------------
LEGAL_OK=1
for lf in LICENSE-APACHE LICENSE-MIT COPYRIGHT THIRD_PARTY_NOTICES.md; do
  lpath="${SDK_ROOT}/${lf}"
  if [[ ! -f "${lpath}" ]]; then
    fail "legal.${lf}: missing from extracted SDK root"
    LEGAL_OK=0
  else
    lsize="$(wc -c < "${lpath}" | tr -d '[:space:]')"
    if [[ "${lsize}" -le 100 ]]; then
      fail "legal.${lf}: file too small (${lsize} bytes <= 100)"
      LEGAL_OK=0
    fi
  fi
done
if [[ "${LEGAL_OK}" -eq 1 ]]; then
  pass "1.legal_notices: LICENSE-APACHE, LICENSE-MIT, COPYRIGHT, THIRD_PARTY_NOTICES.md all present (>100B)"
fi

# ---------------------------------------------------------------------------
# 2. SDK Universality Principle (0 bundled fonts; 0 legacy/genre headers)
# ---------------------------------------------------------------------------
FONT_HITS="$(find "${SDK_ROOT}" -type f \( -iname '*.ttf' -o -iname '*.otf' \) | sort || true)"
if [[ -n "${FONT_HITS}" ]]; then
  fail "2a.universality_fonts: forbidden bundled font file(s) found in SDK:
${FONT_HITS}"
else
  pass "2a.universality_fonts: 0 bundled *.ttf/*.otf font files in SDK"
fi

FORBIDDEN_HDRS="$(find "${SDK_ROOT}" -type f \( \
  -name 'combat_feel.hpp' -o \
  -name 'legacy_rules_abi.h' -o \
  -name 'rules_v2_adapter.hpp' \
\) | sort || true)"
if [[ -n "${FORBIDDEN_HDRS}" ]]; then
  fail "2b.universality_headers: forbidden legacy/genre header(s) found in SDK:
${FORBIDDEN_HDRS}"
else
  pass "2b.universality_headers: 0 forbidden legacy/genre headers (combat_feel.hpp, legacy_rules_abi.h, rules_v2_adapter.hpp)"
fi

# ---------------------------------------------------------------------------
# 3. REIFY_SDK_VERSION.json Check
# ---------------------------------------------------------------------------
SDK_VERSION=""
VER_JSON="${SDK_ROOT}/REIFY_SDK_VERSION.json"
if [[ ! -f "${VER_JSON}" ]]; then
  fail "3.version_json: missing REIFY_SDK_VERSION.json"
else
  if VER_OUT="$(python3 - "${VER_JSON}" "${EXPECTED_SHA}" "${EXPECTED_VERSION}" <<'PY'
import json, sys
ver_path, exp_sha, exp_ver = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.loads(open(ver_path, encoding="utf-8").read())
ver = str(data.get("version", ""))
sha_short = str(data.get("git_commit", ""))
sha_full = str(data.get("git_commit_full", ""))
errs = []
if not ver:
    errs.append("missing 'version'")
if not sha_short and not sha_full:
    errs.append("missing 'git_commit'/'git_commit_full'")
if exp_ver and ver != exp_ver:
    errs.append(f"version mismatch: got '{ver}', expected '{exp_ver}'")
if exp_sha:
    matched = (sha_full == exp_sha) or (sha_short == exp_sha) or (sha_full.startswith(exp_sha)) or (exp_sha.startswith(sha_short) and len(sha_short) >= 7)
    if not matched:
        errs.append(f"git_commit mismatch: got ({sha_short}, {sha_full}), expected '{exp_sha}'")
if errs:
    print("; ".join(errs), file=sys.stderr)
    sys.exit(1)
print(ver)
PY
  )"; then
    SDK_VERSION="${VER_OUT}"
    pass "3.version_json: REIFY_SDK_VERSION.json valid (version=${SDK_VERSION})"
  else
    fail "3.version_json: REIFY_SDK_VERSION.json validation failed"
  fi
fi

# ---------------------------------------------------------------------------
# 4. Binary & Static Library Substring Hygiene Scan (generic path regex + salted digests)
# ---------------------------------------------------------------------------
if python3 - "${SDK_ROOT}" <<'PY'
import hashlib, os, re, sys
from pathlib import Path

sdk = Path(sys.argv[1])
host_path_re = re.compile(
    b"/" + b"(?:U" + b"sers|V" + b"olumes|h" + b"ome)/[A-Za-z0-9._-]+"
)
_SALT = "reify-gate1-jargon-v1:"
_FORBIDDEN_HANDLE_DIGEST = "e788e5de73b4513c8967e43d2d0e98389213b11ece50d578beafd52e565f315c"
ascii_tok_re = re.compile(rb"[A-Za-z][A-Za-z0-9]{4,24}")

targets = []
bin_dir = sdk / "bin"
if bin_dir.is_dir():
    for p in sorted(bin_dir.iterdir()):
        if p.is_file():
            targets.append(p)
lib_dir = sdk / "lib"
if lib_dir.is_dir():
    for dirpath, _, filenames in os.walk(lib_dir):
        for fn in sorted(filenames):
            if fn.endswith((".a", ".so", ".dylib")):
                targets.append(Path(dirpath) / fn)

if not targets:
    print("No bin/* or lib/*.a artifacts found to scan", file=sys.stderr)
    sys.exit(1)

hits = []
for p in targets:
    blob = p.read_bytes()
    m = host_path_re.search(blob)
    if m:
        hits.append(f"{p.relative_to(sdk)}: contains forbidden host path at byte offset {m.start()}")
    for tm in ascii_tok_re.finditer(blob):
        tok = tm.group(0).decode("ascii", errors="ignore").lower()
        if hashlib.sha256((_SALT + tok).encode("utf-8")).hexdigest() == _FORBIDDEN_HANDLE_DIGEST:
            hits.append(f"{p.relative_to(sdk)}: contains forbidden private handle at byte offset {tm.start()}")
            break

if hits:
    for h in hits:
        print(f"    {h}", file=sys.stderr)
    sys.exit(1)
PY
then
  pass "4.binary_hygiene: 0 forbidden host paths/identities in bin/* and lib/*.a"
else
  fail "4.binary_hygiene: forbidden host paths/identities leaked into bin/* or lib/*.a"
fi

# ---------------------------------------------------------------------------
# 5. Cleanroom Relative-Path Workflow inside $TMP_CLEAN/work
# ---------------------------------------------------------------------------
cd "${TMP_CLEAN}/work"

# 5a. reify new-game
if "${REIFY_BIN}" new-game --out ./clean_game --name clean_game > "${TMP_CLEAN}/new_game.log" 2>&1; then
  pass "5a.new_game: reify new-game --out ./clean_game --name clean_game succeeded"
else
  fail "5a.new_game: reify new-game failed: $(tail -n 10 "${TMP_CLEAN}/new_game.log")"
fi

# 5b. Check scaffolded CMakeLists.txt version hygiene
if [[ -f ./clean_game/CMakeLists.txt ]]; then
  if [[ "${SDK_VERSION}" == 0.3.* || "${EXPECTED_VERSION}" == 0.3.* ]] && grep -q "Reify v1\.0" ./clean_game/CMakeLists.txt; then
    fail "5b.scaffold_version: ./clean_game/CMakeLists.txt hardcodes stale 'Reify v1.0' for SDK version ${SDK_VERSION:-${EXPECTED_VERSION}}"
  else
    pass "5b.scaffold_version: ./clean_game/CMakeLists.txt has no stale 'Reify v1.0' header"
  fi
else
  fail "5b.scaffold_version: ./clean_game/CMakeLists.txt not created"
fi

# 5c. reify build
if "${REIFY_BIN}" build --project ./clean_game > "${TMP_CLEAN}/build.log" 2>&1; then
  pass "5c.build: reify build --project ./clean_game succeeded"
else
  fail "5c.build: reify build failed: $(tail -n 20 "${TMP_CLEAN}/build.log")"
fi

PLUGIN_REL="./clean_game/build/bin/libclean_game.${LIB_EXT}"
if [[ ! -f "${PLUGIN_REL}" ]]; then
  fail "5c.plugin_output: expected built plugin ${PLUGIN_REL} not found"
else
  # 5d. Run + Save + Resume using relative paths
  RUN_HELP="$("${REIFY_BIN}" --help 2>&1 || true)"
  if echo "${RUN_HELP}" | grep -E 'reify run.*--save-out' >/dev/null 2>&1; then
    if "${REIFY_BIN}" run --game "${PLUGIN_REL}" --ticks 30 --save-out ./clean_game/s1.bin > "${TMP_CLEAN}/run1.log" 2>&1 \
       && [[ -s ./clean_game/s1.bin ]]; then
      pass "5d.run_save: reify run --save-out ./clean_game/s1.bin succeeded"
    else
      fail "5d.run_save: reify run --save-out failed: $(tail -n 10 "${TMP_CLEAN}/run1.log")"
    fi
    if "${REIFY_BIN}" run --game "${PLUGIN_REL}" --resume-save ./clean_game/s1.bin --ticks 30 --save-out ./clean_game/s2.bin > "${TMP_CLEAN}/run2.log" 2>&1 \
       && [[ -s ./clean_game/s2.bin ]]; then
      pass "5d.run_resume: reify run --resume-save ./clean_game/s1.bin --save-out ./clean_game/s2.bin succeeded"
    else
      fail "5d.run_resume: reify run --resume-save failed: $(tail -n 10 "${TMP_CLEAN}/run2.log")"
    fi
  else
    if "${REIFY_BIN}" run --game "${PLUGIN_REL}" --mode bot --ticks 30 --record ./clean_game/bot.aei3 --out ./clean_game/run_bot > "${TMP_CLEAN}/run_bot.log" 2>&1 \
       && "${REIFY_BIN}" run --game "${PLUGIN_REL}" --mode replay --input ./clean_game/bot.aei3 --out ./clean_game/run_replay > "${TMP_CLEAN}/run_replay.log" 2>&1; then
      pass "5d.run_bot_replay: reify run --mode bot & --mode replay (relative paths) succeeded"
    else
      fail "5d.run_bot_replay: reify run failed: $(tail -n 10 "${TMP_CLEAN}/run_bot.log" "${TMP_CLEAN}/run_replay.log" 2>/dev/null)"
    fi

    if "${REIFY_BIN}" play --game "${PLUGIN_REL}" --headless-window --audio-backend headless --no-gpu --ticks 30 --save-out ./clean_game/s1.bin --record ./clean_game/play1.aei3 > "${TMP_CLEAN}/play1.log" 2>&1 \
       && [[ -s ./clean_game/s1.bin ]]; then
      pass "5d.play_save: reify play --headless-window --audio-backend headless --no-gpu --save-out ./clean_game/s1.bin succeeded"
    else
      fail "5d.play_save: reify play --save-out failed: $(tail -n 10 "${TMP_CLEAN}/play1.log")"
    fi

    if "${REIFY_BIN}" play --game "${PLUGIN_REL}" --headless-window --audio-backend headless --no-gpu --resume-save ./clean_game/s1.bin --ticks 30 --save-out ./clean_game/s2.bin > "${TMP_CLEAN}/play2.log" 2>&1 \
       && [[ -s ./clean_game/s2.bin ]]; then
      pass "5d.play_resume: reify play --resume-save ./clean_game/s1.bin --save-out ./clean_game/s2.bin succeeded"
    else
      fail "5d.play_resume: reify play --resume-save failed: $(tail -n 10 "${TMP_CLEAN}/play2.log")"
    fi
  fi

  # 5e. Fuzz (8 runs x 60 ticks = 480 ticks)
  if "${REIFY_BIN}" fuzz --game "${PLUGIN_REL}" --ticks 480 --max-ticks-per-run 60 --threads 2 --out ./clean_game/fuzz_out > "${TMP_CLEAN}/fuzz.log" 2>&1; then
    pass "5e.fuzz: reify fuzz (480 ticks, max-ticks-per-run=60, 2T) succeeded"
  else
    fail "5e.fuzz: reify fuzz failed: $(tail -n 10 "${TMP_CLEAN}/fuzz.log")"
  fi

  # 5f. Gate (via scaffolded verify.py -> reify gate --policy ... --bundle ... --out ...)
  if [[ -f ./clean_game/verify.py ]]; then
    if python3 ./clean_game/verify.py --reify-bin "${REIFY_BIN}" --out-dir ./clean_game/verify_out > "${TMP_CLEAN}/gate.log" 2>&1; then
      if python3 - "${TMP_CLEAN}/gate.log" <<'PY'
import json, sys
raw = open(sys.argv[1], encoding="utf-8").read()
doc = json.loads(raw[raw.find('{'):raw.rfind('}')+1])
assert doc.get("exit") == 0, f"exit={doc.get('exit')}"
assert doc.get("receipt_written") is True, "receipt_written != True"
assert len(str(doc.get("receipt_sha256", ""))) >= 32, "receipt_sha256 missing"
PY
      then
        pass "5f.gate: scaffolded verify.py + reify gate passed and wrote receipt.sha256"
      else
        fail "5f.gate: verify.py exited 0 but receipt verification failed"
      fi
    else
      fail "5f.gate: verify.py / reify gate failed: $(tail -n 20 "${TMP_CLEAN}/gate.log")"
    fi
  else
    fail "5f.gate: ./clean_game/verify.py missing from scaffold"
  fi
fi

# ---------------------------------------------------------------------------
# 6. Optional MCP Server Smoke (`--mcp-dir <adapters/mcp>`)
# ---------------------------------------------------------------------------
if [[ -n "${MCP_DIR}" ]]; then
  if python3 - "${MCP_DIR}" "${REIFY_BIN}" "${TMP_CLEAN}" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

mcp_dir = Path(sys.argv[1])
reify_bin = sys.argv[2]
tmp_clean = Path(sys.argv[3])

if not mcp_dir.is_dir():
    print(f"MCP dir not found: {mcp_dir}", file=sys.stderr)
    sys.exit(1)

# Locate runnable MCP entrypoint (prioritize canonical `reify_mcp_server.py`)
cmd = None
for py_cand in ("reify_mcp_server.py", "server.py", "reify_mcp.py", "src/reify_mcp/server.py", "mcp_server.py"):
    if (mcp_dir / py_cand).is_file():
        cmd = [sys.executable, str(mcp_dir / py_cand)]
        break
if cmd is None:
    for js_cand in ("index.js", "dist/index.js", "server.js"):
        if (mcp_dir / js_cand).is_file():
            cmd = ["node", str(mcp_dir / js_cand)]
            break
if cmd is None:
    print(f"No runnable MCP server entrypoint found in {mcp_dir}", file=sys.stderr)
    sys.exit(1)

# Static receipt filename check (`report.json` / `receipt.sha256`) across MCP adapter source
src_blob = ""
for p in mcp_dir.rglob("*"):
    if p.is_file() and p.suffix in (".py", ".js", ".ts", ".mjs"):
        src_blob += p.read_text(encoding="utf-8", errors="replace") + "\n"
if "receipt.sha256" not in src_blob and "report.json" not in src_blob:
    print("MCP adapter source does not reference report.json or receipt.sha256", file=sys.stderr)
    sys.exit(1)

# Launch MCP stdio JSON-RPC smoke: initialize + tools/list + bad-arg non-zero propagation probe
env = os.environ.copy()
env["REIFY_BIN"] = reify_bin
env["PATH"] = f"{Path(reify_bin).parent}:{env.get('PATH', '')}"

proc = subprocess.Popen(
    cmd,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    cwd=str(mcp_dir),
    env=env,
)
try:
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "gate2", "version": "1.0"}
        }},
        {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    payload = "".join(json.dumps(r) + "\n" for r in reqs)
    out, err = proc.communicate(payload, timeout=15)
    responses = []
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                responses.append(json.loads(line))
            except Exception:
                pass
    list_resp = next((r for r in responses if r.get("id") == 2), None)
    if not list_resp or "result" not in list_resp or not list_resp["result"].get("tools"):
        print(f"MCP tools/list returned no tools. stdout={out[:400]} stderr={err[:400]}", file=sys.stderr)
        sys.exit(1)
    tools = [t.get("name", "") for t in list_resp["result"]["tools"]]
    print(f"    MCP tools discovered ({len(tools)}): {', '.join(tools[:10])}")

    # Verify non-zero exit propagation by invoking a tool with a nonexistent plugin path
    probe_tool = next((t for t in tools if any(k in t for k in ("run", "gate", "fuzz", "verify"))), None)
    if probe_tool:
        proc2 = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=str(mcp_dir), env=env,
        )
        call_reqs = [
            reqs[0], reqs[1],
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": probe_tool,
                "arguments": {"game": str(tmp_clean / "nonexistent_plugin.so")}
            }},
        ]
        out2, _ = proc2.communicate("".join(json.dumps(r) + "\n" for r in call_reqs), timeout=15)
        call_resp = None
        for line in out2.splitlines():
            if line.strip().startswith("{"):
                try:
                    obj = json.loads(line)
                    if obj.get("id") == 3:
                        call_resp = obj
                except Exception:
                    pass
        if call_resp is None:
            print("MCP tools/call probe produced no response", file=sys.stderr)
            sys.exit(1)
        res = call_resp.get("result", {})
        is_err = bool(call_resp.get("error")) or bool(res.get("isError")) or ("error" in json.dumps(res).lower())
        if not is_err:
            print(f"MCP tool '{probe_tool}' failed to propagate error on missing plugin: {call_resp}", file=sys.stderr)
            sys.exit(1)
finally:
    if proc.poll() is None:
        proc.kill()
PY
  then
    pass "6.mcp_smoke: MCP tools/list (reify_mcp_server.py), receipt hygiene, and non-zero error propagation verified"
  else
    fail "6.mcp_smoke: MCP smoke check failed"
  fi
fi

# ---------------------------------------------------------------------------
# 7. Optional macOS Metal Real-Window (--quiet-window) + Inspect Textured 3D Smoke
# ---------------------------------------------------------------------------
if [[ "${WITH_METAL_WINDOW}" -eq 1 && "${UNAME_S}" == "Darwin" ]]; then
  if python3 - "${REIFY_BIN}" "${TMP_CLEAN}/work" "${LIB_EXT}" <<'PY'
import json, struct, subprocess, sys, zlib
from pathlib import Path

reify_bin = sys.argv[1]
work = Path(sys.argv[2])
ext = sys.argv[3]

metal_proj = work / "metal_smoke"
subprocess.run([reify_bin, "new-game", "--out", str(metal_proj), "--name", "metal_smoke"], check=True)

# Write a 16x16 bright orange RGBA PNG (pure stdlib zlib+struct)
def write_png_rgba(path: Path, w: int, h: int, r: int, g: int, b: int, a: int) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes([r, g, b, a]) * w for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(png)

tex_path = metal_proj / "albedo.png"
write_png_rgba(tex_path, 16, 16, 240, 140, 40, 255)

# Canonical reify.scene_manifest/1 schema: `textures` array + integer `albedo_texture` slot
manifest = {
    "schema": "reify.scene_manifest/1",
    "textures": [{
        "id": 0,
        "path": "albedo.png",
        "srgb": True
    }],
    "materials": [{
        "id": 0,
        "name": "textured_cube",
        "base_color_factor": [1.0, 1.0, 1.0, 1.0],
        "albedo_texture": 0,
        "metallic": 0.05,
        "roughness": 0.5
    }],
    "meshes": [{
        "id": 0,
        "source": "procedural",
        "preset": "unit_cube",
        "default_material_id": 0
    }]
}
manifest_path = metal_proj / "manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

# Inject a 3D camera, directional light, and unit cube into build_frame so Metal renders non-black pixels
src_file = metal_proj / "src" / "game_v3.cpp"
src = src_file.read_text(encoding="utf-8")
old_fn = "int v3_build_frame("
idx = src.find(old_fn)
if idx != -1:
    brace = src.find("{", idx)
    inject = """
    if (rec && rec->set_camera && rec->push_light && rec->push_instance_3d) {
        AeFrameCameraV3 cam{};
        cam.position[0] = 0.0f; cam.position[1] = 1.2f; cam.position[2] = 3.2f;
        cam.target[0] = 0.0f; cam.target[1] = 0.0f; cam.target[2] = 0.0f;
        cam.up[1] = 1.0f; cam.fov_y_deg = 50.0f; cam.z_near = 0.1f; cam.z_far = 100.0f;
        cam.width = 320u; cam.height = 180u; cam.aspect = 320.0f / 180.0f; cam.exposure = 1.0f;
        rec->set_camera(rec_ctx, &cam);
        AeFrameLightV3 light{};
        light.light_type = 0u;
        light.direction[0] = -0.3f; light.direction[1] = -0.8f; light.direction[2] = -0.5f;
        light.color[0] = 1.0f; light.color[1] = 1.0f; light.color[2] = 1.0f;
        light.intensity = 3.5f;
        rec->push_light(rec_ctx, &light);
        AeFrameInstance3DV3 inst{};
        inst.instance_id = 1u; inst.generation = 1u; inst.mesh_id = 0u; inst.material_id = 0u;
        const float idM[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        std::memcpy(inst.transform, idM, sizeof(idM));
        std::memcpy(inst.prev_transform, idM, sizeof(idM));
        rec->push_instance_3d(rec_ctx, &inst);
    }
"""
    src = src[:brace+1] + inject + src[brace+1:]
    src_file.write_text(src, encoding="utf-8")

subprocess.run([reify_bin, "build", "--project", "./metal_smoke"], cwd=str(work), check=True)
plugin_rel = f"./metal_smoke/build/bin/libmetal_smoke.{ext}"

# 7a. Bounded reify play smoke with --quiet-window (no desktop focus steal)
p_play = subprocess.run([
    reify_bin, "play", "--game", plugin_rel,
    "--assets", "./metal_smoke/manifest.json",
    "--quiet-window",
    "--ticks", "15", "--width", "320", "--height", "180"
], cwd=str(work), capture_output=True, text=True, timeout=30)
if p_play.returncode != 0:
    print(f"reify play failed (rc={p_play.returncode}): {p_play.stderr[:400]}", file=sys.stderr)
    sys.exit(1)

# 7b. reify inspect smoke asserting non-black RGBA output
inspect_out = work / "metal_smoke" / "inspect_out"
p_ins = subprocess.run([
    reify_bin, "inspect", "--game", plugin_rel,
    "--assets", "./metal_smoke/manifest.json",
    "--tick", "2", "--width", "320", "--height", "180",
    "--out", "./metal_smoke/inspect_out"
], cwd=str(work), capture_output=True, text=True, timeout=30)
if p_ins.returncode != 0:
    print(f"reify inspect failed (rc={p_ins.returncode}): {p_ins.stderr[:400]}", file=sys.stderr)
    sys.exit(1)

png_files = sorted(inspect_out.glob("*.png"))
if not png_files:
    print("reify inspect produced no PNG output", file=sys.stderr)
    sys.exit(1)

def png_has_nonblack_pixels(p: Path) -> bool:
    data = p.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos = 8
    idat = bytearray()
    while pos + 8 <= len(data):
        ln = struct.unpack(">I", data[pos:pos+4])[0]
        tag = data[pos+4:pos+8]
        chunk_data = data[pos+8:pos+8+ln]
        pos += 12 + ln
        if tag == b"IDAT":
            idat.extend(chunk_data)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    return any(b > 16 for b in raw)

if not any(png_has_nonblack_pixels(p) for p in png_files):
    print(f"reify inspect PNG output was completely black: {[p.name for p in png_files]}", file=sys.stderr)
    sys.exit(1)
PY
  then
    pass "7.metal_window_smoke: macOS Metal --quiet-window play + inspect with canonical textured manifest produced non-black RGBA"
  else
    fail "7.metal_window_smoke: macOS Metal window/inspect smoke failed"
  fi
fi

# ---------------------------------------------------------------------------
# Final Verdict
# ---------------------------------------------------------------------------
if [[ "${FAILURES}" -gt 0 ]]; then
  echo "[gate2_cleanroom] FAIL: ${FAILURES} cleanroom gate failure(s)." >&2
  exit 1
fi

echo "[gate2_cleanroom] PASS: All Gate 2 Cleanroom Tarball Blackbox checks succeeded."
exit 0
