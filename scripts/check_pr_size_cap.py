#!/usr/bin/env python3
"""Enforce PR core net LOC and monolith-file growth caps."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def is_excluded(path: str) -> bool:
    return path.startswith(("tests/", "docs/")) or path.endswith(".md")


def run_git(*args: str, binary: bool = False) -> subprocess.CompletedProcess:
    kw = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "check": False}
    if not binary:
        kw.update(text=True, errors="surrogateescape")
    return subprocess.run(["git", *args], **kw)


def parse_numstat_z(raw: str) -> list[tuple[int, int, bool, str, str]]:
    if not raw:
        return []
    parts = raw[:-1].split("\0") if raw.endswith("\0") else raw.split("\0")
    entries: list[tuple[int, int, bool, str, str]] = []
    i = 0
    while i < len(parts):
        fields = parts[i].split("\t", 2)
        if len(fields) != 3:
            raise ValueError(f"malformed numstat record: {parts[i]!r}")
        add_s, del_s, path = fields
        is_binary = add_s == "-" or del_s == "-"
        added, deleted = (0, 0) if is_binary else (int(add_s), int(del_s))
        if path == "":
            if i + 2 >= len(parts):
                raise ValueError("truncated rename record in git diff --numstat -z")
            old_path, new_path, i = parts[i + 1], parts[i + 2], i + 3
        else:
            old_path, new_path, i = path, path, i + 1
        entries.append((added, deleted, is_binary, old_path, new_path))
    return entries


def base_blob_size(rev: str, path: str) -> int | None:
    proc = run_git("cat-file", "-s", f"{rev}:{path}")
    out = proc.stdout.strip()
    return int(out) if proc.returncode == 0 and out.isdigit() else None


def blob_line_count(rev: str, path: str) -> int:
    proc = run_git("cat-file", "blob", f"{rev}:{path}", binary=True)
    if proc.returncode != 0 or not proc.stdout or b"\x00" in proc.stdout[:8000]:
        return 0
    return len(proc.stdout.splitlines())


def contains_label(labels: object, waiver_label: str) -> bool:
    return isinstance(labels, list) and any(
        isinstance(lbl, dict) and lbl.get("name") == waiver_label for lbl in labels
    )


def has_live_waiver(repo: str, pr_number: int, waiver_label: str, api_base: str, token: str | None) -> bool:
    if not waiver_label or not api_base.startswith(("http://", "https://")):
        return False
    url = f"{api_base.rstrip('/')}/repos/{repo}/issues/{pr_number}/labels?per_page=100"
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "reify-pr-size-cap"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15) as resp:
            return contains_label(json.loads(resp.read().decode("utf-8")), waiver_label)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"[pr-size-cap] WARN: live label lookup failed ({exc}); treating as unwaived", file=sys.stderr)
        return False


def has_event_waiver(event_path: str | None, waiver_label: str) -> bool:
    if not event_path or not waiver_label:
        return False
    try:
        with open(event_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return False
    pr = payload.get("pull_request") if isinstance(payload, dict) else None
    return contains_label(pr.get("labels") if isinstance(pr, dict) else None, waiver_label)


def fail(msg: str) -> int:
    print(f"[pr-size-cap] FAIL: {msg}", file=sys.stderr)
    return 1


def main() -> int:
    p = argparse.ArgumentParser(description="Check PR core net LOC and monolith growth caps.")
    p.add_argument("--base-sha", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--event-path", default=os.environ.get("GITHUB_EVENT_PATH"))
    p.add_argument("--repo", default=None)
    p.add_argument("--pr-number", type=int, default=None)
    p.add_argument("--api-base-url", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    p.add_argument("--max-core-net", type=int, default=1000)
    p.add_argument("--monolith-bytes", type=int, default=153600)
    p.add_argument("--max-monolith-net", type=int, default=300)
    p.add_argument("--waiver-label", default="scope-waiver")
    args = p.parse_args()

    if not SHA_RE.fullmatch(args.base_sha) or not SHA_RE.fullmatch(args.head_sha):
        return fail("invalid --base-sha or --head-sha (expected 40-char hex)")
    if bool(args.repo) != (args.pr_number is not None):
        return fail("--repo and --pr-number must be provided together")
    if args.repo and (not REPO_RE.fullmatch(args.repo) or args.pr_number <= 0):
        return fail("invalid --repo or --pr-number")

    mb = run_git("merge-base", args.base_sha, args.head_sha)
    merge_base = mb.stdout.strip()
    if mb.returncode != 0 or not SHA_RE.fullmatch(merge_base):
        return fail(f"git merge-base failed: {mb.stderr.strip()}")

    diff = run_git("diff", "--numstat", "-M", "-z", f"{merge_base}..{args.head_sha}")
    if diff.returncode != 0:
        return fail(f"git diff failed: {diff.stderr.strip()}")
    try:
        entries = parse_numstat_z(diff.stdout)
    except ValueError as exc:
        return fail(str(exc))

    core_net = 0
    core_files: list[tuple[str, int]] = []
    monoliths: list[tuple[str, int, int]] = []
    for added, deleted, is_binary, old_path, new_path in entries:
        old_excl, new_excl = is_excluded(old_path), is_excluded(new_path)
        if old_excl and new_excl:
            continue
        if old_excl:
            net, label_path = (0 if is_binary else blob_line_count(args.head_sha, new_path)), new_path
        elif new_excl:
            net, label_path = (0 if is_binary else -blob_line_count(merge_base, old_path)), old_path
        else:
            net, label_path = added - deleted, new_path
            if net > args.max_monolith_net:
                base_bytes = base_blob_size(merge_base, old_path)
                if base_bytes is not None and base_bytes > args.monolith_bytes:
                    monoliths.append((new_path, base_bytes, net))
        core_net += net
        core_files.append((label_path, net))

    violated = core_net > args.max_core_net or bool(monoliths)
    waived = False
    if violated:
        if args.repo and args.pr_number is not None:
            waived = has_live_waiver(args.repo, args.pr_number, args.waiver_label, args.api_base_url, os.environ.get("GITHUB_TOKEN"))
        else:
            waived = has_event_waiver(args.event_path, args.waiver_label)

    status = "PASS" if not violated else ("WAIVED" if waived else "FAIL")
    print(f"[pr-size-cap] {status} core_net={core_net}/{args.max_core_net} monolith_violations={len(monoliths)}")
    if violated:
        if core_net > args.max_core_net:
            for path, net in sorted(core_files, key=lambda x: (-x[1], x[0]))[:10]:
                if net > 0:
                    print(f"  core_net offender: +{net} {path}")
        for path, bsz, net in sorted(monoliths, key=lambda x: (-x[2], x[0])):
            print(f"  monolith offender: {path} (base_bytes={bsz}>{args.monolith_bytes}, net=+{net}>{args.max_monolith_net})")
        print(f"  waived by label: {args.waiver_label}" if waived else f"  hint: split this PR or apply the '{args.waiver_label}' label and re-run lint")
    return 0 if status in ("PASS", "WAIVED") else 1


if __name__ == "__main__":
    sys.exit(main())
