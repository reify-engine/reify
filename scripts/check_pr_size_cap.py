#!/usr/bin/env python3
"""Enforce PR core net LOC and monolith-file growth caps."""

import argparse
import json
import os
import re
import subprocess
import sys

SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def is_excluded(path: str) -> bool:
    return path.startswith(("tests/", "docs/")) or path.endswith(".md")


def parse_numstat_z(raw: str) -> list[tuple[int, int, str, str]]:
    if not raw:
        return []
    parts = raw[:-1].split("\0") if raw.endswith("\0") else raw.split("\0")
    entries: list[tuple[int, int, str, str]] = []
    i = 0
    while i < len(parts):
        fields = parts[i].split("\t", 2)
        if len(fields) != 3:
            raise ValueError(f"malformed numstat record: {parts[i]!r}")
        add_s, del_s, path = fields
        added = 0 if add_s == "-" else int(add_s)
        deleted = 0 if del_s == "-" else int(del_s)
        if path == "":
            if i + 2 >= len(parts):
                raise ValueError("truncated rename record in git diff --numstat -z")
            old_path, new_path, i = parts[i + 1], parts[i + 2], i + 3
        else:
            old_path = new_path = path
            i += 1
        entries.append((added, deleted, old_path, new_path))
    return entries


def base_blob_size(base_sha: str, old_path: str) -> int | None:
    proc = subprocess.run(
        ["git", "cat-file", "-s", f"{base_sha}:{old_path}"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="surrogateescape", check=False,
    )
    out = proc.stdout.strip()
    return int(out) if proc.returncode == 0 and out.isdigit() else None


def has_waiver_label(event_path: str | None, waiver_label: str) -> bool:
    if not event_path or not waiver_label:
        return False
    try:
        with open(event_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return False
    pr = payload.get("pull_request") if isinstance(payload, dict) else None
    labels = pr.get("labels") if isinstance(pr, dict) else None
    return isinstance(labels, list) and any(
        isinstance(lbl, dict) and lbl.get("name") == waiver_label for lbl in labels
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Check PR core net LOC and monolith growth caps.")
    p.add_argument("--base-sha", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--event-path", default=os.environ.get("GITHUB_EVENT_PATH"))
    p.add_argument("--max-core-net", type=int, default=1000)
    p.add_argument("--monolith-bytes", type=int, default=153600)
    p.add_argument("--max-monolith-net", type=int, default=300)
    p.add_argument("--waiver-label", default="scope-waiver")
    args = p.parse_args()

    if not SHA_RE.fullmatch(args.base_sha) or not SHA_RE.fullmatch(args.head_sha):
        print("[pr-size-cap] FAIL: invalid --base-sha or --head-sha (expected 40-char hex)", file=sys.stderr)
        return 1

    diff = subprocess.run(
        ["git", "diff", "--numstat", "-M", "-z", f"{args.base_sha}..{args.head_sha}"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="surrogateescape", check=False,
    )
    if diff.returncode != 0:
        print(f"[pr-size-cap] FAIL: git diff failed: {diff.stderr.strip()}", file=sys.stderr)
        return 1

    try:
        entries = parse_numstat_z(diff.stdout)
    except ValueError as exc:
        print(f"[pr-size-cap] FAIL: {exc}", file=sys.stderr)
        return 1

    core_net = 0
    core_files: list[tuple[str, int]] = []
    monoliths: list[tuple[str, int, int]] = []
    for added, deleted, old_path, new_path in entries:
        if is_excluded(new_path):
            continue
        net = added - deleted
        core_net += net
        core_files.append((new_path, net))
        if net > args.max_monolith_net:
            base_bytes = base_blob_size(args.base_sha, old_path)
            if base_bytes is not None and base_bytes > args.monolith_bytes:
                monoliths.append((new_path, base_bytes, net))

    violated = core_net > args.max_core_net or bool(monoliths)
    waived = violated and has_waiver_label(args.event_path, args.waiver_label)
    status = "PASS" if not violated else ("WAIVED" if waived else "FAIL")
    print(f"[pr-size-cap] {status} core_net={core_net}/{args.max_core_net} monolith_violations={len(monoliths)}")
    if violated:
        if core_net > args.max_core_net:
            for path, net in sorted(core_files, key=lambda x: (-x[1], x[0]))[:10]:
                if net > 0:
                    print(f"  core_net offender: +{net} {path}")
        for path, bsz, net in sorted(monoliths, key=lambda x: (-x[2], x[0])):
            print(f"  monolith offender: {path} (base_bytes={bsz}>{args.monolith_bytes}, net=+{net}>{args.max_monolith_net})")
        if waived:
            print(f"  waived by label: {args.waiver_label}")
    return 0 if status in ("PASS", "WAIVED") else 1


if __name__ == "__main__":
    sys.exit(main())
