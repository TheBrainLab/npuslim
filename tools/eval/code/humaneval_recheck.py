#!/usr/bin/env python3
"""Re-score lm_eval humaneval samples with the 0908 marker-truncation protocol.

Raw-completion scoring of Instruct models is polluted by hallucinated Markdown
fences, METADATA blocks, thinking tags and chat markers, none of which are in
the harness stop list.  The 0908 report (W4A8_总结与规划0908.md, humaneval 口径
裁决) cuts the completion at the first such marker and re-runs the official
check().  This script reproduces that protocol offline, so no re-inference.

Usage:
  python3 humaneval_recheck.py outputs/w4a8_humaneval/*/samples_*.jsonl
  python3 humaneval_recheck.py --json <dir_or_glob> [--timeout 10]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

MARKERS = [
    "```",              # markdown fence
    "\nMETADATA",       # HumanEval style metadata block
    "<|",               # chat / special tokens
    "</think>",
    "<think>",
    "\n###",            # markdown heading
]


def truncate(text: str) -> str:
    cut = len(text)
    for m in MARKERS:
        i = text.find(m)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].rstrip()


def run_check(code: str, test: str, entry: str, timeout: int) -> bool:
    program = code + "\n" + test + f"\ncheck({entry})\n"
    fd, path = tempfile.mkstemp(suffix=".py")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(program)
        p = subprocess.run([sys.executable, path], capture_output=True,
                           timeout=timeout)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def score(rows, cut: bool, timeout: int):
    ok = 0
    bad = []
    for r in rows:
        resp = r["resps"][0][0]
        if cut:
            resp = truncate(resp)
        code = r["doc"]["prompt"] + resp
        good = run_check(code, r["doc"]["test"], r["doc"]["entry_point"], timeout)
        ok += int(good)
        if not good:
            bad.append(r["doc"]["task_id"])
    n = len(rows)
    acc = ok / n if n else 0.0
    se = (acc * (1 - acc) / n) ** 0.5 if n else 0.0
    return ok, n, acc, se, bad


def find_samples(path: str) -> str:
    if os.path.isdir(path):
        hits = glob.glob(os.path.join(path, "**", "samples_*.jsonl"), recursive=True)
        if not hits:
            raise SystemExit(f"no samples_*.jsonl under {path}")
        return max(hits, key=os.path.getmtime)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--show-bad", type=int, default=0)
    args = ap.parse_args()

    f = find_samples(args.path)
    rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
    print(f"file: {f}")
    print(f"n: {len(rows)}")

    raw = score(rows, cut=False, timeout=args.timeout)
    trunc = score(rows, cut=True, timeout=args.timeout)
    print(f"raw      : {raw[0]}/{raw[1]} = {raw[2]:.4f} +/- {raw[3]:.4f}")
    print(f"truncated: {trunc[0]}/{trunc[1]} = {trunc[2]:.4f} +/- {trunc[3]:.4f}")
    print(f"delta    : {trunc[2] - raw[2]:+.4f}")
    if args.show_bad:
        print("still failing after truncation:",
              ", ".join(trunc[4][: args.show_bad]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
