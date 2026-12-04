#!/usr/bin/env python3
"""Merge the LCB truncation-backfill generation into the main generation file."""
from __future__ import annotations

import json
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))


def main(tag: str):
    main_f = f"{BASE}/lcb_{tag}.jsonl"
    fix_f = f"{BASE}/lcb_{tag}_fix.jsonl"
    if not os.path.exists(fix_f):
        print(f"[{tag}] no fix file, skip")
        return
    rows = {}
    order = []
    for line in open(main_f):
        r = json.loads(line)
        rows[str(r["question_id"])] = r
        order.append(str(r["question_id"]))
    n_fix = 0
    for line in open(fix_f):
        r = json.loads(line)
        if r.get("error"):
            continue
        q = str(r["question_id"])
        if q not in rows:
            order.append(q)
        rows[q] = r
        n_fix += 1
    out = f"{BASE}/lcb_{tag}_merged.jsonl"
    with open(out, "w") as f:
        for q in order:
            f.write(json.dumps(rows[q], ensure_ascii=False) + "\n")
    trunc = sum(1 for r in rows.values() if r.get("finish") == "length")
    print(f"[{tag}] merged {len(order)} items ({n_fix} replaced), truncation now {trunc}/{len(order)}")


if __name__ == "__main__":
    main(sys.argv[1])
