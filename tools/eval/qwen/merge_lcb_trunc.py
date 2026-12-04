#!/usr/bin/env python3
"""Merge a truncation-backfill LCB generation file into the main file."""
from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--fix", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = {}
    order = []
    for line in open(args.gen):
        r = json.loads(line)
        q = str(r["question_id"])
        rows[q] = r
        order.append(q)

    replaced = 0
    for line in open(args.fix):
        r = json.loads(line)
        if r.get("error"):
            continue
        q = str(r["question_id"])
        if q not in rows:
            order.append(q)
        rows[q] = r
        replaced += 1

    with open(args.out, "w") as f:
        for q in order:
            f.write(json.dumps(rows[q], ensure_ascii=False) + "\n")

    trunc = sum(1 for r in rows.values() if r.get("finish") == "length")
    print(f"merged {len(order)} items, replaced={replaced}, truncation={trunc}/{len(order)}")


if __name__ == "__main__":
    main()
