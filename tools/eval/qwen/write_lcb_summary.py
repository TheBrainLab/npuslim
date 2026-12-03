#!/usr/bin/env python3
"""Write the merged LCB summary for one arm."""
from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", default="lcb_1055")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = args.dir
    gen = {str(json.loads(l)["question_id"]): json.loads(l)
           for l in open(f"{base}/{args.tag}_merged.jsonl")}
    det = {str(json.loads(l)["question_id"]): json.loads(l)
           for l in open(f"{base}/{args.tag}_merged_score_detail.jsonl")}
    passed = {k: int(bool(det[k].get("passed"))) for k in det}
    n = len(passed)
    raw_n = sum(passed.values())
    nontrunc = [k for k in passed if gen.get(k, {}).get("finish") != "length"]
    cond_n = sum(passed[k] for k in nontrunc)
    trunc = sum(1 for k in passed if gen.get(k, {}).get("finish") == "length")
    summary = {
        "n": n,
        "passed": raw_n,
        "raw": raw_n / max(1, n),
        "nontrunc_n": len(nontrunc),
        "nontrunc_passed": cond_n,
        "conditional": cond_n / max(1, len(nontrunc)),
        "truncation": trunc,
    }
    with open(f"{base}/{args.tag}_merged_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(args.out, "w") as f:
        f.write(f"# LCB v6 merged ({args.tag})\n\n")
        f.write(f"- n: {n}\n")
        f.write(f"- raw pass@1: {raw_n}/{n} = {summary['raw']*100:.2f}%\n")
        f.write(f"- non-truncated conditional pass@1: {cond_n}/{len(nontrunc)} = {summary['conditional']*100:.2f}%\n")
        f.write(f"- truncation: {trunc}/{n}\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
