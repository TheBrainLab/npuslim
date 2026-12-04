#!/usr/bin/env python3
"""Merge a GPQA 32K run with a 65K retest of timeout/error items."""
import json, sys, os

base, retest, out = sys.argv[1:4]
rows = {}
for path in (base, retest):
    if not os.path.exists(path):
        continue
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        rows[d["i"]] = d
res = [rows[k] for k in sorted(rows)]
with open(out, "w") as f:
    for d in res:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
n = len(res)
correct = sum(int(d.get("correct", 0)) for d in res)
toks = [d.get("n_out_tok") for d in res if d.get("n_out_tok")]
summary = {
    "n": n,
    "correct": correct,
    "acc": correct / max(n, 1),
    "mean_out_tok": sum(toks) / max(len(toks), 1),
    "trunc": sum(1 for d in res if d.get("finish") == "length"),
    "err": sum(1 for d in res if d.get("error")),
}
with open(out.replace(".jsonl", "_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, ensure_ascii=False))
