#!/usr/bin/env python3
"""Harder NIAH variant: 8 needles in the haystack, ask for 4 of them in one answer.

The plain probe saturates at 18/18 for every arm, so this variant adds interference
(8 needles instead of 1/4) and requires multi-key aggregation to get any signal.
Protocol otherwise identical to niah_probe.py (same haystack, needle template,
chars-per-token, temperature 0, max_tokens 96, non-thinking).

Metric: number of the 4 requested values that appear in the answer (0-4 per case).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/home/yult/llm_infer_workspace/ylt/qwen_w4a8/eval_ctx")
from niah_probe import build_case, load_haystack, post, WIKITEXT  # noqa: E402

DEPTHS8 = [0.04, 0.16, 0.28, 0.4, 0.52, 0.64, 0.78, 0.92]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="32768,131072")
    ap.add_argument("--cases", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--chars-per-token", type=float, default=4.4)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hay = load_haystack(WIKITEXT)
    jobs = []
    for L in [int(x) for x in args.lengths.split(",")]:
        n_chars = min(int(L * args.chars_per_token), len(hay))
        for _ in range(args.cases):
            keys = [f"{rng.randint(1000, 9999)}" for _ in range(8)]
            vals = {k: str(rng.randint(100000, 999999)) for k in keys}
            ask = keys[:4]
            q = ("List the special magic numbers for the following keys, in the order given, "
                 "separated by commas: " + ", ".join(ask) + ".")
            prompt = build_case(hay, n_chars, list(vals.items()), DEPTHS8, q)
            jobs.append({"length": L, "keys": keys, "vals": vals, "ask": ask, "prompt": prompt})

    def one(job):
        payload = {"model": args.model, "temperature": 0, "max_tokens": 96,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "messages": [{"role": "user", "content": job["prompt"]}]}
        rec = {"length": job["length"], "ask": job["ask"],
               "values": [job["vals"][k] for k in job["ask"]]}
        try:
            resp = post(args.api, payload)
            ans = resp["choices"][0]["message"]["content"]
            rec["answer"] = ans.strip()[:300]
            rec["hits"] = sum(1 for v in rec["values"] if v in ans)
        except Exception as e:
            body = ""
            if hasattr(e, "read"):
                try:
                    body = e.read().decode()[:300]
                except Exception:
                    pass
            rec.update({"answer": "", "hits": 0, "error": (repr(e) + " " + body)[:400]})
        return rec

    rows = []
    with open(args.out, "w") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(one, j) for j in jobs]):
            r = fut.result()
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  L{r['length']} hits={r['hits']}/4", flush=True)

    summary = {}
    for L in sorted({r["length"] for r in rows}):
        rs = [r for r in rows if r["length"] == L]
        summary[str(L)] = {"cases": len(rs), "hits": sum(r["hits"] for r in rs), "max": 4 * len(rs),
                           "all4_cases": sum(1 for r in rs if r["hits"] == 4)}
    print(json.dumps(summary, indent=1))
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
