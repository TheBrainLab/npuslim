#!/usr/bin/env python3
"""C-Eval fallback scorer: read p(A/B/C/D) from the top-k logprobs of one generated token.

Why: on the BF16 Qwen3.8 server the echo/prompt_logprobs path (4 requests/question)
repeatedly triggered an aicore timeout (aclnnMatmul) and hung the device. This path
sends ONE request per question (prompt ends with "答案：", max_tokens=1, logprobs=20)
and reads the conditional distribution over the four letters from top_logprobs.
Mathematically the same quantity as the echo method; validated against it on
questions that already have echo scores.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

DIR = os.environ.get("QWEN_CEVAL_DIR", "/path/to/qwen_w4a8/ceval")
LETTERS = ["A", "B", "C", "D"]
FLOOR = -20.0
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def q_block(r):
    return (f"{str(r['question']).strip()}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n答案：")


def build():
    out = []
    for d in sorted(glob.glob(f"{DIR}/*/")):
        subject = os.path.basename(d.rstrip("/"))
        val_f = glob.glob(d + "val-*.parquet")
        dev_f = glob.glob(d + "dev-*.parquet")
        if not val_f or not dev_f:
            continue
        dev = pq.read_table(dev_f[0]).to_pylist()[:5]
        shots = "\n\n".join(q_block(r) + str(r["answer"]) for r in dev) + "\n\n"
        for r in pq.read_table(val_f[0]).to_pylist():
            out.append({"subject": subject, "qid": int(r["id"]), "gold": str(r["answer"]).strip().upper(),
                        "prompt": shots + q_block(r)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-missing-from", default="", help="jsonl whose complete questions are skipped")
    ap.add_argument("--check", type=int, default=0, help="validate against this many already-scored questions")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tasks = build()
    scored = {}
    if args.only_missing_from:
        per = {}
        for line in open(args.only_missing_from):
            r = json.loads(line)
            k = (r["subject"], r["qid"])
            per.setdefault(k, set())
            if r.get("ll") is not None:
                per[k].add(r["letter"])
        scored = {k: v for k, v in per.items() if len(v) == 4}
        tasks = [t for t in tasks if (t["subject"], t["qid"]) not in scored]

    if args.check:
        done = [t for t in build() if (t["subject"], t["qid"]) in scored][: args.check]
        tasks = done
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"[topk] {len(tasks)} questions", flush=True)

    def one(t):
        rec = {"subject": t["subject"], "qid": t["qid"], "gold": t["gold"], "mode": "topk"}
        try:
            resp = post(args.api, {"model": args.model, "prompt": t["prompt"], "max_tokens": 1,
                                   "temperature": 0, "logprobs": 20})
            ch = resp["choices"][0]
            top = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
            top = top[0] if top else {}
            norm = {}
            for tok, lp in top.items():
                key = re.sub(r"[^A-D]", "", tok.upper())
                if key in "ABCD" and len(key) == 1:
                    norm[key] = max(norm.get(key, -1e9), float(lp))
            rec["tokens"] = list(top.keys())[:5]
            rec["scores"] = {L: round(norm.get(L, FLOOR), 4) for L in LETTERS}
            rec["pred"] = max(rec["scores"], key=rec["scores"].get)
            rec["correct"] = int(rec["pred"] == t["gold"])
        except Exception as e:
            rec["error"] = repr(e)[:200]
        return rec

    n = 0
    with open(args.out, "a") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(one, t) for t in tasks]):
            r = fut.result()
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 100 == 0:
                print(f"  [{n}/{len(tasks)}]", flush=True)
    print(f"[topk] wrote {n} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
