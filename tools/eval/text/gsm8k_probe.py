#!/usr/bin/env python3
"""GSM8K test (1,319) generation probe — 0-shot, temp 0, max 512, flexible-extract.

Protocol (aligns with npuslim-docs GLM chapters):
- chat completions, user message "Question:\\n{q}\\nAnswer:", stop at a new
  question turn;
- scoring: last number in the completion (flexible-extract) vs gold "#### N".

Usage:
  python3 gsm8k_probe.py --api http://HOST:PORT/v1/chat/completions \
      --model NAME --data gsm8k_test.jsonl --out out.jsonl [--workers 16]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def last_number(text: str):
    nums = _NUM.findall(text.replace(",", ""))
    return float(nums[-1]) if nums else None


def gold_answer(gold: str):
    if "####" in gold:
        tail = gold.split("####")[-1].strip().replace(",", "")
        try:
            return float(tail)
        except ValueError:
            return last_number(gold.split("####")[-1])
    return last_number(gold)


def post(api, payload, timeout=600):
    req = urllib.request.Request(api, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_one(api, model, row, max_tokens):
    q = row.get("question") or row.get("input", "")
    gold = gold_answer(row.get("answer", ""))
    t0 = time.time()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"Question:\n{q}\nAnswer:"}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stop": ["\nQuestion:", "Question:"],
    }
    try:
        resp = post(api, payload)
        text = resp["choices"][0]["message"].get("content") or ""
        pred = last_number(text)
        correct = 1 if (pred is not None and gold is not None
                        and abs(pred - gold) < 1e-3) else 0
        err = None
    except Exception as exc:  # noqa: BLE001
        text, pred, correct, err = "", None, 0, repr(exc)
    return {
        "question_id": row.get("question_id", row.get("id", "")),
        "answer": gold, "pred": pred, "correct": correct,
        "error": err, "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                done.add(json.loads(l)["question_id"])
            except Exception:  # noqa: BLE001
                pass
    todo = [r for r in rows if r.get("question_id", r.get("id")) not in done]
    print(f"[gsm8k] total={len(rows)} todo={len(todo)}", flush=True)

    n_ok = 0
    with open(args.out, "a", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, args.api, args.model, r, args.max_tokens): r
                for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            fout.flush()
            n_ok += res["correct"]
            if i % 100 == 0:
                print(f"  [{i}/{len(todo)}] running_acc={n_ok/i:.4f}", flush=True)

    total = n_ok + 0
    n_done = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"=== GSM8K: {total}/{n_done} = {total/max(n_done,1):.4f}")


if __name__ == "__main__":
    main()
