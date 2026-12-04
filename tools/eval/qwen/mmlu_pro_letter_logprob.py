#!/usr/bin/env python3
"""MMLU-Pro full-set 0-shot letter log-likelihood probe.

Instead of generating a long CoT, ask for a single letter and read the first
token's top-logprobs.  This is the cheap, deterministic knowledge-axis metric
used for BF16-vs-W4A8 paired comparisons.

Input parquet columns: question_id, question, options, answer, category.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

CHOICES = "ABCDEFGHIJKLMNOP"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def build_options(options):
    return "\n".join(f"{CHOICES[i]}. {str(o).strip()}" for i, o in enumerate(options)
                     if str(o).strip() != "N/A")


def build_prompt(question, options_str):
    return (
        "Answer the following multiple-choice question with a single letter. "
        "Do not explain.\n\n"
        f"Question:\n{question}\n\nOptions:\n{options_str}\n\n"
        "Answer (one letter A-P):"
    )


def pick_letter(choice):
    lp = choice.get("logprobs") or {}
    content = lp.get("content") or []
    if not content:
        return "", False, {}
    top = content[0].get("top_logprobs") or []
    best = None
    flat = {}
    for item in top:
        tok = str(item.get("token", "")).strip().upper()
        flat[tok] = item.get("logprob")
        if len(tok) == 1 and tok in CHOICES:
            if best is None or item["logprob"] > best[1]:
                best = (tok, item["logprob"])
    if best is None:
        return "", False, flat
    return best[0], True, flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.head(args.limit).copy()
    cases = [{
        "question_id": int(r["question_id"]),
        "category": str(r["category"]),
        "answer": str(r["answer"]).strip().upper(),
        "prompt": build_prompt(str(r["question"]), build_options(r["options"])),
    } for _, r in df.iterrows()]

    done = set()
    try:
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(int(json.loads(line)["question_id"]))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    todo = [c for c in cases if c["question_id"] not in done]
    print(f"loaded {len(cases)}; done {len(done)}; todo {len(todo)}", flush=True)

    def one(c):
        t0 = time.time()
        rec = {"question_id": c["question_id"], "category": c["category"],
               "answer": c["answer"]}
        last = None
        for attempt in range(4):
            try:
                payload = {
                    "model": args.model,
                    "temperature": 0,
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": c["prompt"]}],
                }
                resp = post(args.api, payload)
                pred, parsed, flat = pick_letter(resp["choices"][0])
                if flat:
                    rec.update({"pred": pred, "parsed": parsed,
                                "correct": int(parsed and pred == c["answer"]),
                                "top": flat,
                                "usage": resp.get("usage", {})})
                    rec["elapsed_s"] = round(time.time() - t0, 3)
                    return rec
                last = "empty logprobs"
            except Exception as e:  # noqa: BLE001
                last = repr(e)[:200]
            time.sleep(1.5 * (attempt + 1))
        rec.update({"pred": "", "parsed": False, "correct": 0,
                    "error": str(last)[:200], "skip": True})
        rec["elapsed_s"] = round(time.time() - t0, 3)
        return rec

    with open(args.out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, c) for c in todo]
        n = 0
        for fut in as_completed(futs):
            rec = fut.result()
            if rec.get("skip"):
                print(f"  SKIP q{rec['question_id']}: {rec.get('error')}", flush=True)
                continue
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 200 == 0:
                print(f"  [{n}/{len(todo)}]", flush=True)

    rows = [json.loads(l) for l in open(args.out, encoding="utf-8")]
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    parsed = sum(r["parsed"] for r in rows)
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["correct"])
    summary = {
        "n": n,
        "acc": correct / max(n, 1),
        "parsed": parsed,
        "parse_rate": parsed / max(n, 1),
        "by_category": {k: {"n": len(v), "acc": sum(v) / len(v)}
                        for k, v in sorted(by_cat.items())},
        "protocol": "0-shot single-letter logprob, temp 0, first token top-20",
    }
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
