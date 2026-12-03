#!/usr/bin/env python3
"""C-Eval 5-shot answer-only probe (loglikelihood scoring of A/B/C/D).

Protocol (identical for all arms):
  * prompt = 5 dev exemplars (first 5 of each subject) + val question + "答案："
  * score each option by appending the letter and reading its prompt logprob
    (vLLM /v1/completions with echo=true, logprobs=0, max_tokens=1)
  * prediction = argmax over A/B/C/D; official metric = per-subject accuracy,
    macro-averaged over the 52 subjects (val split, 1,346 questions).

Data: ceval/ceval-exam (52 subjects, dev 260 / val 1,346 / test labels withheld).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

DIR = os.environ.get("QWEN_CEVAL_DIR", "/path/to/qwen_w4a8/ceval")
LETTERS = ["A", "B", "C", "D"]
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def q_block(r):
    return (f"{str(r['question']).strip()}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n答案：")


def letter_logprob(api, model, prompt, letter):
    # max_tokens=0 -> the echo list is exactly the prompt tokens; the appended
    # letter must be the last token, otherwise the score would silently come from
    # an option label elsewhere in the prompt.
    payload = {"model": model, "prompt": prompt + letter, "max_tokens": 0,
               "temperature": 0, "echo": True, "logprobs": 0}
    r = post(api, payload)
    ch = r["choices"][0]
    lp = ch.get("logprobs") or {}
    toks = lp.get("tokens") or []
    vals = lp.get("token_logprobs") or []
    if toks and toks[-1] == letter and vals and vals[-1] is not None:
        return float(vals[-1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tasks = []
    for d in sorted(glob.glob(f"{DIR}/*/")):
        subject = os.path.basename(d.rstrip("/"))
        val_f = glob.glob(d + "val-*.parquet")
        dev_f = glob.glob(d + "dev-*.parquet")
        if not val_f or not dev_f:
            continue
        dev = pq.read_table(dev_f[0]).to_pylist()[:5]
        shots = "\n\n".join(q_block(r) + str(r["answer"]) for r in dev) + "\n\n"
        for r in pq.read_table(val_f[0]).to_pylist():
            tasks.append({"subject": subject, "qid": int(r["id"]), "gold": str(r["answer"]).strip().upper(),
                          "prompt": shots + q_block(r)})
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"[ceval] {len(tasks)} questions, {len({t['subject'] for t in tasks})} subjects", flush=True)

    done = set()
    try:
        for line in open(args.out):
            r = json.loads(line)
            # only successful pairs count: failed/refused ones must be retried
            if r.get("ll") is not None:
                done.add((r["subject"], r["qid"], r["letter"]))
    except FileNotFoundError:
        pass
    todo = [t for t in tasks for L in LETTERS if (t["subject"], t["qid"], L) not in done]
    print(f"[ceval] todo {len(todo)} (qid,letter) pairs", flush=True)

    def one(t, L):
        rec = {"subject": t["subject"], "qid": t["qid"], "gold": t["gold"], "letter": L}
        try:
            rec["ll"] = letter_logprob(args.api, args.model, t["prompt"], L)
        except Exception as e:
            rec["ll"] = None
            rec["error"] = repr(e)[:200]
        return rec

    n = 0
    with open(args.out, "a") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, t, L) for t in tasks for L in LETTERS if (t["subject"], t["qid"], L) not in done]
        for fut in as_completed(futs):
            r = fut.result()
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                fout.flush()
                print(f"  [{n}/{len(todo)}]", flush=True)
            n += 1
    print(f"[ceval] done {n} new pairs -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
