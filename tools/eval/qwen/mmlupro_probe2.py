#!/usr/bin/env python3
"""MMLU-Pro CoT probe with hardened answer extraction (local copy for the 2,000 subset).

Protocol (identical for all four arms):
  * 0-shot CoT prompt (AISBench style), same as tools/eval/text/mmlu_pro_probe.py
  * temperature 0, max_tokens 3072, non-thinking (reasoning_effort=low)
  * answer extraction cascade: ANSWER tag -> "answer is X" -> last-line letter ->
    parenthesised letter in the tail; parse_method is recorded so the summary can
    show how much the hardening actually helped.
Output: JSONL (resumable) with usage / finish_reason / elapsed per item.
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

_P_ANSWER = re.compile(r"(?i:answer)\s*(?i:is|:)\s*[\*\s]*\(?\s*([A-P])\s*\)?(?![A-Za-z])")
_P_OPTION = re.compile(r"(?i:option)\s*(?i:is|:)?\s*[\*\s]*\(?\s*([A-P])\b\)?")
_P_LINE = re.compile(r"(?<![A-Za-z])([A-P])(?![A-Za-z])")


def post(url, payload, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def build_options(options):
    lines = []
    for i, opt in enumerate(options):
        s = str(opt).strip()
        if s == "N/A":
            continue
        lines.append(f"{CHOICES[i]}. {s}")
    return "\n".join(lines)


def build_prompt(question, options_str):
    return (
        "Answer the following multiple choice question. The last line of your response "
        "should be of the following format: 'ANSWER: $LETTER' (without quotes) where "
        "LETTER is one of Options(e.g. one of ABCDEFGHIJKLMNOP). Think step by step "
        "before answering.\n\n"
        f"Question:\n{question}\n\nOptions:\n{options_str}"
    )


def extract(text: str):
    t = text or ""
    tail = t[-800:]
    for pat, name in ((_P_ANSWER, "answer_tag"), (_P_OPTION, "option_tag")):
        ms = list(pat.finditer(t))
        if ms:
            return ms[-1].group(1).upper(), name
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    for ln in reversed(lines):
        hits = _P_LINE.findall(ln)
        if hits:
            return hits[-1].upper(), "last_line_letter"
    hits = re.findall(r"\(([A-P])\)", tail)
    if hits:
        return hits[-1].upper(), "paren_letter"
    return "", "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.head(args.limit).copy()
    cases = [{"question_id": int(r["question_id"]), "category": str(r["category"]),
              "answer": str(r["answer"]).strip().upper(),
              "prompt": build_prompt(str(r["question"]), build_options(r["options"]))}
             for _, r in df.iterrows()]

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
    print(f"loaded {len(cases)} cases; done {len(done)}; todo {len(todo)}", flush=True)

    def one(c):
        t0 = time.time()
        rec = {"question_id": c["question_id"], "category": c["category"], "answer": c["answer"]}
        try:
            resp = post(args.api, {
                "model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "messages": [{"role": "user", "content": c["prompt"]}]})
            ch = resp["choices"][0]
            content = ch["message"].get("content") or ""
            pred, how = extract(content)
            rec.update({"pred": pred, "parse_method": how, "parsed": how != "fail",
                        "correct": int(bool(pred) and pred == c["answer"]),
                        "finish": ch.get("finish_reason"),
                        "usage": resp.get("usage", {}),
                        "tail": content.strip()[-200:]})
        except Exception as e:
            rec.update({"pred": "", "parse_method": "error", "parsed": False, "correct": 0,
                        "error": repr(e)[:200]})
        rec["elapsed_s"] = round(time.time() - t0, 1)
        return rec

    n = 0
    with open(args.out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(one, c) for c in todo]):
            r = fut.result()
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 100 == 0:
                print(f"  [{n}/{len(todo)}]", flush=True)
    print(f"done: {n} new generations -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
