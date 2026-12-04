#!/usr/bin/env python3
"""Regenerate only the truncated LCB v6 items with a larger token budget.

Reads the main generation JSONL, selects entries whose finish_reason is
"length", regenerates them with --max-tokens (default 4096), and writes a
separate fix file that can be merged back with merge_lcb.py-style logic.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

LCB_DIR = "/llm_infer_workspace/ylt/glm52-qad/p2bcd_data/lcb"
FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]

SYSTEM = ("You are an expert Python programmer. You will be given a question "
          "(problem specification) and you will generate a correct Python program that "
          "matches the specification and passes all tests.")
FMT_STARTER = ("You will use the following starter code to write the solution to the "
               "problem and enclose your code within delimiters.")
FMT_PLAIN = ("Read the inputs from stdin solve the problem and write the answer to stdout "
             "(do not directly test on the sample inputs). Enclose your code within delimiters "
             "as follows. Ensure that when the python program runs, it reads the inputs, runs "
             "the algorithm and writes output to STDOUT.")

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def build_user(p: dict) -> str:
    s = f"### Question:\n{p['question_content']}\n\n"
    if p.get("starter_code"):
        s += f"### Format: {FMT_STARTER}\n```python\n{p['starter_code']}\n```\n\n"
    else:
        s += f"### Format: {FMT_PLAIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    s += "### Answer: (use the provided format with backticks)\n\n"
    return s


def post(url: str, payload: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", required=True, help="main lcb generation jsonl")
    ap.add_argument("--out", required=True, help="fix jsonl")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    problems = {}
    for f in FILES:
        for line in open(f"{LCB_DIR}/{f}"):
            d = json.loads(line)
            d["_file"] = f
            problems[str(d["question_id"])] = d

    trunc = []
    for line in open(args.gen):
        r = json.loads(line)
        if r.get("finish") == "length" or r.get("error"):
            trunc.append(r)

    done = set()
    try:
        for line in open(args.out):
            r = json.loads(line)
            if not r.get("error"):
                done.add(str(r["question_id"]))
    except FileNotFoundError:
        pass

    todo = [r for r in trunc if str(r["question_id"]) not in done and str(r["question_id"]) in problems]
    print(f"truncated={len(trunc)} already_done={len(done)} todo={len(todo)}", flush=True)

    def one(rec):
        p = problems[str(rec["question_id"])]
        out = {"question_id": p["question_id"], "source_file": p["_file"],
               "difficulty": p["difficulty"], "regen": True}
        try:
            resp = post(args.api, {
                "model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": build_user(p)}]})
            ch = resp["choices"][0]
            out.update({"output": ch["message"]["content"] or "",
                        "finish": ch.get("finish_reason")})
        except Exception as exc:  # noqa: BLE001
            out.update({"output": "", "error": repr(exc)[:200]})
        return out

    n = 0
    with open(args.out, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(one, r) for r in todo]):
            rec = fut.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n += 1
            if n % 20 == 0:
                print(f"  [{n}/{len(todo)}]", flush=True)
    print(f"done {n} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
