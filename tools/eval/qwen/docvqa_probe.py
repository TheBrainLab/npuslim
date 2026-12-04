#!/usr/bin/env python3
"""DocVQA val (5,349) probe for the Qwen BF16 / W4A8 arms.

Protocol: official question + "Answer the question using a single word or phrase.",
document image from the parquet, temperature 0, max_tokens 256, non-thinking.
Scoring: official ANLS (Average Normalized Levenshtein Similarity) against all
annotations; accuracy = share of questions with ANLS >= 0.5.
"""
from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

DIR = "/mnt/slow/ylt/qwen_w4a8/docvqa"
SUFFIX = "\nAnswer the question using a single word or phrase."
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, answers) -> float:
    p = norm(pred)
    best = 0.0
    for a in answers or []:
        a = norm(str(a))
        if not p and not a:
            best = max(best, 1.0)
            continue
        denom = max(len(p), len(a))
        if denom == 0:
            continue
        best = max(best, 1.0 - lev(p, a) / denom)
    return best


def encode_image(b: bytes) -> str:
    mime = "image/png" if b[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(b).decode()


def post(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(f"{DIR}/validation-*.parquet")):
        try:
            rows.extend(pq.read_table(f).to_pylist())
        except Exception as e:
            print(f"[docvqa] skip unreadable {os.path.basename(f)}: {e}", flush=True)
    if len(rows) not in (0, 5349):
        print(f"[docvqa] WARNING expected 5,349 rows, got {len(rows)}", flush=True)
    if args.limit:
        rows = rows[: args.limit]
    print(f"[docvqa] {len(rows)} questions", flush=True)

    def one(item):
        rec = {"qid": item["questionId"], "qtypes": item["question_types"], "answers": item["answers"]}
        try:
            resp = post(args.api, {
                "model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": encode_image(item["image"]["bytes"])}},
                    {"type": "text", "text": item["question"] + SUFFIX},
                ]}]})
            ch = resp["choices"][0]
            pred = ch["message"]["content"] or ""
            score = anls(pred, item["answers"])
            rec.update({"pred": pred.strip()[:300], "anls": round(score, 4),
                        "acc": int(score >= 0.5), "finish": ch.get("finish_reason")})
        except Exception as e:
            body = ""
            if hasattr(e, "read"):
                try:
                    body = e.read().decode()[:200]
                except Exception:
                    pass
            rec.update({"pred": "", "anls": 0.0, "acc": 0, "error": (repr(e) + " " + body)[:300]})
        return rec

    recs = []
    with open(args.out, "w") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            recs.append(r)
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 250 == 0:
                print(f"  [{i}/{len(rows)}] anls={sum(x['anls'] for x in recs)/len(recs):.4f} "
                      f"acc={sum(x['acc'] for x in recs)/len(recs)*100:.2f}%", flush=True)

    n = len(recs) or 1
    summary = {"n": len(recs), "anls": sum(x["anls"] for x in recs) / n,
               "acc": sum(x["acc"] for x in recs) / n,
               "errors": sum(1 for x in recs if "error" in x),
               "truncated": sum(1 for x in recs if x.get("finish") == "length")}
    by_type = {}
    for t in sorted({t for x in recs for t in (x["qtypes"] or [])}):
        sub = [x for x in recs if t in (x["qtypes"] or [])]
        by_type[t] = {"n": len(sub), "anls": sum(x["anls"] for x in sub) / max(1, len(sub)),
                      "acc": sum(x["acc"] for x in sub) / max(1, len(sub))}
    summary["by_type"] = by_type
    print(json.dumps(summary, indent=1))
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
