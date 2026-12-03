#!/usr/bin/env python3
"""MathVista (testmini, 1,000) probe for the Qwen BF16 / W4A8 arms.

Protocol (fixed, identical for every arm):
  * input   = the parquet `query` column, i.e. the official zero-shot prompt:
              "Hint: ...\\nQuestion: ..." (+ "(A) ...(B) ..." for multi-choice)
  * image   = `decoded_image.bytes` sent as a base64 data URL
  * decoding= temperature 0, max_tokens 512, enable_thinking false
  * scoring = one strict and one lenient rule per answer_type (see score()).
              strict  : the final extracted answer matches
              lenient : the reference answer appears anywhere in the output
Both arms of a model use the same rules, so the BF16 -> W4A8 delta is fair; the
absolute accuracy is a documented reproduction, not the official leaderboard value.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

PARQUET = "/mnt/slow/ylt/qwen_w4a8/mathvista/testmini.parquet"
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
LIST_RE = re.compile(r"\[[^\[\]]*\]")
LETTER_RE = re.compile(r"(?:^|[^A-Za-z])(?:option|answer is|answer:)?\s*\(?([A-J])\)?(?![A-Za-z])", re.I)
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def nums(text: str) -> list[float]:
    out = []
    for x in NUM_RE.findall(text or ""):
        try:
            out.append(float(x.replace(",", "")))
        except ValueError:
            pass
    return out


def norm_text(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (s or "").lower())


def extract_letter(pred: str):
    hits = LETTER_RE.findall(pred or "")
    for h in reversed(hits):
        return h.upper()
    return None


def extract_list(pred: str):
    m = LIST_RE.findall(pred or "")
    if not m:
        return None
    return nums(m[-1])


def score(item, pred: str):
    at, ans, qt = item["answer_type"], item["answer"], item["question_type"]
    prec = item.get("precision")

    if at == "integer":
        a = float(str(ans).replace(",", ""))
        c = nums(pred)
        strict = bool(c) and abs(c[-1] - a) < 1e-6
        return strict, any(abs(x - a) < 1e-6 for x in c)

    if at == "float":
        a = float(str(ans).replace(",", ""))
        p = int(prec) if isinstance(prec, (int, float)) and prec is not None else 1
        tol = 0.5 * 10 ** (-p) + 1e-9
        c = nums(pred)
        strict = bool(c) and abs(c[-1] - a) <= tol
        return strict, any(abs(x - a) <= tol for x in c)

    if at == "list":
        a = [float(x) for x in ans] if isinstance(ans, list) else nums(str(ans))
        c = extract_list(pred) or nums(pred)
        if len(c) != len(a):
            return False, False
        strict = all(abs(x - y) <= 0.01 for x, y in zip(c, a))
        lenient = all(any(abs(x - y) <= 0.01 for x in c) for y in a)
        return strict, lenient

    # text (free-form phrase or multi-choice rendered as text)
    if qt == "multi_choice":
        letter = extract_letter(pred)
        idx = ord(letter) - 65 if letter else None
        choices = item.get("choices") or []
        cand_texts = []
        if idx is not None and 0 <= idx < len(choices):
            cand_texts.append(str(choices[idx]))
        cand_texts.append(pred)
        na = norm_text(str(ans))
        strict = any(norm_text(t) == na for t in cand_texts if norm_text(t))
        lenient = any(na in norm_text(t) for t in cand_texts if norm_text(t))
        return strict, lenient

    na = norm_text(str(ans))
    np_ = norm_text(pred)
    return np_ == na, bool(na) and na in np_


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
    ap.add_argument("--parquet", default=PARQUET)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--ids-file", type=str, default="")
    args = ap.parse_args()

    rows = pq.read_table(args.parquet).to_pylist()
    if args.ids_file:
        keep = {l.strip() for l in open(args.ids_file) if l.strip()}
        rows = [r for r in rows if str(r["pid"]) in keep]
        print(f"[mathvista] filtered to {len(rows)} pids from {args.ids_file}", flush=True)
    if args.limit:
        rows = rows[: args.limit]
    print(f"[mathvista] {len(rows)} samples", flush=True)

    def one(item):
        img = item.get("decoded_image") or {}
        b = img.get("bytes") or b""
        payload = {
            "model": args.model,
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": encode_image(b)}},
                {"type": "text", "text": item["query"]},
            ]}],
        }
        rec = {"pid": item["pid"], "answer_type": item["answer_type"],
               "question_type": item["question_type"], "answer": item["answer"]}
        try:
            resp = post(args.api, payload)
            ch = resp["choices"][0]
            pred = ch["message"]["content"]
            strict, lenient = score(item, pred)
            rec.update({"pred": pred.strip()[:600], "strict": int(strict), "lenient": int(lenient),
                        "finish": ch.get("finish_reason"), "usage": resp.get("usage", {})})
        except Exception as e:
            rec.update({"pred": "", "strict": 0, "lenient": 0, "error": repr(e)[:300]})
        return rec

    recs = []
    with open(args.out, "w") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            recs.append(r)
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 50 == 0:
                s = sum(x["strict"] for x in recs) / len(recs)
                l = sum(x["lenient"] for x in recs) / len(recs)
                print(f"  [{i}/{len(rows)}] strict={s:.4f} lenient={l:.4f}", flush=True)

    def agg(rs):
        n = len(rs) or 1
        return {"n": len(rs),
                "strict": sum(x["strict"] for x in rs) / n,
                "lenient": sum(x["lenient"] for x in rs) / n}

    summary = {"n": len(recs), "overall": agg(recs),
               "by_answer_type": {k: agg([x for x in recs if x["answer_type"] == k])
                                  for k in sorted({x["answer_type"] for x in recs})},
               "by_question_type": {k: agg([x for x in recs if x["question_type"] == k])
                                    for k in sorted({x["question_type"] for x in recs})},
               "errors": sum(1 for x in recs if "error" in x),
               "truncated": sum(1 for x in recs if x.get("finish") == "length")}
    print(json.dumps(summary, indent=1))
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
