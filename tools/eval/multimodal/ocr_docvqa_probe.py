#!/usr/bin/env python3
"""Small OCRBench / DocVQA subset eval over an OpenAI-compatible vLLM endpoint.

This is a *subset proxy* (not the official leaderboard scorer):
  OCRBench: exact/containment match against the answer list, per question_type.
  DocVQA : ANLS (average normalized Levenshtein similarity).
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
import requests

OCR_PARQUET = "/llm_infer_workspace/ylt/glm53_bench/ocrbench/test.parquet"
DOCVQA_PARQUET = "/llm_infer_workspace/ylt/glm53_bench/docvqa/validation-00000.parquet"


def to_bytes(v) -> bytes:
    if isinstance(v, dict):
        return v.get("bytes") or b""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    return b""


def sniff_mime(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def clean_pred(text: str) -> str:
    """Strip GLM thinking markers and markdown; keep the short answer."""
    text = text or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("</think>", "").replace("<think>", "")
    text = text.replace("**", "").replace("`", "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = lines[0] if lines else text
    text = re.sub(r"^\s*(answer|final answer)\s*:\s*", "", text, flags=re.I)
    return text.strip(" \t\"'*`")


def norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, answers: list[str]) -> float:
    p = norm(pred)
    best = 0.0
    for a in answers:
        a = norm(a)
        if not a:
            continue
        d = levenshtein(p, a)
        best = max(best, 1.0 - d / max(len(p), len(a), 1))
    return best


def call(base_url, model, prompt, image, max_tokens):
    b64 = base64.b64encode(image).decode()
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{sniff_mime(image)};base64,{b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"},
    }
    r = requests.post(f"{base_url}/chat/completions", json=payload, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ocrbench", "docvqa"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    path = OCR_PARQUET if args.kind == "ocrbench" else DOCVQA_PARQUET
    rows = pq.read_table(path).to_pylist()[: args.limit]
    print(f"[eval] {args.kind}: {len(rows)} rows", flush=True)

    def one(r):
        image = to_bytes(r["image"])
        if args.kind == "ocrbench":
            q = r["question"]
            answers = [str(x) for x in (r.get("answer") or [])]
            prompt = q + "\nAnswer the question concisely with only the exact text/number from the image."
        else:
            q = r["question"]
            answers = [str(x) for x in (r.get("answers") or [])]
            prompt = (q + "\nAnswer with only the exact short text from the document image. "
                      "Do not explain, do not use markdown, and do not repeat the question.")
        try:
            raw = call(args.base_url, args.model, prompt, image, args.max_tokens)
            pred = clean_pred(raw)
        except Exception as e:  # noqa: BLE001
            return {"id": r.get("questionId") or r.get("question"), "error": repr(e)[:200], "score": 0.0}
        if args.kind == "ocrbench":
            p = norm(pred)
            score = 1.0 if any(norm(a) and norm(a) in p for a in answers) else 0.0
            exact = 1.0 if any(norm(a) and norm(a) == p for a in answers) else 0.0
            return {"id": r.get("question"), "type": r.get("question_type"),
                    "answers": answers, "pred": pred[:300], "raw": raw[:300],
                    "score": score, "score_exact": exact}
        score = anls(pred, answers)
        return {"id": r.get("questionId"), "type": r.get("question_types"),
                "answers": answers, "pred": pred[:300], "raw": raw[:300], "score": score}

    res = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            res.append(f.result())
            if i % 25 == 0 or i == len(rows):
                acc = sum(x.get("score", 0.0) for x in res) / len(res)
                print(f"[eval] {i}/{len(rows)} score={acc:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    by_type = {}
    for x in res:
        t = str(x.get("type") or "?")
        by_type.setdefault(t, []).append(x.get("score", 0.0))
    summary = {
        "kind": args.kind, "n": len(res),
        "score": sum(x.get("score", 0.0) for x in res) / max(len(res), 1),
        "score_exact": sum(x.get("score_exact", 0.0) for x in res) / max(len(res), 1),
        "errors": sum(1 for x in res if "error" in x),
        "by_type": {k: {"n": len(v), "score": sum(v) / len(v)} for k, v in sorted(by_type.items())},
    }
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "results": res}, f, indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
