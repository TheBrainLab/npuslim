#!/usr/bin/env python3
"""
MMMU-val evaluation over an OpenAI-compatible vLLM endpoint.

Reuses lm_eval's own MMMU prompt construction and official scoring
(doc_to_text / doc_to_image / process_results) so the numbers are comparable to
lm_eval-style reporting -- without lm_eval's dataset plumbing (the cluster nodes
have no HF hub access; the parquet files are pre-downloaded next to this script).

Usage (inside the deploy container):
  python3 eval_mmmu_api.py --base-url http://127.0.0.1:8090/v1 --model qwen3vl-32b-w8a8 \
      --data-dir /llm_infer_workspace/ylt/mslim_qwen3vl/mmmu_val \
      --out /llm_infer_workspace/ylt/mslim_qwen3vl/logs/mmmu_val_<tag>.json \
      --workers 8 [--limit-per-subject 30] [--subjects Accounting,Biology,...]
"""
import argparse
import base64
import glob
import importlib.util
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import re

import pyarrow.parquet as pq
import requests

UTILS = os.environ.get("LM_EVAL_MMMU_UTILS") or next(
    iter(
        sorted(
            glob.glob(
                "/usr/local/python3*/lib/python3*/site-packages/lm_eval/tasks/mmmu/utils.py"
            )
        )
    ),
    "",
)


def load_mmmu_utils():
    if not UTILS:
        raise RuntimeError("lm_eval MMMU utils not found; set LM_EVAL_MMMU_UTILS")
    spec = importlib.util.spec_from_file_location("mmmu_utils", UTILS)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


U = load_mmmu_utils()


def sniff_mime(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "image/webp"
    if b[:4] == b"GIF8":
        return "image/gif"
    return "image/png"


def to_bytes(v) -> bytes:
    """HF 'Image' feature reads as {'bytes': b'..', 'path': None} via pyarrow; normalise to bytes."""
    if isinstance(v, dict):
        return v.get("bytes") or b""
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    if hasattr(v, "tobytes"):          # PIL.Image
        import io as _io
        buf = _io.BytesIO()
        v.save(buf, format="PNG")
        return buf.getvalue()
    return b""


def clean_pred(text: str) -> str:
    """GLM-5.3 puts a short rationale + '</think>' inside content.

    lm_eval's MMMU parser expects the answer text only; scoring the raw content
    makes it match option words from the rationale and tanks accuracy.
    """
    text = text or ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"^\s*(answer|final answer)\s*:\s*", "", text, flags=re.I)
    return text.strip()


def call_api(base_url, model, prompt, visuals, max_tokens, timeout, retries=3):
    content = []
    for v in visuals:
        raw = to_bytes(v)
        if not raw:
            continue
        b64 = base64.b64encode(raw).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{sniff_mime(raw)};base64,{b64}"}})
    content.append({"type": "text", "text": prompt})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        # GLM-5.3-Flash defaults to max reasoning; MMMU is a short-answer MCQ.
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"},
    }
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"api failed after {retries} tries: {last}")


def eval_row(row, args):
    prompt = U.doc_to_text(row)
    visuals = U.doc_to_image(row)
    txt = call_api(args.base_url, args.model, prompt, visuals, args.max_tokens, args.timeout)
    acc_raw = U.process_results(row, [txt])["acc"]
    cleaned = clean_pred(txt)
    acc = U.process_results(row, [cleaned])["acc"]
    return {
        "id": row.get("id"),
        "subject": row.get("__subject__"),
        "gold": row.get("answer"),
        "pred_text": txt[:400],
        "pred_clean": cleaned[:400],
        "acc": acc,
        "acc_raw": acc_raw,
        "n_images": len(visuals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--limit-per-subject", type=int, default=0, help="0 = all")
    ap.add_argument("--subjects", default="", help="comma list; empty = all subjects found")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*", "validation*.parquet")))
    if args.subjects:
        want = {s.strip() for s in args.subjects.split(",")}
        files = [f for f in files if os.path.basename(os.path.dirname(f)) in want]
    if not files:
        print("no parquet files found under", args.data_dir)
        return 2

    rows = []
    for f in files:
        subj = os.path.basename(os.path.dirname(f))
        rs = pq.read_table(f).to_pylist()
        if args.limit_per_subject:
            rs = rs[: args.limit_per_subject]
        for r in rs:
            r["__subject__"] = subj
        rows.extend(rs)
    print(f"[eval] subjects={len(files)} questions={len(rows)} workers={args.workers}", flush=True)

    # resume: keep results already written by a previous (timed-out) attempt
    prev = {}
    if os.path.exists(args.out):
        try:
            with open(args.out) as fh:
                for x in json.load(fh).get("results", []):
                    if x.get("id"):
                        prev[x["id"]] = x
        except Exception:
            prev = {}
    if prev:
        before = len(rows)
        rows = [r for r in rows if r.get("id") not in prev]
        print(f"[eval] resume: {before - len(rows)} done, {len(rows)} todo", flush=True)

    def dump(results, partial=False):
        per_subj = {}
        for x in results:
            s = x.get("subject") or "?"
            per_subj.setdefault(s, []).append(x["acc"])
        summary = {
            "overall_acc": sum(x["acc"] for x in results) / max(len(results), 1),
            "overall_acc_raw": sum(x.get("acc_raw", 0) for x in results) / max(len(results), 1),
            "n": len(results),
            "per_subject": {s: {"acc": sum(v) / len(v), "n": len(v)}
                            for s, v in sorted(per_subj.items())},
            "errors": sum(1 for x in results if "error" in x),
            "elapsed_min": (time.time() - t0) / 60,
            "partial": partial,
            "model": args.model,
            "base_url": args.base_url,
        }
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"summary": summary, "results": results}, fh, indent=2)
        os.replace(tmp, args.out)
        return summary

    t0 = time.time()
    results = list(prev.values())
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(eval_row, r, args): r for r in rows}
        done = 0
        for fut in as_completed(futs):
            r = futs[fut]
            done += 1
            try:
                results.append(fut.result())
            except Exception as e:  # noqa: BLE001
                results.append({"id": r.get("id"), "subject": r.get("__subject__"),
                                "gold": r.get("answer"), "acc": 0.0, "error": str(e)[:200]})
            if done % 25 == 0 or done == len(rows):
                acc = sum(x["acc"] for x in results) / len(results)
                el = time.time() - t0
                dump(results, partial=True)
                print(f"[eval] {done}/{len(rows)} running_acc={acc:.4f} elapsed={el/60:.1f}min "
                      f"eta={el/done*(len(rows)-done)/60:.1f}min", flush=True)

    summary = dump(results)
    print("[eval] OVERALL acc=%.4f (n=%d, errors=%d) -> %s" %
          (summary["overall_acc"], summary["n"], summary["errors"], args.out), flush=True)
    for s, v in summary["per_subject"].items():
        print(f"[eval]   {s:45s} acc={v['acc']:.3f} (n={v['n']})", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
