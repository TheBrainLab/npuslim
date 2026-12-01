#!/usr/bin/env python3
"""One task at one concurrency against one vLLM server."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

for _key in list(os.environ):
    if "proxy" in _key.lower():
        os.environ.pop(_key, None)
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))


def load_prompts(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def prom_sum(url: str) -> dict[str, float]:
    names = (
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_drafts_total",
    )
    totals = {name: 0.0 for name in names}
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return totals
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key = line.split("{", 1)[0].split(" ", 1)[0]
        if key in totals:
            totals[key] += float(line.split()[-1])
    return totals


def one_request(url: str, model: str, messages: list[dict], max_tokens: int, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content") or ""
            if delta and ttft is None:
                ttft = time.perf_counter() - t0
            if delta:
                chunks += 1
    elapsed = time.perf_counter() - t0
    completion = int(usage.get("completion_tokens") or 0) or chunks
    return {
        "elapsed_s": elapsed,
        "ttft_s": ttft if ttft is not None else elapsed,
        "completion_tokens": completion,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--metrics-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--repeats", type=int, required=True)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prompts = load_prompts(Path(args.prompts))
    jobs = [prompts[i % len(prompts)] for i in range(args.repeats)]
    before = prom_sum(args.metrics_url)
    results = []
    errors = 0
    first_error = None
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(one_request, args.url, args.model, job["messages"], args.max_tokens, args.timeout)
            for job in jobs
        ]
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors += 1
                if first_error is None:
                    first_error = str(exc)
                    print(f"ERROR {args.mode} {args.task} P={args.concurrency}: {first_error}", flush=True)
                results.append({"elapsed_s": 0, "ttft_s": 0, "completion_tokens": 0, "error": str(exc)})
    wall = time.perf_counter() - t0
    after = prom_sum(args.metrics_url)
    drafts = after["vllm:spec_decode_num_drafts_total"] - before["vllm:spec_decode_num_drafts_total"]
    accepted = after["vllm:spec_decode_num_accepted_tokens_total"] - before["vllm:spec_decode_num_accepted_tokens_total"]
    accept_len = (1.0 + accepted / drafts) if drafts > 0 else None
    ok = [r for r in results if r.get("completion_tokens", 0) > 0]
    toks = sum(r["completion_tokens"] for r in ok)
    row = {
        "task": args.task,
        "mode": args.mode,
        "concurrency": args.concurrency,
        "requests": len(results),
        "errors": errors,
        "max_tokens": args.max_tokens,
        "wall_s": wall,
        "completion_tokens": toks,
        "output_tps": toks / wall if wall else 0,
        "mean_request_s": (sum(r["elapsed_s"] for r in ok) / len(ok)) if ok else None,
        "accept_len": accept_len,
        "error": first_error,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
