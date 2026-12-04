#!/usr/bin/env python3
"""Wikitext perplexity probe — window 2048 tokens, prompt-only NLL via
/v1/completions with prompt_token_ids + echo (both arms use identical
tokenization/windowing, so Δ is valid across arms).

Usage:
  python3 ppl_probe.py --api http://HOST:PORT/v1/completions \
      --model NAME --tokenizer-dir /path/to/model_dir \
      --text wikitext_slice.txt --out out.jsonl [--window 2048]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request


def post(api, payload, timeout=600):
    req = urllib.request.Request(api, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def extract_logprobs(resp):
    """Return (n_slots, sum_logprob, n_valid) for the echoed tokens."""
    ch = resp["choices"][0]
    lp = ch.get("logprobs") or {}
    if "token_logprobs" in lp:  # OpenAI legacy format
        lps = lp["token_logprobs"]        # first (no-context) token may be None
    elif "tokens" in lp and isinstance(lp["tokens"], list) and \
            lp["tokens"] and isinstance(lp["tokens"][0], dict):
        lps = [t.get("logprob") for t in lp["tokens"]]
    elif ch.get("prompt_logprobs") is not None:
        pl = ch["prompt_logprobs"]
        lps = [(next(iter(d.values()))["logprob"] if isinstance(d, dict) and d else None)
               for d in pl]
    else:
        raise RuntimeError(f"unrecognized logprob shape: choice_keys={list(ch.keys())}, "
                           f"logprobs={str(lp)[:200]}")
    vals = [x for x in lps if x is not None]
    return len(lps), sum(vals), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # in-container dependency
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=True)

    text = open(args.text, encoding="utf-8").read()
    ids = tok.encode(text)
    n_full = len(ids) // args.window
    windows = [ids[i * args.window:(i + 1) * args.window] for i in range(n_full)]
    if args.limit:
        windows = windows[: args.limit]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    print(f"[ppl] tokens={len(ids)} windows={len(windows)} (window={args.window})", flush=True)

    results = []
    for i, w in enumerate(windows):
        t0 = time.time()
        payload = {
            "model": args.model,
            "prompt": w,  # flat token-id list (OpenAI legacy semantics)
            "max_tokens": 1,
            "echo": True,
            "logprobs": 1,
            "temperature": 0,
        }
        try:
            resp = post(args.api, payload)
            n, s, k = extract_logprobs(resp)
            if n < 100 or k < n * 0.9:
                raise RuntimeError(f"logprobs coverage too low: {k}/{n}")
            nll = -s / max(k, 1)
            ppl = math.exp(min(nll, 50))
            results.append({"window": i, "n_tokens": n, "nll": nll, "ppl": ppl,
                            "elapsed_s": round(time.time() - t0, 2)})
            print(f"  win{i}: n={n} ppl={ppl:.4f} ({results[-1]['elapsed_s']}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            results.append({"window": i, "error": repr(exc)})
            print(f"  win{i}: ERROR {exc!r}", flush=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            raise

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    toks = [r["n_tokens"] for r in results if "n_tokens" in r]
    total_tokens = sum(toks)
    mean_nll = sum(-r["nll"] * r["n_tokens"] for r in results
                   if "nll" in r) / total_tokens
    win_mean = math.exp(sum(math.log(r["ppl"]) for r in results if "ppl" in r)
                        / len(results))
    print(f"=== WIKITEXT ppl: win_mean={win_mean:.4f} "
          f"corpus={math.exp(-mean_nll):.4f} tokens={total_tokens} windows={len(results)}")


if __name__ == "__main__":
    main()
