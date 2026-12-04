#!/usr/bin/env python3
"""wikitext-2 word perplexity over a running vLLM completions API.

Ports the lm_eval wikitext preprocessing / document-level rolling loglikelihood
to HTTP so a remote service (e.g. Qwen3.8-Flash-Next W4A8 on another node) can be
measured without loading the model locally.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wikitext_detokenizer(string: str) -> str:
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r"\"\s*([^\"]*?)\s*\"", r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")
    return string


@dataclass
class Result:
    sum_logprob: float
    words: int
    windows: int


def request_logprobs(api: str, model: str, prompt: str, timeout: int = 600) -> float:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": 1,
        "echo": True,
    }
    req = urllib.request.Request(
        api, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"HTTP {exc.code} for prompt_len={len(prompt)}: {body}") from exc
    tlps = data["choices"][0]["logprobs"]["token_logprobs"]
    # echo layout: [null, prompt_lp_1, ..., prompt_lp_N, generated_lp]
    prompt_lps = tlps[1:-1]
    if not prompt_lps or any(x is None for x in prompt_lps):
        # Some runtimes omit the trailing generated token from the list.
        prompt_lps = [x for x in tlps if x is not None]
        if prompt_lps:
            prompt_lps = prompt_lps[:-1]
    if not prompt_lps or any(x is None for x in prompt_lps):
        raise RuntimeError(f"unexpected logprobs layout: {tlps[:5]} ...")
    return float(sum(prompt_lps))


def evaluate_page(page, tokenizer, api, model, window, executor, timeout):
    detok = wikitext_detokenizer(page)
    ids = tokenizer(detok)["input_ids"]
    words = len(re.split(r"\s+", page))
    if not ids:
        return Result(0.0, words, 0)
    futures = []
    for i in range(0, len(ids), window):
        chunk = ids[i : i + window]
        prompt = tokenizer.decode(chunk)
        futures.append(
            executor.submit(request_logprobs, api, model, prompt, timeout)
        )
    total = sum(f.result() for f in futures)
    return Result(total, words, len(futures))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    pages = json.load(open(args.pages))
    if args.limit:
        pages = pages[: args.limit]
    print(f"[ppl] {len(pages)} pages, window={args.window}, concurrency={args.concurrency}", flush=True)

    t0 = time.time()
    all_sum = 0.0
    all_words = 0
    total_windows = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for idx, page in enumerate(pages):
            r = evaluate_page(page, tok, args.api, args.model, args.window, ex, args.timeout)
            all_sum += r.sum_logprob
            all_words += r.words
            total_windows += r.windows
            if (idx + 1) % 5 == 0 or idx == len(pages) - 1:
                ppl_now = math.exp(-all_sum / max(all_words, 1))
                print(
                    f"[ppl] pages {idx+1}/{len(pages)} windows={total_windows} "
                    f"ppl={ppl_now:.4f} elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    word_ppl = math.exp(-all_sum / max(all_words, 1))
    out = {
        "pages": len(pages),
        "windows": total_windows,
        "words": all_words,
        "sum_logprob": all_sum,
        "word_perplexity": word_ppl,
        "elapsed_s": round(time.time() - t0, 1),
        "window": args.window,
        "protocol": "wikitext-2-raw-v1 validation 60 pages, document-level rolling, word perplexity",
    }
    print("\n=== RESULT ===")
    print(json.dumps(out, indent=1))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
