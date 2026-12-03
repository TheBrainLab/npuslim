#!/usr/bin/env python3
"""Small fixed decode-throughput benchmark: 8 concurrent 256-token generations."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

HAY = "/home/yult/llm_infer_workspace/ylt/glm52-qad/p2bcd_data/wikitext_train.txt"


def post(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt-chars", type=int, default=6600)
    args = ap.parse_args()

    prompt = open(HAY).read()[: args.prompt_chars] + "\n\nContinue the text above."

    def one(_):
        return post(args.api, {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                               "ignore_eos": True,
                               "chat_template_kwargs": {"enable_thinking": False},
                               "messages": [{"role": "user", "content": prompt}]})

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(one, range(args.concurrency)))
    dt = time.time() - t0
    total = args.concurrency * args.max_tokens
    out = {"concurrency": args.concurrency, "max_tokens": args.max_tokens,
           "seconds": round(dt, 2), "tok_s": round(total / dt, 1),
           "tok_s_per_stream": round(total / dt / args.concurrency, 1)}
    print(json.dumps(out))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
