#!/usr/bin/env python3
"""Local NIAH (RULER-style) probe for the Qwen BF16 / W4A8 arms.

Fork of glm52-qad/p2bcd/niah_probe.py (same needle/query/depth protocol, so numbers
are comparable with the earlier GLM runs) with two additions:
  * plain-text haystack support (wikitext_train.txt), and
  * --chars-per-token so the nominal 32K/128K targets can be matched to the real
    Qwen tokenizer (~4.4 chars/token instead of the 4.0 default of the GLM probe).

metric = the needle value string appears in the answer.
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.request

WIKITEXT = "/home/yult/llm_infer_workspace/ylt/glm52-qad/p2bcd_data/wikitext_train.txt"
CHARS_PER_TOKEN = 4.0
DEPTHS_SINGLE = [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95]
KEYS_MULTI = ["alpha", "beta", "gamma", "delta"]
DEPTHS_MULTI = [0.1, 0.35, 0.6, 0.9]

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_haystack(path: str) -> str:
    if path.endswith((".txt", ".md")):
        return open(path, encoding="utf-8", errors="ignore").read()
    try:
        import pandas as pd
        df = pd.read_parquet(path)
        col = "text" if "text" in df.columns else df.columns[0]
        return "\n".join(str(x) for x in df[col].tolist())
    except Exception as e:
        raise SystemExit(f"cannot load haystack {path}: {e!r}")


def post(url: str, payload: dict, timeout: int = 3600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def build_case(hay: str, n_chars: int, needles, depths, query: str) -> str:
    body = hay[:n_chars]
    out, prev = [], 0
    for (key, val), d in sorted(zip(needles, depths), key=lambda x: x[1]):
        pos = int(d * len(body))
        if pos <= prev:
            pos = min(prev + 1, len(body))
        out.append(body[prev:pos])
        out.append(f"\nOne of the special magic numbers for {key} is: {val}.\n")
        prev = pos
    out.append(body[prev:])
    text = "".join(out)
    return f"{text}\n\nQuestion: {query}\nAnswer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="65536,131072")
    ap.add_argument("--per-length", type=int, default=9,
                    help="single-key cases per length (multi-key gets per_length//3)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--chars-per-token", type=float, default=CHARS_PER_TOKEN)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    hay = load_haystack(WIKITEXT)
    print(f"[niah] haystack chars = {len(hay)}", flush=True)

    lengths = [int(x) for x in args.lengths.split(",")]
    results = []
    for L in lengths:
        n_chars = min(int(L * args.chars_per_token), len(hay))
        for i in range(args.per_length):
            depth = DEPTHS_SINGLE[i % len(DEPTHS_SINGLE)]
            key = f"{rng.randint(1000, 9999)}"
            val = str(rng.randint(100000, 999999))
            q = f"What is the special magic number for {key} mentioned in the provided text?"
            results.append({"length": L, "kind": "single", "key": key, "value": val,
                            "depth": depth, "prompt": build_case(hay, n_chars, [(key, val)], [depth], q)})
        for i in range(max(2, args.per_length // 3)):
            vals = {k: str(rng.randint(100000, 999999)) for k in KEYS_MULTI}
            ask = rng.choice(KEYS_MULTI)
            q = f"What is the special magic number for {ask} mentioned in the provided text?"
            results.append({"length": L, "kind": "multi", "key": ask, "value": vals[ask],
                            "depth": -1, "prompt": build_case(hay, n_chars, list(vals.items()), DEPTHS_MULTI, q)})

    summary = {}

    def one(rec):
        payload = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "messages": [{"role": "user", "content": rec["prompt"]}]}
        out = {k: v for k, v in rec.items() if k != "prompt"}
        try:
            resp = post(args.api, payload)
            ans = resp["choices"][0]["message"]["content"]
            out.update({"hit": int(rec["value"] in ans), "answer": ans.strip()[:200],
                        "prompt_chars": len(rec["prompt"])})
        except Exception as e:
            body = ""
            if hasattr(e, "read"):
                try:
                    body = e.read().decode()[:600]
                except Exception:
                    pass
            out.update({"hit": 0, "error": (repr(e) + " " + body)[:600]})
        return out

    from concurrent.futures import ThreadPoolExecutor, as_completed
    n_done = 0
    with open(args.out, "w") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, r) for r in results]
        for fut in as_completed(futs):
            r = fut.result()
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            k = f"L{r['length']}_{r['kind']}"
            s = summary.setdefault(k, {"n": 0, "hit": 0})
            s["n"] += 1
            s["hit"] += r["hit"]
            n_done += 1
            print(f"  [{n_done}/{len(results)}] {k} key={r['key']} hit={r['hit']}", flush=True)

    print("=== summary ===")
    for k, s in sorted(summary.items()):
        print(f"  {k}: {s['hit']}/{s['n']} = {s['hit'] / max(s['n'], 1):.3f}")
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump({"chars_per_token": args.chars_per_token, "per_length": args.per_length,
                   "max_tokens": args.max_tokens, "summary": summary}, f, indent=1)


if __name__ == "__main__":
    main()
