#!/usr/bin/env python3
"""Aggregate the four lcb_*_score.json files into a markdown table."""
from __future__ import annotations

import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("Qwen3-VL-32B-Instruct", "bf16_vl32b", "w4_vl32b"),
        ("Qwen3.8-27B", "bf16_qwen38", "w4_qwen38")]


def load(tag):
    p = f"{BASE}/lcb_{tag}_score.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    d["_tag"] = tag
    gen = f"{BASE}/lcb_{tag}.jsonl"
    if os.path.exists(gen):
        rows = [json.loads(l) for l in open(gen)]
        d["_gen_n"] = len(rows)
        d["_trunc_gen"] = sum(1 for r in rows if r.get("finish") == "length")
        d["_errors_gen"] = sum(1 for r in rows if r.get("error"))
        chars = [len(r.get("output", "")) for r in rows]
        d["_avg_chars"] = sum(chars) / max(1, len(chars))
    return d


def main():
    print("| 模型 | 臂 | pass@1 | n | 截断（生成） | 抽取失败 | 平均输出字符 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    out = {}
    for title, bf, w4 in ARMS:
        for arm, tag in (("BF16", bf), ("W4A8", w4)):
            d = load(tag)
            if not d:
                print(f"| {title} | {arm} | 待补 | | | | |")
                continue
            out[tag] = d
            print(f"| {title} | {arm} | **{d['passed']}/{d['n']} = {d['passed']/max(1,d['n'])*100:.2f}%** | "
                  f"{d['n']} | {d.get('_trunc_gen','?')} | {d.get('fallback_extract','?')} | {d.get('_avg_chars',0):.0f} |")
    # deltas
    print()
    print("| 模型 | BF16 pass@1 | W4A8 pass@1 | Δ |")
    print("|---|---:|---:|---:|")
    for title, bf, w4 in ARMS:
        a, b = out.get(bf), out.get(w4)
        if not a or not b:
            continue
        pa = a["passed"] / max(1, a["n"]) * 100
        pb = b["passed"] / max(1, b["n"]) * 100
        print(f"| {title} | {pa:.2f}% | {pb:.2f}% | {pb - pa:+.2f}pp |")
    with open(f"{BASE}/lcb_summary.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
