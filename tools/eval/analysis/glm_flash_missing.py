#!/usr/bin/env python3
"""Compare the four newly-filled Flash axes: BF16 vs npuslim W4A8.

Reads the per-question JSONL files produced by eval_flash_missing_one.sh.
Reports n / accuracy / delta / paired discordant / exact McNemar p / 95% CI.
No scipy dependency.
"""
from __future__ import annotations

import json
import math
import os
import sys

OUT = os.environ.get("GLM53_OUT", "/path/to/glm53_deploy/outputs")


def load_jsonl(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return rows


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    if n <= 2000:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        return min(1.0, 2.0 * tail)
    # normal approximation with continuity correction
    z = (abs(b - c) - 1) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2))


def compare(map_bf16, map_w4a8):
    keys = sorted(set(map_bf16) & set(map_w4a8))
    n = len(keys)
    if not n:
        return {"n": 0}
    b = c = both = neither = 0
    for k in keys:
        x, y = int(map_bf16[k]), int(map_w4a8[k])
        if x and y:
            both += 1
        elif x and not y:
            b += 1
        elif y and not x:
            c += 1
        else:
            neither += 1
    acc_b = (both + b) / n
    acc_w = (both + c) / n
    delta = acc_w - acc_b
    # SE of paired difference
    se = math.sqrt(max((b + c) / (n * n) - ((b - c) ** 2) / (n ** 3), 0.0))
    lo, hi = delta - 1.96 * se, delta + 1.96 * se
    return {
        "n": n,
        "bf16": acc_b,
        "w4a8": acc_w,
        "delta_pp": round(delta * 100, 3),
        "ci95_pp": [round(lo * 100, 3), round(hi * 100, 3)],
        "discordant_bf16_only": b,
        "discordant_w4a8_only": c,
        "mcnemar_p": mcnemar_exact(b, c),
    }


def by_key(rows, key, val):
    d = {}
    for r in rows:
        k = r.get(key)
        if k is None:
            continue
        d[str(k)] = int(bool(r.get(val, 0)))
    return d


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else OUT
    specs = [
        ("MMLU-Pro full 12,032", "flash_{arm}_mmlufull.jsonl", "question_id", "correct"),
        ("LiveCodeBench v6 1,055", "flash_{arm}_lcb_summary_detail.jsonl", "question_id", "passed"),
        ("AIME 2026 30", "flash_{arm}_aime2026.jsonl", "idx", "correct"),
        ("HLE text-only 120", "flash_{arm}_hle120.jsonl", "id", "correct"),
    ]
    result = {"root": root, "benchmarks": {}}
    for name, pattern, key, val in specs:
        b = by_key(load_jsonl(os.path.join(root, pattern.format(arm="bf16"))), key, val)
        w = by_key(load_jsonl(os.path.join(root, pattern.format(arm="w4a8"))), key, val)
        result["benchmarks"][name] = compare(b, w)

    path = os.path.join(root, "flash_missing_compare.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    lines = ["# GLM-5.3-Flash: BF16 vs npuslim W4A8 (four new axes)", ""]
    lines.append("| benchmark | n | BF16 | W4A8 | Δ (pp) | 95% CI (pp) | discordant BF16-only / W4A8-only | McNemar p |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for name, r in result["benchmarks"].items():
        if not r.get("n"):
            lines.append(f"| {name} | 0 | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {name} | {r['n']} | {r['bf16']:.4f} | {r['w4a8']:.4f} | "
            f"{r['delta_pp']:+.3f} | [{r['ci95_pp'][0]:+.3f}, {r['ci95_pp'][1]:+.3f}] | "
            f"{r['discordant_bf16_only']} / {r['discordant_w4a8_only']} | {r['mcnemar_p']:.4g} |"
        )
    md = "\n".join(lines) + "\n"
    with open(os.path.join(root, "flash_missing_compare.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
