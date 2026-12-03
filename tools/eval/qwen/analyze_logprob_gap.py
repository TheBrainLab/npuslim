#!/usr/bin/env python3
"""Why do the logprob-style benchmarks lose 1-1.6pp? Margin / entropy analysis.

Uses the per-question option logprobs that the MMLU-Pro single-letter and C-Eval
answer-only runs already stored:

  * gold margin   m = ll(gold) - max(ll over the other options)   (m > 0 <=> correct)
  * max prob      p1 = softmax over options, top value
  * entropy       H over options (nats)

Questions answered:
  1. Does W4A8 shift the whole distribution (flatter = higher H, lower p1)?
  2. Or does it reorder only near the decision boundary (flips at small m)?
  3. How well do the per-question margins agree (Spearman) across arms?
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CORE5 = os.environ.get("QWEN_EVAL_CORE5", "/path/to/qwen_w4a8/eval_core5")
CEVAL = BASE
MMLU_LETTERS = list("ABCDEFGHIJKLMNOP")


def softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def stats(vals):
    if not vals:
        return {}
    a = np.asarray(vals, dtype=float)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def load_mmlu(tag):
    out = {}
    for f in (f"{CORE5}/mmlupro_letter_{tag}_dedup.jsonl",):
        if not os.path.exists(f):
            continue
        for line in open(f):
            r = json.loads(line)
            top = r.get("top") or {}
            ll = {}
            for k, v in top.items():
                if len(k) == 1 and k in MMLU_LETTERS:
                    ll[k] = float(v)
            if len(ll) >= 2 and r.get("answer") in ll:
                out[r["question_id"]] = {"gold": r["answer"], "ll": ll}
    return out


def load_ceval(tag):
    out = {}
    f = f"{CEVAL}/ceval_{tag}_topk.jsonl"
    if not os.path.exists(f):
        return out
    for line in open(f):
        r = json.loads(line)
        sc = r.get("scores") or {}
        if len(sc) == 4 and r.get("gold") in sc:
            out[(r["subject"], r["qid"])] = {"gold": r["gold"], "ll": sc, "pred": r.get("pred")}
    return out


def analyse(name, bf, w4):
    keys = sorted(set(bf) & set(w4), key=str)
    rows = []
    for k in keys:
        g = bf[k]["gold"]
        if g != w4[k]["gold"]:
            continue
        lb, lw = bf[k]["ll"], w4[k]["ll"]
        letters = [L for L in lb if L in lw]
        if g not in letters or len(letters) < 2:
            continue

        def margin(ll):
            others = [ll[L] for L in letters if L != g]
            return ll[g] - max(others)

        def pack(ll):
            v = [ll[L] for L in letters]
            p = softmax(v)
            top = max(p)
            H = -sum(pi * math.log(pi) for pi in p if pi > 0)
            return top, H

        mb, mw = margin(lb), margin(lw)
        p1b, Hb = pack(lb)
        p1w, Hw = pack(lw)
        # use the recorded argmax prediction for accuracy (matches the summary table);
        # margins are only used for the ranking/boundary analysis
        cb = int(bf[k].get("pred") == g) if bf[k].get("pred") else int(mb > 0)
        cw = int(w4[k].get("pred") == g) if w4[k].get("pred") else int(mw > 0)
        rows.append({"key": k, "gold": g, "mb": mb, "mw": mw, "p1b": p1b, "p1w": p1w,
                     "Hb": Hb, "Hw": Hw, "cb": cb, "cw": cw})

    n = len(rows)
    accb = sum(r["cb"] for r in rows) / n
    accw = sum(r["cw"] for r in rows) / n
    b10 = [r for r in rows if r["cb"] and not r["cw"]]   # BF16 right -> W4 wrong
    b01 = [r for r in rows if r["cw"] and not r["cb"]]   # BF16 wrong -> W4 right

    buckets = [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9)]
    bk = []
    for lo, hi in buckets:
        sel_b10 = [r for r in b10 if lo <= r["mb"] < hi]
        sel_all = [r for r in rows if lo <= r["mb"] < hi]
        bk.append({"range": f"{lo:g}-{'inf' if hi > 1e8 else f'{hi:g}'}",
                   "n": len(sel_all),
                   "b10": len(sel_b10),
                   "rate": len(sel_b10) / max(1, len(sel_all)) * 100})

    return {
        "n": n, "acc_bf16": accb, "acc_w4": accw, "delta_pp": (accw - accb) * 100,
        "b10": len(b10), "b01": len(b01),
        "margin_bf16": stats([r["mb"] for r in rows]),
        "margin_w4": stats([r["mw"] for r in rows]),
        "p1_bf16": float(np.mean([r["p1b"] for r in rows])),
        "p1_w4": float(np.mean([r["p1w"] for r in rows])),
        "H_bf16": float(np.mean([r["Hb"] for r in rows])),
        "H_w4": float(np.mean([r["Hw"] for r in rows])),
        "spearman": spearman([r["mb"] for r in rows], [r["mw"] for r in rows]),
        "b10_margin_median": float(np.median([r["mb"] for r in b10])) if b10 else float("nan"),
        "b10_share_margin_lt1": sum(1 for r in b10 if r["mb"] < 1.0) / max(1, len(b10)),
        "b10_share_margin_ge2": sum(1 for r in b10 if r["mb"] >= 2.0) / max(1, len(b10)),
        "buckets": bk,
        "base_share_lt1": sum(1 for r in rows if r["cb"] and r["mb"] < 1.0) / max(1, sum(1 for r in rows if r["cb"])),
        "base_share_ge2": sum(1 for r in rows if r["cb"] and r["mb"] >= 2.0) / max(1, sum(1 for r in rows if r["cb"])),
        "mean_drop_all": float(np.mean([r["mb"] - r["mw"] for r in rows])),
        "mean_drop_b10": float(np.mean([r["mb"] - r["mw"] for r in b10])) if b10 else float("nan"),
    }


def main():
    out = {}
    models = [("vl32b", "Qwen3-VL-32B"), ("qwen38", "Qwen3.8-27B")]
    for tag, title in models:
        for bench, loader in (("C-Eval 字母", load_ceval),):
            bf = loader(f"bf16_{tag}")
            w4 = loader(f"w4_{tag}")
            if not bf or not w4:
                continue
            out[f"{title}|{bench}"] = analyse(bench, bf, w4)

    lines = ["# 为什么 logprob 口径会掉 1–1.6pp？（margin / entropy 分析）", "",
             "> 数据：C-Eval val 1,346 的逐题四选项 logprob（`ceval_*_topk.jsonl`，softmax 归一化正常，sum≈1）。"
             "gold margin = ll(正确答案) − max(ll(其它选项))，>0 即答对。"
             "MMLU-Pro 单字母的存储 top-k 值未归一化（sum exp≈2e-9，argmax 仍有效但 margin 无意义），故不纳入本分析。", ""]

    lines += ["| 模型 / 基准 | n | accuracy(BF16→W4) | Δ | 平均 top1 概率 | 平均熵 | margin 中位数 | Spearman(margin) |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for k, d in out.items():
        lines.append(f"| {k} | {d['n']} | {d['acc_bf16']*100:.2f}% → {d['acc_w4']*100:.2f}% | "
                     f"{d['delta_pp']:+.2f}pp | {d['p1_bf16']:.3f} → {d['p1_w4']:.3f} | "
                     f"{d['H_bf16']:.3f} → {d['H_w4']:.3f} ({(d['H_w4']-d['H_bf16'])*1000:+.1f}m) | "
                     f"{d['margin_bf16']['median']:.2f} → {d['margin_w4']['median']:.2f} | {d['spearman']:.3f} |")

    lines += ["", "## 翻转题的 BF16 margin 分布（BF16 对 → W4A8 错）", "",
              "| 模型 / 基准 | 翻转数 | margin 中位数 | margin<1 nat 占比 | margin≥2 nats 占比 |",
              "|---|---:|---:|---:|---:|"]
    for k, d in out.items():
        lines.append(f"| {k} | {d['b10']} | {d['b10_margin_median']:.2f} | "
                     f"{d['b10_share_margin_lt1']*100:.0f}% | {d['b10_share_margin_ge2']*100:.0f}% |")

    lines += ["", "## 边界富集：翻转题 vs 全部答对题", "",
              "| 模型 / 基准 | margin<1 占翻转题 | margin<1 占全部答对题 | 富集倍数 | 平均 margin 下降（全部） | 平均 margin 下降（翻转题） |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, d in out.items():
        enr = (d["b10_share_margin_lt1"] / d["base_share_lt1"]) if d["base_share_lt1"] else float("nan")
        lines.append(f"| {k} | {d['b10_share_margin_lt1']*100:.0f}% | {d['base_share_lt1']*100:.0f}% | "
                     f"{enr:.1f}× | {d['mean_drop_all']:.2f} nat | {d['mean_drop_b10']:.2f} nat |")

    lines += ["", "## 按 BF16 margin 分桶的翻转率", "",
              "| 模型 / 基准 | margin 区间 | 题数 | 翻转数 | 翻转率 |", "|---|---|---:|---:|---:|"]
    for k, d in out.items():
        for b in d["buckets"]:
            lines.append(f"| {k} | {b['range']} | {b['n']} | {b['b10']} | {b['rate']:.1f}% |")

    report = "\n".join(lines) + "\n"
    open(f"{BASE}/logprob_gap_analysis.md", "w").write(report)
    json.dump(out, open(f"{BASE}/logprob_gap_analysis.json", "w"), indent=1)
    print(report)


if __name__ == "__main__":
    main()
