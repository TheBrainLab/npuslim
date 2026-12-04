#!/usr/bin/env python3
"""Summarise C-Eval val (1,346) loglikelihood runs: subject macro-avg, level grouping, paired Δ."""
from __future__ import annotations

import json
import math
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("Qwen3-VL-32B-Instruct", "bf16_vl32b", "w4_vl32b"),
        ("Qwen3.8-27B", "bf16_qwen38", "w4_qwen38")]
TAGS = ["bf16_vl32b", "w4_vl32b", "bf16_qwen38", "w4_qwen38"]

LEVEL_RULES = [
    ("middle_school", "初中"),
    ("high_school", "高中"),
    ("college", "大学"),
]
COLLEGE = {"advanced_mathematics", "probability_and_statistics", "discrete_mathematics",
           "computer_network", "operating_system", "computer_architecture", "college_programming"}


def level_of(subject: str) -> str:
    for prefix, name in LEVEL_RULES:
        if subject.startswith(prefix):
            return name
    if subject in COLLEGE:
        return "大学"
    return "专业"


def load(tag):
    f = f"{BASE}/ceval_{tag}.jsonl"
    if not os.path.exists(f):
        return None
    per = {}
    for line in open(f):
        r = json.loads(line)
        key = (r["subject"], r["qid"])
        d = per.setdefault(key, {"subject": r["subject"], "gold": r["gold"], "ll": {}})
        if r.get("ll") is not None:
            d["ll"][r["letter"]] = r["ll"]
    # optional top-k fallback rows (one row per question, used when the echo path
    # could not complete the four letters for that question)
    tf = f.replace(".jsonl", "_topk.jsonl")
    if os.path.exists(tf):
        for line in open(tf):
            r = json.loads(line)
            key = (r["subject"], r["qid"])
            d = per.setdefault(key, {"subject": r["subject"], "gold": r["gold"], "ll": {}})
            if r.get("pred"):
                d["topk_pred"] = r["pred"]
                d["gold"] = r["gold"]
    rows = {}
    for key, d in per.items():
        # prefer the uniform top-k scoring (one request/question, identical path for
        # all four arms); the echo/prompt_logprobs run is kept for cross-validation
        if d.get("topk_pred"):
            pred = d["topk_pred"]
        elif len(d["ll"]) == 4:
            pred = max(d["ll"], key=d["ll"].get)
        else:
            continue
        rows[key] = {"subject": d["subject"], "gold": d["gold"], "pred": pred,
                     "correct": int(pred == d["gold"])}
    if not rows:
        return None
    subs = {}
    for r in rows.values():
        s = subs.setdefault(r["subject"], [0, 0])
        s[0] += r["correct"]
        s[1] += 1
    acc_by_sub = {k: v[0] / v[1] for k, v in subs.items()}
    return {"n": len(rows), "correct": sum(r["correct"] for r in rows.values()),
            "micro": sum(r["correct"] for r in rows.values()) / len(rows),
            "macro": sum(acc_by_sub.values()) / len(acc_by_sub),
            "by_subject": acc_by_sub, "subj_n": {k: v[1] for k, v in subs.items()},
            "rows": rows}


def paired(a, b):
    keys = sorted(set(a["rows"]) & set(b["rows"]))
    n = len(keys)
    b01 = sum(1 for k in keys if b["rows"][k]["correct"] and not a["rows"][k]["correct"])
    b10 = sum(1 for k in keys if a["rows"][k]["correct"] and not b["rows"][k]["correct"])
    delta = (b01 - b10) / n
    var = (b01 + b10 - (b10 - b01) ** 2 / n) / (n * n)
    ci = 1.96 * math.sqrt(max(var, 0.0))
    p = 1.0
    if b01 + b10:
        p = min(1.0, 2 * sum(math.comb(b01 + b10, i) for i in range(0, min(b01, b10) + 1)) / 2 ** (b01 + b10))
    return delta, ci, p, n, b01, b10


def level_acc(d, level):
    subs = [(s, acc) for s, acc in d["by_subject"].items() if level_of(s) == level]
    return sum(a for _, a in subs) / len(subs) if subs else float("nan")


def main():
    data = {t: load(t) for t in TAGS}
    lines = ["# C-Eval val（1,346 题，52 学科）· 5-shot answer-only", ""]
    lines += ["> **样本说明：本表是官方 val 切分的 1,346 题**（dev 260 用于 5-shot 示例）；"
              "官方 test 12,342 题标签不公开、只能提交榜单，因此这里的数字**不能与 C-Eval 榜单直接横比**。", ""]

    lines += ["| 模型 | 臂 | 学科宏平均（官方口径） | 微平均 | n |", "|---|---|---:|---:|---:|"]
    for title, bf, w4 in ARMS:
        for arm, tag in (("BF16", bf), ("W4A8", w4)):
            d = data.get(tag)
            if not d:
                lines.append(f"| {title} | {arm} | 运行中 | | |")
                continue
            lines.append(f"| {title} | {arm} | **{d['macro']*100:.2f}%** | {d['micro']*100:.2f}% | {d['n']} |")

    lines += ["", "| 模型 | BF16 | W4A8 | Δ（宏平均） | 95% CI | 配对 McNemar p | BF16-only | W4A8-only |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for title, bf, w4 in ARMS:
        a, b = data.get(bf), data.get(w4)
        if not (a and b):
            continue
        delta, ci, p, n, b01, b10 = paired(a, b)
        lines.append(f"| {title} | {a['macro']*100:.2f}% | {b['macro']*100:.2f}% | "
                     f"**{delta*100:+.2f}pp** | ±{ci*100:.2f}pp | {p:.3f} | {b10} | {b01} |")

    lines += ["", "## 按难度层（学科宏平均）", "", "| 层 | Qwen3-VL BF16 | Qwen3-VL W4A8 | Qwen3.8 BF16 | Qwen3.8 W4A8 |",
              "|---|---:|---:|---:|---:|"]
    cells = {}
    for title, bf, w4 in ARMS:
        for tag in (bf, w4):
            d = data.get(tag)
            if d:
                for lv in ("初中", "高中", "大学", "专业"):
                    cells[(title, tag, lv)] = level_acc(d, lv)
    vlf, vlw, qf, qw = ARMS[0][1], ARMS[0][2], ARMS[1][1], ARMS[1][2]
    for lv in ("初中", "高中", "大学", "专业"):
        row = [lv]
        for tag in (vlf, vlw, qf, qw):
            v = cells.get((ARMS[0][0] if tag in (vlf, vlw) else ARMS[1][0], tag, lv))
            row.append("—" if v is None or v != v else f"{v*100:.1f}%")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## 分学科 Δ（W4A8 − BF16，pp；仅列 |Δ| ≥ 2pp）", "",
              "| 学科 | n | Qwen3-VL Δ | Qwen3.8 Δ |", "|---|---:|---:|---:|"]
    for sub in sorted({s for t in TAGS if data.get(t) for s in data[t]["by_subject"]}):
        vd = qd = None
        if data.get(vlf) and data.get(vlw) and sub in data[vlf]["by_subject"] and sub in data[vlw]["by_subject"]:
            vd = (data[vlw]["by_subject"][sub] - data[vlf]["by_subject"][sub]) * 100
        if data.get(qf) and data.get(qw) and sub in data[qf]["by_subject"] and sub in data[qw]["by_subject"]:
            qd = (data[qw]["by_subject"][sub] - data[qf]["by_subject"][sub]) * 100
        n = (data.get(vlf) or data.get(qf) or {}).get("subj_n", {}).get(sub, 0)
        if (vd is not None and abs(vd) >= 2) or (qd is not None and abs(qd) >= 2):
            lines.append(f"| {sub} | {n} | " + ("—" if vd is None else f"{vd:+.1f}") + " | "
                         + ("—" if qd is None else f"{qd:+.1f}") + " |")

    report = "\n".join(lines) + "\n"
    open(f"{BASE}/ceval_summary.md", "w").write(report)
    json.dump({t: {k: v for k, v in (data[t] or {}).items() if k != "rows"} for t in TAGS if data.get(t)},
              open(f"{BASE}/ceval_summary.json", "w"), indent=1, ensure_ascii=False)
    # per-question predictions for the paired tests in update_docs.py
    for t in TAGS:
        if not data.get(t):
            continue
        json.dump({f"{k[0]}|{k[1]}": v["correct"] for k, v in data[t]["rows"].items()},
                  open(f"{BASE}/ceval_preds_{t}.json", "w"))
    print(report)


if __name__ == "__main__":
    main()
