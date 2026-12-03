#!/usr/bin/env python3
"""Re-score MBPP samples with a marker-truncation protocol.

Some models emit `[END]` / `</think>` / repeated `[BEGIN]` blocks after the
first function. lm_eval's mbpp task only stops at `[DONE]`, so the raw pass@1
is polluted. This script truncates at those markers and re-executes the tests.
"""
import glob
import json
import sys

from lm_eval.tasks.mbpp import utils

MARKERS = ["[END]", "</think>", "[BEGIN]", "[DONE]", "```", "<|", "\nMETADATA", "\n###"]


def truncate(text: str) -> str:
    cut = len(text)
    for m in MARKERS:
        i = text.find(m)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].rstrip()


def score(rows, cut):
    ok = 0
    for r in rows:
        resp = r["resps"][0][0]
        if cut:
            resp = truncate(resp)
        code = utils._extract_mbpp_code_1010b(resp)
        ref = r.get("target") or "\n".join(r.get("doc", {}).get("test_list", []))
        try:
            v = utils.pass_at_1([ref], [[code]])
        except Exception:
            v = 0.0
        ok += int(v >= 0.5)
    return ok, len(rows)


if __name__ == "__main__":
    paths = []
    for pat in sys.argv[1:]:
        paths.extend(sorted(glob.glob(pat)))
    for p in paths:
        rows = [json.loads(line) for line in open(p) if line.strip()]
        r_ok, n = score(rows, False)
        t_ok, _ = score(rows, True)
        print(f"{p}\nn={n} raw={r_ok}/{n}={r_ok/n:.4f} truncated={t_ok}/{n}={t_ok/n:.4f}")
