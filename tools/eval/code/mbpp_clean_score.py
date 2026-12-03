#!/usr/bin/env python3
"""Score MBPP samples with a code-preserving extraction.

The stock mbpp_instruct filter prepends ``` and treats a leading `def`/`from`
as a language tag, stripping it. This scorer cuts at the first closing fence /
next task prompt, keeps the first code line, strips wrapping quotes, and then
uses lm_eval's official pass_at_1 executor.
"""
import json
import re
import sys

from lm_eval.tasks.mbpp.utils import pass_at_1


def clean(text: str) -> str:
    for marker in ["\n```", "\nYou are an expert Python programmer", "\n###"]:
        i = text.find(marker)
        if i != -1:
            text = text[:i]
    text = text.strip().lstrip("\"'")
    lines = text.splitlines()
    idx = None
    for i, line in enumerate(lines):
        if re.match(r"\s*(def |class |import |from |[A-Za-z_]\w*\s*=)", line):
            idx = i
            break
    if idx is not None:
        text = "\n".join(lines[idx:])
    text = text.strip()
    if text and text[0] in ("\"", "'"):
        text = text[1:].strip()
    if text and text[-1] in ("\"", "'"):
        text = text[:-1].strip()
    text = (
        text.replace("\\n", "\n")
        .replace('\\"', '"')
        .replace("\\'", "'")
        .replace("<br>", "\n")
    )
    return text


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: mbpp_clean_score.py <samples.jsonl> <out.json>")
    src, out = sys.argv[1], sys.argv[2]
    rows = [json.loads(line) for line in open(src) if line.strip()]
    refs, preds = [], []
    starts_code = 0
    for r in rows:
        code = clean(r["resps"][0][0])
        if re.match(r"\s*(def |class |import |from )", code):
            starts_code += 1
        refs.append("\n".join(r.get("doc", {}).get("test_list", [])))
        preds.append([code])
    score = pass_at_1(refs, preds)
    result = {
        "n": len(rows),
        "pass_at_1_cleaned": score,
        "starts_with_code": starts_code,
        "method": "first code block, preserve def/import, strip quotes, lm_eval MBPP pass_at_1",
        "source_samples": src,
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
