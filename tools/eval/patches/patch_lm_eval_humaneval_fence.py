#!/usr/bin/env python3
"""Patch lm_eval's HumanEval build_predictions for chat-style code answers.

Raw-completion scoring of Instruct models is polluted by Markdown fences,
thinking tags and chat markers. This patch reproduces the 0908 fence-extraction
protocol in ``lm_eval/tasks/humaneval/utils.py``:

- if the completion contains a fenced block, keep the block body;
- otherwise strip a leading/trailing fence;
- if the result already contains ``def <entry_point>``, do not prepend the
  original prompt; otherwise keep the stock ``prompt + completion`` behavior.

Idempotent: re-running is a NO-OP. Target path can be overridden with
``LM_EVAL_HUMANEVAL_UTILS``.
"""
import glob
import os
import shutil
import sys
from pathlib import Path

TARGET_GLOB = os.environ.get(
    "LM_EVAL_HUMANEVAL_UTILS",
    "/usr/local/python3*/lib/python3*/site-packages/lm_eval/tasks/humaneval/utils.py",
)
MARKER = "_clean_chat_code"

OLD = '''def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[doc["prompt"] + r for r in resp] for resp, doc in zip(resps, docs)]'''

NEW = '''import re

FENCE = chr(96) * 3


def _clean_chat_code(r: str) -> str:
    m = re.search(FENCE + r"(?:python|py)?\\s*\\n(.*?)" + FENCE, r, re.S)
    if m:
        return m.group(1)
    r = r.lstrip()
    if r.startswith(FENCE):
        r = r[3:]
        if r.lower().startswith("python"):
            r = r[6:]
        if r.rstrip().endswith(FENCE):
            r = r.rstrip()[:-3]
    return r


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    out = []
    for resp, doc in zip(resps, docs):
        ep = doc.get("entry_point")
        row = []
        for r in resp:
            c = _clean_chat_code(r)
            if ep and (("def " + ep) in c):
                row.append(c)
            else:
                row.append(doc["prompt"] + c)
        out.append(row)
    return out'''


def main() -> int:
    targets = sorted(glob.glob(TARGET_GLOB))
    if not targets:
        print(f"SKIP (target not found): {TARGET_GLOB}")
        return 0

    for target in targets:
        path = Path(target)
        try:
            src = path.read_text()
        except OSError as exc:
            print(f"SKIP (unreadable): {path} ({exc})")
            continue

        if MARKER in src and "def build_predictions" in src:
            print(f"NO-OP (already patched): {path}")
            continue
        if OLD not in src:
            print(f"ERROR (build_predictions pattern not found): {path}")
            return 1

        backup = path.with_suffix(path.suffix + ".bak_npuslim")
        if not backup.exists():
            shutil.copy2(path, backup)

        path.write_text(src.replace(OLD, NEW, 1))
        print(f"PATCHED: {path} (backup: {backup})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
