# tools/eval/patches

Patches applied to the **evaluation harness** (lm-eval / task `utils.py`),
separate from deployment/runtime patches in `tools/serve/patches/`.

| Patch | Target | Purpose |
|---|---|---|
| `patch_lm_eval_mbpp_utils.py` | `lm_eval/tasks/mbpp/utils.py` | offline `code_eval` metric + MBPP fence extraction |
| `patch_lm_eval_humaneval_fence.py` | `lm_eval/tasks/humaneval/utils.py` | HumanEval fence/chat-marker extraction |

All patches are idempotent, keep a `.bak_npuslim` backup, and accept an env
override for the target path. They are **not** deployment patches; do not move
them into `tools/serve/patches/`.
