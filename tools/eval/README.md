# tools/eval — shared evaluation probes

General evaluation scripts live here, grouped by domain:

- `common/`: paired statistics / result readers
- `datasets/`: benchmark dataset builders
- `text/`: MMLU-Pro, GPQA, AIME, GSM8K, ppl, HLE, G-MMLU, SimpleQA, IFBench
- `code/`: LCB, HumanEval, MBPP scoring/rescoring
- `multimodal/`: MMMU, OCRBench, DocVQA, MathVista
- `long_context/`: NIAH, RULER-hard, OneRuler, longform panel
- `agent_safety/`: BFCL, OR-Bench, StrongREJECT
- `performance/`: throughput/latency probes
- `qwen/`: Qwen-specific C-Eval, LCB regeneration, logprob analysis
- `aisbench/`: AISBench runner
- `analysis/`: paired tests, flip attribution, audits

All scripts are API-based. Data/output defaults use the shared
`/llm_infer_workspace/...` container layout; override them with CLI flags or the
corresponding environment variables (`QAD_DATA`, `LCB_DIR`, `OUT`, ...).
