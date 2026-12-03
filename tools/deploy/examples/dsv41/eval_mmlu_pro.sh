#!/usr/bin/env bash
# dsv41_deploy/eval_mmlu_pro.sh — MMLU-Pro 全量 12,032（协议同 GLM 系列 §2.4：
#   0-shot AISBench-style CoT, temp 0, max_tokens 2048, letter exact）
# 用法: bash eval_mmlu_pro.sh <out_dir> [limit]
#   out_dir 例: /mnt/slow/ylt/dsv41_eval/w8a8_baseline/mmlu_pro
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh
OUT="${1:?usage: eval_mmlu_pro.sh <out_dir> [limit]}"
LIMIT="${2:-0}"

ssh -o BatchMode=yes "$MASTER_HOST" "docker exec dsv41_serve_master \
    python3 $PROBE_MMLU_CONT \
    --api http://127.0.0.1:$EP_PORT/v1/chat/completions \
    --model $MODEL_ID \
    --data $DATA_MMLU_PRO_CONT \
    --out $OUT \
    --workers 32 --max-tokens 2048 --limit $LIMIT"
