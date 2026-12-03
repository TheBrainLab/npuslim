#!/usr/bin/env bash
# dsv41_deploy/eval_lcb.sh — LiveCodeBench v6 全量 1,055（官方 prompt/提取/判分,
#   temp 0, max_tokens 8192, reasoning-effort=low, 900s 超时 — 同 GLM §3.2 协议）
# 用法: bash eval_lcb.sh <out_dir> [limit]
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh
OUT="${1:?usage: eval_lcb.sh <out_dir> [limit]}"
LIMIT="${2:-0}"

ssh -o BatchMode=yes "$MASTER_HOST" "docker exec dsv41_serve_master \
    env LCB_DIR=$DATA_LCB_DIR_CONT \
    python3 $PROBE_LCB_CONT \
    --api http://127.0.0.1:$EP_PORT/v1/chat/completions \
    --model $MODEL_ID \
    --out $OUT \
    --workers 32 --max-tokens 8192 --reasoning-effort low --timeout 900 --limit $LIMIT"
