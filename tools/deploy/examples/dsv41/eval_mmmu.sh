#!/usr/bin/env bash
# dsv41_deploy/eval_mmmu.sh — MMMU val 全量 900（官方 prompt/评分，30 学科）。
# 注意：需要完整 VL 服务（本部署未加 --language-model-only，vision 可用）。
# 两臂必须使用同一协议（协议差异对 DeepSeek 思考型模型的 MMMU 影响大，判分口径
# 先以 mslim 探针默认（答案字母生成）为准，跑通后再决定是否对齐 GLM 的 low/1024 口径）。
# 用法: bash eval_mmmu.sh <out_dir> [limit_per_subject]
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh
OUT="${1:?usage: eval_mmmu.sh <out_dir> [limit_per_subject]}"
LIMIT="${2:-0}"

ssh -o BatchMode=yes "$MASTER_HOST" "docker exec dsv41_serve_master \
    python3 $PROBE_MMMU_CONT \
    --base-url http://127.0.0.1:$EP_PORT/v1 \
    --model $MODEL_ID \
    --data-dir $DATA_MMMU_DIR_CONT \
    --out $OUT \
    --workers 16 --timeout 600 --limit-per-subject $LIMIT"
