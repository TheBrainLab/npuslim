#!/usr/bin/env bash
# dsv41_deploy/check_baseline.sh — 服务健康检查 + 冒烟对话
# 用法: bash check_baseline.sh
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh

echo "== 容器状态 =="
ssh -o BatchMode=yes "$MASTER_HOST" "docker ps --filter name=dsv41_serve_master --format '{{.Names}} {{.Status}}'"
ssh -o BatchMode=yes "$WORKER_HOST" "docker ps --filter name=dsv41_serve_worker --format '{{.Names}} {{.Status}}'" 2>/dev/null || true

echo "== NPU 占用 =="
for h in "$MASTER_HOST" "$WORKER_HOST"; do
    echo "--- $h"
    ssh -o BatchMode=yes "$h" "npu-smi info 2>/dev/null | grep -E '9392|HBM-Usage|/ 65536' | head -4"
done

echo "== HTTP 健康 =="
ssh -o BatchMode=yes "$MASTER_HOST" "curl -s -m 5 http://127.0.0.1:$EP_PORT/v1/models | head -c 300; echo"

echo "== 冒烟对话 =="
ssh -o BatchMode=yes "$MASTER_HOST" "curl -s -m 120 http://127.0.0.1:$EP_PORT/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{\"model\": \"$MODEL_ID\", \"messages\": [{\"role\": \"user\", \"content\": \"1+1=? 只回答数字\"}], \"max_tokens\": 64, \"temperature\": 0}' | head -c 600; echo"
