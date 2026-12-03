#!/usr/bin/env bash
# dsv41_deploy/stop_all.sh — 停掉两节点的基线服务容器
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh
ssh -o BatchMode=yes "$MASTER_HOST" "docker rm -f dsv41_serve_master 2>/dev/null" || true
ssh -o BatchMode=yes "$WORKER_HOST" "docker rm -f dsv41_serve_worker 2>/dev/null" || true
echo stopped
