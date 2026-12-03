#!/usr/bin/env bash
# dsv41_deploy/serve_worker.sh — 在 worker 节点(worker.example, 等空闲)起 W8A8 基线 worker
# 用法: bash serve_worker.sh          （等 106 空闲后执行；必须先于/伴随 master 启动）
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh

ssh -o BatchMode=yes "$WORKER_HOST" "
    docker rm -f dsv41_serve_worker 2>/dev/null
    docker run -d --name dsv41_serve_worker --net=host --ipc=host --privileged=true \
        --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 \
        --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 \
        --device /dev/davinci6 --device /dev/davinci7 \
        --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v $WS:/ws -v /mnt/slow:/mnt/slow \
        $NPU_MOUNTS \
        --shm-size=64g \
        $DSV_IMAGE bash -c '
        export MODEL_PATH=$MODEL_BASELINE_CONT
        export NIC_NAME=$NIC_NAME
        export HCCL_IF_IP=$WORKER_HOST
        export GLOO_SOCKET_IFNAME=$NIC_NAME TP_SOCKET_IFNAME=$NIC_NAME HCCL_SOCKET_IFNAME=$NIC_NAME
        export HOST_IP=$WORKER_HOST
        export EP_PORT=$EP_PORT MAX_MODEL_LEN=$MAX_MODEL_LEN
        export TP_SIZE=$TP_SIZE TOTAL_DP_SIZE=$TOTAL_DP_SIZE EP_DP_SIZE_LOCAL=$EP_DP_SIZE_LOCAL
        export GPU_MEM_UTIL=$GPU_MEM_UTIL MODEL_ID=$MODEL_ID
        bash $SERVE_SCRIPT 1 $TOTAL_DP_SIZE $MASTER_HOST
    '
"
echo "[worker] started (headless, joins $MASTER_HOST:$EP_PORT)"
