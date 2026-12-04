#!/usr/bin/env bash
# dsv41_deploy/serve_master.sh — 在 master 节点(master.example)起官方 W8A8 基线服务
# 用法: bash serve_master.sh           （在任意节点执行，内部 ssh 到 master）
set -euo pipefail
cd "$(dirname "$0")"; source ./common.sh

ssh -o BatchMode=yes "$MASTER_HOST" "
    docker rm -f dsv41_serve_master 2>/dev/null
    docker run -d --name dsv41_serve_master --net=host --ipc=host --privileged=true \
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
        export HCCL_IF_IP=$MASTER_HOST
        export GLOO_SOCKET_IFNAME=$NIC_NAME TP_SOCKET_IFNAME=$NIC_NAME HCCL_SOCKET_IFNAME=$NIC_NAME
        export HOST_IP=$MASTER_HOST
        export EP_PORT=$EP_PORT MAX_MODEL_LEN=$MAX_MODEL_LEN
        export TP_SIZE=$TP_SIZE TOTAL_DP_SIZE=$TOTAL_DP_SIZE EP_DP_SIZE_LOCAL=$EP_DP_SIZE_LOCAL
        export GPU_MEM_UTIL=$GPU_MEM_UTIL MODEL_ID=$MODEL_ID
        bash $SERVE_SCRIPT 0 $TOTAL_DP_SIZE $MASTER_HOST
    '
"
echo "[master] started; log: $MASTER_HOST:./log/${MASTER_HOST}_node0_*.log (container 内) / docker logs dsv41_serve_master"
