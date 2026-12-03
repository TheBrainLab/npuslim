#!/usr/bin/env bash
# dsv41_deploy/start_ep_ds41_v032_a2.sh — 官方 A2 colocated 配置（v0.32 教程 5.5 节对齐）
# 与 start_ep_ds41_v032.sh 的差异（用于排障 VL 崩溃，坑 #29）：
#   + VLLM_USE_V2_MODEL_RUNNER=1（官方 A2 用 V2；A3 版为 0）
#   + HCCL_INTRA_ROCE_ENABLE=1
#   - 移除 HCCL_OP_EXPANSION_MODE=AIV（崩溃点：AIV 向量核 AllGather 越界）
#   + --async-scheduling
#   - --enable-ep-weight-filter（A3 专用）
#   + additional_config: enable_cpu_binding/flashcomm1/shared_expert_dp
#   + engram dp_shared_memory=true（需 --ipc=host）
set -euo pipefail

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_IF_IP="${HCCL_IF_IP:?}"
export GLOO_SOCKET_IFNAME="${NIC_NAME:?}"
export TP_SOCKET_IFNAME="${NIC_NAME:?}"
export HCCL_SOCKET_IFNAME="${NIC_NAME:?}"

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ACL_OP_INIT_MODE=1

export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600

export VLLM_PREFIX_CACHE_RETENTION_INTERVAL=4096
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

if [ $# -ne 3 ]; then
    echo "Usage: $0 <node_rank> <total_dp_size> <master_ip>"; exit 1
fi
NODE_RANK=$1
TOTAL_DP_SIZE=$2
MASTER_IP=$3

log_ip="${HOST_IP:?HOST_IP not set}"
LOG_FILE="./log/${log_ip}_node${NODE_RANK}_$(date +%Y%m%d_%H%M).log"
mkdir -p "./log"; rm -f "./log/${log_ip}_node${NODE_RANK}"* 2>/dev/null || true

VLLM_ARGS=(
    "${MODEL_PATH:?MODEL_PATH not set}"
    --host 0.0.0.0
    --port "${EP_PORT:?EP_PORT not set}"
    --max-model-len "${MAX_MODEL_LEN:?MAX_MODEL_LEN not set}"
    --data-parallel-size "$TOTAL_DP_SIZE"
    --data-parallel-size-local "${EP_DP_SIZE_LOCAL:?EP_DP_SIZE_LOCAL not set}"
    --data-parallel-rpc-port 12321
    --tensor-parallel-size "${TP_SIZE:?TP_SIZE not set}"
    --enable-expert-parallel
    --seed 1024
    --served-model-name "${MODEL_ID:?MODEL_ID not set}"
    --tokenizer-mode deepseek_v41
    --tool-call-parser deepseek_v41
    --reasoning-parser deepseek_v41
    --enable-auto-tool-choice
    --safetensors-load-strategy lazy
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}'
    --max-num-seqs 32
    --max-num-batched-tokens 8192
    --trust-remote-code
    --quantization ascend
    --gpu-memory-utilization "${GPU_MEM_UTIL:?GPU_MEM_UTIL not set}"
    --block-size 128
    --enable-chunked-prefill
    --enable-prefix-caching
    --async-scheduling
    --speculative-config '{"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": true}'
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
    --engram-config '{"cpu_offload": true, "dp_shared_memory": true}'
    --additional-config '{"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, "enable_cpu_binding": true, "enable_flashcomm1": true, "enable_shared_expert_dp": true}'
)

if [ "$NODE_RANK" -eq 0 ]; then
    echo "=== MASTER node ${NODE_RANK} (A2 mode) -> ${LOG_FILE} ==="
    VLLM_ARGS+=(--api-server-count 1 --data-parallel-address "$MASTER_IP")
else
    echo "=== WORKER node ${NODE_RANK} (A2 mode) -> ${LOG_FILE} ==="
    VLLM_ARGS+=(--headless --data-parallel-start-rank "$NODE_RANK" --data-parallel-address "$MASTER_IP")
fi

vllm serve "${VLLM_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
