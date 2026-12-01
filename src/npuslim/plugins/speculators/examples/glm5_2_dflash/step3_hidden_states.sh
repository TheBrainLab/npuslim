#!/usr/bin/env bash
# Step 3. Extract GLM-5.2 hidden states.
# Hosts are grouped into tensor-parallel replicas of TENSOR_PARALLEL_SIZE.
# Stored layers are 1, 17, 33, 49, 65, 78. The last slice is the final residual.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DATA_DIR HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
load_hosts
TP=${TENSOR_PARALLEL_SIZE:-16}
NPROC=${NPROC_PER_NODE:-8}
GROUP=$((TP / NPROC))
if (( ${#NODES[@]} % GROUP != 0 )); then
  die "HOSTFILE length must be a multiple of TENSOR_PARALLEL_SIZE / NPROC_PER_NODE"
fi
WORLD=$(( ${#NODES[@]} / GROUP ))
MAX_SAMPLES=${MAX_SAMPLES:-1420906}
mkdir -p "${DATA_DIR}/hidden_states" "${DATA_DIR}/logs"

pids=()
for ((rank = 0; rank < WORLD; rank++)); do
  head=${NODES[$((rank * GROUP))]}
  port=$(( ${PORT_BASE:-18400} + rank ))
  ray_port=$(( ${RAY_PORT_BASE:-19400} + rank ))
  for ((j = 0; j < GROUP; j++)); do
    host=${NODES[$((rank * GROUP + j))]}
    if [[ ${j} -eq 0 ]]; then
      ssh_bash "${host}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${host}
ray start --head --port=${ray_port} --node-ip-address=${host} --num-cpus=16 --resources='{"NPU": ${NPROC}}'
EOF
    else
      ssh_bash "${host}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${host}
ray start --address=${head}:${ray_port} --node-ip-address=${host} --num-cpus=16 --resources='{"NPU": ${NPROC}}'
EOF
    fi
  done
  ssh_bash "${head}" <<EOF &
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${head}
export RAY_ADDRESS=${head}:${ray_port}
setsid ${PY} "${REPO_ROOT}/scripts/launch_vllm.py" train "${MODEL_PATH}" \
  --target-layer-ids 1 17 33 49 65 78 \
  --include-last-layer \
  --trust-remote-code \
  --provenance-dir "${DATA_DIR}" \
  --no-hash-checkpoints \
  -- --tensor-parallel-size ${TP} \
     --distributed-executor-backend ray \
     ${QUANTIZATION:+--quantization ${QUANTIZATION}} \
     --enable-expert-parallel \
     --trust-remote-code \
     --max-model-len 8192 \
     --host 0.0.0.0 --port ${port} \
  > "${DATA_DIR}/logs/vllm_hs_${rank}.log" 2>&1 < /dev/null &
for _ in \$(seq 1 360); do
  curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${port}/health" >/dev/null && break
  sleep 10
done
curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${port}/health" >/dev/null
cd "${REPO_ROOT}"
${PY} -m speculators generate-offline-data \
  --model "${MODEL_PATH}" \
  --endpoint "http://127.0.0.1:${port}/v1" \
  --preprocessed-data "${DATA_DIR}/tokenized" \
  --output "${DATA_DIR}/hidden_states" \
  --max-samples ${MAX_SAMPLES} \
  --concurrency "${CONCURRENCY:-128}" \
  --world-size ${WORLD} \
  --rank ${rank}
EOF
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
  wait "${pid}" || fail=1
done
if [[ ${fail} -ne 0 ]]; then
  die "one or more hidden-state workers failed"
fi
echo "[hidden-states] wrote ${DATA_DIR}/hidden_states"
