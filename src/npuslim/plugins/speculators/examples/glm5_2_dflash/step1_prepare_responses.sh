#!/usr/bin/env bash
# Step 1. Regenerate assistant replies with GLM-5.2.
# The first TENSOR_PARALLEL_SIZE / NPROC_PER_NODE hosts form one tensor-parallel server.
# Every host then writes its own shard of PROMPTS_JSONL. OUTPUT_DIR is shared.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH PROMPTS_JSONL OUTPUT_DIR HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
load_hosts
MAX_SAMPLES=${MAX_SAMPLES:-1420906}
PORT=${PORT:-18100}
RAY_PORT=${RAY_PORT:-19310}
TP=${TENSOR_PARALLEL_SIZE:-16}
NPROC=${NPROC_PER_NODE:-8}
SERVER_NODES=$((TP / NPROC))
if (( SERVER_NODES < 1 || SERVER_NODES > ${#NODES[@]} )); then
  die "HOSTFILE is smaller than the tensor-parallel group"
fi
WORLD=${#NODES[@]}
CHUNK=$(( (MAX_SAMPLES + WORLD - 1) / WORLD ))
HEAD=${NODES[0]}
QUANT_ARGS=""
if [[ -n "${QUANTIZATION:-}" ]]; then
  QUANT_ARGS="--quantization ${QUANTIZATION} --enable-expert-parallel"
fi
mkdir -p "${OUTPUT_DIR}/shards" "${OUTPUT_DIR}/logs"

# Ray group, then one server.
for ((i = 0; i < SERVER_NODES; i++)); do
  host=${NODES[$i]}
  if [[ ${i} -eq 0 ]]; then
    ssh_bash "${host}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${host}
ray start --head --port=${RAY_PORT} --node-ip-address=${host} --num-cpus=16 --resources='{"NPU": ${NPROC}}'
EOF
  else
    ssh_bash "${host}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${host}
ray start --address=${HEAD}:${RAY_PORT} --node-ip-address=${host} --num-cpus=16 --resources='{"NPU": ${NPROC}}'
EOF
  fi
done

ssh_bash "${HEAD}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${HEAD}
export RAY_ADDRESS=${HEAD}:${RAY_PORT}
setsid ${PY} -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
  --host 0.0.0.0 --port ${PORT} \
  --tensor-parallel-size ${TP} \
  --distributed-executor-backend ray \
  ${QUANT_ARGS} \
  --trust-remote-code \
  --max-model-len ${MAX_MODEL_LEN:-8192} \
  --max-num-seqs ${MAX_NUM_SEQS:-64} \
  --max-num-batched-tokens ${MAX_NUM_BATCHED_TOKENS:-8192} \
  > "${OUTPUT_DIR}/logs/vllm_regen.log" 2>&1 < /dev/null &
echo \$! > "${OUTPUT_DIR}/logs/vllm_regen.pid"
EOF
for _ in $(seq 1 360); do
  curl --noproxy '*' -sf -m 2 "http://${HEAD}:${PORT}/health" >/dev/null && break
  sleep 10
done
curl --noproxy '*' -sf -m 2 "http://${HEAD}:${PORT}/health" >/dev/null

pids=()
rank=0
for host in "${NODES[@]}"; do
  offset=$((rank * CHUNK))
  limit=${CHUNK}
  if (( offset >= MAX_SAMPLES )); then
    break
  fi
  if (( offset + limit > MAX_SAMPLES )); then
    limit=$((MAX_SAMPLES - offset))
  fi
  shard="$(printf 'shard_%02d.jsonl' "${rank}")"
  ssh_bash "${host}" <<EOF &
set -euo pipefail
$(npu_prefix)
${PY} "${REPO_ROOT}/examples/common/regen_responses.py" \
  --input "${PROMPTS_JSONL}" \
  --output "${OUTPUT_DIR}/shards/${shard}" \
  --endpoint "http://${HEAD}:${PORT}/v1/chat/completions" \
  --model "${MODEL_PATH}" \
  --offset ${offset} --limit ${limit} \
  --max-tokens 2048 --max-model-len ${MAX_MODEL_LEN:-8192} \
  --concurrency "${REGEN_CONCURRENCY:-64}" \
  --enable-thinking 0 --resume
EOF
  pids+=("$!")
  rank=$((rank + 1))
done
fail=0
for pid in "${pids[@]}"; do
  wait "${pid}" || fail=1
done
if [[ ${fail} -ne 0 ]]; then
  die "one or more regen workers failed"
fi
out="${OUTPUT_DIR}/conversations_regenerated.jsonl"
: > "${out}"
for ((i = 0; i < rank; i++)); do
  cat "${OUTPUT_DIR}/shards/$(printf 'shard_%02d.jsonl' "${i}")" >> "${out}"
done
echo "[regen] wrote ${out}"
