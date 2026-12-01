#!/usr/bin/env bash
# Step 1. Regenerate assistant replies with Qwen3-8B. One server per host.
# Shards are written under OUTPUT_DIR and concatenated in host order.
# OUTPUT_DIR must be the same path on every host.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH PROMPTS_JSONL OUTPUT_DIR HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
load_hosts
MAX_SAMPLES=${MAX_SAMPLES:-1420906}
PORT=${PORT:-18310}
WORLD=${#NODES[@]}
CHUNK=$(( (MAX_SAMPLES + WORLD - 1) / WORLD ))
mkdir -p "${OUTPUT_DIR}/shards" "${OUTPUT_DIR}/logs"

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
mkdir -p "${OUTPUT_DIR}/shards" "${OUTPUT_DIR}/logs"
if ! curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null; then
  setsid ${PY} -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
    --host 127.0.0.1 --port ${PORT} \
    --data-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 4096 \
    --enable-scale-out \
    --trust-remote-code \
    > "${OUTPUT_DIR}/logs/vllm_regen_${rank}.log" 2>&1 < /dev/null &
  for _ in \$(seq 1 180); do
    curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null && break
    sleep 5
  done
fi
curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null
${PY} "${REPO_ROOT}/examples/common/regen_responses.py" \
  --input "${PROMPTS_JSONL}" \
  --output "${OUTPUT_DIR}/shards/${shard}" \
  --endpoint "http://127.0.0.1:${PORT}/v1/chat/completions" \
  --model "${MODEL_PATH}" \
  --offset ${offset} --limit ${limit} \
  --max-tokens 2048 --max-model-len 4096 \
  --concurrency 32 --enable-thinking 0 --resume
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
