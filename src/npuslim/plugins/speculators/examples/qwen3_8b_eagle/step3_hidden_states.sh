#!/usr/bin/env bash
# Step 3. Extract hidden states for every Qwen3-8B method.
# Stored layers are 1, 9, 17, 25, 33, plus the final residual.
# DATA_DIR must be the same path on every host.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DATA_DIR HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
load_hosts
MAX_SAMPLES=${MAX_SAMPLES:-1420906}
PORT=${PORT:-18320}
WORLD=${#NODES[@]}
mkdir -p "${DATA_DIR}/hidden_states" "${DATA_DIR}/logs"

pids=()
rank=0
for host in "${NODES[@]}"; do
  ssh_bash "${host}" <<EOF &
set -euo pipefail
$(npu_prefix)
mkdir -p "${DATA_DIR}/hidden_states" "${DATA_DIR}/logs"
setsid ${PY} "${REPO_ROOT}/scripts/launch_vllm.py" train "${MODEL_PATH}" \
  --target-layer-ids 1 9 17 25 33 \
  --include-last-layer \
  --trust-remote-code \
  --provenance-dir "${DATA_DIR}" \
  --no-hash-checkpoints \
  -- --data-parallel-size 8 \
     --max-model-len 4096 \
     --max-num-seqs 64 \
     --max-num-batched-tokens 32768 \
     --host 127.0.0.1 \
     --port ${PORT} \
     --trust-remote-code \
  > "${DATA_DIR}/logs/vllm_hs_${rank}.log" 2>&1 < /dev/null &
for _ in \$(seq 1 180); do
  curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null && break
  sleep 5
done
curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null
cd "${REPO_ROOT}"
${PY} -m speculators generate-offline-data \
  --preprocessed-data "${DATA_DIR}/tokenized" \
  --endpoint "http://127.0.0.1:${PORT}/v1" \
  --output "${DATA_DIR}/hidden_states" \
  --max-samples ${MAX_SAMPLES} \
  --concurrency "${CONCURRENCY:-256}" \
  --world-size ${WORLD} \
  --rank ${rank} \
  --model "${MODEL_PATH}"
EOF
  pids+=("$!")
  rank=$((rank + 1))
done
fail=0
for pid in "${pids[@]}"; do
  wait "${pid}" || fail=1
done
if [[ ${fail} -ne 0 ]]; then
  die "one or more hidden-state workers failed"
fi
echo "[hidden-states] wrote ${DATA_DIR}/hidden_states"
