#!/usr/bin/env bash
# Step 2. Tokenize regenerated conversations. Start this on one node that can see the data.
# A vLLM server with --enable-scale-out must be listening on PORT, or this script starts one.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DATA_DIR ASCEND_HOME_PATH HCCL_SOCKET_IFNAME
CONVERSATIONS_JSONL=${CONVERSATIONS_JSONL:-${DATA_DIR}/conversations_regenerated.jsonl}
MAX_SAMPLES=${MAX_SAMPLES:-1420906}
PORT=${PORT:-18310}
eval "$(npu_prefix)"
mkdir -p "${DATA_DIR}/logs"
if ! curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null; then
  setsid ${PY} -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
    --host 127.0.0.1 --port "${PORT}" \
    --data-parallel-size 8 \
    --max-model-len 4096 \
    --enable-scale-out \
    --trust-remote-code \
    > "${DATA_DIR}/logs/vllm_tokenize.log" 2>&1 < /dev/null &
  for _ in $(seq 1 180); do
    curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null && break
    sleep 5
  done
fi
curl --noproxy '*' -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null
cd "${REPO_ROOT}"
exec ${PY} -m speculators prepare-data \
  --model "${MODEL_PATH}" \
  --data "${CONVERSATIONS_JSONL}" \
  --output "${DATA_DIR}/tokenized" \
  --max-samples "${MAX_SAMPLES}" \
  --seq-length 3072 \
  --num-preprocessing-workers "${PREPROCESS_WORKERS:-8}" \
  --seed 0 \
  --render-endpoint "http://127.0.0.1:${PORT}/v1"
