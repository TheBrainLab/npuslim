#!/usr/bin/env bash
# Step 2. Tokenize GLM-5.2 conversations. Run on one node. PORT must serve the render API.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DATA_DIR ASCEND_HOME_PATH HCCL_SOCKET_IFNAME
CONVERSATIONS_JSONL=${CONVERSATIONS_JSONL:-${DATA_DIR}/conversations_regenerated.jsonl}
MAX_SAMPLES=${MAX_SAMPLES:-1420906}
PORT=${PORT:-18100}
eval "$(npu_prefix)"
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
