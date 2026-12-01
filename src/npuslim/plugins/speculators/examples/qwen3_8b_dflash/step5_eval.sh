#!/usr/bin/env bash
# Step 5. Qwen3-8B baseline and DFlash eval. Draft length is 15.
# EVAL_HOSTFILE lines: concurrency port host
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DRAFT_PATH OUTPUT_DIR EVAL_HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
PROMPTS=${PROMPTS:-${REPO_ROOT}/examples/prompts}
MAX_TOKENS=${MAX_TOKENS:-512}
PHASE=${PHASE:-all}
METHOD=dflash
SPEC_TOKENS=15

GROUPS=()
while IFS= read -r line || [[ -n "${line}" ]]; do
  line="${line%%#*}"
  line="$(echo "${line}" | xargs)"
  [[ -z "${line}" ]] && continue
  GROUPS+=("${line}")
done < "${EVAL_HOSTFILE}"
if [[ ${#GROUPS[@]} -eq 0 ]]; then
  die "EVAL_HOSTFILE has no groups"
fi

mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/results"
TASKS=(code math qa tool write translate summary science)

start_mode() {
  local mode=$1
  local spec_args="" p port host dir
  if [[ "${mode}" != "base" ]]; then
    spec_args="--speculative-config '{\"method\":\"${METHOD}\",\"model\":\"${DRAFT_PATH}\",\"num_speculative_tokens\":${SPEC_TOKENS}}'"
  fi
  for spec in "${GROUPS[@]}"; do
    read -r p port host <<<"${spec}"
    dir="${OUTPUT_DIR}/logs/p${p}"
    mkdir -p "${dir}"
    ssh_bash "${host}" <<EOF
set -euo pipefail
$(npu_prefix)
setsid ${PY} -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
  --host 0.0.0.0 --port ${port} \
  --data-parallel-size 8 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 32768 \
  --trust-remote-code \
  ${spec_args} \
  > "${dir}/vllm_${mode}.log" 2>&1 < /dev/null &
echo \$! > "${dir}/vllm_${mode}.pid"
EOF
  done
}

wait_healthy() {
  local ok spec p port host
  for _ in $(seq 1 180); do
    ok=0
    for spec in "${GROUPS[@]}"; do
      read -r p port host <<<"${spec}"
      if curl --noproxy '*' -sf -m 2 "http://${host}:${port}/health" >/dev/null; then
        ok=$((ok + 1))
      fi
    done
    echo "[eval] healthy ${ok}/${#GROUPS[@]}"
    if [[ ${ok} -eq ${#GROUPS[@]} ]]; then
      return 0
    fi
    sleep 10
  done
  die "health timeout"
}

run_clients() {
  local mode=$1 spec p port host repeats task
  local pids=()
  for spec in "${GROUPS[@]}"; do
    read -r p port host <<<"${spec}"
    repeats=${p}
    if [[ ${repeats} -lt 8 ]]; then
      repeats=8
    fi
    (
      for task in "${TASKS[@]}"; do
        env -u http_proxy -u https_proxy -u all_proxy \
          -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
          ${PY} "${REPO_ROOT}/examples/common/eval_client.py" \
          --url "http://${host}:${port}/v1/chat/completions" \
          --metrics-url "http://${host}:${port}/metrics" \
          --model "${MODEL_PATH}" \
          --prompts "${PROMPTS}/${task}.jsonl" \
          --task "${task}" \
          --mode "${mode}" \
          --concurrency "${p}" \
          --repeats "${repeats}" \
          --max-tokens "${MAX_TOKENS}" \
          --out "${OUTPUT_DIR}/results/${mode}_p${p}.jsonl"
      done
    ) > "${OUTPUT_DIR}/logs/client_${mode}_p${p}.log" 2>&1 &
    pids+=("$!")
  done
  local fail=0 pid
  for pid in "${pids[@]}"; do
    wait "${pid}" || fail=1
  done
  return "${fail}"
}

if [[ "${PHASE}" == "all" || "${PHASE}" == "base" ]]; then
  start_mode base
  wait_healthy
  run_clients base
fi
if [[ "${PHASE}" == "all" || "${PHASE}" == "${METHOD}" ]]; then
  start_mode "${METHOD}"
  wait_healthy
  run_clients "${METHOD}"
fi

OUT_DIR="${OUTPUT_DIR}" METHOD_NAME="${METHOD}" ${PY} - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["OUT_DIR"])
method = os.environ["METHOD_NAME"]
rows = []
for path in sorted((root / "results").glob("*_p*.jsonl")):
    rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
(root / "results" / "all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} rows")
PY
echo "[eval] ${OUTPUT_DIR}/results/all.jsonl"
