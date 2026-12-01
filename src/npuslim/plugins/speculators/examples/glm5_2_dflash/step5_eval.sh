#!/usr/bin/env bash
# Step 5. GLM-5.2 baseline and DFlash eval.
# EVAL_HOSTFILE lines: concurrency port tp head worker [worker...]
# P=1,4,8 were measured at TP=16. P=16,24,32 were measured on one shared TP=32 server,
# so those absolute token rates are not comparable across the two groups.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DRAFT_PATH OUTPUT_DIR EVAL_HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
PROMPTS=${PROMPTS:-${REPO_ROOT}/examples/prompts}
MAX_TOKENS=${MAX_TOKENS:-512}
PHASE=${PHASE:-all}
QUANT_ARGS=""
if [[ -n "${QUANTIZATION:-}" ]]; then
  QUANT_ARGS="--quantization ${QUANTIZATION} --enable-expert-parallel"
fi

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
  local mode=$1 spec p port tp head workers dir ray spec_args nproc
  spec_args=""
  if [[ "${mode}" == "dflash" ]]; then
    spec_args="--speculative-config '{\"method\":\"dflash\",\"model\":\"${DRAFT_PATH}\",\"num_speculative_tokens\":15}'"
  fi
  nproc=${NPROC_PER_NODE:-8}
  local idx=0
  for spec in "${GROUPS[@]}"; do
    read -r p port tp head workers <<<"${spec}"
    dir="${OUTPUT_DIR}/logs/p${p}"
    ray=$(( ${RAY_PORT_BASE:-19500} + idx ))
    mkdir -p "${dir}"
    ssh_bash "${head}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${head}
ray start --head --port=${ray} --node-ip-address=${head} --num-cpus=16 --resources='{"NPU": ${nproc}}' || true
EOF
    for worker in ${workers}; do
      ssh_bash "${worker}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${worker}
ray start --address=${head}:${ray} --node-ip-address=${worker} --num-cpus=16 --resources='{"NPU": ${nproc}}' || true
EOF
    done
    ssh_bash "${head}" <<EOF
set -euo pipefail
$(npu_prefix)
export VLLM_HOST_IP=${head}
export RAY_ADDRESS=${head}:${ray}
setsid ${PY} -m vllm.entrypoints.cli.main serve "${MODEL_PATH}" \
  --host 0.0.0.0 --port ${port} \
  --tensor-parallel-size ${tp} \
  --distributed-executor-backend ray \
  ${QUANT_ARGS} \
  --trust-remote-code \
  --max-model-len 4096 \
  --enforce-eager \
  ${spec_args} \
  > "${dir}/vllm_${mode}.log" 2>&1 < /dev/null &
echo \$! > "${dir}/vllm_${mode}.pid"
EOF
    idx=$((idx + 1))
  done
}

wait_healthy() {
  local ok spec p port tp head workers
  for _ in $(seq 1 360); do
    ok=0
    for spec in "${GROUPS[@]}"; do
      read -r p port tp head workers <<<"${spec}"
      if curl --noproxy '*' -sf -m 2 "http://${head}:${port}/health" >/dev/null; then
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
  local mode=$1 spec p port tp head workers repeats task
  local pids=()
  for spec in "${GROUPS[@]}"; do
    read -r p port tp head workers <<<"${spec}"
    repeats=${p}
    if [[ ${repeats} -lt 8 ]]; then
      repeats=8
    fi
    (
      for task in "${TASKS[@]}"; do
        env -u http_proxy -u https_proxy -u all_proxy \
          -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
          ${PY} "${REPO_ROOT}/examples/common/eval_client.py" \
          --url "http://${head}:${port}/v1/chat/completions" \
          --metrics-url "http://${head}:${port}/metrics" \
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
if [[ "${PHASE}" == "all" || "${PHASE}" == "dflash" ]]; then
  start_mode dflash
  wait_healthy
  run_clients dflash
fi
echo "[eval] ${OUTPUT_DIR}/results"
