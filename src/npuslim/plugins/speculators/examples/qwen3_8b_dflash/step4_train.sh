#!/usr/bin/env bash
# Step 4. Train the Qwen3-8B DFlash draft: 5 layers, block 16, full attention.
# The first host in HOSTFILE is the master. OUTPUT_DIR is the checkpoint directory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DATA_DIR OUTPUT_DIR HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
load_hosts
METHOD=dflash
EPOCHS=${EPOCHS:-3}
LR=${LR:-5e-4}
NPROC=${NPROC_PER_NODE:-8}
ENTRY="${REPO_ROOT}/examples/common/train_entry.py"
NNODES=${#NODES[@]}
MASTER_ADDR=${MASTER_ADDR:-${NODES[0]}}
MASTER_PORT=${MASTER_PORT:-29831}
HCCL_PORT_BASE=${HCCL_PORT_BASE:-53000}
SPEC_ARGS="--speculator-type dflash --num-layers 5 --block-size 16 --target-layer-ids 1 9 17 25 33 36 --full-attention-indices 0 1 2 3 4 --mask-token-id 151669 --draft-attn-impl sdpa"
EXTRA_ENV="export SPECFORGE_DPACE_FLOOR=${SPECFORGE_DPACE_FLOOR:-0.4}"

mkdir -p "${OUTPUT_DIR}/logs"
rank=0
pids=()
for host in "${NODES[@]}"; do
  log="${OUTPUT_DIR}/logs/node${rank}.log"
  ssh_bash "${host}" <<EOF &
set -euo pipefail
$(npu_prefix)
export SPECFORGE_INCLUDE_LAST_HIDDEN=1
export SPECFORGE_NODE_IP=${host}
if [[ -n "${SPECFORGE_NO_WRITE_NODES:-}" ]]; then
  export SPECFORGE_NO_WRITE_NODES=${SPECFORGE_NO_WRITE_NODES}
fi
export NPU_MEM_FRACTION=${NPU_MEM_FRACTION:-0.9}
${EXTRA_ENV}
_base=\$((${HCCL_PORT_BASE} + ${rank} * 800))
export HCCL_NPU_SOCKET_PORT_RANGE="\${_base}-\$((_base + 700))"
cd "${REPO_ROOT}"
${PY} -m torch.distributed.run \
  --nnodes=${NNODES} \
  --nproc_per_node=${NPROC} \
  --node_rank=${rank} \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${ENTRY}" \
  --verifier-name-or-path "${MODEL_PATH}" \
  --trust-remote-code \
  --data-path "${DATA_DIR}/tokenized" \
  --hidden-states-path "${DATA_DIR}/hidden_states" \
  --save-path "${OUTPUT_DIR}" \
  --log-dir "${OUTPUT_DIR}/logs" \
  --run-name "qwen3-8b-${METHOD}" \
  --epochs ${EPOCHS} \
  --lr ${LR} \
  --optimizer adamw \
  --scheduler-type none \
  --scheduler-warmup-steps 0 \
  --total-seq-len 2048 \
  --train-data-ratio 0.99 \
  --num-workers 0 \
  --max-anchors 64 \
  --log-freq 10 \
  --on-missing skip \
  --no-resume-from-checkpoint \
  --checkpoint-freq 1 \
  ${SPEC_ARGS} \
  > "${log}" 2>&1
EOF
  pids+=("$!")
  rank=$((rank + 1))
done
echo "[train] ${METHOD} ${NNODES}x${NPROC} master=${MASTER_ADDR} output=${OUTPUT_DIR}"
fail=0
for pid in "${pids[@]}"; do
  wait "${pid}" || fail=1
done
exit "${fail}"
