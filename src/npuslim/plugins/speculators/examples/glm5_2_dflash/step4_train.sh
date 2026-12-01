#!/usr/bin/env bash
# Step 4. Train the GLM-5.2 DFlash draft. The first host is the master.
# VERIFIER_WEIGHT_DIR is the quantized weight directory when the architecture
# config and the weights live in different trees. Leave it unset to load both
# from MODEL_PATH.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/cluster.sh
source "${HERE}/../common/cluster.sh"
require MODEL_PATH DATA_DIR OUTPUT_DIR HOSTFILE HCCL_SOCKET_IFNAME ASCEND_HOME_PATH
load_hosts
EPOCHS=${EPOCHS:-3}
LR=${LR:-5e-4}
NPROC=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29641}
HCCL_PORT_BASE=${HCCL_PORT_BASE:-53000}
NNODES=${#NODES[@]}
MASTER_ADDR=${MASTER_ADDR:-${NODES[0]}}
ENTRY="${REPO_ROOT}/examples/common/train_entry.py"
mkdir -p "${OUTPUT_DIR}/logs"

rank=0
pids=()
for host in "${NODES[@]}"; do
  log="${OUTPUT_DIR}/logs/node${rank}.log"
  ssh_bash "${host}" <<EOF &
set -euo pipefail
$(npu_prefix)
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
export SPECFORGE_INCLUDE_LAST_HIDDEN=${SPECFORGE_INCLUDE_LAST_HIDDEN:-1}
export SPECFORGE_DPACE_FLOOR=${SPECFORGE_DPACE_FLOOR:-0.4}
export SPECFORGE_DRAFT_HEAD_DIM=${SPECFORGE_DRAFT_HEAD_DIM:-128}
export SPECFORGE_NODE_IP=${host}
export NPU_MEM_FRACTION=${NPU_MEM_FRACTION:-1.0}
if [[ -n "${VERIFIER_WEIGHT_DIR:-}" ]]; then
  export SPECFORGE_VERIFIER_WEIGHT_DIR="${VERIFIER_WEIGHT_DIR}"
fi
if [[ -n "${SPECFORGE_NO_WRITE_NODES:-}" ]]; then
  export SPECFORGE_NO_WRITE_NODES="${SPECFORGE_NO_WRITE_NODES}"
fi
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
  --speculator-type dflash \
  --data-path "${DATA_DIR}/tokenized" \
  --hidden-states-path "${DATA_DIR}/hidden_states" \
  --save-path "${OUTPUT_DIR}" \
  --log-dir "${OUTPUT_DIR}/logs" \
  --run-name glm52-dflash \
  --epochs ${EPOCHS} \
  --lr ${LR} \
  --optimizer adamw \
  --scheduler-type none \
  --scheduler-warmup-steps 0 \
  --num-layers 5 \
  --block-size 16 \
  --target-layer-ids 1 17 33 49 65 77 \
  --total-seq-len 2048 \
  --train-data-ratio 0.99 \
  --num-workers 0 \
  --max-anchors 64 \
  --log-freq 20 \
  --draft-attn-impl sdpa \
  --on-missing skip \
  --no-resume-from-checkpoint \
  --checkpoint-freq 1 \
  > "${log}" 2>&1
EOF
  pids+=("$!")
  rank=$((rank + 1))
done
echo "[train] glm5.2 dflash ${NNODES}x${NPROC} master=${MASTER_ADDR}"
fail=0
for pid in "${pids[@]}"; do
  wait "${pid}" || fail=1
done
exit "${fail}"
