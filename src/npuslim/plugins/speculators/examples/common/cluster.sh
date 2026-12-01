#!/usr/bin/env bash
# Helpers for the example launchers. Paths are resolved from this file.
# Source the CANN set_env.sh in the current shell before calling a launcher.
# Required inputs are environment variables, never paths baked into this file.

common_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${common_dir}/../.." && pwd)"
PY="${PYTHON:-python3}"

die() {
  echo "$*" >&2
  exit 1
}

require() {
  local name
  for name in "$@"; do
    if [[ -z "${!name:-}" ]]; then
      die "set ${name}"
    fi
  done
}

load_hosts() {
  require HOSTFILE
  NODES=()
  local line
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%%#*}"
    line="${line//[[:space:]]/}"
    if [[ -n "${line}" ]]; then
      NODES+=("${line}")
    fi
  done < "${HOSTFILE}"
  if [[ ${#NODES[@]} -eq 0 ]]; then
    die "HOSTFILE has no hosts"
  fi
}

npu_prefix() {
  require ASCEND_HOME_PATH HCCL_SOCKET_IFNAME
  printf 'export ASCEND_HOME_PATH=%q\n' "${ASCEND_HOME_PATH}"
  printf 'export ASCEND_OPP_PATH=%q\n' "${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}"
  printf 'export ASCEND_TOOLKIT_HOME=%q\n' "${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH}}"
  if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
    printf 'export LD_LIBRARY_PATH=%q\n' "${LD_LIBRARY_PATH}"
  fi
  printf 'export PYTHONPATH=%q\n' "${REPO_ROOT}/src:${REPO_ROOT}/hs_connectors/src"
  printf 'export HCCL_SOCKET_IFNAME=%q\n' "${HCCL_SOCKET_IFNAME}"
  printf 'export GLOO_SOCKET_IFNAME=%q\n' "${HCCL_SOCKET_IFNAME}"
  printf 'export ASCEND_RT_VISIBLE_DEVICES=%q\n' "${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
  printf 'export SPECFORGE_NPU_ENABLE=1\n'
  printf 'export PYTHONUNBUFFERED=1\n'
  printf 'export VLLM_KV_CACHE_LAYOUT=%q\n' "${VLLM_KV_CACHE_LAYOUT:-LBHNC}"
  printf 'export TASK_QUEUE_ENABLE=%q\n' "${TASK_QUEUE_ENABLE:-1}"
  printf 'export OMP_NUM_THREADS=%q\n' "${OMP_NUM_THREADS:-8}"
  printf 'export HCCL_CONNECT_TIMEOUT=1800\n'
  printf 'export HCCL_EXEC_TIMEOUT=1800\n'
  printf 'export HCCL_HOST_SOCKET_PORT_RANGE=%q\n' "${HCCL_HOST_SOCKET_PORT_RANGE:-40000-50000}"
  printf 'unset all_proxy ALL_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY || true\n'
}

ssh_bash() {
  local host=$1
  local -a opts=(-o BatchMode=yes -o ConnectTimeout=20)
  if [[ -n "${SSH_IDENTITY:-}" ]]; then
    opts+=(-i "${SSH_IDENTITY}")
  fi
  ssh "${opts[@]}" "${SSH_USER:-${USER}}@${host}" bash -s
}
