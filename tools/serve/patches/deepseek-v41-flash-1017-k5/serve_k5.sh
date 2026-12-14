#!/usr/bin/env bash
# Start the eight-device 1017 K5 reference configuration with a prepared image.
set -euo pipefail

if [[ ${1-} == --help ]]; then
    cat <<'EOF'
Usage: K5_IMAGE=... K5_MODEL_DIR=... K5_RUNTIME_DIR=... K5_TRITON_CACHE=... ./serve_k5.sh

K5_IMAGE         Locally built K5 runtime image with overlays and compiled operators installed.
K5_MODEL_DIR     Complete W4A8 model directory, including tokenizer, DSpark and Engram files.
K5_RUNTIME_DIR   Prepared /s runtime assets, including lib/, norm.json and static.json.
K5_TRITON_CACHE  Writable, matching Triton cache directory for this instance.
K5_NAME          Optional container name. Default: deepseek-1017-k5.

Runs in the foreground at http://127.0.0.1:41428 with model alias d7-local.
EOF
    exit 0
fi

if (( $# != 0 )); then
    printf 'Unexpected argument. See %s --help.\n' "$0" >&2
    exit 2
fi

: "${K5_IMAGE:?Set K5_IMAGE to the prepared K5 image}"
: "${K5_MODEL_DIR:?Set K5_MODEL_DIR to the complete W4A8 model directory}"
: "${K5_RUNTIME_DIR:?Set K5_RUNTIME_DIR to the prepared runtime asset directory}"
: "${K5_TRITON_CACHE:?Set K5_TRITON_CACHE to a writable Triton cache directory}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
model_dir="$(cd -- "$K5_MODEL_DIR" && pwd -P)"
runtime_dir="$(cd -- "$K5_RUNTIME_DIR" && pwd -P)"
cache_dir="$(cd -- "$K5_TRITON_CACHE" && pwd -P)"

for file in "$model_dir/config.json" "$runtime_dir/norm.json" "$runtime_dir/static.json"; do
    if [[ ! -f $file || ! -r $file ]]; then
        printf 'Missing or unreadable K5 dependency: %s\n' "$file" >&2
        exit 1
    fi
done
if [[ ! -d $runtime_dir/lib || ! -w $cache_dir ]]; then
    printf 'The runtime lib directory and a writable Triton cache are required.\n' >&2
    exit 1
fi

devices=()
for index in {0..7}; do
    devices+=(--device "/dev/davinci${index}")
done
devices+=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)

exec docker run --rm --pull=never --name "${K5_NAME:-deepseek-1017-k5}" \
    --network host --ipc private --shm-size 128g \
    --read-only --tmpfs /tmp:rw,exec,size=16g --workdir /tmp \
    --cpus 252 --memory 650g --pids-limit 4096 \
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --stop-timeout 60 \
    --env-file "$script_dir/serve_k5.env" "${devices[@]}" \
    --mount type=bind,src=/usr/local/Ascend/driver,dst=/usr/local/Ascend/driver,readonly \
    --mount type=bind,src=/usr/local/dcmi,dst=/usr/local/dcmi,readonly \
    --mount type=bind,src=/etc/ascend_install.info,dst=/etc/ascend_install.info,readonly \
    --mount "type=bind,src=$model_dir,dst=/m,readonly" \
    --mount "type=bind,src=$runtime_dir,dst=/s,readonly" \
    --mount "type=bind,src=$cache_dir,dst=/tmp/triton" \
    --mount "type=bind,src=$script_dir/serve_k5.yaml,dst=/serve-k5.yaml,readonly" \
    --entrypoint python3 "$K5_IMAGE" \
    -m vllm.entrypoints.cli.main serve --config /serve-k5.yaml --no-swa-bounded-replay
