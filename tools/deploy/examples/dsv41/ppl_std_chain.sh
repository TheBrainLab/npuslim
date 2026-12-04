#!/usr/bin/env bash
# dsv41_deploy/ppl_std_chain.sh — 标准 wikitext-2 test（60 页）ppl 复核：两臂各跑一次
set -uo pipefail
cd "$(dirname "$0")"; source ./common.sh
LOG=./logs/ppl_std.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
API="http://127.0.0.1:$EP_PORT/v1"
TXT=/ws/ylt/glm52-qad/p2bcd_data/wikitext2_test_60p.txt
W4A8_CONT=/mnt/slow/ylt/dsv41_w4a8/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8_g0_noshared_1017

serve_pair() {
    local mpath="$1" mid="$2"
    ssh -o BatchMode=yes "$MASTER_HOST" "docker rm -f dsv41_serve_master 2>/dev/null; \
        docker run -d --name dsv41_serve_master --net=host --ipc=host --privileged=true \
        --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 \
        --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 \
        --device /dev/davinci6 --device /dev/davinci7 \
        --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /path/to/workspace:/ws -v /mnt/slow:/mnt/slow \
        $NPU_MOUNTS --shm-size=64g \
        $DSV_IMAGE bash -c 'export MODEL_PATH=$mpath NIC_NAME=$NIC_NAME HOST_IP=$MASTER_HOST HCCL_IF_IP=$MASTER_HOST \
        GLOO_SOCKET_IFNAME=$NIC_NAME TP_SOCKET_IFNAME=$NIC_NAME HCCL_SOCKET_IFNAME=$NIC_NAME \
        EP_PORT=$EP_PORT MAX_MODEL_LEN=$MAX_MODEL_LEN TP_SIZE=$TP_SIZE \
        TOTAL_DP_SIZE=$TOTAL_DP_SIZE EP_DP_SIZE_LOCAL=$EP_DP_SIZE_LOCAL GPU_MEM_UTIL=$GPU_MEM_UTIL \
        MODEL_ID=$mid; bash /ws/ylt/dsv41_deploy/start_ep_ds41_v032_a2.sh 0 $TOTAL_DP_SIZE $MASTER_HOST'" >> "$LOG" 2>&1
    sleep 30
    ssh -o BatchMode=yes "$WORKER_HOST" "docker rm -f dsv41_serve_worker 2>/dev/null; \
        docker run -d --name dsv41_serve_worker --net=host --ipc=host --privileged=true \
        --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 \
        --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 \
        --device /dev/davinci6 --device /dev/davinci7 \
        --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /path/to/workspace:/ws -v /mnt/slow:/mnt/slow \
        $NPU_MOUNTS --shm-size=64g \
        $DSV_IMAGE bash -c 'export MODEL_PATH=$mpath NIC_NAME=$NIC_NAME HOST_IP=$WORKER_HOST HCCL_IF_IP=$WORKER_HOST \
        GLOO_SOCKET_IFNAME=$NIC_NAME TP_SOCKET_IFNAME=$NIC_NAME HCCL_SOCKET_IFNAME=$NIC_NAME \
        EP_PORT=$EP_PORT MAX_MODEL_LEN=$MAX_MODEL_LEN TP_SIZE=$TP_SIZE \
        TOTAL_DP_SIZE=$TOTAL_DP_SIZE EP_DP_SIZE_LOCAL=$EP_DP_SIZE_LOCAL GPU_MEM_UTIL=$GPU_MEM_UTIL \
        MODEL_ID=$mid; bash /ws/ylt/dsv41_deploy/start_ep_ds41_v032_a2.sh 1 $TOTAL_DP_SIZE $MASTER_HOST'" >> "$LOG" 2>&1
    for i in $(seq 1 90); do
        if ssh -o BatchMode=yes -o ConnectTimeout=15 "$MASTER_HOST" \
            "curl -s -m 5 $API/models 2>/dev/null | grep -q $mid" 2>/dev/null; then
            log "engine READY ($mid, ~$((i * 30))s)"; return 0; fi
        st=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$MASTER_HOST" \
            "docker inspect -f '{{.State.Status}}' dsv41_serve_master 2>/dev/null" 2>/dev/null | tail -1)
        [ "$st" != "running" ] && [ -n "$st" ] && return 1
        sleep 30
    done
    return 1
}

run_ppl() {  # <out_dir_host> <model_id> <tokenizer_dir>
    ssh -o BatchMode=yes "$MASTER_HOST" "docker exec -d dsv41_serve_master bash -c \
        'python3 /ws/ylt/npuslim_repo/tools/eval/text/ppl_probe.py \
         --api http://127.0.0.1:$EP_PORT/v1/completions --model $2 \
         --tokenizer-dir $3 --text $TXT \
         --out $1/ppl_std/ppl.jsonl --window 2048 > /ws/ylt/dsv41_deploy/logs/ppl_std_$2.log 2>&1'" >> "$LOG" 2>&1
    for i in $(seq 1 60); do
        sleep 60
        n=$(ssh -o BatchMode=yes "$MASTER_HOST" "docker exec dsv41_serve_master \
            sh -c 'ps aux | grep -F ppl_probe | grep -v grep | wc -l'" 2>/dev/null | tail -1)
        [ "${n:-0}" -eq 0 ] && { log "ppl done ($2, $i min)"; break; }
        [ $((i % 5)) -eq 0 ] && log "ppl running ($2, $i min)"
    done
    ssh -o BatchMode=yes "$MASTER_HOST" "docker exec dsv41_serve_master \
        python3 -c \"
import json, math
rows=json.load(open('$1/ppl_std/ppl.jsonl')); p=[r['ppl'] for r in rows if 'ppl' in r]
print('=== $2 ppl_std:', round(math.exp(sum(math.log(x) for x in p)/len(p)),4), 'windows:', len(p))
\"" >> "$LOG" 2>&1
}

stop_pair() {
    ssh -o BatchMode=yes "$MASTER_HOST" "docker rm -f dsv41_serve_master 2>/dev/null" >/dev/null 2>&1
    ssh -o BatchMode=yes "$WORKER_HOST" "docker rm -f dsv41_serve_worker 2>/dev/null" >/dev/null 2>&1
    sleep 10
}

mkdir -p /mnt/slow/ylt/dsv41_eval/w8a8_baseline/ppl_std /mnt/slow/ylt/dsv41_eval/w4a8_1017/ppl_std 2>/dev/null || true
ssh -o BatchMode=yes "$MASTER_HOST" "mkdir -p /mnt/slow/ylt/dsv41_eval/w8a8_baseline/ppl_std /mnt/slow/ylt/dsv41_eval/w4a8_1017/ppl_std" >/dev/null 2>&1

log "=== W8A8 baseline ppl_std ==="
serve_pair /ws/models/DeepSeek-V4.1-Flash-1017-w8a8 deepseek-v4.1-flash-w8a8 || { log "serve failed"; exit 1; }
run_ppl /mnt/slow/ylt/dsv41_eval/w8a8_baseline deepseek-v4.1-flash-w8a8 /ws/models/DeepSeek-V4.1-Flash-1017-w8a8
stop_pair

log "=== W4A8(1017) ppl_std ==="
serve_pair "$W4A8_CONT" deepseek-v4.1-flash-w4a8 || { log "serve failed"; exit 1; }
run_ppl /mnt/slow/ylt/dsv41_eval/w4a8_1017 deepseek-v4.1-flash-w4a8 "$W4A8_CONT"
stop_pair

log "PPL STD CHAIN COMPLETE"
