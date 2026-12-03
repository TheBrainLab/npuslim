#!/usr/bin/env bash
# dsv41_deploy/common.sh — DeepSeek-V4.1-Flash 部署/评测公共配置
# 基线臂 = 官方 W8A8（DeepSeek-V4.1-Flash-1017-w8a8，728GB，INT8 Engram + DSpark）
# 对比臂 = npuslim W4A8（转换完成后）
#
# 节点: master=master.example（NPU 0-7），worker=worker.example（等空闲）
# 镜像: quay.io/ascend/vllm-ascend:v0.32.0rc1-a3-openeuler
#       （运行时 vllm 源码在 /vllm-workspace/vllm，含 DeepseekV41ForCausalLM 全套支持
#        + deepseek_v41 tokenizer + vllm_ascend W4A8_DYNAMIC moe/linear scheme）
# 参考: ref_scripts/start_ep_opt_ds4.1_zzw.sh（同事验证脚本，本目录直接复用）

export DSV_IMAGE="${DSV_IMAGE:-quay.io/ascend/vllm-ascend:v0.32.0rc1-a3-openeuler}"
export MASTER_HOST="${MASTER_HOST:-master.example}"
export WORKER_HOST="${WORKER_HOST:-worker.example}"
export NIC_NAME="${NIC_NAME:-eth0}"          # 节点间网络出口
export EP_PORT="${EP_PORT:-8200}"
export TP_SIZE="${TP_SIZE:-8}"
export TOTAL_DP_SIZE="${TOTAL_DP_SIZE:-2}"        # 双节点 DP2×TP8×EP16（同 GLM 双节点模式）
export EP_DP_SIZE_LOCAL="${EP_DP_SIZE_LOCAL:-1}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"    # MMLU-Pro ~2K prompt + 2K gen；LCB 8K gen
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
export MODEL_ID="${MODEL_ID:-deepseek-v4.1-flash-w8a8}"

WS=/path/to/workspace
# CANN 容器必需的宿主机驱动/固件挂载（缺则 torch_npu device_count=0，SoC init fail）
export NPU_MOUNTS="-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
 -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
 -v /usr/local/slog:/usr/local/slog \
 -v /etc/ascend_install.info:/etc/ascend_install.info \
 -v /etc/Ascend:/etc/Ascend"
export MODEL_BASELINE="${MODEL_BASELINE:-$WS/models/DeepSeek-V4.1-Flash-1017-w8a8}"
# 容器内路径（-v $WS:/ws 映射；容器内 host 路径不存在，vllm 需用容器路径）
export MODEL_BASELINE_CONT="${MODEL_BASELINE_CONT:-/ws/models/DeepSeek-V4.1-Flash-1017-w8a8}"
export MODEL_W4A8_CONT="${MODEL_W4A8_CONT:-/mnt/slow/ylt/dsv41_w4a8/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8_g0}"
export REPO="$WS/ylt/npuslim_repo"
export SERVE_SCRIPT="/ws/ylt/dsv41_deploy/start_ep_ds41_v032.sh"   # v0.32 保守基线启动脚本（容器内路径）
export SCRIPT="$WS/ref_scripts/start_ep_opt_ds4.1_zzw.sh"

# 评测数据与探针：HOST 路径（宿主机用）与 CONT 路径（容器内 docker exec 用，/ws 挂载）
export DATA_MMLU_PRO="$WS/ylt/glm52-qad/p2bcd_data/frontier/mmlu_pro/mmlu_pro_full.parquet"   # 12,032 全量
export DATA_LCB_DIR="$WS/ylt/glm52-qad/p2bcd_data/lcb"                                       # test.jsonl..test6.jsonl = 1,055
export DATA_MMMU_DIR="$WS/ylt/mslim_qwen3vl/mmmu_val"                                        # 官方 val 30 学科 900
export PROBE_MMLU="$REPO/tools/eval/text/mmlu_pro_probe.py"
export PROBE_LCB="$REPO/tools/eval/code/lcb_probe.py"
export PROBE_MMMU="$WS/ylt/mslim_qwen3vl/eval_mmmu_api.py"

export DATA_MMLU_PRO_CONT="/ws/ylt/glm52-qad/p2bcd_data/frontier/mmlu_pro/mmlu_pro_full.parquet"
export DATA_LCB_DIR_CONT="/ws/ylt/glm52-qad/p2bcd_data/lcb"
export DATA_MMMU_DIR_CONT="/ws/ylt/mslim_qwen3vl/mmmu_val"
export PROBE_MMLU_CONT="/ws/ylt/npuslim_repo/tools/eval/text/mmlu_pro_probe.py"
export PROBE_LCB_CONT="/ws/ylt/npuslim_repo/tools/eval/code/lcb_probe.py"
export PROBE_MMMU_CONT="/ws/ylt/mslim_qwen3vl/eval_mmmu_api.py"
export PROBE_PPL_CONT="/ws/ylt/npuslim_repo/tools/eval/text/ppl_probe.py"
export PROBE_GSM_CONT="/ws/ylt/npuslim_repo/tools/eval/text/gsm8k_probe.py"

serve_container() {  # <host> <name> <cmd...>
    local host="$1" name="$2"; shift 2
    ssh -o BatchMode=yes "$host" "
        docker rm -f $name 2>/dev/null
        docker run -d --name $name --net=host --ipc=host --privileged=true \
            --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 \
            --device /dev/davinci3 --device /dev/davinci4 --device /dev/davinci5 \
            --device /dev/davinci6 --device /dev/davinci7 \
            --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
            -v $WS:/ws -v /mnt/slow:/mnt/slow \
            --shm-size=64g \
            $DSV_IMAGE sh -c '$*'
    "
}

npu_busy() {  # <host>：粗判 NPU 是否被占用（HBM > 10GB 视为占用）
    ssh -o BatchMode=yes "$host" \
        "npu-smi info 2>/dev/null | grep -oE '[0-9]+ / 65536' | awk -F/ '{gsub(/ /,\"\"); if (\$1+0 > 10000) {print BUSY; exit}}'" \
        | grep -q BUSY
}
