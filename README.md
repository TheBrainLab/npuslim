# NPUSlim

NPU-oriented model compression & quantization framework for large language models.

## Features

- Post-training quantization: INT8Dynamic, GPTQ, QuIP, SparseGPT
- Ascend W4A8 / W8A8: SSZ, AWQ, clip search, OmniQuant, per-channel / per-group
- Data-free FP4/FP8 -> INT4 conversion (DeepSeek-V4.1-Flash)
- QAD (quantization-aware distillation): STE, teacher cache, rotation folding,
  deploy-scale / routing probes
- vLLM-Ascend deployment integration and per-channel W4A8 plugin
- Evaluation: lm-eval harness, AISBench, API probes, paired statistics

## Model Support

| 模型 | 量化 | 部署 | transformers |
|---|---|---|---|
| Qwen3 / Qwen3-MoE | INT8 / GPTQ / W4A8 | vLLM-Ascend | 5.5.4 实测通过 |
| Qwen3-VL | W4A8 / W8A8 | vLLM-Ascend | 5.16.1（5.5.4 下 RoPE device 失败） |
| Qwen3.5 | W4A8 | vLLM-Ascend | >=5.16.1 |
| Qwen3.8-Flash-Next | W4A8 / W8A8 | vLLM-Ascend 0.32 | 5.16.1（含 qwen4_exp）+ tokenizers 0.23.1 |
| GLM-5 / GLM-5.2 | W4A8 / W8A8 | vLLM-Ascend | 5.16.1 |
| GLM-5.3 | W4A8 / W8A8 | vLLM-Ascend **v0.32（tf>=5.19）** | 5.16.1 |
| GLM-5.3-Flash | W4A8 | vLLM-Ascend 0.30/0.32 | 5.16.1 |
| DeepSeek-V4.1-Flash | FP4/FP8 -> INT4 | vLLM-Ascend 0.32 | 手工 config 解析 |
| OPT | INT8 / GPTQ | vLLM | >=5.12 |

详见 `docs/guide/model-support.md` 与 `docs/deployment/model-runtime-matrix.md`。

## Installation

```bash
pip install -e . -v --no-build-isolation
```

Requires CANN environment with `ASCEND_HOME_PATH` set.

## Quick Start

### Quantization

```bash
# Use mirror if HuggingFace is inaccessible
export HF_ENDPOINT="https://hf-mirror.com"

# INT8 dynamic
python tools/run.py -c configs/opt/int8_dynamic/opt_125m-w8a8.yaml

# GPTQ
python tools/run.py -c configs/opt/gptq/opt_125m-w4a16.yaml

# W4A8 PTQ (Ascend NPU)
python tools/run.py -c configs/glm5/gptq/glm5_3-w4a8_l0_clip_lo05_omni.yaml

# Qwen3.8-Flash-Next W4A8 (requires transformers 5.16.1 + tokenizers 0.23.1)
python tools/run.py -c configs/qwen4_exp/gptq/qwen38_flash_next-w4a8.yaml

# DeepSeek-V4.1-Flash FP4/FP8 -> INT4 (data-free)
python tools/run.py -c configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8_g0_noshared_1017.yaml

# 启动前自检：必须输出 npu True，否则量化会静默回退 CPU
PYTHONPATH=src python -c "import torch, npuslim; \
from npuslim.core.backend import bh; print(bh.detected_name, bh.has_npu)"
```

### Deployment (vLLM)

```bash
bash tools/serve/deploy_vllm.sh outputs/opt/int8_dynamic/opt_125m-w8a8 -d 0 -t 1
```

### Evaluation

**LM-Eval Harness** (supports 3 backends: `vllm`, `hf`, `api`):

```bash
# vLLM backend (fastest, direct loading - no server needed)
bash tools/eval/run_lmeval.sh outputs/model --backend vllm --tasks wikitext -d 0

# HuggingFace backend
bash tools/eval/run_lmeval.sh outputs/model --backend hf --tasks wikitext -d 0

# API backend (requires running server)
bash tools/serve/deploy_vllm.sh outputs/model -d 0 -t 1
bash tools/eval/run_lmeval.sh outputs/model --backend api --tasks wikitext
```

**Stress Test** (requires running vLLM server):

```bash
# Step 1: Deploy vLLM server first
bash tools/serve/deploy_vllm.sh outputs/model -d 0 -t 1

# Step 2: Run stress test against running server
bash tools/eval/run_stress_test.sh outputs/model
```

## Tool Scripts

| Script | Description |
|-------|-------------|
| `tools/serve/deploy_vllm.sh` | Deploy vLLM inference server |
| `tools/eval/run_lmeval.sh` | Run lm-evaluation-harness (backends: vllm, hf, api) |
| `tools/eval/run_stress_test.sh` | Run stress test via API (requires running server) |
| `tools/eval/` | 通用评测探针（text / code / multimodal / long-context / ...） |
| `tools/qad/` | QAD 训练 / 合并 / 重编码 / 对齐闸门 |
| `tools/qad/data/` | QAD 语料盘点 / 去重 / 配比采样 |
| `tools/convert/` | FP4/FP8 -> INT4 验收、后处理、产物校验 |
| `tools/deploy/examples/dsv41/` | DeepSeek-V4.1 A2 部署示例 |
| `tools/serve/patches/` | 部署运行时补丁 |
| `tools/eval/patches/` | 评测 harness 补丁 |

### Common Options

Server deployment options:
- `-d, --devices` - Device IDs (e.g., `0,1` or `4,5`)
- `-t, --tp` - Tensor parallel size
- `--gpu-memory` - GPU memory utilization (default: 0.8)
- `--max-model-len` - Max model length (default: 4096)
- `-q, --quantization` - Quantization method (auto-detected on NPU)

LM-Eval options:
- `--backend` - Backend type: `vllm`, `hf`, or `api` (default: vllm)
- `--tasks` - Comma-separated benchmark tasks (default: wikitext)
- `--limit` - Limit number of samples per task
- `--log-samples` - Save model outputs for debugging

Use `--help` to see all options for each script.

## Repository Layout

```text
src/npuslim/
  core/                      # 引擎、配置、后端抽象
  tasks/                     # compressor / saver 等任务
  algorithms/quantization/   # INT8 / GPTQ / QuIP / SparseGPT / W4A8 / FP4FP8ToInt4
  models/                    # 模型适配
  qad/                       # QAD 库
  plugins/                   # vLLM / transformers / Ascend 插件
tools/
  qad/                       # QAD 流水线
  eval/                      # 通用评测探针
  convert/                   # 转换 / 验收 / 后处理
  deploy/examples/           # 部署示例
  serve/patches/             # 部署运行时补丁
configs/
docs/
```

## Configuration

Edit config files in `configs/<model>/<algo>/` to customize model path, quantization parameters, and pipeline tasks.

```yaml
model:
  model_path: your/model/path

pipeline:
  - type: ptq
    algo_name: INT8Dynamic
```

## Documentation

- 量化算法总览：`docs/guide/quantization/overview.md`
- W4A8 配方：`docs/guide/quantization/w4a8.md`
- QAD：`docs/guide/quantization/qad.md`
- FP4/FP8 -> INT4：`docs/guide/quantization/fp4fp8-to-int4.md`
- 模型适配与版本矩阵：`docs/guide/model-support.md`、`docs/deployment/model-runtime-matrix.md`
- 部署与评测：`docs/deployment/serving.md`、`docs/deployment/evaluation.md`
- DeepSeek-V4.1 A2 部署：`docs/deployment/deepseek-v41-a2.md`

## Known Limitations

- 不同模型对 `transformers` / `tokenizers` 的要求不同，没有单一环境能覆盖全部；
- 部署由 vLLM-Ascend 镜像决定，不由本仓库依赖决定；
- W4A8 需 per-channel（`group_size=0`）；per-group 在部分版本不可部署；
- vLLM-Ascend 0.32 不支持 `W4A16 for layer_type=linear`，部署请用 W4A8/W8A8；
- W4A16 是 GLM-5.2 时期的早期路径，旧产物不要直接套新镜像；
- GLM-5.3 部署需要 vLLM-Ascend v0.32 / `transformers >= 5.19`；
- 内部评测报告和实验产物不随仓库发布。

## Architecture

- `src/npuslim/core/` - 引擎编排、配置、后端抽象（CPU/CUDA/NPU）
- `src/npuslim/tasks/` - 流式量化任务与保存器
- `src/npuslim/algorithms/quantization/` - 量化算法（INT8Dynamic、GPTQ、QuIP、SparseGPT、W4A8、FP4/FP8->INT4）
- `src/npuslim/models/` - 模型适配
- `src/npuslim/qad/` - QAD（STE、teacher cache、KL/CAKLD、旋转折叠）
- `src/npuslim/plugins/` - vLLM / transformers / Ascend 集成

## License

Apache-2.0
