# Qwen3-30B-A3B 结构化剪枝

面向 Ascend NPU 的补充工具：统计专家和通道重要性、测量逐层 KL 代价、用动态规划分配预算，再评测剪后模型。适用模型为 **Qwen3-30B-A3B-Base**。

本目录直接使用 Python 脚本启动，与 NPUSlim 的流式量化任务相互独立。范围限于剪枝和 PPL/选择题评测，不包含蒸馏、自由生成和历史实验队列。代码位于 `src/npuslim/algorithms/pruning/`，尚未注册为 `tools/run.py` 的流式压缩算法。

## 文件

| 文件 | 用途 |
|---|---|
| `moe_common.py` | 原模型与异构剪后模型加载、分卡、专家计算和结构切片 |
| `moe_scores.py` | 统计真实路由下的专家贡献和通道激活 |
| `moe_price.py` | 测量每层候选结构的 KL/loss 代价 |
| `moe_prune.py` | 按双预算进行 DP 分配并保存模型，也支持均匀剪枝 |
| `moe_eval.py` | WikiText PPL、六项下游任务和结果汇总 |

五个 Python 文件原样取自 2026-12-01 的服务器源码快照。本次仅整理目录与说明，未修改计算逻辑；迁移后的代码已于 2026-12-02 完成双 NPU 小规模验证，范围见下文。

### NPU 小规模验证

在已有 Ascend 环境中使用两张可见 NPU、`EXPERTS=my_eager`、`SEQ_LEN=256` 和独立输出目录完成以下检查：

| 步骤 | 验证范围 | 结果 |
|---|---|---|
| 重要性打分 | 2 段 WikiText train，覆盖 48 层 | 192 个 float32 存储块均无 NaN/Inf |
| 候选定价 | 第 0 层，128 个专家、宽度 768 → 384，1 段 validation | KL 代价约 0.010733 |
| 均匀宽度剪枝 | 全部 48 层宽度减半，`--no_save --verify --n_verify 1` | 约 16.04B 参数，单段 test PPL 23.636 |
| 下游评测 | 基础模型，PIQA 抽样 8 题，`--max_len 256` | acc 1.0，acc_norm 0.875 |

这些数值仅用于确认执行流程和数值有限，不作为正式模型效果。此次未覆盖完整 DP 搜索、专家数量裁剪、权重保存/重新加载、完整评测或蒸馏。预检查记录的版本为 `torch 2.10.0+cpu`、`torch_npu 2.10.0.post4`，日志确认模型分配到 `npu:0` 和 `npu:1`。

### 蒸馏范围

剪枝后可直接使用本目录评测，也可读取已经完成恢复训练的同格式检查点。蒸馏是可选的后续恢复步骤，本次补充代码不提供训练入口。展示结果时请区分“剪枝后直接评测”和“蒸馏后评测”；仅执行本目录命令不会复现蒸馏后的成绩。

若后续需要复现恢复训练，再单独加入经过验证的 `moe_kd_checkpoint_gloo.py`，同时说明训练数据、token 预算、8 卡 FSDP2、HCCL/Gloo 分工和优化器恢复方式。

## 环境与数据

在已配置 CANN 的 Python 环境中运行，需要 `torch`、`torch_npu`、`transformers`、`numpy`、`safetensors`。服务器快照记录的版本是：

| 组件 | 版本 |
|---|---|
| torch | `2.10.0+cpu` |
| torch_npu | `2.10.0.post4` |
| transformers | `5.14.1` |
| numpy | `1.26.4` |
| safetensors | `0.8.0` |

这是环境记录，不是通用安装命令；NPU 是否可用应通过 `torch.npu.is_available()` 检查。此代码依赖融合专家张量 `gate_up_proj` / `down_proj` 的模型实现，不能直接假定兼容旧版 Transformers。

准备以下本地文件，仓库不附带模型或数据：

- 原模型及 tokenizer：`Qwen3-30B-A3B-Base` 的完整 Hugging Face 目录。
- WikiText：`train.txt`、`validation.txt`、`test.txt`。分别用于打分、定价和评测；复现实验时保持原有文本转换方式。
- 可选下游数据：`arc_easy.jsonl`、`arc_challenge.jsonl`、`hellaswag.jsonl`、`piqa.jsonl`、`winogrande.jsonl`、`mmlu.jsonl`。

下游 JSONL 每行使用预先构造好的提示和候选，`label` 为从 0 开始的正确选项编号：

```json
{"ctx": "Question: ...\nAnswer:", "conts": [" A", " B", " C", " D"], "label": 0}
```

对于候选各有不同上下文的任务，也支持 `{"pairs": [["context", "continuation"], ...], "label": 0}`。MMLU 的 5-shot 示例应已包含在 `ctx` 中；脚本不会自动下载或生成题单。

## 运行

以下命令在容器内执行，以仓库位于 `/workspace/ozw/npuslim` 为例。宿主机可先通过 `docker exec -it ozw bash` 进入环境。

使用下面的文件路径启动方式；Python 会从脚本所在目录找到 `moe_common.py`，因此五个原始脚本不需要修改导入。本版未提供 `python -m npuslim.algorithms.pruning...` 的启动方式。

```bash
cd /workspace/ozw/npuslim
export MODEL=/workspace/ozw/models/Qwen3-30B-A3B-Base
export DATA_DIR=/workspace/ozw/datasets/wikitext_txt
export OUT_DIR=/workspace/ozw/outputs/qwen3_moe_pruning
export PRUNED_ROOT=/workspace/ozw/models/pruned
export SEQ_LEN=2048
export EXPERTS=my_eager
export ASCEND_RT_VISIBLE_DEVICES=0,1
```

这些路径均可通过环境变量修改。`OUT_DIR` 存统计、价目表和评测缓存，`PRUNED_ROOT` 存剪后模型。

### 1. 打分与定价

```bash
python -u src/npuslim/algorithms/pruning/moe_scores.py --src base --n_calib 128 --seed 0
python -u src/npuslim/algorithms/pruning/moe_price.py --src base --n_score 32
```

定价可按层拆分到多组卡，例如 `--layers 0-11 --part a`；48 层必须全部覆盖，再运行 DP。不同分块用不同 `--part`，但共享本轮 `OUT_DIR`。

### 2. 剪枝

```bash
python -u src/npuslim/algorithms/pruning/moe_prune.py \
  --src base --keep 0.5 --keep_active 0.5 --name paper_single50 --verify
```

`--keep` 约束专家总参数预算，`--keep_active` 约束每 token 激活的专家参数预算，都相对原模型计算；不是整个模型总参数精确减半。保留 top-k 路由，同时允许每层专家数量和宽度不同。`--verify` 在 NPU 上检查剪后模型的少量 WikiText 段。

均匀宽度对照可用 `--uniform 1,0.5 --name paper_uniform50`；仍需先生成专家/通道打分，但不需要价目表。

### 3. 评测与汇总

先测 PPL；若没有准备下游 JSONL，只运行这一条即可：

```bash
python -u src/npuslim/algorithms/pruning/moe_eval.py \
  --models base,paper_single50 --what ppl
```

准备好下游数据后：

```bash
python -u src/npuslim/algorithms/pruning/moe_eval.py \
  --models base,paper_single50 --what tasks \
  --data_dir /workspace/ozw/datasets/eval

python src/npuslim/algorithms/pruning/moe_eval.py --report \
  --models base,paper_single50 --ref paper_single50
```

六项任务为 ARC-Easy、ARC-Challenge、HellaSwag、PIQA、WinoGrande、MMLU。部分任务采用候选总 logP，部分采用按字符长度归一化的 logP，具体主指标见 `moe_eval.py` 的 `MAIN`。这套离线协议应与仓库 LM-Eval 结果分别标明。

## 输出与 NPU 经验

- 剪后目录包含 `prune_info.json`、`kept.pt` 和 `model.safetensors`，分别记录异构结构、父专家/通道索引和权重；需要本目录的 `load_pruned()` 重建模型，不能直接视为通用 HF/vLLM 检查点。
- 示例使用 `EXPERTS=my_eager` 逐专家计算。共享模块也保留了项目的 NPU GMM 实现，但切换算子后应核对数值；仅前向能跑不能证明梯度正确。本工具不启动训练。
- 两张可见 NPU 按连续层分片；可以在单个 8 卡节点上用不同卡组并行做独立定价分块或评测不同模型。
- 模型名、数据、种子或评测参数改变时，应使用独立 `OUT_DIR`。历史缓存名没有覆盖全部配置，同名文件可能被复用；同一模型的相同评测文件也不要由多个进程并发写入。
- `--limit` 只控制下游任务抽样，不缩减 WikiText PPL。下游子集试跑会使用独立缓存文件名。
- 每次变更运行环境，先检查 NPU 可见性、模型加载和小规模评分，再执行完整实验。语法检查不能代替 NPU 数值验证。
