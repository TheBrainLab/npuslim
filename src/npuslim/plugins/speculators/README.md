# 投机解码

这个目录是 [NPUSlim](https://github.com/TheBrainLab/npuslim) 里的投机解码部分，面向昇腾 NPU。它训练草稿模型，并用 vLLM 做数据生成和评测。

已经跑完的组合：

- GLM-5.2 DFlash
- Qwen3-8B DFlash、Eagle3、DSpark、MTP

评测数字在 `EVAL_RESULTS.md`。模型权重和再生语料发布在 Hugging Face，运行时把下载后的路径传给脚本。

## 已发布的权重和数据

GLM-5.2 的原始模型在 [ZhipuAI/GLM-5.2](https://www.modelscope.cn/models/ZhipuAI/GLM-5.2)。数据生成和隐状态用由它量化得到的 W8A8。下面是这次实验训好的草稿和再生对话：

| 内容 | 地址 |
|---|---|
| GLM-5.2 DFlash 草稿 | [DiHe/glm5_2-dflash-draft](https://huggingface.co/DiHe/glm5_2-dflash-draft) |
| GLM-5.2 再生对话 | [DiHe/glm5_2-conversations-regenerated](https://huggingface.co/datasets/DiHe/glm5_2-conversations-regenerated) |
| Qwen3-8B 再生对话 | [DiHe/qwen3_8b-conversations-regenerated](https://huggingface.co/datasets/DiHe/qwen3_8b-conversations-regenerated) |
| Qwen3-8B DFlash | [DiHe/qwen3_8b-dflash-draft](https://huggingface.co/DiHe/qwen3_8b-dflash-draft) |
| Qwen3-8B Eagle3 | [DiHe/qwen3_8b-eagle3-draft](https://huggingface.co/DiHe/qwen3_8b-eagle3-draft) |
| Qwen3-8B DSpark | [DiHe/qwen3_8b-dspark-draft](https://huggingface.co/DiHe/qwen3_8b-dspark-draft) |
| Qwen3-8B MTP | [DiHe/qwen3_8b-mtp-draft](https://huggingface.co/DiHe/qwen3_8b-mtp-draft) |

Qwen3-8B 的四个草稿共用同一份再生对话。草稿是第 3 个 epoch 的模型权重。

## 功能

- 用目标模型重写语料、tokenize、抽取隐状态
- 训练 DFlash、Eagle3、DSpark、MTP
- 8 个任务、6 个并发的基线对比评测
- 隐状态文件的最后一层是目标模型的最终残差。DFlash、Eagle3、DSpark 使用前面的辅助层加这一层，MTP 只用最后一层

## 安装

先装好 CANN，并在当前 shell 里执行它的 `set_env.sh`，让 `ASCEND_HOME_PATH` 生效。Python 3.11。`torch`、`torch_npu`、`vllm`、`vllm-ascend` 使用与这块 NPU 匹配的构建，不要用 PyPI 上的 CUDA 版 torch 覆盖它们。这次实验用的是 vLLM 0.30.0。

```bash
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

`requirements.txt` 里每一项的用途：

| 包 | 用在哪 |
|---|---|
| torch、torch_npu | 训练。随 CANN 安装，不写进 requirements |
| vllm、vllm-ascend | 重写回复、抽隐状态、评测服务。随昇腾构建安装 |
| transformers | 词表、配置、聊天模板 |
| datasets | `prepare-data` 把对话转成训练样本 |
| safetensors | 读写检查点 |
| aiohttp | 重写回复时的并发客户端 |
| huggingface-hub | 读取模型和配置 |
| numpy | 数据预处理 |
| pydantic、pydantic-settings、typer、click | 训练和数据命令行 |
| tqdm、loguru、rich | 进度和日志 |
| httpx、openai、protobuf、psutil | 数据生成和运行时依赖 |
| guidellm、matplotlib、scikit-learn、scipy | `scripts/evaluate` 里的可选基准，不参与上面五次实验 |

仓库里的文件对应关系：

| 文件 | 作用 |
|---|---|
| `src/speculators/` | 草稿模型、训练、离线数据 |
| `hs_connectors/` | 隐状态抽取时挂到 vLLM 上的接口 |
| `scripts/launch_vllm.py` | 按指定层启动隐状态服务 |
| `examples/common/cluster.sh` | 读主机列表、把当前 shell 的 CANN 环境带到远端 |
| `examples/common/regen_responses.py` | 调用已经拉起的服务，重写 assistant 回复 |
| `examples/common/train_entry.py` | 设置 NPU 显存后进入训练 |
| `examples/common/eval_client.py` | 打一个并发、记吞吐和接受长度 |
| `examples/prompts/` | 8 个评测任务的提示 |
| `examples/glm5_2_dflash/` | GLM-5.2 DFlash |
| `examples/qwen3_8b_dflash/` | Qwen3-8B DFlash。四个 Qwen 目录的数据步骤相同，只在这里生成一次 |
| `examples/qwen3_8b_eagle/` | Qwen3-8B Eagle3 |
| `examples/qwen3_8b_dspark/` | Qwen3-8B DSpark |
| `examples/qwen3_8b_mtp/` | Qwen3-8B MTP |
| `runtime_patches/qwen3_mtp_draft.py` | 让这版 vLLM 能加载训好的 Qwen3 MTP。评测 MTP 之前要打上，说明在同目录的 README |

脚本不引用仓库以外的文件。模型目录、提示文件、主机列表、输出目录都由下面的环境变量传入。

## 启动前要设置的变量

```bash
export HCCL_SOCKET_IFNAME=你的数据网卡
export HOSTFILE=examples/hosts.example   # 改成自己的主机列表，一行一个主机，第一行是 master
```

`HOSTFILE`、`MODEL_PATH`、`DATA_DIR`、`OUTPUT_DIR`、`PROMPTS_JSONL` 可以是相对路径，也可以是你自己机器上的路径。仓库里不写这些路径。

Qwen3-8B 四个方法共用同一份 `DATA_DIR`：

```text
DATA_DIR/conversations_regenerated.jsonl
DATA_DIR/tokenized/
DATA_DIR/hidden_states/
```

## 数据

Qwen3-8B：

```bash
export MODEL_PATH=目标模型目录
export PROMPTS_JSONL=提示文件.jsonl
export DATA_DIR=数据输出目录
bash examples/qwen3_8b_dflash/step1_prepare_responses.sh
bash examples/qwen3_8b_dflash/step2_tokenize.sh
bash examples/qwen3_8b_dflash/step3_hidden_states.sh
```

GLM-5.2 的服务要做张量并行。`TENSOR_PARALLEL_SIZE` 取 16 或 32，并且要能整除注意力头数和专家数。量化权重用 `QUANTIZATION=ascend`。

```bash
export MODEL_PATH=目标模型目录
export QUANTIZATION=ascend
export TENSOR_PARALLEL_SIZE=16
export PROMPTS_JSONL=提示文件.jsonl
export DATA_DIR=数据输出目录
bash examples/glm5_2_dflash/step1_prepare_responses.sh
bash examples/glm5_2_dflash/step2_tokenize.sh
bash examples/glm5_2_dflash/step3_hidden_states.sh
```

隐状态层：Qwen3-8B 是 1、9、17、25、33，再加最终残差。GLM-5.2 是 1、17、33、49、65、78，最后一层同样是最终残差。

## 训练

学习率 5e-4，常数调度，3 个 epoch，序列长度 2048。`OUTPUT_DIR` 是检查点目录。某些节点不能写盘时，把它们的地址放进 `SPECFORGE_NO_WRITE_NODES`，用逗号分隔。

```bash
export OUTPUT_DIR=检查点输出目录
bash examples/glm5_2_dflash/step4_train.sh
bash examples/qwen3_8b_dflash/step4_train.sh
bash examples/qwen3_8b_eagle/step4_train.sh
bash examples/qwen3_8b_dspark/step4_train.sh
bash examples/qwen3_8b_mtp/step4_train.sh
```

草稿规格：

| 方法 | 结构 |
|---|---|
| DFlash | 5 层，block 16，全注意力 |
| Eagle3 | 1 层 |
| DSpark | 5 层 DFlash 骨干，加 Markov 头和置信度头 |
| MTP | 1 层完整解码器，预测 3 步。Qwen3-8B 没有原生 MTP 权重，从目标模型最后一层初始化 |

Qwen3-8B 的 mask token 是 151669。DSpark 评测的起草长度是 15。16 会让昇腾融合注意力的长度变成 17，超过内核上限。

## 评测

8 个任务：代码、数学、问答、工具、写作、翻译、摘要、科学。并发 1、4、8、16、24、32。温度 0，`max_tokens=512`，关闭 thinking。每个并发一行，写在 `EVAL_HOSTFILE` 里。

Qwen3-8B 一行是 `并发 端口 主机`。模型能放进一张卡，脚本用 8 路数据并行。

```bash
export MODEL_PATH=目标模型目录
export DRAFT_PATH=检查点目录
export OUTPUT_DIR=评测输出目录
export EVAL_HOSTFILE=评测主机列表
bash examples/qwen3_8b_dflash/step5_eval.sh
bash examples/qwen3_8b_eagle/step5_eval.sh
bash examples/qwen3_8b_dspark/step5_eval.sh
bash examples/qwen3_8b_mtp/step5_eval.sh
```

起草长度：DFlash 和 DSpark 是 15，Eagle3 和 MTP 是 3。

GLM-5.2 一行是 `并发 端口 TP 头节点 其余节点...`。量化服务加 `QUANTIZATION=ascend`。

```bash
export QUANTIZATION=ascend
bash examples/glm5_2_dflash/step5_eval.sh
```

MTP 评测前先看 `runtime_patches/README.md`。不打补丁时，这版 vLLM 要么拒绝检查点，要么用随机输出头，接受长度会停在 1。

## 目录

```text
src/speculators/          草稿模型和训练
hs_connectors/            隐状态接口
scripts/launch_vllm.py    隐状态服务
examples/glm5_2_dflash/     GLM-5.2 DFlash
examples/qwen3_8b_dflash/   Qwen3-8B DFlash
examples/qwen3_8b_eagle/    Qwen3-8B Eagle3
examples/qwen3_8b_dspark/   Qwen3-8B DSpark
examples/qwen3_8b_mtp/      Qwen3-8B MTP
examples/prompts/         评测提示
runtime_patches/          MTP 的 vLLM 补丁
```

## 许可

Apache-2.0
