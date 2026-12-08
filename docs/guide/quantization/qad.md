# QAD（量化感知蒸馏）

> QAD = Quantization-Aware Distillation。在 PTQ 产物之上，用 BF16 教师模型的
> 输出分布继续训练少量补偿参数（LoRA / scale / rotation），把量化损失拉回来。

## 1. 适用场景

- 底座：W4A8 / W8A8 量化产物，或反量化后的部署权重；
- 教师：BF16（或更高精度）同架构模型；
- 学生：冻结量化权重 + 可训练 LoRA（默认）或 scale-only；
- 目标：降低与教师的 KL / 输出分布差，改善 ppl 与下游任务。

当前主要面向 GLM-5.2 / 5.3 系列，GLM-5.3-Flash 复用同一套组件。

## 2. 代码结构

```text
src/npuslim/qad/
  ste.py / ste_experts.py       # STE fake-quant；专家级 STE（dense / EP）
  teacher_cache.py              # top-K teacher logits 缓存读取
  kl_loss.py                    # forward/reverse KL、CAKLD
  lora.py                       # ExpertLoRA（B 零初始化）
  rotation*.py / glm_rotation*  # 旋转折叠 / GLM 变体
  deploy_scales.py              # 部署产物 SSZ scale 读写
  eval_qad_*.py                 # 对齐/ppl 评测
tools/qad/
  ds_train_glm.py               # 生产训练（多机 world=32）
  ds_train_tiny_glm.py          # tiny 单卡冒烟
  ds_train_t7.py / fsdp_train_t7.py
  merge_qad_model.py            # 合并 LoRA/scale 回权重
  reencode_qad_deliverable.py   # 重编码为部署产物
  align_gate_products.py / align_ssz_gate.py
  data/                         # 语料盘点、配比、trajectory 采样
```

## 3. 流水线

```text
1. 准备语料与配比              tools/qad/data/
2. 离线算 teacher top-K logits  precompute/
3. 训练（LoRA / scale）         ds_train_glm.py
4. 合并 checkpoint              merge_qad_model.py
5. 重编码为部署产物             reencode_qad_deliverable.py
6. 对齐门 / 正确性检查          align_gate_products.py
7. 评测（ppl / MMLU / 下游）     tools/eval/
```

## 4. 环境契约

```text
SHARED / SHARED_HOST / YLT      共享盘路径
NPUSLIM_SRC                     npuslim 源码根（必须指向实际仓库）
QAD_ROOT                        QAD 工作目录（precompute / qad_data）
GLM_TRAIN / OFFLOAD_PARAM       训练模式
QAD_FLUSH_MODE / QAD_SLAB       显存/临时量控制
QAD_EP / QAD_COMPOSE            EP 派发、post|deploy 复合
GLM_DEPLOY_SCALE_DIR            部署 scale 目录
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

`deepspeed` 不在基础镜像内时，用共享盘依赖：

```bash
export PYTHONPATH=/path/to/qad_deps/pkg:$PYTHONPATH
```

> **坑**：训练脚本曾把 `sys.path[0]` 硬编码到旧的 `<SHARED>/ylt/npuslim/src`，
> 会静默压过 `PYTHONPATH`，让人误以为在跑当前仓库的代码。现改为读取
> `NPUSLIM_SRC`；从其他 worktree 启动时**务必显式设置** `NPUSLIM_SRC`。

## 5. 最小冒烟（tiny GLM，单卡）

```bash
cd <repo>
export SHARED=/llm_infer_workspace SHARED_HOST=/home/yult/llm_infer_workspace
export YLT=$SHARED/ylt
export NPUSLIM_SRC=$PWD/src
export QAD_ROOT=$YLT/glm52-qad
export PYTHONPATH=$YLT/qad_deps/pkg
export ASCEND_RT_VISIBLE_DEVICES=0

python -m torch.distributed.run --nproc_per_node=1 \
  tools/qad/ds_train_tiny_glm.py \
  --steps 2 --save-every 2 --save-dir /tmp/qad_tiny
```

期望日志：

```text
[GPTQ] ...（无）
[CompressorTask] ...（无）
  GLM MoE 层 STE 包装 4 个（dense 跳过）；可训练 7.1M
  step   0: loss=... grad_norm=...
  step   1: loss=... grad_norm=...
  saved .../lora_step2_final.pt
```

`--skip-fake-quant` 用于“学生=教师”的对照诊断。

## 6. loss 语义与读数

- 损失是 **top-K 截断 KL + 均匀尾近似**，数学上非负；
  由于截断与尾近似，**数值会轻微转负，且以“向 0 收敛”为健康方向**；
- 生产 GLM-5.2 实测（deploy 复合）：step0 `-0.7049` → `-0.4165` →
  `-0.12 ~ -0.16` → 平台 `-0.07 ~ -0.18`，同期 ppl 5.8051 → 5.6246（−3.11%）；
- **跨 run 的 loss 不可直接比较**：流式采样器跨 run 非确定（同配置 step0
  可差 ~0.66）。判断收敛要用同场评测，而不是不同 run 的 loss 绝对值；
- `--skip-fake-quant` 的“loss≈0”只在教师缓存与学生前向**逐位一致**时成立
  （同后端、同窗口）。tiny 缓存的 top-K logits 由 vLLM 生成、学生走
  transformers，二者不保证逐位一致，因此该判据**不作为 tiny 的门禁**，
  只作诊断。

## 7. 已知问题与约束

| 问题 | 状态 |
|---|---|
| ZeRO-3 `world==1` 时 gather 返回参数视图，原地写回污染参数并跨 step 串图 | 已修（世界=1 返回 clone） |
| 开启 activation checkpoint 时同一问题表现为 `CheckpointError`（重算 metadata 不一致） | 随上一条一起修复；2 step（含 checkpoint）已通过 |
| tiny 脚本 `sys.path` 覆盖 `PYTHONPATH` | 已修（改用 `NPUSLIM_SRC` / `QAD_ROOT`） |
| teacher cache 体积大（top-100, 数百 GB） | 设计使然；按需分片 |
| 训练依赖 deepspeed / 特定 torch 组合 | 记录在 QAD 环境文档 |
| EP 路径的多机通信与步时 | 生产脚本已支持；参考 `QAD_EP=1` |

## 8. 测试

```bash
PYTHONPATH=src pytest -q tests/qad
# 81 passed
```

覆盖：STE 数值、LoRA 梯度、KL 语义、EP 派发、world=1 gather 拷贝等。

## 9 环境依赖（参考）

- 已验证组合：`torch 2.x` + `transformers 5.12 / 5.16.1` + `deepspeed 0.19.6` + `torch_npu`；
- `deepspeed` 通常不在基础镜像内，需要把共享依赖目录加入 `PYTHONPATH`：

  ```bash
  export PYTHONPATH=<shared>/qad_deps/pkg:$PYTHONPATH
  ```

- 训练脚本依赖 `NPUSLIM_SRC` / `QAD_ROOT` 指向实际源码与 teacher cache 目录；
- `activation checkpoint` 在 ZeRO-3 `world==1` 下已可用（需包含 `world==1` gather
  修复的版本）；
- 具体镜像 tag、容器名、venv 路径属于环境细节，不随仓库发布。
