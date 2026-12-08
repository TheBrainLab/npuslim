# 各模型部署实践

> 按模型记录部署镜像、vLLM-Ascend 版本、拓扑、关键 flags、已知问题与实测结果。
> **部署兼容性以镜像为准，不以本仓库的 Python 依赖为准。**

## 1 通用原则

- 部署环境与量化环境分离：量化容器里的 `transformers` 版本不代表部署镜像里的版本；
- W4A8 产物加载需 `--quantization ascend`；
- 不同 vLLM-Ascend 版本对 W4A8 per-group / per-channel 的支持不同，部署前先确认
  `quant_model_description.json` 的 `group_size`；
- 长上下文/大模型优先用单节点 8 die 验证，再扩到多节点；
- 容器 root 写出的日志/结果，宿主机可能无权删除；先 `docker logs > file` 再删容器。

## 2 2026-12 完整产物验证（W4A8）

三个完整产物均为 per-channel（`group_size=0`）、`missing_shards=0`：

| 模型 | tensors | shards | 体积 | 部署镜像 | 拓扑 |
|---|---:|---:|---:|---|---|
| Qwen3.8-Flash-Next | 296,594 | 75 | 183.1 GB | vLLM-Ascend v0.32.0rc1 | TP8+EP8 |
| GLM-5.3-Flash | 147,992 | 50 | 187.6 GB | vLLM-Ascend v0.30.0rc2 | TP8+EP8 |
| GLM-5.3 | 233,519 | 158 | 413.6 GB | **vLLM-Ascend v0.32.0rc1（必须）** | TP8+EP8 |

统一启动参数（单节点 8 die、32K）：

```bash
vllm serve <artifact> \
  --quantization ascend \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 32768 --max-num-seqs 8 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.92 --trust-remote-code
```

模型特有参数：

```text
GLM 系：--limit-mm-per-prompt '{"image":5,"video":0}' --enforce-eager
        --safetensors-load-strategy prefetch
Qwen3.8-Flash-Next：--enable-prefix-caching --mamba-cache-mode align
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}'
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

实测：

| 模型 | `/health` | `/v1/models` | chat | 加载耗时 | 停止残留 |
|---|---|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 200 | `qwen38-flash-next` | ✅ | ~13 min | 0 |
| GLM-5.3-Flash | 200 | `glm53-flash` | ✅ | ~9 min | 0 |
| GLM-5.3 | 200 | `glm53-w4a8` | ✅ | ~4 min（page cache 热） | 0 |

小评测（各 20 题，仅验证“没坏”，不是精度结论）：

| 模型 | gsm8k | mmlu_pro | mmmu | ppl 12 窗 |
|---|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 0.80 | 0.60 | 0.60 | 2.9690 |
| GLM-5.3-Flash | 0.90 | 0.70 | 0.55 | 2.9303 |
| GLM-5.3 | 0.95 | 0.75 | N/A（纯文本） | 2.7188 |

## 3 GLM-5.3-Flash（GLM5Next，多模态）

| 项 | 值 |
|---|---|
| 镜像 | vLLM-Ascend v0.30.0rc2（v0.32 亦可） |
| 拓扑 | 单节点 TP8+EP8；A2 上可用双节点 DP2/TP8 |
| 产物 | W4A8 per-channel，187.6 GB / 50 shards |
| 关键 flags | `--quantization ascend`、`--enable-expert-parallel`、`--max-model-len 32768` |
| 已知问题 | vision tower 保持 FLOAT；多图请求需 `limit_mm_per_prompt`；`--enforce-eager` 更稳 |
| 评测 | MMMU、OCRBench、DocVQA、MMLU-Pro、GPQA |

## 4 GLM-5.3 / GLM-5.2（GLM5，纯文本）

| 项 | 值 |
|---|---|
| 镜像 | **GLM-5.3 必须 vLLM-Ascend v0.32 / transformers ≥ 5.19** |
| 拓扑 | 单节点 TP8+EP8（413.6 GB）；更大上下文可扩到 2 节点 |
| 产物 | W4A8 / W8A8 / BF16 |
| 关键 flags | `--quantization ascend`、EP/TP 按产物；KV cache int8 可选 |
| 已知问题 | MLA latent 投影保持 BF16；per-group 不可部署；长上下文 KV 池 |
| 评测 | MMLU-Pro、GSM8K、LCB、GPQA、NIAH、ppl |

**版本约束（2026-12 实测）**：

- v0.30（transformers 5.14.1）加载 config 时报
  `layer_types entries must be in (...) but got ['indexed_attention']`；
- 源模型 `config.json` 没有 `layer_types`，该字段是保存 config 时派生的；
- v0.32（transformers 5.19.0）可正常解析并服务；
- GLM-5.3 无 `vision_config` / `image_token_id`，是**纯文本**模型，MMMU 不适用。

## 5 Qwen3.8-Flash-Next（Qwen4Exp，多模态）

| 项 | 值 |
|---|---|
| 镜像 | vLLM-Ascend v0.32.0rc1 |
| 拓扑 | 单节点 8×64 GB，TP8+EP8 |
| 产物 | W4A8 per-channel，183.1 GB / 75 shards |
| 关键 flags | `--mamba-cache-mode align`、`--engram-config '{"cpu_offload":true,"dp_shared_memory":false}'`、`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`、`--enable-prefix-caching` |
| 已知问题 | PLE 表约 100 GB，需 CPU offload；`weight_scale` 以 BF16 加载；`causal_conv1d` 可能回退 |
| 评测 | MMLU-Pro、GSM8K、MMMU、OCR、LCB、ppl |

## 6 Qwen3.8-27B / Qwen3-VL-32B

| 项 | 值 |
|---|---|
| 镜像 | 待补 |
| 拓扑 | TP=2 |
| 产物 | Qwen3.8-27B W4A8 约 29 GB；Qwen3-VL-32B W4A8 约 26 GB |
| 关键 flags | `--quantization ascend`、`--max-model-len` 按评测轴 |
| 已知问题 | W4A8 logprob 口径比生成式更敏感；OCR 子集偏易 |
| 评测 | MMLU / CoT / GSM8K / MMMU / OCR / DocVQA / C-Eval / LCB / NIAH / perf |

## 7 DeepSeek-V4.1-Flash（FP4/FP8→INT4）

| 项 | 值 |
|---|---|
| 镜像 | vLLM-Ascend v0.32.0rc1 + A2 配置 |
| 拓扑 | 2×（8×64 GB），DP2×TP8×EP16 colocated |
| 产物 | 官方 W8A8 / npuslim W4A8（per-channel，shared experts BF16） |
| 关键 flags | V2 runner、**不要设置** `HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_INTRA_ROCE_ENABLE=1`、async scheduling、engram `dp_shared_memory=true`、`--ipc=host` |
| 已知问题 | 必须挂 driver/firmware/slog/Ascend；`g=0 per-channel`；shared experts 用 `g0_noshared` |
| 评测 | MMLU-Pro / GSM8K / LCB / MMMU / OCRBench / ppl |

详见 `docs/deployment/deepseek-v41-a2.md`。

## 8 已知版本约束汇总

| 约束 | 说明 |
|---|---|
| W4A8 per-group | vLLM-Ascend 部分版本不可部署，需 per-channel（`group_size=0`） |
| W4A16 linear | vLLM-Ascend v0.32 不支持，需 v0.23 等旧镜像；旧产物不要套新镜像 |
| GLM-5.3 | 部署需 v0.32 / transformers ≥ 5.19（config `layer_types`） |
| 一个环境不能覆盖所有模型 | 量化按模型分档（Qwen4Exp/GLM5Next 需 5.16.1+） |
| ppl 探针 | `--tokenizer-dir` 用**源模型目录**，避免旧 transformers 解析产物 config |

## 9 待补

- [ ] 每个模型的镜像完整 tag 与 vLLM-Ascend commit；
- [ ] 每模型最小启动命令与 HBM/KV 实测；
- [ ] 多节点拓扑与 HCCL 参数；
- [ ] 失败案例与修复链接。
