# 模型运行时矩阵

> 明确“模型 × 量化环境 × 部署镜像”的兼容关系，避免用一个 `transformers`
> 环境硬跑所有模型。数值来自 2026-12 的 tiny/完整产物实测；未实测的项标 `待测`。

## 1 量化侧

| 模型 | 注册名 | 最低 transformers | tokenizers | 实测备注 |
|---|---|---|---|---|
| Qwen3 / Qwen3-MoE | `Qwen3` | 5.5.4 通过 | 0.22.2 | tiny W4A8 PASS |
| Qwen3-VL | `Qwen3VL` | **5.16.1** | 0.23.1 | tiny W4A8 PASS；5.5.4 下 RoPE device 失败 |
| Qwen3.5 | `Qwen3_5` | >=5.16.1 | 待测 | VLM；tiny 未跑 |
| Qwen3.8-Flash-Next | `Qwen4Exp` | **5.16.1（含 qwen4_exp）** | 0.23.1 | tiny PASS；5.16.0.dev0 不含 qwen4_exp |
| GLM-5 / GLM-5.2 | `GLM5` | 5.16.1 | 0.23.1 | tiny W4A8 PASS |
| GLM-5.3 | `GLM5` | 5.16.1 | 0.23.1 | tiny + 完整 W4A8 PASS |
| GLM-5.3-Flash | `GLM5Next` | **5.16.1** | 0.23.1 | tiny + 完整 W4A8 PASS |
| DeepSeek-V4.1-Flash | `DeepSeekV41` | 手工 config 解析 | 可选 | tiny e2e PASS；<=5.19 不依赖 AutoConfig |
| OPT | `OPT` | >=5.12 | 待测 | 基础模型 |

要点：

- `transformers` v5 不是完全向下兼容：`from_config → _from_config`、
  tokenizer `TokenizersBackend`、新模型类只在较新版本出现；
- 仓库有 shim，但**没有运行时版本门禁**；建议按模型固定环境，并做 5.12 / 5.16.1
  两档 smoke；
- 量化环境按模型分档，不能只看“版本号够新”。

## 2 部署侧

| 模型 | 镜像 | vLLM-Ascend | 拓扑 | 关键约束 |
|---|---|---|---|---|
| Qwen3.8-27B | 待补 | 待补 | TP=2 | W4A8 约 29 GB |
| Qwen3-VL-32B | 待补 | 待补 | TP=2 | W4A8 约 26 GB |
| Qwen3.8-Flash-Next | `v0.32.0rc1-a3` | 0.32.0 | TP8+EP8 | PLE CPU offload、32K、`mamba-cache-mode align` |
| GLM-5.3-Flash | `v0.30.0rc2-a3` | 0.30.0 | TP8+EP8（单节点） | 32K、vision tower FLOAT |
| GLM-5.3 | **`v0.32.0rc1-a3`（必须）** | 0.32.0 | TP8+EP8 | 32K、纯文本、per-channel |
| DeepSeek-V4.1-Flash | `v0.32.0rc1-a3` + A2 配置 | 0.32.0 | DP2×TP8×EP16 | `g=0` per-channel、shared experts BF16、engram FP8 透传 |

## 3 兼容性结论

- **部署兼容性以镜像为准**，不以仓库依赖为准；
- vLLM-Ascend **v0.32 不支持 `W4A16 for layer_type=linear`**，部署 smoke 用
  W4A8/W8A8；W4A16 旧产物需 v0.23 等旧镜像；
- W4A8 需 **per-channel**（`group_size=0`）；per-group 在部分版本无法部署；
- **GLM-5.3 必须 v0.32 / transformers >= 5.19**：v0.30（tf 5.14.1）拒绝
  `layer_types=indexed_attention`（该字段由保存 config 时派生，源模型没有）；
  旧版 transformers 会自行派生 `deepseek_sparse_attention`，二者是不同版本的枚举名，
  不要静默归一化；
- GLM-5.3 无 `vision_config` / `image_token_id`，MMMU 等视觉评测只适用于
  GLM-5.3-Flash / Qwen3-VL / Qwen3.8-Flash-Next。

## 4 2026-12 实测环境

| 环境 | transformers | tokenizers | 用途 |
|---|---|---|---|
| Qwen3 量化容器 | 5.5.4 | 0.22.2 | Qwen3 tiny |
| GLM-5.3 量化容器 | 5.16.0.dev0 | 0.23.1 | 缺 qwen4_exp；搭配 5.16.1 源码可用 |
| 本地 `tmp_t5161` | 5.16.1 | 0.23.1 | Qwen4Exp / GLM5Next / Qwen3-VL |
| v0.32 部署镜像 | 5.19.0 | 0.23.3 | Qwen3.8-Flash-Next / GLM-5.3 |
| v0.30 部署镜像 | 5.14.1 | — | GLM-5.3-Flash（GLM-5.3 不可用） |

## 5 待测项

- [ ] Qwen3.5 tiny 量化；
- [ ] Qwen3.8-27B / Qwen3-VL-32B 的部署镜像与 TP2 smoke；
- [ ] 多节点拓扑（DP/EP/PP）与 HCCL 参数；
- [ ] 为各模型加运行时版本 guard；
- [ ] CI 增加 5.12 / 5.16.1 两档 smoke。
