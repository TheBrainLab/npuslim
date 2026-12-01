# 示例

每个目录是一条完整流水线，按 `step1` 到 `step5` 跑。变量说明在仓库根目录的 `README.md`。

| 目录 | 内容 |
|---|---|
| `glm5_2_dflash/` | GLM-5.2 DFlash |
| `qwen3_8b_dflash/` | Qwen3-8B DFlash。四个 Qwen 目录的数据只在这里生成一次 |
| `qwen3_8b_eagle/` | Qwen3-8B Eagle3 |
| `qwen3_8b_dspark/` | Qwen3-8B DSpark |
| `qwen3_8b_mtp/` | Qwen3-8B MTP |

GLM-5.2 的原始模型：

https://www.modelscope.cn/models/ZhipuAI/GLM-5.2

再生回复和隐状态用由它量化得到的 W8A8 权重，`QUANTIZATION=ascend`，张量并行 16 或 32。训练配置可以指向原始模型，词嵌入、输出头和最终 norm 从 W8A8 权重读取。
