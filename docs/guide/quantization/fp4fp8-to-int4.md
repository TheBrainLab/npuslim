# FP4/FP8 → INT4（Ascend W4A8）数据无关转换

面向 **DeepSeek-V4.1-Flash** 类源 checkpoint（`quant_method: fp8` + `weight_block_size: [32,32]` +
`scale_fmt: ue8m0` + `expert_dtype: fp4`）的数据无关（data-free）权重转换，产出 Ascend
`W4A8_DYNAMIC` 工件（vLLM-Ascend 可加载格式，与 GLM-5.3 W4A8 部署链路同构）。

设计/可行性全文见 `docs/design/deepseek-v41-fp4fp8-to-int4-plan.md`。

## 1. 原理

这是**纯权重转码**，不做校准、不跑前向（NPU 仅在部署端消费产物）：

```
FP8(E4M3) × E8M0(32×32块)      ─┐
                                ├─ decode → BF16/fp32 → per-group INT4 RTN → Ascend 打包
FP4(E2M1 nibble×2/byte) × E8M0 ─┘
```

- 解码约定与 msmodelslim `decode_tensor`、官方 `inference/convert.py` bit-exact 对拍通过；
- INT4 约定：`scale = amax/7`（逐 output-channel 逐 K-组），`q = round(w/s) ∈ [-8,7]`；
- 打包：`weight` int8 `[out//2, in]` 行对补码 nibble；`weight_scale` fp32 `[out, in/g]`；
  `weight_offset` 全零；`scale_bias = 8·Σ(q·s)`（列并行 `[out,1]`，行并行 `w2/wo_b/down/o`
  `[out,16]`）——与 `GPTQQuantLinear._pack_ascend`、msmodelslim `w4a8_pack_int4` 字节级对拍通过。

## 2. 用法

```bash
# CPU 容器运行（无需 NPU；转换全程纯张量运算）
docker run -d --name dsv41-convert \
  -v /home/yult/llm_infer_workspace/ylt:/ws -v /mnt/slow:/mnt/slow \
  -w /ws/npuslim_repo_glm53 -e PYTHONPATH=/ws/npuslim_repo_glm53/src \
  vllm-ascend-npuslim:v0.23.0rc1-a3 \
  python tools/run.py -c configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8.yaml
```

配置要点（`configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8.yaml`）：

| 参数 | 说明 |
|---|---|
| `group_size: 32` | per-group 粒度；`0`=per-channel。32 与源 FP4 scale 粒度对齐，FP4→INT4 近无损 |
| `quantize_mtp: true` | MTP（DSpark draft）层同构，一并转换 |
| `ignore_layers` | 额外跳过；命中已量化模块会**反量化为 BF16**（如 `layers.*.attn.*` 仅转 FFN） |
| `execution.chunk_size: 1` | 必须：engram 层（layers.1/14）单层峰值 ~115GB，1TB 内存主机安全 |

## 3. 转换范围（DeepSeek-V4.1-Flash）

| 处理 | 模块 |
|---|---|
| **W4A8** | `attn.wq_a/wq_b/wo_a/wo_b/wkv`、`attn.compressor.wkv`、`ffn.experts.*.w1/w2/w3`（FP4）、`ffn.shared_experts.w1/w2/w3`（FP8）、`mtp.*.main_proj` 及 MTP 同构层 |
| **原样 FLOAT** | `embed`/`head`（BF16）、`ffn.gate`（router）、norms、`attn.indexer.wk/weights_proj`（BF16）、`engram.embed.weight/scale`（字节不变，~98GB+3GB ×2）、`hc_*`/`attn_sink`（F32）、`vision.*`（BF16）、杂项小张量 |

注：engram 依赖加载端按张量 dtype 自适应读取（官方 W8A8 产物亦用此路径；其 INT8 Engram
存储为可选变体 `engram_mode: int8`，如 Phase-2a 加载验证要求再启用）。

## 4. 输出

```
<mount>/dsv41_w4a8/dsv41-flash-w4a8/
├── model-00001-of-....safetensors   # int8 打包权重 + weight_scale/offset/scale_bias (fp32)
├── model.safetensors.index.json
├── quant_model_description.json     # model_quant_type=W4A8_DYNAMIC, group_size, 逐张量类型
└── config.json                      # 已删除 quantization_config
```

## 5. 验证与已知事项

- 单测：`tests/algorithms/fp4fp8_to_int4/`（解码 golden 对拍真实模型张量、打包双实现对拍、
  算法 chunk 契约）、`tests/models/test_deepseek_v41_wrapper.py`、
  `tests/tasks/compressor/test_fp4fp8_e2e.py`（合成 mini checkpoint 全管线）。
- **部署侧（Phase-2a）**：vLLM-Ascend 对该模型的官方支持为 W8A8（专用镜像
  `quay.io/ascend/vllm-ascend:deepseek-v4.1-flash-a3`，参考 `ref_scripts/start_ep_opt_ds4.1_zzw.sh`）。
  W4A8 属新精度，上线前需：①用该镜像做加载冒烟；②核对 `vllm_ascend` W4A8 scheme 的
  per-group 支持；③核对 row-parallel 判定（`wq_a`/`wkv` 在该模型实现中是否 replicated）。
  不通则回退 per-channel（`group_size: 0`）。
