# DeepSeek-V4.1-Flash FP4/FP8 → INT4（Ascend W4A8）转换 — 可行性分析与执行计划

> 2026-12-01 · 基于 npuslim_repo_glm53 @ a3dbbe4 · 源模型：`/mnt/slow/models/DeepSeek-V4.1-Flash`（ModelScope，476GB / 48 shards / 96085 tensors）
> 参考实现：`ref_repos/msmodelslim`（convert 子系统 + `model/deepseek_v4_1_flash/`）、模型自带 `inference/convert.py`
> 已确认决策：目标格式 **Ascend W4A8_DYNAMIC（per-group 可配置）**；转换范围 **全部可量化线性层**；运行环境 **vllm-ascend 容器（CPU 流式）**

---

## 1. 结论摘要

**可行**。该转换是**免校准（data-free）的纯权重转换**：源 checkpoint 已是 FP8-block/FP4 压缩格式，只需
"解码 → BF16 → INT4 逐组再量化 → Ascend W4A8 打包"。npuslim 的 streaming 管线（ChunkLoader /
CompressorTask / StreamingHuggingFaceSaver）与 W4A8 打包数学（GPTQ `_pack_ascend`）都已具备，
缺的只是三块新代码：①FP8/FP4/E8M0 解码、②新的无校准转换算法、③DeepseekV41 模型 wrapper（外加一个
大 tensor passthrough 的小扩展）。预计单人 **1.5–2 周**（含测试与全量转换验证）。

主要约束（不阻塞转换，但决定验收口径）：
- **部署路径已打通（W8A8）**：同事已用 vllm-ascend 部署该模型成功（`ref_scripts/start_ep_opt_ds4.1_zzw.sh`，
  依 vllm-ascend 官方教程 `DeepSeek-V4.1-Flash.md`）。注意其官方镜像为
  `quay.io/ascend/vllm-ascend:deepseek-v4.1-flash-a3`（vllm-ascend main + vllm ≥2026-09-11；
  **stock v0.30.0rc2/v0.32.0rc1-a3 镜像均无 deepseek_v41 模型代码**，实测 grep 零命中，不要用错镜像）。
- **W4A8 是该模型的新精度**：官方教程与同事部署均为 W8A8（官方 W8A8 产物 `Eco-Tech/DeepSeek-V4.1-Flash-w8a8`，
  Engram 为 INT8 存储）。本阶段产出 W4A8 后需做加载验证（Phase-2a）。
- transformers 5.19.0（容器内实测）**无法解析 `deepseek_v41`**（AutoConfig 报错）→ wrapper 需手工解析 config.json
  （部署侧 vLLM 走 `--trust-remote-code` + `--tokenizer-mode deepseek_v41`，不受影响）。
- engram 查找表单张 ~100GB ×2（专用 shard）→ 整张量加载会 OOM，需要文件级/分块 passthrough。

---

## 2. 源模型格式（实测，关键事实）

`config.json`: `quantization_config = {quant_method: fp8, activation_scheme: dynamic, weight_block_size: [32,32], scale_fmt: ue8m0, expert_dtype: fp4}`

### 2.1 张量分类（按 dtype/shape 实测归类）

| 类别 | 命名模式 | 存储 | scale | 逻辑形状 |
|---|---|---|---|---|
| **routed experts（FP4）** | `layers.{0..39}.ffn.experts.{0..383}.w1/w3.weight` I8 `[2304,2560]` | 2 nibbles/byte（低 nibble 在前），E2M1 码字 | E8M0 `scale [out, in_logic/32]`（沿 K 每 32 一组） | w1/w3 `[2304,5120]`，w2 `[5120,2304]`（`w2.weight I8 [5120,1152]`） |
| **dense + shared experts（FP8 block）** | `attn.wq_a/wq_b/wo_a/wo_b/wkv`、`ffn.shared_experts.w1/w2/w3`、`mtp.N.main_proj`、`engram.wkv` | F8_E4M3 2D | F8_E8M0 `[out/32, in/32]`（32×32 块） | 如 wq_a `[1280,5120]` scale `[40,160]`；wq_b `[32768,1280]` scale `[1024,40]`；wo_a `[8192,4096]` scale `[256,128]` |
| **BF16 原样** | `embed/head`（129280×5120）、`ffn.gate.weight`（router）、全部 norm、vision tower（32 blocks BF16） | BF16 | — | — |
| **F32 原样** | `hc_*`（hyper-connections）、`attn.attn_sink`、`ffn.gate.bias(.vl)` | F32 | — | — |
| **Engram 查找表** | `layers.{1,14}.engram.embed.weight` F8_E4M3 `[384006168, 256]` + `scale` E8M0 `[rows,8]`（每行 8 组×32） | 每 shard ~101.5GB，**各占一个专用 shard**（model-00047/00048） | — | ~200GB 总量 |
| **MTP ×3** | `mtp.{0,1,2}.*` 与主干同构，**128 experts/层**（dspark） | 同上 | — | — |

要点：
- **checkpoint 张量名没有 `model.` 前缀**（`layers.*`、`mtp.*`、`embed.*`、`head.*`）→ ChunkLoader `block_name="layers"`。
- FP8 块 scale 与 FP4 组 scale 均为 **E8M0（ue8m0，2 的幂）**，读法一致：byte − 127 = 无偏指数。
- 已被两个独立参考实现交叉验证解码数学：
  - `ref_repos/msmodelslim/msmodelslim/model/deepseek_v4_1_flash/checkpoint.py::decode_tensor`（L92–123）
  - 模型官方 `inference/convert.py::cast_e2m1fn_to_e4m3fn`（FP4→FP8 无损 cast，确认 nibble 布局与 LUT）

### 2.2 解码数学（实现规格）

```python
# FP8 dense（32×32 块, e4m3 × e8m0）→ bf16
w_bf16 = (w.float().reshape(n//32, 32, k//32, 32) * scale[:, None, :, None]).reshape(n, k).bfloat16()

# FP4 expert（I8 容器 = 2 nibbles/byte, 低 nibble 在前; E2M1 查表; e8m0 每 32 组）→ bf16
LUT = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]   # bit3 = 符号
values = LUT[byte & 0xF], LUT[byte >> 4]  → [out, in_logic]
w_bf16 = (values.reshape(out, in//32, 32) * scale.unsqueeze(-1)).reshape(out, in).bfloat16()

# Engram（若不 passthrough 而走解码）: (w.reshape(-1, 8, 32) * scale.unsqueeze(-1)).reshape(-1, 256)
```

### 2.3 再量化（RTN，免校准，逐 output-channel 逐组沿 K）

```
g = group_size（32/64/128/256；0 = per-channel）
per group: amax = max|W[:, kg:(k+1)g]|;  s = amax / 7;  q = clamp(round(W/s), -8, 7)
```
注：FP4→INT4 并非无损（E2M1 网格 {0,.5,1,1.5,2,3,4,6} 非均匀，INT4 均匀 15 级无法逐一精确映射），
但 g=32 与源 scale 粒度对齐，requant 误差远小于 FP4 本身的量化噪声；数值验证阶段逐层统计 MSE 确认。

---

## 3. 目标格式（Ascend W4A8_DYNAMIC，per-group 可配置）

与 GLM-5.3 W4A8 / `GPTQQuantLinear._pack_ascend`（`src/npuslim/algorithms/quantization/gptq/gptq_algo.py` L1004–1088）同构：

| 输出张量 | 形状/dtype | 说明 |
|---|---|---|
| `weight` | int8 `[out//2, in]` | W4A8 行对 nibble 打包，**二进制补码**（偶行低 nibble、奇行高 nibble，`q & 0xF`） |
| `weight_scale` | fp32 `[out, in/g]`（g=0 时 `[out,1]`） | per-group 逐组 scale |
| `weight_offset` | fp32 `[out, in/g]` 全 0 | 占位（W4A8 kernel 不读） |
| `scale_bias` | fp32 `[out,1]`（列并行）/ `[out,16]`（行并行） | `8.0 * Σ(q·s)`，补码 nibble 的 −8 偏置补偿；行并行按模块名判定（本模型 = `w2`/`wo_b`，16 为协议常数） |
| 其余张量 | 原样 + 描述 `FLOAT` | norm/router/vision/engram/hc/attn_sink/embed/head |

- `quant_model_description.json`: `model_quant_type = W4A8_DYNAMIC`，`group_size = g`，逐张量 type 表。
- 输出 `config.json` 删除 `quantization_config`（需同时覆盖顶层；msmodelslim 还会清理 `text_config` 内嵌的，npuslim saver 需对齐）。
- activation 侧为运行时 per-token int8 dynamic（kernel 行为），转换侧无需产生 activation 参数。

---

## 4. npuslim 现状与 Gap 分析

**已具备（直接复用）**
- 流式管线：ChunkLoader（safetensors index、分 chunk、resume）→ CompressorTask → StreamingHuggingFaceSaver（分片落盘 + index + `quant_model_description.json` 生成 L363–419）。
- W4A8 打包与 scale_bias 数学：`gptq_algo.py::_pack_ascend`（已在 GLM-5.2/5.3 W4A8 部署链路验证，per-channel 形态）。
- 无校准算法模板：`int8_dynamic_algo.py`（process_chunk 无 dataloader 依赖；`_update_quantization_metadata` L306–357 是 NPU 元数据写入的样板）。
- dataloader 可选（`base_task._create_data` 无 dataloader 时 `_calib_data=None`），管线天然支持免校准任务。
- 注册机制：`AlgorithmRegistry/ModelRegistry` lazy 注册（`docs/design/extensibility.md` §5.1 有完整新算法示例）。

**缺失（本需求需新增）**
1. **FP8/FP4/E8M0 解码**：全 repo 无任何 `fp8|fp4|ue8m0|scale_fmt|mxfp4` 代码（grep 零命中）。
2. **FP4FP8ToInt4 无校准算法**（per-group RTN + Ascend 打包 + tensor_types 元数据）。
3. **DeepseekV41 model wrapper**：无任何 deepseek 模型 adapter；且 transformers 解析不了 `deepseek_v41` → 需手工读 `config.json`（`text_config` 嵌套），提供 `block_name="layers"`、`num_transformer_layers=40`、`mtp_layer_names=["mtp.0","mtp.1","mtp.2"]`、skip 列表等。
4. **大 tensor passthrough**：backfill 路径整张量入内存（`task.py` L324–355），engram 单张 ~100GB 会 OOM。好消息：engram 占**专用 shard**（00047/00048），可做 shard 级/分块级拷贝。
5. **加载端 per-group W4A8**：现有 `plugins/vllm_ascend/.../w4a8_per_channel.py` 面向 group_size=0；per-group 需在部署阶段确认/补 vllm-ascend scheme（属部署阶段，不阻塞转换）。

---

## 5. 关键风险与约束

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| R1 | **W4A8 为该模型新精度**：官方/同事部署均为 W8A8；W4A8_DYNAMIC scheme（`vllm_ascend/.../methods/w4a8/w4a8.py` 存在于 main 分支源码）对 DeepseekV41 的模型代码集成、per-group 支持、专家命名均未验证 | W4A8 产物可能暂不能直接部署 | 本阶段以**数值对拍**为验收；Phase-2a 用 `deepseek-v4.1-flash-a3` 镜像做单节点加载冒烟（同事脚本为启动模板）。若 per-group 不通，退回 per-channel（g=0，`group_size` 一行配置） |
| R2 | engram/超大 tensor 内存 | 转换崩溃或极慢 | engram 专用 shard → shard 级 passthrough（或分块流拷贝）；`embed/head`（1.3GB）走常规 backfill |
| R3 | FP8 dense → INT4 精度损失 | 模型效果下降 | g 默认 32（与源 scale 粒度一致）；提供 `ignore_layers` 退路（如 dense 保持 FP8 passthrough / 仅专家转换，一行配置切换）；数值验证逐层 MSE/cos-sim |
| R4 | transformers 不识别 deepseek_v41 | wrapper 构建失败 | 手工解析 config.json（不依赖 AutoConfig/tokenizer 模型类）；tokenizer 仅作元数据保存可失败降级 |
| R5 | 输出体积/磁盘 | ~550–600GB | 写 `/mnt/slow`（879TB free）；`/home` 仅 9.5TB free 不够，避免 |
| R6 | MTP 层处理 | 漏转/误转 | 复用 CompressorTask MTP 路径（`process_mtp_chunk`），`quantize_mtp=True`；mtp 内 `main_proj`/`confidence_head` 按命名规则归类 |

---

## 6. 工作量评估

> **为什么全程 CPU 即可（无需 NPU）**：需要 NPU 的是"要跑模型前向"的校准式量化（GPTQ/AWQ/Slim 采集
> Hessian/激活分布）；本任务免校准——源 checkpoint 已是 FP8-block/FP4 强压缩格式，FP4→INT4 本质是两个
> 4-bit 格式间的转码（量化粒度不变，校准无法恢复额外信息），全程只做逐元素解码 → 逐组 amax →
> round → nibble 打包，从不执行模型。msmodelslim convert 子系统在框架层强制 data-free
> （`IRRouter.register_processor` 拒绝 `requires_calibration=True`），其 fp8 kernel 亦特意在 CPU 解码
> （NPU fp8→fp32 cast 不可靠，CPU 为 golden 路径）；npuslim 现有 `tools/convert/gptq_gpu_to_npu.py`
> 同为纯权重重打包工具，默认 CPU。NPU 的角色在**消费端**：推理时 W4A8 GEMM
> （`npu_weight_quant_batchmatmul`）+ 加载时 `npu_convert_weight_to_int4pack`，均不参与产出。
> 仅 Phase-2b（可选的校准式 GPTQ-from-FP8）需要 NPU 前向。

| WP | 内容 | 交付物 | 估时 |
|---|---|---|---|
| WP0 | 环境/基线：分支、容器运行脚本、golden 对拍 harness（直接 import msmodelslim `decode_tensor` 作参考） | scripts + tests 基线 | 0.5d |
| WP1 | 解码模块：fp8-block / fp4-nibble / e8m0（含 engram per-row 变体） | `decode.py` + 单测（对拍 bit-exact、边界用例） | 1–1.5d |
| WP2 | INT4 量化+Ascend 打包公共模块：per-group RTN、补码 nibble 打包、scale_bias 规则（本模型命名扩展） | `pack.py` + 单测（与 `_pack_ascend` per-channel bit-exact；与 msmodelslim `w4a8_pack_int4` 等价） | 1–1.5d |
| WP3 | 新算法 `FP4FP8ToInt4`：注册、process_chunk、tensor_types、on_finish 元数据 | 算法 + 单测（仿 `test_int8_dynamic_algo.py`） | 1d |
| WP4 | DeepseekV41 wrapper：手工 config 解析、命名/skip/mtp 映射、注册 | `models/deepseek_v41/` + 单测 | 1–1.5d |
| WP5 | 大 tensor passthrough：engram 命中规则 + shard 级/分块拷贝 + index/description 处理 | saver/loader 扩展 + 单测 | 1–1.5d |
| WP6 | 配置/文档/mini e2e：YAML、docs、合成 mini-deepseek_v41 checkpoint 全管线 e2e | config + docs + e2e 测试 | 1d |
| WP7 | 全量转换运行 + 数值验证（纯 CPU 流式，机器 3–6h，含 resume 重试余量） | 输出目录 + 验证报告 | 0.5–1d（人力） |
| **合计** | | | **~7–9 工作日（≈1.5–2 周）** |

---

## 7. 执行计划（P0–P7）

### P0 环境与基线（0.5d）
- 分支 `feature/deepseek-v41-fp4fp8-to-int4`。
- 运行环境（已验证）：`docker run` `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3-openeuler`，torch 2.10（含 `float8_e8m0fnu`/`float4_e2m1fn_x2`）、safetensors 0.8.0（E8M0 读写 roundtrip 实测通过）；npuslim 源码挂载，`NPUSLIM_SKIP_OPS=1 pip install -e .`（跳过 CANN 算子编译；转换全程 **CPU-only，无需 NPU**，见 §6 备注）。备选：`vllm-ascend-npuslim:v0.23.0rc1-a3` + `NPUSLIM_DEV=1`（需先核对该镜像 torch/safetensors 的 E8M0 支持）。
- **注意不要用** `deepseek-v4.1-flash-a3` 部署镜像做转换（它面向 NPU 部署；转换用任意带 torch 的 CPU 容器即可）。
- 数值基线 harness：tests 中以 `ref_repos/msmodelslim/.../deepseek_v4_1_flash/checkpoint.py::decode_tensor` 为 golden（按路径 import 或 vendor 副本），对真实模型随机抽样张量做 decode 对拍。

### P1 解码模块（WP1）
- 新增 `src/npuslim/ops/lowbit/decode.py`（或 `algorithms/quantization/fp4fp8_to_int4/decode.py`，倾向前者，GPTQ-from-FP8 阶段也能复用）：
  - `decode_fp8_block(weight_e4m3, scale_e8m0) -> bf16`（32×32 块）
  - `decode_fp4_packed(weight_i8, scale_e8m0) -> bf16`（LUT gather 实现，参考 msmodelslim checkpoint.py 的 int32-LUT 技巧提速）
  - `decode_engram_rows(...)`（每行 8×32 组变体）
  - 入口 `decode_checkpoint_tensor(name, weight, scale) -> bf16`（按 dtype/名字分发，`assert` 形状关系）
- 测试：`tests/ops/test_lowbit_decode.py`——golden 对拍（真实模型抽样张量）、全零组、scale=0xFF/NaN 守卫、fp4 LUT 全 16 码字、非 32 倍数形状报错。

### P2 量化+打包公共模块（WP2）
- 从 `gptq_algo.py` 抽取/泛化出 `src/npuslim/algorithms/quantization/pack/ascend_w4a8.py`：
  - `quantize_int4_group(weight_bf16, group_size) -> (q_int8_signed, scales_fp32)`（RTN，axis=output-channel、沿 K 逐组）
  - `pack_w4a8_ascend(q, scales, module_name) -> {weight int8 [out//2,in], weight_scale, weight_offset, scale_bias}`
  - scale_bias 行并行判定 token 扩展：`("down_proj","o_proj","w2","wo_b")`
- 测试：① per-channel（g=0）与现有 `GPTQQuantLinear._pack_ascend` 输出 bit-exact；② per-group 与 msmodelslim `core/quant_service/modelslim_v1/save/utils/pack.py::w4a8_pack_int4` 等价；③ scale_bias 公式对拍（§10.9c 公式）。

### P3 新算法 FP4FP8ToInt4（WP3）
- `src/npuslim/algorithms/quantization/fp4fp8_to_int4/fp4fp8_to_int4_algo.py`，`@AlgorithmRegistry.register("FP4FP8ToInt4", aliases=["FP8ToInt4","W4A8Convert"])`，继承 `BaseQuantizationAlgorithm`：
  - `__init__(group_size=32, bits=4, act_bits=8, save_backend=None, quantize_mtp=True, ...)`；`_quantize_mtp=quantize_mtp`
  - `process_chunk`：对每个 `*.weight` 判定——有同名 `.scale` 且 dtype∈{F8_E4M3, I8(专家)} → decode → `quantize_int4_group` → `pack_w4a8_ascend` → 写回 4 个张量并设置 `chunk.metadata["tensor_types"]`（weight→`W4A8_DYNAMIC`，scale/offset/scale_bias→`FLOAT`）；其余张量原样放行（backfill 兜底）
  - `on_finish`：仿 `int8_dynamic` `_update_quantization_metadata` 写 `ascend_quant_config`（`model_quant_type=W4A8_DYNAMIC`、`group_size`、`quant_layer_types=["Linear"]`、`include_g_idx=False`、`has_offset=False`），并删除源 `quantization_config`
  - skip 走 `should_skip_name()`（wrapper/user ignore_layers 共用机制）
- `src/npuslim/algorithms/__init__.py` 加 `register_lazy`；测试仿 `test_int8_dynamic_algo.py` + 元数据测试仿 `test_gptq_update_metadata_npu`。

### P4 DeepseekV41 wrapper（WP4）
- `src/npuslim/models/deepseek_v41/deepseek_v41_model.py`，`@ModelRegistry.register("DeepSeekV41", aliases=["DeepseekV41Flash","DeepSeekV41Flash"])`：
  - 覆写 `prepare_metadata()`：手工读 `config.json`（顶层 + `text_config`）构造轻量 config 对象（`num_hidden_layers=40`、`num_nextn_predict_layers=3` 等）；tokenizer 尝试加载、失败降级（模型目录无 tokenizer.json）
  - `block_name="layers"`；`pre=["embed"]`；`post=["head","norm"]`
  - `skip_layer_names`（保持 FLOAT）：`*.ffn.gate`（router）、`*.attn.indexer.wk`/`weights_proj`、`*.engram.embed`（P5 passthrough）、全部 norm、`*.attn.attn_sink`、`hc_*`（不在 quantize 命名内自然跳过）
  - `mtp_layer_names=["mtp.0","mtp.1","mtp.2"]`
  - **专家保持源命名 per-expert 2D（`experts.N.w1/w2/w3`），不做 fusion**：部署侧 `--enable-expert-parallel` +
    `--enable-ep-weight-filter` 按 per-expert 张量名过滤加载（同事脚本），fusion 成 3D 反而破坏 EP 过滤（与 GLM5
    路径的 `moe_expert_fusion_map` 相反，勿套用）
- `models/__init__.py` `register_lazy`；测试：wrapper 属性、loader 对该 checkpoint 的 layer/module 归类（`_build_layer_tensor_map` 正则、`num_layers` 截断、mtp 不入主 layers）。

### P5 大 tensor passthrough（WP5）
- CompressorTask/saver 增加 `passthrough_tensor_patterns`（regex 列表，wrapper 默认含 `*.engram.embed.weight|*.engram.embed.scale`）：
  - 命中张量不进 chunk/backfill；落盘阶段**分块流式拷贝**（如 64MB/块，复用 `TensorStreamProcessor` 思路）或——由于 engram 独占 shard——**shard 级原样拷贝 + index 重排**（更简：保留 `model-00047/48` 原文件，index/description 指回）
  - description 中标记 `FLOAT`（非 GEMM 权重）
  - 备注：官方 W8A8 产物将 Engram 转为 **INT8 存储**（msmodelslim `checkpoint.py::write_engram_int8`，逐行块流式；
    两种存储 footprint 相同 ~98GB/表）。加载端按张量 dtype 自适应读取（不查配置），故默认 **passthrough（保持
    FP8+E8M0 原字节，最简且零误差）**；若 Phase-2a 加载验证发现仅支持 INT8 Engram，则启用可选
    `engram_mode: int8` 变体（实现按 msmodelslim 流式流程，+0.5d）。
- 测试：passthrough 张量不占用 chunk 内存（模拟小 checkpoint + 大 tensor 桩）；输出 index 完整、字节级等价。

### P6 配置 / 文档 / mini e2e（WP6）
- `configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8.yaml`：
  ```yaml
  metadata: { name: DeepSeek_V41_Flash_W4A8 }
  resources:
    - id: dsv41
      type: DeepSeekV41
      path: /mnt/slow/models/DeepSeek-V4.1-Flash
      device_map: cpu
  recipe:
    - name: FP4FP8_to_W4A8
      type: compressor
      model: "@dsv41"
      algorithm:
        type: FP4FP8ToInt4
        save_backend: npu
        group_size: 32        # 0=per-channel；64/128/256 可调
        quantize_mtp: true
      ignore_layers: []       # 保守方案示例: ["layers.*.attn.*"] 只转 FFN/专家
      execution: { mode: streaming, chunk_size: 1, resume: true }
      saver:
        type: StreamingHuggingFaceSaver
        save_dir: /mnt/slow/ylt/dsv41_w4a8
  ```
  （无 dataloader —— 免校准）
- docs：`docs/guide/quantization/fp4fp8-to-int4.md`（格式对照、解码数学、scale_bias、验收方法），并更新 `docs/guide/model-support.md`、CLAUDE.md 算法/模型表。
- **mini e2e**：脚本生成 2 层 × 4 专家 × 小维度的合成 deepseek_v41 checkpoint（fp8/fp4/fp4 专家/BF16 混合，含 mtp 与 engram 桩）→ 全管线跑通 → 断言输出 index/tensor 集合守恒、description 正确、抽样张量数值正确。

### P7 全量转换 + 验证（WP7）
- 运行（输出至 `/mnt/slow`，预计 3–6h）：
  ```bash
  ssh 10.1.0.57 'docker run -d --name dsv41-convert \
    -v /home/yult/llm_infer_workspace/ylt:/ws -v /mnt/slow:/mnt/slow \
    -w /ws/npuslim_repo_glm53 -e PYTHONPATH=/ws/npuslim_repo_glm53/src \
    --shm-size=64g vllm-ascend-npuslim:v0.23.0rc1-a3 \
    sh -c "python tools/run.py -c configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8.yaml \
    > logs/run_dsv41_w4a8.log 2>&1"'
  ```
  实际输出目录（saver 按配置相对路径嵌套）：
  `/mnt/slow/ylt/dsv41_w4a8/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8/`
  实测速率 ~2.5–3 min/chunk（40 chunks + backfill + MTP，ETA ~3h）；engram 层（1/14）
  字节透传成功、峰值内存 ~17GB；`resume:false`（框架约束 resume×quantize_mtp 互斥）。
- **中途抽查（2026-12-01 运行中实测，真实张量）**：
  - 布局：`attn.wq_a` 打包 int8 [640,5120] + scale fp32 [1280,160] + scale_bias [1280,1]；
    `experts.0.w1` [1152,5120]/[2304,160]；`experts.0.w2`（行并行）[2560,2304]/[5120,72]/**sb [5120,16]** ✓
  - 数值：stored scale == amax/7（bit-exact）；unpack(q) == round(dec/s)（0 差异）；
    **FP8→INT4 rel-MSE 9.65e-3、FP4→INT4 rel-MSE 1.03e-2，逐点误差 ≤ 0.5×scale（RTN 理论界）** ✓
- 验收清单：
  1. **完整性**：输出 index 覆盖 96085 个张量（数量与源一致；passthrough 的 engram 两个 shard 字节级一致）。
  2. **描述正确**：`quant_model_description.json` 每张量 type 正确（W4A8_DYNAMIC / FLOAT），`group_size` 正确，`config.json` 无 `quantization_config`。
  3. **数值**：随机抽 ≥20 层（含 expert/attention/shared/mtp）：dequant(pack(q,s)) vs decode(源) 的逐层 rel-MSE 与 cos-sim 报告；FP4→INT4 专家组 rel-MSE 阈值（预期 <1e-2 量级，由 P0 harness 给出基线）。
  4. **格式**：packed weight 形状 `[out//2, in]`、scale `[out, in/g]`、scale_bias 规则命中（w2/wo_b → [out,16]）。
  5. resume 断点续跑演练一次。
- **全程 CPU-only**：转换单元操作（fp8/fp4 → fp32/bf16 解码、逐组 minmax、nibble 打包）均为纯张量运算，
  torch CPU 全支持（msmodelslim 的 fp8 kernel 特意放 CPU 做——NPU 上 fp8→fp32 cast 不可靠）；唯一碰到
  NPU 的环节是 Phase-2a 部署冒烟。若嫌 3–6h 慢，优先用多进程分 shard 并行（Phase-2c），不必引入 NPU。

---

## 8. 后续阶段（不在本次范围，备忘）

### 8.0 评测对比基线（2026-12-01 确认）

- **不存在 BF16 参照**：官方发布即 fp8/fp4 精度；自解 BF16 ≈1.05TB NPU 权重，本集群 64GB×8 机型需 ≥3 节点且拓扑未验证，不现实也不必要（fp8→BF16 解码无损）。
- **基线 = 官方 W8A8 产物**（已在本机共享盘）：`/home/yult/llm_infer_workspace/models/DeepSeek-V4.1-Flash-1017-w8a8`（728GB，INT8 Engram + DSpark，教程/同事验证路径）。对比口径：**npuslim W4A8 vs 官方 W8A8**。
- **官方 W8A8 配方（quant_model_description.json 实测）**：W8A8 = routed experts + shared experts + `*.wq_b`(含 indexer.wq_b)；**FLOAT = wq_a/wkv/wo_a/wo_b、main_proj、engram.wkv** 等全部 MLA latent 投影 → 与 GLM5 经验一致（vllm-ascend MLA 要求 latent 投影非量化）。**npuslim W4A8 部署变体应按此划分**（`configs/deepseek_v41/fp4fp8_to_int4/dsv41-flash-w4a8_official_split.yaml`）；**实测（Phase-2a）v0.32 vllm_ascend W4A8 仅支持 per-channel → 部署终版配置 = `dsv41-flash-w4a8_g0.yaml`（g=0 + 官方划分）**；全线性/官方划分 g=32 产物留作数值参照。
- **显存测算（552B）**：官方 W8A8 NPU 侧 ~530GB → 64GB×8 机型单节点放不下，**2 节点**（Ray，GLM 双节点模式）；npuslim W4A8 g=32 ≈420GB（int4 272 + fp32 scale 68 + fp32 offset 68）→ 单节点极限、双节点宽裕；**g=0 per-channel ≈285GB → 单节点可行**。Phase-2a 按此选择拓扑。
- **基准集（对齐 多模型测评对比_BF16_vs_W4A8.md 口径）**：P0 主终点 = MMLU-Pro 全量（12,032，0-shot CoT/temp0/max2048/letter exact）+ LiveCodeBench v6（1,055，官方判分/temp0/8192）；多模态轴 = MMMU val（900，官方 prompt/low/1024，需完整 VL 服务，不能 --language-model-only）；建议低成本补充 wikitext-2 ppl（标准"明确代价"指标）与 GSM8K 全量（GLM 实践最敏感文本轴）。两臂同协议逐题配对，拓扑差异登记为 caveat。
- **前置条件**：deepseek 专用镜像（`quay.io/ascend/vllm-ascend:deepseek-v4.1-flash-a3`，.57 本地无、外网 pull 未确认）→ 需向部署同事获取；第二节点（GLM 配对为 57+47）。

- **Phase-2a W4A8 部署冒烟（所需条件已具备）**：部署路径已被同事打通——`ref_scripts/start_ep_opt_ds4.1_zzw.sh`
  （DP2×TP8×EP16 双节点 A3，`--quantization ascend`，`--tokenizer-mode deepseek_v41`，engram
  `cpu_offload`，dspark 投机，`VLLM_USE_V2_MODEL_RUNNER=0`），镜像
  `quay.io/ascend/vllm-ascend:deepseek-v4.1-flash-a3`（vllm-ascend main + vllm ≥2026-09-11）。
  验证步骤：①在该镜像内核查 `vllm_ascend/quantization/methods/w4a8/w4a8.py` 的 `W4A8_DYNAMIC` scheme
  与 DeepseekV41 模型代码的集成点及 per-group 支持；②将 W4A8 产物以同事脚本为模板做**单节点**加载冒烟
  （INT4 权重 ~280GB + engram host offload，A2 8×64GB 或 A3 单节点可能即够）；③若 per-group 不通，
  回退 per-channel（g=0）重出。对照参考：官方 W8A8 产物 `Eco-Tech/DeepSeek-V4.1-Flash-w8a8`（Engram INT8）。
- **Phase-2b 校准式量化（GPTQ-from-FP8）**：WP1 解码可把源 checkpoint 变成 BF16 基座，接现有 GPTQ（需 Hessian/校准前向）——但需要可 forward 的模型实现（`deepseek-v4.1-flash-a3` 镜像内的 vllm `deepseek_v41` 模型代码或自研，参考 msmodelslim `model/deepseek_v4_1_flash/inference/model.py`），工作量另评（约 1–2 周），收益是 dense 层精度优于 RTN。
- **Phase-2c 规模化选项**：多进程分 shard 并行（msmodelslim convert 的 `npu_multi/process` 思路）把 3–6h 压到 ~1h（纯 CPU 进程级并行即可）。

## 9. 参考实现索引

| 用途 | 位置 |
|---|---|
| FP8/FP4/E8M0 解码 golden | `ref_repos/msmodelslim/msmodelslim/model/deepseek_v4_1_flash/checkpoint.py` L92–123（`decode_tensor`） |
| FP4 nibble 布局/官方转换 | `/mnt/slow/models/DeepSeek-V4.1-Flash/inference/convert.py` L13–53 |
| INT4 RTN + 打包（Ascend） | `src/npuslim/algorithms/quantization/gptq/gptq_algo.py` L1004–1088（`_pack_ascend`，scale_bias 公式 L1051–1070） |
| msmodelslim 打包对拍 | `msmodelslim/core/quant_service/modelslim_v1/save/utils/pack.py`（`w4a8_pack_int4`/`process_scale`） |
| 无校准算法样板/元数据 | `src/npuslim/algorithms/quantization/int8_dynamic/int8_dynamic_algo.py`（L227 注册、L306–357 元数据） |
| 新算法接入指南 | `docs/design/extensibility.md` §3/§5.1 |
| Saver/描述生成 | `src/npuslim/savers/hf_saver.py` L157–229（add_tensor）、L363–419（描述/config 清理） |
| Backfill/MTP 路径 | `src/npuslim/tasks/compressor/task.py` L291–355 |
| 模型 wrapper 样板 | `src/npuslim/models/glm5/glm5_model.py`、`models/base_model.py` L240–284（prepare_metadata 需覆写的部分） |
