# DeepSeek-V4.1-Flash A2 部署示例（vLLM-Ascend v0.32）

> 本文是 `tools/deploy/examples/dsv41/` 的说明。示例脚本不是生产脚本，
> 运行前必须设置 `MASTER_HOST` / `WORKER_HOST` / `WS` / `MODEL_DIR` / `OUT_ROOT`
> 等环境变量，并按所在集群调整网卡和挂载路径。

## 1. 适用范围

- 模型：`DeepSeek-V4.1-Flash-1017` 的官方 W8A8 或 npuslim 转换的 W4A8；
- 硬件：A2 类，2 ×（8 × 64 GB），DP2 × TP8 × EP16 colocated；
- 镜像：`quay.io/ascend/vllm-ascend:v0.32.0rc1-a3-openeuler`
  （A2 专用镜像到货后应替换并重新冒烟）；
- 运行时 vLLM 源码位于容器内 `/vllm-workspace/vllm`，不是 site-packages 里的旧版本。

## 2. A2 与 A3 配置差异

| 项 | A2 推荐 | A3 配置（不要直接用于 A2） |
|---|---|---|
| Model runner | **V2**（`VLLM_USE_V2_MODEL_RUNNER=1`） | V1 |
| HCCL 扩展 | **不设置 `HCCL_OP_EXPANSION_MODE=AIV`** | `AIV` |
| `HCCL_INTRA_ROCE_ENABLE` | `1` | 未设置 |
| async scheduling | 开启 | 未开启 |
| additional_config | cpu_binding + flashcomm1 + shared_expert_dp | 仅 compilation config |
| engram | `dp_shared_memory: true`（需 `--ipc=host`） | false |

> 关键踩坑：A3 的 `HCCL_OP_EXPANSION_MODE=AIV` 在 A2 上会触发 HCCL aivec
> AllGather 内核异常，表现为多模态请求后 worker 崩溃/`connection refused`。

## 3. 容器必须挂载

除了 NPU davinci 设备外，必须挂载：

```text
/usr/local/Ascend/driver
/usr/local/Ascend/firmware
/usr/local/slog
/etc/ascend_install.info
/etc/Ascend
```

缺少这些挂载时，`torch_npu` 会出现 `device_count=0`、`init SoC version failed`，
worker 静默退出。

## 4. 量化产物约束

- **g=0 per-channel**：vLLM-Ascend v0.32 的 W4A8 INT Linear 只支持 per-channel，
  per-group 会报 `W4A8 INT Linear supports per-channel weights, not per-group`；
- **shared experts**：若 W4A8 shared expert 路径触发 NZ 格式缺口，使用
  `g0_noshared` 变体（shared experts 保持 BF16）；
- **MLA latent 投影**：`wq_a` / `wkv` / `wo_a` / `wo_b` 保持 BF16，与官方 W8A8 配方对齐；
- **Engram**：FP8 + E8M0 原样透传，不要重编码。

## 5. 示例脚本

```text
tools/deploy/examples/dsv41/
  common.sh                   # 公共 env、镜像、挂载、探针路径
  start_ep_ds41_v032_a2.sh    # A2 启动参数
  serve_worker.sh             # worker 节点启动
  serve_master.sh             # master 节点启动
  check_baseline.sh           # 健康检查 + 冒烟
  stop_all.sh                 # 停止服务
  eval_mmlu_pro.sh
  eval_lcb.sh
  eval_mmmu.sh
  ppl_std_chain.sh
```

运行顺序：

```bash
bash serve_worker.sh
bash serve_master.sh
bash check_baseline.sh
bash eval_mmlu_pro.sh <out_dir>
bash eval_lcb.sh <out_dir>
bash eval_mmmu.sh <out_dir>
bash stop_all.sh
```

## 6. 评测探针路径

示例脚本引用 main 上的通用探针：

- `tools/eval/text/mmlu_pro_probe.py`
- `tools/eval/code/lcb_probe.py`
- `tools/eval/text/ppl_probe.py`
- `tools/eval/text/gsm8k_probe.py`
- MMMU 探针在 `tools/eval/multimodal/mmmu_probe.py`

所有探针的 `--api` 参数必须是完整端点（`.../v1/chat/completions`），不是 base URL。

## 7. 已知限制

- 官方 A2 双节点 colocated 仅验证 startup / smoke / 16K serving；
  长上下文和高并发性能未官方认证；
- 官方未公布多模态精度，MMMU/OCRBench 评测属于补充工作；
- `weight_scale` 被 vLLM 以 BF16 加载，官方参考产物也是 F32，部署前确认精度行为；
- A2 专用镜像到货后应重新做加载和 VL 冒烟。

## 8. 变更记录

- 2026-12：在 A3 节点上完成 `g0_noshared` W4A8 产物核验（per-channel、
  `group_size=0`、tensor 数与类型分布、index sha256）；A2 部署参数未变。
  产物的运行时约束（`W4A8` 仅 per-channel、engram FP8 透传、MLA latent 保持
  BF16）以 §4 为准。
