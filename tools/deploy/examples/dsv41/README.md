> **示例脚本，不是可直接运行的生产脚本。**
> 运行前必须设置 `MASTER_HOST` / `WORKER_HOST` / `WS` / `MODEL_DIR` / `OUT_ROOT` 等环境变量，
> 并按所在集群调整网卡与挂载路径。

# dsv41_deploy — DeepSeek-V4.1-Flash 部署与评测脚本

> 2026-12-01 · 配合 `npuslim_repo` 的 FP4/FP8→W4A8 转换（见
> `docs/guide/quantization/fp4fp8-to-int4.md`）

## 部署架构与镜像（实测更新 2026-12-01）

| 项 | 值 |
|---|---|
| 镜像 | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3-openeuler`（两节点已有）。**运行时 vllm 在 `/vllm-workspace/vllm`**（含 DeepseekV41ForCausalLM + deepseek_v41 tokenizer + vllm_ascend `W4A8_DYNAMIC` scheme）——注意 site-packages 还有一份旧 vllm，勿 grep 错对象 |
| **NPU 容器必需挂载** | 除 davinci 设备外必须挂：`/usr/local/Ascend/driver`、`/usr/local/Ascend/firmware`、`/usr/local/slog`、`/etc/ascend_install.info`、`/etc/Ascend`（缺则 torch_npu `device_count=0`，SoC init fail，worker 静默死——见踩坑 #11） |
| **容器路径规范** | 统一挂 `-v /path/to/workspace:/ws`，所有脚本内引用 `/ws/ylt/...`、`/ws/models/...`（宿主机路径在容器内不存在） |
| 启动脚本 | `start_ep_ds41_v032.sh`（同事 A3 增强臂脚本的 v0.32 保守版：去掉 enable_dsa_cp/flashcomm1/fused_mc2/shared_expert_dp/cpu_binding/async-scheduling——VllmConfig 严格校验不认，见坑 #8） |
| 服务形态 | DP2×TP8×EP16 双节点（master=57，worker=106），lazy 加载 135 shards ~20min，engram `cpu_offload`，dspark 投机，V1 model runner |
| **量化配置（终版决定）** | **g=0 per-channel**（v0.32 W4A8 INT Linear 不支持 per-group，见踩坑 #23）；模块划分 = 官方 W8A8 配方（experts+shared+wq_b 量化；MLA latent 投影保持 BF16） |
| 评测探针约定 | `--api` 是**完整端点**（`/v1/chat/completions`）；MMMU 探针需 pyarrow → 跑在 npuslim v0.23 容器；输出文件容器 root 属主 → 清理需进容器 |

## 使用

```bash
# 1) 等 106 空闲后，起服务（两脚本分别 ssh 到两节点）
bash serve_worker.sh        # 先起 worker（headless，会等 master）
bash serve_master.sh        # 再起 master（API 在 $MASTER_HOST:8200）

# 2) 健康检查 + 冒烟
bash check_baseline.sh

# 3) 评测（API 型探针，GLM 系列同协议；输出到 /mnt/slow 便于归档）
bash eval_mmlu_pro.sh /mnt/slow/ylt/dsv41_eval/w8a8_baseline/mmlu_pro           # 全量 12,032
bash eval_lcb.sh       /mnt/slow/ylt/dsv41_eval/w8a8_baseline/lcb              # 全量 1,055
bash eval_mmmu.sh      /mnt/slow/ylt/dsv41_eval/w8a8_baseline/mmmu             # 全量 900

# W4A8 臂：同一组脚本，改 common.sh 的 MODEL_BASELINE/MODEL_ID/EP_PORT 即可
# 4) 收尾
bash stop_all.sh
```

## 协议（与 npuslim-docs/多模型测评对比_BF16_vs_W4A8.md 对齐）

| 基准 | 配置 |
|---|---|
| MMLU-Pro 全量 12,032 | 0-shot AISBench-style CoT，temp 0，max_tokens 2048，letter exact，workers 32 |
| LCB v6 全量 1,055 | 官方 prompt/提取/判分，temp 0，max_tokens 8192，reasoning-effort=low，900s 超时 |
| MMMU val 900 | 官方 prompt/评分（mslim 探针），workers 16；⚠ 需 VL 服务；两臂同协议 |

## 评测数据（已就位）

- MMLU-Pro：`ylt/glm52-qad/p2bcd_data/frontier/mmlu_pro/mmlu_pro_full.parquet`
- LCB v6：`ylt/glm52-qad/p2bcd_data/lcb/{test,test2..6}.jsonl`
- MMMU val：`ylt/mslim_qwen3vl/mmmu_val/`（30 学科）

## 待办 / 风险

- [ ] 106 节点空闲确认（转换任务在 57 上是纯 CPU，可与服务并存）
- [ ] 首次拉起约需加载 135 shards（`--safetensors-load-strategy lazy` + 128 线程，估计 10–30min）
- [ ] MMMU 探针协议口径（字母生成 vs low/1024 CoT）在两臂间必须一致；DeepSeek 为思考型模型，先冒烟看输出格式再定
- [ ] npuslim W4A8 臂的加载冒烟（Phase-2a）：官方划分产物 + `--quantization ascend`；
      vllm_ascend 已有 W4A8_DYNAMIC(moe/linear) scheme；per-group 支持待验证，失败退 g=0
- [ ] wikitext ppl / GSM8K 轴的工具复用待补（P1）
