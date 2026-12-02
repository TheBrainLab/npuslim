"""
30B MoE 第 1 步（一）：打分

在 WikiText 训练集上随机取 --n_calib 段，统计每个 MoE 层：
  freq      每个专家被选中的比例
  contrib   每个专家的「贡献」= 所有 token 上 Σ(路由权重 × 专家输出的大小) / token 数
            （剪专家个数时按它排序：既看用得多不多，也看用上时起多大作用）
  act_l2    每个专家内部每个通道的 sqrt(E[h²])（h = 专家中间激活，只在分到这个专家的 token 上统计）
            （剪专家宽度时按它排序，和稠密模型上一直用的 act_l2 相同）

用法（2 张卡，约 20–40 分钟）：
  ASCEND_RT_VISIBLE_DEVICES=0,1 MODEL=/workspace/ozw/models/Qwen3-30B-A3B-Base python -u moe_scores.py
  给剪过的模型打分（迭代第二轮）：加 --src <名字>，如 --src iter_r1_kd500M
结果：outputs/moe_scores_<模型>_<src 或 base>.pt   {层号: {"freq": [E], "contrib": [E], "act_l2": [E, W], "count": [E]}}
"""
import argparse
import os
import random
import time
import types

import torch
import torch.nn.functional as F

from moe_common import (OUT_DIR, TAG, experts_modules, first_device, load_any, load_chunks, load_tokenizer, sync)

p = argparse.ArgumentParser()
p.add_argument("--src", default="base")
p.add_argument("--n_calib", type=int, default=128)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--force", action="store_true")
args = p.parse_args()

out_path = os.path.join(OUT_DIR, f"moe_scores_{TAG}_{args.src}.pt")
if os.path.exists(out_path) and not args.force:
    print(f"{out_path} 已存在，跳过（加 --force 重算）")
    raise SystemExit

t0 = time.time()
tok = load_tokenizer()
info, kept, model = load_any(args.src)
chunks = load_chunks(tok, "train")
random.Random(args.seed).shuffle(chunks)
chunks = chunks[:args.n_calib]
print(f"校准数据：WikiText train 随机 {len(chunks)} 段 × {chunks[0].numel()} token")


def stats_forward(self, hidden_states, top_k_index, top_k_weights):
    """逐个专家计算（和 eager 一样），顺便记录统计量"""
    st = self._st
    out = torch.zeros_like(hidden_states)
    flat_e = top_k_index.reshape(-1)
    tok_of = torch.arange(hidden_states.shape[0], device=hidden_states.device).repeat_interleave(top_k_index.shape[1])
    w_flat = top_k_weights.reshape(-1)
    st["n_tok"] += hidden_states.shape[0]
    for e in torch.unique(flat_e).tolist():
        sel = (flat_e == e).nonzero().squeeze(1)
        ti = tok_of[sel]
        g, u = F.linear(hidden_states[ti], self.gate_up_proj[e]).chunk(2, dim=-1)
        h = self.act_fn(g) * u
        y = F.linear(h, self.down_proj[e])
        w = w_flat[sel].float()
        hf = h.float()
        st["count"][e] += len(sel)
        st["h2"][e] += (hf * hf).sum(0)
        st["contrib"][e] += (w * y.float().norm(dim=-1)).sum()
        out.index_add_(0, ti, (y * w[:, None].to(y.dtype)).to(out.dtype))
    return out


mods = experts_modules(model)
for l, ex in mods:
    dev = ex.gate_up_proj.device
    E, W = ex.num_experts, ex.intermediate_dim
    ex._st = {"n_tok": 0, "count": torch.zeros(E, device=dev, dtype=torch.float64),
              "h2": torch.zeros(E, W, device=dev, dtype=torch.float64),
              "contrib": torch.zeros(E, device=dev, dtype=torch.float64)}
    ex.forward = types.MethodType(stats_forward, ex)

dev0 = first_device(model)
with torch.no_grad():
    for i, c in enumerate(chunks):
        model.model(input_ids=c[None].to(dev0))          # 只要中间激活，不算词表 logits
        if (i + 1) % 16 == 0 or i == len(chunks) - 1:
            sync()
            print(f"  {i + 1}/{len(chunks)} 段（{time.time() - t0:.0f}s）", flush=True)

res = {}
for l, ex in mods:
    st = ex._st
    cnt = st["count"].cpu()
    n_tok = max(1, st["n_tok"])
    res[l] = {"count": cnt.float(), "freq": (cnt / cnt.sum().clamp_min(1)).float(),
              "contrib": (st["contrib"].cpu() / n_tok).float(),
              "act_l2": (st["h2"].cpu() / cnt.clamp_min(1)[:, None]).sqrt().float()}
torch.save(res, out_path)

print(f"\n每层专家使用情况（只列部分层）：")
print("  层 | 专家数 | 宽度 | 最常用/平均 | 没被选中过的专家 | 贡献最大/最小")
for l in sorted(res)[::max(1, len(res) // 12)]:
    r = res[l]
    E = len(r["freq"])
    print(f"  {l:2d} | {E:5d} | {r['act_l2'].shape[1]:4d} | {r['freq'].max().item() * E:10.2f} | "
          f"{int((r['count'] == 0).sum()):14d} | {r['contrib'].max().item() / max(r['contrib'].min().item(), 1e-12):10.1f}")
print(f"\n已保存 {out_path}（总用时 {(time.time() - t0) / 60:.1f} 分钟）")
