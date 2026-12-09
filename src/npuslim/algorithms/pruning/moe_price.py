"""
30B MoE 第 1 步（二）：价目表（第 2 版：同时记录 KL 和 loss 两种价格）

对每个 MoE 层的每个候选（保留 E 个专家 × 每个专家宽 W），只把这一层换成候选、其他层不动，
在 WikiText validation 前 --n_score 段上测两种价格：
  kl    = KL(当前模型 ‖ 换了这一层的模型)，逐个 token 算再平均（只会 ≥ 0，噪声比 loss 小得多；Puzzle 原文用这个）
  loss  = 换了之后的 loss − 当前的 loss（第 1 版用的；30B 上单层的价格只有 0.001 左右，和噪声差不多大）
（专家按 contrib 选、通道按 act_l2 选，和最终剪枝时完全一样。）
「当前模型」的输出分布先算好存在内存里（bf16，每段约 0.6 GB，默认 32 段约 20 GB 内存）。

候选网格用「相对原模型的比例」给出（默认 专家 1/0.75/0.5/0.375/0.25 × 宽度 1/0.75/0.5/0.333，
对 30B 就是 专家 128/96/64/48/32 × 宽度 768/576/384/256）。从剪过的模型出发时，只测不超过当前大小的候选。

可以把层分给几个进程同时测（各用 2 张卡），最后由 moe_prune.py 合并：
  ASCEND_RT_VISIBLE_DEVICES=0,1 python -u moe_price.py --layers 0-11  --part a
  ASCEND_RT_VISIBLE_DEVICES=2,3 python -u moe_price.py --layers 12-23 --part b   ……
已经测过的候选会自动跳过（中断后重跑会接着测）。
结果：outputs/moe_price2_<模型>_<src>_<part>.json
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from moe_common import (OUT_DIR, TAG, choose_keep, experts_modules, first_device, layer_state, load_any,
                        load_chunks, load_tokenizer, parse_layers, restore_layer_, slice_layer_)

p = argparse.ArgumentParser()
p.add_argument("--src", default="base")
p.add_argument("--layers", default="", help="测哪些层，如 0-11；默认全部 MoE 层")
p.add_argument("--part", default="all")
p.add_argument("--e_grid", default="1,0.75,0.5,0.375,0.25", help="保留专家数（相对原模型的比例）")
p.add_argument("--w_grid", default="1,0.75,0.5,0.333", help="专家宽度（相对原模型的比例）")
p.add_argument("--n_score", type=int, default=32)
args = p.parse_args()

t0 = time.time()
tok = load_tokenizer()
info, kept, model = load_any(args.src)
cfg = model.config
E0, I0, K = cfg.num_experts, cfg.moe_intermediate_size, cfg.num_experts_per_tok
score_path = os.path.join(OUT_DIR, f"moe_scores_{TAG}_{args.src}.pt")
assert os.path.exists(score_path), f"找不到 {score_path}，请先运行 moe_scores.py --src {args.src}"
scores = torch.load(score_path)
chunks = load_chunks(tok, "validation", args.n_score)
dev0 = first_device(model)


@torch.no_grad()
def run(ref=None):
    """返回 (平均 KL(ref‖当前)，平均 loss)；ref=None 时返回这次的 log 概率（存到内存）"""
    kls, losses, lps = [], [], []
    for i, c in enumerate(chunks):
        x = c[None].to(dev0)
        lp = F.log_softmax(model(input_ids=x).logits[0].float(), -1)
        losses.append(F.nll_loss(lp[:-1], x[0, 1:].to(lp.device)).item())
        if ref is None:
            lps.append(lp.to(torch.bfloat16).cpu())
        else:
            t = ref[i].to(lp.device).float()
            kls.append((t.exp() * (t - lp)).sum(-1).mean().item())
    if ref is None:
        return lps, sum(losses) / len(losses)
    return sum(kls) / len(kls), sum(losses) / len(losses)


ref_lp, base_loss = run()
base_kl, _ = run(ref_lp)              # bf16 存储带来的微小 KL，作为零点扣掉
e_vals = sorted({max(K, round(float(f) * E0)) for f in args.e_grid.split(",")}, reverse=True)
w_vals = sorted({max(8, int(round(float(f) * I0 / 8)) * 8) for f in args.w_grid.split(",")}, reverse=True)
mods = dict(experts_modules(model))
layers = [l for l in parse_layers(args.layers, cfg.num_hidden_layers) if l in mods]

out_path = os.path.join(OUT_DIR, f"moe_price2_{TAG}_{args.src}_{args.part}.json")
res = json.load(open(out_path)) if os.path.exists(out_path) else {"src": args.src, "layers": {}}
res.update({"base_loss": base_loss, "base_kl": base_kl, "n_score": len(chunks)})
print(f"起点 {args.src}：validation 前 {len(chunks)} 段 loss {base_loss:.4f}（存储误差 KL {base_kl:.2e}）")
print(f"候选：专家 {e_vals} × 宽度 {w_vals}；测 {len(layers)} 层")

for l in layers:
    layer = model.model.layers[l]
    Ec, Wc = mods[l].num_experts, mods[l].intermediate_dim
    rec = res["layers"].setdefault(str(l), {"cur": [Ec, Wc], "kl": {}, "loss": {}})
    tl = time.time()
    line = []
    for E in e_vals:
        for W in w_vals:
            if E > Ec or W > Wc or (E == Ec and W == Wc):
                continue
            key = f"{E},{W}"
            if key in rec["kl"]:
                continue
            keep_e, keep_c = choose_keep(scores[l], E, W)
            st = layer_state(layer)
            slice_layer_(layer, keep_e, keep_c)
            try:
                kl, loss = run(ref_lp)
            finally:
                restore_layer_(layer, st)
            rec["kl"][key] = kl - base_kl
            rec["loss"][key] = loss - base_loss
            line.append(f"{E}×{W}: {rec['kl'][key]:.4f}")
            json.dump(res, open(out_path, "w"), indent=1)
    print(f"  层 {l:2d}（当前 {Ec}×{Wc}，{time.time() - tl:.0f}s）KL 价格  " + "  ".join(line), flush=True)

print(f"\n完成（{(time.time() - t0) / 60:.1f} 分钟）：{out_path}")
