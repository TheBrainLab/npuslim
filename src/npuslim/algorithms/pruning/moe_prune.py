"""
30B MoE 第 1 步（三）：按价目表分配每层的剪枝量（动态规划），再真正剪出模型并保存

两种预算（都相对原模型）：
  --keep         专家「总参数」保留多少（决定显存；0.5 = 剪掉一半）
  --keep_active  每个 token「激活的专家参数」保留多少（决定计算量；不写 = 不限制）
                 每个 token 固定选 top-k 个专家，所以激活参数只取决于各层专家的宽度
每层从价目表的候选（保留 E 个专家 × 宽度 W，加上「不剪」）里选一个，在预算内让各层价格之和最小；
每层专家参数至少保留原来的 --min_keep（默认 25%）。

用法：
  单步：     python -u moe_prune.py --keep 0.5 --keep_active 0.5 --name single50
  迭代一轮： python -u moe_prune.py --keep 0.75 --keep_active 0.75 --name iter50_r1
  迭代二轮： python -u moe_prune.py --src iter50_r1_kd500M --keep 0.5 --keep_active 0.5 --name iter50_r2
  均匀对照： python -u moe_prune.py --uniform 1,0.5 --name uniform_w50   （所有层：专家全留，宽度剪一半）
  只看效果不保存：加 --no_save --verify（不写 --name 也行）
  --metric kl / loss：用哪种价格（默认 kl）
加 --verify 时，剪完在能看到的卡上测 WikiText test 前 32 段的 PPL（需要卡；不加则只用 CPU）。
需要：outputs/moe_scores_<模型>_<src>.pt、outputs/moe_price2_<模型>_<src>_*.json（--uniform 时不需要价目表）
"""
import argparse
import glob
import json
import math
import os
import time
from functools import reduce

import numpy as np
import torch

from moe_common import (OUT_DIR, TAG, choose_keep, chunk_losses, experts_modules, expert_params, load_any,
                        load_chunks, load_tokenizer, pruned_path, save_pruned, slice_layer_, split_to_devices,
                        visible_devices, HAS_NPU)

p = argparse.ArgumentParser()
p.add_argument("--src", default="base")
p.add_argument("--keep", type=float, default=0.5, help="专家总参数保留原模型的多少")
p.add_argument("--keep_active", type=float, default=0.0, help="激活的专家参数保留多少（0 = 不限制）")
p.add_argument("--min_keep", type=float, default=0.25, help="每层专家参数至少保留原模型该层的多少")
p.add_argument("--metric", default="kl", choices=["kl", "loss"])
p.add_argument("--uniform", default="", help="均匀剪：'专家比例,宽度比例'，如 1,0.5")
p.add_argument("--name", default="")
p.add_argument("--no_save", action="store_true")
p.add_argument("--verify", action="store_true")
p.add_argument("--n_verify", type=int, default=32)
args = p.parse_args()
t0 = time.time()
assert args.no_save or args.name, "要保存就必须给 --name"
if not args.no_save:
    assert not os.path.exists(pruned_path(args.name)), f"{pruned_path(args.name)} 已存在；要重做请先删掉或换 --name"

info, kept, model = load_any(args.src, devs=["cpu"])
cfg = model.config
E0, I0, H = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
mods = dict(experts_modules(model))
layers = sorted(mods)
orig_cost = E0 * I0

# ---------------- 每层选 (E, W) ----------------
pred = {}
if args.uniform:
    fe, fw = [float(x) for x in args.uniform.split(",")]
    E_u, W_u = max(cfg.num_experts_per_tok, round(fe * E0)), int(round(fw * I0 / 8)) * 8
    choice = {l: (min(E_u, mods[l].num_experts), min(W_u, mods[l].intermediate_dim)) for l in layers}
    mode = f"uniform {E_u}×{W_u}"
else:
    files = sorted(glob.glob(os.path.join(OUT_DIR, f"moe_price2_{TAG}_{args.src}_*.json")))
    assert files, f"找不到价目表 outputs/moe_price2_{TAG}_{args.src}_*.json，请先运行 moe_price.py --src {args.src}"
    price = {}
    for f in files:
        for l, rec in json.load(open(f))["layers"].items():
            d = price.setdefault(int(l), {"kl": {}, "loss": {}})
            d["kl"].update(rec["kl"])
            d["loss"].update(rec["loss"])
    missing = [l for l in layers if l not in price]
    assert not missing, f"价目表缺少这些层：{missing}（有的 moe_price 进程没跑完？）"
    opts = {}
    for l in layers:
        Ec, Wc = mods[l].num_experts, mods[l].intermediate_dim
        o = [(Ec, Wc, 0.0, 0.0, 0.0)]
        for key, v in price[l][args.metric].items():
            E, W = map(int, key.split(","))
            if E * W >= args.min_keep * orig_cost:
                # 负的价格是测量噪声，按 0 算；再加一个极小的量，让价格相同时优先少剪（把预算用满）
                vv = max(v, 0.0) + 1e-7 * (Ec * Wc - E * W) / orig_cost
                o.append((E, W, vv, price[l]["kl"][key], price[l]["loss"][key]))
        opts[l] = o
    g1 = reduce(math.gcd, [E * W for o in opts.values() for E, W, *_ in o])
    g2 = reduce(math.gcd, [W for o in opts.values() for _, W, *_ in o])
    B1 = int(args.keep * len(layers) * orig_cost // g1)
    B2 = int(args.keep_active * len(layers) * I0 // g2) if args.keep_active > 0 else None
    INF = float("inf")
    shape = (B1 + 1,) if B2 is None else (B1 + 1, B2 + 1)
    dp = np.full(shape, INF)
    dp[(0,) * len(shape)] = 0.0
    back = []
    for l in layers:
        new = np.full(shape, INF)
        arg = np.full(shape, -1, dtype=np.int16)
        for i, (E, W, v, *_r) in enumerate(opts[l]):
            c1 = E * W // g1
            if c1 > B1:
                continue
            cand = np.full(shape, INF)
            if B2 is None:
                cand[c1:] = dp[:B1 + 1 - c1] + v
            else:
                c2 = W // g2
                if c2 > B2:
                    continue
                cand[c1:, c2:] = dp[:B1 + 1 - c1, :B2 + 1 - c2] + v
            better = cand < new
            new[better] = cand[better]
            arg[better] = i
        dp = new
        back.append(arg)
    j = np.unravel_index(int(np.argmin(dp)), shape)
    assert dp[j] < INF, "预算太小，找不到可行方案（调大 --keep / --keep_active 或调小 --min_keep）"
    choice = {}
    pred = {"kl": 0.0, "loss": 0.0}
    for li in range(len(layers) - 1, -1, -1):
        l = layers[li]
        i = int(back[li][j])
        E, W, _, kl_v, loss_v = opts[l][i]
        choice[l] = (E, W)
        pred["kl"] += kl_v
        pred["loss"] += loss_v
        j = (j[0] - E * W // g1,) if B2 is None else (j[0] - E * W // g1, j[1] - W // g2)
    mode = f"dp metric={args.metric} keep={args.keep}" + (f" keep_active={args.keep_active}" if B2 else "")

print(f"\n各层选择（{mode}）：层: 专家数×宽度")
print("  " + "  ".join(f"{l}:{choice[l][0]}×{choice[l][1]}" for l in layers))
if pred:
    print(f"  价目表预测：KL 增加 {pred['kl']:.4f}，loss 增加 {pred['loss']:+.4f}")

# ---------------- 真剪 ----------------
score_path = os.path.join(OUT_DIR, f"moe_scores_{TAG}_{args.src}.pt")
scores = torch.load(score_path) if os.path.exists(score_path) else None
assert scores is not None or all(choice[l] == (mods[l].num_experts, mods[l].intermediate_dim) for l in layers), \
    f"找不到 {score_path}，请先运行 moe_scores.py --src {args.src}"
new_kept = {"experts": dict(kept["experts"]), "channels": dict(kept["channels"])}
new_info = {"base": info["base"], "layers": dict(info["layers"]), "history": list(info.get("history", []))}
for l in layers:
    E, W = choice[l]
    if (E, W) == (mods[l].num_experts, mods[l].intermediate_dim):
        continue
    keep_e, keep_c = choose_keep(scores[l], E, W)
    slice_layer_(model.model.layers[l], keep_e, keep_c)
    new_kept["experts"][l] = kept["experts"][l][keep_e]
    new_kept["channels"][l] = torch.gather(kept["channels"][l][keep_e], 1, keep_c)
    new_info["layers"][str(l)] = {"n_experts": E, "width": W}

ep0 = len(layers) * E0 * (3 * H * I0 + H)
ep = expert_params(new_info, H)
tot = sum(x.numel() for x in model.parameters())
act = sum(d["width"] for d in new_info["layers"].values())
act0 = len(layers) * I0
note = {"step": args.name or "(未保存)", "src": args.src, "mode": mode, "pred": pred,
        "time": time.strftime("%Y-%m-%d %H:%M"), "total_params": tot, "expert_params_frac": ep / ep0,
        "active_expert_frac": act / act0}
print(f"\n  总参数 {tot / 1e9:.2f}B；专家参数保留 {ep / ep0:.1%}；每个 token 激活的专家参数保留 {act / act0:.1%}")
path = None
if not args.no_save:
    path = save_pruned(model, new_info, new_kept, args.name, note)
    print(f"  已保存 {path}")

if args.verify and HAS_NPU:
    tok = load_tokenizer()
    split_to_devices(model, visible_devices())
    chunks = load_chunks(tok, "test", args.n_verify)
    ppl = math.exp(chunk_losses(model, chunks).mean().item())
    print(f"  剪完（未训练）WikiText test 前 {len(chunks)} 段 PPL {ppl:.3f}")
    note["ppl_test"] = ppl
    if path:
        json.dump({**new_info, "history": new_info["history"] + [note]},
                  open(os.path.join(path, "prune_info.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, f"moe_alloc_{TAG}.jsonl"), "a") as f:
        f.write(json.dumps({**note, "choice": {str(l): choice[l] for l in layers}}, ensure_ascii=False) + "\n")
print(f"用时 {(time.time() - t0) / 60:.1f} 分钟")
