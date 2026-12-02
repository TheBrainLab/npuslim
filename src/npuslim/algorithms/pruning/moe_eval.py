"""
30B MoE 第 3 步：评测（WikiText 配对比较 + 下游 6 项任务）

每个模型的结果单独存一个文件（outputs/moe_eval_<模型>_<名字>.pt），所以可以在几组卡上同时测不同的模型，
最后用 --report 汇总（不需要卡）。已经测过的部分自动跳过。

用法：
  测：   ASCEND_RT_VISIBLE_DEVICES=0,1 python -u moe_eval.py --models base,single50_kd1000M
         只测 PPL 或只测任务：--what ppl / --what tasks；快速试跑：--limit 200（每个任务随机 200 题）
  汇总： python -u moe_eval.py --report --models base,single50_kd1000M,iter_r2_kd500M --ref single50_kd1000M
汇总内容：
  1. WikiText test / validation PPL，以及「比参照多出的损失」（= 离老师的距离比参照远多少；逐段配对 bootstrap 95% 区间）
  2. 下游 6 项任务的准确率（ARC-e、ARC-c、HellaSwag、PIQA、WinoGrande、MMLU 5-shot）和平均
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from moe_common import (OUT_DIR, TAG, boot_idx, chunk_losses, ci95, first_device, load_any, load_chunks,
                        load_tokenizer, n_params)

TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande", "mmlu"]
MAIN = {"arc_easy": "acc", "arc_challenge": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc",
        "winogrande": "acc", "mmlu": "acc"}

p = argparse.ArgumentParser()
p.add_argument("--models", required=True)
p.add_argument("--what", default="ppl,tasks")
p.add_argument("--tasks", default=",".join(TASKS))
p.add_argument("--data_dir", default="/workspace/ozw/datasets/eval")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--max_len", type=int, default=2048)
p.add_argument("--report", action="store_true")
p.add_argument("--ref", default="")
args = p.parse_args()
names = [m.strip() for m in args.models.split(",") if m.strip()]
tasks = [t for t in args.tasks.split(",") if t]
what = set(args.what.split(","))


def res_path(name):
    sfx = f"_sample{args.limit}" if args.limit else ""
    return os.path.join(OUT_DIR, f"moe_eval_{TAG}_{name}{sfx}.pt")


# ============================ 汇总 ============================
if args.report:
    R = {n: torch.load(res_path(n)) for n in names if os.path.exists(res_path(n))}
    miss = [n for n in names if n not in R]
    if miss:
        print(f"（还没有结果：{miss}）")
    ref = args.ref or next((n for n in names if n != "base" and n in R), None)
    for split in ["test", "validation"]:
        if "base" not in R or split not in R["base"]:
            continue
        T = R["base"][split]
        print(f"\n==== WikiText {split}（{T.numel()} 段）：老师 PPL {math.exp(T.mean()):.3f}；参照 = {ref} ====")
        print(f" {'模型':28s} | {'PPL':>8s} | 比参照多出的损失（负数 = 更好），95% 区间")
        bi = boot_idx(T.numel())
        d_ref = R[ref][split] - T if ref in R and split in R[ref] else None
        for n in names:
            if n == "base" or n not in R or split not in R[n]:
                continue
            d = R[n][split] - T
            txt = ""
            if d_ref is not None and n != ref:
                rel = float(d.mean() / d_ref.mean() - 1)
                bs = d[bi].mean(1) / d_ref[bi].mean(1) - 1
                lo, hi = ci95(bs)
                sig = " *" if lo > 0 or hi < 0 else ""
                txt = f"{rel * 100:+6.1f}%  [{lo * 100:+.1f}%, {hi * 100:+.1f}%]{sig}"
            elif n == ref:
                txt = "（参照）"
            print(f" {n:28s} | {math.exp(R[n][split].mean()):8.3f} | {txt}")
    shown = [n for n in names if n in R and all(t in R[n].get("tasks", {}) for t in tasks)]
    if shown:
        print(f"\n==== 下游任务（主指标，%）====")
        print(f" {'模型':28s} | " + " | ".join(f"{t[:9]:>9s}" for t in tasks) + " |   平均")
        for n in shown:
            v = [R[n]["tasks"][t][MAIN[t]] * 100 for t in tasks]
            print(f" {n:28s} | " + " | ".join(f"{x:9.1f}" for x in v) + f" | {sum(v) / len(v):6.1f}")
    print("\n（* = 区间不含 0，差别显著）")
    raise SystemExit

# ============================ 测 ============================
tok = load_tokenizer()
chunks = {s: load_chunks(tok, s) for s in ["test", "validation"]} if "ppl" in what else {}
data = {}
if "tasks" in what:
    for t in tasks:
        f = os.path.join(args.data_dir, f"{t}.jsonl")
        assert os.path.exists(f), f"找不到 {f}"
        items = [json.loads(x) for x in open(f, encoding="utf-8")]
        if args.limit and args.limit < len(items):
            items = random.Random(0).sample(items, args.limit)
        data[t] = items


def enc(s):
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def score_item(model, dev, it):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    if "ctx" in it:
        ctx_ids = enc(it["ctx"])
        conts = it["conts"]
        cont_ids = [enc(c) for c in conts]
        if all(len(c) == 1 for c in cont_ids):
            x = torch.tensor([ctx_ids[-args.max_len:]], device=dev)
            lp = F.log_softmax(model(input_ids=x).logits[0, -1].float(), -1)
            return [(lp[c[0]].item(), len(s)) for c, s in zip(cont_ids, conts)]
        pairs = [(ctx_ids, c, s) for c, s in zip(cont_ids, conts)]
    else:
        pairs = [(enc(c), enc(s), s) for c, s in it["pairs"]]
    seqs, spans = [], []
    for c, k, _ in pairs:
        s = (c + k)[-args.max_len:]
        seqs.append(s)
        spans.append((len(s) - len(k), len(s)))
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
        am[i, :len(s)] = 1
    logits = model(input_ids=x.to(dev), attention_mask=am.to(dev)).logits
    out = []
    for i, (a, b) in enumerate(spans):
        lp = F.log_softmax(logits[i, a - 1:b - 1].float(), -1)
        tgt = x[i, a:b].to(lp.device)
        out.append((lp.gather(1, tgt[:, None]).sum().item(), len(pairs[i][2])))
    return out


for name in names:
    rp = res_path(name)
    R = torch.load(rp) if os.path.exists(rp) else {}
    need_ppl = "ppl" in what and not all(s in R for s in chunks)
    need_tasks = "tasks" in what and not all(t in R.get("tasks", {}) for t in tasks)
    if not (need_ppl or need_tasks):
        print(f"{name}：都测过了，跳过")
        continue
    t0 = time.time()
    _, _, model = load_any(name)
    dev = first_device(model)
    print(f"\n==== {name}（{n_params(model) / 1e9:.2f}B 参数）====", flush=True)
    if need_ppl:
        for s, ch in chunks.items():
            if s in R:
                continue
            R[s] = chunk_losses(model, ch)
            print(f"  WikiText {s}: PPL {math.exp(R[s].mean()):.3f}（{len(ch)} 段）", flush=True)
            torch.save(R, rp)
    if need_tasks:
        R.setdefault("tasks", {})
        for t in tasks:
            if t in R["tasks"]:
                continue
            tt = time.time()
            acc, accn = [], []
            for it in data[t]:
                sc = score_item(model, dev, it)
                acc.append(max(range(len(sc)), key=lambda j: sc[j][0]) == it["label"])
                accn.append(max(range(len(sc)), key=lambda j: sc[j][0] / max(sc[j][1], 1)) == it["label"])
            R["tasks"][t] = {"acc": sum(acc) / len(acc), "acc_norm": sum(accn) / len(accn), "n": len(acc)}
            print(f"  {t:14s} acc {R['tasks'][t]['acc']:.4f}  acc_norm {R['tasks'][t]['acc_norm']:.4f}"
                  f"（{len(acc)} 题，{time.time() - tt:.0f}s）", flush=True)
            torch.save(R, rp)
    print(f"  用时 {(time.time() - t0) / 60:.1f} 分钟")
    del model
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
print("\n完成。汇总：python -u moe_eval.py --report --models <...> --ref <参照>")
