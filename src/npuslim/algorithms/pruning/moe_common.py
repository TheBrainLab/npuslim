"""
30B MoE（Qwen3-30B-A3B）剪枝的共用工具

模型结构（transformers 5.x）：每个 MoE 层 = 路由器 gate.weight [E, H] + 专家 experts.gate_up_proj [E, 2I, H]、
experts.down_proj [E, H, I]（E 个专家的权重叠在一起存；gate_up_proj 的前 I 行是 gate，后 I 行是 up）。

剪枝的两种操作（都按层进行，同一层里所有专家宽度相同，这样仍能叠在一起存）：
  剪专家个数：去掉整个专家（gate_up_proj / down_proj 的第 e 个、路由器的第 e 行），每个 token 仍选 top-k 个
  剪专家宽度：每个专家各自去掉 act_l2 最低的通道（gate、up 的行，down 的列）

剪过的模型存成文件夹：
  prune_info.json   每层保留几个专家、每个专家多宽，以及来历
  kept.pt           每层保留了原模型的哪些专家、每个专家保留了原来的哪些通道（迭代剪枝时追踪用）
  model.safetensors 权重（bf16）
"""
import json
import math
import os
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "/workspace/ozw/models/Qwen3-30B-A3B-Base")
OUT_DIR = os.environ.get("OUT_DIR", "/workspace/ozw/outputs")
DATA_DIR = os.environ.get("DATA_DIR", "/workspace/ozw/datasets/wikitext_txt")
KD_DIR = os.environ.get("KD_DIR", "/workspace/ozw/datasets/kd1b")
SEQ_LEN = int(os.environ.get("SEQ_LEN", "2048"))
EXPERTS = os.environ.get("EXPERTS", "")          # 专家计算实现：eager / batched_mm / grouped_mm / npu_gmm；空 = 默认
TAG = os.path.basename(MODEL.rstrip("/")).lower()
PRUNED_ROOT = os.environ.get("PRUNED_ROOT", os.path.join(os.path.dirname(MODEL.rstrip("/")), "pruned"))
DEV_TYPE = "npu" if HAS_NPU else ("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)


def acc():
    return torch.npu if HAS_NPU else (torch.cuda if torch.cuda.is_available() else None)


def sync():
    a = acc()
    if a is not None:
        a.synchronize()


def visible_devices():
    a = acc()
    if a is None:
        return ["cpu"]
    return [f"{DEV_TYPE}:{i}" for i in range(a.device_count())]


def pruned_path(name):
    return os.path.join(PRUNED_ROOT, f"{TAG}_{name}")


# ============================ 专家计算的实现 ============================
_gmm_variant = {}


def _gmm(x, w, group_list):
    """昇腾 npu_grouped_matmul：x [S, K]，w [E, K, N]，group_list = 每个专家 token 数的累加和"""
    variants = [
        lambda: torch_npu.npu_grouped_matmul([x], [w], group_list=group_list, split_item=2, group_type=0,
                                             group_list_type=0)[0],
        lambda: torch_npu.npu_grouped_matmul([x], [w.contiguous()], group_list=group_list, split_item=2,
                                             group_type=0, group_list_type=0)[0],
        lambda: torch_npu.npu_grouped_matmul([x], [w.contiguous()], group_list=group_list.tolist(),
                                             split_item=2, group_type=0)[0],
    ]
    if "i" in _gmm_variant:
        return variants[_gmm_variant["i"]]()
    errs = []
    for i, f in enumerate(variants):
        try:
            y = f()
            _gmm_variant["i"] = i
            return y
        except Exception as e:
            errs.append(f"方式 {i}: {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError("npu_grouped_matmul 调用失败：\n  " + "\n  ".join(errs))


_wgrad_variant = {}


def _gmm_wgrad(x, dy, group_list, E):
    """权重梯度：dW[e] = x_e^T @ dy_e（x [S, K]，dy [S, N]，返回 [E, K, N]）"""
    variants = [
        lambda: torch_npu.npu_grouped_matmul([x.t()], [dy], group_list=group_list, split_item=3, group_type=2,
                                             group_list_type=0)[0].view(E, x.shape[1], dy.shape[1]),
    ]
    if os.environ.get("GMM_WGRAD", "") != "loop" and _wgrad_variant.get("i", 0) >= 0:
        for i, f in enumerate(variants):
            if _wgrad_variant.get("i") not in (None, i):
                continue
            try:
                out = f()
                _wgrad_variant["i"] = i
                return out
            except Exception:
                _wgrad_variant["i"] = -1
                break
    # 退路：逐个专家做矩阵乘（较慢但一定正确）
    ends = group_list.tolist()
    out = x.new_zeros(E, x.shape[1], dy.shape[1])
    a = 0
    for e, b in enumerate(ends):
        if b > a:
            out[e] = x[a:b].t() @ dy[a:b]
        a = b
    return out


class _GMM(torch.autograd.Function):
    """npu_grouped_matmul 本身没有注册反向（直接反传会算错），这里手写反向"""

    @staticmethod
    def forward(ctx, x, w, group_list):
        ctx.save_for_backward(x, w, group_list)
        return _gmm(x, w, group_list)

    @staticmethod
    def backward(ctx, dy):
        x, w, group_list = ctx.saved_tensors
        dy = dy.contiguous()
        dx = _gmm(dy, w.transpose(1, 2), group_list) if ctx.needs_input_grad[0] else None
        dw = _gmm_wgrad(x, dy, group_list, w.shape[0]).to(w.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def gmm(x, w, group_list):
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        return _GMM.apply(x, w, group_list)
    return _gmm(x, w, group_list)


def npu_gmm_forward(self, hidden_states, top_k_index, top_k_weights):
    n_tok, hdim = hidden_states.shape
    k = top_k_index.size(-1)
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat.float(), stable=True)        # float 排序走 AI Core，比整数排序快
    x = hidden_states[order // k]
    counts = torch.bincount(flat, minlength=self.num_experts)
    group_list = torch.cumsum(counts, 0).to(torch.int64)
    h = gmm(x, self.gate_up_proj.transpose(1, 2), group_list)
    g, u = h.chunk(2, dim=-1)
    h = self.act_fn(g) * u
    y = gmm(h, self.down_proj.transpose(1, 2), group_list)
    y = y * top_k_weights.reshape(-1)[order].unsqueeze(-1).to(y.dtype)
    out = torch.empty_like(y)
    out[order] = y
    return out.view(n_tok, k, hdim).float().sum(1).to(hidden_states.dtype)


def eager_forward(self, hidden_states, top_k_index, top_k_weights):
    """逐个专家循环（和 transformers 的 eager 实现一致；num_experts 取自模块本身，剪过也能用）"""
    out = torch.zeros_like(hidden_states)
    E = self.num_experts
    flat_e = top_k_index.reshape(-1)
    tok_of = torch.arange(hidden_states.shape[0], device=hidden_states.device).repeat_interleave(top_k_index.shape[1])
    w_flat = top_k_weights.reshape(-1)
    for e in torch.unique(flat_e).tolist():
        sel = (flat_e == e).nonzero().squeeze(1)
        ti = tok_of[sel]
        g, u = F.linear(hidden_states[ti], self.gate_up_proj[e]).chunk(2, dim=-1)
        y = F.linear(self.act_fn(g) * u, self.down_proj[e]) * w_flat[sel, None].to(hidden_states.dtype)
        out.index_add_(0, ti, y.to(out.dtype))
    return out


def experts_modules(model):
    return [(l, layer.mlp.experts) for l, layer in enumerate(model.model.layers) if hasattr(layer.mlp, "experts")]


def set_experts_impl(model, name=None):
    """切换专家计算方式。npu_gmm / my_eager 直接替换每个专家模块的 forward，其余用 transformers 自带的切换"""
    name = name or EXPERTS
    if not name:
        return getattr(model.config, "_experts_implementation", None)
    if name in ("npu_gmm", "my_eager"):
        fn = npu_gmm_forward if name == "npu_gmm" else eager_forward
        for _, ex in experts_modules(model):
            ex.forward = types.MethodType(fn, ex)
        return name
    for _, ex in experts_modules(model):           # 去掉可能的替换，恢复类自带的 forward
        ex.__dict__.pop("forward", None)
    model.set_experts_implementation(name)
    return name


# ============================ 加载与分卡 ============================
def _to(obj, d):
    if torch.is_tensor(obj):
        return obj.to(d)
    if isinstance(obj, tuple):
        return tuple(_to(o, d) for o in obj)
    if isinstance(obj, list):
        return [_to(o, d) for o in obj]
    if isinstance(obj, dict):
        return {k: _to(v, d) for k, v in obj.items()}
    return obj


def device_map_for(model_or_cfg, devs):
    cfg = getattr(model_or_cfg, "config", model_or_cfg)
    L = cfg.num_hidden_layers
    n = len(devs)
    dm = {"model.embed_tokens": devs[0], "model.rotary_emb": devs[0], "model.norm": devs[-1], "lm_head": devs[-1]}
    for l in range(L):
        dm[f"model.layers.{l}"] = devs[min(n - 1, l * n // L)]
    return dm


def split_to_devices(model, devs):
    """把模型按层分到几张卡上；每个模块前自动把输入搬到它所在的卡（不依赖 accelerate）"""
    for name, d in device_map_for(model, devs).items():
        mod = model.get_submodule(name)
        mod.to(d)
        mod.register_forward_pre_hook(lambda m, a, kw, d=d: (_to(a, d), _to(kw, d)), with_kwargs=True)
    return model


def first_device(model):
    return model.model.embed_tokens.weight.device


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


def load_base(devs=None, dtype=torch.bfloat16):
    """原模型：读到内存后分到 devs（默认所有能看到的卡）"""
    devs = devs or visible_devices()
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype)
    model.eval().requires_grad_(False)
    if devs != ["cpu"]:
        split_to_devices(model, devs)
    set_experts_impl(model)
    print(f"  原模型已加载（{time.time() - t:.0f}s，分到 {devs}）", flush=True)
    return model


def base_info(cfg):
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    layers = {}
    for l in range(cfg.num_hidden_layers):
        if _is_moe(cfg, l):
            layers[str(l)] = {"n_experts": E, "width": I}
    return {"base": MODEL, "layers": layers, "history": []}


def base_kept(cfg):
    E, I = cfg.num_experts, cfg.moe_intermediate_size
    ks = {"experts": {}, "channels": {}}
    for l in range(cfg.num_hidden_layers):
        if _is_moe(cfg, l):
            ks["experts"][l] = torch.arange(E)
            ks["channels"][l] = torch.arange(I).repeat(E, 1)
    return ks


def _is_moe(cfg, l):
    step = getattr(cfg, "decoder_sparse_step", 1) or 1
    mlp_only = set(getattr(cfg, "mlp_only_layers", []) or [])
    return cfg.num_experts > 0 and l not in mlp_only and (l + 1) % step == 0


def resize_layer_(layer, E, W):
    """把一层 MoE 的参数换成新形状（不拷数据；用于 meta 设备上建空模型）"""
    ex, gate = layer.mlp.experts, layer.mlp.gate
    H = ex.gate_up_proj.shape[-1]
    dev, dt = ex.gate_up_proj.device, ex.gate_up_proj.dtype
    ex.gate_up_proj = nn.Parameter(torch.empty(E, 2 * W, H, device=dev, dtype=dt))
    ex.down_proj = nn.Parameter(torch.empty(E, H, W, device=dev, dtype=dt))
    ex.num_experts, ex.intermediate_dim = E, W
    gate.weight = nn.Parameter(torch.empty(E, H, device=dev, dtype=gate.weight.dtype))
    gate.num_experts = E
    assert gate.top_k <= E, f"保留的专家数 {E} 少于每个 token 要选的 {gate.top_k} 个"


def empty_model(info, dtype=torch.bfloat16):
    """在 meta 设备上按 prune_info 建一个空模型（没有权重）"""
    cfg = AutoConfig.from_pretrained(info["base"])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    for l, d in info["layers"].items():
        layer = model.model.layers[int(l)]
        if d["n_experts"] != cfg.num_experts or d["width"] != cfg.moe_intermediate_size:
            resize_layer_(layer, d["n_experts"], d["width"])
    model.config.use_cache = False
    return model


def rebuild_rotary_(model, device):
    model.model.rotary_emb = type(model.model.rotary_emb)(model.config).to(device)


def read_state_dict(path):
    f = os.path.join(path, "model.safetensors")
    if os.path.exists(f):
        from safetensors.torch import load_file
        return load_file(f)
    return torch.load(os.path.join(path, "model.pt"), map_location="cpu")


def load_pruned(name_or_path, devs=None, dtype=torch.bfloat16):
    """读剪过的模型。返回 (info, kept, model)"""
    path = name_or_path if os.path.isdir(name_or_path) else pruned_path(name_or_path)
    assert os.path.isdir(path), f"找不到剪过的模型：{path}"
    devs = devs or visible_devices()
    t = time.time()
    info = json.load(open(os.path.join(path, "prune_info.json")))
    kept = torch.load(os.path.join(path, "kept.pt"))
    model = empty_model(info, dtype)
    sd = read_state_dict(path)
    sd = {k: v.to(dtype) if v.is_floating_point() else v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True, assign=True)
    rebuild_rotary_(model, "cpu")
    model.eval().requires_grad_(False)
    if devs != ["cpu"]:
        split_to_devices(model, devs)
    set_experts_impl(model)
    print(f"  已加载 {os.path.basename(path)}（{n_params(model) / 1e9:.2f}B 参数，{time.time() - t:.0f}s）", flush=True)
    return info, kept, model


def load_any(name, devs=None):
    """name = 'base' 表示原模型，否则是 pruned 文件夹里的名字。返回 (info, kept, model)"""
    if name in ("base", None, ""):
        m = load_base(devs)
        return base_info(m.config), base_kept(m.config), m
    return load_pruned(name, devs)


def save_pruned(model, info, kept, name, note=None):
    path = pruned_path(name)
    os.makedirs(path, exist_ok=True)
    sd = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in model.state_dict().items()}
    try:
        from safetensors.torch import save_file
        save_file(sd, os.path.join(path, "model.safetensors"))
    except ImportError:
        torch.save(sd, os.path.join(path, "model.pt"))
    info = dict(info)
    if note:
        info["history"] = list(info.get("history", [])) + [note]
    json.dump(info, open(os.path.join(path, "prune_info.json"), "w"), ensure_ascii=False, indent=1)
    torch.save(kept, os.path.join(path, "kept.pt"))
    return path


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def expert_params(info, H):
    """专家部分的参数量（每层 E × 3HW + 路由器 E × H）"""
    return sum(d["n_experts"] * (3 * H * d["width"] + H) for d in info["layers"].values())


def active_params(model_or_info, cfg):
    """每个 token 实际用到的参数量（只算 MoE：每层 top_k 个专家）"""
    info = model_or_info
    H, K = cfg.hidden_size, cfg.num_experts_per_tok
    return sum(K * 3 * H * d["width"] for d in info["layers"].values())


# ============================ 真剪枝（切片） ============================
@torch.no_grad()
def slice_layer_(layer, keep_e, keep_c):
    """
    原地剪一层：keep_e [E'] = 保留哪些专家（当前编号），keep_c [E', W'] = 每个保留的专家保留哪些通道（当前编号）
    """
    ex, gate = layer.mlp.experts, layer.mlp.gate
    I = ex.intermediate_dim
    H = ex.gate_up_proj.shape[-1]
    dev = ex.gate_up_proj.device
    ke = keep_e.to(dev)
    kc = keep_c.to(dev)
    gu = ex.gate_up_proj[ke]                                        # [E', 2I, H]
    idx = kc[:, :, None].expand(-1, -1, H)
    new_gu = torch.cat([torch.gather(gu[:, :I], 1, idx), torch.gather(gu[:, I:], 1, idx)], 1).contiguous()
    dn = ex.down_proj[ke]                                           # [E', H, I]
    new_dn = torch.gather(dn, 2, kc[:, None, :].expand(-1, H, -1)).contiguous()
    rg = gate.weight.requires_grad
    ex.gate_up_proj = nn.Parameter(new_gu, requires_grad=rg)
    ex.down_proj = nn.Parameter(new_dn, requires_grad=rg)
    ex.num_experts, ex.intermediate_dim = len(ke), kc.shape[1]
    gate.weight = nn.Parameter(gate.weight[ke].contiguous(), requires_grad=rg)
    gate.num_experts = len(ke)


def layer_state(layer):
    ex, gate = layer.mlp.experts, layer.mlp.gate
    return (ex.gate_up_proj, ex.down_proj, ex.num_experts, ex.intermediate_dim, gate.weight, gate.num_experts)


def restore_layer_(layer, st):
    ex, gate = layer.mlp.experts, layer.mlp.gate
    ex.gate_up_proj, ex.down_proj, ex.num_experts, ex.intermediate_dim, gate.weight, gate.num_experts = st


def choose_keep(score_l, E_new, W_new):
    """按分数选：保留贡献最大的 E_new 个专家；每个专家保留 act_l2 最大的 W_new 个通道（都是当前编号，升序）"""
    contrib, act = score_l["contrib"], score_l["act_l2"]           # [E], [E, W]
    keep_e = torch.sort(torch.argsort(contrib, descending=True, stable=True)[:E_new]).values
    a = act[keep_e]
    keep_c = torch.sort(torch.argsort(a, dim=1, descending=True, stable=True)[:, :W_new], dim=1).values
    return keep_e, keep_c


# ============================ 数据与评测 ============================
def load_chunks(tok, split, n=None):
    txt = open(os.path.join(DATA_DIR, f"{split}.txt"), encoding="utf-8").read()
    ids = torch.tensor(tok(txt, add_special_tokens=False).input_ids)
    m = ids.numel() // SEQ_LEN
    chunks = [ids[i * SEQ_LEN:(i + 1) * SEQ_LEN] for i in range(m)]
    return chunks[:n] if n else chunks


@torch.no_grad()
def chunk_losses(model, chunks):
    dev = first_device(model)
    out = []
    for c in chunks:
        x = c[None].to(dev)
        logits = model(input_ids=x).logits[0, :-1]
        out.append(F.cross_entropy(logits.float(), x[0, 1:].to(logits.device)).item())
    return torch.tensor(out, dtype=torch.float64)


def boot_idx(n, n_boot=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, n, (n_boot, n), generator=g)


def ci95(s):
    q = torch.quantile(s, torch.tensor([0.025, 0.975], dtype=s.dtype))
    return float(q[0]), float(q[1])


def parse_layers(s, L):
    if not s:
        return list(range(L))
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [l for l in out if l < L]
