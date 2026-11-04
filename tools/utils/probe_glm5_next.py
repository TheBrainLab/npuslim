#!/usr/bin/env python3
"""P0 probe: load one GLM-5.3-Flash layer into the HF skeleton and run a forward.

This validates two things before the npuslim adapter is written:
1. checkpoint -> HF key mapping (hc_attn_* -> attn_hc.*, forget_gate, fused conv1d)
2. the HF Glm5Next text model forward works on the target device

Usage (inside the quant container):
  python tools/utils/probe_glm5_next.py \
      --model /mnt/slow/models/GLM-5.3-Flash-BF16 \
      --layer 0 --device npu:0
  python tools/utils/probe_glm5_next.py \
      --model /mnt/slow/models/GLM-5.3-Flash-BF16 \
      --layer 3 --device npu:0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, Glm5NextTextModel


def _map_layer_tensor(rel: str) -> str | None:
    """Map one checkpoint-relative key to the HF text-model key.

    Returns None for tensors handled separately (conv1d fusion / expert fusion).
    """
    if rel.startswith("hc_attn_"):
        return "attn_hc." + rel[len("hc_attn_"):]
    if rel.startswith("hc_ffn_"):
        return "ffn_hc." + rel[len("hc_ffn_"):]
    for name in ("A_log", "dt_bias", "f_a_proj.weight", "f_b_proj.weight"):
        if rel == f"self_attn.{name}":
            return f"self_attn.forget_gate.{name}"
    if rel in (
        "self_attn.q_conv1d.weight",
        "self_attn.k_conv1d.weight",
        "self_attn.v_conv1d.weight",
    ):
        return None
    if rel.startswith("mlp.experts."):
        return None
    return rel


def _load_layer_state(model_path: Path, layer_idx: int) -> dict[str, torch.Tensor]:
    index = json.load(open(model_path / "model.safetensors.index.json"))["weight_map"]
    prefix = f"model.language_model.layers.{layer_idx}."
    keys = sorted(k for k in index if k.startswith(prefix))
    if not keys:
        raise RuntimeError(f"no checkpoint tensors for {prefix}")

    by_shard: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_shard[index[k]].append(k)

    raw: dict[str, torch.Tensor] = {}
    for shard, shard_keys in by_shard.items():
        with safe_open(model_path / shard, framework="pt", device="cpu") as f:
            for k in shard_keys:
                raw[k[len(prefix):]] = f.get_tensor(k)

    mapped: dict[str, torch.Tensor] = {}
    conv_parts: dict[str, torch.Tensor] = {}
    experts: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)

    for rel, tensor in raw.items():
        if rel in (
            "self_attn.q_conv1d.weight",
            "self_attn.k_conv1d.weight",
            "self_attn.v_conv1d.weight",
        ):
            conv_parts[rel] = tensor
            continue
        if rel.startswith("mlp.experts."):
            parts = rel.split(".")
            # mlp.experts.<idx>.<proj>.weight
            if len(parts) != 5 or parts[-1] != "weight":
                raise RuntimeError(f"unexpected expert key: {rel}")
            experts[int(parts[2])][parts[3]] = tensor
            continue
        key = _map_layer_tensor(rel)
        if key is None:
            raise RuntimeError(f"unmapped tensor: {rel}")
        mapped[key] = tensor

    if conv_parts:
        missing = {"self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight"} - set(conv_parts)
        if missing:
            raise RuntimeError(f"incomplete conv1d parts: {missing}")
        mapped["self_attn.conv1d.weight"] = torch.cat(
            [
                conv_parts["self_attn.q_conv1d.weight"],
                conv_parts["self_attn.k_conv1d.weight"],
                conv_parts["self_attn.v_conv1d.weight"],
            ],
            dim=0,
        )

    if experts:
        num_experts = len(experts)
        if sorted(experts) != list(range(num_experts)):
            raise RuntimeError(f"non-contiguous expert ids: {sorted(experts)[:5]}...")
        gate_up = []
        down = []
        for e in range(num_experts):
            parts = experts[e]
            gate_up.append(torch.cat([parts["gate_proj"], parts["up_proj"]], dim=0))
            down.append(parts["down_proj"])
        mapped["mlp.experts.gate_up_proj"] = torch.stack(gate_up, dim=0)
        mapped["mlp.experts.down_proj"] = torch.stack(down, dim=0)

    # norm is needed by the text model's final hc_head -> norm path.
    with safe_open(model_path / index["model.language_model.norm.weight"], framework="pt", device="cpu") as f:
        norm = f.get_tensor("model.language_model.norm.weight")

    # The one-layer text model stores the layer as layers.0.*; norm is top-level.
    prefixed = {f"layers.0.{k}": v for k, v in mapped.items()}
    prefixed["norm.weight"] = norm
    return prefixed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = AutoConfig.from_pretrained(args.model)
    tc = cfg.text_config
    layer_type = tc.layer_types[args.layer]
    mlp_type = tc.mlp_layer_types[args.layer]
    print(f"layer={args.layer} layer_type={layer_type} mlp_type={mlp_type}")
    print(f"hidden={tc.hidden_size} hc_mult={tc.hc_mult} experts={tc.n_routed_experts}")

    # Build a one-layer text skeleton with the target layer's type.
    tc.num_hidden_layers = 1
    tc.layer_types = [layer_type]
    tc.mlp_layer_types = [mlp_type]
    tc.indexer_types = ["full"]
    tc.num_nextn_predict_layers = 0

    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    model = Glm5NextTextModel(tc)
    model.eval()
    print(f"skeleton built in {time.time() - t0:.1f}s")

    t0 = time.time()
    state = _load_layer_state(args.model, args.layer)
    print(f"loaded {len(state)} mapped tensors in {time.time() - t0:.1f}s")
    missing, unexpected = model.load_state_dict(state, strict=False)
    # embed_tokens is intentionally not loaded: we feed inputs_embeds.
    missing = [m for m in missing if m != "embed_tokens.weight"]
    print(f"missing={missing[:10]} (n={len(missing)}) unexpected={unexpected[:10]} (n={len(unexpected)})")
    if unexpected:
        raise RuntimeError(f"unexpected keys: {unexpected[:20]}")
    if missing:
        raise RuntimeError(f"missing keys: {missing[:20]}")

    device = torch.device(args.device)
    t0 = time.time()
    model.to(device)
    print(f"moved to {device} in {time.time() - t0:.1f}s")

    embeds = (torch.randn(1, args.seq_len, tc.hidden_size) * 0.02).to(device=device, dtype=torch.bfloat16)
    attention_mask = torch.ones(1, args.seq_len, dtype=torch.bool, device=device)
    position_ids = torch.arange(args.seq_len, device=device).unsqueeze(0)

    t0 = time.time()
    with torch.no_grad():
        out = model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
    h = out.last_hidden_state
    torch.npu.synchronize() if device.type == "npu" else None
    print(
        f"forward ok in {time.time() - t0:.1f}s: shape={tuple(h.shape)} "
        f"dtype={h.dtype} finite={bool(torch.isfinite(h).all())} "
        f"mean={float(h.float().mean()):.6f} std={float(h.float().std()):.6f}"
    )
    if not bool(torch.isfinite(h).all()):
        raise RuntimeError("non-finite output")


if __name__ == "__main__":
    main()
