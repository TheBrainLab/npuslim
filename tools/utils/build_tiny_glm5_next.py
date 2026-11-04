#!/usr/bin/env python3
"""Build a tiny GLM-5.3-Flash checkpoint for npuslim end-to-end tests.

The tiny checkpoint is written in the *deployment-native* naming used by the
real BF16 checkpoint (hc_attn_*, flat forget-gate keys, separate q/k/v conv1d,
per-expert 2D experts), so it also exercises the adapter's runtime mapping.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, Glm5NextForConditionalGeneration

COPY_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "generation_config.json",
    "configuration.json",
]


def make_tiny_config(src: Path, num_layers: int = 2):
    cfg = copy.deepcopy(AutoConfig.from_pretrained(src))
    tc = cfg.text_config
    tc.hidden_size = 256
    tc.intermediate_size = 512
    tc.moe_intermediate_size = 64
    tc.num_hidden_layers = num_layers
    tc.num_attention_heads = 4
    tc.num_key_value_heads = 4
    tc.q_lora_rank = 64
    tc.kv_lora_rank = 32
    tc.qk_nope_head_dim = 32
    tc.qk_rope_head_dim = 0
    tc.v_head_dim = 32
    tc.n_routed_experts = 8
    tc.n_shared_experts = 1
    tc.num_experts_per_tok = 2
    tc.first_k_dense_replace = 1
    tc.max_position_embeddings = 4096
    tc.num_nextn_predict_layers = 0
    tc.layer_types = ["linear_attention", "deepseek_sparse_attention"][:num_layers]
    tc.mlp_layer_types = ["dense", "sparse"][:num_layers]
    tc.indexer_types = ["full"] * num_layers
    tc.index_head_dim = 32
    tc.index_n_heads = 4
    tc.index_kpool = 4
    tc.index_topk = 8
    # These are direct config attributes; the linear_attn_config dict is only
    # parsed in __init__, so it must be set explicitly after construction.
    tc.linear_head_dim = 128
    tc.linear_num_heads = 2
    tc.linear_conv_kernel_dim = 4
    tc.linear_lower_bound = -5.0
    tc.linear_attn_config = {
        "num_heads": 2,
        "head_dim": 128,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "kda_layers": [0] if num_layers > 0 else [],
        "full_attn_layers": [1] if num_layers > 1 else [],
    }
    # Avoid building the real 24-block / 1024-hidden vision tower.
    vc = cfg.vision_config
    vc.depth = 1
    vc.hidden_size = 64
    vc.intermediate_size = 128
    vc.num_heads = 4
    vc.out_hidden_size = 256
    vc.image_size = 64
    vc.patch_size = 14
    vc.spatial_merge_size = 2
    vc.temporal_patch_size = 2
    vc.projection_intermediate_size = 128
    return cfg


def convert_state_dict(sd: dict[str, torch.Tensor], num_experts: int):
    out: dict[str, torch.Tensor] = {}
    for key, tensor in sd.items():
        new_key = key

        if ".attn_hc." in key:
            new_key = key.replace(".attn_hc.", ".hc_attn_")
        elif ".ffn_hc." in key:
            new_key = key.replace(".ffn_hc.", ".hc_ffn_")
        elif ".self_attn.forget_gate." in key:
            new_key = key.replace(".self_attn.forget_gate.", ".self_attn.")
        elif key.endswith(".self_attn.conv1d.weight"):
            q, k, v = tensor.chunk(3, dim=0)
            prefix = key[: -len("conv1d.weight")]
            out[prefix + "q_conv1d.weight"] = q
            out[prefix + "k_conv1d.weight"] = k
            out[prefix + "v_conv1d.weight"] = v
            continue
        elif ".mlp.experts.gate_up_proj" in key:
            prefix = key[: -len("mlp.experts.gate_up_proj")]
            e_dim = tensor.shape[0]
            for e in range(e_dim):
                half = tensor.shape[1] // 2
                out[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = tensor[e, :half]
                out[f"{prefix}mlp.experts.{e}.up_proj.weight"] = tensor[e, half:]
            continue
        elif ".mlp.experts.down_proj" in key:
            prefix = key[: -len("mlp.experts.down_proj")]
            for e in range(tensor.shape[0]):
                out[f"{prefix}mlp.experts.{e}.down_proj.weight"] = tensor[e]
            continue

        out[new_key] = tensor
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--num-layers", type=int, default=2)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    cfg = make_tiny_config(args.src, args.num_layers)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cpu"):
        model = Glm5NextForConditionalGeneration(cfg)
    model.eval()

    sd = model.state_dict()
    converted = convert_state_dict(sd, cfg.text_config.n_routed_experts)
    for k, v in converted.items():
        if v.is_floating_point():
            converted[k] = v.to(torch.bfloat16).contiguous()

    save_file(converted, str(args.out / "model.safetensors"))
    weight_map = {k: "model.safetensors" for k in converted}
    total = sum(v.numel() * v.element_size() for v in converted.values())
    with open(args.out / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)

    cfg.save_pretrained(args.out)
    for name in COPY_FILES:
        src = args.src / name
        if src.exists():
            shutil.copy2(src, args.out / name)

    print(f"wrote {len(converted)} tensors, {total / 1e6:.1f} MB to {args.out}")
    print("layer types:", cfg.text_config.layer_types)


if __name__ == "__main__":
    main()
