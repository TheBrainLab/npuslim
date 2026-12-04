#!/usr/bin/env python3
"""Validate the GLM-5.3-Flash W4A8 artifact key set and precision map."""
import collections
import json
import os
import sys
from pathlib import Path

SRC = Path(os.environ.get("GLM53_SRC", "/path/to/GLM-5.3-Flash-BF16"))
ART = Path(sys.argv[1] if len(sys.argv) > 1 else
           os.environ.get("GLM53_ART", "/path/to/glm5_next-w4a8_l0_clip_lo05_omni"))

src = json.load(open(SRC / "model.safetensors.index.json"))["weight_map"]
out = json.load(open(ART / "model.safetensors.index.json"))["weight_map"]
desc = json.load(open(ART / "quant_model_description.json"))

missing = sorted(set(src) - set(out))
extra = sorted(set(out) - set(src))
aux = [k for k in extra if k.endswith(("weight_scale", "weight_offset", "scale_bias"))]
other_extra = [k for k in extra if k not in set(aux)]

print(f"src tensors: {len(src)}  out tensors: {len(out)}")
print(f"missing: {len(missing)}  extra: {len(extra)} (aux={len(aux)}, other={len(other_extra)})")
for k in missing[:10]:
    print("  MISSING", k)
for k in other_extra[:10]:
    print("  EXTRA", k)

schemes = collections.Counter(v for k, v in desc.items() if k not in ("version", "group_size", "model_quant_type"))
print("schemes:", dict(schemes))
print("model_quant_type:", desc.get("model_quant_type"), "group_size:", desc.get("group_size"))

checks = [
    "model.language_model.layers.0.mlp.gate_proj.weight",
    "model.language_model.layers.0.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.q_a_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
    "model.language_model.layers.3.self_attn.kv_b_proj.weight",
    "model.language_model.layers.3.mlp.experts.0.gate_proj.weight",
    "model.language_model.layers.45.mlp.experts.0.gate_proj.weight",
    "model.visual.blocks.0.attn.qkv.weight",
]
for k in checks:
    print(f"  {k}: {desc.get(k, '<absent>')}")

# packed expert tensor dtype/shape sample
try:
    from safetensors import safe_open
    sample = "model.language_model.layers.3.mlp.experts.0.gate_proj.weight"
    shard = out[sample]
    with safe_open(ART / shard, framework="pt", device="cpu") as f:
        t = f.get_slice(sample)
        print(f"sample packed {sample}: shape={tuple(t.get_shape())} dtype={t.get_dtype()}")
except Exception as exc:
    print("sample inspect skipped:", exc)

assert not missing, "missing source tensors"
assert not other_extra, "unexpected non-aux tensors"
assert desc["model_quant_type"] == "W8A8_DYNAMIC"
assert desc["group_size"] == 0
print("OK")
