#!/usr/bin/env python3
"""Post-process a W4A8(per-group) output dir into per-channel (g=0) layout.

For every packed module (weight + weight_scale [out, groups>1]):
  dequant(q, s) -> bf16/fp32 -> per-channel symmetric RTN (amax/7 over K)
  -> repack Ascend W4A8 (row-pair nibbles) + weight_scale [out,1] + scale_bias.

Note: values differ slightly from a fresh per-channel conversion (the dequant
step carries the group-quant error, <=0.5*scale).  Intended as a fast
deployment fallback; a fresh g=0 conversion can supersede it later.

Usage:
  python3 postprocess_w4a8_perchannel.py --input <w4a8_dir> --output <perchannel_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from npuslim.algorithms.quantization.fp4fp8_to_int4.pack import pack_w4a8_ascend  # noqa: E402
from npuslim.algorithms.quantization.fp4fp8_to_int4.quant import quantize_int4_group  # noqa: E402


def unpack_w4a8(weight: torch.Tensor) -> torch.Tensor:
    raw = weight.view(torch.uint8)
    lo = (raw & 15).long()
    hi = ((raw >> 4) & 15).long()
    signed = lambda nib: torch.where(nib > 7, nib - 16, nib)
    return torch.stack((signed(lo), signed(hi)), dim=1).reshape(weight.shape[0] * 2, -1)


def process_shard(in_shard: Path, out_shard: Path, new_scales: dict, desc_types: dict):
    tensors = load_file(str(in_shard))
    for key in list(tensors):
        if key.endswith(".weight") and key in new_scales:
            base = key[: -len(".weight")]
            w_packed = tensors[key]
            s_old = tensors.pop(f"{base}.weight_scale")
            tensors.pop(f"{base}.weight_offset", None)
            sb_old = tensors.pop(f"{base}.scale_bias", None)
            q = unpack_w4a8(w_packed)
            s_exp = s_old.repeat_interleave(w_packed.shape[1] // s_old.shape[1], dim=1)
            w_deq = (q.float() * s_exp).to(torch.bfloat16)
            q_new, s_new = quantize_int4_group(w_deq, group_size=0)
            packed = pack_w4a8_ascend(q_new, s_new, module_name=key)
            tensors[key] = packed["weight"]
            tensors[f"{base}.weight_scale"] = packed["weight_scale"]
            tensors[f"{base}.weight_offset"] = packed["weight_offset"]
            tensors[f"{base}.scale_bias"] = packed["scale_bias"]
            desc_types[key] = "W4A8_DYNAMIC"
    save_file(tensors, str(out_shard))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    src, dst = Path(args.input), Path(args.output)
    if (dst / "model.safetensors.index.json").exists():
        print("[perchannel] output complete, skipping", flush=True)
        return
    if dst.exists():
        print("[perchannel] incomplete stub dir found, removing", flush=True)
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    desc = json.loads((src / "quant_model_description.json").read_text())

    shards = sorted(set(index.values()))
    key_to_shard = {}
    for k, v in index.items():
        key_to_shard.setdefault(v, []).append(k)

    new_index, new_types = {}, {}
    for i, shard in enumerate(shards):
        keys = key_to_shard[shard]
        out_shard = dst / f"model-{i:05d}.safetensors"
        new_scales = {k for k in keys
                      if k.endswith(".weight") and f"{k[:-7]}.weight_scale" in index}
        process_shard(src / shard, out_shard, new_scales, new_types)
        for k in keys:
            new_index[k] = out_shard.name
        print(f"[perchannel] shard {i + 1}/{len(shards)} done", flush=True)

    # description: same tensor set, all companion types unchanged semantics
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": new_index}, indent=2))
    new_desc = {k: v for k, v in desc.items() if not isinstance(v, str) or k.startswith(
        ("version", "model_quant", "group", "metadata", "optional"))}
    new_desc["group_size"] = 0
    (dst / "quant_model_description.json").write_text(json.dumps(new_desc, indent=2))
    # copy aux files (config etc.)
    for f in src.glob("*"):
        if f.suffix in (".json",) and f.name in ("config.json",):
            shutil.copy2(f, dst / f.name)
    print("[perchannel] DONE", flush=True)


if __name__ == "__main__":
    main()
