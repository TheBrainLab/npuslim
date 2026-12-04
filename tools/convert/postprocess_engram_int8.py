#!/usr/bin/env python3
"""Convert Engram tables (FP8 E4M3 + E8M0 per-32 scale) to INT8_SYM storage
(int8 weight + E8M0 per-32 scale) in a W4A8 output dir — the storage form the
official W8A8 artifact uses.  Streams row-blocks so peak memory stays ~1GB.

Only rewrites the *.engram.embed.* shards in place; all other shards/aux files
are byte-copied to the output dir (same filenames, index untouched).

Usage:
  python3 postprocess_engram_int8.py --input <w4a8_dir> --output <engram_int8_dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROW_BLOCK = 200_000  # rows per block (~51MB of int8 payload per block)


def e8m0_scale(grouped: torch.Tensor) -> torch.Tensor:
    """Per-group power-of-two scale rounded UP (never clips amax/127)."""
    exponent = torch.ceil(torch.log2((grouped.abs().amax(dim=-1) / 127.0).clamp_min(1e-30)))
    return torch.exp2(exponent)


def convert_engram_pair(weight, scale):
    rows, width = weight.shape
    assert width % 32 == 0 and scale.shape == (rows, width // 32)
    out_w = torch.empty(rows, width, dtype=torch.int8)
    out_s = torch.empty(rows, width // 32, dtype=torch.float8_e8m0fnu)
    s = scale.float()
    for r0 in range(0, rows, ROW_BLOCK):
        r1 = min(r0 + ROW_BLOCK, rows)
        w = weight[r0:r1].float().reshape(r1 - r0, width // 32, 32)
        vals = (w * s[r0:r1][:, :, None]).reshape(r1 - r0, width)
        grouped = vals.reshape(r1 - r0, width // 32, 32)
        sc = e8m0_scale(grouped)
        q = torch.round(vals.reshape(r1 - r0, width // 32, 32) / sc[:, :, None])
        out_w[r0:r1] = q.clamp_(-127, 127).to(torch.int8).reshape(r1 - r0, width)
        out_s[r0:r1] = sc.to(torch.float8_e8m0fnu)
    return out_w, out_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    src, dst = Path(args.input), Path(args.output)
    if (dst / "model.safetensors.index.json").exists():
        print("[engram] output complete, skipping", flush=True)
        return
    if dst.exists():
        print("[engram] incomplete stub dir found, removing", flush=True)
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    engram_shards = sorted(set(index[k] for k in index if ".engram.embed." in k))
    print(f"[engram] rewriting {len(engram_shards)} shards: {engram_shards}", flush=True)

    # 1) byte-copy everything except the engram shards (aux files included)
    for f in sorted(src.iterdir()):
        if f.name in engram_shards:
            continue
        shutil.copy2(f, dst / f.name)
        print(f"[engram] copied {f.name}", flush=True)
    # 2) rewrite engram shards in place (same filenames → index untouched)
    for shard in engram_shards:
        tensors = load_file(str(src / shard))
        for k in list(tensors):
            if k.endswith(".engram.embed.weight"):
                scale_key = k[: -len("weight")] + "scale"
                w_new, s_new = convert_engram_pair(tensors[k], tensors[scale_key])
                tensors[k] = w_new
                tensors[scale_key] = s_new
                print(f"[engram] converted {k} -> int8", flush=True)
        save_file(tensors, str(dst / shard))
        del tensors
        print(f"[engram] shard rewritten: {shard}", flush=True)
    # 3) description: mark int8 embedding storage
    desc = json.loads((dst / "quant_model_description.json").read_text())
    desc.setdefault("optional", {})["embedding_storage"] = "int8"
    (dst / "quant_model_description.json").write_text(json.dumps(desc, indent=2))
    print("[engram] DONE", flush=True)


if __name__ == "__main__":
    main()
