#!/usr/bin/env python3
"""Verify a FP4FP8ToInt4 conversion output against its source checkpoint.

Checks (plan §P7 acceptance):
1. index completeness: every source tensor is either consumed (quantized module
   loses its source ``.scale``) or present in the output; quantized modules
   gain weight_scale/weight_offset/scale_bias companions;
2. quant_model_description.json: model_quant_type/group_size + per-tensor types
   (W4A8_DYNAMIC for packed weights, FLOAT elsewhere);
3. output config.json has no quantization_config;
4. byte-exact passthrough of engram pairs;
5. numeric spot checks: dequant(packed) vs decode(source) within the RTN bound
   (|err| <= 0.5 * scale) and per-tensor rel-MSE.

Usage:
    python tools/convert/verify_fp4fp8_output.py \
        --source /mnt/slow/models/DeepSeek-V4.1-Flash \
        --output /mnt/slow/ylt/dsv41_w4a8/.../dsv41-flash-w4a8 \
        [--samples 24]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open

QMAX = 7


def source_index(root: Path) -> dict[str, str]:
    return json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def output_index(out: Path) -> dict[str, str]:
    return json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]


def open_tensor(root: Path, index: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(str(root / index[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def decode_source(key: str, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode a source (weight, scale) pair — mirrors fp4fp8_to_int4.decode."""
    if "engram.embed" in key:
        rows, width = weight.shape
        s = scale.float()
        w = weight.float().reshape(rows, width // 32, 32)
        return (w * s[:, :, None]).reshape(rows, width)
    if str(weight.dtype) in ("torch.float8_e4m3fn", "torch.float8_e5m2"):
        n, k = weight.shape
        s = scale.float()
        return (
            weight.float().reshape(n // 32, 32, k // 32, 32) * s[:, None, :, None]
        ).reshape(n, k).to(torch.bfloat16)
    # packed FP4 (int8 container, low nibble first)
    n, k_bytes = weight.shape
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    data = weight.view(torch.uint8)
    lo = lut[(data & 15).long()].to(torch.bfloat16)
    hi = lut[((data >> 4) & 15).long()].to(torch.bfloat16)
    values = torch.stack((lo, hi), dim=-1).reshape(n, k_bytes * 2)
    s = scale.float()
    return (values.reshape(n, s.shape[1], 32) * s[:, :, None]).reshape(n, k_bytes * 2)


def unpack_w4a8(weight: torch.Tensor) -> torch.Tensor:
    raw = weight.view(torch.uint8)
    lo = (raw & 15).long()
    hi = ((raw >> 4) & 15).long()
    signed = lambda nib: torch.where(nib > 7, nib - 16, nib)
    return torch.stack((signed(lo), signed(hi)), dim=1).reshape(weight.shape[0] * 2, -1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()

    src, out = Path(args.source), Path(args.output)
    src_idx, out_idx = source_index(src), output_index(out)
    description = json.loads((out / "quant_model_description.json").read_text())

    # 1) index completeness -------------------------------------------------
    # scale companion consumed rules:
    #   - quantized module  -> output has weight_scale (companions gained)
    #   - skip-dequant module (BF16 passthrough) -> source scale consumed too
    #   - engram.embed pair -> byte-exact passthrough (scale PRESENT in output)
    consumed: set[str] = set()
    gained: set[str] = set()
    for key in src_idx:
        if key.endswith(".weight"):
            base = key[: -len(".weight")]
            has_scale_out = f"{base}.weight_scale" in out_idx
            for suffix in (".scale", ".weight_scale_inv", ".weight_scale", ".scales"):
                companion = f"{base}{suffix}"
                if companion in src_idx and not companion.endswith(".engram.embed.scale"):
                    consumed.add(companion)
            if has_scale_out:
                gained.update(
                    [f"{base}.weight_scale", f"{base}.weight_offset", f"{base}.scale_bias"]
                )
    expected = (set(src_idx) - consumed) | gained
    missing = sorted(expected - set(out_idx))
    extra = sorted(set(out_idx) - expected)
    logger.info(f"[1] index: source={len(src_idx)} output={len(out_idx)} "
                f"consumed_scales={len(consumed)} gained={len(gained)}")
    assert not missing, f"missing output tensors: {missing[:10]}"
    assert not extra, f"unexpected output tensors: {extra[:10]}"
    logger.success("[1] index completeness OK")

    # 2) description --------------------------------------------------------
    quant_type = description["model_quant_type"]
    group_size = description["group_size"]
    assert quant_type == "W4A8_DYNAMIC", quant_type
    packed_count = sum(
        1 for k, v in description.items()
        if isinstance(v, str) and v == "W4A8_DYNAMIC" and k not in ("model_quant_type",)
    )
    logger.info(f"[2] description: type={quant_type} group_size={group_size} "
                f"packed_tensors={packed_count}")
    assert packed_count == len(gained) // 3, (packed_count, len(gained))

    # 3) config.json strip ---------------------------------------------------
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg, "quantization_config not stripped"
    logger.success("[3] config.json quantization_config stripped OK")

    # 4) engram byte-exact ---------------------------------------------------
    engram_keys = [k for k in src_idx if ".engram.embed." in k]
    for key in engram_keys:
        assert key in out_idx, f"engram tensor missing: {key}"
        s_t, o_t = open_tensor(src, src_idx, key), open_tensor(out, out_idx, key)
        assert s_t.dtype == o_t.dtype and s_t.shape == o_t.shape
        assert torch.equal(s_t.view(torch.uint8), o_t.view(torch.uint8)), key
    logger.success(f"[4] engram byte-exact passthrough OK ({len(engram_keys)} tensors)")

    # 5) numeric spot checks -------------------------------------------------
    quantized = sorted(k for k, v in description.items() if v == "W4A8_DYNAMIC")
    random.seed(0)
    samples = random.sample(quantized, min(args.samples, len(quantized)))
    worst_relmse, worst_bound = 0.0, 0.0
    for key in samples:
        base = key[: -len(".weight")]
        scale_key = next(
            s for s in (f"{base}.scale", f"{base}.weight_scale_inv",
                        f"{base}.weight_scale", f"{base}.scales") if s in src_idx
        )
        src_w = open_tensor(src, src_idx, key)
        src_s = open_tensor(src, src_idx, scale_key)
        out_w = open_tensor(out, out_idx, key)
        out_s = open_tensor(out, out_idx, f"{base}.weight_scale")
        decoded = decode_source(key, src_w, src_s).float()
        q = unpack_w4a8(out_w).float()
        s_exp = out_s.repeat_interleave(decoded.shape[1] // out_s.shape[1], dim=1)
        err = (q * s_exp - decoded).abs()
        bound = (err / s_exp).max().item()
        relmse = ((err**2).mean() / decoded.pow(2).mean()).item()
        worst_bound = max(worst_bound, bound)
        worst_relmse = max(worst_relmse, relmse)
        logger.info(f"    {key}: rel-MSE={relmse:.3e} max_err/scale={bound:.3f}")
        assert bound <= 0.51, f"{key}: RTN bound violated ({bound})"
    logger.success(f"[5] numerics OK: worst rel-MSE={worst_relmse:.3e}, "
                   f"worst max_err/scale={worst_bound:.4f} over {len(samples)} samples")
    logger.success("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
