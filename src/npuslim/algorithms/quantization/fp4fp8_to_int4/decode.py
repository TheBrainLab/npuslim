# src/npuslim/algorithms/quantization/fp4fp8_to_int4/decode.py
"""Decode FP8-block / FP4-nibble / E8M0 quantized checkpoint tensors to BF16.

Source format (DeepSeek-V4.1-Flash ``quantization_config``):
``{quant_method: fp8, activation_scheme: dynamic, weight_block_size: [32, 32],
scale_fmt: ue8m0, expert_dtype: fp4}``

- Dense / shared-expert linears: ``F8_E4M3`` weight (2D ``[out, in]``) +
  ``F8_E8M0`` block scale ``[out//32, in//32]`` — one power-of-two scale per
  32x32 block.
- Routed experts: int8-container **packed FP4** (two E2M1 nibbles per byte,
  low nibble first) + ``F8_E8M0`` scale ``[out, in//32]`` — one scale per
  32-element group along the input dim.  FP4 decode returns **float32** (the
  E2M1 LUT values are exact and the group scale is applied at full precision,
  matching the msmodelslim golden decode).
- Engram tables: ``F8_E4M3`` ``[rows, width]`` + ``F8_E8M0`` scale
  ``[rows, width//32]`` — groups along the *last* dim of every row.
- ``F8_E8M0`` (ue8m0) stores powers of two only: byte value B encodes 2^(B-127).

Decode math cross-checked bit-exactly against:

- ``msmodelslim/model/deepseek_v4_1_flash/checkpoint.py::decode_tensor``
  (MindStudio reference), and
- the official ``inference/convert.py::cast_e2m1fn_to_e4m3fn`` shipped with the
  checkpoint (FP4 nibble layout / E2M1 value table).

Deliberately CPU-first: torch CPU fully supports the FP8/E8M0 storage dtypes,
and FP8 -> FP32 casts are the reliable path there (NPU casts of FP8 are not).
"""

from __future__ import annotations

from typing import Tuple

import torch

__all__ = [
    "FP4_LUT_VALUES",
    "decode_fp8_block",
    "decode_fp4_packed",
    "decode_engram_embed",
    "decode_weight_pair",
    "to_float_scale",
]

#: E2M1 (FP4) value table indexed by nibble code.  Bit 3 is the sign bit, so
#: codes 8..15 mirror codes 0..7 negated (code 8 is negative zero).
FP4_LUT_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

#: Sub-tensor-name fragments that identify Engram embedding tables (per-row
#: groups along the last dim) instead of the usual 32x32 block layout.
_ENGRAM_EMBED_FRAGMENT = "engram.embed"


def to_float_scale(scale: torch.Tensor) -> torch.Tensor:
    """Return the scale as float32, validating finiteness.

    Accepts ``float8_e8m0fnu`` (ue8m0) storage, raw ``uint8`` E8M0 bytes, or an
    already-floating scale.  ``E8M0`` byte ``0xFF`` converts to +inf
    (2^128 overflow) and is rejected rather than silently poisoning weights.
    """
    s = scale.float()
    if not bool(torch.isfinite(s).all()):
        raise ValueError(
            "Scale tensor contains non-finite values "
            "(E8M0 byte 0xFF overflows to inf); refusing to decode."
        )
    return s


def decode_fp8_block(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: Tuple[int, int] = (32, 32),
) -> torch.Tensor:
    """Decode an E4M3 weight with a 2D block scale to BF16.

    ``w_bf16[i, j] = e4m3[i, j] * scale[i // bs0, j // bs1]``
    """
    if weight.ndim != 2:
        raise ValueError(f"FP8 block weight must be 2D, got ndim={weight.ndim}")
    n, k = weight.shape
    bs0, bs1 = block_size
    if n % bs0 or k % bs1:
        raise ValueError(
            f"FP8 block decode requires weight shape divisible by block size: "
            f"weight={tuple(weight.shape)}, block={block_size}"
        )
    s = to_float_scale(scale)
    if tuple(s.shape) != (n // bs0, k // bs1):
        raise ValueError(
            f"FP8 block scale shape {tuple(s.shape)} does not match weight "
            f"{tuple(weight.shape)} with block size {block_size}"
        )
    w = weight.float().reshape(n // bs0, bs0, k // bs1, bs1)
    return (w * s[:, None, :, None]).reshape(n, k).to(torch.bfloat16)


def decode_fp4_packed(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode int8-container packed FP4 (two E2M1 nibbles/byte) to float32.

    Byte layout: low nibble = element 2t, high nibble = element 2t+1 along the
    input dim.  Scale is one E8M0 value per 32-element group along the input
    dim: ``[out, in//32]``.  Returns float32 (scale applied at full precision;
    E2M1 values themselves are exact).
    """
    if weight.ndim != 2:
        raise ValueError(f"FP4 packed weight must be 2D, got ndim={weight.ndim}")
    n, k_bytes = weight.shape
    k = k_bytes * 2
    s = to_float_scale(scale)
    if tuple(s.shape) != (n, k // 32):
        raise ValueError(
            f"FP4 scale shape {tuple(s.shape)} does not match packed weight "
            f"{tuple(weight.shape)} (expected [out, in//32])"
        )
    data = weight if weight.dtype == torch.uint8 else weight.view(torch.uint8)
    lut = torch.tensor(FP4_LUT_VALUES, dtype=torch.bfloat16, device=data.device)
    lo = lut[(data & 0x0F).long()]
    hi = lut[(data >> 4).long()]
    values = torch.stack((lo, hi), dim=-1).reshape(n, k)
    # fp32 multiply (scale applied at full precision); matches the msmodelslim
    # golden decode bit-exactly, which also returns fp32 for FP4 tensors.
    return (values.reshape(n, k // 32, 32) * s[:, :, None]).reshape(n, k)


def decode_engram_embed(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode an Engram table row-block to BF16 (groups along the last dim).

    Storage is MXFP8: E4M3 ``[rows, width]`` against an E8M0 scale
    ``[rows, width//32]`` (one scale per 32 elements of every row).
    """
    if weight.ndim != 2:
        raise ValueError(f"Engram weight must be 2D, got ndim={weight.ndim}")
    rows, width = weight.shape
    s = to_float_scale(scale)
    if tuple(s.shape) != (rows, width // 32):
        raise ValueError(
            f"Engram scale shape {tuple(s.shape)} does not match weight "
            f"{tuple(weight.shape)} (expected [rows, width//32])"
        )
    w = weight.float().reshape(rows, width // 32, 32)
    return (w * s[:, :, None]).reshape(rows, width).to(torch.bfloat16)


def _is_fp8(weight: torch.Tensor) -> bool:
    return weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


def _is_packed_fp4(weight: torch.Tensor) -> bool:
    return weight.dtype in (torch.int8, torch.uint8)


def decode_weight_pair(key: str, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dispatch one (weight, scale) checkpoint pair to BF16 by name/dtype.

    ``key`` is the tensor name (full or layer-relative).  Quantized dtypes are
    checked first — FP8 storage dtypes report ``is_floating_point == True`` and
    must not hit the floating passthrough branch.
    """
    if _is_fp8(weight):
        if _ENGRAM_EMBED_FRAGMENT in key:
            return decode_engram_embed(weight, scale)
        return decode_fp8_block(weight, scale)
    if _is_packed_fp4(weight):
        return decode_fp4_packed(weight, scale)
    if weight.dtype.is_floating_point:
        if weight.dtype in (torch.bfloat16, torch.float16):
            return weight
        return weight.to(torch.bfloat16)
    raise ValueError(
        f"Unsupported quantized weight dtype {weight.dtype} for tensor '{key}'"
    )
