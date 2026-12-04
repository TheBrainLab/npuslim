# src/npuslim/algorithms/quantization/fp4fp8_to_int4/pack.py
"""Ascend W4A8 artifact packing for the FP4/FP8 -> INT4 conversion.

Produces the tensor layout consumed by vLLM-Ascend ``W4A8_DYNAMIC`` (the same
layout GLM-5.3 W4A8 deployments use, see
``npuslim/algorithms/quantization/gptq/gptq_algo.py::GPTQQuantLinear._pack_ascend``):

- ``weight``: ``int8 [out//2, in]`` — pairs of output rows share one byte,
  even row -> low nibble, odd row -> high nibble.  Nibbles are the signed
  two's-complement INT4 codes (``q & 0xF``), NOT unsigned-offset encoded.
- ``weight_scale``: ``float32 [out, num_groups]``.
- ``weight_offset``: ``float32`` zeros (placeholder; the W4A8 kernel ignores it).
- ``scale_bias``: ``float32`` complement-code assist matrix, added by the kernel
  on top of the packed-nibble accumulation: ``8 * sum(q * s)``.
  Column-parallel projections -> ``[out, 1]``; row-parallel (``down_proj``,
  ``o_proj``, and the DeepSeek-V4.1 naming ``w2`` / ``wo_b``) -> ``[out, 16]``
  (16 is a protocol constant, TP-independent).

Packing math is validated bit-exactly against ``_pack_ascend`` (same quant
input) and against msmodelslim ``w4a8_pack_int4`` in the test suite.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

__all__ = ["ROW_PARALLEL_TOKENS", "pack_w4a8_ascend"]

#: Module-name fragments that mark a row-parallel projection (its K dim is the
#: expert/hidden dim and its output is reduced across TP).  The DeepSeek-V4.1
#: checkpoint uses ``w2`` (FFN down) and ``wo_b`` (MLA output) for row-parallel
#: linears, alongside the generic GLM/HF names.
ROW_PARALLEL_TOKENS = ("down_proj", "o_proj", "w2", "wo_b")

#: Protocol constant for the row-parallel scale_bias width.
_SCALE_BIAS_GROUPS = 16


def _expand_scales(scales: torch.Tensor, in_features: int) -> torch.Tensor:
    """``[out, num_groups]`` -> ``[out, in]`` by group repeat (groups are
    contiguous along the input dim, i.e. ``g_idx = arange(in) // group_size``)."""
    num_groups = scales.shape[1]
    if num_groups == 1:
        return scales.expand(-1, in_features)
    repeat = in_features // num_groups
    return scales.repeat_interleave(repeat, dim=1)[:, :in_features]


def pack_w4a8_ascend(
    q_signed: torch.Tensor,
    scales: torch.Tensor,
    module_name: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Pack signed INT4 codes + scales into Ascend W4A8 tensors.

    Args:
        q_signed: ``int8 [out, in]`` with values in ``[-8, 7]`` (two's
            complement codes; see :func:`quantize_int4_group`).
        scales: ``float32 [out, num_groups]`` (``[out, 1]`` for per-channel).
        module_name: tensor/module name used to classify column- vs
            row-parallel for the ``scale_bias`` shape.

    Returns:
        Dict with ``weight`` / ``weight_scale`` / ``weight_offset`` /
        ``scale_bias``.
    """
    q = q_signed.to(torch.int8)
    if q.ndim != 2:
        raise ValueError(f"Expected 2D quantized weight, got ndim={q.ndim}")
    out, k = q.shape
    if out % 2:
        raise ValueError(
            f"W4A8 row-pair packing requires even out_features, got {out}"
        )
    if k % scales.shape[1]:
        raise ValueError(
            f"in_features={k} not divisible by scale groups={scales.shape[1]}"
        )

    q_unsigned = q.to(torch.uint8) & 0x0F
    packed = torch.zeros(out // 2, k, dtype=torch.uint8, device=q.device)
    packed |= q_unsigned[0::2]
    packed |= (q_unsigned[1::2] << 4).to(torch.uint8)

    weight_scale = scales.to(torch.float32)
    weight_offset = torch.zeros_like(weight_scale, dtype=torch.float32)

    q_scaled = q.float() * _expand_scales(weight_scale, k)
    is_row_parallel = module_name is not None and any(
        token in module_name for token in ROW_PARALLEL_TOKENS
    )
    if is_row_parallel:
        if k % _SCALE_BIAS_GROUPS:
            raise ValueError(
                f"Row-parallel scale_bias requires in_features divisible by "
                f"{_SCALE_BIAS_GROUPS}, got {k} (module '{module_name}')"
            )
        chunk = k // _SCALE_BIAS_GROUPS
        scale_bias = 8.0 * q_scaled.reshape(out, _SCALE_BIAS_GROUPS, chunk).sum(dim=-1)
    else:
        scale_bias = 8.0 * q_scaled.sum(dim=1, keepdim=True)

    return {
        "weight": packed.to(torch.int8).contiguous().cpu(),
        "weight_scale": weight_scale.contiguous().cpu(),
        "weight_offset": weight_offset.contiguous().cpu(),
        "scale_bias": scale_bias.contiguous().cpu(),
    }
