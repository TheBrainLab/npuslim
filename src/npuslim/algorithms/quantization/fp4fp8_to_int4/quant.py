# src/npuslim/algorithms/quantization/fp4fp8_to_int4/quant.py
"""Data-free INT4 weight requantization (RTN) for FP4/FP8 -> W4A8 conversion.

Convention (matches ``msmodelslim/core/dtype_ops/int4_ops.py`` symmetric path
and npuslim ``INT8Dynamic.quantize_weight_int``):

- per-group (``group_size > 0``) or per-channel (``group_size == 0``) along the
  input dim;
- ``scale = max(amax / qmax, eps)`` with ``qmax = 7`` (INT4 symmetric);
- ``q = round(w / scale)`` clamped to ``[-8, 7]`` (two's-complement signed);
- dequantization: ``w ~= q * scale``.

Pure weight math — no calibration, no forward passes, CPU-friendly.
"""

from __future__ import annotations

from typing import Tuple

import torch

__all__ = ["INT4_QMIN", "INT4_QMAX", "quantize_int4_group"]

#: Signed INT4 representable range (OCP / Ascend W4A8 two's-complement nibbles).
INT4_QMIN = -8
INT4_QMAX = 7

#: Guard against all-zero groups (division by zero); same value msmodelslim
#: uses (torch.finfo(torch.float32).eps).
_SCALE_EPS = float(torch.finfo(torch.float32).eps)


def quantize_int4_group(
    weight: torch.Tensor,
    group_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT4 RTN quantization along the input dim.

    Args:
        weight: 2D floating ``[out, in]`` (usually the BF16 decode of an
            FP8-block or packed-FP4 source weight).
        group_size: elements per group along ``in``; ``0`` or ``-1`` selects
            per-channel (one scale per output row).

    Returns:
        ``(q_int8, scales)`` — signed two's-complement ``int8`` ``[out, in]``
        with values in ``[-8, 7]``, and ``float32`` scales
        ``[out, ceil(in/group_size)]`` (``[out, 1]`` for per-channel).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got ndim={weight.ndim}")
    w = weight.detach().float()
    out, k = w.shape

    if group_size is None or group_size <= 0:
        amax = w.abs().amax(dim=1, keepdim=True)  # [out, 1]
        scales = (amax / float(INT4_QMAX)).clamp_min(_SCALE_EPS)
        q = torch.round(w / scales).clamp(INT4_QMIN, INT4_QMAX).to(torch.int8)
        return q, scales.contiguous()

    if k % group_size:
        raise ValueError(
            f"in_features={k} is not divisible by group_size={group_size}; "
            "Ascend W4A8 group quantization requires exact division."
        )
    wg = w.reshape(out, k // group_size, group_size)
    amax = wg.abs().amax(dim=-1)  # [out, G]
    scales = (amax / float(INT4_QMAX)).clamp_min(_SCALE_EPS)
    qg = torch.round(wg / scales[:, :, None]).clamp(INT4_QMIN, INT4_QMAX)
    return qg.reshape(out, k).to(torch.int8), scales.contiguous()
