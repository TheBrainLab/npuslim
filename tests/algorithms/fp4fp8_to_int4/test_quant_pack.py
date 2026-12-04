# tests/algorithms/fp4fp8_to_int4/test_quant_pack.py
"""Tests for data-free INT4 requantization and Ascend W4A8 packing.

Parity targets:
- bit-exact vs ``GPTQQuantLinear._pack_ascend`` for identical (q, s) inputs
  (both GLM-5.x and the msmodelslim layout — packed complement nibbles,
  row-pair along the output dim, ``scale_bias = 8 * sum(q*s)``);
- bit-exact vs msmodelslim ``w4a8_pack_int4`` (skipped when the reference
  checkout is unavailable).
"""

import sys
from pathlib import Path

import pytest
import torch

from npuslim.algorithms.quantization.fp4fp8_to_int4.pack import (
    ROW_PARALLEL_TOKENS,
    pack_w4a8_ascend,
)
from npuslim.algorithms.quantization.fp4fp8_to_int4.quant import quantize_int4_group

REPO_ROOT = Path(__file__).resolve().parents[3]


def _ms_ref_root() -> Path:
    import os

    env = os.environ.get("MSMODELSLIM_REF")
    candidates = [Path(env) if env else None, REPO_ROOT.parent / "ref_repos" / "msmodelslim"]
    for c in candidates:
        if c and (c / "msmodelslim").exists():
            return c
    raise FileNotFoundError("msmodelslim reference checkout not found")


# ---------------------------------------------------------------------------
# quantization convention
# ---------------------------------------------------------------------------


def test_quantize_int4_group_convention_amax_over_7():
    """scale = amax/7, q = round(w/scale) in [-8, 7], dequant = q*scale."""
    w = torch.tensor([[3.5, -3.5, 1.0, -0.25, 0.0, 2.0, -1.5, 0.5]])
    q, s = quantize_int4_group(w, group_size=8)
    assert s.dtype == torch.float32 and tuple(s.shape) == (1, 1)
    assert torch.isclose(s[0, 0], torch.tensor(0.5))  # amax=3.5 -> 3.5/7
    assert q.max() <= 7 and q.min() >= -8
    # amax maps to q=7 exactly
    deq = q.float() * s
    assert torch.allclose(deq[0, 0], torch.tensor(3.5))
    assert torch.allclose(deq[0, 1], torch.tensor(-3.5))


def test_quantize_int4_group_shapes_and_per_group():
    torch.manual_seed(0)
    w = torch.randn(16, 64).bfloat16()
    q, s = quantize_int4_group(w, group_size=32)
    assert q.dtype == torch.int8 and tuple(q.shape) == (16, 64)
    assert tuple(s.shape) == (16, 2)
    assert q.abs().max() <= 7 and q.min() >= -8
    deq = q.float() * s.repeat_interleave(32, dim=1)
    # RTN guarantee: |w - q*s| <= 0.5 * scale
    err = (deq - w.float()).abs()
    assert torch.all(err <= 0.51 * s.repeat_interleave(32, dim=1))


def test_quantize_per_channel():
    w = torch.randn(8, 128).bfloat16()
    q, s = quantize_int4_group(w, group_size=0)
    assert tuple(s.shape) == (8, 1)
    amax = w.float().abs().amax(dim=1, keepdim=True) / 7.0
    assert torch.allclose(s, amax)


def test_quantize_all_zero_group_guard():
    w = torch.zeros(2, 64)
    q, s = quantize_int4_group(w, group_size=32)
    assert torch.all(q == 0)
    assert torch.all(s > 0)  # eps guard, no division by zero


def test_quantize_non_divisible_raises():
    with pytest.raises(ValueError, match="divisible"):
        quantize_int4_group(torch.randn(4, 10), group_size=32)


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------


def test_pack_nibble_layout_and_shapes():
    # q rows: row0=1, row1=2, row2=-1, row3=7
    q = torch.tensor([[1, 1, 1, 1], [2, 2, 2, 2], [-1, -1, -1, -1], [7, 7, 7, 7]], dtype=torch.int8)
    s = torch.ones(4, 1, dtype=torch.float32)
    out = pack_w4a8_ascend(q, s, module_name="layers.0.ffn.gate_proj")
    assert out["weight"].dtype == torch.int8
    assert tuple(out["weight"].shape) == (2, 4)
    # byte(0,j) = q[0,j] low | q[1,j]<<4 = 1 | 2<<4 = 0x21
    assert out["weight"][0].tolist() == [0x21] * 4
    # byte(1,j) = (-1 & 0xF)=15 low | 7<<4 = 0x7F
    assert out["weight"][1].tolist() == [0x7F] * 4
    assert torch.all(out["weight_offset"] == 0)
    # col-parallel scale_bias [out,1] = 8 * sum(q*s)
    assert tuple(out["scale_bias"].shape) == (4, 1)
    assert torch.allclose(out["scale_bias"].flatten(), 8.0 * q.float().sum(1))


def test_pack_scale_bias_row_parallel():
    torch.manual_seed(0)
    w = torch.randn(8, 128)
    q, s = quantize_int4_group(w, group_size=32)
    out = pack_w4a8_ascend(q, s, module_name="layers.0.ffn.experts.3.w2")
    assert tuple(out["scale_bias"].shape) == (8, 16)
    # [out,16] chunks: equal to 8 * per-chunk sums
    expanded = s.repeat_interleave(32, dim=1)
    ref = 8.0 * (q.float() * expanded).reshape(8, 16, 8).sum(-1)
    assert torch.allclose(out["scale_bias"], ref)


def test_pack_row_parallel_tokens():
    for name in ("layers.3.mlp.down_proj", "layers.3.self_attn.o_proj",
                 "layers.3.ffn.experts.3.w2", "layers.3.attn.wo_b"):
        w = torch.randn(4, 64)
        q, s = quantize_int4_group(w, group_size=32)
        out = pack_w4a8_ascend(q, s, module_name=name)
        assert tuple(out["scale_bias"].shape) == (4, 16), name
    for name in ("layers.3.ffn.experts.3.w1", "layers.3.attn.wq_b", "layers.3.ffn.shared_experts.w3"):
        w = torch.randn(4, 64)
        q, s = quantize_int4_group(w, group_size=32)
        out = pack_w4a8_ascend(q, s, module_name=name)
        assert tuple(out["scale_bias"].shape) == (4, 1), name


def test_pack_odd_rows_raises():
    with pytest.raises(ValueError, match="even"):
        pack_w4a8_ascend(torch.zeros(3, 8, dtype=torch.int8), torch.ones(3, 1))


def test_pack_roundtrip_vs_quantize():
    """dequant(packed q, scale) matches the source weight within RTN bound."""
    torch.manual_seed(1)
    w = torch.randn(32, 128).bfloat16()
    q, s = quantize_int4_group(w, group_size=32)
    out = pack_w4a8_ascend(q, s, module_name="w1")
    # unpack complement nibbles
    packed = out["weight"].view(torch.uint8)
    lo = (packed & 0x0F).to(torch.int8).view(torch.int8)
    lo = torch.where(lo > 7, lo - 16, lo)  # nibble -> signed
    hi = ((packed >> 4) & 0x0F).to(torch.int8)
    hi = torch.where(hi > 7, hi - 16, hi)
    deq = torch.stack((lo, hi), dim=1).reshape(32, 128).float() * s.repeat_interleave(32, 1)
    # RTN guarantee: |w - q*s| <= 0.5 * scale
    err = (deq - w.float()).abs()
    assert torch.all(err <= 0.51 * s.repeat_interleave(32, 1))
    # dequant equals q*scale exactly (kernel contract)
    assert torch.allclose(deq, q.float() * s.repeat_interleave(32, 1))


# ---------------------------------------------------------------------------
# cross-implementation parity
# ---------------------------------------------------------------------------


def test_parity_vs_gptq_pack_ascend():
    """Bit-exact vs npuslim GPTQQuantLinear._pack_ascend for identical inputs.

    The quantized codes are generated with GPTQ's own formula
    (``round((w + zeros*s)/s) - 8``) so the comparison isolates the *packing
    layout* (nibble order, scale/scale_bias tensors).  Note fp32 evaluation
    order ((w+8s)/s vs w/s) can differ by 1 LSB at exact half-way ties; using
    GPTQ's formula removes that ambiguity.
    """
    from types import SimpleNamespace

    from npuslim.algorithms.quantization.gptq.gptq_algo import GPTQQuantLinear

    torch.manual_seed(0)
    out_f, in_f, group = 8, 64, 32
    w = torch.randn(out_f, in_f).bfloat16()
    # GPTQ convention: scale = 2*amax/15 (unsigned full range), zeros = 8
    amax = (
        w.float().reshape(out_f, in_f // group, group).abs().amax(dim=-1)
    )
    s = (2.0 * amax / 15.0).float()
    zeros = torch.full_like(s, 8.0)
    s_expanded = s.repeat_interleave(group, dim=1)
    q_gptq_style = (
        torch.round((w.float() + zeros.repeat_interleave(group, dim=1) * s_expanded) / s_expanded) - 8
    ).clamp(-8, 7).to(torch.int8)

    ql = GPTQQuantLinear(
        bits=4, group_size=group, infeatures=in_f, outfeatures=out_f,
        bias=False, weight_dtype=torch.bfloat16, backend="npu", act_bits=8,
    )
    ql._pack_ascend(
        SimpleNamespace(weight=w, bias=None), scales=s, zeros=zeros,
        g_idx=(torch.arange(in_f) // group).to(torch.int32),
        module_name="layers.0.mlp.down_proj",
    )
    mine = pack_w4a8_ascend(q_gptq_style, s, module_name="layers.0.mlp.down_proj")
    assert torch.equal(mine["weight"], ql.weight)
    assert torch.equal(mine["weight_scale"], ql.weight_scale)
    assert torch.equal(mine["weight_offset"], ql.weight_offset)
    assert torch.equal(mine["scale_bias"], ql.scale_bias)


def test_parity_vs_msmodelslim_w4a8_pack_int4():
    try:
        root = _ms_ref_root()
    except FileNotFoundError:
        pytest.skip("msmodelslim reference checkout unavailable")
    sys.path.insert(0, str(root))
    from msmodelslim.core.quant_service.modelslim_v1.save.utils.pack import (  # noqa: E402
        w4a8_pack_int4,
    )

    torch.manual_seed(0)
    q = torch.randint(-8, 8, (16, 64), dtype=torch.int8)
    out = pack_w4a8_ascend(q, torch.ones(16, 2), module_name="w1")
    ref = w4a8_pack_int4(q)  # [N,K] input -> [N/2, K]
    assert torch.equal(out["weight"], ref)
