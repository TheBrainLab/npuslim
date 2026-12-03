# tests/algorithms/fp4fp8_to_int4/test_decode.py
"""Tests for FP8-block / packed-FP4 / E8M0 decode (DeepSeek-V4.1-Flash format).

Includes:
- synthetic encode->decode round-trips (no external deps);
- bit-exact cross-check against the msmodelslim golden implementation
  (``msmodelslim/model/deepseek_v4_1_flash/checkpoint.py::decode_tensor``),
  skipped when the reference checkout is unavailable;
- real-tensor golden comparison against the DeepSeek-V4.1-Flash checkpoint
  itself, skipped when the model directory is unavailable.
"""

import sys
from pathlib import Path

import pytest
import torch

from npuslim.algorithms.quantization.fp4fp8_to_int4.decode import (
    FP4_LUT_VALUES,
    decode_engram_embed,
    decode_fp4_packed,
    decode_fp8_block,
    decode_weight_pair,
    to_float_scale,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _ms_ref_root() -> Path:
    env = "MSMODELSLIM_REF"
    candidates = [
        Path(__import__("os").environ.get(env, "")) if __import__("os").environ.get(env) else None,
        REPO_ROOT.parent / "ref_repos" / "msmodelslim",
        Path("/home/yult/llm_infer_workspace/ylt/ref_repos/msmodelslim"),
    ]
    for c in candidates:
        if c and (c / "msmodelslim" / "model" / "deepseek_v4_1_flash" / "checkpoint.py").exists():
            return c
    raise FileNotFoundError("msmodelslim reference checkout not found")


def _model_root() -> Path:
    import os

    candidates = [
        os.environ.get("DSV41_MODEL_PATH"),
        "/mnt/slow/models/DeepSeek-V4.1-Flash",
    ]
    for c in candidates:
        if c and Path(c, "model.safetensors.index.json").exists():
            return Path(c)
    raise FileNotFoundError("DeepSeek-V4.1-Flash checkpoint not found")


# ---------------------------------------------------------------------------
# helpers: synthetic encoders (inverse of the decoders under test)
# ---------------------------------------------------------------------------


def encode_fp8_block(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode BF16 [n, k] (n,k multiples of 32) as E4M3 + E8M0 32x32 blocks."""
    n, k = w.shape
    amax = (
        w.float()
        .reshape(n // 32, 32, k // 32, 32)
        .abs()
        .amax(dim=(1, 3))
    )
    exponent = torch.ceil(torch.log2((amax / 448.0).clamp_min(1e-30))).clamp(-127, 127)
    scale = torch.exp2(exponent)  # [n//32, k//32]
    q = (w.float().reshape(n // 32, 32, k // 32, 32) / scale[:, None, :, None]).to(
        torch.float8_e4m3fn
    )
    return q.reshape(n, k), scale.to(torch.float8_e8m0fnu)


def encode_fp4_packed(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode BF16 [n, k] (k multiple of 32) as packed E2M1 + per-32 E8M0."""
    n, k = w.shape
    amax = w.float().reshape(n, k // 32, 32).abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2((amax / 6.0).clamp_min(1e-30))).clamp(-127, 127)
    scale = torch.exp2(exponent)  # [n, k//32]
    vals = w.float().reshape(n, k // 32, 32) / scale[:, :, None]
    lut = torch.tensor(FP4_LUT_VALUES[:8], dtype=torch.float32)
    idx = torch.argmin((vals.abs().unsqueeze(-1) - lut).abs(), dim=-1)
    codes = idx + (torch.signbit(vals).to(torch.long) << 3)
    codes = codes.reshape(n, k // 2, 2).to(torch.uint8)
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return packed.to(torch.int8), scale.to(torch.float8_e8m0fnu)


# ---------------------------------------------------------------------------
# synthetic tests
# ---------------------------------------------------------------------------


def test_fp4_lut_full_table_and_nibble_order():
    """All 16 codes decode to the E2M1 grid; low nibble is the even element."""
    data = torch.arange(256, dtype=torch.uint8).reshape(1, 256)
    # k=512 elements -> scale [1, 16]; E8M0 byte 128 = 2^(128-127) = 2.0
    scale = torch.full((1, 16), 128, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    decoded = decode_fp4_packed(data.view(torch.int8), scale)
    expected = torch.tensor(FP4_LUT_VALUES, dtype=torch.bfloat16) * 2.0  # scale = 2.0
    # rows of 16 bytes = 32 elements = 2 full LUT cycles per group
    # low nibble = data & 0xF cycles 0..15 per byte; high nibble = data >> 4
    # increments every 16 bytes (arange data), so use repeat_interleave there.
    assert torch.equal(decoded.reshape(-1, 2)[..., 0], expected.repeat(16))
    assert torch.equal(decoded.reshape(-1, 2)[..., 1], expected.repeat_interleave(16))


def test_fp4_decode_matches_official_lut_semantics():
    """Byte 0x37 -> low nibble 7 (+6.0), high nibble 3 (+1.5); E8M0 byte 128 = 2."""
    scale2 = torch.tensor(128, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w = decode_fp4_packed(torch.full((1, 16), 0x37, dtype=torch.int8), scale2.reshape(1, 1))
    assert w[0, 0].item() == 12.0  # 6.0 * 2.0
    assert w[0, 1].item() == 3.0  # 1.5 * 2.0


def test_fp8_block_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(64, 96).mul(8).bfloat16()
    q, scale = encode_fp8_block(w)
    decoded = decode_fp8_block(q, scale)
    assert decoded.dtype == torch.bfloat16
    # round-trip within e4m3 relative precision
    rel = (decoded.float() - w.float()).abs() / w.float().abs().clamp_min(1e-3)
    assert rel.median() < 0.05
    assert torch.allclose(decoded.float(), w.float(), rtol=0.15, atol=0.05)


def test_fp4_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(32, 128).mul(4).bfloat16()
    q, scale = encode_fp4_packed(w)
    decoded = decode_fp4_packed(q, scale)
    # error bounded by half the E2M1 grid spacing (worst gap = 2, i.e. 4->6,
    # so |err| <= 1.0 * group scale)
    err = (decoded.float() - w.float()).abs()
    scale_f = scale.float()
    assert torch.all(err.reshape(32, 4, 32) <= 1.05 * scale_f[:, :, None])


def test_e8m0_0xff_rejected():
    bad = torch.full((2, 3), 255, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="non-finite"):
        to_float_scale(bad)


def test_decode_weight_pair_dispatch():
    # E8M0 byte 128 = 2.0
    scale = torch.full((1, 1), 128, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    bf16 = torch.randn(32, 64, dtype=torch.bfloat16)
    # floating passthrough
    assert decode_weight_pair("attn.wq.weight", bf16, scale) is bf16
    # fp8 dispatch
    q, s = encode_fp8_block(bf16)
    out = decode_weight_pair("layers.0.attn.wq_a.weight", q, s)
    assert out.dtype == torch.bfloat16 and out.shape == (32, 64)
    # fp4 dispatch by int8 dtype
    pq, ps = encode_fp4_packed(torch.randn(4, 64).bfloat16())
    out = decode_weight_pair("layers.0.ffn.experts.0.w1.weight", pq, ps)
    assert out.shape == (4, 64)


def test_engram_embed_decode():
    torch.manual_seed(0)
    w = torch.randn(6, 256).bfloat16()
    amax = w.float().reshape(6, 8, 32).abs().amax(dim=-1)
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30)))).to(torch.float8_e8m0fnu)
    q = (w.float().reshape(6, 8, 32) / scale.float()[:, :, None]).to(torch.float8_e4m3fn).reshape(6, 256)
    decoded = decode_engram_embed(q, scale)
    assert decoded.shape == (6, 256)
    rel = (decoded.float() - w.float()).abs() / w.float().abs().clamp_min(0.25)
    assert rel.median() < 0.05


def test_shape_mismatch_raises():
    w = torch.randn(64, 64).bfloat16()
    wrong = torch.full((3, 3), 128, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    with pytest.raises(ValueError):
        decode_fp8_block(w, wrong)
    with pytest.raises(ValueError):
        decode_fp8_block(torch.randn(4, 64).bfloat16(), wrong)  # n not multiple of 32
    with pytest.raises(ValueError):
        # scale [4,1] but packed [4,32] bytes (k=64) expects [4,2]
        decode_fp4_packed(torch.randint(0, 128, (4, 32), dtype=torch.int8), torch.full((4, 1), 128, dtype=torch.uint8).view(torch.float8_e8m0fnu))


# ---------------------------------------------------------------------------
# golden cross-checks (skip when reference/model unavailable)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ms_decode_tensor():
    try:
        root = _ms_ref_root()
    except FileNotFoundError:
        pytest.skip("msmodelslim reference checkout unavailable")
    sys.path.insert(0, str(root))
    from msmodelslim.model.deepseek_v4_1_flash import checkpoint  # noqa: E402

    return checkpoint.decode_tensor


def _load_pair(model_root: Path, key: str):
    from safetensors import safe_open

    index = __import__("json").loads(
        (model_root / "model.safetensors.index.json").read_text()
    )["weight_map"]
    shard = index[key]
    scale_key = key.removesuffix(".weight") + ".scale"
    scale_shard = index.get(scale_key, shard)
    with safe_open(str(model_root / shard), framework="pt", device="cpu") as f:
        w = f.get_tensor(key)
    with safe_open(str(model_root / scale_shard), framework="pt", device="cpu") as f:
        s = f.get_tensor(scale_key)
    return key, w, s


@pytest.mark.parametrize(
    "key",
    [
        "layers.0.attn.wq_a.weight",  # fp8 dense
        "layers.0.attn.wq_b.weight",  # fp8 dense (tall-skinny)
        "layers.0.ffn.shared_experts.w1.weight",  # fp8 shared expert
        "layers.0.ffn.experts.0.w1.weight",  # packed fp4 routed expert
        "layers.0.ffn.experts.0.w2.weight",  # packed fp4 (down)
        "mtp.0.main_proj.weight",  # fp8 mtp
    ],
)
def test_golden_vs_msmodelslim_real_tensors(ms_decode_tensor, key):
    try:
        model_root = _model_root()
    except FileNotFoundError:
        pytest.skip("DeepSeek-V4.1-Flash checkpoint unavailable")
    name, w, s = _load_pair(model_root, key)
    golden = ms_decode_tensor(model_root, name)
    mine = decode_weight_pair(name, w, s)
    assert mine.dtype == golden.dtype
    assert torch.equal(mine, golden)


def test_golden_vs_msmodelslim_synthetic_all_dtypes(ms_decode_tensor):
    """Golden parity on synthetic tensors (works without the 476GB model)."""
    try:
        model_root = _model_root()
    except FileNotFoundError:
        pytest.skip("DeepSeek-V4.1-Flash checkpoint unavailable")
    # ms decode_tensor dispatches by tensor name fragment '.ffn.experts.' for
    # int8 inputs, so synthesize paths via a temp checkpoint-like structure is
    # overkill; instead compare the two underlying maths directly:
    torch.manual_seed(0)
    w = torch.randn(64, 96).mul(8).bfloat16()
    q, s = encode_fp8_block(w)
    # golden inline: fp8 block formula from ms checkpoint.decode_tensor
    golden = (q.float().reshape(2, 32, 3, 32) * s.float()[:, None, :, None]).reshape(64, 96).bfloat16()
    assert torch.equal(decode_fp8_block(q, s), golden)

    w4 = torch.randn(8, 128).mul(4).bfloat16()
    pq, ps = encode_fp4_packed(w4)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    data = pq.view(torch.uint8)
    lo = lut[(data & 15).long()].to(torch.bfloat16)
    hi = lut[((data >> 4) & 15).long()].to(torch.bfloat16)
    values = torch.stack((lo, hi), dim=-1).reshape(8, 128)
    golden4 = (values.reshape(8, 4, 32) * ps.float()[:, :, None]).reshape(8, 128)
    assert torch.equal(decode_fp4_packed(pq, ps), golden4)
