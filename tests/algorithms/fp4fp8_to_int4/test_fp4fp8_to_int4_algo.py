# tests/algorithms/fp4fp8_to_int4/test_fp4fp8_to_int4_algo.py
"""Tests for the FP4FP8ToInt4 conversion algorithm (chunk-level contract)."""

import pytest
import torch
from types import SimpleNamespace

from npuslim.algorithms.quantization.fp4fp8_to_int4.fp4fp8_to_int4_algo import (
    FP4FP8ToInt4Algorithm,
)
from npuslim.algorithms.quantization.fp4fp8_to_int4.quant import quantize_int4_group
from npuslim.core import AlgorithmRegistry
from npuslim.tasks.compressor.context import ChunkContext, LayerInfo


def _e8m0(value_exp: int) -> torch.Tensor:
    """E8M0 tensor of 2**value_exp from raw biased bytes."""
    return torch.full((1,), value_exp + 127, dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )


def _fp8_weight() -> tuple[torch.Tensor, torch.Tensor]:
    """A 32x64 E4M3 weight with 32x32 E8M0 block scales (scale exp = 1)."""
    torch.manual_seed(0)
    w = (torch.randn(32, 64) * 2).clamp(-6, 6)
    q = w.to(torch.float8_e4m3fn)
    scale = torch.full((1, 2), 1 + 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return q, scale


def _fp4_weight() -> tuple[torch.Tensor, torch.Tensor]:
    """A 4x64 packed-FP4 weight (all code 7 = +6.0) with per-32 scale 2^1."""
    data = torch.full((4, 32), 0x07, dtype=torch.int8)
    scale = torch.full((4, 2), 1 + 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return data, scale


def _make_algo(**kwargs) -> FP4FP8ToInt4Algorithm:
    algo = FP4FP8ToInt4Algorithm(**kwargs)
    algo.set_runtime_context(
        model_obj=SimpleNamespace(quantized=False),
        model_config=None,
        skip_layer_names=[],
    )
    return algo


def test_algorithm_registry():
    assert AlgorithmRegistry.get("FP4FP8ToInt4") is FP4FP8ToInt4Algorithm
    assert AlgorithmRegistry.get("FP8ToInt4") is FP4FP8ToInt4Algorithm


def test_process_chunk_quantizes_fp8_and_fp4():
    algo = FP4FP8ToInt4Algorithm(group_size=32, save_backend="npu")
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=None)
    fp8_w, fp8_s = _fp8_weight()
    fp4_w, fp4_s = _fp4_weight()
    layer = LayerInfo(
        name="layers.0",
        index=0,
        tensors={
            "attn.wq_a.weight": fp8_w,
            "attn.wq_a.scale": fp8_s,
            "ffn.experts.0.w1.weight": fp4_w,
            "ffn.experts.0.w1.scale": fp4_s,
            "ffn.gate.weight": torch.randn(8, 64, dtype=torch.bfloat16),  # passthrough
        },
    )
    chunk = ChunkContext(chunk_index=0, layers=[layer])
    chunk.metadata["skip_layer_names"] = []
    out = algo.process_chunk(chunk)
    tensors = out.layers[0].tensors

    # fp8 module: 4 packed tensors, source scale consumed
    assert tensors["attn.wq_a.weight"].dtype == torch.int8
    assert tuple(tensors["attn.wq_a.weight"].shape) == (16, 64)
    assert tuple(tensors["attn.wq_a.weight_scale"].shape) == (32, 2)
    assert torch.all(tensors["attn.wq_a.weight_offset"] == 0)
    assert "attn.wq_a.scale" not in tensors  # source scale consumed
    # fp4 module
    assert tensors["ffn.experts.0.w1.weight"].dtype == torch.int8
    assert tuple(tensors["ffn.experts.0.w1.weight"].shape) == (2, 64)
    assert "ffn.experts.0.w1.scale" not in tensors
    # bf16 passthrough untouched
    assert tensors["ffn.gate.weight"].dtype == torch.bfloat16
    # tensor_types
    tt = out.metadata["tensor_types"]
    assert tt["layers.0.attn.wq_a.weight"] == "W4A8_DYNAMIC"
    assert tt["layers.0.attn.wq_a.weight_scale"] == "FLOAT"
    assert tt["layers.0.attn.wq_a.scale_bias"] == "FLOAT"
    assert tt["layers.0.ffn.gate.weight"] == "FLOAT"  # NPU saver requires explicit type


def test_process_chunk_quantized_values_match_reference():
    algo = FP4FP8ToInt4Algorithm(group_size=32, save_backend="npu")
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=None)
    fp8_w, fp8_s = _fp8_weight()
    layer = LayerInfo(
        name="layers.0", index=0,
        tensors={"attn.wq_a.weight": fp8_w, "attn.wq_a.scale": fp8_s},
    )
    chunk = ChunkContext(chunk_index=0, layers=[layer])
    chunk.metadata["skip_layer_names"] = []
    out = algo.process_chunk(chunk)
    # reference: decode then quantize
    from npuslim.algorithms.quantization.fp4fp8_to_int4.decode import decode_fp8_block

    w_bf = decode_fp8_block(fp8_w, fp8_s)
    q_ref, s_ref = quantize_int4_group(w_bf, 32)
    packed = out.layers[0].tensors
    # unpack complement nibbles (row-pair packing) and compare with reference
    raw = packed["attn.wq_a.weight"].view(torch.uint8)
    lo = (raw & 0x0F)
    hi = ((raw >> 4) & 0x0F)

    def signed(nib):
        nib = nib.long()
        return torch.where(nib > 7, nib - 16, nib).to(torch.int8)

    q_unpacked = torch.stack((signed(lo), signed(hi)), dim=1).reshape(32, 64)
    assert torch.equal(q_unpacked, q_ref)
    assert torch.equal(packed["attn.wq_a.weight_scale"], s_ref)
    # scale_bias column-parallel [out,1]
    assert tuple(packed["attn.wq_a.scale_bias"].shape) == (32, 1)
    expanded = s_ref.repeat_interleave(32, dim=1)
    ref_sb = 8.0 * (q_ref.float() * expanded).sum(1, keepdim=True)
    assert torch.allclose(packed["attn.wq_a.scale_bias"], ref_sb)


def test_skip_dequantizes_quantized_module():
    algo = FP4FP8ToInt4Algorithm(group_size=32, save_backend="npu")
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=None)
    fp8_w, fp8_s = _fp8_weight()
    layer = LayerInfo(
        name="layers.0", index=0,
        tensors={"attn.wq_a.weight": fp8_w, "attn.wq_a.scale": fp8_s},
    )
    chunk = ChunkContext(chunk_index=0, layers=[layer])
    chunk.metadata["skip_layer_names"] = ["layers.0.attn.wq_a"]
    out = algo.process_chunk(chunk)
    tensors = out.layers[0].tensors
    # dequantized to BF16, no packed companions
    assert tensors["attn.wq_a.weight"].dtype == torch.bfloat16
    assert "attn.wq_a.weight_scale" not in tensors
    assert "attn.wq_a.scale" not in tensors
    assert out.metadata["tensor_types"]["layers.0.attn.wq_a.weight"] == "FLOAT"


def test_engram_pair_passthrough_byte_exact():
    algo = FP4FP8ToInt4Algorithm(group_size=32, save_backend="npu")
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=None)
    w = torch.full((4, 64), 100, dtype=torch.int8)  # pseudo-fp4 bytes
    scale = torch.full((4, 2), 130, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    layer = LayerInfo(
        name="layers.1", index=1,
        tensors={"engram.embed.weight": w, "engram.embed.scale": scale},
    )
    chunk = ChunkContext(chunk_index=0, layers=[layer])
    chunk.metadata["skip_layer_names"] = ["layers.1.engram.embed"]
    out = algo.process_chunk(chunk)
    tensors = out.layers[0].tensors
    assert tensors["engram.embed.weight"] is w  # untouched object
    assert tensors["engram.embed.scale"] is scale
    assert out.metadata["tensor_types"]["layers.1.engram.embed.weight"] == "FLOAT"


def test_quantized_without_scale_raises():
    algo = FP4FP8ToInt4Algorithm(save_backend="npu")
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=None)
    layer = LayerInfo(
        name="layers.0", index=0,
        tensors={"attn.wq_a.weight": torch.randn(32, 64).to(torch.float8_e4m3fn)},
    )
    chunk = ChunkContext(chunk_index=0, layers=[layer])
    chunk.metadata["skip_layer_names"] = []
    with pytest.raises(ValueError, match="companion scale"):
        algo.process_chunk(chunk)


def test_metadata_update_npu():
    algo = FP4FP8ToInt4Algorithm(group_size=128, save_backend="npu")
    cfg = SimpleNamespace()
    model_obj = SimpleNamespace(quantized=False)
    algo.set_runtime_context(model_obj=model_obj, model_config=cfg)
    algo.on_finish()
    assert cfg.ascend_quant_config == {
        "model_quant_type": "W4A8_DYNAMIC",
        "group_size": 128,
        "quant_layer_types": ["Linear"],
        "include_g_idx": False,
        "has_offset": True,
    }
    assert model_obj.quantized is True


def test_metadata_update_per_channel_group_size_zero():
    algo = FP4FP8ToInt4Algorithm(group_size=0, save_backend="npu")
    cfg = SimpleNamespace()
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=cfg)
    algo.on_finish()
    assert cfg.ascend_quant_config["group_size"] == 0


def test_rejects_non_w4a8_bits():
    with pytest.raises(NotImplementedError):
        FP4FP8ToInt4Algorithm(bits=8)
    with pytest.raises(NotImplementedError):
        FP4FP8ToInt4Algorithm(act_bits=16)


def test_rejects_non_npu_backend():
    algo = FP4FP8ToInt4Algorithm(save_backend="cuda")
    algo.set_runtime_context(model_obj=SimpleNamespace(quantized=False), model_config=None)
    layer = LayerInfo(
        name="layers.0", index=0,
        tensors={"attn.wq_a.weight": torch.randn(32, 64).to(torch.float8_e4m3fn),
                 "attn.wq_a.scale": _e8m0(1)},
    )
    chunk = ChunkContext(chunk_index=0, layers=[layer])
    chunk.metadata["skip_layer_names"] = []
    with pytest.raises(RuntimeError, match="Ascend"):
        algo.process_chunk(chunk)
