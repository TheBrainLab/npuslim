# tests/tasks/compressor/test_fp4fp8_e2e.py
"""End-to-end mini-pipeline test: synthetic DeepSeek-V4.1-like checkpoint ->
SlimEngine (compressor + FP4FP8ToInt4 + StreamingHuggingFaceSaver) -> output
artifacts verified (index completeness, description, config strip, numerics).
"""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from npuslim.core.bootstrap import bootstrap_from_path
from npuslim.core.engine import SlimEngine
from npuslim.tasks.compressor.context import ChunkContext  # noqa: F401

FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _encode_fp8_block(w: torch.Tensor):
    n, k = w.shape
    amax = w.float().reshape(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3))
    exponent = torch.ceil(torch.log2((amax / 448.0).clamp_min(1e-30))).clamp(-127, 127)
    scale = torch.exp2(exponent)
    q = (w.float().reshape(n // 32, 32, k // 32, 32) / scale[:, None, :, None]).to(
        torch.float8_e4m3fn
    )
    return q.reshape(n, k), scale.to(torch.float8_e8m0fnu)


def _encode_fp4_packed(w: torch.Tensor):
    n, k = w.shape
    amax = w.float().reshape(n, k // 32, 32).abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2((amax / 6.0).clamp_min(1e-30))).clamp(-127, 127)
    scale = torch.exp2(exponent)
    vals = w.float().reshape(n, k // 32, 32) / scale[:, :, None]
    lut = torch.tensor(FP4_LUT, dtype=torch.float32)
    idx = torch.argmin((vals.abs().unsqueeze(-1) - lut).abs(), dim=-1)
    codes = idx + (torch.signbit(vals).to(torch.long) << 3)
    codes = codes.reshape(n, k // 2, 2).to(torch.uint8)
    return (codes[..., 0] | (codes[..., 1] << 4)).to(torch.int8), scale.to(
        torch.float8_e8m0fnu
    )


def _build_tiny_checkpoint(root: Path) -> None:
    """Synthetic deepseek_v41 checkpoint: 1 backbone layer + 1 MTP layer."""
    torch.manual_seed(0)
    tensors: dict[str, torch.Tensor] = {}
    # backbone: fp8 attention + packed-FP4 expert + bf16 router + engram pair
    wq = torch.randn(64, 64).mul(2).bfloat16()
    tensors["layers.0.attn.wq_a.weight"], tensors["layers.0.attn.wq_a.scale"] = _encode_fp8_block(wq)
    we = torch.randn(64, 64).mul(2).bfloat16()
    tensors["layers.0.ffn.experts.0.w1.weight"], tensors["layers.0.ffn.experts.0.w1.scale"] = _encode_fp4_packed(we)
    tensors["layers.0.ffn.gate.weight"] = torch.randn(2, 64, dtype=torch.bfloat16)
    tensors["layers.0.ffn.gate.bias"] = torch.randn(2, dtype=torch.float32)
    tensors["layers.0.ffn_norm.weight"] = torch.randn(64, dtype=torch.bfloat16)
    tensors["layers.0.hc_attn_base"] = torch.randn(4, dtype=torch.float32)
    # engram pair (per-row groups along last dim) -> byte-exact passthrough
    tensors["layers.0.engram.embed.weight"] = torch.randn(4, 256).mul(4).to(torch.float8_e4m3fn)
    tensors["layers.0.engram.embed.scale"] = torch.full((4, 8), 130, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    # mtp: fp8 main_proj
    wm = torch.randn(64, 64).mul(2).bfloat16()
    tensors["mtp.0.main_proj.weight"], tensors["mtp.0.main_proj.scale"] = _encode_fp8_block(wm)
    tensors["mtp.0.ffn.gate.weight"] = torch.randn(2, 64, dtype=torch.bfloat16)
    # unassigned aux (backfill)
    tensors["embed.weight"] = torch.randn(8, 64, dtype=torch.bfloat16)
    tensors["head.weight"] = torch.randn(8, 64, dtype=torch.bfloat16)
    tensors["norm.weight"] = torch.randn(64, dtype=torch.bfloat16)
    tensors["vision.blocks.0.attn.wo.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
    tensors["image_start"] = torch.randn(4, dtype=torch.bfloat16)

    config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "n_routed_experts": 1,
            "num_nextn_predict_layers": 1,
        },
        "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1},
    }
    (root / "config.json").write_text(json.dumps(config, indent=2))
    from safetensors.torch import save_file

    save_file(tensors, str(root / "model.safetensors"))


@pytest.fixture()
def tiny_run(tmp_path):
    model_dir = tmp_path / "tiny_model"
    model_dir.mkdir()
    out_dir = tmp_path / "out"
    _build_tiny_checkpoint(model_dir)

    cfg = tmp_path / "dsv41_tiny.yaml"
    cfg.write_text(
        f"""
metadata:
  name: DSV41_Tiny_W4A8

resources:
  - id: dsv41
    type: DeepSeekV41
    path: {model_dir}
    device_map: cpu

recipe:
  - name: fp4fp8_to_w4a8
    type: compressor
    model: "@dsv41"
    algorithm:
      type: FP4FP8ToInt4
      save_backend: npu
      group_size: 32
      quantize_mtp: true
    ignore_layers: []
    execution:
      mode: streaming
      chunk_size: 1
      resume: false
    saver:
      type: StreamingHuggingFaceSaver
      save_dir: {out_dir}
""",
        encoding="utf-8",
    )
    return model_dir, out_dir, cfg


def _resolved_out_dir(out_dir: Path, cfg: Path) -> Path:
    """The saver nests under save_dir/<config-stem>/."""
    return out_dir / cfg.stem


def _load_output(out_dir: Path) -> dict[str, torch.Tensor]:
    shards = sorted(out_dir.glob("model-*.safetensors"))
    merged: dict[str, torch.Tensor] = {}
    for shard in shards:
        merged.update(load_file(str(shard)))
    return merged


def test_e2e_tiny_checkpoint_to_w4a8(tiny_run):
    model_dir, out_dir, cfg = tiny_run
    engine = SlimEngine(bootstrap_from_path(cfg))
    engine.run()

    out = _resolved_out_dir(out_dir, cfg)
    shards = list(out.glob("model-*.safetensors"))
    assert shards, f"no output shards in {out}"
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    output = _load_output(out)

    # --- index completeness: every source tensor accounted for -------------
    source_index = json.loads((model_dir / "model.safetensors").exists() and "{}" or "{}")
    src = load_file(str(model_dir / "model.safetensors"))
    # source scale companions are consumed, quantized weights gain 3 companions
    consumed = {
        "layers.0.attn.wq_a.scale",
        "layers.0.ffn.experts.0.w1.scale",
        "mtp.0.main_proj.scale",
    }
    expected_new = {
        "layers.0.attn.wq_a.weight_scale", "layers.0.attn.wq_a.weight_offset",
        "layers.0.attn.wq_a.scale_bias",
        "layers.0.ffn.experts.0.w1.weight_scale", "layers.0.ffn.experts.0.w1.weight_offset",
        "layers.0.ffn.experts.0.w1.scale_bias",
        "mtp.0.main_proj.weight_scale", "mtp.0.main_proj.weight_offset",
        "mtp.0.main_proj.scale_bias",
    }
    expected = (set(src) - consumed) | expected_new
    assert set(index) == expected, (
        f"missing={sorted(expected - set(index))[:5]} extra={sorted(set(index) - expected)[:5]}"
    )

    # --- packed layouts ----------------------------------------------------
    assert output["layers.0.attn.wq_a.weight"].dtype == torch.int8
    assert tuple(output["layers.0.attn.wq_a.weight"].shape) == (32, 64)
    assert tuple(output["layers.0.attn.wq_a.weight_scale"].shape) == (64, 2)
    assert output["layers.0.ffn.experts.0.w1.weight"].dtype == torch.int8
    # bf16/aux passthrough intact
    assert torch.equal(output["layers.0.ffn.gate.weight"], src["layers.0.ffn.gate.weight"])
    assert torch.equal(output["layers.0.engram.embed.weight"], src["layers.0.engram.embed.weight"])
    assert torch.equal(output["layers.0.engram.embed.scale"], src["layers.0.engram.embed.scale"])
    assert torch.equal(output["embed.weight"], src["embed.weight"])
    assert torch.equal(output["vision.blocks.0.attn.wo.weight"], src["vision.blocks.0.attn.wo.weight"])
    assert torch.equal(output["image_start"], src["image_start"])

    # --- quant_model_description.json --------------------------------------
    desc = json.loads((out / "quant_model_description.json").read_text())
    assert desc["model_quant_type"] == "W4A8_DYNAMIC"
    assert desc["group_size"] == 32
    assert desc["layers.0.attn.wq_a.weight"] == "W4A8_DYNAMIC"
    assert desc["layers.0.attn.wq_a.weight_scale"] == "FLOAT"
    assert desc["layers.0.ffn.experts.0.w1.weight"] == "W4A8_DYNAMIC"
    assert desc["mtp.0.main_proj.weight"] == "W4A8_DYNAMIC"
    assert desc["layers.0.ffn.gate.weight"] == "FLOAT"
    assert desc["layers.0.engram.embed.weight"] == "FLOAT"
    assert desc["embed.weight"] == "FLOAT"

    # --- config.json copied with quantization_config stripped --------------
    out_cfg = json.loads((out / "config.json").read_text())
    assert "quantization_config" not in out_cfg
    assert out_cfg["text_config"]["num_hidden_layers"] == 1

    # --- numerics: dequant(packed) ~= decode(source) within RTN bound ------
    from npuslim.algorithms.quantization.fp4fp8_to_int4.decode import decode_fp8_block

    decoded_src = decode_fp8_block(src["layers.0.attn.wq_a.weight"], src["layers.0.attn.wq_a.scale"])
    raw = output["layers.0.attn.wq_a.weight"].view(torch.uint8)
    lo, hi = raw & 0x0F, (raw >> 4) & 0x0F
    signed = lambda nib: torch.where(nib.long() > 7, nib.long() - 16, nib.long()).to(torch.int8)
    q = torch.stack((signed(lo), signed(hi)), dim=1).reshape(64, 64).float()
    s = output["layers.0.attn.wq_a.weight_scale"].repeat_interleave(32, dim=1)
    err = (q * s - decoded_src.float()).abs()
    assert torch.all(err <= 0.51 * s)
