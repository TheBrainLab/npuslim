# tests/models/test_deepseek_v41_wrapper.py
"""Tests for the DeepSeekV41 model wrapper (manual config.json parsing)."""

import pytest

from npuslim.core import ModelRegistry


@pytest.fixture(scope="module")
def model_path():
    import os

    candidates = [
        os.environ.get("DSV41_MODEL_PATH"),
        "/mnt/slow/models/DeepSeek-V4.1-Flash",
    ]
    for c in candidates:
        if c and __import__("pathlib").Path(c, "config.json").exists():
            return c
    pytest.skip("DeepSeek-V4.1-Flash checkpoint unavailable")


def test_registry():
    assert ModelRegistry.get("DeepSeekV41") is not None


def test_wrapper_attributes_from_real_config(model_path):
    from npuslim.models.deepseek_v41 import DeepSeekV41SlimModel

    model = DeepSeekV41SlimModel(path=model_path, model_hub="hf", device_map="cpu")
    assert model.block_name == "layers"
    assert model.pre_transformer_module_names == ["embed"]
    assert model.post_transformer_module_names == ["head", "norm"]
    assert model.num_transformer_layers == 40
    assert model.mtp_layer_names == ["mtp.0", "mtp.1", "mtp.2"]
    assert model.config.num_hidden_layers == 40
    assert model.config.n_routed_experts == 384
    assert model.config.moe_intermediate_size == 2304
    # skip patterns cover router / indexer / engram
    assert any("ffn.gate" in p for p in model.skip_layer_names)
    assert any("engram.embed" in p for p in model.skip_layer_names)


def test_chunk_loader_layout(model_path):
    """Layer regex matches backbone layers only; mtp/vision unassigned."""
    from npuslim.tasks.compressor.loader import ChunkLoader
    from npuslim.models.deepseek_v41 import DeepSeekV41SlimModel

    model = DeepSeekV41SlimModel(path=model_path, model_hub="hf", device_map="cpu")
    loader = ChunkLoader(
        model_path=model.path_str,
        model_hub=model.model_hub,
        model_kwargs=model.model_kwargs,
        tensor_device="cpu",
        chunk_size=1,
        block_name=model.block_name,
        pre_module_names=model.pre_transformer_module_names,
        post_module_names=model.post_transformer_module_names,
        num_layers=model.num_transformer_layers,
    )
    loader.refresh_index()
    assert loader.get_total_layers() == 40
    names = loader.get_all_tensor_names()
    assert "layers.0.attn.wq_a.weight" in names
    assert "mtp.0.main_proj.weight" in names
    assert "embed.weight" in names
    assert "head.weight" in names
    # unassigned (backfill) bucket contains mtp + vision + aux tensors
    unassigned = loader._unassigned_tensor_names
    assert "mtp.0.main_proj.weight" in unassigned
    assert any(n.startswith("vision.") for n in unassigned)
    # layer 1 bucket includes engram (byte-exact passthrough relies on it)
    l1 = loader._layer_tensor_map[1]
    assert "layers.1.engram.embed.weight" in l1
