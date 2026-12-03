"""Unit tests for the Qwen4Exp (Qwen3.8-Flash-Next) adapter.

These tests do not need the real checkpoint: they exercise the adapter's
metadata, quantization scope, PLE shard mapping and runtime device override.
The base ``BaseLLMModel.__init__`` is stubbed so the real Qwen4Exp/Qwen3VL
``__init__`` bodies still run without loading a model path.
"""

from types import SimpleNamespace

import pytest
import torch

import npuslim.models.base_model as base_model
from npuslim.core import ModelRegistry
from npuslim.models.qwen4_exp import Qwen4ExpSlimModel


@pytest.fixture
def model(monkeypatch):
    def _stub_base_init(self, *args, **kwargs):
        _ = args, kwargs
        self.skip_layer_names = ["lm_head"]
        self.block_name = "model.layers"
        self.pre_transformer_module_names = []
        self.post_transformer_module_names = []
        self.config = None
        self.model_type = "LLM"

    monkeypatch.setattr(base_model.BaseLLMModel, "__init__", _stub_base_init)
    return Qwen4ExpSlimModel()


def test_registry_has_qwen4_exp_aliases():
    cls = ModelRegistry.get("Qwen4Exp")
    assert cls.__name__ == "Qwen4ExpSlimModel"
    assert ModelRegistry.get("Qwen4ExpModel") is cls
    assert ModelRegistry.get("Qwen4ExpForConditionalGeneration") is cls
    assert ModelRegistry.get("Qwen4ExpForCausalLM") is cls


def test_init_sets_vlm_layout_and_scope(model):
    assert model.model_type == "VLM"
    assert model.block_name == "model.language_model.layers"
    assert model.pre_transformer_module_names == [
        "model.visual",
        "model.language_model.embed_tokens",
    ]
    assert model.post_transformer_module_names == [
        "model.language_model.norm",
        "lm_head",
    ]

    skip = model.skip_layer_names
    for pattern in (
        "lm_head",
        "model.visual.*",
        "model.language_model.embed_tokens",
        "model.language_model.hyper_connection_mixer.*",
        "model.language_model.layers.*.linear_attn.*",
        "model.language_model.layers.*.mlp.gate",
        "model.language_model.layers.*.mlp.shared_expert*",
        "model.language_model.layers.*.attn_hyper_connection.*",
        "model.language_model.layers.*.mlp_hyper_connection.*",
        "model.language_model.layers.*.ple.*",
        "model.language_model.layers.*.self_attn.indexer.*norm*",
        "mtp.*",
    ):
        assert pattern in skip


def test_moe_expert_fusion_map(model):
    assert model.moe_expert_fusion_map == {
        "gate_up_proj": (["gate_proj", "up_proj"], "cat"),
        "down_proj": (["down_proj"], "stack"),
    }


def test_model_loader_candidates_use_qwen4_exp_class(model):
    model.config = SimpleNamespace(model_type="qwen4_exp")
    assert model.get_model_loader_candidates() == [
        "Qwen4ExpForConditionalGeneration",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ]


def test_model_loader_candidates_generic_fallback(model):
    model.config = SimpleNamespace(model_type="something_else")
    assert model.get_model_loader_candidates() == [
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ]


def test_num_transformer_layers_prefers_text_config(model):
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(num_hidden_layers=48),
        num_hidden_layers=99,
    )
    assert model.num_transformer_layers == 48


def test_num_transformer_layers_falls_back_to_root_config(model):
    model.config = SimpleNamespace(num_hidden_layers=48)
    assert model.num_transformer_layers == 48


def test_ple_shards_are_concatenated_in_index_order(model):
    shard0 = torch.full((2, 4), 1.0)
    shard1 = torch.full((2, 4), 2.0)
    shard2 = torch.full((2, 4), 3.0)
    tensors = {
        "ple.ple_embedding.ngram_embedding.shard_2.weight": shard2,
        "ple.ple_embedding.ngram_embedding.shard_0.weight": shard0,
        "ple.ple_embedding.ngram_embedding.shard_1.weight": shard1,
        "input_layernorm.weight": torch.zeros(4),
        "not_a_tensor": None,
    }

    mapped = model.prepare_runtime_tensor_map(
        "model.language_model.layers.1", tensors
    )

    assert "ple.ple_embedding.ngram_embedding.weight" in mapped
    expected = torch.cat([shard0, shard1, shard2], dim=0)
    assert torch.equal(
        mapped["ple.ple_embedding.ngram_embedding.weight"], expected
    )
    assert mapped["input_layernorm.weight"] is tensors["input_layernorm.weight"]
    assert "not_a_tensor" not in mapped
    # Original shard keys are not forwarded to the runtime skeleton.
    assert not any(".shard_" in k for k in mapped)


def test_ple_shards_only_apply_to_layer_modules(model):
    tensors = {
        "ple.ple_embedding.ngram_embedding.shard_0.weight": torch.ones(2, 4),
    }
    mapped = model.prepare_runtime_tensor_map(
        "model.visual.patch_embed", tensors
    )
    assert mapped is tensors


def test_passthrough_when_layer_has_no_ple_shards(model):
    tensors = {
        "self_attn.q_proj.weight": torch.zeros(4, 4),
        "input_layernorm.weight": torch.zeros(4),
    }
    mapped = model.prepare_runtime_tensor_map(
        "model.language_model.layers.3", tensors
    )
    assert set(mapped) == set(tensors)
    for key, value in tensors.items():
        assert mapped[key] is value


def test_runtime_tensor_device_pins_only_ple_table(model):
    assert (
        model.runtime_tensor_device(
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.weight"
        )
        == "cpu"
    )
    assert (
        model.runtime_tensor_device(
            "model.language_model.layers.3.self_attn.q_proj.weight"
        )
        is None
    )
    assert (
        model.runtime_tensor_device(
            "model.language_model.layers.1.ple.ple_embedding.proj.weight"
        )
        is None
    )
