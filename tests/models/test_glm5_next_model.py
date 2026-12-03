from types import SimpleNamespace

import torch

from npuslim.core import ModelRegistry
from npuslim.models.glm5_next import Glm5NextSlimModel


def _bare_model(block_name="model.language_model.layers"):
    obj = Glm5NextSlimModel.__new__(Glm5NextSlimModel)
    obj.block_name = block_name
    return obj


def test_registry_has_glm5_next_aliases():
    cls = ModelRegistry.get("GLM5Next")
    assert cls.__name__ == "Glm5NextSlimModel"
    assert ModelRegistry.get("Glm5Next") is cls
    assert ModelRegistry.get("GLM53Flash") is cls


def test_metadata_from_text_config():
    obj = _bare_model()
    obj.config = SimpleNamespace(
        text_config=SimpleNamespace(
            num_hidden_layers=45,
            num_nextn_predict_layers=1,
        )
    )
    assert obj.num_transformer_layers == 45
    assert obj.mtp_layer_count == 1
    assert obj.mtp_layer_names == ["model.language_model.layers.45"]


def test_runtime_map_linear_attention_layer():
    obj = _bare_model()
    H, I, E = 8, 4, 2
    tensors = {
        "hc_attn_fn": torch.zeros(24, H),
        "hc_attn_base": torch.zeros(24),
        "hc_attn_scale": torch.zeros(3),
        "hc_ffn_fn": torch.zeros(24, H),
        "hc_ffn_base": torch.zeros(24),
        "hc_ffn_scale": torch.zeros(3),
        "input_layernorm.weight": torch.zeros(H),
        "self_attn.A_log": torch.zeros(2),
        "self_attn.dt_bias": torch.zeros(4),
        "self_attn.f_a_proj.weight": torch.zeros(2, H),
        "self_attn.f_b_proj.weight": torch.zeros(4, 2),
        "self_attn.q_conv1d.weight": torch.zeros(4, 1, 4),
        "self_attn.k_conv1d.weight": torch.zeros(4, 1, 4),
        "self_attn.v_conv1d.weight": torch.zeros(4, 1, 4),
        "self_attn.q_proj.weight": torch.zeros(4, H),
        "mlp.down_proj.weight": torch.zeros(H, I),
        "mlp.gate_proj.weight": torch.zeros(I, H),
        "mlp.up_proj.weight": torch.zeros(I, H),
    }
    mapped = obj.prepare_runtime_tensor_map(
        "model.language_model.layers.0", tensors
    )

    assert "attn_hc.fn" in mapped
    assert "ffn_hc.fn" in mapped
    assert "hc_attn_fn" not in mapped
    assert "self_attn.forget_gate.A_log" in mapped
    assert "self_attn.A_log" not in mapped
    assert mapped["self_attn.conv1d.weight"].shape == (12, 1, 4)
    assert torch.equal(
        mapped["self_attn.conv1d.weight"][0:4],
        tensors["self_attn.q_conv1d.weight"],
    )


def test_runtime_map_expert_fusion():
    obj = _bare_model()
    H, I, E = 8, 4, 2
    tensors = {
        f"mlp.experts.{e}.{proj}.weight": torch.full(
            (I if proj != "down_proj" else H, H if proj != "down_proj" else I),
            float(e + 1 if proj != "down_proj" else 10 + e),
        )
        for e in range(E)
        for proj in ("gate_proj", "up_proj", "down_proj")
    }
    mapped = obj.prepare_runtime_tensor_map(
        "model.language_model.layers.3", tensors
    )

    assert set(mapped) == {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
    assert mapped["mlp.experts.gate_up_proj"].shape == (E, 2 * I, H)
    assert mapped["mlp.experts.down_proj"].shape == (E, H, I)
    # gate first, up second
    assert torch.equal(mapped["mlp.experts.gate_up_proj"][0, :I], tensors["mlp.experts.0.gate_proj.weight"])
    assert torch.equal(mapped["mlp.experts.gate_up_proj"][0, I:], tensors["mlp.experts.0.up_proj.weight"])


def test_runtime_map_passthrough_for_non_layer_module():
    obj = _bare_model()
    tensors = {"weight": torch.zeros(3, 3)}
    mapped = obj.prepare_runtime_tensor_map("model.visual.patch_embed", tensors)
    assert mapped is tensors
