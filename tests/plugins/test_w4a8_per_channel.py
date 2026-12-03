from types import SimpleNamespace

import torch

from npuslim.plugins.vllm_ascend.quantization.methods.w4a8_per_channel import (
    patch_w4a8_per_channel,
)


class _FakeUpstreamW4A8Linear:
    def __init__(self):
        self.group_size = 0
        self.new_quant_version = True

    def get_pergroup_param(
        self, input_size, output_size, params_dtype, layer_type=None
    ):
        return {"original": True}

    def apply(self, layer, x, bias=None, tp_rank=None):
        return "original"

    def process_weights_after_loading(self, layer):
        layer.processed_by_original = True


def _patch():
    cls = _FakeUpstreamW4A8Linear
    module = SimpleNamespace(AscendW4A8DynamicLinearMethod=cls)
    patch_w4a8_per_channel(module)
    return cls


def test_per_channel_param_layout():
    cls = _patch()
    method = cls()
    assert method.is_per_channel is True

    params = method.get_pergroup_param(256, 128, torch.float32)
    assert "weight_scale" in params
    assert "weight_offset" in params
    assert "weight_scale_second" not in params
    assert "weight_offset_second" not in params
    assert params["scale_bias"].shape == (128, 1)

    row_params = method.get_pergroup_param(
        256, 128, torch.float32, layer_type="row"
    )
    assert row_params["scale_bias"].shape == (128, 16)


def test_per_group_falls_back_to_upstream():
    cls = _patch()
    method = cls()
    method.group_size = 256
    method.is_per_channel = False
    assert method.get_pergroup_param(256, 128, torch.float32) == {"original": True}


def test_per_channel_process_weights_skips_second_scale():
    cls = _patch()
    method = cls()
    layer = SimpleNamespace(
        weight=torch.zeros(128, 128, dtype=torch.int8),  # packed [out/2, in]
        weight_scale=torch.ones(256, 1),
        weight_offset=torch.zeros(256, 1),
        scale_bias=torch.ones(256, 1),
    )
    method.process_weights_after_loading(layer)

    # [out/2, in] -> transpose -> [in, out/2] -> int32 view along last dim
    assert layer.weight.dtype == torch.int32
    assert layer.weight.shape == (128, 32)
    assert not hasattr(layer, "processed_by_original")
    assert layer.weight_scale.dtype == torch.float32
