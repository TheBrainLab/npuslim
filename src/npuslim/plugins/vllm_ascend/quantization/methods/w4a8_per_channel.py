"""Per-channel W4A8 support for vLLM-Ascend dense linear layers.

NPUSlim writes dense W4A8 artifacts using ``group_size=0`` (one scale per
output channel), which is the same layout used by its MoE W4A8 path.  The
upstream ``AscendW4A8DynamicLinearMethod`` in vLLM-Ascend 0.23 only implements
per-group decoding and unconditionally creates ``weight_scale_second`` with
``input_size // group_size``, so loading a per-channel artifact raises
``ZeroDivisionError`` (or, after a manual workaround, an aclnn layout error).

This patch adds a per-channel branch:

- ``get_pergroup_param`` omits ``weight_scale_second`` / ``weight_offset_second``;
- ``process_weights_after_loading`` keeps the transposed ND layout (no
  FRACTAL_NZ conversion) and uses ``weight_scale`` directly;
- ``apply`` calls ``npu_weight_quant_batchmatmul`` with
  ``antiquant_group_size=0``.

The artifact's ``scale_bias`` is intentionally not added: NPUSlim packs signed
two's-complement int4 nibbles and the kernel decodes them directly.  This was
validated against BF16 logprobs and wikitext ppl on Qwen3-VL-32B and
Qwen3.8-27B (see ``npuslim-docs/Qwen-W4A8_首轮结果_1125.md``).

The patch is a no-op on vLLM-Ascend versions that do not expose the dense
``AscendW4A8DynamicLinearMethod`` (e.g. 0.30 currently only ships the MoE
scheme), so it is safe to keep registered globally.
"""

from __future__ import annotations

from typing import Any

from npuslim.plugins.logging import patch_logger
from npuslim.plugins.registry import register_patch


def _is_per_channel(method: Any) -> bool:
    return int(getattr(method, "group_size", 256) or 0) == 0


def _patch_class(cls: Any) -> bool:
    if getattr(cls, "_npuslim_per_channel_patched", False):
        return False

    original_init = cls.__init__
    original_get_pergroup_param = cls.get_pergroup_param
    original_apply = cls.apply
    original_process_weights_after_loading = cls.process_weights_after_loading

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.is_per_channel = _is_per_channel(self)

    def get_pergroup_param(
        self,
        input_size: int,
        output_size: int,
        params_dtype,
        layer_type: str | None = None,
    ):
        if not getattr(self, "is_per_channel", False):
            return original_get_pergroup_param(
                self, input_size, output_size, params_dtype, layer_type=layer_type
            )

        import torch

        params_dict = {}
        params_dict["weight_scale"] = torch.empty(output_size, 1, dtype=params_dtype)
        params_dict["weight_offset"] = torch.empty(output_size, 1, dtype=params_dtype)
        if getattr(self, "new_quant_version", False):
            scale_bias_dim = 16 if layer_type == "row" else 1
            params_dict["scale_bias"] = torch.empty(
                output_size, scale_bias_dim, dtype=torch.float32
            )
        return params_dict

    def apply(self, layer, x, bias=None, tp_rank=None):
        if not getattr(self, "is_per_channel", False):
            return original_apply(self, layer, x, bias=bias, tp_rank=tp_rank)

        import torch_npu

        return torch_npu.npu_weight_quant_batchmatmul(
            x,
            layer.weight,
            antiquant_scale=layer.weight_scale.to(x.dtype),
            antiquant_group_size=0,
        )

    def process_weights_after_loading(self, layer):
        if not getattr(self, "is_per_channel", False):
            return original_process_weights_after_loading(self, layer)

        import torch

        # Keep the operator-oriented [input, output] ND layout.  The per-channel
        # W4A8 kernel rejects FRACTAL_NZ weights with antiquant_group_size=0.
        layer.weight.data = layer.weight.data.transpose(0, 1).contiguous()
        layer.weight_scale.data = layer.weight_scale.data.flatten().to(torch.float32)
        layer.weight_offset.data = layer.weight_offset.data.flatten()

        if hasattr(layer, "scale_bias"):
            if layer.scale_bias.data.shape[1] == 1:
                layer.scale_bias.data = layer.scale_bias.data.flatten()
            else:
                layer.scale_bias.data = layer.scale_bias.data.contiguous()

        if getattr(self, "new_quant_version", False):
            # int4 pairs are already packed along the output dimension.
            assert layer.weight.data.shape[-1] % 4 == 0, (
                "the last dim of W4A8 weight must be divisible by 4, got "
                f"{tuple(layer.weight.data.shape)}"
            )
            layer.weight.data = layer.weight.data.view(torch.int32).contiguous()
        else:
            import torch_npu

            layer.weight.data = torch_npu.npu_convert_weight_to_int4pack(
                layer.weight.data.to(torch.int32)
            )

    cls.__init__ = __init__
    cls.get_pergroup_param = get_pergroup_param
    cls.apply = apply
    cls.process_weights_after_loading = process_weights_after_loading
    cls._npuslim_per_channel_patched = True
    return True


@register_patch(target="vllm_ascend.quantization.methods.w4a8")
@register_patch(target="vllm_ascend.quantization.methods.w4a8.w4a8")
def patch_w4a8_per_channel(module):
    """Add per-channel dense W4A8 loading to vLLM-Ascend.

    ``module`` may be either the 0.23 ``w4a8`` module or the 0.30
    ``w4a8`` package.  If the dense method is absent, this is a no-op.
    """
    cls = getattr(module, "AscendW4A8DynamicLinearMethod", None)
    if cls is None:
        patch_logger.info(
            "W4A8 dense linear method not present; per-channel patch skipped"
        )
        return
    if _patch_class(cls):
        patch_logger.info(
            "Patched AscendW4A8DynamicLinearMethod for per-channel dense W4A8"
        )
