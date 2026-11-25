from __future__ import annotations

import torch

from npuslim.core import ModelRegistry

from ..qwen3_vl.qwen3_vl_model import Qwen3VLSlimModel


@ModelRegistry.register(
    "Qwen3_5",
    aliases=[
        "Qwen3_5Model",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_8",
        "Qwen38",
    ],
)
class Qwen3_5SlimModel(Qwen3VLSlimModel):
    """Qwen3.8-27B (qwen3_5) model support for quantization.

    The checkpoint is a VLM wrapper (Qwen3_5ForConditionalGeneration) with
    ``model.visual`` + ``model.language_model.layers``.  The language model is
    hybrid: 48 Gated-DeltaNet (linear attention) layers + 16 full attention
    layers, plus a top-level ``mtp.layers.0`` draft head.

    For the first W4A8 pilot we keep the GDN linear-attention branch and the
    MTP head in BF16; MLP/attention are quantized via layer_routing.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_type = "VLM"
        self.block_name = "model.language_model.layers"
        self.pre_transformer_module_names = [
            "model.visual",
            "model.language_model.embed_tokens",
        ]
        self.post_transformer_module_names = [
            "model.language_model.norm",
            "lm_head",
        ]
        self.skip_layer_names = [
            "lm_head",
            "model.visual.*",
            "model.language_model.embed_tokens",
            # GDN linear attention: stateful/conv path, keep BF16 in v1.
            "model.language_model.layers.*.linear_attn.*",
            # Top-level MTP draft head is preserved by backfill as FLOAT.
            "mtp.*",
        ]

    @property
    def _text_config(self):
        return getattr(self.config, "text_config", None) or self.config

    @property
    def num_transformer_layers(self):
        tc = getattr(self.config, "text_config", None)
        if tc is not None:
            return getattr(tc, "num_hidden_layers", None)
        return super().num_transformer_layers

    def get_model_loader_candidates(self):
        candidates = []
        model_type = getattr(self.config, "model_type", None)
        if model_type == "qwen3_5":
            candidates.append("Qwen3_5ForConditionalGeneration")
        candidates.append("AutoModelForImageTextToText")
        candidates.append("AutoModelForCausalLM")
        return candidates

    def get_processor_loader_candidates(self):
        return ["AutoProcessor"]

    def prepare_empty_model(self):
        model = super().prepare_empty_model()
        if model is None:
            return model
        dtype = getattr(self._text_config, "dtype", None)
        if dtype is not None:
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            torch_dtype = dtype if isinstance(dtype, torch.dtype) else dtype_map.get(str(dtype))
            if torch_dtype is not None:
                model.to(torch_dtype)
        return model
