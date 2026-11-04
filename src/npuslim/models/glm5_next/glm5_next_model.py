from __future__ import annotations

from collections import defaultdict
from typing import Dict

import torch
from accelerate import init_empty_weights

from npuslim.core import ModelRegistry

from ..glm5.glm5_model import Glm5SlimModel


@ModelRegistry.register(
    "GLM5Next",
    aliases=[
        "Glm5Next",
        "Glm5NextForConditionalGeneration",
        "Glm5NextModel",
        "GLM53Flash",
    ],
)
class Glm5NextSlimModel(Glm5SlimModel):
    """GLM-5.3-Flash (Glm5Next) model support for quantization.

    Architecture highlights:
      - 45 text layers + 1 MTP layer; hybrid attention:
        34 KDA/linear-attention layers + 11 DSA/MLA layers.
      - Manifold-constrained hyper-connections (mHC, hc_mult=4).
      - 288 routed experts + 1 shared expert; first 3 layers dense.
      - Multimodal wrapper: model.visual + model.language_model.

    Checkpoint naming differs from the HF Glm5Next skeleton:
      - hc_attn_fn/base/scale      -> attn_hc.fn/base/scale
      - hc_ffn_*                   -> ffn_hc.*
      - self_attn.A_log/dt_bias/f_*-> self_attn.forget_gate.*
      - q/k/v_conv1d (3 tensors)   -> self_attn.conv1d (fused)
    The checkpoint names are kept in layer.tensors (and therefore on disk); the
    mapping is applied only when tensors are assigned to the HF runtime model.
    """

    _LAYER_TENSOR_EXPERT_RE = None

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
        # GLM-5.2-specific skip patterns do not match the new block name.
        self.skip_layer_names = [
            "lm_head",
            "model.visual.*",
            "model.language_model.embed_tokens",
            "model.language_model.layers.*.mlp.gate",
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

    @property
    def mtp_layer_count(self) -> int:
        tc = getattr(self.config, "text_config", None)
        cfg = tc if tc is not None else self.config
        return getattr(cfg, "num_nextn_predict_layers", 0) or 0

    def get_model_loader_candidates(self):
        candidates = []
        model_type = getattr(self.config, "model_type", None)
        if model_type == "glm5_next":
            candidates.append("Glm5NextForConditionalGeneration")
        candidates.append("AutoModelForImageTextToText")
        candidates.append("AutoModelForCausalLM")
        return candidates

    def get_processor_loader_candidates(self):
        # Text-only calibration uses the tokenizer; multimodal calibration can
        # enable AutoProcessor later without changing the quantization core.
        return []

    def prepare_empty_model(self):
        """Build the HF skeleton with the text_config dtype.

        The top-level Glm5NextConfig has no dtype; the base implementation would
        leave meta tensors in float32 and double the memory when assigning
        bf16 checkpoint tensors.
        """
        if self.empty_model is not None:
            return self.empty_model
        if self.config is None:
            self.prepare_metadata()
        if self.config is None:
            raise RuntimeError("Config is required to build empty model skeleton.")

        model_cls = self._resolve_first_available_class(
            self.get_model_loader_candidates(), kind="model"
        )
        trust_remote_code = bool(self.model_kwargs.get("trust_remote_code", False))
        extra_kwargs = {}
        if "attn_implementation" in self.model_kwargs:
            extra_kwargs["attn_implementation"] = self.model_kwargs["attn_implementation"]
        if "torch_dtype" in self.model_kwargs:
            extra_kwargs["torch_dtype"] = self.model_kwargs["torch_dtype"]

        # transformers >=5.16 renamed PreTrainedModel.from_config to
        # _from_config; auto classes still expose the public alias.
        from_config = getattr(model_cls, "from_config", None) or getattr(
            model_cls, "_from_config"
        )
        with init_empty_weights():
            try:
                self.empty_model = from_config(
                    self.config,
                    trust_remote_code=trust_remote_code,
                    **extra_kwargs,
                )
            except TypeError as exc:
                # transformers 5.16's PreTrainedModel._from_config forwards
                # **kwargs to the model constructor, which does not take
                # trust_remote_code for a directly imported class.
                if "trust_remote_code" not in str(exc):
                    raise
                self.empty_model = from_config(self.config, **extra_kwargs)

        dtype = extra_kwargs.get("torch_dtype") or getattr(
            self._text_config, "dtype", None
        )
        if dtype is not None:
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            torch_dtype = dtype if isinstance(dtype, torch.dtype) else dtype_map.get(str(dtype))
            if torch_dtype is not None:
                self.empty_model.to(torch_dtype)
        self.empty_model.eval()
        return self.empty_model

    def prepare_runtime_tensor_map(
        self, module_name: str, module_tensors: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Map one layer's checkpoint keys to the HF skeleton's state-dict keys.

        Only layer modules are transformed; pre/post modules (vision tower,
        embed_tokens, norm, lm_head) pass through unchanged. Original keys stay
        in layer.tensors, so the saved artifact keeps the vLLM-native naming.
        """
        if not module_name.startswith(f"{self.block_name}."):
            return module_tensors

        mapped: Dict[str, torch.Tensor] = {}
        conv_parts: Dict[str, torch.Tensor] = {}
        experts: Dict[int, Dict[str, torch.Tensor]] = defaultdict(dict)

        for rel, tensor in module_tensors.items():
            if not isinstance(tensor, torch.Tensor):
                continue

            if rel in (
                "self_attn.q_conv1d.weight",
                "self_attn.k_conv1d.weight",
                "self_attn.v_conv1d.weight",
            ):
                conv_parts[rel] = tensor
                continue

            if rel.startswith("mlp.experts."):
                parts = rel.split(".")
                # mlp.experts.<idx>.<proj>.weight
                if len(parts) == 5 and parts[-1] == "weight":
                    experts[int(parts[2])][parts[3]] = tensor
                    continue

            if rel.startswith("hc_attn_"):
                mapped["attn_hc." + rel[len("hc_attn_"):]] = tensor
                continue
            if rel.startswith("hc_ffn_"):
                mapped["ffn_hc." + rel[len("hc_ffn_"):]] = tensor
                continue

            if rel in (
                "self_attn.A_log",
                "self_attn.dt_bias",
                "self_attn.f_a_proj.weight",
                "self_attn.f_b_proj.weight",
            ):
                mapped["self_attn.forget_gate." + rel[len("self_attn."):]] = tensor
                continue

            mapped[rel] = tensor

        if conv_parts:
            expected = {
                "self_attn.q_conv1d.weight",
                "self_attn.k_conv1d.weight",
                "self_attn.v_conv1d.weight",
            }
            missing = expected - set(conv_parts)
            if missing:
                raise RuntimeError(f"incomplete GLM5Next conv1d parts: {missing}")
            mapped["self_attn.conv1d.weight"] = torch.cat(
                [
                    conv_parts["self_attn.q_conv1d.weight"],
                    conv_parts["self_attn.k_conv1d.weight"],
                    conv_parts["self_attn.v_conv1d.weight"],
                ],
                dim=0,
            )

        if experts:
            ids = sorted(experts)
            if ids != list(range(len(ids))):
                raise RuntimeError(f"non-contiguous expert ids: {ids[:8]}...")
            gate_up = []
            down = []
            for e in ids:
                parts = experts[e]
                gate_up.append(torch.cat([parts["gate_proj"], parts["up_proj"]], dim=0))
                down.append(parts["down_proj"])
            mapped["mlp.experts.gate_up_proj"] = torch.stack(gate_up, dim=0)
            mapped["mlp.experts.down_proj"] = torch.stack(down, dim=0)

        return mapped
