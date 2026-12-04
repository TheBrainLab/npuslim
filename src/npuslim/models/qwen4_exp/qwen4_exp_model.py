from __future__ import annotations

import re
from typing import Dict, Optional

import torch

from npuslim.core import ModelRegistry

from ..qwen3_vl.qwen3_vl_model import Qwen3VLSlimModel


@ModelRegistry.register(
    "Qwen4Exp",
    aliases=[
        "Qwen4ExpModel",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    ],
)
class Qwen4ExpSlimModel(Qwen3VLSlimModel):
    """Qwen3.8-Flash-Next (qwen4_exp) model support for quantization.

    Architecture highlights:
      - VLM wrapper: ``model.visual`` + ``model.language_model.layers``.
      - 48 hybrid text layers: 36 Gated-DeltaNet (linear attention) + 12 full
        attention layers with a QSA block indexer.
      - 512 routed experts stored as fused 3D Parameters
        (``mlp.experts.gate_up_proj`` / ``mlp.experts.down_proj``), plus one
        shared expert, a top-k router gate and hyper-connection (mHC) blocks.
      - One PLE layer (``layers.1.ple``) with a 128-shard n-gram embedding of
        roughly 100 GiB.  It is a lookup table, not a GEMM, and must stay FLOAT;
        its embedding is kept on CPU so runtime forwards do not OOM the NPU.
      - Top-level ``mtp.*`` draft head is not part of the HF skeleton and is
        preserved unchanged (FLOAT) by the backfill path.

    Quantization scope (matching the official W4A8 product):
      - routed experts: W4A8
      - full-attention q/k/v/o + indexer.index_qk_proj: W8A8
      - shared expert/router/GDN/PLE/hyper-connection/vision/embed/lm_head/norm
        and the MTP head: FLOAT
    """

    _PLE_SHARD_RE = re.compile(
        r"^ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
    )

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
            # Top-level hyper-connection mixer (not part of any layer).
            "model.language_model.hyper_connection_mixer.*",
            # Gated-DeltaNet stateful/conv path is sensitive; keep BF16.
            "model.language_model.layers.*.linear_attn.*",
            # Router gate and shared expert stay FLOAT (official scope).
            "model.language_model.layers.*.mlp.gate",
            "model.language_model.layers.*.mlp.shared_expert*",
            # Gated residual / hyper-connection blocks stay FLOAT.
            "model.language_model.layers.*.attn_hyper_connection.*",
            "model.language_model.layers.*.mlp_hyper_connection.*",
            # PLE lookup table and its projections stay FLOAT.
            "model.language_model.layers.*.ple.*",
            # Indexer norms stay FLOAT (index_qk_proj itself is routed to W8A8).
            "model.language_model.layers.*.self_attn.indexer.*norm*",
            # MTP draft head is preserved as-is.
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

    @property
    def moe_expert_fusion_map(self):
        """Describe how per-expert tensors map to the fused 3D Parameters.

        The Flash-Next checkpoint already stores 3D Parameters
        (``experts.gate_up_proj`` / ``experts.down_proj``), so no fusion is
        needed before calibration.  Declaring the gate/up split here makes the
        saver emit vLLM-native per-expert ``gate_proj`` / ``up_proj`` /
        ``down_proj`` W4A8 tensors, matching the official product layout.
        """
        return {
            "gate_up_proj": (["gate_proj", "up_proj"], "cat"),
            "down_proj": (["down_proj"], "stack"),
        }

    def get_model_loader_candidates(self):
        candidates = []
        model_type = getattr(self.config, "model_type", None)
        if model_type == "qwen4_exp":
            candidates.append("Qwen4ExpForConditionalGeneration")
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

    def prepare_runtime_tensor_map(
        self, module_name: str, module_tensors: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Map checkpoint keys to the HF skeleton's state-dict keys.

        The only structural difference is the PLE n-gram embedding: the
        checkpoint stores it as ``split_ngram_parts`` row shards, while the HF
        module expects one ``ngram_embedding.weight``.  Concatenate the shards
        here (on CPU) for calibration forwards.  The original shard keys stay in
        ``layer.tensors`` so the saved artifact keeps the vLLM-native layout.
        """
        if not module_name.startswith(f"{self.block_name}."):
            return module_tensors

        shards: Dict[int, torch.Tensor] = {}
        mapped: Dict[str, torch.Tensor] = {}
        for rel, tensor in module_tensors.items():
            if not isinstance(tensor, torch.Tensor):
                continue
            match = self._PLE_SHARD_RE.match(rel)
            if match is not None:
                shards[int(match.group(1))] = tensor
                continue
            mapped[rel] = tensor

        if shards:
            # Shards are contiguous row blocks of the padded n-gram vocabulary.
            ordered = [shards[i] for i in sorted(shards)]
            # Keep the concatenation off the NPU; runtime_tensor_device() below
            # pins the resulting parameter to CPU.
            mapped["ple.ple_embedding.ngram_embedding.weight"] = torch.cat(
                ordered, dim=0
            )

        return mapped

    def runtime_tensor_device(self, full_name: str) -> Optional[torch.device | str]:
        """Pin oversized lookup tables to CPU during calibration forwards.

        The PLE n-gram embedding is ~100 GiB in BF16; the model code explicitly
        supports a CPU-resident table (it moves the gathered rows back to the
        token device).  Everything else runs on the active NPU.
        """
        if ".ple.ple_embedding.ngram_embedding." in full_name:
            return "cpu"
        return None
