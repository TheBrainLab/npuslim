# src/npuslim/models/deepseek_v41/deepseek_v41_model.py
"""DeepSeek-V4.1-Flash model support (FP8/FP4 checkpoint -> W4A8 conversion).

The checkpoint uses the inference-stack tensor naming (no ``model.`` prefix):
``layers.{0..N-1}.*`` (backbone), ``mtp.{0..M-1}.*`` (DSpark MTP), ``embed.*`` /
``head.*`` / ``norm.*`` plus a BF16 ``vision.*`` tower and per-layer ``engram.*``
lookup tables (FP8 + E8M0, ~100 GB each, in dedicated shards).

transformers (<= 5.19) cannot parse the ``deepseek_v41`` model type, so
``prepare_metadata`` parses ``config.json`` manually (top level + nested
``text_config``) into a lightweight namespace — sufficient for the streaming
conversion pipeline, which only needs chunking metadata and never
instantiates modules or runs forwards.

Quantization scope (data-free W4A8 via ``FP4FP8ToInt4``):
- quantized: attention (``wq_a/wq_b/wo_a/wo_b/wkv``, ``compressor.wkv``),
  FFN ``w1/w2/w3`` (routed FP4 + shared FP8), ``mtp.*.main_proj``;
- passthrough (FLOAT): router ``gate``, all norms, indexer (BF16), engram
  tables (byte-exact), ``embed``/``head`` (BF16), ``hc_*`` / ``attn_sink``
  (F32), the BF16 vision tower, misc small tensors.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from loguru import logger

from ..base_model import BaseLLMModel
from npuslim.core import ModelRegistry

__all__ = ["DeepSeekV41SlimModel"]


@ModelRegistry.register("DeepSeekV41", aliases=["DeepseekV41Flash", "DeepSeekV41Flash"])
class DeepSeekV41SlimModel(BaseLLMModel):
    """DeepSeek-V4.1-Flash adapter for data-free FP4/FP8 -> W4A8 conversion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_type = "LLM"
        self.block_name = "layers"
        self.pre_transformer_module_names = ["embed"]
        self.post_transformer_module_names = ["head", "norm"]
        self.skip_layer_names = [
            # MoE router must stay FLOAT (gating scores)
            "*.ffn.gate",
            # DSA indexer weights (BF16; serving stack hard-codes unquantized)
            "*.attn.indexer.wk",
            "*.attn.indexer.weights_proj",
            # Engram lookup tables stay byte-exact (~100GB each; see plan §P5)
            "*.engram.embed",
        ]

    # ------------------------------------------------------------------
    # metadata (transformers cannot parse deepseek_v41 -> manual parse)
    # ------------------------------------------------------------------

    def prepare_metadata(self) -> None:
        config_path = Path(self.path) / "config.json"
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        text = dict(raw.get("text_config") or {})
        top = {
            key: value
            for key, value in raw.items()
            if key not in ("text_config", "vision_config")
        }
        # flat view: text_config keys take precedence (num_hidden_layers etc.
        # live there for this architecture)
        config = SimpleNamespace(**{**top, **text})
        config.text_config = SimpleNamespace(**text)
        if "vision_config" in raw:
            config.vision_config = SimpleNamespace(**raw["vision_config"])
        self.config = config
        logger.info(
            f"[DeepSeekV41] parsed config.json manually "
            f"(model_type={raw.get('model_type')}, "
            f"layers={getattr(config, 'num_hidden_layers', '?')}, "
            f"nextn={getattr(config, 'num_nextn_predict_layers', 0)})"
        )

        # The checkpoint ships no tokenizer files (serving uses the
        # deepseek_v41 tokenizer mode); tokenizer stays optional — the saver
        # copies auxiliary files from the source directory instead.
        try:
            AutoTokenizer = self._resolve_first_available_class(
                ["AutoTokenizer"], kind="tokenizer"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.path), **self.tokenizer_kwargs
            )
        except Exception as exc:
            logger.warning(
                f"[DeepSeekV41] tokenizer unavailable ({type(exc).__name__}: {exc}); "
                "output will rely on copied auxiliary files"
            )
            self.tokenizer = None

    # ------------------------------------------------------------------
    # MTP layers (stored under mtp.{i}, NOT as extra backbone layer indices)
    # ------------------------------------------------------------------

    @property
    def mtp_layer_count(self) -> int:
        return getattr(self.config, "num_nextn_predict_layers", 0) or 0

    @property
    def mtp_layer_names(self) -> list:
        return [f"mtp.{i}" for i in range(self.mtp_layer_count)]
