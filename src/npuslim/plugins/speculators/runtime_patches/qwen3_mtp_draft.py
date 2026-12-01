# Loads a Speculators Qwen3 MTP draft: one decoder layer plus the
# token/hidden fusion used during training.

from collections.abc import Iterable

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix


class Qwen3MTPDraftModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, config, prefix: str = "") -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.token_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_proj = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            prefix=maybe_prefix(prefix, "input_proj"),
            return_bias=False,
        )
        # Keep the draft attention cache off the target's layer 0.
        layer_id = vllm_config.model_config.get_total_num_hidden_layers()
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    config=config,
                    cache_config=vllm_config.cache_config,
                    prefix=maybe_prefix(prefix, f"layers.{layer_id}"),
                )
            ]
        )
        self.final_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        fused = self.input_proj(
            torch.cat(
                [
                    self.token_layernorm(inputs_embeds),
                    self.hidden_layernorm(hidden_states),
                ],
                dim=-1,
            )
        )
        hidden, residual = self.layers[0](positions, fused, None)
        hidden, _ = self.final_layernorm(hidden, residual)
        return hidden


class Qwen3MTPForCausalLM(nn.Module):
    # The checkpoint has no lm_head. The proposer must use the target head.
    has_own_lm_head = False
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.model = Qwen3MTPDraftModel(
            vllm_config, config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        renamed = []
        for name, weight in weights:
            if name.startswith("mtp_layers.0."):
                rest = name[len("mtp_layers.0.") :]
                if rest.startswith(
                    ("self_attn.", "mlp.", "input_layernorm.", "post_attention_layernorm.")
                ):
                    name = "model.layers.0." + rest
                else:
                    name = "model." + rest
            renamed.append((name, weight))
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            renamed,
            mapper=WeightsMapper(
                orig_to_new_substr={
                    "embed_tokens.": None,
                    "lm_head.": None,
                },
                orig_to_new_stacked={
                    ".q_proj": (".qkv_proj", "q"),
                    ".k_proj": (".qkv_proj", "k"),
                    ".v_proj": (".qkv_proj", "v"),
                    ".gate_proj": (".gate_up_proj", 0),
                    ".up_proj": (".gate_up_proj", 1),
                },
            ),
        )
