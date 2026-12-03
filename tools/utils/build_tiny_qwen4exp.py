"""Build a tiny Qwen4Exp checkpoint with the real Flash-Next layout.

The tiny model keeps the real vocab/tokenizer so calibration token ids stay in
range, but shrinks layers/experts/hidden/vision and the PLE table.  The PLE
embedding is split into row shards exactly like the production checkpoint so
the adapter's concatenation/CPU-offload path is exercised.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration

SRC = Path(os.environ.get("QWEN4EXP_SRC", "/path/to/Qwen3.8-Flash-Next"))
OUT = Path(os.environ.get("QWEN4EXP_TINY_OUT", "/path/to/tiny_qwen4exp"))
NUM_LAYERS = 4
SPLIT_PARTS = 4


def build_config() -> Qwen4ExpConfig:
    raw = json.loads((SRC / "config.json").read_text())
    tc = raw["text_config"]
    tc.update(
        {
            "num_hidden_layers": NUM_LAYERS,
            "layer_types": tc["layer_types"][:NUM_LAYERS],
            "hidden_size": 128,
            "head_dim": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "hc_count": 4,
            "hc_lowrank": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "indexer_head_dim": 32,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_budget": 8,
            "indexer_compress_ratio": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "ngram_size": 3,
            "ngram_vocab_size_base": 1000,
            "make_ngram_vocab_size_divisible_by": 8,
            "split_ngram_parts": SPLIT_PARTS,
            "ple_embed_dim": 128,
            "ple_conv_kernel_size": 4,
            "ple_layer_ids": [2],
            "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 4096,
            "rope_parameters": {
                **tc["rope_parameters"],
                "rope_theta": 10000000,
            },
        }
    )
    tc["mtp"] = {**tc.get("mtp", {}), "layer_types": ["full_attention"]}
    raw["vision_config"].update(
        {
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 128,
            "num_position_embeddings": 256,
            "deepstack_visual_indexes": [],
        }
    )
    return Qwen4ExpConfig.from_dict(raw)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = build_config()
    print("building tiny model ...", flush=True)
    model = Qwen4ExpForConditionalGeneration(config)
    model = model.to(torch.bfloat16).eval()

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    ple_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    if ple_key in sd:
        weight = sd.pop(ple_key)
        rows = weight.shape[0] // SPLIT_PARTS
        assert rows * SPLIT_PARTS == weight.shape[0], weight.shape
        for i in range(SPLIT_PARTS):
            sd[
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
                f"shard_{i}.weight"
            ] = weight[i * rows : (i + 1) * rows].contiguous()
        print(f"split PLE {tuple(weight.shape)} -> {SPLIT_PARTS} x {rows} rows", flush=True)

    # Two shards so the loader's index path is exercised.
    names = sorted(sd)
    mid = len(names) // 2
    groups = [names[:mid], names[mid:]]
    weight_map = {}
    total = 0
    for idx, group in enumerate(groups, start=1):
        fname = f"model-{idx:05d}-of-{len(groups):05d}.safetensors"
        tensors = {n: sd[n] for n in group}
        save_file(tensors, str(OUT / fname), metadata={"format": "pt"})
        for n in group:
            weight_map[n] = fname
            total += sd[n].numel() * sd[n].element_size()
    (OUT / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )

    config.save_pretrained(OUT)
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "generation_config.json",
        "configuration.json",
    ]:
        src = SRC / name
        if src.exists():
            shutil.copy2(src, OUT / name)
    print(f"wrote tiny checkpoint to {OUT}", flush=True)


if __name__ == "__main__":
    main()
