"""Mixed text + image calibration dataset (for multimodal calibration ablation).

Text samples are produced exactly like MixedDomainDataset (same tokenizer and
window), so an ablation isolates the effect of adding image-text samples.

Image samples use the model's AutoProcessor (chat template + image tokens) and
are padded to ``max_seq_length`` so that every batch has a uniform shape.  The
dataset returns the text samples first and the image samples last; use
``shuffle: false`` in the recipe so each batch stays homogeneous (text batches
carry no pixel_values, image batches do).
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from npuslim.core import DatasetRegistry

from .base_dataset import BaseDataset
from .mixed_domain_dataset import MixedDomainDataset


@DatasetRegistry.register(
    "MixedImageText",
    aliases=["ImageTextMixed", "MixedVLM", "VLMCalib"],
)
class MixedImageTextDataset(BaseDataset):
    """Text calibration (N - K samples) + image-text calibration (K samples)."""

    def __init__(
        self,
        *args,
        data_path: Optional[str] = None,
        data_paths: Optional[List[str]] = None,
        image_manifest: Optional[str] = None,
        processor_path: Optional[str] = None,
        image_samples: int = 32,
        seed: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.text_ds = MixedDomainDataset(
            *args,
            data_path=data_path,
            data_paths=data_paths,
            seed=seed,
            **kwargs,
        )
        self.image_manifest = image_manifest
        self.processor_path = processor_path
        self.image_samples = int(image_samples)
        self.seed = int(seed)
        self._build()

    def _load_vlm_processor(self):
        from transformers import AutoProcessor

        if not self.processor_path:
            raise ValueError("MixedImageText requires processor_path for the VLM processor")
        return AutoProcessor.from_pretrained(
            self.processor_path, trust_remote_code=True
        )

    def _build_image_samples(self) -> List[Dict[str, Any]]:
        if self.image_samples <= 0 or not self.image_manifest:
            return []
        import PIL.Image as Image

        proc = self._load_vlm_processor()
        pad_id = proc.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0

        with open(self.image_manifest, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        random.Random(self.seed).shuffle(records)

        samples: List[Dict[str, Any]] = []
        for rec in records[: self.image_samples]:
            image = Image.open(rec["image"]).convert("RGB")
            prompt = rec.get("text") or "Describe this image in detail."
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            out = proc(text=[text], images=[image], return_tensors="pt")

            ids = out["input_ids"]
            att = out["attention_mask"]
            mm = out.get("mm_token_type_ids")
            length = ids.shape[1]
            if length > self.max_length:
                ids = ids[:, : self.max_length]
                att = att[:, : self.max_length]
                if mm is not None:
                    mm = mm[:, : self.max_length]
            elif length < self.max_length:
                n = self.max_length - length
                ids = torch.cat(
                    [ids, torch.full((1, n), pad_id, dtype=ids.dtype)], dim=1
                )
                att = torch.cat(
                    [att, torch.zeros((1, n), dtype=att.dtype)], dim=1
                )
                if mm is not None:
                    mm = torch.cat(
                        [mm, torch.zeros((1, n), dtype=mm.dtype)], dim=1
                    )

            sample = {
                "input_ids": ids,
                "attention_mask": att,
                "pixel_values": out["pixel_values"],
                "image_grid_thw": out["image_grid_thw"],
            }
            if mm is not None:
                sample["mm_token_type_ids"] = mm
            samples.append(sample)
        return samples

    def _build(self) -> None:
        n_text = max(self.num_samples - self.image_samples, 0)
        self.text_ds.num_samples = n_text
        # MixedDomain already loaded its own num_samples; rebuild with the target
        self.text_ds.data = []
        self.text_ds._load_data()

        data = list(self.text_ds.data)
        image_data = self._build_image_samples()
        data.extend(image_data)
        self.data = data
        if image_data:
            from loguru import logger

            logger.info(
                f"MixedImageText: {len(self.text_ds.data)} text + "
                f"{len(image_data)} image samples, window={self.max_length}"
            )
