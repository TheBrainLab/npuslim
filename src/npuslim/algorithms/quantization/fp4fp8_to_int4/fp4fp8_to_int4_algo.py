# src/npuslim/algorithms/quantization/fp4fp8_to_int4/fp4fp8_to_int4_algo.py
"""FP4/FP8 -> INT4 (Ascend W4A8) data-free conversion algorithm.

Converts an already-quantized source checkpoint (DeepSeek-V4.1-Flash style
``quant_method: fp8`` + ``weight_block_size`` + ``scale_fmt: ue8m0`` +
``expert_dtype: fp4``) into Ascend ``W4A8_DYNAMIC`` packed artifacts, with no
calibration data and no forward passes:

    FP8-block / packed-FP4  --decode-->  BF16 --per-group RTN--> INT4
                            --pack--> weight / weight_scale / weight_offset
                                      / scale_bias

This is a pure transcode: the source is already low-bit, so the optimal scales
are essentially fixed by the checkpoint and activation-aware calibration can
add nothing (see docs/design/deepseek-v41-fp4fp8-to-int4-plan.md §6).

Non-quantizable tensors (BF16/F32: norms, router gate, engram, vision, ...)
pass through untouched; quantized modules that are explicitly skipped are
dequantized to BF16 so the output stays FLOAT-consistent.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
from loguru import logger

from npuslim.algorithms.quantization.base_quant_algo import BaseQuantizationAlgorithm
from npuslim.algorithms.quantization.fp4fp8_to_int4.decode import (
    _ENGRAM_EMBED_FRAGMENT,
    decode_weight_pair,
)
from npuslim.algorithms.quantization.fp4fp8_to_int4.pack import (
    ROW_PARALLEL_TOKENS,
    pack_w4a8_ascend,
)
from npuslim.algorithms.quantization.fp4fp8_to_int4.quant import quantize_int4_group
from npuslim.core import AlgorithmRegistry

__all__ = ["FP4FP8ToInt4Algorithm"]

#: Companion-scale suffixes accepted after the module base name.  The
#: ModelScope checkpoint uses ``.scale``; HF exports use ``.weight_scale_inv``.
_DEFAULT_SCALE_SUFFIXES = (".scale", ".weight_scale_inv", ".weight_scale", ".scales")


@AlgorithmRegistry.register("FP4FP8ToInt4", aliases=["FP8ToInt4", "W4A8Convert"])
class FP4FP8ToInt4Algorithm(BaseQuantizationAlgorithm):
    """Data-free FP4/FP8 -> W4A8_INT4 weight conversion (streaming, CPU-first)."""

    _TAG = "FP4FP8ToInt4"
    _ASCEND_QUANT_TYPE = "W4A8_DYNAMIC"

    def __init__(
        self,
        group_size: int = 32,
        bits: int = 4,
        act_bits: int = 8,
        quantize_mtp: bool = True,
        row_parallel_patterns: Optional[List[str]] = None,
        scale_suffixes: Optional[List[str]] = None,
        save_backend: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if bits != 4 or act_bits != 8:
            raise NotImplementedError(
                f"FP4FP8ToInt4 only supports W4A8 (bits=4, act_bits=8), "
                f"got bits={bits}, act_bits={act_bits}"
            )
        self.group_size = int(group_size)
        self._quantize_mtp = bool(quantize_mtp)
        self._save_mtp_debug = False
        self._save_backend = save_backend
        self._row_parallel_patterns = tuple(
            row_parallel_patterns or ROW_PARALLEL_TOKENS
        )
        self._scale_suffixes = tuple(scale_suffixes or _DEFAULT_SCALE_SUFFIXES)
        self._stats = {"quantized": 0, "dequantized_skip": 0, "passthrough": 0}

    # ------------------------------------------------------------------
    # chunk processing
    # ------------------------------------------------------------------

    def process_chunk(self, chunk):
        skip = self._set_skip_from_chunk_metadata(chunk)
        tensor_types: Dict[str, str] = chunk.metadata.setdefault("tensor_types", {})
        backend = self.target_backend
        if backend != "npu":
            raise RuntimeError(
                f"[{self._TAG}] only Ascend output is supported "
                f"(set algorithm save_backend: npu), got target_backend={backend!r}"
            )

        for layer in chunk.layers:
            self._process_tensor_dict(
                layer.tensors, prefix=layer.name, skip=skip, tensor_types=tensor_types
            )
        for module in list(chunk.pre_modules) + list(chunk.post_modules):
            self._process_tensor_dict(
                module.tensors, prefix=module.name, skip=skip, tensor_types=tensor_types
            )
        logger.info(
            f"[{self._TAG}] chunk {chunk.chunk_index}: "
            f"quantized={self._stats['quantized']}, "
            f"dequantized_skip={self._stats['dequantized_skip']}, "
            f"passthrough={self._stats['passthrough']}"
        )
        return chunk

    # process_mtp_chunk reuses the same path (task routes MTP LayerInfos here
    # with quantize_mtp=True); the generic layer loop already covers them.
    process_mtp_chunk = process_chunk

    def on_finish(self) -> None:
        self._update_quantization_metadata()

    def _process_tensor_dict(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        prefix: str,
        skip: Iterable[str],
        tensor_types: Dict[str, str],
    ) -> None:
        for rel_name in list(tensors.keys()):
            if not rel_name.endswith(".weight"):
                continue
            base = rel_name[: -len(".weight")]
            full_weight = f"{prefix}.{rel_name}" if prefix else rel_name
            module_name = f"{prefix}.{base}" if prefix else base
            weight = tensors[rel_name]
            scale_name = self._find_companion_scale(tensors, base)

            if not self._is_quantized_storage(weight):
                # Floating weight (BF16/F32): nothing to convert.
                tensor_types[full_weight] = "FLOAT"
                self._stats["passthrough"] += 1
                continue
            if scale_name is None:
                raise ValueError(
                    f"[{self._TAG}] quantized tensor '{full_weight}' "
                    f"(dtype {weight.dtype}) has no companion scale "
                    f"({self._scale_suffixes}) in the same bucket"
                )

            if _ENGRAM_EMBED_FRAGMENT in full_weight:
                # Engram tables stay byte-exact (the serving loader reads the
                # storage dtype off the tensors; FP8+E8M0 is a valid storage).
                # Keep both tensors untouched and typed FLOAT.
                tensor_types[full_weight] = "FLOAT"
                tensor_types[f"{prefix}.{scale_name}"] = "FLOAT"
                self._stats["passthrough"] += 1
                continue

            scale = tensors.pop(scale_name)

            if self.should_skip_name(module_name, skip):
                # Explicitly skipped quantized module -> dequantize to BF16 so
                # the output stays FLOAT-consistent (source scale consumed).
                tensors[rel_name] = decode_weight_pair(full_weight, weight, scale)
                tensor_types[full_weight] = "FLOAT"
                self._stats["dequantized_skip"] += 1
                continue

            w = decode_weight_pair(full_weight, weight, scale)
            q, scales = quantize_int4_group(w, self.group_size)
            packed = pack_w4a8_ascend(q, scales, module_name=module_name)

            tensors[rel_name] = packed["weight"]
            tensors[f"{base}.weight_scale"] = packed["weight_scale"]
            tensors[f"{base}.weight_offset"] = packed["weight_offset"]
            tensors[f"{base}.scale_bias"] = packed["scale_bias"]

            tensor_types[f"{prefix}.{base}.weight"] = self._ASCEND_QUANT_TYPE
            tensor_types[f"{prefix}.{base}.weight_scale"] = "FLOAT"
            tensor_types[f"{prefix}.{base}.weight_offset"] = "FLOAT"
            tensor_types[f"{prefix}.{base}.scale_bias"] = "FLOAT"
            self._stats["quantized"] += 1

        # The NPU saver requires a type for every tensor in the chunk, not just
        # the converted weights. Non-weight tensors (bias/norm/engram scales/
        # hyper-connection scalars) are always kept as FLOAT.
        for rel_name in tensors:
            if rel_name.endswith(".weight"):
                continue
            full_name = f"{prefix}.{rel_name}" if prefix else rel_name
            tensor_types.setdefault(full_name, "FLOAT")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_quantized_storage(weight: torch.Tensor) -> bool:
        if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return True
        if weight.dtype in (torch.int8, torch.uint8):
            return True
        return False

    def _find_companion_scale(
        self, tensors: Dict[str, torch.Tensor], base: str
    ) -> Optional[str]:
        for suffix in self._scale_suffixes:
            name = f"{base}{suffix}"
            if name in tensors:
                return name
        return None

    # ------------------------------------------------------------------
    # metadata
    # ------------------------------------------------------------------

    def _update_quantization_metadata(self) -> None:
        model_config = self._model_config
        if model_config is None:
            return
        if self.target_backend != "npu":
            raise RuntimeError(
                f"[{self._TAG}] only Ascend output is supported, "
                f"got target_backend={self.target_backend!r}"
            )
        model_config.ascend_quant_config = {
            "model_quant_type": self._ASCEND_QUANT_TYPE,
            "group_size": max(self.group_size, 0),
            "quant_layer_types": ["Linear"],
            "include_g_idx": False,
            "has_offset": True,
        }
        # Ascend runtime consumes quant_model_description.json instead.
        if hasattr(model_config, "quantization_config"):
            try:
                delattr(model_config, "quantization_config")
            except Exception:
                pass
        self._mark_model_quantized()
        logger.info(
            f"[{self._TAG}] ascend_quant_config updated "
            f"(model_quant_type={self._ASCEND_QUANT_TYPE}, group_size={self.group_size})"
        )
