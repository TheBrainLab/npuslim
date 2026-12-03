# src/npuslim/algorithms/quantization/fp4fp8_to_int4/__init__.py
"""FP4/FP8 -> INT4 (Ascend W4A8) data-free conversion building blocks.

Target source format: DeepSeek-V4.1-Flash style ``quantization_config``
(``quant_method: fp8`` + ``weight_block_size`` + ``scale_fmt: ue8m0`` +
``expert_dtype: fp4``).

Sub-modules:
- ``decode``: FP8-block / packed-FP4 / E8M0 -> BF16 decode (golden-checked
  against msmodelslim and the official checkpoint converter).
- ``quant``: data-free per-group INT4 RTN requantization.
- ``pack``: Ascend W4A8 packed artifact layout (parity-checked against
  ``GPTQQuantLinear._pack_ascend`` and msmodelslim ``w4a8_pack_int4``).
"""

from .decode import decode_fp4_packed, decode_fp8_block, decode_weight_pair
from .pack import pack_w4a8_ascend
from .quant import quantize_int4_group

__all__ = [
    "decode_fp8_block",
    "decode_fp4_packed",
    "decode_weight_pair",
    "quantize_int4_group",
    "pack_w4a8_ascend",
]
