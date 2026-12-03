"""Algorithm framework for NPUSlim."""

from npuslim.algorithms.base_algo import BaseAlgorithm
from npuslim.algorithms.quantization import BaseQuantizationAlgorithm
from npuslim.core import AlgorithmRegistry

# Lazy registration for algorithms
AlgorithmRegistry.register_lazy(
    "INT8Dynamic",
    ".quantization.int8_dynamic.int8_dynamic_algo",
    aliases=["INT8Dyn", "int8_dyn"],
)
AlgorithmRegistry.register_lazy(
    "GPTQ",
    ".quantization.gptq.gptq_algo",
    aliases=["gptq", "GPTQStepwise", "GPTQExample", "gptq_stepwise"],
)
AlgorithmRegistry.register_lazy(
    "SparseGPT",
    ".quantization.sparsegpt.sparsegpt_algo",
    aliases=["sparsegpt", "sparse_gpt"],
)
AlgorithmRegistry.register_lazy(
    "QuIP",
    ".quantization.quip.quip_algo",
    aliases=["quip"],
)
# A7 Step B：GPTQ + R1 旋转（独立子类，默认关闭，不影响既有 GPTQ 产线）
AlgorithmRegistry.register_lazy(
    "GPTQRotation",
    "npuslim.qad.rotation_quant",
    aliases=["gptq_rotation", "gptq_rot"],
)
# E3：GPTQ + GLM-5.2 残差流旋转折叠（modelslim 复刻 Layer 1 配方，产物可部署）
AlgorithmRegistry.register_lazy(
    "GPTQGlmRotation",
    "npuslim.qad.glm_rotation_quant",
    aliases=["gptq_glm_rotation", "gptq_glmrot"],
)
# FP4/FP8 源 checkpoint -> Ascend W4A8 数据无关转换（DeepSeek-V4.1-Flash 等）
AlgorithmRegistry.register_lazy(
    "FP4FP8ToInt4",
    ".quantization.fp4fp8_to_int4.fp4fp8_to_int4_algo",
    aliases=["FP8ToInt4", "W4A8Convert", "fp4fp8_to_int4"],
)

__all__ = [
    "BaseAlgorithm",
    "BaseQuantizationAlgorithm",
    "AlgorithmRegistry",
]
