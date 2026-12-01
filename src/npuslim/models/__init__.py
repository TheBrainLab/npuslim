from npuslim.core import ModelRegistry

ModelRegistry.register_lazy("Qwen3", ".qwen3", aliases=["Qwen3Model"])
ModelRegistry.register_lazy(
    "Qwen3VL",
    ".qwen3_vl",
    aliases=["Qwen3VLModel", "Qwen3VLMoe", "Qwen3VLMoeModel"],
)
ModelRegistry.register_lazy(
    "Qwen3_5",
    ".qwen3_5",
    aliases=[
        "Qwen3_5Model",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_8",
        "Qwen38",
    ],
)
ModelRegistry.register_lazy(
    "Qwen4Exp",
    ".qwen4_exp",
    aliases=[
        "Qwen4ExpModel",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    ],
)
ModelRegistry.register_lazy("OPT", ".opt", aliases=["OPTModel"])
ModelRegistry.register_lazy("GLM5", ".glm5", aliases=["Glm5Model", "GlmMoeDsa"])
ModelRegistry.register_lazy(
    "DeepSeekV41",
    ".deepseek_v41",
    aliases=["DeepseekV41Flash", "DeepSeekV41Flash"],
)
ModelRegistry.register_lazy(
    "GLM5Next",
    ".glm5_next",
    aliases=[
        "Glm5Next",
        "Glm5NextForConditionalGeneration",
        "Glm5NextModel",
        "GLM53Flash",
    ],
)
