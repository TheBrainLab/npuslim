# Qwen3 MTP 评测补丁

训练不依赖这里的文件。这版 vLLM 不能直接加载训出来的 MTP 检查点，评测前要把补丁打进已经安装的 vLLM 和 vLLM-Ascend 包。包的位置由当前 Python 环境决定，下面只写包内的相对路径。

1. 把本目录的 `qwen3_mtp_draft.py` 复制到 `vllm/model_executor/models/qwen3_mtp_draft.py`。
2. 在 `vllm/model_executor/models/registry.py` 增加一行：`"Qwen3MTPForCausalLM": ("qwen3_mtp_draft", "Qwen3MTPForCausalLM")`。
3. 在 `vllm/transformers_utils/configs/speculators/algos.py` 注册 `mtp`，把草稿收成 1 层，架构名设为 `Qwen3MTPForCausalLM`。
4. 在 `vllm/config/speculative.py` 里，`method` 已经是 `mtp` 时直接放行。
5. 在 `vllm_ascend/spec_decode/llm_base_proposer.py` 的 `_maybe_share_lm_head` 里，非 DeepSeek MLA 的 MTP 也要共用目标模型的 `lm_head`。检查点里没有输出头。不共用的话，接受长度会停在 1。
