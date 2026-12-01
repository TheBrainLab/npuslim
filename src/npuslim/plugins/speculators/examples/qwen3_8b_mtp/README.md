# Qwen3-8B MTP

按编号跑。变量说明在仓库根目录的 `README.md`。

第 1 到第 3 步和 `qwen3_8b_dflash` 相同。数据已经生成过时，直接用那份 `DATA_DIR`，从第 4 步开始。评测前先看 `runtime_patches/README.md`。

1. `step1_prepare_responses.sh`：用目标模型重写回复
2. `step2_tokenize.sh`：把对话切成训练样本
3. `step3_hidden_states.sh`：抽取隐状态，最后一层是最终残差
4. `step4_train.sh`：训练 1 层 MTP
5. `step5_eval.sh`：基线和 MTP 评测，起草长度 3
