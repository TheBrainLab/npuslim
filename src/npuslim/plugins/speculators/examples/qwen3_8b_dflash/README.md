# Qwen3-8B DFlash

按编号跑。变量说明在仓库根目录的 `README.md`。

四个 Qwen3-8B 目录的第 1 到第 3 步相同，数据只生成一次。在本目录生成后，Eagle、DSpark、MTP 直接用同一份 `DATA_DIR`，从第 4 步开始。

1. `step1_prepare_responses.sh`：用目标模型重写回复
2. `step2_tokenize.sh`：把对话切成训练样本
3. `step3_hidden_states.sh`：抽取隐状态，最后一层是最终残差
4. `step4_train.sh`：训练 5 层 DFlash
5. `step5_eval.sh`：基线和 DFlash 评测，起草长度 15
