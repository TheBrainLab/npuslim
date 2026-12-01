# GLM-5.2 DFlash

这是 GLM-5.2 的 DFlash。按编号跑。变量说明在仓库根目录的 `README.md`。

原始模型：https://www.modelscope.cn/models/ZhipuAI/GLM-5.2

再生回复和隐状态用由它量化得到的 W8A8 权重，`QUANTIZATION=ascend`。

1. `step1_prepare_responses.sh`：用目标模型重写回复
2. `step2_tokenize.sh`：把对话切成训练样本
3. `step3_hidden_states.sh`：抽取隐状态，最后一层是最终残差
4. `step4_train.sh`：训练 5 层 DFlash
5. `step5_eval.sh`：基线和 DFlash 评测
