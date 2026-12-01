# 算法

这次发布训练并评测了下面四种。输出和目标模型同一分布。

## [DFlash](dflash.md)

一次前向预测一整块草稿 token。Qwen3-8B 和 GLM-5.2 都用了 5 层草稿。

## [Eagle3](eagle3.md)

自回归逐个预测草稿 token。Qwen3-8B 用了 1 层草稿。

## [DSpark](dspark.md)

在 DFlash 上加 Markov 头和置信度头。

## [MTP](mtp.md)

用目标模型的一层解码器做多步预测。Qwen3-8B 没有原生 MTP 权重，训练时从最后一层解码器初始化。

怎么选，看 [选择说明](decision_guide.md)。
