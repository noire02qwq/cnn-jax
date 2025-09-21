# train.py 功能说明

本说明对照 `ex-train.py`，逐段解释 `train.py` 在 Keras + JAX 环境下如何复现原先 PyTorch 训练脚本的流程。

## 整体流程对比

- `ex-train.py` 读取配置、构造 `CaptchaDataset` + `DataLoader`、搭建 `CNNModel`，在 GPU/CPU 上使用 Adam + 交叉熵完成多位验证码训练，并按批次打印损失与准确率，同时定期保存 `state_dict`。
- `train.py` 在同样的流程下改用 `CaptchaSequence` 与 `CaptchaModel`，借助 Keras 内置的交叉熵损失与 `SparseCategoricalAccuracy` 指标实现训练、日志与模型保存，保持与 JAX 后端兼容。

## 数据加载与配置读取（train.py:1-58）

- 入口处打开 `config.json` 读取训练参数，并输出关键配置（尺寸、批量、学习率等）。
- `build_dataloader` 根据配置实例化 `CaptchaSequence`（等价于 `CaptchaDataset` + `DataLoader` 的组合），内部包含批量、打乱与图片预处理逻辑。
- 通过 `Path` 创建模型保存目录，等价于原脚本的 `os.makedirs`。

## 模型与优化器（train.py:60-90）

- 使用 `CaptchaModel` 构建网络结构，与 `CNNModel` 完全一致。
- 借助 `jnp.zeros` 构造一批虚拟输入，并调用一次 `model(dummy)` 来显式创建权重，避免自动构建失败和多输入警告。
- 采用 Keras 内置 `SparseCategoricalCrossentropy(from_logits=True)` 作为损失函数，不再手写多位累加逻辑；输出/标签形状满足该损失默认的逐元素平均策略。
- 优化器改用 `keras.optimizers.Adam(learning_rate)`，与原脚本保持参数一致。

## 指标与日志（train.py:14-49, 92-101）

- 使用现成的 `metrics.SparseCategoricalAccuracy` 统计逐位准确率，满足“直接选用 Keras 中合适的 loss/metrics” 的要求。
- `BatchLogger` 回调在每 10 个 batch 后打印损失与准确率，复现原 PyTorch 脚本的输出风格，但所引用的指标均为 Keras 内置结果。

## 断点保存与最终模型（train.py:51-58, 103-111）

- `PeriodicCheckpoint` 每 10 个 epoch 调用 `model.save_weights()` 输出到 `check.epoch{N}.weights.h5`，对应原代码的 `torch.save()`。
- 训练结束后保存最终权重文件（带 `.weights.h5` 后缀），功能等价于原脚本的 `model_save_name`。

## 训练循环（train.py:103-110）

- `model.fit()` 迭代 `CaptchaSequence`，执行与 PyTorch 双层循环等价的训练步骤；Sequence 自带批量大小与打乱逻辑，由 Keras 自动调度。
- 回调列表包含日志与断点两个功能，等价于原脚本中内层循环的打印与保存操作。

## 差异小结

1. **框架替换**：从 `torch` API 切换为 Keras + JAX，同时完全使用 Keras 内置的交叉熵损失与逐位准确率指标，代码更简洁。
2. **模型构建**：通过一次虚拟前向传播显式创建权重，解决自动构建失败的错误提示。
3. **训练驱动**：`for` 循环 → `model.fit()`，由 Keras 负责批次调度，回调机制替代显式打印与断点逻辑。

经过这些调整，`train.py` 在无 PyTorch 依赖的前提下复刻了 `ex-train.py` 的训练行为，并与现有的 JAX 数据集、模型模块保持一致。
