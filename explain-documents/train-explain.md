# train.py 功能说明

本说明对照 `ex-train.py`，逐段解释新版 `train.py` 如何在 Keras + JAX 环境下复现原先的训练流程。

## 整体流程对比

- `ex-train.py`：读取配置、搭建 `CaptchaDataset` + `DataLoader`、实例化 `CNNModel`，用 Adam + 交叉熵训练并定期保存 `state_dict`。
- 新的 `train.py`：
  - 通过 `dataset.build_dataset_from_config` 得到 `tf.data.Dataset` 管线；
  - 使用函数式 `build_captcha_model` 构建网络；
  - 直接调用 `model.fit()` 完成训练、日志输出与断点保存。

## 数据加载（train.py:17-54）

- `build_dataset_from_config(config, training=True)` 返回训练集 `tf.data.Dataset` 及样本总数，内部已完成文件枚举、图片解码、标签解析、shuffle、batch、prefetch 等步骤。
- `describe_config` 输出配置与样本数量，相当于 PyTorch 版本中打印超参数。

## 模型与优化器（train.py:56-73）

- `build_captcha_model` 创建函数式 Keras 模型，结构沿用原先的三段卷积与两段全连接。
- 直接使用 `model.compile` 配置 `SparseCategoricalCrossentropy(from_logits=True)` 和 `SparseCategoricalAccuracy`，无需额外自定义损失/指标；模型实例在构造时即通过零张量完成一次前向，以准备好权重。
- 优化器仍为 `Adam`，学习率读自配置文件。

## 回调与训练（train.py:31-52, 75-88）

- `BatchLogger` 保留批次级日志输出，每 10 个 batch 打印一次损失与逐位准确率。
- `PeriodicCheckpoint` 每 10 个 epoch 调用 `model.save_weights()` 保存为 `<model_name>.epoch{N}.h5`，与原先的 `torch.save` 作用一致。
- `model.fit(train_dataset, epochs=...)` 自动迭代整个 `tf.data` 管线，无需手写双层循环。

## 结果保存（train.py:90-92）

- 训练结束后将最终权重保存到 `<model_save_path>/<model_name>.weights.h5`，对应 PyTorch 版本中的 `model_save_name`。

## 差异小结

1. **输入管线**：`tf.data.Dataset` 替代 `CaptchaSequence`，进一步简化读取与预处理代码。
2. **模型定义**：函数式 Keras 模型无需显式 `build`/虚拟前向，创建即用。
3. **训练循环**：继续依赖 `model.fit()`，但得益于 `tf.data`，批次调度与性能优化由 TensorFlow 框架负责。

整体上，`train.py` 以更少的样板代码复刻了 PyTorch 训练流程，并与新的数据/模型实现保持一致。EOF
