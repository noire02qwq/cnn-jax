# model.py 功能说明

本说明对照 `ex-model.py`，逐段解释 `model.py` 如何使用 Keras + JAX 后端复现原先基于 PyTorch 的 LeNet-5 风格验证码识别网络。

## 整体架构对比

- `ex-model.py` 基于 `torch.nn.Module`，串联 3 个卷积块和 2 个全连接层（ReLU 激活），最终 reshape 为 `(batch, digit_num, class_num_per_digit)` 输出。
- `model.py` 则继承 `keras.Model`，在保持层级结构的情况下改用 `LeakyReLU` 激活，并新增一个 108 维全连接层，通过 `keras.layers` 构建卷积/池化/Dropout/全连接层，在末尾用 `Reshape` 实现相同的输出形状，以兼容 Keras 在 JAX 后端的训练。

## 构造函数（model.py:13-57）

- 参数与 PyTorch 版本一致：输入图像高、宽、验证码字符数 `digit_num`、总类别数 `class_num`。
- 新增校验：确保 `class_num` 能整除 `digit_num`，否则无法平均分配到每个字符位置。
- 卷积块 `conv1/conv2/conv3`：
  - 与 `ex-model.py` 中 `nn.Sequential` 的配置一一对应，但激活函数切换为 `LeakyReLU(negative_slope=0.1)`，以降低神经元死亡风险（Conv2D → LeakyReLU → MaxPool2D → Dropout）。
  - 保持通道数、核大小、padding、池化比例不变，确保特征图尺寸变化相同。
- 全连接层 `fc1`、`fc_mid`、`fc2`：
  - `fc1` 仍为 1024 个神经元，但改用 `LeakyReLU` 并保留 Dropout；
  - 新增 `fc_mid`（108 个神经元 + LeakyReLU），位于 `fc1` 之后，为输出层提供更细粒度的抽象空间；
  - `fc2` 输出 `class_num`，与原模型一致。
- `reshape_head`：使用 `layers.Reshape` 将最终输出整理为 `(digit_num, classes_per_digit)`，等价于 PyTorch 中的 `view` 操作。

## 构建流程（model.py:59-78）

- 新增自定义 `build`，按顺序为每个子层调用 `build/compute_output_shape`，确保显式创建权重，避免模型在 JAX 后端自动构建失败。
- `compute_output_shape` 基于各子层的输出尺寸推导出最终形状 `(batch, digit_num, classes_per_digit)`，便于后续推断。

## 前向传播（model.py:80-88）

- 与 PyTorch `forward` 完全对应：依次经过三个卷积块（含 LeakyReLU）、展平、`fc1`、新增的 `fc_mid`、输出层，最后 reshape。
- Dropout 在训练阶段自动启用，与 `nn.Dropout` 行为一致，同时 LeakyReLU(negative_slope=0.1) 保持梯度流动，并避免旧版 `alpha` 参数的弃用警告。

## 辅助函数 `build_graph`（model.py:90-94）

- 由于 Keras 子类模型需要显式构建以打印结构，引入 `build_graph` 创建一个形状为 `(height, width, 1)` 的输入张量，返回可用于 `summary()` 的函数式模型。

## 配置加载与主入口（model.py:96-111）

- `build_captcha_model_from_config`：读取 `config.json`，按配置实例化 `CaptchaModel`，与 `ex-model.py` 中的主函数逻辑相同。
- `__main__` 中调用 `build_graph().summary()` 打印模型概述，对应原来 `print(model)` 查看结构的行为。

## 差异汇总

1. **框架迁移**：`Module` → `keras.Model`，同时统一改用 `LeakyReLU` 激活并在全连接部分加入 108 维中间层。
2. **输出 reshape**：Keras 中使用显式 `Reshape` 层，与 PyTorch `view` 等价，仍得到每位字符的 logits。
3. **构建与打印**：Keras 子类模型需先构建计算图才能 `summary()`，因此新增 `build_graph` 辅助函数；功能与原 `print(model)` 一致。

通过上述改写，`model.py` 在不依赖 PyTorch 的前提下完全复刻了 `ex-model.py` 的网络结构，可直接用于 Keras + JAX 的训练流程。
