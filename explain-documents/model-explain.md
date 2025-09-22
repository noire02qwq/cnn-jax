# model.py 功能说明

本说明对照 `ex-model.py`，逐段解释新版 `model.py` 如何在 Keras + JAX 环境下延续原先基于 PyTorch 的 LeNet-5 风格验证码识别网络。

## 整体架构对比

- `ex-model.py` 基于 `torch.nn.Module`，串联 3 个卷积块和 2 个全连接层（ReLU 激活），最后 reshape 为 `(batch, digit_num, class_num_per_digit)`。
- 现在的 `model.py` 重新采用 Keras 子类化方式：定义 `CaptchaModel(Model)`，在 `__init__` 中集中声明各层，`call` 方法实现前向传播，整体结构仍为三段卷积池化 + 两段全连接。

## 构造函数（model.py:15-56）

- 参数与 PyTorch 版本一致：输入尺寸、验证码位数及总类别数，并校验 `class_num` 与 `digit_num` 的整除关系。
- 在 `__init__` 中分别创建四个阶段：
  - `conv_block1/2/3`：每段均为 `Conv2D → LeakyReLU → MaxPooling2D → Dropout` 的 `Sequential`，与原 PyTorch 模块一一对应；
  - `flatten`：扁平化卷积输出；
  - `dense_block1`：`Dense(1024)` + LeakyReLU + Dropout；
  - `dense_block2`：`Dense(108)` + LeakyReLU；
  - 末尾单独的 `Dense(class_num)` 与 `Reshape((digit_num, classes_per_digit))` 生成每位字符 logits。

## 前向传播（model.py:58-78）

- `call` 函数严格按照层定义顺序完成卷积特征提取与全连接分类，同时在 Dropout 层传入 `training` 标志，保持与 PyTorch 训练/推理时的行为一致。

## 构建辅助（model.py:81-102）

- `build_captcha_model` 负责实例化 `CaptchaModel` 并用一批零张量触发前向传播，确保权重在使用前就已创建（方便后续 `load_weights`）。
- `build_model_from_config` 读取 `config.json` 中的尺寸与字符集设置，直接返回已经构建好的模型对象。

## 与原实现的主要差异

1. **激活函数**：仍使用 `LeakyReLU(negative_slope=0.1)` 替代 ReLU，以减少神经元“死亡”现象。
2. **辅助层组织**：虽然改回子类写法，但每个卷积块/全连接块的层次与 PyTorch 版本完全一致。
3. **权重初始化**：通过零张量前向一次性构建权重，避免此前需要自定义 `build()` 的繁琐步骤，也便于 `load_weights`。

综上，`model.py` 保留了“按层声明 + 子类化”带来的条理性，同时与新的 `tf.data` 管线、训练/测试脚本保持完全兼容。EOF
