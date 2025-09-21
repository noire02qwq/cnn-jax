# dataset.py 功能说明

本说明对照 `ex-dataset.py`，逐段解释 `dataset.py` 如何在 Keras + JAX 场景下完成相同的数据加载逻辑。

## 整体对应关系

- `ex-dataset.py` 使用 `torch.utils.data.Dataset`/`DataLoader`，在 `__getitem__` 中读图、预处理并输出 PyTorch 张量。
- `dataset.py` 改写为继承 `keras.utils.Sequence` 的 `CaptchaSequence`，在 `__getitem__` 中读图、预处理并输出 JAX 张量，以便 Keras 在 JAX 后端训练时直接取用。

## `CaptchaSequence` 构造函数（dataset.py:15-45）

- 功能与 `CaptchaDataset.__init__` 等价：遍历数据目录，记录图片路径列表，并创建字符到索引的映射 `char2int`。
- 额外处理：
  - 将批量大小、目标分辨率、验证码长度显式转为 `int`。
  - 根据传入的 `dtype` 解析出 JAX 支持的类型，确保后续 `jnp.asarray` 正确生成 `DeviceArray`。
  - 使用 `random.shuffle` 维护索引顺序，替换 PyTorch 中由 DataLoader 自动完成的随机打乱。

## 数据长度接口（dataset.py:47-48）

- 与 `CaptchaDataset.__len__` 相同，返回样本总数与批量的整除上界，供 `Sequence` 推断步数。

## 取样接口 `__getitem__`（dataset.py:50-87）

- 与 `CaptchaDataset.__getitem__` 对齐，核心步骤如下：
  - 根据批次索引切片 `self.indexes`，取得当次迭代所需的文件路径。
  - 读取图片：使用 PIL 转为灰度、调整到 `resize_width/resize_height`，再通过 `jnp.asarray` 生成 JAX 张量，除以 255.0 完成归一化，并扩展出通道维度（等效于 PyTorch `transforms.ToTensor()` 做的处理）。
  - 解析标签：从文件名取出下划线前的字符串，逐字查表得到整型列表，与原实现相同。
  - 批处理输出：使用 `jnp.stack` 和 `jnp.asarray` 组合成 `(batch_images, batch_labels)`，分别对应模型输入与标签张量。

## 迭代结束回调（dataset.py:89-91）

- 替代 PyTorch DataLoader 的 `shuffle=True` 行为，在每个 epoch 完成后再次随机打乱索引顺序。

## 工具函数（dataset.py:94-106）

- `build_captcha_sequence_from_config` 仿照 `ex-dataset.py` 的主流程：读取 `config.json`，根据配置实例化 `CaptchaSequence`，并返回序列与配置。

## 演示入口（dataset.py:109-117）

- 与 `ex-dataset.py` 的演示循环等价：
  - 通过 `Sequence` 索引获取每个 batch，打印批次序号与对应标签，以确认数据读取无误。
  - 每个 epoch 后调用 `on_epoch_end`，保持随机顺序更新。

## 与原实现的主要差异

1. **框架接口差异**：由 `Dataset/DataLoader` 切换为 `Sequence`，但 `__len__`/`__getitem__` 的语义保持一致。
2. **张量库替换**：使用 `jax.numpy` (`jnp`) 生成张量，满足 JAX 后端的训练需求；输出仍然是浮点归一化图像与整型标签。
3. **随机打乱策略**：原来由 `DataLoader` 内置完成，现在通过本地维护的索引和 `random.shuffle` 实现同样效果。

通过上述调整，`dataset.py` 在不依赖 PyTorch 的情况下复刻了 `ex-dataset.py` 的全部数据加载能力，并满足 Keras + JAX 的使用场景。
