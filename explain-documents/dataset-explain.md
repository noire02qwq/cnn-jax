# dataset.py 功能说明

本说明对照 `ex-dataset.py`，逐段解释新版 `dataset.py` 如何利用 `tf.data.Dataset` 在 Keras + JAX 环境下复现原先 PyTorch 的数据加载流程。

## 整体对应关系

- `ex-dataset.py` 依靠 `torch.utils.data.Dataset`/`DataLoader` 手动遍历目录、读取图片并返回张量。
- 现在的 `dataset.py` 使用 `tf.data.Dataset` 搭建输入管线：先枚举文件，再在 `map` 阶段做图片解码、尺寸调整与标签解析，最终输出批量化的 `tf.Tensor`，Keras 会在 JAX 后端自动转换为 `DeviceArray`。

## 核心构成

- `_list_image_files`（dataset.py:14-23）：读取并排序目标目录下的全部文件路径，返回 `tf.constant` 形式的路径张量及样本总数，等价于旧代码中维护的 `file_list`。
- `_build_lookup_table` 与 `_make_parser`（dataset.py:25-54）：使用 `tf.lookup.StaticHashTable` 将字符映射到索引，`_parser` 函数则负责：
  - 读取并解码图像（灰度、`tf.float32`），利用 `tf.image.resize` 调整大小；
  - 从文件名提取验证码字符串，按字符拆分后查询映射表生成标签；
  - 对标签长度做断言，避免与 `digit_num` 不符。
- `build_dataset`（dataset.py:56-71）：
  - 以文件路径构建 `tf.data.Dataset`；
  - 可选 shuffle；
  - 应用解析函数、`batch` 与 `prefetch`，输出即直接可用于 `model.fit()` 的管线。
- `build_dataset_from_config`（dataset.py:73-83）：读取 `config` 中的目录、尺寸与批次设置，根据 `training=True/False` 返回训练或测试集，并附带样本总数供外部使用。

## 与原实现的主要差异

1. **输入抽象**：由继承 `Sequence` 的手写索引改为 `tf.data` 管线，自动处理随机打乱、并行读取与预取。
2. **张量类型**：输出 `tf.Tensor`，Keras 会在 JAX 后端自动转换为相应的 JAX 数组，无需显式 `jax.numpy` 操作。
3. **标签解析**：通过 `tf.lookup` 在图模式下完成字符到索引的转换，无需 Python 循环或 `py_function`。

整体来看，`dataset.py` 以更少的样板代码复刻了 `ex-dataset.py` 的行为，同时充分利用 `tf.data` 带来的性能优化。EOF
