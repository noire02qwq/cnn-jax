# test.py 功能说明

本说明对照 `ex-test.py`，逐段解释新版 `test.py` 如何在 Keras + JAX 环境下复现原先 PyTorch 的测试流程。

## 整体流程对比

- `ex-test.py`：构造 `CaptchaDataset` + `DataLoader`，载入 `CNNModel` 权重，循环每个样本比对预测结果。
- 新的 `test.py`：
  - 复用 `dataset.build_dataset_from_config(config, training=False)` 输出的 `tf.data.Dataset`（按顺序、`batch_size=1`）；
  - 调用 `build_captcha_model`（返回子类化的 `CaptchaModel` 实例）并直接 `load_weights` 载入 `.weights.h5` 权重；
  - 遍历数据集计算整串验证码是否匹配并统计准确率。

## 数据加载（test.py:20-24）

- 因为训练和测试共用 `tf.data` 管线，测试脚本只需指定 `training=False` 和 `batch_size=1` 即可获得逐样本迭代的数据集，无需再维护自定义 `Sequence`。

## 模型加载（test.py:12-22, 26-33）

- `load_model_from_config` 根据配置创建与训练阶段相同的模型，并直接 `load_weights`。
- 子类化模型在 `build_captcha_model` 中通过一次零张量前向初始化权重，无需额外手动触发。
- 若权重文件不存在，立即抛出 `FileNotFoundError`，提示具体路径。

## 推理与指标（test.py:35-47）

- `evaluate_model` 循环遍历 batched 数据集：
  - 将输入、标签转换为 NumPy 数组；
  - 调用模型得到 logits，并用 `np.argmax` 逐字符取预测；
  - 使用 `np.all` 判断整串是否完全匹配，累计正确样本数。
- 输出结果仍为 “正确数量 / 总样本数 = 精度”，与 PyTorch 版本一致。

## 主程序（test.py:49-63）

- 负责打印配置详情、构造数据集与模型，并调用 `evaluate_model` 给出最终测试准确率。

## 差异小结

1. **数据管线统一**：训练与测试都使用 `tf.data.Dataset`，无需维护两套 `Sequence`/`DataLoader` 逻辑。
2. **模型加载更简洁**：子类化模型直接 `load_weights`，所需权重已在 `build_captcha_model` 中初始化。
3. **推理实现仍直观**：虽改用 NumPy 进行比对，但整体流程与 PyTorch 循环等价，易于核对结果。

通过上述改写，`test.py` 以更少的样板代码完成与 PyTorch 版本同等的评估逻辑，完全适配 Keras + JAX 的新数据与模型实现。EOF
