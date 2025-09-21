import os
os.environ.setdefault("KERAS_BACKEND", "jax")
import json
from pathlib import Path

import jax.numpy as jnp
from keras import callbacks, losses, metrics, optimizers

from dataset import CaptchaSequence
from model import CaptchaModel


class BatchLogger(callbacks.Callback):
    """模仿原先 PyTorch 训练脚本的批次日志输出。"""

    def __init__(self, log_every: int) -> None:
        super().__init__()
        self.log_every = log_every
        self._current_epoch = 0
        self._total_epochs = 0

    def on_train_begin(self, logs=None):
        self._total_epochs = self.params.get("epochs", 0)

    def on_epoch_begin(self, epoch, logs=None):
        self._current_epoch = epoch

    def on_train_batch_end(self, batch, logs=None):
        if batch % self.log_every != 0:
            return
        logs = logs or {}
        loss = logs.get("loss", 0.0)
        digit_acc = logs.get("sparse_categorical_accuracy", 0.0)
        total_batches = self.params.get("steps", "?")
        print(
            f"Epoch {self._current_epoch + 1}/{self._total_epochs} "
            f"| Batch {batch}/{total_batches} "
            f"| Loss: {loss:.4f} "
            f"| digit_accuracy={digit_acc:.3f}"
        )


class PeriodicCheckpoint(callbacks.Callback):
    """每 N 个 epoch 保存一次权重。"""

    def __init__(self, save_dir: Path, every_epochs: int) -> None:
        super().__init__()
        self.save_dir = save_dir
        self.every_epochs = every_epochs
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        epoch_id = epoch + 1
        if epoch_id % self.every_epochs != 0:
            return
        checkpoint_path = self.save_dir / f"check.epoch{epoch_id}.weights.h5"
        self.model.save_weights(checkpoint_path)
        print(f"checkpoint saved : {checkpoint_path}")


def build_dataloader(config: dict) -> CaptchaSequence:
    return CaptchaSequence(
        data_dir=config["train_data_path"],
        batch_size=config["batch_size"],
        characters=config["characters"],
        target_size=(config["resize_height"], config["resize_width"]),
        digit_num=config["digit_num"],
        shuffle=True,
    )


if __name__ == "__main__":
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    train_sequence = build_dataloader(config)

    height = int(config["resize_height"])
    width = int(config["resize_width"])
    digit_num = int(config["digit_num"])
    characters = config["characters"]
    class_num = len(characters) * digit_num
    batch_size = int(config["batch_size"])
    epoch_num = int(config["epoch_num"])
    learning_rate = float(config["learning_rate"])
    model_save_path = Path(config["model_save_path"])
    model_save_path.mkdir(parents=True, exist_ok=True)
    model_name = config["model_name"]

    print(f"resize_height = {height}")
    print(f"resize_width = {width}")
    print(f"train_data_path = {config['train_data_path']}")
    print(f"characters = {characters}")
    print(f"batch_size = {batch_size}")
    print(f"epoch_num = {epoch_num}")
    print(f"digit_num = {digit_num}")
    print(f"class_num = {class_num}")
    print(f"learning_rate = {learning_rate:.6f}")

    model = CaptchaModel(height, width, digit_num, class_num)
    # _dummy = jnp.zeros((1, height, width, 1), dtype=jnp.float32)
    # _ = model(_dummy, training=False)

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    loss_fn = losses.SparseCategoricalCrossentropy(from_logits=True)
    digit_accuracy = metrics.SparseCategoricalAccuracy(name="sparse_categorical_accuracy")

    model.compile(optimizer=optimizer, loss=loss_fn, metrics=[digit_accuracy])

    callbacks_list = [
        BatchLogger(log_every=10),
        PeriodicCheckpoint(save_dir=model_save_path, every_epochs=10),
    ]

    print("Begin training:")
    model.fit(
        train_sequence,
        epochs=epoch_num,
        callbacks=callbacks_list,
        verbose=0,
    )

    final_path = model_save_path / f"{model_name}.weights.h5"
    model.save_weights(final_path)
    print(f"model saved : {final_path}")
