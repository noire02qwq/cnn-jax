import os
os.environ.setdefault("KERAS_BACKEND", "jax")
import json
import math
import random
from typing import List, Tuple

import jax.numpy as jnp
from PIL import Image
from keras.utils import Sequence

class CaptchaSequence(Sequence):
    """Keras Sequence 数据读取器，使用 jax.numpy 输出张量。"""

    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        characters: str,
        target_size: Tuple[int, int],
        digit_num: int,
        shuffle: bool = True,
        dtype: str = "float32",
    ) -> None:
        self.file_list: List[str] = []
        for file_name in os.listdir(data_dir):
            path = os.path.join(data_dir, file_name)
            if os.path.isfile(path):
                self.file_list.append(path)
        if not self.file_list:
            raise ValueError(f"No image files found in directory: {data_dir}")

        self.file_list.sort()
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.target_height = int(target_size[0])
        self.target_width = int(target_size[1])
        self.digit_num = int(digit_num)
        if isinstance(dtype, str):
            if not hasattr(jnp, dtype):
                raise ValueError(f"Unknown dtype: {dtype}")
            self.dtype = getattr(jnp, dtype)
        else:
            self.dtype = dtype

        self.char2int = {char: idx for idx, char in enumerate(characters)}

        self.indexes = list(range(len(self.file_list)))
        if self.shuffle:
            random.shuffle(self.indexes)

    def __len__(self) -> int:
        return math.ceil(len(self.file_list) / self.batch_size)

    def __getitem__(self, index: int):
        start = index * self.batch_size
        end = min(start + self.batch_size, len(self.file_list))
        batch_indexes = self.indexes[start:end]
        batch_paths = [self.file_list[i] for i in batch_indexes]

        images: List[jnp.ndarray] = []
        labels: List[List[int]] = []
        for file_path in batch_paths:
            with Image.open(file_path) as image:
                image = image.convert("L")
                image = image.resize((self.target_width, self.target_height))
                image_array = jnp.asarray(image, dtype=self.dtype)
                image_array = image_array / jnp.array(255.0, dtype=image_array.dtype)
                image_array = jnp.expand_dims(image_array, axis=-1)
                images.append(image_array)

            label_str = os.path.basename(file_path).split("_")[0]
            if len(label_str) != self.digit_num:
                raise ValueError(
                    f"Label length mismatch for {file_path}: expected {self.digit_num}, got {len(label_str)}"
                )

            label_ints = []
            for char in label_str:
                if char not in self.char2int:
                    raise KeyError(f"Character '{char}' not in characters mapping")
                label_ints.append(self.char2int[char])
            labels.append(label_ints)

        batch_images = jnp.stack(images, axis=0)
        batch_labels = jnp.asarray(labels, dtype=jnp.int32)
        return batch_images, batch_labels

    def on_epoch_end(self) -> None:
        if self.shuffle:
            random.shuffle(self.indexes)


def build_captcha_sequence_from_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    sequence = CaptchaSequence(
        data_dir=config["train_data_path"],
        batch_size=config["batch_size"],
        characters=config["characters"],
        target_size=(config["resize_height"], config["resize_width"]),
        digit_num=config["digit_num"],
        shuffle=True,
    )
    return sequence, config


if __name__ == "__main__":
    data_sequence, cfg = build_captcha_sequence_from_config("config.json")

    # for epoch in range(cfg["epoch_num"]):
    for epoch in range(0, 10):
        print(f"epoch = {epoch}")
        for batch_idx in range(len(data_sequence)):
            batch_images, batch_labels = data_sequence[batch_idx]
            print(f"batch_idx = {batch_idx} label = {batch_labels}")
        data_sequence.on_epoch_end()
