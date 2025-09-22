import os
os.environ.setdefault("KERAS_BACKEND", "jax")
from pathlib import Path
from typing import Tuple

import tensorflow as tf


def _list_image_files(data_dir: str) -> Tuple[tf.Tensor, int]:
    path = Path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")
    files = sorted(str(p) for p in path.iterdir() if p.is_file())
    if not files:
        raise ValueError(f"No image files found in directory: {data_dir}")
    return tf.constant(files), len(files)


def _build_lookup_table(characters: str) -> tf.lookup.StaticHashTable:
    keys = tf.constant(list(characters))
    values = tf.range(len(characters), dtype=tf.int32)
    initializer = tf.lookup.KeyValueTensorInitializer(keys, values)
    return tf.lookup.StaticHashTable(initializer, default_value=-1)


def _make_parser(
    target_size: Tuple[int, int],
    digit_num: int,
    characters: str,
):
    table = _build_lookup_table(characters)
    height, width = target_size

    def _parser(path: tf.Tensor):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=1, expand_animations=False)
        image = tf.image.convert_image_dtype(image, tf.float32)
        image = tf.image.resize(image, [height, width])
        image.set_shape([height, width, 1])

        filename = tf.strings.split(path, os.sep)[-1]
        label_str = tf.strings.split(filename, sep="_")[0]
        chars = tf.strings.bytes_split(label_str)
        label = table.lookup(chars)
        label.set_shape([digit_num])
        tf.debugging.assert_equal(
            tf.shape(label)[0],
            digit_num,
            message="Label length does not match digit_num",
        )
        return image, label

    return _parser


def build_dataset(
    data_dir: str,
    characters: str,
    digit_num: int,
    target_size: Tuple[int, int],
    batch_size: int,
    shuffle: bool,
) -> Tuple[tf.data.Dataset, int]:
    file_tensor, total = _list_image_files(data_dir)
    parser = _make_parser(target_size, digit_num, characters)

    ds = tf.data.Dataset.from_tensor_slices(file_tensor)
    if shuffle:
        ds = ds.shuffle(buffer_size=total, reshuffle_each_iteration=True)
    ds = ds.map(parser, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, total


def build_dataset_from_config(config: dict, *, training: bool, batch_size: int = None):
    data_dir = config["train_data_path"] if training else config["test_data_path"]
    batch = batch_size or config["batch_size"]
    target_size = (int(config["resize_height"]), int(config["resize_width"]))
    dataset, total = build_dataset(
        data_dir=data_dir,
        characters=config["characters"],
        digit_num=int(config["digit_num"]),
        target_size=target_size,
        batch_size=int(batch),
        shuffle=training,
    )
    return dataset, total


if __name__ == "__main__":
    import json

    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ds, total = build_dataset_from_config(cfg, training=True)
    print(f"total samples: {total}")
    for images, labels in ds.take(1):
        print("batch images shape:", images.shape)
        print("batch labels shape:", labels.shape)
