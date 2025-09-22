import os
os.environ.setdefault("KERAS_BACKEND", "jax")
import json
from pathlib import Path
from typing import Tuple

import numpy as np

from dataset import build_dataset_from_config
from model import build_captcha_model


def load_model_from_config(config: dict):
    height = int(config["resize_height"])
    width = int(config["resize_width"])
    digit_num = int(config["digit_num"])
    class_num = len(config["characters"]) * digit_num

    model = build_captcha_model(height, width, digit_num, class_num)

    weights_path = Path(config["test_model_path"]).expanduser()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model.load_weights(str(weights_path))
    return model


def evaluate_model(model, dataset, total_samples: int) -> Tuple[int, float]:
    correct = 0
    for images, labels in dataset:
        images_np = images.numpy()
        labels_np = labels.numpy()
        logits = model(images_np, training=False)
        preds = np.argmax(np.array(logits), axis=-1)
        matches = np.all(preds == labels_np, axis=1)
        correct += int(matches.sum())
    accuracy = correct / total_samples if total_samples else 0.0
    return correct, accuracy


if __name__ == "__main__":
    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"resize_height = {config['resize_height']}")
    print(f"resize_width = {config['resize_width']}")
    print(f"test_data_path = {config['test_data_path']}")
    print(f"characters = {config['characters']}")
    print(f"digit_num = {config['digit_num']}")
    print(f"class_num = {len(config['characters']) * config['digit_num']}")
    print(f"test_model_path = {config['test_model_path']}")
    print("")

    test_dataset, test_samples = build_dataset_from_config(config, training=False, batch_size=1)
    model = load_model_from_config(config)

    correct, accuracy = evaluate_model(model, test_dataset, test_samples)
    print(f"test accuracy = {correct} / {test_samples} = {accuracy:.3f}")
