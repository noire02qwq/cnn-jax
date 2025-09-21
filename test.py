import os
os.environ.setdefault("KERAS_BACKEND", "jax")
import json
from pathlib import Path

import jax.numpy as jnp
from keras import ops

from dataset import CaptchaSequence
from model import CaptchaModel


def build_test_sequence(config: dict) -> CaptchaSequence:
    return CaptchaSequence(
        data_dir=config["test_data_path"],
        batch_size=1,
        characters=config["characters"],
        target_size=(config["resize_height"], config["resize_width"]),
        digit_num=config["digit_num"],
        shuffle=False,
    )


def load_model_from_config(config: dict) -> CaptchaModel:
    height = int(config["resize_height"])
    width = int(config["resize_width"])
    digit_num = int(config["digit_num"])
    class_num = len(config["characters"]) * digit_num
    model = CaptchaModel(height, width, digit_num, class_num)

    weights_path = Path(config["test_model_path"]).expanduser()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    _ = model(jnp.zeros((1, height, width, 1), dtype=jnp.float32), training=False)
    model.load_weights(str(weights_path))
    return model

def evaluate_model(model: CaptchaModel, test_sequence: CaptchaSequence) -> float:
    correct = 0
    total = 0
    for idx in range(len(test_sequence)):
        images, labels = test_sequence[idx]
        logits = model(images, training=False)
        predictions = ops.argmax(logits, axis=-1)
        is_match = jnp.all(jnp.asarray(predictions) == jnp.asarray(labels))
        correct += int(is_match)
        total += 1
    if total == 0:
        return 0.0
    return correct / total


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

    test_sequence = build_test_sequence(config)
    model = load_model_from_config(config)

    accuracy = evaluate_model(model, test_sequence)
    right = int(round(accuracy * len(test_sequence)))
    print(
        f"test accuracy = {right} / {len(test_sequence)} = {accuracy:.3f}"
    )
