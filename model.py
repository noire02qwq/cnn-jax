import os
os.environ.setdefault("KERAS_BACKEND", "jax")
from typing import Tuple

import tensorflow as tf
from keras import Model, Sequential, layers


class CaptchaModel(Model):
    """LeNet-like CNN for single-digit CAPTCHA recognition."""

    def __init__(
        self,
        height: int,
        width: int,
        digit_num: int,
        class_num: int,
        *,
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__(name="captcha_cnn")
        if class_num % digit_num != 0:
            raise ValueError("class_num must be divisible by digit_num")

        self.height = int(height)
        self.width = int(width)
        self.digit_num = int(digit_num)
        self.class_num = int(class_num)
        self.classes_per_digit = self.class_num // self.digit_num

        self.conv1 = Sequential(
            [
                layers.Conv2D(32, kernel_size=3, padding="same"),
                layers.LeakyReLU(negative_slope=negative_slope),
                layers.MaxPooling2D(pool_size=2),
                layers.Dropout(0.25),
            ],
            name="conv_block1",
        )
        self.conv2 = Sequential(
            [
                layers.Conv2D(64, kernel_size=3, padding="same"),
                layers.LeakyReLU(negative_slope=negative_slope),
                layers.MaxPooling2D(pool_size=2),
                layers.Dropout(0.25),
            ],
            name="conv_block2",
        )
        self.conv3 = Sequential(
            [
                layers.Conv2D(64, kernel_size=3, padding="same"),
                layers.LeakyReLU(negative_slope=negative_slope),
                layers.MaxPooling2D(pool_size=2),
                layers.Dropout(0.25),
            ],
            name="conv_block3",
        )

        self.flatten = layers.Flatten(name="flatten")
        self.fc1 = Sequential(
            [
                layers.Dense(1024),
                layers.LeakyReLU(negative_slope=negative_slope),
                layers.Dropout(0.25),
            ],
            name="dense_block1",
        )
        self.fc_mid = Sequential(
            [
                layers.Dense(108),
                layers.LeakyReLU(negative_slope=negative_slope),
            ],
            name="dense_block2",
        )
        self.fc2 = layers.Dense(self.class_num, name="logits")
        self.reshape_head = layers.Reshape((self.digit_num, self.classes_per_digit), name="reshape_output")

    def call(self, inputs, training: bool = False):
        x = self.conv1(inputs, training=training)
        x = self.conv2(x, training=training)
        x = self.conv3(x, training=training)
        x = self.flatten(x)
        x = self.fc1(x, training=training)
        x = self.fc_mid(x, training=training)
        x = self.fc2(x)
        return self.reshape_head(x)


def build_captcha_model(
    height: int,
    width: int,
    digit_num: int,
    class_num: int,
    *,
    negative_slope: float = 0.1,
) -> CaptchaModel:
    model = CaptchaModel(height, width, digit_num, class_num, negative_slope=negative_slope)
    dummy = tf.zeros((1, height, width, 1), dtype=tf.float32)
    _ = model(dummy, training=False)
    return model


def build_model_from_config(config: dict) -> Tuple[CaptchaModel, dict]:
    height = int(config["resize_height"])
    width = int(config["resize_width"])
    digit_num = int(config["digit_num"])
    class_num = len(config["characters"]) * digit_num
    return build_captcha_model(height, width, digit_num, class_num), config


if __name__ == "__main__":
    import json

    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model, _ = build_model_from_config(cfg)
    model.summary()
