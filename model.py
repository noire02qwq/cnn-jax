import os
os.environ.setdefault("KERAS_BACKEND", "jax")
import json
from typing import Tuple

from keras import Model, Sequential
from keras import layers


class CaptchaModel(Model):
    """LeNet-like CNN，用于验证码字符分类。"""

    def __init__(self, height: int, width: int, digit_num: int, class_num: int) -> None:
        super().__init__(name="captcha_cnn")
        if class_num % digit_num != 0:
            raise ValueError(
                "class_num 必须能被 digit_num 整除，"
                "以便均匀分配到每个字符位置。"
            )
        self.digit_num = digit_num
        self.classes_per_digit = class_num // digit_num
        self.input_height = height
        self.input_width = width

        self.conv1 = Sequential(
            [
                layers.Conv2D(32, kernel_size=3, padding="same"),
                layers.LeakyReLU(negative_slope=0.1),
                layers.MaxPooling2D(pool_size=2),
                layers.Dropout(0.25),
            ],
            name="conv_block1",
        )
        self.conv2 = Sequential(
            [
                layers.Conv2D(64, kernel_size=3, padding="same"),
                layers.LeakyReLU(negative_slope=0.1),
                layers.MaxPooling2D(pool_size=2),
                layers.Dropout(0.25),
            ],
            name="conv_block2",
        )
        self.conv3 = Sequential(
            [
                layers.Conv2D(64, kernel_size=3, padding="same"),
                layers.LeakyReLU(negative_slope=0.1),
                layers.MaxPooling2D(pool_size=2),
                layers.Dropout(0.25),
            ],
            name="conv_block3",
        )

        self.flatten = layers.Flatten(name="flatten")
        self.fc1 = Sequential(
            [
                layers.Dense(1024),
                layers.LeakyReLU(negative_slope=0.1),
                layers.Dropout(0.25),
            ],
            name="dense_block1",
        )
        self.fc_mid = Sequential(
            [
                layers.Dense(108),
                layers.LeakyReLU(negative_slope=0.1),
            ],
            name="dense_block2",
        )
        self.fc2 = layers.Dense(class_num, name="logits")
        self.reshape_head = layers.Reshape((digit_num, self.classes_per_digit), name="reshape_output")

    def build(self, input_shape):
        x_shape = input_shape
        self.conv1.build(x_shape)
        x_shape = self.conv1.compute_output_shape(x_shape)
        self.conv2.build(x_shape)
        x_shape = self.conv2.compute_output_shape(x_shape)
        self.conv3.build(x_shape)
        x_shape = self.conv3.compute_output_shape(x_shape)
        self.flatten.build(x_shape)
        x_shape = self.flatten.compute_output_shape(x_shape)
        self.fc1.build(x_shape)
        x_shape = self.fc1.compute_output_shape(x_shape)
        self.fc_mid.build(x_shape)
        x_shape = self.fc_mid.compute_output_shape(x_shape)
        self.fc2.build(x_shape)
        x_shape = self.fc2.compute_output_shape(x_shape)
        self.reshape_head.build(x_shape)
        super().build(input_shape)

    def compute_output_shape(self, input_shape):
        x_shape = self.conv1.compute_output_shape(input_shape)
        x_shape = self.conv2.compute_output_shape(x_shape)
        x_shape = self.conv3.compute_output_shape(x_shape)
        x_shape = self.flatten.compute_output_shape(x_shape)
        x_shape = self.fc1.compute_output_shape(x_shape)
        x_shape = self.fc_mid.compute_output_shape(x_shape)
        x_shape = self.fc2.compute_output_shape(x_shape)
        return self.reshape_head.compute_output_shape(x_shape)

    def call(self, inputs, training: bool = False):
        x = self.conv1(inputs, training=training)
        x = self.conv2(x, training=training)
        x = self.conv3(x, training=training)
        x = self.flatten(x)
        x = self.fc1(x, training=training)
        x = self.fc_mid(x, training=training)
        x = self.fc2(x)
        x = self.reshape_head(x)
        return x

    def build_graph(self) -> Model:
        """辅助函数，用于打印 summary。"""
        dummy_input = layers.Input(shape=(self.input_height, self.input_width, 1))
        return Model(inputs=dummy_input, outputs=self.call(dummy_input))


def build_captcha_model_from_config(config_path: str) -> Tuple[CaptchaModel, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    height = int(config["resize_height"])
    width = int(config["resize_width"])
    digit_num = int(config["digit_num"])
    class_num = len(config["characters"]) * digit_num

    model = CaptchaModel(height, width, digit_num, class_num)
    return model, config


if __name__ == "__main__":
    captcha_model, cfg = build_captcha_model_from_config("config.json")
    print(captcha_model.build_graph().summary())
