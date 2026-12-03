"""Read the image and label IDX files used by MNIST."""

import struct

import numpy as np


def load_images(filename: str) -> tuple[int, np.ndarray]:
    with open(filename, "rb") as file:
        header = file.read(16)
        if len(header) != 16:
            raise ValueError(f"{filename}: truncated image header")
        magic, count, rows, cols = struct.unpack(">4I", header)
        if magic != 2051 or count == 0 or rows == 0 or cols == 0:
            raise ValueError(f"{filename}: invalid image header")

        pixels = file.read()
        if len(pixels) != count * rows * cols:
            raise ValueError(f"{filename}: image payload does not match header")
        images = np.frombuffer(pixels, dtype=np.uint8).reshape(count, rows * cols)
        return count, images.astype(np.float32) / 255.0


def load_labels(filename: str) -> tuple[int, np.ndarray]:
    with open(filename, "rb") as file:
        header = file.read(8)
        if len(header) != 8:
            raise ValueError(f"{filename}: truncated label header")
        magic, count = struct.unpack(">2I", header)
        if magic != 2049 or count == 0:
            raise ValueError(f"{filename}: invalid label header")

        labels = np.frombuffer(file.read(), dtype=np.uint8)
        if len(labels) != count or np.any(labels > 9):
            raise ValueError(f"{filename}: invalid label payload")
        return count, labels


def check_count(image_count: int, label_count: int) -> None:
    if image_count != label_count:
        raise ValueError(f"image/label count mismatch: {image_count} images, {label_count} labels")
