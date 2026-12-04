"""IDX boundary checks using synthetic data only."""

import importlib.util
import io
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

import numpy as np

from idx import load_images, load_labels


# every variant, including new ones, must load data through idx.py
SCRIPTS = tuple(sorted(path.name for path in Path(__file__).parent.glob("main*.py")))


def image_file(count=2, rows=1, cols=2, pixels=b"\x00\xff\xff\x00", magic=2051):
    return struct.pack(">4I", magic, count, rows, cols) + pixels


def label_file(count=2, labels=b"\x00\x09", magic=2049):
    return struct.pack(">2I", magic, count) + labels


def read_from(data, loader):
    with patch("builtins.open", return_value=io.BytesIO(data)):
        return loader("synthetic.idx")


class IdxTests(unittest.TestCase):
    def test_valid_files_are_normalized_and_counted(self):
        count, images = read_from(image_file(), load_images)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(images, [[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(images.dtype, np.float32)
        count, labels = read_from(label_file(), load_labels)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(labels, [0, 9])

    def test_bad_image_files_raise_value_error(self):
        cases = (
            image_file(magic=0),
            image_file()[:15],
            image_file(count=0, pixels=b""),
            image_file(rows=0, pixels=b""),
            image_file(cols=0, pixels=b""),
            image_file(pixels=b"\x00"),
            image_file(pixels=b"\x00" * 5),
        )
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_from(data, load_images)

    def test_bad_label_files_raise_value_error(self):
        cases = (
            label_file(magic=0),
            label_file()[:7],
            label_file(count=0, labels=b""),
            label_file(labels=b"\x00"),
            label_file(labels=b"\x00\x01\x02"),
            label_file(labels=b"\x00\x0a"),
        )
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_from(data, load_labels)

    def test_each_entry_point_rejects_bad_files_before_training(self):
        self.assertGreaterEqual(len(SCRIPTS), 6)
        for name in SCRIPTS:
            with self.subTest(name=name):
                path = Path(__file__).parent / name
                module_name = "idx_test_" + name.replace("-", "_").replace(".", "_")
                spec = importlib.util.spec_from_file_location(module_name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)

                # match the loader's messages so numpy shape errors from training can't pass for them
                for bad_file, data, message in (
                    ("train-images.idx3-ubyte", image_file(magic=0), "invalid image header"),
                    ("train-labels.idx1-ubyte", label_file(labels=b"\x00\x0a"), "invalid label payload"),
                    ("train-labels.idx1-ubyte", label_file(count=1, labels=b"\x00"), "count mismatch"),
                    ("t10k-labels.idx1-ubyte", label_file(count=1, labels=b"\x00"), "count mismatch"),
                ):
                    files = {
                        "train-images.idx3-ubyte": image_file(),
                        "train-labels.idx1-ubyte": label_file(),
                        "t10k-images.idx3-ubyte": image_file(),
                        "t10k-labels.idx1-ubyte": label_file(),
                    }
                    files[bad_file] = data

                    def synthetic_open(filename, mode="r", *args, **kwargs):
                        self.assertEqual(mode, "rb")
                        return io.BytesIO(files[filename])

                    with self.subTest(bad_file=bad_file, data=data), \
                         patch("builtins.open", side_effect=synthetic_open), \
                         self.assertRaisesRegex(ValueError, message):
                        module.main()


if __name__ == "__main__":
    unittest.main()
