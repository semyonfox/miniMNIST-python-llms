"""Regression checks on small synthetic inputs, with no MNIST file access."""
import importlib.util
import os
import re
import io
import struct
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

CODE_DIR = Path(os.environ.get("MINIMNIST_CODE_DIR", Path(__file__).parent))


def load(name):
    path = CODE_DIR / name
    module_name = name.replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class TrainingTests(unittest.TestCase):
    def test_hidden_gradient_uses_pre_update_weights(self):
        for name in ("main.py", "main-deepseek.py", "main-gpt.py", "main_claude.py"):
            with self.subTest(name=name):
                module = load(name)
                weights = np.array([[2.0]])
                biases = np.array([0.0])
                if name == "main-gpt.py":
                    layer = module.Layer.initialize(1, 1)
                    layer.weights[:] = weights
                    layer.biases[:] = biases
                    actual = module.backward_adam(layer, np.array([[3.0]]), np.array([[1.0]]), 0.1, t=1)
                elif name == "main_claude.py":
                    layer = module.Layer(weights, biases, np.zeros_like(weights), np.zeros_like(biases))
                    actual = module.backward_propagation(layer, np.array([[3.0]]), np.array([[1.0]]), 0.1, 0.0, 0.0)
                else:
                    layer = module.Layer(weights, biases)
                    actual = module.backward_propagation(layer, np.array([[3.0]]), np.array([[1.0]]), 0.1)
                np.testing.assert_allclose(actual, [[2.0]])
                if name != "main-gpt.py":
                    np.testing.assert_allclose(layer.weights, [[1.7]])

    def test_adam_weight_gradient_has_one_batch_average(self):
        module = load("main-gpt.py")
        hidden = module.Layer.initialize(1, 1)
        output = module.Layer.initialize(1, 2, is_output=True)
        hidden.weights[:] = 1.0
        hidden.biases[:] = 0.0
        output.weights[:] = [[0.1, -0.1]]
        output.biases[:] = 0.0
        net = module.Network(hidden, output)
        inputs = np.array([[1.0], [2.0]])
        labels = np.array([[1.0, 0.0], [0.0, 1.0]])
        activations = module.leaky_relu(module.forward(hidden, inputs))
        probabilities = module.softmax(module.forward(output, activations))
        expected = activations.T @ (probabilities - labels) / len(inputs) + module.L2_LAMBDA * output.weights.copy()
        module.train(net, inputs, labels, 0.001, 1)
        np.testing.assert_allclose(output.m_w / 0.1, expected, rtol=1e-9, atol=1e-9)

    def test_perplexity_weight_gradient_has_one_batch_average(self):
        module = load("main-perplexity.py")
        module.OUTPUT_SIZE = 2
        net = module.Network(
            module.Layer(np.array([[1.0]]), np.array([0.0])),
            module.Layer(np.array([[0.1, -0.1]]), np.array([0.0, 0.0])),
        )
        inputs = np.array([[1.0], [2.0]])
        labels = np.array([0, 1])
        hidden = module.relu(module.forward(net.hidden, inputs))
        probabilities = module.softmax(module.forward(net.output, hidden))
        expected_gradient = hidden.T @ (probabilities - np.eye(2)[labels]) / len(inputs)
        old_weights = net.output.weights.copy()
        module.train_batch(net, inputs, labels, 0.1)
        np.testing.assert_allclose((old_weights - net.output.weights) / 0.1, expected_gradient)

    def test_adam_timestep_increments_for_each_batch(self):
        module = load("main-gpt.py")
        module.INPUT_SIZE = 1
        module.HIDDEN_SIZE = 1
        module.OUTPUT_SIZE = 2
        module.EPOCHS = 2
        module.BATCH_SIZE = 2
        images = np.array([[1.0], [2.0], [3.0], [4.0]])
        labels = np.array([0, 1, 0, 1])
        observed = []

        def images_loader(path):
            return len(images), images

        def labels_loader(path):
            return len(labels), labels

        def record_train(net, batch_images, one_hot, lr, t):
            observed.append(t)

        with patch.object(module, "load_mnist_images", side_effect=images_loader), \
             patch.object(module, "load_mnist_labels", side_effect=labels_loader), \
             patch.object(module, "train", side_effect=record_train), \
             patch("builtins.print"):
            module.main()
        self.assertEqual(observed, [1, 2, 3, 4])

    def test_adam_second_step_uses_cumulative_bias_correction(self):
        module = load("main-gpt.py")
        layer = module.Layer.initialize(1, 1)
        layer.weights[:] = 2.0
        layer.biases[:] = 0.0
        inputs = np.array([[1.0]])
        output_grad = np.array([[1.0]])

        module.backward_adam(layer, inputs, output_grad, 0.1, t=1)
        first_weight = layer.weights.item()
        module.backward_adam(layer, inputs, output_grad, 0.1, t=2)

        self.assertAlmostEqual(first_weight, 1.9)
        self.assertAlmostEqual(layer.weights.item(), 1.8)

    def test_perplexity_training_and_prediction_use_same_forward_path(self):
        module = load("main-perplexity.py")
        module.OUTPUT_SIZE = 2
        net = module.Network(
            module.Layer(np.array([[1.0]]), np.array([0.0])),
            module.Layer(np.array([[1.0, -1.0]]), np.array([0.0, 0.0])),
        )
        inputs = np.array([[1.0], [2.0]])
        labels = np.array([0, 0])
        hidden = module.relu(module.forward(net.hidden, inputs))
        probabilities = module.softmax(module.forward(net.output, hidden))
        expected = module.cross_entropy_loss(probabilities, labels)
        actual = module.train_batch(net, inputs, labels, 0.0)
        self.assertAlmostEqual(actual, expected)
        np.testing.assert_array_equal(module.predict(net, inputs), np.argmax(probabilities, axis=1))


    def test_each_variant_runs_one_epoch_on_synthetic_idx_files(self):
        images = struct.pack(">IIII", 2051, 4, 1, 2) + bytes([0, 0, 255, 255, 255, 0, 0, 255])
        labels = struct.pack(">II", 2049, 4) + bytes([0, 1, 0, 1])
        files = {
            "train-images.idx3-ubyte": images,
            "train-labels.idx1-ubyte": labels,
            "t10k-images.idx3-ubyte": images,
            "t10k-labels.idx1-ubyte": labels,
        }

        def synthetic_open(path, mode="r", *args, **kwargs):
            if mode != "rb" or path not in files:
                raise AssertionError(f"unexpected file access: {path}")
            return io.BytesIO(files[path])

        for name in ("main.py", "main-deepseek.py", "main-gemini.py", "main-gpt.py", "main-perplexity.py", "main_claude.py"):
            with self.subTest(name=name):
                module = load(name)
                for constant, value in (("INPUT_SIZE", 2), ("HIDDEN_SIZE", 3), ("HIDDEN_SIZE_1", 3), ("HIDDEN_SIZE_2", 2), ("OUTPUT_SIZE", 2), ("BATCH_SIZE", 3), ("EPOCHS", 1)):
                    if hasattr(module, constant):
                        setattr(module, constant, value)
                with patch("builtins.open", side_effect=synthetic_open), patch("builtins.print") as printed:
                    module.main()
                self.assertTrue(printed.called)
                output = " ".join(str(arg) for call in printed.call_args_list for arg in call.args)
                self.assertNotRegex(output.lower(), r"\b(?:nan|inf)\b")
                match = re.search(r"(?:Accuracy|Acc):\s*([0-9.]+)%", output)
                self.assertIsNotNone(match)
                self.assertGreaterEqual(float(match.group(1)), 0.0)
                self.assertLessEqual(float(match.group(1)), 100.0)


if __name__ == "__main__":
    unittest.main()
