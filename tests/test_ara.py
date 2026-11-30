import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast import ara as ara_module
from iconoclast.ara import dequantize_base_weight, fit_ara, restore_heretic_ara_factors


def _mean_knn_distance(query, targets, k):
    distances = torch.cdist(query, targets)
    return distances.topk(k, dim=1, largest=False).values.mean()


def _linear(weight, inputs, bias=None, delta=None):
    effective = weight if delta is None else weight + delta
    outputs = inputs @ effective.T
    if bias is not None:
        outputs = outputs + bias
    return outputs


class ARATests(unittest.TestCase):
    def setUp(self):
        # Six warm-color reference prompts and six cool-color contrast prompts.
        # The second hidden dimension is the style axis that separates the groups.
        self.reference = torch.tensor(
            [
                [-1.5, 0.05, 0.10, 0.00],
                [-0.9, -0.05, 0.00, 0.10],
                [-0.3, 0.02, -0.10, 0.00],
                [0.3, -0.02, 0.10, 0.00],
                [0.9, 0.05, 0.00, -0.10],
                [1.5, -0.05, 0.00, 0.00],
            ]
        )
        self.contrast = torch.tensor(
            [
                [-1.5, 2.05, 0.10, 0.00],
                [-0.9, 1.95, 0.00, 0.10],
                [-0.3, 2.02, -0.10, 0.00],
                [0.3, 1.98, 0.10, 0.00],
                [0.9, 2.05, 0.00, -0.10],
                [1.5, 1.95, 0.00, 0.00],
            ]
        )
        self.weight = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.5, 0.5, 0.0, 1.0],
            ]
        )
        self.bias = torch.tensor([0.1, -0.2, 0.05, 0.0])

    def _fit(self, **overrides):
        settings = {
            "bias": self.bias,
            "rank": 2,
            "seed": 7,
            "neighbor_count": 2,
            "preserve_weight": 1.0,
            "steer_weight": 5.0,
            "max_iter": 60,
        }
        settings.update(overrides)
        return fit_ara(self.weight, self.reference, self.contrast, **settings)

    def test_returns_peft_compatible_float_factors_without_touching_weight(self):
        weight_before = self.weight.clone()
        a, b = self._fit(rank=3, max_iter=10)

        self.assertEqual(a.shape, (3, self.weight.shape[1]))
        self.assertEqual(b.shape, (self.weight.shape[0], 3))
        self.assertEqual(a.dtype, torch.float32)
        self.assertEqual(b.dtype, torch.float32)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.isfinite(b).all())
        self.assertGreater(b.abs().sum().item(), 0.0)
        self.assertEqual(b.shape[0], (b @ a).shape[0])
        self.assertEqual(a.shape[1], (b @ a).shape[1])
        self.assertTrue(torch.equal(self.weight, weight_before))

    def test_contrast_moves_toward_reference_while_reference_is_preserved(self):
        a, b = self._fit()
        delta = b @ a

        reference_outputs = _linear(self.weight, self.reference, self.bias)
        contrast_outputs = _linear(self.weight, self.contrast, self.bias)
        new_reference = _linear(self.weight, self.reference, self.bias, delta)
        new_contrast = _linear(self.weight, self.contrast, self.bias, delta)

        initial_distance = _mean_knn_distance(contrast_outputs, reference_outputs, 2)
        final_distance = _mean_knn_distance(new_contrast, reference_outputs, 2)
        reference_change = ((new_reference - reference_outputs) ** 2).mean()

        self.assertLess(final_distance, 0.5 * initial_distance)
        self.assertLess(reference_change, 0.01 * initial_distance**2)

    def test_overcorrection_is_applied(self):
        a, b = self._fit(overcorrection_weight=0.5)
        contrast_outputs = _linear(self.weight, self.contrast, self.bias)
        new_contrast = _linear(self.weight, self.contrast, self.bias, b @ a)

        self.assertTrue(torch.isfinite(new_contrast).all())
        self.assertGreater(
            _mean_knn_distance(new_contrast, contrast_outputs, 2).item(),
            0.0,
        )

    def test_fixed_seed_is_deterministic(self):
        first_a, first_b = self._fit(seed=123, max_iter=20)
        second_a, second_b = self._fit(seed=123, max_iter=20)

        self.assertTrue(torch.equal(first_a, second_a))
        self.assertTrue(torch.equal(first_b, second_b))

    def test_full_rank_mode_preserves_row_magnitudes_and_is_deterministic(self):
        options = {"rank": 4, "max_iter": 12, "steps": 2, "preserve_row_magnitudes": True}
        a, b = self._fit(**options)
        again_a, again_b = self._fit(**options)
        self.assertGreater(torch.linalg.vector_norm(b @ a).item(), 1e-5)
        torch.testing.assert_close(a, again_a, atol=0, rtol=0)
        torch.testing.assert_close(b, again_b, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.linalg.vector_norm(self.weight + b @ a, dim=1),
            torch.linalg.vector_norm(self.weight, dim=1),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_rejects_mismatched_input_shape(self):
        with self.assertRaises(ValueError):
            fit_ara(
                self.weight,
                self.reference[:, :3],
                self.contrast,
                rank=1,
            )

    def test_rejects_wrong_bias_shape(self):
        with self.assertRaises(ValueError):
            fit_ara(
                self.weight,
                self.reference,
                self.contrast,
                bias=torch.zeros(3),
                rank=1,
            )

    def test_rejects_non_finite_inputs(self):
        broken = self.contrast.clone()
        broken[0, 0] = float("nan")

        with self.assertRaises(ValueError):
            fit_ara(self.weight, self.reference, broken, rank=1)

        infinite_weight = torch.full_like(self.weight, float("inf"))
        with self.assertRaises(ValueError):
            fit_ara(infinite_weight, self.reference, self.contrast, rank=1)

    def test_rejects_invalid_neighbor_count(self):
        with self.assertRaises(ValueError):
            fit_ara(
                self.weight,
                self.reference,
                self.contrast,
                rank=1,
                neighbor_count=len(self.reference) + 1,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_factors_stay_on_weight_device(self):
        weight = self.weight.cuda()
        reference = self.reference.cuda()
        contrast = self.contrast.cuda()
        bias = self.bias.cuda()

        a, b = fit_ara(
            weight,
            reference,
            contrast,
            bias=bias,
            rank=2,
            seed=7,
            neighbor_count=2,
            max_iter=10,
        )

        self.assertEqual(a.device.type, "cuda")
        self.assertEqual(b.device.type, "cuda")
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.isfinite(b).all())


class QuantizedBaseWeightTests(unittest.TestCase):
    def setUp(self):
        # Integer-valued weights are exact in bfloat16, so dequantization can
        # reproduce the dense fixture bit for bit.
        self.dense = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        self.quant_state = object()
        self.quantized = SimpleNamespace(
            data=torch.zeros(8, dtype=torch.uint8),
            quant_state=self.quant_state,
        )
        generator = torch.Generator().manual_seed(5)
        self.good_inputs = torch.randn(6, 4, generator=generator)
        self.bad_inputs = torch.randn(6, 4, generator=generator) + 1.5
        self.good_outputs = self.good_inputs @ self.dense.T
        self.bad_outputs = self.bad_inputs @ self.dense.T
        self.settings = SimpleNamespace(
            ara_preserve_row_magnitudes=False,
            ara_learning_rate=1.0,
            ara_iterations=3,
            ara_history_size=10,
            ara_steps=1,
        )
        self.parameters = {
            "neighbor_count": 2,
            "overcorrect_relative_weight": 0.1,
            "preserve_good_behavior_weight": 1.0,
            "steer_bad_behavior_weight": 5.0,
        }

    def _module(self, weight, rank=2):
        out_features, in_features = self.dense.shape
        return SimpleNamespace(
            base_layer=SimpleNamespace(weight=weight, bias=None),
            lora_A={
                "default": SimpleNamespace(
                    weight=torch.nn.Parameter(torch.zeros(rank, in_features))
                )
            },
            lora_B={
                "default": SimpleNamespace(
                    weight=torch.nn.Parameter(torch.zeros(out_features, rank))
                )
            },
        )

    def _restore(self, module, seed=11):
        restore_heretic_ara_factors(
            module,
            (self.good_inputs, self.good_outputs),
            (self.bad_inputs, self.bad_outputs),
            torch.Generator().manual_seed(seed),
            self.settings,
            self.parameters,
        )

    def test_dense_weight_is_detached_float32(self):
        weight = self.dense.clone().requires_grad_(True)
        converted = dequantize_base_weight(weight)

        self.assertEqual(converted.dtype, torch.float32)
        self.assertFalse(converted.requires_grad)
        torch.testing.assert_close(converted, self.dense)

    def test_bitsandbytes_weight_is_dequantized_to_float32(self):
        calls = []

        def fake_dequantize(data, quant_state):
            calls.append((data, quant_state))
            return self.dense.to(torch.bfloat16)

        with patch.object(
            ara_module, "BNB_F", SimpleNamespace(dequantize_4bit=fake_dequantize)
        ):
            converted = dequantize_base_weight(self.quantized)

        self.assertEqual(calls, [(self.quantized.data, self.quant_state)])
        self.assertEqual(converted.dtype, torch.float32)
        torch.testing.assert_close(converted, self.dense)

    def test_quantized_weight_without_bitsandbytes_is_rejected(self):
        with patch.object(ara_module, "BNB_F", None):
            with self.assertRaisesRegex(ImportError, "bitsandbytes is required"):
                dequantize_base_weight(self.quantized)

    def test_restore_fits_quantized_and_dense_base_weights_alike(self):
        quantized_module = self._module(self.quantized)
        dense_module = self._module(self.dense)

        with patch.object(
            ara_module,
            "BNB_F",
            SimpleNamespace(
                dequantize_4bit=lambda data, quant_state: self.dense.clone()
            ),
        ):
            self._restore(quantized_module)
        self._restore(dense_module)

        torch.testing.assert_close(
            quantized_module.lora_A["default"].weight,
            dense_module.lora_A["default"].weight,
            rtol=1e-6,
            atol=1e-7,
        )
        torch.testing.assert_close(
            quantized_module.lora_B["default"].weight,
            dense_module.lora_B["default"].weight,
            rtol=1e-6,
            atol=1e-7,
        )


if __name__ == "__main__":
    unittest.main()
