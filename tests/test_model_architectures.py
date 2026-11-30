# SPDX-License-Identifier: AGPL-3.0-or-later
"""Focused synthetic tests for stock Heretic 2.1 model coverage.

These tests use small torch modules and fake generation output. No model
weights are downloaded and no tokenizer or chat template is exercised.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.model import (  # noqa: E402
    Model,
    _collapse_flattened_residual_streams,
    check_model_resident,
)


class _Expert(nn.Module):
    def __init__(self, down_proj_name: str):
        super().__init__()
        setattr(self, down_proj_name, nn.Linear(4, 4))


class _SyntheticModel(Model):
    def __init__(self, layers):
        self._layers = nn.ModuleList(layers)

    def get_layers(self):
        return self._layers


def _projection():
    return nn.Linear(4, 4)


class LayerModuleTests(unittest.TestCase):
    def test_deepseek_v4_output_projection_and_shared_experts(self):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.o_b_proj = _projection()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.ModuleList([_Expert("down_proj"), _Expert("down_proj")])
        layer.mlp.shared_experts = nn.Module()
        layer.mlp.shared_experts.down_proj = _projection()

        modules = _SyntheticModel([layer]).get_layer_modules(0)

        self.assertEqual(modules["attn.o_proj"], [layer.self_attn.o_b_proj])
        self.assertEqual(
            modules["mlp.down_proj"],
            [
                layer.mlp.experts[0].down_proj,
                layer.mlp.experts[1].down_proj,
                layer.mlp.shared_experts.down_proj,
            ],
        )

    def test_qwen4_exp_shared_expert(self):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = _projection()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.ModuleList([_Expert("down_proj")])
        layer.mlp.shared_expert = nn.Module()
        layer.mlp.shared_expert.down_proj = _projection()

        modules = _SyntheticModel([layer]).get_layer_modules(0)

        self.assertEqual(modules["attn.o_proj"], [layer.self_attn.o_proj])
        self.assertEqual(
            modules["mlp.down_proj"],
            [layer.mlp.experts[0].down_proj, layer.mlp.shared_expert.down_proj],
        )

    def test_lfm_dense_operator_blocks(self):
        layer = nn.Module()
        layer.conv = nn.Module()
        layer.conv.out_proj = _projection()
        layer.feed_forward = nn.Module()
        layer.feed_forward.w2 = _projection()

        modules = _SyntheticModel([layer]).get_layer_modules(0)

        self.assertEqual(modules["attn.o_proj"], [layer.conv.out_proj])
        self.assertEqual(modules["mlp.down_proj"], [layer.feed_forward.w2])

    def test_lfm_transformer_blocks(self):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.out_proj = _projection()
        layer.feed_forward = nn.Module()
        layer.feed_forward.experts = nn.ModuleList([_Expert("w2"), _Expert("w2")])

        modules = _SyntheticModel([layer]).get_layer_modules(0)

        self.assertEqual(modules["attn.o_proj"], [layer.self_attn.out_proj])
        self.assertEqual(
            modules["mlp.down_proj"],
            [layer.feed_forward.experts[0].w2, layer.feed_forward.experts[1].w2],
        )

    def test_opt_paths_stay_single_and_unchanged(self):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.out_proj = _projection()
        layer.fc2 = _projection()

        modules = _SyntheticModel([layer]).get_layer_modules(0)

        self.assertEqual(modules["attn.o_proj"], [layer.self_attn.out_proj])
        self.assertEqual(modules["mlp.down_proj"], [layer.fc2])

    def test_lfm_blocks_are_reported_together(self):
        dense = nn.Module()
        dense.conv = nn.Module()
        dense.conv.out_proj = _projection()
        dense.feed_forward = nn.Module()
        dense.feed_forward.w2 = _projection()

        transformer = nn.Module()
        transformer.self_attn = nn.Module()
        transformer.self_attn.out_proj = _projection()
        transformer.feed_forward = nn.Module()
        transformer.feed_forward.experts = nn.ModuleList([_Expert("w2")])

        model = _SyntheticModel([dense, transformer])

        self.assertEqual(
            model.get_abliterable_components(), ["attn.o_proj", "mlp.down_proj"]
        )


class ResidualStreamTests(unittest.TestCase):
    @staticmethod
    def _model(hidden_states, config):
        model = object.__new__(Model)
        model.settings = SimpleNamespace(winsorization_quantile=1.0)
        model._heretic_system_role = None
        model.model = SimpleNamespace(config=config)
        outputs = SimpleNamespace(hidden_states=(hidden_states,))
        model.generate = lambda *args, **kwargs: (None, outputs)
        return model

    def test_hyper_connection_streams_are_averaged(self):
        # Shape (prompt, position, stream, component).
        first = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
        last = torch.tensor([[[5.0, 6.0]]])

        residuals = self._model(
            (first, last),
            SimpleNamespace(hidden_size=2),
        ).get_residuals(["synthetic prompt"])

        self.assertEqual(residuals.shape, (1, 2, 2))
        self.assertTrue(torch.equal(residuals, torch.tensor([[[2.0, 3.0], [5.0, 6.0]]])))

    def test_flattened_streams_are_averaged(self):
        # Shape (prompt, position, streams * hidden_size).
        first = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
        last = torch.tensor([[[9.0, 10.0]]])

        residuals = self._model(
            (first, last),
            SimpleNamespace(hidden_size=2, hc_count=2),
        ).get_residuals(["synthetic prompt"])

        self.assertEqual(residuals.shape, (1, 2, 2))
        self.assertTrue(torch.equal(residuals, torch.tensor([[[2.0, 3.0], [9.0, 10.0]]])))

    def test_flattened_streams_use_text_config(self):
        first = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
        last = torch.tensor([[[9.0, 10.0]]])
        config = SimpleNamespace(
            get_text_config=lambda: SimpleNamespace(hidden_size=2, hc_count=2)
        )

        residuals = self._model((first, last), config).get_residuals(["synthetic prompt"])

        self.assertTrue(torch.equal(residuals, torch.tensor([[[2.0, 3.0], [9.0, 10.0]]])))

    def test_standard_hidden_states_are_unchanged(self):
        tensor = torch.randn(1, 1, 4)
        result = _collapse_flattened_residual_streams(
            (tensor,),
            SimpleNamespace(hidden_size=4),
        )

        self.assertIs(result[0], tensor)


class PluginModelHooksTests(unittest.TestCase):
    def test_plugin_residual_mean_requests_the_selected_quantile_without_an_adapter(self):
        model = _SyntheticModel([])
        model.settings = SimpleNamespace(batch_size=1, offload_outputs_to_cpu=False, winsorization_quantile=1.0)
        model._heretic_system_role = True
        model._defer_lora = True
        model.model = SimpleNamespace(config=SimpleNamespace(hidden_size=3))

        def generate(prompts, **options):
            self.assertFalse(options["use_cache"])
            hidden = torch.tensor([[[float(prompts[0]), 1.0, 0.0]]])
            return None, SimpleNamespace(hidden_states=((hidden,),))

        model.generate = generate
        torch.testing.assert_close(model.get_residuals_mean([3, 4], 0.5), torch.tensor([[1.0, 1.0, 0.0]]))

    def test_plugin_logits_use_raw_outputs_in_batch_order(self):
        model = _SyntheticModel([])
        model.settings = SimpleNamespace(batch_size=1, offload_outputs_to_cpu=True)
        model._heretic_system_role = None

        def generate(prompts, **options):
            self.assertTrue(options["output_logits"])
            self.assertFalse(options["use_cache"])
            logits = torch.tensor([[prompts[0], 0.0]])
            return None, SimpleNamespace(logits=(logits,), scores=(torch.full_like(logits, -100.0),))

        model.generate = generate
        torch.testing.assert_close(model.get_logits_batched([1.0, 2.0]), torch.tensor([[1.0, 0.0], [2.0, 0.0]]))

    def test_plugin_module_io_preserves_sparse_experts_and_last_token(self):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.ModuleList([_Expert("down_proj"), _Expert("down_proj")])
        model = _SyntheticModel([layer])
        model.settings = SimpleNamespace(batch_size=1)

        def generate(prompts, **options):
            self.assertFalse(options["use_cache"])
            index = prompts[0]
            layer.mlp.experts[index].down_proj(torch.full((1, 2, 4), float(index)))

        model.generate = generate
        io, = model.get_module_io_batched([0, 1, 0])
        experts = io["mlp.down_proj"]
        torch.testing.assert_close(experts[0][0], torch.zeros(2, 4))
        torch.testing.assert_close(experts[1][0], torch.ones(1, 4))
        self.assertTrue(all(not tensor.requires_grad for pair in experts.values() for tensor in pair))


class ResidencyTests(unittest.TestCase):
    def test_fully_materialized_model_passes(self):
        model = nn.Sequential(nn.Linear(2, 2))

        self.assertIsNone(check_model_resident(model))

    def test_meta_weights_are_rejected_before_editing(self):
        model = nn.Module()
        model.kept = nn.Linear(2, 2)
        model.offloaded = nn.Linear(2, 2, device="meta")

        with self.assertRaises(Exception) as caught:
            check_model_resident(model)

        message = str(caught.exception)
        self.assertIn("2 weights", message)
        self.assertIn("offloaded.weight", message)
        self.assertIn("offloaded to CPU or disk", message)


if __name__ == "__main__":
    unittest.main()
