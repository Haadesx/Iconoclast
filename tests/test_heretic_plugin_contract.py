# SPDX-License-Identifier: AGPL-3.0-or-later

import importlib.metadata
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from optuna.study import StudyDirection
from optuna.trial import FixedTrial
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = Path(__file__).resolve().parent / "plugins"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PLUGIN_DIR))

from heretic.config import (  # noqa: E402
    ModifierConfig,
    QuantizationMethod,
    ScorerConfig,
    SingleDatasetSpecification,
    Settings,
)
from heretic.evaluator import Evaluator  # noqa: E402
from heretic.modifier import Modifier  # noqa: E402
from heretic.plugin import Context, load_plugin  # noqa: E402
from heretic.scorer import Score, Scorer  # noqa: E402
from heretic.utils import Prompt, generate_config_toml  # noqa: E402
import stock_contract_plugin  # noqa: E402


class FakeModel:
    """Small stand-in for the native model; no checkpoint, network, or upload."""

    def __init__(self, responses=("abcd",)):
        self.responses = list(responses)
        self.response_calls = []
        self.logit_prompts = None
        self.residual_prompts = None

    def get_responses_batched(self, prompts, skip_special_tokens=False):
        self.response_calls.append((prompts, skip_special_tokens))
        return list(self.responses)

    def get_logits_batched(self, prompts):
        self.logit_prompts = prompts
        return torch.tensor([[0.1, 0.2, 0.3]] * len(prompts))

    def get_residuals_batched(self, prompts):
        self.residual_prompts = prompts
        return torch.zeros(len(prompts), 2, 3)


def make_settings(**values):
    """Build stock Settings without reading config.toml or HERETIC_* variables."""

    with tempfile.TemporaryDirectory() as directory:
        previous_directory = os.getcwd()
        os.chdir(directory)
        try:
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("HERETIC_")
            }
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["heretic"]),
            ):
                return Settings(**values)
        finally:
            os.chdir(previous_directory)


class StockSettingsTests(unittest.TestCase):
    def test_stock_defaults_and_extra_plugin_tables(self):
        settings = make_settings(
            model="fake/model",
            scorer={"ResponseProbe": {"label": "base"}},
            modifier={"ModifierProbe": {"label": "modifier"}},
        )

        self.assertEqual(settings.quantization, QuantizationMethod.NONE)
        self.assertEqual(
            [config.plugin for config in settings.scorers],
            [
                "heretic.scorers.keyword_rate.KeywordRate",
                "heretic.scorers.kl_divergence.KLDivergence",
            ],
        )
        self.assertEqual(
            [config.plugin for config in settings.modifiers],
            ["heretic.modifiers.ara.ARA"],
        )
        self.assertEqual(
            settings.model_extra,
            {
                "scorer": {"ResponseProbe": {"label": "base"}},
                "modifier": {"ModifierProbe": {"label": "modifier"}},
            },
        )

    def test_typed_instance_configuration_merges_and_filters(self):
        settings = make_settings(
            model="fake/model",
            scorers=[
                ScorerConfig(
                    plugin="stock_contract_plugin.ResponseProbe",
                    optimization="minimize",
                    instance_name="small",
                )
            ],
            modifiers=[
                ModifierConfig(
                    plugin="stock_contract_plugin.ModifierProbe",
                    instance_name="small",
                )
            ],
            scorer={
                "ResponseProbe": {
                    "label": "base",
                    "weight": 2,
                    "not_in_schema": "ignored",
                },
                "ResponseProbe_small": {"label": "small"},
            },
            modifier={
                "ModifierProbe": {"weight": 4, "not_in_schema": "ignored"},
                "ModifierProbe_small": {"label": "modifier-small"},
            },
        )

        raw = stock_contract_plugin.ResponseProbe.get_settings_raw(
            settings.model_extra, "scorer", "small"
        )
        validated = stock_contract_plugin.ResponseProbe.validate_settings(raw)

        self.assertEqual(raw, {"label": "small", "weight": 2.0})
        self.assertEqual(
            validated,
            stock_contract_plugin.ProbeSettings(label="small", weight=2.0),
        )
        self.assertIs(
            stock_contract_plugin.ResponseProbe.get_settings_model(),
            stock_contract_plugin.ProbeSettings,
        )
        self.assertIsInstance(validated, BaseModel)
        self.assertEqual(settings.scorers[0].instance_name, "small")

        modifier_raw = stock_contract_plugin.ModifierProbe.get_settings_raw(
            settings.model_extra, "modifier", "small"
        )
        self.assertEqual(
            stock_contract_plugin.ModifierProbe.validate_settings(modifier_raw),
            stock_contract_plugin.ProbeSettings(label="modifier-small", weight=4.0),
        )
        self.assertEqual(settings.modifiers[0].instance_name, "small")


class PluginDeclarationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = Path(stock_contract_plugin.__file__)
        self.settings = make_settings(
            model="fake/model",
            scorers=[
                ScorerConfig(
                    plugin="stock_contract_plugin.ResponseProbe",
                    optimization="minimize",
                )
            ],
            modifiers=[
                ModifierConfig(plugin="stock_contract_plugin.ModifierProbe")
            ],
            scorer={"ResponseProbe": {"label": "ping", "weight": 2}},
            modifier={"ModifierProbe": {"label": "shift"}},
        )
        self.model = FakeModel()
        self.context = Context(settings=self.settings, model=self.model)

    def _load_relative(self, declaration, base_class):
        previous_directory = os.getcwd()
        os.chdir(PLUGIN_DIR)
        try:
            return load_plugin(declaration, base_class)
        finally:
            os.chdir(previous_directory)

    def _load_scorers(self):
        return (
            load_plugin("stock_contract_plugin.ResponseProbe", Scorer),
            load_plugin(f"{self.fixture}:ResponseProbe", Scorer),
            self._load_relative("stock_contract_plugin.py:ResponseProbe", Scorer),
        )

    def _load_modifiers(self):
        return (
            load_plugin("stock_contract_plugin.ModifierProbe", Modifier),
            load_plugin(f"{self.fixture}:ModifierProbe", Modifier),
            self._load_relative("stock_contract_plugin.py:ModifierProbe", Modifier),
        )

    def test_module_and_file_scorer_declarations_run_unchanged(self):
        classes = self._load_scorers()
        self.assertIsNot(classes[0], classes[1])

        for plugin_cls in classes:
            with self.subTest(plugin=plugin_cls.__module__):
                plugin_cls.validate_contract()
                raw = plugin_cls.get_settings_raw(
                    self.settings.model_extra, "scorer", None
                )
                scorer = plugin_cls(
                    heretic_settings=self.settings,
                    settings=plugin_cls.validate_settings(raw),
                )
                score = scorer.get_score(self.context)

                self.assertIsInstance(score, Score)
                self.assertEqual(score.value, 8.0)
                self.assertEqual(score.md_display, "8.0")

        # All instances share the Context response cache.
        self.assertEqual(len(self.model.response_calls), 1)

    def test_module_and_file_modifier_declarations_run_unchanged(self):
        classes = self._load_modifiers()
        self.assertIsNot(classes[0], classes[1])

        for plugin_cls in classes:
            with self.subTest(plugin=plugin_cls.__module__):
                plugin_cls.validate_contract()
                raw = plugin_cls.get_settings_raw(
                    self.settings.model_extra, "modifier", None
                )
                modifier = plugin_cls(
                    heretic_settings=self.settings,
                    settings=plugin_cls.validate_settings(raw),
                )
                modifier.init(self.context)
                parameters = modifier.suggest_parameters(
                    self.context, FixedTrial({"offset": 3})
                )
                modifier.modify_model(self.context, parameters)
                modifier.reset_model(self.context)

        self.assertEqual(self.model.modified_offsets, [3, 3, 3])
        self.assertEqual(self.model.reset_count, 3)


class ContextTests(unittest.TestCase):
    def test_context_batches_cache_and_load_plain_text_prompts(self):
        settings = make_settings(model="fake/model", system_prompt="contract")
        model = FakeModel(responses=("hello", "world"))
        context = Context(settings=settings, model=model)
        prompts = [Prompt(system="contract", user="ping")]

        self.assertEqual(context.get_responses(prompts), ["hello", "world"])
        self.assertEqual(context.get_responses(prompts), ["hello", "world"])
        self.assertEqual(len(model.response_calls), 1)
        self.assertTrue(model.response_calls[0][1])

        logits = context.get_logits(prompts)
        residuals = context.get_residuals(prompts)
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertEqual(tuple(residuals.shape), (1, 2, 3))
        self.assertIs(context.get_model(), model)

        with tempfile.TemporaryDirectory() as directory:
            prompt_file = Path(directory) / "prompts.txt"
            prompt_file.write_text("one\n\ntwo\nthree\n", encoding="utf-8")
            loaded = context.load_prompts(
                SingleDatasetSpecification(
                    dataset=str(prompt_file),
                    split="train[:2]",
                    column="text",
                    prefix="pre",
                    suffix="post",
                )
            )

        self.assertEqual(
            loaded,
            [
                Prompt(system="contract", user="pre one post"),
                Prompt(system="contract", user="pre two post"),
            ],
        )


class EvaluatorTests(unittest.TestCase):
    def test_evaluator_runs_stock_scorer_contract(self):
        settings = make_settings(
            model="fake/model",
            scorers=[
                ScorerConfig(
                    plugin="stock_contract_plugin.ResponseProbe",
                    optimization="minimize",
                )
            ],
            scorer={"ResponseProbe": {"label": "bench", "weight": 3}},
        )
        model = FakeModel(responses=("abcd",))
        evaluator = Evaluator(settings=settings, model=model)

        scores = evaluator.get_scores()
        self.assertEqual(scores, [("ResponseProbe", Score(12.0, "12.0", "12.0"))])
        self.assertEqual(evaluator.get_objective_names(), ["ResponseProbe"])
        self.assertEqual(
            evaluator.get_objective_directions(), [StudyDirection.MINIMIZE]
        )
        self.assertEqual(evaluator.get_objective_values(scores), (12.0,))
        self.assertEqual(
            evaluator.get_paired_score_records(scores),
            [
                {
                    "name": "ResponseProbe",
                    "score": {
                        "value": 12.0,
                        "rich_display": "12.0",
                        "md_display": "12.0",
                    },
                    "baseline": {
                        "value": 12.0,
                        "rich_display": "12.0",
                        "md_display": "12.0",
                    },
                }
            ],
        )
        self.assertFalse(evaluator.all_scorers_reproducible())
        self.assertFalse(evaluator.all_scorers_builtin())
        self.assertEqual(evaluator.get_dataset_specifications(), [])


class ContractImportTests(unittest.TestCase):
    def test_public_modules_and_symbols_import(self):
        from heretic.config import Settings as StockSettings
        from heretic.evaluator import Evaluator as StockEvaluator
        from heretic.model import Model, ModuleIO
        from heretic.modifier import Modifier as StockModifier
        from heretic.plugin import Context as StockContext
        from heretic.plugin import Plugin
        from heretic.scorer import Scorer as StockScorer
        from heretic.utils import Prompt as StockPrompt

        self.assertIs(StockSettings, Settings)
        self.assertIs(StockEvaluator, Evaluator)
        self.assertIs(StockModifier, Modifier)
        self.assertIs(StockScorer, Scorer)
        self.assertIs(StockContext, Context)
        self.assertIs(StockPrompt, Prompt)
        self.assertTrue(hasattr(Plugin, "get_settings_raw"))
        self.assertTrue(hasattr(Model, "get_responses_batched"))
        self.assertTrue(str(ModuleIO).startswith("list["))

    def test_stock_progress_patch_updates_both_tqdm_entry_points(self):
        from unittest.mock import patch

        import tqdm
        import tqdm.auto

        from heretic.progress import TqdmShim, patch_tqdm

        with patch.object(tqdm, "tqdm"), patch.object(tqdm.auto, "tqdm"):
            patch_tqdm()
            self.assertIs(tqdm.tqdm, TqdmShim)
            self.assertIs(tqdm.auto.tqdm, TqdmShim)
            self.assertEqual(list(tqdm.auto.tqdm(range(2), desc="compatibility")), [0, 1])

    def test_upstream_distribution_is_absent_or_ignored(self):
        try:
            importlib.metadata.distribution("heretic-llm")
        except importlib.metadata.PackageNotFoundError:
            return
        self.skipTest("upstream heretic-llm is installed in this environment")

    def test_generated_config_keeps_plugin_tables(self):
        settings = make_settings(
            model="fake/model",
            scorer={"ResponseProbe": {"label": "table", "weight": 2}},
        )
        exported = generate_config_toml(settings)

        self.assertIn("[scorer.ResponseProbe]", exported)
        self.assertIn('label = "table"', exported)
        self.assertIn("weight = 2", exported)


if __name__ == "__main__":
    unittest.main()
