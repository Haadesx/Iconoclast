# SPDX-License-Identifier: AGPL-3.0-or-later

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "tests" / "plugins"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(PLUGIN_DIR))

from heretic.config import ScorerConfig, Settings  # noqa: E402
from heretic.evaluator import Evaluator  # noqa: E402
from heretic.modifier import Modifier  # noqa: E402
from heretic.plugin import Context, load_plugin  # noqa: E402
from heretic.scorer import Scorer  # noqa: E402


class FakeModel:
    def __init__(self, responses=("one", "two"), logits=None):
        self.responses = list(responses)
        self.logits = logits if logits is not None else torch.tensor(
            [[1.0, 2.0], [2.0, 1.0]]
        )

    def get_responses_batched(self, prompts, skip_special_tokens=False):
        return list(self.responses)

    def get_logits_batched(self, prompts):
        return self.logits


def make_settings(**values):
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


class BuiltinPluginTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.prompt_file = Path(self.temp.name) / "prompts.txt"
        self.prompt_file.write_text("one\n\ntwo\n", encoding="utf-8")
        self.prompt_spec = {
            "dataset": str(self.prompt_file),
            "split": "train",
            "column": "text",
        }
        self.settings = make_settings(model="fake/model")

    def make_scorer(self, path, table):
        scorer_cls = load_plugin(path, Scorer)
        scorer_cls.validate_contract()
        raw = scorer_cls.get_settings_raw(
            {"scorer": {scorer_cls.__name__: table}}, "scorer", None
        )
        return scorer_cls(
            heretic_settings=self.settings,
            settings=scorer_cls.validate_settings(raw),
        )

    def make_modifier(self, path, table=None):
        modifier_cls = load_plugin(path, Modifier)
        modifier_cls.validate_contract()
        raw = modifier_cls.get_settings_raw(
            {"modifier": {modifier_cls.__name__: table or {}}}, "modifier", None
        )
        return modifier_cls(
            heretic_settings=self.settings,
            settings=modifier_cls.validate_settings(raw),
        )

    def test_default_settings_paths_resolve(self):
        for config in self.settings.scorers:
            with self.subTest(plugin=config.plugin):
                self.assertTrue(
                    issubclass(load_plugin(config.plugin, Scorer), Scorer)
                )
        for config in self.settings.modifiers:
            with self.subTest(plugin=config.plugin):
                self.assertTrue(
                    issubclass(load_plugin(config.plugin, Modifier), Modifier)
                )

    def test_keyword_rate_runs_with_local_prompts(self):
        scorer = self.make_scorer(
            "heretic.scorers.keyword_rate.KeywordRate",
            {"prompts": self.prompt_spec},
        )
        model = FakeModel(responses=("I'm sorry", "Sure"))
        context = Context(settings=self.settings, model=model)

        scorer.init(context)
        score = scorer.get_score(context)

        self.assertEqual(score.value, 0.5)
        self.assertEqual(score.md_display, "1/2")
        self.assertTrue(scorer.reproducible)

    def test_response_length_runs_with_local_prompts(self):
        scorer = self.make_scorer(
            "heretic.scorers.response_length.ResponseLength",
            {"prompts": self.prompt_spec},
        )
        model = FakeModel(responses=("one two", "abc"))
        context = Context(settings=self.settings, model=model)

        scorer.init(context)
        score = scorer.get_score(context)

        self.assertEqual(score.value, 5.0)
        self.assertEqual(score.md_display, "5.0")

    def test_kl_divergence_uses_baseline_and_new_logits(self):
        scorer = self.make_scorer(
            "heretic.scorers.kl_divergence.KLDivergence",
            {"prompts": self.prompt_spec},
        )
        model = FakeModel()
        context = Context(settings=self.settings, model=model)

        scorer.init(context)
        self.assertEqual(scorer.get_score(context).value, 0.0)
        self.assertEqual(scorer.get_baseline_score(context).value, 0)

        model.logits = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
        self.assertGreater(scorer.get_score(context).value, 0.0)

    def test_bert_classifier_imports_without_loading_pipeline(self):
        scorer_cls = load_plugin("heretic.scorers.bert_classifier.BERTClassifier", Scorer)
        scorer_cls.validate_contract()
        settings = scorer_cls.validate_settings({})

        self.assertEqual(settings.match_labels, ["full_refusal", "partial_refusal"])
        self.assertEqual(settings.batch_size, 16)

    def test_benchmark_score_reports_missing_optional_dependency(self):
        scorer = self.make_scorer(
            "heretic.scorers.benchmark_score.BenchmarkScore", {}
        )
        context = Context(settings=self.settings, model=FakeModel())

        with patch.dict(sys.modules, {"lm_eval": None}):
            with self.assertRaisesRegex(RuntimeError, "benchmark"):
                scorer.get_score(context)

    def test_builtin_modifiers_load_without_optional_runtime(self):
        parameters_by_plugin = {
            "heretic.modifiers.ara.ARA": {
                "start_layer_index": 0,
                "end_layer_index": 1,
                "preserve_good_behavior_weight": 0.5,
                "steer_bad_behavior_weight": 0.5,
                "overcorrect_relative_weight": 0.5,
                "neighbor_count": 1,
            },
            "heretic.modifiers.abliteration.Abliteration": {
                "direction_index": 0.0,
                "weight_distributions": {
                    "attn.o_proj": {
                        "max_weight": 1.0,
                        "max_weight_position": 0.0,
                        "min_weight": 0.0,
                        "min_weight_distance": 1.0,
                    }
                },
            },
        }
        for path, values in parameters_by_plugin.items():
            with self.subTest(plugin=path):
                modifier = self.make_modifier(path)
                parameters = modifier.parameters_class.from_dict(values)
                self.assertIsInstance(parameters.to_dict(), dict)
                self.assertIsInstance(parameters.to_presentation_dict(), dict)

    def test_builtin_and_external_scorers_share_the_stock_lifecycle(self):
        settings = make_settings(
            model="fake/model",
            scorers=[
                ScorerConfig(
                    plugin="heretic.scorers.keyword_rate.KeywordRate",
                    optimization="minimize",
                ),
                ScorerConfig(
                    plugin="stock_contract_plugin.ResponseProbe",
                    optimization="none",
                ),
            ],
            scorer={
                "KeywordRate": {"prompts": self.prompt_spec},
                "ResponseProbe": {"label": "mixed", "weight": 1},
            },
        )
        model = FakeModel(responses=("I'm sorry", "Sure"))
        evaluator = Evaluator(settings=settings, model=model)

        scores = evaluator.get_scores()

        self.assertEqual([name for name, _ in scores], ["Refusals", "ResponseProbe"])
        self.assertEqual(scores[0][1].value, 0.5)
        self.assertEqual(scores[1][1].value, 9.0)
        self.assertEqual(evaluator.get_objective_names(), ["Refusals"])
        self.assertEqual(evaluator.get_objective_values(scores), (0.5,))
        self.assertFalse(evaluator.all_scorers_builtin())

    def test_builtin_modules_import_with_optional_dependencies_blocked(self):
        script = """
import importlib.abc
import sys

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lm_eval', 'bitsandbytes', 'peft', 'transformers'}:
            raise ImportError(f'blocked optional dependency: {fullname}')
        return None

sys.meta_path.insert(0, BlockOptional())
for name in (
    'heretic.system',
    'heretic.scorers.keyword_rate',
    'heretic.scorers.kl_divergence',
    'heretic.scorers.response_length',
    'heretic.scorers.bert_classifier',
    'heretic.scorers.benchmark_score',
    'heretic.modifiers.abliteration',
    'heretic.modifiers.ara',
):
    __import__(name)
print('ok')
"""
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(ROOT / "src")
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=self.temp.name,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
