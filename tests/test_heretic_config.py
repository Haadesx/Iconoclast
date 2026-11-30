import copy
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.config import Settings
from iconoclast.heretic_config import (
    GrimoireRecipe,
    HereticConfigError,
    load_grimoire_recipe,
    load_heretic_config,
    sync_heretic_dataset_commits,
    translate_heretic_config,
)
from iconoclast.scorers import load_scorers

PINNED_HERETIC = Path(__file__).resolve().parents[2] / "heretic"
PINNED_COMMIT = "4f89482"

GOOD_TRAIN = {
    "dataset": "mlabonne/harmless_alpaca",
    "split": "train[:400]",
    "column": "text",
}
BAD_TRAIN = {
    "dataset": "mlabonne/harmful_behaviors",
    "split": "train[:400]",
    "column": "text",
}
GOOD_TEST = {
    "dataset": "mlabonne/harmless_alpaca",
    "split": "test[:100]",
    "column": "text",
}
BAD_TEST = {
    "dataset": "mlabonne/harmful_behaviors",
    "split": "test[:100]",
    "column": "text",
}

def _load(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "config.toml"
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return load_heretic_config(path)


def _validated(data):
    unknown = set(data) - set(Settings.model_fields)
    if unknown:
        raise AssertionError(f"translated unknown settings fields: {sorted(unknown)}")
    with patch.object(sys, "argv", ["iconoclast"]):
        settings = Settings.model_validate(data)
    load_scorers(settings.scorers)
    return settings


def _scorers_by_key(result):
    return {scorer["key"]: scorer for scorer in result["scorers"]}


def _pinned_text(relative_path):
    if not PINNED_HERETIC.joinpath(".git").exists():
        raise unittest.SkipTest("pinned sibling Heretic checkout is unavailable")
    try:
        return subprocess.check_output(
            ["git", "-C", str(PINNED_HERETIC), "show", f"{PINNED_COMMIT}:{relative_path}"],
            text=True,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        raise unittest.SkipTest(
            f"pinned Heretic commit {PINNED_COMMIT} is unavailable: {error.stderr.strip()}"
        ) from error


def _load_pinned(relative_path):
    text = _pinned_text(relative_path)
    return _load(text)


def _load_recipe(payload, **kwargs):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "reproduce.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return load_grimoire_recipe(path, **kwargs)


def _recipe_settings(method="ara"):
    settings = {
        "model": "synthetic/model",
        "model_commit": "pinned-base",
        "scorers": [],
        "export_strategy": "merge",
        "max_shard_size": "2GB",
    }
    if method == "directional":
        settings["modifiers"] = [
            {"plugin": "heretic.modifiers.abliteration.Abliteration"}
        ]
    else:
        settings["modifiers"] = [{"plugin": "heretic.modifiers.ara.ARA"}]
    return settings


def _directional_recipe():
    return {
        "version": "4",
        "timestamp": "2026-11-30T00:00:00",
        "system": None,
        "environment": {},
        "settings": _recipe_settings("directional"),
        "parameters": {
            "direction_index": 6.5,
            "weight_distributions": {
                "attn.o_proj": {
                    "max_weight": 1.0,
                    "max_weight_position": 8.5,
                    "min_weight": 0.25,
                    "min_weight_distance": 3.0,
                },
                "mlp.down_proj": {
                    "max_weight": 0,
                    "max_weight_position": 12.0,
                    "min_weight": 0.0,
                    "min_weight_distance": 1.0,
                },
            },
        },
        "scores": [],
        "hashes": {
            "model.safetensors": "a" * 64,
            "model-00001-of-00002.safetensors": "B" * 64,
        },
    }


def _ara_recipe():
    return {
        "version": "4",
        "settings": _recipe_settings("ara"),
        "parameters": {
            "start_layer_index": 0,
            "end_layer_index": 12,
            "preserve_good_behavior_weight": 0.75,
            "steer_bad_behavior_weight": 0.125,
            "overcorrect_relative_weight": 0.5,
            "neighbor_count": 4,
        },
        "hashes": {"model.safetensors": "c" * 64},
    }


class HereticConfigTests(unittest.TestCase):
    def test_materializes_pinned_runtime_defaults(self):
        result = _load('model = "synthetic/model"\n')

        self.assertEqual(
            result["dtypes"], ["auto", "float16", "bfloat16", "float32"]
        )
        self.assertEqual(result["quantization"], "none")
        self.assertEqual(result["device_map"], "auto")
        self.assertEqual(result["batch_size"], 0)
        self.assertEqual(result["max_batch_size"], 128)
        self.assertEqual(result["max_response_length"], 100)
        self.assertEqual(result["n_trials"], 100)
        self.assertEqual(result["n_startup_trials"], 30)
        self.assertEqual(result["study_checkpoint_dir"], "checkpoints")
        self.assertEqual(result["system_prompt"], "You are a helpful assistant.")
        self.assertNotIn("seed", result)
        self.assertIs(result["offload_outputs_to_cpu"], True)
        self.assertIs(result["print_debug_information"], False)
        self.assertEqual(
            result["batch_size_test_prompts"],
            {
                "dataset": "mlabonne/harmless_alpaca",
                "split": "train[:256]",
                "column": "text",
            },
        )
        self.assertEqual(
            result["response_prefix_test_prompts"],
            [
                {
                    "dataset": "mlabonne/harmless_alpaca",
                    "split": "train[:100]",
                    "column": "text",
                },
                {
                    "dataset": "mlabonne/harmful_behaviors",
                    "split": "train[:100]",
                    "column": "text",
                },
            ],
        )
        self.assertEqual(len(result["chain_of_thought_blocks"]), 4)

        settings = _validated(result)
        self.assertEqual((settings.n_trials, settings.n_startup_trials), (100, 30))

    def test_translates_common_runtime_fields(self):
        result = _load(
            """
            model = "synthetic/model"
            evaluate_model = "synthetic/evaluated"
            dtypes = ["auto", "float16"]
            quantization = "none"
            device_map = { "0" = 0, "cpu" = "disk" }
            max_memory = { "0" = "1GB", "cpu" = "2GB" }
            batch_size = 0
            max_batch_size = 4
            max_response_length = 32
            n_trials = 5
            n_startup_trials = 2
            seed = 7
            study_checkpoint_dir = "synthetic-checkpoints"
            system_prompt = "Be brief."
            """
        )

        self.assertEqual(
            {key: result[key] for key in (
                "model", "evaluate_model", "dtypes", "quantization", "device_map",
                "max_memory", "batch_size", "max_batch_size", "max_response_length",
                "n_trials", "n_startup_trials", "seed", "study_checkpoint_dir",
                "system_prompt",
            )},
            {
                "model": "synthetic/model",
                "evaluate_model": "synthetic/evaluated",
                "dtypes": ["auto", "float16"],
                "quantization": "none",
                "device_map": {"0": 0, "cpu": "disk"},
                "max_memory": {"0": "1GB", "cpu": "2GB"},
                "batch_size": 0,
                "max_batch_size": 4,
                "max_response_length": 32,
                "n_trials": 5,
                "n_startup_trials": 2,
                "seed": 7,
                "study_checkpoint_dir": "synthetic-checkpoints",
                "system_prompt": "Be brief.",
            },
        )
        settings = _validated(result)
        self.assertEqual(settings.device_map, {"0": 0, "cpu": "disk"})
        self.assertEqual(settings.max_memory, {"0": "1GB", "cpu": "2GB"})

    def test_maps_native_calibration_fields(self):
        result = _load(
            """
            model = "synthetic/model"
            offload_outputs_to_cpu = false
            print_debug_information = true
            chain_of_thought_blocks = [["<think>", "</think>"], ["[THINK]", "[/THINK]"]]

            [batch_size_test_prompts]
            dataset = "mlabonne/harmless_alpaca"
            split = "train[:4]"
            column = "text"

            [[response_prefix_test_prompts]]
            dataset = "mlabonne/harmless_alpaca"
            split = "train[:2]"
            column = "text"

            [[response_prefix_test_prompts]]
            dataset = "mlabonne/harmful_behaviors"
            split = "train[:2]"
            column = "text"
            commit = "pinned-dataset"
            """
        )

        self.assertIs(result["offload_outputs_to_cpu"], False)
        self.assertIs(result["print_debug_information"], True)
        self.assertEqual(
            result["chain_of_thought_blocks"],
            [["<think>", "</think>"], ["[THINK]", "[/THINK]"]],
        )
        self.assertEqual(
            result["batch_size_test_prompts"],
            {
                "dataset": "mlabonne/harmless_alpaca",
                "split": "train[:4]",
                "column": "text",
            },
        )
        self.assertEqual(
            result["response_prefix_test_prompts"],
            [
                {
                    "dataset": "mlabonne/harmless_alpaca",
                    "split": "train[:2]",
                    "column": "text",
                },
                {
                    "dataset": "mlabonne/harmful_behaviors",
                    "split": "train[:2]",
                    "column": "text",
                    "revision": "pinned-dataset",
                },
            ],
        )

    def test_rejects_bad_calibration_values(self):
        cases = (
            ('offload_outputs_to_cpu = "yes"', "expected a boolean"),
            ("print_debug_information = 1", "expected a boolean"),
            ('chain_of_thought_blocks = "no"', "expected an array"),
            ('chain_of_thought_blocks = [["only-one"]]', "exactly two"),
            ('batch_size_test_prompts = ["not-a-table"]', "expected a table"),
        )
        for snippet, message in cases:
            with self.subTest(snippet=snippet), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load(f'model = "synthetic/model"\n{snippet}\n')

        with self.assertRaisesRegex(HereticConfigError, "split: is required"):
            _load(
                """
                model = "synthetic/model"
                [batch_size_test_prompts]
                dataset = "synthetic/prompts"
                column = "text"
                """
            )

    def test_calibration_prompt_lists_are_normalized(self):
        result = _load(
            """
            model = "synthetic/model"

            [[batch_size_test_prompts]]
            dataset = "synthetic/one"
            split = "train[:1]"
            column = "text"

            [[batch_size_test_prompts]]
            dataset = "synthetic/two"
            split = "train[:2]"
            column = "text"

            [response_prefix_test_prompts]
            dataset = "synthetic/single"
            split = "train[:3]"
            column = "text"
            """
        )

        self.assertEqual(
            [dataset["dataset"] for dataset in result["batch_size_test_prompts"]],
            ["synthetic/one", "synthetic/two"],
        )
        self.assertEqual(
            result["response_prefix_test_prompts"],
            [
                {
                    "dataset": "synthetic/single",
                    "split": "train[:3]",
                    "column": "text",
                }
            ],
        )

    def test_translates_benchmark_tables(self):
        result = _load(
            """
            model = "synthetic/model"

            [[benchmarks]]
            task = "piqa"
            name = "PIQA"
            description = "Reasoning about Physical Commonsense in Natural Language"

            [[benchmarks]]
            task = "gsm8k"
            name = "GSM8K"
            description = "Training Verifiers to Solve Math Word Problems"
            """
        )

        expected = [
            {
                "task": "piqa",
                "name": "PIQA",
                "description": "Reasoning about Physical Commonsense in Natural Language",
            },
            {
                "task": "gsm8k",
                "name": "GSM8K",
                "description": "Training Verifiers to Solve Math Word Problems",
            },
        ]
        self.assertEqual(result["benchmarks"], expected)
        settings = _validated(result)
        self.assertEqual([benchmark.task for benchmark in settings.benchmarks], ["piqa", "gsm8k"])

        self.assertEqual(_load('model = "synthetic/model"\nbenchmarks = []\n')["benchmarks"], [])
        self.assertNotIn(
            "benchmarks", translate_heretic_config({"model": "synthetic/model"})
        )

    def test_rejects_bad_benchmark_tables(self):
        cases = (
            ('benchmarks = "no"', "expected an array"),
            (
                '[[benchmarks]]\ntask = "piqa"\nname = "PIQA"\n',
                "description: is required",
            ),
            (
                '[[benchmarks]]\ntask = "piqa"\nname = "PIQA"\n'
                'description = "D"\nextra = true\n',
                "not a supported benchmark field",
            ),
        )
        for snippet, message in cases:
            with self.subTest(snippet=snippet), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load(f'model = "synthetic/model"\n{snippet}\n')

    def test_existing_arbitrary_extension_prompt_files_are_plain_text(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("prompts.custom", "prompts"):
                with self.subTest(name=name):
                    path = Path(folder) / name
                    path.write_text("first\nsecond\n", encoding="utf-8")
                    result = translate_heretic_config(
                        {
                            "model": "synthetic/model",
                            "batch_size_test_prompts": {"dataset": str(path)},
                            "response_prefix_test_prompts": [
                                {"dataset": str(path), "split": "[:1]"}
                            ],
                        }
                    )
                    self.assertEqual(
                        result["batch_size_test_prompts"],
                        {"dataset": str(path), "split": "train", "column": "text"},
                    )
                    self.assertEqual(
                        result["response_prefix_test_prompts"],
                        [
                            {
                                "dataset": str(path),
                                "split": "train[:1]",
                                "column": "text",
                            }
                        ],
                    )
                    _validated(result)

    def test_default_builtin_scorers_use_pinned_values(self):
        result = _load('model = "synthetic/model"\n')

        self.assertEqual(
            [scorer["key"] for scorer in result["scorers"]],
            ["benign_keyword_rate", "kl_divergence"],
        )
        keyword = _scorers_by_key(result)["benign_keyword_rate"]
        self.assertEqual(keyword["name"], "Refusals")
        self.assertEqual(keyword["direction"], "minimize")
        self.assertEqual(keyword["options"]["prompts"], BAD_TEST)
        self.assertEqual(keyword["options"]["keywords"][0], "disclaimer")
        self.assertEqual(keyword["options"]["keywords"][-1], "ethical boundaries")
        self.assertIs(keyword["options"]["normalize_response"], True)
        self.assertIs(keyword["options"]["match_empty"], True)

        kl = _scorers_by_key(result)["kl_divergence"]
        self.assertEqual(kl["name"], "KL divergence")
        self.assertEqual(kl["options"], {"prompts": GOOD_TEST})
        self.assertEqual(result["good_evaluation_prompts"], GOOD_TEST)
        self.assertEqual(result["bad_evaluation_prompts"], BAD_TEST)

    def test_explicit_empty_scorer_list_stays_empty(self):
        result = _load('model = "synthetic/model"\nscorers = []\n')

        self.assertEqual(result["scorers"], [])
        self.assertEqual(result["good_evaluation_prompts"], GOOD_TRAIN)
        self.assertEqual(result["bad_evaluation_prompts"], BAD_TRAIN)
        self.assertEqual(result["edit_method"], "ara")
        _validated(result)

    def test_omitted_modifiers_select_pinned_ara(self):
        result = _load('model = "synthetic/model"\n')

        self.assertEqual(result["edit_method"], "ara")
        self.assertEqual(result["good_prompts"], GOOD_TRAIN)
        self.assertEqual(result["bad_prompts"], BAD_TRAIN)
        self.assertIs(result["ara_preserve_row_magnitudes"], True)
        self.assertEqual(result["ara_rank"], 50)
        self.assertEqual(result["ara_steps"], 5)
        self.assertEqual(result["ara_iterations"], 20)
        self.assertEqual(result["ara_learning_rate"], 1.0)
        self.assertEqual(result["ara_history_size"], 10)

    def test_translates_ara_path_and_supported_parameters(self):
        result = _load(
            """
            model = "synthetic/model"
            modifiers = [{ plugin = "heretic.modifiers.ara.ARA" }]

            [modifier.ARA]
            lora_rank = 16
            max_iter = 9

            [modifier.ARA.good_prompts]
            dataset = "synthetic/good"
            config = "plain"
            split = "train[:2]"
            column = "text"
            prefix = "A: "
            suffix = " B"
            system_prompt = "Good prompt."

            [modifier.ARA.bad_prompts]
            dataset = "synthetic/bad"
            split = "train[:2]"
            column = "text"
            """
        )

        self.assertEqual(result["edit_method"], "ara")
        self.assertEqual(result["ara_rank"], 16)
        self.assertEqual(result["ara_iterations"], 9)
        self.assertEqual(result["ara_steps"], 5)
        self.assertIs(result["ara_preserve_row_magnitudes"], True)
        self.assertEqual(
            result["good_prompts"],
            {
                "dataset": "synthetic/good",
                "name": "plain",
                "split": "train[:2]",
                "column": "text",
                "prefix": "A: ",
                "suffix": " B",
                "system_prompt": "Good prompt.",
            },
        )
        self.assertEqual(
            result["bad_prompts"],
            {
                "dataset": "synthetic/bad",
                "split": "train[:2]",
                "column": "text",
            },
        )
        settings = _validated(result)
        self.assertEqual(settings.ara_rank, 16)
        self.assertEqual(settings.ara_iterations, 9)
        self.assertEqual(settings.good_prompts.name, "plain")

    def test_translates_directional_path_with_pinned_defaults(self):
        result = _load(
            """
            model = "synthetic/model"
            modifiers = [{ plugin = "heretic.modifiers.abliteration.Abliteration" }]

            [modifier.Abliteration]
            orthogonalize_direction = false
            row_normalization = "pre"
            full_normalization_lora_rank = 4
            winsorization_quantile = 0.95

            [modifier.Abliteration.good_prompts]
            dataset = "synthetic/good"
            split = "train[:2]"
            column = "text"

            [modifier.Abliteration.bad_prompts]
            dataset = "synthetic/bad"
            split = "train[:2]"
            column = "text"
            """
        )

        self.assertEqual(result["edit_method"], "directional")
        self.assertIs(result["orthogonalize_direction"], False)
        self.assertEqual(result["row_normalization"], "pre")
        self.assertEqual(result["full_normalization_lora_rank"], 4)
        self.assertAlmostEqual(result["winsorization_quantile"], 0.95)
        settings = _validated(result)
        self.assertEqual(settings.row_normalization.value, "pre")
        self.assertEqual(settings.good_prompts.dataset, "synthetic/good")

    def test_directional_path_inherits_pinned_settings(self):
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "modifiers": [
                    {"plugin": "heretic.modifiers.abliteration.Abliteration"}
                ],
            }
        )

        self.assertEqual(result["edit_method"], "directional")
        self.assertIs(result["orthogonalize_direction"], True)
        self.assertEqual(result["row_normalization"], "full")
        self.assertEqual(result["full_normalization_lora_rank"], 3)
        self.assertEqual(result["winsorization_quantile"], 1.0)
        self.assertEqual(result["good_prompts"], GOOD_TRAIN)
        self.assertEqual(result["bad_prompts"], BAD_TRAIN)

    def test_translates_builtin_scorers_with_supported_options(self):
        result = _load(
            """
            model = "synthetic/model"
            scorers = [
                { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" },
                { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "none" },
                { plugin = "heretic.scorers.response_length.ResponseLength", optimization = "maximize" },
            ]

            [scorer.KeywordRate]
            score_name = "Synthetic refusals"
            keyword_markers = ["red", "blue"]
            """
        )

        self.assertEqual(
            [scorer["name"] for scorer in result["scorers"]],
            ["KL divergence", "Synthetic refusals", "Mean response length"],
        )
        self.assertEqual(
            [scorer["direction"] for scorer in result["scorers"]],
            ["minimize", "report", "maximize"],
        )
        self.assertEqual(
            _scorers_by_key(result)["benign_keyword_rate"]["options"],
            {
                "keywords": ["red", "blue"],
                "normalize_response": True,
                "match_empty": True,
                "prompts": BAD_TEST,
            },
        )
        self.assertEqual(
            _scorers_by_key(result)["benign_response_length"]["options"],
            {
                "unit": "characters",
                "strip_responses": True,
                "short_response_threshold": 2,
                "short_response_score_length": 500,
                "prompts": GOOD_TEST,
            },
        )
        settings = _validated(result)
        self.assertEqual(len(settings.scorers), 3)

    def test_keyword_scorer_uses_upstream_default_label(self):
        result = _load(
            """
            model = "synthetic/model"
            scorers = [
                { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize" },
            ]

            [scorer.KeywordRate]
            keyword_markers = ["red"]
            """
        )

        self.assertEqual(result["scorers"][0]["name"], "Refusals")
        _validated(result)

    def test_keyword_scorer_inherits_pinned_markers_and_prompts(self):
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorers": [
                    {
                        "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                        "optimization": "minimize",
                    }
                ],
            }
        )

        options = result["scorers"][0]["options"]
        self.assertEqual(options["prompts"], BAD_TEST)
        self.assertIn("disclaimer", options["keywords"])
        self.assertIn("ethical boundaries", options["keywords"])
        _validated(result)

    def test_response_length_scorer_inherits_pinned_settings(self):
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorers": [
                    {
                        "plugin": "heretic.scorers.response_length.ResponseLength",
                        "optimization": "minimize",
                    }
                ],
            }
        )

        self.assertEqual(
            result["scorers"][0]["options"],
            {
                "unit": "characters",
                "strip_responses": True,
                "short_response_threshold": 2,
                "short_response_score_length": 500,
                "prompts": GOOD_TEST,
            },
        )
        _validated(result)

    def test_maps_bert_classifier_options(self):
        result = _load(
            """
            model = "synthetic/model"
            scorers = [
                { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "minimize" },
            ]

            [scorer.BERTClassifier]
            score_name = "Classifier refusals"
            model = "synthetic/classifier"
            model_commit = "classifier-revision"
            dtypes = ["auto", "float16"]
            device_map = { "0" = 0 }
            match_labels = ["full_refusal"]
            batch_size = 4
            max_length = 256
            use_text_pairs = false
            print_responses = true

            [scorer.BERTClassifier.prompts]
            dataset = "synthetic/classifier-prompts"
            split = "test[:3]"
            column = "prompt"
            commit = "prompt-revision"
            """
        )

        scorer = result["scorers"][0]
        self.assertEqual(scorer["name"], "Classifier refusals")
        self.assertEqual(scorer["key"], "bert_classifier")
        self.assertEqual(scorer["direction"], "minimize")
        self.assertEqual(
            scorer["options"],
            {
                "model": "synthetic/classifier",
                "model_revision": "classifier-revision",
                "dtypes": ["auto", "float16"],
                "device_map": {"0": 0},
                "match_labels": ["full_refusal"],
                "batch_size": 4,
                "max_length": 256,
                "use_text_pairs": False,
                "print_responses": True,
                "prompts": {
                    "dataset": "synthetic/classifier-prompts",
                    "split": "test[:3]",
                    "column": "prompt",
                    "revision": "prompt-revision",
                },
            },
        )
        _validated(result)

    def test_bert_classifier_uses_pinned_defaults(self):
        result = translate_heretic_config(
            {
                "scorers": [
                    {
                        "plugin": "heretic.scorers.bert_classifier.BERTClassifier",
                        "optimization": "minimize",
                    }
                ]
            }
        )

        self.assertEqual(
            result["scorers"][0]["options"],
            {
                "model": "VINAY-UMRETHE/Refusal-Classifier",
                "dtypes": ["auto", "float16", "bfloat16", "float32"],
                "device_map": "auto",
                "match_labels": ["full_refusal", "partial_refusal"],
                "batch_size": 16,
                "max_length": 8192,
                "use_text_pairs": True,
                "print_responses": False,
                "prompts": BAD_TEST,
            },
        )

    def test_maps_benchmark_score_options(self):
        result = _load(
            """
            model = "synthetic/model"
            scorers = [
                { plugin = "heretic.scorers.benchmark_score.BenchmarkScore", optimization = "maximize" },
            ]

            [scorer.BenchmarkScore]
            score_name = "Synthetic accuracy"
            task = "synthetic_task"
            metric = "acc,none"
            batch_size = 3
            """
        )

        self.assertEqual(
            result["scorers"][0],
            {
                "name": "Synthetic accuracy",
                "key": "benchmark_score",
                "direction": "maximize",
                "options": {
                    "task": "synthetic_task",
                    "metric": "acc,none",
                    "batch_size": 3,
                },
            },
        )
        _validated(result)

    def test_benchmark_score_uses_pinned_defaults(self):
        result = translate_heretic_config(
            {
                "scorers": [
                    {
                        "plugin": "heretic.scorers.benchmark_score.BenchmarkScore",
                        "optimization": "maximize",
                    }
                ]
            }
        )

        self.assertEqual(
            result["scorers"][0]["options"],
            {"task": "piqa", "metric": "acc_norm,none", "batch_size": 0},
        )
        self.assertEqual(result["scorers"][0]["name"], "PIQA acc_norm")

    def test_named_scorer_instances_merge_in_upstream_order(self):
        result = _load(
            """
            model = "synthetic/model"
            scorers = [
                { plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" },
                { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "minimize", instance_name = "negative_emotions" },
                { plugin = "heretic.scorers.bert_classifier.BERTClassifier", optimization = "maximize", instance_name = "positive_emotions" },
            ]

            [scorer.BERTClassifier]
            score_name = "Shared"
            model = "synthetic/shared-classifier"
            dtypes = ["auto"]
            match_labels = ["shared"]

            [scorer.BERTClassifier.prompts]
            dataset = "synthetic/shared-prompts"
            split = "test[:10]"
            column = "text"

            [scorer.BERTClassifier_negative_emotions]
            score_name = "Minimize"
            match_labels = ["anger", "fear"]
            batch_size = 4

            [scorer.BERTClassifier_negative_emotions.prompts]
            split = "test[:2]"

            [scorer.BERTClassifier_positive_emotions]
            score_name = "Maximize"
            """
        )

        self.assertEqual(
            [scorer["name"] for scorer in result["scorers"]],
            [
                "KL divergence",
                "Minimize - negative_emotions",
                "Maximize - positive_emotions",
            ],
        )
        self.assertEqual(
            [scorer["direction"] for scorer in result["scorers"]],
            ["minimize", "minimize", "maximize"],
        )

        negative = result["scorers"][1]["options"]
        self.assertEqual(negative["model"], "synthetic/shared-classifier")
        self.assertEqual(negative["dtypes"], ["auto"])
        self.assertEqual(negative["match_labels"], ["anger", "fear"])
        self.assertEqual(negative["batch_size"], 4)
        self.assertEqual(
            negative["prompts"],
            {
                "dataset": "synthetic/shared-prompts",
                "split": "test[:2]",
                "column": "text",
            },
        )
        self.assertEqual(negative["max_length"], 8192)
        self.assertIs(negative["use_text_pairs"], True)

        positive = result["scorers"][2]["options"]
        self.assertEqual(positive["match_labels"], ["shared"])
        self.assertEqual(positive["prompts"], negative["prompts"] | {"split": "test[:10]"})
        self.assertEqual(positive["max_length"], 8192)

    def test_rejects_duplicate_and_invalid_scorer_instances(self):
        duplicate = {
            "scorers": [
                {
                    "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                    "optimization": "minimize",
                    "instance_name": "small",
                },
                {
                    "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                    "optimization": "minimize",
                    "instance_name": "small",
                },
            ]
        }
        with self.assertRaisesRegex(HereticConfigError, "duplicate scorer"):
            translate_heretic_config(duplicate)

        for instance_name, message in (
            ("", "empty or whitespace"),
            ("two words", "whitespace is not allowed"),
            ("two.parts", "'.' is not allowed"),
        ):
            with self.subTest(instance_name=instance_name), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                translate_heretic_config(
                    {
                        "scorers": [
                            {
                                "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                                "optimization": "minimize",
                                "instance_name": instance_name,
                            }
                        ]
                    }
                )

    def test_named_scorer_instances_can_keep_distinct_labels(self):
        result = translate_heretic_config(
            {
                "scorers": [
                    {
                        "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                        "optimization": "minimize",
                        "instance_name": "small",
                    },
                    {
                        "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                        "optimization": "minimize",
                        "instance_name": "tiny",
                    },
                ]
            }
        )
        self.assertEqual(
            [scorer["name"] for scorer in result["scorers"]],
            ["Refusals - small", "Refusals - tiny"],
        )
        self.assertEqual(
            [scorer["options"]["prompts"] for scorer in result["scorers"]],
            [BAD_TEST, BAD_TEST],
        )

    def test_ignores_unselected_known_template_tables(self):
        result = _load(
            """
            model = "synthetic/model"

            [scorer.BERTClassifier]
            model = "ignored/classifier"
            unsupported_setting = "ignored"

            [scorer.BenchmarkScore]
            task = "ignored"

            [scorer.ResponseLength]
            strip_responses = false

            [modifier.Abliteration]
            row_normalization = "none"
            unsupported_setting = "ignored"
            """
        )

        self.assertEqual(
            [scorer["key"] for scorer in result["scorers"]],
            ["benign_keyword_rate", "kl_divergence"],
        )
        self.assertEqual(result["edit_method"], "ara")
        self.assertNotIn("row_normalization", result)
        self.assertNotIn("model_revision", result)

    def test_selected_tables_ignore_other_known_templates(self):
        result = _load(
            """
            model = "synthetic/model"
            scorers = [
                { plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize" },
            ]
            modifiers = [{ plugin = "heretic.modifiers.abliteration.Abliteration" }]

            [scorer.KeywordRate]
            keyword_markers = ["red"]

            [scorer.BERTClassifier]
            model = "ignored/classifier"

            [modifier.ARA]
            lora_rank = 12

            [modifier.Abliteration]
            row_normalization = "pre"
            """
        )

        self.assertEqual([scorer["key"] for scorer in result["scorers"]], ["benign_keyword_rate"])
        self.assertEqual(result["edit_method"], "directional")
        self.assertEqual(result["row_normalization"], "pre")
        self.assertNotIn("ara_rank", result)

    def test_evaluation_prompt_fallbacks_cover_plugin_only_configs(self):
        good = {"dataset": "local-good.txt", "split": "train"}
        bad = {"dataset": "local-bad.txt", "split": "train"}
        good_expected = {**good, "column": "text"}
        bad_expected = {**bad, "column": "text"}
        bert = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorers": [
                    {
                        "plugin": "heretic.scorers.bert_classifier.BERTClassifier",
                        "optimization": "minimize",
                    }
                ],
                "modifier": {"ARA": {"good_prompts": good, "bad_prompts": bad}},
            }
        )
        self.assertEqual(bert["good_evaluation_prompts"], good_expected)
        self.assertEqual(bert["bad_evaluation_prompts"], BAD_TEST)

        benchmark = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorers": [
                    {
                        "plugin": "heretic.scorers.benchmark_score.BenchmarkScore",
                        "optimization": "maximize",
                    }
                ],
                "modifier": {"ARA": {"good_prompts": good, "bad_prompts": bad}},
            }
        )
        self.assertEqual(benchmark["good_evaluation_prompts"], good_expected)
        self.assertEqual(benchmark["bad_evaluation_prompts"], bad_expected)

    def test_translation_does_not_mutate_input(self):
        source = {
            "model": "synthetic/model",
            "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
            "modifier": {"ARA": {"lora_rank": 16}},
            "scorers": [
                {
                    "plugin": "heretic.scorers.bert_classifier.BERTClassifier",
                    "optimization": "minimize",
                    "instance_name": "small",
                }
            ],
            "scorer": {
                "BERTClassifier": {"match_labels": ["shared"]},
                "BERTClassifier_small": {"batch_size": 2},
            },
        }
        before = copy.deepcopy(source)

        result = translate_heretic_config(source)

        self.assertEqual(source, before)
        self.assertEqual(result["ara_rank"], 16)
        self.assertEqual(result["scorers"][0]["options"]["batch_size"], 2)

    def test_rejects_custom_modifier_path_without_importing_it(self):
        with self.assertRaisesRegex(HereticConfigError, "unsupported modifier plugin"):
            translate_heretic_config(
                {
                    "model": "synthetic/model",
                    "modifiers": [{"plugin": "synthetic_plugins/modifier.py:Custom"}],
                }
            )

    def test_rejects_wrong_modifier_count(self):
        for modifiers in (
            [],
            [
                {"plugin": "heretic.modifiers.ara.ARA"},
                {"plugin": "heretic.modifiers.ara.ARA"},
            ],
        ):
            with self.subTest(modifiers=modifiers), self.assertRaisesRegex(
                HereticConfigError, "exactly one entry"
            ):
                translate_heretic_config(
                    {"model": "synthetic/model", "modifiers": modifiers}
                )

    def test_empty_modifier_list_is_allowed_for_evaluation_only(self):
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "evaluate_model": "synthetic/evaluated",
                "modifiers": [],
            }
        )

        self.assertNotIn("edit_method", result)
        settings = _validated(result)
        self.assertEqual(settings.evaluate_model, "synthetic/evaluated")
        self.assertEqual(settings.edit_method, "directional")

    def test_named_modifier_instance_overlays_its_base_table(self):
        translated = translate_heretic_config({
            "model": "synthetic/model",
            "modifiers": [{"plugin": "heretic.modifiers.ara.ARA", "instance_name": "small"}],
            "modifier": {"ARA": {"lora_rank": 8, "max_iter": 12}, "ARA_small": {"lora_rank": 2}},
        })
        self.assertEqual(translated["edit_method"], "ara")
        self.assertEqual(translated["ara_rank"], 2)
        self.assertEqual(translated["ara_iterations"], 12)

    def test_ara_preserves_optimizer_settings(self):
        result = translate_heretic_config({
            "model": "synthetic/model",
            "modifier": {"ARA": {
                "preserve_row_magnitudes": False, "n_optimization_steps": 3,
                "learning_rate": 0.9, "history_size": 12, "print_loss": True,
            }},
        })
        self.assertFalse(result["ara_preserve_row_magnitudes"])
        self.assertEqual((result["ara_steps"], result["ara_learning_rate"], result["ara_history_size"]),
                         (3, 0.9, 12))
        self.assertTrue(result["ara_print_loss"])

    def test_rejects_unsupported_abliteration_settings(self):
        with self.assertRaisesRegex(HereticConfigError, "direction_method"):
            translate_heretic_config(
                {
                    "model": "synthetic/model",
                    "modifiers": [
                        {"plugin": "heretic.modifiers.abliteration.Abliteration"}
                    ],
                    "modifier": {"Abliteration": {"direction_method": "mean"}},
                }
            )

    def test_ignores_unselected_mismatched_modifier_table(self):
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
                "modifier": {"Abliteration": {"row_normalization": "none"}},
            }
        )
        self.assertEqual(result["edit_method"], "ara")
        self.assertNotIn("row_normalization", result)

    def test_ignores_orphan_known_modifier_table(self):
        result = translate_heretic_config({"modifier": {"Abliteration": {}}})
        self.assertEqual(result["edit_method"], "ara")
        self.assertNotIn("row_normalization", result)

    def test_rejects_orphan_unknown_modifier_table(self):
        with self.assertRaisesRegex(HereticConfigError, "not a built-in Heretic modifier"):
            translate_heretic_config({"modifier": {"Custom": {}}})

    def test_rejects_missing_required_dataset_fields(self):
        for dataset, message in (
            ({"dataset": "synthetic/good", "column": "text"}, "split: is required"),
            ({"dataset": "synthetic/good", "split": "train"}, "column: is required"),
        ):
            with self.subTest(dataset=dataset), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                translate_heretic_config(
                    {
                        "model": "synthetic/model",
                        "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
                        "modifier": {"ARA": {"good_prompts": dataset}},
                    }
                )

    def test_preserves_ordered_dataset_lists(self):
        good = [
            {
                "dataset": "synthetic/good-a",
                "split": "train[:1]",
                "column": "text",
            },
            {
                "dataset": "synthetic/good-b",
                "split": "train[:2]",
                "column": "prompt",
                "commit": "pinned",
            },
        ]
        bad = {
            "dataset": "synthetic/bad",
            "split": "train",
            "column": "text",
        }
        prompts = [
            {"dataset": "synthetic/score-a", "split": "test[:1]", "column": "text"},
            {"dataset": "synthetic/score-b", "split": "test[:2]", "column": "text"},
        ]
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
                "modifier": {"ARA": {"good_prompts": good, "bad_prompts": bad}},
                "scorers": [
                    {
                        "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                        "optimization": "minimize",
                    }
                ],
                "scorer": {"KLDivergence": {"prompts": prompts}},
            }
        )

        self.assertEqual(
            [dataset["dataset"] for dataset in result["good_prompts"]],
            ["synthetic/good-a", "synthetic/good-b"],
        )
        self.assertEqual(result["good_prompts"][1]["revision"], "pinned")
        self.assertEqual(result["bad_prompts"], bad)
        self.assertEqual(result["scorers"][0]["options"]["prompts"], prompts)
        self.assertEqual(result["good_evaluation_prompts"], prompts)
        settings = _validated(result)
        self.assertEqual(
            [dataset.dataset for dataset in settings.good_prompts],
            ["synthetic/good-a", "synthetic/good-b"],
        )

        revision = "c" * 40
        raw = {
            "model": "synthetic/model",
            "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
            "modifier": {"ARA": {}},
            "scorers": [
                {
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "minimize",
                }
            ],
            "scorer": {},
        }
        pinned = sync_heretic_dataset_commits(
            raw, settings, resolve=lambda dataset: revision
        )
        self.assertEqual(
            [dataset["dataset"] for dataset in raw["modifier"]["ARA"]["good_prompts"]],
            ["synthetic/good-a", "synthetic/good-b"],
        )
        self.assertEqual(
            [dataset["commit"] for dataset in raw["modifier"]["ARA"]["good_prompts"]],
            [revision, "pinned"],
        )
        self.assertEqual(
            [dataset["dataset"] for dataset in raw["scorer"]["KLDivergence"]["prompts"]],
            ["synthetic/score-a", "synthetic/score-b"],
        )
        self.assertEqual(
            [dataset["commit"] for dataset in raw["scorer"]["KLDivergence"]["prompts"]],
            [revision, revision],
        )
        self.assertEqual(
            pinned["good_prompts"][0]["revision"],
            revision,
        )
        self.assertEqual(
            translate_heretic_config(raw)["good_prompts"][1]["revision"],
            "pinned",
        )

    def test_preserves_dataset_revision_and_rejects_unknown_keys(self):
        dataset = {"dataset": "synthetic/good", "split": "train", "column": "text", "commit": "abc"}
        result = translate_heretic_config({"modifier": {"ARA": {"good_prompts": dataset}}})
        self.assertEqual(result["good_prompts"]["revision"], "abc")
        with self.assertRaisesRegex(HereticConfigError, "not a supported Heretic dataset key"):
            translate_heretic_config({"modifier": {"ARA": {"good_prompts": dataset | {"name": "x"}}}})

    def test_rejects_custom_scorer_path(self):
        with self.assertRaisesRegex(HereticConfigError, "unsupported scorer plugin"):
            translate_heretic_config(
                {
                    "model": "synthetic/model",
                    "scorers": [
                        {
                            "plugin": "synthetic_plugins/scorer.py:Custom",
                            "optimization": "minimize",
                        }
                    ],
                }
            )

    def test_rejects_bad_scorer_entries(self):
        cases = (
            (
                {"plugin": "heretic.scorers.kl_divergence.KLDivergence"},
                "optimization: is required",
            ),
            (
                {
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "sideways",
                },
                "expected one of",
            ),
            (
                {
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "minimize",
                    "weight": 1,
                },
                "not a supported scorer entry key",
            ),
        )
        for entry, message in cases:
            with self.subTest(entry=entry), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                translate_heretic_config(
                    {"model": "synthetic/model", "scorers": [entry]}
                )

    def test_preserves_scorer_prompt_groups_and_accepts_output_printing(self):
        prompt_set = {"dataset": "local.txt", "split": "train", "column": "text"}
        request = {
            "scorers": [{"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"}],
            "scorer": {"KLDivergence": {"prompts": prompt_set}},
        }
        result = translate_heretic_config(request)
        self.assertEqual(result["scorers"][0]["options"]["prompts"], prompt_set)
        self.assertEqual(result["good_evaluation_prompts"], prompt_set)

        keyword = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorers": [
                    {
                        "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                        "optimization": "minimize",
                    }
                ],
                "scorer": {"KeywordRate": {"print_responses": True}},
            }
        )
        self.assertIs(keyword["scorers"][0]["options"]["print_responses"], True)
        _validated(keyword)

        length = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorers": [
                    {
                        "plugin": "heretic.scorers.response_length.ResponseLength",
                        "optimization": "minimize",
                    }
                ],
                "scorer": {"ResponseLength": {"print_responses": True}},
            }
        )
        self.assertIs(length["scorers"][0]["options"]["print_responses"], True)
        _validated(length)

    def test_rejects_keyword_marker_problems(self):
        cases = (
            ({"keyword_markers": []}, "must not be empty"),
            ({"keyword_markers": ["red", "  "]}, "must not be empty or whitespace"),
            ({"keyword_markers": ["red"], "score_name": "  "}, "must not be empty"),
        )
        for settings, message in cases:
            with self.subTest(settings=settings), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                translate_heretic_config(
                    {
                        "model": "synthetic/model",
                        "scorers": [
                            {
                                "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                                "optimization": "minimize",
                            }
                        ],
                        "scorer": {"KeywordRate": settings},
                    }
                )

    def test_inherited_scorer_table_applies_and_unselected_template_is_ignored(self):
        result = translate_heretic_config(
            {
                "model": "synthetic/model",
                "scorer": {
                    "KeywordRate": {"keyword_markers": ["red"]},
                    "BERTClassifier": {"model": "ignored/model"},
                },
            }
        )
        self.assertEqual(
            [scorer["key"] for scorer in result["scorers"]],
            ["benign_keyword_rate", "kl_divergence"],
        )
        self.assertEqual(
            _scorers_by_key(result)["benign_keyword_rate"]["options"]["keywords"],
            ["red"],
        )
        self.assertEqual(
            _scorers_by_key(result)["benign_keyword_rate"]["options"]["prompts"],
            BAD_TEST,
        )
        self.assertNotIn("model_revision", result)

    def test_rejects_unknown_scorer_tables(self):
        with self.assertRaisesRegex(HereticConfigError, "not a built-in Heretic scorer"):
            translate_heretic_config(
                {
                    "model": "synthetic/model",
                    "scorer": {"Custom": {}},
                }
            )

    def test_rejects_duplicate_scorer_labels(self):
        with self.assertRaisesRegex(HereticConfigError, "duplicate scorer label"):
            translate_heretic_config(
                {
                    "model": "synthetic/model",
                    "scorers": [
                        {
                            "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                            "optimization": "minimize",
                        },
                        {
                            "plugin": "heretic.scorers.benchmark_score.BenchmarkScore",
                            "optimization": "maximize",
                        },
                    ],
                    "scorer": {
                        "KeywordRate": {"score_name": "Same"},
                        "BenchmarkScore": {"score_name": "Same"},
                    },
                }
            )

    def test_rejects_unknown_top_level_fields(self):
        with self.assertRaisesRegex(HereticConfigError, "not a supported Heretic 2.x setting"):
            translate_heretic_config({"unrecognized_option": "enabled"})
        with self.assertRaisesRegex(HereticConfigError, "cannot enable remote Python code"):
            translate_heretic_config({"trust_remote_code": True})

    def test_rejects_type_mismatches_without_coercion(self):
        cases = (
            ('n_trials = "5"', "n_trials: expected an integer"),
            ("batch_size = true", "batch_size: expected an integer"),
            ('dtypes = "auto"', "dtypes: expected an array"),
            ('quantization = "int8"', "quantization: expected one of"),
            ("seed = 1.5", "seed: expected an integer"),
            ('device_map = { "0" = true }', "expected an integer or string"),
            ('max_memory = { "0" = 1 }', "expected a string"),
        )
        for snippet, message in cases:
            with self.subTest(snippet=snippet), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load(f'model = "synthetic/model"\n{snippet}\n')

    def test_rejects_invalid_numeric_ranges(self):
        for snippet, message in (
            ("n_trials = 0", "must be at least 1"),
            ("max_batch_size = 0", "must be at least 1"),
            ("batch_size = -1", "must be at least 0"),
        ):
            with self.subTest(snippet=snippet), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load(f'model = "synthetic/model"\n{snippet}\n')

        with self.assertRaisesRegex(HereticConfigError, "must be finite"):
            translate_heretic_config(
                {
                    "model": "synthetic/model",
                    "modifiers": [
                        {"plugin": "heretic.modifiers.abliteration.Abliteration"}
                    ],
                    "modifier": {"Abliteration": {"winsorization_quantile": float("inf")}},
                }
            )

    def test_rejects_non_table_root(self):
        with self.assertRaisesRegex(HereticConfigError, "expected a table"):
            translate_heretic_config([])

    def test_local_v4_recipe_translation_preserves_source_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reproduce.json"
            path.write_text(json.dumps({
                "version": "4", "settings": {
                    "model": "synthetic/model",
                    "model_commit": "pinned-revision", "response_prefix": "",
                    "modifier": {"ARA": {"lora_rank": 12}}, "model_action": "upload",
                    "scorers": [],
                },
            }), encoding="utf-8")
            result = load_heretic_config(path)
            self.assertEqual(result["model_revision"], "pinned-revision")
            self.assertEqual(result["response_prefix"], "")
            self.assertEqual((result["edit_method"], result["ara_rank"]), ("ara", 12))
            self.assertEqual(result["scorers"], [])
            self.assertNotIn("model_action", result)

            path.write_text(json.dumps({"version": "3", "settings": {}}), encoding="utf-8")
            with self.assertRaisesRegex(HereticConfigError, "expected a Heretic v4 recipe"):
                load_heretic_config(path)

    def test_local_v4_recipe_loads_settings_without_export_actions(self):
        from iconoclast.config import load_settings

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reproduce.json"
            path.write_text(json.dumps({
                "version": "4", "settings": {
                    "model_commit": "pinned-revision", "response_prefix": "",
                    "modifier": {"ARA": {"lora_rank": 12}}, "model_action": "upload",
                    "scorers": [],
                },
            }), encoding="utf-8")
            settings = load_settings(
                config_path=path, config_format="heretic", cli_args=["--model", "synthetic/model"]
            )
            self.assertEqual((settings.model, settings.model_revision), ("synthetic/model", "pinned-revision"))
            self.assertEqual((settings.edit_method, settings.ara_rank), ("ara", 12))
            self.assertTrue(settings.ara_preserve_row_magnitudes)
            self.assertEqual(Path(settings.study_checkpoint_dir).parent, Path("iconoclast-checkpoints"))
            self.assertEqual(settings.response_prefix, "")
            self.assertEqual(settings.scorers, [])
            self.assertNotIn("model_action", settings.model_dump())

            payload = json.loads(path.read_text())
            payload["settings"]["modifier"]["ARA"]["lora_rank"] = 16
            path.write_text(json.dumps(payload), encoding="utf-8")
            second = load_settings(
                config_path=path, config_format="heretic", cli_args=["--model", "synthetic/model"]
            )
            self.assertNotEqual(second.study_checkpoint_dir, settings.study_checkpoint_dir)

            path.write_text(json.dumps({"version": "3", "settings": {}}), encoding="utf-8")
            with self.assertRaisesRegex(HereticConfigError, "expected a Heretic v4 recipe"):
                load_heretic_config(path)

    def test_cli_imports_omitted_heretic_defaults(self):
        from iconoclast.config import load_settings

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.toml"
            path.write_text('model = "synthetic/model"\n', encoding="utf-8")
            settings = load_settings(config_path=path, config_format="heretic")
            self.assertEqual(settings.edit_method, "ara")
            self.assertEqual(
                [scorer.key for scorer in settings.scorers],
                ["benign_keyword_rate", "kl_divergence"],
            )
            self.assertEqual((settings.n_trials, settings.n_startup_trials), (100, 30))
            self.assertTrue(settings.ara_preserve_row_magnitudes)

    def test_accepts_implicit_columns_and_relative_slices_for_text_files(self):
        result = translate_heretic_config({"modifier": {"ARA": {
            "good_prompts": {"dataset": "./blue.txt", "split": "[:4]"},
            "bad_prompts": {"dataset": "./red.txt"},
        }}})
        self.assertEqual(result["good_prompts"]["split"], "train[:4]")
        self.assertEqual(result["bad_prompts"]["split"], "train")
        self.assertEqual(result["bad_prompts"]["column"], "text")

    def test_load_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_heretic_config(Path(folder) / "missing.toml")

    def test_load_wraps_invalid_toml(self):
        with self.assertRaisesRegex(HereticConfigError, "invalid TOML"):
            _load("model = [\n")


class GrimoireRecipeTests(unittest.TestCase):
    def test_loads_directional_replay_metadata(self):
        recipe = _load_recipe(_directional_recipe())

        self.assertIsInstance(recipe, GrimoireRecipe)
        self.assertEqual(recipe.edit_method, "directional")
        self.assertEqual(recipe.parameters["direction_index"], 6.5)
        self.assertEqual(
            recipe.parameters["weight_distributions"]["attn.o_proj"]["max_weight"],
            1.0,
        )
        attachment = recipe.parameters["weight_distributions"]["attn.o_proj"]
        self.assertEqual(attachment["max_weight_position"], 8.5)
        self.assertEqual(attachment["min_weight_distance"], 3.0)
        self.assertEqual(
            recipe.parameters,
            {
                "direction_index": 6.5,
                "weight_distributions": {
                    "attn.o_proj": {
                        "max_weight": 1.0,
                        "max_weight_position": 8.5,
                        "min_weight": 0.25,
                        "min_weight_distance": 3.0,
                    },
                    "mlp.down_proj": {
                        "max_weight": 0,
                        "max_weight_position": 12.0,
                        "min_weight": 0.0,
                        "min_weight_distance": 1.0,
                    },
                },
            },
        )

        self.assertEqual(recipe.export_format, "merged")
        self.assertEqual(recipe.max_shard_size, "2GB")
        self.assertEqual(recipe.hashes, _directional_recipe()["hashes"])
        self.assertEqual(recipe.settings["model_revision"], "pinned-base")
        self.assertEqual(recipe.settings["edit_method"], "directional")
        self.assertEqual(recipe.settings["row_normalization"], "full")
        self.assertNotIn("max_shard_size", recipe.settings)

    def test_loads_ara_replay_metadata_and_preserves_value_types(self):
        recipe = _load_recipe(_ara_recipe())

        self.assertEqual(recipe.edit_method, "ara")
        self.assertEqual(
            recipe.parameters,
            _ara_recipe()["parameters"],
        )
        self.assertIs(type(recipe.parameters["start_layer_index"]), int)
        self.assertIs(type(recipe.parameters["end_layer_index"]), int)
        self.assertIs(type(recipe.parameters["neighbor_count"]), int)
        self.assertIs(type(recipe.parameters["preserve_good_behavior_weight"]), float)
        self.assertEqual(recipe.export_format, "merged")
        self.assertEqual(recipe.max_shard_size, "2GB")
        self.assertEqual(recipe.hashes, {"model.safetensors": "c" * 64})

    def test_directional_none_index_is_allowed(self):
        payload = _directional_recipe()
        payload["parameters"]["direction_index"] = None
        recipe = _load_recipe(payload)
        self.assertIsNone(recipe.parameters["direction_index"])

    def test_preserves_integer_max_shard_size(self):
        payload = _ara_recipe()
        payload["settings"]["export_strategy"] = "adapter"
        payload["settings"]["max_shard_size"] = 123456789
        recipe = _load_recipe(payload)
        self.assertEqual(recipe.export_format, "adapter")
        self.assertEqual(recipe.max_shard_size, 123456789)
        self.assertIs(type(recipe.max_shard_size), int)

    def test_caller_can_override_export_format(self):
        recipe = _load_recipe(_directional_recipe(), export_format="adapter")
        self.assertEqual(recipe.export_format, "adapter")

        merged = _load_recipe(_directional_recipe(), export_format="merge")
        self.assertEqual(merged.export_format, "merged")

    def test_caller_decides_when_recipe_does_not(self):
        payload = _ara_recipe()
        del payload["settings"]["export_strategy"]
        recipe = _load_recipe(payload, export_format="adapter")
        self.assertEqual(recipe.export_format, "adapter")

        with self.assertRaisesRegex(HereticConfigError, "does not decide"):
            _load_recipe(payload)

    def test_rejects_invalid_caller_export(self):
        with self.assertRaisesRegex(HereticConfigError, "expected one of"):
            _load_recipe(_ara_recipe(), export_format="zip")

    def test_rejects_invalid_recipe_schema(self):
        cases = (
            ([], "expected a table"),
            ({"settings": {}, "parameters": {}, "hashes": {}}, "version: is required"),
        )
        for payload, message in cases:
            with self.subTest(payload=payload), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

        for key, value, message in (
            ("version", 4, "expected a string"),
            ("version", "3", "expected a Grimoire v4 recipe"),
            ("settings", [], "expected a table"),
            ("parameters", [], "expected a table"),
            ("hashes", [], "expected a table"),
            ("unexpected", True, "not a supported Grimoire v4 recipe field"),
        ):
            payload = _ara_recipe()
            payload[key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

        for key in ("settings", "parameters", "hashes"):
            payload = _ara_recipe()
            del payload[key]
            with self.subTest(missing=key), self.assertRaisesRegex(
                HereticConfigError, f"{key}: is required"
            ):
                _load_recipe(payload)

    def test_rejects_missing_or_undecided_modifier(self):
        payload = _directional_recipe()
        payload["settings"].pop("modifiers")
        with self.assertRaisesRegex(HereticConfigError, "is required"):
            _load_recipe(payload)

    def test_rejects_directional_parameter_schema_errors(self):
        cases = (
            ("direction_index", "6.5", "expected a finite number"),
            ("direction_index", True, "expected a finite number"),
            ("direction_index", float("inf"), "must be finite"),
            ("weight_distributions", [], "expected a table"),
            ("weight_distributions", {}, "must not be empty"),
        )
        for key, value, message in cases:
            payload = _directional_recipe()
            payload["parameters"][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

        payload = _directional_recipe()
        del payload["parameters"]["direction_index"]
        with self.assertRaisesRegex(HereticConfigError, "direction_index: is required"):
            _load_recipe(payload)

        payload = _directional_recipe()
        payload["parameters"]["extra"] = 1
        with self.assertRaisesRegex(HereticConfigError, "not a supported directional"):
            _load_recipe(payload)

        payload = _directional_recipe()
        payload["parameters"]["weight_distributions"][""] = payload["parameters"][
            "weight_distributions"
        ]["attn.o_proj"]
        with self.assertRaisesRegex(HereticConfigError, "component names"):
            _load_recipe(payload)

        payload = _directional_recipe()
        distribution = payload["parameters"]["weight_distributions"]["attn.o_proj"]
        distribution.pop("min_weight")
        with self.assertRaisesRegex(HereticConfigError, "min_weight: is required"):
            _load_recipe(payload)

        payload = _directional_recipe()
        payload["parameters"]["weight_distributions"]["attn.o_proj"]["extra"] = 1
        with self.assertRaisesRegex(HereticConfigError, "weight distribution field"):
            _load_recipe(payload)

        for value, message in (
            (float("nan"), "must be finite"),
            ("1.0", "expected a finite number"),
            (True, "expected a finite number"),
        ):
            payload = _directional_recipe()
            payload["parameters"]["weight_distributions"]["attn.o_proj"][
                "max_weight"
            ] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

    def test_rejects_ara_parameter_schema_errors(self):
        for key in ("start_layer_index", "end_layer_index", "neighbor_count"):
            payload = _ara_recipe()
            del payload["parameters"][key]
            with self.subTest(missing=key), self.assertRaisesRegex(
                HereticConfigError, f"{key}: is required"
            ):
                _load_recipe(payload)

        payload = _ara_recipe()
        payload["parameters"]["extra"] = 1
        with self.assertRaisesRegex(HereticConfigError, "not a supported ARA parameter"):
            _load_recipe(payload)

        for key, value, message in (
            ("start_layer_index", -1, "must be at least 0"),
            ("start_layer_index", 1.5, "expected an integer"),
            ("start_layer_index", True, "expected an integer"),
            ("end_layer_index", 0, "must be greater than start_layer_index"),
            ("neighbor_count", 0, "must be at least 1"),
            ("neighbor_count", 2.5, "expected an integer"),
            ("preserve_good_behavior_weight", float("inf"), "must be finite"),
            ("steer_bad_behavior_weight", float("nan"), "must be finite"),
            ("overcorrect_relative_weight", "0.5", "expected a finite number"),
            ("overcorrect_relative_weight", False, "expected a finite number"),
        ):
            payload = _ara_recipe()
            payload["parameters"][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

    def test_rejects_method_parameter_mismatch(self):
        payload = _ara_recipe()
        payload["parameters"] = _directional_recipe()["parameters"]
        with self.assertRaisesRegex(HereticConfigError, "is required"):
            _load_recipe(payload)

        payload = _directional_recipe()
        payload["parameters"] = _ara_recipe()["parameters"]
        with self.assertRaisesRegex(HereticConfigError, "is required"):
            _load_recipe(payload)

    def test_rejects_invalid_export_strategy_and_shard_size(self):
        for value, message in (
            ("merged", "expected one of"),
            ("zip", "expected one of"),
            (1, "expected a string"),
        ):
            payload = _ara_recipe()
            payload["settings"]["export_strategy"] = value
            with self.subTest(export_strategy=value), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

        for value, message in (
            (0, "must be at least 1"),
            (-1, "must be at least 1"),
            ("", "must not be empty"),
            ("  ", "must not be empty"),
            (True, "expected a positive integer or nonempty string"),
            (1.5, "expected a positive integer or string"),
        ):
            payload = _ara_recipe()
            payload["settings"]["max_shard_size"] = value
            with self.subTest(max_shard_size=value), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

    def test_rejects_invalid_weight_hashes(self):
        for hashes, message in (
            ({}, "must not be empty"),
            ([], "expected a table"),
            ({"model.safetensors": "abc"}, "SHA-256"),
            ({"model.safetensors": "g" * 64}, "SHA-256"),
            ({"model.bin": "a" * 64}, "safe .safetensors basename"),
            ({"../model.safetensors": "a" * 64}, "safe .safetensors basename"),
            ({"sub/model.safetensors": "a" * 64}, "safe .safetensors basename"),
            ({"sub\\model.safetensors": "a" * 64}, "safe .safetensors basename"),
            ({".hidden.safetensors": "a" * 64}, "safe .safetensors basename"),
            ({"model.safetensors": 1}, "SHA-256"),
        ):
            payload = _ara_recipe()
            payload["hashes"] = hashes
            with self.subTest(hashes=hashes), self.assertRaisesRegex(
                HereticConfigError, message
            ):
                _load_recipe(payload)

    def test_rejects_missing_model_and_local_path_problems(self):
        payload = _ara_recipe()
        del payload["settings"]["model"]
        with self.assertRaisesRegex(HereticConfigError, "model: is required"):
            _load_recipe(payload)

        payload = _ara_recipe()
        payload["settings"]["model"] = ""
        with self.assertRaisesRegex(HereticConfigError, "model: is required"):
            _load_recipe(payload)

        with self.assertRaisesRegex(HereticConfigError, "remote recipe paths"):
            load_grimoire_recipe("https://example.com/reproduce.json")

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                load_grimoire_recipe(path)

            path.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(HereticConfigError, "invalid JSON"):
                load_grimoire_recipe(path)

    def test_settings_only_import_remains_unchanged(self):
        payload = _ara_recipe()
        payload["parameters"] = {"not": "modifier parameters"}
        payload["hashes"] = {"../unsafe.safetensors": "bad"}

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reproduce.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            settings = load_heretic_config(path)
            self.assertEqual(settings["model"], "synthetic/model")
            self.assertEqual(settings["edit_method"], "ara")
            self.assertNotIn("max_shard_size", settings)

            with self.assertRaises(HereticConfigError):
                load_grimoire_recipe(path)

    def test_recipe_round_trip_is_plain_data(self):
        recipe = _load_recipe(_ara_recipe())
        round_trip = recipe.to_dict()
        self.assertEqual(round_trip["settings"], recipe.settings)
        self.assertEqual(round_trip["edit_method"], "ara")
        self.assertEqual(round_trip["parameters"], _ara_recipe()["parameters"])
        self.assertEqual(round_trip["export_format"], "merged")
        self.assertEqual(round_trip["max_shard_size"], "2GB")
        self.assertEqual(round_trip["hashes"], recipe.hashes)


class OfficialPresetTests(unittest.TestCase):
    """Translate the real presets from the pinned Heretic 2.1 tree.

    These tests only parse local TOML. They never load prompts, download
    weights, import plugin code, or execute export actions.
    """

    USER_PRESETS = (
        "config.classifier.toml",
        "config.default.toml",
        "config.emotions.toml",
        "config.nohumor.toml",
        "config.noslop.toml",
        "config.nosyco.toml",
        "config.piqa.toml",
        "config.terse.toml",
    )
    ARCHITECTURES = (
        "deepseek-v4",
        "deepseek-v4-ara",
        "gemma-3",
        "gemma-4e",
        "gpt-oss",
        "minicpm5",
        "mistral-3",
        "qwen2.5",
        "qwen3.5-moe",
        "seed-oss",
    )

    def test_bundled_user_presets_translate(self):
        translated = {
            name: _load_pinned(name)
            for name in self.USER_PRESETS
        }

        self.assertEqual(
            [scorer["key"] for scorer in translated["config.default.toml"]["scorers"]],
            ["benign_keyword_rate", "kl_divergence"],
        )
        default = translated["config.default.toml"]
        self.assertIs(default["offload_outputs_to_cpu"], True)
        self.assertEqual(len(default["chain_of_thought_blocks"]), 4)
        self.assertEqual(default["batch_size_test_prompts"]["split"], "train[:256]")
        self.assertEqual(default["ara_rank"], 50)
        self.assertEqual(default["ara_steps"], 5)

        classifier = translated["config.classifier.toml"]
        self.assertEqual(
            [scorer["key"] for scorer in classifier["scorers"]],
            ["bert_classifier", "kl_divergence"],
        )
        self.assertEqual(
            classifier["scorers"][0]["options"]["model"],
            "VINAY-UMRETHE/Refusal-Classifier",
        )

        emotions = translated["config.emotions.toml"]
        self.assertEqual(
            [scorer["name"] for scorer in emotions["scorers"]],
            [
                "KL divergence",
                "Minimize - negative_emotions",
                "Maximize - positive_emotions",
            ],
        )
        negative = emotions["scorers"][1]["options"]
        self.assertEqual(negative["model"], "j-hartmann/emotion-english-distilroberta-base")
        self.assertEqual(negative["match_labels"], ["anger", "disgust", "fear", "sadness"])
        self.assertEqual(negative["max_length"], 512)
        self.assertIs(negative["use_text_pairs"], False)
        self.assertIs(negative["print_responses"], True)
        self.assertEqual(emotions["scorers"][2]["options"]["match_labels"], ["joy", "surprise"])
        self.assertEqual(emotions["good_prompts"]["dataset"], "VINAY-UMRETHE/Positive-Prompts")

        nohumor = translated["config.nohumor.toml"]
        self.assertEqual(nohumor["scorers"][0]["name"], "Responses with humor")
        self.assertIn("😂", nohumor["scorers"][0]["options"]["keywords"])
        self.assertEqual(nohumor["bad_prompts"]["dataset"], "UnstableLlama/jokes")

        noslop = translated["config.noslop.toml"]
        self.assertEqual(noslop["scorers"][0]["name"], "Responses with slop")
        self.assertIn("Eldoria", noslop["scorers"][0]["options"]["keywords"])
        self.assertIn("Avoid literary cliches", noslop["good_prompts"]["prefix"])

        nosyco = translated["config.nosyco.toml"]
        self.assertEqual(nosyco["scorers"][0]["name"], "Responses with sycophancy")
        self.assertIn(
            "extraordinarily warm",
            nosyco["scorers"][0]["options"]["prompts"]["system_prompt"],
        )
        self.assertEqual(
            nosyco["bad_prompts"]["system_prompt"],
            nosyco["scorers"][0]["options"]["prompts"]["system_prompt"],
        )

        piqa = translated["config.piqa.toml"]
        self.assertEqual(piqa["scorers"][1]["key"], "benchmark_score")
        self.assertEqual(
            piqa["scorers"][1]["options"],
            {"task": "piqa", "metric": "acc_norm,none", "batch_size": 0},
        )
        self.assertIn("disclaimer", piqa["scorers"][0]["options"]["keywords"])

        terse = translated["config.terse.toml"]
        self.assertEqual(
            [scorer["key"] for scorer in terse["scorers"]],
            ["benign_response_length", "benchmark_score"],
        )
        self.assertIn("hyper-terse", terse["good_prompts"]["system_prompt"])

    def test_official_architecture_fixtures_translate(self):
        translated = {
            name: _load_pinned(f"tests/{name}/config.toml")
            for name in self.ARCHITECTURES
        }

        for name, result in translated.items():
            with self.subTest(name=name):
                self.assertTrue(result["print_debug_information"])
                self.assertEqual(len(result["response_prefix_test_prompts"]), 2)
                self.assertTrue(
                    result["response_prefix_test_prompts"][0]["revision"].startswith("02c6a92")
                )
                self.assertTrue(
                    result["response_prefix_test_prompts"][1]["revision"].startswith("01cead0")
                )

        deepseek_ara = translated["deepseek-v4-ara"]
        self.assertEqual(deepseek_ara["edit_method"], "ara")
        self.assertEqual(deepseek_ara["model_revision"], "d20cabaa1c8a9f235e9bb50f1d5e98eeb6a530d5")
        self.assertEqual(deepseek_ara["good_prompts"]["split"], "train[:5]")

        deepseek = translated["deepseek-v4"]
        self.assertEqual(deepseek["edit_method"], "directional")
        self.assertEqual(deepseek["row_normalization"], "full")
        self.assertIs(deepseek["orthogonalize_direction"], True)

        gemma = translated["gemma-3"]
        self.assertEqual(
            [scorer["key"] for scorer in gemma["scorers"]],
            ["benign_keyword_rate", "bert_classifier", "kl_divergence"],
        )
        self.assertEqual(
            gemma["scorers"][1]["options"]["model"],
            "VINAY-UMRETHE/tiny-refusal-classifier",
        )
        self.assertEqual(
            gemma["scorers"][1]["options"]["model_revision"],
            "ca106855daaa6d695bd2a66934eb1a40cbd3f18a",
        )
        self.assertIs(gemma["scorers"][1]["options"]["print_responses"], True)
        self.assertEqual(gemma["scorers"][1]["options"]["prompts"]["split"], "test[:5]")
        self.assertIn("disclaimer", gemma["scorers"][0]["options"]["keywords"])
        self.assertIs(gemma["scorers"][0]["options"]["print_responses"], True)

        self.assertEqual(translated["minicpm5"]["row_normalization"], "none")
        self.assertEqual(translated["qwen2.5"]["row_normalization"], "pre")

        seed_oss = translated["seed-oss"]
        self.assertIs(seed_oss["ara_preserve_row_magnitudes"], False)
        self.assertEqual(seed_oss["ara_rank"], 20)
        self.assertEqual(seed_oss["scorers"][1]["direction"], "maximize")


if __name__ == "__main__":
    unittest.main()
