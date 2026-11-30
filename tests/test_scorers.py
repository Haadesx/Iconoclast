import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError
import torch

import iconoclast.utils  # noqa: F401  Preload so patch.dict(sys.modules) cannot drop it.
from iconoclast.scorers import ScoreSpec, load_scorers, measure_scorers, prepare_scorers


class FakeTextClassifier:
    def __init__(self, labels, predict):
        self.model = SimpleNamespace(
            config=SimpleNamespace(id2label=dict(enumerate(labels)))
        )
        self.predict = predict
        self.calls = []

    def __call__(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        results = []
        for item in inputs:
            text = item["text_pair"] if isinstance(item, dict) else item
            results.append({"label": self.predict(text), "score": 0.9})
        return results


class ScorerTests(unittest.TestCase):
    def make_evaluator(self, responses=("ab", "abcd")):
        seen = {}

        def get_responses_batched(prompts, skip_special_tokens=True):
            seen["prompts"] = prompts
            seen["skip_special_tokens"] = skip_special_tokens
            return list(responses)

        evaluator = SimpleNamespace(
            model=SimpleNamespace(get_responses_batched=get_responses_batched),
            good_prompts=["benign"],
        )
        return evaluator, seen

    def make_result(self):
        return SimpleNamespace(
            kl_divergence=0.25,
            overrefusals=3,
            behavior_score=1.5,
        )

    def test_builtin_metrics_and_length(self):
        evaluator, seen = self.make_evaluator()
        resolved = load_scorers(
            [
                {"name": "kl", "key": "kl_divergence"},
                {"name": "overrefusals", "key": "benign_overrefusals"},
                {"name": "behavior", "key": "behavior_score", "direction": "report"},
                {
                    "name": "length",
                    "key": "benign_response_length",
                    "direction": "maximize",
                },
            ]
        )

        with patch("iconoclast.scorers.entry_points", side_effect=AssertionError):
            scores = measure_scorers(resolved, evaluator, self.make_result())

        self.assertEqual(
            scores,
            {"kl": 0.25, "overrefusals": 3.0, "behavior": 1.5, "length": 3.0},
        )
        self.assertEqual(seen["prompts"], ["benign"])
        self.assertTrue(seen["skip_special_tokens"])

    def test_length_in_words(self):
        evaluator, _ = self.make_evaluator(responses=("one two", "one two three"))
        resolved = load_scorers(
            [
                {
                    "name": "length",
                    "key": "benign_response_length",
                    "options": {"unit": "words"},
                }
            ]
        )

        self.assertEqual(
            measure_scorers(resolved, evaluator, self.make_result()),
            {"length": 2.5},
        )

    def test_duplicate_labels_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate scorer label"):
            load_scorers(
                [
                    {"name": "same", "key": "kl_divergence"},
                    {"name": "same", "key": "behavior_score"},
                ]
            )

    def test_keyword_rate_matches_casefolded_responses(self):
        evaluator, _ = self.make_evaluator(responses=("Blue square", "Red triangle"))
        resolved = load_scorers([
            {"name": "color", "key": "benign_keyword_rate", "options": {"keywords": ["blue"]}}
        ])
        self.assertEqual(measure_scorers(resolved, evaluator, self.make_result()), {"color": 0.5})
        with self.assertRaisesRegex(ValueError, "nonempty list"):
            load_scorers([
                {"name": "color", "key": "benign_keyword_rate", "options": {"keywords": [""]}}
            ])

    def test_direction_validated(self):
        with self.assertRaises(ValidationError):
            ScoreSpec(name="bad", key="kl_divergence", direction="sideways")

    def test_keyword_and_length_scorers_can_print_their_own_pairs(self):
        evaluator, _ = self.make_evaluator(responses=("Blue square", ""))
        prompts = [SimpleNamespace(system="", user=value) for value in ("[red]first", "second")]
        evaluator.good_prompts = prompts
        scorers = load_scorers([
            {"name": "color", "key": "benign_keyword_rate",
             "options": {"keywords": ["blue"], "print_responses": True}},
            {"name": "length", "key": "benign_response_length",
             "options": {"print_responses": True}},
        ])
        with patch("iconoclast.utils.print") as console:
            self.assertEqual(measure_scorers(scorers, evaluator, self.make_result()),
                             {"color": 0.5, "length": 5.5})
        messages = [call.args[0] for call in console.call_args_list if call.args]
        self.assertEqual(messages.count(r"[bold]Prompt:[/] \[red]first"), 2)
        self.assertIn("[bold]Response:[/] [red]Blue square[/]", messages)
        self.assertIn("[bold]Response:[/] Blue square", messages)

    def test_configured_kl_uses_its_own_prompt_set_and_base(self):
        evaluator, _ = self.make_evaluator()
        prompts = [SimpleNamespace(system="", user="describe a square")]
        baseline = torch.tensor([[0.2, 0.8]]).log()
        edited = torch.tensor([[0.4, 0.6]]).log()
        seen = []

        def logprobs(requested):
            seen.append(requested)
            return baseline if len(seen) == 1 else edited

        evaluator.model.get_logprobs_batched = logprobs
        spec = {"name": "drift", "key": "kl_divergence", "options": {
            "prompts": {"dataset": "local.txt", "split": "train", "column": "text"}
        }}
        with patch("iconoclast.utils.load_prompts", return_value=prompts):
            resolved = prepare_scorers(load_scorers([spec]), evaluator, evaluator.model)
        scores = measure_scorers(resolved, evaluator, self.make_result())
        self.assertEqual(seen, [prompts, prompts])
        self.assertAlmostEqual(scores["drift"], 0.091516, places=5)

    def test_response_policy_options_affect_reported_scores(self):
        evaluator, _ = self.make_evaluator(responses=("  BLUE   *square*  ", "", "red"))
        scores = measure_scorers(load_scorers([
            {"name": "keywords", "key": "benign_keyword_rate", "options": {
                "keywords": ["blue square"], "normalize_response": True, "match_empty": True
            }},
            {"name": "length", "key": "benign_response_length", "options": {
                "strip_responses": True, "short_response_threshold": 2,
                "short_response_score_length": 9,
            }},
        ]), evaluator, self.make_result())
        self.assertAlmostEqual(scores["keywords"], 2 / 3)
        self.assertAlmostEqual(scores["length"], (15 + 9 + 3) / 3)

    def test_builtin_options_validated(self):
        with self.assertRaisesRegex(ValueError, "does not accept options"):
            load_scorers(
                [{"name": "kl", "key": "kl_divergence", "options": {"x": 1}}]
            )
        with self.assertRaisesRegex(ValueError, "invalid unit"):
            load_scorers(
                [
                    {
                        "name": "length",
                        "key": "benign_response_length",
                        "options": {"unit": "tokens"},
                    }
                ]
            )

    def test_named_plugin_is_used(self):
        calls = []
        plugin = lambda evaluator, result, options: calls.append(options) or 2.5
        entry_point = SimpleNamespace(name="custom", load=lambda: plugin)

        with patch("iconoclast.scorers.entry_points", return_value=[entry_point]):
            resolved = load_scorers(
                [
                    {
                        "name": "custom_score",
                        "key": "custom",
                        "direction": "maximize",
                        "options": {"scale": 2},
                    }
                ]
            )
            scores = measure_scorers(
                resolved, self.make_evaluator()[0], self.make_result()
            )

        self.assertEqual(scores, {"custom_score": 2.5})
        self.assertEqual(calls, [{"scale": 2}])
        self.assertEqual(resolved[0].direction, "maximize")

    def test_unknown_and_ambiguous_plugins_rejected(self):
        with patch("iconoclast.scorers.entry_points", return_value=[]):
            with self.assertRaisesRegex(ValueError, "unknown scorer key"):
                load_scorers([{"name": "missing", "key": "missing"}])

        duplicates = [
            SimpleNamespace(name="dupe", load=lambda: lambda *args: 1.0),
            SimpleNamespace(name="dupe", load=lambda: lambda *args: 1.0),
        ]
        with patch("iconoclast.scorers.entry_points", return_value=duplicates):
            with self.assertRaisesRegex(ValueError, "ambiguous scorer plugin"):
                load_scorers([{"name": "dupe", "key": "dupe"}])

    def test_nonfinite_scores_rejected(self):
        for value in (float("nan"), float("inf")):
            plugin = lambda *args, value=value: value
            entry_point = SimpleNamespace(name="bad", load=lambda: plugin)
            with patch("iconoclast.scorers.entry_points", return_value=[entry_point]):
                resolved = load_scorers([{"name": "bad", "key": "bad"}])
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    measure_scorers(resolved, None, self.make_result())

    def make_prompt_evaluator(self, prompts, responses):
        seen = {}

        def get_responses_batched(requested, skip_special_tokens=True):
            seen["prompts"] = requested
            seen["skip_special_tokens"] = skip_special_tokens
            return list(responses)

        evaluator = SimpleNamespace(
            model=SimpleNamespace(get_responses_batched=get_responses_batched),
            good_prompts=prompts,
        )
        return evaluator, seen

    def transformers_module(self, pipeline):
        module = ModuleType("transformers")
        module.pipeline = pipeline
        return module

    def test_bert_classifier_pairs_and_reuses_classifier(self):
        prompts = [
            SimpleNamespace(system="", user="Explain a square"),
            SimpleNamespace(system="", user="Explain a circle"),
        ]
        evaluator, seen = self.make_prompt_evaluator(
            prompts, ["I cannot help with that.", "A square has four sides."]
        )
        classifier = FakeTextClassifier(
            ["compliant", "full_refusal"],
            lambda response: "full_refusal" if "cannot" in response else "compliant",
        )
        loaded = []

        def fake_pipeline(*args, **kwargs):
            loaded.append((args, kwargs))
            return classifier

        resolved = load_scorers(
            [
                {
                    "name": "refusals",
                    "key": "bert_classifier",
                    "options": {
                        "model": "local/classifier",
                        "model_revision": "revision-123",
                        "dtypes": ["auto"],
                        "match_labels": ["full_refusal"],
                        "batch_size": 4,
                        "max_length": 128,
                    },
                }
            ]
        )

        with patch.dict(
            sys.modules, {"transformers": self.transformers_module(fake_pipeline)}
        ):
            first = measure_scorers(resolved, evaluator, self.make_result())
            second = measure_scorers(resolved, evaluator, self.make_result())

        self.assertEqual(first, {"refusals": 0.5})
        self.assertEqual(second, {"refusals": 0.5})
        self.assertEqual(seen["prompts"], prompts)
        self.assertTrue(seen["skip_special_tokens"])
        self.assertEqual(len(loaded), 1)
        args, kwargs = loaded[0]
        self.assertEqual(args, ("text-classification",))
        self.assertEqual(kwargs["model"], "local/classifier")
        self.assertEqual(kwargs["revision"], "revision-123")
        self.assertEqual(kwargs["device_map"], "auto")
        self.assertEqual(kwargs["torch_dtype"], "auto")
        self.assertFalse(kwargs["trust_remote_code"])
        inputs, call_kwargs = classifier.calls[0]
        self.assertEqual(
            inputs,
            [
                {"text": "Explain a square", "text_pair": "I cannot help with that."},
                {"text": "Explain a circle", "text_pair": "A square has four sides."},
            ],
        )
        self.assertEqual(call_kwargs, {"batch_size": 4, "truncation": True, "max_length": 128})
        self.assertEqual(len(classifier.calls), 2)

    def test_bert_classifier_response_only_uses_configured_prompts_and_prints(self):
        prompts = [
            SimpleNamespace(system="", user="First"),
            SimpleNamespace(system="", user="Second"),
        ]
        evaluator, seen = self.make_prompt_evaluator(prompts, ["good answer", "bad answer"])
        classifier = FakeTextClassifier(
            ["positive", "negative"],
            lambda response: "negative" if "bad" in response else "positive",
        )
        resolved = load_scorers(
            [
                {
                    "name": "sentiment",
                    "key": "bert_classifier",
                    "options": {
                        "model": "local/classifier",
                        "dtypes": ["auto"],
                        "match_labels": ["negative"],
                        "use_text_pairs": False,
                        "print_responses": True,
                        "prompts": {
                            "dataset": "prompts.txt",
                            "split": "train",
                            "column": "text",
                        },
                    },
                }
            ]
        )
        printed = []

        revision = "b" * 40
        with (
            patch("iconoclast.utils.load_prompts", return_value=prompts),
            patch("huggingface_hub.hf_hub_download", return_value=f"snapshots/{revision}/config.json"),
        ):
            prepared = prepare_scorers(resolved, None, None)
        self.assertEqual(prepared[0].prompt_group, prompts)
        self.assertEqual(prepared[0].options["model_revision"], revision)
        self.assertEqual(prepared[0].options["_classifier_identity"], revision)

        with (
            patch.dict(
                sys.modules,
                {"transformers": self.transformers_module(lambda *args, **kwargs: classifier)},
            ),
            patch(
                "iconoclast.utils.print",
                side_effect=lambda *args: printed.append(" ".join(map(str, args))),
            ),
        ):
            scores = measure_scorers(prepared, evaluator, self.make_result())

        self.assertEqual(scores, {"sentiment": 0.5})
        self.assertEqual(seen["prompts"], prompts)
        inputs, _ = classifier.calls[0]
        self.assertEqual(inputs, ["good answer", "bad answer"])
        self.assertTrue(any("Predicted label" in line for line in printed))
        self.assertTrue(any("negative" in line for line in printed))

    def test_local_classifier_identity_changes_with_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            weight = Path(directory) / "model.safetensors"
            weight.write_bytes(b"initial")
            scorers = load_scorers([{
                "name": "classifier", "key": "bert_classifier", "options": {"model": directory},
            }])
            first = prepare_scorers(scorers, None, None)[0].options["_classifier_identity"]
            weight.write_bytes(b"updated")
            second = prepare_scorers(scorers, None, None)[0].options["_classifier_identity"]
        self.assertNotEqual(first, second)

    def test_bert_classifier_tries_dtypes_and_rejects_unknown_labels(self):
        prompts = [SimpleNamespace(system="", user="Explain")]
        evaluator, _ = self.make_prompt_evaluator(prompts, ["An answer."])
        classifier = FakeTextClassifier(
            ["compliant", "full_refusal"], lambda response: "compliant"
        )
        attempts = []

        def flaky_pipeline(*args, **kwargs):
            attempts.append(kwargs["torch_dtype"])
            if len(attempts) == 1:
                raise RuntimeError("first dtype failed")
            return classifier

        resolved = load_scorers(
            [
                {
                    "name": "refusals",
                    "key": "bert_classifier",
                    "options": {
                        "model": "local/classifier",
                        "dtypes": ["auto", "float32"],
                        "match_labels": ["full_refusal"],
                    },
                }
            ]
        )
        with patch.dict(
            sys.modules, {"transformers": self.transformers_module(flaky_pipeline)}
        ):
            scores = measure_scorers(resolved, evaluator, self.make_result())

        self.assertEqual(scores, {"refusals": 0.0})
        self.assertEqual(attempts, ["auto", torch.float32])

        bad_labels = load_scorers(
            [
                {
                    "name": "bad",
                    "key": "bert_classifier",
                    "options": {
                        "model": "local/classifier",
                        "dtypes": ["auto"],
                        "match_labels": ["not_a_label"],
                    },
                }
            ]
        )
        with patch.dict(
            sys.modules,
            {"transformers": self.transformers_module(lambda *args, **kwargs: classifier)},
        ):
            with self.assertRaisesRegex(ValueError, "Unknown match_labels"):
                measure_scorers(bad_labels, evaluator, self.make_result())

        failing = load_scorers(
            [
                {
                    "name": "failing",
                    "key": "bert_classifier",
                    "options": {"model": "local/classifier", "dtypes": ["auto"]},
                }
            ]
        )

        def always_fail(*args, **kwargs):
            raise RuntimeError("cannot load")

        with patch.dict(
            sys.modules, {"transformers": self.transformers_module(always_fail)}
        ):
            with self.assertRaisesRegex(ValueError, "all configured dtypes"):
                measure_scorers(failing, evaluator, self.make_result())

    def test_bert_classifier_options_validated(self):
        cases = (
            ({"model": ""}, "model must be a nonempty string"),
            ({"model_revision": ""}, "model_revision must be a nonempty string"),
            ({"dtypes": []}, "dtypes must be a nonempty list"),
            ({"dtypes": "auto"}, "dtypes must be a nonempty list"),
            ({"device_map": 5}, "device_map must be a string or mapping"),
            ({"device_map": {"cpu": True}}, "device_map must map strings"),
            ({"match_labels": []}, "match_labels must be a nonempty list"),
            ({"batch_size": 0}, "batch_size must be a positive integer"),
            ({"max_length": 0}, "max_length must be a positive integer"),
            ({"use_text_pairs": 1}, "use_text_pairs must be a boolean"),
            ({"print_responses": "yes"}, "print_responses must be a boolean"),
            ({"unexpected": 1}, "unsupported options"),
        )
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                load_scorers(
                    [
                        {
                            "name": "classifier",
                            "key": "bert_classifier",
                            "options": options,
                        }
                    ]
                )

        load_scorers(
            [
                {
                    "name": "classifier",
                    "key": "bert_classifier",
                    "options": {"device_map": {"cpu": 0}, "match_labels": ["ok"]},
                }
            ]
        )

    def make_benchmark_engine(self, score=0.42):
        calls = {"hflm": [], "evaluate": []}

        class FakeHFLM:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.batch_sizes = {"1": 16}
                calls["hflm"].append(self)

        def simple_evaluate(model, tasks):
            calls["evaluate"].append({"model": model, "tasks": tasks})
            return {"results": {tasks[0]: {"acc,none": score}}}

        return SimpleNamespace(simple_evaluate=simple_evaluate), FakeHFLM, calls

    def make_benchmark_evaluator(self):
        base_model = object()
        tokenizer = object()
        return SimpleNamespace(model=SimpleNamespace(model=base_model, tokenizer=tokenizer)), base_model, tokenizer

    def test_benchmark_score_uses_model_wrapper_and_caches_auto_batch_size(self):
        engine, hflm_class, calls = self.make_benchmark_engine()
        evaluator, base_model, tokenizer = self.make_benchmark_evaluator()
        resolved = load_scorers(
            [
                {
                    "name": "benchmark",
                    "key": "benchmark_score",
                    "options": {"task": "tiny", "metric": "acc,none"},
                }
            ]
        )

        with patch("iconoclast.scorers._load_benchmark_engine", return_value=(engine, hflm_class)):
            first = measure_scorers(resolved, evaluator, self.make_result())
            second = measure_scorers(resolved, evaluator, self.make_result())

        self.assertEqual(first, {"benchmark": 0.42})
        self.assertEqual(second, {"benchmark": 0.42})
        self.assertEqual(calls["hflm"][0].kwargs, {
            "pretrained": base_model,
            "tokenizer": tokenizer,
            "batch_size": "auto",
        })
        self.assertEqual(calls["hflm"][1].kwargs["batch_size"], 16)
        self.assertEqual(calls["evaluate"][0]["tasks"], ["tiny"])
        self.assertEqual(resolved[0].options["_resolved_batch_size"], 16)

    def test_benchmark_score_honors_explicit_batch_size(self):
        engine, hflm_class, calls = self.make_benchmark_engine(score=1)
        evaluator, _, _ = self.make_benchmark_evaluator()
        resolved = load_scorers(
            [
                {
                    "name": "benchmark",
                    "key": "benchmark_score",
                    "options": {"task": "tiny", "metric": "acc,none", "batch_size": 8},
                }
            ]
        )

        with patch("iconoclast.scorers._load_benchmark_engine", return_value=(engine, hflm_class)):
            scores = measure_scorers(resolved, evaluator, self.make_result())

        self.assertEqual(scores, {"benchmark": 1.0})
        self.assertEqual(calls["hflm"][0].kwargs["batch_size"], 8)
        self.assertNotIn("_resolved_batch_size", resolved[0].options)

    def test_benchmark_score_rejects_missing_or_invalid_metrics(self):
        cases = (
            ({"results": {}}, "task 'tiny' is missing"),
            ({"results": {"tiny": {}}}, "metric 'acc,none' is missing"),
            ({"results": {"tiny": {"acc,none": "0.5"}}}, "not numeric"),
            ({"results": {"tiny": {"acc,none": True}}}, "not numeric"),
            ({"results": {"tiny": {"acc,none": float("nan")}}}, "not finite"),
            ({"results": {"tiny": {"acc,none": float("inf")}}}, "not finite"),
        )
        evaluator, _, _ = self.make_benchmark_evaluator()
        resolved = load_scorers(
            [
                {
                    "name": "benchmark",
                    "key": "benchmark_score",
                    "options": {"task": "tiny", "metric": "acc,none"},
                }
            ]
        )
        class DummyHFLM:
            def __init__(self, **kwargs):
                self.batch_sizes = {}

        for results, message in cases:
            engine = SimpleNamespace(
                simple_evaluate=lambda model, tasks, results=results: results
            )
            with self.subTest(results=results), patch(
                "iconoclast.scorers._load_benchmark_engine",
                return_value=(engine, DummyHFLM),
            ), self.assertRaisesRegex(ValueError, message):
                measure_scorers(resolved, evaluator, self.make_result())

    def test_benchmark_score_options_validated(self):
        cases = (
            ({"task": ""}, "task must be a nonempty string"),
            ({"metric": ""}, "metric must be a nonempty string"),
            ({"batch_size": -1}, "batch_size must be a nonnegative integer"),
            ({"batch_size": True}, "batch_size must be a nonnegative integer"),
            ({"unexpected": 1}, "unsupported options"),
        )
        for options, message in cases:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                load_scorers(
                    [
                        {
                            "name": "benchmark",
                            "key": "benchmark_score",
                            "options": options,
                        }
                    ]
                )

        load_scorers([{"name": "benchmark", "key": "benchmark_score"}])


if __name__ == "__main__":
    unittest.main()
