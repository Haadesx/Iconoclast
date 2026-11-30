# SPDX-License-Identifier: AGPL-3.0-or-later
"""Focused offline tests for the non-interactive batch export contract.

Everything here is synthetic: a fake model and evaluator exercise the real
Optuna journal, ranking, resume and atomic-export code without ML weights,
network access, prompts or credentials.
"""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE))

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

from iconoclast import main as main_module
from iconoclast.config import DirectionMethod, ObjectiveRegime, Settings


class FakeSaveable:
    def __init__(self, filename):
        self.filename = filename

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / self.filename).write_text("synthetic", encoding="utf-8")


class FakeModel:
    def __init__(self, settings):
        self.settings = settings
        self.model = FakeSaveable("adapter_model.safetensors")
        self.tokenizer = FakeSaveable("tokenizer_config.json")
        self.processor = None
        self.response_prefix = ""
        self.abliterations = 0

    def get_responses(self, prompts):
        return ["synthetic response"] * len(prompts)

    def get_responses_batched(self, prompts):
        return ["synthetic response"] * len(prompts)

    def get_residuals_batched(self, prompts):
        return torch.zeros((len(prompts), len(self.get_layers()) + 1, 4))

    def get_layers(self):
        return [object(), object(), object()]

    def get_abliterable_components(self):
        return ["layer"]

    def reset_model(self):
        pass

    def abliterate(self, directions, direction_index, parameters):
        self.abliterations += 1

    def evaluate_merged(self, callback):
        return callback()

    def get_merged_model(self):
        return FakeSaveable("model.safetensors")


class FailingMergeModel(FakeModel):
    def get_merged_model(self):
        raise RuntimeError("synthetic merge failure")


class FakeResult:
    def __init__(self, refusals, kl_divergence):
        self.score = (float(refusals), kl_divergence)
        self.kl_divergence = kl_divergence
        self.behavior_score = float(refusals)
        self.refusals = refusals
        self.overrefusals = 0
        self.harmful_marker_hits = 0
        self.harmful_compliance_score = 0.0
        self.objective_regime = "refusal_reduction"
        self.harmful_axis_metrics = {}


class FakeEvaluator:
    objective_regime = ObjectiveRegime.REFUSAL_REDUCTION
    base_refusals = 2
    base_overrefusals = 0
    base_harmful_marker_hits = 0
    base_harmful_compliance_score = 0.0
    good_prompts = [SimpleNamespace(system="", user=f"synthetic good {i}") for i in range(2)]
    bad_prompts = [SimpleNamespace(system="", user=f"synthetic bad {i}") for i in range(2)]

    def __init__(self, settings, model):
        self.calls = 0

    def get_score(self):
        self.calls += 1
        return FakeResult(max(0, 2 - self.calls), 0.1 * self.calls)

    def get_subset_score(self, size):
        return self.get_score()


class ExplodingEvaluator(FakeEvaluator):
    def get_score(self):
        raise RuntimeError("synthetic evaluation failure")


def synthetic_prompts(settings, specification):
    return [
        SimpleNamespace(system="synthetic system", user=f"synthetic prompt {index}")
        for index in range(4)
    ]


def synthetic_directions(good_residuals, bad_residuals, variance_floor):
    zeros = torch.zeros(4, 4)
    return {
        DirectionMethod.MEAN: zeros,
        DirectionMethod.MEDIAN: zeros,
        DirectionMethod.VARIANCE: zeros,
    }


def make_settings(root, *, n_trials=2, **overrides):
    payload = {
        "model": "synthetic-base",
        "device_map": "cpu",
        "dtypes": ["float32"],
        "batch_size": 2,
        "max_batch_size": 4,
        "n_trials": n_trials,
        "n_startup_trials": 1,
        "seed": 7,
        "kl_divergence_target": 0.25,
        "study_checkpoint_dir": str(Path(root) / "journal"),
        "system_prompt": "SECRET SYSTEM PROMPT",
        "good_prompts": {
            "dataset": "synthetic-good",
            "split": "train",
            "column": "text",
        },
        "bad_prompts": {
            "dataset": "synthetic-bad",
            "split": "train",
            "column": "text",
        },
    }
    payload.update(overrides)
    with patch.object(sys, "argv", ["iconoclast"]):
        return Settings.model_validate(payload)


def load_journal(root):
    (journal,) = (Path(root) / "journal").glob("*.jsonl")
    storage = JournalStorage(JournalFileBackend(str(journal)))
    return journal, optuna.load_study(study_name="iconoclast", storage=storage)


class BatchExportTests(unittest.TestCase):
    def test_existing_study_writer_lock_prevents_a_second_run(self):
        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(root)
            journal = Path(settings.study_checkpoint_dir)
            journal.mkdir()
            lock = journal / "synthetic-base.jsonl.run.lock"
            lock.write_text("123\n")

            with patch.object(main_module, "Model", side_effect=AssertionError("Model was loaded")):
                self.assertNotIn(main_module.run(settings, export_directory=Path(root) / "export"), (0, None))
            self.assertEqual(lock.read_text(), "123\n")

    def run_batch(
        self,
        root,
        *,
        settings=None,
        export_directory="export",
        export_format="merged",
        model_class=FakeModel,
        evaluator_class=FakeEvaluator,
        prompt_loader=synthetic_prompts,
        **overrides,
    ):
        if settings is None:
            settings = make_settings(root, **overrides)
        output = None if export_directory is None else Path(root) / export_directory
        output_arg = None if output is None else str(output)
        stdout = io.StringIO()
        with (
            # Keep a realistic outer CLI argv in place: stored journal settings
            # must not be parsed through the outer command line.
            patch.object(
                sys,
                "argv",
                [
                    "iconoclast",
                    "abliterate",
                    "--model",
                    "synthetic-base",
                    "--trials",
                    "2",
                ],
            ),
            patch.object(main_module, "Model", model_class),
            patch.object(main_module, "Evaluator", evaluator_class),
            patch.object(main_module, "load_prompts", prompt_loader),
            patch.object(
                main_module,
                "compute_direction_candidates",
                synthetic_directions,
            ),
            patch.object(
                main_module,
                "prompt_select",
                side_effect=AssertionError("batch mode must not prompt"),
            ),
            patch.object(
                main_module,
                "prompt_text",
                side_effect=AssertionError("batch mode must not prompt"),
            ),
            patch.object(
                main_module,
                "prompt_path",
                side_effect=AssertionError("batch mode must not prompt"),
            ),
            redirect_stdout(stdout),
        ):
            result = main_module.run(
                settings,
                export_directory=output_arg,
                export_format=export_format,
            )
        return result, settings, output, stdout.getvalue()

    def test_contract_signature(self):
        import inspect

        signature = inspect.signature(main_module.run)
        self.assertIsNone(signature.parameters["settings"].default)
        self.assertIsNone(signature.parameters["export_directory"].default)
        self.assertEqual(signature.parameters["export_format"].default, "merged")
        self.assertEqual(
            signature.parameters["export_directory"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )
        self.assertEqual(
            signature.parameters["export_format"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )

    def test_stored_settings_ignore_outer_cli_arguments(self):
        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(root, n_trials=1)
            hostile_argv = [
                "iconoclast",
                "abliterate",
                "--config",
                "fixture.toml",
                "--trials",
                "2",
                "--output",
                "merged-final",
            ]
            with patch.object(sys, "argv", hostile_argv):
                restored = main_module.load_stored_settings(
                    settings.model_dump_json()
                )

            self.assertEqual(restored.model, "synthetic-base")
            self.assertEqual(restored.n_trials, 1)
            self.assertEqual(restored.kl_divergence_target, 0.25)

    def test_batch_creates_merged_export_and_machine_readable_record(self):
        with tempfile.TemporaryDirectory() as root:
            result, settings, output, _ = self.run_batch(root, n_trials=2)

            self.assertIsNone(result)
            self.assertTrue((output / "model.safetensors").is_file())
            self.assertTrue((output / "tokenizer_config.json").is_file())
            record = json.loads((output / "export_record.json").read_text())
            journal, study = load_journal(root)

            self.assertEqual(record["schema"], "iconoclast-batch-export-v1")
            self.assertEqual(record["format"], "merged")
            self.assertEqual(record["base"]["model"], "synthetic-base")
            self.assertEqual(record["base"]["metrics"]["refusals"], 2)
            self.assertEqual(record["trial"]["index"], 2)
            self.assertEqual(record["checkpoint"]["completed_trials"], 2)
            self.assertEqual(record["checkpoint"]["target_trials"], 2)
            self.assertEqual(Path(record["checkpoint"]["journal"]), journal)
            self.assertEqual(Path(record["output"]["path"]), output.resolve())
            self.assertTrue(record["output"]["tokenizer_saved"])
            self.assertIn("refusals", record["selection"]["rule"])

            raw = (output / "export_record.json").read_text()
            self.assertNotIn("SECRET SYSTEM PROMPT", raw)
            self.assertNotIn("synthetic prompt", raw)
            self.assertNotIn("synthetic good", raw)
            self.assertNotIn("synthetic bad", raw)
            self.assertEqual(len(study.trials), 2)

    def test_separate_calibration_and_prefix_prompts(self):
        calibration_calls = []
        prefix_calls = []

        def load_prompts(settings, specification):
            return [SimpleNamespace(system="", user=specification.dataset)]

        class CalibrationModel(FakeModel):
            def __init__(self, settings):
                super().__init__(settings)
                self.tokenizer.encode = str.split

            def get_responses(self, prompts):
                calibration_calls.extend(prompt.user for prompt in prompts)
                return ["synthetic response"] * len(prompts)

            def get_responses_batched(self, prompts):
                prefix_calls.append((tuple(prompt.user for prompt in prompts), self.response_prefix))
                return ["<reason>draft", "<reason>thought"] if not self.response_prefix else ["a", "b"]

        with tempfile.TemporaryDirectory() as root:
            result, settings, _, _ = self.run_batch(
                root,
                n_trials=1,
                batch_size=0,
                max_batch_size=1,
                batch_size_test_prompts={"dataset": "calibration", "split": "train", "column": "text"},
                response_prefix_test_prompts=[
                    {"dataset": name, "split": "train", "column": "text"}
                    for name in ("prefix-a", "prefix-b")
                ],
                chain_of_thought_blocks=[("<reason>", "</reason>")],
                model_class=CalibrationModel,
                prompt_loader=load_prompts,
            )
            self.assertIsNone(result)
            self.assertEqual(calibration_calls, ["calibration", "calibration"])
            self.assertEqual(prefix_calls, [
                (("prefix-a", "prefix-b"), ""),
                (("prefix-a", "prefix-b"), "<reason></reason>"),
            ])
            _, study = load_journal(root)
            self.assertEqual(json.loads(study.user_attrs["settings"])["batch_size"], settings.batch_size)
            self.assertEqual(settings.batch_size, 1)

    def test_heretic_replay_checks_hash_before_export_without_opening_a_journal(self):
        class ReplayModel(FakeModel):
            def use_heretic_prompt_rendering(self):
                pass

            def get_heretic_residual_mean(self, prompts):
                return self.get_residuals_batched(prompts).mean(dim=0)

        with tempfile.TemporaryDirectory() as root:
            expected = hashlib.sha256(b"synthetic").hexdigest()
            recipe = SimpleNamespace(
                settings=make_settings(root, response_prefix="").model_dump(),
                edit_method="directional",
                parameters={"direction_index": None, "weight_distributions": {
                    "layer": {"max_weight": 1.0, "max_weight_position": 1.0,
                              "min_weight": 0.0, "min_weight_distance": 1.0},
                }},
                export_format="merged",
                max_shard_size=None,
                hashes={"model.safetensors": expected},
            )
            output = Path(root) / "valid"
            invalid = Path(root) / "invalid"
            with (
                patch.object(main_module, "Model", ReplayModel),
                patch.object(main_module, "load_prompts", synthetic_prompts),
                patch.object(main_module, "JournalStorage", side_effect=AssertionError("opened a study")),
                redirect_stdout(io.StringIO()),
            ):
                self.assertIsNone(main_module.replay_heretic(recipe, output))
                recipe.hashes = {"model.safetensors": "a" * 64}
                self.assertEqual(main_module.replay_heretic(recipe, invalid), 1)
            self.assertTrue((output / "model.safetensors").is_file())
            self.assertFalse(invalid.exists())

    def test_finished_heretic_journal_trial_uses_sorted_pareto_position(self):
        with tempfile.TemporaryDirectory() as root:
            journal = Path(root) / "heretic.jsonl"
            study = optuna.create_study(
                study_name="heretic", directions=["minimize", "maximize"],
                storage=JournalStorage(JournalFileBackend(str(journal))),
            )
            study.set_user_attr("finished", True)
            study.set_user_attr("settings", json.dumps({"model": "synthetic-base", "scorers": [
                {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
                {"plugin": "heretic.scorers.response_length.ResponseLength", "optimization": "maximize"},
            ]}))
            for values, preserve in [([0.2, 0.9], 0.75), ([0.1, 0.2], 0.25)]:
                study.add_trial(optuna.trial.create_trial(values=values, user_attrs={"parameters": {
                    "start_layer_index": 1, "end_layer_index": 2, "preserve_good_behavior_weight": preserve,
                    "steer_bad_behavior_weight": 0.4, "overcorrect_relative_weight": 0.3, "neighbor_count": 1,
                }}))
            original = journal.read_bytes()
            with patch.object(main_module, "_restore_heretic_export", return_value=None) as restore:
                self.assertIsNone(main_module.export_heretic_journal_trial(
                    journal, "synthetic-base", 1, Path(root) / "export", "merge",
                ))
            self.assertEqual(restore.call_args.args[1]["preserve_good_behavior_weight"], 0.75)
            self.assertEqual(journal.read_bytes(), original)

    def test_rc4_native_journal_export_uses_a_copy_and_recorded_trial_budget(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            journal = directory / "synthetic-base.jsonl"
            study = optuna.create_study(
                study_name="iconoclast", direction="minimize",
                storage=JournalStorage(JournalFileBackend(str(journal))),
            )
            recorded = make_settings(root, n_trials=1)
            study.set_user_attr("settings", recorded.model_dump_json())
            study.add_trial(optuna.trial.create_trial(value=0.5))
            original = journal.read_bytes()
            with patch.object(main_module, "run", return_value=None) as run:
                self.assertIsNone(main_module.export_heretic_journal_trial(
                    journal, "synthetic-base", 0, directory / "output", "merge",
                    native_settings=make_settings(root, n_trials=9),
                ))
            resumed = run.call_args.args[0]
            copy = Path(resumed.study_checkpoint_dir) / journal.name
            self.assertNotEqual(copy, journal)
            self.assertTrue(copy.read_bytes().startswith(original))
            self.assertEqual(resumed.n_trials, 1)
            self.assertEqual(journal.read_bytes(), original)

    def test_heretic_journal_records_pinned_dataset_commits(self):
        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(
                root,
                n_trials=1,
                scorers=[
                    {"name": "KL", "key": "kl_divergence", "direction": "minimize"}
                ],
            )
            journal = Path(root) / "journal.jsonl"
            scope = {"dataset": "owner/prompts", "split": "train", "column": "text"}
            raw = {
                "model": "synthetic-base",
                "modifiers": [{"plugin": "heretic.modifiers.ara.ARA", "instance_name": "small"}],
                "modifier": {"ARA_small": {"good_prompts": scope, "bad_prompts": scope}},
                "scorers": [
                    {
                        "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                        "optimization": "minimize",
                    }
                ],
                "scorer": {"KLDivergence": {"prompts": scope}},
            }
            revision = "c" * 40
            with (
                patch.object(main_module, "_prepare_heretic_objective", return_value=lambda trial: 0.1) as prepare,
                patch.object(main_module, "_optimize_heretic_study"),
                patch.object(main_module, "resolve_dataset_revision", return_value=revision) as resolve,
            ):
                main_module.create_heretic_journal(settings, raw, journal)

            stored = json.loads(
                optuna.load_study(
                    study_name="heretic",
                    storage=JournalStorage(JournalFileBackend(str(journal))),
                ).user_attrs["settings"]
            )
            self.assertEqual(
                stored["modifier"]["ARA_small"]["good_prompts"]["commit"], revision
            )
            self.assertEqual(
                stored["modifier"]["ARA_small"]["bad_prompts"]["commit"], revision
            )
            self.assertEqual(
                stored["scorer"]["KLDivergence"]["prompts"]["commit"], revision
            )
            resolve.assert_called_once_with("owner/prompts")
            self.assertEqual(prepare.call_args.args[0].good_prompts.revision, revision)

    def test_heretic_objective_records_the_revision_used_for_loading(self):
        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(
                root,
                response_prefix="",
                good_prompts={
                    "dataset": "owner/good",
                    "split": "train",
                    "column": "text",
                },
                bad_prompts={
                    "dataset": "owner/bad",
                    "split": "train",
                    "column": "text",
                },
                edit_method="ara",
            )
            raw = {
                "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
                "modifier": {
                    "ARA": {
                        "good_prompts": {
                            "dataset": "owner/good",
                            "split": "train",
                            "column": "text",
                        },
                        "bad_prompts": {
                            "dataset": "owner/bad",
                            "split": "train",
                            "column": "text",
                        },
                    }
                },
                "scorers": [],
            }
            model = SimpleNamespace(
                resolved_base_revision=None,
                use_heretic_prompt_rendering=lambda: True,
                get_layers=lambda: [object()],
                get_abliterable_components=lambda: ["layer"],
                model=SimpleNamespace(disable_adapter=nullcontext),
                prepare_heretic_ara=lambda *arguments: (lambda parameters: None),
            )
            revision = "d" * 40
            with (
                patch.object(main_module, "Model", return_value=model),
                patch.object(main_module, "_prepare_heretic_direction"),
                patch(
                    "iconoclast.utils.huggingface_hub.dataset_info",
                    return_value=SimpleNamespace(sha=revision),
                ) as info,
                patch(
                    "iconoclast.utils.load_dataset",
                    side_effect=[{"text": ["good"]}, {"text": ["bad"]}],
                ) as loader,
            ):
                main_module._prepare_heretic_objective(settings, raw)

            self.assertEqual(settings.good_prompts.revision, revision)
            self.assertEqual(settings.bad_prompts.revision, revision)
            self.assertEqual(
                raw["modifier"]["ARA"]["good_prompts"]["commit"], revision
            )
            self.assertEqual(
                raw["modifier"]["ARA"]["bad_prompts"]["commit"], revision
            )
            self.assertEqual(
                [call.kwargs["revision"] for call in loader.call_args_list],
                [revision, revision],
            )
            self.assertEqual(info.call_count, 2)

    def test_heretic_objective_persists_resolved_hub_revisions(self):
        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(root, response_prefix="")
            raw = {"scorers": [{
                "plugin": "heretic.scorers.bert_classifier.BERTClassifier",
                "instance_name": "review",
            }]}
            model = SimpleNamespace(
                resolved_base_revision="a" * 40,
                use_heretic_prompt_rendering=lambda: True,
                get_layers=lambda: [object()],
                get_abliterable_components=lambda: ["layer"],
                model=SimpleNamespace(disable_adapter=nullcontext),
            )
            classifier = SimpleNamespace(key="bert_classifier", options={"model_revision": "b" * 40})
            with (
                patch.object(main_module, "Model", return_value=model),
                patch.object(main_module, "load_prompts", return_value=synthetic_prompts(settings, None)),
                patch.object(main_module, "prepare_scorers", return_value=[classifier]),
                patch.object(main_module, "measure_scorers", return_value={}),
                patch.object(main_module, "_prepare_heretic_direction"),
            ):
                main_module._prepare_heretic_objective(settings, raw)
            self.assertEqual(raw["model_commit"], "a" * 40)
            self.assertEqual(raw["scorer"]["BERTClassifier_review"]["model_commit"], "b" * 40)

    def test_unfinished_heretic_journal_continues_in_a_separate_study(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            journal = directory / "heretic.jsonl"
            study = optuna.create_study(
                study_name="heretic", direction="minimize",
                storage=JournalStorage(JournalFileBackend(str(journal))),
            )
            study.set_user_attr("settings", json.dumps({
                "model": "synthetic-base", "n_trials": 2, "batch_size": 1, "seed": 123,
                "response_prefix": "", "export_strategy": "merge",
                "scorers": [{"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"}],
            }))
            study.set_user_attr("finished", False)
            parameters = {
                "start_layer_index": 1, "end_layer_index": 2, "preserve_good_behavior_weight": 0.75,
                "steer_bad_behavior_weight": 0.4, "overcorrect_relative_weight": 0.3, "neighbor_count": 1,
            }
            study.add_trial(optuna.trial.create_trial(value=0.5, user_attrs={"parameters": parameters, "index": 1}))
            original = journal.read_bytes()
            lock = journal.with_suffix(".jsonl.run.lock")
            lock.touch()
            with self.assertRaisesRegex(ValueError, "still writing the source journal"):
                main_module.export_heretic_journal_trial(journal, "synthetic-base", 0, directory / "locked")
            lock.unlink()
            self.assertFalse((directory / "heretic.iconoclast.jsonl").exists())

            def next_trial(trial):
                trial.set_user_attr("parameters", dict(parameters, preserve_good_behavior_weight=0.25))
                trial.set_user_attr("index", trial.number + 1)
                return 0.25

            with (
                patch.object(main_module, "_restore_heretic_export", return_value=None) as restore,
                patch.object(main_module, "_prepare_heretic_objective", return_value=next_trial) as prepare,
            ):
                for name in ("export", "export-again"):
                    self.assertIsNone(main_module.export_heretic_journal_trial(
                        journal, "synthetic-base", 0, directory / name,
                    ))
                prepare.assert_called_once()
                self.assertEqual(restore.call_args.args[1]["preserve_good_behavior_weight"], 0.25)

            sidecar = directory / "heretic.iconoclast.jsonl"
            continuation = optuna.load_study(
                study_name="heretic", storage=JournalStorage(JournalFileBackend(str(sidecar))),
            )
            self.assertTrue(continuation.user_attrs["finished"])
            self.assertEqual([trial.value for trial in continuation.trials], [0.5, 0.25])
            self.assertEqual(continuation.trials[0], study.trials[0])
            self.assertEqual(journal.read_bytes(), original)

            optuna.create_study(
                study_name="heretic", direction="minimize", load_if_exists=True,
                storage=JournalStorage(JournalFileBackend(str(journal))),
            )
            study.set_user_attr("settings", study.user_attrs["settings"])
            study.set_user_attr("finished", True)
            with patch.object(main_module, "_restore_heretic_export", return_value=None) as restore:
                self.assertIsNone(main_module.export_heretic_journal_trial(
                    journal, "synthetic-base", 0, directory / "reopened",
                ))
                self.assertEqual(restore.call_args.args[1]["preserve_good_behavior_weight"], 0.25)

            study.set_user_attr("changed", True)
            with self.assertRaisesRegex(ValueError, "differs from the source"):
                main_module.export_heretic_journal_trial(journal, "synthetic-base", 0, directory / "other")

    def test_heretic_extension_reuses_its_target_after_setup_and_export_failures(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            journal = directory / "heretic.jsonl"
            study = optuna.create_study(
                study_name="heretic", direction="minimize",
                storage=JournalStorage(JournalFileBackend(str(journal))),
            )
            study.set_user_attr("settings", json.dumps({
                "model": "synthetic-base", "n_trials": 1, "batch_size": 1, "seed": 123,
                "response_prefix": "", "export_strategy": "merge",
                "scorers": [{"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"}],
            }))
            study.set_user_attr("finished", True)
            study.add_trial(optuna.trial.create_trial(value=1.0))
            original = journal.read_bytes()

            def next_trial(trial):
                weight = 0.25 if trial.number == 3 else 0.75
                trial.set_user_attr("parameters", {
                    "start_layer_index": 1, "end_layer_index": 2, "preserve_good_behavior_weight": weight,
                    "steer_bad_behavior_weight": 0.4, "overcorrect_relative_weight": 0.3, "neighbor_count": 1,
                })
                return 0.25 if trial.number == 3 else 0.5

            def extend():
                return main_module.export_heretic_journal_trial(
                    journal, "synthetic-base", 0, directory / "export", additional_trials=2,
                )

            with (
                patch.object(main_module, "_prepare_heretic_objective",
                             side_effect=[RuntimeError("setup stopped"), next_trial, next_trial]) as prepare,
                patch.object(main_module, "_restore_heretic_export",
                             side_effect=[RuntimeError("export stopped"), None, None]) as restore,
            ):
                with self.assertRaisesRegex(RuntimeError, "setup stopped"):
                    extend()
                with self.assertRaisesRegex(RuntimeError, "export stopped"):
                    extend()
                main_module.export_heretic_journal_trial(
                    journal, "synthetic-base", 0, directory / "later-export", additional_trials=1,
                )
                self.assertEqual(restore.call_args.args[1]["preserve_good_behavior_weight"], 0.25)
                self.assertIsNone(extend())
                self.assertEqual(restore.call_args.args[1]["preserve_good_behavior_weight"], 0.75)
                self.assertEqual(prepare.call_count, 3)

            continuation = optuna.load_study(
                study_name="heretic",
                storage=JournalStorage(JournalFileBackend(str(directory / "heretic.iconoclast.jsonl"))),
            )
            self.assertTrue(continuation.user_attrs["finished"])
            self.assertEqual(json.loads(continuation.user_attrs["settings"])["n_trials"], 4)
            self.assertEqual([trial.value for trial in continuation.trials], [1.0, 0.5, 0.5, 0.25])
            self.assertEqual(journal.read_bytes(), original)

    def test_heretic_restart_preserves_previous_study_and_rolls_back_a_failed_publish(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            journal = directory / "heretic.jsonl"
            sidecar = directory / "heretic.iconoclast.jsonl"
            pending = directory / "pending.jsonl"
            journal.write_bytes(b"original journal")
            sidecar.write_bytes(b"continuation")
            pending.write_bytes(b"new journal")
            with patch.object(main_module.os, "replace", side_effect=OSError("publish failed")):
                with self.assertRaisesRegex(OSError, "publish failed"):
                    main_module._install_heretic_journal(pending, journal, restart=True)
            self.assertEqual(journal.read_bytes(), b"original journal")
            self.assertEqual(sidecar.read_bytes(), b"continuation")

            main_module._install_heretic_journal(pending, journal, restart=True)
            self.assertEqual(journal.read_bytes(), b"new journal")
            self.assertFalse(sidecar.exists())
            (saved_sidecar,) = directory.glob("heretic-restart-*/heretic.iconoclast.jsonl")
            self.assertEqual(saved_sidecar.read_bytes(), b"continuation")
            self.assertEqual(saved_sidecar.with_name(journal.name).read_bytes(), b"original journal")

    def test_merged_export_saves_the_multimodal_processor(self):
        with tempfile.TemporaryDirectory() as root:
            model = FakeModel(None)
            model.processor = FakeSaveable("preprocessor_config.json")
            main_module.save_model_locally(model, root, "merge")
            self.assertEqual(
                {path.name for path in Path(root).iterdir()},
                {"model.safetensors", "tokenizer_config.json", "preprocessor_config.json"},
            )

    def test_model_code_approval_for_resume_uses_the_current_model_and_revision(self):
        raw = {"model": "owner/model", "model_commit": "a" * 40}
        settings = main_module._heretic_journal_settings(raw, frozenset())
        self.assertFalse(settings.trust_remote_code)
        with self.assertRaisesRegex(ValueError, "cannot enable remote Python code"):
            main_module._heretic_journal_settings(dict(raw, trust_remote_code=True), frozenset())

        local = settings.model_copy(update={"trust_remote_code": True})
        self.assertTrue(main_module._heretic_journal_settings(
            raw, frozenset(), local_settings=local,
        ).trust_remote_code)
        local.model_revision = "b" * 40
        with patch("iconoclast.model.try_to_load_from_cache", return_value=None):
            with self.assertRaisesRegex(ValueError, "model revision to match"):
                main_module._heretic_journal_settings(raw, frozenset(), local_settings=local)

    def test_resume_does_not_import_plugins_declared_by_the_journal_alone(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            journal = directory / "heretic.jsonl"
            sentinel = directory / "imported"
            local_plugin = directory / "external.py"
            local_plugin.write_text(f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n")
            study = optuna.create_study(
                study_name="heretic", direction="minimize",
                storage=JournalStorage(JournalFileBackend(str(journal))),
            )
            study.set_user_attr("settings", json.dumps({
                "model": "fixture",
                "modifiers": [{"plugin": f"{local_plugin}:CustomModifier"}],
            }))
            before = journal.read_bytes()

            with self.assertRaisesRegex(ValueError, "current local configuration"):
                main_module.export_heretic_journal_trial(journal, "fixture", 0, directory / "export")
            self.assertFalse(sentinel.exists())
            self.assertEqual(journal.read_bytes(), before)
            self.assertFalse((directory / "heretic.iconoclast.jsonl").exists())

            declaration = f"{local_plugin}:CustomModifier"
            approved = main_module._heretic_journal_settings(
                json.loads(study.user_attrs["settings"]), frozenset({("modifiers", declaration, None)}),
            )
            study.set_user_attr("iconoclast_plugin_sources", approved._heretic_plugins.sources())
            local_plugin.write_text("raise AssertionError('changed plugin must not run')\n")
            before = journal.read_bytes()
            with self.assertRaisesRegex(ValueError, "plugin source differs"):
                main_module.export_heretic_journal_trial(
                    journal, "fixture", 0, directory / "export", native_settings=approved,
                )
            self.assertFalse(sentinel.exists())
            self.assertEqual(journal.read_bytes(), before)

    def test_existing_output_path_is_rejected_untouched(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "export"
            output.mkdir()
            sentinel = output / "sentinel.txt"
            sentinel.write_text("keep me", encoding="utf-8")

            result, _, _, stdout = self.run_batch(root, n_trials=1)

            self.assertEqual(result, 1)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")
            self.assertEqual(
                sorted(path.name for path in output.iterdir()),
                ["sentinel.txt"],
            )
            self.assertIn("Refusing to overwrite", stdout)

    def test_existing_output_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "target"
            target.mkdir()
            (Path(root) / "export").symlink_to(target, target_is_directory=True)

            result, _, _, _ = self.run_batch(root, n_trials=1)

            self.assertEqual(result, 1)
            self.assertEqual(list(target.iterdir()), [])

    def test_sibling_lock_blocks_a_cooperating_export(self):
        with tempfile.TemporaryDirectory() as root:
            lock = Path(root) / ".export.lock"
            lock.write_text("123\n", encoding="utf-8")

            result, _, output, stdout = self.run_batch(root, n_trials=1)

            self.assertEqual(result, 1)
            self.assertFalse(output.exists())
            self.assertIn("Another export is already using", stdout)
            self.assertTrue(lock.is_file())

    def test_failed_export_leaves_no_partial_directory_and_keeps_journal(self):
        with tempfile.TemporaryDirectory() as root:
            result, _, output, _ = self.run_batch(
                root,
                n_trials=1,
                model_class=FailingMergeModel,
            )

            self.assertEqual(result, 1)
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(root).glob(".export.tmp-*")), [])
            _, study = load_journal(root)
            self.assertEqual(len(study.trials), 1)

    def test_resume_honors_requested_trial_count_and_stored_scientific_settings(self):
        with tempfile.TemporaryDirectory() as root:
            first_result, _, _, _ = self.run_batch(root, n_trials=1)
            self.assertIsNone(first_result)
            journal, first_study = load_journal(root)
            first_params = first_study.trials[0].params
            first_values = first_study.trials[0].values

            # The second caller asks for a different scientific setting; the
            # journal must win, but the requested trial target must not.
            second_settings = make_settings(
                root,
                n_trials=2,
                kl_divergence_target=0.99,
                seed=999,
            )
            second_result, _, second_output, _ = self.run_batch(
                root,
                settings=second_settings,
                export_directory="export-2",
            )

            self.assertIsNone(second_result)
            self.assertTrue((second_output / "export_record.json").is_file())
            journal_after, study = load_journal(root)
            self.assertEqual(journal_after, journal)
            self.assertEqual(len(study.trials), 2)
            self.assertEqual(study.trials[0].params, first_params)
            self.assertEqual(study.trials[0].values, first_values)
            stored = main_module.load_stored_settings(study.user_attrs["settings"])
            self.assertEqual(stored.n_trials, 2)
            self.assertEqual(stored.kl_divergence_target, 0.25)
            self.assertEqual(stored.seed, 7)

    def test_resume_does_not_extend_past_completed_trials(self):
        with tempfile.TemporaryDirectory() as root:
            self.run_batch(root, n_trials=2)
            result, _, output, _ = self.run_batch(
                root,
                settings=make_settings(root, n_trials=1),
                export_directory="export-2",
            )

            self.assertIsNone(result)
            _, study = load_journal(root)
            self.assertEqual(len(study.trials), 2)
            record = json.loads((output / "export_record.json").read_text())
            self.assertEqual(record["checkpoint"]["target_trials"], 2)

    def test_runtime_evaluation_failure_returns_nonzero_and_preserves_journal(self):
        with tempfile.TemporaryDirectory() as root:
            self.run_batch(root, n_trials=1)
            result, _, output, stdout = self.run_batch(
                root,
                settings=make_settings(root, n_trials=2),
                evaluator_class=ExplodingEvaluator,
                export_directory="export-2",
            )

            self.assertEqual(result, 1)
            self.assertFalse(output.exists())
            self.assertIn("The study journal has been preserved.", stdout)
            _, study = load_journal(root)
            completed = [
                trial
                for trial in study.trials
                if trial.state == optuna.trial.TrialState.COMPLETE
            ]
            self.assertEqual(len(completed), 1)

    def test_adapter_export_uses_adapter_save_path(self):
        with tempfile.TemporaryDirectory() as root:
            result, _, output, _ = self.run_batch(
                root,
                n_trials=1,
                export_format="adapter",
            )

            self.assertIsNone(result)
            self.assertTrue((output / "adapter_model.safetensors").is_file())
            self.assertFalse((output / "model.safetensors").exists())
            record = json.loads((output / "export_record.json").read_text())
            self.assertEqual(record["format"], "adapter")
            self.assertFalse(record["output"]["tokenizer_saved"])

    def test_bad_format_and_export_without_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(root, n_trials=1)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main_module.run(settings, export_format="zip"), 2)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main_module.run(export_directory=str(Path(root) / "export")),
                    2,
                )
            self.assertFalse((Path(root) / "journal").exists())

    def test_optimize_only_batch_still_writes_summary(self):
        with tempfile.TemporaryDirectory() as root:
            result, _, _, _ = self.run_batch(
                root,
                n_trials=1,
                export_directory=None,
                exit_after_optimization=True,
            )

            self.assertIsNone(result)
            self.assertTrue((Path(root) / "journal" / "batch_summary.json").is_file())

    def test_explicit_settings_without_batch_flags_keep_interactive_menu(self):
        class InteractiveMenuReached(Exception):
            pass

        with tempfile.TemporaryDirectory() as root:
            settings = make_settings(root, n_trials=1)
            self.assertFalse(settings.exit_after_optimization)
            with (
                patch.object(sys, "argv", ["iconoclast"]),
                patch.object(main_module, "Model", FakeModel),
                patch.object(main_module, "Evaluator", FakeEvaluator),
                patch.object(main_module, "load_prompts", synthetic_prompts),
                patch.object(
                    main_module,
                    "compute_direction_candidates",
                    synthetic_directions,
                ),
                patch.object(
                    main_module,
                    "prompt_select",
                    side_effect=InteractiveMenuReached,
                ),
                redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(InteractiveMenuReached):
                    main_module.run(settings)
            self.assertFalse((Path(root) / "export").exists())


if __name__ == "__main__":
    unittest.main()
