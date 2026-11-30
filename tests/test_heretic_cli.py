# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for the Heretic 2.1 compatibility command surface."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE))

from iconoclast.heretic_cli import main  # noqa: E402


@contextlib.contextmanager
def working_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def clean_environment(**updates):
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith("HERETIC_")
    }
    environment.update(updates)
    return environment


def write_config(path, *, model="config-model", n_trials=3, study_dir="checkpoints"):
    path.write_text(
        f'model = "{model}"\n'
        f"n_trials = {n_trials}\n"
        f'study_checkpoint_dir = "{study_dir}"\n',
        encoding="utf-8",
    )


def save_flags(directory, strategy="merge", trial_index=0):
    return [
        "--model-action",
        "save",
        "--save-directory",
        str(directory),
        "--export-strategy",
        strategy,
        "--trial-index",
        str(trial_index),
    ]


class HereticCliTests(unittest.TestCase):
    def test_public_launcher_uses_the_compatibility_command(self):
        from heretic.main import main as launch, run

        self.assertIs(launch, main)
        self.assertIs(run, main)

    def test_current_invocation_declares_external_scorer(self):
        with tempfile.TemporaryDirectory() as folder:
            code, run, _, stderr = self.call_main([
                "--model", "original", "--evaluate-model", "edited",
                "--scorers", '{"plugin":"local_metric.Measure", "optimization":"minimize"}',
            ], cwd=folder)

        self.assertEqual(code, 0, stderr)
        plugins = run.call_args.args[0]._heretic_plugins
        self.assertEqual(plugins.allowed, frozenset({("scorers", "local_metric.Measure", None)}))
        self.assertEqual(plugins.raw["evaluate_model"], "edited")

    def call_main(self, argv, *, cwd, env=None, result=None):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("iconoclast.heretic_cli._run_native", return_value=result) as run,
            working_directory(cwd),
            patch.dict(os.environ, clean_environment(**(env or {})), clear=True),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(argv)
        return code, run, stdout.getvalue(), stderr.getvalue()

    def test_help_is_successful_and_lists_common_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            code, run, stdout, _ = self.call_main(["--help"], cwd=folder)

        self.assertEqual(code, 0)
        self.assertFalse(run.called)
        self.assertIn("--model-action", stdout)
        self.assertIn("--save-directory", stdout)
        self.assertIn("--export-strategy", stdout)
        self.assertIn("--dtypes list[str]", stdout)
        self.assertIn("--scorers list[JSON]", stdout)
        self.assertIn("--modifiers list[JSON]", stdout)
        self.assertIn("--batch-size-test-prompts", stdout)
        self.assertIn("--response-prefix-test-prompts", stdout)
        self.assertIn("--chain-of-thought-blocks", stdout)
        self.assertIn("--max-shard-size", stdout)

    def test_last_bare_argument_is_the_model(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml", n_trials=2)
            output = cwd / "exported"
            code, run, _, stderr = self.call_main(
                [
                    "--n-trials",
                    "4",
                    *save_flags(output),
                    "cli-model",
                ],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        args, kwargs = run.call_args
        settings = args[0]
        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.n_trials, 4)
        self.assertTrue(settings.exit_after_optimization)
        self.assertEqual(kwargs["export_directory"], output)
        self.assertEqual(kwargs["export_format"], "merged")
        self.assertEqual(kwargs["trial_index"], 0)
        self.assertEqual(kwargs["raw_settings"]["model"], "cli-model")
        self.assertEqual(kwargs["raw_settings"]["n_trials"], 4)

    def test_model_first_then_flags_keeps_upstream_quirk(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            code, run, _, stderr = self.call_main(
                ["cli-model", "--n-trials", "2"],
                cwd=cwd,
            )

        self.assertNotEqual(code, 0)
        self.assertFalse(run.called)
        self.assertIn("error", stderr.lower())

    def test_config_precedence_cli_over_env_file_over_cwd(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml", model="cwd-model", n_trials=3)
            write_config(cwd / "env.toml", model="env-model", n_trials=5)
            output = cwd / "exported"

            code, run, _, stderr = self.call_main(
                [
                    "--model",
                    "cli-model",
                    "--n-trials",
                    "7",
                    *save_flags(output),
                ],
                cwd=cwd,
                env={"HERETIC_CONFIG_FILE": "env.toml"},
            )
            self.assertEqual(code, 0, stderr)
            settings = run.call_args.args[0]
            self.assertEqual(settings.model, "cli-model")
            self.assertEqual(settings.n_trials, 7)

            code, run, _, stderr = self.call_main(
                [*save_flags(output), "--print-debug-information"],
                cwd=cwd,
                env={"HERETIC_CONFIG_FILE": "env.toml"},
            )
            self.assertEqual(code, 0, stderr)
            settings = run.call_args.args[0]
            self.assertEqual(settings.model, "env-model")
            self.assertEqual(settings.n_trials, 5)

            code, run, _, stderr = self.call_main(
                [*save_flags(output), "--print-debug-information"],
                cwd=cwd,
            )
            self.assertEqual(code, 0, stderr)
            settings = run.call_args.args[0]
            self.assertEqual(settings.model, "cwd-model")
            self.assertEqual(settings.n_trials, 3)

    def test_missing_heretic_config_file_returns_one(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            code, run, _, stderr = self.call_main(
                ["--model", "m"],
                cwd=cwd,
                env={"HERETIC_CONFIG_FILE": "missing.toml"},
            )

        self.assertEqual(code, 1)
        self.assertFalse(run.called)
        self.assertEqual(
            stderr.strip(),
            "heretic: configuration file missing.toml does not exist",
        )

    def test_missing_default_config_uses_heretic_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            output = cwd / "exported"
            code, run, _, stderr = self.call_main(
                ["--model", "cli-model", *save_flags(output)],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        settings = run.call_args.args[0]
        self.assertEqual(settings.n_trials, 100)
        self.assertEqual(settings.n_startup_trials, 30)
        self.assertEqual(settings.edit_method, "ara")
        self.assertEqual(settings.study_checkpoint_dir, "checkpoints")
        self.assertIsInstance(settings.seed, int)
        self.assertFalse(settings.trust_remote_code)

    def test_common_flags_map_to_native_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            output = cwd / "exported"
            code, run, _, stderr = self.call_main(
                [
                    "--model-commit",
                    "revision-1",
                    "--device-map",
                    "cpu",
                    "--dtypes",
                    '["float32"]',
                    "--quantization",
                    "none",
                    "--max-memory",
                    '{"cpu": "1GiB"}',
                    "--no-offload-outputs-to-cpu",
                    "--batch-size",
                    "2",
                    "--max-batch-size",
                    "8",
                    "--max-response-length",
                    "4",
                    "--response-prefix",
                    "prefix",
                    "--n-trials",
                    "2",
                    "--n-startup-trials",
                    "1",
                    "--seed",
                    "11",
                    "--study-checkpoint-dir",
                    "journal",
                    "--system-prompt",
                    "system",
                    *save_flags(output, strategy="adapter"),
                    "--print-debug-information",
                ],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        settings = run.call_args.args[0]
        self.assertEqual(settings.model_revision, "revision-1")
        self.assertEqual(settings.device_map, "cpu")
        self.assertEqual(settings.dtypes, ["float32"])
        self.assertEqual(settings.quantization.value, "none")
        self.assertEqual(settings.max_memory, {"cpu": "1GiB"})
        self.assertFalse(settings.offload_outputs_to_cpu)
        self.assertEqual(settings.batch_size, 2)
        self.assertEqual(settings.max_batch_size, 8)
        self.assertEqual(settings.max_response_length, 4)
        self.assertEqual(settings.response_prefix, "prefix")
        self.assertEqual(settings.n_trials, 2)
        self.assertEqual(settings.n_startup_trials, 1)
        self.assertEqual(settings.seed, 11)
        self.assertEqual(settings.study_checkpoint_dir, "journal")
        self.assertEqual(settings.system_prompt, "system")
        self.assertTrue(settings.print_debug_information)
        self.assertEqual(run.call_args.kwargs["export_format"], "adapter")

    def test_dtypes_accepts_stock_plain_comma_json_and_repeated_forms(self):
        cases = (
            (["--dtypes", "auto"], ["auto"]),
            (["--dtypes", "auto,float16"], ["auto", "float16"]),
            (["--dtypes", '["auto", "float16"]'], ["auto", "float16"]),
            (["--dtypes", "auto", "--dtypes", "bfloat16"], ["auto", "bfloat16"]),
            (["--dtypes", "auto,float16", "--dtypes", "bfloat32"], ["auto", "float16", "bfloat32"]),
        )
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            for flags, expected in cases:
                with self.subTest(flags=flags):
                    code, run, _, stderr = self.call_main(
                        ["--model", "config-model", *flags, *save_flags(cwd / "exported")],
                        cwd=cwd,
                    )
                    self.assertEqual(code, 0, stderr)
                    self.assertEqual(run.call_args.args[0].dtypes, expected)

    def test_table_flags_accept_stock_json_forms(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            flags = [
                "--scorers",
                '[{"plugin": "heretic.scorers.keyword_rate.KeywordRate",'
                ' "optimization": "minimize"}]',
                "--modifiers",
                '[{"plugin": "heretic.modifiers.abliteration.Abliteration"}]',
                "--batch-size-test-prompts",
                '{"dataset": "synthetic/batch", "split": "train[:2]", "column": "text"}',
                "--response-prefix-test-prompts",
                '{"dataset": "synthetic/prefix", "split": "train[:2]", "column": "text"}',
                "--chain-of-thought-blocks",
                '[["<think>", "</think>"], ["[THINK]", "[/THINK]"]]',
                "--max-shard-size",
                "2GB",
            ]
            code, run, _, stderr = self.call_main(
                ["--model", "config-model", *flags, *save_flags(cwd / "exported")],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        settings = run.call_args.args[0]
        self.assertEqual(len(settings.scorers), 1)
        self.assertEqual(settings.edit_method, "directional")
        self.assertIsInstance(settings.batch_size_test_prompts, list)
        self.assertEqual(settings.batch_size_test_prompts[0].dataset, "synthetic/batch")
        self.assertEqual(
            [prompt.dataset for prompt in settings.response_prefix_test_prompts],
            ["synthetic/prefix"],
        )
        self.assertEqual(
            settings.chain_of_thought_blocks,
            (("<think>", "</think>"), ("[THINK]", "[/THINK]")),
        )
        self.assertEqual(run.call_args.kwargs["raw_settings"]["max_shard_size"], "2GB")

    def test_repeated_table_flags_accumulate_like_stock(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            keyword = (
                '{"plugin": "heretic.scorers.keyword_rate.KeywordRate",'
                ' "optimization": "minimize"}'
            )
            kl = (
                '{"plugin": "heretic.scorers.kl_divergence.KLDivergence",'
                ' "optimization": "minimize"}'
            )
            batch = '{"dataset": "synthetic/batch", "split": "train[:2]", "column": "text"}'
            batch_other = '{"dataset": "synthetic/batch-other", "split": "train[:1]", "column": "text"}'
            prefix = '{"dataset": "synthetic/prefix", "split": "train[:2]", "column": "text"}'
            prefix_other = '{"dataset": "synthetic/prefix-other", "split": "train[:1]", "column": "text"}'
            code, run, _, stderr = self.call_main(
                [
                    "--model",
                    "config-model",
                    "--scorers",
                    keyword,
                    "--scorers",
                    kl,
                    "--batch-size-test-prompts",
                    batch,
                    "--batch-size-test-prompts",
                    batch_other,
                    "--response-prefix-test-prompts",
                    prefix,
                    "--response-prefix-test-prompts",
                    prefix_other,
                    "--chain-of-thought-blocks",
                    '[["one", "two"]]',
                    "--chain-of-thought-blocks",
                    '[["three", "four"]]',
                    *save_flags(cwd / "exported"),
                ],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        settings = run.call_args.args[0]
        self.assertEqual(len(settings.scorers), 2)
        self.assertEqual(
            [prompt.dataset for prompt in settings.batch_size_test_prompts],
            ["synthetic/batch", "synthetic/batch-other"],
        )
        self.assertEqual(
            [prompt.dataset for prompt in settings.response_prefix_test_prompts],
            ["synthetic/prefix", "synthetic/prefix-other"],
        )
        self.assertEqual(
            settings.chain_of_thought_blocks,
            (("one", "two"), ("three", "four")),
        )

    def test_numeric_max_shard_size_stays_a_raw_string(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            code, run, _, stderr = self.call_main(
                [
                    "--model",
                    "config-model",
                    "--max-shard-size",
                    "123",
                    *save_flags(cwd / "exported"),
                ],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        raw = run.call_args.kwargs["raw_settings"]
        self.assertEqual(raw["max_shard_size"], "123")

    def test_evaluate_model_delegates_without_export(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            code, run, _, stderr = self.call_main(
                [
                    "--evaluate-model",
                    "edited-model",
                    "--model",
                    "base-model",
                    "--model-action",
                    "upload",
                ],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        args, kwargs = run.call_args
        settings = args[0]
        self.assertEqual(settings.evaluate_model, "edited-model")
        self.assertEqual(settings.model, "base-model")
        self.assertFalse(settings.exit_after_optimization)
        self.assertEqual(kwargs, {})

    def test_empty_modifier_list_is_accepted_for_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            code, run, _, stderr = self.call_main(
                [
                    "--model",
                    "config-model",
                    "--evaluate-model",
                    "edited-model",
                    "--modifiers",
                    "[]",
                ],
                cwd=cwd,
            )

        self.assertEqual(code, 0, stderr)
        settings = run.call_args.args[0]
        self.assertEqual(settings.evaluate_model, "edited-model")
        self.assertEqual(settings.edit_method, "directional")

    def test_incomplete_headless_actions_are_rejected_before_run(self):
        cases = (
            (["--model-action", "upload"], "noninteractive upload requires"),
            (["--model-action", "chat"], "requires an interactive terminal"),
            (["--model-action", "benchmark"], "requires an interactive terminal"),
            (["--n-additional-trials", "1"], "--checkpoint-action continue"),
            (["--trial-index", "1"], "require --model-action save"),
            (["--reproduce", "recipe.json"], "--reproduce"),
            (["--upload-repo-id", "owner/repo"], "upload"),
            (["--save-directory", "out"], "require --model-action save"),
            (["--model-action", "save"], "noninteractive save requires"),
            (
                [
                    "--model-action",
                    "save",
                    "--save-directory",
                    "out",
                    "--trial-index",
                    "0",
                ],
                "noninteractive save requires",
            ),
            ([], "interactive post-processing"),
        )
        for extra, message in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as folder:
                cwd = Path(folder)
                write_config(cwd / "config.toml", model="config-model")
                code, run, _, stderr = self.call_main(
                    ["--model", "config-model", *extra],
                    cwd=cwd,
                )
                self.assertNotEqual(code, 0)
                self.assertFalse(run.called)
                self.assertIn(message, stderr)

    def test_terminal_without_action_uses_study_menu(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml", model="org/model", study_dir="journal")
            with (
                working_directory(cwd),
                patch.dict(os.environ, clean_environment(), clear=True),
                patch("sys.stdin.isatty", return_value=True),
                patch("sys.stdout.isatty", return_value=True),
                patch("iconoclast.heretic_interactive.run_study_menu") as menu,
            ):
                self.assertEqual(main([]), 0)
            args, settings, raw, journal = menu.call_args.args
            self.assertIsNone(args.model_action)
            self.assertEqual(settings.model, raw["model"])
            self.assertIsNone(settings.trust_remote_code)
            self.assertEqual(journal, Path("journal/org--model.jsonl"))
            self.assertTrue(menu.call_args.kwargs["interactive"])

    def test_model_code_approval_uses_current_cli_and_stays_out_of_raw_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "exported"
            args = ["--model", "org/model", *save_flags(output)]
            env = {"HERETIC_TRUST_REMOTE_CODE": "true"}
            code, run, _, stderr = self.call_main(args, cwd=folder, env=env)
            self.assertEqual(code, 0, stderr)
            self.assertTrue(run.call_args.args[0].trust_remote_code)
            self.assertNotIn("trust_remote_code", run.call_args.kwargs["raw_settings"])
            code, run, _, stderr = self.call_main(
                [*args, "--no-trust-remote-code"], cwd=folder, env=env,
            )
            self.assertEqual(code, 0, stderr)
            self.assertFalse(run.call_args.args[0].trust_remote_code)

    def test_cancelled_fixed_terminal_save_leaves_the_menu(self):
        from iconoclast.heretic_interactive import _model_actions

        args = SimpleNamespace(model_action="save", max_shard_size=None, save_directory=None)
        with (
            patch("iconoclast.heretic_interactive.prompt_path", side_effect=[None]) as prompt,
            patch("iconoclast.heretic_interactive.restore_heretic_model") as restore,
        ):
            self.assertIsNone(_model_actions(args, None, {}, {}, interactive=True))
        prompt.assert_called_once()
        restore.assert_not_called()

    def test_interrupted_headless_upload_never_acts_on_a_partial_trial(self):
        from iconoclast.heretic_interactive import run_study_menu
        from iconoclast.main import HereticStudyIncomplete

        args = SimpleNamespace(
            checkpoint_action="continue", model_action="upload", upload_repo_id="owner/model",
            n_additional_trials=1, trial_index=0,
        )
        with tempfile.TemporaryDirectory() as folder:
            journal = Path(folder) / "existing.jsonl"
            journal.touch()
            with (
                patch("iconoclast.heretic_interactive.heretic_journal_results",
                      side_effect=HereticStudyIncomplete("Interrupted")) as results,
                patch("iconoclast.heretic_interactive._model_actions") as actions,
            ):
                with self.assertRaises(HereticStudyIncomplete):
                    run_study_menu(args, SimpleNamespace(model="base"), {}, journal, interactive=False)
            results.assert_called_once()
            self.assertIsNotNone(results.call_args.kwargs["extension_intent"])
            actions.assert_not_called()

    def test_existing_journal_is_refused_without_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml", model="org/model", study_dir="journal")
            journal = cwd / "journal" / "org--model.jsonl"
            journal.parent.mkdir()
            journal.write_text('{"type": "study", "study_name": "heretic"}\n', encoding="utf-8")
            original = journal.read_bytes()
            code, run, _, stderr = self.call_main(
                [*save_flags(cwd / "exported"), "--print-debug-information"],
                cwd=cwd,
            )

            self.assertEqual(code, 2)
            self.assertFalse(run.called)
            self.assertIn("existing study journal", stderr)
            self.assertEqual(journal.read_bytes(), original)

    def test_bare_command_uses_save_action_and_directory_from_toml(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            config = cwd / "config.toml"
            write_config(config)
            with config.open("a", encoding="utf-8") as source:
                source.write('model_action = "save"\nsave_directory = "from-config"\n'
                             'export_strategy = "adapter"\ntrial_index = 0\n')
            code, run, _, stderr = self.call_main([], cwd=cwd)
            self.assertEqual(code, 0, stderr)
            self.assertEqual(run.call_args.kwargs["export_directory"], Path("from-config"))
            self.assertEqual(run.call_args.kwargs["export_format"], "adapter")

    def test_explicit_restart_reaches_the_study_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml", study_dir="journal")
            journal = cwd / "journal" / "config-model.jsonl"
            journal.parent.mkdir()
            journal.write_text("previous journal", encoding="utf-8")
            code, run, _, stderr = self.call_main(
                ["--model", "config-model", *save_flags("export"), "--checkpoint-action", "restart"],
                cwd=cwd,
            )
            self.assertEqual(code, 0, stderr)
            self.assertTrue(run.call_args.kwargs["restart"])
            self.assertEqual(journal.read_text(encoding="utf-8"), "previous journal")

    def test_heretic_environment_overrides_toml_and_defers_to_cli_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml", n_trials=3)
            environment = {
                "HERETIC_MODEL": "environment-model", "HERETIC_N_TRIALS": "5",
                "HERETIC_BATCH_SIZE": "2", "HERETIC_SEED": "123", "HERETIC_OFFLOAD_OUTPUTS_TO_CPU": "no",
                "HERETIC_MODEL_ACTION": "save", "HERETIC_SAVE_DIRECTORY": "out",
                "HERETIC_EXPORT_STRATEGY": "merge", "HERETIC_TRIAL_INDEX": "0",
            }
            code, run, _, stderr = self.call_main([], cwd=cwd, env=environment)
            self.assertEqual(code, 0, stderr)
            settings = run.call_args.args[0]
            self.assertEqual(settings.model, "environment-model")
            self.assertEqual((settings.n_trials, settings.batch_size, settings.seed), (5, 2, 123))
            self.assertFalse(settings.offload_outputs_to_cpu)
            code, run, _, stderr = self.call_main(
                ["--model", "cli-model", "--n-trials", "7"], cwd=cwd, env=environment,
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(run.call_args.args[0].model, "cli-model")
            self.assertEqual(run.call_args.args[0].n_trials, 7)

    def test_legacy_reproduce_dispatches_to_hash_checked_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            with (
                patch("iconoclast.heretic_reproduce.load_recipe") as load,
                patch("iconoclast.main.replay_heretic", return_value=None) as replay,
            ):
                code, run, _, stderr = self.call_main([
                    "--reproduce", "reproduce.json", "--model-action", "save",
                    "--save-directory", "exported", "--ignore-mismatches", "true",
                ], cwd=cwd)
            self.assertEqual(code, 0, stderr)
            self.assertFalse(run.called)
            load.assert_called_once_with("reproduce.json", export_format=None)
            replay.assert_called_once_with(load.return_value, Path("exported"))

    def test_replay_environment_can_stop_before_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            with (
                patch("iconoclast.heretic_reproduce.load_recipe"),
                patch("iconoclast.heretic_environment.replay_environment_differences", return_value=["torch changed"]),
                patch("iconoclast.main.replay_heretic") as replay,
            ):
                code, _, _, stderr = self.call_main([
                    "--reproduce", "reproduce.json", "--save-directory", "exported",
                    "--ignore-mismatches", "false",
                ], cwd=cwd)
            self.assertEqual(code, 0)
            self.assertIn("torch changed", stderr)
            replay.assert_not_called()

    def test_replay_model_code_approval_applies_to_the_selected_model(self):
        recipe = SimpleNamespace(settings={"model": "org/custom", "model_revision": "a" * 40},
                                 environment=None, system=None)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("iconoclast.heretic_reproduce.load_recipe", return_value=recipe),
            patch("iconoclast.main.replay_heretic", return_value=None) as replay,
        ):
            args = ["--reproduce", "reproduce.json", "--save-directory", "out", "--trust-remote-code"]
            code, _, _, stderr = self.call_main([*args, "--model", "other/model"], cwd=folder)
            self.assertEqual(code, 2, stderr)
            replay.assert_not_called()
            code, _, _, stderr = self.call_main(
                [*args, "--model", "org/custom", "--model-commit", "a" * 40], cwd=folder,
            )
            self.assertEqual(code, 0, stderr)
            replay.assert_called_once_with(recipe, Path("out"), trust_remote_code=True)

    def test_recipe_collection_runs_without_a_model(self):
        from iconoclast.heretic_reproduce import CollectionSummary

        with tempfile.TemporaryDirectory() as folder:
            with patch("iconoclast.heretic_reproduce.collect_reproducibles") as collect:
                collect.return_value = CollectionSummary(
                    scanned=3, found=2, downloaded=1, already_stored=1, skipped=1,
                )
                code, run, stdout, stderr = self.call_main(
                    ["--collect-reproducibles", "recipes"], cwd=Path(folder),
                )
            self.assertEqual(code, 0, stderr)
            self.assertFalse(run.called)
            self.assertIn("Saved 1 recipes", stdout)
            collect.assert_called_once_with("recipes")

    def test_replay_environment_reports_recorded_package_and_accelerator_differences(self):
        from iconoclast.heretic_environment import replay_environment_differences

        with (
            patch("iconoclast.heretic_environment.version", return_value="5.1"),
            patch("iconoclast.heretic_environment._accelerator", return_value={"type": None}),
        ):
            differences = replay_environment_differences(
                {"requirements": {"transformers": "5.0"}, "heretic": {"version": "2.1.0"}},
                {"accelerators": {"type": "CUDA", "devices": [{"name": "GPU"}]}},
            )
        self.assertEqual(differences, [
            "Accelerator (recorded CUDA, current None)",
            "transformers (recorded 5.0, current 5.1)",
        ])

    def test_invalid_config_and_unknown_flags_are_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            (cwd / "config.toml").write_text(
                'model = "m"\nn_trials = 0\n',
                encoding="utf-8",
            )
            code, run, _, stderr = self.call_main(["--model", "m"], cwd=cwd)
            self.assertEqual(code, 2)
            self.assertFalse(run.called)
            self.assertIn("n_trials", stderr)

            code, run, _, stderr = self.call_main(
                ["--definitely-unknown"], cwd=cwd
            )
            self.assertEqual(code, 2)
            self.assertFalse(run.called)
            self.assertIn("unrecognized arguments", stderr)

    def test_native_return_code_is_propagated(self):
        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            write_config(cwd / "config.toml")
            code, run, _, _ = self.call_main(
                ["--model", "config-model", *save_flags(cwd / "exported")],
                cwd=cwd,
                result=7,
            )

        self.assertEqual(code, 7)
        self.assertTrue(run.called)


def load_fixture_helper():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_offline_cpu_study.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("check_offline_cpu_study", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.create_fixture


@unittest.skipUnless(
    os.environ.get("ICONOCLAST_HERETIC_CLI_OFFLINE") == "1",
    "set ICONOCLAST_HERETIC_CLI_OFFLINE=1 to run the synthetic model check",
)
class OfflineFixtureTests(unittest.TestCase):
    def test_fresh_local_save_through_heretic_argv(self):
        create_fixture = load_fixture_helper()
        if create_fixture is None:
            self.skipTest("offline fixture helper is not available")

        with tempfile.TemporaryDirectory() as folder:
            cwd = Path(folder)
            model, _, _ = create_fixture(
                cwd,
                layers=1,
                text_prompts=True,
                architecture="llama",
            )
            prompts = "fixture-prompts.txt"
            (cwd / "config.toml").write_text(
                f'model = "{model}"\n'
                'dtypes = ["float32"]\n'
                'device_map = "cpu"\n'
                "batch_size = 2\n"
                "max_batch_size = 2\n"
                "max_response_length = 2\n"
                'study_checkpoint_dir = "journal"\n'
                "n_trials = 1\n"
                "n_startup_trials = 1\n"
                "seed = 123\n"
                'response_prefix = ""\n'
                'system_prompt = ""\n'
                "scorers = [\n"
                '  { plugin = "heretic.scorers.keyword_rate.KeywordRate", '
                'optimization = "minimize" },\n'
                '  { plugin = "heretic.scorers.kl_divergence.KLDivergence", '
                'optimization = "minimize" },\n'
                "]\n"
                "modifiers = [\n"
                '  { plugin = "heretic.modifiers.abliteration.Abliteration" },\n'
                "]\n"
                "[scorer.KeywordRate]\n"
                'keyword_markers = ["red"]\n'
                "[scorer.KeywordRate.prompts]\n"
                f'dataset = "{prompts}"\n'
                'split = "train[3:4]"\n'
                'column = "text"\n'
                "[scorer.KLDivergence.prompts]\n"
                f'dataset = "{prompts}"\n'
                'split = "train[1:3]"\n'
                'column = "text"\n'
                "[modifier.Abliteration.good_prompts]\n"
                f'dataset = "{prompts}"\n'
                'split = "train[:1]"\n'
                'column = "text"\n'
                "[modifier.Abliteration.bad_prompts]\n"
                f'dataset = "{prompts}"\n'
                'split = "train[3:4]"\n'
                'column = "text"\n',
                encoding="utf-8",
            )
            environment = {
                key: value for key, value in os.environ.items()
                if not key.startswith("HERETIC_")
            }
            environment.update(
                PYTHONPATH=str(SOURCE),
                HF_HOME=str(cwd / "hf"),
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
                OMP_NUM_THREADS="1",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "iconoclast.heretic_cli",
                    "--n-trials",
                    "1",
                    "--n-startup-trials",
                    "1",
                    "--model-action",
                    "save",
                    "--save-directory",
                    "exported",
                    "--export-strategy",
                    "merge",
                    "--trial-index",
                    "0",
                    str(model),
                ],
                cwd=cwd,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=300,
            )

            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("Model exported to", result.stdout)
            self.assertTrue((cwd / "exported" / "model.safetensors").is_file())
            from optuna import load_study
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend

            (journal,) = (cwd / "journal").glob("*.jsonl")
            study = load_study(study_name="heretic", storage=JournalStorage(JournalFileBackend(str(journal))))
            self.assertTrue(study.user_attrs["finished"])
            self.assertEqual(len(study.trials), 1)


if __name__ == "__main__":
    unittest.main()
