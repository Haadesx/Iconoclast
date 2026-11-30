# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline CLI tests; no model, ML packages, or GPU are needed."""

import contextlib
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE))

from iconoclast.cli import cmd_serve, main

try:
    import pydantic_settings  # noqa: F401
except ImportError:
    HAVE_SETTINGS_DEPS = False
else:
    HAVE_SETTINGS_DEPS = True

requires_settings = unittest.skipUnless(
    HAVE_SETTINGS_DEPS, "requires pydantic-settings"
)


def cli_command():
    """Prefer an installed console script when this interpreter has one."""
    script = Path(sys.executable).with_name("iconoclast")
    if script.is_file():
        return [sys.executable, str(script)]
    return [sys.executable, "-m", "iconoclast.cli"]


@contextlib.contextmanager
def working_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class CliSmokeTests(unittest.TestCase):
    def invoke(self, *args, cwd=None):
        return subprocess.run(
            [*cli_command(), *args],
            env={**os.environ, "PYTHONPATH": str(SOURCE)},
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )

    def invoke_without_site(self, *args):
        command = cli_command()
        return subprocess.run(
            [command[0], "-S", *command[1:], *args],
            env={**os.environ, "PYTHONPATH": str(SOURCE)},
            capture_output=True,
            text=True,
            check=False,
        )

    def runtime(self, result=None):
        module = types.ModuleType("iconoclast.main")
        calls = []

        def run(*args, **kwargs):
            calls.append((args, kwargs))
            return result

        module.run = run
        return module, calls

    def call_main(self, argv, runtime):
        with patch.dict(sys.modules, {"iconoclast.main": runtime}):
            return main(argv)

    # ── help and dispatch ───────────────────────────────────────────────

    def test_root_help(self):
        result = self.invoke("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("abliterate", "study", "serve"):
            self.assertIn(command, result.stdout)

    def test_study_help_is_lightweight(self):
        result = self.invoke("study", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--config", result.stdout)
        self.assertIn("native flag", result.stdout)

    def test_abliterate_help_lists_public_options(self):
        result = self.invoke("abliterate", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in (
            "--model",
            "--output",
            "--config",
            "--device",
            "--trials",
            "--export-format",
        ):
            self.assertIn(option, result.stdout)

    def test_help_works_without_third_party_packages(self):
        for args in (("--help",), ("study", "--help"), ("abliterate", "--help")):
            with self.subTest(args=args):
                result = self.invoke_without_site(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    # ── study ───────────────────────────────────────────────────────────

    @requires_settings
    def test_study_routes_validated_settings_from_explicit_config(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text(
                'model = "cfg-model"\n'
                'device_map = "cpu"\n'
                "n_trials = 5\n"
                "[good_prompts]\n"
                'dataset = "cfg-good"\n'
                'split = "train[:2]"\n'
                'column = "prompt"\n'
            )
            runtime, calls = self.runtime()

            result = self.call_main(["study", "--config", str(config)], runtime)

            # The CLI passes Settings directly and never writes a TOML file.
            self.assertEqual(
                [path.name for path in Path(folder).iterdir()], ["study.toml"]
            )

        self.assertIsNone(result)
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(kwargs, {})
        self.assertEqual(len(args), 1)
        settings = args[0]
        self.assertEqual(settings.model, "cfg-model")
        self.assertEqual(settings.device_map, "cpu")
        self.assertEqual(settings.n_trials, 5)
        self.assertEqual(settings.good_prompts.dataset, "cfg-good")
        self.assertEqual(settings.good_prompts.split, "train[:2]")
        self.assertEqual(settings.good_prompts.column, "prompt")

    @requires_settings
    def test_study_native_flags_override_explicit_config(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text('model = "cfg-model"\nn_trials = 5\n')
            runtime, calls = self.runtime()

            result = self.call_main(
                [
                    "study",
                    "--config",
                    str(config),
                    "--model",
                    "cli-model",
                    "--n-trials",
                    "9",
                ],
                runtime,
            )

        self.assertIsNone(result)
        settings = calls[0][0][0]
        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.n_trials, 9)

    @requires_settings
    def test_study_uses_cwd_config_when_no_config_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.toml").write_text('model = "cwd-model"\n')
            runtime, calls = self.runtime()

            with working_directory(folder):
                result = self.call_main(["study"], runtime)

        self.assertIsNone(result)
        self.assertEqual(calls[0][0][0].model, "cwd-model")

    @requires_settings
    def test_study_regular_path_keeps_environment_support(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.toml").write_text('model = "cwd-model"\n')
            runtime, calls = self.runtime()

            with (
                working_directory(folder),
                patch.dict(os.environ, {"ICONOCLAST_MODEL": "env-model"}),
            ):
                result = self.call_main(["study"], runtime)

        self.assertIsNone(result)
        self.assertEqual(calls[0][0][0].model, "env-model")

    @requires_settings
    def test_study_accepts_evaluate_model_native_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text('model = "cfg-model"\n')
            runtime, calls = self.runtime()

            result = self.call_main(
                [
                    "study",
                    "--config",
                    str(config),
                    "--evaluate-model",
                    "edited-model",
                ],
                runtime,
            )

        self.assertIsNone(result)
        self.assertEqual(calls[0][0][0].evaluate_model, "edited-model")

    @requires_settings
    def test_study_ignores_environment_and_does_not_mutate_argv(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text('model = "cfg-model"\n')
            runtime, calls = self.runtime()
            argv = ["iconoclast", "study", "--config", str(config)]

            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, {"ICONOCLAST_MODEL": "env-model"}),
                patch.dict(sys.modules, {"iconoclast.main": runtime}),
            ):
                result = main()
                self.assertIs(sys.argv, argv)
                self.assertNotIn("ICONOCLAST_CONFIG", os.environ)

            self.assertIsNone(result)

        self.assertEqual(calls[0][0][0].model, "cfg-model")

    @requires_settings
    def test_study_missing_config_is_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.invoke(
                "study", "--config", str(Path(folder) / "missing.toml")
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Configuration file not found", result.stderr)

    @requires_settings
    def test_study_invalid_native_flag_is_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text('model = "cfg-model"\n')
            result = self.invoke("study", "--config", str(config), "--bogus-flag")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unrecognized arguments", result.stderr)

    @requires_settings
    def test_study_invalid_config_is_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text('model = "cfg-model"\nn_trials = "many"\n')
            result = self.invoke("study", "--config", str(config))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("invalid configuration", result.stderr)

    @requires_settings
    def test_study_runtime_nonzero_is_propagated(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "study.toml"
            config.write_text('model = "cfg-model"\n')
            runtime, _ = self.runtime(result=7)
            result = self.call_main(["study", "--config", str(config)], runtime)
        self.assertEqual(result, 7)

    # ── one-shot abliterate ─────────────────────────────────────────────

    @requires_settings
    def test_abliterate_routes_batch_settings_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "edited"
            runtime, calls = self.runtime()

            result = self.call_main(
                [
                    "abliterate",
                    "--model",
                    "cli-model",
                    "--output",
                    str(output),
                    "--device",
                    "cpu",
                    "--trials",
                    "3",
                    "--export-format",
                    "adapter",
                    "--benign-subspace-rank",
                    "2",
                    "--quantize",
                    "none",
                ],
                runtime,
            )

        self.assertIsNone(result)
        args, kwargs = calls[0]
        settings = args[0]
        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.device_map, "cpu")
        self.assertEqual(settings.n_trials, 3)
        self.assertEqual(settings.benign_subspace_rank, 2)
        self.assertEqual(settings.quantization.value, "none")
        self.assertTrue(settings.exit_after_optimization)
        self.assertIsNone(settings.evaluate_model)
        self.assertEqual(kwargs, {"export_directory": output, "export_format": "adapter"})

    @requires_settings
    def test_abliterate_defaults_are_batch_friendly(self):
        runtime, calls = self.runtime()
        result = self.call_main(["abliterate", "--model", "cli-model"], runtime)

        self.assertIsNone(result)
        settings = calls[0][0][0]
        self.assertEqual(settings.n_trials, 50)
        self.assertTrue(settings.exit_after_optimization)
        self.assertEqual(
            calls[0][1],
            {"export_directory": Path("abliterated-model"), "export_format": "merged"},
        )

    @requires_settings
    def test_abliterate_disables_trust_remote_code_by_default(self):
        runtime, calls = self.runtime()
        result = self.call_main(["abliterate", "--model", "m"], runtime)

        self.assertIsNone(result)
        self.assertFalse(calls[0][0][0].trust_remote_code)

    @requires_settings
    def test_abliterate_keeps_explicit_trust_remote_code_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text('model = "cfg-model"\ntrust_remote_code = true\n')
            runtime, calls = self.runtime()

            result = self.call_main(
                ["abliterate", "--model", "m", "--config", str(config)], runtime
            )

        self.assertIsNone(result)
        self.assertTrue(calls[0][0][0].trust_remote_code)

    @requires_settings
    def test_abliterate_existing_output_is_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "already-there"
            output.mkdir()
            runtime, calls = self.runtime()

            result = self.call_main(
                ["abliterate", "--model", "m", "--output", str(output)], runtime
            )

        self.assertEqual(result, 2)
        self.assertEqual(calls, [])

    @requires_settings
    def test_abliterate_reuses_configured_prompt_specs(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text(
                'model = "cfg-model"\n'
                'evaluate_model = "cfg-eval"\n'
                'device_map = "cuda:0"\n'
                "n_trials = 11\n"
                "[good_prompts]\n"
                'dataset = "cfg/good"\n'
                'split = "train[:2]"\n'
                'column = "prompt"\n'
                "[bad_prompts]\n"
                'dataset = "cfg/bad"\n'
                'split = "test"\n'
                'column = "text"\n'
            )
            runtime, calls = self.runtime()

            result = self.call_main(
                [
                    "abliterate",
                    "--model",
                    "cli-model",
                    "--config",
                    str(config),
                    "--good-prompts",
                    "override/good",
                    "--bad-prompts",
                    "override/bad",
                ],
                runtime,
            )

            self.assertEqual(
                [path.name for path in Path(folder).iterdir()], ["config.toml"]
            )

        self.assertIsNone(result)
        settings = calls[0][0][0]
        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.n_trials, 11)
        # No --device means the configured device_map survives for GPU fixtures.
        self.assertEqual(settings.device_map, "cuda:0")
        self.assertIsNone(settings.evaluate_model)
        self.assertEqual(settings.good_prompts.dataset, "override/good")
        self.assertEqual(settings.good_prompts.split, "train[:2]")
        self.assertEqual(settings.good_prompts.column, "prompt")
        self.assertEqual(settings.bad_prompts.dataset, "override/bad")
        self.assertEqual(settings.bad_prompts.split, "test")
        self.assertEqual(settings.bad_prompts.column, "text")

    @requires_settings
    def test_abliterate_merge_aliases(self):
        for flag, expected in (("--merge", "merged"), ("--no-merge", "adapter")):
            with self.subTest(flag=flag):
                runtime, calls = self.runtime()
                result = self.call_main(["abliterate", "--model", "m", flag], runtime)
                self.assertIsNone(result)
                self.assertEqual(calls[0][1]["export_format"], expected)

    def test_abliterate_conflicting_export_flags_are_nonzero(self):
        for flags in (
            ("--merge", "--export-format", "adapter"),
            ("--no-merge", "--export-format", "merged"),
        ):
            with self.subTest(flags=flags):
                runtime, calls = self.runtime()
                result = self.call_main(
                    ["abliterate", "--model", "m", *flags], runtime
                )
                self.assertEqual(result, 2)
                self.assertEqual(calls, [])

    def test_abliterate_missing_model_is_nonzero(self):
        result = self.invoke("abliterate")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--model", result.stderr)

    def test_abliterate_bad_trials_are_nonzero(self):
        for trials in ("0", "-1", "many"):
            with self.subTest(trials=trials):
                result = self.invoke("abliterate", "--model", "m", "--trials", trials)
                self.assertEqual(result.returncode, 2, result.stderr)

    @requires_settings
    def test_abliterate_missing_config_is_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.invoke(
                "abliterate",
                "--model",
                "m",
                "--config",
                str(Path(folder) / "missing.toml"),
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("Configuration file not found", result.stderr)

    @requires_settings
    def test_abliterate_runtime_nonzero_is_propagated(self):
        runtime, _ = self.runtime(result=4)
        result = self.call_main(["abliterate", "--model", "m"], runtime)
        self.assertEqual(result, 4)

    # ── serve ───────────────────────────────────────────────────────────

    def test_demo_rejects_bad_ports(self):
        for port in ("-1", "0", "65536", "not-a-port"):
            with self.subTest(port=port):
                result = self.invoke("serve", "--model", "unused", "--port", port)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("port must be", result.stderr)

    def test_missing_model_is_nonzero_without_optional_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.invoke("serve", "--model", str(Path(folder) / "missing"))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Model not found:", result.stdout)

    def test_demo_uses_loopback(self):
        app = Mock()
        app.get.return_value = app.post.return_value = lambda func: func
        server = Mock()
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            sys.modules,
            {
                "fastapi": Mock(FastAPI=Mock(return_value=app)),
                "pydantic": Mock(BaseModel=object, Field=Mock()),
                "uvicorn": server,
                "transformers": Mock(),
            },
        ):
            cmd_serve(Mock(model=folder, port=8000))
        server.run.assert_called_once_with(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    unittest.main()
