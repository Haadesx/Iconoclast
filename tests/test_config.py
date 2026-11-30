import contextlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError

from iconoclast.config import WarmStartTrial, load_settings


@contextlib.contextmanager
def working_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class ConfigTests(unittest.TestCase):
    def test_warm_start_trial_accepts_mixed_optuna_param_types(self):
        trial = WarmStartTrial.model_validate(
            {
                "description": "Strong per-layer variance anchor",
                "params": {
                    "direction_scope": "per layer",
                    "direction_method": "variance",
                    "direction_blend": 0.42,
                    "attn.o_proj.max_weight": 1.34,
                },
            }
        )

        self.assertEqual(trial.description, "Strong per-layer variance anchor")
        self.assertEqual(trial.params["direction_scope"], "per layer")
        self.assertEqual(trial.params["direction_method"], "variance")
        self.assertAlmostEqual(trial.params["direction_blend"], 0.42)
        self.assertAlmostEqual(trial.params["attn.o_proj.max_weight"], 1.34)

    def test_load_settings_reads_explicit_config(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text(
                'model = "cfg-model"\n'
                'device_map = "cpu"\n'
                "n_trials = 4\n"
                "[good_prompts]\n"
                'dataset = "cfg/good"\n'
                'split = "train[:2]"\n'
                'column = "prompt"\n'
            )

            settings = load_settings(config_path=config)

        self.assertEqual(settings.model, "cfg-model")
        self.assertEqual(settings.device_map, "cpu")
        self.assertEqual(settings.n_trials, 4)
        self.assertEqual(settings.good_prompts.dataset, "cfg/good")
        self.assertEqual(settings.good_prompts.split, "train[:2]")
        self.assertEqual(settings.good_prompts.column, "prompt")

    def test_load_settings_native_args_override_config(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text('model = "cfg-model"\nn_trials = 4\n')

            settings = load_settings(
                config_path=config,
                cli_args=["--model", "cli-model", "--n-trials", "9"],
            )

        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.n_trials, 9)

    def test_load_settings_accepts_nested_native_args(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text(
                'model = "cfg-model"\n'
                "[good_prompts]\n"
                'dataset = "cfg/good"\n'
                'split = "train[:2]"\n'
                'column = "prompt"\n'
            )

            settings = load_settings(
                config_path=config,
                cli_args=[
                    "--good-prompts.dataset",
                    "cli/good",
                    "--good-prompts.split",
                    "test",
                ],
            )

        self.assertEqual(settings.good_prompts.dataset, "cli/good")
        self.assertEqual(settings.good_prompts.split, "test")
        self.assertEqual(settings.good_prompts.column, "prompt")

    def test_load_settings_ignores_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text('model = "cfg-model"\n')

            with patch.dict(
                os.environ,
                {
                    "ICONOCLAST_MODEL": "env-model",
                    "ICONOCLAST_N_TRIALS": "99",
                },
            ):
                settings = load_settings(config_path=config)

        self.assertEqual(settings.model, "cfg-model")
        self.assertEqual(settings.n_trials, 200)

    def test_load_settings_can_include_environment_sources(self):
        with patch.dict(os.environ, {"ICONOCLAST_MODEL": "env-model"}):
            settings = load_settings(include_env=True, include_cwd_config=False)

        self.assertEqual(settings.model, "env-model")

    def test_load_settings_environment_overrides_toml_when_enabled(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text('model = "cfg-model"\n')

            with patch.dict(os.environ, {"ICONOCLAST_MODEL": "env-model"}):
                settings = load_settings(config_path=config, include_env=True)

        self.assertEqual(settings.model, "env-model")

    def test_load_settings_uses_cwd_config_by_default(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.toml").write_text('model = "cwd-model"\n')

            with working_directory(folder):
                settings = load_settings()

        self.assertEqual(settings.model, "cwd-model")

    def test_load_settings_can_skip_cwd_config(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.toml").write_text('model = "cwd-model"\n')

            with working_directory(folder), self.assertRaises(ValidationError):
                load_settings(include_cwd_config=False)

    def test_load_settings_rejects_missing_explicit_config(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_settings(config_path=Path(folder) / "missing.toml")

    def test_load_settings_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.toml"
            config.write_text('model = "cfg-model"\nn_trials = "many"\n')

            with self.assertRaises(ValidationError):
                load_settings(config_path=config)


if __name__ == "__main__":
    unittest.main()
