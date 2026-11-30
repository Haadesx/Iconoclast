# SPDX-License-Identifier: AGPL-3.0-or-later

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import optuna
from huggingface_hub import ModelCard
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.heretic_config import _toml_module
from iconoclast.heretic_reproduce import load_recipe
from iconoclast.heretic_upload import upload_heretic_model
from iconoclast.replay import ReplayError


class HereticUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.base = self.directory / "base"
        self.base.mkdir()
        self.base_card = self.base / "README.md"
        self.base_card.write_text("---\ntags: [existing, heretic, reproducible]\n---\n\nOriginal card.\n")
        self.api = MagicMock()
        self.api.create_repo.return_value = SimpleNamespace(repo_id="owner/modified")
        self.api.model_info.return_value = SimpleNamespace(sha="a" * 40, private=True, siblings=[])
        self.api.hf_hub_download.return_value = str(self.base_card)
        self.uploads = {}
        self.uploaded_recipe = None
        self.uploaded_trials = None
        self.api.create_commit.side_effect = self.capture_upload
        self.settings = SimpleNamespace(
            model=str(self.base), model_revision=None, seed=42, batch_size=1, response_prefix="",
        )
        self.model = SimpleNamespace(resolved_base_revision=None)
        self.raw = {"upload_repo_id": "owner/modified", "upload_repo_private": True}
        for name, value in (
            ("huggingface_hub.HfApi", self.api),
            ("huggingface_hub.get_token", "fake-token"),
        ):
            context = patch(name, return_value=value)
            context.start()
            self.addCleanup(context.stop)

    def save(self, model, folder, strategy, *, max_shard_size):
        name = "model.safetensors" if strategy == "merge" else "adapter_model.safetensors"
        (folder / name).write_bytes(b"staged model")
        (folder / "config.json").write_text("{}", encoding="utf-8")

    def capture_upload(self, *, operations, **kwargs):
        for operation in operations:
            self.uploads[operation.path_in_repo] = Path(operation.path_or_fileobj).read_bytes()
        folder_path = Path(operations[0].path_or_fileobj).parent
        recipe_path = folder_path / "reproduce" / "reproduce.json"
        if recipe_path.exists():
            self.uploaded_recipe = load_recipe(recipe_path)
        checkpoint = folder_path / "reproduce" / "checkpoint.jsonl"
        if checkpoint.exists():
            self.uploaded_trials = optuna.load_study(
                study_name="heretic", storage=JournalStorage(JournalFileBackend(str(checkpoint))),
            ).trials

    def upload(self, *, strategy="merge", **kwargs):
        with patch("iconoclast.main.save_model_locally", side_effect=self.save):
            return upload_heretic_model(self.model, self.settings, self.raw, strategy=strategy, **kwargs)

    def test_model_card_and_weights_share_one_commit(self):
        self.raw["upload_tags"] = ["extra", "heretic"]
        repo_id = self.upload(strategy="adapter", interactive=False)
        self.assertEqual(repo_id, "owner/modified")
        self.api.create_repo.assert_called_once_with(
            repo_id, private=True, repo_type="model", token="fake-token", exist_ok=True,
        )
        self.api.create_commit.assert_called_once()
        commit = self.api.create_commit.call_args.kwargs
        self.assertEqual(commit["parent_commit"], "a" * 40)
        self.api.preupload_lfs_files.assert_called_once()
        self.assertEqual(self.uploads["adapter_model.safetensors"], b"staged model")
        card = ModelCard(self.uploads["README.md"].decode())
        self.assertEqual(card.data.tags, ["existing", "heretic", "extra"])
        self.assertIn("Original card.", card.text)
        self.assertNotIn(str(self.base), card.text)
        self.assertTrue(all(not Path(op.path_or_fileobj).exists() for op in commit["operations"]))

    def test_pinned_trial_creates_replayable_version_four_archive(self):
        self.settings.model = "owner/base-model"
        self.settings.model_revision = "a" * 40
        scope = {"dataset": "owner/prompts", "commit": "b" * 40, "split": "test", "column": "text"}
        self.raw.update({
            "upload_reproducibility_information": "full",
            "study_checkpoint_dir": str(self.directory),
            "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
            "modifier": {"ARA": {"good_prompts": scope, "bad_prompts": scope}},
            "scorers": [
                {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
            ],
            "scorer": {"KLDivergence": {"prompts": scope}},
            "system_prompt": "Write concisely 🌿",
        })
        parameters = {
            "start_layer_index": 0, "end_layer_index": 2, "preserve_good_behavior_weight": 0.75,
            "steer_bad_behavior_weight": 0.4, "overcorrect_relative_weight": 0.3, "neighbor_count": 1,
        }
        scores = [{
            "name": "KL",
            "score": {"value": 0.1, "md_display": "0.1", "rich_display": "[bold]0.1[/]"},
            "baseline": {"value": 0, "md_display": "0", "rich_display": "[bold]0[/]"},
        }]
        checkpoint = self.directory / "checkpoint.jsonl"
        study = optuna.create_study(
            study_name="heretic", direction="minimize",
            storage=JournalStorage(JournalFileBackend(str(checkpoint))),
        )
        study.set_user_attr("settings", json.dumps(self.raw))
        study.add_trial(optuna.trial.create_trial(
            value=0.1, user_attrs={"parameters": parameters, "scores": scores, "index": 1},
        ))
        before = checkpoint.read_bytes()
        result = self.upload(trial=study.trials[0], checkpoint=checkpoint, max_shard_size="1KB", interactive=False)

        self.assertEqual(result, "owner/modified")
        self.assertEqual(checkpoint.read_bytes(), before)
        self.assertEqual(self.uploaded_recipe.settings["model_revision"], "a" * 40)
        self.assertEqual(self.uploaded_recipe.parameters, parameters)
        self.assertEqual(self.uploaded_recipe.max_shard_size, "1KB")
        self.assertEqual(self.uploaded_recipe.hashes, {"model.safetensors": hashlib.sha256(b"staged model").hexdigest()})
        self.assertEqual(self.uploaded_trials[0].user_attrs, study.trials[0].user_attrs)
        self.assertNotIn(str(self.directory).encode(), self.uploads["reproduce/checkpoint.jsonl"])
        self.assertNotIn(b"owner/modified", self.uploads["reproduce/reproduce.json"])
        config = _toml_module().loads(self.uploads["reproduce/config.toml"].decode())
        self.assertEqual(config["system_prompt"], self.raw["system_prompt"])
        self.assertEqual(config["modifier"], self.raw["modifier"])
        self.assertEqual(config["n_trials"], 1)
        self.assertEqual(config["export_strategy"], "merge")
        self.assertIn("python", self.uploaded_recipe.system)
        self.assertIn("reproducible", ModelCard(self.uploads["README.md"].decode()).data.tags)

    def test_archive_requires_recorded_dataset_commits(self):
        self.settings.model = "owner/base-model"
        self.settings.model_revision = "a" * 40
        scope = {"dataset": "owner/prompts", "split": "test", "column": "text"}
        self.raw.update({
            "upload_reproducibility_information": "basic",
            "study_checkpoint_dir": str(self.directory),
            "modifiers": [{"plugin": "heretic.modifiers.ara.ARA"}],
            "modifier": {"ARA": {"good_prompts": scope, "bad_prompts": scope}},
            "scorers": [
                {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
            ],
            "scorer": {"KLDivergence": {"prompts": scope}},
        })
        with self.assertRaisesRegex(ValueError, "pinned Hub inputs"):
            self.upload(trial=SimpleNamespace(user_attrs={}), interactive=False)

        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_replay_hash_failure_precedes_destination_creation(self):
        with self.assertRaises(ReplayError):
            self.upload(expected_hashes={"model.safetensors": "a" * 64}, interactive=False)
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_explicit_grimoire_request_needs_pinned_inputs_before_upload(self):
        self.raw["upload_reproducibility_information"] = "basic"
        with self.assertRaisesRegex(ValueError, "pinned Hub inputs"):
            self.upload(trial=SimpleNamespace(), interactive=False)
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_private_request_cannot_write_existing_public_repo(self):
        self.api.model_info.return_value.private = False
        with self.assertRaisesRegex(ValueError, "visibility differs"):
            self.upload(interactive=False)
        self.api.create_commit.assert_not_called()

    def test_replay_upload_refuses_a_conflicting_remote_weight_set(self):
        self.api.model_info.return_value.siblings = [SimpleNamespace(rfilename="model-00001-of-00002.safetensors")]
        expected = {"model.safetensors": hashlib.sha256(b"staged model").hexdigest()}
        with self.assertRaisesRegex(ValueError, "different weight files"):
            self.upload(expected_hashes=expected, interactive=False)
        self.api.create_commit.assert_not_called()

    def test_regular_merge_refuses_a_stale_adapter_config(self):
        self.api.model_info.return_value.siblings = [SimpleNamespace(rfilename="adapter_config.json")]
        with self.assertRaisesRegex(ValueError, "adapter_config.json"):
            self.upload(interactive=False)
        self.api.preupload_lfs_files.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_upload_rejects_a_missing_parent_commit(self):
        self.api.model_info.return_value.sha = None
        with self.assertRaisesRegex(ValueError, "destination commit"):
            self.upload(interactive=False)
        self.api.preupload_lfs_files.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_upload_rejects_a_required_file_ignored_during_preupload(self):
        def mark_ignored(*, additions, **kwargs):
            for operation in additions:
                if operation.path_in_repo == "model.safetensors":
                    operation._should_ignore = True

        self.api.preupload_lfs_files.side_effect = mark_ignored
        with self.assertRaisesRegex(ValueError, "destination ignores required.*model.safetensors"):
            self.upload(interactive=False)
        self.api.create_commit.assert_not_called()

    def test_interactive_upload_cancels_without_creating_repository(self):
        self.raw.clear()
        self.api.whoami.return_value = {"name": "owner"}
        with (
            patch("iconoclast.heretic_upload.prompt_text", return_value="owner/modified"),
            patch("iconoclast.heretic_upload.prompt_select", return_value=None),
        ):
            self.assertIsNone(self.upload())
        self.api.create_repo.assert_not_called()
        self.api.create_commit.assert_not_called()
