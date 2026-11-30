# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for bounded Heretic recipe loading and public collection."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE))

from iconoclast.heretic_config import HereticConfigError  # noqa: E402
from iconoclast.heretic_reproduce import (  # noqa: E402
    DEFAULT_TIMEOUT,
    MANIFEST_PATH,
    MAX_RECIPE_BYTES,
    CollectionSummary,
    RecipeError,
    _atomic_write,
    collect_reproducibles,
    load_recipe,
    load_reproduction_information,
    parse_recipe_bytes,
    read_recipe_bytes,
)


def recipe_payload():
    return {
        "version": "4",
        "timestamp": "2026-11-30T00:00:00",
        "system": None,
        "environment": {},
        "settings": {
            "model": "synthetic/model",
            "model_commit": "pinned-base",
            "scorers": [],
            "export_strategy": "merge",
            "modifiers": [
                {"plugin": "heretic.modifiers.ara.ARA"},
            ],
        },
        "parameters": {
            "start_layer_index": 0,
            "end_layer_index": 12,
            "preserve_good_behavior_weight": 0.75,
            "steer_bad_behavior_weight": 0.125,
            "overcorrect_relative_weight": 0.5,
            "neighbor_count": 4,
        },
        "scores": [],
        "hashes": {"model.safetensors": "a" * 64},
    }


def write_recipe(path, payload=None):
    path.write_text(json.dumps(payload or recipe_payload()), encoding="utf-8")
    return path


class FakeResponse:
    def __init__(self, data, headers=None):
        self.data = data
        self.headers = headers or {}

    def read(self, amount=-1):
        return self.data if amount < 0 else self.data[:amount]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class RecipeReadTests(unittest.TestCase):
    def test_local_recipe_and_strict_v4_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_recipe(Path(folder) / "reproduce.json")

            self.assertEqual(read_recipe_bytes(path), path.read_bytes())
            recipe = load_recipe(path)
            self.assertEqual(recipe.settings["model"], "synthetic/model")
            self.assertEqual(recipe.export_format, "merged")

            invalid = recipe_payload()
            invalid["version"] = "3"
            path = write_recipe(Path(folder) / "old.json", invalid)
            with self.assertRaisesRegex(HereticConfigError, "Grimoire v4"):
                load_recipe(path)

            broken = Path(folder) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(RecipeError, "valid JSON"):
                load_recipe(broken)

            with self.assertRaisesRegex(RecipeError, "recipe limit"):
                load_recipe(path, max_bytes=10)

    def test_json_constants_and_export_override_are_rejected_or_applied(self):
        payload = recipe_payload()
        payload["scores"] = [float("nan")]
        raw = json.dumps(payload)
        with self.assertRaisesRegex(RecipeError, "non-finite"):
            parse_recipe_bytes(raw)

        payload = recipe_payload()
        payload["settings"]["modifiers"] = [{"plugin": "untrusted.Plugin"}]
        with self.assertRaisesRegex(HereticConfigError, "unsupported modifier plugin"):
            parse_recipe_bytes(json.dumps(payload))

        payload = recipe_payload()
        payload["settings"].pop("export_strategy")
        recipe = parse_recipe_bytes(
            json.dumps(payload), export_format="adapter"
        )
        self.assertEqual(recipe.export_format, "adapter")

    def test_http_recipe_normalizes_blob_url_and_bounds_bytes(self):
        response = FakeResponse(json.dumps(recipe_payload()).encode("utf-8"))
        opener = MagicMock(return_value=response)
        with patch("iconoclast.heretic_reproduce.urlopen", opener):
            recipe = load_recipe(
                "https://huggingface.co/owner/repo/blob/main/reproduce/reproduce.json"
            )

        self.assertEqual(recipe.settings["model"], "synthetic/model")
        self.assertEqual(
            opener.call_args.args[0],
            "https://huggingface.co/owner/repo/raw/main/reproduce/reproduce.json",
        )

        oversized = MagicMock(
            return_value=FakeResponse(
                b"x",
                headers={"Content-Length": str(MAX_RECIPE_BYTES + 1)},
            )
        )
        with patch("iconoclast.heretic_reproduce.urlopen", oversized):
            with self.assertRaisesRegex(RecipeError, "recipe limit"):
                read_recipe_bytes("https://example.com/reproduce.json")

        too_many = MagicMock(
            return_value=FakeResponse(b"x" * (MAX_RECIPE_BYTES + 1))
        )
        with patch("iconoclast.heretic_reproduce.urlopen", too_many):
            with self.assertRaisesRegex(RecipeError, "recipe limit"):
                read_recipe_bytes("https://example.com/reproduce.json")

    def test_http_credentials_and_bad_limits_are_rejected(self):
        with self.assertRaisesRegex(RecipeError, "credentials"):
            read_recipe_bytes("https://user:pass@example.com/reproduce.json")
        with self.assertRaisesRegex(RecipeError, "max_bytes"):
            read_recipe_bytes("https://example.com/reproduce.json", max_bytes=0)
        with self.assertRaisesRegex(RecipeError, "timeout"):
            read_recipe_bytes("https://example.com/reproduce.json", timeout=0)

    def test_public_hub_locator_uses_bounded_download(self):
        payload = json.dumps(recipe_payload()).encode()
        with patch("iconoclast.heretic_reproduce.urlopen", return_value=FakeResponse(payload)) as opener:
            recipe = load_recipe("hf://owner/repo@revision-1")
            with self.assertRaisesRegex(RecipeError, "recipe limit"):
                read_recipe_bytes("hf://owner/repo@revision-1", max_bytes=10)

        self.assertEqual(recipe.settings["model"], "synthetic/model")
        self.assertEqual(
            opener.call_args.args[0],
            f"https://huggingface.co/owner/repo/resolve/revision-1/{MANIFEST_PATH}",
        )

        with self.assertRaisesRegex(RecipeError, "hf://owner/repository"):
            read_recipe_bytes("hf://owner")
        with self.assertRaisesRegex(RecipeError, "unsafe Hub"):
            read_recipe_bytes("hf://owner/repo@../main")

    def test_http_recipe_rejects_untrusted_scheme(self):
        with self.assertRaisesRegex(RecipeError, "recipe not found"):
            read_recipe_bytes("ftp://example.com/reproduce.json")

    def test_raw_reproduction_document_keeps_legacy_fields(self):
        legacy = {
            "version": "3",
            "system": {"python": "3.12"},
            "environment": {},
            "settings": {"model": "legacy/model"},
            "custom_field": True,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(load_reproduction_information(path), legacy)


class FakeApi:
    def __init__(self, models, paths=None, denied=()):
        self.models = models
        self.paths = paths or {}
        self.denied = set(denied)
        self.list_kwargs = None
        self.path_calls = []
        self.auth_calls = []

    def list_models(self, **kwargs):
        self.list_kwargs = kwargs
        return iter(self.models)

    def get_paths_info(self, repo_id, filename, expand=False, *, token):
        self.path_calls.append((repo_id, filename, expand, token))
        return self.paths.get(repo_id, [])

    def auth_check(self, repo_id, repo_type=None, *, token):
        self.auth_calls.append((repo_id, repo_type, token))
        if repo_id in self.denied:
            raise FakeGatedError("gated")

    def model_info(self, repo_id, *, token, timeout):
        if token is not False:
            raise AssertionError("Checking repository visibility requires an anonymous request")
        return next(model for model in self.models if model.id == repo_id)


class FakeGatedError(Exception):
    pass


def path_info(oid="abcdef123456"):
    return SimpleNamespace(last_commit=SimpleNamespace(oid=oid))


class CollectionTests(unittest.TestCase):
    def models(self):
        return [
            SimpleNamespace(
                id="alice/model-a", tags=["heretic", "reproducible"], gated=False
            ),
            SimpleNamespace(
                id="bob/model-b", tags=["heretic", "reproducible", "gguf"], gated=False
            ),
            SimpleNamespace(
                id="carol/model-c", tags=["heretic", "reproducible"], gated=True
            ),
            SimpleNamespace(id="dave/model-d", tags=["heretic"], gated=False),
        ]

    def test_collects_raw_manifests_with_upstream_layout_and_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            api = FakeApi(
                self.models(),
                {
                    "alice/model-a": [path_info()],
                    "dave/model-d": [],
                },
                denied={"carol/model-c"},
            )
            download = MagicMock(return_value=b'{"version": "1", "legacy": true}')

            with patch("huggingface_hub.utils.GatedRepoError", FakeGatedError):
                first = collect_reproducibles(
                    root, api=api, download=download, max_models=10
                )
                second = collect_reproducibles(
                    root, api=api, download=download, max_models=10
                )

            self.assertEqual(
                first,
                CollectionSummary(
                    scanned=4, found=1, downloaded=1, already_stored=0, skipped=3
                ),
            )
            self.assertEqual(
                second,
                CollectionSummary(
                    scanned=4, found=1, downloaded=0, already_stored=1, skipped=3
                ),
            )
            target = root / "huggingface.co" / "alice" / "model-a-abcdef1.json"
            self.assertTrue(target.is_file())
            self.assertEqual(
                target.read_bytes(), b'{"version": "1", "legacy": true}'
            )
            self.assertEqual(list(root.rglob("*.tmp")), [])
            self.assertEqual(download.call_count, 1)
            self.assertEqual(
                download.call_args,
                unittest.mock.call(
                    "alice/model-a",
                    MANIFEST_PATH,
                    revision="abcdef123456",
                    repo_type="model",
                    token=False,
                    etag_timeout=DEFAULT_TIMEOUT,
                ),
            )
            self.assertEqual(
                api.list_kwargs,
                {
                    "filter": ["heretic", "reproducible"],
                    "sort": "created_at",
                    "expand": ["gated", "private", "tags"],
                    "token": False,
                    "limit": 10,
                },
            )
            self.assertEqual(
                api.path_calls[0], ("alice/model-a", MANIFEST_PATH, True, False)
            )

    def test_collection_bounds_and_unsafe_names(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            api = FakeApi(
                [
                    SimpleNamespace(
                        id="alice/model-a",
                        tags=["heretic", "reproducible"],
                        gated=False,
                    ),
                    SimpleNamespace(
                        id="alice/model-b",
                        tags=["heretic", "reproducible"],
                        gated=False,
                    ),
                    SimpleNamespace(
                        id="../evil",
                        tags=["heretic", "reproducible"],
                        gated=False,
                    ),
                ],
                {
                    "alice/model-a": [path_info()],
                    "alice/model-b": [path_info("1234567890")],
                },
            )
            download = MagicMock(return_value=b"manifest")
            summary = collect_reproducibles(
                root, api=api, download=download, max_models=2
            )

            self.assertEqual(summary.scanned, 2)
            self.assertEqual(summary.found, 2)
            self.assertEqual(summary.downloaded, 2)
            self.assertEqual(api.list_kwargs["limit"], 2)
            self.assertFalse((root.parent / "evil").exists())

            unsafe = collect_reproducibles(
                root,
                api=FakeApi([SimpleNamespace(id="../evil", tags=[], gated=False)]),
                download=download,
                max_models=1,
            )
            self.assertEqual(unsafe.skipped, 1)
            self.assertEqual(unsafe.found, 0)

    def test_existing_file_is_not_overwritten_and_download_paths_are_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "huggingface.co" / "alice" / "model-a-abcdef1.json"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"keep")
            api = FakeApi(
                [SimpleNamespace(
                    id="alice/model-a",
                    tags=["heretic", "reproducible"],
                    gated=False,
                )],
                {"alice/model-a": [path_info()]},
            )
            download = MagicMock(return_value=b"new")

            summary = collect_reproducibles(
                root, api=api, download=download, max_models=1
            )
            self.assertEqual(summary.already_stored, 1)
            self.assertEqual(download.call_count, 0)
            self.assertEqual(target.read_bytes(), b"keep")

            cached = root / "cached.json"
            cached.write_bytes(b"cached manifest")
            target.unlink()
            summary = collect_reproducibles(
                root,
                api=api,
                download=MagicMock(return_value=str(cached)),
                max_models=1,
            )
            self.assertEqual(summary.downloaded, 1)
            self.assertEqual(target.read_bytes(), b"cached manifest")

    def test_private_listings_are_skipped_and_default_scan_has_no_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            private_api = FakeApi(
                [SimpleNamespace(
                    id="alice/private-model",
                    tags=["heretic", "reproducible"],
                    gated=False,
                    private=True,
                )],
                {"alice/private-model": [path_info()]},
            )
            download = MagicMock(return_value=b"manifest")
            summary = collect_reproducibles(
                root, api=private_api, download=download, max_models=1
            )
            self.assertEqual(summary.scanned, 1)
            self.assertEqual(summary.skipped, 1)
            self.assertEqual(summary.downloaded, 0)
            self.assertEqual(download.call_count, 0)

            public_api = FakeApi(
                [SimpleNamespace(
                    id="alice/model-a",
                    tags=["heretic", "reproducible"],
                    gated=False,
                    private=False,
                )],
                {"alice/model-a": [path_info()]},
            )
            summary = collect_reproducibles(
                root, api=public_api, download=download
            )
            self.assertEqual(summary.downloaded, 1)
            self.assertNotIn("limit", public_api.list_kwargs)

    def test_oversized_public_download_is_skipped_and_collection_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            api = FakeApi(
                [SimpleNamespace(id=f"alice/model-{suffix}") for suffix in ("a", "b")],
                {f"alice/model-{suffix}": [path_info()] for suffix in ("a", "b")},
            )
            with patch("iconoclast.heretic_reproduce.urlopen",
                       side_effect=[FakeResponse(b"x" * 11), FakeResponse(b"manifest")]) as opener:
                summary = collect_reproducibles(root, api=api, max_bytes=10)
            self.assertEqual(summary, CollectionSummary(scanned=2, found=2, downloaded=1, skipped=1))
            self.assertIn("/model-b/resolve/abcdef123456/", opener.call_args.args[0])
            self.assertFalse((root / "huggingface.co/alice/model-a-abcdef1.json").exists())
            self.assertEqual((root / "huggingface.co/alice/model-b-abcdef1.json").read_bytes(), b"manifest")
            self.assertEqual(list(root.rglob("*.tmp")), [])

    def test_atomic_archive_preserves_a_concurrent_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "recipe.json"
            link = os.link

            def concurrent_write(source, destination):
                destination.write_bytes(b"concurrent recipe")
                link(source, destination)

            with patch("iconoclast.heretic_reproduce.os.link", side_effect=concurrent_write):
                self.assertFalse(_atomic_write(target, b"our recipe"))
            self.assertEqual(target.read_bytes(), b"concurrent recipe")
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_public_collection_sanitizes_repository_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            api = FakeApi(
                [SimpleNamespace(
                    id="alice/model-a",
                    tags=["heretic", "reproducible"],
                    gated=False,
                )],
                {"alice/model-a": [path_info()]},
            )
            summary = collect_reproducibles(
                root,
                api=api,
                download=MagicMock(return_value=b"manifest"),
                max_models=1,
            )
            self.assertEqual(summary.downloaded, 1)
            self.assertTrue(
                (root / "huggingface.co" / "alice" / "model-a-abcdef1.json").is_file()
            )


class StockReproductionAPITests(unittest.TestCase):
    def test_stock_loader_and_collector_accept_path_keyword(self):
        from heretic import reproduce

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reproduce.json"
            path.write_text('{"version": "4"}', encoding="utf-8")
            self.assertEqual(reproduce.load_reproduction_information(path=str(path)), {"version": "4"})
            summary = CollectionSummary(scanned=2, found=2, downloaded=1, already_stored=1, skipped=0)
            with patch.object(reproduce, "_collect_reproducibles", return_value=summary) as collect:
                with patch.object(reproduce, "print"):
                    self.assertIsNone(reproduce.collect_reproducibles(path=folder))
                collect.assert_called_once_with(folder)

    def test_environment_honors_explicit_choice_and_keeps_input_intact(self):
        from heretic import reproduce

        requirements = {"transformers": "different"}
        document = {"environment": {
            "requirements": requirements,
            "heretic": {"version": "2.1.0", "metadata": {"type": "pypi"}},
            "pytorch_version": reproduce.torch.__version__,
        }}
        with (
            patch.object(reproduce, "get_requirements_dict", return_value={"transformers": "current"}),
            patch.object(reproduce.questionary, "select"),
            patch.object(reproduce, "print"),
        ):
            self.assertFalse(reproduce.check_environment(SimpleNamespace(ignore_mismatches=False), document))
            self.assertTrue(reproduce.check_environment(SimpleNamespace(ignore_mismatches=True), document))
        self.assertEqual(requirements, {"transformers": "different"})


if __name__ == "__main__":
    unittest.main()
