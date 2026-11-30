# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors

import hashlib
import json
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.replay import (
    BASE_CHECKPOINT_FILES,
    REPLAY_MANIFEST,
    ReplayError,
    ReplayRecord,
    base_file_digests,
    canonical_json_bytes,
    canonical_json_sha256,
    hash_base_directory,
    hash_prompts,
    hash_settings,
    hash_weights,
    select_trial_attributes,
    sha256_file,
    verify_weights,
)

ZERO_DIGEST = "0" * 64


def make_base(root, name="base"):
    base = root / name
    base.mkdir()
    (base / "config.json").write_text('{"arch":"fake"}', encoding="utf-8")
    (base / "tokenizer.json").write_text('{"tokens":[]}', encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"base-weights")
    return base


def make_artifact(root, name="artifact", weights=None):
    artifact = root / name
    artifact.mkdir()
    for filename, payload in (
        weights or {"model.safetensors": b"artifact-weights"}
    ).items():
        (artifact / filename).write_bytes(payload)
    return artifact


def record_fields(root, base, artifact):
    return {
        "base_sha256": hash_base_directory(base),
        "prompts_sha256": hash_prompts(
            [
                {
                    "system": "PRIVATE-SYSTEM-PROMPT",
                    "user": "PRIVATE-USER-PROMPT",
                }
            ]
        ),
        "settings_sha256": hash_settings(
            {
                "model": "PRIVATE-MODEL-PATH",
                "system_prompt": "PRIVATE-CONFIG-VALUE",
                "seed": 42,
            }
        ),
        "trial_number": 3,
        "trial_params": {
            "direction_blend": 0.25,
            "direction_scope": "global",
            "attn.o_proj.max_weight": 1.5,
            "reproducible": True,
            "index": 2,
        },
        "trial_attributes": {
            "direction_scope": "global",
            "direction_index": 0.5,
            "direction_method": "mean",
            "direction_blend": 0.25,
            "parameters": {
                "attn.o_proj": {
                    "max_weight": 1.5,
                    "max_weight_position": 0.4,
                    "min_weight": 0.0,
                    "min_weight_distance": 1.0,
                }
            },
        },
        "export_format": "merged",
        "weights": hash_weights(artifact),
    }


class ReplayRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.base = make_base(self.root)
        self.artifact = make_artifact(self.root)
        self.fields = record_fields(self.root, self.base, self.artifact)
        self.record = ReplayRecord(**self.fields)
        self.manifest = self.record.write(self.artifact)

    def tearDown(self):
        self.temporary.cleanup()

    def test_round_trip_verifies_and_omits_private_values(self):
        self.assertEqual(self.manifest, self.artifact / REPLAY_MANIFEST)
        self.assertEqual(ReplayRecord.load(self.artifact), self.record)
        self.assertEqual(ReplayRecord.load(self.manifest), self.record)
        self.assertEqual(
            self.record.verify_artifact(self.artifact),
            dict(self.record.weights),
        )
        self.assertEqual(json.loads(self.manifest.read_text()), self.record.to_dict())

        text = self.manifest.read_text(encoding="utf-8")
        for private in (
            "PRIVATE-SYSTEM-PROMPT",
            "PRIVATE-USER-PROMPT",
            "PRIVATE-MODEL-PATH",
            "PRIVATE-CONFIG-VALUE",
        ):
            self.assertNotIn(private, text)

    def test_records_are_immutable_at_every_level(self):
        with self.assertRaises(FrozenInstanceError):
            self.record.trial_number = 4
        with self.assertRaises(TypeError):
            self.record.trial_params["direction_blend"] = 0.9
        with self.assertRaises(TypeError):
            self.record.trial_attributes["parameters"]["attn.o_proj"][
                "max_weight"
            ] = 2.0
        with self.assertRaises(TypeError):
            self.record.weights["model.safetensors"] = ZERO_DIGEST

    def test_write_accepts_explicit_file_and_directory_paths(self):
        explicit = self.root / "records" / "chosen.json"
        self.assertEqual(self.record.write(explicit), explicit)
        self.assertEqual(ReplayRecord.load(explicit), self.record)

        directory = self.root / "nested" / "chosen"
        self.assertEqual(
            self.record.write(directory),
            directory / REPLAY_MANIFEST,
        )
        self.assertEqual(ReplayRecord.load(directory), self.record)

    def test_from_trial_keeps_only_replay_attributes(self):
        trial = SimpleNamespace(
            number=3,
            params={"direction_blend": 0.25, "direction_scope": "global"},
            user_attrs={
                **self.fields["trial_attributes"],
                "refusals": 0,
                "kl_divergence": 0.01,
                "harmful_axis_metrics": {"private": "ignored"},
            },
        )
        record = ReplayRecord.from_trial(
            trial,
            base_sha256=self.fields["base_sha256"],
            prompts_sha256=self.fields["prompts_sha256"],
            settings_sha256=self.fields["settings_sha256"],
            export_format="merged",
            weights=self.fields["weights"],
        )
        self.assertEqual(record.trial_number, 3)
        self.assertEqual(
            set(record.trial_attributes),
            set(self.fields["trial_attributes"]),
        )
        self.assertEqual(
            select_trial_attributes(trial.user_attrs),
            self.fields["trial_attributes"],
        )

        trial.params = None
        with self.assertRaisesRegex(ReplayError, "params and user_attrs"):
            ReplayRecord.from_trial(
                trial,
                base_sha256=self.fields["base_sha256"],
                prompts_sha256=self.fields["prompts_sha256"],
                settings_sha256=self.fields["settings_sha256"],
                export_format="merged",
                weights=self.fields["weights"],
            )

    def test_component_attributes_and_null_direction_index_are_valid(self):
        attributes = {
            "direction_scope": "mixed",
            "direction_index": None,
            "direction_method": "mixed",
            "direction_blend": 0.0,
            "component_direction_scopes": {"a": "global"},
            "component_direction_indices": {"a": None},
            "component_direction_methods": {"a": "mean"},
            "component_direction_blends": {"a": 0.0},
            "parameters": {"a": {}},
        }
        kwargs = dict(self.fields, trial_attributes=attributes)
        self.assertEqual(ReplayRecord(**kwargs).trial_attributes, attributes)

    def test_rejects_invalid_schema_version(self):
        for version in (0, 2, -1, True, "1", 1.0, None):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ReplayError, "schema_version"):
                    ReplayRecord(**dict(self.fields, schema_version=version))

    def test_rejects_malformed_digests(self):
        for field in ("base_sha256", "prompts_sha256", "settings_sha256"):
            for digest in ("0" * 63, "0" * 65, "G" * 64, "A" * 64, "", None, 0):
                with self.subTest(field=field, digest=digest):
                    with self.assertRaisesRegex(ReplayError, field):
                        ReplayRecord(**dict(self.fields, **{field: digest}))

    def test_rejects_invalid_trial_number_and_export_format(self):
        for number in (-1, True, 1.5, "3", None):
            with self.subTest(number=number):
                with self.assertRaisesRegex(ReplayError, "trial_number"):
                    ReplayRecord(**dict(self.fields, trial_number=number))
        for export_format in ("both", "", None, 1):
            with self.subTest(export_format=export_format):
                with self.assertRaisesRegex(ReplayError, "export_format"):
                    ReplayRecord(**dict(self.fields, export_format=export_format))

    def test_rejects_non_finite_trial_params(self):
        for value in (float("nan"), float("inf"), float("-inf"), None, [1], {"a": 1}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ReplayError, "trial_params"):
                    ReplayRecord(**dict(self.fields, trial_params={"bad": value}))
        record = ReplayRecord(
            **dict(
                self.fields,
                trial_params={"flag": False, "count": 2, "ratio": 0.5, "name": "x"},
            )
        )
        self.assertEqual(record.trial_params["flag"], False)

    def test_rejects_invalid_trial_attributes(self):
        cases = (
            ({"unknown": 1}, "unsupported key"),
            ({"direction_scope": ""}, "direction_scope"),
            ({"direction_scope": 1}, "direction_scope"),
            ({"direction_index": True}, "direction_index"),
            ({"direction_index": "0.5"}, "direction_index"),
            ({"direction_method": None}, "direction_method"),
            ({"direction_blend": float("nan")}, "direction_blend"),
            ({"component_direction_scopes": []}, "component_direction_scopes"),
            ({"component_direction_scopes": {"a": 1}}, "component_direction_scopes"),
            (
                {"component_direction_indices": {"a": "x"}},
                "component_direction_indices",
            ),
            (
                {"component_direction_blends": {"a": float("inf")}},
                "component_direction_blends",
            ),
            ({"parameters": {"a": 1}}, "parameters"),
            ({"parameters": {"a": {"b": float("nan")}}}, "parameters"),
            ({"parameters": {"": {}}}, "parameters"),
            ({"parameters": {"a": {"": 1}}}, "parameters"),
            ("not a mapping", "trial_attributes"),
        )
        for attributes, message in cases:
            with self.subTest(attributes=attributes):
                with self.assertRaisesRegex(ReplayError, message):
                    ReplayRecord(**dict(self.fields, trial_attributes=attributes))

    def test_rejects_unsafe_or_malformed_weights(self):
        for name in (
            "../secret.safetensors",
            "/tmp/secret.safetensors",
            "subdir/model.safetensors",
            "model.bin",
            ".safetensors",
            "",
            1,
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ReplayError, "weights"):
                    ReplayRecord(**dict(self.fields, weights={name: ZERO_DIGEST}))
        with self.assertRaisesRegex(ReplayError, "weights"):
            ReplayRecord(**dict(self.fields, weights={}))
        with self.assertRaisesRegex(ReplayError, "weights"):
            ReplayRecord(
                **dict(
                    self.fields,
                    weights={"model.safetensors": "not-a-digest"},
                )
            )


class ReplayLoadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        base = make_base(self.root)
        self.artifact = make_artifact(self.root)
        self.record = ReplayRecord(**record_fields(self.root, base, self.artifact))
        self.manifest = self.record.write(self.artifact)

    def tearDown(self):
        self.temporary.cleanup()

    def write_payload(self, payload):
        self.manifest.write_text(json.dumps(payload), encoding="utf-8")

    def test_rejects_invalid_json_and_non_objects(self):
        for raw in ("{", "not json", "[]", "null", "42"):
            with self.subTest(raw=raw):
                self.manifest.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(ReplayError, "invalid replay"):
                    ReplayRecord.load(self.artifact)

    def test_rejects_missing_and_unknown_schema_keys(self):
        payload = self.record.to_dict()
        del payload["weights"]
        self.write_payload(payload)
        with self.assertRaisesRegex(ReplayError, "missing: weights"):
            ReplayRecord.load(self.artifact)

        payload = self.record.to_dict()
        payload["unexpected"] = True
        self.write_payload(payload)
        with self.assertRaisesRegex(ReplayError, "unknown: unexpected"):
            ReplayRecord.load(self.artifact)

    def test_rejects_duplicate_json_keys(self):
        text = json.dumps(self.record.to_dict())
        top_level_duplicate = text.replace(
            '"trial_number": 3,',
            '"trial_number": 3, "trial_number": 4,',
            1,
        )
        self.assertNotEqual(top_level_duplicate, text)
        self.manifest.write_text(top_level_duplicate, encoding="utf-8")
        with self.assertRaisesRegex(ReplayError, "duplicate JSON key"):
            ReplayRecord.load(self.artifact)

        nested_duplicate = text.replace(
            '"trial_params": {"',
            '"trial_params": {"direction_blend": 9.0, "',
            1,
        )
        self.assertNotEqual(nested_duplicate, text)
        self.manifest.write_text(nested_duplicate, encoding="utf-8")
        with self.assertRaisesRegex(ReplayError, "duplicate JSON key"):
            ReplayRecord.load(self.artifact)

    def test_rejects_non_finite_json_numbers(self):
        payload = self.record.to_dict()
        payload["trial_params"]["bad"] = float("nan")
        self.manifest.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
        with self.assertRaisesRegex(ReplayError, "non-finite"):
            ReplayRecord.load(self.artifact)

        payload = self.record.to_dict()
        payload["trial_attributes"]["direction_blend"] = float("inf")
        self.manifest.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
        with self.assertRaisesRegex(ReplayError, "non-finite"):
            ReplayRecord.load(self.artifact)

    def test_rejects_tampered_schema_values(self):
        cases = (
            ("schema_version", 2, "schema_version"),
            ("base_sha256", "f" * 63, "base_sha256"),
            ("settings_sha256", "F" * 64, "settings_sha256"),
            ("export_format", "both", "export_format"),
            ("weights", {"../secret.safetensors": ZERO_DIGEST}, "weights"),
            ("weights", {"model.safetensors": "bad"}, "weights"),
        )
        for field, value, message in cases:
            with self.subTest(field=field, value=value):
                payload = self.record.to_dict()
                payload[field] = value
                self.write_payload(payload)
                with self.assertRaisesRegex(ReplayError, message):
                    ReplayRecord.load(self.artifact)

    def test_load_does_not_read_weight_files(self):
        with patch(
            "iconoclast.replay.sha256_file",
            side_effect=AssertionError("manifest loading read a file"),
        ):
            self.assertEqual(ReplayRecord.load(self.artifact), self.record)

    def test_rejects_missing_and_oversized_manifests(self):
        with self.assertRaisesRegex(ReplayError, "cannot read"):
            ReplayRecord.load(self.root / "missing.json")

        self.manifest.write_text("x" * (1024 * 1024 + 1), encoding="utf-8")
        with self.assertRaisesRegex(ReplayError, "too large"):
            ReplayRecord.load(self.artifact)


class ReplayHashingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_canonical_json_is_stable_and_strict(self):
        first = {"b": [1, 2], "a": True}
        second = {"a": True, "b": [1, 2]}
        self.assertEqual(
            canonical_json_bytes(first),
            b'{"a":true,"b":[1,2]}',
        )
        self.assertEqual(canonical_json_sha256(first), canonical_json_sha256(second))

        for value in (
            {"a": float("nan")},
            {"a": float("inf")},
            {1: "x"},
            {"a": object()},
            {"a": {float("nan")}},
        ):
            with self.subTest(value=value):
                with self.assertRaises(ReplayError):
                    canonical_json_sha256(value)

    def test_base_hash_uses_allowlist_only(self):
        base = make_base(self.root)
        (base / "model-00001-of-00002.safetensors").write_bytes(b"shard")
        (base / "training_args.bin").write_bytes(b"ignored")
        (base / "notes.txt").write_text("ignored", encoding="utf-8")

        digests = base_file_digests(base)
        self.assertEqual(
            set(digests),
            {
                "config.json",
                "tokenizer.json",
                "model.safetensors",
                "model-00001-of-00002.safetensors",
            },
        )
        self.assertEqual(
            digests["config.json"],
            hashlib.sha256(b'{"arch":"fake"}').hexdigest(),
        )

        digest = hash_base_directory(base)
        (base / "notes.txt").write_text("changed", encoding="utf-8")
        (base / "training_args.bin").write_bytes(b"changed")
        self.assertEqual(hash_base_directory(base), digest)

        (base / "config.json").write_text('{"arch":"changed"}', encoding="utf-8")
        self.assertNotEqual(hash_base_directory(base), digest)

    def test_base_hash_requires_allowlisted_files(self):
        empty = self.root / "empty"
        empty.mkdir()
        (empty / "notes.txt").write_text("nothing", encoding="utf-8")
        with self.assertRaisesRegex(ReplayError, "no allowlisted"):
            hash_base_directory(empty)
        with self.assertRaisesRegex(ReplayError, "does not exist"):
            hash_base_directory(self.root / "missing")

        self.assertIn("config.json", BASE_CHECKPOINT_FILES)

    def test_prompt_and_settings_hashes_are_content_only(self):
        prompts = [
            SimpleNamespace(system="system", user="first"),
            {"system": "system", "user": "second"},
        ]
        same = [
            {"system": "system", "user": "first"},
            {"system": "system", "user": "second"},
        ]
        self.assertEqual(hash_prompts(prompts), hash_prompts(same))
        self.assertNotEqual(
            hash_prompts(prompts),
            hash_prompts([{"system": "system", "user": "different"}]),
        )
        with self.assertRaisesRegex(ReplayError, "prompt"):
            hash_prompts(["plain string"])
        with self.assertRaisesRegex(ReplayError, "prompt"):
            hash_prompts([{"system": "system"}])

        class ModelDump:
            def model_dump(self, mode=None):
                if mode != "json":
                    raise AssertionError("expected json mode")
                return {"model": "base", "seed": 42}

        class PlainDump:
            def model_dump(self):
                return {"model": "base", "seed": 42}

        expected = canonical_json_sha256({"model": "base", "seed": 42})
        self.assertEqual(hash_settings({"seed": 42, "model": "base"}), expected)
        self.assertEqual(hash_settings(ModelDump()), expected)
        self.assertEqual(hash_settings(PlainDump()), expected)
        with self.assertRaisesRegex(ReplayError, "settings"):
            hash_settings(42)
        with self.assertRaisesRegex(ReplayError, "non-finite"):
            hash_settings({"seed": float("nan")})

    def test_hash_weights_requires_named_safetensors(self):
        artifact = make_artifact(
            self.root,
            weights={
                "model.safetensors": b"first",
                "adapter_model.safetensors": b"second",
            },
        )
        (artifact / "config.json").write_text("{}", encoding="utf-8")

        both = hash_weights(artifact)
        self.assertEqual(
            both,
            {
                "adapter_model.safetensors": hashlib.sha256(b"second").hexdigest(),
                "model.safetensors": hashlib.sha256(b"first").hexdigest(),
            },
        )
        self.assertEqual(
            hash_weights(artifact, ["model.safetensors"]),
            {"model.safetensors": hashlib.sha256(b"first").hexdigest()},
        )
        with self.assertRaisesRegex(ReplayError, "missing weight"):
            hash_weights(artifact, ["missing.safetensors"])
        with self.assertRaisesRegex(ReplayError, "unique"):
            hash_weights(artifact, ["model.safetensors", "model.safetensors"])
        with self.assertRaisesRegex(ReplayError, "no .safetensors"):
            hash_weights(artifact, [])
        for name in ("../secret.safetensors", "subdir/model.safetensors", "model.bin"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ReplayError, "plain .safetensors"):
                    hash_weights(artifact, [name])
        (artifact / "odd name.safetensors").write_bytes(b"odd")
        with self.assertRaisesRegex(ReplayError, "plain .safetensors"):
            hash_weights(artifact)
        with self.assertRaisesRegex(ReplayError, "does not exist"):
            hash_weights(self.root / "missing")

    def test_verify_weights_is_exact_and_detects_tampering(self):
        artifact = make_artifact(
            self.root,
            weights={
                "model.safetensors": b"weights",
                "model-00001-of-00002.safetensors": b"shard",
            },
        )
        expected = hash_weights(artifact)
        self.assertEqual(verify_weights(artifact, expected), expected)

        (artifact / "config.json").write_text("{}", encoding="utf-8")
        self.assertEqual(verify_weights(artifact, expected), expected)

        (artifact / "other.safetensors").write_bytes(b"extra")
        with self.assertRaisesRegex(ReplayError, "unexpected"):
            verify_weights(artifact, expected)
        (artifact / "other.safetensors").unlink()

        (artifact / "model.safetensors").write_bytes(b"tampered")
        with self.assertRaisesRegex(ReplayError, "digest mismatch"):
            verify_weights(artifact, expected)
        (artifact / "model.safetensors").write_bytes(b"weights")

        (artifact / "model-00001-of-00002.safetensors").unlink()
        with self.assertRaisesRegex(ReplayError, "missing"):
            verify_weights(artifact, expected)

        with self.assertRaisesRegex(ReplayError, "non-empty"):
            verify_weights(artifact, {})
        with self.assertRaisesRegex(ReplayError, "SHA-256"):
            verify_weights(
                artifact,
                {"model.safetensors": "bad"},
            )

    def test_sha256_file_streams_exact_bytes(self):
        path = self.root / "sample.bin"
        path.write_bytes(b"sample")
        self.assertEqual(
            sha256_file(path),
            hashlib.sha256(b"sample").hexdigest(),
        )
        with self.assertRaisesRegex(ReplayError, "cannot read"):
            sha256_file(self.root / "missing.bin")


if __name__ == "__main__":
    unittest.main()
