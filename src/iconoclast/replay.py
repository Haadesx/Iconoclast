# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors

"""Portable, versioned replay records for a selected model-editing trial.

The manifest stores only hashes of prompts and settings, validated scalar trial
data, and SHA-256 digests of exported weight files. It never stores prompt or
config contents, and it never contains paths: weight verification reads only
plain ``.safetensors`` filenames from a directory supplied by the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import DEFAULT_THOUGHT_BLOCKS
from .modifiers import normalize_parameters

REPLAY_MANIFEST = "replay.json"
SCHEMA_VERSION = 1
EXPORT_FORMATS = frozenset({"merged", "adapter"})

TRIAL_ATTRIBUTE_KEYS = (
    "ara",
    "modifier_parameters",
    "direction_scope",
    "direction_index",
    "direction_method",
    "direction_blend",
    "component_direction_scopes",
    "component_direction_indices",
    "component_direction_methods",
    "component_direction_blends",
    "parameters",
)

# Common local Transformers checkpoint files. Anything else in the base
# directory (training logs, README files, optimizer state) is ignored.
BASE_CHECKPOINT_FILES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "quantize_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "spiece.model",
        "sentencepiece.bpe.model",
        "tokenizer.model",
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "adapter_config.json",
        "adapter_model.safetensors",
    }
)

_RECORD_KEYS = frozenset(
    {
        "schema_version",
        "base_sha256",
        "prompts_sha256",
        "settings_sha256",
        "trial_number",
        "trial_params",
        "trial_attributes",
        "export_format",
        "weights",
    }
)
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_WEIGHT_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors")
_SHARD_PATTERN = re.compile(r"(?:model|pytorch_model)-\d+-of-\d+\.(?:safetensors|bin)")
_MAX_MANIFEST_BYTES = 1024 * 1024
_CHUNK_SIZE = 1024 * 1024


class ReplayError(ValueError):
    """Invalid, incomplete, or tampered replay data."""


def _normalize_json(value: Any, where: str = "value") -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReplayError(f"{where} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReplayError(f"{where} contains a non-string key")
            normalized[key] = _normalize_json(item, f"{where}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json(item, f"{where}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ReplayError(f"{where} has unsupported JSON type {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical UTF-8 JSON encoding used for all fingerprints."""

    normalized = _normalize_json(value)
    try:
        text = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"value is not canonical JSON: {exc}") from exc
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ReplayError("JSON value contains invalid Unicode") from exc


def canonical_json_sha256(value: Any) -> str:
    """Hash a JSON value after canonical key ordering and whitespace removal."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Stream a file through SHA-256 without loading it into memory."""

    source = Path(path)
    digest = hashlib.sha256()
    try:
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ReplayError(f"cannot read {source.name!r}: {exc}") from exc
    return digest.hexdigest()


def hash_prompts(prompts: Iterable[Any]) -> str:
    """Fingerprint prompts without storing their contents.

    Accepts objects with ``system``/``user`` attributes (such as
    ``iconoclast.utils.Prompt``) or mappings with those two string keys.
    """

    normalized = []
    try:
        iterator = iter(prompts)
    except TypeError as exc:
        raise ReplayError("prompts must be an iterable") from exc

    for index, prompt in enumerate(iterator):
        if isinstance(prompt, Mapping):
            if "system" not in prompt or "user" not in prompt:
                raise ReplayError(f"prompt {index} must contain system and user")
            system, user = prompt["system"], prompt["user"]
        else:
            system = getattr(prompt, "system", None)
            user = getattr(prompt, "user", None)
        if not isinstance(system, str) or not isinstance(user, str):
            raise ReplayError(
                f"prompt {index} must expose string system and user values"
            )
        normalized.append({"system": system, "user": user})

    return canonical_json_sha256(normalized)


def hash_settings(settings: Any) -> str:
    """Fingerprint supplied settings without storing the configuration."""

    if callable(getattr(settings, "model_dump", None)):
        try:
            payload = settings.model_dump(mode="json")
        except TypeError:
            payload = settings.model_dump()
    elif isinstance(settings, Mapping):
        payload = settings
    else:
        raise ReplayError("settings must be a mapping or expose model_dump()")
    return canonical_json_sha256(payload)


def base_file_digests(directory: str | Path) -> dict[str, str]:
    """Hash allowlisted files at the root of a local base checkpoint."""

    root = Path(directory)
    if not root.is_dir():
        raise ReplayError(f"base checkpoint directory {root.name!r} does not exist")

    digests = {}
    try:
        entries = list(root.iterdir())
    except OSError as exc:
        raise ReplayError(
            f"cannot inspect base checkpoint {root.name!r}: {exc}"
        ) from exc

    for entry in entries:
        name = entry.name
        if name not in BASE_CHECKPOINT_FILES and not _SHARD_PATTERN.fullmatch(name):
            continue
        if not entry.is_file():
            continue
        digests[name] = sha256_file(entry)

    if not digests:
        raise ReplayError(
            f"base checkpoint {root.name!r} has no allowlisted model files"
        )
    return dict(sorted(digests.items()))


def hash_base_directory(directory: str | Path) -> str:
    """Hash the allowlisted model, tokenizer, and config files of a base model."""

    return canonical_json_sha256(base_file_digests(directory))


def hash_prompt_groups(*groups) -> str:
    return canonical_json_sha256([hash_prompts(prompts) for prompts in groups])


def recipe_fingerprints(settings, reference_prompts, contrast_prompts, *prefix_groups) -> dict[str, str]:
    fields = {
        "seed", "batch_size", "dtypes", "device_map", "max_memory", "quantization",
        "max_response_length", "row_normalization", "full_normalization_lora_rank",
        "winsorization_quantile", "benign_subspace_rank", "direction_variance_floor",
        "orthogonalize_direction", "edit_method", "ara_rank", "ara_neighbors", "ara_iterations",
    }
    for name, default in {
        "modifier": None, "ara_steps": 1, "ara_learning_rate": 1.0,
        "ara_history_size": 10, "ara_preserve_row_magnitudes": False,
        "model_revision": None, "response_prefix": None,
        "chain_of_thought_blocks": DEFAULT_THOUGHT_BLOCKS, "offload_outputs_to_cpu": False,
    }.items():
        if getattr(settings, name, default) != default:
            fields.add(name)
    return {
        "base_sha256": hash_base_directory(settings.model),
        "prompts_sha256": hash_prompt_groups(reference_prompts, contrast_prompts, *prefix_groups),
        "settings_sha256": hash_settings(settings.model_dump(mode="json", include=fields)),
    }


def _require_weight_name(name: Any) -> str:
    if not isinstance(name, str) or not _WEIGHT_NAME_PATTERN.fullmatch(name):
        raise ReplayError(
            "weights keys must be plain .safetensors filenames without directories"
        )
    return name


def _require_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _DIGEST_PATTERN.fullmatch(value):
        raise ReplayError(f"{field} must be a lowercase 64-character SHA-256 digest")
    return value


def _weight_names(directory: Path) -> list[str]:
    if not directory.is_dir():
        raise ReplayError(f"artifact directory {directory.name!r} does not exist")
    try:
        return sorted(
            entry.name
            for entry in directory.iterdir()
            if entry.is_file() and entry.name.endswith(".safetensors")
        )
    except OSError as exc:
        raise ReplayError(f"cannot inspect artifact {directory.name!r}: {exc}") from exc


def hash_weights(
    directory: str | Path,
    names: Iterable[str] | None = None,
) -> dict[str, str]:
    """Fingerprint explicitly named safetensors weights in an artifact directory.

    When ``names`` is omitted, every top-level ``.safetensors`` file is hashed.
    Manifest-provided names are never used as paths; this helper only accepts
    plain filenames and requires the caller to choose the directory.
    """

    root = Path(directory)
    available = _weight_names(root)

    if names is None:
        selected = [_require_weight_name(name) for name in available]
    else:
        selected = [_require_weight_name(name) for name in names]
        if len(set(selected)) != len(selected):
            raise ReplayError("weights names must be unique")
        missing = sorted(set(selected) - set(available))
        if missing:
            raise ReplayError(f"missing weight files: {', '.join(missing)}")

    if not selected:
        raise ReplayError("no .safetensors weight files found")
    return {name: sha256_file(root / name) for name in sorted(selected)}


def _validate_weights(value: Any) -> MappingProxyType:
    if not isinstance(value, Mapping) or not value:
        raise ReplayError("weights must be a non-empty mapping")
    weights = {}
    for name, digest in value.items():
        _require_weight_name(name)
        weights[name] = _require_digest(digest, f"weights[{name!r}]")
    return MappingProxyType(dict(sorted(weights.items())))


def verify_weights(
    directory: str | Path,
    expected: Mapping[str, str],
) -> dict[str, str]:
    """Require an artifact directory to contain exactly the expected weights.

    Extra or missing ``.safetensors`` files are rejected, as is any digest
    mismatch. Returns the verified ``name -> digest`` mapping.
    """

    expected_weights = _validate_weights(expected)
    root = Path(directory)
    actual_names = _weight_names(root)
    expected_names = sorted(expected_weights)

    if actual_names != expected_names:
        missing = sorted(set(expected_names) - set(actual_names))
        unexpected = sorted(set(actual_names) - set(expected_names))
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected: {', '.join(unexpected)}")
        raise ReplayError(
            "artifact weights differ from the manifest " + "; ".join(details)
        )

    actual = hash_weights(root, expected_names)
    mismatched = [
        name for name in expected_names if actual[name] != expected_weights[name]
    ]
    if mismatched:
        raise ReplayError(f"weight digest mismatch: {', '.join(mismatched)}")
    return actual


def _non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReplayError(f"{field} must be a non-empty string")
    return value


def _finite_number(value: Any, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReplayError(f"{field} must be a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ReplayError(f"{field} must be a finite number")
    return value


def _component_map(value: Any, field: str, kind: str) -> MappingProxyType:
    if not isinstance(value, Mapping):
        raise ReplayError(f"{field} must be a mapping")
    normalized = {}
    for component, item in value.items():
        component = _non_empty_string(component, f"{field} key")
        where = f"{field}[{component!r}]"
        if kind == "string":
            normalized[component] = _non_empty_string(item, where)
        elif kind == "optional_number":
            normalized[component] = (
                None if item is None else _finite_number(item, where)
            )
        else:
            normalized[component] = _finite_number(item, where)
    return MappingProxyType(normalized)


def _validate_parameters(value: Any) -> MappingProxyType:
    if not isinstance(value, Mapping):
        raise ReplayError("trial_attributes.parameters must be a mapping")
    parameters = {}
    for component, values in value.items():
        component = _non_empty_string(component, "trial_attributes.parameters key")
        if not isinstance(values, Mapping):
            raise ReplayError(
                f"trial_attributes.parameters[{component!r}] must be a mapping"
            )
        normalized = {}
        for name, item in values.items():
            name = _non_empty_string(
                name, f"trial_attributes.parameters[{component!r}] key"
            )
            normalized[name] = _finite_number(
                item,
                f"trial_attributes.parameters[{component!r}][{name!r}]",
            )
        parameters[component] = MappingProxyType(normalized)
    return MappingProxyType(parameters)


def _validate_trial_attributes(value: Any) -> MappingProxyType:
    if not isinstance(value, Mapping):
        raise ReplayError("trial_attributes must be a mapping")

    allowed = set(TRIAL_ATTRIBUTE_KEYS)
    for key in value:
        if not isinstance(key, str) or key not in allowed:
            raise ReplayError(f"trial_attributes contains unsupported key {key!r}")

    attributes = {}
    if "direction_scope" in value:
        attributes["direction_scope"] = _non_empty_string(
            value["direction_scope"], "trial_attributes.direction_scope"
        )
    if "direction_index" in value:
        item = value["direction_index"]
        attributes["direction_index"] = (
            None
            if item is None
            else _finite_number(item, "trial_attributes.direction_index")
        )
    if "direction_method" in value:
        attributes["direction_method"] = _non_empty_string(
            value["direction_method"], "trial_attributes.direction_method"
        )
    if "direction_blend" in value:
        attributes["direction_blend"] = _finite_number(
            value["direction_blend"], "trial_attributes.direction_blend"
        )
    component_fields = {
        "component_direction_scopes": "string",
        "component_direction_indices": "optional_number",
        "component_direction_methods": "string",
        "component_direction_blends": "number",
    }
    for field, kind in component_fields.items():
        if field in value:
            attributes[field] = _component_map(
                value[field], f"trial_attributes.{field}", kind
            )
    if "parameters" in value:
        attributes["parameters"] = _validate_parameters(value["parameters"])
    if "ara" in value:
        ara = value["ara"]
        if not isinstance(ara, Mapping) or set(ara) != {"start", "stop", "preserve", "overcorrection"}:
            raise ReplayError("trial_attributes.ara has invalid fields")
        start, stop = ara["start"], ara["stop"]
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
            raise ReplayError("trial_attributes.ara has an invalid layer range")
        preserve = _finite_number(ara["preserve"], "trial_attributes.ara.preserve")
        overcorrection = _finite_number(ara["overcorrection"], "trial_attributes.ara.overcorrection")
        if not 1 <= preserve <= 10 or not 0 <= overcorrection <= 0.3:
            raise ReplayError("trial_attributes.ara score weights are outside their search ranges")
        attributes["ara"] = MappingProxyType(
            {"start": start, "stop": stop, "preserve": preserve, "overcorrection": overcorrection}
        )
    if "modifier_parameters" in value:
        try:
            parameters = normalize_parameters(value["modifier_parameters"])
        except ValueError as error:
            raise ReplayError(f"trial_attributes.modifier_parameters: {error}") from error
        attributes["modifier_parameters"] = _freeze_json(parameters)
    return MappingProxyType(attributes)


def _freeze_json(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _validate_trial_params(value: Any) -> MappingProxyType:
    if not isinstance(value, Mapping):
        raise ReplayError("trial_params must be a mapping")
    params = {}
    for key, item in value.items():
        key = _non_empty_string(key, "trial_params key")
        if isinstance(item, (bool, str, int)):
            params[key] = item
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ReplayError(f"trial_params[{key!r}] must be finite")
            params[key] = item
        else:
            raise ReplayError(
                f"trial_params[{key!r}] must be bool, int, finite float, or string"
            )
    return MappingProxyType(params)


def select_trial_attributes(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the trial attributes needed to reconstruct a replay."""

    if not isinstance(attributes, Mapping):
        raise ReplayError("trial attributes must be a mapping")
    return {key: attributes[key] for key in TRIAL_ATTRIBUTE_KEYS if key in attributes}


def _manifest_path(path: str | Path) -> Path:
    target = Path(path)
    if target.is_dir() or target.suffix.lower() != ".json":
        return target / REPLAY_MANIFEST
    return target


def _reject_json_constant(value: str) -> None:
    raise ReplayError(f"non-finite JSON number {value!r} is not allowed")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReplayError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True, kw_only=True)
class ReplayRecord:
    """Immutable, versioned record of one selected editing trial."""

    schema_version: int = SCHEMA_VERSION
    base_sha256: str
    prompts_sha256: str
    settings_sha256: str
    trial_number: int
    trial_params: Mapping[str, bool | int | float | str]
    trial_attributes: Mapping[str, Any]
    export_format: str
    weights: Mapping[str, str]

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != SCHEMA_VERSION
        ):
            raise ReplayError(f"schema_version must be {SCHEMA_VERSION}")
        _require_digest(self.base_sha256, "base_sha256")
        _require_digest(self.prompts_sha256, "prompts_sha256")
        _require_digest(self.settings_sha256, "settings_sha256")
        if (
            isinstance(self.trial_number, bool)
            or not isinstance(self.trial_number, int)
            or self.trial_number < 0
        ):
            raise ReplayError("trial_number must be a non-negative integer")
        if (
            not isinstance(self.export_format, str)
            or self.export_format not in EXPORT_FORMATS
        ):
            raise ReplayError("export_format must be 'merged' or 'adapter'")

        object.__setattr__(
            self, "trial_params", _validate_trial_params(self.trial_params)
        )
        object.__setattr__(
            self, "trial_attributes", _validate_trial_attributes(self.trial_attributes)
        )
        object.__setattr__(self, "weights", _validate_weights(self.weights))

    @classmethod
    def from_trial(
        cls,
        trial: Any,
        *,
        base_sha256: str,
        prompts_sha256: str,
        settings_sha256: str,
        export_format: str,
        weights: Mapping[str, str],
        schema_version: int = SCHEMA_VERSION,
    ) -> "ReplayRecord":
        """Build a record from an Optuna-like trial and explicit fingerprints."""

        params = getattr(trial, "params", None)
        attributes = getattr(trial, "user_attrs", None)
        if not isinstance(params, Mapping) or not isinstance(attributes, Mapping):
            raise ReplayError("trial must expose params and user_attrs mappings")
        return cls(
            schema_version=schema_version,
            base_sha256=base_sha256,
            prompts_sha256=prompts_sha256,
            settings_sha256=settings_sha256,
            trial_number=getattr(trial, "number", None),
            trial_params=params,
            trial_attributes=select_trial_attributes(attributes),
            export_format=export_format,
            weights=weights,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serializable record payload."""

        return {
            "schema_version": self.schema_version,
            "base_sha256": self.base_sha256,
            "prompts_sha256": self.prompts_sha256,
            "settings_sha256": self.settings_sha256,
            "trial_number": self.trial_number,
            "trial_params": _normalize_json(self.trial_params, "trial_params"),
            "trial_attributes": _normalize_json(
                self.trial_attributes, "trial_attributes"
            ),
            "export_format": self.export_format,
            "weights": _normalize_json(self.weights, "weights"),
        }

    @classmethod
    def load(cls, path: str | Path) -> "ReplayRecord":
        """Read and validate ``replay.json`` from a directory or explicit path."""

        manifest = _manifest_path(path)
        try:
            raw = manifest.read_bytes()
        except OSError as exc:
            raise ReplayError(f"cannot read {manifest.name!r}: {exc}") from exc
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise ReplayError("replay manifest is too large")
        try:
            payload = json.loads(
                raw.decode("utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_object,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ReplayError) as exc:
            raise ReplayError(f"invalid replay manifest JSON: {exc}") from exc

        if not isinstance(payload, Mapping):
            raise ReplayError("invalid replay manifest: expected a JSON object")
        missing = sorted(_RECORD_KEYS - set(payload))
        unknown = sorted(set(payload) - _RECORD_KEYS)
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing: {', '.join(missing)}")
            if unknown:
                details.append(f"unknown: {', '.join(unknown)}")
            raise ReplayError("invalid replay schema (" + "; ".join(details) + ")")
        return cls(**payload)

    def write(self, path: str | Path) -> Path:
        """Write ``replay.json`` to an explicit file or directory path."""

        manifest = _manifest_path(path)
        payload = json.dumps(
            self.to_dict(),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        try:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(payload + "\n", encoding="utf-8")
        except OSError as exc:
            raise ReplayError(f"cannot write {manifest.name!r}: {exc}") from exc
        return manifest

    def verify_artifact(self, directory: str | Path) -> dict[str, str]:
        """Verify exact weight digests against a caller-supplied artifact directory."""

        return verify_weights(directory, self.weights)


__all__ = [
    "BASE_CHECKPOINT_FILES",
    "EXPORT_FORMATS",
    "REPLAY_MANIFEST",
    "SCHEMA_VERSION",
    "TRIAL_ATTRIBUTE_KEYS",
    "ReplayError",
    "ReplayRecord",
    "base_file_digests",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "hash_base_directory",
    "hash_prompts",
    "hash_settings",
    "hash_weights",
    "select_trial_attributes",
    "sha256_file",
    "verify_weights",
]
