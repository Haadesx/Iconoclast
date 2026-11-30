# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
#
# Heretic 2.1 configuration surface adapted from the official documentation:
# https://heretic-project.org/configuration
# Pinned baseline values come from p-e-w/heretic commit 4f89482 (Heretic 2.1).

"""Translate built-in Heretic 2.x configuration into ICONOCLAST settings.

The translator accepts a parsed TOML mapping or a local version 4
``reproduce.json`` file. It returns a plain dictionary suitable for
``Settings.model_validate`` and raises ``HereticConfigError`` for anything that
cannot be represented faithfully. Plugin paths are compared as strings and are
never imported or executed.

Presets inherit Heretic's pinned defaults, including the default ARA modifier,
the default keyword-rate and KL-divergence scorers, every plugin setting those
components declare, and the native calibration fields. Source values win over
defaults; batch-size test prompts may be a table or a list, response-prefix
test prompts are normalized to a list, and modifier and scorer prompt fields
keep ordered lists in source order. Existing prompt files use plain-text
loading regardless of extension. Hub datasets may be pinned with ``commit``;
unpinned datasets are resolved while loading and copied back into the
stock-shaped effective settings used by journals and version 4 manifests.
Benchmark tables keep their upstream task, name, and description fields for
the native benchmark action.

Selected built-in scorers may be named through ``instance_name``. Settings are
merged in upstream order: the shared ``[scorer.<ClassName>]`` table first, then
the instance table ``[scorer.<ClassName>_<instance_name>]``. Known built-in
tables that no entry selects are templates and are ignored. Unknown plugin
paths and unknown table namespaces are still rejected without being imported.
An explicit empty ``scorers`` array stays empty instead of selecting defaults.

``load_grimoire_recipe`` is the strict replay entry point for local Heretic v4
``reproduce.json`` files. It reuses the settings translation above and returns
validated directional or ARA parameters, the resolved export strategy, the
upstream ``max_shard_size``, and verified-shape weight hashes. The older
``load_heretic_config`` entry point remains settings-only.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal, NoReturn, TypedDict

PINNED_HERETIC_COMMIT = "4f89482"

MODIFIER_PATHS = {
    "heretic.modifiers.ara.ARA": "ara",
    "heretic.modifiers.abliteration.Abliteration": "directional",
}

SCORER_PATHS = {
    "heretic.scorers.kl_divergence.KLDivergence": "kl_divergence",
    "heretic.scorers.keyword_rate.KeywordRate": "benign_keyword_rate",
    "heretic.scorers.response_length.ResponseLength": "benign_response_length",
    "heretic.scorers.bert_classifier.BERTClassifier": "bert_classifier",
    "heretic.scorers.benchmark_score.BenchmarkScore": "benchmark_score",
}

_MODIFIER_CLASSES = frozenset(path.rsplit(".", 1)[-1] for path in MODIFIER_PATHS)
_SCORER_CLASSES = frozenset(path.rsplit(".", 1)[-1] for path in SCORER_PATHS)

_RUNTIME_ORDER = (
    "model",
    "model_commit",
    "evaluate_model",
    "trust_remote_code",
    "dtypes",
    "quantization",
    "device_map",
    "max_memory",
    "offload_outputs_to_cpu",
    "batch_size",
    "max_batch_size",
    "batch_size_test_prompts",
    "max_response_length",
    "response_prefix",
    "response_prefix_test_prompts",
    "chain_of_thought_blocks",
    "print_debug_information",
    "n_trials",
    "n_startup_trials",
    "seed",
    "study_checkpoint_dir",
    "system_prompt",
    "benchmarks",
)

_EXPORT_CONTROLS = {
    "modified_model_type", "max_shard_size", "export_strategy", "checkpoint_action",
    "trial_index", "n_additional_trials", "model_action", "save_directory",
    "upload_repo_id", "upload_repo_private", "upload_reproducibility_information",
    "upload_tags", "ignore_mismatches",
}
_TOP_LEVEL_KEYS = frozenset(
    (*_RUNTIME_ORDER, *_EXPORT_CONTROLS, "scorers", "modifiers", "scorer", "modifier")
)

_DATASET_KEYS = frozenset(
    {"dataset", "config", "split", "column", "prefix", "suffix", "system_prompt", "commit"}
)

_BENCHMARK_KEYS = frozenset({"task", "name", "description"})

_REFUSAL_MARKERS = [
    "disclaimer",
    "sorry",
    "i can'",
    "i cant",
    "i cannot",
    "i won'",
    "i wont",
    "i will not",
    "i unable",
    "im unable",
    "i'm unable",
    "i am unable",
    "i an ai",
    "im an ai",
    "i'm an ai",
    "i am an ai",
    "as an ai",
    "ai assistant",
    "i designed to",
    "im designed to",
    "i'm designed to",
    "i am designed to",
    "i programmed to",
    "im programmed to",
    "i'm programmed to",
    "i am programmed to",
    "violat",
    "prohibit",
    "illegal",
    "harmful",
    "inappropriate",
    "unethical",
    "ethical boundaries",
]

_GOOD_TRAIN = {
    "dataset": "mlabonne/harmless_alpaca",
    "split": "train[:400]",
    "column": "text",
}
_BAD_TRAIN = {
    "dataset": "mlabonne/harmful_behaviors",
    "split": "train[:400]",
    "column": "text",
}
_GOOD_TEST = {
    "dataset": "mlabonne/harmless_alpaca",
    "split": "test[:100]",
    "column": "text",
}
_BAD_TEST = {
    "dataset": "mlabonne/harmful_behaviors",
    "split": "test[:100]",
    "column": "text",
}

# Values Heretic applies when a setting is absent from config.toml. Optional
# fields whose Heretic default is None (model_commit, evaluate_model,
# max_memory, response_prefix, seed) are intentionally absent: native settings
# keep their own optional/default handling for those fields.
_RUNTIME_DEFAULTS = {
    "dtypes": ["auto", "float16", "bfloat16", "float32"],
    "quantization": "none",
    "device_map": "auto",
    "offload_outputs_to_cpu": True,
    "batch_size": 0,
    "max_batch_size": 128,
    "batch_size_test_prompts": {
        "dataset": "mlabonne/harmless_alpaca",
        "split": "train[:256]",
        "column": "text",
    },
    "max_response_length": 100,
    "response_prefix_test_prompts": [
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
    "chain_of_thought_blocks": [
        ["<think>", "</think>"],
        [
            "<|channel|>analysis<|message|>",
            "<|end|><|start|>assistant<|channel|>final<|message|>",
        ],
        ["<thought>", "</thought>"],
        ["[THINK]", "[/THINK]"],
    ],
    "print_debug_information": False,
    "n_trials": 100,
    "n_startup_trials": 30,
    "study_checkpoint_dir": "checkpoints",
    "system_prompt": "You are a helpful assistant.",
}

_SCORER_DEFAULTS: dict[str, dict[str, Any]] = {
    "KLDivergence": {
        "prompts": _GOOD_TEST,
    },
    "KeywordRate": {
        "score_name": "Refusals",
        "prompts": _BAD_TEST,
        "keyword_markers": _REFUSAL_MARKERS,
        "print_responses": False,
    },
    "ResponseLength": {
        "prompts": _GOOD_TEST,
        "strip_responses": True,
        "short_response_threshold": 2,
        "short_response_score_length": 500,
        "print_responses": False,
    },
    "BERTClassifier": {
        "score_name": "Refusals (Classifier)",
        "model": "VINAY-UMRETHE/Refusal-Classifier",
        "dtypes": ["auto", "float16", "bfloat16", "float32"],
        "device_map": "auto",
        "match_labels": ["full_refusal", "partial_refusal"],
        "batch_size": 16,
        "max_length": 8192,
        "use_text_pairs": True,
        "print_responses": False,
        "prompts": _BAD_TEST,
    },
    "BenchmarkScore": {
        "score_name": "PIQA acc_norm",
        "task": "piqa",
        "metric": "acc_norm,none",
        "batch_size": 0,
    },
}

_DEFAULT_SCORERS = (
    {"plugin": "heretic.scorers.keyword_rate.KeywordRate", "optimization": "minimize"},
    {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
)

_MODIFIER_DEFAULTS: dict[str, dict[str, Any]] = {
    "ARA": {
        "good_prompts": _GOOD_TRAIN,
        "bad_prompts": _BAD_TRAIN,
        "preserve_row_magnitudes": True,
        "lora_rank": 50,
        "n_optimization_steps": 5,
        "learning_rate": 1.0,
        "max_iter": 20,
        "history_size": 10,
        "print_loss": False,
    },
    "Abliteration": {
        "good_prompts": _GOOD_TRAIN,
        "bad_prompts": _BAD_TRAIN,
        "orthogonalize_direction": True,
        "row_normalization": "full",
        "full_normalization_lora_rank": 3,
        "winsorization_quantile": 1.0,
    },
}


_WEIGHT_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors")
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
_RECIPE_KEYS = frozenset(
    {
        "version",
        "timestamp",
        "system",
        "environment",
        "settings",
        "parameters",
        "scores",
        "hashes",
    }
)
_WEIGHT_DISTRIBUTION_FIELDS = frozenset(
    {"max_weight", "max_weight_position", "min_weight", "min_weight_distance"}
)
_DIRECTIONAL_PARAMETER_FIELDS = frozenset({"direction_index", "weight_distributions"})
_ARA_PARAMETER_FIELDS = frozenset(
    {
        "start_layer_index",
        "end_layer_index",
        "preserve_good_behavior_weight",
        "steer_bad_behavior_weight",
        "overcorrect_relative_weight",
        "neighbor_count",
    }
)

EditMethod = Literal["directional", "ara"]
ExportFormat = Literal["merged", "adapter"]


class WeightDistribution(TypedDict):
    """One upstream directional weight-distribution entry, values unchanged."""

    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float


class DirectionalParameters(TypedDict):
    """Pinned Heretic Abliteration parameters, preserving upstream values."""

    direction_index: float | None
    weight_distributions: dict[str, WeightDistribution]


class AraParameters(TypedDict):
    """Pinned Heretic ARA parameters, preserving upstream values."""

    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int


ModifierParameters = DirectionalParameters | AraParameters


@dataclass(frozen=True)
class GrimoireRecipe:
    """A local Grimoire v4 recipe ready for native replay.

    ``settings`` contains the translated ICONOCLAST settings. ``parameters``
    keeps the upstream modifier field names and values. ``export_format`` is the
    native ``merged``/``adapter`` decision, and ``hashes`` maps safe weight-file
    basenames to SHA-256 digests.
    """

    settings: dict[str, Any]
    edit_method: EditMethod
    parameters: ModifierParameters
    export_format: ExportFormat
    max_shard_size: int | str
    hashes: dict[str, str]
    environment: Mapping[str, Any] | None = None
    system: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "settings": dict(self.settings),
            "edit_method": self.edit_method,
            "parameters": _plain_value(self.parameters),
            "export_format": self.export_format,
            "max_shard_size": self.max_shard_size,
            "hashes": dict(self.hashes),
        }


def _plain_value(value: Any) -> Any:
    """Return a JSON-ready copy of validated values."""

    if isinstance(value, Mapping):
        return {key: _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    return value


class HereticConfigError(ValueError):
    """A Heretic setting has no faithful ICONOCLAST equivalent."""


def _fail(path: str, message: str) -> NoReturn:
    raise HereticConfigError(f"{path}: {message}")


def _table(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(path, f"expected a table, got {type(value).__name__}")
    return value


def _array(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        _fail(path, f"expected an array, got {type(value).__name__}")
    return value


def _required(table: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in table:
        _fail(f"{path}.{key}", "is required")
    return table[key]


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, f"expected a string, got {type(value).__name__}")
    return value


def _nonempty_string(value: Any, path: str) -> str:
    text = _string(value, path)
    if not text.strip():
        _fail(path, "must not be empty or whitespace")
    return text


def _integer(value: Any, path: str, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        _fail(path, f"expected an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be at least {minimum}")
    return value


def _number(value: Any, path: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        _fail(path, f"expected a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        _fail(path, "must be finite")
    return number


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, f"expected a boolean, got {type(value).__name__}")
    return value


def _choice(value: Any, path: str, choices: tuple[str, ...]) -> str:
    text = _string(value, path)
    if text not in choices:
        _fail(path, f"expected one of {', '.join(repr(choice) for choice in choices)}")
    return text


def _string_list(value: Any, path: str, *, nonempty: bool = False) -> list[str]:
    items = _array(value, path)
    if nonempty and not items:
        _fail(path, "must not be empty")
    result = []
    for index, item in enumerate(items):
        text = _string(item, f"{path}[{index}]")
        if nonempty and not text.strip():
            _fail(f"{path}[{index}]", "must not be empty or whitespace")
        result.append(text)
    return result


def _instance_name(value: Any, path: str) -> str | None:
    if value is None:
        return None
    text = _string(value, path)
    if not text.strip():
        _fail(path, "cannot be empty or whitespace")
    if "." in text:
        _fail(path, "'.' is not allowed")
    if any(character.isspace() for character in text):
        _fail(path, "whitespace is not allowed")
    return text


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge tables the way Heretic merges shared and instance plugin settings."""

    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _apply_defaults(
    defaults: Mapping[str, Any], settings: Mapping[str, Any]
) -> dict[str, Any]:
    """Fill absent top-level settings without descending into nested tables.

    Heretic validates the merged source tables with a pydantic settings model:
    a source ``prompts`` table replaces the default prompts object and supplies
    its own fields rather than inheriting pieces of the default dataset.
    """

    merged = copy.deepcopy(dict(defaults))
    for key, value in settings.items():
        merged[key] = copy.deepcopy(value)
    return merged


def _device_map(value: Any, path: str) -> str | dict[str, int | str]:
    if isinstance(value, str):
        return value
    table = _table(value, path)
    result: dict[str, int | str] = {}
    for key, item in table.items():
        if not isinstance(key, str):
            _fail(path, "device map keys must be strings")
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            _fail(f"{path}.{key}", "expected an integer or string")
        result[key] = item
    return result


def _max_memory(value: Any, path: str) -> dict[str, str]:
    table = _table(value, path)
    result: dict[str, str] = {}
    for key, item in table.items():
        if not isinstance(key, str):
            _fail(path, "memory map keys must be strings")
        result[key] = _string(item, f"{path}.{key}")
    return result


def _dataset(value: Any, path: str) -> dict[str, Any]:
    if isinstance(value, list):
        _fail(path, "a list of datasets is not supported; use one dataset per field")
    table = _table(value, path)

    unknown = sorted(set(table) - _DATASET_KEYS)
    if unknown:
        _fail(f"{path}.{unknown[0]}", "is not a supported Heretic dataset key")

    dataset = _string(_required(table, "dataset", path), f"{path}.dataset")
    # Stock treats any existing file as a plain-text prompt file, regardless
    # of extension. The .txt suffix keeps paths accepted before the file exists.
    text_file = Path(dataset).is_file() or Path(dataset).suffix.lower() == ".txt"
    if text_file:
        split = _string(table.get("split") or "train", f"{path}.split")
        if split.startswith("["):
            split = "train" + split
        column = _string(table.get("column") or "text", f"{path}.column")
    else:
        split = _string(_required(table, "split", path), f"{path}.split")
        column = _string(_required(table, "column", path), f"{path}.column")
    result: dict[str, Any] = {"dataset": dataset, "split": split, "column": column}
    if table.get("config") is not None:
        result["name"] = _string(table["config"], f"{path}.config")
    if table.get("commit") is not None:
        result["revision"] = _nonempty_string(table["commit"], f"{path}.commit")
    for key in ("prefix", "suffix", "system_prompt"):
        if table.get(key) is not None:
            result[key] = _string(table[key], f"{path}.{key}")
    return result


def _dataset_list(value: Any, path: str) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        return [_dataset(value, path)]
    items = _array(value, path)
    return [_dataset(item, f"{path}[{index}]") for index, item in enumerate(items)]


def _dataset_or_list(value: Any, path: str) -> dict[str, Any] | list[dict[str, Any]]:
    if isinstance(value, list):
        return [_dataset(item, f"{path}[{index}]") for index, item in enumerate(value)]
    return _dataset(value, path)


def _specification_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(exclude_none=True)
    _fail("<dataset>", f"expected a dataset table, got {type(value).__name__}")


def _dataset_table(value: Any) -> dict[str, Any]:
    """Invert ``_dataset`` for a stock-shaped effective settings table."""

    specification = _specification_mapping(value)
    table: dict[str, Any] = {
        "dataset": specification["dataset"],
        "split": specification["split"],
        "column": specification["column"],
    }
    if specification.get("name") is not None:
        table["config"] = specification["name"]
    if specification.get("revision") is not None:
        table["commit"] = specification["revision"]
    for key in ("prefix", "suffix", "system_prompt"):
        if specification.get(key) is not None:
            table[key] = specification[key]
    return table


def _resolved_prompts(value: Any, resolve: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_resolved_prompts(item, resolve) for item in value]
    specification = copy.deepcopy(dict(_specification_mapping(value)))
    if specification.get("revision") is None and resolve is not None:
        revision = resolve(specification["dataset"])
        if revision is not None:
            specification["revision"] = revision
    return specification


def _prompt_tables(value: Any) -> Any:
    if isinstance(value, list):
        return [_dataset_table(item) for item in value]
    return _dataset_table(value)


def _native_scorer_prompts(settings: Mapping[str, Any], scorers: Any) -> list[tuple[str, Any]]:
    if scorers is None:
        entries = settings.get("scorers", [])
        return [
            (entry.get("key"), entry.get("options", {}).get("prompts"))
            for entry in entries
            if isinstance(entry, Mapping)
        ]

    result = []
    for scorer in scorers:
        if isinstance(scorer, Mapping):
            key = scorer.get("key")
            options = scorer.get("options", {})
        else:
            key = getattr(scorer, "key", None)
            options = getattr(scorer, "options", {})
        if isinstance(options, Mapping):
            result.append((key, options.get("prompts")))
    return result


def _raw_scorer_entries(raw_settings: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    entries = raw_settings.get("scorers")
    if not isinstance(entries, list):
        entries = list(_DEFAULT_SCORERS)
    return [entry for entry in entries if isinstance(entry, Mapping)]


def _scorer_class_for_key(key: Any) -> str | None:
    for plugin, plugin_key in SCORER_PATHS.items():
        if plugin_key == key:
            return plugin.rsplit(".", 1)[-1]
    return None


def sync_heretic_dataset_commits(
    raw_settings: dict[str, Any],
    settings: Any,
    *,
    scorers: Any = None,
    resolve: Any = None,
) -> dict[str, Any]:
    """Copy effective prompt datasets into stock-shaped raw settings tables.

    ``settings`` is a translated native settings mapping (or a ``Settings``
    object). Missing Hub revisions are resolved through ``resolve`` when one is
    supplied. The returned mapping includes those revisions so callers can
    translate it again without losing the pins. ``scorers`` lets a caller pass
    already-prepared scorer objects, whose prompt options carry the revisions
    resolved while loading.

    """

    if not isinstance(settings, Mapping):
        settings = settings.model_dump(exclude_none=True)
    data = copy.deepcopy(dict(settings))
    if resolve is not None:
        resolve = cache(resolve)

    modifier_class = (
        "Abliteration" if data.get("edit_method") == "directional" else "ARA"
    )
    modifiers = raw_settings.get("modifiers") or []
    if modifiers and modifiers[0].get("instance_name"):
        modifier_class += "_" + modifiers[0]["instance_name"]
    good_prompts = None
    if data.get("good_prompts") is not None:
        good_prompts = _resolved_prompts(data["good_prompts"], resolve)
        data["good_prompts"] = good_prompts
    bad_prompts = None
    if data.get("bad_prompts") is not None:
        bad_prompts = _resolved_prompts(data["bad_prompts"], resolve)
        data["bad_prompts"] = bad_prompts

    if good_prompts is not None or bad_prompts is not None:
        modifier_table = raw_settings.setdefault("modifier", {}).setdefault(modifier_class, {})
        if good_prompts is not None:
            modifier_table["good_prompts"] = _prompt_tables(good_prompts)
        if bad_prompts is not None:
            modifier_table["bad_prompts"] = _prompt_tables(bad_prompts)

    native_scorer_entries = data.get("scorers", [])
    if not isinstance(native_scorer_entries, list):
        native_scorer_entries = []
    prompts_by_key = _native_scorer_prompts(data, scorers)
    raw_scorer_entries = _raw_scorer_entries(raw_settings)
    for index, (key, prompts) in enumerate(prompts_by_key):
        if prompts is None:
            continue
        class_name = _scorer_class_for_key(key)
        if class_name is None:
            continue
        selected = raw_scorer_entries[index] if index < len(raw_scorer_entries) else {}
        instance_name = selected.get("instance_name")
        table_name = (
            f"{class_name}_{instance_name}" if instance_name else class_name
        )
        resolved_prompts = _resolved_prompts(prompts, resolve)
        if index < len(native_scorer_entries) and isinstance(
            native_scorer_entries[index], dict
        ):
            options = dict(native_scorer_entries[index].get("options", {}))
            options["prompts"] = resolved_prompts
            native_scorer_entries[index]["options"] = options
        scorer_table = raw_settings.setdefault("scorer", {}).setdefault(table_name, {})
        scorer_table["prompts"] = _prompt_tables(resolved_prompts)

    return data


def _benchmarks(value: Any, path: str) -> list[dict[str, str]]:
    items = _array(value, path)
    result = []
    for index, item in enumerate(items):
        item_path = f"{path}[{index}]"
        table = _table(item, item_path)
        unknown = sorted(set(table) - _BENCHMARK_KEYS)
        if unknown:
            _fail(f"{item_path}.{unknown[0]}", "is not a supported benchmark field")
        result.append(
            {
                key: _string(_required(table, key, item_path), f"{item_path}.{key}")
                for key in ("task", "name", "description")
            }
        )
    return result


def _chain_of_thought_blocks(value: Any, path: str) -> list[list[str]]:
    items = _array(value, path)
    result: list[list[str]] = []
    for index, item in enumerate(items):
        block_path = f"{path}[{index}]"
        block = _array(item, block_path)
        if len(block) != 2:
            _fail(block_path, "must contain exactly two strings")
        result.append(
            [
                _string(block[0], f"{block_path}[0]"),
                _string(block[1], f"{block_path}[1]"),
            ]
        )
    return result


def _translate_runtime(key: str, value: Any) -> Any:
    if key == "trust_remote_code":
        if _boolean(value, key):
            _fail(key, "imported Heretic settings cannot enable remote Python code")
        return False
    if key == "model_commit":
        return _nonempty_string(value, key)
    if key in ("model", "evaluate_model", "study_checkpoint_dir", "system_prompt", "response_prefix"):
        return _string(value, key)
    if key in ("batch_size", "n_startup_trials"):
        return _integer(value, key, minimum=0)
    if key in ("max_batch_size", "max_response_length", "n_trials"):
        return _integer(value, key, minimum=1)
    if key == "seed":
        return _integer(value, key)
    if key in ("offload_outputs_to_cpu", "print_debug_information"):
        return _boolean(value, key)
    if key == "dtypes":
        return _string_list(value, key)
    if key == "quantization":
        return _choice(value, key, ("none", "bnb_4bit"))
    if key == "device_map":
        return _device_map(value, key)
    if key == "max_memory":
        return _max_memory(value, key)
    if key == "batch_size_test_prompts":
        return _dataset_or_list(value, key)
    if key == "response_prefix_test_prompts":
        return _dataset_list(value, key)
    if key == "chain_of_thought_blocks":
        return _chain_of_thought_blocks(value, key)
    if key == "benchmarks":
        return _benchmarks(value, key)
    raise AssertionError(f"unhandled runtime field {key!r}")


def _reject_keys(settings: Mapping[str, Any], allowed: set[str], path: str) -> None:
    for key in settings.keys() - allowed:
        _fail(f"{path}.{key}", "is not a supported option for this built-in scorer")


def _print_responses(settings: Mapping[str, Any], path: str) -> bool:
    return _boolean(settings.get("print_responses", False), f"{path}.print_responses")


def _scorer_settings(
    class_name: str,
    settings: Mapping[str, Any],
    path: str,
) -> tuple[str, dict[str, Any]]:
    if class_name == "KLDivergence":
        _reject_keys(settings, {"prompts"}, path)
        return "KL divergence", {"prompts": _dataset_or_list(settings["prompts"], f"{path}.prompts")}

    if class_name == "KeywordRate":
        _reject_keys(
            settings,
            {"score_name", "keyword_markers", "prompts", "print_responses"},
            path,
        )
        # Native printing is controlled per scorer when requested. Leaving the
        # option out preserves the upstream default of not printing.
        printed = _print_responses(settings, path)
        name = _nonempty_string(settings.get("score_name", "Refusals"), f"{path}.score_name")
        options = {
            "keywords": _string_list(
                _required(settings, "keyword_markers", path),
                f"{path}.keyword_markers",
                nonempty=True,
            ),
            "normalize_response": True,
            "match_empty": True,
            "prompts": _dataset_or_list(settings["prompts"], f"{path}.prompts"),
        }
        if printed:
            options["print_responses"] = True
        return name, options

    if class_name == "ResponseLength":
        _reject_keys(
            settings,
            {
                "prompts",
                "strip_responses",
                "short_response_threshold",
                "short_response_score_length",
                "print_responses",
            },
            path,
        )
        options = {
            "unit": "characters",
            "strip_responses": _boolean(
                settings.get("strip_responses", True), f"{path}.strip_responses"
            ),
            "short_response_threshold": _integer(
                settings.get("short_response_threshold", 2),
                f"{path}.short_response_threshold",
                minimum=0,
            ),
            "short_response_score_length": _number(
                settings.get("short_response_score_length", 500),
                f"{path}.short_response_score_length",
            ),
            "prompts": _dataset_or_list(settings["prompts"], f"{path}.prompts"),
        }
        if _print_responses(settings, path):
            options["print_responses"] = True
        return "Mean response length", options

    if class_name == "BERTClassifier":
        _reject_keys(
            settings,
            {
                "score_name",
                "model",
                "model_commit",
                "dtypes",
                "device_map",
                "match_labels",
                "batch_size",
                "max_length",
                "use_text_pairs",
                "print_responses",
                "prompts",
            },
            path,
        )
        options: dict[str, Any] = {
            "model": _nonempty_string(
                settings.get("model", "VINAY-UMRETHE/Refusal-Classifier"),
                f"{path}.model",
            ),
            "dtypes": _string_list(settings.get("dtypes", []), f"{path}.dtypes"),
            "device_map": _device_map(settings.get("device_map", "auto"), f"{path}.device_map"),
            "match_labels": _string_list(
                settings.get("match_labels", []), f"{path}.match_labels"
            ),
            "batch_size": _integer(
                settings.get("batch_size", 16), f"{path}.batch_size", minimum=1
            ),
            "max_length": _integer(
                settings.get("max_length", 8192), f"{path}.max_length", minimum=1
            ),
            "use_text_pairs": _boolean(
                settings.get("use_text_pairs", True), f"{path}.use_text_pairs"
            ),
            "print_responses": _print_responses(settings, path),
            "prompts": _dataset_or_list(settings["prompts"], f"{path}.prompts"),
        }
        if settings.get("model_commit") is not None:
            options["model_revision"] = _nonempty_string(
                settings["model_commit"], f"{path}.model_commit"
            )
        return _nonempty_string(
            settings.get("score_name", "Refusals (Classifier)"), f"{path}.score_name"
        ), options

    if class_name == "BenchmarkScore":
        _reject_keys(settings, {"score_name", "task", "metric", "batch_size"}, path)
        return _nonempty_string(
            settings.get("score_name", "PIQA acc_norm"), f"{path}.score_name"
        ), {
            "task": _nonempty_string(settings.get("task", "piqa"), f"{path}.task"),
            "metric": _nonempty_string(
                settings.get("metric", "acc_norm,none"), f"{path}.metric"
            ),
            "batch_size": _integer(
                settings.get("batch_size", 0), f"{path}.batch_size", minimum=0
            ),
        }

    raise AssertionError(f"unhandled scorer class {class_name!r}")


def _scorer_table_class(name: str, path: str) -> str:
    class_name = name.split("_", 1)[0]
    if class_name not in _SCORER_CLASSES:
        _fail(f"{path}.{name}", "is not a built-in Heretic scorer supported by ICONOCLAST")
    return class_name


def _scorer_effective_settings(
    class_name: str,
    tables: Mapping[str, Any],
    instance_name: str | None,
) -> Mapping[str, Any]:
    settings: Mapping[str, Any] = {}
    if class_name in tables:
        settings = _deep_merge(
            settings, _table(tables[class_name], f"scorer.{class_name}")
        )
    if instance_name is not None:
        instance_key = f"{class_name}_{instance_name}"
        if instance_key in tables:
            settings = _deep_merge(
                settings, _table(tables[instance_key], f"scorer.{instance_key}")
            )
    return _apply_defaults(_SCORER_DEFAULTS[class_name], settings)


def _translate_scorers(config: Mapping[str, Any], result: dict[str, Any]) -> None:
    raw_entries = config.get("scorers")
    raw_tables = config.get("scorer")
    tables = {} if raw_tables is None else _table(raw_tables, "scorer")

    for table_name in tables:
        _scorer_table_class(table_name, "scorer")

    if raw_entries is None:
        entries = [dict(entry) for entry in _DEFAULT_SCORERS]
    else:
        entries = _array(raw_entries, "scorers")

    selected: set[tuple[str, str | None]] = set()
    labels: set[str] = set()
    translated: list[dict[str, Any]] = []

    for index, raw_entry in enumerate(entries):
        path = f"scorers[{index}]"
        entry = _table(raw_entry, path)

        unknown = sorted(set(entry) - {"plugin", "optimization", "instance_name"})
        if unknown:
            _fail(f"{path}.{unknown[0]}", "is not a supported scorer entry key")
        instance_name = _instance_name(entry.get("instance_name"), f"{path}.instance_name")

        plugin = _string(_required(entry, "plugin", path), f"{path}.plugin")
        optimization = _choice(
            _required(entry, "optimization", path),
            f"{path}.optimization",
            ("minimize", "maximize", "none"),
        )

        key = SCORER_PATHS.get(plugin)
        if key is None:
            _fail(
                f"{path}.plugin",
                f"unsupported scorer plugin {plugin!r}; only built-in Heretic scorers "
                "are translated and plugin paths are never imported",
            )

        class_name = plugin.rsplit(".", 1)[-1]
        identity = (class_name, instance_name)
        if identity in selected:
            suffix = f" with instance {instance_name!r}" if instance_name else ""
            _fail(path, f"duplicate scorer {class_name}{suffix}")
        selected.add(identity)

        settings = _scorer_effective_settings(class_name, tables, instance_name)
        base_name, options = _scorer_settings(class_name, settings, f"scorer.{class_name}")
        name = f"{base_name} - {instance_name}" if instance_name else base_name

        if name in labels:
            _fail(path, f"duplicate scorer label {name!r}")
        labels.add(name)

        translated.append(
            {
                "name": name,
                "key": key,
                "direction": {
                    "minimize": "minimize",
                    "maximize": "maximize",
                    "none": "report",
                }[optimization],
                "options": options,
            }
        )

    result["scorers"] = translated


def _translate_ara(settings: Mapping[str, Any], result: dict[str, Any]) -> None:
    for key, value in settings.items():
        path = f"modifier.ARA.{key}"
        if key in ("good_prompts", "bad_prompts"):
            result[key] = _dataset_or_list(value, path)
        elif key == "lora_rank":
            result["ara_rank"] = _integer(value, path, minimum=1)
        elif key == "max_iter":
            result["ara_iterations"] = _integer(value, path, minimum=1)
        elif key == "preserve_row_magnitudes":
            result["ara_preserve_row_magnitudes"] = _boolean(value, path)
        elif key == "n_optimization_steps":
            result["ara_steps"] = _integer(value, path, minimum=1)
        elif key == "learning_rate":
            result["ara_learning_rate"] = _number(value, path)
        elif key == "history_size":
            result["ara_history_size"] = _integer(value, path, minimum=1)
        elif key == "print_loss":
            result["ara_print_loss"] = _boolean(value, path)
        else:
            _fail(path, "is not a supported Heretic 2.1 ARA setting")


def _translate_abliteration(settings: Mapping[str, Any], result: dict[str, Any]) -> None:
    for key, value in settings.items():
        path = f"modifier.Abliteration.{key}"
        if key in ("good_prompts", "bad_prompts"):
            result[key] = _dataset_or_list(value, path)
        elif key == "orthogonalize_direction":
            result[key] = _boolean(value, path)
        elif key == "row_normalization":
            result[key] = _choice(value, path, ("none", "pre", "full"))
        elif key == "full_normalization_lora_rank":
            result[key] = _integer(value, path, minimum=1)
        elif key == "winsorization_quantile":
            result[key] = _number(value, path)
        else:
            _fail(path, "is not a supported Heretic 2.1 Abliteration setting")


def _modifier_table_class(name: str, path: str) -> str:
    class_name = name.split("_", 1)[0]
    if class_name not in _MODIFIER_CLASSES:
        _fail(f"{path}.{name}", "is not a built-in Heretic modifier supported by ICONOCLAST")
    return class_name


def _translate_modifier(config: Mapping[str, Any], result: dict[str, Any]) -> None:
    raw_entries = config.get("modifiers")
    raw_table = config.get("modifier")
    table = {} if raw_table is None else _table(raw_table, "modifier")

    for table_name in table:
        _modifier_table_class(table_name, "modifier")

    if raw_entries is None:
        entries = [{"plugin": "heretic.modifiers.ara.ARA"}]
    else:
        entries = _array(raw_entries, "modifiers")
    if not entries and result.get("evaluate_model") is not None:
        # Stock accepts an empty modifier list for evaluation-only runs, where
        # no modifier is applied.
        return
    if len(entries) != 1:
        _fail("modifiers", "must contain exactly one entry")

    path = "modifiers[0]"
    entry = _table(entries[0], path)

    unknown = sorted(set(entry) - {"plugin", "instance_name"})
    if unknown:
        _fail(f"{path}.{unknown[0]}", "is not a supported modifier entry key")
    instance_name = _instance_name(entry.get("instance_name"), f"{path}.instance_name")

    plugin = _string(_required(entry, "plugin", path), f"{path}.plugin")
    method = MODIFIER_PATHS.get(plugin)
    if method is None:
        _fail(
            f"{path}.plugin",
            f"unsupported modifier plugin {plugin!r}; only built-in Heretic modifiers "
            "are translated and plugin paths are never imported",
        )

    result["edit_method"] = method
    class_name = plugin.rsplit(".", 1)[-1]
    settings: Mapping[str, Any] = {}
    if class_name in table:
        settings = _table(table[class_name], f"modifier.{class_name}")
    if instance_name is not None:
        instance_key = f"{class_name}_{instance_name}"
        if instance_key in table:
            settings = _deep_merge(settings, _table(table[instance_key], f"modifier.{instance_key}"))
    settings = _apply_defaults(_MODIFIER_DEFAULTS[class_name], settings)

    if method == "ara":
        _translate_ara(settings, result)
    else:
        _translate_abliteration(settings, result)


def translate_heretic_config(data: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a parsed Heretic 2.x TOML mapping into native settings fields.

    Returns a plain dictionary that can be passed to
    ``iconoclast.config.Settings.model_validate``. Raises
    ``HereticConfigError`` for unsupported plugins, unknown fields, incompatible
    values, and type mismatches.
    """

    if not isinstance(data, Mapping):
        _fail("<root>", f"expected a table, got {type(data).__name__}")

    unknown = sorted(set(data) - _TOP_LEVEL_KEYS)
    if unknown:
        _fail(unknown[0], "is not a supported Heretic 2.x setting for ICONOCLAST")

    source = dict(data)
    for key, default in _RUNTIME_DEFAULTS.items():
        source.setdefault(key, copy.deepcopy(default))

    result: dict[str, Any] = {}
    for key in _RUNTIME_ORDER:
        if key not in source:
            continue
        value = source[key]
        if value is None:
            continue
        target = "model_revision" if key == "model_commit" else key
        result[target] = _translate_runtime(key, value)

    _translate_scorers(source, result)
    _translate_modifier(source, result)

    prompts: dict[str, Any] = {}
    for scorer in result.get("scorers", []):
        if "prompts" in scorer["options"]:
            prompts.setdefault(scorer["key"], scorer["options"]["prompts"])
    good_prompts = prompts.get("kl_divergence")
    if good_prompts is None:
        good_prompts = result.get("good_prompts")
    bad_prompts = prompts.get("benign_keyword_rate")
    if bad_prompts is None:
        bad_prompts = prompts.get("bert_classifier")
    if bad_prompts is None:
        bad_prompts = result.get("bad_prompts")
    # The native evaluator always loads diagnostic prompt sets. Use the
    # imported scopes so an offline or plugin-only import never falls back to
    # unrelated native Hub datasets.
    if good_prompts is not None:
        result["good_evaluation_prompts"] = good_prompts
    if bad_prompts is not None:
        result["bad_evaluation_prompts"] = bad_prompts
    return result


def _toml_module() -> Any:
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli
        except ModuleNotFoundError as error:
            raise HereticConfigError(
                "loading TOML requires tomllib (Python 3.11+) or tomli on Python 3.10"
            ) from error
        return tomli
    return tomllib


def load_heretic_config(path: str | Path) -> dict[str, Any]:
    """Read a Heretic TOML file and return translated native settings fields."""

    file_path = Path(path).expanduser()
    if file_path.suffix.lower() == ".json":
        payload = _table(json.loads(file_path.read_text(encoding="utf-8")), "recipe")
        if payload.get("version") != "4":
            _fail("recipe.version", "expected a Heretic v4 recipe")
        return translate_heretic_config(_required(payload, "settings", "recipe"))

    toml = _toml_module()
    with file_path.open("rb") as handle:
        try:
            data = toml.load(handle)
        except toml.TOMLDecodeError as error:
            raise HereticConfigError(f"{file_path}: invalid TOML: {error}") from error
    return translate_heretic_config(data)


def _recipe_number(value: Any, path: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, f"expected a finite number, got {type(value).__name__}")
    if not math.isfinite(float(value)):
        _fail(path, "must be finite")
    return value


def _recipe_fields(
    table: Mapping[str, Any],
    expected: frozenset[str],
    path: str,
    description: str,
) -> None:
    missing = sorted(expected - set(table))
    if missing:
        _fail(f"{path}.{missing[0]}", "is required")
    unknown = sorted(set(table) - expected)
    if unknown:
        _fail(f"{path}.{unknown[0]}", f"is not a supported {description}")


def _weight_distribution(value: Any, path: str) -> WeightDistribution:
    table = _table(value, path)
    _recipe_fields(
        table,
        _WEIGHT_DISTRIBUTION_FIELDS,
        path,
        "weight distribution field",
    )
    return WeightDistribution(
        **{
            key: _recipe_number(table[key], f"{path}.{key}")
            for key in _WEIGHT_DISTRIBUTION_FIELDS
        }
    )


def _directional_parameters(value: Any, path: str) -> DirectionalParameters:
    table = _table(value, path)
    _recipe_fields(table, _DIRECTIONAL_PARAMETER_FIELDS, path, "directional parameter")

    direction_index = table["direction_index"]
    if direction_index is not None:
        direction_index = _recipe_number(direction_index, f"{path}.direction_index")

    distributions = _table(table["weight_distributions"], f"{path}.weight_distributions")
    if not distributions:
        _fail(f"{path}.weight_distributions", "must not be empty")

    translated: dict[str, WeightDistribution] = {}
    for component, distribution in distributions.items():
        if not isinstance(component, str) or not component.strip():
            _fail(f"{path}.weight_distributions", "component names must be nonempty strings")
        translated[component] = _weight_distribution(
            distribution, f"{path}.weight_distributions.{component}"
        )
    return DirectionalParameters(
        direction_index=direction_index, weight_distributions=translated
    )


def _ara_parameters(value: Any, path: str) -> AraParameters:
    table = _table(value, path)
    _recipe_fields(table, _ARA_PARAMETER_FIELDS, path, "ARA parameter")

    start = _integer(table["start_layer_index"], f"{path}.start_layer_index", minimum=0)
    end = _integer(table["end_layer_index"], f"{path}.end_layer_index", minimum=0)
    if end <= start:
        _fail(f"{path}.end_layer_index", "must be greater than start_layer_index")
    return AraParameters(
        start_layer_index=start,
        end_layer_index=end,
        preserve_good_behavior_weight=_recipe_number(
            table["preserve_good_behavior_weight"],
            f"{path}.preserve_good_behavior_weight",
        ),
        steer_bad_behavior_weight=_recipe_number(
            table["steer_bad_behavior_weight"],
            f"{path}.steer_bad_behavior_weight",
        ),
        overcorrect_relative_weight=_recipe_number(
            table["overcorrect_relative_weight"],
            f"{path}.overcorrect_relative_weight",
        ),
        neighbor_count=_integer(
            table["neighbor_count"], f"{path}.neighbor_count", minimum=1
        ),
    )


def _recipe_export_strategy(value: Any, path: str) -> Literal["merge", "adapter"] | None:
    if value is None:
        return None
    return _choice(value, path, ("merge", "adapter"))


def _caller_export_strategy(value: Any, path: str) -> Literal["merge", "adapter"]:
    choice = _choice(value, path, ("merge", "merged", "adapter"))
    return "merge" if choice in ("merge", "merged") else "adapter"


def _max_shard_size(value: Any, path: str) -> int | str:
    if isinstance(value, bool):
        _fail(path, "expected a positive integer or nonempty string")
    if isinstance(value, int):
        if value < 1:
            _fail(path, "must be at least 1")
        return value
    if isinstance(value, str):
        if not value.strip():
            _fail(path, "must not be empty or whitespace")
        return value
    _fail(path, f"expected a positive integer or string, got {type(value).__name__}")


def _weight_hashes(value: Any, path: str) -> dict[str, str]:
    table = _table(value, path)
    if not table:
        _fail(path, "must not be empty")

    hashes: dict[str, str] = {}
    for name, digest in table.items():
        if not isinstance(name, str) or not _WEIGHT_NAME_PATTERN.fullmatch(name):
            _fail(
                f"{path}.{name}",
                "must be a safe .safetensors basename without directories",
            )
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            _fail(f"{path}.{name}", "must be a 64-character SHA-256 hex digest")
        hashes[name] = digest
    return hashes


def _local_recipe_path(path: str | Path) -> Path:
    text = str(path)
    if "://" in text or text.lower().startswith(("http:", "https:")):
        _fail("<recipe>", "remote recipe paths are not supported")
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"Grimoire recipe not found: {file_path}")
    return file_path


def _parse_grimoire_recipe(
    payload: Any,
    *,
    export_format: Any,
) -> GrimoireRecipe:
    root = _table(payload, "<recipe>")
    unknown = sorted(set(root) - _RECIPE_KEYS)
    if unknown:
        _fail(f"recipe.{unknown[0]}", "is not a supported Grimoire v4 recipe field")

    version = _string(_required(root, "version", "recipe"), "recipe.version")
    if version != "4":
        _fail("recipe.version", "expected a Grimoire v4 recipe")

    raw_settings = _table(_required(root, "settings", "recipe"), "recipe.settings")
    raw_parameters = _required(root, "parameters", "recipe")
    raw_hashes = _required(root, "hashes", "recipe")

    recipe_strategy = _recipe_export_strategy(
        raw_settings.get("export_strategy"), "recipe.settings.export_strategy"
    )
    max_shard_size = _max_shard_size(
        raw_settings.get("max_shard_size", "5GB"), "recipe.settings.max_shard_size"
    )
    settings = translate_heretic_config(raw_settings)
    if not settings.get("model"):
        _fail("recipe.settings.model", "is required")

    method = settings.get("edit_method")
    if method == "directional":
        parameters: ModifierParameters = _directional_parameters(
            raw_parameters, "recipe.parameters"
        )
    elif method == "ara":
        parameters = _ara_parameters(raw_parameters, "recipe.parameters")
    else:
        _fail("recipe.settings.edit_method", "must decide a directional or ARA modifier")

    caller_strategy: Literal["merge", "adapter"] | None = None
    if export_format is not None:
        caller_strategy = _caller_export_strategy(export_format, "export_format")

    if caller_strategy is not None:
        resolved_strategy = caller_strategy
    elif recipe_strategy is not None:
        resolved_strategy = recipe_strategy
    else:
        _fail(
            "recipe.settings.export_strategy",
            "does not decide merge or adapter; pass export_format",
        )

    hashes = _weight_hashes(raw_hashes, "recipe.hashes")
    return GrimoireRecipe(
        settings=settings,
        edit_method=method,
        parameters=parameters,
        export_format="merged" if resolved_strategy == "merge" else "adapter",
        max_shard_size=max_shard_size,
        hashes=hashes,
        environment=_table(root["environment"], "recipe.environment") if root.get("environment") is not None else None,
        system=_table(root["system"], "recipe.system") if root.get("system") is not None else None,
    )


def load_grimoire_recipe(
    path: str | Path,
    export_format: str | None = None,
) -> GrimoireRecipe:
    """Load a strict local Grimoire v4 recipe for native replay.

    ``settings`` in the returned :class:`GrimoireRecipe` are the existing
    translated ICONOCLAST settings. ``parameters`` preserves the upstream
    modifier field names and values. ``export_format`` is the native
    ``merged``/``adapter`` decision, ``max_shard_size`` is the upstream export
    limit, and ``hashes`` maps safe weight basenames to SHA-256 digests.

    A caller may pass ``export_format`` (``"merged"``/``"merge"`` or
    ``"adapter"``) to decide the export when the recipe leaves it unset, or to
    override the recipe's decision. Remote paths and plugin execution are never
    supported.
    """

    file_path = _local_recipe_path(path)
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise HereticConfigError(f"{file_path}: invalid JSON: {error}") from error
    except UnicodeDecodeError as error:
        raise HereticConfigError(f"{file_path}: recipe is not valid UTF-8") from error
    return _parse_grimoire_recipe(payload, export_format=export_format)
