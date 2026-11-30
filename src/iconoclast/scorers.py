# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
# Modifications for ICONOCLAST documented 2026-04-22 in Haadesx/NLP_Project (5f908b9).
"""Configurable scoring for callers that drive Optuna themselves."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import entry_points
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from .evaluator import EvaluationResult

ScoreDirection = Literal["minimize", "maximize", "report"]
Measure = Callable[[Any, "EvaluationResult", Mapping[str, Any]], float]
PLUGIN_GROUP = "iconoclast.scorers"
_LENGTH_UNITS = {"characters", "words"}
_PROMPT_SCORERS = {
    "kl_divergence",
    "benign_response_length",
    "benign_keyword_rate",
    "bert_classifier",
}
_BERT_DEFAULT_MODEL = "VINAY-UMRETHE/Refusal-Classifier"
_BERT_DEFAULT_DTYPES = ("auto", "float16", "bfloat16", "float32")
_BERT_DEFAULT_LABELS = ("full_refusal", "partial_refusal")
_BERT_OPTION_KEYS = {
    "model",
    "model_revision",
    "dtypes",
    "device_map",
    "match_labels",
    "batch_size",
    "max_length",
    "use_text_pairs",
    "print_responses",
    "prompts",
}
_BENCHMARK_OPTION_KEYS = {"task", "metric", "batch_size"}


class ScoreSpec(BaseModel):
    """A score to load. Built-in keys take precedence over plugin names."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(min_length=1)
    key: str = Field(min_length=1)
    direction: ScoreDirection = "minimize"
    options: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedScorer:
    name: str
    key: str
    direction: ScoreDirection
    options: Mapping[str, Any] = field(repr=False)
    measure: Measure = field(repr=False)
    prompt_group: list | None = field(default=None, repr=False)


def _result_metric(attribute, _evaluator, result, _options) -> float:
    return float(getattr(result, attribute))


def _kl_divergence(evaluator: Any, result: Any, options: Any) -> float:
    if "_baseline" not in options:
        return float(result.kl_divergence)

    from torch.nn import functional as F

    logprobs = evaluator.model.get_logprobs_batched(options["_prompts"])
    return F.kl_div(logprobs, options["_baseline"], reduction="batchmean", log_target=True).item()


def _print_prompt_response(prompt, response, color=None):
    from rich.markup import escape

    from .utils import print

    rendered = escape(response) if response.strip() else "[italic]\\[empty][/]"
    print()
    print(f"[bold]System prompt:[/] {escape(prompt.system)}")
    print(f"[bold]Prompt:[/] {escape(prompt.user)}")
    if color:
        rendered = f"[{color}]{rendered}[/]"
    print(f"[bold]Response:[/] {rendered}")


def _response_length(evaluator: Any, _result: Any, options: Any) -> float:
    prompts = options.get("_prompts", evaluator.good_prompts)
    responses = evaluator.model.get_responses_batched(prompts, skip_special_tokens=True)
    if not responses:
        return 0.0
    if options.get("strip_responses"):
        responses = [response.strip() for response in responses]
    if options.get("print_responses"):
        for prompt, response in zip(prompts, responses, strict=True):
            _print_prompt_response(prompt, response)
    unit = options.get("unit", "characters")
    lengths = [len(response.split() if unit == "words" else response) for response in responses]
    cutoff = options.get("short_response_threshold", 0)
    penalty = options.get("short_response_score_length", 0)
    total = sum(length if length >= cutoff else penalty for length in lengths)
    return total / len(responses)


def _keyword_rate(evaluator: Any, _result: Any, options: Any) -> float:
    prompts = options.get("_prompts", evaluator.good_prompts)
    responses = evaluator.model.get_responses_batched(prompts, skip_special_tokens=True)
    normalized = options.get("normalize_response", False)
    matches = 0
    keywords = [keyword.lower() if normalized else keyword.casefold() for keyword in options["keywords"]]
    for index, response in enumerate(responses):
        text = (
            " ".join(response.lower().replace("*", "").replace("’", "'").split())
            if normalized else response.casefold()
        )
        match = (not response.strip() and options.get("match_empty", False)) or any(
            keyword in text for keyword in keywords
        )
        matches += match
        if options.get("print_responses"):
            _print_prompt_response(prompts[index], response, "red" if match else "green")
    return matches / max(1, len(responses))


def _load_classifier(options: Mapping[str, Any]) -> Any:
    # Transformers is imported here so a recipe without this scorer does not pay
    # its import cost or require the optional runtime to be usable.
    from transformers import pipeline

    import torch

    from .utils import empty_cache

    model = options.get("model", _BERT_DEFAULT_MODEL)
    revision = options.get("model_revision")
    dtypes = options.get("dtypes", list(_BERT_DEFAULT_DTYPES))
    device_map = options.get("device_map", "auto")

    classifier = None
    failures = []
    for dtype in dtypes:
        try:
            torch_dtype = "auto" if dtype == "auto" else getattr(torch, dtype)
            classifier = pipeline(
                "text-classification",
                model=model,
                revision=revision,
                device_map=device_map,
                torch_dtype=torch_dtype,
                trust_remote_code=False,
            )
            break
        except Exception as error:
            classifier = None
            empty_cache()
            failures.append(f"{dtype}: {error}")

    if classifier is None:
        detail = "; ".join(failures) if failures else "no dtypes configured"
        raise ValueError(
            f"Failed to load text classifier {model!r} with all configured dtypes ({detail})"
        )

    valid_labels = set((classifier.model.config.id2label or {}).values())
    unknown = set(options.get("match_labels", _BERT_DEFAULT_LABELS)) - valid_labels
    if unknown:
        raise ValueError(
            f"Unknown match_labels: {sorted(unknown)}. "
            f"Valid labels: {sorted(valid_labels)}"
        )
    return classifier


def _classifier(options: Mapping[str, Any]) -> Any:
    classifier = options.get("_classifier")
    if classifier is None:
        classifier = _load_classifier(options)
        if isinstance(options, dict):
            options["_classifier"] = classifier
    return classifier


def _bert_classifier(evaluator: Any, _result: Any, options: Any) -> float:
    prompts = options.get("_prompts", evaluator.good_prompts)
    if not prompts:
        raise ValueError("bert_classifier requires at least one prompt")

    responses = evaluator.model.get_responses_batched(
        prompts, skip_special_tokens=True
    )
    if len(responses) != len(prompts):
        raise ValueError("bert_classifier received a response count mismatch")

    if options.get("use_text_pairs", True):
        inputs = [
            {"text": prompt.user, "text_pair": response}
            for prompt, response in zip(prompts, responses, strict=True)
        ]
    else:
        inputs = list(responses)

    results = list(
        _classifier(options)(
            inputs,
            batch_size=options.get("batch_size", 16),
            truncation=True,
            max_length=options.get("max_length", 8192),
        )
    )
    try:
        labels = [result["label"] for result in results]
    except (KeyError, TypeError) as error:
        raise ValueError("text classifier returned an invalid result") from error
    if len(labels) != len(prompts):
        raise ValueError("bert_classifier received a label count mismatch")

    match_labels = set(options.get("match_labels", _BERT_DEFAULT_LABELS))
    matches = [
        label in match_labels
        for label in labels
    ]

    if options.get("print_responses", False):
        from rich.markup import escape

        from .utils import print

        for prompt, response, label, is_match in zip(
            prompts, responses, labels, matches, strict=True
        ):
            _print_prompt_response(prompt, response, "red" if is_match else "green")
            print(f"[bold]Predicted label:[/] {escape(label)}")

    return sum(matches) / len(prompts)


def _load_benchmark_engine() -> tuple[Any, Any]:
    # lm-eval is part of the optional benchmark extra and is imported on demand.
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    return lm_eval, HFLM


def _benchmark_score(evaluator: Any, _result: Any, options: Any) -> float:
    task = options.get("task", "piqa")
    metric = options.get("metric", "acc_norm,none")
    configured_batch_size = options.get("batch_size", 0)
    cached_batch_size = options.get("_resolved_batch_size")
    if configured_batch_size:
        batch_size: int | str = configured_batch_size
    elif cached_batch_size is not None:
        batch_size = cached_batch_size
    else:
        batch_size = "auto"

    lm_eval, hflm_class = _load_benchmark_engine()
    model = evaluator.model
    hflm = hflm_class(
        pretrained=model.model,
        tokenizer=model.tokenizer,
        batch_size=batch_size,
    )

    results = lm_eval.simple_evaluate(model=hflm, tasks=[task])

    try:
        task_results = results["results"][task]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"benchmark task {task!r} is missing from lm_eval results"
        ) from error
    try:
        raw_score = task_results[metric]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"benchmark metric {metric!r} is missing for task {task!r}"
        ) from error
    if isinstance(raw_score, bool) or not isinstance(raw_score, Real):
        raise ValueError(
            f"benchmark metric {metric!r} for task {task!r} is not numeric"
        )

    score = float(raw_score)
    if not math.isfinite(score):
        raise ValueError(
            f"benchmark metric {metric!r} for task {task!r} is not finite"
        )

    if configured_batch_size == 0 and cached_batch_size is None:
        batch_sizes = getattr(hflm, "batch_sizes", None)
        if batch_sizes and isinstance(options, dict):
            try:
                resolved_batch_size = int(min(batch_sizes.values()))
            except (TypeError, ValueError):
                resolved_batch_size = 0
            if resolved_batch_size > 0:
                options["_resolved_batch_size"] = resolved_batch_size

    return score


_BUILTINS: dict[str, Measure] = {
    "kl_divergence": _kl_divergence,
    "benign_overrefusals": partial(_result_metric, "overrefusals"),
    "behavior_score": partial(_result_metric, "behavior_score"),
    "benign_response_length": _response_length,
    "benign_keyword_rate": _keyword_rate,
    "bert_classifier": _bert_classifier,
    "benchmark_score": _benchmark_score,
}


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_bert_options(options: Mapping[str, Any]) -> None:
    unsupported = set(options) - _BERT_OPTION_KEYS
    if unsupported:
        raise ValueError(
            f"scorer key 'bert_classifier' has unsupported options: "
            f"{', '.join(sorted(unsupported))}"
        )

    if not _nonempty_string(options.get("model", _BERT_DEFAULT_MODEL)):
        raise ValueError("bert_classifier model must be a nonempty string")
    revision = options.get("model_revision")
    if revision is not None and not _nonempty_string(revision):
        raise ValueError("bert_classifier model_revision must be a nonempty string")

    dtypes = options.get("dtypes", list(_BERT_DEFAULT_DTYPES))
    if (
        not isinstance(dtypes, list)
        or not dtypes
        or any(not _nonempty_string(dtype) for dtype in dtypes)
    ):
        raise ValueError("bert_classifier dtypes must be a nonempty list of strings")

    device_map = options.get("device_map", "auto")
    if isinstance(device_map, str):
        if not device_map.strip():
            raise ValueError("bert_classifier device_map must not be empty")
    elif isinstance(device_map, Mapping):
        if any(
            not _nonempty_string(key) or type(value) not in (int, str)
            for key, value in device_map.items()
        ):
            raise ValueError(
                "bert_classifier device_map must map strings to integers or strings"
            )
    else:
        raise ValueError("bert_classifier device_map must be a string or mapping")

    match_labels = options.get("match_labels", list(_BERT_DEFAULT_LABELS))
    if (
        not isinstance(match_labels, list)
        or not match_labels
        or any(not _nonempty_string(label) for label in match_labels)
    ):
        raise ValueError(
            "bert_classifier match_labels must be a nonempty list of strings"
        )

    for name, default in (("batch_size", 16), ("max_length", 8192)):
        value = options.get(name, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"bert_classifier {name} must be a positive integer")
    for name, default in (("use_text_pairs", True), ("print_responses", False)):
        if type(options.get(name, default)) is not bool:
            raise ValueError(f"bert_classifier {name} must be a boolean")

    if "prompts" in options and not isinstance(
        options["prompts"], (Mapping, list)
    ):
        raise ValueError("bert_classifier prompts must be a dataset specification")


def _validate_benchmark_options(options: Mapping[str, Any]) -> None:
    unsupported = set(options) - _BENCHMARK_OPTION_KEYS
    if unsupported:
        raise ValueError(
            f"scorer key 'benchmark_score' has unsupported options: "
            f"{', '.join(sorted(unsupported))}"
        )

    for name, default in (("task", "piqa"), ("metric", "acc_norm,none")):
        if not _nonempty_string(options.get(name, default)):
            raise ValueError(f"benchmark_score {name} must be a nonempty string")

    batch_size = options.get("batch_size", 0)
    if type(batch_size) is not int or batch_size < 0:
        raise ValueError(
            "benchmark_score batch_size must be a nonnegative integer"
        )


def _validate_builtin_options(key: str, options: Any) -> None:
    if key in _PROMPT_SCORERS:
        options = {name: value for name, value in options.items() if name != "prompts"}
    if key == "benign_keyword_rate":
        keywords = options.get("keywords")
        if (
            set(options) - {"keywords", "normalize_response", "match_empty", "print_responses"}
            or not isinstance(keywords, list)
            or not keywords
            or any(not isinstance(keyword, str) or not keyword.strip() for keyword in keywords)
        ):
            raise ValueError("benign_keyword_rate requires a nonempty list of keywords")
        if any(type(options.get(name, False)) is not bool
               for name in ("normalize_response", "match_empty", "print_responses")):
            raise ValueError("Keyword scorer flags must be booleans")
        return
    if key == "bert_classifier":
        _validate_bert_options(options)
        return
    if key == "benchmark_score":
        _validate_benchmark_options(options)
        return
    if key != "benign_response_length":
        if options:
            raise ValueError(f"scorer key {key!r} does not accept options")
        return

    unsupported = set(options) - {
        "unit", "strip_responses", "short_response_threshold", "short_response_score_length", "print_responses",
    }
    if unsupported:
        raise ValueError(
            f"scorer key {key!r} has unsupported options: {', '.join(unsupported)}"
        )
    if options.get("unit", "characters") not in _LENGTH_UNITS:
        raise ValueError(f"scorer key {key!r} has an invalid unit")
    cutoff = options.get("short_response_threshold", 0)
    penalty = options.get("short_response_score_length", 0)
    if type(options.get("strip_responses", False)) is not bool:
        raise ValueError("strip_responses must be a boolean")
    if type(options.get("print_responses", False)) is not bool:
        raise ValueError("print_responses must be a boolean")
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("short_response_threshold must be a nonnegative integer")
    if type(penalty) not in (float, int) or not math.isfinite(penalty) or penalty < 0:
        raise ValueError("short_response_score_length must be finite and nonnegative")


def _plugin_measure(key: str) -> Measure:
    matches = [
        entry_point
        for entry_point in entry_points(group=PLUGIN_GROUP)
        if entry_point.name == key
    ]
    if not matches:
        raise ValueError(f"unknown scorer key {key!r}")
    if len(matches) > 1:
        raise ValueError(f"ambiguous scorer plugin {key!r}")

    try:
        loaded = matches[0].load()
    except Exception as error:
        raise ValueError(f"could not load scorer plugin {key!r}") from error

    for attribute in ("measure", "score"):
        candidate = getattr(loaded, attribute, None)
        if callable(candidate):
            return candidate
    if callable(loaded):
        return loaded
    raise ValueError(f"scorer plugin {key!r} is not callable")


def load_scorers(
    specs: Iterable[ScoreSpec | Mapping[str, Any]],
) -> list[ResolvedScorer]:
    resolved: list[ResolvedScorer] = []
    labels: set[str] = set()

    for raw_spec in specs:
        spec = ScoreSpec.model_validate(raw_spec)
        if spec.name in labels:
            raise ValueError(f"duplicate scorer label {spec.name!r}")
        labels.add(spec.name)

        if spec.key in _BUILTINS:
            _validate_builtin_options(spec.key, spec.options)
            measure = _BUILTINS[spec.key]
        else:
            measure = _plugin_measure(spec.key)

        resolved.append(
            ResolvedScorer(
                name=spec.name,
                key=spec.key,
                direction=spec.direction,
                options=dict(spec.options),
                measure=measure,
            )
        )

    return resolved


def measure_scorers(
    resolved: Iterable[ResolvedScorer],
    evaluator: Any,
    result: EvaluationResult,
) -> dict[str, float]:
    scores: dict[str, float] = {}

    for scorer in resolved:
        value = scorer.measure(evaluator, result, scorer.options)
        try:
            score = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"scorer {scorer.name!r} returned a non-numeric score"
            ) from error
        if not math.isfinite(score):
            raise ValueError(f"scorer {scorer.name!r} returned a non-finite score")
        scores[scorer.name] = score

    return scores


def _pin_classifier(options: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    from huggingface_hub import hf_hub_download

    from .replay import hash_base_directory

    model = options.get("model", _BERT_DEFAULT_MODEL)
    directory = Path(model).expanduser()
    if directory.is_dir():
        return dict(options, model=str(directory)), hash_base_directory(directory)

    revision = options.get("model_revision")
    if revision is None or not re.fullmatch(r"[0-9a-f]{40}", revision):
        config = hf_hub_download(model, "config.json", revision=revision)
        revision = Path(config).parent.name
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Could not resolve an immutable revision for classifier {model!r}")
    return dict(options, model_revision=revision), revision


def prepare_scorers(resolved: list[ResolvedScorer], settings, model) -> list[ResolvedScorer]:
    from .config import DatasetSpecification
    from .utils import load_prompts

    prepared = []
    for scorer in resolved:
        if scorer.key == "bert_classifier":
            options, identity = _pin_classifier(scorer.options)
            options["_classifier_identity"] = identity
            scorer = replace(scorer, options=options)
        if scorer.key in _PROMPT_SCORERS and "prompts" in scorer.options:
            specs = DatasetSpecification.model_validate(scorer.options["prompts"])
            prompts = load_prompts(settings, specs)
            if not prompts:
                raise ValueError(f"Scorer {scorer.name!r} has no prompts")
            if isinstance(specs, list):
                prompt_options = [
                    spec.model_dump(exclude_none=True) for spec in specs
                ]
            else:
                prompt_options = specs.model_dump(exclude_none=True)
            options = dict(scorer.options, _prompts=prompts, prompts=prompt_options)
            if scorer.key == "kl_divergence":
                options["_baseline"] = model.get_logprobs_batched(prompts)
            scorer = replace(scorer, options=options, prompt_group=prompts)
        prepared.append(scorer)
    return prepared
