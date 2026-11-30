# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors

"""User-installed replacement modifiers, discovered by entry-point name."""

from __future__ import annotations

import math
from collections.abc import Mapping
from importlib.metadata import entry_points
from typing import Any, Callable, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

PLUGIN_GROUP = "iconoclast.modifiers"


def _normalize_json(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where} contains a non-string key")
            normalized[key] = _normalize_json(item, f"{where}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _normalize_json(item, f"{where}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ValueError(f"{where} has unsupported JSON type {type(value).__name__}")


def normalize_parameters(parameters: Any) -> dict[str, Any]:
    """Return a fresh, plain-dict copy that can be journaled as JSON.

    Rejects non-string keys, non-finite numbers, and non-JSON values at any
    nesting depth.
    """

    if not isinstance(parameters, Mapping):
        raise ValueError("modifier parameters must be a JSON object")
    return cast(dict[str, Any], _normalize_json(parameters, "parameters"))


class ModifierSpec(BaseModel):
    """A user-installed modifier selected by its explicit entry-point name."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str = Field(min_length=1)
    rank: int = Field(default=1, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("options")
    @classmethod
    def _json_options(cls, options: Any) -> dict[str, Any]:
        return normalize_parameters(options)


class PreparedModifier(Protocol):
    def suggest(self, trial: Any) -> Mapping[str, Any]: ...

    def apply(self, params: Mapping[str, Any]) -> None: ...


ModifierFactory = Callable[[Any, Any, Any, Mapping[str, Any]], PreparedModifier]


def validate_prepared(prepared: Any, name: str | None = None) -> PreparedModifier:
    """Require the object returned by a modifier factory to support the protocol."""

    missing = [
        method
        for method in ("suggest", "apply")
        if not callable(getattr(prepared, method, None))
    ]
    if missing:
        label = "modifier" if name is None else f"modifier plugin {name!r}"
        raise ValueError(f"{label} is missing callable {', '.join(missing)}")
    return cast(PreparedModifier, prepared)


def load_modifier(spec: ModifierSpec | Mapping[str, Any]) -> ModifierFactory:
    """Resolve an installed ``iconoclast.modifiers`` entry point by exact name.

    The loaded object is a factory called as
    ``factory(model, reference_prompts, contrast_prompts, options)``. Module
    paths are never interpreted.
    """

    spec = ModifierSpec.model_validate(spec)
    matches = [
        entry_point
        for entry_point in entry_points(group=PLUGIN_GROUP)
        if entry_point.name == spec.name
    ]
    if not matches:
        raise ValueError(f"unknown modifier {spec.name!r}")
    if len(matches) > 1:
        raise ValueError(f"ambiguous modifier plugin {spec.name!r}")

    try:
        factory = matches[0].load()
    except Exception as error:
        raise ValueError(f"could not load modifier plugin {spec.name!r}") from error
    if not callable(factory):
        raise ValueError(f"modifier plugin {spec.name!r} is not callable")
    return cast(ModifierFactory, factory)


def prepare_modifier(
    factory: ModifierFactory,
    model: Any,
    reference_prompts: Any,
    contrast_prompts: Any,
    options: Mapping[str, Any] | None = None,
) -> PreparedModifier:
    """Call a loaded factory with normalized options and validate its result."""

    if not callable(factory):
        raise ValueError("modifier factory is not callable")
    prepared = factory(
        model,
        reference_prompts,
        contrast_prompts,
        normalize_parameters({} if options is None else options),
    )
    return validate_prepared(prepared)
