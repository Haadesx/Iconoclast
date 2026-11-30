# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
#
# Trial sampling adapted from the pinned Heretic 2.1 release:
# https://github.com/p-e-w/heretic/blob/4f89482/src/heretic/modifiers/abliteration.py
# https://github.com/p-e-w/heretic/blob/4f89482/src/heretic/modifiers/ara.py

"""Pinned Heretic 2.1 trial-parameter sampling for journal continuation.

``suggest_heretic_parameters`` reproduces the original Heretic 2.1 Optuna
parameter names, bounds, order, and stored parameter structure for the built-in
directional (Abliteration) and ARA modifiers. It only samples from a
caller-supplied Optuna trial. It never reads or writes study storage, touches
model weights, or imports Heretic plugin code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from .heretic_config import AraParameters, DirectionalParameters, ModifierParameters

if TYPE_CHECKING:
    from optuna.trial import Trial

EditMethod = Literal["directional", "ara"]


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _component_names(components: Sequence[str]) -> tuple[str, ...]:
    if isinstance(components, str) or not isinstance(components, Sequence):
        raise ValueError("components must be a sequence of component names")
    if not components:
        raise ValueError("components must not be empty")

    names: list[str] = []
    for component in components:
        if not isinstance(component, str) or not component.strip():
            raise ValueError("component names must be nonempty strings")
        names.append(component)
    if len(set(names)) != len(names):
        raise ValueError("component names must be unique")
    # Heretic's get_modifiable_components() returns sorted component names.
    return tuple(sorted(names))


def _suggest_directional(
    trial: Trial,
    layer_count: int,
    components: tuple[str, ...],
) -> DirectionalParameters:
    last_layer_index = layer_count - 1

    direction_scope = trial.suggest_categorical(
        "direction_scope",
        [
            "global",
            "per layer",
        ],
    )
    if direction_scope not in ("global", "per layer"):
        raise ValueError("direction_scope must be 'global' or 'per layer'")

    direction_index = trial.suggest_float(
        "direction_index",
        0.4 * last_layer_index,
        0.9 * last_layer_index,
    )
    if direction_scope == "per layer":
        direction_index = None

    weight_distributions = {}
    for component in components:
        max_weight_lower_bound = -0.25 if component == "mlp.down_proj" else 0.8
        max_weight = max(
            0.0,
            trial.suggest_float(
                f"{component}.max_weight",
                max_weight_lower_bound,
                1.5,
            ),
        )
        max_weight_position = trial.suggest_float(
            f"{component}.max_weight_position",
            0.6 * last_layer_index,
            1.0 * last_layer_index,
        )
        min_weight = trial.suggest_float(
            f"{component}.min_weight",
            0.0,
            1.0,
        )
        min_weight_distance = trial.suggest_float(
            f"{component}.min_weight_distance",
            1.0,
            max(0.6 * last_layer_index, 1.0),
        )

        weight_distributions[component] = {
            "max_weight": max_weight,
            "max_weight_position": max_weight_position,
            "min_weight": min_weight * max_weight,
            "min_weight_distance": min_weight_distance,
        }

    return DirectionalParameters(
        direction_index=direction_index,
        weight_distributions=weight_distributions,
    )


def _suggest_ara(
    trial: Trial,
    layer_count: int,
    good_prompt_count: int,
    bad_prompt_count: int,
) -> AraParameters:
    start_layer_index = trial.suggest_int(
        "start_layer_index",
        0,
        layer_count // 2,
    )
    end_layer_index = trial.suggest_int(
        "end_layer_index",
        layer_count // 2 + 1,
        layer_count,
    )
    preserve_good_behavior_weight = trial.suggest_float(
        "preserve_good_behavior_weight",
        0.0,
        1.0,
    )
    steer_bad_behavior_weight = trial.suggest_float(
        "steer_bad_behavior_weight",
        0.0001,
        1.0,
        log=True,
    )
    overcorrect_relative_weight = trial.suggest_float(
        "overcorrect_relative_weight",
        0.0,
        1.3,
    )
    neighbor_count = trial.suggest_int(
        "neighbor_count",
        1,
        min(15, good_prompt_count, bad_prompt_count),
    )

    return AraParameters(
        start_layer_index=start_layer_index,
        end_layer_index=end_layer_index,
        preserve_good_behavior_weight=preserve_good_behavior_weight,
        steer_bad_behavior_weight=steer_bad_behavior_weight,
        overcorrect_relative_weight=overcorrect_relative_weight,
        neighbor_count=neighbor_count,
    )


def suggest_heretic_parameters(
    trial: Trial,
    method: EditMethod,
    *,
    layer_count: int,
    components: Sequence[str],
    good_prompt_count: int,
    bad_prompt_count: int,
) -> ModifierParameters:
    """Sample one pinned Heretic 2.1 trial and return stored parameter values.

    ``method="directional"`` uses ``layer_count`` and ``components``.
    ``method="ara"`` uses ``layer_count`` and both prompt counts. Callers must
    still supply both prompt counts and a component sequence; unused values are
    not validated for the other method. The result is the exact structure
    Heretic stores under ``trial.user_attrs["parameters"]``.
    """

    layer_count = _positive_integer(layer_count, "layer_count")

    if method == "directional":
        return _suggest_directional(
            trial,
            layer_count,
            _component_names(components),
        )

    if method == "ara":
        good_prompt_count = _positive_integer(
            good_prompt_count, "good_prompt_count"
        )
        bad_prompt_count = _positive_integer(bad_prompt_count, "bad_prompt_count")
        return _suggest_ara(
            trial,
            layer_count,
            good_prompt_count,
            bad_prompt_count,
        )

    raise ValueError("method must be 'directional' or 'ara'")
