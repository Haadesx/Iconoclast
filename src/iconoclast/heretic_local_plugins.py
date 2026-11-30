# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .heretic_config import MODIFIER_PATHS, SCORER_PATHS, translate_heretic_config

PluginIdentity = tuple[str, str, str | None]


@dataclass(frozen=True)
class LocalHereticPlugins:
    raw: dict[str, Any]
    allowed: frozenset[PluginIdentity]

    def directions(self) -> list[str]:
        return [
            entry.optimization for entry in self.stock_settings().scorers
            if entry.optimization != "none"
        ]

    def stock_settings(self):
        from heretic.config import InitOnlySettings

        return InitOnlySettings.model_validate(self.raw)

    def sources(self) -> dict[str, str]:
        return {
            name: _source_digest(name)
            for name in sorted({name for _, name, _ in _external_plugins(self.raw, evaluating=False)})
        }


def _source_digest(name: str) -> str:
    if ":" in name:
        filename, _, _ = name.rpartition(":")
        data = Path(filename).expanduser().read_bytes()
    else:
        module, _, _ = name.rpartition(".")
        resolved = find_spec(module)
        if resolved is None or resolved.origin is None:
            raise ValueError(f"Cannot locate the source for Heretic plugin {name!r}")
        if hasattr(resolved.loader, "get_data"):
            data = resolved.loader.get_data(resolved.origin)
        else:
            data = Path(resolved.origin).read_bytes()
    return sha256(data).hexdigest()


def _external_plugins(raw, *, evaluating: bool) -> frozenset[PluginIdentity]:
    configured = set()
    groups = [("scorers", SCORER_PATHS)]
    if not evaluating:
        groups.append(("modifiers", MODIFIER_PATHS))
    for key, builtins in groups:
        entries = raw.get(key, [])
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("plugin"), str) and entry["plugin"] not in builtins:
                name = entry.get("instance_name")
                if name is not None and not isinstance(name, str):
                    raise ValueError(f"{key} plugin instance names must be strings")
                configured.add((key, entry["plugin"], name or None))
    return frozenset(configured)


def translate_local_heretic_settings(
    raw: dict[str, Any], *, allowed: frozenset[PluginIdentity] | None = None,
) -> tuple[dict[str, Any], LocalHereticPlugins | None]:
    evaluating = raw.get("evaluate_model") is not None
    external = _external_plugins(raw, evaluating=evaluating)
    if allowed is not None and external - allowed:
        raise ValueError("Declare the journal's third-party Heretic plugins in the current local configuration")

    native = dict(raw)
    if external:
        # The stock evaluator and modifier own these settings in the plugin workflow.
        native["scorers"] = []
        native.pop("scorer", None)
        native.pop("modifiers", None)
        native.pop("modifier", None)
    elif evaluating and _external_plugins(raw, evaluating=False):
        native["modifiers"] = []
        native.pop("modifier", None)

    settings = translate_heretic_config(native)
    plugins = LocalHereticPlugins(deepcopy(raw), external if allowed is None else allowed) if external else None
    return settings, plugins


def allowed_heretic_plugins(settings) -> frozenset[PluginIdentity]:
    plan = getattr(settings, "_heretic_plugins", None)
    return plan.allowed if plan is not None else frozenset()


def heretic_directions(settings) -> list[str]:
    plan = settings._heretic_plugins
    if plan is not None:
        return plan.directions()
    return [scorer.direction for scorer in settings.scorers if scorer.direction != "report"]


def _open_model(settings):
    from .main import _configure_heretic_batch_and_prefix
    from .model import Model
    from .utils import set_random_seed

    options = settings._heretic_plugins.stock_settings()
    set_random_seed(settings.seed)
    model = Model(settings, defer_lora=True)
    supports_system = model.use_heretic_prompt_rendering()
    _configure_heretic_batch_and_prefix(settings, model, supports_system, [], [])
    options.batch_size = settings.batch_size
    options.response_prefix = settings.response_prefix
    options.model_commit = model.resolved_base_revision or options.model_commit
    return model, options


def _validate_scores(scores):
    for name, score in scores:
        if (
            not math.isfinite(score.value)
            or not isinstance(score.rich_display, str)
            or not isinstance(score.md_display, str)
        ):
            raise ValueError(f"Heretic scorer {name!r} must return a finite value and text displays")
    return scores


def prepare_plugin_objective(settings, raw_settings):
    import torch
    from heretic.evaluator import Evaluator
    from heretic.modifier import load_and_init_modifiers
    from heretic.plugin import Context
    from optuna import TrialPruned

    model, options = _open_model(settings)
    evaluator = Evaluator(options, model)
    _validate_scores(evaluator.baseline_scores)
    entry, = load_and_init_modifiers(options, model)
    modifier = entry.modifier

    def record_settings():
        evaluator.write_settings_to_config()
        modifier.write_settings_to_config("modifier", entry.config.instance_name)
        effective = options.model_dump(mode="json")
        raw_settings.update({key: effective[key] for key in ("model_commit", "scorer", "modifier") if key in effective})

    record_settings()

    @torch.no_grad()
    def objective(trial):
        trial.set_user_attr("index", trial.number + 1)
        try:
            context = Context(options, model)
            parameters = modifier.suggest_parameters(context, trial)
            payload = parameters.to_dict()
            if not isinstance(payload, dict):
                raise ValueError("Heretic modifier parameters must serialize to an object")
            json.dumps(payload, allow_nan=False)
            trial.set_user_attr("parameters", payload)
            modifier.reset_model(context)
            modifier.modify_model(context, parameters)
            scores = _validate_scores(evaluator.get_scores())
            trial.set_user_attr("scores", evaluator.get_paired_score_records(scores))
            return evaluator.get_objective_values(scores)
        except KeyboardInterrupt:
            trial.study.stop()
            raise TrialPruned() from None

    return objective


def restore_plugin_model(settings, parameters):
    from heretic.evaluator import Evaluator
    from heretic.modifier import load_and_init_modifiers
    from heretic.plugin import Context

    model, options = _open_model(settings)
    evaluator = Evaluator(options, model)
    _validate_scores(evaluator.baseline_scores)
    entry, = load_and_init_modifiers(options, model)
    context = Context(options, model)
    entry.modifier.reset_model(context)
    entry.modifier.modify_model(context, entry.modifier.parameters_class.from_dict(parameters))
    return model


def evaluate_plugin_model(settings):
    from heretic.evaluator import Evaluator
    from rich.markup import escape

    from .utils import print

    settings = settings.model_copy()
    model, options = _open_model(settings)
    evaluator = Evaluator(options, model)
    _validate_scores(evaluator.baseline_scores)
    settings.model = settings.evaluate_model
    options.model = settings.model
    model.reset_model()
    for name, score in _validate_scores(evaluator.get_scores()):
        print(f"  * [bold]{escape(name)}:[/] [green]{score.rich_display}[/]")
