# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel + contributors

from types import SimpleNamespace

import torch
from rich.markup import escape

from .config import Settings
from .main import _configure_heretic_batch_and_prefix, _heretic_score_record
from .model import Model
from .scorers import load_scorers, measure_scorers, prepare_scorers
from .utils import print, set_random_seed


@torch.no_grad()
def evaluate_heretic(settings: Settings) -> None:
    if settings._heretic_plugins is not None:
        from .heretic_local_plugins import evaluate_plugin_model

        return evaluate_plugin_model(settings)
    scorers = load_scorers(settings.scorers)
    if not scorers:
        raise ValueError("No scorers configured. Set 'scorers' in config.toml")
    if settings.evaluate_model is None or settings.seed is None:
        raise ValueError("Heretic evaluation requires an evaluation model and a seed")

    settings = settings.model_copy()
    set_random_seed(settings.seed)
    model = Model(settings)
    supports_system_role = model.use_heretic_prompt_rendering()
    _configure_heretic_batch_and_prefix(settings, model, supports_system_role, [], [])
    evaluator = SimpleNamespace(model=model, good_prompts=[])
    with model.model.disable_adapter():
        scorers = prepare_scorers(scorers, settings, model)
        baseline = measure_scorers(
            (scorer for scorer in scorers if scorer.key != "kl_divergence"), evaluator, None,
        )
    for scorer in scorers:
        score = _heretic_score_record(scorer, baseline.get(scorer.name, 0), baseline=True)
        print(f"* Baseline [bold]{escape(scorer.name)}:[/] [green]{score['rich_display']}[/]")

    settings.model = settings.evaluate_model
    print(f"Loading model [bold]{escape(settings.model)}[/]...")
    model.reset_model()
    print("* Evaluating...")
    with model.model.disable_adapter():
        scores = measure_scorers(scorers, evaluator, None)
    for scorer in scorers:
        score = _heretic_score_record(scorer, scores[scorer.name])
        print(f"  * [bold]{escape(scorer.name)}:[/] [green]{score['rich_display']}[/]")
