# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel + contributors

from pathlib import Path

from questionary import Choice
from rich.text import Text

from .config import BenchmarkSpecification
from .heretic_actions import run_heretic_action
from .heretic_config import _benchmarks, _max_shard_size
from .main import (
    HereticStudyIncomplete,
    JournalSettings,
    _export_atomically,
    create_heretic_journal,
    heretic_journal_results,
    heretic_trial_parameters,
    restore_heretic_model,
    save_model_locally,
)
from .replay import hash_settings, verify_weights
from .utils import empty_cache, print, prompt_path, prompt_select, prompt_text


def _trial_title(trial):
    scores = [
        f"{entry['name']}: {Text.from_markup(entry['score']['rich_display']).plain}"
        for entry in trial.user_attrs.get("scores", ())
    ]
    index = trial.user_attrs.get("index", trial.number + 1)
    return f"[Trial {index:>3}] " + ", ".join(scores)


def _additional_trial_count():
    while True:
        response = prompt_text("How many additional trials do you want to run?")
        if not response:
            return 0
        try:
            count = int(response)
        except ValueError:
            print("[red]Please enter a number.[/]")
            continue
        if count > 0:
            return count
        print("[red]Please enter a number greater than 0.[/]")


def _choose_strategy(strategy):
    return strategy or prompt_select("How do you want to export the model?", [
        Choice("Save or upload a merged model", "merge"),
        Choice("Save or upload a LoRA adapter", "adapter"),
        Choice("Cancel", ""),
    ])


def _model_actions(
    args, settings, raw, parameters, *, interactive, trial=None, checkpoint=None, expected_hashes=None,
):
    model = None
    fixed_action = args.model_action
    returning = trial is not None and args.trial_index is None
    model_type = raw.get("modified_model_type", "modified")
    shard_size = _max_shard_size(
        args.max_shard_size or raw.get("max_shard_size", "5GB"), "max_shard_size",
    )
    while True:
        action = fixed_action or prompt_select(f"What do you want to do with the {model_type} model?", [
            Choice("Save the model to a local folder", "save"),
            Choice("Upload the model to Hugging Face", "upload"),
            Choice("Chat with the model", "chat"),
            Choice("Benchmark the model", "benchmark"),
            Choice("Return to the trial selection menu" if returning else "Exit program", ""),
        ])
        if not action:
            return None
        strategy = None
        try:
            if action == "save":
                destination = args.save_directory or prompt_path("Path to the folder:")
                if not destination:
                    if fixed_action:
                        return None
                    continue
            if action in {"save", "upload"}:
                strategy = _choose_strategy(args.export_strategy)
                if not strategy:
                    if fixed_action:
                        return None
                    continue
            if model is None:
                model = restore_heretic_model(settings, parameters)
            if action == "save":
                def write(temporary):
                    save_model_locally(model, temporary, strategy, max_shard_size=shard_size)
                    if expected_hashes is not None:
                        verify_weights(temporary, expected_hashes)

                result = _export_atomically(Path(destination).expanduser(), write)
            elif action == "upload":
                from .heretic_upload import upload_heretic_model

                upload_heretic_model(
                    model, settings, raw, strategy=strategy, max_shard_size=shard_size,
                    trial=trial, checkpoint=checkpoint, expected_hashes=expected_hashes,
                    interactive=interactive,
                )
                result = None
            else:
                run_heretic_action(model, settings, action, modified_model_type=model_type)
                result = None
            if fixed_action is not None:
                return result
        except Exception as error:
            if fixed_action is not None:
                raise
            print(f"[red]Action failed: {error}[/]")
        finally:
            if strategy == "merge" and model is not None:
                model = None
                empty_cache()


def run_study_menu(args, settings, raw, journal, *, interactive):
    existing = journal.exists()
    action = args.checkpoint_action
    if existing and action is None:
        action = prompt_select("A study journal already exists. What do you want to do?", [
            Choice("Show results or continue the existing study", "continue"),
            Choice("Restart the study", "restart"),
            Choice("Exit program", ""),
        ])
        if not action:
            return None
    try:
        if not existing or action == "restart":
            create_heretic_journal(settings, raw, journal, restart=action == "restart")
        extension_intent = None
        if args.model_action == "upload" and args.upload_repo_id and args.n_additional_trials:
            extension_intent = hash_settings({"upload_repo_id": args.upload_repo_id})
        current, stored, trials = heretic_journal_results(
            journal, settings.model, additional_trials=args.n_additional_trials or 0,
            extension_intent=extension_intent, local_settings=settings,
        )
    except (HereticStudyIncomplete, KeyboardInterrupt):
        if not interactive or args.model_action is not None or not journal.exists():
            raise
        current, stored, trials = heretic_journal_results(
            journal, settings.model, resume=False, local_settings=settings,
        )
        if not trials:
            raise KeyboardInterrupt from None

    while True:
        if args.trial_index is not None:
            if not 0 <= args.trial_index < len(trials):
                raise ValueError(f"Heretic trial index must be between 0 and {len(trials) - 1}")
            selected = trials[args.trial_index]
        else:
            selected = prompt_select("Which trial do you want to use?", [
                *(Choice(_trial_title(trial), trial) for trial in trials),
                Choice("Run additional trials", "continue"),
                Choice("Exit program", ""),
            ])
        if selected is None or selected == "":
            return None
        if selected == "continue":
            count = _additional_trial_count()
            if count:
                try:
                    current, stored, trials = heretic_journal_results(
                        journal, settings.model, additional_trials=count, local_settings=settings,
                    )
                except (HereticStudyIncomplete, KeyboardInterrupt):
                    current, stored, trials = heretic_journal_results(
                        journal, settings.model, resume=False, local_settings=settings,
                    )
            continue

        action_settings = dict(stored, **{
            key: raw[key] for key in raw
            if key.startswith("upload_") or key == "modified_model_type"
        })
        current.benchmarks = settings.benchmarks
        continuation = journal.with_name(f"{journal.stem}.iconoclast.jsonl")
        result = _model_actions(
            args, current, action_settings, heretic_trial_parameters(current, selected),
            interactive=interactive, trial=selected, checkpoint=continuation if continuation.exists() else journal,
        )
        if args.trial_index is not None or args.model_action is not None:
            return result


def run_reproduction_menu(args, recipe, raw, *, interactive, trust_remote_code=False):
    if args.export_strategy is None:
        args.export_strategy = "merge" if recipe.export_format == "merged" else "adapter"
    raw = dict(raw, max_shard_size=recipe.max_shard_size)
    settings = JournalSettings.model_validate(dict(recipe.settings))
    settings.trust_remote_code = trust_remote_code
    if "benchmarks" in raw:
        settings.benchmarks = [
            BenchmarkSpecification.model_validate(benchmark)
            for benchmark in _benchmarks(raw["benchmarks"], "benchmarks")
        ]
    return _model_actions(
        args, settings, raw, recipe.parameters,
        interactive=interactive, expected_hashes=recipe.hashes,
    )
