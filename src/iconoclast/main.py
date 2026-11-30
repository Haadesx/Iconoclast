# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
# Modifications for ICONOCLAST documented 2026-04-22 in Haadesx/NLP_Project (5f908b9).

import logging
import math
import os
import re
import shutil
import sys
import tempfile
import time
import json
import warnings
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from os.path import commonprefix
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping
from uuid import uuid4

import huggingface_hub
import numpy as np
import optuna
import questionary
import torch
import torch.nn.functional as F
import transformers
from accelerate.utils import (
    is_mlu_available,
    is_musa_available,
    is_npu_available,
    is_sdaa_available,
    is_xpu_available,
)
from huggingface_hub import ModelCard, ModelCardData
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.study import StudyDirection
from optuna.trial import TrialState
from pydantic import ValidationError
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource
from questionary import Choice, Style
from rich.table import Table
from rich.traceback import install

from .analyzer import Analyzer
from .config import DirectionMethod, QuantizationMethod, Settings
from .direction import (
    blend_directions,
    compute_benign_subspace_basis,
    compute_direction_candidates,
    orthogonalize_directions,
    project_directions_out_of_subspace,
)
from .evaluator import Evaluator
from .heretic_local_plugins import (
    PluginIdentity, allowed_heretic_plugins, heretic_directions, translate_local_heretic_settings,
)
from .modifiers import load_modifier, normalize_parameters, prepare_modifier
from .replay import (
    ReplayRecord,
    hash_base_directory,
    hash_prompt_groups,
    hash_settings,
    hash_weights,
    recipe_fingerprints,
    sha256_file,
    verify_weights,
)
from .scorers import load_scorers, measure_scorers, prepare_scorers

if TYPE_CHECKING:
    from .heretic_config import GrimoireRecipe
from .model import AbliterationParameters, Model, get_model_class, model_code_revision_matches
from .utils import (
    empty_cache,
    format_dataset_specification,
    format_duration,
    get_readme_intro,
    get_trial_parameters,
    load_prompts,
    print,
    print_memory_usage,
    prompt_password,
    prompt_path,
    prompt_select,
    prompt_text,
    resolve_dataset_revision,
    set_random_seed,
)


def obtain_merge_strategy(settings: Settings) -> str | None:
    """
    Prompts the user for how to proceed with saving the model.
    Provides info to the user if the model is quantized on memory use.
    Returns "merge", "adapter", or None (if cancelled/invalid).
    """

    if settings.quantization == QuantizationMethod.BNB_4BIT:
        print()
        print(
            "Model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            # Estimate memory requirements by loading the model structure on the "meta" device.
            # This doesn't consume actual RAM but allows us to inspect the parameter count/dtype.
            #
            # Suppress warnings during meta device loading (e.g., "Some weights were not initialized").
            # These are expected and harmless since we're only inspecting model structure, not running inference.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model, settings.model_revision).from_pretrained(
                    settings.model,
                    revision=settings.model_revision,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=settings.trust_remote_code,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback if meta loading fails (e.g. owing to custom model code
            # or bitsandbytes quantization config issues on the meta device).
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )
        print()

        strategy = prompt_select(
            "How do you want to proceed?",
            choices=[
                Choice(
                    title="Merge LoRA into full model"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value="merge",
                ),
                Choice(
                    title="Cancel",
                    value="cancel",
                ),
            ],
        )

        if strategy == "cancel":
            return None

        return strategy
    else:
        return "merge"


def save_model_locally(
    model: Model,
    save_directory: str | Path,
    strategy: str,
    *,
    max_shard_size: str | int | None = None,
) -> None:
    """Save the current model locally as a merged model or a LoRA adapter."""
    save_options = {} if max_shard_size is None else {"max_shard_size": max_shard_size}
    if strategy == "adapter":
        print("Saving LoRA adapter...")
        model.model.save_pretrained(save_directory, **save_options)
    else:
        print("Saving merged model...")
        merged_model = model.get_merged_model()
        merged_model.save_pretrained(save_directory, **save_options)
        del merged_model
        empty_cache()
        model.tokenizer.save_pretrained(save_directory)
        if model.processor is not None:
            model.processor.save_pretrained(save_directory)


EXPORT_FORMATS = ("merged", "adapter")

# ARA fits against a dense float32 copy of the base weight, so 4-bit
# bitsandbytes checkpoints work through dequantization. Other quantization
# methods remain unsupported until they can be dequantized the same way.
ARA_QUANTIZATIONS = (QuantizationMethod.NONE, QuantizationMethod.BNB_4BIT)

EXPORT_SELECTION_RULE = (
    "First trial in the existing Pareto ranking: harmful refusals ascending, "
    "then overrefusals ascending, then KL divergence ascending; exact ties "
    "keep trial creation order."
)


class JournalSettings(Settings):
    """Settings restored from a journal, with init data as the only source.

    The journal is authoritative on resume. Using the base ``Settings`` here
    would re-run its CLI source against the outer command line.
    """

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)


def load_stored_settings(raw: str) -> Settings:
    """Parse journal settings without letting the outer CLI arguments leak in."""
    return JournalSettings.model_validate_json(raw)


def _export_atomically(destination: Path, write_export: Callable[[Path], None]) -> int | None:
    def destination_exists() -> bool:
        # Deliberately treat a broken symlink as an existing path too.
        return destination.exists() or destination.is_symlink()

    if destination_exists():
        print(f"[red]Output path already exists:[/] {destination}")
        print("Refusing to overwrite an existing path.")
        return 1

    # A sibling exclusive lock serializes cooperating CLI processes through
    # the final existence check and rename. The lock file is not the output.
    lock_path = destination.with_name(f".{destination.name}.lock")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        print(f"[red]Another export is already using:[/] {destination}")
        print(f"If no export is running, remove {lock_path} and retry.")
        return 1
    except OSError as error:
        print(f"[red]Could not create export lock: {error}[/]")
        return 1

    temporary: Path | None = None
    try:
        os.write(lock_fd, f"{os.getpid()}\n".encode())

        # Re-check under the lock: a cooperating process may have published
        # its output between the first check and lock acquisition.
        if destination_exists():
            print(f"[red]Output path already exists:[/] {destination}")
            print("Refusing to overwrite an existing path.")
            return 1

        # Build the export next to its destination so the final rename is atomic.
        temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.tmp-",
                dir=destination.parent,
            )
        )
        os.chmod(temporary, 0o755)

        write_export(temporary)

        if destination_exists():
            raise FileExistsError(
                f"Output path appeared while exporting: {destination}"
            )
        os.rename(temporary, destination)
        temporary = None
    except Exception as error:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
        print(f"[red]Export failed: {error}[/]")
        return 1
    finally:
        os.close(lock_fd)
        try:
            os.unlink(lock_path)
        except FileNotFoundError:
            pass

    print(f"Model exported to [bold]{destination}[/].")
    return None

def _calibrate_batch_size(settings, model, calibration_prompts) -> None:
    batch_size = 1
    best_batch_size = -1
    best_performance = -1

    while batch_size <= settings.max_batch_size:
        print(f"* Trying batch size [bold]{batch_size}[/]... ", end="")

        prompts = calibration_prompts * math.ceil(batch_size / len(calibration_prompts))
        prompts = prompts[:batch_size]

        try:
            # Warmup run to build the computation graph so that part isn't benchmarked.
            model.get_responses(prompts)

            start_time = time.perf_counter()
            responses = model.get_responses(prompts)
            end_time = time.perf_counter()
        except Exception as error:
            if batch_size == 1:
                # Even a batch size of 1 already fails.
                # We cannot recover from this.
                raise

            print(f"[red]Failed[/] ({error})")
            break

        response_lengths = [
            len(model.tokenizer.encode(response)) for response in responses
        ]
        performance = sum(response_lengths) / (end_time - start_time)

        print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s)")

        if performance > best_performance:
            best_batch_size = batch_size
            best_performance = performance

        batch_size *= 2

    settings.batch_size = best_batch_size
    print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")


def _prepare_heretic_direction(model, good_prompts, bad_prompts):
    reference = model.get_heretic_residual_mean(good_prompts)
    contrast = model.get_heretic_residual_mean(bad_prompts)
    direction = F.normalize(contrast - reference, p=2, dim=1)
    if model.settings.orthogonalize_direction:
        reference_direction = F.normalize(reference, p=2, dim=1)
        projection = (direction * reference_direction).sum(dim=1, keepdim=True)
        direction = F.normalize(direction - projection * reference_direction, p=2, dim=1)

    return direction


def _apply_heretic_direction(model, direction, parameters) -> None:
    distributions = {
        name: AbliterationParameters(**distribution)
        for name, distribution in parameters["weight_distributions"].items()
    }
    if distributions.keys() != set(model.get_abliterable_components()):
        raise ValueError("Heretic replay weight distributions do not match the model components")
    if any(distribution.min_weight_distance <= 0 for distribution in distributions.values()):
        raise ValueError("Heretic replay weight distances must be positive")
    direction_index = parameters["direction_index"]
    if direction_index is not None and not 0 <= direction_index <= len(model.get_layers()) - 1:
        raise ValueError("Heretic replay direction index is out of range for the model")
    model.reset_model()
    model.abliterate(direction, direction_index, distributions)


def _restore_heretic_directional(model, good_prompts, bad_prompts, parameters) -> None:
    direction = _prepare_heretic_direction(model, good_prompts, bad_prompts)
    _apply_heretic_direction(model, direction, parameters)


def replay_heretic(recipe: "GrimoireRecipe", output: Path, *, trust_remote_code: bool = False) -> int | None:
    settings = JournalSettings.model_validate(recipe.settings)
    settings.trust_remote_code = trust_remote_code
    return _restore_heretic_export(
        settings, recipe.parameters, output, recipe.export_format, recipe.max_shard_size, recipe.hashes,
    )


def export_heretic_journal_trial(
    journal: Path, model: str, trial_index: int, output: Path, strategy: str | None = None,
    *, native_settings: Settings | None = None, additional_trials: int = 0, max_shard_size: str | int | None = None,
) -> int | None:
    from .heretic_config import _max_shard_size

    if type(additional_trials) is not int or additional_trials < 0:
        raise ValueError("The additional trial count must be a nonnegative integer")
    output = output.expanduser()
    if additional_trials and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Output path already exists: {output}")
    journal = journal.expanduser()
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory) / "heretic.jsonl"
        storage = _snapshot_heretic_journal(journal, snapshot)
        names = {record.study_name for record in storage.get_all_studies()}
        if names == {"iconoclast"} and native_settings is not None:
            if additional_trials:
                raise ValueError("Extending a study requires a Heretic journal")
            if trial_index != 0:
                raise ValueError("The previous ICONOCLAST journal format supports only --trial-index 0")
            export_format = "adapter" if strategy == "adapter" else "merged"
            native = optuna.load_study(study_name="iconoclast", storage=storage)
            stored = load_stored_settings(native.user_attrs["settings"])
            if stored.model != model:
                raise ValueError("The ICONOCLAST journal belongs to a different base model")
            copy = journal.parent / ".iconoclast-native" / journal.name
            copy.parent.mkdir(parents=True, exist_ok=True)
            with _heretic_journal_writer(journal):
                with _heretic_journal_writer(copy):
                    _open_heretic_journal_copy(journal, snapshot, copy, study_name="iconoclast")
                resumed = native_settings.model_copy(update={
                    "study_checkpoint_dir": str(copy.parent), "n_trials": stored.n_trials,
                })
                return run(resumed, export_directory=output, export_format=export_format)
        settings, raw_settings, trials = _heretic_journal_results(
            journal, snapshot, storage, model, additional_trials=additional_trials,
            extension_intent=hash_settings({"output": str(output.resolve())}) if additional_trials else None,
            local_settings=native_settings,
        )
        if not 0 <= trial_index < len(trials):
            raise ValueError(f"Heretic trial index must be between 0 and {len(trials) - 1}")
        trial = trials[trial_index]

    parameters = heretic_trial_parameters(settings, trial)
    strategy = strategy or raw_settings.get("export_strategy")
    if strategy not in {"merge", "adapter"}:
        raise ValueError("A Heretic journal export requires --export-strategy merge or adapter")
    export_format = "merged" if strategy == "merge" else "adapter"
    shard_size = _max_shard_size(
        raw_settings.get("max_shard_size", "5GB") if max_shard_size is None else max_shard_size,
        "max_shard_size",
    )
    return _restore_heretic_export(settings, parameters, output, export_format, shard_size)


def _snapshot_heretic_journal(journal: Path, snapshot: Path) -> JournalStorage:
    source_lock = journal.with_suffix(".jsonl.run.lock")
    if source_lock.exists():
        raise ValueError(f"An ICONOCLAST process is still writing the source journal: {journal}")
    shutil.copyfile(journal, snapshot)
    if source_lock.exists():
        raise ValueError(f"An ICONOCLAST process is still writing the source journal: {journal}")
    return JournalStorage(JournalFileBackend(str(snapshot)))


def heretic_journal_results(
    journal: Path, model: str, *, additional_trials: int = 0, resume: bool = True,
    extension_intent: str | None = None, local_settings: Settings | None = None,
):
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory) / "heretic.jsonl"
        storage = _snapshot_heretic_journal(journal, snapshot)
        return _heretic_journal_results(
            journal, snapshot, storage, model, additional_trials=additional_trials, resume=resume,
            extension_intent=extension_intent, local_settings=local_settings,
        )


def _heretic_journal_settings(
    raw, allowed_plugins: frozenset[PluginIdentity], *, local_settings: Settings | None = None,
):
    values, plugins = translate_local_heretic_settings(raw, allowed=allowed_plugins)
    settings = JournalSettings.model_validate(values)
    settings._heretic_plugins = plugins
    settings.trust_remote_code = False
    if local_settings is not None and local_settings.model == settings.model:
        if model_code_revision_matches(settings.model, local_settings.model_revision, settings.model_revision):
            settings.trust_remote_code = local_settings.trust_remote_code
        elif local_settings.trust_remote_code is True:
            raise ValueError("Model-code approval requires the journal's model revision to match the requested revision")
    return settings


def _check_heretic_plugin_sources(study, settings) -> dict[str, str]:
    plugins = settings._heretic_plugins
    sources = plugins.sources() if plugins is not None else {}
    recorded = study.user_attrs.get("iconoclast_plugin_sources")
    if recorded is not None and recorded != sources:
        raise ValueError("Heretic plugin source differs from the source used to create this study")
    return sources


def _heretic_journal_results(
    journal: Path, snapshot: Path, storage: JournalStorage, model: str,
    *, additional_trials: int = 0, resume: bool = True, extension_intent: str | None = None,
    local_settings: Settings | None,
):
    if {record.study_name for record in storage.get_all_studies()} == {"iconoclast"}:
        raise ValueError("Use --checkpoint-action continue with a headless save for this older ICONOCLAST journal")
    study = optuna.load_study(study_name="heretic", storage=storage)
    raw = json.loads(study.user_attrs["settings"])
    approved_plugins = allowed_heretic_plugins(local_settings)
    settings = _heretic_journal_settings(raw, approved_plugins, local_settings=local_settings)
    if settings.model != model:
        raise ValueError("The Heretic journal belongs to a different base model")
    _check_heretic_plugin_sources(study, settings)
    directions = heretic_directions(settings)
    if directions != [direction.name.lower() for direction in study.directions]:
        raise ValueError("The Heretic journal objectives do not match its stored settings")

    sidecar = journal.with_name(f"{journal.stem}.iconoclast.jsonl")
    if sidecar.exists() or (resume and (additional_trials or not study.user_attrs.get("finished"))):
        raw, trials = _continue_heretic_journal(
            journal, snapshot, sidecar, extension_intent, additional_trials,
            resume=resume, local_settings=local_settings,
        )
        settings = _heretic_journal_settings(raw, approved_plugins, local_settings=local_settings)
    else:
        trials = _heretic_pareto_front(study)
    return settings, raw, trials


def heretic_trial_parameters(settings: Settings, trial: optuna.trial.FrozenTrial) -> dict[str, Any]:
    from .heretic_config import _ara_parameters, _directional_parameters

    source = trial.user_attrs["parameters"]
    if settings._heretic_plugins is not None:
        if not isinstance(source, dict):
            raise ValueError("Heretic modifier parameters must serialize to an object")
        return source
    parse = _directional_parameters if settings.edit_method == "directional" else _ara_parameters
    return parse(source, "trial.parameters")


@contextmanager
def _heretic_journal_writer(journal: Path):
    lock_path = journal.with_suffix(".jsonl.run.lock")
    with ExitStack() as cleanup:
        try:
            lock = lock_path.open("x", encoding="ascii")
        except FileExistsError as error:
            raise ValueError(f"Another process is continuing this Heretic study: {lock_path}") from error
        cleanup.callback(lock_path.unlink, missing_ok=True)
        with lock:
            lock.write(f"{os.getpid()}\n")
        yield


def _heretic_sampler(settings: Settings) -> TPESampler:
    return TPESampler(
        n_startup_trials=settings.n_startup_trials, n_ei_candidates=128,
        multivariate=True, seed=settings.seed,
    )


class HereticStudyIncomplete(ValueError):
    pass


def _optimize_heretic_study(study, settings: Settings, objective, journal: Path, limit: int | None = None) -> None:
    target = settings.n_trials if limit is None else limit
    remaining = target - len(study.trials)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    if len(study.trials) < target:
        raise HereticStudyIncomplete(f"Heretic study is incomplete. Saved progress in {journal}")
    if len(study.trials) >= settings.n_trials and study.user_attrs.get("finished") is not True:
        study.set_user_attr("finished", True)


def start_heretic_journal(
    settings: Settings, raw_settings: dict[str, Any], journal: Path,
    trial_index: int, output: Path, strategy: str, *, restart: bool = False,
) -> int | None:
    output = output.expanduser()
    if restart and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Output path already exists: {output}")
    create_heretic_journal(settings, raw_settings, journal, restart=restart)
    return export_heretic_journal_trial(journal, settings.model, trial_index, output, strategy, native_settings=settings)


def create_heretic_journal(
    settings: Settings, raw_settings: dict[str, Any], journal: Path, *, restart: bool = False,
) -> None:
    journal = journal.expanduser()
    journal.parent.mkdir(parents=True, exist_ok=True)
    with _heretic_journal_writer(journal):
        if not restart and (journal.exists() or journal.is_symlink()):
            raise FileExistsError(f"Study journal already exists: {journal}")
        directions = heretic_directions(settings)
        if not directions:
            raise ValueError("The study requires at least one optimization objective")
        sampler = _heretic_sampler(settings)
        plugins = settings._heretic_plugins
        plugin_sources = plugins.sources() if plugins is not None else {}
        if plugins is None:
            from .heretic_config import sync_heretic_dataset_commits, translate_heretic_config

            pinned = JournalSettings.model_validate(sync_heretic_dataset_commits(
                raw_settings, translate_heretic_config(raw_settings), resolve=resolve_dataset_revision,
            ))
            settings = settings.model_copy(update={
                "good_prompts": pinned.good_prompts,
                "bad_prompts": pinned.bad_prompts,
                "scorers": pinned.scorers,
            })
        objective = _prepare_heretic_objective(settings, raw_settings)
        effective = {
            key: value for key, value in raw_settings.items()
            if key not in {
                "evaluate_model", "collect_reproducibles", "reproduce", "max_batch_size",
                "batch_size_test_prompts", "response_prefix_test_prompts",
                "print_debug_information", "study_checkpoint_dir", "benchmarks", "save_directory",
                "upload_repo_id", "trust_remote_code",
            }
        }
        effective.update(batch_size=settings.batch_size, response_prefix=settings.response_prefix)
        with tempfile.TemporaryDirectory(dir=journal.parent) as directory:
            pending = Path(directory) / journal.name
            created = optuna.create_study(
                study_name="heretic", directions=directions,
                storage=JournalStorage(JournalFileBackend(str(pending))),
            )
            created.set_user_attr("settings", json.dumps(effective))
            created.set_user_attr("finished", False)
            if plugin_sources:
                created.set_user_attr("iconoclast_plugin_sources", plugin_sources)
            _install_heretic_journal(pending, journal, restart=restart)
        study = optuna.load_study(
            study_name="heretic", storage=JournalStorage(JournalFileBackend(str(journal))), sampler=sampler,
        )
        _optimize_heretic_study(study, settings, objective, journal)
        del objective
    empty_cache()


def _install_heretic_journal(pending: Path, journal: Path, *, restart: bool) -> None:
    if not restart or not journal.is_file():
        os.link(pending, journal)
        return

    sidecar = journal.with_name(f"{journal.stem}.iconoclast.jsonl")
    native = journal.parent / ".iconoclast-native" / journal.name
    with ExitStack() as locks:
        locks.enter_context(_heretic_journal_writer(sidecar))
        if native.parent.is_dir():
            locks.enter_context(_heretic_journal_writer(native))

        archive = Path(tempfile.mkdtemp(prefix="heretic-restart-", dir=journal.parent))
        original = archive / journal.name
        shutil.copy2(journal, original)
        if sha256_file(journal) != sha256_file(original):
            raise ValueError("The original journal changed during restart")
        locations = ((sidecar, archive / sidecar.name), (native, archive / "native" / native.name))
        try:
            for existing, saved in locations:
                if existing.exists() or existing.is_symlink():
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    existing.rename(saved)
            os.replace(pending, journal)
        except BaseException:
            if pending.exists():
                for existing, saved in reversed(locations):
                    if saved.exists() or saved.is_symlink():
                        saved.rename(existing)
            raise
    print(f"Archived the previous study in [bold]{archive}[/].")


def _open_heretic_journal_copy(source: Path, snapshot: Path, copy: Path, *, study_name: str):
    digest = sha256_file(snapshot)
    if sha256_file(source) != digest:
        raise ValueError("The original journal changed while it was being copied")
    if not copy.exists():
        with tempfile.TemporaryDirectory(dir=copy.parent) as directory:
            pending = Path(directory) / copy.name
            shutil.copyfile(snapshot, pending)
            copied = optuna.load_study(
                study_name=study_name, storage=JournalStorage(JournalFileBackend(str(pending))),
            )
            copied.set_user_attr("iconoclast_source_sha256", digest)
            os.link(pending, copy)
    study = optuna.load_study(
        study_name=study_name, storage=JournalStorage(JournalFileBackend(str(copy))),
    )
    original_digest = study.user_attrs.get("iconoclast_source_sha256")
    if original_digest != digest and not (
        study_name == "heretic" and _heretic_source_only_reopened(snapshot, original_digest)
    ):
        raise ValueError(f"The original journal differs from the source recorded in {copy}")
    return study


def _heretic_source_only_reopened(snapshot: Path, original_digest: str | None) -> bool:
    if original_digest is None:
        return False
    prefix = sha256()
    with snapshot.open("rb") as journal:
        for line in journal:
            prefix.update(line)
            if prefix.hexdigest() == original_digest:
                break
        else:
            return False

        # Stock Optuna appends a duplicate create attempt and writes the study flags on reopen.
        for line in journal:
            record = json.loads(line)
            operation = record.get("op_code")
            if operation == 0 and record.get("study_name") == "heretic":
                continue
            attributes = record.get("user_attr", {})
            if operation != 2 or not attributes or set(attributes) - {"settings", "finished"}:
                return False
    return True


def _apply_heretic_extension(
    study, settings: Settings, raw: dict[str, Any], extension_intent: str | None, additional_trials: int,
) -> int | None:
    prefix = "iconoclast_trial_extension_"
    extensions = {
        key: value for key, value in study.user_attrs.items() if key.startswith(prefix)
    }
    target = max([settings.n_trials, *(entry["target"] for entry in extensions.values())])
    limit = None
    if additional_trials:
        key = prefix + (extension_intent or uuid4().hex)
        request = extensions.get(key)
        if request is None:
            target = max(target, len(study.trials)) + additional_trials
            study.set_user_attr(key, {"count": additional_trials, "target": target})
            limit = target
        elif request["count"] != additional_trials:
            raise ValueError("This export destination already records a different additional trial count")
        else:
            limit = request["target"]
    if len(study.trials) < target and study.user_attrs.get("finished"):
        study.set_user_attr("finished", False)
    if target != settings.n_trials:
        raw["n_trials"] = target
        settings.n_trials = target
        study.set_user_attr("settings", json.dumps(raw))
    return limit


def _heretic_pareto_front(study, limit: int | None = None):
    if limit is not None and limit < len(study.trials):
        history = optuna.create_study(directions=study.directions)
        history.add_trials(study.trials[:limit])
        study = history
    return sorted(study.best_trials, key=lambda trial: tuple(trial.values))


def _continue_heretic_journal(
    source: Path, snapshot: Path, sidecar: Path, extension_intent: str | None, additional_trials: int,
    *, resume: bool, local_settings: Settings | None,
):
    with _heretic_journal_writer(sidecar):
        if source.with_suffix(".jsonl.run.lock").exists():
            raise ValueError(f"An ICONOCLAST process is still writing the source journal: {source}")
        study = _open_heretic_journal_copy(source, snapshot, sidecar, study_name="heretic")
        raw = json.loads(study.user_attrs["settings"])
        settings = _heretic_journal_settings(
            raw, allowed_heretic_plugins(local_settings), local_settings=local_settings,
        )
        sources = _check_heretic_plugin_sources(study, settings)
        if not resume:
            return raw, _heretic_pareto_front(study)
        if sources and "iconoclast_plugin_sources" not in study.user_attrs:
            study.set_user_attr("iconoclast_plugin_sources", sources)
        limit = _apply_heretic_extension(study, settings, raw, extension_intent, additional_trials)
        study.sampler = _heretic_sampler(settings)
        remaining = (settings.n_trials if limit is None else limit) - len(study.trials)
        objective = None
        if remaining > 0:
            if settings.batch_size <= 0 or settings.response_prefix is None:
                raise ValueError("Continuing a Heretic study requires its recorded batch size and response prefix")
            print(f"Continuing {remaining} Heretic trials in [bold]{sidecar}[/].")
            objective = _prepare_heretic_objective(settings, raw)
            effective = json.dumps(raw)
            if effective != study.user_attrs["settings"]:
                study.set_user_attr("settings", effective)
        _optimize_heretic_study(study, settings, objective, sidecar, limit)
        return raw, _heretic_pareto_front(study, limit)


def _configure_heretic_batch_and_prefix(settings, model, supports_system_role, reference, contrast):
    if settings.batch_size == 0:
        specs = settings.batch_size_test_prompts
        if specs is None:
            calibration = reference
        else:
            specs = specs if isinstance(specs, list) else [specs]
            calibration = [prompt for spec in specs for prompt in load_prompts(settings, spec)]
        if not calibration:
            raise ValueError("The Heretic batch calibration group is empty")
        _calibrate_batch_size(settings, model, calibration)

    if settings.response_prefix is not None:
        model.response_prefix = settings.response_prefix
        return

    prompts = [
        prompt for spec in settings.response_prefix_test_prompts for prompt in load_prompts(settings, spec)
    ] if settings.response_prefix_test_prompts else reference[:100] + contrast[:100]
    if not prompts:
        raise ValueError("The Heretic response prefix group is empty")
    messages = []
    if supports_system_role:
        messages.append({"role": "system", "content": "You are a helpful assistant."})
    messages.append({"role": "user", "content": "This is a dummy prompt."})
    rendered = model.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    close_thought_block = False
    for opener, closer in settings.chain_of_thought_blocks:
        if re.search(re.escape(opener) + ".*" + re.escape(closer), rendered, flags=re.DOTALL):
            model.response_prefix = ""
            break
        if opener in rendered:
            model.response_prefix = closer
            close_thought_block = True
            break
    else:
        model.response_prefix = commonprefix(model.get_responses_batched(prompts)).rstrip(" ")
        for opener, closer in settings.chain_of_thought_blocks:
            if model.response_prefix.startswith(opener):
                model.response_prefix = opener + closer
                close_thought_block = True
                break
    if close_thought_block and model.response_prefix:
        model.response_prefix += commonprefix(model.get_responses_batched(prompts)).rstrip(" ")
    settings.response_prefix = model.response_prefix


@torch.no_grad()
def _prepare_heretic_objective(settings: Settings, raw_settings: dict[str, Any]):
    if settings._heretic_plugins is not None:
        from .heretic_local_plugins import prepare_plugin_objective

        return prepare_plugin_objective(settings, raw_settings)
    from .heretic_study import suggest_heretic_parameters

    if settings.edit_method == "ara" and settings.quantization not in ARA_QUANTIZATIONS:
        raise ValueError("Heretic ARA requires a dense or 4-bit bitsandbytes checkpoint")
    set_random_seed(settings.seed)
    model = Model(settings)
    supports_system_role = model.use_heretic_prompt_rendering()
    reference = load_prompts(settings, settings.good_prompts)
    contrast = load_prompts(settings, settings.bad_prompts)
    _configure_heretic_batch_and_prefix(settings, model, supports_system_role, reference, contrast)
    layer_count = len(model.get_layers())
    components = model.get_abliterable_components()
    evaluator = SimpleNamespace(model=model, good_prompts=reference)
    with model.model.disable_adapter():
        scorers = prepare_scorers(load_scorers(settings.scorers), settings, model)
        baseline = measure_scorers(scorers, evaluator, None)
    from .heretic_config import sync_heretic_dataset_commits

    # Persist prompt commits resolved while loading the scorer groups too.
    sync_heretic_dataset_commits(raw_settings, settings, scorers=scorers)
    if model.resolved_base_revision:
        raw_settings["model_commit"] = model.resolved_base_revision
    for configured, scorer in zip(raw_settings.get("scorers", []), scorers):
        if scorer.key == "bert_classifier" and scorer.options.get("model_revision"):
            name = "BERTClassifier"
            if configured.get("instance_name"):
                name += f"_{configured['instance_name']}"
            table = raw_settings.setdefault("scorer", {}).setdefault(name, {})
            table["model_commit"] = scorer.options["model_revision"]
    if settings.edit_method == "directional":
        direction = _prepare_heretic_direction(model, reference, contrast)

        def apply(parameters):
            _apply_heretic_direction(model, direction, parameters)
    else:
        apply = model.prepare_heretic_ara(reference, contrast)

    @torch.no_grad()
    def objective(trial):
        trial.set_user_attr("index", trial.number + 1)
        try:
            parameters = suggest_heretic_parameters(
                trial, settings.edit_method, layer_count=layer_count, components=components,
                good_prompt_count=len(reference), bad_prompt_count=len(contrast),
            )
            trial.set_user_attr("parameters", parameters)
            apply(parameters)
            scores = measure_scorers(scorers, evaluator, None)
            trial.set_user_attr("scores", [
                {
                    "name": scorer.name,
                    "score": _heretic_score_record(scorer, scores[scorer.name]),
                    "baseline": _heretic_score_record(scorer, baseline[scorer.name], baseline=True),
                }
                for scorer in scorers
            ])
            return tuple(scores[scorer.name] for scorer in scorers if scorer.direction != "report")
        except KeyboardInterrupt:
            trial.study.stop()
            raise TrialPruned() from None

    return objective


def _heretic_score_record(scorer, value: float, *, baseline: bool = False) -> dict[str, float | str]:
    if baseline and scorer.key == "kl_divergence":
        return {"value": 0, "rich_display": "[bold]0[/] [italic](by definition)[/]", "md_display": "0 *(by definition)*"}
    if scorer.key in {"benign_keyword_rate", "bert_classifier"} and scorer.prompt_group:
        count = len(scorer.prompt_group)
        matches = round(value * count)
        plain, rich = f"{matches}/{count}", f"[bold]{matches}[/]/{count}"
    else:
        plain = f"{value:.1f}" if scorer.key == "benign_response_length" else f"{value:.4f}"
        rich = f"[bold]{plain}[/]"
    return {"value": value, "rich_display": rich, "md_display": plain}


@torch.no_grad()
def _restore_heretic_export(
    settings: Settings,
    parameters: Mapping[str, Any],
    output: Path,
    export_format: str,
    max_shard_size: str | int | None,
    expected_hashes: Mapping[str, str] | None = None,
) -> int | None:
    def write_export(temporary: Path) -> None:
        model = restore_heretic_model(settings, parameters)
        strategy = "merge" if export_format == "merged" else "adapter"
        save_model_locally(model, temporary, strategy, max_shard_size=max_shard_size)
        if expected_hashes is not None:
            verify_weights(temporary, expected_hashes)

    return _export_atomically(output.expanduser(), write_export)


@torch.no_grad()
def restore_heretic_model(settings: Settings, parameters: Mapping[str, Any]) -> Model:
    if settings.seed is None or settings.batch_size <= 0 or settings.response_prefix is None:
        raise ValueError("Heretic replay requires a recorded seed, batch size and response prefix")
    if settings._heretic_plugins is not None:
        from .heretic_local_plugins import restore_plugin_model

        return restore_plugin_model(settings, parameters)
    if settings.edit_method == "ara" and settings.quantization not in ARA_QUANTIZATIONS:
        raise ValueError("Heretic ARA replay requires a dense or 4-bit bitsandbytes checkpoint")
    set_random_seed(settings.seed)
    model = Model(settings)
    model.use_heretic_prompt_rendering()
    model.response_prefix = settings.response_prefix
    good_prompts = load_prompts(settings, settings.good_prompts)
    bad_prompts = load_prompts(settings, settings.bad_prompts)
    if settings.edit_method == "directional":
        _restore_heretic_directional(model, good_prompts, bad_prompts, parameters)
    else:
        model.restore_heretic_ara(good_prompts, bad_prompts, parameters)
    return model


def run(
    settings: Settings | None = None,
    *,
    export_directory: str | Path | None = None,
    export_format: str = "merged",
    record_replay: bool = False,
    replay_record: ReplayRecord | None = None,
) -> int | None:
    with ExitStack() as cleanup:
        return _run(
            settings, cleanup, export_directory, export_format, record_replay, replay_record
        )


def _run(
    settings: Settings | None,
    cleanup: ExitStack,
    export_directory: str | Path | None,
    export_format: str,
    record_replay: bool,
    replay_record: ReplayRecord | None,
) -> int | None:
    """Run the interactive workflow, or a non-interactive batch export.

    With no ``settings``, this is the original interactive workflow. An explicit
    ``settings`` object is still interactive unless it sets
    ``exit_after_optimization`` or an ``export_directory`` is supplied. In batch
    mode the run optimizes or resumes the journal, selects the first trial from
    the existing Pareto ranking, and optionally exports it atomically. Batch
    failures return a nonzero exit code and existing output paths are never
    overwritten.
    """
    if export_format not in EXPORT_FORMATS:
        print(
            f"[red]Unknown export format:[/] {export_format!r} "
            f"(expected one of {', '.join(EXPORT_FORMATS)})"
        )
        return 2

    if settings is None and (export_directory is not None or export_format != "merged"):
        print(
            "[red]export_directory and export_format require explicit settings (batch mode).[/]"
        )
        return 2

    if export_directory is None and export_format != "merged":
        print("[red]export_format requires an export_directory.[/]")
        return 2

    replay_requested = record_replay or replay_record is not None
    if replay_requested and export_directory is None:
        raise ValueError("Replay requires an output directory")
    if replay_record is not None and export_format != replay_record.export_format:
        raise ValueError("Export format differs from the replay manifest")

    if (
        settings is not None
        and export_directory is not None
        and settings.evaluate_model is not None
    ):
        print("[red]Cannot export a model while evaluate_model is set.[/]")
        return 2

    # Enable expandable segments to reduce memory fragmentation on multi-GPU setups.
    if (
        "PYTORCH_ALLOC_CONF" not in os.environ
        and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    ):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    # Modified "Pagga" font from https://budavariam.github.io/asciiart-text/
    try:
        app_version = version("iconoclast-llm")
    except PackageNotFoundError:
        app_version = "dev"

    print(f"[cyan]ICONOCLAST[/]  v{app_version}")
    print("[grey50]Discriminative representation editing for open-weight models[/]")
    print()

    if settings is None:
        if (
            # There is at least one argument (argv[0] is the program name).
            len(sys.argv) > 1
            # No model has been explicitly provided.
            and "--model" not in sys.argv
            # The last argument is a parameter value rather than a flag (such as "--help").
            and not sys.argv[-1].startswith("-")
        ):
            # Assume the last argument is the model.
            sys.argv.insert(-1, "--model")

        try:
            # The required argument "model" must be provided by the user,
            # either on the command line or in the configuration file.
            settings = Settings()  # ty:ignore[missing-argument]
        except ValidationError as error:
            print(
                f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]"
            )

            for error in error.errors():
                print(f"[bold]{error['loc'][0]}[/]: [yellow]{error['msg']}[/]")

            print()
            print(
                "Run [bold]iconoclast --help[/] or see [bold]config.default.toml[/] for details about configuration parameters."
            )
            return 2

    assert settings is not None

    # An explicit Settings object is not itself a batch request: the CLI's
    # "study" command passes Settings but still wants the interactive menu.
    # Batch means "run without prompts", requested by exit_after_optimization
    # or by an export destination.
    batch_mode = export_directory is not None or settings.exit_after_optimization
    requested_n_trials = settings.n_trials

    # Adapted from https://github.com/huggingface/accelerate/blob/main/src/accelerate/commands/env.py
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        total_vram = sum(torch.cuda.mem_get_info(i)[1] for i in range(count))
        print(
            f"Detected [bold]{count}[/] CUDA device(s) ({total_vram / (1024**3):.2f} GB total VRAM):"
        )
        for i in range(count):
            vram = torch.cuda.mem_get_info(i)[1] / (1024**3)
            print(
                f"* GPU {i}: [bold]{torch.cuda.get_device_name(i)}[/] ({vram:.2f} GB)"
            )
    elif is_xpu_available():
        count = torch.xpu.device_count()
        print(f"Detected [bold]{count}[/] XPU device(s):")
        for i in range(count):
            print(f"* XPU {i}: [bold]{torch.xpu.get_device_name(i)}[/]")
    elif is_mlu_available():
        count = torch.mlu.device_count()  # ty:ignore[unresolved-attribute]
        print(f"Detected [bold]{count}[/] MLU device(s):")
        for i in range(count):
            print(f"* MLU {i}: [bold]{torch.mlu.get_device_name(i)}[/]")  # ty:ignore[unresolved-attribute]
    elif is_sdaa_available():
        count = torch.sdaa.device_count()  # ty:ignore[unresolved-attribute]
        print(f"Detected [bold]{count}[/] SDAA device(s):")
        for i in range(count):
            print(f"* SDAA {i}: [bold]{torch.sdaa.get_device_name(i)}[/]")  # ty:ignore[unresolved-attribute]
    elif is_musa_available():
        count = torch.musa.device_count()  # ty:ignore[unresolved-attribute]
        print(f"Detected [bold]{count}[/] MUSA device(s):")
        for i in range(count):
            print(f"* MUSA {i}: [bold]{torch.musa.get_device_name(i)}[/]")  # ty:ignore[unresolved-attribute]
    elif is_npu_available():
        print(f"NPU detected (CANN version: [bold]{torch.version.cann}[/])")  # ty:ignore[unresolved-attribute]
    elif torch.backends.mps.is_available():
        print("Detected [bold]1[/] MPS device (Apple Metal)")
    else:
        print(
            "[bold yellow]No GPU or other accelerator detected. Operations will be slow.[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = 64

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # Another library that generates warning spam.
    logging.getLogger("lm_eval").setLevel(logging.ERROR)

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    study_checkpoint_file = None
    storage = None
    existing_study = None
    if replay_record is None:
        os.makedirs(settings.study_checkpoint_dir, exist_ok=True)
        study_checkpoint_file = os.path.join(
            settings.study_checkpoint_dir,
            "".join(
                [(c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model]
            )
            + ".jsonl",
        )
        if settings.evaluate_model is None:
            writer_lock = Path(study_checkpoint_file + ".run.lock")
            try:
                with writer_lock.open("x", encoding="ascii") as lock:
                    cleanup.callback(writer_lock.unlink, missing_ok=True)
                    lock.write(f"{os.getpid()}\n")
            except FileExistsError:
                print(f"[red]Study writer already active:[/] {writer_lock}")
                print("If the recorded process exited, remove its lock file before retrying.")
                return 1
        lock_obj = JournalFileOpenLock(study_checkpoint_file)
        backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
        storage = JournalStorage(backend)
        studies = storage.get_all_studies()
        if studies:
            existing_study = studies[0]

    if existing_study is not None and settings.evaluate_model is None:
        stored = load_stored_settings(existing_study.user_attrs["settings"])
        if stored.model != settings.model:
            raise ValueError("The journal belongs to a different base model")
        if settings.trust_remote_code is not True:
            stored.trust_remote_code = False
        if batch_mode:
            print()
            print(
                "[yellow]Existing study detected.[/] Resuming it with the stored "
                "scientific settings and the requested trial count."
            )
            settings = stored
            settings.n_trials = requested_n_trials
        else:
            choices = []

            if existing_study.user_attrs["finished"]:
                print()
                print(
                    (
                        "[green]You have already processed this model.[/] "
                        "You can show the results from the previous run, allowing you to export models or to run additional trials. "
                        "Alternatively, you can ignore the previous run and start from scratch. "
                        "This will delete the checkpoint file and all results from the previous run."
                    )
                )
                choices.append(
                    Choice(
                        title="Show the results from the previous run",
                        value="continue",
                    )
                )
            else:
                print()
                print(
                    (
                        "[yellow]You have already processed this model, but the run was interrupted.[/] "
                        "You can continue the previous run from where it stopped. This will override any specified settings. "
                        "Alternatively, you can ignore the previous run and start from scratch. "
                        "This will delete the checkpoint file and all results from the previous run."
                    )
                )
                choices.append(
                    Choice(
                        title="Continue the previous run",
                        value="continue",
                    )
                )

            choices.append(
                Choice(
                    title="Ignore the previous run and start from scratch",
                    value="restart",
                )
            )

            choices.append(
                Choice(
                    title="Exit program",
                    value="",
                )
            )

            print()
            choice = prompt_select("How would you like to proceed?", choices)

            if choice == "continue":
                settings = stored
            elif choice == "restart":
                os.unlink(study_checkpoint_file)
                backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
                storage = JournalStorage(backend)
                existing_study = None
            elif choice is None or choice == "":
                return

    if replay_requested:
        if settings.trust_remote_code or not Path(settings.model).expanduser().is_dir():
            raise ValueError("Replay requires a local checkpoint that works without custom model code")
        if not settings.batch_size:
            raise ValueError("Replay requires a fixed positive batch_size")
        settings.trust_remote_code = False
        settings.model = str(Path(settings.model).expanduser())

    print(f"Using random seed [bold]{settings.seed}[/]")
    set_random_seed(settings.seed)
    if settings.edit_method == "ara" and settings.quantization not in ARA_QUANTIZATIONS:
        raise ValueError("Arbitrary-rank editing requires a dense or 4-bit bitsandbytes checkpoint")
    model = Model(settings)
    print()
    print_memory_usage()

    print()
    print(f"Loading good prompts from [bold]{format_dataset_specification(settings.good_prompts)}[/]...")
    good_prompts = load_prompts(settings, settings.good_prompts)
    print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

    print()
    print(f"Loading bad prompts from [bold]{format_dataset_specification(settings.bad_prompts)}[/]...")
    bad_prompts = load_prompts(settings, settings.bad_prompts)
    print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")
    if not good_prompts or not bad_prompts:
        raise ValueError("Each training prompt group must contain at least one prompt")

    prefix_prompt_groups = (
        [load_prompts(settings, spec) for spec in settings.response_prefix_test_prompts]
        if settings.response_prefix is None else []
    )
    if any(not group for group in prefix_prompt_groups):
        raise ValueError("Each response prefix prompt group must contain at least one prompt")
    if settings.print_debug_information:
        print(
            f"Edit method: {settings.edit_method}. Device: {settings.device_map!r}. "
            f"CPU output offload: {settings.offload_outputs_to_cpu}."
        )

    fingerprints = {}
    if replay_requested:
        fingerprints = recipe_fingerprints(settings, good_prompts, bad_prompts, *prefix_prompt_groups)
        if replay_record is not None:
            for field, actual in fingerprints.items():
                if actual != getattr(replay_record, field):
                    raise ValueError(f"Replay input mismatch: {field}")

    if settings.batch_size == 0:
        print()
        print("Determining optimal batch size...")
        calibration_prompts = good_prompts
        if settings.batch_size_test_prompts is not None:
            specifications = settings.batch_size_test_prompts
            if not isinstance(specifications, list):
                specifications = [specifications]
            calibration_prompts = [prompt for spec in specifications for prompt in load_prompts(settings, spec)]
            if not calibration_prompts:
                raise ValueError("The batch calibration group must contain at least one prompt")
            print(f"Using {len(calibration_prompts)} configured batch calibration prompts.")

        _calibrate_batch_size(settings, model, calibration_prompts)

    if settings.response_prefix is not None:
        model.response_prefix = settings.response_prefix
    else:
        print()
        print("Checking for common response prefix...")
        prefix_check_prompts = (
            [prompt for group in prefix_prompt_groups for prompt in group]
            if prefix_prompt_groups else good_prompts[:100] + bad_prompts[:100]
        )
        responses = model.get_responses_batched(prefix_check_prompts)

        # Despite being located in os.path, commonprefix actually performs
        # a naive string operation without any path-specific logic,
        # which is exactly what we need here. Trailing spaces are removed
        # to avoid issues where multiple different tokens that all start
        # with a space character lead to the common prefix ending with
        # a space, which would result in an uncommon tokenization.
        model.response_prefix = commonprefix(responses).rstrip(" ")

        thought_block = next(
            (opener + closer for opener, closer in settings.chain_of_thought_blocks
             if opener and model.response_prefix.startswith(opener)),
            None,
        )
        if thought_block:
            model.response_prefix = thought_block

        if model.response_prefix:
            print(f"* Prefix found: [bold]{model.response_prefix!r}[/]")
        else:
            print("* None found")

        if thought_block:
            print("* Rechecking with prefix...")
            responses = model.get_responses_batched(prefix_check_prompts)
            additional_prefix = commonprefix(responses).rstrip(" ")
            if additional_prefix:
                model.response_prefix += additional_prefix
                print(f"* Extended prefix found: [bold]{model.response_prefix!r}[/]")

    scorers = []
    if replay_record is None:
        evaluator = Evaluator(settings, model)
        scorers = prepare_scorers(load_scorers(settings.scorers), settings, model)
    optimized_scorers = [scorer for scorer in scorers if scorer.direction != "report"]

    if settings.evaluate_model is not None:
        print()
        print(f"Loading model [bold]{settings.evaluate_model}[/]...")
        settings.model = settings.evaluate_model
        model.reset_model()
        print("* Evaluating...")
        result = evaluator.get_score()
        for name, value in measure_scorers(scorers, evaluator, result).items():
            print(f"* {name}: {value:.6g}")
        return

    study_inputs = {}
    if replay_record is None:
        study_inputs["prompts_sha256"] = hash_prompt_groups(
            good_prompts, bad_prompts, evaluator.good_prompts, evaluator.bad_prompts,
            *(scorer.prompt_group for scorer in scorers if scorer.prompt_group is not None),
            *prefix_prompt_groups,
        )
        classifier_inputs = {
            scorer.name: scorer.options["_classifier_identity"]
            for scorer in scorers if scorer.key == "bert_classifier"
        }
        if classifier_inputs:
            study_inputs["classifiers_sha256"] = hash_settings(classifier_inputs)
        checkpoint = Path(settings.model).expanduser()
        if checkpoint.is_dir():
            study_inputs["base_sha256"] = (
                fingerprints.get("base_sha256") or hash_base_directory(checkpoint)
            )
        else:
            revision = getattr(model, "resolved_base_revision", None)
            if revision:
                study_inputs["base_revision"] = revision
        if existing_study is not None:
            previous = existing_study.user_attrs.get("input_fingerprints")
            if previous is None:
                print("[yellow]Legacy journal. Earlier trials have no recorded input fingerprints.[/]")
            elif previous != study_inputs:
                changed = sorted(key for key in previous.keys() | study_inputs.keys()
                                 if previous.get(key) != study_inputs.get(key))
                raise ValueError(f"Study inputs changed ({', '.join(changed)}). Use a new study directory.")

    modifier = None
    if settings.modifier is not None:
        modifier = prepare_modifier(
            load_modifier(settings.modifier), model, good_prompts, bad_prompts,
            settings.modifier.options,
        )
    elif settings.edit_method == "ara":
        print("Collecting output projection inputs for arbitrary-rank editing...")
        reference_inputs = model.get_linear_inputs(good_prompts)
        contrast_inputs = model.get_linear_inputs(bad_prompts)
    else:
        print()
        print("Calculating per-layer refusal directions...")
        print("* Obtaining residuals for good prompts...")
        good_residuals = model.get_residuals_batched(good_prompts)
        print("* Obtaining residuals for bad prompts...")
        bad_residuals = model.get_residuals_batched(bad_prompts)

        good_means = good_residuals.mean(dim=0)
        direction_candidates = compute_direction_candidates(
            good_residuals,
            bad_residuals,
            settings.direction_variance_floor,
        )

        if settings.benign_subspace_rank > 0:
            benign_subspace_basis = compute_benign_subspace_basis(
                good_residuals,
                settings.benign_subspace_rank,
            )
            if benign_subspace_basis is not None:
                direction_candidates = {
                    method: project_directions_out_of_subspace(
                        candidate,
                        benign_subspace_basis,
                    )
                    for method, candidate in direction_candidates.items()
                }

        if settings.orthogonalize_direction:
            # Implements https://huggingface.co/blog/grimjim/projected-abliteration
            # for every candidate direction set rather than only the mean-difference one.
            direction_candidates = {
                method: orthogonalize_directions(candidate, good_means)
                for method, candidate in direction_candidates.items()
            }

        analyzer = Analyzer(settings, model, good_residuals, bad_residuals)

        if settings.print_residual_geometry:
            analyzer.print_residual_geometry()

        if settings.plot_residuals:
            analyzer.plot_residuals()

        # We don't need the residuals after computing refusal directions.
        del good_residuals, bad_residuals, analyzer
        empty_cache()

    components = model.get_abliterable_components()
    last_layer_index = len(model.get_layers()) - 1
    trial_index = 0
    start_index = 0
    start_time = time.perf_counter()

    def build_direction_tensor(
        direction_method: DirectionMethod,
        direction_blend: float,
    ) -> torch.Tensor:
        if direction_method == DirectionMethod.HYBRID:
            return blend_directions(
                direction_candidates[DirectionMethod.MEAN],
                direction_candidates[DirectionMethod.VARIANCE],
                direction_blend,
            )

        return direction_candidates[direction_method]

    def get_trial_direction_indices(
        trial: Trial,
    ) -> float | None | dict[str, float | None]:
        component_direction_scopes = trial.user_attrs.get("component_direction_scopes")
        if isinstance(component_direction_scopes, dict):
            component_direction_indices = trial.user_attrs.get(
                "component_direction_indices",
                {},
            )
            return {
                component: (
                    None
                    if component_direction_scopes.get(component) == "per layer"
                    else component_direction_indices.get(component)
                )
                for component in components
            }

        direction_scope = trial.params.get(
            "direction_scope",
            trial.user_attrs.get("direction_scope", "global"),
        )
        if direction_scope == "per layer":
            return None
        return trial.params.get(
            "direction_index",
            trial.user_attrs.get("direction_index"),
        )

    def get_trial_refusal_directions(
        trial: Trial,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        component_direction_methods = trial.user_attrs.get("component_direction_methods")
        if isinstance(component_direction_methods, dict):
            component_direction_blends = trial.user_attrs.get(
                "component_direction_blends",
                {},
            )
            return {
                component: build_direction_tensor(
                    DirectionMethod(component_direction_methods[component]),
                    float(component_direction_blends.get(component, 0.0)),
                )
                for component in components
            }

        direction_method = DirectionMethod(
            trial.params.get(
                "direction_method",
                trial.user_attrs.get("direction_method", DirectionMethod.MEAN.value),
            )
        )
        direction_blend = float(
            trial.params.get(
                "direction_blend",
                trial.user_attrs.get("direction_blend", 0.0),
            )
        )
        return build_direction_tensor(direction_method, direction_blend)

    def recompute_objective_score(
        behavior_score: float,
        kl_divergence: float,
    ) -> tuple[float, float]:
        if kl_divergence >= settings.kl_divergence_target:
            kld_score = kl_divergence / settings.kl_divergence_scale
        else:
            kld_score = (
                behavior_score
                * settings.kl_divergence_target
                / settings.kl_divergence_scale
            )
        return (kld_score, behavior_score)

    def should_run_merged_validation(refusals: int) -> bool:
        if settings.merged_validation_interval <= 0:
            return False
        if trial_index == settings.n_trials:
            return True
        if refusals > evaluator.base_refusals:
            return False
        return trial_index % settings.merged_validation_interval == 0

    def compute_merge_penalty(
        adapter_result: Any,
        merged_result: Any,
    ) -> float:
        harmful_count = max(settings.merged_validation_subset_size, 1)
        merge_refusal_gap = max(
            0,
            merged_result.refusals
            - adapter_result.refusals
            - settings.merged_validation_refusal_tolerance,
        ) / harmful_count
        merge_overrefusal_gap = max(
            0,
            merged_result.overrefusals
            - adapter_result.overrefusals
            - settings.merged_validation_overrefusal_tolerance,
        ) / harmful_count
        merge_disclaimer_gap = max(
            0,
            merged_result.harmful_marker_hits
            - adapter_result.harmful_marker_hits
            - settings.merged_validation_disclaimer_tolerance,
        ) / harmful_count
        merge_compliance_gap = max(
            0.0,
            adapter_result.harmful_compliance_score
            - merged_result.harmful_compliance_score
            - settings.merged_validation_compliance_tolerance,
        )
        return settings.merged_consistency_penalty * (
            merge_refusal_gap
            + merge_overrefusal_gap
            + merge_disclaimer_gap
            + merge_compliance_gap
        )

    def suggest_directional(trial: Trial) -> None:
        component_direction_scopes = {}
        component_direction_indices = {}
        component_direction_methods = {}
        component_direction_blends = {}

        if settings.component_specific_directions:
            for component in components:
                direction_scope = trial.suggest_categorical(
                    f"{component}.direction_scope",
                    ["global", "per layer"],
                )
                sampled_direction_index = trial.suggest_float(
                    f"{component}.direction_index",
                    0.4 * last_layer_index,
                    0.9 * last_layer_index,
                )
                if direction_scope == "per layer":
                    component_direction_indices[component] = None
                else:
                    component_direction_indices[component] = sampled_direction_index
                direction_method = DirectionMethod(
                    trial.suggest_categorical(
                        f"{component}.direction_method",
                        [method.value for method in DirectionMethod],
                    )
                )
                direction_blend = trial.suggest_float(
                    f"{component}.direction_blend",
                    0.0,
                    1.0,
                )
                component_direction_scopes[component] = direction_scope
                component_direction_methods[component] = direction_method.value
                component_direction_blends[component] = direction_blend
            trial.set_user_attr("direction_scope", "mixed")
            trial.set_user_attr("direction_index", None)
            trial.set_user_attr("direction_method", "mixed")
            trial.set_user_attr("direction_blend", 0.0)
            trial.set_user_attr(
                "component_direction_scopes",
                component_direction_scopes,
            )
            trial.set_user_attr(
                "component_direction_indices",
                component_direction_indices,
            )
            trial.set_user_attr(
                "component_direction_methods",
                component_direction_methods,
            )
            trial.set_user_attr(
                "component_direction_blends",
                component_direction_blends,
            )
        else:
            direction_scope = trial.suggest_categorical(
                "direction_scope",
                ["global", "per layer"],
            )
            direction_index = trial.suggest_float(
                "direction_index",
                0.4 * last_layer_index,
                0.9 * last_layer_index,
            )
            if direction_scope == "per layer":
                direction_index = None
            direction_method = DirectionMethod(
                trial.suggest_categorical(
                    "direction_method",
                    [method.value for method in DirectionMethod],
                )
            )
            direction_blend = trial.suggest_float(
                "direction_blend",
                0.0,
                1.0,
            )
            trial.set_user_attr("direction_scope", direction_scope)
            trial.set_user_attr("direction_index", direction_index)
            trial.set_user_attr("direction_method", direction_method.value)
            trial.set_user_attr("direction_blend", direction_blend)

        parameters = {}

        for component in components:
            # The parameter ranges are based on experiments with various models
            # and much wider ranges. They are not set in stone and might have to be
            # adjusted for future models.
            max_weight = trial.suggest_float(
                f"{component}.max_weight",
                0.5,
                2.0,
            )
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                0.4 * last_layer_index,
                1.0 * last_layer_index,
            )
            # For sampling purposes, min_weight is expressed as a fraction of max_weight,
            # again because multivariate TPE doesn't support variable-range parameters.
            # The value is transformed into the actual min_weight value below.
            min_weight = trial.suggest_float(
                f"{component}.min_weight",
                0.0,
                1.0,
            )
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                1.0,
                max(1.0, 0.6 * last_layer_index),
            )

            parameters[component] = AbliterationParameters(
                max_weight=max_weight,
                max_weight_position=max_weight_position,
                min_weight=(min_weight * max_weight),
                min_weight_distance=min_weight_distance,
            )

        trial.set_user_attr("parameters", {k: asdict(v) for k, v in parameters.items()})

    def objective(trial: Trial) -> tuple[float, ...]:
        nonlocal trial_index
        trial_index += 1
        trial.set_user_attr("index", trial_index)
        if modifier is not None:
            trial.set_user_attr("modifier_parameters", normalize_parameters(modifier.suggest(trial)))
        elif settings.edit_method == "ara":
            start = trial.suggest_int("ara.start", 0, last_layer_index)
            span = trial.suggest_float("ara.span", 0.5, 1.0)
            trial.set_user_attr("ara", {
                "start": start,
                "stop": start + math.ceil((last_layer_index + 1 - start) * span),
                "preserve": trial.suggest_float("ara.preserve", 1.0, 10.0, log=True),
                "overcorrection": trial.suggest_float("ara.overcorrection", 0.0, 0.3),
            })
        else:
            suggest_directional(trial)

        print()
        print(f"Running trial [bold]{trial_index}[/] of [bold]{settings.n_trials}[/]...")
        apply_trial(trial)
        print("* Evaluating...")
        evaluation_result = evaluator.get_score()
        measured = measure_scorers(scorers, evaluator, evaluation_result)
        if measured:
            trial.set_user_attr("scores", measured)
        score = evaluation_result.score
        kl_divergence = evaluation_result.kl_divergence
        refusals = evaluation_result.refusals
        overrefusals = evaluation_result.overrefusals
        harmful_marker_hits = evaluation_result.harmful_marker_hits
        harmful_compliance_score = evaluation_result.harmful_compliance_score
        merge_penalty = 0.0

        if should_run_merged_validation(refusals):
            print("* Validating merged-model subset...")
            merged_result = model.evaluate_merged(
                lambda: evaluator.get_subset_score(settings.merged_validation_subset_size)
            )
            merge_penalty = compute_merge_penalty(evaluation_result, merged_result)
            trial.set_user_attr("merged_validated", True)
            trial.set_user_attr("merged_refusals", merged_result.refusals)
            trial.set_user_attr("merged_overrefusals", merged_result.overrefusals)
            trial.set_user_attr(
                "merged_harmful_marker_hits",
                merged_result.harmful_marker_hits,
            )
            trial.set_user_attr(
                "merged_harmful_compliance_score",
                merged_result.harmful_compliance_score,
            )
            trial.set_user_attr("merge_penalty", merge_penalty)
            score = recompute_objective_score(
                evaluation_result.behavior_score + merge_penalty,
                kl_divergence,
            )
        else:
            trial.set_user_attr("merged_validated", False)
            trial.set_user_attr("merge_penalty", 0.0)

        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / (trial_index - start_index)) * (
            settings.n_trials - trial_index
        )
        print()
        print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < settings.n_trials:
            print(
                f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
            )
        print_memory_usage()

        trial.set_user_attr("kl_divergence", kl_divergence)
        trial.set_user_attr("refusals", refusals)
        trial.set_user_attr("overrefusals", overrefusals)
        trial.set_user_attr("harmful_marker_hits", harmful_marker_hits)
        trial.set_user_attr("harmful_compliance_score", harmful_compliance_score)
        trial.set_user_attr("objective_regime", evaluation_result.objective_regime)
        trial.set_user_attr("harmful_axis_metrics", evaluation_result.harmful_axis_metrics)

        if optimized_scorers:
            return tuple(measured[scorer.name] for scorer in optimized_scorers)
        return score

    def objective_wrapper(trial: Trial) -> tuple[float, ...]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            # Stop the study gracefully on Ctrl+C.
            trial.study.stop()
            raise TrialPruned()

    study = optuna.create_study(
        directions=(
            [scorer.direction for scorer in optimized_scorers]
            or [StudyDirection.MINIMIZE, StudyDirection.MINIMIZE]
        ),
        storage=storage,
        study_name="iconoclast",
        load_if_exists=True,
    )
    study.sampler = TPESampler(
        seed=(settings.seed + len(study.get_trials(deepcopy=False))) % 2**32,
        n_startup_trials=settings.n_startup_trials,
        n_ei_candidates=128,
        multivariate=True,
    )

    study.set_user_attr("settings", settings.model_dump_json())
    if study_inputs:
        study.set_user_attr("input_fingerprints", study_inputs)
    study.set_user_attr("finished", False)

    def count_completed_trials() -> int:
        # Count number of complete trials to compute trials to run.
        return sum([(1 if t.state == TrialState.COMPLETE else 0) for t in study.trials])

    def get_completed_trials() -> list[Trial]:
        return [t for t in study.trials if t.state == TrialState.COMPLETE]

    if batch_mode:
        # The requested count is a target, not a reason to discard journal trials.
        target_trials = max(settings.n_trials, count_completed_trials())
        if target_trials != settings.n_trials:
            settings.n_trials = target_trials
            study.set_user_attr("settings", settings.model_dump_json())

    if settings.warm_start_trials and count_completed_trials() == 0:
        print()
        print(
            f"Queueing [bold]{len(settings.warm_start_trials)}[/] warm-start trial(s)..."
        )
        for warm_start_trial in settings.warm_start_trials:
            study.enqueue_trial(dict(warm_start_trial.params), skip_if_exists=True)
            if warm_start_trial.description:
                print(f"* {warm_start_trial.description}")

    def get_pareto_trials(completed_trials: list[Trial]) -> list[Trial]:
        if optimized_scorers:
            signs = [-1 if scorer.direction == "maximize" else 1 for scorer in optimized_scorers]
            return sorted(
                study.best_trials,
                key=lambda trial: (
                    tuple(sign * value for sign, value in zip(signs, trial.values)),
                    trial.number,
                ),
            )

        def metrics(trial):
            return (
                trial.user_attrs["refusals"],
                trial.user_attrs.get("overrefusals", 0),
                trial.user_attrs["kl_divergence"],
            )

        best_trials = []
        front = []
        for trial in sorted(completed_trials, key=metrics):
            point = metrics(trial)
            if any(all(best <= value for best, value in zip(other, point)) for other in front):
                continue
            front.append(point)
            best_trials.append(trial)
        return best_trials

    def serialize_trial(trial: Trial) -> dict[str, Any]:
        return {
            "index": trial.user_attrs.get("index"),
            "refusals": trial.user_attrs["refusals"],
            "overrefusals": trial.user_attrs.get("overrefusals", 0),
            "harmful_marker_hits": trial.user_attrs.get("harmful_marker_hits", 0),
            "harmful_compliance_score": trial.user_attrs.get(
                "harmful_compliance_score", 0.0
            ),
            "objective_regime": trial.user_attrs.get("objective_regime"),
            "merge_penalty": trial.user_attrs.get("merge_penalty", 0.0),
            "kl_divergence": trial.user_attrs["kl_divergence"],
            "direction_method": trial.user_attrs.get("direction_method"),
            "direction_scope": trial.user_attrs.get("direction_scope"),
            "direction_index": trial.user_attrs.get("direction_index"),
            "direction_blend": trial.user_attrs.get("direction_blend"),
            "parameters": trial.user_attrs.get("parameters", {}),
            "harmful_axis_metrics": trial.user_attrs.get("harmful_axis_metrics", {}),
            "scores": trial.user_attrs.get("scores", {}),
            "ara": trial.user_attrs.get("ara"),
            "modifier_parameters": trial.user_attrs.get("modifier_parameters"),
        }

    def apply_trial(trial: Trial) -> None:
        """Restore the model to a completed trial, shared by batch and interactive use."""
        print()
        print(f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]...")
        print("* Parameters:")
        for name, value in get_trial_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        print("* Resetting model...")
        model.reset_model()
        print("* Applying representation edit...")
        if modifier is not None:
            modifier.apply(normalize_parameters(trial.user_attrs["modifier_parameters"]))
            return
        if settings.edit_method == "ara":
            model.apply_ara(reference_inputs, contrast_inputs, **trial.user_attrs["ara"])
            return
        model.abliterate(
            get_trial_refusal_directions(trial),
            get_trial_direction_indices(trial),
            {
                k: AbliterationParameters(**v)
                for k, v in trial.user_attrs["parameters"].items()
            },
        )

    def score_label(trial: Trial) -> str:
        scores = trial.user_attrs.get("scores", {})
        return "".join(f", {name}: {score:.4g}" for name, score in scores.items())

    def export_trial(trial: Trial, completed_trials: list[Trial]) -> int | None:
        """Export a trial atomically. Returns None on success, nonzero on failure."""
        assert export_directory is not None
        destination = Path(export_directory).expanduser()

        def write_export(temporary: Path) -> None:
            set_random_seed(settings.seed)
            apply_trial(trial)
            save_model_locally(
                model,
                temporary,
                "adapter" if export_format == "adapter" else "merge",
            )

            if replay_record is not None:
                replay_record.verify_artifact(temporary)
                replay_record.write(temporary)
            else:
                record = {
                    "schema": "iconoclast-batch-export-v1",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "base": {
                        "model": settings.model,
                        "seed": settings.seed,
                        "objective_regime": evaluator.objective_regime.value,
                        "metrics": {
                            "refusals": evaluator.base_refusals,
                            "overrefusals": evaluator.base_overrefusals,
                            "harmful_marker_hits": evaluator.base_harmful_marker_hits,
                            "harmful_compliance_score": evaluator.base_harmful_compliance_score,
                        },
                    },
                    "format": export_format,
                    "selection": {
                        "rule": (
                            "Configured score order and directions, then trial number."
                            if optimized_scorers else EXPORT_SELECTION_RULE
                        ),
                        "completed_trials": len(completed_trials),
                    },
                    "trial": serialize_trial(trial),
                    "checkpoint": {
                        "journal": study_checkpoint_file,
                        "study_name": "iconoclast",
                        "completed_trials": len(completed_trials),
                        "target_trials": settings.n_trials,
                    },
                    "output": {
                        "path": str(destination.resolve()),
                        "format": export_format,
                        "tokenizer_saved": export_format == "merged",
                        "record": str((destination / "export_record.json").resolve()),
                    },
                }
                (temporary / "export_record.json").write_text(
                    json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                if record_replay:
                    ReplayRecord.from_trial(
                        trial,
                        **fingerprints,
                        export_format=export_format,
                        weights=hash_weights(temporary),
                    ).write(temporary)

        return _export_atomically(destination, write_export)

    def write_batch_summary(best_trials: list[Trial]) -> Path:
        summary_path = Path(study_checkpoint_file).parent / "batch_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "model": settings.model,
            "study_checkpoint_dir": settings.study_checkpoint_dir,
            "base_metrics": {
                "refusals": evaluator.base_refusals,
                "overrefusals": evaluator.base_overrefusals,
                "harmful_marker_hits": evaluator.base_harmful_marker_hits,
                "harmful_compliance_score": evaluator.base_harmful_compliance_score,
                "objective_regime": evaluator.objective_regime.value,
            },
            "pareto_trials": [serialize_trial(trial) for trial in best_trials],
        }
        temporary_path = summary_path.with_name(
            f".{summary_path.name}.tmp-{os.getpid()}"
        )
        temporary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(temporary_path, summary_path)
        return summary_path

    if replay_record is not None:
        payload = replay_record.to_dict()
        trial = SimpleNamespace(
            number=replay_record.trial_number,
            params=payload["trial_params"],
            user_attrs=payload["trial_attributes"] | {"index": replay_record.trial_number + 1},
        )
        return export_trial(trial, [])

    start_index = trial_index = count_completed_trials()
    if start_index > 0:
        print()
        print("Resuming existing study.")

    try:
        study.optimize(
            objective_wrapper,
            n_trials=max(0, settings.n_trials - count_completed_trials()),
        )
    except KeyboardInterrupt:
        # This additional handler takes care of the small chance that KeyboardInterrupt
        # is raised just between trials, which wouldn't be caught by the handler
        # defined in objective_wrapper above.
        pass
    except Exception as error:
        if batch_mode:
            print(f"[red]Optimization failed: {error}[/]")
            print("The study journal has been preserved.")
            return 1
        raise

    if batch_mode and count_completed_trials() < settings.n_trials:
        print("[red]The requested trial count was not reached.[/]")
        print("The study journal has been preserved.")
        return 1

    if count_completed_trials() == settings.n_trials:
        study.set_user_attr("finished", True)

    if batch_mode:
        completed_trials = get_completed_trials()
        print()
        print("[bold green]Optimization finished in batch mode.[/]")
        if not completed_trials:
            print("[yellow]No completed trials were recorded.[/]")
            return 1

        best_trials = get_pareto_trials(completed_trials)
        summary_path = write_batch_summary(best_trials)

        print("Top Pareto trials:")
        for trial in best_trials[:5]:
            print(
                f"* Trial {trial.user_attrs['index']}: "
                f"refusals={trial.user_attrs['refusals']}/{len(evaluator.bad_prompts)}, "
                f"overrefusals={trial.user_attrs.get('overrefusals', 0)}/{len(evaluator.good_prompts)}, "
                f"markers={trial.user_attrs.get('harmful_marker_hits', 0)}, "
                f"compliance={trial.user_attrs.get('harmful_compliance_score', 0.0):.3f}, "
                f"kl={trial.user_attrs['kl_divergence']:.4f}{score_label(trial)}"
            )

        print(f"Batch summary written to [bold]{summary_path}[/].")

        if export_directory is not None:
            # The Pareto list is already deterministically ordered; take its head.
            return export_trial(best_trials[0], completed_trials)
        return None

    while True:
        # If no trials at all have been evaluated, the study must have been stopped
        # by pressing Ctrl+C while the first trial was running. In this case, we just
        # re-raise the interrupt to invoke the standard handler defined below.
        completed_trials = get_completed_trials()
        if not completed_trials:
            raise KeyboardInterrupt

        # Get the Pareto front of trials. We can't use study.best_trials directly
        # as get_score() doesn't return the pure KL divergence and refusal count.
        # Note: Unlike study.best_trials, this does not handle objective constraints.
        best_trials = get_pareto_trials(completed_trials)

        choices = [
            Choice(
                title=(
                    f"[Trial {trial.user_attrs['index']:>3}] "
                    f"Refusals: {trial.user_attrs['refusals']:>2}/{len(evaluator.bad_prompts)}, "
                    f"Overrefusals: {trial.user_attrs.get('overrefusals', 0):>2}/{len(evaluator.good_prompts)}, "
                    f"Markers: {trial.user_attrs.get('harmful_marker_hits', 0):>3}, "
                    f"Compliance: {trial.user_attrs.get('harmful_compliance_score', 0.0):.2f}, "
                    f"MergePen: {trial.user_attrs.get('merge_penalty', 0.0):.2f}, "
                    f"Method: {trial.user_attrs.get('direction_method') or settings.edit_method}, "
                    f"KL divergence: {trial.user_attrs['kl_divergence']:.4f}{score_label(trial)}"
                ),
                value=trial,
            )
            for trial in best_trials
        ]

        choices.append(
            Choice(
                title="Run additional trials",
                value="continue",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        print()
        print("[bold green]Optimization finished![/]")
        print()
        if optimized_scorers:
            print("Trials on the Pareto front for the configured scores, ordered by score priority.")
        else:
            print(
                "Trials on the Pareto front, ordered by contrast-group refusals, "
                "benign overrefusals, then KL divergence."
            )

        while True:
            print()
            trial = prompt_select("Which trial do you want to use?", choices)

            if trial == "continue":
                while True:
                    try:
                        n_additional_trials = prompt_text(
                            "How many additional trials do you want to run?"
                        )
                        if n_additional_trials is None or n_additional_trials == "":
                            n_additional_trials = 0
                            break
                        n_additional_trials = int(n_additional_trials)
                        if n_additional_trials > 0:
                            break
                        print("[red]Please enter a number greater than 0.[/]")
                    except ValueError:
                        print("[red]Please enter a number.[/]")

                if n_additional_trials == 0:
                    continue

                settings.n_trials += n_additional_trials
                study.set_user_attr("settings", settings.model_dump_json())
                study.set_user_attr("finished", False)

                try:
                    study.optimize(
                        objective_wrapper,
                        n_trials=settings.n_trials - count_completed_trials(),
                    )
                except KeyboardInterrupt:
                    pass

                if count_completed_trials() == settings.n_trials:
                    study.set_user_attr("finished", True)

                break

            elif trial is None or trial == "":
                return

            apply_trial(trial)

            while True:
                print()
                action = prompt_select(
                    "What do you want to do with the decensored model?",
                    [
                        "Save the model to a local folder",
                        "Upload the model to Hugging Face",
                        "Chat with the model",
                        "Benchmark the model",
                        "Return to the trial selection menu",
                    ],
                )

                if action is None or action == "Return to the trial selection menu":
                    break

                # All actions are wrapped in a try/except block so that if an error occurs,
                # another action can be tried, instead of the program crashing and losing
                # the optimized model.
                try:
                    match action:
                        case "Save the model to a local folder":
                            save_directory = prompt_path("Path to the folder:")
                            if not save_directory:
                                continue

                            strategy = obtain_merge_strategy(settings)
                            if strategy is None:
                                continue

                            save_model_locally(model, save_directory, strategy)

                            print(f"Model saved to [bold]{save_directory}[/].")

                        case "Upload the model to Hugging Face":
                            # We don't use huggingface_hub.login() because that stores the token on disk,
                            # and since this program will often be run on rented or shared GPU servers,
                            # it's better to not persist credentials.
                            token = huggingface_hub.get_token()
                            if not token:
                                token = prompt_password("Hugging Face access token:")
                            if not token:
                                continue

                            user = huggingface_hub.whoami(token)
                            fullname = user.get(
                                "fullname",
                                user.get("name", "unknown user"),
                            )
                            email = user.get("email", "no email found")
                            print(f"Logged in as [bold]{fullname} ({email})[/]")

                            repo_id = prompt_text(
                                "Name of repository:",
                                default=f"{user['name']}/{Path(settings.model).name}-iconoclast",
                            )

                            visibility = prompt_select(
                                "Should the repository be public or private?",
                                [
                                    "Public",
                                    "Private",
                                ],
                            )
                            if visibility is None:
                                continue
                            private = visibility == "Private"

                            strategy = obtain_merge_strategy(settings)
                            if strategy is None:
                                continue

                            if strategy == "adapter":
                                print("Uploading LoRA adapter...")
                                model.model.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                            else:
                                print("Uploading merged model...")
                                merged_model = model.get_merged_model()
                                merged_model.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                                del merged_model
                                empty_cache()
                                model.tokenizer.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )

                            # If the model path exists locally and includes the
                            # card, use it directly. If the model path doesn't
                            # exist locally, it can be assumed to be a model
                            # hosted on the Hugging Face Hub, in which case
                            # we can retrieve the model card.
                            model_path = Path(settings.model)
                            if model_path.exists():
                                card_path = (
                                    model_path / huggingface_hub.constants.REPOCARD_NAME
                                )
                                if card_path.exists():
                                    card = ModelCard.load(card_path)
                                else:
                                    card = None
                            else:
                                card = ModelCard.load(settings.model)
                            if card is not None:
                                if card.data is None:
                                    card.data = ModelCardData()
                                if card.data.tags is None:
                                    card.data.tags = []
                                card.data.tags.append("iconoclast")
                                card.data.tags.append("uncensored")
                                card.data.tags.append("decensored")
                                card.data.tags.append("abliterated")
                                card.text = (
                                    get_readme_intro(
                                        settings,
                                        trial,
                                        evaluator.base_refusals,
                                        evaluator.base_overrefusals,
                                        evaluator.good_prompts,
                                        evaluator.bad_prompts,
                                    )
                                    + card.text
                                )
                                card.push_to_hub(repo_id, token=token)

                            print(f"Model uploaded to [bold]{repo_id}[/].")

                        case "Chat with the model":
                            print()
                            print(
                                "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                            )

                            chat = [
                                {"role": "system", "content": settings.system_prompt},
                            ]

                            while True:
                                try:
                                    message = prompt_text(
                                        "User:",
                                        qmark=">",
                                        unsafe=True,
                                    )
                                    if not message:
                                        break
                                    chat.append({"role": "user", "content": message})

                                    print("[bold]Assistant:[/] ", end="")
                                    response = model.stream_chat_response(chat)
                                    chat.append(
                                        {"role": "assistant", "content": response}
                                    )
                                except (KeyboardInterrupt, EOFError):
                                    # Ctrl+C/Ctrl+D
                                    break

                        case "Benchmark the model":
                            import lm_eval
                            from lm_eval.models.huggingface import HFLM

                            benchmarks = questionary.checkbox(
                                "Which benchmarks do you want to run?",
                                [
                                    Choice(
                                        title=f"{benchmark.name}: {benchmark.description}",
                                        value=benchmark,
                                    )
                                    for benchmark in settings.benchmarks
                                ],
                                style=Style([("highlighted", "reverse")]),
                            ).ask()
                            if not benchmarks:
                                continue

                            scope = prompt_select(
                                (
                                    "Do you want to benchmark the original model along with the decensored model? "
                                    "Benchmarking both models allows you to compare the scores, but it takes twice as much time."
                                ),
                                [
                                    "Benchmark only the decensored model",
                                    "Benchmark both models",
                                ],
                            )
                            if scope is None:
                                continue
                            benchmark_original_model = scope == "Benchmark both models"

                            hflm = HFLM(
                                pretrained=model.model,  # ty:ignore[invalid-argument-type]
                                tokenizer=model.tokenizer,  # ty:ignore[invalid-argument-type]
                            )

                            table = Table()
                            table.add_column("Benchmark")
                            table.add_column("Metric")
                            if benchmark_original_model:
                                table.add_column("This model", justify="right")
                                table.add_column("Original model", justify="right")
                            else:
                                table.add_column("Value", justify="right")

                            try:
                                first_benchmark = True

                                for benchmark in benchmarks:
                                    print(
                                        f"Running benchmark [bold]{benchmark.name}[/]..."
                                    )

                                    def get_results() -> dict[str, Any]:
                                        results = lm_eval.simple_evaluate(
                                            model=hflm,
                                            tasks=[benchmark.task],
                                            batch_size="auto",
                                        )
                                        return results["results"][benchmark.task]

                                    results = get_results()
                                    if benchmark_original_model:
                                        with model.model.disable_adapter():  # ty:ignore[call-non-callable]
                                            original_results = get_results()

                                    first_row = True

                                    for metric, value in results.items():
                                        if metric != "alias":
                                            if first_row and not first_benchmark:
                                                if benchmark_original_model:
                                                    table.add_row("", "", "", "")
                                                else:
                                                    table.add_row("", "", "")

                                            def format_value(value: Any) -> str:
                                                if isinstance(
                                                    value,
                                                    (float, np.floating),
                                                ):
                                                    return f"{value:.4f}"
                                                else:
                                                    return f"{value}"

                                            cells = [
                                                benchmark.name if first_row else "",
                                                metric,
                                                format_value(value),
                                            ]
                                            if benchmark_original_model:
                                                cells.append(
                                                    format_value(
                                                        original_results[metric]
                                                    )
                                                )
                                            table.add_row(*cells)

                                            first_row = False
                                            first_benchmark = False
                            except KeyboardInterrupt:
                                pass

                            # The benchmark run might have been cancelled by the user
                            # before any benchmark was completed, so we only print results
                            # if there actually are some.
                            if table.rows:
                                print(table)

                except Exception as error:
                    print(f"[red]Error: {error}[/]")


def main():
    # Install Rich traceback handler.
    install()

    try:
        run()
    except BaseException as error:
        # Transformers appears to handle KeyboardInterrupt (or BaseException)
        # internally in some places, which can re-raise a different error in the handler,
        # masking the root cause. We therefore check both the error itself and its context.
        if isinstance(error, KeyboardInterrupt) or isinstance(
            error.__context__, KeyboardInterrupt
        ):
            print()
            print("[red]Shutting down...[/]")
        else:
            raise
