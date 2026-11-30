# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import json
import platform
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import huggingface_hub
from huggingface_hub import CommitOperationAdd
from huggingface_hub.constants import REPOCARD_NAME
from huggingface_hub.errors import EntryNotFoundError, HFValidationError
from huggingface_hub.utils import validate_repo_id
from questionary import Choice

from .heretic_config import translate_heretic_config
from .heretic_local_plugins import allowed_heretic_plugins
from .replay import hash_weights, verify_weights
from .utils import (
    print,
    prompt_password,
    prompt_select,
    prompt_text,
)

_UPLOAD_TAGS = ("uncensored", "decensored", "abliterated")
_RECIPE_EXCLUDED = {
    "batch_size_test_prompts", "benchmarks", "checkpoint_action", "collect_reproducibles",
    "evaluate_model", "ignore_mismatches", "model_action", "n_additional_trials",
    "reproduce", "response_prefix_test_prompts", "save_directory", "study_checkpoint_dir",
    "trial_index", "upload_repo_id", "upload_repo_private", "upload_reproducibility_information",
    "upload_tags",
}
_REPLAY_PACKAGES = (
    "accelerate", "bitsandbytes", "datasets", "huggingface-hub", "iconoclast-llm", "lm-eval",
    "numpy", "optuna", "peft", "pydantic", "pydantic-settings", "transformers",
)
_TRANSFORMERS_WEIGHTS = re.compile(
    r"(?:model|adapter_model)(?:-\d+-of-\d+)?\.safetensors(?:\.index\.json)?"
    r"|(?:pytorch_model|adapter_model)(?:-\d+-of-\d+)?\.bin(?:\.index\.json)?"
    r"|adapter_config\.json"
)


def _hub_id(value: str) -> bool:
    if Path(value).expanduser().exists():
        return False
    try:
        validate_repo_id(value)
    except HFValidationError:
        return False
    return True


def _pinned(repo: Any, revision: Any) -> bool:
    return (
        isinstance(revision, str)
        and re.fullmatch(r"[0-9a-fA-F]{40}", revision) is not None
        and isinstance(repo, str)
        and _hub_id(repo)
    )


def _prompt_datasets(translated: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    datasets: list[Mapping[str, Any]] = []
    for key in ("good_prompts", "bad_prompts"):
        value = translated.get(key)
        if isinstance(value, list):
            datasets.extend(value)
        elif value is not None:
            datasets.append(value)
    for scorer in translated.get("scorers", []):
        prompts = scorer["options"].get("prompts")
        if isinstance(prompts, list):
            datasets.extend(prompts)
        elif prompts is not None:
            datasets.append(prompts)
    return datasets


def _recipe_settings(
    model, settings, raw: Mapping[str, Any], strategy: str, max_shard_size: str | int | None,
) -> dict[str, Any] | None:
    if not raw or settings.response_prefix is None or settings.batch_size <= 0 or settings.seed is None:
        return None
    model_revision = getattr(model, "resolved_base_revision", None) or settings.model_revision
    if not _pinned(settings.model, model_revision):
        return None

    effective = {key: value for key, value in raw.items() if key not in _RECIPE_EXCLUDED}
    effective.update(
        model=settings.model, model_commit=model_revision, batch_size=settings.batch_size,
        seed=settings.seed, response_prefix=settings.response_prefix, export_strategy=strategy,
    )
    if max_shard_size is not None:
        effective["max_shard_size"] = max_shard_size
    translated = translate_heretic_config(effective)
    for scorer in translated["scorers"]:
        options = scorer["options"]
        if scorer["key"] == "bert_classifier" and not _pinned(options["model"], options.get("model_revision")):
            return None
    if not all(_pinned(spec["dataset"], spec.get("revision")) for spec in _prompt_datasets(translated)):
        return None
    return effective


def _toml_value(value: Any) -> str:
    if isinstance(value, dict):
        fields = [f"{_toml_value(key)} = {_toml_value(item)}" for key, item in value.items() if item is not None]
        return "{" + ", ".join(fields) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace("\x7f", "\\u007f")


def _archive_checkpoint(original: Path, destination: Path, settings: dict[str, Any]) -> int:
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    study = optuna.load_study(
        study_name="heretic", storage=JournalStorage(JournalFileBackend(str(original))),
    )
    trials = study.get_trials()
    archived = optuna.create_study(
        study_name="heretic", directions=study.directions,
        storage=JournalStorage(JournalFileBackend(str(destination))),
    )
    archived.set_user_attr("settings", json.dumps(settings))
    archived.set_user_attr("finished", study.user_attrs.get("finished", False))
    for trial in trials:
        trial.user_attrs = {key: trial.user_attrs[key] for key in ("index", "parameters", "scores") if key in trial.user_attrs}
        trial.system_attrs = {}
    archived.add_trials(trials)
    return len(trials)


def _write_reproduction(
    root: Path, recipe_settings: dict[str, Any], trial, hashes: Mapping[str, str],
    detail: str, checkpoint: Path | None,
) -> None:
    import torch

    requirements = {}
    for package in _REPLAY_PACKAGES:
        try:
            requirements[package] = version(package)
        except PackageNotFoundError:
            continue

    folder = root / "reproduce"
    folder.mkdir()
    checkpoint_line = ""
    if checkpoint is not None and checkpoint.is_file():
        recipe_settings["n_trials"] = _archive_checkpoint(checkpoint, folder / checkpoint.name, recipe_settings)
        checkpoint_line = f"The optimization journal is available as [{checkpoint.name}]({checkpoint.name}).\n"
    document: dict[str, Any] = {
        "version": "4",
        "timestamp": datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat(),
        "environment": {
            "heretic": {
                "version": "2.1.0", "is_standard_pypi": False,
                "metadata": {"type": "local", "implementation": "iconoclast-llm"},
            },
            "pytorch_version": str(torch.__version__),
            "requirements": requirements,
        },
        "settings": recipe_settings,
        "parameters": trial.user_attrs["parameters"],
        "scores": trial.user_attrs["scores"],
        "hashes": hashes,
    }
    if detail == "full":
        from .heretic_environment import _accelerator, _cpu_brand

        accelerator = _accelerator()
        accelerator["devices"] = [{"name": name} for name in accelerator.get("devices", [])]
        accelerator = {"api_version": None, "driver_version": None, **accelerator}
        document["system"] = {
            "python": {"version": platform.python_version()},
            "os": {"platform": platform.platform(), "machine": platform.machine()},
            "cpu": {"brand": _cpu_brand()},
            "accelerators": accelerator,
        }

    requirements_text = f"torch=={torch.__version__}\n" + "".join(
        f"{package}=={installed}\n" for package, installed in requirements.items()
    )
    configuration = "".join(
        f"{_toml_value(key)} = {_toml_value(value)}\n"
        for key, value in recipe_settings.items() if value is not None
    )
    (folder / "requirements.txt").write_text(requirements_text, encoding="utf-8")
    (folder / "config.toml").write_text(configuration, encoding="utf-8")
    (folder / "reproduce.json").write_text(json.dumps(document, indent=4) + "\n", encoding="utf-8")
    (folder / "SHA256SUMS.txt").write_text(
        "".join(f"{digest} *{file_name}\n" for file_name, digest in sorted(hashes.items())),
        encoding="utf-8",
    )
    (folder / "README.md").write_text(
        "# Reproduction\n\n"
        "Install the recorded dependencies and place the recipe in your working directory.\n\n"
        "```sh\nheretic --reproduce ./reproduce.json --model-action save --save-directory ./reproduced\n```\n\n"
        "The command verifies the exported weight files against the recorded SHA-256 hashes.\n\n"
        + checkpoint_line,
        encoding="utf-8",
    )


def _write_model_card(root, settings, raw, trial, api, token, reproducible):
    base_model = settings.model if _hub_id(settings.model) else None
    if base_model is None:
        path = Path(settings.model).expanduser() / REPOCARD_NAME
        card = huggingface_hub.ModelCard.load(path) if path.is_file() else None
    else:
        try:
            path = api.hf_hub_download(base_model, REPOCARD_NAME, revision=settings.model_revision, token=token)
        except EntryNotFoundError:
            card = None
        else:
            card = huggingface_hub.ModelCard.load(path)
    if card is None:
        card = huggingface_hub.ModelCard("---\ntags: []\n---\n")
    tags = ["heretic", *raw.get("upload_tags", _UPLOAD_TAGS)]
    if reproducible:
        tags.append("reproducible")
    elif card.data.tags:
        card.data.tags = [tag for tag in card.data.tags if tag != "reproducible"]
    card.data.tags = list(dict.fromkeys([*(card.data.tags or []), *tags]))
    if base_model is not None:
        card.data.base_model = base_model
    model_name = raw.get("modified_model_type") or "decensored"
    base_link = f"[{base_model}](https://huggingface.co/{base_model})" if base_model else "a local model"
    introduction = f"# {model_name.capitalize()} version of {base_link}\n\nCreated with ICONOCLAST.\n\n"
    if reproducible:
        introduction += "[Reproduction instructions](reproduce/README.md)\n\n"
    parameters = trial.user_attrs.get("parameters", {}) if trial is not None else {}
    if parameters:
        introduction += "| Parameter | Value |\n| --- | --- |\n"
        for name, value in parameters.items():
            introduction += f"| {name} | `{json.dumps(value, ensure_ascii=False)}` |\n"
        introduction += "\n"
    scores = trial.user_attrs.get("scores", []) if trial is not None else []
    if scores:
        introduction += "| Metric | This model | Original model |\n| --- | --- | --- |\n"
        for score in scores:
            introduction += f"| {score['name']} | {score['score']['md_display']} | {score['baseline']['md_display']} |\n"
        introduction += "\n"
    card.text = introduction + card.text
    card.save(root / REPOCARD_NAME)


def upload_heretic_model(
    model, settings, raw_settings: Mapping[str, Any], *, strategy: str,
    max_shard_size: str | int | None = None, trial=None, checkpoint: Path | None = None,
    expected_hashes: Mapping[str, str] | None = None, interactive: bool = True,
) -> str | None:
    from .main import save_model_locally

    if strategy not in {"merge", "adapter"}:
        raise ValueError("Choose merge or adapter for the upload export strategy")
    private = raw_settings.get("upload_repo_private")
    if private is not None and type(private) is not bool:
        raise ValueError("Upload repository visibility must be true or false")
    detail = raw_settings.get("upload_reproducibility_information")
    if detail not in (None, "full", "basic", "none"):
        raise ValueError("Choose full, basic, or none for upload reproduction information")
    repo_id = raw_settings.get("upload_repo_id")
    if not interactive and (not repo_id or private is None):
        raise ValueError("A headless upload requires the repository ID and visibility")
    token = huggingface_hub.get_token()
    if not token and interactive:
        token = prompt_password("Hugging Face access token:")
        if not token:
            return None
    if not token:
        raise ValueError("A headless upload requires an installed Hugging Face access token")

    api = huggingface_hub.HfApi()
    if not repo_id:
        user = api.whoami(token=token)
        repo_id = prompt_text("Name of repository:", default=f"{user['name']}/{Path(settings.model).name}-heretic")
        if not repo_id:
            return None
    validate_repo_id(repo_id)
    if private is None:
        visibility = prompt_select("Should the repository be public or private?", ["Public", "Private"])
        if visibility is None:
            return None
        private = visibility == "Private"

    recipe_settings = None
    if trial is not None and expected_hashes is None and detail != "none" and not allowed_heretic_plugins(settings):
        recipe_settings = _recipe_settings(model, settings, raw_settings, strategy, max_shard_size)
    if detail in {"full", "basic"} and recipe_settings is None:
        raise ValueError("A new Grimoire archive requires an optimized trial with pinned Hub inputs")
    if recipe_settings is not None and detail is None and interactive:
        detail = prompt_select("Which reproducibility information do you want to add?", [
            Choice("Full: Settings, package versions, and system information", "full"),
            Choice("Basic: Settings and package versions", "basic"),
            Choice("Don't add any reproducibility information", "none"),
        ])
        if detail is None:
            return None
    reproducible = recipe_settings is not None and detail in {"full", "basic"}

    with tempfile.TemporaryDirectory(prefix="heretic-upload-") as directory:
        folder = Path(directory)
        save_model_locally(model, folder, strategy, max_shard_size=max_shard_size)
        hashes = {}
        if expected_hashes is not None:
            hashes = verify_weights(folder, expected_hashes)
        elif reproducible:
            hashes = hash_weights(folder)
        if reproducible:
            _write_reproduction(folder, recipe_settings, trial, hashes, detail, checkpoint)
        _write_model_card(folder, settings, raw_settings, trial, api, token, reproducible)

        repo = api.create_repo(repo_id, private=private, repo_type="model", token=token, exist_ok=True)
        info = api.model_info(repo.repo_id, token=token)
        if info.private is not private:
            raise ValueError("The existing repository visibility differs from the selected upload visibility")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", info.sha or "") or info.siblings is None:
            raise ValueError("Could not determine the destination commit and files")
        files = {}
        for path in folder.rglob("*"):
            relative = path.relative_to(folder)
            if ".git" not in relative.parts and path.is_file():
                files[relative.as_posix()] = path
        incompatible = {
            item.rfilename for item in info.siblings
            if "/" not in item.rfilename and (
                item.rfilename.endswith(".safetensors") or _TRANSFORMERS_WEIGHTS.fullmatch(item.rfilename)
            )
        } - files.keys()
        if incompatible:
            raise ValueError(
                "The destination already contains different weight files or adapter metadata: "
                + ", ".join(sorted(incompatible))
            )
        operations = [CommitOperationAdd(name, files[name]) for name in sorted(files)]
        api.preupload_lfs_files(
            repo_id=repo.repo_id, additions=operations, repo_type="model", token=token, free_memory=False,
        )
        # The SDK omits files marked ignored when constructing the commit payload.
        ignored = [item.path_in_repo for item in operations if item._should_ignore]
        if ignored:
            raise ValueError("The destination ignores required model files: " + ", ".join(ignored))
        api.create_commit(
            repo_id=repo.repo_id, operations=operations, repo_type="model", token=token,
            parent_commit=info.sha, commit_message="Upload model from ICONOCLAST",
        )
    print(f"Model uploaded to [bold]{repo.repo_id}[/].")
    return repo.repo_id
