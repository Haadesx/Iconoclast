# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel + contributors

"""Heretic 2.1 command-line compatibility."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

PROGRAM = "heretic"


class _CliError(Exception):
    def __init__(self, message: str, code: int = 2, *, raw: bool = False):
        super().__init__(message)
        self.message = message
        self.code = code
        self.raw = raw

    def render(self) -> str:
        return self.message if self.raw else f"{PROGRAM}: error: {self.message}"


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _nonnegative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if number < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return number


def _explicit_bool(value: str) -> bool:
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise argparse.ArgumentTypeError("expected true or false")


def _json_list(value: str) -> list[Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("must be a JSON list") from error
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("must be a JSON list")
    return parsed


def _json_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("must be a JSON object") from error
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("must be a JSON object")
    return parsed


def _json_entries(value: str) -> list[Any]:
    """Parse one stock table-list value, wrapping a single object."""
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(
            "must be a JSON object or list"
        ) from error
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    raise argparse.ArgumentTypeError("must be a JSON object or list")


def _string_list_values(value: str) -> list[str]:
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise argparse.ArgumentTypeError(
                "must be a JSON list of strings"
            ) from error
        if not isinstance(parsed, list) or any(
            not isinstance(item, str) for item in parsed
        ):
            raise argparse.ArgumentTypeError("must be a JSON list of strings")
        return parsed

    values = []
    for item in text.split(","):
        item = item.strip()
        if len(item) >= 2 and item.startswith('"') and item.endswith('"'):
            item = item[1:-1]
        values.append(item)
    return values


def _device_map(value: str) -> str | dict[str, int | str]:
    if not value.startswith("{"):
        return value
    parsed = _json_object(value)
    if any(
        not isinstance(key, str)
        or isinstance(item, bool)
        or not isinstance(item, (int, str))
        for key, item in parsed.items()
    ):
        raise argparse.ArgumentTypeError(
            "must map strings to integers or strings"
        )
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description=(
            "Heretic 2.1 compatibility for interactive and scripted workflows."
        ),
        epilog=(
            "Use --checkpoint-action continue to resume a journal or select a finished trial. "
            "Use --reproduce to replay a local or remote Grimoire v4 recipe."
        ),
    )

    parser.add_argument("--model", help="Hugging Face model ID or local model path")
    parser.add_argument("--model-commit", help="Model commit hash")
    parser.add_argument(
        "--trust-remote-code", action=argparse.BooleanOptionalAction, default=None,
        help="Allow Transformers to execute Python supplied by the selected model",
    )
    parser.add_argument("--evaluate-model", help="Evaluate this model instead")
    parser.add_argument(
        "--dtypes",
        type=_string_list_values,
        action="extend",
        metavar="list[str]",
        help="PyTorch dtypes to try (comma-separated, JSON list, or repeated)",
    )
    parser.add_argument(
        "--quantization",
        choices=("none", "bnb_4bit"),
        help="Quantization method",
    )
    parser.add_argument(
        "--device-map",
        type=_device_map,
        help="Accelerate device map (string or JSON object)",
    )
    parser.add_argument("--max-memory", type=_json_object, help="JSON memory map")
    parser.add_argument(
        "--offload-outputs-to-cpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offload merged outputs to CPU",
    )
    parser.add_argument("--batch-size", type=_nonnegative_int, help="Batch size (0 = auto)")
    parser.add_argument("--max-batch-size", type=_positive_int, help="Maximum auto batch size")
    parser.add_argument(
        "--batch-size-test-prompts",
        type=_json_entries,
        action="extend",
        metavar="{JSON,list[JSON]}",
        help="Dataset of prompts for automatic batch-size detection",
    )
    parser.add_argument(
        "--max-response-length",
        type=_positive_int,
        help="Maximum generated response length",
    )
    parser.add_argument("--response-prefix", help="Fixed response prefix")
    parser.add_argument(
        "--response-prefix-test-prompts",
        type=_json_entries,
        action="extend",
        metavar="{JSON,list[JSON]}",
        help="Dataset of prompts for automatic response-prefix detection",
    )
    parser.add_argument(
        "--chain-of-thought-blocks",
        type=_json_list,
        action="extend",
        metavar="list[tuple[str,str]]",
        help="Pairs of chain-of-thought initializer and finalizer strings",
    )
    parser.add_argument(
        "--print-debug-information",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Print debug information",
    )
    parser.add_argument(
        "--scorers",
        type=_json_entries,
        action="extend",
        metavar="list[JSON]",
        help="Scorer plugin entries as JSON objects",
    )
    parser.add_argument(
        "--modifiers",
        type=_json_entries,
        action="extend",
        metavar="list[JSON]",
        help="Modifier plugin entries as JSON objects",
    )
    parser.add_argument("--n-trials", type=_positive_int, help="Number of trials")
    parser.add_argument(
        "--n-startup-trials",
        type=_nonnegative_int,
        help="Number of startup trials",
    )
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--study-checkpoint-dir", help="Study journal directory")
    parser.add_argument("--system-prompt", help="System prompt")
    parser.add_argument(
        "--trial-index",
        type=_nonnegative_int,
        help="Zero-based index in the sorted Pareto front",
    )
    parser.add_argument(
        "--model-action",
        choices=("save", "upload", "chat", "benchmark"),
        help="Action for the selected trial",
    )
    parser.add_argument("--save-directory", help="Local export directory")
    parser.add_argument(
        "--export-strategy",
        choices=("merge", "adapter"),
        help="Export a merged model or a LoRA adapter",
    )

    parser.add_argument("--collect-reproducibles", metavar="DIR", help="Archive public Heretic recipes")
    parser.add_argument("--reproduce", metavar="PATH_OR_URL", help="Replay a Grimoire v4 recipe")
    parser.add_argument(
        "--checkpoint-action", choices=("continue", "restart"), help="Action for an existing study journal",
    )
    parser.add_argument("--n-additional-trials", type=_positive_int, help="Extend an existing Heretic study")
    suppressed = {"help": argparse.SUPPRESS}
    parser.add_argument("--modified-model-type", help="Display name of the modified model")
    parser.add_argument(
        "--max-shard-size",
        metavar="{int,str}",
        help="Maximum size for each exported safetensors shard",
    )
    parser.add_argument("--benchmarks", type=_json_entries, action="extend", help="Configured benchmark definitions")
    parser.add_argument("--upload-repo-id", help="Hugging Face repository for model upload")
    parser.add_argument(
        "--upload-repo-private",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Create a private Hub repository",
    )
    parser.add_argument("--upload-reproducibility-information", choices=("none", "basic", "full"))
    parser.add_argument("--upload-tags", type=_string_list_values, action="extend", help="List of model card tags")
    parser.add_argument(
        "--ignore-mismatches",
        nargs="?", const=True, type=_explicit_bool,
        default=None,
        **suppressed,
    )
    parser.add_argument("--no-ignore-mismatches", dest="ignore_mismatches", action="store_false", **suppressed)
    return parser


def _model_argv(argv: list[str]) -> list[str]:
    """Apply Heretic's last-bare-argument model insertion exactly."""
    normalized = list(argv)
    if (
        normalized
        and "--collect-reproducibles" not in normalized
        and "--reproduce" not in normalized
        and "--model" not in normalized
        and not normalized[-1].startswith("-")
    ):
        normalized.insert(-1, "--model")
    return normalized


def _config_path() -> Path | None:
    if "HERETIC_CONFIG_FILE" in os.environ:
        raw_path = os.environ["HERETIC_CONFIG_FILE"]
        if not os.path.isfile(raw_path):
            raise _CliError(
                f"{PROGRAM}: configuration file {raw_path} does not exist",
                1,
                raw=True,
            )
        return Path(raw_path)

    default_path = Path("config.toml")
    return default_path if default_path.is_file() else None


def _load_heretic_values(path: Path | None, args: argparse.Namespace) -> dict[str, Any]:
    from .heretic_config import _RUNTIME_ORDER, _toml_module

    controls = (
        "model_action", "save_directory", "export_strategy", "trial_index", "checkpoint_action",
        "n_additional_trials", "evaluate_model", "collect_reproducibles", "reproduce", "ignore_mismatches",
        "modified_model_type", "upload_repo_id", "upload_repo_private", "upload_reproducibility_information", "upload_tags",
        "max_shard_size",
    )
    if path is None:
        raw = {}
    else:
        with path.open("rb") as source:
            raw = _toml_module().load(source)
    for name in dict.fromkeys((*_RUNTIME_ORDER, *controls, "scorers", "modifiers")):
        setting = f"HERETIC_{name.upper()}"
        if setting in os.environ and getattr(args, name, None) is None:
            raw[name] = _parse_heretic_env(name, os.environ[setting])

    for name in controls:
        if name == "export_strategy" and (args.reproduce is not None or raw.get("reproduce") is not None):
            continue
        if getattr(args, name) is None and name in raw:
            setattr(args, name, raw[name])
    return raw


def _parse_heretic_env(name: str, value: str) -> Any:
    if name in {"trust_remote_code", "offload_outputs_to_cpu", "print_debug_information", "ignore_mismatches", "upload_repo_private"}:
        flag = value.strip().lower()
        if flag in {"true", "1", "yes", "on", "y", "t"}:
            return True
        if flag in {"false", "0", "no", "off", "n", "f"}:
            return False
        raise ValueError(f"HERETIC_{name.upper()} must be a boolean")
    if name in {
        "batch_size", "max_batch_size", "max_response_length", "n_trials", "n_startup_trials",
        "seed", "trial_index", "n_additional_trials",
    }:
        return int(value)
    if name in {
        "dtypes", "max_memory", "batch_size_test_prompts", "response_prefix_test_prompts",
        "chain_of_thought_blocks", "scorers", "modifiers", "benchmarks", "upload_tags",
    } or (name == "device_map" and value.lstrip().startswith("{")):
        return json.loads(value)
    return value


def _cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    pairs = (
        ("model", "model"),
        ("model_commit", "model_commit"),
        ("evaluate_model", "evaluate_model"),
        ("dtypes", "dtypes"),
        ("quantization", "quantization"),
        ("device_map", "device_map"),
        ("max_memory", "max_memory"),
        ("offload_outputs_to_cpu", "offload_outputs_to_cpu"),
        ("batch_size", "batch_size"),
        ("max_batch_size", "max_batch_size"),
        ("batch_size_test_prompts", "batch_size_test_prompts"),
        ("max_response_length", "max_response_length"),
        ("response_prefix", "response_prefix"),
        ("response_prefix_test_prompts", "response_prefix_test_prompts"),
        ("chain_of_thought_blocks", "chain_of_thought_blocks"),
        ("print_debug_information", "print_debug_information"),
        ("scorers", "scorers"),
        ("modifiers", "modifiers"),
        ("benchmarks", "benchmarks"),
        ("max_shard_size", "max_shard_size"),
        ("n_trials", "n_trials"),
        ("n_startup_trials", "n_startup_trials"),
        ("seed", "seed"),
        ("study_checkpoint_dir", "study_checkpoint_dir"),
        ("system_prompt", "system_prompt"),
    )
    return {
        target: getattr(args, source)
        for source, target in pairs
        if getattr(args, source) is not None
    }


def _load_settings(args: argparse.Namespace, *, interactive: bool = False) -> tuple[Any, dict[str, Any]]:
    from pydantic import ValidationError
    from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

    from .config import Settings
    from .heretic_local_plugins import translate_local_heretic_settings

    class InitOnlySettings(Settings):
        """Validate only the supplied mapping, never argv/env/cwd config."""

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

    try:
        raw = _load_heretic_values(_config_path(), args)
        local_trust = raw.pop("trust_remote_code", None)
        if args.trust_remote_code is None:
            if local_trust is not None and type(local_trust) is not bool:
                raise _CliError("trust_remote_code must be a boolean")
            args.trust_remote_code = local_trust
        for name in ("modified_model_type", "upload_repo_id", "upload_repo_private",
                     "upload_reproducibility_information", "upload_tags", "benchmarks"):
            if getattr(args, name) is not None:
                raw[name] = getattr(args, name)
        if args.reproduce is not None or args.collect_reproducibles is not None:
            return None, raw
        raw.update(_cli_overrides(args))
        for name in ("model_action", "checkpoint_action", "export_strategy", "trial_index"):
            value = getattr(args, name)
            if value is not None:
                raw[name] = value
        if raw.get("seed") is None:
            raw["seed"] = random.randint(0, 2**32 - 1)
        values, plugins = translate_local_heretic_settings(raw)
    except _CliError:
        raise
    except Exception as error:
        raise _CliError(f"could not load Heretic configuration: {error}") from error

    values["trust_remote_code"] = (
        args.trust_remote_code if args.trust_remote_code is not None else None if interactive else False
    )

    try:
        settings = InitOnlySettings.model_validate(values)
        settings._heretic_plugins = plugins
        return settings, raw
    except ValidationError as error:
        details = []
        for item in error.errors():
            location = ".".join(str(part) for part in item["loc"]) or "settings"
            details.append(f"{location}: {item['msg']}")
        raise _CliError(
            "invalid Heretic configuration:\n  " + "\n  ".join(details)
        ) from error


def _reject_unsupported(args: argparse.Namespace, *, interactive: bool) -> None:
    if args.evaluate_model is not None:
        # Upstream ignores post-processing settings in evaluation mode.
        return

    if args.checkpoint_action not in (None, "continue", "restart"):
        raise _CliError("--checkpoint-action must be continue or restart")
    if args.n_additional_trials is not None and (
        args.checkpoint_action != "continue"
        or type(args.n_additional_trials) is not int or args.n_additional_trials <= 0
    ):
        raise _CliError(
            "--n-additional-trials requires --checkpoint-action continue and a positive trial count",
        )
    if not interactive and args.model_action in {"chat", "benchmark"}:
        raise _CliError(f"--model-action {args.model_action} requires an interactive terminal")
    if args.trial_index is not None and (type(args.trial_index) is not int or args.trial_index < 0):
        raise _CliError("--trial-index must be a nonnegative integer")
    if args.model_action != "upload" and not (interactive and args.model_action is None) and (
        args.upload_repo_id is not None
        or args.upload_repo_private is not None
        or args.upload_reproducibility_information is not None
        or args.upload_tags is not None
    ):
        raise _CliError(
            "upload controls require --model-action upload",
        )
    if args.model_action not in {"save", "upload"} and not interactive:
        if (
            args.save_directory is not None
            or args.export_strategy is not None
            or args.trial_index is not None
        ):
            raise _CliError(
                "save controls require --model-action save",
            )


def _validate_save(args: argparse.Namespace) -> None:
    if args.model_action is None:
        raise _CliError(
            "interactive post-processing requires a terminal; pass "
            "--model-action save with --save-directory, --export-strategy, "
            "and --trial-index 0",
        )

    missing = [
        flag
        for flag, value in (
            ("--save-directory", args.save_directory),
            ("--export-strategy", args.export_strategy),
            ("--trial-index", args.trial_index),
        )
        if value is None
    ]
    if missing:
        raise _CliError(
            "noninteractive save requires " + ", ".join(missing),
        )
    if args.export_strategy not in ("merge", "adapter"):
        raise _CliError("--export-strategy must be merge or adapter")


def _validate_upload(args: argparse.Namespace, *, reproduction: bool = False) -> None:
    required = [("upload_repo_id", args.upload_repo_id), ("upload_repo_private", args.upload_repo_private)]
    if not reproduction:
        required.extend([("export_strategy", args.export_strategy), ("trial_index", args.trial_index)])
    missing = ["--" + key.replace("_", "-") for key, value in required if value is None]
    if missing:
        raise _CliError("noninteractive upload requires " + ", ".join(missing))


def _sanitize_model(model: str) -> str:
    return "".join(
        character if character.isalnum() or character in "_-" else "--"
        for character in model
    )


def _journal_path(settings: Any) -> Path:
    return Path(settings.study_checkpoint_dir) / f"{_sanitize_model(settings.model)}.jsonl"


def _run_native(
    settings: Any,
    *,
    export_directory: Path | None = None,
    export_format: str = "merged",
    raw_settings: dict[str, Any] | None = None,
    trial_index: int = 0,
    restart: bool = False,
) -> int | None:
    if export_directory is None:
        from .heretic_evaluate import evaluate_heretic

        return evaluate_heretic(settings)
    from .main import start_heretic_journal

    assert raw_settings is not None
    return start_heretic_journal(
        settings, raw_settings, _journal_path(settings), trial_index,
        export_directory, "merge" if export_format == "merged" else "adapter",
        restart=restart,
    )


def _status(result: Any) -> int:
    if isinstance(result, bool):
        return 0 if result else 1
    if isinstance(result, int):
        return result
    return 0


def _reproduce_entry(args: argparse.Namespace, raw: dict[str, Any], *, interactive: bool) -> int:
    if not interactive:
        if args.model_action == "upload":
            _validate_upload(args, reproduction=True)
        elif not args.save_directory or args.model_action not in (None, "save"):
            raise _CliError("--reproduce requires a local --save-directory or a configured upload")
    from .heretic_environment import replay_environment_differences
    from .heretic_reproduce import load_recipe
    from .main import replay_heretic
    from .model import model_code_revision_matches

    recipe = load_recipe(args.reproduce, export_format=args.export_strategy)
    trust_model_code = args.trust_remote_code is True
    if trust_model_code:
        model = args.model or raw.get("model")
        revision = args.model_commit or raw.get("model_commit")
        if model != recipe.settings["model"] or not model_code_revision_matches(
            model, revision, recipe.settings.get("model_revision"),
        ):
            raise _CliError("Model-code approval for replay requires the recipe's model and any specified revision to match")
    differences = replay_environment_differences(recipe.environment, recipe.system)
    if differences:
        print("The replay environment differs from the recorded environment.", file=sys.stderr)
        for difference in differences:
            print(f"  {difference}", file=sys.stderr)
        proceed = args.ignore_mismatches
        if proceed is None and interactive:
            from questionary import Choice

            from .utils import prompt_select

            proceed = prompt_select("How would you like to proceed?", [
                Choice("Attempt reproduction and verify the recorded hashes", True),
                Choice("Exit program", False),
            ])
            proceed = proceed is True
        if proceed is False:
            return 0
    if args.save_directory and args.model_action in (None, "save"):
        if trust_model_code:
            return _status(replay_heretic(recipe, Path(args.save_directory), trust_remote_code=True))
        return _status(replay_heretic(recipe, Path(args.save_directory)))
    from .heretic_interactive import run_reproduction_menu

    return _status(run_reproduction_menu(
        args, recipe, raw, interactive=interactive, trust_remote_code=trust_model_code,
    ))


def _collect_recipes(destination: str) -> int:
    from .heretic_reproduce import collect_reproducibles

    result = collect_reproducibles(destination)
    print(
        f"Scanned {result.scanned} public listings. Saved {result.downloaded} recipes. "
        f"Kept {result.already_stored} archived copies and skipped {result.skipped} listings."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    try:
        args = parser.parse_args(_model_argv(raw_argv))
    except SystemExit as error:
        return error.code if isinstance(error.code, int) else 2

    try:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        settings, raw_settings = _load_settings(args, interactive=interactive)
        if args.collect_reproducibles is not None:
            return _collect_recipes(args.collect_reproducibles)
        if args.model_action not in (None, "save", "upload", "chat", "benchmark"):
            raise _CliError("--model-action must be save, upload, chat, or benchmark")
        if args.reproduce is not None:
            return _reproduce_entry(args, raw_settings, interactive=interactive)
        _reject_unsupported(args, interactive=interactive)

        if args.evaluate_model is not None:
            return _status(_run_native(settings))

        journal_path = _journal_path(settings).expanduser()
        if args.n_additional_trials is not None and not journal_path.exists():
            raise _CliError("--n-additional-trials requires an existing Heretic journal")
        complete_save = args.model_action == "save" and all(
            value is not None for value in (args.save_directory, args.export_strategy, args.trial_index)
        )
        if (interactive and not complete_save) or args.model_action == "upload":
            if not interactive:
                _validate_upload(args)
                if journal_path.exists() and args.checkpoint_action is None:
                    raise _CliError("noninteractive upload requires --checkpoint-action for an existing study")
            from .heretic_interactive import run_study_menu

            return _status(run_study_menu(args, settings, raw_settings, journal_path, interactive=interactive))
        _validate_save(args)
        if journal_path.exists():
            if args.checkpoint_action == "continue":
                from .main import export_heretic_journal_trial

                return _status(export_heretic_journal_trial(
                    journal_path, settings.model, args.trial_index, Path(args.save_directory), args.export_strategy,
                    native_settings=settings, additional_trials=args.n_additional_trials or 0,
                    max_shard_size=args.max_shard_size,
                ))
            if args.checkpoint_action != "restart":
                raise _CliError(
                    f"refusing to create or append into existing study journal "
                    f"{journal_path}; pass --checkpoint-action or choose a new --study-checkpoint-dir",
                )
        if args.n_additional_trials is not None:
            raise _CliError("--n-additional-trials requires an existing Heretic journal")
        settings = settings.model_copy(update={"exit_after_optimization": True})
        export_format = "merged" if args.export_strategy == "merge" else "adapter"
        result = _run_native(
            settings,
            export_directory=Path(args.save_directory),
            export_format=export_format,
            raw_settings=raw_settings,
            trial_index=args.trial_index,
            restart=args.checkpoint_action == "restart",
        )
        return _status(result)
    except _CliError as error:
        print(error.render(), file=sys.stderr)
        return error.code
    except KeyboardInterrupt:
        print()
        print(f"{PROGRAM}: shutting down...", file=sys.stderr)
        return 0
    except Exception as error:
        print(
            f"{PROGRAM}: error: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
