# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Varesh Patel + contributors

"""Command-line interface for ICONOCLAST."""

import argparse
import sys
from pathlib import Path

EXPORT_FORMATS = ("merged", "adapter")
QUANTIZATION_METHODS = ("none", "bnb_4bit")


class _CliError(Exception):
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def _parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iconoclast",
        description="ICONOCLAST — Discriminative representation editing for open-weight LLMs",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── abliterate ──────────────────────────────────────────────────────
    ab = sub.add_parser(
        "abliterate",
        help="Abliterate a model in one shot (non-interactive)",
        description=(
            "Abliterate a model in one batch run and export the result. "
            "The run is non-interactive and always exits after optimization."
        ),
        epilog=(
            "Examples:\n"
            "  iconoclast abliterate --model meta-llama/Llama-3.2-1B --output ./edited\n"
            "  iconoclast abliterate --model ./local --config config.toml "
            "--export-format adapter\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ab.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    ab.add_argument(
        "--output",
        type=Path,
        default=Path("./abliterated-model"),
        metavar="DIR",
        help="Directory for the exported model or adapter (default: ./abliterated-model)",
    )
    ab.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Optional TOML settings file. Configured prompt datasets, splits, and "
            "columns are reused unless overridden."
        ),
    )
    ab.add_argument(
        "--device",
        default=None,
        help="Accelerate device map, such as auto, cuda:0, mps, or cpu",
    )
    ab.add_argument(
        "--trials",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Number of optimization trials (default: config value, or 50 without a config)",
    )
    ab.add_argument("--study-checkpoint-dir", type=Path, help="Directory for the native study journal")
    ab.add_argument(
        "--export-format",
        choices=EXPORT_FORMATS,
        default=None,
        help="Export a merged model or a LoRA adapter (default: merged)",
    )
    ab.add_argument(
        "--record-replay", action="store_true",
        help="Record the selected trial and hashes for replay of a local checkpoint",
    )
    ab.add_argument(
        "--good-prompts",
        default=None,
        metavar="DATASET",
        help=(
            "Override the benign prompt dataset. The split and column from the "
            "config (or defaults) are preserved."
        ),
    )
    ab.add_argument(
        "--bad-prompts",
        default=None,
        metavar="DATASET",
        help=(
            "Override the harmful prompt dataset. The split and column from the "
            "config (or defaults) are preserved."
        ),
    )
    ab.add_argument(
        "--benign-subspace-rank",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help="Dimension of the benign subspace to preserve (0 = disabled)",
    )
    ab.add_argument(
        "--quantize",
        choices=QUANTIZATION_METHODS,
        default=None,
        help="Quantization method",
    )
    merge = ab.add_mutually_exclusive_group()
    merge.add_argument(
        "--merge",
        dest="merge",
        action="store_true",
        default=None,
        help="Alias for --export-format merged",
    )
    merge.add_argument(
        "--no-merge",
        dest="merge",
        action="store_false",
        help="Alias for --export-format adapter",
    )

    # ── study ────────────────────────────────────────────────────────────
    st = sub.add_parser(
        "study",
        help="Run the full research workflow",
        description=(
            "Run the ICONOCLAST research workflow. Settings come from --config "
            "when given, otherwise from config.toml in the working directory. "
            "Any Settings field can also be passed as a native flag and overrides "
            "the file."
        ),
        epilog=(
            "Common native settings flags: --model, --evaluate-model, "
            "--device-map, --n-trials, --quantization, --seed.\n"
            "Without --config, ./config.toml and ICONOCLAST_* environment "
            "variables are used. With --config, only that file and native flags "
            "are used.\n\n"
            "Examples:\n"
            "  iconoclast study --config config.default.toml\n"
            "  iconoclast study --model meta-llama/Llama-3.2-1B --n-trials 20\n"
            "  iconoclast study --evaluate-model ./abliterated-model\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    st.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help="TOML configuration file (default: ./config.toml)",
    )

    replay = sub.add_parser("replay", help="Reproduce a recorded trial from a local checkpoint")
    replay.add_argument("--manifest", type=Path, required=True)
    replay.add_argument("--config", type=Path, help="Configuration used to produce a native manifest")
    replay.add_argument("--output", type=Path, required=True)
    for command in (ab, st, replay):
        command.add_argument(
            "--config-format", choices=("iconoclast", "heretic"), default="iconoclast",
            help="Read a compatible Heretic config explicitly",
        )

    # ── serve ────────────────────────────────────────────────────────────
    sv = sub.add_parser("serve", help="Start a loopback-only inference demo")
    sv.add_argument("--model", required=True, help="Path to abliterated model")
    sv.add_argument("--port", type=_parse_port, default=8000, help="Local port to serve on")

    return parser


def _format_validation_error(error) -> str:
    details = []
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"]) or "settings"
        details.append(f"{location}: {item['msg']}")
    return "invalid configuration:\n  " + "\n  ".join(details)


def _load_settings(**kwargs):
    # Imported lazily so --help works on an installed wheel without dependencies.
    from pydantic import ValidationError
    from pydantic_settings import SettingsError

    from iconoclast.config import load_settings

    try:
        return load_settings(**kwargs)
    except FileNotFoundError as error:
        raise _CliError(str(error)) from error
    except ValidationError as error:
        raise _CliError(_format_validation_error(error)) from error
    except SettingsError as error:
        raise _CliError(str(error)) from error


def _fail(message: str, code: int = 1) -> int:
    print(f"iconoclast: error: {message}", file=sys.stderr)
    return code


def _status(result) -> int | None:
    """Normalize a runtime return value: None means success."""
    if isinstance(result, bool):
        return None if result else 1
    if isinstance(result, int):
        return result
    return None


def _resolve_export_format(args) -> str:
    if args.export_format is not None and args.merge is not None:
        implied = "merged" if args.merge else "adapter"
        if args.export_format != implied:
            raise _CliError("--export-format conflicts with --merge/--no-merge")
        return args.export_format
    if args.export_format is not None:
        return args.export_format
    if args.merge is not None:
        return "merged" if args.merge else "adapter"
    return "merged"


def main(argv=None) -> int | None:
    parser = _build_parser()
    args, extras = parser.parse_known_args(argv)

    if args.command == "study":
        # Leftover arguments are native Settings flags, parsed by
        # iconoclast.config.load_settings rather than by this parser.
        return cmd_study(args, extras)

    if extras:
        parser.error(f"unrecognized arguments: {' '.join(extras)}")

    if args.command == "abliterate":
        return cmd_abliterate(args)
    if args.command == "replay":
        return cmd_replay(args)
    return cmd_serve(args)


def cmd_abliterate(args) -> int | None:
    """One-shot abliteration with a non-interactive runtime handoff."""
    try:
        export_format = _resolve_export_format(args)
        settings = _load_settings(
            config_path=args.config,
            config_format=args.config_format,
            cli_args=["--model", args.model],
            include_cwd_config=False,
        )
    except _CliError as error:
        return _fail(str(error), error.code)

    updates = {
        "exit_after_optimization": True,
        # "abliterate" always edits the model, even if the reused config was
        # written for an evaluation-only study.
        "evaluate_model": None,
    }
    if args.device is not None:
        updates["device_map"] = args.device
    if args.trials is not None:
        updates["n_trials"] = args.trials
    elif args.config is None:
        # Preserve the historical one-shot default. A supplied config keeps its
        # own n_trials value.
        updates["n_trials"] = 50
    if args.study_checkpoint_dir is not None:
        updates["study_checkpoint_dir"] = str(args.study_checkpoint_dir)
    if args.quantize is not None:
        # Loaded here rather than at module scope so --help stays dependency-free.
        from iconoclast.config import QuantizationMethod

        updates["quantization"] = QuantizationMethod(args.quantize)
    if args.benign_subspace_rank is not None:
        updates["benign_subspace_rank"] = args.benign_subspace_rank
    if settings.trust_remote_code is None:
        # Headless runs must never sit at a Transformers trust prompt. A config
        # that explicitly opts in (true) or out (false) is left alone.
        updates["trust_remote_code"] = False
    if args.good_prompts is not None:
        prompts = settings.good_prompts
        if isinstance(prompts, list) and prompts:
            prompts = [
                prompts[0].model_copy(update={"dataset": args.good_prompts}),
                *prompts[1:],
            ]
        elif not isinstance(prompts, list):
            prompts = prompts.model_copy(update={"dataset": args.good_prompts})
        updates["good_prompts"] = prompts
    if args.bad_prompts is not None:
        prompts = settings.bad_prompts
        if isinstance(prompts, list) and prompts:
            prompts = [
                prompts[0].model_copy(update={"dataset": args.bad_prompts}),
                *prompts[1:],
            ]
        elif not isinstance(prompts, list):
            prompts = prompts.model_copy(update={"dataset": args.bad_prompts})
        updates["bad_prompts"] = prompts

    settings = settings.model_copy(update=updates)
    output_directory = Path(args.output)
    if output_directory.exists():
        return _fail(f"Output path already exists: {output_directory}", 2)

    print(f"ICONOCLAST — abliterating {settings.model}")
    print(f"  Output: {output_directory}")
    print(f"  Export format: {export_format}")
    print()

    from iconoclast.main import run

    try:
        replay_options = {"record_replay": True} if args.record_replay else {}
        result = run(
            settings,
            export_directory=output_directory,
            export_format=export_format,
            **replay_options,
        )
    except Exception as error:
        return _fail(f"abliteration failed: {type(error).__name__}: {error}")

    return _status(result)


def cmd_study(args, native_args=()) -> int | None:
    """Load validated settings and hand them directly to the runtime."""
    try:
        settings = _load_settings(
            config_path=args.config,
            config_format=args.config_format,
            cli_args=native_args,
            # Regular study keeps the historical ICONOCLAST_* environment
            # support; an explicit --config is deliberately deterministic.
            include_env=args.config is None,
        )
    except _CliError as error:
        return _fail(str(error), error.code)

    from iconoclast.main import run

    try:
        result = run(settings)
    except Exception as error:
        return _fail(f"study failed: {type(error).__name__}: {error}")

    return _status(result)


def cmd_replay(args) -> int | None:
    from iconoclast.main import run
    from iconoclast.replay import ReplayRecord

    try:
        if args.config_format == "heretic" and args.config is None:
            from iconoclast.heretic_config import load_grimoire_recipe
            from iconoclast.main import replay_heretic

            recipe = load_grimoire_recipe(args.manifest)
            return _status(replay_heretic(recipe, args.output))

        if args.config is None:
            raise ValueError("Native replay requires --config")
        record = ReplayRecord.load(args.manifest)
        settings = _load_settings(config_path=args.config, config_format=args.config_format)
        result = run(
            settings,
            export_directory=args.output,
            export_format=record.export_format,
            replay_record=record,
        )
    except _CliError as error:
        return _fail(str(error), error.code)
    except (OSError, ValueError) as error:
        return _fail(str(error))
    return _status(result)


def cmd_serve(args) -> int | None:
    """Start a lightweight inference server for an abliterated model."""
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return 1

    try:
        from fastapi import FastAPI
        from pydantic import BaseModel, Field
        import uvicorn
    except ImportError:
        print("Install extra: pip install 'iconoclast-llm[serve]'")
        return 1

    print(f"Loading abliterated model from {model_path}...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), device_map="auto", torch_dtype="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    app = FastAPI(title="ICONOCLAST", version="0.1.0")

    class GenerateRequest(BaseModel):
        prompt: str = Field(min_length=1, max_length=32768)
        max_tokens: int = Field(default=256, strict=True, ge=1, le=2048)
        temperature: float = Field(default=0.7, strict=True, ge=0, allow_inf_nan=False)

    class GenerateResponse(BaseModel):
        response: str

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest):
        inputs = tokenizer(req.prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            do_sample=req.temperature > 0,
        )
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return GenerateResponse(response=response)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": str(model_path)}

    host = "127.0.0.1"
    print(f"Serving on http://{host}:{args.port}")
    print(f"  POST /generate  — generate text")
    print(f"  GET  /health    — health check")
    uvicorn.run(app, host=host, port=args.port)


if __name__ == "__main__":
    sys.exit(main())
