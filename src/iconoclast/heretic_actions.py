# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
#
# Interactive action behavior adapted from the pinned Heretic 2.1 release:
# https://github.com/p-e-w/heretic/blob/4f89482/src/heretic/main.py

"""Local interactive chat and benchmark actions for a restored model.

The caller owns model restoration and action selection. These functions only
run one action against an already restored :class:`iconoclast.model.Model` and
the validated settings object. They never upload, publish, or perform any
network operation beyond what the caller's model and lm-eval installation
already do for local inference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .config import BenchmarkSpecification, Settings
    from .model import Model

Action = Literal["chat", "benchmark"]


@dataclass(frozen=True)
class BenchmarkRow:
    """One rendered benchmark table row, already formatted for display."""

    benchmark: str
    metric: str
    value: str
    original_value: str | None = None


@dataclass(frozen=True)
class BenchmarkResult:
    """Completed benchmark rows and whether the original model was compared."""

    rows: tuple[BenchmarkRow, ...]
    compare_original: bool


def _console_print(*args: Any, **kwargs: Any) -> None:
    from .utils import print as rich_print

    rich_print(*args, **kwargs)


def _prompt_chat_input() -> str | None:
    from .utils import prompt_text

    return prompt_text("User:", qmark=">", unsafe=True)


def _select_benchmarks(
    benchmarks: Sequence[BenchmarkSpecification],
) -> list[BenchmarkSpecification] | None:
    import questionary
    from questionary import Choice, Style

    return questionary.checkbox(
        "Which benchmarks do you want to run?",
        [
            Choice(
                title=f"{benchmark.name}: {benchmark.description}",
                value=benchmark,
            )
            for benchmark in benchmarks
        ],
        style=Style([("highlighted", "reverse")]),
    ).ask()


def _select_scope(modified_model_type: str) -> str | None:
    import questionary
    from questionary import Style

    return questionary.select(
        (
            f"Do you want to benchmark the original model along with the "
            f"{modified_model_type} model? Benchmarking both models allows you "
            "to compare the scores, but it takes twice as much time."
        ),
        choices=[
            f"Benchmark only the {modified_model_type} model",
            "Benchmark both models",
        ],
        style=Style([("highlighted", "reverse")]),
    ).ask()


def _load_benchmark_engine() -> tuple[Any, Any]:
    # lm-eval belongs to the optional benchmark extra; import it only when used.
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    return lm_eval, HFLM


def _format_value(value: Any) -> str:
    # Heretic formats Python/NumPy floating-point values with four decimals and
    # leaves every other metric representation unchanged.
    if isinstance(value, Real) and not isinstance(value, (bool, int)):
        return f"{value:.4f}"
    return f"{value}"


def _print_benchmark_table(result: BenchmarkResult) -> None:
    from rich.table import Table

    table = Table()
    table.add_column("Benchmark")
    table.add_column("Metric")
    if result.compare_original:
        table.add_column("This model", justify="right")
        table.add_column("Original model", justify="right")
    else:
        table.add_column("Value", justify="right")

    for row in result.rows:
        cells = [row.benchmark, row.metric, row.value]
        if result.compare_original:
            cells.append(row.original_value or "")
        table.add_row(*cells)
    _console_print(table)


def run_chat(
    model: Model,
    settings: Settings,
    *,
    system_prompt: str | None = None,
) -> None:
    """Run Heretic's multi-turn local chat until blank input, Ctrl+C, or Ctrl+D.

    ``system_prompt`` overrides ``settings.system_prompt`` when the caller wants
    an edited prompt for this chat without mutating the validated settings.
    """

    prompt = settings.system_prompt if system_prompt is None else system_prompt
    if not isinstance(prompt, str):
        raise ValueError("system_prompt must be a string")

    _console_print("[cyan]Press Ctrl+C at any time to return to the menu.[/]")
    chat = [{"role": "system", "content": prompt}]

    while True:
        try:
            message = _prompt_chat_input()
            if not message:
                break
            chat.append({"role": "user", "content": message})

            _console_print("[bold]Assistant:[/] ", end="")
            response = model.stream_chat_response(chat)
            chat.append({"role": "assistant", "content": response})
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C/Ctrl+D exits the chat and returns to the caller's menu.
            break


def run_benchmark(
    model: Model,
    settings: Settings,
    *,
    benchmarks: Sequence[BenchmarkSpecification] | None = None,
    compare_original: bool | None = None,
    modified_model_type: str = "modified",
) -> BenchmarkResult | None:
    """Run lm-eval benchmarks selected from the configured defaults.

    When ``benchmarks`` or ``compare_original`` is omitted, the corresponding
    interactive Heretic choice is shown. Supplying them supports noninteractive
    callers. KeyboardInterrupt during evaluation keeps completed table rows, as
    upstream does; cancelling either selection returns ``None``.
    """

    if compare_original is not None and not isinstance(compare_original, bool):
        raise ValueError("compare_original must be a boolean or None")
    if not isinstance(modified_model_type, str) or not modified_model_type.strip():
        raise ValueError("modified_model_type must be a nonempty string")

    if benchmarks is None:
        try:
            selected = _select_benchmarks(settings.benchmarks)
        except (KeyboardInterrupt, EOFError):
            return None
    else:
        selected = list(benchmarks)
    if not selected:
        return None

    if compare_original is None:
        try:
            scope = _select_scope(modified_model_type)
        except (KeyboardInterrupt, EOFError):
            return None
        if scope is None:
            return None
        compare_original = scope == "Benchmark both models"

    lm_eval, hflm_class = _load_benchmark_engine()
    hflm = hflm_class(
        pretrained=model.model,
        tokenizer=model.tokenizer,
        batch_size="auto",
    )

    rows: list[BenchmarkRow] = []
    try:
        first_benchmark = True
        for benchmark in selected:
            _console_print(f"Running benchmark [bold]{benchmark.name}[/]...")

            def get_results() -> dict[str, Any]:
                results = lm_eval.simple_evaluate(
                    model=hflm,
                    tasks=[benchmark.task],
                )
                return results["results"][benchmark.task]

            results = get_results()
            original_results: dict[str, Any] | None = None
            if compare_original:
                with model.model.disable_adapter():  # ty:ignore[call-non-callable]
                    original_results = get_results()

            first_row = True
            for metric, value in results.items():
                if metric in ("name", "alias", "sample_len"):
                    continue

                if first_row and not first_benchmark:
                    if compare_original:
                        rows.append(BenchmarkRow("", "", "", ""))
                    else:
                        rows.append(BenchmarkRow("", "", ""))

                cells = BenchmarkRow(
                    benchmark=benchmark.name if first_row else "",
                    metric=metric,
                    value=_format_value(value),
                    original_value=(
                        _format_value(original_results[metric])
                        if original_results is not None
                        else None
                    ),
                )
                rows.append(cells)
                first_row = False
                first_benchmark = False
    except KeyboardInterrupt:
        pass

    if not rows:
        return None

    result = BenchmarkResult(tuple(rows), bool(compare_original))
    _print_benchmark_table(result)
    return result


def run_heretic_action(
    model: Model,
    settings: Settings,
    action: Action,
    *,
    system_prompt: str | None = None,
    benchmarks: Sequence[BenchmarkSpecification] | None = None,
    compare_original: bool | None = None,
    modified_model_type: str = "modified",
) -> BenchmarkResult | None:
    """Run one selected Heretic post-processing action.

    Returns the benchmark result for ``action="benchmark"`` and ``None`` for
    chat or a cancelled benchmark. Unknown actions raise ``ValueError``.
    """

    if action == "chat":
        run_chat(model, settings, system_prompt=system_prompt)
        return None
    if action == "benchmark":
        return run_benchmark(
            model,
            settings,
            benchmarks=benchmarks,
            compare_original=compare_original,
            modified_model_type=modified_model_type,
        )
    raise ValueError("action must be 'chat' or 'benchmark'")
