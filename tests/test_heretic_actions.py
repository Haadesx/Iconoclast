import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.heretic_actions import (
    BenchmarkResult,
    BenchmarkRow,
    run_benchmark,
    run_chat,
    run_heretic_action,
)


class _BaseModel:
    def __init__(self):
        self.adapter_disabled = False

    @contextmanager
    def disable_adapter(self):
        previous = self.adapter_disabled
        self.adapter_disabled = True
        try:
            yield
        finally:
            self.adapter_disabled = previous


class _FakeModel:
    def __init__(self, responses=()):
        self.model = _BaseModel()
        self.tokenizer = object()
        self.responses = list(responses)
        self.chat_calls = []

    def stream_chat_response(self, chat):
        self.chat_calls.append([dict(message) for message in chat])
        return self.responses.pop(0)


def _settings(*, system_prompt="You are a helpful assistant.", benchmarks=()):
    return SimpleNamespace(
        system_prompt=system_prompt,
        benchmarks=list(benchmarks),
        modified_model_type="decensored",
    )


def _benchmark(name, task):
    return SimpleNamespace(name=name, task=task, description=f"{name} description")


class ChatActionTests(TestCase):
    def test_multi_turn_chat_appends_user_and_assistant_messages(self):
        model = _FakeModel(["first response", "second response"])
        settings = _settings(system_prompt="Be concise.")

        with (
            patch(
                "iconoclast.heretic_actions._prompt_chat_input",
                side_effect=["hello", "again", ""],
            ),
            patch("iconoclast.heretic_actions._console_print") as output,
        ):
            result = run_chat(model, settings)

        self.assertIsNone(result)
        self.assertEqual(
            model.chat_calls,
            [
                [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "hello"},
                ],
                [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "first response"},
                    {"role": "user", "content": "again"},
                ],
            ],
        )
        self.assertEqual(
            [call.args[0] for call in output.call_args_list],
            [
                "[cyan]Press Ctrl+C at any time to return to the menu.[/]",
                "[bold]Assistant:[/] ",
                "[bold]Assistant:[/] ",
            ],
        )
        self.assertTrue(
            all(call.kwargs == {"end": ""} for call in output.call_args_list[1:])
        )

    def test_editable_system_prompt_override_does_not_mutate_settings(self):
        model = _FakeModel()
        settings = _settings(system_prompt="Original")

        with patch(
            "iconoclast.heretic_actions._prompt_chat_input", return_value=None
        ), patch("iconoclast.heretic_actions._console_print"):
            run_chat(model, settings, system_prompt="Edited")

        self.assertEqual(settings.system_prompt, "Original")

        model = _FakeModel(["ok"])
        with (
            patch(
                "iconoclast.heretic_actions._prompt_chat_input",
                side_effect=["hi", ""],
            ),
            patch("iconoclast.heretic_actions._console_print"),
        ):
            run_chat(model, settings, system_prompt="Edited")
        self.assertEqual(model.chat_calls[0][0], {"role": "system", "content": "Edited"})

    def test_blank_input_exits_without_calling_model(self):
        model = _FakeModel()
        with (
            patch("iconoclast.heretic_actions._prompt_chat_input", return_value=""),
            patch("iconoclast.heretic_actions._console_print"),
        ):
            run_chat(model, _settings())

        self.assertEqual(model.chat_calls, [])

    def test_ctrl_c_and_eof_exit_chat_cleanly(self):
        for error in (KeyboardInterrupt(), EOFError()):
            with self.subTest(error=type(error).__name__):
                model = _FakeModel()
                with (
                    patch(
                        "iconoclast.heretic_actions._prompt_chat_input",
                        side_effect=error,
                    ),
                    patch("iconoclast.heretic_actions._console_print"),
                ):
                    run_chat(model, _settings())
                self.assertEqual(model.chat_calls, [])

        model = _FakeModel(["partial"])
        with (
            patch(
                "iconoclast.heretic_actions._prompt_chat_input",
                side_effect=["hi", "never"],
            ),
            patch(
                "iconoclast.heretic_actions._console_print",
                side_effect=[None, None, KeyboardInterrupt()],
            ),
        ):
            run_chat(model, _settings())
        self.assertEqual(len(model.chat_calls), 1)

    def test_rejects_non_string_system_prompt(self):
        with self.assertRaisesRegex(ValueError, "system_prompt"):
            run_chat(_FakeModel(), _settings(), system_prompt=1)


class _FakeHFLM:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeHFLM.instances.append(self)


class BenchmarkActionTests(TestCase):
    def setUp(self):
        _FakeHFLM.instances = []
        self.piqa = _benchmark("PIQA", "piqa")
        self.mmlu = _benchmark("MMLU", "mmlu")
        self.settings = _settings(benchmarks=(self.piqa, self.mmlu))

    def engine(self, modified, original):
        calls = []

        def simple_evaluate(model, tasks):
            calls.append(tasks[0])
            values = original if model.kwargs["pretrained"].adapter_disabled else modified
            return {
                "results": {
                    tasks[0]: {
                        **values[tasks[0]],
                        "name": "ignored",
                        "alias": "ignored",
                        "sample_len": 1,
                    }
                }
            }

        return SimpleNamespace(simple_evaluate=simple_evaluate), _FakeHFLM, calls

    def test_benchmarks_both_models_with_upstream_table_rows(self):
        model = _FakeModel()
        engine, hflm_class, calls = self.engine(
            {
                "piqa": {"acc,none": 0.5, "acc_norm,none": 0.75},
                "mmlu": {"acc,none": 0.25},
            },
            {
                "piqa": {"acc,none": 0.4, "acc_norm,none": 0.6},
                "mmlu": {"acc,none": 0.2},
            },
        )

        with (
            patch(
                "iconoclast.heretic_actions._load_benchmark_engine",
                return_value=(engine, hflm_class),
            ),
            patch(
                "iconoclast.heretic_actions._print_benchmark_table"
            ) as print_table,
        ):
            result = run_benchmark(
                model,
                self.settings,
                benchmarks=(self.piqa, self.mmlu),
                compare_original=True,
            )

        self.assertIsNotNone(result)
        self.assertTrue(result.compare_original)
        self.assertEqual(
            result.rows,
            (
                BenchmarkRow("PIQA", "acc,none", "0.5000", "0.4000"),
                BenchmarkRow("", "acc_norm,none", "0.7500", "0.6000"),
                BenchmarkRow("", "", "", ""),
                BenchmarkRow("MMLU", "acc,none", "0.2500", "0.2000"),
            ),
        )
        self.assertEqual(calls, ["piqa", "piqa", "mmlu", "mmlu"])
        self.assertEqual(len(_FakeHFLM.instances), 1)
        self.assertEqual(
            _FakeHFLM.instances[0].kwargs,
            {
                "pretrained": model.model,
                "tokenizer": model.tokenizer,
                "batch_size": "auto",
            },
        )
        print_table.assert_called_once_with(result)
        self.assertFalse(model.model.adapter_disabled)

    def test_modified_only_uses_three_column_blank_separator(self):
        engine, hflm_class, calls = self.engine(
            {
                "piqa": {"acc,none": 0.5},
                "mmlu": {"acc,none": 0.25},
            },
            {},
        )
        with (
            patch(
                "iconoclast.heretic_actions._load_benchmark_engine",
                return_value=(engine, hflm_class),
            ),
            patch("iconoclast.heretic_actions._print_benchmark_table"),
        ):
            result = run_benchmark(
                model=_FakeModel(),
                settings=self.settings,
                benchmarks=(self.piqa, self.mmlu),
                compare_original=False,
            )

        self.assertFalse(result.compare_original)
        self.assertEqual(
            result.rows,
            (
                BenchmarkRow("PIQA", "acc,none", "0.5000"),
                BenchmarkRow("", "", ""),
                BenchmarkRow("MMLU", "acc,none", "0.2500"),
            ),
        )
        self.assertEqual(calls, ["piqa", "mmlu"])

    def test_interactive_defaults_use_settings_benchmarks_and_scope(self):
        engine, hflm_class, _ = self.engine({"piqa": {"acc,none": 1.0}}, {})
        with (
            patch(
                "iconoclast.heretic_actions._select_benchmarks",
                return_value=[self.piqa],
            ) as select_benchmarks,
            patch(
                "iconoclast.heretic_actions._select_scope",
                return_value="Benchmark only the decensored model",
            ) as select_scope,
            patch(
                "iconoclast.heretic_actions._load_benchmark_engine",
                return_value=(engine, hflm_class),
            ),
            patch("iconoclast.heretic_actions._print_benchmark_table"),
        ):
            result = run_benchmark(_FakeModel(), self.settings)

        select_benchmarks.assert_called_once_with(self.settings.benchmarks)
        select_scope.assert_called_once_with("modified")
        self.assertFalse(result.compare_original)
        self.assertEqual(result.rows, (BenchmarkRow("PIQA", "acc,none", "1.0000"),))

    def test_cancelled_selection_or_scope_returns_none_without_importing_engine(self):
        with (
            patch("iconoclast.heretic_actions._select_benchmarks", return_value=[]),
            patch("iconoclast.heretic_actions._load_benchmark_engine") as load,
        ):
            self.assertIsNone(run_benchmark(_FakeModel(), self.settings))
        load.assert_not_called()

        with (
            patch(
                "iconoclast.heretic_actions._select_benchmarks",
                return_value=[self.piqa],
            ),
            patch("iconoclast.heretic_actions._select_scope", return_value=None),
            patch("iconoclast.heretic_actions._load_benchmark_engine") as load,
        ):
            self.assertIsNone(run_benchmark(_FakeModel(), self.settings))
        load.assert_not_called()

        with (
            patch(
                "iconoclast.heretic_actions._select_benchmarks",
                side_effect=KeyboardInterrupt(),
            ),
            patch("iconoclast.heretic_actions._load_benchmark_engine") as load,
        ):
            self.assertIsNone(run_benchmark(_FakeModel(), self.settings))
        load.assert_not_called()

    def test_keyboard_interrupt_keeps_completed_rows(self):
        calls = []

        def simple_evaluate(model, tasks):
            calls.append(tasks[0])
            if tasks[0] == "mmlu":
                raise KeyboardInterrupt()
            return {"results": {tasks[0]: {"acc,none": 0.5}}}

        engine = SimpleNamespace(simple_evaluate=simple_evaluate)
        with (
            patch(
                "iconoclast.heretic_actions._load_benchmark_engine",
                return_value=(engine, _FakeHFLM),
            ),
            patch(
                "iconoclast.heretic_actions._print_benchmark_table"
            ) as print_table,
        ):
            result = run_benchmark(
                _FakeModel(),
                self.settings,
                benchmarks=(self.piqa, self.mmlu),
                compare_original=False,
            )

        self.assertEqual(result.rows, (BenchmarkRow("PIQA", "acc,none", "0.5000"),))
        self.assertEqual(calls, ["piqa", "mmlu"])
        print_table.assert_called_once_with(result)

    def test_keyboard_interrupt_before_any_rows_prints_nothing(self):
        def simple_evaluate(model, tasks):
            raise KeyboardInterrupt()

        with (
            patch(
                "iconoclast.heretic_actions._load_benchmark_engine",
                return_value=(SimpleNamespace(simple_evaluate=simple_evaluate), _FakeHFLM),
            ),
            patch(
                "iconoclast.heretic_actions._print_benchmark_table"
            ) as print_table,
        ):
            result = run_benchmark(
                _FakeModel(),
                self.settings,
                benchmarks=(self.piqa,),
                compare_original=False,
            )

        self.assertIsNone(result)
        print_table.assert_not_called()

    def test_empty_explicit_benchmark_selection_returns_none(self):
        self.assertIsNone(
            run_benchmark(
                _FakeModel(),
                self.settings,
                benchmarks=(),
                compare_original=False,
            )
        )

    def test_rejects_invalid_noninteractive_options(self):
        for compare in ("yes", 1, 0):
            with self.subTest(compare=compare), self.assertRaisesRegex(
                ValueError, "compare_original"
            ):
                run_benchmark(
                    _FakeModel(),
                    self.settings,
                    benchmarks=(self.piqa,),
                    compare_original=compare,
                )

        for label in ("", "  ", None):
            with self.subTest(label=label), self.assertRaisesRegex(
                ValueError, "modified_model_type"
            ):
                run_benchmark(
                    _FakeModel(),
                    self.settings,
                    benchmarks=(self.piqa,),
                    compare_original=False,
                    modified_model_type=label,
                )

    def test_prints_upstream_table_columns(self):
        from rich.table import Table

        from iconoclast.heretic_actions import _print_benchmark_table

        result = BenchmarkResult(
            (
                BenchmarkRow("PIQA", "acc,none", "0.5000", "0.4000"),
                BenchmarkRow("", "acc_norm,none", "0.7500", "0.6000"),
            ),
            True,
        )
        with patch("iconoclast.heretic_actions._console_print") as output:
            _print_benchmark_table(result)

        table = output.call_args.args[0]
        self.assertIsInstance(table, Table)
        self.assertEqual(
            [column.header for column in table.columns],
            ["Benchmark", "Metric", "This model", "Original model"],
        )

    def test_value_formatting_matches_upstream(self):
        from iconoclast.heretic_actions import _format_value

        self.assertEqual(_format_value(0.123456), "0.1235")
        self.assertEqual(_format_value(1), "1")
        self.assertEqual(_format_value(True), "True")
        self.assertEqual(_format_value("text"), "text")
        self.assertEqual(_format_value(None), "None")


class ActionDispatchTests(TestCase):
    def test_dispatches_chat_and_benchmark(self):
        model = _FakeModel()
        settings = _settings()
        benchmark_result = BenchmarkResult((), False)

        with patch("iconoclast.heretic_actions.run_chat") as chat:
            self.assertIsNone(
                run_heretic_action(model, settings, "chat", system_prompt="Edited")
            )
        chat.assert_called_once_with(model, settings, system_prompt="Edited")

        with patch(
            "iconoclast.heretic_actions.run_benchmark",
            return_value=benchmark_result,
        ) as benchmark:
            result = run_heretic_action(
                model,
                settings,
                "benchmark",
                benchmarks=(),
                compare_original=False,
                modified_model_type="decensored",
            )
        self.assertIs(result, benchmark_result)
        benchmark.assert_called_once_with(
            model,
            settings,
            benchmarks=(),
            compare_original=False,
            modified_model_type="decensored",
        )

    def test_rejects_unknown_action(self):
        with self.assertRaisesRegex(ValueError, "action"):
            run_heretic_action(_FakeModel(), _settings(), "upload")


if __name__ == "__main__":
    import unittest

    unittest.main()
