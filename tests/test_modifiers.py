# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError

from iconoclast.modifiers import (
    ModifierSpec,
    load_modifier,
    normalize_parameters,
    prepare_modifier,
    validate_prepared,
)


class Prepared:
    def __init__(self):
        self.applied = []

    def suggest(self, trial):
        return {"weight": 0.5, "scope": ["layer"]}

    def apply(self, params):
        self.applied.append(params)


class ModifierTests(unittest.TestCase):
    def test_spec_defaults_and_validation(self):
        spec = ModifierSpec(name="  demo  ")
        self.assertEqual(spec.name, "demo")
        self.assertEqual(spec.rank, 1)
        self.assertEqual(spec.options, {})

        for kwargs in (
            {"name": ""},
            {"name": "   "},
            {"name": "demo", "rank": 0},
            {"name": "demo", "rank": -1},
            {"name": "demo", "extra": True},
            {"name": "demo", "options": {"scale": math.nan}},
            {"name": "demo", "options": {"scale": math.inf}},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValidationError):
                    ModifierSpec(**kwargs)

    def test_options_are_normalized_to_json(self):
        options = {"layers": (1, 2.5), "enabled": True, "limit": None}
        spec = ModifierSpec(name="demo", options=options)

        self.assertEqual(
            spec.options,
            {"layers": [1, 2.5], "enabled": True, "limit": None},
        )
        self.assertIsInstance(spec.options["layers"], list)

    def test_normalize_parameters_rejects_non_json_values(self):
        original = {"nested": {"items": (1, 2.5)}}
        normalized = normalize_parameters(original)
        self.assertEqual(normalized, {"nested": {"items": [1, 2.5]}})
        normalized["nested"]["items"].append(3)
        self.assertEqual(original, {"nested": {"items": (1, 2.5)}})

        cases = (
            ([1, 2], "must be a JSON object"),
            ({"scale": math.nan}, "non-finite"),
            ({"nested": [math.inf]}, "non-finite"),
            ({1: "value"}, "non-string key"),
            ({"value": {1, 2}}, "unsupported JSON type set"),
            ({"value": object()}, "unsupported JSON type object"),
        )
        for value, message in cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    normalize_parameters(value)

    def test_named_entry_point_factory_and_prepared_protocol(self):
        prepared = Prepared()
        calls = {}

        def factory(model, reference_prompts, contrast_prompts, options):
            calls.update(
                model=model,
                reference_prompts=reference_prompts,
                contrast_prompts=contrast_prompts,
                options=options,
            )
            return prepared

        entry_point = SimpleNamespace(name="custom", load=lambda: factory)
        with patch(
            "iconoclast.modifiers.entry_points", return_value=[entry_point]
        ) as discovery:
            loaded = load_modifier(
                {"name": "custom", "rank": 2, "options": {"layers": (1, 2)}}
            )
            result = prepare_modifier(
                loaded, "model", ["reference"], ["contrast"], {"scale": 2}
            )

        discovery.assert_called_once_with(group="iconoclast.modifiers")
        self.assertIs(loaded, factory)
        self.assertIs(result, prepared)
        self.assertEqual(
            calls,
            {
                "model": "model",
                "reference_prompts": ["reference"],
                "contrast_prompts": ["contrast"],
                "options": {"scale": 2},
            },
        )

        parameters = normalize_parameters(prepared.suggest(None))
        prepared.apply(parameters)
        self.assertEqual(
            prepared.applied, [{"weight": 0.5, "scope": ["layer"]}]
        )

    def test_absent_and_ambiguous_entry_points_rejected(self):
        with patch("iconoclast.modifiers.entry_points", return_value=[]):
            for name in ("missing", "iconoclast.modifiers:__name__"):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "unknown modifier"):
                        load_modifier(ModifierSpec(name=name))

        duplicates = [
            SimpleNamespace(name="dupe", load=lambda: lambda *args: Prepared()),
            SimpleNamespace(name="dupe", load=lambda: lambda *args: Prepared()),
        ]
        with patch(
            "iconoclast.modifiers.entry_points", return_value=duplicates
        ):
            with self.assertRaisesRegex(ValueError, "ambiguous modifier plugin"):
                load_modifier(ModifierSpec(name="dupe"))

    def test_load_errors_and_noncallable_factories_rejected(self):
        def broken_loader():
            raise RuntimeError("boom")

        with patch(
            "iconoclast.modifiers.entry_points",
            return_value=[SimpleNamespace(name="broken", load=broken_loader)],
        ):
            with self.assertRaisesRegex(
                ValueError, "could not load modifier plugin"
            ) as caught:
                load_modifier(ModifierSpec(name="broken"))
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)

        with patch(
            "iconoclast.modifiers.entry_points",
            return_value=[SimpleNamespace(name="value", load=lambda: 42)],
        ):
            with self.assertRaisesRegex(ValueError, "not callable"):
                load_modifier(ModifierSpec(name="value"))

    def test_protocol_validation(self):
        prepared = Prepared()
        self.assertIs(validate_prepared(prepared, "custom"), prepared)

        cases = (
            (object(), "suggest, apply"),
            (SimpleNamespace(suggest=lambda trial: {}), "apply"),
            (SimpleNamespace(apply=lambda params: None), "suggest"),
        )
        for value, message in cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    validate_prepared(value, "custom")

    def test_prepare_rejects_bad_factory_and_options_before_calling(self):
        with self.assertRaisesRegex(ValueError, "not callable"):
            prepare_modifier(42, "model", [], [])

        calls = []

        def factory(*args):
            calls.append(args)
            return Prepared()

        with self.assertRaisesRegex(ValueError, "non-finite"):
            prepare_modifier(factory, "model", [], [], {"scale": math.nan})
        self.assertEqual(calls, [])

        with self.assertRaisesRegex(ValueError, "missing callable"):
            prepare_modifier(lambda *args: object(), "model", [], [], {})


if __name__ == "__main__":
    unittest.main()
