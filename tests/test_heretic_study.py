import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.heretic_study import suggest_heretic_parameters


class _FakeTrial:
    def __init__(self, *, categorical=None, floats=None, integers=None):
        self.categorical = dict(categorical or {})
        self.floats = dict(floats or {})
        self.integers = dict(integers or {})
        self.calls = []

    def suggest_categorical(self, name, choices):
        self.calls.append(("categorical", name, tuple(choices)))
        return self.categorical.get(name, choices[0])

    def suggest_float(self, name, low, high, *, log=False):
        self.calls.append(("float", name, low, high, log))
        return self.floats.get(name, low)

    def suggest_int(self, name, low, high):
        self.calls.append(("int", name, low, high))
        return self.integers.get(name, low)


def _names(trial):
    return [call[1] for call in trial.calls]


def _bounds(trial):
    return {call[1]: call[2:4] for call in trial.calls if call[0] in ("float", "int")}


def _assert_bounds(case, trial, expected):
    actual = _bounds(trial)
    for name, (low, high) in expected.items():
        if isinstance(low, int) and isinstance(high, int):
            case.assertEqual(actual[name], (low, high))
        else:
            case.assertAlmostEqual(actual[name][0], low, places=12)
            case.assertAlmostEqual(actual[name][1], high, places=12)


def _suggest(trial, method, *, layer_count, components=(), good=1, bad=1):
    return suggest_heretic_parameters(
        trial,
        method,
        layer_count=layer_count,
        components=components,
        good_prompt_count=good,
        bad_prompt_count=bad,
    )


class DirectionalSamplingTests(TestCase):
    def test_exact_order_bounds_and_stored_structure(self):
        trial = _FakeTrial(
            categorical={"direction_scope": "global"},
            floats={
                "direction_index": 6.5,
                "attn.o_proj.max_weight": 1.2,
                "attn.o_proj.max_weight_position": 7.0,
                "attn.o_proj.min_weight": 0.5,
                "attn.o_proj.min_weight_distance": 2.5,
                "mlp.down_proj.max_weight": 0.75,
                "mlp.down_proj.max_weight_position": 8.0,
                "mlp.down_proj.min_weight": 0.4,
                "mlp.down_proj.min_weight_distance": 3.0,
            },
        )

        parameters = _suggest(
            trial,
            "directional",
            layer_count=10,
            components=("mlp.down_proj", "attn.o_proj"),
        )

        self.assertEqual(
            _names(trial),
            [
                "direction_scope",
                "direction_index",
                "attn.o_proj.max_weight",
                "attn.o_proj.max_weight_position",
                "attn.o_proj.min_weight",
                "attn.o_proj.min_weight_distance",
                "mlp.down_proj.max_weight",
                "mlp.down_proj.max_weight_position",
                "mlp.down_proj.min_weight",
                "mlp.down_proj.min_weight_distance",
            ],
        )
        self.assertEqual(
            trial.calls[0],
            ("categorical", "direction_scope", ("global", "per layer")),
        )
        _assert_bounds(
            self,
            trial,
            {
                "direction_index": (3.6, 8.1),
                "attn.o_proj.max_weight": (0.8, 1.5),
                "attn.o_proj.max_weight_position": (5.4, 9.0),
                "attn.o_proj.min_weight": (0.0, 1.0),
                "attn.o_proj.min_weight_distance": (1.0, 5.4),
                "mlp.down_proj.max_weight": (-0.25, 1.5),
                "mlp.down_proj.max_weight_position": (5.4, 9.0),
                "mlp.down_proj.min_weight": (0.0, 1.0),
                "mlp.down_proj.min_weight_distance": (1.0, 5.4),
            },
        )
        self.assertEqual(
            parameters,
            {
                "direction_index": 6.5,
                "weight_distributions": {
                    "attn.o_proj": {
                        "max_weight": 1.2,
                        "max_weight_position": 7.0,
                        "min_weight": 0.6,
                        "min_weight_distance": 2.5,
                    },
                    "mlp.down_proj": {
                        "max_weight": 0.75,
                        "max_weight_position": 8.0,
                        "min_weight": 0.4 * 0.75,
                        "min_weight_distance": 3.0,
                    },
                },
            },
        )
        self.assertNotIn("direction_scope", parameters)
        self.assertEqual(
            list(parameters["weight_distributions"]),
            ["attn.o_proj", "mlp.down_proj"],
        )

    def test_per_layer_scope_nulls_index_after_sampling(self):
        trial = _FakeTrial(categorical={"direction_scope": "per layer"})

        parameters = _suggest(
            trial,
            "directional",
            layer_count=3,
            components=("attn.o_proj",),
        )

        self.assertIsNone(parameters["direction_index"])
        self.assertEqual(_names(trial)[:2], ["direction_scope", "direction_index"])
        self.assertEqual(_bounds(trial)["direction_index"], (0.8, 1.8))

    def test_zero_weight_component_clamps_before_min_weight_product(self):
        trial = _FakeTrial(
            floats={
                "mlp.down_proj.max_weight": -0.25,
                "mlp.down_proj.min_weight": 1.0,
            }
        )

        parameters = _suggest(
            trial,
            "directional",
            layer_count=4,
            components=("mlp.down_proj",),
        )

        distribution = parameters["weight_distributions"]["mlp.down_proj"]
        self.assertEqual(distribution["max_weight"], 0.0)
        self.assertEqual(distribution["min_weight"], 0.0)
        self.assertEqual(
            _names(trial)[-4:],
            [
                "mlp.down_proj.max_weight",
                "mlp.down_proj.max_weight_position",
                "mlp.down_proj.min_weight",
                "mlp.down_proj.min_weight_distance",
            ],
        )

    def test_boundary_layer_count_one_and_high_samples(self):
        trial = _FakeTrial(
            floats={
                "direction_index": 0.0,
                "attn.o_proj.max_weight": 1.5,
                "attn.o_proj.max_weight_position": 0.0,
                "attn.o_proj.min_weight": 1.0,
                "attn.o_proj.min_weight_distance": 1.0,
            }
        )

        parameters = _suggest(
            trial,
            "directional",
            layer_count=1,
            components=("attn.o_proj",),
        )

        _assert_bounds(
            self,
            trial,
            {
                "direction_index": (0.0, 0.0),
                "attn.o_proj.max_weight": (0.8, 1.5),
                "attn.o_proj.max_weight_position": (0.0, 0.0),
                "attn.o_proj.min_weight": (0.0, 1.0),
                "attn.o_proj.min_weight_distance": (1.0, 1.0),
            },
        )
        self.assertEqual(
            parameters["weight_distributions"]["attn.o_proj"],
            {
                "max_weight": 1.5,
                "max_weight_position": 0.0,
                "min_weight": 1.5,
                "min_weight_distance": 1.0,
            },
        )

    def test_upstream_fixture_ranges_for_layer_counts(self):
        cases = (
            (2, (0.4, 0.9), (0.6, 1.0), (1.0, 1.0)),
            (3, (0.8, 1.8), (1.2, 2.0), (1.0, 1.2)),
            (9, (3.2, 7.2), (4.8, 8.0), (1.0, 4.8)),
            (24, (9.2, 20.7), (13.8, 23.0), (1.0, 13.8)),
        )
        for layer_count, direction, position, distance in cases:
            with self.subTest(layer_count=layer_count):
                trial = _FakeTrial()
                _suggest(
                    trial,
                    "directional",
                    layer_count=layer_count,
                    components=("attn.o_proj",),
                )
                _assert_bounds(
                    self,
                    trial,
                    {
                        "direction_index": direction,
                        "attn.o_proj.max_weight_position": position,
                        "attn.o_proj.min_weight_distance": distance,
                    },
                )


class AraSamplingTests(TestCase):
    def test_exact_order_bounds_and_stored_structure(self):
        trial = _FakeTrial(
            floats={
                "preserve_good_behavior_weight": 0.75,
                "steer_bad_behavior_weight": 0.125,
                "overcorrect_relative_weight": 1.1,
            },
            integers={
                "start_layer_index": 2,
                "end_layer_index": 9,
                "neighbor_count": 4,
            },
        )

        parameters = _suggest(
            trial,
            "ara",
            layer_count=10,
            good=20,
            bad=4,
        )

        self.assertEqual(
            _names(trial),
            [
                "start_layer_index",
                "end_layer_index",
                "preserve_good_behavior_weight",
                "steer_bad_behavior_weight",
                "overcorrect_relative_weight",
                "neighbor_count",
            ],
        )
        _assert_bounds(
            self,
            trial,
            {
                "start_layer_index": (0, 5),
                "end_layer_index": (6, 10),
                "preserve_good_behavior_weight": (0.0, 1.0),
                "steer_bad_behavior_weight": (0.0001, 1.0),
                "overcorrect_relative_weight": (0.0, 1.3),
                "neighbor_count": (1, 4),
            },
        )
        steer_call = next(
            call for call in trial.calls if call[1] == "steer_bad_behavior_weight"
        )
        self.assertIs(steer_call[4], True)
        self.assertEqual(
            parameters,
            {
                "start_layer_index": 2,
                "end_layer_index": 9,
                "preserve_good_behavior_weight": 0.75,
                "steer_bad_behavior_weight": 0.125,
                "overcorrect_relative_weight": 1.1,
                "neighbor_count": 4,
            },
        )
        self.assertIs(type(parameters["start_layer_index"]), int)
        self.assertIs(type(parameters["end_layer_index"]), int)
        self.assertIs(type(parameters["neighbor_count"]), int)

    def test_neighbor_count_upper_bound_matches_upstream_fixtures(self):
        for good, bad, upper in (
            (100, 100, 15),
            (15, 15, 15),
            (16, 14, 14),
            (2, 3, 2),
            (1, 1, 1),
        ):
            with self.subTest(good=good, bad=bad):
                trial = _FakeTrial()
                _suggest(trial, "ara", layer_count=10, good=good, bad=bad)
                self.assertEqual(_bounds(trial)["neighbor_count"], (1, upper))

    def test_boundary_layer_count_one(self):
        trial = _FakeTrial(
            integers={
                "start_layer_index": 0,
                "end_layer_index": 1,
                "neighbor_count": 1,
            },
            floats={
                "preserve_good_behavior_weight": 1.0,
                "steer_bad_behavior_weight": 1.0,
                "overcorrect_relative_weight": 1.3,
            },
        )

        parameters = _suggest(trial, "ara", layer_count=1, good=1, bad=1)

        self.assertEqual(_bounds(trial)["start_layer_index"], (0, 0))
        self.assertEqual(_bounds(trial)["end_layer_index"], (1, 1))
        self.assertEqual(_bounds(trial)["neighbor_count"], (1, 1))
        self.assertEqual(parameters["end_layer_index"], 1)

    def test_upstream_fixture_ranges_for_layer_counts(self):
        cases = (
            (2, (0, 1), (2, 2)),
            (3, (0, 1), (2, 3)),
            (10, (0, 5), (6, 10)),
            (31, (0, 15), (16, 31)),
        )
        for layer_count, start, end in cases:
            with self.subTest(layer_count=layer_count):
                trial = _FakeTrial()
                _suggest(trial, "ara", layer_count=layer_count, good=1, bad=1)
                self.assertEqual(_bounds(trial)["start_layer_index"], start)
                self.assertEqual(_bounds(trial)["end_layer_index"], end)


class InterfaceAndValidationTests(TestCase):
    def test_method_selects_stored_parameter_shape(self):
        directional = _suggest(
            _FakeTrial(categorical={"direction_scope": "global"}),
            "directional",
            layer_count=4,
            components=("attn.o_proj",),
        )
        ara = _suggest(
            _FakeTrial(),
            "ara",
            layer_count=4,
            good=2,
            bad=3,
        )

        self.assertEqual(set(directional), {"direction_index", "weight_distributions"})
        self.assertEqual(
            set(ara),
            {
                "start_layer_index",
                "end_layer_index",
                "preserve_good_behavior_weight",
                "steer_bad_behavior_weight",
                "overcorrect_relative_weight",
                "neighbor_count",
            },
        )

    def test_rejects_unknown_method(self):
        with self.assertRaisesRegex(ValueError, "method"):
            _suggest(_FakeTrial(), "plugin", layer_count=1)

    def test_rejects_invalid_model_context(self):
        for layer_count in (0, -1, True, 1.5, "4"):
            with self.subTest(layer_count=layer_count), self.assertRaisesRegex(
                ValueError, "layer_count"
            ):
                _suggest(
                    _FakeTrial(),
                    "directional",
                    layer_count=layer_count,
                    components=("attn.o_proj",),
                )

        for components in ((), ("",), ("  ",), ("a", "a"), ("a", 1), "attn.o_proj"):
            with self.subTest(components=components), self.assertRaisesRegex(
                ValueError, "component"
            ):
                _suggest(
                    _FakeTrial(),
                    "directional",
                    layer_count=2,
                    components=components,
                )

    def test_rejects_invalid_prompt_counts(self):
        for good, bad in ((0, 1), (1, 0), (-1, 1), (True, 1), (1, 1.5)):
            with self.subTest(good=good, bad=bad), self.assertRaisesRegex(
                ValueError, "prompt_count"
            ):
                _suggest(_FakeTrial(), "ara", layer_count=2, good=good, bad=bad)

    def test_unused_context_fields_are_not_validated(self):
        directional = _suggest(
            _FakeTrial(),
            "directional",
            layer_count=2,
            components=("attn.o_proj",),
            good=0,
            bad=0,
        )
        self.assertIn("direction_index", directional)

        ara = _suggest(
            _FakeTrial(),
            "ara",
            layer_count=2,
            components=(),
            good=1,
            bad=1,
        )
        self.assertEqual(ara["neighbor_count"], 1)


if __name__ == "__main__":
    import unittest

    unittest.main()
