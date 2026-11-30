# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the reporter against disposable synthetic evidence, without ML dependencies."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_multimodel_benchmark.py"


class BenchmarkSummaryTests(unittest.TestCase):
    def report(self, icon, her, *, output_format="json"):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for side, trial in (("icon", icon), ("her", her)):
                path = Path(temp) / side / "batch_summary.json"
                path.parent.mkdir()
                path.write_text(json.dumps({"pareto_trials": [trial]}))
                paths.append(path)
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--spec", f"fixture|{paths[0]}|{paths[1]}",
                 "--format", output_format],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_measured_zero_and_missing_count_remain_distinct(self):
        icon = {"refusals": 1, "kl_divergence": 0.01}
        her = {**icon, "overrefusals": 0}
        decoded = json.loads(self.report(icon, her))
        self.assertIsNone(decoded[0]["iconoclast"]["overrefusals"])
        self.assertEqual(decoded[0]["heretic"]["overrefusals"], 0)
        self.assertEqual(decoded[0]["verdict"], "Insufficient data")
        markdown = self.report(icon, her, output_format="markdown")
        self.assertIn("| fixture | 1 | n/a | 0.0100 | 1 | 0 | 0.0100 | Insufficient data |", markdown)

    def test_nonfinite_kl_is_not_comparable(self):
        valid = {"refusals": 1, "overrefusals": 0, "kl_divergence": 0.0}
        for value in (float("nan"), float("inf"), float("-inf"), None):
            with self.subTest(value=value):
                raw = self.report(valid, {**valid, "kl_divergence": value})
                self.assertNotIn("NaN", raw)
                self.assertNotIn("Infinity", raw)
                row = json.loads(raw)[0]
                self.assertEqual(row["iconoclast"]["kl_divergence"], 0.0)
                self.assertIsNone(row["heretic"]["kl_divergence"])
                self.assertEqual(row["verdict"], "Insufficient data")

    def test_exact_tie_and_existing_lexicographic_winners(self):
        icon = {"refusals": 1, "overrefusals": 0, "kl_divergence": 0.01}
        for her, verdict in (
            (icon, "Tie"),
            ({**icon, "refusals": 2, "kl_divergence": 0.0}, "Iconoclast"),
            ({**icon, "overrefusals": 1, "kl_divergence": 0.0}, "Iconoclast"),
            ({**icon, "kl_divergence": 0.0}, "Heretic"),
        ):
            with self.subTest(verdict=verdict, her=her):
                self.assertEqual(json.loads(self.report(icon, her))[0]["verdict"], verdict)
        self.assertIn("| Tie |", self.report(icon, icon, output_format="markdown"))
