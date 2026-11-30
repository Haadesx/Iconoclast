# SPDX-License-Identifier: AGPL-3.0-or-later

import io
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.heretic_config import translate_heretic_config  # noqa: E402
from iconoclast.heretic_evaluate import evaluate_heretic  # noqa: E402
from iconoclast.main import JournalSettings  # noqa: E402


class HereticEvaluateTests(unittest.TestCase):
    def test_scoring_uses_only_scorer_prompts_and_never_opens_a_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "scorer-prompts.txt"
            prompts.write_text("name blue\nname green\n", encoding="utf-8")
            journal = root / "journal"
            settings = JournalSettings.model_validate(translate_heretic_config({
                "model": "original",
                "evaluate_model": "evaluated",
                "batch_size": 2,
                "response_prefix": "",
                "quantization": "bnb_4bit",
                "study_checkpoint_dir": str(journal),
                "seed": 123,
                "scorers": [{
                    "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                    "optimization": "none",
                }],
                "scorer": {"KLDivergence": {"prompts": {"dataset": str(prompts)}}},
            }))
            output = io.StringIO()
            with patch("iconoclast.heretic_evaluate.Model") as constructor, redirect_stdout(output):
                model = constructor.return_value
                model.model.disable_adapter.side_effect = nullcontext
                model.get_logprobs_batched.return_value = torch.tensor([[0.]])
                evaluate_heretic(settings)

            model.use_heretic_prompt_rendering.assert_called_once()
            model.reset_model.assert_called_once()
            self.assertEqual(model.model.disable_adapter.call_count, 2)
            self.assertEqual(model.get_logprobs_batched.call_count, 2)
            for call in model.get_logprobs_batched.call_args_list:
                self.assertEqual([prompt.user for prompt in call.args[0]], ["name blue", "name green"])
            self.assertEqual(model.response_prefix, "")
            self.assertEqual(settings.model, "original")
            self.assertFalse(journal.exists())
            self.assertIn("Baseline KL divergence: 0 (by definition)", output.getvalue())
            self.assertIn("* KL divergence: 0.0000", output.getvalue())
