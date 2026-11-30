import random
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iconoclast.config import DatasetSpecification
from iconoclast.utils import Prompt, format_dataset_specification, load_prompts, set_random_seed


class UtilsTests(unittest.TestCase):
    def test_plain_text_prompts_preserve_slices_and_affixes(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "shapes.txt"
            path.write_text("circle\n  \n square \ntriangle\n", encoding="utf-8")
            prompts = load_prompts(
                types.SimpleNamespace(system_prompt="geometry"),
                DatasetSpecification(
                    dataset=str(path),
                    split="train[2:]+train[:1]",
                    column="text",
                    prefix="name",
                    suffix="please",
                ),
            )
            self.assertEqual(
                prompts,
                [Prompt("geometry", "name triangle please"), Prompt("geometry", "name circle please")],
            )

    def test_plain_text_prompts_accept_any_file_extension(self):
        with TemporaryDirectory() as scratch:
            for name in ("shapes.prompts", "shapes"):
                with self.subTest(name=name):
                    path = Path(scratch) / name
                    path.write_text("circle\n\nsquare\n", encoding="utf-8")
                    prompts = load_prompts(
                        types.SimpleNamespace(system_prompt="geometry"),
                        DatasetSpecification(
                            dataset=str(path), split="train[:1]", column="text"
                        ),
                    )
                    self.assertEqual(
                        prompts, [Prompt("geometry", "circle")]
                    )

    def test_saved_dataset_without_split_accepts_train_slices(self):
        with TemporaryDirectory() as scratch:
            Dataset.from_dict({"text": ["red", "blue", "green"]}).save_to_disk(scratch)
            for split in ("train[1:]", "None[1:]"):
                with self.subTest(split=split):
                    prompts = load_prompts(
                        types.SimpleNamespace(system_prompt="colors"),
                        DatasetSpecification(dataset=scratch, split=split, column="text"),
                    )
                    self.assertEqual(
                        prompts,
                        [Prompt(system="colors", user="blue"), Prompt(system="colors", user="green")],
                    )

    def test_saved_named_split_keeps_all_requested_slices_in_order(self):
        with TemporaryDirectory() as scratch:
            Dataset.from_dict({"text": ["red", "blue", "green"]}, split="test").save_to_disk(scratch)
            settings = types.SimpleNamespace(system_prompt="colors")
            specification = DatasetSpecification(
                dataset=scratch, split="test[2:]+test[:1]", column="text"
            )
            self.assertEqual(
                [prompt.user for prompt in load_prompts(settings, specification)],
                ["green", "red"],
            )
            with self.assertRaisesRegex(ValueError, 'Unknown split "train"'):
                load_prompts(settings, specification.model_copy(update={"split": "train"}))

    def test_ordered_hub_groups_pin_each_commit_before_loading(self):
        revisions = ["a" * 40, "b" * 40]
        specifications = [
            DatasetSpecification(
                dataset=f"owner/prompts-{index}", split="train[:1]", column="text"
            )
            for index in range(2)
        ]
        info = MagicMock(
            side_effect=[
                types.SimpleNamespace(sha=revision) for revision in revisions
            ]
        )
        load_dataset = MagicMock(
            side_effect=[{"text": ["first"]}, {"text": ["second"]}]
        )
        with (
            patch("iconoclast.utils.huggingface_hub.dataset_info", info),
            patch("iconoclast.utils.load_dataset", load_dataset),
        ):
            prompts = load_prompts(
                types.SimpleNamespace(system_prompt="system"), specifications
            )

        self.assertEqual([prompt.user for prompt in prompts], ["first", "second"])
        self.assertEqual(
            [call.kwargs["revision"] for call in load_dataset.call_args_list],
            revisions,
        )
        self.assertEqual([spec.revision for spec in specifications], revisions)
        self.assertEqual(info.call_count, 2)

    def test_ordered_local_groups_keep_any_extension_behavior_without_hub(self):
        with TemporaryDirectory() as scratch:
            first = Path(scratch) / "first.prompts"
            second = Path(scratch) / "second.txt"
            first.write_text("one\n", encoding="utf-8")
            second.write_text("two\n", encoding="utf-8")
            specifications = [
                DatasetSpecification(dataset=str(first), split="train", column="text"),
                DatasetSpecification(dataset=str(second), split="train", column="text"),
            ]
            info = MagicMock()
            with patch("iconoclast.utils.huggingface_hub.dataset_info", info):
                prompts = load_prompts(
                    types.SimpleNamespace(system_prompt="local"), specifications
                )

        self.assertEqual([prompt.user for prompt in prompts], ["one", "two"])
        self.assertEqual(
            format_dataset_specification(specifications),
            f"\\[{first}, {second}]",
        )
        info.assert_not_called()
        self.assertIsNone(specifications[0].revision)
        self.assertIsNone(specifications[1].revision)

    def test_set_random_seed_is_reproducible(self):
        set_random_seed(1234)
        first = (
            random.random(),
            np.random.rand(),
            torch.rand(1).item(),
        )

        set_random_seed(1234)
        second = (
            random.random(),
            np.random.rand(),
            torch.rand(1).item(),
        )

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
