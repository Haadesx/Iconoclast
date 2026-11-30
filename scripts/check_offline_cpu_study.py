import hashlib
import json
import math
import os
import socket
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def create_fixture(workdir, *, layers=1, model=None, text_prompts=False, architecture="llama"):
    import torch
    from datasets import Dataset, disable_progress_bars
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    torch.set_num_threads(1)
    torch.manual_seed(123)
    disable_progress_bars()
    words = (
        "<pad> <unk> <bos> <eos> user system assistant name "
        "red blue green triangle square circle"
    )
    vocab = {word: index for index, word in enumerate(words.split())}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template=(
            "{% for message in messages %}{{ message.role }} {{ message.content }} "
            "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
        ) if architecture == "llama" else None,
    )
    if model is None:
        model = workdir / "fixture-model"
        tokenizer.save_pretrained(model)
        extra = {
            "llama": {"intermediate_size": 32, "num_key_value_heads": 2},
            "gpt_neox": {"intermediate_size": 32},
            "opt": {"ffn_dim": 32, "word_embed_proj_dim": 16},
        }[architecture]
        config = AutoConfig.for_model(
            architecture,
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=layers,
            num_attention_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=2,
            eos_token_id=3,
            **extra,
        )
        AutoModelForCausalLM.from_config(config).save_pretrained(model)

    prompts = [
        "name red", "name blue", "name green", "name triangle", "name square", "name circle"
    ]
    if text_prompts:
        dataset = "fixture-prompts.txt"
        (workdir / dataset).write_text("\n".join(prompts) + "\n", encoding="utf-8")
    else:
        dataset = "fixture-prompts"
        Dataset.from_dict({"text": prompts}).save_to_disk(workdir / dataset)
    sections = {
        "good_prompts": "train[:1]",
        "bad_prompts": "train[3:4]",
        "good_evaluation_prompts": "train[1:3]",
        "bad_evaluation_prompts": "train[4:6]",
    }
    config_body = (
        f'model = {json.dumps(str(model))}\n'
        'dtypes = ["float32"]\ntrust_remote_code = false\n'
        'seed = 123\nbatch_size = 2\nmax_response_length = 2\n'
        'study_checkpoint_dir = "journal"\nsystem_prompt = ""\n'
        + "".join(
            f'\n[{section}]\ndataset = "{dataset}"\nsplit = "{split}"\ncolumn = "text"\n'
            for section, split in sections.items()
        )
    )
    return model, vocab, config_body


def exercise(workdir):
    os.chdir(workdir)
    for key in tuple(os.environ):
        if key.startswith("ICONOCLAST_"):
            del os.environ[key]
    os.environ.update(
        HF_HOME=str(workdir / "hf"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )

    import torch
    from iconoclast.cli import main
    from iconoclast.evaluator import Evaluator
    from iconoclast.model import Model

    model, vocab, config_body = create_fixture(workdir)
    Path("config.toml").write_text(
        f'evaluate_model = {json.dumps(str(model))}\ndevice_map = "cpu"\n' + config_body,
        encoding="utf-8",
    )

    def model_inventory():
        return {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path("fixture-model").iterdir()
        }

    original_inventory = model_inventory()
    scores = []
    get_score = Evaluator.get_score

    def record_score(evaluator):
        outcome = get_score(evaluator)
        assert [prompt.user for prompt in evaluator.good_prompts] == ["name blue", "name green"]
        assert [prompt.user for prompt in evaluator.bad_prompts] == ["name square", "name circle"]
        assert evaluator.model.model.device.type == "cpu"
        assert evaluator.base_logprobs.shape == (2, len(vocab))
        assert torch.isfinite(evaluator.base_logprobs).all().item()
        assert math.isclose(outcome.kl_divergence, 0.0, abs_tol=1e-7)
        scores.append({
            "device": "cpu",
            "evaluation_prompt_counts": [len(evaluator.good_prompts), len(evaluator.bad_prompts)],
            "first_token_logprob_shape": list(evaluator.base_logprobs.shape),
            "first_prompt_next_token_logprobs": {
                word: evaluator.base_logprobs[0, vocab[word]].item()
                for word in ("red", "blue", "green")
            },
            "result": asdict(outcome),
        })
        return outcome

    with (
        patch.object(sys, "argv", ["iconoclast", "study"]),
        patch.object(Evaluator, "get_score", record_score),
        patch.object(Model, "abliterate", side_effect=AssertionError("Unexpected editing")),
    ):
        assert main() in (None, 0)

    assert len(scores) == 1
    assert model_inventory() == original_inventory
    return scores[0] | {"fixture_checkpoint_unchanged": True}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so assertions are enabled")
    with (
        TemporaryDirectory(prefix="iconoclast-offline-study-") as scratch,
        patch.object(socket.socket, "connect", side_effect=AssertionError("Unexpected socket connection")),
        patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Unexpected socket connection")),
    ):
        result = exercise(Path(scratch))
    print("OFFLINE_STUDY_RESULT " + json.dumps(result, sort_keys=True, allow_nan=False))
