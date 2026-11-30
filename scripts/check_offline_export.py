import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from check_offline_cpu_study import create_fixture


def checkpoint_hashes(path):
    hashes = {}
    for file in path.rglob("*"):
        if file.is_file():
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[str(file.relative_to(path))] = digest.hexdigest()
    return hashes


def exercise(workdir, args):
    import optuna
    import torch
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    env = {key: value for key, value in os.environ.items() if not key.startswith("ICONOCLAST_")}
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
    )
    device = args.device
    model, _, config_body = create_fixture(
        workdir, layers=3, model=args.base_model, text_prompts=True, architecture=args.architecture
    )
    original_hashes = checkpoint_hashes(model)
    assert original_hashes, f"No base checkpoint files found in {model}"
    config = workdir / "fixture.toml"
    custom_scorers = args.edit_method == "ara"
    config.write_text(
        f"device_map = {json.dumps(device)}\nn_startup_trials = 2\n"
        + f"edit_method = {json.dumps(args.edit_method)}\nara_rank = 2\nara_iterations = 12\n"
        + f"ara_preserve_row_magnitudes = {json.dumps(args.preserve_row_magnitudes)}\n"
        + (f"modifier = {{name = {json.dumps(args.modifier_plugin)}, rank = 1}}\n"
           if args.modifier_plugin else "")
        + (
            'scorers = [{name = "kl", key = "kl_divergence", options = {prompts = '
            '{dataset = "fixture-prompts.txt", split = "train[5:]", column = "text"}}}, '
            '{name = "length", key = "benign_response_length", direction = "maximize"}, '
            '{name = "refusals", key = "benign_overrefusals", direction = "report"}]\n'
            if custom_scorers else ""
        )
        + config_body,
        encoding="utf-8",
    )
    cli = Path(sys.executable).with_name("iconoclast")

    def run(*options, fails=False):
        result = subprocess.run(
            [str(cli), *options],
            cwd=workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )
        if (result.returncode != 0) != fails:
            raise RuntimeError(f"{' '.join(options)} returned {result.returncode}\n{result.stdout}")
        return result.stdout

    def completed_trials():
        (journal,) = (workdir / "journal").glob("*.jsonl")
        storage = JournalStorage(JournalFileBackend(str(journal)))
        study = optuna.load_study(study_name="iconoclast", storage=storage)
        return study.get_trials(states=[optuna.trial.TrialState.COMPLETE])

    one_shot = (
        "abliterate", "--model", str(model), "--config", str(config), "--device", device,
        "--quantize", args.quantization,
    )
    run(*one_shot, "--trials", "1", "--output", "merged-first")
    (first_trial,) = completed_trials()
    replay_flags = ("--record-replay",) if args.base_model is None else ()
    run(*one_shot, "--trials", "2", "--output", "merged-final", *replay_flags)
    resumed_trials = completed_trials()
    assert len(resumed_trials) == 2
    if custom_scorers:
        assert all(len(trial.values) == 2 for trial in resumed_trials)
        assert all(set(trial.user_attrs["scores"]) == {"kl", "length", "refusals"}
                   for trial in resumed_trials)
    if args.modifier_plugin:
        assert all(trial.user_attrs["modifier_parameters"] for trial in resumed_trials)
    assert resumed_trials[0].number == first_trial.number
    assert resumed_trials[0].params == first_trial.params
    assert resumed_trials[0].values == first_trial.values
    assert resumed_trials[1].params != first_trial.params
    merged_hashes = checkpoint_hashes(workdir / "merged-final")
    run(*one_shot, "--trials", "2", "--output", "merged-final", fails=True)
    assert checkpoint_hashes(workdir / "merged-final") == merged_hashes
    run(
        *one_shot, "--trials", "2", "--output", "adapter-final", "--export-format", "adapter",
        *replay_flags,
    )
    assert len(completed_trials()) == 2
    assert checkpoint_hashes(model) == original_hashes
    assert (workdir / "merged-final" / "model.safetensors").is_file()
    assert (workdir / "adapter-final" / "adapter_model.safetensors").is_file()
    assert (workdir / "journal" / "batch_summary.json").is_file()
    run("study", "--config", str(config), "--evaluate-model", "./merged-final")

    if replay_flags:
        relocated_base = shutil.copytree(model, workdir / "relocated-base")
        replay_config = workdir / "replay-config.toml"
        training_config = config.read_text().split("[good_evaluation_prompts]", 1)[0]
        replay_config.write_text(
            training_config.replace(json.dumps(str(model)), json.dumps(str(relocated_base))),
            encoding="utf-8",
        )
        for export, weights in (
            ("merged-final", "model.safetensors"),
            ("adapter-final", "adapter_model.safetensors"),
        ):
            output = workdir / f"reproduced-{export}"
            run("replay", "--manifest", f"{export}/replay.json", "--config", str(replay_config),
                "--output", str(output))
            assert checkpoint_hashes(output)[weights] == checkpoint_hashes(workdir / export)[weights]
        prompts = workdir / "fixture-prompts.txt"
        original_prompts = prompts.read_text()
        prompts.write_text(original_prompts.replace("name red", "name blue", 1))
        failure = run(
            "replay", "--manifest", "merged-final/replay.json", "--config", str(replay_config),
            "--output", "changed-input", fails=True,
        )
        assert "Replay input mismatch: prompts_sha256" in failure
        assert not (workdir / "changed-input").exists()
        failure = run(*one_shot, "--trials", "3", "--output", "changed-study", fails=True)
        assert "Study inputs changed (prompts_sha256)" in failure
        prompts.write_text(original_prompts)
        base_config = model / "config.json"
        original_config = base_config.read_bytes()
        base_config.write_bytes(original_config + b"\n")
        failure = run(*one_shot, "--trials", "3", "--output", "changed-study", fails=True)
        assert "Study inputs changed (base_sha256)" in failure
        base_config.write_bytes(original_config)
        assert len(completed_trials()) == 2
        assert not (workdir / "changed-study").exists()

    def load_model(folder):
        return AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, device_map=device, dtype=torch.float32
        ).eval()

    tokenizer = AutoTokenizer.from_pretrained(workdir / "merged-final", local_files_only=True)
    inputs = tokenizer("name red", return_tensors="pt").to(device)
    with torch.inference_mode():
        base = load_model(model)
        base_logits = base(**inputs).logits
        adapter = PeftModel.from_pretrained(base, workdir / "adapter-final", local_files_only=True)
        adapter_logits = adapter(**inputs).logits
        del adapter, base
        merged = load_model(workdir / "merged-final")
        merged_logits = merged(**inputs).logits
    assert torch.isfinite(merged_logits).all().item()
    torch.testing.assert_close(merged_logits, adapter_logits, atol=5e-4, rtol=5e-4)
    difference = (base_logits - merged_logits).abs().max().item()
    assert difference > 1e-6, "Exported weights made no measurable change"
    return {
        "device": device,
        "quantization": args.quantization,
        "edit_method": args.edit_method,
        "preserve_row_magnitudes": args.preserve_row_magnitudes,
        "modifier_plugin": args.modifier_plugin,
        "custom_scorers_verified": custom_scorers,
        "base_model": f"synthetic-{args.architecture}" if args.base_model is None else model.name,
        "initial_trials": 1,
        "resumed_trials": len(resumed_trials),
        "exports_reloaded": ["merged", "adapter"],
        "base_checkpoint_unchanged": True,
        "existing_output_unchanged": True,
        "replay_hash_verified": bool(replay_flags),
        "max_abs_base_vs_merged_logit_delta": difference,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so assertions are enabled")
    parser = argparse.ArgumentParser(description="Verify the installed offline edit workflow.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--quantization", choices=("none", "bnb_4bit"), default="none")
    parser.add_argument("--edit-method", choices=("directional", "ara", "plugin"), default="directional")
    parser.add_argument("--preserve-row-magnitudes", action="store_true")
    parser.add_argument("--modifier-plugin")
    parser.add_argument("--architecture", choices=("llama", "gpt_neox", "opt"), default="llama")
    parser.add_argument("--base-model", type=lambda value: Path(value).resolve(strict=True))
    arguments = parser.parse_args()
    with TemporaryDirectory(prefix="iconoclast-offline-export-") as scratch:
        result = exercise(Path(scratch), arguments)
    print("OFFLINE_EXPORT_RESULT " + json.dumps(result, sort_keys=True, allow_nan=False))
