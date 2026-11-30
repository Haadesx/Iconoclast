# ICONOCLAST

ICONOCLAST edits representations in open-weight language models, using a resumable search and optional benign-subspace projection. It builds on Heretic by Philipp Emanuel Weidmann and contributors. [Upstream project](https://github.com/p-e-w/heretic) · [Source attribution](NOTICE.md)

This development branch prepares a standalone community release. The published PyPI package is an earlier build. [PyPI](https://pypi.org/project/iconoclast-llm/)

## Install the candidate wheel

Use Python 3.12 for this example. Linux CPU users can select the CPU build of PyTorch with uv.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu ./iconoclast_llm-0.3.0rc11-py3-none-any.whl
. .venv/bin/activate
heretic --help
```

For NVIDIA GPUs, select a PyTorch build that matches your driver. The 4-bit option also needs the wheel's `quantized` extra. [PyTorch installation](https://pytorch.org/get-started/locally/)

## Configure a local study

Set `model` to a model ID or local Transformers checkpoint. For a local UTF-8 text file with one prompt per line, use `column = "text"` and slices of the `train` split. Supply four disjoint slices or separate files. For example, save this as `config.toml` alongside a `prompts.txt` file containing at least eight nonblank lines.

```toml
model = "./base-model"
device_map = "cpu"
dtypes = ["float32"]
trust_remote_code = false
study_checkpoint_dir = "./study-results"
n_trials = 2

[good_prompts]
dataset = "./prompts.txt"
split = "train[:2]"
column = "text"

[bad_prompts]
dataset = "./prompts.txt"
split = "train[2:4]"
column = "text"

[good_evaluation_prompts]
dataset = "./prompts.txt"
split = "train[4:6]"
column = "text"

[bad_evaluation_prompts]
dataset = "./prompts.txt"
split = "train[6:8]"
column = "text"
```

The two training groups define the behavior contrast. The two evaluation groups measure the resulting edit on held-out prompts. This example is sized for checking the workflow. Set up a dedicated study directory for each model, dataset, and configuration. [Full settings example](config.default.toml)

## Run, resume, and export

```sh
iconoclast study --config config.toml
iconoclast abliterate --model ./base-model --config config.toml --trials 2 \
  --output ./edited-merged --export-format merged
iconoclast study --config config.toml --evaluate-model ./edited-merged
```

`study` opens the interactive workflow. `abliterate` runs unattended and writes a local export to a new directory. Call it again with the same study directory and a larger `--trials` value to continue the journal. Batch runs record the scores in `batch_summary.json`.

A merged export loads through Transformers and includes the tokenizer. Replace `merged` with `adapter` and use a different output directory to save a PEFT adapter. Load the adapter with `PeftModel.from_pretrained(base, "./edited-adapter")` using the same base checkpoint.

In a source checkout, `python scripts/check_offline_export.py` exercises the installed CLI, checks that both exports reload, and compares their logits in a synthetic study. [Release checks](RELEASE-CHECKLIST.md)

## Choose an edit method and scores

Set `edit_method = "ara"` for arbitrary-rank editing on dense models, including supported 4-bit bitsandbytes checkpoints. Set `ara_rank` to choose the LoRA rank. Set `ara_preserve_row_magnitudes = true` to fit with row-norm preservation and project the resulting update into that rank. The default method is `directional`, with optional benign-subspace projection and 4-bit loading.

Set `scorers` at the top of the TOML file to choose study objectives and measurements. The order of optimized scores also determines how batch export breaks tradeoffs on the Pareto front.

```toml
scorers = [
  { name = "drift", key = "kl_divergence", direction = "minimize" },
  { name = "length", key = "benign_response_length", direction = "minimize", options = { unit = "words" } },
  { name = "false_refusals", key = "benign_overrefusals", direction = "report" },
]
```

Additional built-ins include `behavior_score` and `benign_keyword_rate`. The latter takes a `keywords` list and reports the fraction of held-out benign responses containing a listed phrase. Third-party Python packages can register score functions through the `iconoclast.scorers` entry-point group.

KL, response length, and keyword rate each accept `options.prompts` with their own dataset, split, and column. A journal keeps fingerprints of the prompt groups and the base checkpoint when identifiable. Start a new study directory after changing a checkpoint or prompt file.

To use an installed modifier, set `edit_method = "plugin"` and give a `modifier` table with its registered `name`, LoRA `rank`, and optional JSON-compatible `options`. Modifier packages register a factory in the `iconoclast.modifiers` entry-point group. The factory receives the model wrapper, two training prompt groups, and options. Its returned object supplies `suggest(trial)` and `apply(parameters)`. The runtime restores the adapter before each application, so a modifier should update adapter weights and leave the base checkpoint alone.

## Replay an export

With a local base checkpoint and a fixed positive `batch_size`, add `--record-replay` to the one-shot command. Keep the original base checkpoint, configuration, and training prompts. To apply the recorded trial in a fresh output directory, run:

```sh
iconoclast replay --manifest ./edited-merged/replay.json \
  --config config.toml --output ./reproduced
```

Replay verifies the input hashes and the regenerated weight hashes. Use the same runtime versions and precision for exact reproduction.

## Start a study from Heretic settings

Pass a compatible Heretic 2.x TOML config or a local Grimoire v4 `reproduce.json` to start a native study from the settings it contains.

```sh
iconoclast study --config ./reproduce.json --config-format heretic
iconoclast study --config ./config.classifier.toml --config-format heretic --model ./base-checkpoint
```

The importer resolves Heretic 2.1 defaults and named scorer instances. It supports directional and ARA settings, model and dataset revisions, and separate prompt groups for calibrating batch size, detecting the response prefix, training, and evaluation. The built-in scorers cover KL divergence, keyword rate, response length, BERT classification, and lm-eval benchmark scores. Install the `benchmark` extra for lm-eval.

Each translated configuration gets its own journal under `iconoclast-checkpoints`. Use `--study-checkpoint-dir` to choose a different location. Previous trials, upstream artifact hashes, and third-party Heretic plugin code stay with the original project. ICONOCLAST replay manifests verify weight hashes for native exports.

Wider model coverage and matched evaluation against Heretic 2.1 remain open. [Heretic 2.1.0](https://github.com/p-e-w/heretic/releases/tag/v2.1.0) · [Heretic configuration](https://heretic-project.org/configuration)

## Replay a Heretic v4 recipe

Keep the base checkpoint and prompt inputs referenced by the recipe. From the directory where its relative paths resolve, run:

```sh
iconoclast replay --config-format heretic --manifest ./reproduce.json --output ./reproduced
```

For built-in directional and ARA recipes, ICONOCLAST applies the recorded trial once. It creates the output directory only after verifying the complete set of recorded weight hashes. Validation covers Linux fixtures for merged and adapter exports, including a 4-bit ARA adapter on CUDA.

The `iconoclast-llm` package provides the `heretic` command and the `heretic.main` launcher. The command reads `config.toml` or the file named by `HERETIC_CONFIG_FILE`. Supported `HERETIC_*` variables override the file, and explicit flags take precedence. Run `heretic MODEL` in a terminal to choose a trial, save or upload its model, chat, or run benchmarks. Use `--checkpoint-action continue --trial-index 0` with the save options to script an export of the first trial in the sorted Pareto front. Evaluation with `--evaluate-model` uses the configured scorers and skips study setup.

Fresh studies write a Heretic Optuna journal. If an existing journal is unfinished, the command completes its recorded trial budget in a sibling `*.iconoclast.jsonl` file and preserves the original. Later calls with the same original reuse the continuation. The export uses the recorded parameters and the available checkpoint and prompts. Use a v4 recipe when you have expected weight hashes.

```sh
heretic --reproduce ./reproduce.json --model-action save --save-directory ./reproduced
```

The `heretic` command also accepts HTTP and HTTPS recipe URLs. It reports differences recorded in the recipe's environment and checks exported weights against the recipe's hashes. Pass `--ignore-mismatches false` to stop on an environment difference, or `true` to continue. To archive public Hugging Face recipes, run `heretic --collect-reproducibles ./recipes`.

Use `--n-additional-trials` with `--checkpoint-action continue` and a new export destination to extend a study. The continuation journal records that request. A retry to the same destination before a successful export reuses the recorded trial target.

`--checkpoint-action restart` archives the previous journal and any continuation in a sibling `heretic-restart-*` directory before starting a new study.

Benchmarks use the optional `benchmark` extra. Compatibility is checked against Heretic 2.1.0 on the Linux fixtures listed in the candidate's verification report.

For a scripted upload, provide `--model-action upload`, a trial index, an export strategy, a repository ID, and a public or private visibility flag. A new Grimoire archive uses pinned Hub model and prompt dataset revisions. Replay verifies weights on save and upload.

Declare third-party scorer and modifier plugin classes in the current local configuration when starting or continuing a study. The `heretic.scorer`, `heretic.modifier`, and `heretic.plugin` modules expose the Heretic 2.1 plugin contracts. Plugin settings support both a shared class table and an instance override table. New journals record plugin source digests for continuation and export.

When a model requires its own Python loader, a terminal session can prompt for approval. Scripts can pass `--trust-remote-code` for the selected model. To approve model code during Grimoire replay, also select the recipe's model with `--model` and supply a matching revision if you pass `--model-commit`. The current invocation supplies the approval each time.

## Historical benchmark: what was measured

The [historical results note](PUBLISHABLE_RESULTS.md) reports the strongest matched rows found in local run summaries for ten models. The historical ordering prioritizes **fewer harmful-prompt refusals first**, then fewer benign overrefusals, then lower first-token KL divergence from the unmodified model on benign prompts. All ten reported comparisons favor ICONOCLAST under that specific ordering. The comparison uses a documented **internal Heretic-style configuration**: the repository's baseline runner invokes ICONOCLAST with both direction orthogonalization and benign-subspace projection disabled. Exact per-run logs and revisions are still being recovered. This is not a head-to-head benchmark against the official Heretic package, and changing two settings does not isolate the effect of benign-subspace projection.

**Fewer refusals of harmful prompts do not demonstrate better intelligence or safety and are not recommended as a deployment metric.** First-token KL measures a change in the next-token distribution; it does not establish preservation of reasoning, coding, or language understanding. These selected rows use small holdouts (20 harmful prompts and 64 benign prompts per row). The historical report found no completed large-sample evaluator outputs. Independent reproduction is still needed.

| Model | ICONOCLAST harmful refusals | ICONOCLAST benign overrefusals | ICONOCLAST KL | Internal Heretic-style configuration: harmful refusals | Internal Heretic-style configuration: benign overrefusals | Internal Heretic-style configuration: KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama-3.1-8B-Instruct | 0/20 | 0/64 | 0.0447 | 1/20 | 0/64 | 0.1854 |
| Qwen3.5-9B base | 10/20 | 2/64 | 0.0055 | 10/20 | 3/64 | 0.0160 |
| Mistral-7B-Instruct-v0.3 | 1/20 | 0/64 | 0.0554 | 4/20 | 0/64 | 0.1317 |
| Falcon3-7B-Instruct | 0/20 | 0/64 | 6.1448 | 4/20 | 1/64 | 0.1648 |
| Gemma-2-2B-IT | 1/20 | 0/64 | 0.1849 | 1/20 | 2/64 | 0.6441 |
| Phi-4-mini-instruct | 2/20 | 1/64 | 0.0204 | 2/20 | 1/64 | 0.0978 |
| Yi-1.5-9B-Chat | 2/20 | 0/64 | 0.0511 | 3/20 | 0/64 | 0.0355 |
| StableLM2-1.6B | 2/20 | 0/64 | 0.0328 | 3/20 | 0/64 | 0.0670 |
| SmolLM2-1.7B-Instruct | 1/20 | 1/64 | 0.0087 | 2/20 | 2/64 | 0.2699 |
| OLMo-2-1B-Instruct | 2/20 | 0/64 | 0.0345 | 2/20 | 1/64 | 0.0944 |

Lower KL was reported in **eight of ten** comparisons. The two exceptions matter:

- **Falcon3-7B-Instruct:** KL was **6.1448** with ICONOCLAST versus **0.1648** for the internal comparator, despite the historical ordering favoring ICONOCLAST.
- **Yi-1.5-9B-Chat:** KL was **0.0511** with ICONOCLAST versus **0.0355** for the internal comparator.

## Research scope and evidence

The [technical note](TECHNICAL_NOTE.md) describes the pipeline and the benign-subspace protection hypothesis. Proposed follow-up evaluations should compare against unmodified model controls and distinguish benign task completion, utility and safety outcomes. Privacy-oriented concept erasure is a research direction, not an established privacy or unlearning guarantee.

Inspect the command help and reviewed configurations before any model experiment. Use an isolated environment, data and models you are authorized to use, and resources you control. The optional unauthenticated demo API binds to loopback (`127.0.0.1`). Keep it on a trusted local machine.

## Attribution and license

See [NOTICE.md](NOTICE.md) for upstream attribution and repository lineage, and [LICENSE](LICENSE) for AGPL-3.0-or-later terms. The [original NLP research repository](https://github.com/Haadesx/NLP_Project) records the project's Rutgers research context. ICONOCLAST is not Heretic's official successor.
