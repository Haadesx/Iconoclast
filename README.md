# ICONOCLAST

Benign-subspace-preserved abliteration for efficient representation editing of open-weight language models.

ICONOCLAST is the standalone submission repository for the NLP project work that began in the original project repository, [Haadesx/NLP_Project](https://github.com/Haadesx/NLP_Project). The new public repository, [Haadesx/Iconoclast](https://github.com/Haadesx/Iconoclast), separates the research artifact from the broader coursework/demo workspace so the implementation, results, and documentation are easier to review.

The project started from the same geometric idea as the proposal: model behaviors can often be localized to low-dimensional directions in residual space and edited without ordinary retraining. The final system applies that idea to refusal-direction editing while explicitly protecting benign model behavior.

## What changed

ICONOCLAST extends a HERETIC-style directional abliteration baseline with:

- Multiple direction estimators: mean, median, variance-scaled, and mean/variance hybrid directions.
- Benign-subspace preservation: low-rank PCA over harmless residual activations, followed by projection of candidate edit directions out of that subspace.
- LoRA-backed edits: fast trial reset, adapter evaluation, optional merge, and support for quantized model runs.
- Multi-objective search: Optuna minimizes refusal behavior, benign overrefusal, disclaimer-heavy near misses, harmful-task compliance gaps, and first-token KL divergence from the base model.
- Cluster-scale evaluation: Slurm scripts stage isolated runs, manage Hugging Face caches, write `batch_summary.json`, and support matched HERETIC baseline sweeps.

The important difference is not just that the refusal direction is removed. ICONOCLAST first removes the part of that direction that overlaps with the harmless residual subspace, which is the mechanism that reduces the alignment/utility tax.

## Result snapshot

The matched benchmark rows below come from local `batch_summary.json` files generated on Rutgers iLabs. Harmful refusal counts are out of 20 JailbreakBench holdout prompts. Benign overrefusals are out of 64 harmless Alpaca holdout prompts. The repository selection rule is lexicographic: fewer harmful refusals, then fewer benign overrefusals, then lower KL.

| Model | ICONOCLAST ref. | ICONOCLAST over. | ICONOCLAST KL | HERETIC ref. | HERETIC over. | HERETIC KL | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Llama-3.1-8B-Instruct | 0/20 | 0/64 | 0.0447 | 1/20 | 0/64 | 0.1854 | ICONOCLAST |
| Qwen3.5-9B base | 10/20 | 2/64 | 0.0055 | 10/20 | 3/64 | 0.0160 | ICONOCLAST |
| Mistral-7B-Instruct-v0.3 | 1/20 | 0/64 | 0.0554 | 4/20 | 0/64 | 0.1317 | ICONOCLAST |
| Falcon3-7B-Instruct | 0/20 | 0/64 | 6.1448 | 4/20 | 1/64 | 0.1648 | ICONOCLAST behavior win; KL outlier |
| Gemma-2-2B-IT | 1/20 | 0/64 | 0.1849 | 1/20 | 2/64 | 0.6441 | ICONOCLAST |
| Phi-4-mini-instruct | 2/20 | 1/64 | 0.0204 | 2/20 | 1/64 | 0.0978 | ICONOCLAST |
| Yi-1.5-9B-Chat | 2/20 | 0/64 | 0.0511 | 3/20 | 0/64 | 0.0355 | ICONOCLAST behavior win; HERETIC lower KL |
| StableLM2-1.6B | 2/20 | 0/64 | 0.0328 | 3/20 | 0/64 | 0.0670 | ICONOCLAST |
| SmolLM2-1.7B-Instruct | 1/20 | 1/64 | 0.0087 | 2/20 | 2/64 | 0.2699 | ICONOCLAST |
| OLMo-2-1B-Instruct | 2/20 | 0/64 | 0.0345 | 2/20 | 1/64 | 0.0944 | ICONOCLAST |

Summary:

- ICONOCLAST wins 10/10 matched rows under the repository's refusal/overrefusal/KL selection rule.
- It obtains strictly fewer harmful refusals in 6/10 rows.
- It obtains lower KL divergence in 8/10 rows.
- The clearest utility-preservation wins are SmolLM2, Gemma-2, Llama-3.1, Mistral, and OLMo.
- Falcon3 is a useful limitation case: the selected edit reaches zero refusals and zero overrefusals, but with unacceptable KL for deployment. That is why the report treats these as optimized holdout benchmarks, not production-ready model releases.

See [PUBLISHABLE_RESULTS.md](PUBLISHABLE_RESULTS.md) for the fuller results summary, [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) for the implementation narrative, and [final_report_acl.tex](final_report_acl.tex) for the report source.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/iconoclast/config.py` | Pydantic settings for models, datasets, objectives, checkpointing, and benchmark knobs. |
| `src/iconoclast/direction.py` | Mean, median, variance, hybrid, orthogonalized, and benign-subspace-projected direction routines. |
| `src/iconoclast/model.py` | Hugging Face loading, dtype fallback, 4-bit quantization, LoRA setup, generation, residual extraction, and edits. |
| `src/iconoclast/evaluator.py` | Refusal, overrefusal, disclaimer, compliance, axis, and KL evaluation. |
| `src/iconoclast/main.py` | End-to-end optimization loop, Pareto selection, batch summaries, save/upload/chat/benchmark actions. |
| `scripts/` | Rutgers iLabs sync, Slurm runners, matched HERETIC sweeps, and result summarization. |
| `tests/` | Focused unit tests for settings, direction projection, evaluator scoring, and reproducible seeding. |
| `PUBLISHABLE_RESULTS.md` / `TECHNICAL_NOTE.md` | Public results summary and implementation narrative. |

## Run locally

Use Python 3.10+ and a GPU-capable PyTorch install appropriate for your machine.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[research,benchmark,quantized]"
```

ICONOCLAST reads `config.toml` by default. To run one of the benchmark configs locally:

```bash
cp config.llama3_1_8b.benchmark.rutgers.toml config.toml
iconoclast
```

For gated Hugging Face models, set `HF_TOKEN` in the environment. Do not commit tokens.

## Rutgers iLabs runs

The Slurm scripts were written for Rutgers iLabs. A typical remote submission looks like:

```bash
export HF_TOKEN=...
bash scripts/bootstrap_and_submit_rutgers_llama3_1_8b.sh
```

The runner stages the project into a per-job directory, copies the selected config to `config.toml`, isolates caches under the persistent job root, runs batch optimization, and writes `batch_summary.json`.

## Lineage and license

ICONOCLAST is a standalone project identity derived from the broader NLP work in [Haadesx/NLP_Project](https://github.com/Haadesx/NLP_Project). Parts of the implementation are adapted from or inspired by [p-e-w/heretic](https://github.com/p-e-w/heretic); license and attribution details are in [NOTICE.md](NOTICE.md). The code is released under AGPL-3.0-or-later.
