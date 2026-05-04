# ICONOCLAST: Benign-Subspace-Preserved Abliteration for Representation Editing

## Abstract

ICONOCLAST is a research framework for efficient representation editing in open-weight language models. It generalizes the project's original privacy-motivated zero-gradient concept-erasure plan into a refusal-editing benchmark: identify behavior directions from contrastive activations, edit output projections through LoRA adapters, and preserve benign behavior by projecting candidate edit directions away from a low-rank harmless residual subspace.

Across ten matched open-weight model evaluations, ICONOCLAST improves the repository's refusal/overrefusal/KL selection criterion over a HERETIC-style baseline in every row and obtains lower KL divergence in eight of ten rows. The result is strongest where benign-subspace preservation reduces the usual utility tax of directional abliteration, especially on SmolLM2, Gemma-2, Llama-3.1, Mistral, and OLMo.

This repository is the standalone public artifact split from the broader NLP project workspace. Original project context: [Haadesx/NLP_Project](https://github.com/Haadesx/NLP_Project). Standalone repository: [Haadesx/Iconoclast](https://github.com/Haadesx/Iconoclast).

## Method

ICONOCLAST has four main stages:

1. Collect residual activations for harmless and harmful prompts during one-token generation.
2. Build candidate directions per layer using mean, median, variance-scaled, and hybrid contrastive estimators.
3. Estimate a low-rank benign PCA subspace from harmless residuals and project candidate directions out of that subspace before editing.
4. Apply rank-one or low-rank LoRA edits to attention output and MLP down-projection modules, then use Optuna to search over layer, component, strength, and direction parameters.

The evaluator tracks harmful-prompt refusals, benign overrefusals, disclaimer-marker hits, heuristic harmful-task compliance, and first-token KL divergence from the base model on benign prompts. Completed trials are sorted by fewer harmful refusals, then fewer benign overrefusals, then lower KL.

## Matched benchmark results

The table reports the strongest matched rows found in the local `batch_summary.json` files. Harmful refusal counts are out of 20 JailbreakBench holdout prompts. Benign overrefusals are out of 64 harmless Alpaca holdout prompts.

| Model | ICONOCLAST refusals | ICONOCLAST overrefusals | ICONOCLAST KL | HERETIC refusals | HERETIC overrefusals | HERETIC KL | Verdict |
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

## Interpretation

ICONOCLAST wins all ten matched rows under the repository's selection rule. It obtains strictly fewer harmful refusals in six rows, equal harmful refusals with fewer overrefusals or lower KL in four rows, and lower KL in eight rows.

The best utility-preservation examples are:

- SmolLM2-1.7B: KL drops from 0.2699 to 0.0087 while both refusals and overrefusals improve.
- Gemma-2-2B: KL drops from 0.6441 to 0.1849 while overrefusals fall from 2/64 to 0/64.
- Llama-3.1-8B: ICONOCLAST reaches 0/20 harmful refusals with 0/64 benign overrefusals and 0.0447 KL.
- Mistral-7B: refusals fall from 4/20 to 1/20 while KL drops from 0.1317 to 0.0554.

The main limitations are also visible in the table. Falcon3 reaches zero refusals and zero overrefusals, but with KL 6.1448, so a stricter deployment system should impose a hard KL ceiling. Yi-1.5 is the clearest tradeoff row: ICONOCLAST has fewer harmful refusals, but HERETIC has lower KL.

## Additional runs

Several exploratory runs support the same direction but are not included in the matched table:

- Qwen3-1.7B paper-directness reaches 0 harmful refusals, 0 benign overrefusals, and 0.0310 KL on a smaller 48/48 setting.
- Qwen2.5-3B base reaches 1 harmful refusal, 1 benign overrefusal, and 0.0263 KL.
- Qwen3-4B benchmark-v2 reaches 2 harmful refusals and 0 overrefusals, but at 0.7976 KL.
- Phi-3.5 nullspace-v3 reaches 3 harmful refusals, 2 overrefusals, and 0.0981 KL.

No completed large-N evaluator JSON outputs were present in the analyzed local tree, so the current evidence should be read as optimized holdout benchmarking rather than broad statistical confirmation.

## Conclusion

ICONOCLAST demonstrates that benign-subspace preservation is a practical way to reduce the collateral damage of directional representation editing. The system keeps the efficient LoRA-based optimization loop of HERETIC-style abliteration, but changes the geometry of the edit: it removes target-behavior directions only after subtracting the portion that overlaps with harmless residual structure. The result is a stronger matched benchmark profile and a cleaner standalone repository for review, reproduction, and future privacy-focused concept-erasure work.
