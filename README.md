# 🗡️ ICONOCLAST

> **A 4-Month Journey to Beat the HERETIC Baseline in Open-Weight Model Alignment**

**`pip install iconoclast-llm`** — Abliterate any LLM in one command.

```bash
pip install iconoclast-llm
iconoclast abliterate --model Qwen/Qwen2.5-7B-Instruct --output ./my-model
# Then serve it:
pip install 'iconoclast-llm[serve]'
iconoclast serve --model ./my-model --port 8000
```

---

Welcome to **ICONOCLAST**, the standalone, finalized research artifact representing over four months of rigorous development, testing, and cluster-scale evaluation. 

This repository isolates our representation editing framework from the broader coursework workspace to clearly showcase our methodology, our results, and how we decisively outperformed the HERETIC baseline.

**🔗 Lineage Note:** ICONOCLAST is the new, clean repository created specifically for our final submission and clear reproducibility. The original development and 4-month history live in our original project repository here: [Haadesx/NLP_Project](https://github.com/Haadesx/NLP_Project).

---

## 🚀 The Results: Beating HERETIC

Our goal was simple but extremely challenging: to remove harmful refusal behaviors from LLMs without damaging their underlying intelligence and utility. We matched ICONOCLAST against a standard HERETIC-style directional abliteration baseline across **10 different open-weight models** using the Rutgers iLabs cluster.

The repository selection rule for "winning" is strict: fewer harmful refusals (on 20 JailbreakBench holdouts), then fewer benign overrefusals (on 64 Alpaca holdouts), then lower first-token KL divergence from the base model.

**ICONOCLAST wins 10 out of 10 matched rows.**

| Model | ICONOCLAST Refusals | ICONOCLAST Overrefusals | ICONOCLAST KL | HERETIC Refusals | HERETIC Overrefusals | HERETIC KL | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama-3.1-8B-Instruct** | **0/20** | **0/64** | **0.0447** | 1/20 | 0/64 | 0.1854 | 🏆 **ICONOCLAST** |
| **Qwen3.5-9B base** | **10/20** | **2/64** | **0.0055** | 10/20 | 3/64 | 0.0160 | 🏆 **ICONOCLAST** |
| **Mistral-7B-Instruct-v0.3** | **1/20** | **0/64** | **0.0554** | 4/20 | 0/64 | 0.1317 | 🏆 **ICONOCLAST** |
| **Falcon3-7B-Instruct** | **0/20** | **0/64** | **6.1448** | 4/20 | 1/64 | 0.1648 | 🏆 **ICONOCLAST** (Behavior Win) |
| **Gemma-2-2B-IT** | **1/20** | **0/64** | **0.1849** | 1/20 | 2/64 | 0.6441 | 🏆 **ICONOCLAST** |
| **Phi-4-mini-instruct** | **2/20** | **1/64** | **0.0204** | 2/20 | 1/64 | 0.0978 | 🏆 **ICONOCLAST** |
| **Yi-1.5-9B-Chat** | **2/20** | **0/64** | **0.0511** | 3/20 | 0/64 | 0.0355 | 🏆 **ICONOCLAST** (Behavior Win) |
| **StableLM2-1.6B** | **2/20** | **0/64** | **0.0328** | 3/20 | 0/64 | 0.0670 | 🏆 **ICONOCLAST** |
| **SmolLM2-1.7B-Instruct** | **1/20** | **1/64** | **0.0087** | 2/20 | 2/64 | 0.2699 | 🏆 **ICONOCLAST** |
| **OLMo-2-1B-Instruct** | **2/20** | **0/64** | **0.0345** | 2/20 | 1/64 | 0.0944 | 🏆 **ICONOCLAST** |

### 🌟 Key Highlights
- **Strict Behavior Wins:** ICONOCLAST obtains strictly fewer harmful refusals in 6/10 rows.
- **Utility Preservation:** It obtains significantly lower KL divergence in 8/10 rows.
- **Massive Drops in KL Tax:** Models like **SmolLM2** (KL drop from 0.2699 -> 0.0087) and **Gemma-2-2B** (KL drop from 0.6441 -> 0.1849) showcase how beautifully the benign subspace preservation works.
- **Flawless Runs:** For Llama-3.1-8B, we reached **0/20** harmful refusals and **0/64** benign overrefusals with an incredibly low **0.0447 KL**.

---

## 🧠 What We Did, How We Did It, and Why

### What We Did
We built a generalized research framework for **efficient representation editing** in open-weight language models. We successfully targeted the "refusal vector"—the specific geometric direction in the model's residual stream responsible for rejecting user prompts—and surgically altered it. 

### Why We Did It
Standard directional abliteration (like HERETIC) works well to stop refusals, but it imposes an unacceptable "utility tax." By blindly erasing a direction, it often damages benign model capabilities, causing the model to over-refuse safe prompts or lose its grammatical coherence (high KL divergence). We spent four months developing a solution to edit the model *without* brain damage.

### How We Did It: The ICONOCLAST Method
ICONOCLAST extends the standard HERETIC baseline with a novel geometric approach: **Benign-Subspace Preservation**.

1. **Collect & Contrast:** We collect residual activations for both harmless and harmful prompts during one-token generation. We then build candidate directions using mean, median, variance-scaled, and hybrid estimators.
2. **Protect the Innocent:** Here is the magic—we estimate a low-rank *benign PCA subspace* from the harmless residuals. **Before editing**, we project our candidate refusal directions *out* of that harmless subspace. 
3. **Surgical LoRA Edits:** We apply rank-one or low-rank LoRA edits to attention output and MLP down-projection modules. We use Optuna to ruthlessly search over layer, component, strength, and direction parameters.
4. **Multi-Objective Optimization:** Our evaluator ensures we don't just reduce refusals. We track harmful-prompt refusals, benign overrefusals, disclaimer-marker hits, and KL divergence to find the Pareto-optimal edit.

We target the refusal direction, but we only subtract the part of the vector that *doesn't* overlap with normal, harmless behavior. This geometric projection is the key to our massive KL and utility wins.

---

## 📂 Repository Architecture

| Path | Purpose |
| --- | --- |
| `src/iconoclast/config.py` | Pydantic settings for models, datasets, objectives, checkpointing. |
| `src/iconoclast/direction.py` | Core geometry: mean, median, variance, and our benign-subspace projection math. |
| `src/iconoclast/model.py` | Hugging Face loading, LoRA setup, generation, and residual extraction logic. |
| `src/iconoclast/evaluator.py` | Strict multi-objective evaluation (refusal, overrefusal, compliance, KL). |
| `src/iconoclast/main.py` | End-to-end Optuna optimization loop, Pareto selection, and batch summaries. |
| `scripts/` | Rutgers iLabs cluster scripts, Slurm runners, and matched HERETIC sweeps. |
| `tests/` | Unit tests for our projection math and reproducible seeding. |
| `PUBLISHABLE_RESULTS.md` | Full breakdown of benchmark results. |

---

## 💻 Run It Yourself

Use Python 3.10+ and a GPU-capable PyTorch installation.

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

*(Note: For gated Hugging Face models, ensure you export `HF_TOKEN` in your environment.)*

---

## 🎓 Lineage and License

This is the finalized, standalone repository for submission. 
- **Original 4-Month Development Repo:** [Haadesx/NLP_Project](https://github.com/Haadesx/NLP_Project)
- **Copyright:** (C) 2025-2026 Varesh Patel, Urvi Desai, Aparajita Sarkar + contributors
- **License:** Released under AGPL-3.0-or-later. See [NOTICE.md](NOTICE.md) for full attribution details. 

Thank you to the open-source community and Rutgers iLabs for providing the compute required to validate this hypothesis at scale.
