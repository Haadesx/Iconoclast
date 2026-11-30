This project is a standalone research codebase built in part from ideas and derivative source adaptations of the `Heretic` project by Philipp Emanuel Weidmann and contributors.

Repository lineage:
- Standalone repository: https://github.com/Haadesx/Iconoclast
- Original NLP project context: https://github.com/Haadesx/NLP_Project
- Upstream Heretic project: https://github.com/p-e-w/heretic

What changed here:
- Separate package name, module tree, and CLI surface
- Additional direction-estimation algorithms
- Different evaluation objective with overrefusal penalties
- Different research framing focused on reproducibility and utility tradeoffs
- A new standalone public identity under the name `Iconoclast`
- Benign-subspace preservation for utility-aware representation editing
- The arbitrary-rank fitter in `src/iconoclast/ara.py` adapts the ARA loss and LoRA initialization from Heretic 2.1.0 under AGPL-3.0-or-later.
- The Heretic settings translator in `src/iconoclast/heretic_config.py` adapts built-in defaults from Heretic 2.1.0 under AGPL-3.0-or-later.
- The public plugin contract modules in `src/heretic/{config,plugin,scorer,modifier,evaluator,utils}.py` are vendored from Heretic 2.1.0 commit `4f89482` under AGPL-3.0-or-later, with import-adaptation notes in each file and an ICONOCLAST-specific support bridge in `src/heretic/{_system_compat,system,model}.py`.
- The built-in scorers in `src/heretic/scorers/` and modifiers in `src/heretic/modifiers/` are likewise vendored from the same pinned commit, with optional `lm-eval`, `bitsandbytes`, `PEFT`, and Transformers imports deferred until the corresponding functionality runs.
- The progress shim and reproduction environment checks in `src/heretic/{progress,reproduce}.py` are adapted from the same pinned commit. Reproduction loading and collection use the ICONOCLAST implementations.

What did not change:
- The derivative portions remain subject to the GNU Affero General Public License v3.0 or later
- Copyright and license notices for inherited code must be preserved

The full AGPL license text is included in [`LICENSE`](LICENSE).
