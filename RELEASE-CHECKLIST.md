# ICONOCLAST release checklist

Record the commit, artifact hashes, platform, Python and runtime dependencies with the results.

## Build and install

```sh
git rev-parse HEAD
release_dir="dist/release-$(git rev-parse --short HEAD)"
uv build --out-dir "$release_dir"
python scripts/check_distribution_inventory.py "$release_dir"
uv venv --python 3.12 .venv-release
uv pip install --python .venv-release/bin/python --torch-backend cpu \
  "$release_dir"/*.whl
uv pip check --python .venv-release/bin/python
.venv-release/bin/iconoclast --help
.venv-release/bin/heretic --help
```

- [ ] Confirm the wheel and sdist include LICENSE, NOTICE, and the same package sources as the checkout.
- [ ] Compare the documented CLI to the installed help. Also check help in an environment with only the wheel installed.
- [ ] Check installation separately on each Python version, platform and optional extra advertised for the release.

## Verify the installed workflow

```sh
.venv-release/bin/python -m unittest discover -s tests -v
env -u PYTHONPATH .venv-release/bin/python scripts/check_offline_cpu_study.py
env -u PYTHONPATH .venv-release/bin/python scripts/check_offline_export.py
env -u PYTHONPATH .venv-release/bin/python scripts/check_offline_export.py --edit-method ara
```

- [ ] Confirm same-checkpoint evaluation yields zero KL and leaves the base unchanged.
- [ ] Confirm the first trial survives resume, both export formats reload, their logits agree within the stated test tolerance, and an existing output stays byte-identical after rejection.
- [ ] Verify that replay reconstructs the selected trial's weights and rejects changed input files. Exercise both edit methods and a study with configured scorers.
- [ ] For GPU claims, record a separate test with the CUDA PyTorch build, GPU, model revision, precision, and quantization mode. Use a fresh reload to check the artifact.
- [ ] Review the optional loopback server with its actual dependencies and document the validated bounds.

## Review the release

- [ ] Verify the license and attribution of distributed source, data, and artifacts. Keep private research data and credentials out of the release.
- [ ] Review claims against the runtime evidence. Report independent comparisons and held-out behavior measurements separately from installation and export checks.
- [ ] Record the package, source revision and tested compatibility in the release notes. Confirm release approval before publishing.
