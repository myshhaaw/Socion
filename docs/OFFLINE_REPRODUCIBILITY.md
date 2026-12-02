# Offline reproducibility verification

On this machine, the passing run used Windows, Python 3.13.5, PyTorch 2.9.1+cpu, Transformers 4.57.6, Datasets 4.8.4, pandas 2.3.2, NumPy 2.2.3, scikit-learn 1.7.2, Streamlit 1.50.0, FastAPI 0.128.1 and joblib 1.5.1. The `.venv-transformer` environment uses system site packages; it is not a clean standalone environment. The frozen transformer depends on the locally cached BERT-tiny base configuration and tokenizer. The saved seed-42 checkpoint reproduced its recorded grouped-validation exact-span counts under the test suite.

Verification command, executed offline from the repository root:

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:USE_TF='0'
.\.venv-transformer\Scripts\python.exe -m pytest tests test_api.py -q --basetemp .pytest-frozen-final-2
python -m src.research.verify_frozen
```

Result: 37 passed, one Starlette/anyio deprecation warning; all 11 frozen benchmark/checkpoint files matched `docs/synthetic_benchmark_sha256.json`. The suite covers saved-model inference, validation metric reproduction, dashboard/model consistency, synthetic extraction-to-week aggregation, retrospective API and chronological target checks. Tests validate these fixtures and interfaces; they do not validate real-world effectiveness.

Clean-environment attempt: `python -m venv .venv-clean-check` succeeded. `.venv-clean-check\Scripts\python.exe -m pip install --no-index -r requirements_runtime.txt -r requirements_research.txt` failed because no offline distribution for pandas was available. `pip cache list` showed no locally built wheels. Therefore a clean offline installation is **not verified**. To finish it, prepare a version-pinned Windows/Python 3.13 wheelhouse and the required cached model assets through an authorized networked machine, transfer them into the project, install with `pip --no-index --find-links <wheelhouse> ...`, and repeat the commands above. Verify licensing and package hashes while preparing the wheelhouse. A version list by itself is not a lockfile.

An observed `pip freeze` snapshot is available as `docs/environment-observed-windows-py313.txt`. It includes system-site packages and is an environment inventory, not a validated lockfile or an offline wheelhouse. The isolated clean install remains unverified until compatible wheels and cached model assets are supplied offline.

## Portable inference assets

The local `models/bert_tiny_inference/config.json` and `vocab.txt` are copied from the existing cached `prajjwal1/bert-tiny` snapshot `6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837`. Both inference loaders instantiate the architecture from this configuration and load their complete saved checkpoint; they do not need the cached base-model weight file for inference. The cached base weights are still needed to repeat training. These local files are for this project; confirm model and vocabulary licensing before redistribution.

`requirements_observed_direct.txt` pins observed direct package versions, but is not a complete hash-locked environment. The full environment inventory includes inherited system packages. A clean offline installation remains blocked without a compatible, verified wheelhouse; exact transitive versions, wheel hashes, platform compatibility and CPU PyTorch package source must be checked before treating it as a lock. No dependency packages were downloaded.

## Cache-independent inference

With `HF_HOME` set to a new empty directory and `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, both saved trigger and argument checkpoints loaded using the project-local config and vocabulary and produced spans for the same controlled synthetic sentence. This verifies inference without the pre-existing Hugging Face cache on this machine, not a clean dependency installation. The wheelhouse and verified transitive lock remain missing.

Update 2026-12-02: the earlier missing-wheelhouse blocker was resolved for Windows x86-64 and CPython 3.13. See `docs/OFFLINE_ENVIRONMENT_WIN313.md` for the hash-pinned lock, local wheelhouse, isolated installation, actual startup and test results. Other operating systems and Python versions remain unverified.
