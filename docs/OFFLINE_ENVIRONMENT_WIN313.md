# Verified offline environment for Windows Python 3.13

On 2026-12-02, 84 binary wheels (approximately 276 MB) were resolved for Windows x86-64 and CPython 3.13 and saved in `wheelhouse/`. `requirements_offline_win_py313.lock` pins each selected wheel version and its SHA-256 hash. The wheels and lock are specific to that platform and interpreter; this is not a cross-platform lock. The hash records the downloaded wheel's bytes, not independent publisher authentication. The project-local model config and tokenizer vocabulary and both saved model checkpoints must also be present. Check model and package licenses before redistribution.

`seqeval` 1.2.2 from the earlier observed direct list is excluded: the configured package index offered no compatible binary wheel and no project source or tests import it. The lock covers the resolved dependencies for the verified dashboard, inference, historical code and test suite; other optional workflows may need additional dependencies. The Python runtime and venv's bundled pip are external prerequisites.

From the repository root with Python 3.13 on Windows x86-64:

```powershell
py -3.13 -m venv .venv-offline-new
.\.venv-offline-new\Scripts\python.exe -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements_offline_win_py313.lock
.\.venv-offline-new\Scripts\python.exe -m pip check
$env:HF_HOME=Join-Path (Get-Location) '.fresh-hf-cache'
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:USE_TF='0'; $env:OMP_NUM_THREADS='2'
.\.venv-offline-new\Scripts\python.exe -m pytest tests test_api.py -q --basetemp .pytest-offline-new
.\.venv-offline-new\Scripts\python.exe -m streamlit run dashboard.py
```

Verification: `.venv-offline-verified` was created without system-site packages; the initial wheel installation was interrupted and resumed from the local wheelhouse with `--no-index --require-hashes`. `pip check` reported no broken requirements. Both synthetic checkpoints ran with a fresh Hugging Face cache and CPU PyTorch 2.9.1. Streamlit started locally and `/_stcore/health` returned `ok`. The complete suite passed 55 tests with one Starlette/AnyIO deprecation warning. The first import was slow. The tests do not establish real-world effectiveness; candidate spans are unvalidated and lack event links.

