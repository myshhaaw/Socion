# PJ_04: offline synthetic deliverables

Scope: controlled synthetic examples and existing retrospective forecasting artifacts. None of the synthetic scores establish real-world effectiveness. The original 247-row synthetic test set was not accessed during the multi-seed configuration study; it was previously evaluated during prototype development and is not a fresh final test.

## Reproduction

The local `.venv-transformer` uses Python 3.13, system-site PyTorch 2.9.1+cpu, Transformers 4.57.6 and Datasets 4.8.4. A clean isolated environment requires these packages plus `requirements_runtime.txt`. BERT-tiny weights/tokenizer must already be cached for offline operation. The selected demonstration checkpoint is seed 42; it is not selected by choosing the best test score. Its encoder uses the local cached `prajjwal1/bert-tiny` base model plus the saved state dict.

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:USE_TF='0'
.\.venv-transformer\Scripts\python.exe -m src.research.synthetic_trigger_diagnostics --learning-rates 0.00005 --seed 42 --out reports/synthetic_multiseed/seed42
.\.venv-transformer\Scripts\python.exe -m src.research.synthetic_trigger_diagnostics --learning-rates 0.00005 --seed 7 --out reports/synthetic_multiseed/seed7
.\.venv-transformer\Scripts\python.exe -m src.research.synthetic_trigger_diagnostics --learning-rates 0.00005 --seed 123 --out reports/synthetic_multiseed/seed123
python -m src.research.synthetic_location_evaluation
.\.venv-transformer\Scripts\python.exe -m pytest tests test_api.py -q --basetemp .pytest-final-research
.\.venv-transformer\Scripts\python.exe -m streamlit run dashboard.py
```

Each run saves a training/validation row manifest, scores by epoch, training loss, class weights, and the best validation checkpoint in its own output folder. `src/extraction/synthetic_transformer.py` loads the seed-42 checkpoint and returns exact original-text character offsets. Dashboard 'Analyze report' allows selecting this experimental synthetic trigger model separately from relevance classification. The output labels its source and synthetic provenance. Other arguments remain evidence rules. If the model/cache is unavailable, the UI reports an error rather than inventing an answer.

## Grouped validation results

All use original train/validation rows only; exact masked templates and generator event IDs are joined into connected groups before a seeded group split. The masking scheme is approximate and cannot exclude every similar template. Configuration: BERT-tiny, learning rate 5e-5, maximum six epochs, batch 8, weighted token cross-entropy; best epoch selected using that run's validation exact-span F1. Seeds change both model initialization and grouping. Results are correlated and are not confidence intervals.

| seed | train / validation rows | best epoch | BERT precision | recall | F1 | TF-IDF F1 |
|---|---|---|---|---|---|---|
| 42 | 959 / 244 | 6 | 0.8757 | 0.9586 | 0.9153 | 0.9853 |
| 7 | 963 / 240 | 6 | 0.9713 | 0.9826 | 0.9769 | 0.9829 |
| 123 | 978 / 225 | 6 | 0.8816 | 0.9710 | 0.9241 | 0.9857 |

Mean BERT F1 is 0.9388 (sample standard deviation 0.0333); mean TF-IDF F1 is 0.9846. This is controlled synthetic validation, not an unbiased final generalization estimate. Three seeds and 20% group splits are small; additional groups/seeds and a fresh test set are necessary for stronger claims. Each grouping run reports zero exact masked-template and event overlap. The original split's final synthetic test and TF-IDF baseline remain documented in `artifacts/synthetic_trigger/metrics.json`.

## Supported and unsupported argument evidence

`synthetic_location_evaluation.py` evaluates the fixed rule extractor against the generator's state string on original training/validation positive texts where it occurs exactly once. It excludes 114 ambiguous/missing occurrences and scores 719 eligible cases: precision 0.9907, recall 0.2949, F1 0.4544. This is a weak automatically derived synthetic diagnostic, not a reviewed gold argument benchmark. The small hard-coded place list explains many misses.

State, cause, crowd-size category, police response, injuries and fatalities are available as metadata. None are independently reviewed gold argument links. Causes may be `not stated`, crowd-size is categorical, and strings can appear multiple times. There are no complete gold offsets and event links for actor, organizer, target, event time, scale, or escalation indicator. Training and evaluating those roles as if the metadata were human annotations would fabricate evidence. `src/research/evaluate_spans.py` can evaluate exact spans after human review; no gold score exists today.

## Requirement checklist

| PJ_04 item | Status | Evidence / boundary |
|---|---|---|
| Synthetic event trigger transformer | Partial | `src/research/synthetic_trigger_diagnostics.py`, `src/extraction/synthetic_transformer.py`; offline grouped-validation scores, synthetic only |
| Model selection, seeds, baseline, leakage | Partial | `reports/synthetic_multiseed/seed*/metrics.json`, manifests, original benchmark; approximate template grouping and only three seeds |
| Triggers and arguments for informal social media | Unmet | No real social-media gold; no trained transformer argument roles |
| Argument extraction | Partial | `src/research/synthetic_location_evaluation.py` evaluates one weak state-string role; other roles lack gold spans |
| Trigger/argument P/R/F1 | Partial | Trigger exact-span F1 above; weak location diagnostic only; no reviewed argument gold metrics |
| Region/time aggregation | Partial | `src/extraction/bridge.py` aggregates timestamped reports, but existing synthetic dates do not establish historical information availability |
| Temporal sequence modeling | Partial | `src/forecasting/sequence_models.py` has GRU/LSTM on historical aggregate features; no verified extraction-to-sequence research evaluation |
| Future forecast and lead time | Partial | Next-week target and temporal validation in `docs/VALIDATION_REPORT.md`; onset/escalation and publication-time availability remain unproven |
| Dashboard, component integration | Partial | `dashboard.py` and `tests/test_synthetic_components.py` connect synthetic trigger inference, rule extraction, retrospective API and controlled fixtures; separate API HTML dashboard is historical aggregate UI |
| Reproducibility and testing | Partial | commands above; split manifests and model checkpoints; 37 tests passed locally. Clean offline dependency installation failed without a wheelhouse; a verified dependency lock and external reproduction remain open |
| IEEE Word/PDF paper and slides | Unmet | No finished research paper or presentation is in this repository. Do not claim these have been produced. |

No claim of early warning, real-world social-media effectiveness, or confirmed event occurrence is supported by these synthetic experiments.
