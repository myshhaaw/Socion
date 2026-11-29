# Integrated research workflow

Run commands from this repository root. Python 3.13 was used for the local integration checks. Install `requirements_runtime.txt`; the original requirements file is the teammate environment freeze.

```powershell
python -m pip install -r requirements_runtime.txt
python -m src.api.build_local_model
python -m src.research.evaluate
python -m pytest tests test_api.py -q
python -m streamlit run dashboard.py
```

Optional standalone historical API:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The dashboard uses the same API application locally. A separate API server is optional. Runtime-compatible forecasting artifacts are generated locally with train rows only; submitted original artifacts are retained.

Versioned word and character TF-IDF relevance models are bundled under `artifacts/extraction/`. They were trained on the existing 1,450-row synthetic file (974 train / 229 validation / 247 test). All split metrics and source hash are in `artifacts/extraction/comparison.json`. These models classify relevance only; evidence spans remain rule-generated. The dashboard model selector supports them and marks scores uncalibrated. To reproduce, supply the original source CSV:

```powershell
python -m src.extraction.train path/to/synthetic_civil_unrest_news.csv
```

The bridge currently uses the reproducible evidence-rule extractor. It does not silently substitute a classifier trained with a conflicting historical label policy. Before comparing a learned bridge, map planned relevance to the unified definition, retrain, version the bundle and evaluate spans/relevance independently.

## Unified task definition

Relevance: `event_report`, `not_event_report`, `uncertain`. A specific planned collective action is relevant; `event_status=planned` and `reported_occurrence=false` preserve its temporal meaning. Ongoing and historical reports may have reported occurrence true. This indicates the text's claim, never independent verification. Old local and synthetic policies differ: do not combine their scores until labels are explicitly mapped to this version.

Categories: protest, demonstration, strike, riot, clash, civil_disruption, other, unknown, none. All extracted arguments carry exact source offsets. Unknown arguments stay unknown. The current extractor is heuristic; a transformer is not claimed to be trained. Rule confidence is not a probability.

## Extraction-to-temporal connection

Prepare a CSV with `text,published_at,state` where state is an explicitly validated broad region and publication time is actual information availability. The bridge uses Saturday-Friday weeks to match the historical data. At the end of each feature week, it counts distinct relevant reports, reported occurrences, planned reports, uncertain reports and clash/riot reports. Repeated identical reports in the same state are counted once. These are report counts, not verified unique events. Multi-event parsing and semantic event clustering remain future improvements.

```powershell
python -m src.extraction.bridge publication_dated_reports.csv
python -m src.research.evaluate --data reports/integrated/linked_dataset.csv --out reports/integrated/evaluation
```

This performs an actual feature-level join and compares state-only, historical aggregates, text-only plus state, and combined features on identical covered rows. Weeks without supplied text coverage are excluded rather than assigned false zeros. Require explicit chronological train/val/test partitions with both classes and enough examples. No text-feature benefit can be asserted before such a corpus is available. Synthetic report dates cannot demonstrate real information lead time.

## Reproducible evidence

`reports/research/comparison.json` records input hash, model version, runtime, train/val/test ranges, fixed threshold (0.5), metrics, confusion matrices and 95% week-block bootstrap F1 intervals (300 seeded draws). Persistence and state-only controls use the same rows. `predictions.csv` and `failure_examples.csv` expose historical errors. Original neural and ablation results remain under artifacts/forecasting and in docs/VALIDATION_REPORT.md. Do not conflate the new full-test-row experiment with the earlier 1,440-row neural comparison.

Exact span evaluation requires reviewer-exported JSONL with text, spans (`role,start,end,text`), annotation_method=human, and review_status=reviewed/adjudicated:

```powershell
python -m src.research.evaluate_spans reviewed_spans.jsonl
```

No human gold spans are bundled; no gold extraction score is invented. The evaluator reports exact matching per role and failures. Multiple independent reviewers, overlap metrics, calibrated learned extraction and multiple training seeds remain later research work.

## Submission evidence and remaining claims

The supplied project guideline requires GitHub code, IEEE-style Word/PDF paper and slides. Present this system as a retrospective extraction/temporal research prototype. Existing validation does not establish early warning: persistence and state identity are strong controls. Meaningful completion of the research hypothesis still needs reviewed spans, publication-dated text coverage, measured combined-feature improvement, and rolling historical evaluation. Engineering support for that experiment is implemented; the scientific conclusion is pending.
