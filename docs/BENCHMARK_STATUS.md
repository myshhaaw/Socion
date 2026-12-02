# Retrospective benchmark and forecasting evidence

## Data access

RAMS 1.0 annotations are CC BY-SA 4.0; the authors do not own the underlying news text and describe the released examples as intended for research. The official download returned HTTP 403 on 30 November 2026. See https://www.cs.jhu.edu/~paxia/rams/. An authorized mirror needs provenance and redistribution rights checked. RAMS is news, not social media; its ontology is broader than protest events. Never claim transfer to social media without separate evaluation.

CLEF ProtestNews 2019 is relevant, but its competition terms require approved registration and prohibit redistribution capable of reconstructing the dataset: https://competitions.codalab.org/competitions/34242. Obtain permission before using it.

No transformer trigger or argument experiment has been completed. No trigger/argument score is asserted. The installed environment needs verification before use; do not assume that an interrupted installation is usable. `requirements_research.txt` lists intended dependencies.

## Historical forecasting metrics

Run `python -m src.research.forecast_metrics` to recalculate class-sensitive metrics from the existing 1,836 test-row predictions. It does not train a model. Output `reports/research_audit/class_metrics.json` includes the input hash and per-class results. At the existing threshold of 0.5:

| model | balanced accuracy | macro F1 | MCC | average precision | confusion matrix (TN, FP; FN, TP) |
|---|---:|---:|---:|---:|---|
| aggregate logistic regression | 0.8155 | 0.8299 | 0.6618 | 0.9853 | [[227,108],[70,1431]] |
| state-only logistic regression | 0.8484 | 0.8397 | 0.6801 | 0.9832 | [[256,79],[101,1400]] |

The state-only model is stronger on balanced accuracy, macro F1 and MCC at this fixed threshold; the aggregate model has slightly higher average precision. These are descriptive results on one historical test period, not proof of a generalizable improvement or real-time early warning. The saved validation report compares neural/persistence models on a different 1,440-row subset; do not directly compare those scores to this 1,836-row table. `forecast_audit.py` verifies ordering and checks the next-week target against next-week counts where rows are consecutive, but cannot prove publication-time availability or eliminate all leakage.

## Remaining requirements

Obtain a permitted benchmark with gold trigger/argument spans and a pretrained model with verified licensing. Preserve document-disjoint benchmark splits. Train on train only, tune on validation, and report exact trigger and argument precision/recall/F1 on held-out test for transformer and comparable baselines. Validate temporal extraction-to-forecasting using publication timestamps and coverage, without interpreting missing coverage as zero. Independently review real annotations and compare against the actual paper and slides when available.
