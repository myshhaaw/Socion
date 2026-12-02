# SOCION Validation Report

This report documents the validation work carried out on the existing SOCION forecasting pipeline: a repository audit, a persistence baseline, a feature ablation, and a lead-time and robustness analysis. The original four-model results were not modified.

## 1. Project overview

SOCION forecasts civil unrest at the state-week level in India. It combines ACLED, a curated database of recorded political violence and protest events, with GDELT, a news-media event database. GDELT is a news source and is **not** direct social-media data.

## 2. Research problem and objectives

The problem is to estimate whether a state will experience recorded unrest in the coming week, using historical activity and news-derived signals. The objectives of this validation were to (a) test whether the models beat simple persistence, (b) measure the contribution of ACLED and GDELT features, and (c) assess whether the results demonstrate early warning or only ordinary classification.

## 3. Data sources

- **ACLED**: weekly counts of qualifying events and fatalities per state.
- **GDELT**: news-derived events with state, number of mentions and average tone.

State-week matching shows that news volume and recorded events coincide in the same state and week. It does not establish that individual ACLED and GDELT events are the same event.

## 4. Data preprocessing

ACLED and GDELT are cleaned separately, then aggregated onto the same weekly grid (`src/data/integrate.py`). The resulting forecasting dataset (`data/processed/forecasting_dataset.csv`) has one row per state and week: 10,728 rows across 36 states.

## 5. Feature engineering

All features use only weeks up to and including the row's week.

- ACLED: `acled_1w`, `acled_4w`, `acled_12w`, `acled_trend` (4-week count minus the previous 4-week count), `acled_active_weeks_12w`, `fatalities_4w`.
- GDELT: `gdelt_1w`, `gdelt_4w`, `gdelt_mentions_4w`, `gdelt_tone_4w`.
- `state` as a categorical variable.

## 6. Forecasting methodology

The target is 1 if at least one qualifying ACLED event occurs in the **next** week (horizon = 1 week), otherwise 0. Four models were built by a teammate: Logistic Regression (standardised numeric features, one-hot state), Random Forest (300 trees, depth 8, balanced class weights), and a GRU and an LSTM (12-week input sequences, hidden size 32, 40 epochs). The classification threshold is 0.5.

## 7. Train, validation and test strategy

Splits are chronological: training 2018-03-24 to 2021-12-18 (7,056 rows, 78.3% positive), validation 2022 (1,836 rows, 80.5% positive) and test 2023 (1,836 rows, 81.8% positive). Rows whose target week crosses a split boundary are purged. The sequence models need 12 consecutive weeks, so all models are compared on the same 1,440 test rows (1,173 positive, 81.5%).

## 8. Four-model comparison (existing results)

| Model | PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|
| Logistic Regression | 0.9848 | 0.9256 | 0.9540 | 0.9395 | 0.0690 |
| Random Forest | 0.9861 | 0.9627 | 0.8789 | 0.9189 | 0.0888 |
| GRU | 0.9855 | 0.9141 | 0.9710 | 0.9417 | 0.0700 |
| LSTM | 0.9837 | 0.9228 | 0.9574 | 0.9397 | 0.0715 |

Source: `artifacts/forecasting/all_models_fair_comparison.json`.

## 9. Persistence baseline

Rules were fixed in advance and use only trailing features (`src/forecasting/persistence_baseline.py`, results in `persistence_baseline_metrics.json`).

| Rule | PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|
| Always predict unrest | 0.8146 | 0.8146 | 1.0000 | 0.8978 | 0.1854 |
| Unrest last week | 0.9139 | 0.9219 | 0.9258 | 0.9239 | 0.1243 |
| Any unrest in last 4 weeks | 0.8840 | 0.8845 | 0.9923 | 0.9353 | 0.1118 |
| Unrest in at least 6 of last 12 weeks | 0.9731 | 0.9160 | 0.9668 | 0.9407 | 0.0728 |

PR-AUC for the first three rules is computed from 0/1 outputs and is not comparable to a probability score. The 12-week rule reaches F1 0.9407, within 0.001 of the GRU (0.9417). The models' advantage is mainly in ranking quality (PR-AUC about 0.985 against 0.973) and a slightly lower Brier score. At the 0.5 threshold, the neural networks do not clearly outperform a simple persistence rule. The 12-week cutoff was chosen before looking at results, but it was not selected on the validation set.

## 10. Feature ablation

Logistic Regression and Random Forest were retrained in memory with the original settings on the original training split, and evaluated on the same 1,440 rows (`feature_ablation.py`, results in `feature_ablation_metrics.json`). The combined models reproduce the saved F1 values exactly.

| Model | Features | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| Logistic Regression | state only | 0.9825 | 0.9404 | 0.0697 |
| Logistic Regression | ACLED + state | 0.9846 | 0.9395 | 0.0689 |
| Logistic Regression | GDELT + state | 0.9838 | 0.9395 | 0.0700 |
| Logistic Regression | combined | 0.9848 | 0.9395 | 0.0690 |
| Random Forest | state only | 0.9823 | 0.9315 | 0.1377 |
| Random Forest | ACLED + state | 0.9852 | 0.9183 | 0.0891 |
| Random Forest | GDELT + state | 0.9798 | 0.8778 | 0.1198 |
| Random Forest | combined | 0.9861 | 0.9189 | 0.0888 |

A control using only the state identity is nearly as good as the full model. Adding GDELT to ACLED changes PR-AUC by about 0.0002 (LR) and 0.0009 (RF), which is too small to interpret on a single test year without confidence intervals. We therefore conclude that GDELT did not measurably improve prediction beyond ACLED history in this setup. This does not show that GDELT is uninformative in general. The Random Forest state-only Brier score is inflated by balanced class weights. The ablation covers only Logistic Regression and Random Forest; the GRU and LSTM were not re-run.

## 11. Lead-time and robustness findings

Results are in `robustness_metrics.json` (`robustness_analysis.py`).

- **Horizon and window.** The original target is one week ahead, using features from a trailing window of up to 12 weeks. Predictions are made before the target week, but only one week ahead.
- **Persistent positives.** 21 of 36 states have a positive rate of at least 95% in the test rows, and one state has none. Six states are below 60%; in Nagaland and Mizoram the Logistic Regression accuracy (0.375 and 0.5) is no better than chance.
- **Hard cases.** When the previous week had no unrest (262 rows, 33.2% positive), the Logistic Regression accuracy is 0.782 against 0.668 for persistence. When the previous week was active (1,178 rows) the two are close (0.926 and 0.922).
- **By quarter.** Q2 to Q4 show Logistic Regression F1 about 0.02 above persistence in each quarter. Q1 contains only 36 rows.
- **Longer horizons.** New targets for unrest in week t+h were built for h = 1 to 4 (the h=1 target matches the original in all rows) and a Logistic Regression was trained on the training split only. F1 stays between 0.940 and 0.943 and PR-AUC between 0.983 and 0.985 for all horizons, with no decay. These evaluations use 1,296 to 1,404 test rows, not the 1,440-row set.

The flat performance across horizons, together with the strong state-only control, indicates that the models mainly capture each state's typical unrest level. The evaluation does **not** demonstrate early warning of new or escalating unrest, and we do not claim that the model predicts unrest several weeks in advance in any operational sense.

## 12. Limitations

- Single test year (2023) and no confidence intervals; small metric differences should not be over-interpreted.
- High base rate (about 81.5% positive) makes accuracy-style metrics easy to inflate.
- The target is "any event in one week", not onset or escalation.
- GDELT enters only as four coarse state-week aggregates; state-week matching does not link individual events.
- The persistence cutoff was not tuned on validation data.
- The ablation excludes the GRU and LSTM. Single training seed.

## 13. Conclusion

The four models reach F1 of about 0.92 to 0.94 on 1,440 test rows. A simple persistence rule reaches 0.94, and a state-only model is almost as good. The models add a small amount of ranking quality and help in the harder quiet-week cases, but the evidence supports ordinary next-week classification, not demonstrated early warning. GDELT features showed no measurable benefit beyond ACLED history here.

## 14. Reproducing the experiments

From the repository root, with the dependencies installed and the processed dataset present:

    python -m src.forecasting.compare_all_models          # existing four-model comparison (rewrites its JSON)
    python -m src.forecasting.persistence_baseline        # persistence baseline
    python -m src.forecasting.feature_ablation            # ACLED/GDELT ablation
    python -m src.forecasting.robustness_analysis         # lead-time and robustness
    python -m pytest tests/test_validation.py -v          # tests

`requirements.txt` was generated on Windows (UTF-16, with Windows-only packages such as `pywinpty`). On macOS, convert it to UTF-8 and remove Windows-only lines before installing, and install `torch` separately if it is not listed. Skip `compare_all_models` unless you intend to regenerate that file.

## Chronological and baseline verification

The processed rows are checked against the configured split boundaries, including the full next-week target end date. The sequence builder only accepts twelve consecutive weeks within each split. The saved GRU, LSTM, twelve-week persistence and state-only logistic results each report 1,440 test samples; the historical validation report states that these are matched endpoints, while saved aggregate summaries alone do not independently prove row identity. Positive cases comprise 1,173 of those rows. The GRU's F1 is 0.9417, LSTM 0.9397, persistence 0.9407 and state-only logistic 0.9404. These are point estimates from one test year, not evidence of an operational early-warning advantage.

Event dates and revised aggregate records do not establish when information was first available at a forecast cutoff. Neither data extraction nor chronological event-date splits establish publication or revision-time validity. The retrospective historical component is separate from synthetic candidate span extraction; candidates are not validated events or linked event arguments.
