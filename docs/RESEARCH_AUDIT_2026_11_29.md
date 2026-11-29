# Socion research audit — 29 November 2026

## Scope and inspected sources

Read the two-page `PJ_04 (1).pdf` supplied by the user. It proposes joint trigger/argument extraction from informal social media and temporal modeling of emergence/escalation. Explicit deliverables: GitHub source code, IEEE-style paper in Word and PDF, presentation slides.

Inspected remote main at e425655 and validation branch at 555cf03, forecasting branch differences, the local Streamlit prototype, model/data scripts and saved validation report. This audit branch is based on feature/validation-kanishka. No team branches have been merged or pushed. The original local prototype remains one directory above this clone.

## Progress that should be preserved

Main contains preprocessing, BIO trigger targets, silver argument rules, synthetic splits, EDA, keyword and TF-IDF baselines with hashtag ablations. The validation branch contains a historical state-week dataset, LR/RF/GRU/LSTM artifacts, a FastAPI service, temporal split checks, persistence baselines, feature ablations and robustness analysis. These are meaningful components, but currently live in different versions of the project.

## Highest-priority fixes (dataset replacement comes last)

1. **Integrate branches deliberately.** The validation branch does not contain main's extraction pipeline. A direct merge needs review; preserve both modules under distinct packages and use one interface. Keep the local prototype as a baseline rather than silently replacing team code.
2. **Unify the task definition.** Main/synthetic annotations include planned activity as event mentions; the local guide excludes it. Use relevance and temporal status as separate fields: relevant collective-action report/call, irrelevant, or ambiguous; status planned/ongoing/historical/unknown. Keep reported occurrence separately. Define any conversion explicitly, version it, and regenerate metrics only after deciding the policy. Retain grievance/mobilization categories if testing the PDF's chain hypothesis.
3. **Close the extraction-to-temporal link.** Current forecasting features are ACLED/GDELT aggregates, not learned text extractions. Compare aggregate-only, extracted-text-only, and combined features on the same historical endpoints before claiming a joint system. Deduplicate reports into event clusters before counting events; otherwise call the feature report count.
4. **Make inference and evaluation use the same implementation.** The local UI only invokes rules, despite an LR artifact on disk. Load versioned model bundles, including vectorizer, labels, schema, training hash and thresholds. Show missing artifact errors explicitly. Separate classifier evidence from heuristic trigger matches.
5. **Protect evaluation.** The local legacy train command fitted every row including test; this audit fixes it to require and use split=train. Saved metrics predate later rule changes. Recompute after finalizing label definitions. Require explicit group/time splits; no silent random split fallback for research runs. Keep test labels unavailable during tuning. Record train, validation and test metrics, confusion matrices, prediction rows, seeds, environment and artifact hashes.
6. **Use honest temporal conclusions.** The validation report says persistence F1 is 0.9407 versus GRU 0.9417, and state-only LR F1 is 0.9404 versus combined 0.9395. These are saved teammate results, not independently rerun here. They support a strong baseline finding, not demonstrated emergence prediction. Add rolling-origin evaluation, block-bootstrap intervals, and onset-only evaluation before escalation claims. Define onset/escalation independently of model outputs; distinguish absence of coverage from zero events.
7. **Fix the time semantics.** Weekly feature rows use the whole current week; show the cutoff at week end, not week start. Publication/revision availability is not established by event dates alone. Historical replay should state this limitation and display the exact subsequent target interval.
8. **Harden API and UI.** Validate finite numbers, supported states, blank input, file size and CSV schema. Reject invalid rows with row-level reasons. Avoid serializing raw internal exceptions. Model scores are not calibrated certainty; show calibration evidence or mark uncalibrated. Review actions need constrained labels, exact text spans, reviewer identity, timestamps and exportable history.
9. **Make installation reproducible.** Split runtime/development dependencies; provide an environment lock from an actually working environment. The large frozen requirements file is environment-specific. Document model serialization compatibility. Include CPU setup and minimal demo commands.
10. **Replace/add real text last.** Continue engineering with clearly marked synthetic data. Later add independently reviewed real held-out text. Check ACLED usage permission before new model development with its data. Do not call synthetic template accuracy external validity.

## Exact interface specification

| Page | User input | Required output |
|---|---|---|
| Analyze report | Text; optional source URL, publication date, language; model selector | Relevance label; status; event category; exact highlighted trigger and argument spans; broad location, time phrase, collective actor, target and scale where supported; unknown fields explicit; model/version; probability only when available; review state |
| Batch analysis | UTF-8 CSV with text and optional record ID/source/date | Valid/invalid row counts, per-row predictions and errors, filters, safe CSV/JSON download; preserve source columns without duplicate names |
| Review | Selected prediction; corrected label/category/spans; reviewer; rationale | Pending/reviewed/adjudicated state, previous values, timestamp, export; no automatic claim of human review |
| Historical replay | State/region; historical cutoff; horizon and available model | Feature window, target window, historical probability, observed outcome when available, persistence comparison and timeline; no live/current claim |
| Experiments | Task, model, dataset version, split/run selector | Sample counts, prevalence, train/val/test metrics, confusion matrix, PR/calibration plots, errors, ablations, bootstrap intervals where computed; unavailable metrics explicit |
| Data and methods | Dataset/version and filters | Provenance, synthetic/silver/human status, missingness, duplicate/split checks, distributions, methodology, limitations and reproduction commands |

Regular users should not have to enter ten aggregate feature values. Keep the existing advanced JSON endpoint for reproducibility; build replay from stored historical rows.

## Evaluation design

Extraction: report-level precision/recall/macro F1; per-category scores; exact span precision/recall/F1 for triggers and each argument role, with overlap scores separately. Use group-held-out events and a later time period. Compare keyword rules, word TF-IDF LR, character TF-IDF LR/SVM, and one compact transformer when feasible. Assess performance on slang, negation, mixed events, planned calls and figurative negatives. Synthetic template variants should be grouped too.

Temporal: majority/persistence/state-only baselines, LR, RF, GRU and LSTM on identical endpoints. Use chronological purging and train-only scaling. Choose thresholds and early stopping on validation. Report average precision (name it accurately rather than ambiguous PR-AUC), precision/recall/F1, Brier/calibration, base rate and onset subset. Use multiple seeds and time-block intervals. State what data could actually have been available at each cutoff.

Do not choose the best model using the final test year. A simple model matching a neural model is a valid research finding.

## Submission deliverables

- GitHub repository: integrated modules, concise README, environment lock, model/data manifests, reproducible scripts, tests and tagged release.
- IEEE-style Word and PDF paper: research question, related work, dataset/annotation limitations, method, leakage controls, baselines, actual results and uncertainty, ablations, error analysis, ethics, limitations and reproducibility.
- Slides: motivation, scope, architecture, example extraction, historical replay, comparison against persistence, failure cases and contributions.
- Supporting artifacts: annotation guide, data card, model cards, split manifests, experiment outputs and a short demo walkthrough.

## Teacher-facing scope decision

The supplied PDF asks for informal-text extraction plus temporal modeling. Calling the current aggregate-only system that full solution would overstate completion. Either complete and evaluate the missing text-to-sequence connection, or agree with the instructor on a narrower title and research question centered on extraction and retrospective forecasting baselines. Do not silently drop the PDF's objectives or imply that news aggregates are social-media inputs.
