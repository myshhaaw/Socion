# Socion architecture and methods

This document describes the current offline research prototype and its evidence boundaries. It is not a claim that the full PJ_04 research question has been answered.

```mermaid
flowchart LR
  T[Retrospective text or synthetic fixture] --> R[Rule extractor]
  T --> B[Synthetic BERT trigger extractor]
  R --> S[Trigger and argument evidence spans]
  B --> S
  R --> A[Publication-dated report aggregation]
  A --> J[Historical state-week feature join]
  H[Historical aggregate dataset] --> J
  J --> C[Controlled baseline comparisons]
  H --> M[Existing LR, RF, GRU and LSTM experiments]
  S --> U[Dashboard and review export]
  M --> U
  C --> U
```

## Text extraction

`src/extraction/service.py` is the current evidence-rule extractor. It emits a relevance label, event status and category, offsets for a trigger and limited actor, place, time, target and scale matches. Offsets refer to the original input. These are heuristics, not verified claims or calibrated probabilities. It does not infer organizers or produce validated escalation indicators. Its place lexicon is limited. Planned relevance and reported occurrence are separate fields.

`src/extraction/synthetic_transformer.py` loads the seed-42 BERT-tiny checkpoint from `reports/synthetic_multiseed/seed42/` and a locally cached tokenizer/base configuration. It predicts trigger BIO tags, converts them to original-text offsets, rejects input above its token limit, and labels the result synthetic-only. It does not predict arguments or verify events. `dashboard.py` keeps relevance classification and trigger evidence selection separate and identifies which component supplied each output. The FastAPI HTML page at `/dashboard` is a separate historical aggregate demonstration and does not use the synthetic text model.

## Synthetic dataset and evaluation

The 1,450 generated examples include trigger phrases; the original split has 974 train, 229 validation and 247 test rows. On the previous test benchmark the BERT-tiny exact-span precision/recall/F1 were 0.6163/0.8297/0.7073, and token TF-IDF/logistic regression was 0.9838/1.0000/0.9918. These are generator-labeled synthetic examples and are not independent real-world measurements. The original test has already been inspected and must not be presented as a new final holdout.

The later configuration study used only original train/validation rows. Connected components combine exact masked templates and event IDs; the resulting group splits use three seeds and reserve a validation group. Masking is approximate and cannot prove absence of paraphrased templates. At learning rate 5e-5, the six-epoch validation-selected BERT F1 scores are 0.9153, 0.9769 and 0.9241, for seeds 42, 7 and 123; corresponding TF-IDF values are 0.9853, 0.9829 and 0.9857. Each seed changes both the split and initialization. These are selected validation scores, not final test scores. See `reports/synthetic_multiseed/seed*/metrics.json` and manifests.

For the weak location check, the rule extractor is scored against unique literal occurrences of the synthetic `state` metadata in training/validation positives. Among 719 eligible rows its precision/recall/F1 are 0.9907/0.2949/0.4544; 114 rows with zero or multiple matches are excluded. Generator metadata is not human-reviewed argument gold. Actor, organizer, target, event time, scale and escalation-indicator roles lack complete linked span annotations. No transformer argument F1 is available.

## Retrospective temporal analysis

`src/extraction/bridge.py` produces counts of distinct reports by state and Saturday-Friday publication week. It uses the earliest exact duplicate, distinguishes planned/ongoing claims and does not invent zero values for uncovered weeks. `src/research/evaluate.py` can join these counts to an existing historical dataset and compare text/aggregate models on matched covered rows. This is an interface, not evidence of text-derived forecasting gain. No completed experiment demonstrates that extracted social-media events improve forecasts.

`docs/VALIDATION_REPORT.md` describes an existing separate state-week experiment. A feature row contains historical aggregates through the feature week; the target is any recorded qualifying event in the next week. The report says splits were chronological with crossing targets purged. Its 1,440-row comparison reports GRU F1 0.9417 and a 12-week persistence-rule F1 0.9407. The state-only model is also strong. The data are not social-media text, the target is not onset or escalation, and event timestamps do not establish publication/revision availability at cutoff. No operational early-warning claim is supported. Verify data permissions before further model training involving ACLED-derived material.

## Interface and saved artifacts

Single-report analysis, batch CSV output, annotation review, and retrospective replay are exposed through `dashboard.py`. Review exports are session-level downloads; they do not claim adjudication automatically. Classification, rule-generated arguments, and optional synthetic trigger outputs are separate components. Historical replay calls the same FastAPI application as `/predict`, using stored state-week rows. The UI marks it retrospective and reports the target period; the API model is uncalibrated.

`docs/synthetic_benchmark_sha256.json` records frozen benchmark and seed checkpoint hashes. Run `python -m src.research.verify_frozen` to verify them. Full offline tests require the locally installed packages, cached BERT-tiny tokenizer/configuration, local seed-42 checkpoint and historical fixtures. An empty clean environment cannot currently install dependencies offline because a wheelhouse is not bundled; do not claim clean-environment reproduction until a verified wheelhouse and pinned lock are provided.
