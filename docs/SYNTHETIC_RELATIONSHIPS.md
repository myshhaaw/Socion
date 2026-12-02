# Synthetic event and argument relationship experiment

## Existing annotation schema

The existing synthetic trigger benchmark labels a trigger phrase and the synthetic argument experiment provides independent BIO character spans for actor, location, time and cause. A span identifies a text region and role; it does not identify which event the region belongs to. The saved argument model outputs candidate spans with `event_linking: unsupported`. In contrast, an event-to-argument relationship requires the exact trigger span, argument role and exact argument span, plus a decision that the two refer to the same event. No association in this experiment is a confirmed real-world event.

The RAMS adapter supports separately supplied link offsets but expects one event and is not a completed multi-event relation model. Existing synthetic labels do not provide complete reviewed links or organizer, target, scale, escalation and other role annotations. This new fictional task uses only actor, item and place and does not fill those Socion role gaps.

## Experiment

`src/research/synthetic_relationships.py` constructs 480 fictional sentences, 240 train and 240 test, across disjoint sentence templates and exact text. Generator-selected spans and event links are explicit construction labels, not human-reviewed annotations. The separate experiment includes negative dictionary sentences, missing places, two events, and unresolved help relationships. On ambiguous examples, potential links for the helper are marked unknown and excluded from TP/FP/FN, not labeled negative. It counts how many such links were predicted before exclusion. The model is a training-vocabulary span lookup plus pair-feature logistic regression; it is not a transformer and it does not reuse the existing BERT models.

The gold-span-conditioned relation score supplies gold trigger and argument spans. The predicted-span score requires the correct trigger, argument and role offsets and a correct link. Span scores include both trigger and argument labels. Empty-denominator metrics use zero and need interpretation with TP, FP and FN. Results by template and example-level predictions are in `reports/synthetic_relationships/results.json`.

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:USE_TF='0'
.\.venv-offline-verified\Scripts\python.exe -m src.research.synthetic_relationships --out reports/synthetic_relationships_reproduction
.\.venv-offline-verified\Scripts\python.exe -m pytest tests test_api.py -q --basetemp .pytest-relations
```

## Limits

Vocabulary is shared across splits; templates are simple and procedurally labeled. Zero-denominator negative relationship metrics do not represent successful event detection, and the lexicon creates false triggers in negative text. Unknown relationships are not evaluated, so aggregate relation scores do not measure ambiguity resolution. The model has not been applied to civil unrest, historical forecasting or real-world text, and the scores are not evidence of real-world effectiveness. Training and test data are generated from fixed templates; no claim is made about natural language generalization or validated events.

## Recorded results

For the recorded seed 37 run, exact-span micro precision/recall/F1 are 0.9630/1.0000/0.9811 (1,040 TP, 40 FP, 0 FN). Gold-span-conditioned relationship precision/recall/F1 are 0.9444/1.0000/0.9714 (680 TP, 40 FP, 0 FN). Predicted-span relationship scores are the same in this run. The negative test template produces 40 false trigger spans in 40 examples. A two-event location template produces 40 incorrect relationship predictions. Eighty ambiguous helper-to-trigger candidates are excluded from scored links; zero were predicted by this baseline before exclusion. This omission must not be interpreted as resolving the ambiguity.
