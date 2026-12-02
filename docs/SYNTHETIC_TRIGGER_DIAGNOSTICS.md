# Synthetic trigger diagnostics (training and validation only)

The original held-out test rows and completed benchmark are unchanged. The new study uses only the 1,203 original training/validation examples. It groups connected rows sharing an event ID or an exact masked template, then uses a fixed-seed 80/20 group split. This yields 959 training rows, 244 validation rows and 611 connected groups; event and masked-skeleton overlaps are both zero. Masking replaces location, country, cause, trigger, numbers and hashtags. It detects exact normalized templates, not all paraphrases or near duplicates. Grouping uses synthetic generator metadata, which is not guaranteed to exist for real data.

The generator provides 52 distinct trigger phrases across these 1,203 rows; 45 phrases appear in both original train and validation splits. This repeated vocabulary and local context are a plausible reason the word-based baseline performs well; the experiment does not prove causation. Exact-span trigger labels are generator-provided, not human verified.

Training labels comprise 18,535 O, 664 B-trigger, and 1,980 I-trigger word labels. The weighted transformer loss uses weights 1, 20, and 9.36 respectively. The tokenizer adapter checked 1,203 rows and rejected truncation or dropped words; zero were lost. Evaluation uses first subword predictions, as does training, and exact whole-span matching. This does not prove labels are semantically correct.

On the grouped validation split, word TF-IDF plus logistic regression achieved precision 0.9767, recall 0.9941, and F1 0.9853. BERT-tiny with learning rate 5e-5 rose from validation F1 0.2022 at epoch 1 to 0.7755 at epoch 3 and 0.9153 at epoch 6 (precision 0.8757, recall 0.9586). Its training F1 at epoch 6 was 0.9578 and weighted loss was 0.0255. At 2e-5, validation F1 was 0.6505 at epoch 6, with training F1 0.7093 and loss 0.0946. The learning curves suggest that the original three epochs undertrained this configuration; a train/validation gap and repeated triggers remain. This is one split and one seed, not evidence that a hyperparameter choice generalizes.

Only `prajjwal1/bert-tiny` was present in the local model cache. No stronger pretrained model was cached, so an offline model-capacity comparison was not possible. Tiny BERT's capacity may matter, but this study does not isolate that cause. The validation data were used to inspect learning curves and must not be presented as an untouched final evaluation. Do not tune against the original held-out test.

## Argument annotations

Among 833 positive examples in the original train/validation set, all have a trigger and state string; every state string appears in its text. A `cause` value appears literally in 746, while 87 are `not stated`. These are string fields without independently reviewed character offsets, and may be ambiguous when repeated. Crowd size is a category (`not stated` in 459 of 833), not an exact span; police response is `not stated` in 449. Injuries and fatalities have values in 413 and 418 rows respectively, but no evidence offsets or human verification. There are no complete, consistently linked gold spans for actor, organizer, target, time, location, scale, and escalation indicator. Do not infer a full argument benchmark from these metadata.

## Reproduce offline

From repository root with the existing `.venv-transformer` and cached model:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:USE_TF='0'
.\.venv-transformer\Scripts\python.exe -m src.research.synthetic_trigger_diagnostics
```

The manifest and results are under `reports/synthetic_diagnostics/`. They include source SHA-256, seed, class counts, weights, group definitions and per-epoch metrics. Scores are controlled synthetic-data findings only and support no real-world effectiveness claim.
