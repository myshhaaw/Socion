# Paper-ready research material — working draft

The following is a factual drafting aid, not a completed IEEE Word/PDF submission. Check all numbers against the cited local artifacts and obtain the instructor's agreement on scope and data rights before submission. Insert author details and a proper bibliography separately.

## Working title

Synthetic Civil-Unrest Trigger Extraction and Retrospective Regional Forecasting: Baselines, Integration, and Limitations

## Abstract draft

This project studies a prototype for identifying civil-unrest trigger phrases and evaluating historical regional event patterns. A compact transformer and token TF-IDF logistic regression are compared on generator-labeled synthetic text using event- and template-grouped validation. Across three grouped splits, transformer exact-span F1 ranged from 0.9153 to 0.9769, while TF-IDF ranged from 0.9829 to 0.9857. Separately, an existing retrospective state-week experiment compared temporal models with persistence and state-only baselines. The persistence baseline was close to the recurrent model on the reported comparison set. A publication-dated report aggregation interface connects extraction output to a historical modeling schema, but no evaluated real-text experiment currently establishes that extracted reports improve forecasting. The synthetic text results are not evidence of social-media generalization, and the historical experiment does not establish operational early warning.

## Problem and scope

PJ_04 proposes identifying triggers and arguments in informal public text and studying whether regional event sequences predict later unrest. The implemented work supports a retrospective prototype. It does not establish event truth, identify individuals, or provide current operational warnings. The approved abstract and title should not imply that social-media extraction, escalation forecasting, or end-to-end causal evidence has been validated.

## Methods draft

Synthetic examples contain generated trigger phrases and a train/validation/test split. For configuration analysis, only original training/validation rows were used. A connected-component grouping joins rows sharing an event ID or an exact masked wording pattern, followed by seeded group splitting. BIO word labels are aligned to the first tokenizer subword; the adapter rejects lost words or truncation. BERT-tiny was fine-tuned with weighted token cross-entropy, and token TF-IDF/logistic regression was used as a strong baseline. Trigger evaluation uses exact whole-span micro precision, recall and F1. Each transformer checkpoint was selected on its own validation split; no untouched final evaluation was performed after this selection.

For the historical component, state-week feature aggregates precede a next-week any-event target. Existing comparisons include LR, RF, GRU, LSTM, persistence and state-only baselines. The experiments are separate from the text extractor. The bridge creates publication-week report counts, but no real-text, availability-verified combined experiment has been evaluated. Do not describe state-week coincidence as event-level matching.

## Results tables

| Synthetic grouped validation seed | BERT precision | BERT recall | BERT F1 | TF-IDF F1 |
|---|---:|---:|---:|---:|
| 42 | 0.8757 | 0.9586 | 0.9153 | 0.9853 |
| 7 | 0.9713 | 0.9826 | 0.9769 | 0.9829 |
| 123 | 0.8816 | 0.9710 | 0.9241 | 0.9857 |

These are validation-selected synthetic results, not real-world test performance. Sources: `reports/synthetic_multiseed/seed*/metrics.json`.

The existing temporal report compares four models on a shared 1,440-row subset: GRU F1 0.9417 and the 12-week persistence rule F1 0.9407. Source: `docs/VALIDATION_REPORT.md`. These results have a high positive base rate and use historical aggregate sources, not social-media text.

An automatically derived synthetic location-string diagnostic gives precision 0.9907, recall 0.2949, F1 0.4544 on 719 eligible training/validation positives; it is not human gold. Source: `reports/synthetic_multiseed/location_weak.json`.

## Limitations and next work

Synthetic trigger wording is repetitive; exact masked-template grouping misses related templates. Three seeds and one small validation design are insufficient for robust claims. The transformer does not learn the required argument roles, no human-reviewed social-media trigger/argument gold set is available, and there is no evaluated text-to-forecast performance improvement. The historical target measures any recorded next-week event rather than emergence/escalation, and reporting delays are not modeled. Dataset rights and permissions must be resolved for intended future use. The final IEEE paper and slides remain to be written and reviewed; citations and independently verified measurements must accompany all claims.
