# Socion annotation policy v2

Apply relevance independently of temporal status. A specific planned protest, strike, march, blockade or demonstration is relevant (`event_report`) with `event_status=planned` and `reported_occurrence=false`. Specific ongoing and past reports are relevant with ongoing/historical status. Figurative usage, sports, diplomatic notes and general commentary are not event reports. Use uncertain for unclear or hypothetical claims; do not force an unsupported label.

Categories: protest, demonstration, strike, riot, clash, civil_disruption, other, unknown, none. Copy exact trigger and argument evidence using zero-based start and exclusive end offsets. Unknown fields remain unknown. Store reviewer identity, review time, rationale, annotation method and review status. The dashboard exports these as JSONL for exact-span evaluation.

Legacy CSVs retain their historical schemas (march/blockade and past). Map past to historical, march to demonstration and blockade to civil_disruption when creating a versioned v2 annotation set. Never silently rewrite the source. The original source labels are synthetic/provisional; exported human labels require actual review. Do not compare scores across different target definitions without explicit mapping.

Refer to docs/INTEGRATED_RUNBOOK.md for reproducible commands and the publication-dated extraction-to-temporal bridge.
