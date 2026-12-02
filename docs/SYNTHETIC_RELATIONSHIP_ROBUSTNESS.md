# Fictional relationship robustness experiment

This experiment is separate from Socion models and forecasting. `synthetic_relationships_robustness.py` compares the original training-vocabulary lookup and pair-feature logistic regression against an explicit grammar baseline. The grammar suppresses dictionary/word contexts, detects simple syntactic spans and uses punctuation-based clauses for event links. For explicit helper phrases or more than one trigger in a clause, it abstains rather than assigning a link. This grammar was developed with the original test templates visible; its perfect scores on those templates are not independent validation.

Data is procedurally labeled fictional text. Each test set is template-disjoint from the 240-row training set. Shared-vocabulary and vocabulary-disjoint sets each contain 240 rows with the original six test templates. A further 160 rows use four new templates and vocabulary absent from training. The grammar was developed before the four novel templates were added, but the same researcher authored both, so this is a controlled diagnostic rather than an independent blind benchmark. Slot vocabularies are disjoint; grammatical function words are shared. No unknown helper relationship is treated as positive or negative: report its dispositions as abstained, predicted link, rejected or no candidate. The regular relationship P/R/F1 measures only resolvable links; missing gold links due to abstention count as false negatives. All predictions and unknown-link dispositions are in the saved report, and empty denominators are assigned zero.

| Test set | Method | Span P/R/F1 | Link P/R/F1 |
|---|---|---|---|
| Original templates, shared vocabulary | Lookup + LR | .963 / 1.000 / .981 | .944 / 1.000 / .971 |
| Original templates, shared vocabulary | Grammar | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Original templates, unseen slot vocabulary | Lookup + LR | .000 / .000 / .000 | .000 / .000 / .000 |
| Original templates, unseen slot vocabulary | Grammar | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| New templates, unseen slot vocabulary | Lookup + LR | .000 / .000 / .000 | .000 / .000 / .000 |
| New templates, unseen slot vocabulary | Grammar | .727 / 1.000 / .842 | .400 / .200 / .267 |

For each test set there are 80 unknown helper-to-trigger pairs. Grammar abstains on all 80 in each set. The lookup baseline rejects all 80 in shared-vocabulary text and generates no candidates for all 80 in each unseen-vocabulary set. Rejection and failure to generate a candidate are not abstention. On the novel set, the grammar has 240 false span predictions, 120 false links and 320 missed resolvable links. High scores on the simpler templates therefore do not establish generalization or ambiguity resolution.

Run offline with `python -m src.research.synthetic_relationships_robustness`. The generated rows and exact counts are in `reports/synthetic_relationships_robustness/`; the earlier experiment and results remain unchanged. None of these fictional roles and synthetic links validates event associations, real-world effectiveness, or Socion's unsupported organizer, target, scale or escalation roles.
