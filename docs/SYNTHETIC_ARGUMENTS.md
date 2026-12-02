# Synthetic argument experiment

Run offline from the repository root with the existing transformer environment and cached `prajjwal1/bert-tiny` model:

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:USE_TF='0'
.\.venv-transformer\Scripts\python.exe -m src.research.synthetic_arguments --out reports/synthetic_arguments_reproduction
.\.venv-transformer\Scripts\python.exe -m pytest tests test_api.py -q --basetemp .pytest-arguments-reproduction
.\.venv-transformer\Scripts\python.exe -m src.research.verify_frozen
```

The generator creates explicit character offsets at text construction time, for actor, location, time and cause. It creates 720 one-event sentences, with eight training, two validation and two test templates. Vocabulary is shared across splits; templates are simple and no negative sentences are included. Labels are generated, not human-reviewed. The new generator is separate from the original dataset; original annotations cannot reliably supply actor/time/linked argument offsets. The model is not conditioned on a gold trigger. Organizer, target, scale, escalation indicators and event-to-argument linking are unsupported. Results are confined to this controlled synthetic task and do not demonstrate real-world effectiveness.

The dashboard exposes this model as an optional argument span source. Existing summary fields still come from rules. The historical bridge still uses its existing rule extractor; controlled interface tests do not establish forecasting improvement. The checkpoint, generated examples, seed, settings, loss, validation selection and exact-span metrics are saved under `reports/synthetic_arguments/`.

Clean offline installation remains blocked: a pinned compatible wheelhouse and cached base-model assets are not included. The existing environment uses system-site packages; see `docs/OFFLINE_REPRODUCIBILITY.md`. No network download is performed by this experiment.

## Controlled inference checks

With the saved checkpoint, `students protested in Pune.` produced actor `students` and location `Pune`, with no time or cause. The non-event `The city held a harvest festival in Pune on Monday.` still produced location `Pune` and time `Monday`: the model was trained without negative examples and does not establish event relevance. In `students protested in Pune on Monday over unpaid wages. farmers protested in Patna on Tuesday over rising prices.`, it returned all eight corresponding spans but did not assign them to events. These are illustrative fixtures, not evaluated generalization scores. The dashboard warns about false arguments in non-event text and missing event links.
