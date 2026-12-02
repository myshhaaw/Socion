# Synthetic argument challenge

Run offline from the repository root:

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:USE_TF='0'; $env:OMP_NUM_THREADS='2'
.\.venv-transformer\Scripts\python.exe -m src.research.synthetic_argument_challenge
```

The separate 16-example hand-authored synthetic challenge uses exact role and character-span matching. Examples and expected spans are authored for this diagnostic and are not human-reviewed field annotations. The script saves example-level predictions, counts, checkpoint and fixture hashes. It never alters existing benchmark files or trains a model. Each group has four examples. On this fixed challenge, negative sentences had 11 false positive spans across all four sentences. The other groups had 7/7 matching spans for missing arguments, 16/16 for unseen generator values, and 26/26 for multi-event inputs, with no extra spans in these groups. The model does not link spans to events; multiple-event scores only compare an unordered set of spans.

These examples are short and formulaic, with small fixed vocabularies. Values described as unseen are absent from the generator's explicit value lists; they may appear in model pretraining. The model saw the checkpoint and the earlier illustrative test sentences before this challenge was authored. This is not an independent benchmark, a confidence interval or evidence of real-world generalization. Organizer, target, scale and escalation are unsupported.
