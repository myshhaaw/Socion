# RAMS transformer extraction

The implementation in `src/research/rams_transformer.py` reads RAMS 1.0 JSON Lines directly. It fine-tunes separate token classifiers for trigger and typed argument spans, uses the existing official train/dev/test partitions, and records dataset hashes and exact-span precision/recall/F1. The argument classifier is given the gold trigger at both training and evaluation: argument scores are **gold-trigger-conditioned**, not end-to-end event extraction. This is a news benchmark and does not establish social-media or protest-specific performance.

RAMS 1.0's authors license their annotations CC BY-SA 4.0, while the underlying news text has separate copyright; see https://www.cs.jhu.edu/~paxia/rams/. The official download returned HTTP 403 from this environment. Obtain RAMS 1.0b from the authors through an authorized channel and place its original `train.jsonlines`, `dev.jsonlines`, and `test.jsonlines` files in a local, non-public folder. The exact file names in the archive may differ: use the actual paths. Do not commit the benchmark text or inferred results containing it.

```powershell
.\.venv-research\Scripts\python.exe -m pip install -r requirements_research.txt
.\.venv-research\Scripts\python.exe -m src.research.rams_transformer --train PATH\train.jsonlines --dev PATH\dev.jsonlines --test PATH\test.jsonlines
```

This initial implementation rejects documents truncated by the tokenizer and overlapping argument spans rather than silently dropping gold labels. RAMS can contain long or overlapping annotations; if rejected, implement span-preserving windows and a multi-label output architecture before running the full benchmark. It also rejects unseen test labels rather than hiding them. No gold results or model checkpoints have been produced. Hyperparameters are fixed; test data must not be used for model selection. A compatible baseline and gold-annotation access are still required for an actual comparison.
