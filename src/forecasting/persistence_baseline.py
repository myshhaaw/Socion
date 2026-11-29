"""Persistence baselines evaluated on the same 1,440 test rows as the four models.

Rules are fixed in advance (no fitting, no tuning on test data):
  always_positive      : predict unrest every time (trivial reference)
  last_week            : unrest next week if there was ACLED unrest this week (acled_1w > 0)
  last_4_weeks         : unrest next week if any ACLED unrest in last 4 weeks (acled_4w > 0)
  active_weeks_12w_ge6 : unrest next week if unrest in >= 6 of the last 12 weeks
All inputs are trailing features, so no future data is used.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.forecasting.prepare_data import ROOT, prepare_data
from src.forecasting.sequence_models import SEQUENCE_LENGTH

OUTPUT = ROOT / "artifacts" / "forecasting" / "persistence_baseline_metrics.json"


def common_endpoints(X_test):
    """Same row selection as compare_all_models.py (rows with a full 7-day-spaced window)."""
    idx = []
    for state in X_test["state"].unique():
        state_idx = np.where(X_test["state"].values == state)[0]
        weeks = pd.to_datetime(X_test.iloc[state_idx]["week"]).reset_index(drop=True)
        for i in range(SEQUENCE_LENGTH - 1, len(state_idx)):
            window = weeks[i - SEQUENCE_LENGTH + 1 : i + 1]
            if window.diff().dropna().dt.days.eq(7).all():
                idx.append(state_idx[i])
    return idx


def metrics(y_true, pred, score):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "test_pr_auc": float(average_precision_score(y_true, score)),
        "test_precision": float(precision_score(y_true, pred, zero_division=0)),
        "test_recall": float(recall_score(y_true, pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, pred, zero_division=0)),
        "test_brier_score": float(brier_score_loss(y_true, score)),
        "test_samples": int(len(y_true)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def main():
    data = prepare_data()
    X_test, y_test = data["X_test"], data["y_test"]
    idx = common_endpoints(X_test)
    X = X_test.iloc[idx].reset_index(drop=True)
    y = y_test.iloc[idx].reset_index(drop=True).to_numpy()
    print("Common test rows:", len(y), "| positives:", int(y.sum()))
    if len(y) != 1440 or int(y.sum()) != 1173:
        raise ValueError("Row selection does not match the 1,440-row fair comparison.")

    one_w = (X["acled_1w"] > 0).astype(int).to_numpy()
    four_w = (X["acled_4w"] > 0).astype(int).to_numpy()
    active = X["acled_active_weeks_12w"].to_numpy()
    rules = {
        "always_positive": (np.ones(len(y), dtype=int), np.ones(len(y))),
        "last_week": (one_w, one_w.astype(float)),
        "last_4_weeks": (four_w, four_w.astype(float)),
        "active_weeks_12w_ge6": ((active >= 6).astype(int), active / 12.0),
    }

    results = {name: metrics(y, pred, score) for name, (pred, score) in rules.items()}
    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n{'baseline':24s} {'PR-AUC':>7s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s} {'Brier':>7s}")
    for name, m in results.items():
        print(f"{name:24s} {m['test_pr_auc']:7.4f} {m['test_precision']:7.4f} "
              f"{m['test_recall']:7.4f} {m['test_f1']:7.4f} {m['test_brier_score']:7.4f}")
        print("   confusion:", m["confusion_matrix"])
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
