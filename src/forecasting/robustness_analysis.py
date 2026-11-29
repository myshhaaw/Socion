"""Task D: robustness and lead-time analysis (new files only; existing results untouched).

Parts 1-3 use the SAVED Logistic Regression (read-only) on the 1,440 common test rows.
Part 4 builds NEW targets "any ACLED unrest in week t+h" (h=1..4) from the dataset's own
acled_1w column, only using future weeks that lie in the SAME split. h=1 must reproduce
the original target. Models for part 4 are trained in memory on the train split only.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

from src.forecasting.feature_ablation import ACLED, GDELT, build
from src.forecasting.persistence_baseline import common_endpoints
from src.forecasting.prepare_data import DATA_PATH, FEATURES, ROOT, prepare_data

OUTPUT = ROOT / "artifacts" / "forecasting" / "robustness_metrics.json"
LR_PATH = ROOT / "artifacts" / "forecasting" / "logistic_regression.joblib"


def safe_f1(y, p):
    return float(f1_score(y, p, zero_division=0))


def main():
    data = prepare_data()
    idx = common_endpoints(data["X_test"])
    X = data["X_test"].iloc[idx].reset_index(drop=True)
    y = data["y_test"].iloc[idx].reset_index(drop=True).to_numpy()
    assert len(y) == 1440 and int(y.sum()) == 1173

    lr = joblib.load(LR_PATH)
    prob = lr.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    persist = (X["acled_1w"] > 0).astype(int).to_numpy()
    out = {}

    # 1. per state
    rows = []
    for state, g in X.groupby("state"):
        i = g.index.to_numpy()
        rows.append({"state": state, "n": len(i), "positive_rate": float(y[i].mean()),
                     "lr_accuracy": float(accuracy_score(y[i], pred[i])),
                     "persistence_accuracy": float(accuracy_score(y[i], persist[i]))})
    st = pd.DataFrame(rows).sort_values("positive_rate")
    out["per_state"] = st.to_dict("records")
    print("\n=== PER STATE (lowest positive rate first, top 8) ===")
    print(st.head(8).round(3).to_string(index=False))
    print(f"States with positive rate >= 0.95: {(st['positive_rate'] >= 0.95).sum()} of {len(st)}")
    print(f"States with positive rate  < 0.60: {(st['positive_rate'] < 0.60).sum()} of {len(st)}")

    # 2. per quarter
    q = pd.to_datetime(X["week"]).dt.quarter.to_numpy()
    out["per_quarter"] = {}
    print("\n=== PER QUARTER (2023) ===")
    for k in sorted(set(q)):
        m = q == k
        r = {"n": int(m.sum()), "positive_rate": float(y[m].mean()),
             "lr_f1": safe_f1(y[m], pred[m]),
             "lr_pr_auc": float(average_precision_score(y[m], prob[m])),
             "persistence_f1": safe_f1(y[m], persist[m])}
        out["per_quarter"][f"Q{k}"] = r
        print(f"Q{k}", {a: round(b, 4) for a, b in r.items()})

    # 3. hard cases: last week had no unrest vs had unrest
    out["by_last_week_activity"] = {}
    print("\n=== BY LAST-WEEK ACTIVITY ===")
    for label, m in [("last_week_quiet", X["acled_1w"].to_numpy() == 0),
                     ("last_week_active", X["acled_1w"].to_numpy() > 0)]:
        r = {"n": int(m.sum()), "positive_rate": float(y[m].mean()),
             "lr_accuracy": float(accuracy_score(y[m], pred[m])),
             "persistence_accuracy": float(accuracy_score(y[m], persist[m]))}
        out["by_last_week_activity"][label] = r
        print(label, {a: round(b, 4) for a, b in r.items()})

    # 4. lead time: new targets "unrest in week t+h"
    df = pd.read_csv(DATA_PATH, parse_dates=["week"])
    look = df.set_index(["state", "week"])["acled_1w"]
    split_look = df.set_index(["state", "week"])["split"]
    common_keys = pd.MultiIndex.from_frame(X[["state", "week"]])
    out["lead_time"] = {}
    print("\n=== LEAD TIME (LR combined features, trained on train only) ===")
    print(f"{'h':>2s} {'n_test':>7s} {'pos':>6s} {'LR F1':>7s} {'LR PR-AUC':>10s} {'persist F1':>11s} {'always F1':>10s}")
    for h in [1, 2, 3, 4]:
        keys = pd.MultiIndex.from_arrays([df["state"], df["week"] + pd.Timedelta(days=7 * h)])
        fut = look.reindex(keys).to_numpy()
        fsplit = split_look.reindex(keys).to_numpy()
        valid = ~np.isnan(fut) & (fsplit == df["split"].to_numpy())
        d = df[valid].copy()
        d["target_h"] = (fut[valid] > 0).astype(int)
        if h == 1:
            mism = int((d["target_h"] != d["target"]).sum())
            print(f"   (check: h=1 target mismatches original target in {mism} rows)")
        train = d[d["split"] == "train"]
        test = d[(d["split"] == "test") &
                 pd.MultiIndex.from_frame(d[["state", "week"]]).isin(common_keys)]
        model = build("Logistic Regression", ACLED + GDELT).fit(train, train["target_h"])
        p = model.predict_proba(test)[:, 1]
        yt = test["target_h"].to_numpy()
        pers = (test["acled_1w"] > 0).astype(int).to_numpy()
        r = {"n_test": int(len(yt)), "positive_rate": float(yt.mean()),
             "lr_f1": safe_f1(yt, (p >= 0.5).astype(int)),
             "lr_pr_auc": float(average_precision_score(yt, p)),
             "persistence_f1": safe_f1(yt, pers),
             "always_positive_f1": safe_f1(yt, np.ones(len(yt), dtype=int))}
        out["lead_time"][f"h={h}"] = r
        print(f"{h:2d} {r['n_test']:7d} {r['positive_rate']:6.3f} {r['lr_f1']:7.4f} "
              f"{r['lr_pr_auc']:10.4f} {r['persistence_f1']:11.4f} {r['always_positive_f1']:10.4f}")

    with open(OUTPUT, "w") as f:
        json.dump(out, f, indent=4)
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
