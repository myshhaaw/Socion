"""Tests for the SOCION validation work (persistence baseline, ablation, robustness)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.forecasting.persistence_baseline import common_endpoints, metrics
from src.forecasting.prepare_data import DATA_PATH, ROOT, prepare_data

ART = ROOT / "artifacts" / "forecasting"

pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="processed dataset not available")


def test_common_rows_match_fair_comparison():
    data = prepare_data()
    idx = common_endpoints(data["X_test"])
    y = data["y_test"].iloc[idx]
    assert len(y) == 1440
    assert int(y.sum()) == 1173


def test_splits_are_chronological():
    df = pd.read_csv(DATA_PATH, parse_dates=["week"])
    tr = df[df["split"] == "train"]["week"]
    va = df[df["split"] == "val"]["week"]
    te = df[df["split"] == "test"]["week"]
    assert tr.max() < va.min()
    assert va.max() < te.min()


def test_target_is_next_week_unrest():
    """target(t) must equal 'acled_1w at t+1 > 0' for consecutive weeks (no leakage of t itself)."""
    df = pd.read_csv(DATA_PATH, parse_dates=["week"]).sort_values(["state", "week"])
    nxt = df.groupby("state")["acled_1w"].shift(-1)
    consecutive = df.groupby("state")["week"].shift(-1) - df["week"] == pd.Timedelta(days=7)
    ok = consecutive & nxt.notna()
    assert ((nxt[ok] > 0).astype(int) == df.loc[ok, "target"]).all()


def test_metrics_function_confusion_matrix():
    y = np.array([1, 1, 0, 0, 1])
    pred = np.array([1, 0, 0, 1, 1])
    m = metrics(y, pred, pred.astype(float))
    cm = m["confusion_matrix"]
    assert (cm["true_positive"], cm["false_negative"], cm["true_negative"], cm["false_positive"]) == (2, 1, 1, 1)


def test_existing_four_model_results_intact():
    with open(ART / "all_models_fair_comparison.json") as f:
        fair = json.load(f)
    assert set(fair) == {"Logistic Regression", "Random Forest", "GRU", "LSTM"}
    assert all(v["test_samples"] == 1440 for v in fair.values())


def test_new_result_files_exist():
    for name in ["persistence_baseline_metrics.json", "feature_ablation_metrics.json", "robustness_metrics.json"]:
        assert (ART / name).exists(), name
