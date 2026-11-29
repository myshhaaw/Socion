"""Feature ablation: ACLED-only vs GDELT-only vs combined, on the same 1,440 test rows.

Models are re-trained in memory with the same settings as train_model.py and
train_random_forest.py. Nothing is saved over existing artifacts.
"""
import json

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.forecasting.persistence_baseline import common_endpoints, metrics
from src.forecasting.prepare_data import ROOT, prepare_data

OUTPUT = ROOT / "artifacts" / "forecasting" / "feature_ablation_metrics.json"
FAIR = ROOT / "artifacts" / "forecasting" / "all_models_fair_comparison.json"

ACLED = ["acled_1w", "acled_4w", "acled_12w", "acled_trend",
         "acled_active_weeks_12w", "fatalities_4w"]
GDELT = ["gdelt_1w", "gdelt_4w", "gdelt_mentions_4w", "gdelt_tone_4w"]

FEATURE_SETS = {
    "state_only": [],
    "acled_only": ACLED,
    "gdelt_only": GDELT,
    "combined": ACLED + GDELT,
}


def build(model_name, numeric):
    transformers = []
    if numeric:
        scaler = StandardScaler() if model_name == "Logistic Regression" else "passthrough"
        transformers.append(("num", scaler, numeric))
    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), ["state"]))
    pre = ColumnTransformer(transformers)
    if model_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=2000, random_state=42)
    else:
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_split=5, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1)
    return Pipeline([("preprocessor", pre), ("classifier", clf)])


def main():
    data = prepare_data()
    idx = common_endpoints(data["X_test"])
    X_test = data["X_test"].iloc[idx].reset_index(drop=True)
    y_test = data["y_test"].iloc[idx].reset_index(drop=True).to_numpy()
    if len(y_test) != 1440 or int(y_test.sum()) != 1173:
        raise ValueError("Row selection does not match the 1,440-row fair comparison.")

    results = {}
    for model_name in ["Logistic Regression", "Random Forest"]:
        for set_name, numeric in FEATURE_SETS.items():
            model = build(model_name, numeric)
            model.fit(data["X_train"], data["y_train"])
            prob = model.predict_proba(X_test)[:, 1]
            m = metrics(y_test, (prob >= 0.5).astype(int), prob)
            m["features_used"] = numeric + ["state"]
            results[f"{model_name} | {set_name}"] = m

    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n{'model | feature set':40s} {'PR-AUC':>7s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s} {'Brier':>7s}")
    for name, m in results.items():
        print(f"{name:40s} {m['test_pr_auc']:7.4f} {m['test_precision']:7.4f} "
              f"{m['test_recall']:7.4f} {m['test_f1']:7.4f} {m['test_brier_score']:7.4f}")

    # Sanity check: the combined models should match the teammate's saved results.
    with open(FAIR) as f:
        fair = json.load(f)
    print("\nSanity check (combined vs saved fair comparison, F1):")
    for name in ["Logistic Regression", "Random Forest"]:
        print(f"  {name}: new {results[name + ' | combined']['test_f1']:.4f} "
              f"| saved {fair[name]['test_f1']:.4f}")
    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
