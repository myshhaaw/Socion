"""Read-only endpoints and page for the SOCION demo dashboard."""
import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "forecasting_dataset.csv"
ART = ROOT / "artifacts" / "forecasting"
PAGE = Path(__file__).resolve().parent / "static" / "dashboard.html"

router = APIRouter()


@router.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(PAGE)


@router.get("/ui/states")
def states():
    df = pd.read_csv(DATA_PATH, usecols=["state"])
    return sorted(df["state"].unique().tolist())


@router.get("/ui/history")
def history(state: str, weeks: int = 26):
    df = pd.read_csv(DATA_PATH, parse_dates=["week"])
    s = df[df["state"].str.lower() == state.strip().lower()].sort_values("week")
    if s.empty:
        raise HTTPException(status_code=404, detail=f"No data for state: {state}")
    base_rate = float(s["target"].mean())
    recent = s.tail(max(4, min(weeks, 104)))
    rows = [
        {"week": r.week.strftime("%Y-%m-%d"), "acled_1w": float(r.acled_1w),
         "gdelt_1w": float(r.gdelt_1w)}
        for r in recent.itertuples()
    ]
    cols = ["acled_1w", "acled_4w", "acled_12w", "acled_trend", "acled_active_weeks_12w",
            "fatalities_4w", "gdelt_1w", "gdelt_4w", "gdelt_mentions_4w", "gdelt_tone_4w"]
    last = s.iloc[-1]
    latest = {c: float(last[c]) for c in cols}
    return {"state": state, "base_rate": base_rate, "rows": rows, "latest_features": latest,
            "latest_week": last["week"].strftime("%Y-%m-%d")}


@router.get("/ui/validation")
def validation():
    names = {
        "fair": "all_models_fair_comparison.json",
        "persistence": "persistence_baseline_metrics.json",
        "ablation": "feature_ablation_metrics.json",
        "robustness": "robustness_metrics.json",
    }
    out = {}
    for key, fname in names.items():
        path = ART / fname
        out[key] = json.loads(path.read_text()) if path.exists() else None
    return out
