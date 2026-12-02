"""Checks on saved historical comparisons and feature/target time boundaries."""
import json
from pathlib import Path
import pandas as pd
from src.config import TRAIN_END, VAL_END

ROOT=Path(__file__).resolve().parents[1]


def test_target_weeks_do_not_cross_split_boundaries():
 d=pd.read_csv(ROOT/'data/processed/forecasting_dataset.csv',parse_dates=['week'])
 target_end=d.week+pd.Timedelta(days=13)
 assert (target_end[d.split=='train']<=pd.Timestamp(TRAIN_END)).all()
 assert (d.loc[d.split=='val','week']>pd.Timestamp(TRAIN_END)).all()
 assert (target_end[d.split=='val']<=pd.Timestamp(VAL_END)).all()
 assert (d.loc[d.split=='test','week']>pd.Timestamp(VAL_END)).all()


def test_saved_historical_comparison_has_matched_sample_sizes():
 root=ROOT/'artifacts/forecasting'
 models=json.loads((root/'all_models_fair_comparison.json').read_text())
 persistence=json.loads((root/'persistence_baseline_metrics.json').read_text())['active_weeks_12w_ge6']
 state=json.loads((root/'feature_ablation_metrics.json').read_text())['Logistic Regression | state_only']
 assert all(models[name]['test_samples']==1440 for name in ('GRU','LSTM'))
 assert persistence['test_samples']==state['test_samples']==1440
 assert abs(models['GRU']['test_f1']-persistence['test_f1'])<0.0011
 assert abs(models['GRU']['test_f1']-state['test_f1'])<0.0015
