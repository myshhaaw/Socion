"""Read-only audit of an existing historical state-week dataset.

This does not train a model or redistribute source records.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


def audit(path):
    path = Path(path)
    d = pd.read_csv(path, parse_dates=['week']).sort_values(['state', 'week'])
    required = {'state', 'week', 'target', 'split', 'acled_1w'}
    if not required.issubset(d.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(d.columns))}')
    next_week = d.groupby('state')['week'].shift(-1)
    next_count = d.groupby('state')['acled_1w'].shift(-1)
    comparable = (next_week - d.week).eq(pd.Timedelta(days=7)) & next_count.notna()
    mismatches = int(((next_count[comparable] > 0).astype(int) != d.loc[comparable, 'target']).sum())
    splits = {}
    for name in ('train', 'val', 'test'):
        x = d[d.split == name]
        splits[name] = {'rows': len(x), 'start': str(x.week.min()), 'end': str(x.week.max()),
                        'positive_rate': float(x.target.mean()), 'states': int(x.state.nunique())}
    rates = d[d.split == 'test'].groupby('state').target.agg(['size', 'mean'])
    return {'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'rows': len(d), 'duplicates': int(d.duplicated(['state', 'week']).sum()),
            'splits': splits,
            'chronological': bool(d[d.split == 'train'].week.max() < d[d.split == 'val'].week.min() and d[d.split == 'val'].week.max() < d[d.split == 'test'].week.min()),
            'consecutive_next_week_checked': int(comparable.sum()), 'next_week_target_mismatches': mismatches,
            'test_states_positive_rate_at_least_95pct': int((rates['mean'] >= .95).sum()),
            'test_states_positive_rate_below_60pct': int((rates['mean'] < .60).sum()),
            'limits': ['Event dates do not establish publication or revision availability.', 'A missing row is not independently verified as no activity.', 'Chronological ordering does not prove absence of all leakage.', 'This audit evaluates the existing file only; it does not authorize source-data model use.']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', default='data/processed/forecasting_dataset.csv'); p.add_argument('--out', default='reports/research_audit/forecast_data_checks.json')
    args = p.parse_args(); result = audit(args.data)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8'); print(json.dumps(result, indent=2))
