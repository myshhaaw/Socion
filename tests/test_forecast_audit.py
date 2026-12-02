import pandas as pd
from src.research.forecast_audit import audit


def test_audit_detects_incorrect_future_target(tmp_path):
    rows = []
    for split, start in [('train', '2019-01-05'), ('val', '2020-01-04'), ('test', '2021-01-02')]:
        for i, count in enumerate([0, 1, 0]):
            rows.append({'state': 'x', 'week': pd.Timestamp(start) + pd.Timedelta(weeks=i),
                         'acled_1w': count, 'target': 0, 'split': split})
    path = tmp_path / 'input.csv'; pd.DataFrame(rows).to_csv(path, index=False)
    result = audit(path)
    assert result['chronological']
    assert result['next_week_target_mismatches'] == 3
