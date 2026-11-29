"""Build a runtime-compatible local artifact using training rows only."""
import json
from pathlib import Path
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from src.forecasting.prepare_data import prepare_data
from src.forecasting.train_model import NUMERIC_FEATURES

def main():
    data = prepare_data()
    model = make_pipeline(ColumnTransformer([
        ('num', StandardScaler(), NUMERIC_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['state'])]),
        LogisticRegression(max_iter=2000, random_state=42))
    model.fit(data['X_train'], data['y_train'])
    out = Path(__file__).resolve().parents[2] / 'artifacts/forecasting'
    joblib.dump(model, out / 'logistic_regression_local.joblib')
    (out / 'local_runtime.json').write_text(json.dumps({
        'sklearn': sklearn.__version__, 'train_rows': len(data['y_train']),
        'purpose': 'local runtime compatibility; original artifacts unchanged'}, indent=2))
    print('Saved local runtime model')

if __name__ == '__main__': main()
