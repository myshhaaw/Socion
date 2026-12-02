"""Recalculate class-sensitive metrics from saved test predictions, without retraining."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, average_precision_score, confusion_matrix, classification_report

def evaluate(path, threshold=.5):
    path=Path(path); d=pd.read_csv(path)
    required={'model','target','probability','state','week'}
    if not required.issubset(d): raise ValueError(f'Missing columns: {required-set(d)}')
    results={}
    for name,g in d.groupby('model'):
        if g.duplicated(['state','week']).any(): raise ValueError(f'Duplicate test endpoint in {name}')
        y=g.target.astype(int); pred=(g.probability>=threshold).astype(int)
        results[name]={'n':len(g),'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),'mcc':matthews_corrcoef(y,pred),'average_precision':average_precision_score(y,g.probability),'confusion_matrix_labels':[0,1],'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'per_class':classification_report(y,pred,labels=[0,1],output_dict=True,zero_division=0)}
    return {'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'threshold':threshold,'source':str(path),'scope':'Saved aggregate forecasting predictions; no retraining. These results do not establish early warning.','models':results}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',default='reports/research/predictions.csv'); p.add_argument('--out',default='reports/research_audit/class_metrics.json'); a=p.parse_args()
    r=evaluate(a.input); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
