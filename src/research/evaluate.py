"""Fixed-threshold historical comparison with week-block confidence intervals."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, average_precision_score, brier_score_loss, confusion_matrix
from src.forecasting.train_model import NUMERIC_FEATURES
from src.extraction.bridge import TEXT_FEATURES

def metrics(y,p):
    pred=np.asarray(p)>=.5
    return dict(accuracy=float(accuracy_score(y,pred)),f1=float(f1_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),average_precision=float(average_precision_score(y,p)) if np.sum(y)>0 else None,brier=float(brier_score_loss(y,p)),confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(),n=len(y),positive_rate=float(np.mean(y)))

def interval(d,p,draws=300):
    # Resample complete calendar-week blocks to retain within-week state dependence.
    rng=np.random.default_rng(42); weeks=d.week.unique(); values=[]
    for _ in range(draws):
        idx=np.concatenate([np.flatnonzero(d.week.to_numpy()==w) for w in rng.choice(weeks,len(weeks),replace=True)])
        values.append(f1_score(d.target.to_numpy()[idx],np.asarray(p)[idx]>=.5,zero_division=0))
    return np.quantile(values,[.025,.975]).tolist()

def run(path,out):
    d=pd.read_csv(path,parse_dates=['week']); d=d.sort_values(['week','state']).reset_index(drop=True)
    if d.duplicated(['state','week']).any(): raise ValueError('Duplicate state-week records')
    parts={s:d[d.split==s].copy().reset_index(drop=True) for s in ['train','val','test']}
    if any(len(x)<10 or x.target.nunique()<2 for x in parts.values()): raise ValueError('Need >=10 rows and both target classes in each explicit train/val/test split')
    if not parts['train'].week.max()<parts['val'].week.min()<parts['test'].week.min(): raise ValueError('Splits must be chronological')
    if parts['val'].week.max()>=parts['test'].week.min(): raise ValueError('Overlapping validation/test dates')
    out=Path(out); out.mkdir(parents=True,exist_ok=True); results={}; errors=[]
    variants={'state_only':[],'aggregate':NUMERIC_FEATURES}
    if set(TEXT_FEATURES)<=set(d): variants.update(text_only=TEXT_FEATURES,combined=NUMERIC_FEATURES+TEXT_FEATURES)
    for name,cols in variants.items():
        pre=ColumnTransformer([('num',StandardScaler(),cols),('state',OneHotEncoder(handle_unknown='ignore'),['state'])])
        m=make_pipeline(pre,LogisticRegression(C=1,max_iter=2000,random_state=42))
        m.fit(parts['train'],parts['train'].target)
        results[name]={}
        for split,x in parts.items():
            p=m.predict_proba(x)[:,list(m.classes_).index(1)]; results[name][split]=metrics(x.target,p)
            if split=='test':
                results[name]['test']['f1_week_block_95_interval']=interval(x,p)
                z=x[['state','week','target']].copy(); z['probability']=p; z['model']=name; z['wrong']=(p>=.5)!=x.target; errors.append(z)
                results[name]['test']['quiet_previous_week']=metrics(x.loc[x.acled_1w==0,'target'],p[x.acled_1w.to_numpy()==0]) if (x.acled_1w==0).any() else None
    for name,fn in {'always_positive':lambda x:np.ones(len(x)), 'last_week':lambda x:(x.acled_1w>0).astype(float).to_numpy()}.items():
        results[name]={s:metrics(x.target,fn(x)) for s,x in parts.items()}
        results[name]['test']['f1_week_block_95_interval']=interval(parts['test'],fn(parts['test']))
    predictions=pd.concat(errors); predictions.to_csv(out/'predictions.csv',index=False)
    predictions[predictions.wrong].to_csv(out/'failure_examples.csv',index=False)
    result={'dataset_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'dataset':str(path),'seed':42,'threshold':.5,'threshold_policy':'fixed in advance; not optimized on test','model_version':'research-lr-v1','python':platform.python_version(),'sklearn':sklearn.__version__,'split_ranges':{s:{'min':str(x.week.min()),'max':str(x.week.max()),'rows':len(x)} for s,x in parts.items()},'models':results,'limitations':['Historical event dates do not prove information was available in real time','Week bootstrap intervals are conditional on this single dataset and fixed models','Text variants require publication-dated reports; no text benefit is claimed when variants are absent']}
    (out/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps({k:v['test']['f1'] for k,v in results.items()},indent=2))
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--data',default='data/processed/forecasting_dataset.csv'); a.add_argument('--out',default='reports/research'); args=a.parse_args(); run(args.data,args.out)
