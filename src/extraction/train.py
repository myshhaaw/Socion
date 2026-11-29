"""Train versioned relevance classifiers on explicit splits; synthetic results stay marked."""
import argparse, hashlib, json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,accuracy_score

def main():
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--out',default='artifacts/extraction'); args=p.parse_args()
    d=pd.read_csv(args.csv); label='label_event_mention' if 'label_event_mention' in d else 'is_unrest_event'
    y=d[label].map({0:'not_event_report',1:'event_report'}) if label=='is_unrest_event' else d[label]
    if 'split' not in d: raise ValueError('Explicit train/val/test split required')
    if 'event_id' in d:
        if d.dropna(subset=['event_id']).groupby('event_id').split.nunique().gt(1).any(): raise ValueError('Event leakage across splits')
    if d.groupby('text').split.nunique().gt(1).any(): raise ValueError('Duplicate text crosses splits')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); reports={}
    for variant,analyzer,grams in [('word_lr','word',(1,2)),('character_lr','char_wb',(3,5))]:
        m=make_pipeline(TfidfVectorizer(analyzer=analyzer,ngram_range=grams,min_df=2),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=42))
        mask=d.split=='train'; m.fit(d.loc[mask,'text'],y[mask]); scores={}
        for split in ['train','val','test']:
            mask=d.split==split
            if not mask.any(): raise ValueError('Each split must be present')
            pred=m.predict(d.loc[mask,'text']); scores[split]={'accuracy':accuracy_score(y[mask],pred),'report':classification_report(y[mask],pred,output_dict=True,zero_division=0),'rows':int(mask.sum())}
        metadata={'version':variant+'-v1','dataset_sha256':hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),'dataset':args.csv,'seed':42,'threshold_policy':'abstain below 0.70; fixed demo policy, not calibrated','provenance':'source labels; not independently human verified','scores':scores}
        joblib.dump({'model':m,'metadata':metadata},out/(variant+'.joblib')); reports[variant]=metadata
    (out/'comparison.json').write_text(json.dumps(reports,indent=2)); print('Saved word and character classifiers and all split metrics')
if __name__=='__main__': main()
