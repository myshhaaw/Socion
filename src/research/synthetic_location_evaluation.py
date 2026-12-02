"""Evaluate exact state-string extraction against synthetic generator metadata.

This is an automatically derived, weak diagnostic; it is not human gold.
"""
import argparse, hashlib, json, re
from pathlib import Path
import pandas as pd
from src.extraction.service import extract

def evaluate(path):
    d=pd.read_csv(path); d=d[d.split.isin(['train','val']) & d.is_unrest_event.eq(1)]
    tp=fp=fn=ambiguous=0; examples=[]
    for row in d.itertuples():
        matches=list(re.finditer(r'(?<!\w)'+re.escape(str(row.state))+r'(?!\w)',str(row.text),re.I))
        if len(matches)!=1:
            ambiguous+=1; continue
        gold=matches[0].span(); pred=[(x['start'],x['end']) for x in extract(row.text)['spans'] if x['role']=='location']
        hits=int(gold in pred); tp+=hits; fp+=len(pred)-hits; fn+=1-hits
        if not hits and len(examples)<10: examples.append({'article_id':row.article_id,'reason':'state span not recovered exactly'})
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    return {'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'scope':'Synthetic training/validation positives only; generator state strings matched literally to text; no human gold',
            'eligible':len(d)-ambiguous,'excluded_multiple_or_missing':ambiguous,'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'failure_ids':examples}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/raw/synthetic_civil_unrest_news.csv'); p.add_argument('--out',default='reports/synthetic_multiseed/location_weak.json'); a=p.parse_args()
    r=evaluate(a.data); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(r,indent=2)); print(json.dumps(r,indent=2))
