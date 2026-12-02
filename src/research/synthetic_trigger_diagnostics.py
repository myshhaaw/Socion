"""Train/validation-only, template-and-event-grouped synthetic trigger study."""
import argparse, hashlib, json, random
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer
from src.research.synthetic_trigger_experiment import MODEL, Encoded, Tagger, convert, predict, skeleton, token_features
from src.research.rams_transformer import score

def grouped_split(frame,seed):
    d=frame.reset_index(drop=True).copy(); parent=list(range(len(d))); seen={}
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def join(i,j): parent[find(i)]=find(j)
    for i,r in d.iterrows():
        keys=[('template',skeleton(r))]
        if pd.notna(r.event_id): keys.append(('event',str(r.event_id)))
        for k in keys:
            if k in seen: join(i,seen[k])
            else: seen[k]=i
    groups=[find(i) for i in range(len(d))]
    train,val=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(d,groups=groups))
    return d.iloc[train].copy(),d.iloc[val].copy(),len(set(groups))

def run(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(2)
    source=pd.read_csv(a.data); d=source[source.split.isin(['train','val'])].copy()
    train,val,n_groups=grouped_split(d,a.seed)
    t=[convert(r) for r in train.itertuples()]; v=[convert(r) for r in val.itertuples()]
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,use_fast=True)
    tr=Encoded(t,tokenizer,192); va=Encoded(v,tokenizer,192)
    counts=Counter(l for r in t for l in r['labels']); weight=torch.tensor([1.,min(20,counts['O']/counts['B-TRIGGER']),min(20,counts['O']/max(1,counts['I-TRIGGER']))])
    features=[x for r in t for x in token_features(r['words'])]; labels=[x for r in t for x in r['labels']]
    vector=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2)); lr=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=a.seed); lr.fit(vector.fit_transform(features),labels)
    gold=[r['labels'] for r in v]; base=[lr.predict(vector.transform(token_features(r['words']))).tolist() for r in v]
    models={}; alignment={'rows_checked':len(tr)+len(va),'lost_words':0,'evaluation_tokens':sum(len(r['words']) for r in v)}
    for rate in a.learning_rates:
        torch.manual_seed(a.seed); model=Tagger(local_files_only=True); opt=torch.optim.AdamW(model.parameters(),lr=rate); loader=DataLoader(tr,batch_size=8,shuffle=True); history=[]; best=-1; best_state=None
        for epoch in range(a.epochs):
            model.train(); losses=[]
            for ids,att,y in loader:
                opt.zero_grad(); logits=model(ids,att); loss=nn.functional.cross_entropy(logits.reshape(-1,3),y.reshape(-1),weight=weight,ignore_index=-100); loss.backward(); opt.step(); losses.append(loss.item())
            vg,vp=predict(model,va,8); tg,tp=predict(model,tr,8)
            history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'train':score(tg,tp),'validation':score(vg,vp)})
            if history[-1]['validation']['f1']>best:
                best=history[-1]['validation']['f1']; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print('lr',rate,'epoch',epoch+1,'train',history[-1]['train']['f1'],'val',history[-1]['validation']['f1'],flush=True)
        models[str(rate)]=history
        checkpoint_dir=Path(a.out); checkpoint_dir.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':best_state,'model':MODEL,'seed':a.seed,'learning_rate':rate,'best_epoch':max(history,key=lambda h:h['validation']['f1'])['epoch'],'max_length':192,'labels':['O','B-TRIGGER','I-TRIGGER'],'synthetic_only':True},checkpoint_dir/f'model_seed{a.seed}_lr{rate}.pt')
    tr_patterns=set(train.apply(skeleton,axis=1)); val_patterns=set(val.apply(skeleton,axis=1)); tr_ids=set(train.event_id.dropna()); val_ids=set(val.event_id.dropna())
    report={'dataset_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'uses_original_test':False,'seed':a.seed,'model':MODEL,'train_rows':len(train),'validation_rows':len(val),'groups':n_groups,'event_overlap':len(tr_ids&val_ids),'skeleton_overlap':len(tr_patterns&val_patterns),'token_counts':dict(counts),'class_weights':weight.tolist(),'alignment':alignment,'tfidf_validation':score(gold,base),'transformers':models,'split_method':'connected components join same generator event_id or exact masked skeleton; GroupShuffleSplit 80/20; approximate template detection','warning':'Synthetic labels and templates; no real-world inference. Grouping uses generator metadata and detects only exact masked skeletons.'}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); (out/'metrics.json').write_text(json.dumps(report,indent=2)); (out/'split_manifest.json').write_text(json.dumps({'train':train.article_id.tolist(),'validation':val.article_id.tolist()},indent=2)); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/raw/synthetic_civil_unrest_news.csv'); p.add_argument('--out',default='reports/synthetic_diagnostics'); p.add_argument('--epochs',type=int,default=6); p.add_argument('--learning-rates',type=float,nargs='+',default=[5e-5,2e-5]); p.add_argument('--seed',type=int,default=42); run(p.parse_args())
