"""Controlled synthetic trigger extraction benchmark; exact word-span metrics.

Labels are generator-produced trigger phrases, not human-verified ground truth.
"""
import argparse, hashlib, json, random, re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel,AutoTokenizer,AutoConfig
from src.research.rams_transformer import bio_spans,score

MODEL='prajjwal1/bert-tiny'
TOKEN=re.compile(r'\w+|[^\w\s]',re.UNICODE)

def convert(row):
    text=str(row.text); tokens=list(TOKEN.finditer(text)); words=[m.group() for m in tokens]; labels=['O']*len(tokens)
    if int(row.is_unrest_event)==1:
        phrase=str(row.trigger_phrase); matches=list(re.finditer(re.escape(phrase),text,re.I))
        if len(matches)!=1: raise ValueError(f'Ambiguous/missing trigger for {row.article_id}: {len(matches)} matches')
        a,b=matches[0].span(); indices=[i for i,m in enumerate(tokens) if m.start()>=a and m.end()<=b]
        if not indices or tokens[indices[0]].start()!=a or tokens[indices[-1]].end()!=b: raise ValueError(f'Trigger token boundary mismatch {row.article_id}')
        for j,i in enumerate(indices): labels[i]='B-TRIGGER' if j==0 else 'I-TRIGGER'
    return {'id':row.article_id,'words':words,'labels':labels,'split':row.split}

def skeleton(row):
    text=str(row.text).casefold()
    for value in (row.state,row.country,row.cause,row.trigger_phrase):
        if pd.notna(value) and str(value).strip() and str(value).lower() not in ('not stated','none'):
            text=text.replace(str(value).casefold(),' SLOT ')
    text=re.sub(r'\d[\d,]*',' NUM ',text); text=re.sub(r'#[\w]+',' HASHTAG ',text)
    return ' '.join(re.findall(r'\w+',text))

def leakage(d):
    ids={s:set(d.loc[d.split==s,'event_id'].dropna()) for s in ('train','val','test')}; templates={s:set(d.loc[d.split==s].apply(skeleton,axis=1)) for s in ids}
    train_templates=templates['train']; test=d[d.split=='test']
    return {'exact_duplicate_texts':int(d.text.duplicated().sum()),'train_test_exact_overlap':len(set(d[d.split=='train'].text)&set(test.text)),
            'train_test_event_id_overlap':len(ids['train']&ids['test']),'val_test_event_id_overlap':len(ids['val']&ids['test']),
            'test_rows_with_train_skeleton':int(test.apply(skeleton,axis=1).isin(train_templates).sum()),
            'train_test_unique_skeleton_overlap':len(train_templates&templates['test']),
            'skeleton_method':'lowercase; replace provided state, country, cause, trigger, numbers and hashtags; exact match only; not a complete near-duplicate detector'}

def token_features(words):
    return [' '.join(['w_'+w.casefold(),'p_'+(words[i-1].casefold() if i else 'START'),'n_'+(words[i+1].casefold() if i+1<len(words) else 'END')]) for i,w in enumerate(words)]

class Encoded(Dataset):
    def __init__(self,rows,tokenizer,maxlen):
        self.items=[]
        for r in rows:
            e=tokenizer(r['words'],is_split_into_words=True,truncation=True,max_length=maxlen,padding='max_length'); mapping=e.word_ids(); seen={w for w in mapping if w is not None}
            if len(seen)!=len(r['words']): raise ValueError('Tokenization/truncation lost words in '+r['id'])
            lab=[]; prev=None
            for w in mapping:
                lab.append({'O':0,'B-TRIGGER':1,'I-TRIGGER':2}[r['labels'][w]] if w is not None and w!=prev else -100)
                if w is not None: prev=w
            self.items.append((torch.tensor(e['input_ids']),torch.tensor(e['attention_mask']),torch.tensor(lab)))
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return self.items[i]

class Tagger(nn.Module):
    def __init__(self,local_files_only=False,config_path=None):super().__init__(); self.encoder=AutoModel.from_config(AutoConfig.from_pretrained(config_path,local_files_only=True)) if config_path else AutoModel.from_pretrained(MODEL,local_files_only=local_files_only); self.head=nn.Linear(self.encoder.config.hidden_size,3)
    def forward(self,ids,attention):return self.head(self.encoder(input_ids=ids,attention_mask=attention).last_hidden_state)

def predict(model,dataset,batch):
    vocab=['O','B-TRIGGER','I-TRIGGER']; gold=[]; pred=[]; model.eval()
    with torch.no_grad():
        for ids,att,y in DataLoader(dataset,batch_size=batch):
            p=model(ids,att).argmax(-1)
            for yy,pp in zip(y,p):
                mask=yy!=-100; gold.append([vocab[i] for i in yy[mask].tolist()]); pred.append([vocab[i] for i in pp[mask].tolist()])
    return gold,pred

def run(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    d=pd.read_csv(a.data); checks=leakage(d); rows=[convert(r) for r in d.itertuples()]; groups={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
    if checks['train_test_exact_overlap'] or checks['train_test_event_id_overlap'] or checks['val_test_event_id_overlap']: raise ValueError('Cross-split duplicate or event leakage')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True); sets={k:Encoded(v,tokenizer,a.max_length) for k,v in groups.items()}
    model=Tagger(); counts=Counter(l for r in groups['train'] for l in r['labels']); weights=torch.tensor([1.,min(20,counts['O']/counts['B-TRIGGER']),min(20,counts['O']/max(1,counts['I-TRIGGER']))]); opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    loader=DataLoader(sets['train'],batch_size=a.batch,shuffle=True); best=-1.; checkpoint=None
    for epoch in range(a.epochs):
        model.train(); losses=[]
        for ids,att,y in loader:
            opt.zero_grad(); logits=model(ids,att); loss=nn.functional.cross_entropy(logits.reshape(-1,3),y.reshape(-1),weight=weights,ignore_index=-100); loss.backward(); opt.step(); losses.append(loss.item())
        gold,pred=predict(model,sets['val'],a.batch); metric=score(gold,pred); print('epoch',epoch+1,'loss',sum(losses)/len(losses),'val_span_f1',metric['f1'],flush=True)
        if metric['f1']>best: best=metric['f1']; checkpoint={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(checkpoint); gold,pred=predict(model,sets['test'],a.batch); result={'transformer':score(gold,pred)}
    examples=[f for r in groups['train'] for f in token_features(r['words'])]; y=[l for r in groups['train'] for l in r['labels']]
    vec=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2)); lr=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=a.seed); lr.fit(vec.fit_transform(examples),y)
    tfpred=[lr.predict(vec.transform(token_features(r['words']))).tolist() for r in groups['test']]; result['tfidf_lr']=score(gold,tfpred)
    freq=Counter()
    for r in groups['train']:
        for w,label in zip(r['words'],r['labels']):
            if label!='O':freq[(w.casefold(),label)]+=1
    lookup={}
    for (w,label),count in freq.items():
        if w not in lookup or count>lookup[w][0]:lookup[w]=(count,label)
    rule=[[lookup.get(w.casefold(),(0,'O'))[1] for w in r['words']] for r in groups['test']]; result['training_token_lookup']=score(gold,rule)
    train_skeletons=set(d.loc[d.split=='train'].apply(skeleton,axis=1))
    test_frame=d[d.split=='test']; independent=[i for i,(_,r) in enumerate(test_frame.iterrows()) if skeleton(r) not in train_skeletons]
    def subset_score(p):return score([gold[i] for i in independent],[p[i] for i in independent])
    separate={'rows':len(independent),'selection':'Exact normalized skeleton absent from train; approximate only, not full near-duplicate or template independence',
              'transformer':subset_score(pred),'tfidf_lr':subset_score(tfpred),'training_token_lookup':subset_score(rule)}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),out/'transformer.pt')
    report={'dataset_sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'model':MODEL,'split_sizes':{s:len(x) for s,x in groups.items()},'labels':'generator-provided trigger phrases; no human gold','metric':'exact token-level trigger span micro precision/recall/F1','seed':a.seed,'epochs':a.epochs,'best_validation_f1':best,'training_class_weights':weights.tolist(),'leakage':checks,'test':result,'test_without_matching_train_skeleton':separate,'limitations':'Synthetic generated examples only; event and exact-text separation do not establish template independence or real-world generalization.'}
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/raw/synthetic_civil_unrest_news.csv'); p.add_argument('--out',default='artifacts/synthetic_trigger'); p.add_argument('--epochs',type=int,default=3); p.add_argument('--batch',type=int,default=8); p.add_argument('--max-length',type=int,default=192); p.add_argument('--lr',type=float,default=5e-5); p.add_argument('--threads',type=int,default=2); p.add_argument('--seed',type=int,default=42); run(p.parse_args())
