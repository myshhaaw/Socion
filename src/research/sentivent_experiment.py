"""Retrospective SENTiVENT sentence benchmark; independently extracts triggers/argument tokens.

Scores binary token-level span membership, not typed or event-linked argument extraction.
"""
import argparse, json, random, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel

MODEL='prajjwal1/bert-tiny'

def labels(row):
    n=len(row['tokens']); result=np.zeros((n,2),dtype=np.float32)
    for event in row['event_mentions']:
        for i in range(event['trigger']['start'],event['trigger']['end']): result[i,0]=1
        for arg in event['arguments']:
            for i in range(arg['start'],arg['end']): result[i,1]=1
    return result

class Samples(Dataset):
    def __init__(self,rows,tokenizer,max_length):
        self.items=[]
        for row in rows:
            tok=tokenizer(row['tokens'],is_split_into_words=True,truncation=True,max_length=max_length,padding='max_length')
            mapping=tok.word_ids(); expected=len(row['tokens']); seen={x for x in mapping if x is not None}
            if len(seen)!=expected: raise ValueError(f"Truncated sentence {row['id']} ({len(seen)}/{expected} words)")
            gold=labels(row); target=np.zeros((max_length,2),dtype=np.float32); mask=np.zeros(max_length,dtype=np.float32); previous=None
            for j,i in enumerate(mapping):
                if i is not None and i!=previous: target[j]=gold[i]; mask[j]=1
                if i is not None: previous=i
            self.items.append((torch.tensor(tok['input_ids']),torch.tensor(tok['attention_mask']),torch.tensor(target),torch.tensor(mask)))
    def __len__(self): return len(self.items)
    def __getitem__(self,i): return self.items[i]

class EventModel(nn.Module):
    def __init__(self):
        super().__init__(); self.encoder=AutoModel.from_pretrained(MODEL); self.head=nn.Linear(self.encoder.config.hidden_size,2)
    def forward(self,ids,mask): return self.head(self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state)

def run(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    d=load_dataset('GillesJacobs/sentivent','ere_textee_sentence_e2e',revision=a.revision)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True)
    rows=d['train'].shuffle(seed=a.seed).select(range(min(a.train_limit,len(d['train'])))) if a.train_limit else d['train']
    train=Samples(rows,tokenizer,a.max_length); test=Samples(d['test'],tokenizer,a.max_length)
    model=EventModel(); optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr); loader=DataLoader(train,batch_size=a.batch_size,shuffle=True)
    positive=sum((target*mask.unsqueeze(-1)).sum(dim=0) for _,_,target,mask in train)
    total=sum(mask.sum() for _,_,_,mask in train)
    if (positive==0).any(): raise ValueError('Training split has no positive trigger or argument tokens')
    pos_weight=((total-positive)/positive).clamp(max=20) if a.weighted else torch.ones(2)
    for epoch in range(a.epochs):
        model.train(); running=0
        for ids,att,target,mask in loader:
            optimizer.zero_grad(); logits=model(ids,att); loss=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none',pos_weight=pos_weight); loss=(loss*mask.unsqueeze(-1)).sum()/(mask.sum()*2); loss.backward(); optimizer.step(); running+=loss.item()
        print('epoch',epoch+1,'mean_loss',running/len(loader),flush=True)
    tp=np.zeros(2); fp=np.zeros(2); fn=np.zeros(2); model.eval()
    with torch.no_grad():
        for ids,att,target,mask in DataLoader(test,batch_size=a.batch_size):
            pred=(torch.sigmoid(model(ids,att))>=.5); gold=target.bool(); valid=mask.bool().unsqueeze(-1)
            tp+=((pred&gold)&valid).sum(dim=(0,1)).numpy(); fp+=((pred&~gold)&valid).sum(dim=(0,1)).numpy(); fn+=((~pred&gold)&valid).sum(dim=(0,1)).numpy()
    metrics={}
    for i,name in enumerate(('trigger','argument')):
        p=tp[i]/(tp[i]+fp[i]) if tp[i]+fp[i] else 0; r=tp[i]/(tp[i]+fn[i]) if tp[i]+fn[i] else 0
        metrics[name]={'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'tp':int(tp[i]),'fp':int(fp[i]),'fn':int(fn[i])}
    manifest={'dataset':'GillesJacobs/sentivent','revision':a.revision,'config':'ere_textee_sentence_e2e','train_rows':len(train),'test_rows':len(test),'seed':a.seed,'epochs':a.epochs,'model':MODEL,'positive_class_weights':pos_weight.tolist(),'threshold':0.5,'metric':'binary token membership; overlapping spans collapse to token union; not exact span, typed or linked','limitations':'financial news 2016-2017, not social media; sentence-only; no leakage-safe domain transfer claim','scores':metrics}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); (out/'metrics.json').write_text(json.dumps(manifest,indent=2)); torch.save(model.state_dict(),out/'model.pt'); print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--revision',default='main'); p.add_argument('--train-limit',type=int,default=0); p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--max-length',type=int,default=256); p.add_argument('--lr',type=float,default=5e-5); p.add_argument('--threads',type=int,default=2); p.add_argument('--seed',type=int,default=42); p.add_argument('--weighted',action='store_true'); p.add_argument('--out',default='artifacts/sentivent'); run(p.parse_args())
