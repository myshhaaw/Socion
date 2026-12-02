"""Offline generated argument benchmark. Generated labels are not human annotations."""
import argparse, json, random, hashlib, re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, AutoConfig
from src.research.synthetic_trigger_experiment import MODEL, TOKEN
from src.research.rams_transformer import bio_spans, score

ROLES=['actor','location','time','cause']
LABELS=['O']+[f'{p}-{r}' for r in ROLES for p in ('B','I')]
TEMPLATES=[
 [('actor',), ' protested in ', ('location',), ' on ', ('time',), ' over ', ('cause',), '.'],
 [('actor',), ' staged a rally in ', ('location',), ' on ', ('time',), ' over ', ('cause',), '.'],
 [('actor',), ' marched in ', ('location',), ' on ', ('time',), ' against ', ('cause',), '.'],
 [('actor',), ' held a protest in ', ('location',), ' on ', ('time',), ' over ', ('cause',), '.'],
 [('actor',), ' gathered in ', ('location',), ' on ', ('time',), ' to protest ', ('cause',), '.'],
 [('location',), ': ', ('actor',), ' protested on ', ('time',), ' over ', ('cause',), '.'],
 [('location',), ' saw ', ('actor',), ' protest on ', ('time',), ' over ', ('cause',), '.'],
 [('actor',), ' held a demonstration over ', ('cause',), ' in ', ('location',), ' on ', ('time',), '.'],
 [('actor',), ' protested over ', ('cause',), ' on ', ('time',), ' in ', ('location',), '.'],
 [('time',), ': ', ('actor',), ' protested over ', ('cause',), ' in ', ('location',), '.'],
 [('location',), ': On ', ('time',), ', ', ('actor',), ' protested against ', ('cause',), '.'],
 [('actor',), ' on ', ('time',), ' protested in ', ('location',), ' because of ', ('cause',), '.']]
VALUES={'actor':['students','farmers','factory workers','local residents','teachers','bus drivers','nurses','shopkeepers'], 'location':['Pune','Patna','Kolkata','Chennai','Mumbai','Delhi','Jaipur','Lucknow'], 'time':['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'], 'cause':['unpaid wages','rising prices','water shortages','job losses','higher fees','road closures']}

def generate(n=60,seed=91):
 rng=random.Random(seed); rows=[]
 for i,t in enumerate(TEMPLATES):
  for j in range(n):
   text=''; spans=[]
   for part in t:
    if isinstance(part,tuple):
     role=part[0]; value=rng.choice(VALUES[role]); start=len(text); text+=value; spans.append({'role':role,'start':start,'end':len(text),'text':value})
    else:text+=part
   rows.append({'id':f'g{i:02d}-{j:03d}','template':i,'split':'train' if i<8 else 'validation' if i<10 else 'test','text':text,'spans':spans})
 return rows

def convert(row):
 tokens=list(TOKEN.finditer(row['text'])); labels=['O']*len(tokens)
 for span in row['spans']:
  idx=[i for i,m in enumerate(tokens) if m.start()>=span['start'] and m.end()<=span['end']]
  if not idx or tokens[idx[0]].start()!=span['start'] or tokens[idx[-1]].end()!=span['end'] or any(labels[i]!='O' for i in idx): raise ValueError('Invalid or overlapping annotation')
  for n,i in enumerate(idx):labels[i]=('B-' if n==0 else 'I-')+span['role']
 return {'id':row['id'],'words':[m.group() for m in tokens],'labels':labels}

class Encoded(Dataset):
 def __init__(self,rows,tok,maxlen=96):
  self.items=[]
  for row in rows:
   e=tok(row['words'],is_split_into_words=True,truncation=True,max_length=maxlen,padding='max_length'); mapping=e.word_ids()
   if len({x for x in mapping if x is not None})!=len(row['words']):raise ValueError('Input exceeds token limit')
   prev=None; y=[]
   for w in mapping:
    y.append(LABELS.index(row['labels'][w]) if w is not None and w!=prev else -100)
    if w is not None:prev=w
   self.items.append((torch.tensor(e['input_ids']),torch.tensor(e['attention_mask']),torch.tensor(y)))
 def __len__(self):return len(self.items)
 def __getitem__(self,i):return self.items[i]

class ArgumentModel(nn.Module):
 def __init__(self,config_path=None):
  super().__init__(); self.encoder=AutoModel.from_config(AutoConfig.from_pretrained(config_path,local_files_only=True)) if config_path else AutoModel.from_pretrained(MODEL,local_files_only=True); self.head=nn.Linear(self.encoder.config.hidden_size,len(LABELS))
 def forward(self,ids,mask):return self.head(self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state)

def predictions(model,data):
 gold=[]; pred=[]; model.eval()
 with torch.no_grad():
  for x,m,y in DataLoader(data,batch_size=16):
   z=model(x,m).argmax(-1)
   for a,b in zip(y,z):
    valid=a!=-100; gold.append([LABELS[i] for i in a[valid].tolist()]); pred.append([LABELS[i] for i in b[valid].tolist()])
 return gold,pred

def metrics(g,p):
 result={'overall':score(g,p)}
 for role in ROLES:
  f=lambda rows:[[v if v.endswith('-'+role) else 'O' for v in row] for row in rows]
  result[role]=score(f(g),f(p))
 return result

def run(args):
 random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(2)
 out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rows=generate(args.per_template,args.seed)
 path=out/'generated_arguments.jsonl'; path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
 tok=AutoTokenizer.from_pretrained(MODEL,use_fast=True,local_files_only=True)
 groups={s:[convert(r) for r in rows if r['split']==s] for s in ('train','validation','test')}; data={k:Encoded(v,tok) for k,v in groups.items()}
 model=ArgumentModel(); opt=torch.optim.AdamW(model.parameters(),lr=5e-5); best=-1; state=None; history=[]
 for epoch in range(args.epochs):
  model.train(); losses=[]
  for x,m,y in DataLoader(data['train'],batch_size=16,shuffle=True):
   opt.zero_grad(); z=model(x,m); loss=nn.functional.cross_entropy(z.reshape(-1,len(LABELS)),y.reshape(-1),ignore_index=-100); loss.backward(); opt.step(); losses.append(loss.item())
  g,p=predictions(model,data['validation']); val=metrics(g,p); history.append({'epoch':epoch+1,'loss':sum(losses)/len(losses),'validation':val}); print('epoch',epoch+1,'loss',history[-1]['loss'],'val f1',val['overall']['f1'],flush=True)
  if val['overall']['f1']>best:best=val['overall']['f1']; state={k:v.detach().clone() for k,v in model.state_dict().items()}; best_epoch=epoch+1
 model.load_state_dict(state); g,p=predictions(model,data['test']); result={'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'synthetic_only':True,'annotation':'Explicit generator-produced offsets; not human-reviewed. One event per sentence; no trigger conditioning.','splits':{k:len(v) for k,v in groups.items()},'template_ids':{'train':list(range(8)),'validation':[8,9],'test':[10,11]},'seed':args.seed,'epochs':args.epochs,'best_epoch':best_epoch,'history':history,'test':metrics(g,p),'limitations':'Shared vocabulary and simple templates; no negative sentences; no real-world validity. Organizer, target, scale and escalation not annotated.'}
 torch.save({'state_dict':state,'model':MODEL,'labels':LABELS,'synthetic_only':True,'max_length':96},out/'argument_model.pt'); (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result['test'],indent=2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--out',default='reports/synthetic_arguments'); p.add_argument('--seed',type=int,default=91); p.add_argument('--per-template',type=int,default=60); p.add_argument('--epochs',type=int,default=5); run(p.parse_args())
