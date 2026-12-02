"""RAMS token-label baseline: predicted triggers and gold-trigger-conditioned arguments.

Run with train/dev/test JSONL files from RAMS 1.0. Argument metrics are conditional
on the supplied gold trigger; they are not end-to-end event-link scores.
"""
import argparse, hashlib, json, random
from pathlib import Path
from collections import Counter


def load_rams(path):
    rows=[]
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        r=json.loads(line); tokens=[t for s in r['sentences'] for t in s]
        triggers=r.get('evt_triggers',[]); links=r.get('gold_evt_links',[])
        if len(triggers)!=1: raise ValueError('Expected one annotated event per RAMS example')
        ts,te=triggers[0][:2]
        if not 0<=ts<=te<len(tokens): raise ValueError('Invalid trigger span')
        labels=['O']*len(tokens); trigger=['O']*len(tokens)
        for i in range(ts,te+1): trigger[i]='B-TRIGGER' if i==ts else 'I-TRIGGER'
        for link in links:
            event,arg,role=link[:3]; a,b=arg[:2]
            if list(event[:2])!=[ts,te] or not 0<=a<=b<len(tokens): raise ValueError('Invalid event-argument link')
            role=str(role)
            if any(labels[i]!='O' for i in range(a,b+1)): raise ValueError('Overlapping argument spans need explicit handling')
            for i in range(a,b+1): labels[i]=('B-' if i==a else 'I-')+role
        rows.append({'id':r['doc_key'],'tokens':tokens,'trigger':trigger,'argument':labels,'trigger_bounds':[ts,te]})
    if not rows: raise ValueError(f'Empty benchmark: {path}')
    return rows


def bio_spans(labels):
    spans=[]; start=None; role=None
    for i,label in enumerate(list(labels)+['O']):
        prefix,_,current=label.partition('-')
        if start is not None and (prefix!='I' or current!=role): spans.append((role,start,i-1)); start=None
        if prefix=='B' or (prefix=='I' and start is None): start=i; role=current
    return set(spans)


def score(gold,pred):
    tp=fp=fn=0
    for g,p in zip(gold,pred):
        gs,ps=bio_spans(g),bio_spans(p); tp+=len(gs&ps); fp+=len(ps-gs); fn+=len(gs-ps)
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.
    return {'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,'tp':tp,'fp':fp,'fn':fn}


def run(args):
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments, DataCollatorForTokenClassification
    from datasets import Dataset
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    files={'train':args.train,'validation':args.dev,'test':args.test}
    data={s:load_rams(p) for s,p in files.items()}
    ids={s:{r['id'] for r in x} for s,x in data.items()}
    if any(ids[a]&ids[b] for a,b in [('train','validation'),('train','test'),('validation','test')]): raise ValueError('Benchmark document IDs overlap across splits')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); results={}
    tokenizer=AutoTokenizer.from_pretrained(args.model,use_fast=True)
    for task in ['trigger','argument']:
        vocab=sorted({label for r in data['train'] for label in r[task]}); vocab=['O']+[v for v in vocab if v!='O']; ids_by_label={v:i for i,v in enumerate(vocab)}
        for split in ('validation','test'):
            unseen={l for r in data[split] for l in r[task]}-set(vocab)
            if unseen: raise ValueError(f'Unseen {task} labels in {split}: {sorted(unseen)}; define a documented mapping')
        def encode(rows):
            converted=[]
            for r in rows:
                # Argument model receives gold trigger marker as context through token prefixes.
                words=list(r['tokens']); mapping=list(range(len(words)))
                if task=='argument':
                    a,b=r['trigger_bounds']; words=words[:a]+['[TRIGGER]']+words[a:b+1]+['[/TRIGGER]']+words[b+1:]; mapping=mapping[:a]+[None]+mapping[a:b+1]+[None]+mapping[b+1:]
                e=tokenizer(words,is_split_into_words=True,truncation=True,max_length=args.max_length)
                labels=[]; last=None
                for w in e.word_ids():
                    idx=mapping[w] if w is not None else None
                    labels.append(ids_by_label[r[task][idx]] if idx is not None and idx!=last else -100)
                    if idx is not None: last=idx
                # Truncation silently discards gold spans, so reject rather than inflate scores.
                kept={mapping[w] for w in e.word_ids() if w is not None and mapping[w] is not None}
                if any(i not in kept for i in range(len(r['tokens']))): raise ValueError(f"Truncated document {r['id']}; increase max length or implement windows")
                e['labels']=labels; converted.append(dict(e))
            return Dataset.from_list(converted)
        ds={s:encode(x) for s,x in data.items()}
        model=AutoModelForTokenClassification.from_pretrained(args.model,num_labels=len(vocab),id2label=dict(enumerate(vocab)),label2id=ids_by_label)
        cfg=TrainingArguments(output_dir=str(out/task),num_train_epochs=args.epochs,per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,learning_rate=args.learning_rate,seed=args.seed,report_to='none',save_strategy='no',eval_strategy='no',use_cpu=not torch.cuda.is_available())
        trainer=Trainer(model=model,args=cfg,train_dataset=ds['train'],data_collator=DataCollatorForTokenClassification(tokenizer))
        trainer.train(); trainer.save_model(str(out/task/'model')); tokenizer.save_pretrained(str(out/task/'model'))
        logits,targets,_=trainer.predict(ds['test']); guesses=logits.argmax(-1)
        gold=[]; pred=[]
        for y,p in zip(targets,guesses):
            mask=y!=-100; gold.append([vocab[i] for i in y[mask]]); pred.append([vocab[i] for i in p[mask]])
        results[task]=score(gold,pred)
    manifest={'model':args.model,'seed':args.seed,'epochs':args.epochs,'learning_rate':args.learning_rate,'files':{s:{'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest(),'rows':len(data[s])} for s,p in files.items()},'scope':'RAMS news; argument spans conditional on gold trigger; not a social-media or end-to-end score','metrics':results}
    (out/'metrics.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8'); print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train',required=True); p.add_argument('--dev',required=True); p.add_argument('--test',required=True); p.add_argument('--model',default='distilbert/distilbert-base-uncased'); p.add_argument('--out',default='artifacts/rams_transformer'); p.add_argument('--epochs',type=int,default=2); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--learning-rate',type=float,default=2e-5); p.add_argument('--max-length',type=int,default=512); p.add_argument('--seed',type=int,default=42); run(p.parse_args())
