"""Offline inference for synthetic trigger checkpoints; outputs source offsets."""
from functools import lru_cache
from pathlib import Path
import re
import torch
from transformers import AutoTokenizer
from src.research.synthetic_trigger_experiment import MODEL,TOKEN,Tagger
from src.research.rams_transformer import bio_spans

ASSETS=Path(__file__).resolve().parents[2]/'models'/'bert_tiny_inference'
def asset_source():
 return str(ASSETS) if (ASSETS/'config.json').exists() and (ASSETS/'vocab.txt').exists() else MODEL

@lru_cache(maxsize=2)
def load(checkpoint_path):
    checkpoint=torch.load(Path(checkpoint_path),map_location='cpu',weights_only=True)
    if not checkpoint.get('synthetic_only') or checkpoint['model']!=MODEL: raise ValueError('Unsupported checkpoint')
    tokenizer=AutoTokenizer.from_pretrained(asset_source(),local_files_only=True,use_fast=True)
    model=Tagger(local_files_only=True,config_path=asset_source()); model.load_state_dict(checkpoint['state_dict']); model.eval()
    return tokenizer,model,checkpoint

def extract_triggers(text,checkpoint_path):
    tokenizer,model,meta=load(str(checkpoint_path)); matches=list(TOKEN.finditer(text)); words=[m.group() for m in matches]
    if not words: return {'spans':[],'model':meta['model'],'synthetic_only':True}
    e=tokenizer(words,is_split_into_words=True,truncation=True,max_length=meta['max_length'],return_tensors='pt'); mapping=e.word_ids()
    if len({i for i in mapping if i is not None})!=len(words): raise ValueError('Input exceeds model token limit')
    with torch.no_grad(): predicted=model(e['input_ids'],e['attention_mask']).argmax(-1)[0].tolist()
    labels=[]; prev=None; vocab=meta['labels']
    for w,label in zip(mapping,predicted):
        if w is not None and w!=prev: labels.append(vocab[label])
        if w is not None: prev=w
    spans=[]
    for _,start,end in sorted(bio_spans(labels),key=lambda x:x[1]):
        a,b=matches[start].start(),matches[end].end(); spans.append({'role':'trigger','start':a,'end':b,'text':text[a:b]})
    return {'spans':spans,'model':meta['model'],'seed':meta['seed'],'best_epoch':meta['best_epoch'],'synthetic_only':True}
