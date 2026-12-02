"""Synthetic argument model inference with original character offsets."""
from functools import lru_cache
from pathlib import Path
import torch
from transformers import AutoTokenizer
from src.research.synthetic_trigger_experiment import MODEL,TOKEN
from src.research.synthetic_arguments import ArgumentModel,LABELS
from src.research.rams_transformer import bio_spans

ASSETS=Path(__file__).resolve().parents[2]/'models'/'bert_tiny_inference'
def asset_source():
 return str(ASSETS) if (ASSETS/'config.json').exists() and (ASSETS/'vocab.txt').exists() else MODEL

@lru_cache(maxsize=2)
def load(path):
 meta=torch.load(Path(path),map_location='cpu',weights_only=True)
 if not meta.get('synthetic_only') or meta['model']!=MODEL or meta['labels']!=LABELS: raise ValueError('Unsupported argument checkpoint')
 tokenizer=AutoTokenizer.from_pretrained(asset_source(),use_fast=True,local_files_only=True); model=ArgumentModel(config_path=asset_source()); model.load_state_dict(meta['state_dict']); model.eval()
 return tokenizer,model,meta

def extract_arguments(text,path):
 tok,model,meta=load(str(path)); matches=list(TOKEN.finditer(text)); words=[m.group() for m in matches]
 if not words:return {'spans':[],'synthetic_only':True,'model':MODEL,'span_status':'unvalidated_candidate','event_linking':'unsupported'}
 e=tok(words,is_split_into_words=True,truncation=True,max_length=meta['max_length'],return_tensors='pt'); mapping=e.word_ids()
 if len({i for i in mapping if i is not None})!=len(words):raise ValueError('Input exceeds argument model token limit')
 with torch.no_grad():pred=model(e['input_ids'],e['attention_mask']).argmax(-1)[0].tolist()
 labels=[]; prev=None
 for w,v in zip(mapping,pred):
  if w is not None and w!=prev:labels.append(LABELS[v])
  if w is not None:prev=w
 spans=[]
 for role,a,b in sorted(bio_spans(labels),key=lambda s:s[1]):
  start,end=matches[a].start(),matches[b].end(); spans.append({'role':role,'start':start,'end':end,'text':text[start:end]})
 return {'spans':spans,'synthetic_only':True,'model':MODEL,'span_status':'unvalidated_candidate','event_linking':'unsupported'}
