"""Separate controlled fictional evaluation; compare lookup/LR and a grammar baseline."""
import argparse, hashlib, json, random, re
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from src.research import synthetic_relationships as base

# Synthetic values do not occur in the original generator value lists.
UNSEEN={'a':['Juno','Kato','Leni','Mako','Navo','Piri','Quin','Riko'], 'i':['kite','piano','flute','mug','card','rope','jar','drum'], 'p':['Yori','Zelu','Wari','Xava','Pelo','Duni','Gava','Bori'], 't':['folded','shipped','sketched','lifted']}
TOKEN=re.compile(r'\b\w+\b')
NOVEL_TEMPLATES=[
 ('novel_missing','test','{a1} carefully {t1} a {i1} without a location.',[]),
 ('novel_multiple','test','After {a1} {t1} the {i1}, {a2} {t2} the {i2}.',[]),
 ('novel_negative','test','The notebook says {t1} in bold.',[]),
 ('novel_ambiguous','test','{a1} {t1} the {i1} and {a2} {t2} the {i2}, helped by {u}.',['u']),
]

def datasets(seed=37,per_template=40):
 original=base.generate(per_template,seed)
 train=[r for r in original if r['split']=='train']; shared=[r for r in original if r['split']=='test']
 old,old_templates=base.VALUES,base.TEMPLATES
 try:
  base.VALUES=UNSEEN
  unseen=[r for r in base.generate(per_template,seed) if r['split']=='test']
  base.TEMPLATES=NOVEL_TEMPLATES
  novel=base.generate(per_template,seed+1)
 finally:base.VALUES=old; base.TEMPLATES=old_templates
 for label,group in [('train',train),('shared_test',shared),('unseen_test',unseen),('novel_test',novel)]:
  for row in group: row['evaluation_set']=label; row['id']=label+':'+row['id']
 train_values={s['text'].casefold() for r in train for s in r['spans']}
 test_values={s['text'].casefold() for r in unseen+novel for s in r['spans']}
 if train_values & test_values:raise ValueError('Training and test slot values overlap')
 if {r['template'] for r in train}&{r['template'] for r in unseen}:raise ValueError('Template overlap')
 return train,shared,unseen,novel

def train_baseline(train):
 voc=base.lexicon(train); features=[]; labels=[]
 for row in train:
  gold={tuple(r) for r in row['relations']}; unknown={tuple(r) for r in row['unknown']}
  for key,f in base.pairs(row,row['spans']):
   if key not in unknown:features.append(f); labels.append(int(key in gold))
 vectorizer=DictVectorizer(); model=LogisticRegression(random_state=37,max_iter=1000,class_weight='balanced').fit(vectorizer.fit_transform(features),labels)
 return voc,vectorizer,model

def baseline(row,assets):
 voc,vectorizer,model=assets; spans=base.extract(row['text'],voc); pairs=base.pairs(row,spans); positive=set()
 if pairs:
  predicted=model.predict(vectorizer.transform([f for _,f in pairs])); positive={key for (key,_),value in zip(pairs,predicted) if value}
 return spans,positive,set(),{key for key,_ in pairs}

def grammar(row):
 """Explicit constrained grammar, intended only for this synthetic template family."""
 text=row['text']; tokens=list(TOKEN.finditer(text)); spans=[]
 # A lexical dictionary mention is not an event. This is not a general negative detector.
 if re.search(r'\b(dictionary|word)\b',text,re.I):return [],set(),set(),set()
 for i,m in enumerate(tokens):
  word=m.group(); previous=tokens[i-1].group().lower() if i else ''; role=None
  if word.lower().endswith('ed'):role='trigger'
  elif previous in ('in','at'):role='place'
  elif previous in ('the','a'):role='item'
  elif word[0].isupper() and word.lower() not in ('in','at','the'):role='actor'
  if role:spans.append({'role':role,'start':m.start(),'end':m.end(),'text':word})
 triggers=[s for s in spans if s['role']=='trigger']; args=[s for s in spans if s['role']!='trigger']; links=set(); abstain=set(); candidates=set()
 # Segment at explicit event separators. Helper phrases are never attached automatically.
 bounds=[0]+[m.end() for m in re.finditer(r';|,\s*(?:and|while)\s+',text,re.I)]+[len(text)+1]
 def segment(pos):return next(i for i,(a,b) in enumerate(zip(bounds,bounds[1:])) if a<=pos<b)
 for arg in args:
  before=text[max(0,arg['start']-20):arg['start']].lower()
  helper=bool(re.search(r'\bhelp\s+from\s*$',before))
  same=[t for t in triggers if segment(t['start'])==segment(arg['start'])]
  for t in triggers:
   key=base.rel_key(t,arg); candidates.add(key)
   if helper:abstain.add(key)
   elif t in same and len(same)==1:links.add(key)
   elif t in same and len(same)>1:abstain.add(key)
 return spans,links,abstain,candidates

def evaluate(rows,method):
 sums={k:Counter() for k in ('spans','relations')}; groups={}; ambiguity=Counter(); predictions=[]
 for row in rows:
  spans,links,abstained,candidates=method(row); golds={base.span_key(s) for s in row['spans']}; pred={base.span_key(s) for s in spans}; gold={tuple(x) for x in row['relations']}; unknown={tuple(x) for x in row['unknown']}
  # Unknown pairs are not gold positives/negatives; all dispositions are reported separately.
  ambiguity.update({'total_unknown':len(unknown),'abstained':len(unknown&abstained),'predicted_link':len(unknown&links),'rejected':len((unknown&candidates)-links-abstained),'no_candidate':len(unknown-candidates)})
  results={'spans':base.tally(golds,pred),'relations':base.tally(gold,links-unknown)}
  g=groups.setdefault(row['template'],{k:Counter() for k in sums})
  for name,(tp,fp,fn) in results.items():sums[name].update({'tp':tp,'fp':fp,'fn':fn});g[name].update({'tp':tp,'fp':fp,'fn':fn})
  predictions.append({'id':row['id'],'spans':sorted(map(list,pred)),'links':sorted(map(list,links)),'abstained':sorted(map(list,abstained))})
 def finish(c):return base.scores(c['tp'],c['fp'],c['fn'])
 return {'overall':{k:finish(c) for k,c in sums.items()},'by_template':{k:{n:finish(c) for n,c in v.items()} for k,v in groups.items()},'ambiguous_pairs':dict(ambiguity),'predictions':predictions}

def run(out,seed=37,per_template=40):
 if seed!=37:raise ValueError('Baseline seed fixed at 37')
 train,shared,unseen,novel=datasets(seed,per_template); assets=train_baseline(train); experiments={}
 for name,rows in [('shared_vocabulary',shared),('unseen_vocabulary',unseen),('novel_templates_unseen_vocabulary',novel)]:
  experiments[name]={'lookup_logistic':evaluate(rows,lambda row:baseline(row,assets)),'grammar':evaluate(rows,grammar)}
 payload=''.join(json.dumps(r,sort_keys=True)+'\n' for r in train+shared+unseen+novel); out=Path(out); out.mkdir(parents=True,exist_ok=True)
 (out/'generated.jsonl').write_text(payload,encoding='utf-8'); report={'seed':seed,'sizes':{'train':len(train),'shared_test':len(shared),'vocabulary_disjoint_test':len(unseen),'novel_template_test':len(novel)},'sha256':hashlib.sha256(payload.encode()).hexdigest(),'scope':'Fictional template-generated examples and labels; unknown relationships accounted separately; no real-world validation.','models':experiments}; (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 for name,models in experiments.items():
  for method,m in models.items():print(name,method,json.dumps(m['overall']), 'ambiguity',json.dumps(m['ambiguous_pairs']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--out',default='reports/synthetic_relationships_robustness'); p.add_argument('--seed',type=int,default=37); p.add_argument('--per-template',type=int,default=40); a=p.parse_args(); run(a.out,a.seed,a.per_template)
