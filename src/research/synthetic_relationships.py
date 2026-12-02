"""Domain-neutral synthetic span and relation experiment; no live data."""
import argparse, hashlib, json, random, re
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

VALUES={'a':['Ari','Bea','Cato','Dara','Eli','Fia','Gio','Hana'], 'i':['parcel','book','vase','map','clock','bowl','box','lamp'], 'p':['Orin','Vela','Neri','Sora','Luma','Kiri','Mira','Tavi'], 't':['packed','delivered','painted','carried']}
ROLES={'a':'actor','i':'item','p':'place','t':'trigger','u':'actor'}
# (name, split, text template, explicitly unresolved placeholders). Each template is distinct.
TEMPLATES=[
 ('train_single','train','{a1} {t1} the {i1} in {p1}.',[]),
 ('train_missing','train','{a1} {t1} the {i1}.',[]),
 ('train_place','train','At {p1}, {a1} {t1} a {i1}.',[]),
 ('train_multiple','train','{a1} {t1} the {i1}; {a2} {t2} the {i2}.',[]),
 ('train_multiple_place','train','{a1} {t1} in {p1}, while {a2} {t2} in {p2}.',[]),
 ('train_negative','train','The word {t1} appears in a dictionary.',[]),
 ('test_single','test','In {p1}, {a1} {t1} the {i1}.',[]),
 ('test_missing','test','The {i1} was {t1} by {a1}.',[]),
 ('test_multiple','test','{a1} {t1} the {i1}, and {a2} {t2} the {i2}.',[]),
 ('test_multiple_place','test','At {p1} {a1} {t1}; at {p2} {a2} {t2}.',[]),
 ('test_negative','test','A dictionary lists the word {t1}.',[]),
 ('test_ambiguous','test','{a1} {t1} the {i1}; {a2} {t2} the {i2}, with help from {u}.',['u']),
]
PATTERN=re.compile(r'\{([atip][12]|u)\}')

def generate(per_template=40,seed=37):
 rng=random.Random(seed); rows=[]
 for name,split,template,unresolved in TEMPLATES:
  for index in range(per_template):
   chosen={k:rng.sample(v,3) for k,v in VALUES.items()}; placeholders={}; text=''; spans=[]; cursor=0
   for match in PATTERN.finditer(template):
    text+=template[cursor:match.start()]; key=match.group(1); kind=key[0] if key!='u' else 'a'; n=int(key[-1])-1 if key!='u' else 2
    word=chosen[kind][n]; start=len(text); text+=word; placeholders[key]=(start,len(text)); cursor=match.end()
    if not (name.endswith('negative') and kind=='t'):
     spans.append({'role':ROLES[kind], 'start':start,'end':len(text),'text':word,'key':key})
   text+=template[cursor:]; relations=[]; unknown=[]
   triggers=[s for s in spans if s['role']=='trigger']
   for s in spans:
    if s['role']=='trigger':continue
    if s['key'] in unresolved:
     unknown.extend([[t['start'],t['end'],s['role'],s['start'],s['end']] for t in triggers]); continue
    trigger=next((t for t in triggers if t['key'][-1]==s['key'][-1]),None)
    if trigger:relations.append([trigger['start'],trigger['end'],s['role'],s['start'],s['end']])
   rows.append({'id':f'{name}-{index:03}','template':name,'split':split,'text':text,'spans':spans,'relations':relations,'unknown':unknown})
 return rows

def span_key(s):return (s['role'],s['start'],s['end'])
def rel_key(t,a):return (t['start'],t['end'],a['role'],a['start'],a['end'])
def scores(tp,fp,fn):
 p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
 return {'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.}
def tally(gold,pred):return len(gold&pred),len(pred-gold),len(gold-pred)

def lexicon(rows):
 voc={}
 for row in rows:
  for s in row['spans']:
   key=s['text'].casefold(); role=s['role']
   if key in voc and voc[key]!=role:raise ValueError('Ambiguous lexicon role')
   voc[key]=role
 return voc

def extract(text,voc):
 return [{'role':voc[m.group().casefold()],'start':m.start(),'end':m.end(),'text':m.group()} for m in re.finditer(r'\b\w+\b',text) if m.group().casefold() in voc]

def pair_features(text,t,a,spans):
 lo=min(t['end'],a['end']); hi=max(t['start'],a['start']); between=text[lo:hi]
 return {'role='+a['role']:1,'argument_before':int(a['start']<t['start']),'intervening_triggers':sum(lo<=s['start']<hi for s in spans if s['role']=='trigger'),'word_distance':len(between.split()),'semicolon':int(';' in between),'comma':int(',' in between),'while':int('while' in between.lower()),'and':int(' and ' in between.lower())}

def pairs(row,spans):
 triggers=[s for s in spans if s['role']=='trigger']; args=[s for s in spans if s['role']!='trigger']
 return [(rel_key(t,a),pair_features(row['text'],t,a,spans)) for t in triggers for a in args]

def evaluate(rows,model,vectorizer,voc):
 sums={k:Counter() for k in ('spans','gold_conditioned_relations','predicted_span_relations')}; subsets={}; predictions=[]; unresolved_pred=0
 for row in rows:
  gold_spans={span_key(s) for s in row['spans']}; extracted=extract(row['text'],voc); pred_spans={span_key(s) for s in extracted}; gold_rel={tuple(x) for x in row['relations']}; unknown={tuple(x) for x in row['unknown']}
  item={};
  for label,spans in [('gold_conditioned_relations',row['spans']),('predicted_span_relations',extracted)]:
   ps=pairs(row,spans); pred=set()
   if ps:
    labels=model.predict(vectorizer.transform([f for _,f in ps])); pred={key for (key,_),y in zip(ps,labels) if y}
   unresolved_pred+=len(pred&unknown) if label=='predicted_span_relations' else 0
   pred-=unknown; item[label]=pred
  item['spans']=pred_spans; truths={'spans':gold_spans,'gold_conditioned_relations':gold_rel,'predicted_span_relations':gold_rel}
  subset=subsets.setdefault(row['template'],{k:Counter() for k in sums})
  for key in sums:
   tp,fp,fn=tally(truths[key],item[key]); sums[key].update({'tp':tp,'fp':fp,'fn':fn}); subset[key].update({'tp':tp,'fp':fp,'fn':fn})
  predictions.append({'id':row['id'],'span_predictions':sorted(map(list,pred_spans)),'relation_predictions':sorted(map(list,item['predicted_span_relations'])),'unknown_relations':row['unknown']})
 def finish(c):return scores(c['tp'],c['fp'],c['fn'])
 return {'overall':{k:finish(v) for k,v in sums.items()},'by_template':{k:{n:finish(v) for n,v in x.items()} for k,x in subsets.items()},'unresolved_edges_excluded':sum(len(r['unknown']) for r in rows),'unresolved_candidate_links_predicted_before_exclusion':unresolved_pred,'predictions':predictions}

def run(out,per_template=40,seed=37):
 rows=generate(per_template,seed); train=[r for r in rows if r['split']=='train']; test=[r for r in rows if r['split']=='test']; assert not ({r['template'] for r in train}&{r['template'] for r in test}); assert not ({r['text'] for r in train}&{r['text'] for r in test})
 voc=lexicon(train); features=[]; labels=[]
 for row in train:
  gold={tuple(r) for r in row['relations']}; unknown={tuple(r) for r in row['unknown']}
  for key,f in pairs(row,row['spans']):
   if key not in unknown:features.append(f); labels.append(int(key in gold))
 vectorizer=DictVectorizer(); x=vectorizer.fit_transform(features); model=LogisticRegression(random_state=seed,max_iter=1000,class_weight='balanced').fit(x,labels)
 report=evaluate(test,model,vectorizer,voc); payload=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows); out=Path(out); out.mkdir(parents=True,exist_ok=True)
 (out/'generated.jsonl').write_text(payload,encoding='utf-8'); report.update({'dataset_sha256':hashlib.sha256(payload.encode()).hexdigest(),'seed':seed,'sizes':{'train':len(train),'test':len(test)},'training_pairs':len(labels),'training_positive_pairs':sum(labels),'split':'template disjoint; exact text disjoint; vocabulary shared','method':'Training lexicon span baseline and logistic regression on pair features; gold-conditioned and predicted-span relation evaluation','scope':'Fictional generated annotations; unresolved edges excluded; no real-world inference or confirmed events.'}); (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps({k:report[k] for k in ('sizes','overall','by_template','unresolved_edges_excluded','unresolved_candidate_links_predicted_before_exclusion')},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--out',default='reports/synthetic_relationships'); p.add_argument('--seed',type=int,default=37); p.add_argument('--per-template',type=int,default=40); a=p.parse_args(); run(a.out,a.per_template,a.seed)
