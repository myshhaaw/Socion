"""Fixed offline challenge for synthetic argument candidates, independent of frozen benchmarks."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from src.extraction.synthetic_arguments import extract_arguments

# Deliberately small, hand-authored synthetic fixtures; not human-reviewed field data.
# Gold spans denote illustrative roles, with no event links.
CASES = [
 ('negative', 'A festival was held in Pune on Monday.', []),
 ('negative', 'Students visited Delhi on Tuesday for a concert.', []),
 ('negative', 'Farmers sold vegetables in Patna on Friday.', []),
 ('negative', 'The museum opened in Chennai on Wednesday.', []),
 ('missing', 'students protested in Pune.', [('actor','students'),('location','Pune')]),
 ('missing', 'farmers protested over unpaid wages.', [('actor','farmers'),('cause','unpaid wages')]),
 ('missing', 'teachers protested on Monday.', [('actor','teachers'),('time','Monday')]),
 ('missing', 'workers protested.', [('actor','workers')]),
 ('unseen', 'archivists protested in Bhopal on Sunday over parking charges.', [('actor','archivists'),('location','Bhopal'),('time','Sunday'),('cause','parking charges')]),
 ('unseen', 'dentists protested in Surat on Thursday over clinic closures.', [('actor','dentists'),('location','Surat'),('time','Thursday'),('cause','clinic closures')]),
 ('unseen', 'librarians marched in Mysore on Friday against library closures.', [('actor','librarians'),('location','Mysore'),('time','Friday'),('cause','library closures')]),
 ('unseen', 'bakers protested in Agra on Tuesday over bakery taxes.', [('actor','bakers'),('location','Agra'),('time','Tuesday'),('cause','bakery taxes')]),
 ('multiple', 'students protested in Pune on Monday over unpaid wages. farmers protested in Patna on Tuesday over rising prices.', [('actor','students'),('location','Pune'),('time','Monday'),('cause','unpaid wages'),('actor','farmers'),('location','Patna'),('time','Tuesday'),('cause','rising prices')]),
 ('multiple', 'teachers marched in Delhi on Friday. nurses protested in Mumbai on Saturday.', [('actor','teachers'),('location','Delhi'),('time','Friday'),('actor','nurses'),('location','Mumbai'),('time','Saturday')]),
 ('multiple', 'farmers protested in Jaipur on Monday; students protested in Lucknow on Tuesday.', [('actor','farmers'),('location','Jaipur'),('time','Monday'),('actor','students'),('location','Lucknow'),('time','Tuesday')]),
 ('multiple', 'shopkeepers protested over rising prices in Pune, while workers protested over unpaid wages in Delhi.', [('actor','shopkeepers'),('cause','rising prices'),('location','Pune'),('actor','workers'),('cause','unpaid wages'),('location','Delhi')]),
]

def annotated(case):
 group,text,labels=case; spans=[]
 for role,phrase in labels:
  if text.count(phrase)!=1: raise ValueError('Fixture span must occur exactly once')
  start=text.index(phrase); spans.append({'role':role,'start':start,'end':start+len(phrase),'text':phrase})
 return {'group':group,'text':text,'spans':spans}

def span_set(spans): return {(s['role'],s['start'],s['end']) for s in spans}

def evaluate(cases,predict):
 groups={}; examples=[]
 for case in cases:
  expected=span_set(case['spans']); result=predict(case['text']); actual=span_set(result['spans'])
  item=groups.setdefault(case['group'],{'examples':0,'tp':0,'fp':0,'fn':0,'examples_with_false_positives':0})
  item['examples']+=1; item['tp']+=len(expected&actual); item['fp']+=len(actual-expected); item['fn']+=len(expected-actual); item['examples_with_false_positives']+=int(bool(actual-expected))
  examples.append({'group':case['group'],'text':case['text'],'expected':case['spans'],'predicted':result['spans']})
 for item in groups.values():
  tp,fp,fn=item['tp'],item['fp'],item['fn']; item['precision']=tp/(tp+fp) if tp+fp else None; item['recall']=tp/(tp+fn) if tp+fn else None; item['f1']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
 return {'groups':groups,'examples':examples}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='reports/synthetic_arguments/argument_model.pt'); p.add_argument('--output',default='reports/synthetic_argument_challenge/results.json'); args=p.parse_args()
 torch.set_num_threads(2); cases=[annotated(c) for c in CASES]
 report=evaluate(cases,lambda text:extract_arguments(text,args.checkpoint))
 report.update({'scope':'Hand-authored controlled synthetic fixtures, not human-reviewed field data; exact role and character-span matching; no event-link evaluation.', 'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),'fixture_sha256':hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest(),'limitations':'Small hand-authored challenge set; unseen values are outside the generator value lists, but may occur in pretraining. Multiple-event spans are scored without associations. No real-world generalization claim.'})
 out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report['groups'],indent=2))

if __name__=='__main__': main()
