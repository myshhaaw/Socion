"""Exact role/span metrics on explicitly reviewed JSONL gold; no fabricated gold."""
import argparse,json
from collections import Counter
from pathlib import Path
from src.extraction.service import extract

def evaluate(rows):
    tp=Counter(); predicted=Counter(); gold=Counter(); failures=[]
    for r in rows:
        if r.get('annotation_method')!='human' or r.get('review_status') not in ('reviewed','adjudicated'):
            raise ValueError('Every gold row must be human-reviewed')
        truth=set()
        for s in r['spans']:
            if r['text'][s['start']:s['end']]!=s['text']: raise ValueError('Gold span offsets do not match text')
            truth.add((s['role'],s['start'],s['end']))
        pred={(s['role'],s['start'],s['end']) for s in extract(r['text'])['spans']}
        for role,a,b in truth: gold[role]+=1
        for role,a,b in pred: predicted[role]+=1
        for role,a,b in truth & pred: tp[role]+=1
        if truth!=pred: failures.append({'text':r['text'],'gold':sorted(truth),'predicted':sorted(pred)})
    result={}
    for role in sorted(set(gold)|set(predicted)):
        p=tp[role]/predicted[role] if predicted[role] else 0; r=tp[role]/gold[role] if gold[role] else 0
        result[role]={'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'gold_support':gold[role]}
    return {'rows':len(rows),'exact_span_metrics':result,'failures':failures}

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('gold_jsonl'); a.add_argument('--out',default='reports/span_evaluation.json'); args=a.parse_args()
    result=evaluate([json.loads(x) for x in Path(args.gold_jsonl).read_text(encoding='utf-8').splitlines() if x.strip()]); Path(args.out).parent.mkdir(parents=True,exist_ok=True); Path(args.out).write_text(json.dumps(result,indent=2))
