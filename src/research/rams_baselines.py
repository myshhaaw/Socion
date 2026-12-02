"""RAMS token BIO baseline: local TF-IDF LR and a literal training-span rule.

Argument features include the gold trigger. Scores are conditional, not end-to-end.
"""
import argparse,json
from collections import Counter
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.research.rams_transformer import load_rams,score

def features(row,task):
    words=row['tokens']; a,b=row['trigger_bounds']; trigger=' '.join(words[a:b+1]).lower()
    return [' '.join(('cur_'+w.lower(),'prev_'+(words[i-1].lower() if i else '<start>'),'next_'+(words[i+1].lower() if i+1<len(words) else '<end>'), 'goldtrigger_'+trigger if task=='argument' else 'trigger_task')) for i,w in enumerate(words)]

def evaluate(train,test,task):
    # Literal sequence lookup is an intentionally transparent memorization baseline.
    lookup=Counter()
    for r in train:
        for w,label in zip(r['tokens'],r[task]):
            if label!='O': lookup[(w.lower(),label)]+=1
    totals={}
    for (w,label),count in lookup.items():
        if w not in totals or count>totals[w][0]: totals[w]=(count,label)
    rules=[[totals.get(w.lower(),(0,'O'))[1] for w in r['tokens']] for r in test]
    texts=[x for r in train for x in features(r,task)]; labels=[x for r in train for x in r[task]]
    vec=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',ngram_range=(1,2),min_df=2)
    model=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    model.fit(vec.fit_transform(texts),labels)
    pred=[model.predict(vec.transform(features(r,task))).tolist() for r in test]
    gold=[r[task] for r in test]
    return {'literal_training_span_lookup':score(gold,rules),'token_tfidf_logistic_regression':score(gold,pred)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train',required=True); p.add_argument('--test',required=True); p.add_argument('--out',default='artifacts/rams_baselines/metrics.json'); a=p.parse_args()
    train,test=load_rams(a.train),load_rams(a.test)
    if {r['id'] for r in train}&{r['id'] for r in test}: raise ValueError('Overlapping document IDs')
    result={'scope':'RAMS news; arguments conditioned on gold triggers; not end-to-end','trigger':evaluate(train,test,'trigger'),'argument':evaluate(train,test,'argument')}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
