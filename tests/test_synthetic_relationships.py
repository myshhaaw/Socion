from pathlib import Path
from src.research.synthetic_relationships import generate, lexicon, extract, evaluate, tally, pairs


def test_template_disjoint_spans_and_explicit_relationships():
 rows=generate(3,37); train=[r for r in rows if r['split']=='train']; test=[r for r in rows if r['split']=='test']
 assert not ({r['template'] for r in train}&{r['template'] for r in test})
 assert not ({r['text'] for r in train}&{r['text'] for r in test})
 for row in rows:
  for s in row['spans']: assert row['text'][s['start']:s['end']]==s['text']
  for t0,t1,role,a0,a1 in row['relations']:
   assert any(s['role']=='trigger' and (s['start'],s['end'])==(t0,t1) for s in row['spans'])
   assert any(s['role']==role and (s['start'],s['end'])==(a0,a1) for s in row['spans'])
  assert not ({tuple(x) for x in row['relations']}&{tuple(x) for x in row['unknown']})
 assert any(r['unknown'] for r in test)


def test_false_positive_and_negative_links_are_counted():
 assert tally({('actor',0,3)},{('actor',0,3),('item',4,7)})==(1,1,0)
 assert tally({(0,3,'actor',4,7)},{(0,3,'actor',8,11)})==(0,1,1)


def test_ambiguous_edges_excluded_from_scoring():
 rows=generate(1,37); row=next(r for r in rows if r['template']=='test_ambiguous'); voc=lexicon([row])
 class Vectorizer:
  def transform(self,x):return x
 class PredictAll:
  def predict(self,x):return [1]*len(x)
 result=evaluate([row],PredictAll(),Vectorizer(),voc)
 assert result['unresolved_edges_excluded']==2
 assert result['unresolved_candidate_links_predicted_before_exclusion']==2
 expected=len(pairs(row,row['spans']))-2-len(row['relations'])
 assert result['overall']['gold_conditioned_relations']['fp']==expected
 assert all(item not in result['predictions'][0]['relation_predictions'] for item in row['unknown'])


def test_negative_sentence_can_produce_false_trigger_candidate():
 rows=generate(1,37); row=next(r for r in rows if r['template']=='test_negative'); voc=lexicon([r for r in rows if r['split']=='train'])
 assert not row['spans'] and len(extract(row['text'],voc))==1
