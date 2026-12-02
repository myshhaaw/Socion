from src.research.synthetic_argument_challenge import CASES, annotated, evaluate


def test_fixture_offsets_and_categories():
 cases=[annotated(c) for c in CASES]
 assert {r['group'] for r in cases}=={'negative','missing','unseen','multiple'}
 for row in cases:
  assert all(row['text'][s['start']:s['end']]==s['text'] for s in row['spans'])
  if row['group']=='negative': assert not row['spans']


def test_exact_role_scoring_and_negative_fp():
 cases=[annotated(('negative','Nothing happened.',[])),annotated(('missing','workers protested.', [('actor','workers')]))]
 def predict(text):
  return {'spans':[{'role':'actor','start':0,'end':7}]}
 r=evaluate(cases,predict)['groups']
 assert r['negative']['fp']==1 and r['negative']['precision']==0 and r['negative']['recall'] is None
 assert r['missing']['tp']==1 and r['missing']['f1']==1


def test_unseen_fixture_entities_not_in_generator_value_lists():
 from src.research.synthetic_arguments import VALUES
 for case in CASES:
  if case[0]=='unseen':
   for role,phrase in case[2]:
    if role in ('actor','location','cause'): assert phrase not in VALUES[role]
