from pathlib import Path
import pytest
from src.research.synthetic_arguments import generate,convert,metrics
from src.extraction.synthetic_arguments import extract_arguments


def test_generator_annotations_and_template_separation():
 rows=generate(3,91); groups={s:{r['template'] for r in rows if r['split']==s} for s in ('train','validation','test')}
 assert not (groups['train'] & groups['test'] or groups['validation'] & groups['test'])
 for row in rows:
  assert {s['role'] for s in row['spans']}=={'actor','location','time','cause'}
  assert all(row['text'][s['start']:s['end']]==s['text'] for s in row['spans'])
  convert(row)
 assert generate(3,91)==rows


def test_exact_role_metrics_penalize_wrong_role():
 g=[['B-actor','O']]; p=[['B-location','O']]; assert metrics(g,p)['overall']['f1']==0


def test_argument_checkpoint_offsets():
 checkpoint=Path('reports/synthetic_arguments/argument_model.pt')
 if not checkpoint.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 text='students protested in Pune on Monday over unpaid wages.'
 result=extract_arguments(text,checkpoint)
 assert result['synthetic_only']
 assert all(text[s['start']:s['end']]==s['text'] for s in result['spans'])
 with pytest.raises(ValueError,match='token limit'): extract_arguments('word '*200,checkpoint)


def test_argument_dashboard_matches_inference(monkeypatch):
 monkeypatch.setenv('HF_HUB_OFFLINE','1')
 from streamlit.testing.v1 import AppTest
 path=Path('reports/synthetic_arguments/argument_model.pt')
 if not path.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 text='students protested in Pune on Monday over unpaid wages.'
 expected=extract_arguments(text,path)['spans']
 a=AppTest.from_file('dashboard.py',default_timeout=60).run()
 a.selectbox[1].set_value('Synthetic BERT-tiny arguments')
 a.text_area[0].set_value(text); a.button[0].click().run()
 assert not a.exception and not a.error
 assert [x for x in a.session_state['last_report']['spans'] if x['role'] in ('actor','location','time','cause')]==expected


def test_saved_checkpoint_reproduces_test_metrics(monkeypatch):
 import json
 import torch
 from src.extraction.synthetic_arguments import load
 from src.research.synthetic_arguments import Encoded,predictions
 path=Path('reports/synthetic_arguments/argument_model.pt')
 if not path.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 root=path.parent; rows=[json.loads(line) for line in (root/'generated_arguments.jsonl').read_text(encoding='utf-8').splitlines()]
 tokenizer,model,_=load(str(path)); torch.set_num_threads(2)
 gold,pred=predictions(model,Encoded([convert(r) for r in rows if r['split']=='test'],tokenizer))
 assert metrics(gold,pred)==json.loads((root/'metrics.json').read_text(encoding='utf-8'))['test']

@pytest.mark.parametrize('text', [
 'students protested in Pune.',
 'The city held a harvest festival in Pune on Monday.',
 'students protested in Pune on Monday over unpaid wages. farmers protested in Patna on Tuesday over rising prices.',
])
def test_controlled_inputs_have_consistent_offsets(text):
 path=Path('reports/synthetic_arguments/argument_model.pt')
 if not path.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 spans=extract_arguments(text,path)['spans']
 assert all(0 <= s['start'] < s['end'] <= len(text) and text[s['start']:s['end']]==s['text'] for s in spans)


def test_missing_checkpoint_and_empty_input(tmp_path):
 with pytest.raises(FileNotFoundError): extract_arguments('text',tmp_path/'missing.pt')
 path=Path('reports/synthetic_arguments/argument_model.pt')
 if not path.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 assert extract_arguments('   ',path)['spans']==[]


def test_argument_dashboard_missing_checkpoint_error(monkeypatch):
 from streamlit.testing.v1 import AppTest
 import src.extraction.synthetic_arguments as module
 def unavailable(*args,**kwargs): raise FileNotFoundError('checkpoint missing')
 monkeypatch.setattr(module,'extract_arguments',unavailable)
 a=AppTest.from_file('dashboard.py',default_timeout=60).run()
 a.selectbox[1].set_value('Synthetic BERT-tiny arguments')
 a.text_area[0].set_value('students protested in Pune.'); a.button[0].click().run()
 assert not a.exception
 assert any('checkpoint missing' in error.value for error in a.error)


def test_argument_predictions_are_unlinked_candidates():
 path=Path('reports/synthetic_arguments/argument_model.pt')
 if not path.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 for text in ['The city held a harvest festival in Pune on Monday.', 'students protested in Pune. farmers protested in Patna.']:
  result=extract_arguments(text,path)
  assert result['span_status']=='unvalidated_candidate'
  assert result['event_linking']=='unsupported'
  assert all('event_id' not in span for span in result['spans'])


def test_dashboard_negative_candidates_are_not_validated():
 from streamlit.testing.v1 import AppTest
 path=Path('reports/synthetic_arguments/argument_model.pt')
 if not path.exists(): pytest.skip('Synthetic argument checkpoint unavailable')
 a=AppTest.from_file('dashboard.py',default_timeout=60).run()
 a.selectbox[1].set_value('Synthetic BERT-tiny arguments')
 a.text_area[0].set_value('The city held a harvest festival in Pune on Monday.'); a.button[0].click().run()
 assert not a.exception and not a.error
 result=a.session_state['last_report']
 assert result['span_status']=='unvalidated_candidate' and result['event_association']=='not established' and result['human_reviewed'] is False
 assert any('Unvalidated text matches' in c.value for c in a.caption)
