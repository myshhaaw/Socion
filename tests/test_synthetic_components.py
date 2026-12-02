import json
from types import SimpleNamespace
import pandas as pd
import pytest
from src.extraction.service import extract
from src.extraction.bridge import build_features
from src.research.synthetic_location_evaluation import evaluate
from src.research.synthetic_trigger_experiment import convert
from pathlib import Path

def test_fixture_extraction_feeds_weekly_bridge():
    text='  Workers protested in Delhi yesterday.'
    result=extract(text)
    assert result['relevance']=='event_report'
    assert all(text[s['start']:s['end']]==s['text'] for s in result['spans'])
    features=build_features(pd.DataFrame({'text':[text], 'state':['delhi'], 'published_at':['2020-01-06T12:00:00Z']}))
    assert features.iloc[0].text_reports==1
    assert features.iloc[0].week==pd.Timestamp('2020-01-04')

def test_location_weak_evaluation_excludes_ambiguous(tmp_path):
    path=tmp_path/'fixture.csv'
    pd.DataFrame([{'split':'train','is_unrest_event':1,'text':'Workers protested in Delhi.','state':'Delhi','article_id':'a'},
                  {'split':'val','is_unrest_event':1,'text':'Delhi workers protested in Delhi.','state':'Delhi','article_id':'b'}]).to_csv(path,index=False)
    result=evaluate(path)
    assert result['eligible']==1 and result['excluded_multiple_or_missing']==1 and result['tp']==1

def test_trigger_alignment_rejects_ambiguous_text():
    row=SimpleNamespace(text='protest and protest',trigger_phrase='protest',is_unrest_event=1,article_id='x',split='train')
    with pytest.raises(ValueError): convert(row)

def test_saved_transformer_emits_valid_source_offsets(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    path=Path('reports/synthetic_multiseed/seed42/model_seed42_lr5e-05.pt')
    if not path.exists(): pytest.skip('Locally trained synthetic checkpoint not available')
    from src.extraction.synthetic_transformer import extract_triggers
    text='  Workers protested in Delhi yesterday.'
    result=extract_triggers(text,path)
    assert result['synthetic_only'] is True
    assert all(text[s['start']:s['end']]==s['text'] for s in result['spans'])

def test_dashboard_transformer_matches_inference(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    path=Path('reports/synthetic_multiseed/seed42/model_seed42_lr5e-05.pt')
    if not path.exists(): pytest.skip('Locally trained synthetic checkpoint not available')
    from streamlit.testing.v1 import AppTest
    from src.extraction.synthetic_transformer import extract_triggers
    text='Workers protested in Delhi yesterday.'
    expected=extract_triggers(text,path)['spans']
    a=AppTest.from_file('dashboard.py',default_timeout=60).run()
    a.selectbox[0].set_value('Synthetic BERT-tiny')
    a.text_area[0].set_value(text)
    a.button[0].click().run()
    assert not a.exception and not a.error
    actual=[x for x in a.session_state['last_report']['spans'] if x['role']=='trigger']
    assert actual==expected

def test_checkpoint_reproduces_recorded_grouped_validation(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    from src.extraction.synthetic_transformer import load
    from src.research.synthetic_trigger_experiment import Encoded,predict
    from src.research.rams_transformer import score
    import torch
    root=Path('reports/synthetic_multiseed/seed42')
    checkpoint=root/'model_seed42_lr5e-05.pt'
    if not checkpoint.exists(): pytest.skip('Locally trained synthetic checkpoint not available')
    manifest=json.loads((root/'split_manifest.json').read_text())
    metrics=json.loads((root/'metrics.json').read_text())
    source=pd.read_csv('data/raw/synthetic_civil_unrest_news.csv').set_index('article_id',drop=False)
    rows=[convert(row) for row in source.loc[manifest['validation']].itertuples(index=False)]
    tokenizer,model,meta=load(str(checkpoint)); torch.set_num_threads(2)
    gold,pred=predict(model,Encoded(rows,tokenizer,meta['max_length']),8)
    recorded=max(metrics['transformers']['5e-05'],key=lambda x:x['validation']['f1'])['validation']
    assert score(gold,pred)==recorded

def test_frozen_benchmark_files_match_manifest():
    from src.research.verify_frozen import verify
    assert verify()==[]

def test_experiment_page_labels_synthetic_validation():
    from streamlit.testing.v1 import AppTest
    a=AppTest.from_file('dashboard.py',default_timeout=60).run()
    a.sidebar.radio[0].set_value('Experiments').run()
    assert not a.exception
    assert any('synthetic' in x.label.lower() for x in a.expander)
    result=json.loads(Path('reports/synthetic_multiseed/seed42/metrics.json').read_text())
    chosen=max(result['transformers']['5e-05'],key=lambda x:x['validation']['f1'])
    assert any('0.9152542372881357' in x.value for x in a.json)
    assert chosen['validation']['f1']==pytest.approx(0.9152542372881357)
