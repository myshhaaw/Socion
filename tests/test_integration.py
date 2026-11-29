import pandas as pd
import pytest
from src.extraction.service import extract
from src.extraction.bridge import build_features, attach_features
from src.research.evaluate_spans import evaluate

def test_planned_is_relevant_but_not_occurred():
    r=extract('Workers will protest next week in Delhi.')
    assert r['relevance']=='event_report'
    assert r['event_status']=='planned'
    assert r['reported_occurrence'] is False

def test_exact_spans_and_historical_occurrence():
    text='Hundreds of students protested yesterday in Delhi.'
    r=extract(text)
    assert r['reported_occurrence']
    assert all(text[s['start']:s['end']]==s['text'] for s in r['spans'])
    assert r['location']=='Delhi'

def test_negative_and_uncertain():
    assert extract('A lightning strike damaged the building.')['relevance']=='not_event_report'
    assert extract('Unconfirmed reports say workers may protest.')['relevance']=='uncertain'

def test_bridge_uses_publication_week_and_deduplicates():
    d=pd.DataFrame({'text':['Workers protested in Delhi yesterday.']*2,'published_at':['2020-01-06']*2,'state':['delhi']*2})
    f=build_features(d)
    assert f.week.iloc[0]==pd.Timestamp('2020-01-04')
    assert f.text_reports.iloc[0]==1
    assert f.source_report_count.iloc[0]==1
    base=pd.DataFrame({'state':['delhi','delhi'],'week':['2020-01-04','2020-01-11']})
    assert len(attach_features(base,f))==1

def test_gold_evaluator_rejects_unreviewed_labels():
    with pytest.raises(ValueError): evaluate([{'text':'protest','spans':[]}])

def test_invalid_publication_date_rejected():
    with pytest.raises(ValueError): build_features(pd.DataFrame({'text':['protest'],'published_at':['invalid'],'state':['delhi']}))
