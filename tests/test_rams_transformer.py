import json
import pytest
from src.research.rams_transformer import load_rams, bio_spans, score

def test_adapter_preserves_inclusive_argument_offsets(tmp_path):
    record={'doc_key':'d1','sentences':[['Crowds','protested','in','Delhi','.']],
            'evt_triggers':[[1,1,[['event',1]]]],'gold_evt_links':[[[1,1],[3,3],'place']]}
    path=tmp_path/'rams.jsonl'; path.write_text(json.dumps(record)+'\n')
    row=load_rams(path)[0]
    assert bio_spans(row['trigger'])=={('TRIGGER',1,1)}
    assert bio_spans(row['argument'])=={('place',3,3)}

def test_exact_span_metrics_account_for_false_positives_and_negatives():
    r=score([['O','B-TRIGGER','O']],[['B-TRIGGER','O','O']])
    assert (r['tp'],r['fp'],r['fn'],r['f1'])==(0,1,1,0)
    assert score([['B-TRIGGER','I-TRIGGER']],[['B-TRIGGER','I-TRIGGER']])['f1']==1

def test_invalid_offsets_are_rejected(tmp_path):
    p=tmp_path/'bad.jsonl'; p.write_text(json.dumps({'doc_key':'x','sentences':[['a']],'evt_triggers':[[2,2,[]]]})+'\n')
    with pytest.raises(ValueError): load_rams(p)
