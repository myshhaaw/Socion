from types import SimpleNamespace
from src.research.synthetic_trigger_experiment import convert,skeleton

def test_trigger_annotation_requires_exact_word_boundary():
    r=SimpleNamespace(text='Workers protested in Delhi.',trigger_phrase='protested',is_unrest_event=1,article_id='a',split='test')
    assert convert(r)['labels']==['O','B-TRIGGER','O','O','O']

def test_skeleton_masks_report_details():
    r=SimpleNamespace(text='Workers protested in Delhi over wages.',state='Delhi',country='India',cause='wages',trigger_phrase='protested')
    assert skeleton(r)=='workers SLOT in SLOT over SLOT'
