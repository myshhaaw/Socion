import pandas as pd
from src.research.synthetic_trigger_diagnostics import grouped_split

def test_group_split_keeps_connected_events_and_templates_together():
    rows=[]
    for i in range(20):
        for state in ('Delhi','Mumbai'):
            rows.append({'text':f'Workers protested in {state} over wages {i}.', 'state':state,'country':'India',
                         'cause':f'wages {i}','trigger_phrase':'protested','event_id':f'event{i}', 'article_id':f'{i}-{state}'})
    # Add independent wording groups so GroupShuffleSplit has multiple components.
    for i in range(10):
        rows.append({'text':f'Unique topic word{i} protest in Delhi.', 'state':'Delhi','country':'India',
                     'cause':'not stated','trigger_phrase':'protest','event_id':f'unique{i}', 'article_id':f'u{i}'})
    train,val,_=grouped_split(pd.DataFrame(rows),42)
    assert not (set(train.event_id)&set(val.event_id))
    assert len(train)+len(val)==len(rows)
