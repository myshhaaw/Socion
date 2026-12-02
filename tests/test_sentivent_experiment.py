import numpy as np
from src.research.sentivent_experiment import labels

def test_overlapping_trigger_and_arguments_keep_both_channels():
    row={'tokens':['a','b','c'],'event_mentions':[{'trigger':{'start':0,'end':2},'arguments':[{'start':1,'end':3}]}]}
    assert np.array_equal(labels(row),np.array([[1,0],[1,1],[0,1]],dtype=np.float32))
