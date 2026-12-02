import pandas as pd
import pytest
from src.research.forecast_metrics import evaluate

def test_class_metrics_and_confusion_matrix(tmp_path):
    p=tmp_path/'pred.csv'
    pd.DataFrame({'model':['m']*4,'state':['a']*4,'week':['1','2','3','4'],
                  'target':[0,0,1,1],'probability':[.1,.8,.2,.9]}).to_csv(p,index=False)
    m=evaluate(p)['models']['m']
    assert m['confusion_matrix']==[[1,1],[1,1]]
    assert m['balanced_accuracy']==pytest.approx(.5)
    assert m['macro_f1']==pytest.approx(.5)
    assert m['mcc']==pytest.approx(0)
