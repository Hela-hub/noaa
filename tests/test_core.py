import numpy as np
import pandas as pd
from noaa_storm.core import damage_usd,TwoPartModel

def test_damage_parser():
    assert damage_usd('1.25M')==1250000
    assert damage_usd('0.00K')==0
    assert np.isnan(damage_usd(None))
    assert np.isnan(damage_usd('unknown'))

def test_model_predictions_are_deterministic_and_valid():
    d=pd.DataFrame({'STATE':['TEXAS']*12+['FLORIDA']*12,'EVENT_TYPE':['Tornado','Flood']*12,'MONTH':[1,2,3,4]*6,'damage_usd':[0,100,0,400]*6})
    m=TwoPartModel().fit(d)
    a=m.predict(d);b=m.predict(d)
    pd.testing.assert_frame_equal(a,b)
    assert a.prob_positive.between(0,1).all()
    assert (a.typical_positive_usd>=0).all()
