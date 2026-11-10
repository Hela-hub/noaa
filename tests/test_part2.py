import numpy as np
from sklearn.metrics import mean_absolute_error

def test_log_transform_round_trip():
    y=np.array([1., 100., 1e7])
    np.testing.assert_allclose(np.expm1(np.log1p(y)),y)

def test_positive_only_metric_definition():
    observed=np.array([0.,10.,20.,np.nan])
    mask=np.isfinite(observed)&(observed>0)
    assert mask.tolist()==[False,True,True,False]
    assert mean_absolute_error(observed[mask],[10.,20.])==0
