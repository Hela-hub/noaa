import numpy as np
import pandas as pd
from assure_backtest import holm, light, psi, unit_log_loss, calibration_slope_intercept


def test_psi_zero_for_identical_mix():
    s = pd.Series(['a', 'b', 'b', 'c'])
    assert psi(s, s) < 1e-12


def test_holm_is_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03])
    assert np.all(adj <= 1) and np.all(adj >= [0.01, 0.04, 0.03])


def test_traffic_light_directions():
    assert light(0.25, 0.20, 0.10) == 'green'
    assert light(0.05, 0.20, 0.10) == 'red'
    assert light(0.005, 0.01, 0.03, higher_is_better=False) == 'green'
    assert light(0.05, 0.01, 0.03, higher_is_better=False) == 'red'


def test_log_loss_finite_at_extremes():
    assert np.isfinite(unit_log_loss(np.array([1, 0]), np.array([0.0, 1.0]))).all()


def test_calibration_slope_near_one_for_calibrated_probs():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    slope, intercept = calibration_slope_intercept(y, p)
    assert abs(slope - 1) < 0.1 and abs(intercept) < 0.1
