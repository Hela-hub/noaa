"""Production checks for the app (Model Development III).

1. Same answers as the models: saved backtest forecasts are reproduced.
2. Only what is known at the forecast origin: changing the forecast month (or
   later months) does not change the forecast.
3. Bad inputs are refused with a clear message.
4. Reproducible: the same request gives the same number.
5. Honest intervals: the 80% interval covers about 80% of the 2026 hold-out.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app_core as core

HAS_DATA = any(Path(core.ROOT, 'data').glob('StormEvents_details*.csv'))


def synthetic_table(seed=0):
    """Small fake NOAA history: three states, 2021 to Aug 2026, random damage."""
    rng = np.random.default_rng(seed)
    rows = []
    for state in ['FLORIDA', 'KANSAS', 'OHIO']:
        for year in range(2021, 2027):
            for month in range(1, 13):
                for _ in range(rng.poisson(3)):
                    rows.append({'STATE': state, 'YEAR': year, 'MONTH': month,
                                 'damage_usd': rng.gamma(0.5, 2e6) * (month == 9 and state == 'FLORIDA' and 10 or 1)})
    return core.build_table(pd.DataFrame(rows))


# 1. Same answers as the models --------------------------------------------
@pytest.mark.skipif(not HAS_DATA, reason='needs the NOAA files (python fetch_data.py)')
@pytest.mark.parametrize('state,year,month', [('FLORIDA', 2025, 9), ('KANSAS', 2026, 4), ('MAINE', 2025, 1)])
def test_app_reproduces_backtest_forecasts(state, year, month):
    table = core.load_table()
    saved = pd.read_csv(core.PREDICTIONS).set_index(['STATE', 'YEAR', 'MONTH'])
    for model in core.MODEL_LABELS:
        got = core.forecast(table, state, year, month, model)['forecast_musd']
        assert got == pytest.approx(saved.loc[(state, year, month), model], rel=1e-9)


# 2. Only inputs known at the origin ----------------------------------------
@pytest.mark.parametrize('model', ['baseline_state_mean', 'glm_tweedie'])
def test_forecast_ignores_the_target_month_and_later(model):
    table = synthetic_table()
    before = core.forecast(table, 'FLORIDA', 2025, 6, model)['forecast_musd']
    later = core.month_index(table.YEAR, table.MONTH) >= core.month_index(2025, 6)
    changed = table.copy()
    changed.loc[later, 'damage_musd'] *= 100                      # a huge future shock
    assert core.forecast(changed, 'FLORIDA', 2025, 6, model)['forecast_musd'] == pytest.approx(before)


def test_history_inputs_use_only_earlier_months():
    table = synthetic_table()
    row = table[(table.STATE == 'OHIO') & (table.YEAR == 2024) & (table.MONTH == 3)].iloc[0]
    past = table[(table.STATE == 'OHIO') & (core.month_index(table.YEAR, table.MONTH)
                                             .between(core.month_index(2023, 3), core.month_index(2024, 2)))]
    assert row.hist_12m == pytest.approx(past.damage_musd.sum())


def test_next_month_can_be_forecast_but_has_no_observation():
    table = synthetic_table()
    result = core.forecast(table, 'KANSAS', 2026, 9)
    assert result['observed_musd'] is None and result['forecast_musd'] > 0


# 3. Bad inputs --------------------------------------------------------------
@pytest.mark.parametrize('state,year,month,model,message', [
    ('ATLANTIS', 2025, 5, 'glm_tweedie', 'Unknown state'),
    ('OHIO', 2025, 13, 'glm_tweedie', 'month between 1 and 12'),
    ('OHIO', 2025, 5.5, 'glm_tweedie', 'whole numbers'),
    ('OHIO', 2026, 11, 'glm_tweedie', 'Too far ahead'),
    ('OHIO', 2021, 6, 'glm_tweedie', 'Too early'),
    ('OHIO', 2025, 5, 'random_forest', 'Unknown model'),
])
def test_bad_requests_are_refused(state, year, month, model, message):
    with pytest.raises(ValueError, match=message):
        core.forecast(synthetic_table(), state, year, month, model)


def test_q3_refuses_lead_times_outside_the_data():
    _, checks = core.q3_estimates()
    with pytest.raises(ValueError):
        core.q3_effect(120, checks)


# 4. Reproducible ------------------------------------------------------------
@pytest.mark.parametrize('model', list(core.MODEL_LABELS))
def test_same_request_same_answer(model):
    table = synthetic_table()
    a = core.forecast(table, 'OHIO', 2025, 7, model)['forecast_musd']
    b = core.forecast(table, 'OHIO', 2025, 7, model)['forecast_musd']
    assert a == b


# 5. Honest uncertainty ------------------------------------------------------
@pytest.mark.parametrize('model', list(core.MODEL_LABELS))
def test_80_percent_interval_covers_about_80_percent_of_2026(model):
    assert 0.70 <= core.coverage(model) <= 0.95


def test_q3_numbers_match_the_report():
    _, checks = core.q3_estimates()
    effect = core.q3_effect(1, checks)
    assert effect['poisson_pct'][0] == pytest.approx(-1.9, abs=0.05)
    assert effect['dml_pct'][0] == pytest.approx(-2.1, abs=0.05)
    assert core.q3_effect(0, checks)['dml_pct'][0] == 0
