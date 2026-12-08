import numpy as np
import pandas as pd

from models import add_history, month_circle, q1_candidates, state_month_table


def small_table():
    events = pd.DataFrame({'STATE': ['A', 'A', 'B'], 'YEAR': [2021, 2022, 2022], 'MONTH': [1, 1, 3],
                           'damage_usd': [2e6, 5e6, np.nan]})
    return state_month_table(events, ['A', 'B'], 2021, 2022)


def test_state_month_table_fills_zeros():
    t = small_table()
    assert len(t) == 2 * 2 * 12
    assert t.loc[(t.STATE == 'A') & (t.YEAR == 2021) & (t.MONTH == 1), 'damage_musd'].item() == 2.0
    assert t.loc[(t.STATE == 'B') & (t.YEAR == 2022) & (t.MONTH == 3), 'events'].item() == 1


def test_history_uses_only_the_past():
    h = add_history(small_table())
    a_jan22 = h[(h.STATE == 'A') & (h.YEAR == 2022) & (h.MONTH == 1)].iloc[0]
    assert a_jan22.hist_12m == 2.0          # Jan 2021 only, not Jan 2022 itself
    assert a_jan22.same_month_ly == 2.0
    assert h.YEAR.min() == 2022             # 2021 has no full history


def test_month_circle_december_next_to_january():
    xy = month_circle(np.array([[1], [12], [7]]))
    assert np.linalg.norm(xy[0] - xy[1]) < np.linalg.norm(xy[0] - xy[2])


def test_candidates_predict_non_negative():
    rng = np.random.default_rng(0)
    events = pd.DataFrame({'STATE': ['A'], 'YEAR': [2021], 'MONTH': [1], 'damage_usd': [1e6]})
    t = add_history(state_month_table(events, ['A', 'B', 'C'], 2021, 2023))   # 72 rows
    t['damage_musd'] = rng.gamma(0.5, 2, len(t)) * rng.integers(0, 2, len(t))
    for name, make in q1_candidates().items():
        model = make()
        if name == 'knn':
            model.set_params(m__n_neighbors=10)      # toy data have only 72 rows
        pred = model.fit(t, t.damage_musd).predict(t)
        assert (pred >= 0).all(), name
