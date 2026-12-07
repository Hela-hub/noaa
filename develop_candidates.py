"""Model Development Part I: checks behind the choice of candidates.

How to run (from the project root):
    python develop_candidates.py

Uses training data only (2021-2025); the 2026 hold-out is not touched.
Nothing is compared on test data here. It writes to outputs/develop/:
    defaults_table.tex   library default vs our setting, for every model
    q2_checks.csv        facts about the state x month target that guide the choice
"""
from pathlib import Path

import numpy as np
import pandas as pd

from models import DEFAULTS, Q2_HISTORY, add_history, q2_candidates, state_month_table
from noaa_storm.core import STATES, load_details

OUT = Path('outputs/develop')


def defaults_table():
    """LaTeX table: what the library does by default and what we use instead."""
    table = pd.DataFrame(DEFAULTS, columns=['Model', 'Setting', 'Default', 'Ours', 'Why'])
    latex = table.to_latex(index=False, escape=True, column_format='p{2.7cm}p{2.3cm}p{2.4cm}p{2.5cm}p{4.6cm}',
                           caption='Library defaults and the settings used here.', label='tab:defaults')
    (OUT / 'defaults_table.tex').write_text(latex)
    print(table.to_string(index=False))


def q2_checks():
    events = load_details('data')                                   # 2021-2025 only
    table = add_history(state_month_table(events, STATES, 2021, 2025))
    y = table.damage_musd
    checks = {'rows (state-months with 12 months of history)': len(table),
              'first month with full history': f'{table.YEAR.min()}-{table.MONTH[table.YEAR == table.YEAR.min()].min():02d}',
              'share of exact zeros': round((y == 0).mean(), 3),
              'mean (USD m)': round(y.mean(), 2),
              'median (USD m)': round(y.median(), 3),
              'max (USD m)': round(y.max(), 1)}

    # Tweedie power: Var(Y) is proportional to mean(Y)^p. Estimate p from the slope of
    # log variance on log mean across states (Poisson p=1, gamma p=2).
    by_state = table.groupby('STATE').damage_musd.agg(['mean', 'var'])
    by_state = by_state[(by_state['mean'] > 0) & (by_state['var'] > 0)]
    slope = np.polyfit(np.log(by_state['mean']), np.log(by_state['var']), 1)[0]
    checks['variance-mean slope across states (Tweedie p)'] = round(slope, 2)

    # Are the history inputs nearly the same thing? (collinearity for the GLM)
    corr = np.log1p(table[Q2_HISTORY]).corr()
    checks['corr log hist_12m vs log events_12m'] = round(corr.loc['hist_12m', 'events_12m'], 2)
    checks['corr log hist_12m vs log same_month_ly'] = round(corr.loc['hist_12m', 'same_month_ly'], 2)

    # Every candidate fits on the training data without errors or warnings.
    import warnings
    for name, make in q2_candidates().items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            make().fit(table, y)
        checks[f'fit {name}: warnings'] = len(caught)

    result = pd.Series(checks, name='value')
    result.to_csv(OUT / 'q2_checks.csv')
    print(result.to_string())


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    defaults_table()
    q2_checks()
