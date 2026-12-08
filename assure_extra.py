"""Model Assurance Part I, added checks (run after assure_q1.py).

How to run (from the project root):
    python assure_q1.py        # the backtest and the test register (first)
    python assure_extra.py     # the checks below; reads outputs/assure_q1/predictions.csv

Q1 (prediction)
    1. Training error, random 5-fold CV and the time-ordered validation score
       from Model Development II, next to the test error (winner's curse).
    2. Diebold-Mariano tests on the monthly loss differences, Newey-West
       standard errors, Holm correction over the three comparisons.
    3. Is the difference worth it? The same forecasts scored in USD
       (absolute error per state-month).
Q3 (causal; predictive accuracy cannot rank these)
    4. Do the estimators agree? Poisson GLM with lead time in minutes vs DML.
    5. Placebo: lead time shuffled within forecast office (effect must be 0),
       and property damage as an outcome warnings cannot prevent.
    6. Robustness value (Cinelli & Hazlett 2020): how strong a hidden
       confounder would have to be to explain the DML effect away.

Libraries: pandas, numpy, scikit-learn, statsmodels, scipy. Seed 42.
Outputs: outputs/assure_q1/extra_*.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests

# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
import models
from assure_q1 import BENCHMARK, CHAMPION, CHALLENGERS, deviance, unit_deviance
from noaa_storm.core import STATES, load_details

OUT = Path('outputs/assure_q1')
SEED = 42
NAMES = [BENCHMARK, CHAMPION] + CHALLENGERS
# Time-ordered CV deviance of each winner, from Model Development II (develop_training.py).
VALIDATION = {BENCHMARK: 92.2, CHAMPION: 23.85, 'boosting_poisson': 23.22, 'knn': 23.82}


# ---------------------------------------------------------------------------
# Q1
# ---------------------------------------------------------------------------
def error_table(preds):
    """Training error, random 5-fold CV, time-ordered validation and test error."""
    events = load_details('data')
    table = models.add_history(models.state_month_table(events, STATES, 2021, 2025))
    train = table[table.YEAR.between(2022, 2024)].reset_index(drop=True)
    y = train.damage_musd
    rows = []
    for name in NAMES:
        make = models.q1_candidates()[name]
        fit_all = make().fit(train, y)
        random_cv = [deviance(y.iloc[v], make().fit(train.iloc[t], y.iloc[t]).predict(train.iloc[v]))
                     for t, v in KFold(5, shuffle=True, random_state=SEED).split(train)]
        rows.append({'model': name,
                     'training': deviance(y, fit_all.predict(train)),
                     'random_5fold_cv': float(np.mean(random_cv)),
                     'time_cv_develop': VALIDATION[name],
                     'test_backtest': deviance(preds.damage_musd, preds[name])})
    return pd.DataFrame(rows)


def diebold_mariano(preds):
    """DM test per pair on monthly mean loss differences (d > 0: champion better).
    Newey-West SE with 2 lags; t distribution with n-1 df (Harvey et al. 1997)."""
    month = preds.YEAR * 12 + preds.MONTH
    champ = unit_deviance(preds.damage_musd.to_numpy(), preds[CHAMPION].to_numpy())
    rows = []
    for other in [BENCHMARK] + CHALLENGERS:
        d = pd.Series(unit_deviance(preds.damage_musd.to_numpy(), preds[other].to_numpy()) - champ)
        d = d.groupby(month.to_numpy()).mean()
        fit = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type='HAC', cov_kwds={'maxlags': 2})
        t = float(fit.params[0] / fit.bse[0])
        rows.append({'champion_vs': other, 'mean_diff': float(d.mean()), 'dm_stat': t,
                     'p_value': float(2 * stats.t.sf(abs(t), len(d) - 1))})
    out = pd.DataFrame(rows)
    out['p_holm'] = multipletests(out.p_value, method='holm')[1]
    return out


def in_dollars(preds):
    """Mean absolute error per state-month in USD millions, and the total over the test."""
    rows = []
    for name in NAMES:
        err = (preds.damage_musd - preds[name]).abs()
        rows.append({'model': name, 'mae_musd': err.mean(), 'median_ae_musd': err.median(),
                     'total_abs_error_musd': err.sum(), 'total_forecast_musd': preds[name].sum()})
    out = pd.DataFrame(rows)
    out.loc[len(out)] = {'model': 'observed', 'total_forecast_musd': preds.damage_musd.sum()}
    return out


# ---------------------------------------------------------------------------
# Q3
# ---------------------------------------------------------------------------
def load_q3():
    t = pd.read_csv('data/tornado_leadtime.csv')
    t['LEAD_TIME_BIN'] = models.lead_time_bin(t.lead_time_min)
    return t.dropna(subset=['lead_time_min', 'TOR_LENGTH', 'TOR_WIDTH']).reset_index(drop=True)


def robustness_value(t_stat, dof, alpha=0.05):
    """Cinelli & Hazlett (2020). RV: share of residual variance a confounder must
    explain, of both treatment and outcome, to bring the estimate to 0 (rv) or to
    make it not significant at alpha (rv_alpha)."""
    f = abs(t_stat) / np.sqrt(dof)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    f_crit = stats.t.ppf(1 - alpha / 2, dof - 1) / np.sqrt(dof - 1)
    fa = max(f - f_crit, 0)
    rv_alpha = 0.5 * (np.sqrt(fa ** 4 + 4 * fa ** 2) - fa ** 2)
    return float(rv), float(rv_alpha)


def q3_checks():
    t = load_q3()
    mean_cas = t.CASUALTIES.mean()
    out = {'n': len(t), 'mean_casualties': mean_cas}

    # 4. Agreement: Poisson GLM with lead time in minutes (same controls) vs DML
    pois = smf.glm(f'CASUALTIES ~ lead_time_min + {models.Q3_CONTROLS}', data=t,
                   family=sm.families.Poisson()).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(t.EPISODE_ID)[0]})
    b, se = pois.params['lead_time_min'], pois.bse['lead_time_min']
    out['poisson_pct_per_min'] = [100 * (np.exp(v) - 1) for v in (b, b - 1.96 * se, b + 1.96 * se)]
    dml = models.q3_dml(t)
    out['dml_theta'], out['dml_se'] = dml['theta'], dml['se']
    out['dml_pct_per_min'] = [100 * v / mean_cas for v in
                              (dml['theta'], dml['theta'] - 1.96 * dml['se'], dml['theta'] + 1.96 * dml['se'])]

    # 5a. Placebo treatment: shuffle lead time within office -> no effect expected
    rng = np.random.default_rng(SEED)
    shuffled = t.copy()
    shuffled['lead_time_min'] = t.groupby('WFO').lead_time_min.transform(lambda s: rng.permutation(s.to_numpy()))
    out['placebo_shuffled'] = models.q3_dml(shuffled)

    # 5b. Placebo outcome: property damage (USD m). Warnings save people, not buildings,
    #     so a clear "effect" here would point to confounding left in the controls.
    events = load_details('data')
    damage = events.drop_duplicates('EVENT_ID').set_index('EVENT_ID').damage_usd / 1e6
    d = t.assign(CASUALTIES=t.EVENT_ID.map(damage)).dropna(subset=['CASUALTIES']).reset_index(drop=True)
    res = models.q3_dml(d)
    out['placebo_damage'] = {**res, 'n': len(d), 'mean_musd': float(d.CASUALTIES.mean()),
                             'pct_per_min': 100 * res['theta'] / d.CASUALTIES.mean()}

    # 6. Robustness value of the DML estimate
    out['rv'], out['rv_alpha05'] = robustness_value(dml['theta'] / dml['se'], len(t) - 1)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(OUT / 'predictions.csv')
    pd.set_option('display.width', 160)

    errors = error_table(preds)
    errors.to_csv(OUT / 'extra_error_table.csv', index=False)
    print(errors.round(2).to_string(index=False))

    dm = diebold_mariano(preds)
    dm.to_csv(OUT / 'extra_diebold_mariano.csv', index=False)
    print(dm.round(3).to_string(index=False))

    usd = in_dollars(preds)
    usd.to_csv(OUT / 'extra_usd.csv', index=False)
    print(usd.round(1).to_string(index=False))

    q3 = q3_checks()
    (OUT / 'extra_q3_checks.json').write_text(json.dumps(q3, indent=1, default=float))
    print(json.dumps(q3, indent=1, default=float))


if __name__ == '__main__':
    main()
