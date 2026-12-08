"""Model Development Part II: train and tune every approach on training data only.

How to run (from the project root):
    python develop_training.py            # Q1 and Q2
    python develop_training.py --q3       # also Q3 (needs data/tornado_leadtime.csv)

Training data
    Q1 prediction  state-months January 2022 - December 2024. 2025 and 2026 are
                   kept for the Assurance backtest and are not touched here.
    Q2 inference   all events 2021-2025 (an estimate, not a forecast).
    Q3 causal      all NOAA tornadoes 2021-2025 joined to IEM lead times.

Tuning (Q1): grid search with expanding-window cross-validation. The 8 quarters
of 2023-2024 are the validation blocks; each block is predicted by a model fitted
on everything before it. Every candidate is scored with the same loss, the
Tweedie deviance with power 1.5 (our decision loss, fixed in the Problem
Definition), whatever its own training loss.

Writes to outputs/develop/: tuning results, chosen values, a CV curve, the
training table and the inference estimates.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import statsmodels
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import make_scorer, mean_tweedie_deviance
from sklearn.model_selection import GridSearchCV

# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
import models
from noaa_storm.core import STATES, load_details

OUT = Path('outputs/develop')
TRAIN_YEARS = (2022, 2024)
FLOOR = 1e-4          # USD 100: a forecast of exactly 0 has infinite Tweedie deviance

# Search spaces. Penalties on a log scale; if a best value lands on an edge, widen it.
GRIDS = {
# Search 1 (alpha 1e-5..1, power 1.2..1.9, lr 0.02..0.1, 100..400 trees, 4..16 leaves,
# k 5..200) and search 2 put best values on edges, so the ranges were widened twice.
# Power cannot go below 1 (Tweedie needs p >= 1 for a non-negative target with zeros).
    'glm_tweedie': {'m__alpha': list(np.logspace(-3, 2, 11)),
                    'm__power': [1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8]},
    'boosting_poisson': {'m__learning_rate': [0.02, 0.05, 0.1],
                         'm__max_iter': [5, 10, 25, 50, 100],
                         'm__max_leaf_nodes': [2, 3, 4, 8],
                         'm__min_samples_leaf': [5, 10, 20, 40]},
    'knn': {'m__n_neighbors': [25, 50, 100, 200, 400, 600],
            'm__weights': ['uniform', 'distance']},
}


def deviance(y, pred):
    """The decision loss: mean Tweedie deviance, power 1.5 (lower is better)."""
    return mean_tweedie_deviance(y, np.clip(pred, FLOOR, None), power=models.TWEEDIE_POWER)


def quarterly_folds(table):
    """Expanding window: validate on each quarter of 2023-2024, train on all earlier months."""
    t = table.YEAR * 12 + table.MONTH
    for year in (2023, 2024):
        for q in range(4):
            start = year * 12 + 3 * q + 1
            train = np.where(t < start)[0]
            valid = np.where((t >= start) & (t < start + 3))[0]
            yield train, valid


def save_folds(table, path):
    """Write the validation folds to a file, so anyone can check that every
    validation quarter lies after its training months (no look-ahead)."""
    rows = []
    for i, (train, valid) in enumerate(quarterly_folds(table), 1):
        tr, va = table.iloc[train], table.iloc[valid]
        rows.append({'fold': i,
                     'train_from': f'{tr.YEAR.min()}-{tr[tr.YEAR == tr.YEAR.min()].MONTH.min():02d}',
                     'train_to': f'{tr.YEAR.max()}-{tr[tr.YEAR == tr.YEAR.max()].MONTH.max():02d}',
                     'validate_from': f'{va.YEAR.min()}-{va.MONTH.min():02d}',
                     'validate_to': f'{va.YEAR.max()}-{va.MONTH.max():02d}',
                     'train_rows': len(tr), 'validation_rows': len(va)})
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Q1 prediction
# ---------------------------------------------------------------------------
def tune_q1(table):
    y = table.damage_musd
    folds = list(quarterly_folds(table))
    scorer = make_scorer(deviance, greater_is_better=False)
    candidates = models.q1_candidates()
    rows, chosen, fitted = [], {}, {}

    # Baseline: nothing to tune; its CV deviance is the bar.
    base = [deviance(y.iloc[v], candidates['baseline_state_mean']().fit(table.iloc[tr], y.iloc[tr])
                     .predict(table.iloc[v])) for tr, v in folds]
    baseline_cv = float(np.mean(base))
    rows.append({'model': 'baseline_state_mean', 'cv_deviance': baseline_cv, 'params': '{}'})

    for name, grid in GRIDS.items():
        start = time.time()
        search = GridSearchCV(candidates[name](), grid, scoring=scorer, cv=folds, n_jobs=-1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)   # checked on the final fit below
            search.fit(table, y)
        res = pd.DataFrame(search.cv_results_)
        res['cv_deviance'] = -res.mean_test_score
        res.to_csv(OUT / f'tuning_{name}.csv', index=False)
        best = {k.replace('m__', ''): (v.item() if hasattr(v, 'item') else v)
                for k, v in search.best_params_.items()}
        chosen[name] = best
        edge = [k for k, values in grid.items()
                if search.best_params_[k] in (values[0], values[-1]) and len(values) > 2]
        rows.append({'model': name, 'cv_deviance': -search.best_score_, 'params': json.dumps(best),
                     'grid_size': len(res), 'best_on_edge': ', '.join(edge) or 'no',
                     'seconds': round(time.time() - start, 1)})
        fitted[name] = search.best_estimator_            # refit on all of 2022-2024
        print(f'{name}: best {best}, CV deviance {-search.best_score_:.2f} (baseline {baseline_cv:.2f})')

    summary = pd.DataFrame(rows)
    summary['cv_skill_vs_baseline'] = 1 - summary.cv_deviance / baseline_cv
    summary.to_csv(OUT / 'tuning_summary.csv', index=False)
    (OUT / 'tuned_params.json').write_text(json.dumps(chosen, indent=2))
    return summary, chosen, fitted


def cv_curves():
    """CV deviance against the GLM penalty (at the chosen power) and against k for k-NN."""
    glm = pd.read_csv(OUT / 'tuning_glm_tweedie.csv')
    best_power = glm.loc[glm.cv_deviance.idxmin(), 'param_m__power']
    glm = glm[glm.param_m__power == best_power].sort_values('param_m__alpha')
    knn = pd.read_csv(OUT / 'tuning_knn.csv')
    glm_all = pd.read_csv(OUT / 'tuning_glm_tweedie.csv')
    by_power = glm_all.groupby('param_m__power').cv_deviance.min()
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    ax[2].plot(by_power.index, by_power.values, 'o-', color='#c0392b')
    ax[2].set(xlabel='Tweedie power p (training loss)', title='Tweedie GLM, best alpha per p')
    ax[0].semilogx(glm.param_m__alpha, glm.cv_deviance, 'o-', color='#34495e')
    ax[0].set(xlabel='GLM penalty alpha (log scale)', ylabel='CV Tweedie deviance',
              title=f'Tweedie GLM, power {best_power}')
    for w, style in [('uniform', 'o-'), ('distance', 's--')]:
        k = knn[knn.param_m__weights == w].sort_values('param_m__n_neighbors')
        ax[1].semilogx(k.param_m__n_neighbors, k.cv_deviance, style, label=w)
    ks = sorted(knn.param_m__n_neighbors.unique())
    ax[1].set_xticks(ks, [str(k) for k in ks], minor=False)
    ax[1].minorticks_off()
    ax[1].set(xlabel='neighbours k (log scale)', title='k-NN')
    ax[1].legend(title='weights')
    fig.tight_layout()
    fig.savefig(OUT / 'cv_curves.png', dpi=200)
    plt.close(fig)


def describe_fits(table, fitted):
    """Estimated parameters and optimizer checks of the tuned models (2022-2024 fit)."""
    y = table.damage_musd
    info = {}

    glm = fitted['glm_tweedie']
    m = glm[-1]
    names = glm[0].get_feature_names_out()
    coef = pd.Series(m.coef_, index=names)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        glm.fit(table, y)                                   # refit to read the warnings
    info['glm_tweedie'] = {
        'parameters': f'{len(coef) + 1} coefficients',
        'largest_state_effects': coef.filter(like='STATE').sort_values().iloc[[0, 1, -2, -1]].round(2).to_dict(),
        'month_effects': coef.filter(like='MONTH').round(2).to_dict(),
        'history_effects': coef.filter(like='hist__').round(3).to_dict(),
        'solver': 'lbfgs', 'tol': m.tol, 'max_iter': m.max_iter, 'iterations_used': int(m.n_iter_),
        'convergence_warning': any(issubclass(w.category, ConvergenceWarning) for w in caught)}

    # Alternative criteria: the same GLM fitted with other Tweedie powers and with squared
    # error (power 0, log link). The CV deviance by power is in tuning_glm_tweedie.csv.
    base_pred = glm.predict(table)
    alt = {}
    for label, power in [('tweedie_p1.5', 1.5), ('tweedie_p1.8', 1.8), ('squared_error_p0', 0.0)]:
        g = models.q1_candidates()['glm_tweedie']().set_params(m__power=power, m__alpha=m.alpha)
        g.fit(table, y)
        p = g.predict(table)
        fl_sep = (table.STATE == 'FLORIDA') & (table.MONTH == 9)
        alt[label] = {'corr_log_pred_with_tweedie': round(float(np.corrcoef(np.log(base_pred), np.log(np.clip(p, FLOOR, None)))[0, 1]), 3),
                      'median_pred_ratio': round(float(np.median(p / base_pred)), 2),
                      'florida_september_mean_pred': round(float(p[fl_sep].mean()), 1)}
    alt['tweedie_chosen'] = {'florida_september_mean_pred': round(float(base_pred[fl_sep].mean()), 1)}
    info['alternative_criterion'] = alt

    b = fitted['boosting_poisson'][-1]
    seeds = []
    for seed in (1, 2, 3):
        bb = models.q1_candidates()['boosting_poisson']().set_params(
            **{f'm__{k}': v for k, v in fitted['boosting_poisson'][-1].get_params().items()
               if k in GRIDS_KEYS['boosting_poisson']}, m__random_state=seed)
        seeds.append(bb.fit(table, y).predict(table))
    info['boosting_poisson'] = {
        'parameters': f'{b.n_iter_} trees, up to {b.max_leaf_nodes} leaves each',
        'seed': b.random_state, 'early_stopping': b.early_stopping,
        'max_abs_prediction_difference_across_seeds': float(np.max(np.ptp(np.vstack(seeds), axis=0)))}

    k = fitted['knn'][-1]
    info['knn'] = {'parameters': f'stores {k.n_samples_fit_} training state-months',
                   'optimizer': 'none (exact neighbour search)', 'algorithm': k._fit_method}
    info['baseline_state_mean'] = {'parameters': '50 state means'}
    return info


GRIDS_KEYS = {name: [k.replace('m__', '') for k in grid] for name, grid in GRIDS.items()}


# ---------------------------------------------------------------------------
# Q2 inference and Q3 causal
# ---------------------------------------------------------------------------
def fit_q2(events):
    start = time.time()
    result = models.q2_gee(events)
    table = pd.DataFrame({'theta': result.params, 'se_clustered': result.bse,
                          'ci_low': result.conf_int()[0], 'ci_high': result.conf_int()[1]})
    states = table[table.index.str.startswith('C(STATE')].copy()
    states.index = states.index.str.extract(r'\[S\.(.*)\]')[0]
    # Sum coding: the effects add up to zero, so the omitted (last) state is minus the sum.
    omitted = sorted(events.STATE.unique())[-1]
    states.loc[omitted, 'theta'] = -states.theta.sum()
    states.to_csv(OUT / 'q2_state_effects.csv')
    # How much clustering matters: robust SEs vs SEs that treat events as independent.
    naive = result.model.fit(cov_type='naive')
    ratio = (result.bse / naive.bse).filter(like='STATE')
    info = {'n_events': int(result.nobs), 'n_clusters': int(len(set(result.model.groups))),
            'iterations': int(len(result.fit_history['params'])) - 1,
            'converged': bool(result.converged) if hasattr(result, 'converged') else 'see warnings',
            'median_se_ratio_clustered_vs_naive': round(float(ratio.median()), 2),
            'seconds': round(time.time() - start, 1)}
    return states, info


def fit_q3():
    tornadoes = pd.read_csv('data/tornado_leadtime.csv')
    # Groups are always rebuilt from the minutes, so they can never disagree with them.
    tornadoes['LEAD_TIME_BIN'] = models.lead_time_bin(tornadoes.lead_time_min)
    tornadoes = tornadoes.dropna(subset=['LEAD_TIME_BIN', 'TOR_LENGTH', 'TOR_WIDTH'])
    out = {}
    for label, fn in [('naive', models.q3_naive), ('poisson_adjusted', models.q3_poisson)]:
        r = fn(tornadoes)
        lead = r.params.filter(like='LEAD_TIME_BIN')
        ci = r.conf_int().loc[lead.index]
        out[label] = {k: {'rate_ratio': round(float(np.exp(v)), 2),
                          'ci': [round(float(np.exp(ci.loc[k, 0])), 2), round(float(np.exp(ci.loc[k, 1])), 2)]}
                      for k, v in lead.items()}
        out[label]['converged'] = bool(r.converged)
    out['dml_per_minute'] = models.q3_dml(tornadoes)
    out['n_tornadoes'] = len(tornadoes)
    return out


# ---------------------------------------------------------------------------
def main(q3):
    OUT.mkdir(parents=True, exist_ok=True)
    events = load_details('data')                                     # 2021-2025
    table = models.add_history(models.state_month_table(events, STATES, 2021, 2025))
    train = table[table.YEAR.between(*TRAIN_YEARS)].reset_index(drop=True)
    print(f'Q1 training rows: {len(train)} ({TRAIN_YEARS[0]}-{TRAIN_YEARS[1]}); '
          f'scikit-learn {sklearn.__version__}, statsmodels {statsmodels.__version__}')

    save_folds(train, OUT / 'cv_folds.csv')
    summary, chosen, fitted = tune_q1(train)
    cv_curves()
    report = {'q1_tuning': summary.to_dict('records'), 'q1_fits': describe_fits(train, fitted)}

    states, q2_info = fit_q2(events)
    report['q2'] = q2_info
    print('Q2 GEE:', q2_info)
    print(states.sort_values('theta').iloc[[0, 1, 2, -3, -2, -1]].round(3))

    if q3:
        report['q3'] = fit_q3()
        (OUT / 'q3_estimates.json').write_text(json.dumps(report['q3'], indent=2))   # read by app.py
        print('Q3:', json.dumps(report['q3'], indent=1))

    (OUT / 'training_report.json').write_text(json.dumps(report, indent=2, default=str))
    print(f'Saved to {OUT}/')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--q3', action='store_true', help='also fit Q3 (needs data/tornado_leadtime.csv)')
    main(parser.parse_args().q3)
