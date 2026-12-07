"""Model Assurance, Part I: rolling-origin backtest of the frozen candidates.

Run from the project root:
    python assure_backtest.py --data data --out outputs/assure

Frozen candidates (specifications and hyperparameters fixed in Develop, never tuned here):
    Part 1, P(DAMAGE_PROPERTY > 0 | observed):
        champion   logistic regression on STATE + EVENT_TYPE + MONTH, C = 1
        challenger logistic regression on EVENT_TYPE only, C = 1
        naive      positive rate of the training years
    Part 2, log1p(damage) given damage > 0:
        champion   Ridge, alpha = 10
        challenger Lasso, alpha = 0.01
        naive      training median of log1p(damage)

Design: expanding window. For each origin year t the models are refitted on
2021..t-1 with the fixed hyperparameters and evaluated on year t
(t = 2022..2025). 2026 (January-August in the 19 Nov 2026 NOAA release) is the
final hold-out: never used in Develop, opened once, and compared with the same
months of earlier years. Keep only one version of each year's file in --data.

The thresholds in TEST_PLAN are the test register. Write them down before the
first run and do not change them after seeing results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from noaa_storm.core import load_details

SEED = 42
N_BOOT = 500
HONEST_ORIGINS = [2022, 2023, 2024, 2025]
PROVISIONAL_ORIGINS = [2026]  # final hold-out, January-August only
EPS = 1e-15

# ---------------------------------------------------------------------------
# Test register: (green_if, amber_if) rules; anything else is red.
# Fixed before results are seen. Edit only before the first run.
# ---------------------------------------------------------------------------
TEST_PLAN = {
    'T01': {'question': 'Champion beats naive benchmark (log-loss skill)',
            'green': '>= 0.20', 'amber': '0.10 to 0.20', 'red': '< 0.10'},
    'T02': {'question': 'Champion vs challenger: paired episode bootstrap of log-loss difference',
            'green': 'CI excludes 0 and relative gain >= 1%', 'amber': 'CI excludes 0, gain < 1%',
            'red': 'CI includes 0'},
    'T03': {'question': 'Calibration in the large, |mean p - observed rate| (worst year)',
            'green': '< 0.01', 'amber': '0.01 to 0.03', 'red': '> 0.03'},
    'T04': {'question': 'Calibration slope (worst year)',
            'green': '0.9 to 1.1', 'amber': '0.8 to 1.2', 'red': 'outside 0.8 to 1.2'},
    'T05': {'question': 'Stability: T01 skill in every backtest year (2022-2025)',
            'green': 'all years green', 'amber': 'one year amber, none red', 'red': 'any year red'},
    'T06': {'question': 'Segment bias (event type top 10 + census region), Holm-corrected, |bias| > 3 pp',
            'green': '0 segments', 'amber': '1 to 2 segments', 'red': '3 or more'},
    'T07': {'question': 'Input drift: PSI of event-type and state mix (worst)',
            'green': '< 0.10', 'amber': '0.10 to 0.25', 'red': '> 0.25'},
    'T08': {'question': 'Part 2: Ridge skill vs naive median on squared error of log1p(damage)',
            'green': '>= 0.15', 'amber': '0.05 to 0.15', 'red': '< 0.05'},
}

REGION = {}
for _region, _states in {
    'Northeast': ['CONNECTICUT', 'MAINE', 'MASSACHUSETTS', 'NEW HAMPSHIRE', 'RHODE ISLAND', 'VERMONT',
                  'NEW JERSEY', 'NEW YORK', 'PENNSYLVANIA'],
    'Midwest': ['ILLINOIS', 'INDIANA', 'MICHIGAN', 'OHIO', 'WISCONSIN', 'IOWA', 'KANSAS', 'MINNESOTA',
                'MISSOURI', 'NEBRASKA', 'NORTH DAKOTA', 'SOUTH DAKOTA'],
    'South': ['DELAWARE', 'FLORIDA', 'GEORGIA', 'MARYLAND', 'NORTH CAROLINA', 'SOUTH CAROLINA', 'VIRGINIA',
              'WEST VIRGINIA', 'ALABAMA', 'KENTUCKY', 'MISSISSIPPI', 'TENNESSEE', 'ARKANSAS', 'LOUISIANA',
              'OKLAHOMA', 'TEXAS'],
    'West': ['ARIZONA', 'COLORADO', 'IDAHO', 'MONTANA', 'NEVADA', 'NEW MEXICO', 'UTAH', 'WYOMING', 'ALASKA',
             'CALIFORNIA', 'HAWAII', 'OREGON', 'WASHINGTON'],
}.items():
    for _s in _states:
        REGION[_s] = _region


# ---------------------------------------------------------------------------
# Frozen candidates
# ---------------------------------------------------------------------------
def _encoder(cols):
    return ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cols)])


def _X(d, cols):
    return d[cols].astype(str)


class NaiveRate:
    """Predicts the training positive rate for every case."""
    cols = []

    def fit(self, X, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


class NaiveMedian:
    cols = []

    def fit(self, X, y):
        self.m_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)


def part1_candidates():
    full = ['STATE', 'EVENT_TYPE', 'MONTH']
    return {
        'champion_logit_full': (full, lambda: Pipeline([
            ('prep', _encoder(full)),
            ('m', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs'))])),
        'challenger_logit_type': (['EVENT_TYPE'], lambda: Pipeline([
            ('prep', _encoder(['EVENT_TYPE'])),
            ('m', LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs'))])),
        'naive_rate': ([], NaiveRate),
    }


def part2_candidates():
    full = ['STATE', 'EVENT_TYPE', 'MONTH']
    return {
        'champion_ridge': (full, lambda: Pipeline([('prep', _encoder(full)), ('m', Ridge(alpha=10.0))])),
        'challenger_lasso': (full, lambda: Pipeline([('prep', _encoder(full)),
                                                     ('m', Lasso(alpha=0.01, max_iter=5000))])),
        'naive_median': ([], NaiveMedian),
    }


# ---------------------------------------------------------------------------
# Metrics and checks
# ---------------------------------------------------------------------------
def unit_log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration_slope_intercept(y, p):
    """Logistic recalibration: logit P(y=1) = a + b * logit(p). Unpenalised."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(penalty=None, max_iter=1000).fit(z, y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def episode_bootstrap(groups, values_fn, n_boot=N_BOOT, seed=SEED):
    """Resample whole episodes with replacement; values_fn(idx) returns a statistic."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    members = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array).to_list()
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        out.append(values_fn(idx))
    return np.array(out)


def psi(train_cat, test_cat, floor=1e-4):
    a = train_cat.value_counts(normalize=True)
    b = test_cat.value_counts(normalize=True)
    idx = a.index.union(b.index)
    a = a.reindex(idx, fill_value=0).clip(lower=floor)
    b = b.reindex(idx, fill_value=0).clip(lower=floor)
    return float(((b - a) * np.log(b / a)).sum())


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def light(value, green, amber, higher_is_better=True):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 'n/a'
    if higher_is_better:
        return 'green' if value >= green else 'amber' if value >= amber else 'red'
    return 'green' if value < green else 'amber' if value <= amber else 'red'


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def prepare(data):
    d = load_details(data, last_year=max(PROVISIONAL_ORIGINS))
    d['MONTH'] = d['MONTH'].astype(int)
    d['REGION'] = d['STATE'].map(REGION)
    d['GROUP'] = d['YEAR'].astype(str) + '_' + d['EPISODE_ID'].astype(str)
    return d


def run_part1(known, origins):
    rows, preds = [], []
    for t in origins:
        tr, te = known[known.YEAR < t], known[known.YEAR == t]
        if tr.empty or te.empty:
            continue
        ytr = tr.damage_usd.gt(0).astype(int).to_numpy()
        yte = te.damage_usd.gt(0).astype(int).to_numpy()
        out = te[['YEAR', 'STATE', 'EVENT_TYPE', 'MONTH', 'REGION', 'GROUP']].copy()
        out['y'] = yte
        for name, (cols, make) in part1_candidates().items():
            model = make().fit(_X(tr, cols) if cols else tr[[]], ytr)
            p = model.predict_proba(_X(te, cols) if cols else te[[]])[:, 1]
            out[f'p_{name}'] = p
            slope, intercept = calibration_slope_intercept(yte, p) if name != 'naive_rate' else (np.nan, np.nan)
            rows.append({'origin': t, 'model': name, 'n_train': len(tr), 'n_test': len(te),
                         'positive_rate': yte.mean(), 'mean_pred': p.mean(),
                         'log_loss': log_loss(yte, np.clip(p, EPS, 1 - EPS), labels=[0, 1]),
                         'brier': brier_score_loss(yte, p),
                         'roc_auc': roc_auc_score(yte, p) if len(np.unique(p)) > 1 else 0.5,
                         'calib_in_large': p.mean() - yte.mean(),
                         'calib_slope': slope, 'calib_intercept': intercept})
        preds.append(out)
    metrics = pd.DataFrame(rows)
    naive_ll = metrics[metrics.model == 'naive_rate'].set_index('origin').log_loss
    metrics['skill_vs_naive'] = 1 - metrics.log_loss / metrics.origin.map(naive_ll)
    return metrics, (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())


def run_part2(d, origins):
    pos = d[d.damage_usd.gt(0)].copy()
    rows = []
    for t in origins:
        tr, te = pos[pos.YEAR < t], pos[pos.YEAR == t]
        if tr.empty or te.empty:
            continue
        ytr, yte = np.log1p(tr.damage_usd.to_numpy()), np.log1p(te.damage_usd.to_numpy())
        for name, (cols, make) in part2_candidates().items():
            model = make().fit(_X(tr, cols) if cols else tr[[]], ytr)
            pred = model.predict(_X(te, cols) if cols else te[[]])
            rows.append({'origin': t, 'model': name, 'n_train': len(tr), 'n_test': len(te),
                         'mse_log1p': float(np.mean((yte - pred) ** 2)),
                         'mae_log1p': float(np.mean(np.abs(yte - pred))),
                         'bias_log1p': float(np.mean(pred - yte))})
    m = pd.DataFrame(rows)
    if not m.empty:
        naive = m[m.model == 'naive_median'].set_index('origin').mse_log1p
        m['skill_vs_naive'] = 1 - m.mse_log1p / m.origin.map(naive)
    return m


def paired_comparison(preds, a='champion_logit_full', b='challenger_logit_type'):
    y = preds.y.to_numpy()
    la, lb = unit_log_loss(y, preds[f'p_{a}'].to_numpy()), unit_log_loss(y, preds[f'p_{b}'].to_numpy())
    diff = lb - la  # positive means the champion is better
    boot = episode_bootstrap(preds.GROUP.to_numpy(), lambda idx: diff[idx].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'champion': a, 'challenger': b, 'mean_ll_champion': la.mean(), 'mean_ll_challenger': lb.mean(),
            'mean_diff': diff.mean(), 'ci_low': lo, 'ci_high': hi, 'relative_gain': diff.mean() / lb.mean()}


def segment_bias(preds, model='champion_logit_full', threshold=0.03):
    rows = []
    top_types = preds.EVENT_TYPE.value_counts().head(10).index
    segs = [('EVENT_TYPE', s) for s in top_types] + [('REGION', s) for s in preds.REGION.dropna().unique()]
    y_all, p_all, g_all = preds.y.to_numpy(), preds[f'p_{model}'].to_numpy(), preds.GROUP.to_numpy()
    for col, val in segs:
        mask = (preds[col] == val).to_numpy()
        y, p, g = y_all[mask], p_all[mask], g_all[mask]
        bias = p.mean() - y.mean()
        boot = episode_bootstrap(g, lambda idx: p[idx].mean() - y[idx].mean(), n_boot=300)
        # two-sided bootstrap p-value for H0: |bias| <= threshold
        excess = np.abs(boot) - threshold
        pval = float(min(1.0, 2 * min((excess <= 0).mean(), (excess > 0).mean()))) if abs(bias) > threshold else 1.0
        rows.append({'segment_type': col, 'segment': val, 'n': int(mask.sum()), 'observed': y.mean(),
                     'predicted': p.mean(), 'bias': bias, 'ci_low': np.percentile(boot, 2.5),
                     'ci_high': np.percentile(boot, 97.5), 'p_value': pval})
    out = pd.DataFrame(rows)
    out['p_holm'] = holm(out.p_value) if len(out) else []
    out['flag'] = (out.bias.abs() > threshold) & (out.p_holm < 0.05)
    return out


def directional_checks(known, train_until):
    """Sense checks on the champion fitted on data before train_until."""
    cols = ['STATE', 'EVENT_TYPE', 'MONTH']
    tr = known[known.YEAR < train_until]
    model = part1_candidates()['champion_logit_full'][1]().fit(_X(tr, cols), tr.damage_usd.gt(0).astype(int))
    rows = []
    states = sorted(tr.STATE.unique())
    # 1) Event-type ordering within each state and month: Tornado and Thunderstorm Wind above Heat and Drought.
    for hi_type in ['Tornado', 'Thunderstorm Wind']:
        for lo_type in ['Heat', 'Drought']:
            if hi_type not in set(tr.EVENT_TYPE) or lo_type not in set(tr.EVENT_TYPE):
                continue
            grid = pd.DataFrame([(s, m) for s in states for m in range(1, 13)], columns=['STATE', 'MONTH'])
            ph = model.predict_proba(_X(grid.assign(EVENT_TYPE=hi_type), cols))[:, 1]
            pl = model.predict_proba(_X(grid.assign(EVENT_TYPE=lo_type), cols))[:, 1]
            rows.append({'check': f'P({hi_type}) > P({lo_type})', 'cases': len(grid),
                         'share_wrong_way': float((ph <= pl).mean())})
    # 2) Seasonality: Thunderstorm Wind in May vs January, Plains/Midwest states.
    plains = [s for s in ['KANSAS', 'NEBRASKA', 'OKLAHOMA', 'IOWA', 'MISSOURI', 'SOUTH DAKOTA', 'NORTH DAKOTA']
              if s in states]
    if plains and 'Thunderstorm Wind' in set(tr.EVENT_TYPE):
        g = pd.DataFrame({'STATE': plains, 'EVENT_TYPE': 'Thunderstorm Wind'})
        p5 = model.predict_proba(_X(g.assign(MONTH=5), cols))[:, 1]
        p1 = model.predict_proba(_X(g.assign(MONTH=1), cols))[:, 1]
        rows.append({'check': 'Thunderstorm Wind: P(May) vs P(January), Plains states (report direction)',
                     'cases': len(g), 'share_wrong_way': float((p5 < p1).mean())})
    return pd.DataFrame(rows)


def drift(known, origins):
    rows = []
    for t in origins:
        tr, te = known[known.YEAR < t], known[known.YEAR == t]
        if tr.empty or te.empty:
            continue
        rows.append({'origin': t, 'psi_event_type': psi(tr.EVENT_TYPE, te.EVENT_TYPE),
                     'psi_state': psi(tr.STATE, te.STATE), 'psi_month': psi(tr.MONTH, te.MONTH)})
    return pd.DataFrame(rows)


def register(m1_honest, comp, seg, dr, m2_honest):
    champ = m1_honest[m1_honest.model == 'champion_logit_full']
    res = {}
    pooled = 1 - champ.log_loss.mul(champ.n_test).sum() / \
        m1_honest[m1_honest.model == 'naive_rate'].log_loss.mul(champ.n_test.values).sum()
    res['T01'] = (pooled, light(pooled, 0.20, 0.10))
    if comp['ci_low'] > 0:
        res['T02'] = (comp['relative_gain'], 'green' if comp['relative_gain'] >= 0.01 else 'amber')
    else:
        res['T02'] = (comp['relative_gain'], 'red')
    worst_cil = champ.calib_in_large.abs().max()
    res['T03'] = (worst_cil, light(worst_cil, 0.01, 0.03, higher_is_better=False))
    worst_slope = champ.calib_slope.iloc[(champ.calib_slope - 1).abs().argmax()]
    dev = abs(worst_slope - 1)
    res['T04'] = (worst_slope, 'green' if dev <= 0.1 else 'amber' if dev <= 0.2 else 'red')
    yearly = [light(s, 0.20, 0.10) for s in champ.skill_vs_naive]
    t05 = 'red' if 'red' in yearly else 'amber' if yearly.count('amber') == 1 else \
        'red' if yearly.count('amber') > 1 else 'green'
    res['T05'] = (', '.join(f'{o}:{s:.3f}' for o, s in zip(champ.origin, champ.skill_vs_naive)), t05)
    nflag = int(seg.flag.sum())
    res['T06'] = (nflag, 'green' if nflag == 0 else 'amber' if nflag <= 2 else 'red')
    worst_psi = float(dr[['psi_event_type', 'psi_state']].max().max()) if not dr.empty else np.nan
    res['T07'] = (worst_psi, light(worst_psi, 0.10, 0.25, higher_is_better=False))
    ridge = m2_honest[m2_honest.model == 'champion_ridge']
    naive2 = m2_honest[m2_honest.model == 'naive_median']
    s2 = 1 - ridge.mse_log1p.mul(ridge.n_test).sum() / naive2.mse_log1p.mul(naive2.n_test.values).sum() \
        if not ridge.empty else np.nan
    res['T08'] = (s2, light(s2, 0.15, 0.05))
    rows = []
    for tid, spec in TEST_PLAN.items():
        val, col = res[tid]
        rows.append({'id': tid, 'question': spec['question'], 'green': spec['green'], 'amber': spec['amber'],
                     'red': spec['red'], 'result': val if isinstance(val, str) else round(float(val), 4),
                     'light': col})
    return pd.DataFrame(rows)


def plots(m1, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, g in m1.groupby('model'):
        ax[0].plot(g.origin, g.log_loss, marker='o', label=name)
        if name != 'naive_rate':
            ax[1].plot(g.origin, g.skill_vs_naive, marker='o', label=name)
    ax[0].set(title='Log loss by test year (lower is better)', xlabel='Test year', ylabel='Log loss')
    ax[1].axhline(0.20, ls='--', color='green', lw=1)
    ax[1].axhline(0.10, ls='--', color='orange', lw=1)
    ax[1].set(title='Skill vs naive benchmark', xlabel='Test year', ylabel='1 - LL / LL_naive')
    for a in ax:
        a.set_xticks(sorted(m1.origin.unique()))
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'part1_by_year.png', dpi=150)
    plt.close(fig)


def main(data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = prepare(data)
    known = d[d.damage_usd.notna()].copy()
    origins = HONEST_ORIGINS + PROVISIONAL_ORIGINS
    m1, preds = run_part1(known, origins)
    m1['status'] = np.where(m1.origin.isin(HONEST_ORIGINS), 'honest', 'final hold-out 2026 (Jan-Aug)')
    m2 = run_part2(d, origins)
    if not m2.empty:
        m2['status'] = np.where(m2.origin.isin(HONEST_ORIGINS), 'honest', 'final hold-out 2026 (Jan-Aug)')
    honest_preds = preds[preds.YEAR.isin(HONEST_ORIGINS)]
    comp = paired_comparison(honest_preds)
    seg = segment_bias(honest_preds)
    dr = drift(known, origins)
    dirs = directional_checks(known, train_until=max(HONEST_ORIGINS))
    reg = register(m1[m1.status == 'honest'], comp, seg, dr[dr.origin.isin(HONEST_ORIGINS)],
                   m2[m2.status == 'honest'] if not m2.empty else m2)

    m1.to_csv(out / 'part1_metrics_by_origin.csv', index=False)
    m2.to_csv(out / 'part2_metrics_by_origin.csv', index=False)
    pd.DataFrame([comp]).to_csv(out / 'part1_champion_vs_challenger.csv', index=False)
    seg.to_csv(out / 'part1_segment_bias.csv', index=False)
    dr.to_csv(out / 'drift_psi.csv', index=False)
    dirs.to_csv(out / 'directional_checks.csv', index=False)
    reg.to_csv(out / 'test_register.csv', index=False)
    plots(m1, out)
    import sklearn, platform
    (out / 'run_info.json').write_text(json.dumps({
        'seed': SEED, 'n_boot': N_BOOT, 'honest_origins': HONEST_ORIGINS,
        'provisional_origins': PROVISIONAL_ORIGINS, 'python': platform.python_version(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scikit_learn': sklearn.__version__}, indent=2))

    pd.set_option('display.width', 160)
    print(m1.round(4).to_string(index=False))
    print(m2.round(4).to_string(index=False))
    print(pd.DataFrame([comp]).round(5).to_string(index=False))
    print(dirs.to_string(index=False))
    print(reg[['id', 'result', 'light']].to_string(index=False))
    print('Saved to', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', default='outputs/assure')
    a = parser.parse_args()
    main(a.data, a.out)
