"""Model Assurance Part I: backtest of the frozen Q1 candidates (state x month).

How to run (from the project root):
    python assure_q1.py

Design
    Frozen candidates: models.q1_candidates() with the settings in models.TUNED
    (chosen in Model Development II on 2022-2024 only; not changed here).
    Rolling origin, one month ahead, as the model would be used: for every
    month from January 2025 to August 2026, refit each model on all state-months
    before it and forecast the 50 states for that month.
        2025         backtest year (not used to fit or tune in Develop)
        2026 Jan-Aug final hold-out (opened once)
    Loss: Tweedie deviance, power 1.5 (the decision loss), forecasts floored at USD 100.

The test register (TEST_PLAN) was written before the first run.
Outputs: outputs/assure_q1/
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_tweedie_deviance
from statsmodels.stats.diagnostic import acorr_ljungbox

# Make src/ importable even if `pip install -e .` did not stick (common on macOS).
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'src'))
import models
from noaa_storm.core import STATES, load_details

OUT = Path('outputs/assure_q1')
CHAMPION, BENCHMARK = 'glm_tweedie', 'baseline_state_mean'
CHALLENGERS = ['boosting_poisson', 'knn']
LAST_MONTH_2026 = 8          # the 19 Nov 2026 NOAA release covers January-August
FLOOR = 1e-4
N_BOOT, SEED = 2000, 42

# ---------------------------------------------------------------------------
# Test register: written before any result was seen. Do not edit after the run.
# ---------------------------------------------------------------------------
TEST_PLAN = [
    ('T01', 'Champion beats the benchmark', 'deviance skill vs state average, all origins',
     '>= 0.20', '0.05 to 0.20', '< 0.05', 'red: back to Develop'),
    ('T02', 'Is a challenger really better?', 'paired deviance difference, bootstrap by origin month, 95% CI',
     'no challenger significantly better', 'a challenger better, gain < 5%', 'a challenger better, gain >= 5%',
     'red: challenger becomes champion'),
    ('T03', 'Stable over time', 'share of origin months where champion beats benchmark',
     '>= 70%', '50 to 70%', '< 50%', 'amber/red: look for the months that fail'),
    ('T04', 'Right level each year', 'predicted / observed total damage, per test year',
     '0.67 to 1.5', '0.5 to 2', 'outside 0.5 to 2', 'red: recalibrate the intercept'),
    ('T05', 'Right spread', 'calibration slope: Poisson GLM of y on log forecast',
     '0.8 to 1.2', '0.6 to 1.4', 'outside 0.6 to 1.4', 'red: forecasts too extreme or too flat'),
    ('T06', 'No region systematically off', 'regions with predicted / observed outside 0.5 to 2',
     '0', '1', '2 or more', 'amber/red: add region x month terms'),
    ('T07', 'Errors not autocorrelated', 'Ljung-Box, lag 3, on monthly national Pearson residuals',
     'p >= 0.05', '0.01 to 0.05', 'p < 0.01', 'red: add a time component'),
    ('T08', 'Reacts in the right direction', 'more events in last 12 months -> higher forecast; '
     'September > January for Gulf states', 'both hold', 'one fails', 'both fail', 'red: inspect the inputs'),
]
GULF = ['TEXAS', 'LOUISIANA', 'MISSISSIPPI', 'ALABAMA', 'FLORIDA']


def deviance(y, pred):
    return mean_tweedie_deviance(y, np.clip(pred, FLOOR, None), power=models.TWEEDIE_POWER)


def unit_deviance(y, mu, p=models.TWEEDIE_POWER):
    """Tweedie deviance of each single case, so cases can be compared in pairs."""
    mu = np.clip(mu, FLOOR, None)
    return 2 * (np.power(y, 2 - p) / ((1 - p) * (2 - p)) - y * np.power(mu, 1 - p) / (1 - p)
                + np.power(mu, 2 - p) / (2 - p))


def light(value, green, amber, higher_is_better=True):
    if higher_is_better:
        return 'green' if value >= green else 'amber' if value >= amber else 'red'
    return 'green' if value <= green else 'amber' if value <= amber else 'red'


# ---------------------------------------------------------------------------
def build_table():
    events = load_details('data', last_year=2026)
    table = models.add_history(models.state_month_table(events, STATES, 2021, 2026))
    keep = (table.YEAR < 2026) | (table.MONTH <= LAST_MONTH_2026)   # Sep-Dec 2026 not published yet
    return table[keep].reset_index(drop=True)


def backtest(table):
    t = table.YEAR * 12 + table.MONTH
    origins = sorted(t[t >= 2025 * 12 + 1].unique())
    rows = []
    for origin in origins:
        train, test = table[t < origin], table[t == origin]
        out = test[['STATE', 'YEAR', 'MONTH', 'damage_musd']].copy()
        for name, make in models.q1_candidates().items():
            out[name] = make().fit(train, train.damage_musd).predict(test)
        rows.append(out)
    preds = pd.concat(rows, ignore_index=True)
    preds['REGION'] = preds.STATE.map(models.REGION)
    preds['sample'] = np.where(preds.YEAR == 2026, 'holdout_2026', 'backtest_2025')
    return preds


def run_tests(preds):
    names = [BENCHMARK, CHAMPION] + CHALLENGERS
    y = preds.damage_musd.to_numpy()
    results = {}

    # Deviance per origin month and model (the error as a distribution).
    by_month = preds.groupby(['YEAR', 'MONTH']).apply(
        lambda g: pd.Series({n: deviance(g.damage_musd, g[n]) for n in names}), include_groups=False)
    by_month.to_csv(OUT / 'deviance_by_month.csv')
    by_sample = preds.groupby('sample').apply(
        lambda g: pd.Series({n: deviance(g.damage_musd, g[n]) for n in names}), include_groups=False)
    by_sample.loc['all'] = {n: deviance(y, preds[n]) for n in names}
    by_sample.to_csv(OUT / 'deviance_by_sample.csv')

    # T01 skill, with a bootstrap CI over origin months
    month_id = (preds.YEAR * 12 + preds.MONTH).to_numpy()
    months = np.unique(month_id)
    rng = np.random.default_rng(SEED)
    dev_c = pd.Series(unit_deviance(y, preds[CHAMPION].to_numpy())).groupby(month_id).sum().to_numpy()
    dev_b = pd.Series(unit_deviance(y, preds[BENCHMARK].to_numpy())).groupby(month_id).sum().to_numpy()
    skill = 1 - dev_c.sum() / dev_b.sum()
    boot = [1 - dev_c[i].sum() / dev_b[i].sum() for i in rng.integers(0, len(months), (N_BOOT, len(months)))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    results['T01'] = (f'{skill:.2f} [{lo:.2f}, {hi:.2f}]', light(skill, 0.20, 0.05))

    # T02 paired comparison, bootstrap over origin months (cases in one month are related)
    champ_dev = unit_deviance(y, preds[CHAMPION].to_numpy())
    comparison = []
    worst = 'green'
    for ch in CHALLENGERS:
        diff = unit_deviance(y, preds[ch].to_numpy()) - champ_dev      # > 0: champion better
        per_month = pd.Series(diff).groupby(month_id).sum().reindex(months).to_numpy()
        counts = pd.Series(1, index=month_id).groupby(level=0).sum().reindex(months).to_numpy()
        boot = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(months), len(months))
            boot.append(per_month[pick].sum() / counts[pick].sum())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        gain = -diff.mean() / champ_dev.mean()                           # challenger's relative gain
        better = hi < 0
        status = 'green' if not better else ('amber' if gain < 0.05 else 'red')
        worst = max(worst, status, key=['green', 'amber', 'red'].index)
        comparison.append({'challenger': ch, 'mean_diff': diff.mean(), 'ci_low': lo, 'ci_high': hi,
                           'challenger_gain': gain, 'status': status})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(OUT / 'champion_vs_challengers.csv', index=False)
    results['T02'] = ('; '.join(f"{r.challenger}: diff {r.mean_diff:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]"
                                for r in comparison.itertuples()), worst)

    # T03 stability
    share = float((by_month[CHAMPION] < by_month[BENCHMARK]).mean())
    results['T03'] = (f'{share:.0%} of {len(by_month)} months', light(share, 0.70, 0.50))

    # T04 level per test year
    ratio = preds.groupby('sample').apply(lambda g: g[CHAMPION].sum() / g.damage_musd.sum(), include_groups=False)
    status = 'green' if ratio.between(0.67, 1.5).all() else 'amber' if ratio.between(0.5, 2).all() else 'red'
    results['T04'] = ('; '.join(f'{k}: {v:.2f}' for k, v in ratio.items()), status)

    # T05 calibration slope: log E[y] = a + b log(forecast)
    x = sm.add_constant(np.log(np.clip(preds[CHAMPION], FLOOR, None)))
    slope = float(sm.GLM(y, x, family=sm.families.Poisson()).fit().params.iloc[1])
    results['T05'] = (round(slope, 2), 'green' if 0.8 <= slope <= 1.2 else 'amber' if 0.6 <= slope <= 1.4 else 'red')

    # T06 regions
    reg = preds.groupby('REGION').apply(lambda g: g[CHAMPION].sum() / g.damage_musd.sum(), include_groups=False)
    reg.to_csv(OUT / 'region_ratio.csv')
    off = int((~reg.between(0.5, 2)).sum())
    results['T06'] = ('; '.join(f'{k}: {v:.2f}' for k, v in reg.items()), 'green' if off == 0 else 'amber' if off == 1 else 'red')

    # T07 residual autocorrelation of the national monthly Pearson residual (variance ~ mu^p)
    pearson = (y - preds[CHAMPION]) / np.sqrt(np.power(np.clip(preds[CHAMPION], FLOOR, None), models.TWEEDIE_POWER))
    monthly = pd.Series(pearson.to_numpy()).groupby(month_id).mean()
    p = float(acorr_ljungbox(monthly, lags=[3]).lb_pvalue.iloc[0])
    results['T07'] = (f'p = {p:.2f}', light(p, 0.05, 0.01))

    # T08 directional checks on the model fitted to all data before 2026
    results['T08'] = directional()
    return results, by_month, comparison


def directional():
    table = build_table()
    train = table[table.YEAR <= 2025]
    model = models.q1_candidates()[CHAMPION]().fit(train, train.damage_musd)
    base = train[train.YEAR == 2025].copy()
    more = base.assign(events_12m=base.events_12m * 1.5)
    up = float((model.predict(more) > model.predict(base)).mean())
    gulf = base[base.STATE.isin(GULF)].drop_duplicates('STATE')
    sep, jan = model.predict(gulf.assign(MONTH=9)), model.predict(gulf.assign(MONTH=1))
    sep_gt_jan = float((sep > jan).mean())
    fails = int(up < 1) + int(sep_gt_jan < 1)
    return (f'events +50% raises forecast in {up:.0%} of cases; Sep > Jan in {sep_gt_jan:.0%} of Gulf states',
            ['green', 'amber', 'red'][fails])


def plot(by_month):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = [f'{y}-{m:02d}' for y, m in by_month.index]
    for name, style in [(BENCHMARK, ':'), (CHAMPION, 'o-'), ('boosting_poisson', 's--'), ('knn', '^--')]:
        ax.semilogy(labels, by_month[name], style, label=name)
    ax.axvline(11.5, color='gray', lw=0.8)
    ax.text(11.6, ax.get_ylim()[1] * 0.6, 'hold-out 2026', fontsize=8, color='gray')
    ax.set(ylabel='Tweedie deviance (log scale)', title='One-month-ahead error by origin month')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'deviance_by_month.png', dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(TEST_PLAN, columns=['id', 'question', 'statistic', 'green', 'amber', 'red', 'action']) \
        .to_csv(OUT / 'test_plan.csv', index=False)
    preds = backtest(build_table())
    preds.to_csv(OUT / 'predictions.csv', index=False)
    results, by_month, comparison = run_tests(preds)
    plot(by_month)
    register = pd.DataFrame(TEST_PLAN, columns=['id', 'question', 'statistic', 'green', 'amber', 'red', 'action'])
    register['result'] = register.id.map(lambda i: results[i][0])
    register['light'] = register.id.map(lambda i: results[i][1])
    register.to_csv(OUT / 'test_register.csv', index=False)
    print(pd.read_csv(OUT / 'deviance_by_sample.csv').round(2).to_string(index=False))
    print(comparison.round(3).to_string(index=False))
    print(register[['id', 'question', 'result', 'light']].to_string(index=False))


if __name__ == '__main__':
    main()
