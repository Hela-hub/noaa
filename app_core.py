"""The logic behind app.py, kept free of Streamlit so it can be tested.

Q1  forecast(): one state, one month, one model -> forecast with an 80% interval.
    The model is refitted on all months *before* the forecast month (as in the
    Assurance backtest), so the app and assure_q1.py give the same numbers.
Q2  state effects from Model Development II (saved table).
Q3  lead-time effect from Model Development II / Assurance I (saved estimates).
ASSUMPTIONS: per model, what it assumes and whether that holds (Model Development I).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))   # src/ without pip install
import models
from noaa_storm.core import STATES, load_details

ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / 'outputs/assure_q1/predictions.csv'      # backtest forecasts (assure_q1.py)
Q2_TABLE = ROOT / 'outputs/develop/q2_state_effects.csv'
Q3_ESTIMATES = ROOT / 'outputs/develop/q3_estimates.json'
Q3_CHECKS = ROOT / 'outputs/assure_q1/extra_q3_checks.json'

LAST_DATA = (2026, 8)          # NOAA release of 19 Nov 2026 covers January-August 2026
FIRST_FORECAST = (2023, 1)     # at least one full year of training rows before a forecast
LEVEL = 0.80                   # interval level

# State FIPS codes: the ids of the state shapes in static/us-10m.json (US Census).
FIPS = {
    'ALABAMA': 1, 'ALASKA': 2, 'ARIZONA': 4, 'ARKANSAS': 5, 'CALIFORNIA': 6, 'COLORADO': 8,
    'CONNECTICUT': 9, 'DELAWARE': 10, 'FLORIDA': 12, 'GEORGIA': 13, 'HAWAII': 15, 'IDAHO': 16,
    'ILLINOIS': 17, 'INDIANA': 18, 'IOWA': 19, 'KANSAS': 20, 'KENTUCKY': 21, 'LOUISIANA': 22,
    'MAINE': 23, 'MARYLAND': 24, 'MASSACHUSETTS': 25, 'MICHIGAN': 26, 'MINNESOTA': 27,
    'MISSISSIPPI': 28, 'MISSOURI': 29, 'MONTANA': 30, 'NEBRASKA': 31, 'NEVADA': 32,
    'NEW HAMPSHIRE': 33, 'NEW JERSEY': 34, 'NEW MEXICO': 35, 'NEW YORK': 36, 'NORTH CAROLINA': 37,
    'NORTH DAKOTA': 38, 'OHIO': 39, 'OKLAHOMA': 40, 'OREGON': 41, 'PENNSYLVANIA': 42,
    'RHODE ISLAND': 44, 'SOUTH CAROLINA': 45, 'SOUTH DAKOTA': 46, 'TENNESSEE': 47, 'TEXAS': 48,
    'UTAH': 49, 'VERMONT': 50, 'VIRGINIA': 51, 'WASHINGTON': 53, 'WEST VIRGINIA': 54,
    'WISCONSIN': 55, 'WYOMING': 56,
}

def catastrophe_group(event_type):
    """NOAA event types grouped into a few kinds of catastrophe (for the EDA)."""
    t = pd.Series(event_type, dtype=str)
    groups = {
        'Hurricanes and tropical storms': ['Hurricane (Typhoon)', 'Hurricane', 'Tropical Storm', 'Tropical Depression',
                                           'Storm Surge/Tide'],
        'Floods': ['Flood', 'Flash Flood', 'Heavy Rain', 'Coastal Flood', 'Lakeshore Flood', 'Debris Flow'],
        'Wildfires': ['Wildfire'],
        'Tornadoes': ['Tornado', 'Funnel Cloud', 'Waterspout'],
        'Hail': ['Hail', 'Marine Hail'],
        'Wind storms': ['Thunderstorm Wind', 'High Wind', 'Strong Wind', 'Marine Thunderstorm Wind', 'Marine High Wind'],
        'Winter weather': ['Winter Storm', 'Winter Weather', 'Heavy Snow', 'Blizzard', 'Ice Storm', 'Frost/Freeze',
                           'Extreme Cold/Wind Chill', 'Cold/Wind Chill', 'Lake-Effect Snow', 'Sleet'],
    }
    lookup = {name: g for g, names in groups.items() for name in names}
    return t.map(lookup).fillna('Other').to_numpy()


ABBREV = {
    'ALABAMA': 'AL', 'ALASKA': 'AK', 'ARIZONA': 'AZ', 'ARKANSAS': 'AR', 'CALIFORNIA': 'CA', 'COLORADO': 'CO',
    'CONNECTICUT': 'CT', 'DELAWARE': 'DE', 'FLORIDA': 'FL', 'GEORGIA': 'GA', 'HAWAII': 'HI', 'IDAHO': 'ID',
    'ILLINOIS': 'IL', 'INDIANA': 'IN', 'IOWA': 'IA', 'KANSAS': 'KS', 'KENTUCKY': 'KY', 'LOUISIANA': 'LA',
    'MAINE': 'ME', 'MARYLAND': 'MD', 'MASSACHUSETTS': 'MA', 'MICHIGAN': 'MI', 'MINNESOTA': 'MN',
    'MISSISSIPPI': 'MS', 'MISSOURI': 'MO', 'MONTANA': 'MT', 'NEBRASKA': 'NE', 'NEVADA': 'NV',
    'NEW HAMPSHIRE': 'NH', 'NEW JERSEY': 'NJ', 'NEW MEXICO': 'NM', 'NEW YORK': 'NY', 'NORTH CAROLINA': 'NC',
    'NORTH DAKOTA': 'ND', 'OHIO': 'OH', 'OKLAHOMA': 'OK', 'OREGON': 'OR', 'PENNSYLVANIA': 'PA',
    'RHODE ISLAND': 'RI', 'SOUTH CAROLINA': 'SC', 'SOUTH DAKOTA': 'SD', 'TENNESSEE': 'TN', 'TEXAS': 'TX',
    'UTAH': 'UT', 'VERMONT': 'VT', 'VIRGINIA': 'VA', 'WASHINGTON': 'WA', 'WEST VIRGINIA': 'WV',
    'WISCONSIN': 'WI', 'WYOMING': 'WY',
}
# Tile-grid map: every state one equal square (column, row), roughly in its place.
TILES = {
    'AK': (0, 0), 'ME': (11, 0), 'VT': (10, 1), 'NH': (11, 1),
    'WA': (1, 2), 'ID': (2, 2), 'MT': (3, 2), 'ND': (4, 2), 'MN': (5, 2), 'IL': (6, 2), 'WI': (7, 2),
    'MI': (8, 2), 'NY': (9, 2), 'RI': (10, 2), 'MA': (11, 2),
    'OR': (1, 3), 'NV': (2, 3), 'WY': (3, 3), 'SD': (4, 3), 'IA': (5, 3), 'IN': (6, 3), 'OH': (7, 3),
    'PA': (8, 3), 'NJ': (9, 3), 'CT': (10, 3),
    'CA': (1, 4), 'UT': (2, 4), 'CO': (3, 4), 'NE': (4, 4), 'MO': (5, 4), 'KY': (6, 4), 'WV': (7, 4),
    'VA': (8, 4), 'MD': (9, 4), 'DE': (10, 4),
    'AZ': (2, 5), 'NM': (3, 5), 'KS': (4, 5), 'AR': (5, 5), 'TN': (6, 5), 'NC': (7, 5), 'SC': (8, 5),
    'OK': (4, 6), 'LA': (5, 6), 'MS': (6, 6), 'AL': (7, 6), 'GA': (8, 6),
    'HI': (0, 7), 'TX': (4, 7), 'FL': (9, 7),
}

MODEL_LABELS = {
    'glm_tweedie': 'Tweedie GLM (champion)',
    'baseline_state_mean': 'State average (benchmark)',
    'boosting_poisson': 'Gradient boosting (challenger)',
    'knn': 'k-nearest neighbours (challenger)',
}


# ---------------------------------------------------------------------------
# Q1 data
# ---------------------------------------------------------------------------
def month_index(year, month):
    return year * 12 + month


def build_table(events, last=LAST_DATA):
    """State x month table with the history inputs, up to `last`, plus one extra
    month after it whose damage is unknown (NaN): that is the month the app can
    still forecast. History inputs only use earlier months (models.add_history)."""
    raw = models.state_month_table(events, STATES, 2021, last[0])
    raw = raw[month_index(raw.YEAR, raw.MONTH) <= month_index(*last)]
    year, month = (last[0] + 1, 1) if last[1] == 12 else (last[0], last[1] + 1)
    future = pd.DataFrame({'STATE': sorted(STATES), 'YEAR': year, 'MONTH': month,
                           'damage_musd': np.nan, 'events': np.nan})
    return models.add_history(pd.concat([raw, future], ignore_index=True))


def load_events(folder='data'):
    """All NOAA events 2021 to the last published month (one row per event)."""
    e = load_details(folder, last_year=LAST_DATA[0])
    return e[month_index(e.YEAR, e.MONTH) <= month_index(*LAST_DATA)].reset_index(drop=True)


def load_table(folder='data', events=None):
    return build_table(load_details(folder, last_year=LAST_DATA[0]) if events is None else events)


def state_recording(events):
    """Per state, 2021-2025 (the Q2 sample): events, share with the damage field
    left blank, and share with positive damage among events where it was filled in."""
    e = events[events.YEAR <= 2025]
    g = e.groupby('STATE')
    out = pd.DataFrame({'events': g.size(),
                        'missing_share': g.damage_usd.apply(lambda s: s.isna().mean()),
                        'positive_share': g.damage_usd.apply(lambda s: (s.dropna() > 0).mean())})
    return out.reset_index()


# ---------------------------------------------------------------------------
# Q1 forecast
# ---------------------------------------------------------------------------
def check_request(table, state, year, month, model):
    """Refuse requests the model cannot answer honestly (raise ValueError)."""
    if model not in MODEL_LABELS:
        raise ValueError(f'Unknown model {model!r}. Choose one of {list(MODEL_LABELS)}.')
    if state not in set(table.STATE):
        raise ValueError(f'Unknown state {state!r}: the model has only seen the 50 US states.')
    if not (isinstance(year, (int, np.integer)) and isinstance(month, (int, np.integer)) and 1 <= month <= 12):
        raise ValueError('Year and month must be whole numbers, month between 1 and 12.')
    last = int(month_index(table.YEAR, table.MONTH).max())
    if month_index(year, month) > last:
        raise ValueError('Too far ahead: the inputs for that month are not known yet. '
                         'The model forecasts one month ahead of the latest data only.')
    if month_index(year, month) < month_index(*FIRST_FORECAST):
        raise ValueError('Too early: the model needs at least a full year of training months '
                         f'before the forecast month (first possible: {FIRST_FORECAST[1]}/{FIRST_FORECAST[0]}).')


def fit_for(table, year, month, model):
    """Fit `model` on every month before (year, month): nothing from the forecast
    month or later is used (the same rule as the Assurance backtest)."""
    t = month_index(table.YEAR, table.MONTH)
    train = table[(t < month_index(year, month)) & table.damage_musd.notna()]
    return models.q1_candidates()[model]().fit(train, train.damage_musd)


def interval_ratios(model, predictions=PREDICTIONS, level=LEVEL):
    """Empirical interval: the 10% and 90% quantiles of observed / forecast in the
    2025 backtest. The 2026 hold-out is kept to check the coverage."""
    p = pd.read_csv(predictions)
    cal = p[p.YEAR == 2025]
    ratio = cal.damage_musd / cal[model].clip(lower=1e-4)
    a = (1 - level) / 2
    return float(ratio.quantile(a)), float(ratio.quantile(1 - a))


def coverage(model, predictions=PREDICTIONS, level=LEVEL):
    """Share of 2026 hold-out state-months inside the interval (should be about 80%)."""
    lo, hi = interval_ratios(model, predictions, level)
    p = pd.read_csv(predictions)
    test = p[p.YEAR == 2026]
    return float(((test.damage_musd >= lo * test[model]) & (test.damage_musd <= hi * test[model])).mean())


def forecast(table, state, year, month, model='baseline_state_mean', fitted=None):
    """Forecast (USD millions) for one state and month, with an 80% interval.
    `fitted` lets the app reuse a model fitted for the same month."""
    check_request(table, state, year, month, model)
    row = table[(table.STATE == state) & (table.YEAR == year) & (table.MONTH == month)]
    fitted = fitted or fit_for(table, year, month, model)
    point = float(fitted.predict(row)[0])
    lo, hi = interval_ratios(model)
    observed = row.damage_musd.iloc[0]
    return {'state': state, 'year': year, 'month': month, 'model': model,
            'forecast_musd': point, 'low_musd': lo * point, 'high_musd': hi * point,
            'observed_musd': None if pd.isna(observed) else float(observed),
            'inputs': row[models.Q1_HISTORY].iloc[0].to_dict()}


def forecast_all_states(table, year, month, model, fitted=None):
    """Forecast for every state in one month (for the map), same fit as forecast()."""
    check_request(table, 'FLORIDA', year, month, model)
    rows = table[(table.YEAR == year) & (table.MONTH == month)].copy()
    fitted = fitted or fit_for(table, year, month, model)
    rows['forecast_musd'] = fitted.predict(rows)
    rows['id'] = rows.STATE.map(FIPS)
    return rows[['STATE', 'id', 'forecast_musd', 'damage_musd', 'hist_12m']].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Q2 and Q3 (saved results)
# ---------------------------------------------------------------------------
def q2_effects():
    t = pd.read_csv(Q2_TABLE).rename(columns={'Unnamed: 0': 'STATE', '0': 'STATE'})
    return t.sort_values('theta').reset_index(drop=True)


def q3_estimates():
    est = json.loads(Q3_ESTIMATES.read_text())
    checks = json.loads(Q3_CHECKS.read_text()) if Q3_CHECKS.exists() else {}
    return est, checks


def load_tornadoes(folder='data'):
    """Tornadoes with lead time (data/tornado_leadtime.csv) plus their start
    coordinates from the NOAA files, for the map. None if the file is missing."""
    path = Path(folder) / 'tornado_leadtime.csv'
    if not path.exists():
        return None
    t = pd.read_csv(path)
    t['LEAD_TIME_BIN'] = models.lead_time_bin(t.lead_time_min)
    coords = []
    for f in sorted(Path(folder).glob('StormEvents_details*.csv')):
        d = pd.read_csv(f, usecols=['EVENT_ID', 'EVENT_TYPE', 'BEGIN_LAT', 'BEGIN_LON'], low_memory=False)
        coords.append(d[d.EVENT_TYPE == 'Tornado'].drop(columns='EVENT_TYPE'))
    if coords:
        t = t.merge(pd.concat(coords).drop_duplicates('EVENT_ID'), on='EVENT_ID', how='left')
    ef = t.TOR_F_SCALE.fillna('')
    t['EF_GROUP'] = np.select([ef.isin(['EF0', 'EF1']), ef == 'EF2', ef.isin(['EF3', 'EF4', 'EF5'])],
                              ['EF0-1 (weak)', 'EF2 (strong)', 'EF3+ (violent)'], 'not rated')
    return t


def q3_effect(minutes, checks):
    """Relative change in casualties (%) for `minutes` more lead time, with 95% CI,
    from the Poisson GLM (lead time in minutes) and from DML."""
    if not 0 <= minutes <= 60:
        raise ValueError('Lead time change must be between 0 and 60 minutes (the range of the data).')
    pct, lo, hi = checks['poisson_pct_per_min']
    poisson = [100 * ((1 + v / 100) ** minutes - 1) for v in (pct, lo, hi)]
    dml = [v * minutes for v in checks['dml_pct_per_min']]
    return {'poisson_pct': poisson, 'dml_pct': dml}


# ---------------------------------------------------------------------------
# Assumptions (Model Development I), shown in the app per model
# status: 'holds', 'partly', 'fails'
# ---------------------------------------------------------------------------
QUESTIONS = {
    'Q1 prediction': 'Q1 (prediction): what total recorded property damage should a state expect next month, '
                     'forecast before the month starts?',
    'Q2 inference': 'Q2 (inference): for future reported events, does a state\'s probability of recorded property '
                    'damage differ from the national level, for the same event type and month?',
    'Q3 causal': 'Q3 (causal): do longer NWS tornado warning lead times reduce injuries and deaths?',
}

# The model equation behind each set of assumptions (LaTeX).
EQUATIONS = {
    'State average (benchmark)': r'\hat y_{s,t} = \frac{1}{n_s}\sum_{u<t} y_{s,u}',
    'Tweedie GLM (champion)': r'\log \mathrm{E}[Y_{s,t}] = \beta_0 + \alpha_s + \gamma_{m(t)} + '
                              r'\boldsymbol\beta^\top \log(1+\mathbf h_{s,t}), \qquad \mathrm{Var}(Y_{s,t}) = \phi\,\mu_{s,t}^{\,p}',
    'Gradient boosting (challenger)': r'\log \mathrm{E}[Y \mid \mathbf x] = F_B(\mathbf x) = \sum_{b=1}^{B} \nu\, f_b(\mathbf x)',
    'k-nearest neighbours (challenger)': r'\hat y(\mathbf x) = \frac{1}{k}\sum_{i \in N_k(\mathbf x)} y_i',
    'Logistic GEE (main model)': r'\operatorname{logit} P(D_i = 1) = \beta_0 + \theta_{s(i)} + \tau_{\mathrm{type}(i)} + '
                                 r'\gamma_{\mathrm{month}(i)}, \qquad \textstyle\sum_s \theta_s = 0',
    'Logistic mixed model (check)': r'\operatorname{logit} P(D_i = 1) = \beta_0 + u_{s(i)} + \tau_{\mathrm{type}(i)} + '
                                    r'\gamma_{\mathrm{month}(i)} + \boldsymbol\lambda^\top \bar{\mathbf x}_{s(i)}, \qquad u_s \sim N(0, \sigma_u^2)',
    'Naive comparison (benchmark)': r'\mathrm{E}[C_i \mid L_i = l] = \mu_l, \qquad RR_l = \mu_l / \mu_0',
    'Poisson GLM with controls (champion)': r'\log \mathrm{E}[C_i] = \beta_0 + \sum_{l} \delta_l\, \mathbf 1[L_i = l] + '
                                            r'\boldsymbol\beta^\top \mathbf x_i, \qquad RR_l = e^{\delta_l}',
    'Double ML (challenger)': r'C_i = \theta D_i + g(\mathbf x_i) + \varepsilon_i, \quad D_i = m(\mathbf x_i) + v_i, \quad '
                              r'\hat\theta = \frac{\sum_i \hat v_i (C_i - \hat\ell(\mathbf x_i))}{\sum_i \hat v_i^2}',
}
EXPLAIN = {
    'State average (benchmark)':
        r'$\hat y_{s,t}$ is the forecast for state $s$ in month $t$; $y_{s,u}$ is the damage recorded in state $s$ in an '
        r'earlier month $u$; $n_s$ is the number of earlier months. In words: next month is forecast as the average month so far.',
    'Tweedie GLM (champion)':
        r'$Y_{s,t}$ is the damage recorded in state $s$ in month $t$ (USD m) and $\mu_{s,t} = \mathrm{E}[Y_{s,t}]$ its expected value. '
        r'$\beta_0$ is the intercept, $\alpha_s$ the effect of state $s$, $\gamma_{m(t)}$ the effect of calendar month $m(t)$ '
        r'(January to December), and $\mathbf h_{s,t}$ the three history inputs known before month $t$: damage in the last 12 '
        r'months, damage in the same month last year and the number of events in the last 12 months, with coefficients '
        r'$\boldsymbol\beta$. The variance grows with the mean: $\phi$ is the dispersion and $p$ the Tweedie power. The effects '
        r'add up on the log scale, so they multiply the damage: $e^{\gamma_9} = 5$ would mean September damage is five times '
        r'that of the reference month.',
    'Gradient boosting (challenger)':
        r'$\mathbf x$ are the inputs (state, month and the three history inputs). $f_b$ is the $b$-th small decision tree, $B$ '
        r'the number of trees (25) and $\nu$ the learning rate (0.05): each tree corrects a small part of the error the earlier '
        r'trees left. The sum $F_B$ is on the log scale, so the forecast $e^{F_B}$ is always positive.',
    'k-nearest neighbours (challenger)':
        r'$\mathbf x$ are the inputs of the month to forecast (calendar month on a circle and the three history inputs, '
        r'standardised). $N_k(\mathbf x)$ are the $k = 600$ past state-months with the closest inputs and $y_i$ their recorded '
        r'damage. The forecast is their plain average.',
    'Logistic GEE (main model)':
        r'$D_i = 1$ if event $i$ recorded positive property damage, else 0. $\operatorname{logit} P = \log\frac{P}{1-P}$ is the '
        r'log-odds. $\theta_{s(i)}$ is the effect of the state of event $i$, $\tau$ the effect of its event type and $\gamma$ of '
        r'its month. Because $\sum_s \theta_s = 0$, each $\theta_s$ is the difference from the national level, and $e^{\theta_s}$ '
        r'is an odds ratio: $e^{\theta_s} = 2$ means twice the odds of an average state for the same type and month. '
        r'**GEE** (generalised estimating equations) estimates the same coefficients as ordinary logistic regression but does not '
        r'assume that events are independent: events of one storm episode share weather, so the standard errors are computed '
        r'from whole episodes (cluster-robust, "sandwich" standard errors). Here they are 2.7 times larger than naive ones.'
        '\n\n'
        r'**In plain words.** One storm episode, such as a hurricane, produces dozens of event rows in many counties. They '
        r'are not dozens of independent pieces of evidence: they share the same weather. Ordinary logistic regression would '
        r'count them as independent and give intervals that are far too narrow. GEE keeps the same estimates (working '
        r'correlation: independence) but measures the uncertainty from how much whole episodes vary, so a state is only '
        r'called different when the difference holds across many episodes. The effect is **population-averaged**: the '
        r'difference for a typical event in that state, which is exactly what Q2 asks. The mixed model below is the check.',
    'Logistic mixed model (check)':
        r'Same notation as the GEE, but each state effect $u_s$ is a random draw from a normal distribution with variance '
        r'$\sigma_u^2$: states with few events are pulled toward the national level. $\bar{\mathbf x}_{s}$ are the state averages '
        r'of the covariates (share of each event type and month) with coefficients $\boldsymbol\lambda$ (Mundlak device), so '
        r'that $u_s$ is not confused with a state\'s mix of event types.',
    'Naive comparison (benchmark)':
        r'$C_i$ is the number of injuries plus deaths of tornado $i$ and $L_i$ its lead-time group (0, 1-10, 11-20, 21+ minutes). '
        r'$\mu_l$ is the average casualties per tornado in group $l$ and $RR_l$ the rate ratio against unwarned tornadoes. '
        r'No other variable is used.',
    'Poisson GLM with controls (champion)':
        r'$C_i$ and $L_i$ as before. $\delta_l$ is the effect of lead-time group $l$ on the log scale; $\mathbf x_i$ are the '
        r'controls (EF rating, log path length and width, month, hour, forecast office) with coefficients $\boldsymbol\beta$. '
        r'$RR_l = e^{\delta_l}$ compares tornadoes with the same controls: $RR = 0.67$ means 33\% fewer casualties.',
    'Double ML (challenger)':
        r'$D_i$ is the lead time in minutes and $\mathbf x_i$ the controls. $g$ and $m$ are unknown functions learned by boosted '
        r'trees: $\hat\ell(\mathbf x)$ predicts casualties and $\hat m(\mathbf x)$ predicts lead time from the controls, each '
        r'fitted on other folds (cross-fitting). $\hat v_i = D_i - \hat m(\mathbf x_i)$ is the part of the lead time the controls '
        r'do not explain. $\theta$ is the change in casualties per extra minute, estimated by regressing what is left of the '
        r'casualties on what is left of the lead time.',
}

ASSUMPTIONS = {
    'Q1 prediction': {
        'State average (benchmark)': [
            ('Each state has one constant expected damage per month', 'partly',
             'This is what the formula assumes: one number per state, the same for every month and year. Why is it '
             'reasonable as a start? What drives the level changes slowly: the climate (a Gulf coast or not), the size '
             'of the state and how much property is exposed. So a state\'s past average is a fair guess of its future '
             'average, and states differ by a factor of more than a thousand (Florida against Delaware). It misses '
             'everything that changes within a state: the season and the year.', 'state_levels'),
            ('Damage is the same in every calendar month', 'fails',
             'Seasonality is built into storms: snow and ice in winter, tornadoes in spring, hurricanes from August to '
             'October. Each state has its own peak.', 'season'),
            ('Damage is the same in every year', 'fails',
             'A few catastrophes make the big years: hurricanes in 2022 and 2024, the Hawaii wildfire in 2023. '
             'Without them a year looks much like any other.', 'years'),
        ],
        'Tweedie GLM (champion)': [
            ('One seasonal pattern for all states', 'fails',
             'The model has one effect per calendar month for the whole country, but Florida peaks in September and '
             'Kansas in spring.', 'season'),
            ('Variance grows like a power of the mean, 1 < p < 2', 'partly',
             'Across states, log variance rises with log mean with a slope of 2.07, at the edge of the Tweedie range.',
             'variance_mean'),
            ('Each history input acts log-linearly', 'partly',
             'Checked with partial residuals: for each input, the part of the residual that belongs to it '
             '(working residual + its coefficient x the input), averaged in 10 groups of the input. If the input acts '
             'log-linearly, the dots scatter around the red line without a curve. For the two 12-month inputs there is '
             'no clear bend, but the scatter is large, so the check can only rule out a strong curve. Damage in the same '
             'month last year is zero in many state-months, so most dots sit at one value and one group lies far above '
             'the line: its effect is probably not straight.',
             'partial_residuals'),
            ('The months to forecast behave like the training months (2022-2024)', 'fails',
             'The training years contain two major hurricanes, which teach the model a large common September effect. '
             'If the coming seasons have fewer catastrophes, as in 2025, the forecasts are too high.', 'years'),
        ],
        'Gradient boosting (challenger)': [
            ('Enough data to learn patterns that differ by state', 'partly',
             'There are 36 training months per state, so only three Septembers. A tree leaf needs at least 10 '
             'state-months, so the trees cannot learn a separate season for each state: they learn what many states share.',
             None),
            ('Poisson loss is close enough to the Tweedie deviance', 'holds',
             'Both use the log link and give the same mean. Tuning the GLM over Tweedie powers 1.0 to 1.8 itself chose '
             'power 1.0, which is the Poisson case.', 'tweedie_power'),
            ('No extrapolation needed', 'fails',
             'Trees cut the inputs into ranges and give one value per range. In the chart, only the damage of the last 12 '
             'months is changed for one real case (Florida, September 2024). The boosting forecast is a flat step: '
             'it stops changing well before the largest value seen in training (dashed line), so beyond it the model '
             'cannot say anything new, whatever happens. The GLM keeps following its smooth log-linear curve, so it '
             'does extrapolate, slowly. Both forecasts fall as the history rises, because the state effect already '
             'carries Florida\'s level; the check here is the shape, not the direction. A record-breaking year is '
             'exactly where this matters.', 'extrapolation'),
        ],
        'k-nearest neighbours (challenger)': [
            ('Similar inputs give similar damage', 'partly',
             'Neighbours share the season (calendar month) and recent history, but nothing else: not the location or '
             'shared borders (no state or region input), not the kind of catastrophe, and not the time, so a 2022 month '
             'can stand in for a 2024 month and a trend is invisible.', None),
            ('Few, well-scaled inputs', 'holds', 'Five inputs, all standardised, so no input dominates the distances.', None),
        ],
    },
    'Q2 inference': {
        'Logistic GEE (main model)': [
            ('State, event type and month add up on the log-odds scale', 'partly',
             'The state effect is then an average over the state\'s mix of event types.', None),
            ('Storm episodes are independent of each other', 'partly',
             'Events within an episode may be related, and the standard errors allow for that. Different storms on the '
             'same day may still be related.', None),
            ('Many clusters', 'holds', '38,062 episodes: enough for cluster-robust standard errors.', None),
            ('Missing damage is ignorable', 'fails', '22% of damage fields are blank, from 0% to 70% by state.', 'missing'),
        ],
        'Logistic mixed model (check)': [
            ('State effects are normally distributed', 'partly',
             'The 50 estimated state effects lie close to the normal line, with a slightly long upper end.', 'qq'),
            ('State effect unrelated to the covariates', 'fails',
             'The mix of event types differs by state (hurricanes in the Gulf); the Mundlak terms absorb this.', None),
            ('Missing damage is ignorable', 'fails', 'Same data as the GEE: blanks depend on state and event type.', 'missing'),
        ],
    },
    'Q3 causal': {
        'Naive comparison (benchmark)': [
            ('Groups are comparable without controls', 'fails',
             'The chart shows why not: only 6% of unwarned tornadoes are EF2 or stronger, against 24% of those warned '
             'more than 20 minutes ahead. Strength also drives casualties (0.06 injuries and deaths per weak tornado, '
             '0.8 per EF2, 10.8 per EF3+). So the naive comparison mixes the effect of the warning with the effect of '
             'strength, and makes longer warnings look harmful.', 'confounding'),
        ],
        'Poisson GLM with controls (champion)': [
            ('No unmeasured confounding', 'partly',
             'The chart shows the confounder we can see: stronger tornadoes get longer warnings (6% EF2+ when '
             'unwarned, 24% at 21+ minutes). The model compares tornadoes of the same EF rating, path size, month, hour '
             'and forecast office, which removes this. What we cannot see, such as how '
             'many people live along the path, remains: a hidden factor explaining 2.9% of what is left of lead time and '
             'casualties (the robustness value) would be enough to remove the effect.', 'confounding'),
            ('Overlap', 'partly', 'Few unwarned strong (EF3+) tornadoes.', 'overlap'),
            ('Variance = mean', 'fails',
             'Most tornadoes have 0 casualties and a few have many; cluster-robust standard errors are used instead.', None),
        ],
        'Double ML (challenger)': [
            ('The boosted models predict lead time and casualties well', 'partly',
             'Boosting handles nonlinear controls, but any confounder it does not see stays.', None),
            ('Same effect for every minute and every tornado', 'partly', 'The effect is likely larger for strong tornadoes.', None),
        ],
    },
}


# ---------------------------------------------------------------------------
# Diagnostics shown in the app (all on the training years, never on 2026)
# ---------------------------------------------------------------------------
def training_rows(table, first=2022, last=2024):
    return table[table.YEAR.between(first, last) & table.damage_musd.notna()].reset_index(drop=True)


def partial_residuals(table, bins=10):
    """Partial residuals of the Tweedie GLM for each history input (log link):
    working residual (y - mu) / mu plus beta * x. If the input acts log-linearly,
    the binned partial residuals lie on a straight line with slope beta.
    Returns the binned points (mean per decile, weighted by mu) and the line."""
    train = training_rows(table)
    glm = models.q1_candidates()['glm_tweedie']().fit(train, train.damage_musd)
    prep, m = glm.named_steps['prep'], glm.named_steps['m']
    X = prep.transform(train)
    X = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
    names = list(prep.get_feature_names_out())
    mu = glm.predict(train)
    work = (train.damage_musd.to_numpy() - mu) / mu
    points, lines = [], []
    for name in models.Q1_HISTORY:
        j = names.index(f'hist__{name}')
        x, beta = X[:, j], m.coef_[j]
        pr = work + beta * x
        d = pd.DataFrame({'x': x, 'pr': pr, 'w': mu})
        d['bin'] = pd.qcut(d.x.rank(method='first'), bins, labels=False)
        b = d.groupby('bin').apply(lambda g: pd.Series({'x': g.x.mean(), 'pr': np.average(g.pr, weights=g.w)}),
                                   include_groups=False)
        points.append(b.assign(input=name))
        xs = np.linspace(d.x.min(), d.x.max(), 20)
        lines.append(pd.DataFrame({'x': xs, 'pr': beta * xs, 'input': name}))
    return pd.concat(points, ignore_index=True), pd.concat(lines, ignore_index=True)


def input_correlation(table):
    """Correlation of the (log) history inputs and their variance inflation factors."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm
    h = np.log1p(training_rows(table)[models.Q1_HISTORY])
    X = sm.add_constant(h).to_numpy()
    vif = {name: float(variance_inflation_factor(X, i + 1)) for i, name in enumerate(models.Q1_HISTORY)}
    return h.corr(), vif


def autocorrelation(table, lags=(1, 2, 3, 6, 12)):
    """Correlation of a state's log damage with its own value `lag` months earlier
    (each state centred on its own mean), pooled over the 50 states, 2022-2025."""
    k = table[table.damage_musd.notna() & (table.YEAR <= 2025)].sort_values(['STATE', 'YEAR', 'MONTH']).copy()
    k['z'] = np.log1p(k.damage_musd) - k.groupby('STATE').damage_musd.transform(lambda s: np.log1p(s).mean())
    out = []
    for lag in range(1, max(lags) + 1):
        s = k.groupby('STATE').z.shift(lag)
        ok = s.notna()
        out.append({'lag': lag, 'r': float(np.corrcoef(k.z[ok], s[ok])[0, 1])})
    return pd.DataFrame(out), 1.96 / np.sqrt(len(k))


def state_centroids(events):
    """Median event location of each state (a simple centre for distances)."""
    e = events.dropna(subset=['BEGIN_LAT', 'BEGIN_LON']) if 'BEGIN_LAT' in events else None
    return e.groupby('STATE')[['BEGIN_LAT', 'BEGIN_LON']].median() if e is not None else None


def load_centroids(folder='data'):
    frames = []
    for f in sorted(Path(folder).glob('StormEvents_details*.csv')):
        d = pd.read_csv(f, usecols=['YEAR', 'STATE', 'BEGIN_LAT', 'BEGIN_LON'], low_memory=False)
        frames.append(d[(d.YEAR <= 2025) & d.STATE.isin(FIPS)])
    return state_centroids(pd.concat(frames))


def morans_i(values, centroids, k=5, permutations=999, seed=42):
    """Moran's I with each state's 5 nearest states as neighbours (great-circle
    distance between centroids), and a permutation p-value. I > 0: neighbouring
    states are more alike than random pairs (spatial dependence)."""
    v = pd.Series(values).reindex(centroids.index).dropna()
    c = np.radians(centroids.loc[v.index].to_numpy())
    lat, lon = c[:, 0], c[:, 1]
    cosd = np.sin(lat[:, None]) * np.sin(lat) + np.cos(lat[:, None]) * np.cos(lat) * np.cos(lon[:, None] - lon)
    dist = np.arccos(np.clip(cosd, -1, 1))
    n = len(v)
    W = np.zeros((n, n))
    for i in range(n):
        W[i, np.argsort(dist[i])[1:k + 1]] = 1
    W /= W.sum(axis=1, keepdims=True)

    def stat(z):
        return n / W.sum() * (z @ W @ z) / (z @ z)

    z = v.to_numpy() - v.mean()
    observed = stat(z)
    rng = np.random.default_rng(seed)
    sims = np.array([stat(rng.permutation(z)) for _ in range(permutations)])
    return float(observed), float((1 + (sims >= observed).sum()) / (permutations + 1))


def extrapolation_curve(table, state='FLORIDA', year=2024, month=9, factor=3, points=40):
    """Forecast of boosting and the GLM when damage in the last 12 months is moved
    from 0 to `factor` times the largest value seen in training (other inputs fixed)."""
    train = training_rows(table)
    row = train[(train.STATE == state) & (train.YEAR == year) & (train.MONTH == month)]
    top = train.hist_12m.max()
    grid = np.geomspace(1, factor * top, points)   # log-spaced from USD 1m, so small values show
    cases = pd.concat([row] * points, ignore_index=True).assign(hist_12m=grid)
    out = []
    for name in ['boosting_poisson', 'glm_tweedie']:
        fit = models.q1_candidates()[name]().fit(train, train.damage_musd)
        out.append(pd.DataFrame({'hist_12m': grid, 'forecast': fit.predict(cases), 'model': MODEL_LABELS[name]}))
    return pd.concat(out, ignore_index=True), float(top)


def tweedie_power_curve():
    """Best CV deviance for each Tweedie power tried in Model Development II."""
    t = pd.read_csv(ROOT / 'outputs/develop/tuning_glm_tweedie.csv')
    return t.groupby('param_m__power').cv_deviance.min().reset_index().rename(
        columns={'param_m__power': 'power', 'cv_deviance': 'best_cv_deviance'})


def normal_qq(values):
    """Normal Q-Q points: sorted standardised values vs normal quantiles."""
    from scipy import stats
    v = np.sort((np.asarray(values) - np.mean(values)) / np.std(values, ddof=1))
    q = stats.norm.ppf((np.arange(1, len(v) + 1) - 0.5) / len(v))
    return pd.DataFrame({'normal_quantile': q, 'state_effect_standardised': v})
