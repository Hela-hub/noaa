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
                     'forecast before the month starts? Unit: one state in one month.',
    'Q2 inference': 'Q2 (inference): for future reported events, does a state\'s probability of recorded property '
                    'damage differ from the national level, for the same event type and month? Unit: one event.',
    'Q3 causal': 'Q3 (causal): do longer NWS tornado warning lead times reduce injuries and deaths? Unit: one tornado.',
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
SYMBOLS = {
    'Q1 prediction': 'y = recorded damage of state s in month t; m(t) = calendar month; h = history known before t '
                     '(damage in the last 12 months, same month last year, events in the last 12 months); '
                     'f_b = small trees, learning rate nu; N_k(x) = the k most similar past state-months.',
    'Q2 inference': 'D = 1 if the event recorded positive property damage; theta_s = state effect (difference from the '
                    'national level, log-odds); tau, gamma = event type and month; u_s = random state effect; '
                    'x-bar_s = state means of the covariates (Mundlak).',
    'Q3 causal': 'C = injuries + deaths of tornado i; L = lead-time group; D = lead time in minutes; x = controls '
                 '(EF rating, path length and width, month, hour, forecast office); m, l = boosted predictions of D and C '
                 'from x, fitted on other folds (cross-fitting).',
}

ASSUMPTIONS = {
    'Q1 prediction': {
        'State average (benchmark)': [
            ('A state has a fixed damage level', 'partly', 'The state explains much of the level.', 'state_levels'),
            ('No season', 'fails', "Florida peaks in September, Kansas in April.", 'season'),
            ('No change over time', 'fails', 'USD 4.6bn in 2025 vs 20.7bn in 2022.', 'years'),
        ],
        'Tweedie GLM (champion)': [
            ('Same seasonal shape in every state', 'fails', 'Florida peaks in September, Kansas in April.', 'season'),
            ('Variance grows like mean^p, 1 < p < 2', 'partly', 'Slope of log variance on log mean across states: about 2.', 'variance_mean'),
            ('History acts log-linearly', 'partly', 'Plausible; not yet checked with partial residuals.', None),
            ('Future resembles the past', 'fails', '2025 was unusually calm; the backtest overpredicted 2025 3.5 times.', 'years'),
        ],
        'Gradient boosting (challenger)': [
            ('Enough data to learn interactions', 'partly', '2,400 rows are few for trees.', None),
            ('Poisson loss close enough to Tweedie', 'holds', 'Same log link; heavy tails weighted less well.', None),
            ('No extrapolation needed', 'fails', 'A record month lies outside the training range; trees stay flat.', 'years'),
        ],
        'k-nearest neighbours (challenger)': [
            ('Similar inputs give similar damage', 'partly', 'Neighbours share season and history, not the hazard.', None),
            ('Few, well-scaled inputs', 'holds', 'Five standardised inputs.', None),
            ('Dense data near new cases', 'fails', 'Few catastrophe months to learn from.', 'years'),
        ],
    },
    'Q2 inference': {
        'Logistic GEE (main model)': [
            ('Additive on the logit scale', 'partly', 'The state effect is an average over its hazard mix.', None),
            ('Episodes are independent', 'partly', 'Storms on the same day may be related; SEs clustered by episode.', None),
            ('Many clusters', 'holds', 'About 38,000 episodes.', None),
            ('Missing damage ignorable', 'fails', '22% of damage fields missing; up to 70% in some states.', 'missing'),
        ],
        'Logistic mixed model (check)': [
            ('State effects are normal', 'partly', 'Plausible for 50 states; outlying states are shrunk.', None),
            ('State effect unrelated to the covariates', 'fails', 'The hazard mix differs by state (hurricanes in the Gulf); '
             'the Mundlak terms (state means of the covariates) absorb this.', None),
            ('Missing damage ignorable', 'fails', 'Same data as the GEE: blanks depend on state and event type.', 'missing'),
        ],
    },
    'Q3 causal': {
        'Naive comparison (benchmark)': [
            ('Groups comparable without controls', 'fails', 'Strong tornadoes get longer warnings and hurt more people.', 'confounding'),
        ],
        'Poisson GLM with controls (champion)': [
            ('No unmeasured confounding', 'partly', 'Population along the path is not measured; robustness value 2.9%.', 'confounding'),
            ('Overlap', 'partly', 'Few unwarned strong (EF3+) tornadoes.', 'overlap'),
            ('Variance = mean', 'fails', 'Most tornadoes have 0 casualties, a few many; clustered SEs used.', None),
        ],
        'Double ML (challenger)': [
            ('Nuisance models predict well', 'partly', 'Boosting handles nonlinear controls.', None),
            ('Same effect for every minute and tornado', 'partly', 'Likely larger for strong tornadoes.', None),
        ],
    },
}
