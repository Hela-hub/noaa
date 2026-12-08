"""All candidate models for the three research questions, in one place.

Q1 Prediction (one row = one state in one month)
    "What total property damage should we expect in a state next month?"
    baseline      the state's average monthly damage in the training years
    candidate A   Tweedie GLM, log link           (global, additive)
    candidate B   gradient boosting, Poisson loss (thresholds, interactions)
    candidate C   k-nearest neighbours            (local: similar past state-months)

Q2 Inference (one row = one event)
    "For future reported events, does a state's probability of recorded damage
     differ from the national level, given event type and month?"
    logistic GEE, clustered by storm episode (statsmodels), state effects coded
    as deviations from the national average.

Q3 Causal (one row = one tornado)
    "Do longer warning lead times reduce injuries and deaths?"
    naive         casualties by lead-time group, no controls
    main          Poisson GLM with controls, standard errors clustered by episode
    challenger    double / debiased machine learning (residual on residual)

Settings are chosen here on purpose; the library default of each setting and the
reason for any change are listed in DEFAULTS (printed by develop_candidates.py).
Hyperparameters marked "tuned in Part II" are starting values only.

Libraries: scikit-learn, statsmodels, pandas, numpy.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge, TweedieRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42

# Census regions, used to summarise and check the models region by region.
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


def one_hot(columns, dense=False):
    """Category columns -> 0/1 dummy columns. A category never seen in training
    gets all zeros (handle_unknown='ignore')."""
    return ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=not dense), columns)])


def as_text(d, columns):
    """Inputs as text, so month 5 is a category, not the number 5."""
    return d[columns].astype(str)


# ===========================================================================
# Q1 PREDICTION: state x month
# ===========================================================================
def state_month_table(events, states, first_year, last_year):
    """One row per state x year x month: total reported damage (USD millions)
    and number of reported events. No reported damage that month -> 0.
    Missing damage cannot be added, so the target is *reported* damage."""
    every_cell = pd.MultiIndex.from_product(
        [sorted(states), range(first_year, last_year + 1), range(1, 13)],
        names=['STATE', 'YEAR', 'MONTH'])
    g = events.groupby(['STATE', 'YEAR', 'MONTH'])
    table = pd.DataFrame({'damage_musd': g.damage_usd.sum() / 1e6, 'events': g.size()})
    return table.reindex(every_cell, fill_value=0).reset_index()


def add_history(table):
    """Inputs known *before* the month starts (no look-ahead):
        hist_12m      damage in the state over the previous 12 months
        same_month_ly damage in the same month one year earlier
        events_12m    number of reported events over the previous 12 months
    The first 12 months of data have no full history and are dropped."""
    t = table.sort_values(['STATE', 'YEAR', 'MONTH']).copy()
    by_state = t.groupby('STATE')
    t['hist_12m'] = by_state.damage_musd.transform(lambda s: s.shift(1).rolling(12).sum())
    t['same_month_ly'] = by_state.damage_musd.shift(12)
    t['events_12m'] = by_state.events.transform(lambda s: s.shift(1).rolling(12).sum())
    return t.dropna(subset=['hist_12m', 'same_month_ly', 'events_12m']).reset_index(drop=True)


Q1_CATEGORIES = ['STATE', 'MONTH']
Q1_HISTORY = ['hist_12m', 'same_month_ly', 'events_12m']
Q1_INPUTS = Q1_CATEGORIES + Q1_HISTORY
TWEEDIE_POWER = 1.5   # power of the decision loss (Tweedie deviance) used to score every model

# Frozen after tuning in Model Development Part II (develop_training.py, CV on 2022-2024).
# Part I starting values in brackets.
TUNED = {
    'glm_tweedie': {'alpha': 10 ** 0.5, 'power': 1.0},                       # [0.001, 1.5]
    'boosting_poisson': {'learning_rate': 0.05, 'max_iter': 25,                # [0.05, 300,
                         'max_leaf_nodes': 4, 'min_samples_leaf': 10},        #  8, 40]
    'knn': {'n_neighbors': 600, 'weights': 'uniform'},                        # [25, uniform]
}


def log1p():
    """log(1 + x): damage history is heavy-tailed."""
    return FunctionTransformer(np.log1p, feature_names_out='one-to-one')


def month_circle(X):
    """Month as a point on a circle, so December is next to January."""
    angle = 2 * np.pi * (np.asarray(X, dtype=float)[:, 0] - 1) / 12
    return np.column_stack([np.sin(angle), np.cos(angle)])


class StateMean:
    """Baseline: the state's average monthly damage in the training years.
    (Same state *and* month was tried first: with 1-4 past values it is often
    exactly 0, and the Tweedie deviance punishes a forecast of 0 very hard.)"""

    def fit(self, X, y):
        self.means_ = pd.Series(np.asarray(y)).groupby(X.STATE.values).mean()
        self.overall_ = float(np.mean(y))
        return self

    def predict(self, X):
        return self.means_.reindex(X.STATE.values).fillna(self.overall_).to_numpy()


def q1_candidates():
    """name -> function that returns a fresh, unfitted model.
    Every model takes the columns Q1_INPUTS and predicts damage in USD millions."""
    def glm():
        return Pipeline([
            ('prep', ColumnTransformer([
                ('cat', OneHotEncoder(handle_unknown='ignore'), Q1_CATEGORIES),
                ('hist', Pipeline([('log', log1p()), ('scale', StandardScaler())]), Q1_HISTORY)])),
            # log E[Y] = state + month + b * log(1 + recent history), Tweedie family.
            # Tuned: power 1.0 (Poisson) and a strong L2 penalty alpha = 3.16.
            ('m', TweedieRegressor(link='log', max_iter=5000, **TUNED['glm_tweedie']))])

    def boosting():
        return Pipeline([
            ('prep', ColumnTransformer([
                ('state', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['STATE']),
                ('rest', 'passthrough', ['MONTH'] + Q1_HISTORY)])),
            # Poisson loss: log link, non-negative mean, zeros allowed (scikit-learn has no
            # Tweedie loss for boosting; Poisson is the closest).
            # Tuned: 25 trees of at most 4 leaves, learning rate 0.05.
            ('m', HistGradientBoostingRegressor(loss='poisson', l2_regularization=1.0,
                                                early_stopping=False, random_state=SEED,
                                                **TUNED['boosting_poisson']))])

    def knn():
        return Pipeline([
            ('prep', ColumnTransformer([
                ('month', FunctionTransformer(month_circle), ['MONTH']),
                ('hist', log1p(), Q1_HISTORY)])),
            # Distances need comparable scales -> standardise every input.
            ('scale', StandardScaler()),
            # Forecast = average of the k most similar past state-months (same season,
            # similar recent history). Tuned: k = 600, a very wide neighbourhood.
            ('m', KNeighborsRegressor(**TUNED['knn']))])

    return {
        'baseline_state_mean': StateMean,
        'glm_tweedie': glm,
        'boosting_poisson': boosting,
        'knn': knn,
    }


# ===========================================================================
# Q2 INFERENCE: state effect on P(damage > 0), event level
# ===========================================================================
def q2_gee(events):
    """Logistic GEE: logit P(damage>0) = state + event type + month.
    - groups = storm episode: events of one storm are correlated, so standard
      errors are cluster-robust ('sandwich') by episode.
    - Sum (deviation) coding for STATE: each state coefficient is its difference
      from the average state, i.e. from the national level.
    Returns the fitted statsmodels result (coefficients, robust SEs, 95% CIs)."""
    d = events[events.damage_usd.notna()].copy()
    d['positive'] = (d.damage_usd > 0).astype(int)
    d['episode'] = d.YEAR.astype(str) + '_' + d.EPISODE_ID.astype(str)
    model = smf.gee('positive ~ C(STATE, Sum) + C(EVENT_TYPE) + C(MONTH)', groups='episode', data=d,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence())
    return model.fit()


# Event-level models of the earlier predictive question (P(damage>0) and size of
# positive damage). Kept because the first Assurance backtest (assure_backtest.py) used them.
EVENT_INPUTS = ['STATE', 'EVENT_TYPE', 'MONTH']


class NaiveRate:
    def fit(self, X, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


class NaiveMedian:
    def fit(self, X, y):
        self.m_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)


def event_part1_candidates():
    return {
        'champion_logit_full': (EVENT_INPUTS, lambda: Pipeline([
            ('prep', one_hot(EVENT_INPUTS)), ('m', LogisticRegression(C=1.0, max_iter=1000))])),
        'challenger_logit_type': (['EVENT_TYPE'], lambda: Pipeline([
            ('prep', one_hot(['EVENT_TYPE'])), ('m', LogisticRegression(C=1.0, max_iter=1000))])),
        'naive_rate': ([], NaiveRate),
    }


def event_part2_candidates():
    return {
        'champion_ridge': (EVENT_INPUTS, lambda: Pipeline([
            ('prep', one_hot(EVENT_INPUTS)), ('m', Ridge(alpha=10.0))])),
        'challenger_lasso': (EVENT_INPUTS, lambda: Pipeline([
            ('prep', one_hot(EVENT_INPUTS)), ('m', Lasso(alpha=0.01, max_iter=5000))])),
        'naive_median': ([], NaiveMedian),
    }


# ===========================================================================
# Q3 CAUSAL: tornado warning lead time -> injuries + deaths
# Data: python tornado_leadtime.py -> data/tornado_leadtime.csv
# ===========================================================================
Q3_CONTROLS = ('C(TOR_F_SCALE) + C(MONTH_NAME) + C(HOUR) + C(WFO)'
               ' + np.log1p(TOR_LENGTH) + np.log1p(TOR_WIDTH)')


LEAD_TIME_BINS = ['0 (unwarned)', '1-10', '11-20', '21+']


def lead_time_bin(minutes):
    """Lead-time group from minutes: 0 = no lead time (unwarned, or warned at the
    moment of the report), then 1-10, 11-20 and 21+ minutes. Missing stays missing."""
    m = pd.Series(minutes, dtype=float)
    groups = np.select([m <= 0, m <= 10, m <= 20, m > 20], LEAD_TIME_BINS, default='')
    return pd.Categorical(np.where(m.isna(), None, groups), categories=LEAD_TIME_BINS)


def _clustered(formula, tornadoes):
    t = tornadoes.dropna(subset=['LEAD_TIME_BIN'])
    return smf.glm(formula, data=t, family=sm.families.Poisson()).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(t.EPISODE_ID)[0]})


def q3_naive(tornadoes):
    """Casualties by lead-time group, no controls (confounded by tornado strength)."""
    return _clustered('CASUALTIES ~ C(LEAD_TIME_BIN)', tornadoes)


def q3_poisson(tornadoes):
    """Main model. exp(coefficient) of a lead-time group = casualty rate ratio vs
    unwarned tornadoes with the same EF rating, size, month, hour and office.
    No penalty (a penalty would shrink the effect we want to estimate).
    Standard errors clustered by episode."""
    return _clustered(f'CASUALTIES ~ C(LEAD_TIME_BIN) + {Q3_CONTROLS}', tornadoes)


def q3_dml(tornadoes, folds=5):
    """Double / debiased ML (Lecture 3; Chernozhukov et al. 2018), partially linear:
        casualties = theta * lead_time + g(controls) + error
    1. predict casualties from the controls (boosting), out of fold
    2. predict lead time from the controls (boosting), out of fold
    3. regress residual 1 on residual 2 -> theta = effect of one extra minute
    Folds keep whole episodes together. Returns theta and its clustered SE."""
    t = tornadoes.dropna(subset=['lead_time_min']).reset_index(drop=True)
    X = pd.get_dummies(t[['TOR_F_SCALE', 'MONTH_NAME', 'HOUR', 'WFO']].astype(str), dtype=float)
    X['log_length'] = np.log1p(t.TOR_LENGTH)
    X['log_width'] = np.log1p(t.TOR_WIDTH)
    groups = t.EPISODE_ID.to_numpy()
    cv = GroupKFold(n_splits=folds)

    def nuisance(loss):
        return HistGradientBoostingRegressor(loss=loss, max_leaf_nodes=8, learning_rate=0.05,
                                             max_iter=300, random_state=SEED)

    y_hat = cross_val_predict(nuisance('poisson'), X, t.CASUALTIES, cv=cv, groups=groups)
    d_hat = cross_val_predict(nuisance('squared_error'), X, t.lead_time_min, cv=cv, groups=groups)
    fit = sm.OLS(t.CASUALTIES - y_hat, t.lead_time_min - d_hat).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(groups)[0]})
    return {'theta': float(fit.params.iloc[0]), 'se': float(fit.bse.iloc[0])}


# ===========================================================================
# Library defaults vs our settings (table in the Model Development report)
# ===========================================================================
DEFAULTS = [
    # (model, setting, library default, our setting, why)
    ('TweedieRegressor', 'power', '0 (normal)', '1.5', 'zeros + skewed positives; normal allows negative forecasts'),
    ('TweedieRegressor', 'link', 'auto (identity at power 0)', 'log', 'forecast must be positive; effects multiply'),
    ('TweedieRegressor', 'alpha (L2)', '1.0', '0.001, tuned', 'alpha = 1 shrinks the effects about 8-fold (check)'),
    ('TweedieRegressor', 'max_iter', '100', '5000', 'stops before convergence; 150 steps needed (check)'),
    ('HistGradientBoosting', 'loss', 'squared_error', 'poisson', 'squared error chases the few catastrophes'),
    ('HistGradientBoosting', 'max_leaf_nodes', '31', '8, tuned', 'about 2,400 rows: deep trees overfit'),
    ('HistGradientBoosting', 'learning_rate, max_iter', '0.1, 100', '0.05, 300, tuned', 'slower, steadier fit'),
    ('HistGradientBoosting', 'early_stopping', 'auto (off below 10,000 rows)', 'off; trees by time-aware CV',
     'a random validation split would leak the future'),
    ('KNeighborsRegressor', 'n_neighbors', '5', '25, tuned', 'average of 5 noisy values is unstable'),
    ('KNeighborsRegressor', 'input scaling', 'none', 'StandardScaler', 'distances meaningless on mixed scales'),
    ('LogisticRegression', 'C (L2 penalty)', '1.0', 'no penalty (GEE)', 'a penalty biases coefficients we interpret'),
    ('PoissonRegressor', 'alpha (L2)', '1.0', 'no penalty (statsmodels GLM)', 'a penalty shrinks the causal effect'),
    ('statsmodels GLM/GEE', 'standard errors', 'independent rows', 'clustered by episode',
     'events of one storm are correlated'),
]
