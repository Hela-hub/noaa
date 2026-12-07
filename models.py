"""All candidate models for the three research questions, in one place.

Every question has the same three roles:
    baseline   a "do nothing clever" model with no inputs. A real model must beat it.
    champion   the model we expect to use.
    challenger a reasonable alternative that tries to beat the champion.

Settings (hyperparameters) are fixed here, before any testing. The backtest
(assure_backtest.py) imports these models; it never changes them.

Q1 Descriptive, one row = one event (2021-2025)
    "How do hazard type, region and season relate to the probability and size
     of recorded property damage?"
    Two parts, because damage is zero for most events and huge for a few:
      Part 1: P(damage > 0)            -> classification, scored with log loss
      Part 2: size of damage, if > 0   -> regression on log(1 + damage)

Q2 Predictive, one row = one state in one month
    "What is the expected total property damage in a state and month,
     forecast before the month starts?"
    The target has exact zeros and a heavy tail -> Tweedie deviance.

Q3 Causal, one row = one tornado with a warning
    "Do longer tornado warning lead times reduce injuries and deaths?"
    Needs warning lead times from the Iowa Environmental Mesonet (not in the
    NOAA files yet), so these models are written down but not run.

Libraries: scikit-learn (all models), pandas and numpy.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LogisticRegression, PoissonRegressor, Ridge, TweedieRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Census regions, used to check the models region by region.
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
# Shared building blocks
# ---------------------------------------------------------------------------
def one_hot(columns, dense=False):
    """Turn category columns (state, event type, month) into 0/1 dummy columns.
    handle_unknown='ignore': a category never seen in training gets all zeros.
    dense=True gives a normal array (gradient boosting needs it)."""
    return ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=not dense), columns)])


def as_text(d, columns):
    """Model inputs as text, so month 5 is a category, not the number 5."""
    return d[columns].astype(str)


class NaiveRate:
    """Baseline for Part 1: the share of training events with damage,
    predicted for every event. It ignores all inputs."""

    def fit(self, X, y):
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


class NaiveMedian:
    """Baseline for Part 2: the median training value, predicted for every event."""

    def fit(self, X, y):
        self.m_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)


# ---------------------------------------------------------------------------
# Q1 Descriptive (event level). Used in the Model Assurance backtest.
# Each entry: name -> (input columns, function that makes a fresh model)
# ---------------------------------------------------------------------------
Q1_INPUTS = ['STATE', 'EVENT_TYPE', 'MONTH']


def q1_part1_candidates():
    """P(damage > 0 | damage was reported)."""
    return {
        # Logistic regression: log-odds of damage = sum of one effect per state,
        # per event type and per month. C=1 is scikit-learn's default L2 penalty;
        # it shrinks the effects of rare categories toward zero.
        'champion_logit_full': (Q1_INPUTS, lambda: Pipeline([
            ('prep', one_hot(Q1_INPUTS)),
            ('m', LogisticRegression(C=1.0, max_iter=1000))])),
        # Same model, event type only: tests whether state and month add anything.
        'challenger_logit_type': (['EVENT_TYPE'], lambda: Pipeline([
            ('prep', one_hot(['EVENT_TYPE'])),
            ('m', LogisticRegression(C=1.0, max_iter=1000))])),
        'naive_rate': ([], NaiveRate),
    }


def q1_part2_candidates():
    """log(1 + damage) for events with positive damage."""
    return {
        # Ridge: linear regression with an L2 penalty (alpha=10) that shrinks
        # every effect a little; keeps all categories.
        'champion_ridge': (Q1_INPUTS, lambda: Pipeline([
            ('prep', one_hot(Q1_INPUTS)), ('m', Ridge(alpha=10.0))])),
        # Lasso: L1 penalty (alpha=0.01) that can set effects exactly to zero,
        # i.e. it drops categories that do not help.
        'challenger_lasso': (Q1_INPUTS, lambda: Pipeline([
            ('prep', one_hot(Q1_INPUTS)), ('m', Lasso(alpha=0.01, max_iter=5000))])),
        'naive_median': ([], NaiveMedian),
    }


# ---------------------------------------------------------------------------
# Q2 Predictive (state x month)
# ---------------------------------------------------------------------------
Q2_INPUTS = ['STATE', 'MONTH']
TWEEDIE_POWER = 1.5   # between 1 (Poisson) and 2 (gamma): zeros plus a skewed positive part


def state_month_table(events, states, first_year, last_year):
    """One row per state x year x month with total reported damage (USD millions).
    A state-month with no reported damage is 0. Missing damage cannot be added,
    so the target is *reported* damage."""
    every_cell = pd.MultiIndex.from_product(
        [sorted(states), range(first_year, last_year + 1), range(1, 13)],
        names=['STATE', 'YEAR', 'MONTH'])
    total = events.groupby(['STATE', 'YEAR', 'MONTH']).damage_usd.sum() / 1e6
    return total.reindex(every_cell, fill_value=0).rename('damage_musd').reset_index()


class StateMean:
    """Baseline for Q2: the average monthly damage of the state in the training
    years, ignoring the month. (A same-state-same-month average was tried first,
    but with only 1-4 past values it is often exactly 0, and the Tweedie
    deviance punishes a forecast of 0 very hard when damage does occur.)"""

    def fit(self, X, y):
        self.means_ = pd.Series(np.asarray(y)).groupby(X.STATE.values).mean()
        self.overall_ = float(np.mean(y))
        return self

    def predict(self, X):
        return self.means_.reindex(X.STATE.values).fillna(self.overall_).to_numpy()


def q2_candidates():
    return {
        # Tweedie GLM with a log link: log E[damage] = state effect + month effect.
        # The Tweedie distribution allows exact zeros and a long right tail.
        # alpha=0.001 is a light L2 penalty so all 50 states x 12 months are estimable.
        'champion_tweedie_glm': (Q2_INPUTS, lambda: Pipeline([
            ('prep', one_hot(Q2_INPUTS)),
            ('m', TweedieRegressor(power=TWEEDIE_POWER, link='log', alpha=0.001, max_iter=2000))])),
        # Gradient boosting with a Poisson loss (non-negative target, zeros allowed).
        # Many small trees; it can learn state x month interactions the GLM cannot.
        # Settings are scikit-learn defaults except a smaller learning rate.
        'challenger_boosting': (Q2_INPUTS, lambda: Pipeline([
            ('prep', one_hot(Q2_INPUTS, dense=True)),
            ('m', HistGradientBoostingRegressor(loss='poisson', learning_rate=0.05,
                                                max_iter=200, random_state=42))])),
        'naive_state_mean': (Q2_INPUTS, StateMean),
    }


# ---------------------------------------------------------------------------
# Q3 Causal (tornado warnings). Data: python tornado_leadtime.py
#   -> data/tornado_leadtime.csv, one row per NOAA tornado, 2021-2025.
# Outcome: direct injuries + deaths per tornado (a count -> Poisson).
# Treatment: warning lead time group: 0 (unwarned), 1-10, 11-20, 21+ minutes.
# Controls (confounders): EF rating, path length and width, month, local hour,
# and the forecast office (WFO), because warning practice differs by office.
# Methods follow Lecture 3, "When the question is causal": design first, a
# parametric model with valid inference, ML only for nuisance parts (double ML);
# heterogeneous effects with causal forests (Lecture 2, Wager & Athey 2018).
# ---------------------------------------------------------------------------
Q3_TREATMENT = ['LEAD_TIME_BIN']
Q3_CATEGORIES = ['TOR_F_SCALE', 'MONTH_NAME', 'HOUR', 'WFO']
Q3_NUMBERS = ['log_length', 'log_width']     # log(1 + miles), log(1 + yards)


def q3_inputs(d):
    """Model inputs for Q3: categories as text, path size on the log scale."""
    x = d[Q3_TREATMENT + Q3_CATEGORIES].astype(str)
    x['log_length'] = np.log1p(d.TOR_LENGTH)
    x['log_width'] = np.log1p(d.TOR_WIDTH)
    return x


def q3_candidates():
    adjusted = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), Q3_TREATMENT + Q3_CATEGORIES),
        ('num', 'passthrough', Q3_NUMBERS)])
    return {
        # Naive: average casualties per lead-time group, no controls. Confounded:
        # strong tornadoes get longer warnings AND hurt more people.
        'naive_lead_time_only': lambda: Pipeline([
            ('prep', one_hot(Q3_TREATMENT)), ('m', PoissonRegressor(alpha=0.0, max_iter=1000))]),
        # Champion: Poisson regression with controls. exp(coefficient of a lead-time
        # group) = casualty rate ratio vs unwarned tornadoes of the same strength,
        # size, month, hour and office (assumes no unmeasured confounders + overlap).
        # For confidence intervals, refit with statsmodels and cluster by EPISODE_ID.
        'champion_poisson_adjusted': lambda: Pipeline([
            ('prep', adjusted), ('m', PoissonRegressor(alpha=1e-4, max_iter=2000))]),
        # Challenger: double / debiased ML (Lecture 3; Chernozhukov et al. 2018).
        #   1. predict casualties from the controls with boosting (cross-fitted)
        #   2. predict lead time from the controls with boosting (cross-fitted)
        #   3. regress residual 1 on residual 2 -> effect of one extra minute
        # Extra: a causal forest shows for WHICH tornadoes warnings help most.
        # Both are added once data/tornado_leadtime.csv exists.
    }
