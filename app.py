"""US Storm Risk Explorer: the data and the three questions of the reports, as an app.

Run (from the project root, after python fetch_data.py):
    streamlit run app.py

Tabs
    Data (EDA)          what is in the NOAA data: where, when, which catastrophes
    Model assumptions   what each model assumes, and whether it holds (with a chart)
    Q1 Damage forecast  next month's property damage per state, map + interval + tuning
    Q2 Recording        which states record damage more often than the national level
    Q3 Tornado warnings what longer warnings do to injuries and deaths
All model numbers come from app_core.py, which tests/test_app.py checks.
Maps: US state shapes in static/us-10m.json (vega-datasets, US Census), served locally.
"""
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_core as core

st.set_page_config(page_title='US Storm Risk Explorer', layout='wide')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
STATUS = {'holds': '🟢', 'partly': '🟡', 'fails': '🔴'}
STATES_SHAPES = alt.topo_feature('app/static/us-10m.json', 'states')
BLUE, RED, GREY = '#2c6fbb', '#d62728', '#8c8c8c'
CAT_ORDER = ['Hurricanes and tropical storms', 'Floods', 'Wildfires', 'Tornadoes', 'Hail', 'Wind storms', 'Winter weather', 'Other']
CAT_COLOURS = ['#7b3294', '#2c7bb6', '#e66101', '#d7191c', '#80cdc1', '#fdb863', '#b2abd2', '#bababa']

MODEL_TEXT = {
    'glm_tweedie': ('A regression on the log scale: state effect + month effect + recent history. '
                    'Tweedie family, because damage is exactly zero in a quarter of state-months and '
                    'has a very long tail.',
                    'Interpretable, handles zeros and the heavy tail, and uses the season.'),
    'baseline_state_mean': ("Forecast = the state's average monthly damage in all earlier months. "
                            'No season, no trend.',
                            'The simple bar every other model has to beat.'),
    'boosting_poisson': ('Small decision trees added one after another (gradient boosting), each '
                         'correcting the errors of the last; Poisson loss keeps forecasts positive.',
                         'Can learn interactions, such as a season that differs by state, without '
                         'writing them into the model.'),
    'knn': ('Forecast = the average damage of the most similar past state-months '
            '(similar calendar month and similar recent history).',
            'A model-free comparison: no formula, only "what happened in similar situations".'),
}


# ---------------------------------------------------------------------------
# Cached data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner='Loading NOAA data (first time only)...')
def events():
    return core.load_events()


@st.cache_data(show_spinner='Building the state x month table...')
def table():
    return core.load_table(events=events())


@st.cache_resource(show_spinner='Fitting the model on all earlier months...')
def fitted(year, month, model):
    return core.fit_for(table(), year, month, model)


@st.cache_data(show_spinner='Computing partial residuals...')
def partial_residuals():
    return core.partial_residuals(table())


@st.cache_data(show_spinner='Fitting boosting and the GLM for the extrapolation check...')
def extrapolation():
    return core.extrapolation_curve(table())


@st.cache_data(show_spinner='Computing spatial dependence...')
def spatial():
    cent = core.load_centroids()
    known = table()
    known = known[known.damage_musd.notna() & (known.YEAR <= 2025)]
    log_mean = np.log10(known.groupby('STATE').damage_musd.mean().clip(lower=0.001) * 1e6)
    theta = core.q2_effects().set_index('STATE').theta
    return {'Log mean monthly damage (Q1)': core.morans_i(log_mean, cent),
            'State effect on recording damage (Q2)': core.morans_i(theta, cent)}


@st.cache_data(show_spinner='Loading tornadoes...')
def tornadoes():
    return core.load_tornadoes()


# ---------------------------------------------------------------------------
# Chart helpers (titles are written above the chart, so they are never cut off)
# ---------------------------------------------------------------------------
def show(chart, title=None, height=300, note=None):
    if title:
        st.markdown(f'**{title}**')
    if isinstance(chart, alt.HConcatChart):      # panels carry their own size
        st.altair_chart(chart, width='content')
    else:
        st.altair_chart(chart.properties(height=height), width='stretch')
    if note:
        st.caption(note)


def state_map(values, field, scale, legend_title, fmt=',.1f'):
    """Choropleth of one value per state (values needs columns STATE and field)."""
    values = values.assign(id=values.STATE.map(core.FIPS))
    return alt.Chart(STATES_SHAPES).mark_geoshape(stroke='white', strokeWidth=0.6).encode(
        color=alt.Color(f'{field}:Q', scale=scale, title=legend_title),
        tooltip=[alt.Tooltip('STATE:N', title='State'), alt.Tooltip(f'{field}:Q', title=legend_title, format=fmt)],
    ).transform_lookup(lookup='id', from_=alt.LookupData(values, 'id', ['STATE', field])
    ).project('albersUsa').properties(width='container')


def log_note():
    st.caption('Why a log scale? Damage ranges from almost zero to USD 16bn in one month (Hurricane Ian, '
               'Florida, Sep 2022). On a normal scale that one month flattens everything else; on a log '
               'scale each step is ten times more, so small and large values are both readable.')


# ---------------------------------------------------------------------------
st.title('US Storm Risk Explorer')
st.markdown(
    'Storms cause billions of dollars of property damage in the US every year. Using the NOAA Storm '
    'Events Database (2021 to August 2026), this app answers three questions for anyone who plans '
    'for storm risk, such as an insurer, a state emergency office or a student of the data:  \n'
    '**Q1** How much damage should a state expect next month? · '
    '**Q2** Which states record damage more often than others? · '
    '**Q3** Do longer tornado warnings save lives?  \n'
    'Start with the data, then the assumptions behind each model, then one tab per question.')

try:
    ev, data = events(), table()
except FileNotFoundError:
    st.error('No NOAA files in data/. Run `python fetch_data.py` first, then reload this page.')
    st.stop()

eda, assumptions, q1, q2, q3 = st.tabs(['Data (EDA)', 'Model assumptions', 'Q1 Damage forecast',
                                        'Q2 Recording by state', 'Q3 Tornado warnings'])

# ---------------------------------------------------------------------------
with eda:
    st.subheader('What is in the data?')
    st.markdown('The NOAA Storm Events Database, January 2021 to December 2025: the estimation years of the reports. '
                'The 2026 data are kept out of this tab, as in Define and Develop. One row is one event, for example '
                'one county hit by one hailstorm.')
    e25 = ev[ev.YEAR <= 2025].assign(group=lambda d: core.catastrophe_group(d.EVENT_TYPE))
    sm25 = core.models.state_month_table(e25, core.STATES, 2021, 2025)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Reported events', f'{len(e25):,}')
    k2.metric('Recorded property damage', f'USD {e25.damage_usd.sum() / 1e9:,.1f}bn')
    k3.metric('Damage field left blank', f'{e25.damage_usd.isna().mean():.1%} of events')
    k4.metric('State-months with no damage', f'{(sm25.damage_musd == 0).mean():.1%}')
    st.caption('50 states, nominal USD. A state-month is one state in one calendar month (for example Florida, September 2022): '
               'the unit of Q1. 50 states x 60 months = 3,000 state-months.')

    by_state = e25.groupby('STATE').agg(damage=('damage_usd', 'sum'), events=('EVENT_ID', 'size')).reset_index()
    by_state['damage'] = (by_state.damage / 1e6).clip(lower=0.01)
    m1, m2 = st.columns(2)
    with m1:
        show(state_map(by_state, 'damage', alt.Scale(type='log', scheme='orangered'), 'USD m'),
             'Where is the damage? Total recorded damage per state', 380)
    with m2:
        show(state_map(by_state, 'events', alt.Scale(scheme='blues'), 'events', ',.0f'),
             'Where are the events? Number of reported events per state', 380)

    order, palette = CAT_ORDER, CAT_COLOURS
    sample = {2021: '2021 history', 2022: '2022 train', 2023: '2023 train', 2024: '2024 train', 2025: '2025 test'}
    YEAR_AXIS = alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' ')", labelOverlap=False)
    by_year = e25.assign(YEAR=e25.YEAR.map(sample)).groupby(['YEAR', 'group']).agg(damage=('damage_usd', lambda s: s.sum() / 1e9), events=('EVENT_ID', 'size')).reset_index()
    colour = alt.Color('group:N', title='Catastrophe', sort=order, scale=alt.Scale(domain=order, range=palette),
                       legend=alt.Legend(labelLimit=260))
    y1, y2 = st.columns(2)
    with y1:
        show(alt.Chart(by_year).mark_bar().encode(x=alt.X('YEAR:O', title=None, axis=YEAR_AXIS),
             y=alt.Y('damage:Q', title='USD bn'), color=colour, order=alt.Order('group:N'),
             tooltip=['YEAR', 'group', alt.Tooltip('damage:Q', format='.2f', title='USD bn')]),
             'Damage per year by type of catastrophe', 320,
             note='Why does damage drop in 2025, the test year? Hurricanes and tropical storms: USD 16.0bn in 2022, 8.1bn in 2024 '
                  'and none in 2025. Without them, 2025 (USD 4.6bn) is close to 2022 (4.7bn) but below 2023 '
                  '(12.5bn, with the Maui wildfire) and 2024 (7.7bn). It is not a reporting lag: the November 2026 NOAA release '
                  'adds only 1.6% events and 3% damage to the August release of 2025. 2021 is only used to build the '
                  'history inputs of 2022; 2026 is kept out.')
    with y2:
        show(alt.Chart(by_year).mark_bar().encode(x=alt.X('YEAR:O', title=None, axis=YEAR_AXIS),
             y=alt.Y('events:Q', title='events'), color=colour, order=alt.Order('group:N'),
             tooltip=['YEAR', 'group', 'events']), 'Events per year by type of catastrophe', 320)

    by_month = e25.groupby(['MONTH', 'group']).agg(damage=('damage_usd', lambda s: s.sum() / 1e9),
                                                   events=('EVENT_ID', 'size')).reset_index()
    by_month['month'] = by_month.MONTH.map(lambda m: MONTHS[m - 1])
    s1, s2 = st.columns(2)
    with s1:
        show(alt.Chart(by_month).mark_bar().encode(x=alt.X('month:N', sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
             y=alt.Y('events:Q', title='events'), color=colour, tooltip=['month', 'group', 'events']),
             'Events by calendar month', 320)
    with s2:
        show(alt.Chart(by_month).mark_bar().encode(x=alt.X('month:N', sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
             y=alt.Y('damage:Q', title='USD bn'), color=colour,
             tooltip=['month', 'group', alt.Tooltip('damage:Q', format='.2f', title='USD bn')]),
             'Damage by calendar month', 320)

    types = e25.groupby('EVENT_TYPE').agg(damage=('damage_usd', lambda s: s.sum() / 1e9), events=('EVENT_ID', 'size'),
                                          blank=('damage_usd', lambda s: s.isna().mean())).reset_index()
    t1, t2 = st.columns(2)
    with t1:
        show(alt.Chart(types.nlargest(12, 'damage')).mark_bar(color=RED).encode(
             y=alt.Y('EVENT_TYPE:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)), x=alt.X('damage:Q', title='USD bn'),
             tooltip=['EVENT_TYPE', alt.Tooltip('damage:Q', format='.2f')]), 'Which catastrophes cause the most damage? (top 12)', 340)
    with t2:
        show(alt.Chart(types.nlargest(12, 'events')).mark_bar(color=BLUE).encode(
             y=alt.Y('EVENT_TYPE:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)), x=alt.X('events:Q', title='events'),
             tooltip=['EVENT_TYPE', 'events']), 'Which catastrophes are most frequent? (top 12)', 340)

    h1, h2 = st.columns(2)
    with h1:
        hist_state = st.selectbox('State', ['All states'] + sorted(core.STATES), key='hist_state')
    chosen = sm25 if hist_state == 'All states' else sm25[sm25.STATE == hist_state]
    positive = chosen[chosen.damage_musd > 0].assign(log10=lambda d: np.log10(d.damage_musd * 1e6))
    median = chosen.damage_musd.median()
    with h1:
        show(alt.Chart(positive).mark_bar(color=GREY).encode(
             x=alt.X('log10:Q', bin=alt.Bin(step=0.5), title='Damage in one state-month, USD (log10: 3 = 1,000, 6 = 1m, 9 = 1bn)'),
             y=alt.Y('count():Q', title='state-months')),
             f'How much damage does {"one state" if hist_state == "All states" else hist_state.title()} record in one month?', 280,
             note=f'Each bar counts state-months (one state in one month). Median: USD {median:,.2f}m. Not shown: '
                  f'{(chosen.damage_musd == 0).sum():,} of {len(chosen):,} state-months with no recorded damage. Zeros plus a very long tail are why Q1 uses a Tweedie or '
                  'Poisson loss and not ordinary least squares.')
    rec = core.state_recording(ev)
    with h2:
        show(state_map(rec, 'missing_share', alt.Scale(scheme='purples', domain=[0, 1]), 'blank', '.0%'),
             'How often is the damage field left blank? Share of events per state', 320)

    st.markdown('#### Missing damage: what kind of missing is it?')
    b1, b2 = st.columns(2)
    with b1:
        show(alt.Chart(types[types.events >= 3000]).mark_bar(color='#756bb1').encode(
             y=alt.Y('EVENT_TYPE:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
             x=alt.X('blank:Q', title='share of events with the damage field blank', axis=alt.Axis(format='%')),
             tooltip=['EVENT_TYPE', alt.Tooltip('blank:Q', format='.1%'), 'events']),
             'Blank damage by catastrophe (types with 3,000+ events)', 360)
    with b2:
        st.markdown('**Not missing completely at random (MCAR).** The share of blanks depends on the state (0.2% in Louisiana, '
                    '70% in Maine) and on the type of catastrophe (0% for floods, 38% for strong wind), and it is 2.4 times '
                    'lower when people were hurt (9.4% vs 22.3% across all records, territories included). So blanks are more common for minor events and depend on '
                    'how each forecast office records damage.')
        st.markdown('**How the reports deal with it.** Blank damage is never imputed. Q1 forecasts *recorded* damage: a blank '
                    'adds nothing to a state-month total. Q2 uses only events with a recorded value and compares states for '
                    'the same event type and month, which is valid if the blanks are random within those groups (MAR); if '
                    'small damages are left blank more often (MNAR), the state effects partly measure recording practice. '
                    'Q3 does not use damage.')

    st.markdown('#### Dependence and data size')
    st.caption('All on the training years 2022-2024 (autocorrelation and spatial checks on 2022-2025), never on 2026.')
    corr, vif = core.input_correlation(data)
    d1, d2 = st.columns(2)
    with d1:
        long = corr.reset_index(names='a').melt('a', var_name='b', value_name='r')
        heat = alt.Chart(long).mark_rect().encode(
            x=alt.X('a:N', title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y('b:N', title=None),
            color=alt.Color('r:Q', scale=alt.Scale(scheme='redblue', domain=[-1, 1], reverse=True), title='correlation'))
        text = alt.Chart(long).mark_text(fontSize=14).encode(x='a:N', y='b:N', text=alt.Text('r:Q', format='.2f'),
                                                             color=alt.condition('abs(datum.r) > 0.7', alt.value('white'), alt.value('black')))
        show(heat + text, 'Are the history inputs of Q1 strongly correlated?', 260)
        st.markdown('**No multicollinearity.** The largest correlation between the three (log) history inputs is '
                    f'{corr.where(~np.eye(3, dtype=bool)).abs().max().max():.2f}, and the variance inflation factors are '
                    + ', '.join(f'{v:.2f} ({k})' for k, v in vif.items()) +
                    '. A VIF above 5 to 10 would be a problem; these are close to 1. The state and month effects are '
                    'dummies of a balanced grid (every state in every month), so they are not collinear either.')
    acf, band = core.autocorrelation(data)
    with d2:
        bars = alt.Chart(acf).mark_bar(color=BLUE).encode(x=alt.X('lag:O', title='lag (months)', axis=alt.Axis(labelAngle=0)),
                                                         y=alt.Y('r:Q', title='autocorrelation'), tooltip=[alt.Tooltip('r:Q', format='.2f')])
        rules = alt.Chart(pd.DataFrame({'y': [band, -band]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y='y:Q')
        show(bars + rules, 'Is there temporal dependence? Autocorrelation of monthly damage', 260,
             note='Log damage of each state minus its own average, pooled over the 50 states. Dashed: 95% band for no dependence.')
        st.markdown(f'**Yes.** A month is like the month before (lag 1: {acf.r[0]:.2f}) and like the same month a year '
                    f'earlier (lag 12: {acf.r[11]:.2f}), and unlike the month half a year away (lag 6: {acf.r[5]:.2f}): that '
                    'is the season. This is why Q1 uses the recent history and the calendar month as inputs, why the '
                    'cross-validation is time-ordered and never random, and why the Assurance report uses Newey-West errors.')
    m = spatial()
    rows = [{'value': k, "Moran's I": f'{i:.2f}', 'p-value': f'{p:.3f}'} for k, (i, p) in m.items()]
    sp1, sp2 = st.columns(2)
    with sp1:
        st.markdown("**Is there spatial dependence? Moran's I with each state's 5 nearest states**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.markdown("**Yes, moderate.** Neighbouring states are more alike than random pairs, both in how much damage "
                    "they record and in how often they record it (I = 0 would mean no spatial pattern; p from 999 random "
                    "reshuffles of the states). Neighbours share storms: one hurricane or tornado outbreak hits several "
                    "states in the same month. Q1 uses a separate effect for each state, so the levels are covered, but the "
                    "errors of neighbouring states in the same month are related, and so the 50 errors of one month count "
                    "as fewer than 50 independent checks. Q2 clusters by storm episode, which covers episodes that cross "
                    "a state border.")
    with sp2:
        st.markdown('**Is there enough data?**')
        st.markdown('- **For the average (Q1):** 1,800 training state-months (50 states x 36 months) for about 66 GLM '
                    'coefficients: about 27 rows per coefficient, enough for a stable mean.\n'
                    '- **For the tail (Q1):** thin. The damage is driven by a few hurricane months, and 2022-2024 hold only '
                    'about two big hurricane seasons, so state-specific seasons and extreme months are poorly pinned down. '
                    'This is why the intervals are wide.\n'
                    '- **For Q2:** 38,062 storm episodes, so the state effects are precise for most states; small states '
                    '(few events) get wide intervals.\n'
                    '- **For Q3:** 8,225 tornadoes but few unwarned strong ones, so the effect for violent tornadoes rests '
                    'on few cases.')

# ---------------------------------------------------------------------------
NAMES = {'hist_12m': 'damage, last 12 months', 'same_month_ly': 'damage, same month last year', 'events_12m': 'events, last 12 months'}


def _facet_partial(points, lines):
    charts = []
    for name in points.input.unique():
        p, l = points[points.input == name], lines[lines.input == name]
        dots = alt.Chart(p).mark_circle(size=60, color=BLUE).encode(
            x=alt.X('x:Q', title=NAMES.get(name, name)), y=alt.Y('pr:Q', title='partial residual'))
        charts.append((dots + alt.Chart(l).mark_line(color=RED).encode(x='x:Q', y='pr:Q')).properties(width=220, height=220))
    return alt.hconcat(*charts)


def chart_for(key):
    """Visual check behind an assumption: (chart, title) or None. Uses 2022-2025, as Model Development I."""
    known = data[data.damage_musd.notna() & (data.YEAR <= 2025)]
    if key == 'season':
        d = known[known.STATE.isin(['FLORIDA', 'KANSAS', 'TEXAS'])].groupby(['STATE', 'MONTH']).damage_musd.mean().reset_index()
        d['month'] = d.MONTH.map(lambda m: MONTHS[m - 1])
        return alt.Chart(d).mark_line(point=True).encode(
            x=alt.X('month:N', sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y('damage_musd:Q', title='Mean damage, USD m (log)', scale=alt.Scale(type='symlog')),
            color=alt.Color('STATE:N', title=None)), 'Each state has its own season'
    if key == 'years':
        e = ev[ev.YEAR.between(2022, 2025)].assign(group=lambda d: core.catastrophe_group(d.EVENT_TYPE))
        d = e.groupby(['YEAR', 'group']).damage_usd.sum().div(1e9).reset_index()
        return alt.Chart(d).mark_bar().encode(x=alt.X('YEAR:O', title=None, axis=alt.Axis(labelAngle=0)),
                                              y=alt.Y('damage_usd:Q', title='USD bn'),
                                              color=alt.Color('group:N', title='Catastrophe', sort=CAT_ORDER,
                                                              scale=alt.Scale(domain=CAT_ORDER, range=CAT_COLOURS),
                                                              legend=alt.Legend(labelLimit=260)),
                                              tooltip=['YEAR', 'group', alt.Tooltip('damage_usd:Q', format='.2f', title='USD bn')]), \
            'Damage changes a lot from year to year, mostly through hurricanes'
    if key == 'partial_residuals':
        points, lines = partial_residuals()
        return _facet_partial(points, lines), \
            'Partial residuals: dots should follow the red line if the input acts log-linearly'
    if key == 'tweedie_power':
        d = core.tweedie_power_curve()
        return alt.Chart(d).mark_line(point=True, color=BLUE).encode(
            x=alt.X('power:Q', title='Tweedie power p (1 = Poisson, 2 = Gamma)', scale=alt.Scale(domain=[0.95, 1.85]), axis=alt.Axis(values=[1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 1.65, 1.8], format='.2f')),
            y=alt.Y('best_cv_deviance:Q', title='best CV deviance (lower is better)', scale=alt.Scale(zero=False)),
            tooltip=['power', alt.Tooltip('best_cv_deviance:Q', format='.2f')]), \
            'Cross-validated deviance by Tweedie power: the best is p = 1.0, the Poisson case'
    if key == 'extrapolation':
        d, top = extrapolation()
        lines = alt.Chart(d).mark_line().encode(
            x=alt.X('hist_12m:Q', title='damage in the last 12 months, USD m (log)', scale=alt.Scale(type='log')), y=alt.Y('forecast:Q', title='forecast, USD m'),
            color=alt.Color('model:N', title=None, legend=alt.Legend(orient='top', labelLimit=260)))
        rule = alt.Chart(pd.DataFrame({'x': [top]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x='x:Q')
        return lines + rule, \
            f'Florida, Sep 2024, with the last 12 months moved from 0 to 3x the training maximum (dashed, USD {top:,.0f}m)'
    if key == 'qq':
        d = core.normal_qq(core.q2_effects().theta)
        diag = alt.Chart(pd.DataFrame({'a': [-2.5, 2.5]})).mark_line(color=GREY, strokeDash=[4, 4]).encode(x='a:Q', y='a:Q')
        pts = alt.Chart(d).mark_circle(size=50, color=BLUE).encode(
            x=alt.X('normal_quantile:Q', title='normal quantile'), y=alt.Y('state_effect_standardised:Q', title='state effect (standardised)'))
        return diag + pts, 'Normal Q-Q plot of the 50 state effects: on the dashed line if they are normal'
    if key == 'state_levels':
        d = known.groupby('STATE').damage_musd.mean().clip(lower=0.01).reset_index()
        return state_map(d, 'damage_musd', alt.Scale(type='log', scheme='orangered'), 'USD m'), 'Average monthly damage per state'
    if key == 'variance_mean':
        d = known.groupby('STATE').damage_musd.agg(['mean', 'var']).query('mean > 0 and var > 0')
        slope = np.polyfit(np.log(d['mean']), np.log(d['var']), 1)[0]
        return alt.Chart(d.reset_index()).mark_point(color=BLUE).encode(
            x=alt.X('mean:Q', scale=alt.Scale(type='log'), title='Mean per state (log)'),
            y=alt.Y('var:Q', scale=alt.Scale(type='log'), title='Variance per state (log)'), tooltip='STATE'), \
            f'Slope {slope:.2f}: a Tweedie power between 1 and 2 needs a slope between 1 and 2'
    if key == 'missing':
        return state_map(core.state_recording(ev), 'missing_share', alt.Scale(scheme='purples', domain=[0, 1]), 'blank', '.0%'), \
            'Share of events with the damage field blank, per state: far from random'
    t = tornadoes()
    if t is None:
        return None
    if key == 'confounding':
        d = t.dropna(subset=['lead_time_min']).assign(strong=lambda x: x.EF_GROUP.isin(['EF2 (strong)', 'EF3+ (violent)']),
                                                      lead=lambda x: x.LEAD_TIME_BIN.astype(str))
        d = d.groupby('lead').strong.mean().reset_index()
        return alt.Chart(d).mark_bar(color=RED).encode(
            x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('strong:Q', title='Share EF2 or stronger', axis=alt.Axis(format='%'))), 'Stronger tornadoes get longer warnings'
    if key == 'overlap':
        d = (t.dropna(subset=['lead_time_min']).assign(lead=lambda x: x.LEAD_TIME_BIN.astype(str))
             .groupby(['EF_GROUP', 'lead']).size().reset_index(name='tornadoes'))
        base = alt.Chart(d).encode(
            x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('EF_GROUP:N', title=None))
        cells = base.mark_rect().encode(color=alt.Color('tornadoes:Q', scale=alt.Scale(type='log')), tooltip='tornadoes')
        return cells + base.mark_text(fontSize=13).encode(text='tornadoes:Q'), \
            'Tornadoes per cell: small cells mean little overlap'
    return None


with assumptions:
    st.subheader('Model assumptions: what does each model assume, and does it hold?')
    st.markdown('This tab is only about **assumptions**. For each question, each candidate model is shown, then every '
                'assumption is checked against the data: 🟢 holds, 🟡 partly, 🔴 does not hold, with the evidence and, '
                'where possible, a chart.')
    question = st.radio('Show the models for', list(core.ASSUMPTIONS), horizontal=True)
    st.info(core.QUESTIONS[question])
    for model_name, rows in core.ASSUMPTIONS[question].items():
        with st.expander(model_name):
            st.latex(core.EQUATIONS[model_name])
            st.markdown(core.EXPLAIN[model_name])
            st.markdown('---')
            for text, status, evidence, key in rows:
                st.markdown(f'**{STATUS[status]} Assumption: {text}**  \n{evidence}')
                found = chart_for(key) if key else None
                if found is not None:
                    show(found[0], found[1], 260)

# ---------------------------------------------------------------------------
with q1:
    st.subheader('How much property damage should a state expect next month?')
    c1, c2, c3 = st.columns([1, 1, 2])
    months = data[['YEAR', 'MONTH']].drop_duplicates()
    months = months[core.month_index(months.YEAR, months.MONTH) >= core.month_index(*core.FIRST_FORECAST)]
    months = months.sort_values(['YEAR', 'MONTH'], ascending=False)
    labels = [f'{MONTHS[m - 1]} {y}' for y, m in zip(months.YEAR, months.MONTH)]
    with c1:
        pick = st.selectbox('Forecast month', labels, help='Sep 2026 is a real forecast (not published yet). '
                            'Earlier months show what the model would have said, next to what happened.')
        year, month = (int(v) for v in months.iloc[labels.index(pick)][['YEAR', 'MONTH']])
    with c2:
        state_list = sorted(data.STATE.unique())
        state = st.selectbox('State', state_list, index=state_list.index('FLORIDA'))
    with c3:
        model = st.radio('Model', list(core.MODEL_LABELS), format_func=core.MODEL_LABELS.get)
    what, why = MODEL_TEXT[model]
    st.info(f'**What this model does:** {what}  \n**Why it is a candidate:** {why}')

    fit = fitted(year, month, model)
    all_states = core.forecast_all_states(data, year, month, model, fitted=fit)
    log_color = alt.Scale(type='log', scheme='orangered')
    m1, m2 = st.columns(2)
    with m1:
        show(state_map(all_states.assign(forecast_musd=all_states.forecast_musd.clip(lower=0.01)), 'forecast_musd', log_color, 'USD m'),
             f'Forecast for {pick}, USD m', 380)
    with m2:
        if all_states.damage_musd.notna().all():
            show(state_map(all_states.assign(damage_musd=all_states.damage_musd.clip(lower=0.01)), 'damage_musd', log_color, 'USD m'),
                 f'What happened in {pick}, USD m', 380)
        else:
            show(state_map(all_states.assign(hist_12m=all_states.hist_12m.clip(lower=0.01)), 'hist_12m', log_color, 'USD m'),
                 f'{pick} is not published yet. Instead: damage in the last 12 months, USD m', 380)
    st.caption('Colours on a log scale (see below). Hover over a state for its number.')

    result = core.forecast(data, state, year, month, model, fitted=fit)
    a, b, c = st.columns(3)
    a.metric(f'Forecast, {state.title()}', f"USD {result['forecast_musd']:,.1f}m")
    lo, hi = result['low_musd'], result['high_musd']
    b.metric('8 in 10 months', f"USD {lo:,.1f} to {hi:,.1f}m",
             help='The 80% interval: 1 month in 10 should come in below it and 1 in 10 above it.')
    c.metric('What happened', 'not published yet' if result['observed_musd'] is None else f"USD {result['observed_musd']:,.1f}m")
    st.caption(f'**8 in 10 months: USD {lo:,.1f} to {hi:,.1f}m; 1 in 10 months exceeds {hi:,.1f}m**, sometimes by far '
               '(one hurricane). How it is built: in the 2025 backtest, actual damage was compared with the forecast month by '
               'month; the 10% and 90% of that ratio set the range. The lower end is 0 when more than 1 in 10 months recorded no '
               'damage. The range lies below the forecast because the forecast is an average, pulled up by a few huge months, '
               f'so most ordinary months land well below it. Check on 2026 (never used to build it): {core.coverage(model):.0%} '
               'of state-months fell inside. Caveat: 2025 had no hurricane damage, so in a big hurricane season the upper end is '
               'probably too low.')

    log_scale = st.toggle('Log scale', value=True)
    y_scale = alt.Scale(type='symlog') if log_scale else alt.Scale()
    hist = data[(data.STATE == state) & data.damage_musd.notna()].assign(
        date=lambda d: pd.to_datetime(dict(year=d.YEAR, month=d.MONTH, day=1)))
    point = pd.DataFrame({'date': [pd.Timestamp(year, month, 1)], 'forecast': [result['forecast_musd']],
                          'low': [result['low_musd']], 'high': [result['high_musd']]})
    line = alt.Chart(hist).mark_line(color=GREY).encode(
        x=alt.X('date:T', title=None), y=alt.Y('damage_musd:Q', title='Damage, USD m', scale=y_scale),
        tooltip=[alt.Tooltip('date:T', format='%b %Y'), alt.Tooltip('damage_musd:Q', format=',.1f')])
    band = alt.Chart(point).mark_rule(color=RED, strokeWidth=4).encode(x='date:T', y='low:Q', y2='high:Q')
    dot = alt.Chart(point).mark_point(color=RED, size=100, filled=True).encode(x='date:T', y='forecast:Q')
    show(line + band + dot, f'{state.title()}: reported damage per month (grey), forecast and 80% interval (red)', 280)
    log_note()

    st.markdown('#### How the models were trained and tuned')
    st.markdown(
        '- **Training data:** state-months January 2022 to December 2024 (1,800 rows). 2021 only supplies '
        'the history inputs: damage in the previous 12 months, damage in the same month last year, events in the previous 12 months.\n'
        '- **What is fitted:** the coefficients (GLM), the trees (boosting) or the stored examples (k-NN), by minimising the model\'s loss on the training months.\n'
        '- **What is tuned:** the settings that are not fitted, such as the penalty, the number of trees or the number of neighbours. '
        'Every combination in a grid was tried (grid search).\n'
        '- **How settings are compared:** time-ordered cross-validation. Each quarter of 2023 and 2024 (8 folds) is forecast by a model '
        'fitted only on the months before it, and scored with the Tweedie deviance (power 1.5): lower is better.\n'
        '- **No leakage:** every step that learns from data (one-hot encoding, log and standardisation of the history '
        'inputs) sits inside one scikit-learn pipeline and is refitted on the training part of every fold. The inputs were '
        'fixed in advance, so there is no data-driven variable selection, and nothing is imputed. 2025 and 2026 were not '
        'used for training or tuning.\n'
        '- **Then:** the best setting is frozen and the model is refitted on all months before each forecast month.')
    with st.expander('The 8 validation folds (saved in outputs/develop/cv_folds.csv)'):
        st.dataframe(pd.read_csv(core.ROOT / 'outputs/develop/cv_folds.csv'), hide_index=True)
        st.caption('Every validation quarter starts after the last training month: the model never sees the months it is scored on.')
    summary = pd.read_csv(core.ROOT / 'outputs/develop/tuning_summary.csv')
    summary['chosen settings'] = summary.params.map(lambda p: ', '.join(f'{k} = {v:.3g}' if isinstance(v, float) else f'{k} = {v}'
                                                                       for k, v in json.loads(p).items()) or 'nothing to tune')
    summary['model'] = summary.model.map(core.MODEL_LABELS)
    summary['grid size'] = summary.grid_size.map(lambda g: '-' if pd.isna(g) else f'{int(g)} combinations')
    st.dataframe(summary[['model', 'grid size', 'chosen settings', 'cv_deviance']].rename(
        columns={'cv_deviance': 'CV deviance (lower is better)'}).round(2), hide_index=True)

    tuning_file = core.ROOT / f'outputs/develop/tuning_{model}.csv'
    if tuning_file.exists():
        tune = pd.read_csv(tuning_file)
        if model == 'glm_tweedie':
            chart = alt.Chart(tune).mark_line(point=True).encode(
                x=alt.X('param_m__alpha:Q', scale=alt.Scale(type='log'), title='Penalty alpha (log): larger = effects shrunk more'),
                y=alt.Y('cv_deviance:Q', scale=alt.Scale(type='log'), title='CV deviance (log)'), color=alt.Color('param_m__power:O', title='Tweedie power'),
                tooltip=['param_m__alpha', 'param_m__power', alt.Tooltip('cv_deviance:Q', format='.2f')])
            note = 'Each line is one Tweedie power. The best combination is power 1.0 with alpha = 3.16.'
        elif model == 'knn':
            chart = alt.Chart(tune).mark_line(point=True).encode(
                x=alt.X('param_m__n_neighbors:Q', title='Number of neighbours k'), y=alt.Y('cv_deviance:Q', title='CV deviance'),
                color=alt.Color('param_m__weights:N', title='Weights'),
                tooltip=['param_m__n_neighbors', 'param_m__weights', alt.Tooltip('cv_deviance:Q', format='.2f')])
            note = 'More neighbours average over more months and keep improving the CV score up to k = 600.'
        else:
            best = tune.groupby(['param_m__max_iter', 'param_m__learning_rate']).cv_deviance.min().reset_index()
            chart = alt.Chart(best).mark_line(point=True).encode(
                x=alt.X('param_m__max_iter:Q', title='Number of trees'), y=alt.Y('cv_deviance:Q', title='CV deviance (best over tree size)'),
                color=alt.Color('param_m__learning_rate:O', title='Learning rate'),
                tooltip=['param_m__max_iter', 'param_m__learning_rate', alt.Tooltip('cv_deviance:Q', format='.2f')])
            note = '240 combinations of learning rate, trees, leaves and leaf size; few small trees learned slowly score best.'
        show(chart, f'Tuning: {core.MODEL_LABELS[model]}, cross-validated error for every setting tried', 300, note)
    else:
        st.caption('The state average has no settings to tune.')

    with st.expander('Backtest: January 2025 to August 2026, one month ahead'):
        dev = pd.read_csv(core.ROOT / 'outputs/assure_q1/deviance_by_month.csv')
        dev['date'] = pd.to_datetime(dict(year=dev.YEAR, month=dev.MONTH, day=1))
        long = dev.melt(['YEAR', 'MONTH', 'date'], var_name='model', value_name='deviance')
        long['model'] = long.model.map(core.MODEL_LABELS)
        b1, b2 = st.columns(2)
        with b1:
            show(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X('date:T', title=None), y=alt.Y('deviance:Q', scale=alt.Scale(type='log'), title='Tweedie deviance (log)'),
                color=alt.Color('model:N', title=None, legend=alt.Legend(orient='bottom', columns=2))),
                'Error per month, all states (lower is better)')
        pred = pd.read_csv(core.PREDICTIONS)
        mine = pred[pred.STATE == state].assign(date=lambda d: pd.to_datetime(dict(year=d.YEAR, month=d.MONTH, day=1)))
        mine = mine.melt(['date'], [model, 'damage_musd'], var_name='series', value_name='usd_m')
        mine['series'] = mine.series.map({model: 'forecast', 'damage_musd': 'observed'})
        with b2:
            show(alt.Chart(mine).mark_line(point=True).encode(
                x=alt.X('date:T', title=None), y=alt.Y('usd_m:Q', scale=y_scale, title='USD m'),
                color=alt.Color('series:N', title=None, scale=alt.Scale(domain=['forecast', 'observed'], range=[RED, GREY]),
                                legend=alt.Legend(orient='bottom'))),
                f'{state.title()}: forecast vs observed')
        acc = pd.read_csv(core.ROOT / 'outputs/assure_q1/deviance_by_sample.csv', index_col=0).T
        acc['80% interval coverage, 2026'] = [f'{core.coverage(m):.0%}' for m in acc.index]
        st.dataframe(acc.rename(index=core.MODEL_LABELS).round(1))

# ---------------------------------------------------------------------------
with q2:
    st.subheader('Which states record damage more often than the national level?')
    st.markdown('For every event NOAA asks: was any property damage recorded? A logistic regression compares states '
                '**for the same event type and month**, so a state is not "high" just because it has more hurricanes. '
                'Standard errors are clustered by storm episode, because events of one storm are not independent (GEE).')
    eff = core.q2_effects()
    eff['odds_ratio'] = np.exp(eff.theta)
    eff['lo'], eff['hi'] = np.exp(eff.ci_low), np.exp(eff.ci_high)
    eff['abbr'] = eff.STATE.map(core.ABBREV)
    eff['col'] = eff.abbr.map(lambda a: core.TILES[a][0])
    eff['row'] = eff.abbr.map(lambda a: core.TILES[a][1])
    eff['signif'] = np.where(eff.lo > 1, 'more often', np.where(eff.hi < 1, 'less often', 'not different'))
    eff = eff.merge(core.state_recording(ev), on='STATE', how='left')

    chosen = st.selectbox('Pick a state', eff.STATE.sort_values(), index=int(np.where(eff.STATE.sort_values() == 'FLORIDA')[0][0]))
    row = eff[eff.STATE == chosen].iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric('Adjusted odds vs national level', f'x{row.odds_ratio:.2f}',
              help=f'95% CI x{row.lo:.2f} to x{row.hi:.2f}. x1 = like an average state for the same event types and months.')
    k1.caption(f'95% CI x{row.lo:.2f} to x{row.hi:.2f}: {row.signif}')
    k2.metric('Events with damage recorded (raw)', f'{row.positive_share:.0%}')
    k2.caption('Among events where the damage field was filled in.')
    k3.metric('Damage field left blank', f'{row.missing_share:.0%}')
    k3.caption('A high share means the state reports damage less systematically.')

    diverging = alt.Scale(type='log', scheme='redblue', reverse=True, domainMid=1)
    # Tile map: squares on a 12 x 8 grid (quantitative axes, so the layout never collapses).
    gx = alt.X('col:Q', axis=None, scale=alt.Scale(domain=[-0.6, 11.6]))
    gy = alt.Y('row:Q', axis=None, scale=alt.Scale(domain=[7.6, -0.6]))
    tiles = alt.Chart(eff).encode(x=gx, y=gy)
    squares = tiles.mark_square(size=1700, opacity=1).encode(
        color=alt.Color('odds_ratio:Q', scale=diverging, title='odds ratio'),
        tooltip=['STATE', alt.Tooltip('odds_ratio:Q', format='.2f', title='odds ratio'), 'signif'])
    outline = alt.Chart(eff[eff.STATE == chosen]).mark_square(size=1900, filled=False, stroke='black', strokeWidth=3).encode(x=gx, y=gy)
    text = tiles.mark_text(fontSize=13, fontWeight='bold').encode(
        text='abbr:N', color=alt.condition('datum.odds_ratio > 2.5 || datum.odds_ratio < 0.4', alt.value('white'), alt.value('black')))
    l, r = st.columns([3, 2])
    with l:
        show(squares + outline + text, 'Every state one tile: red = records damage more often, blue = less often', 420,
             'Same colour scale on both sides of 1: x2 and x0.5 are equally strong. Black frame: the state you picked.')
    with r:
        ends = pd.concat([eff.nsmallest(8, 'odds_ratio'), eff.nlargest(8, 'odds_ratio')])
        ends['side'] = np.where(ends.odds_ratio > 1, 'more often', 'less often')
        base = alt.Chart(ends).encode(y=alt.Y('STATE:N', sort=alt.EncodingSortField('odds_ratio', order='descending'), title=None))
        bars = base.mark_bar().encode(x=alt.X('odds_ratio:Q', scale=alt.Scale(type='log', domain=[0.05, 20]), title='odds ratio (log)'),
                                      x2=alt.datum(1), color=alt.Color('side:N', scale=alt.Scale(domain=['more often', 'less often'],
                                                                                              range=[RED, BLUE]), legend=None))
        whiskers = base.mark_rule(color='black').encode(x='lo:Q', x2='hi:Q')
        show(bars + whiskers, 'The 8 highest and 8 lowest, with 95% confidence intervals', 420)

    show(alt.Chart(eff).mark_text(fontSize=11, fontWeight='bold').encode(
         x=alt.X('missing_share:Q', title='Share of events with the damage field left blank', axis=alt.Axis(format='%')),
         y=alt.Y('odds_ratio:Q', scale=alt.Scale(type='log'), title='Adjusted odds ratio (log)'),
         text='abbr:N', color=alt.Color('signif:N', title=None, scale=alt.Scale(domain=['more often', 'not different', 'less often'],
                                                                                range=[RED, GREY, BLUE])),
         tooltip=['STATE', alt.Tooltip('missing_share:Q', format='.0%'), alt.Tooltip('odds_ratio:Q', format='.2f')]),
         'Risk or reporting? The effect next to how often a state leaves the damage field blank', 380,
         'If the state effects were only about risk, they would not line up with reporting habits. Where a state leaves many '
         'fields blank, its effect says as much about how it records damage as about how often damage happens.')

# ---------------------------------------------------------------------------
with q3:
    st.subheader('Do longer tornado warnings reduce injuries and deaths?')
    st.info('**Models:** (1) a naive comparison of casualties per tornado by warning lead time; '
            '(2) the champion, a Poisson regression that compares tornadoes of the same strength (EF rating), '
            'path size, month, hour and forecast office; (3) double machine learning, which removes what the '
            'controls predict from both lead time and casualties with boosted trees and then relates what is '
            'left. Data: 7,000 NOAA tornadoes 2021-2025 matched to NWS warnings (Iowa Environmental Mesonet).')
    est, checks = core.q3_estimates()
    t = tornadoes()
    if t is not None:
        pts = t.dropna(subset=['BEGIN_LAT', 'lead_time_min']).assign(lead=lambda d: d.LEAD_TIME_BIN.astype(str))
        pts = pts[['BEGIN_LAT', 'BEGIN_LON', 'lead', 'CASUALTIES', 'STATE', 'YEAR', 'TOR_F_SCALE', 'lead_time_min']]
        outline = alt.Chart(STATES_SHAPES).mark_geoshape(fill='#f2f2f2', stroke='white').project('albersUsa')
        dots = alt.Chart(pts).mark_circle(opacity=0.6).encode(
            longitude='BEGIN_LON:Q', latitude='BEGIN_LAT:Q',
            color=alt.Color('lead:N', title='Warning lead time (min)',
                            scale=alt.Scale(domain=core.models.LEAD_TIME_BINS, range=['#9e9e9e', '#fdd49e', '#fc8d59', '#b30000'])),
            size=alt.Size('CASUALTIES:Q', scale=alt.Scale(range=[8, 400]), title='Injuries + deaths'),
            tooltip=['STATE', 'YEAR', 'TOR_F_SCALE', alt.Tooltip('lead_time_min:Q', title='lead time (min)'), 'CASUALTIES']
        ).project('albersUsa')
        show((outline + dots).properties(width='container'),
             'Every matched tornado, 2021-2025: colour = warning lead time, size = injuries + deaths', 450)
        g1, g2 = st.columns(2)
        rated = t[t.EF_GROUP != 'not rated'].dropna(subset=['lead_time_min']).assign(lead=lambda d: d.LEAD_TIME_BIN.astype(str))
        naive = rated.groupby('lead').CASUALTIES.mean().reset_index()
        with g1:
            show(alt.Chart(naive).mark_bar(color=GREY).encode(
                x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('CASUALTIES:Q', title='Casualties per tornado')), 'Naive: longer warnings, MORE casualties?')
        by_ef = rated.groupby(['EF_GROUP', 'lead']).agg(cas=('CASUALTIES', 'mean'), n=('CASUALTIES', 'size')).reset_index()
        with g2:
            show(alt.Chart(by_ef).mark_line(point=True).encode(
                x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('cas:Q', scale=alt.Scale(type='symlog'), title='Casualties per tornado (log)'),
                color=alt.Color('EF_GROUP:N', title='Strength'), tooltip=['EF_GROUP', 'lead', alt.Tooltip('cas:Q', format='.2f'), 'n']),
                'Same comparison within each strength group')
        st.caption('Left: strong tornadoes are easier to spot, so they get longer warnings and also hurt more people. '
                   'That makes warnings look harmful. Right: comparing tornadoes of the same strength removes most of '
                   'that, which is what the champion model does more carefully.')
        share = (t.dropna(subset=['lead_time_min']).assign(warned=lambda d: d.lead_time_min > 0)
                 .groupby('STATE').agg(warned=('warned', 'mean'), n=('warned', 'size')).reset_index())
        show(state_map(share[share.n >= 10], 'warned', alt.Scale(scheme='greens', domain=[0, 1]), 'share warned', '.0%'),
             'Share of tornadoes warned before they hit (states with 10+ tornadoes)', 380)
    else:
        st.warning('data/tornado_leadtime.csv not found: run `python tornado_leadtime.py` for the maps.')

    st.markdown('#### What would more warning time do?')
    minutes = st.slider('Extra minutes of warning lead time', 0, 30, 10)
    eff3 = core.q3_effect(minutes, checks)
    a, b = st.columns(2)
    p, lo, hi = eff3['poisson_pct']
    a.metric('Poisson regression (champion)', f'{p:+.0f}% injuries and deaths')
    a.caption(f'95% CI {lo:+.0f}% to {hi:+.0f}%')
    p, lo, hi = eff3['dml_pct']
    b.metric('Double machine learning (challenger)', f'{p:+.0f}% injuries and deaths')
    b.caption(f'95% CI {lo:+.0f}% to {hi:+.0f}%')
    st.warning('Fragile: a hidden factor, for example how many people live along the path, that explains 2.9% '
               'of what is left of lead time and casualties would be enough to remove this effect.')
