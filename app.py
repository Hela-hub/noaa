"""NOAA Storm Damage Studio: the models of the reports, as an app.

Run (from the project root, after python fetch_data.py):
    streamlit run app.py

Tabs
    Q1 Forecast     next month's property damage for a state, with an 80% interval
    Q2 States       does a state record damage more often than the national level?
    Q3 Warnings     what longer tornado warnings do to injuries and deaths
    Assumptions     what each model assumes, and whether it holds (with a chart)
All numbers come from app_core.py, which the tests in tests/test_app.py check.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_core as core

st.set_page_config(page_title='NOAA Storm Damage Studio', layout='wide')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
STATUS = {'holds': '🟢 holds', 'partly': '🟡 partly', 'fails': '🔴 does not hold'}


@st.cache_data(show_spinner='Loading NOAA data (first time only)...')
def table():
    return core.load_table()


@st.cache_resource(show_spinner='Fitting the model on all earlier months...')
def fitted(year, month, model):
    return core.fit_for(table(), year, month, model)


@st.cache_data
def tornadoes():
    path = core.ROOT / 'data/tornado_leadtime.csv'
    if not path.exists():
        return None
    t = pd.read_csv(path)
    t['LEAD_TIME_BIN'] = core.models.lead_time_bin(t.lead_time_min).astype(str)
    return t.dropna(subset=['lead_time_min'])


st.title('NOAA Storm Damage Studio')
st.caption('NOAA Storm Events 2021 to Aug 2026 · models from the Model Development and Assurance reports')

try:
    data = table()
except FileNotFoundError:
    st.error('No NOAA files in data/. Run `python fetch_data.py` first, then reload this page.')
    st.stop()

q1, q2, q3, assumptions = st.tabs(['Q1 Forecast', 'Q2 States', 'Q3 Warnings', 'Assumptions'])

# ---------------------------------------------------------------------------
with q1:
    st.subheader('What property damage should we expect in a state next month?')
    left, right = st.columns([1, 2])
    with left:
        state = st.selectbox('State', sorted(data.STATE.unique()), index=sorted(data.STATE.unique()).index('FLORIDA'))
        months = data[['YEAR', 'MONTH']].drop_duplicates()
        months = months[core.month_index(months.YEAR, months.MONTH) >= core.month_index(*core.FIRST_FORECAST)]
        months = months.sort_values(['YEAR', 'MONTH'], ascending=False)
        labels = [f'{MONTHS[m - 1]} {y}' for y, m in zip(months.YEAR, months.MONTH)]
        pick = st.selectbox('Forecast month', labels, help='The newest month is the real forecast: '
                            'its damage is not published yet. Earlier months show what the model would '
                            'have said, next to what happened.')
        year, month = (int(v) for v in months.iloc[labels.index(pick)][['YEAR', 'MONTH']])
        model = st.radio('Model', list(core.MODEL_LABELS), format_func=core.MODEL_LABELS.get)
    result = core.forecast(data, state, year, month, model, fitted=fitted(year, month, model))
    with right:
        a, b, c = st.columns(3)
        a.metric('Forecast', f"USD {result['forecast_musd']:,.1f}m")
        b.metric('80% interval', f"{result['low_musd']:,.1f} to {result['high_musd']:,.1f}m")
        c.metric('Observed', 'not published yet' if result['observed_musd'] is None
                 else f"USD {result['observed_musd']:,.1f}m")
        if result['high_musd'] < result['forecast_musd']:
            st.warning('The interval lies below the forecast: in the 2025 backtest this model '
                       'overpredicted so often that 90% of months came in lower than its forecast.')
        hist = data[data.STATE == state].assign(date=lambda d: pd.to_datetime(dict(year=d.YEAR, month=d.MONTH, day=1)))
        hist = hist[hist.damage_musd.notna()]
        point = pd.DataFrame({'date': [pd.Timestamp(year, month, 1)], 'forecast': [result['forecast_musd']],
                              'low': [max(result['low_musd'], 1e-3)], 'high': [result['high_musd']]})
        y = alt.Y('damage_musd:Q', title='Damage, USD m (log)', scale=alt.Scale(type='symlog'))
        chart = (alt.Chart(hist).mark_line(color='#8a8a8a').encode(x=alt.X('date:T', title=None), y=y)
                 + alt.Chart(point).mark_rule(color='#d62728', strokeWidth=3).encode(x='date:T', y='low:Q', y2='high:Q')
                 + alt.Chart(point).mark_point(color='#d62728', size=90, filled=True).encode(x='date:T', y='forecast:Q'))
        st.altair_chart(chart.properties(height=280), width='stretch')
        st.caption('Grey: reported damage per month. Red: forecast and 80% interval. The model is refitted '
                   'on every month before the forecast month, as in the Assurance backtest.')
    with st.expander('Inputs used, and how good is this model?'):
        st.write({k: round(v, 2) for k, v in result['inputs'].items()})
        acc = pd.read_csv(core.ROOT / 'outputs/assure_q1/deviance_by_sample.csv', index_col=0).T
        acc['80% interval coverage, 2026'] = [core.coverage(m) for m in acc.index]
        st.dataframe(acc.rename(index=core.MODEL_LABELS).round(2))
        st.caption('Mean Tweedie deviance in the backtest (lower is better). The interval is the 10-90% range '
                   'of observed / forecast in 2025; its coverage is checked on 2026.')

# ---------------------------------------------------------------------------
with q2:
    st.subheader("Does a state record damage more often than the national level?")
    eff = core.q2_effects()
    chosen = st.selectbox('Highlight a state', eff.STATE, index=int(eff.index[eff.STATE == 'FLORIDA'][0]))
    eff['highlight'] = np.where(eff.STATE == chosen, 'chosen', 'other')
    base = alt.Chart(eff).encode(y=alt.Y('STATE:N', sort=list(eff.STATE), title=None))
    dots = base.mark_point(filled=True).encode(
        x=alt.X('theta:Q', title='Log-odds difference from the national level (95% CI)'),
        color=alt.Color('highlight:N', scale=alt.Scale(range=['#d62728', '#4c78a8']), legend=None))
    bars = base.mark_rule().encode(x='ci_low:Q', x2='ci_high:Q')
    st.altair_chart((bars + dots).properties(height=900), width='stretch')
    row = eff[eff.STATE == chosen].iloc[0]
    st.info(f"{chosen.title()}: odds of recorded damage x{np.exp(row.theta):.2f} the national level "
            f"(95% CI x{np.exp(row.ci_low):.2f} to x{np.exp(row.ci_high):.2f}), for the same event type and month. "
            'This reflects recording practice as much as risk.')

# ---------------------------------------------------------------------------
with q3:
    st.subheader('Do longer tornado warnings reduce injuries and deaths?')
    est, checks = core.q3_estimates()
    minutes = st.slider('Extra minutes of warning lead time', 0, 30, 10)
    eff3 = core.q3_effect(minutes, checks)
    a, b = st.columns(2)
    p, lo, hi = eff3['poisson_pct']
    a.metric('Poisson GLM (champion)', f'{p:+.0f}% casualties', help=f'95% CI {lo:+.0f}% to {hi:+.0f}%')
    a.caption(f'95% CI {lo:+.0f}% to {hi:+.0f}%')
    p, lo, hi = eff3['dml_pct']
    b.metric('Double ML (challenger)', f'{p:+.0f}% casualties')
    b.caption(f'95% CI {lo:+.0f}% to {hi:+.0f}%')
    st.warning('Fragile: a hidden confounder (e.g. how many people live along the path) explaining 2.9% '
               'of the leftover variation would remove this effect (Model Assurance I).')
    rows = []
    for label, key in [('Naive (benchmark)', 'naive'), ('Poisson GLM (champion)', 'poisson_adjusted')]:
        for group, v in est[key].items():
            if isinstance(v, dict):
                rows.append({'model': label, 'lead time vs 0 min': group.split('T.')[-1].rstrip(']'),
                             'rate ratio': v['rate_ratio'], '95% CI': f"{v['ci'][0]} to {v['ci'][1]}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption('The naive comparison says warnings increase casualties, because strong tornadoes '
               'are warned earlier. The champion holds EF rating, path size, month, hour and office fixed.')

# ---------------------------------------------------------------------------
def chart_for(key):
    """Visual check behind an assumption (None if there is no chart)."""
    known = data[data.damage_musd.notna()]
    if key == 'season':
        d = known[known.STATE.isin(['FLORIDA', 'KANSAS', 'TEXAS'])].groupby(['STATE', 'MONTH']).damage_musd.mean().reset_index()
        return alt.Chart(d).mark_line(point=True).encode(
            x=alt.X('MONTH:O', title='Month'), y=alt.Y('damage_musd:Q', title='Mean damage, USD m', scale=alt.Scale(type='symlog')),
            color='STATE:N')
    if key == 'years':
        d = known.groupby('YEAR').damage_musd.sum().div(1000).reset_index()
        return alt.Chart(d).mark_bar().encode(x='YEAR:O', y=alt.Y('damage_musd:Q', title='Total damage, USD bn'))
    if key == 'state_levels':
        d = known.groupby('STATE').damage_musd.mean().nlargest(15).reset_index()
        return alt.Chart(d).mark_bar().encode(y=alt.Y('STATE:N', sort='-x', title=None), x=alt.X('damage_musd:Q', title='Mean per month, USD m'))
    if key == 'variance_mean':
        d = known.groupby('STATE').damage_musd.agg(['mean', 'var']).query('mean > 0 and var > 0')
        slope = np.polyfit(np.log(d['mean']), np.log(d['var']), 1)[0]
        pts = alt.Chart(d.reset_index()).mark_point().encode(
            x=alt.X('mean:Q', scale=alt.Scale(type='log'), title='Mean per state (log)'),
            y=alt.Y('var:Q', scale=alt.Scale(type='log'), title='Variance per state (log)'), tooltip='STATE')
        return pts.properties(title=f'Slope {slope:.2f}: a Tweedie power between 1 and 2 needs a slope between 1 and 2')
    t = tornadoes()
    if t is None:
        return None
    if key == 'confounding':
        d = t.assign(strong=t.TOR_F_SCALE.isin(['EF2', 'EF3', 'EF4', 'EF5'])).groupby('LEAD_TIME_BIN').strong.mean().reset_index()
        return alt.Chart(d).mark_bar().encode(x=alt.X('LEAD_TIME_BIN:N', title='Lead time, minutes'),
                                              y=alt.Y('strong:Q', title='Share EF2 or stronger', axis=alt.Axis(format='%')))
    if key == 'overlap':
        d = t[t.TOR_F_SCALE.str.startswith('EF', na=False)].groupby(['TOR_F_SCALE', 'LEAD_TIME_BIN']).size().reset_index(name='tornadoes')
        return alt.Chart(d).mark_rect().encode(x=alt.X('LEAD_TIME_BIN:N', title='Lead time, minutes'), y=alt.Y('TOR_F_SCALE:N', title='EF rating'),
                                               color='tornadoes:Q', tooltip='tornadoes').properties(title='Tornadoes per cell: empty cells mean no overlap')
    return None


with assumptions:
    st.subheader('What does each model assume, and does it hold?')
    question = st.radio('Question', list(core.ASSUMPTIONS), horizontal=True)
    for model_name, rows in core.ASSUMPTIONS[question].items():
        with st.expander(model_name, expanded=False):
            for text, status, evidence, key in rows:
                st.markdown(f'**{text}** — {STATUS[status]}  \n{evidence}')
                chart = chart_for(key) if key else None
                if chart is not None:
                    st.altair_chart(chart.properties(height=220), width='stretch')
