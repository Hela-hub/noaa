"""US Storm Risk Explorer: the three questions of the reports, as an app.

Run (from the project root, after python fetch_data.py):
    streamlit run app.py

Tabs
    Q1 Damage forecast   next month's property damage per state, map + interval
    Q2 Recording         which states record damage more often than the national level
    Q3 Tornado warnings  what longer warnings do to injuries and deaths
    Assumptions          what each model assumes, and whether it holds (with a chart)
All numbers come from app_core.py, which tests/test_app.py checks.
Maps: US state shapes in static/us-10m.json (vega-datasets, US Census), served locally.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import app_core as core

st.set_page_config(page_title='US Storm Risk Explorer', layout='wide')
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
STATUS = {'holds': '🟢 holds', 'partly': '🟡 partly', 'fails': '🔴 does not hold'}
STATES_SHAPES = alt.topo_feature('app/static/us-10m.json', 'states')
MAP = dict(width='container', height=380)

MODEL_TEXT = {
    'baseline_state_mean': ('Forecast = the state\'s average monthly damage in all earlier months. '
                            'No season, no trend.',
                            'It is the bar every model must beat, and in the backtest it won: '
                            'lowest error over the 20 test months.'),
    'glm_tweedie': ('A regression on the log scale: state effect + month effect + recent history. '
                    'Tweedie/Poisson family, because damage is zero in a quarter of state-months '
                    'and has a very long tail.',
                    'Our champion from Model Development. It failed Assurance: one September effect '
                    'for all states spreads hurricane risk inland, and a strong penalty pulls quiet '
                    'states up to the national average.'),
    'boosting_poisson': ('25 small decision trees added one after another (gradient boosting), each '
                         'correcting the last; Poisson loss keeps forecasts positive.',
                         'Can learn interactions (state x month) that the GLM cannot, but 2,400 rows '
                         'are few for trees.'),
    'knn': ('Forecast = the average damage of the 600 most similar past state-months '
            '(similar month and history).',
            'A simple, model-free comparison; weak because similar history does not mean similar storms.'),
}


# ---------------------------------------------------------------------------
@st.cache_data(show_spinner='Loading NOAA data (first time only)...')
def table():
    return core.load_table()


@st.cache_resource(show_spinner='Fitting the model on all earlier months...')
def fitted(year, month, model):
    return core.fit_for(table(), year, month, model)


@st.cache_data(show_spinner='Loading tornadoes...')
def tornadoes():
    return core.load_tornadoes()


def state_map(values, field, title, scale, legend_title, tooltip_fmt=',.1f'):
    """Choropleth of one value per state (values needs columns id, STATE, field)."""
    return alt.Chart(STATES_SHAPES).mark_geoshape(stroke='white', strokeWidth=0.6).encode(
        color=alt.Color(f'{field}:Q', scale=scale, title=legend_title),
        tooltip=[alt.Tooltip('STATE:N', title='State'), alt.Tooltip(f'{field}:Q', title=legend_title, format=tooltip_fmt)],
    ).transform_lookup(lookup='id', from_=alt.LookupData(values, 'id', ['STATE', field])
    ).project('albersUsa').properties(title=title, **MAP)


def log_note():
    st.caption('Why a log scale? Damage ranges from almost zero to USD 16bn in one month (Hurricane Ian, '
               'Florida, Sep 2022). On a normal scale that one month flattens everything else to zero; '
               'on a log scale each step is ten times more, so small and large states are both readable.')


# ---------------------------------------------------------------------------
st.title('US Storm Risk Explorer')
st.markdown(
    'Storms cause billions of dollars of property damage in the US every year. Using the NOAA Storm '
    'Events Database (2021 to August 2026), this app answers three questions for anyone who plans '
    'for storm risk, such as an insurer, a state emergency office or a student of the data:  \n'
    '**Q1** How much damage should a state expect next month? · '
    '**Q2** Which states record damage more often than others? · '
    '**Q3** Do longer tornado warnings save lives?  \n'
    'Each tab answers one question with the models from the reports, and shows how much to trust them.')

try:
    data = table()
except FileNotFoundError:
    st.error('No NOAA files in data/. Run `python fetch_data.py` first, then reload this page.')
    st.stop()

q1, q2, q3, assumptions = st.tabs(['Q1 Damage forecast', 'Q2 Recording by state', 'Q3 Tornado warnings', 'Assumptions'])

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
    st.info(f'**What this model does:** {what}  \n**Why it is here:** {why}')

    fit = fitted(year, month, model)
    all_states = core.forecast_all_states(data, year, month, model, fitted=fit)
    log_color = alt.Scale(type='log', scheme='orangered')
    m1, m2 = st.columns(2)
    with m1:
        shown = all_states.assign(forecast_musd=all_states.forecast_musd.clip(lower=0.01))
        st.altair_chart(state_map(shown, 'forecast_musd', f'Forecast for {pick}, USD m', log_color, 'USD m'), width='stretch')
    with m2:
        if all_states.damage_musd.notna().all():
            shown = all_states.assign(damage_musd=all_states.damage_musd.clip(lower=0.01))
            st.altair_chart(state_map(shown, 'damage_musd', f'What happened in {pick}, USD m', log_color, 'USD m'), width='stretch')
        else:
            shown = all_states.assign(hist_12m=all_states.hist_12m.clip(lower=0.01))
            st.altair_chart(state_map(shown, 'hist_12m', 'Not published yet. Instead: damage in the last 12 months, USD m',
                                      log_color, 'USD m'), width='stretch')
    st.caption('Colours on a log scale (see below). Hover over a state for its number.')

    result = core.forecast(data, state, year, month, model, fitted=fit)
    a, b, c = st.columns(3)
    a.metric(f'Forecast, {state.title()}', f"USD {result['forecast_musd']:,.1f}m")
    b.metric('80% interval', f"{result['low_musd']:,.1f} to {result['high_musd']:,.1f}m",
             help='8 in 10 months should fall in this range. Lower end 0: one in four state-months has no damage at all.')
    c.metric('What happened', 'not published yet' if result['observed_musd'] is None else f"USD {result['observed_musd']:,.1f}m")
    if result['high_musd'] < result['forecast_musd']:
        st.warning('The interval lies below the forecast: this model overpredicted so often in 2025 '
                   'that 90% of months came in lower than its forecast. That is why it failed Assurance.')

    log_scale = st.toggle('Log scale', value=True)
    hist = data[(data.STATE == state) & data.damage_musd.notna()].assign(
        date=lambda d: pd.to_datetime(dict(year=d.YEAR, month=d.MONTH, day=1)))
    y_scale = alt.Scale(type='symlog') if log_scale else alt.Scale()
    point = pd.DataFrame({'date': [pd.Timestamp(year, month, 1)], 'forecast': [result['forecast_musd']],
                          'low': [result['low_musd']], 'high': [result['high_musd']]})
    line = alt.Chart(hist).mark_line(color='#7f7f7f').encode(
        x=alt.X('date:T', title=None), y=alt.Y('damage_musd:Q', title='Damage, USD m', scale=y_scale),
        tooltip=[alt.Tooltip('date:T', format='%b %Y'), alt.Tooltip('damage_musd:Q', format=',.1f')])
    band = alt.Chart(point).mark_rule(color='#d62728', strokeWidth=4).encode(x='date:T', y='low:Q', y2='high:Q')
    dot = alt.Chart(point).mark_point(color='#d62728', size=100, filled=True).encode(x='date:T', y='forecast:Q')
    st.altair_chart((line + band + dot).properties(title=f'{state.title()}: reported damage per month (grey), '
                                                   'forecast and 80% interval (red)', height=260), width='stretch')
    log_note()

    with st.expander('How good is this model? (backtest January 2025 to August 2026)'):
        b1, b2 = st.columns(2)
        dev = pd.read_csv(core.ROOT / 'outputs/assure_q1/deviance_by_month.csv')
        dev['date'] = pd.to_datetime(dict(year=dev.YEAR, month=dev.MONTH, day=1))
        long = dev.melt(['YEAR', 'MONTH', 'date'], var_name='model', value_name='deviance')
        long['model'] = long.model.map(core.MODEL_LABELS).str.split(' \\(').str[0]
        with b1:
            st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X('date:T', title=None), y=alt.Y('deviance:Q', scale=alt.Scale(type='log'), title='Error (Tweedie deviance, log)'),
                color=alt.Color('model:N', legend=alt.Legend(orient='bottom', columns=2))).properties(
                title='Error per month, all states (lower is better)', height=300), width='stretch')
        pred = pd.read_csv(core.PREDICTIONS)
        mine = pred[pred.STATE == state].assign(date=lambda d: pd.to_datetime(dict(year=d.YEAR, month=d.MONTH, day=1)))
        mine = mine.melt(['date'], [model, 'damage_musd'], var_name='series', value_name='usd_m')
        mine['series'] = mine.series.map({model: 'forecast', 'damage_musd': 'observed'})
        with b2:
            st.altair_chart(alt.Chart(mine).mark_line(point=True).encode(
                x=alt.X('date:T', title=None), y=alt.Y('usd_m:Q', scale=y_scale, title='USD m'),
                color=alt.Color('series:N', scale=alt.Scale(domain=['forecast', 'observed'], range=['#d62728', '#7f7f7f']),
                                legend=alt.Legend(orient='bottom'))
            ).properties(title=f'{state.title()}: forecast vs observed in the backtest', height=300), width='stretch')
        acc = pd.read_csv(core.ROOT / 'outputs/assure_q1/deviance_by_sample.csv', index_col=0).T
        acc['interval coverage 2026 (target 80%)'] = [f'{core.coverage(m):.0%}' for m in acc.index]
        st.dataframe(acc.rename(index=core.MODEL_LABELS).round(1))

# ---------------------------------------------------------------------------
with q2:
    st.subheader('Which states record damage more often than the national level?')
    st.info('**Model:** logistic regression for "did this event record any property damage?", with event '
            'type and month held fixed, estimated by GEE with standard errors clustered by storm episode '
            '(events of one storm are not independent). **Read it as:** odds of recorded damage compared '
            'with an average state for the same kind of event. It mixes real risk with how carefully each '
            'state fills in the damage field.')
    eff = core.q2_effects()
    eff['odds_ratio'] = np.exp(eff.theta)
    eff['id'] = eff.STATE.map(core.FIPS)
    diverging = alt.Scale(type='log', scheme='blueorange', domainMid=1)
    st.altair_chart(state_map(eff, 'odds_ratio', 'Odds of recorded damage vs the national level (1 = average)',
                              diverging, 'odds ratio', '.2f'), width='stretch')
    st.caption('Orange: records damage more often; blue: less often. Odds ratio on a log scale, so x2 and x0.5 are equally far from 1.')
    chosen = st.selectbox('Look at one state', eff.STATE, index=int(eff.index[eff.STATE == 'FLORIDA'][0]))
    row = eff[eff.STATE == chosen].iloc[0]
    st.metric(f'{chosen.title()}: odds vs national level', f'x{row.odds_ratio:.2f}')
    st.caption(f'95% confidence interval x{np.exp(row.ci_low):.2f} to x{np.exp(row.ci_high):.2f}.')
    eff['highlight'] = np.where(eff.STATE == chosen, 'chosen', 'other')
    eff['lo'], eff['hi'] = np.exp(eff.ci_low), np.exp(eff.ci_high)
    base = alt.Chart(eff).encode(y=alt.Y('STATE:N', sort=list(eff.STATE), title=None))
    dots = base.mark_point(filled=True, size=50).encode(
        x=alt.X('odds_ratio:Q', scale=alt.Scale(type='log'), title='Odds ratio with 95% CI (log scale)'),
        color=alt.Color('highlight:N', scale=alt.Scale(domain=['chosen', 'other'], range=['#d62728', '#4c78a8']), legend=None),
        tooltip=['STATE', alt.Tooltip('odds_ratio:Q', format='.2f')])
    bars = base.mark_rule().encode(x='lo:Q', x2='hi:Q')
    rule = alt.Chart(pd.DataFrame({'x': [1]})).mark_rule(strokeDash=[4, 4]).encode(x='x:Q')
    with st.expander('All 50 states with confidence intervals'):
        st.altair_chart((bars + dots + rule).properties(height=850), width='stretch')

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
        st.altair_chart((outline + dots).properties(title='Every matched tornado, 2021-2025: colour = warning lead time, '
                                                    'size = injuries + deaths', width='container', height=450), width='stretch')
        g1, g2 = st.columns(2)
        rated = t[t.EF_GROUP != 'not rated'].dropna(subset=['lead_time_min']).assign(lead=lambda d: d.LEAD_TIME_BIN.astype(str))
        naive = rated.groupby('lead').CASUALTIES.mean().reset_index()
        with g1:
            st.altair_chart(alt.Chart(naive).mark_bar(color='#7f7f7f').encode(
                x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)'),
                y=alt.Y('CASUALTIES:Q', title='Casualties per tornado')).properties(
                title='Naive: longer warnings, MORE casualties?', height=300), width='stretch')
        by_ef = rated.groupby(['EF_GROUP', 'lead']).agg(cas=('CASUALTIES', 'mean'), n=('CASUALTIES', 'size')).reset_index()
        with g2:
            st.altair_chart(alt.Chart(by_ef).mark_line(point=True).encode(
                x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)'),
                y=alt.Y('cas:Q', scale=alt.Scale(type='symlog'), title='Casualties per tornado (log)'),
                color=alt.Color('EF_GROUP:N', title='Strength'), tooltip=['EF_GROUP', 'lead', alt.Tooltip('cas:Q', format='.2f'), 'n']
            ).properties(title='Same comparison within each strength group', height=300), width='stretch')
        st.caption('Left: strong tornadoes are easier to spot, so they get longer warnings and also hurt more people. '
                   'That makes warnings look harmful. Right: comparing tornadoes of the same strength removes most of '
                   'that, which is what the champion model does more carefully.')
        share = (t.dropna(subset=['lead_time_min']).assign(warned=lambda d: d.lead_time_min > 0)
                 .groupby('STATE').agg(warned=('warned', 'mean'), n=('warned', 'size')).reset_index())
        share = share[share.n >= 10].assign(id=lambda d: d.STATE.map(core.FIPS))
        st.altair_chart(state_map(share, 'warned', 'Share of tornadoes warned before they hit (states with 10+ tornadoes)',
                                  alt.Scale(scheme='greens', domain=[0, 1]), 'share warned', '.0%'), width='stretch')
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
               'of what is left of lead time and casualties would be enough to remove this effect (Model Assurance I).')

# ---------------------------------------------------------------------------
def chart_for(key):
    """Visual check behind an assumption (None if there is no chart)."""
    known = data[data.damage_musd.notna()]
    if key == 'season':
        d = known[known.STATE.isin(['FLORIDA', 'KANSAS', 'TEXAS'])].groupby(['STATE', 'MONTH']).damage_musd.mean().reset_index()
        return alt.Chart(d).mark_line(point=True).encode(
            x=alt.X('MONTH:O', title='Month'), y=alt.Y('damage_musd:Q', title='Mean damage, USD m (log)', scale=alt.Scale(type='symlog')),
            color='STATE:N').properties(title='Each state has its own season')
    if key == 'years':
        d = known.groupby('YEAR').damage_musd.sum().div(1000).reset_index()
        return alt.Chart(d).mark_bar().encode(x='YEAR:O', y=alt.Y('damage_musd:Q', title='Total damage, USD bn')).properties(
            title='Damage changes a lot from year to year')
    if key == 'state_levels':
        d = known.groupby('STATE').damage_musd.mean().reset_index().assign(id=lambda x: x.STATE.map(core.FIPS))
        return state_map(d, 'damage_musd', 'Average monthly damage per state', alt.Scale(type='log', scheme='orangered'), 'USD m')
    if key == 'variance_mean':
        d = known.groupby('STATE').damage_musd.agg(['mean', 'var']).query('mean > 0 and var > 0')
        slope = np.polyfit(np.log(d['mean']), np.log(d['var']), 1)[0]
        return alt.Chart(d.reset_index()).mark_point().encode(
            x=alt.X('mean:Q', scale=alt.Scale(type='log'), title='Mean per state (log)'),
            y=alt.Y('var:Q', scale=alt.Scale(type='log'), title='Variance per state (log)'), tooltip='STATE').properties(
            title=f'Slope {slope:.2f}: a Tweedie power between 1 and 2 needs a slope between 1 and 2')
    t = tornadoes()
    if t is None:
        return None
    if key == 'confounding':
        d = t.dropna(subset=['lead_time_min']).assign(strong=lambda x: x.EF_GROUP.isin(['EF2 (strong)', 'EF3+ (violent)']),
                                                      lead=lambda x: x.LEAD_TIME_BIN.astype(str))
        d = d.groupby('lead').strong.mean().reset_index()
        return alt.Chart(d).mark_bar().encode(x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)'),
                                              y=alt.Y('strong:Q', title='Share EF2 or stronger', axis=alt.Axis(format='%'))).properties(
            title='Stronger tornadoes get longer warnings')
    if key == 'overlap':
        d = (t.dropna(subset=['lead_time_min']).assign(lead=lambda x: x.LEAD_TIME_BIN.astype(str))
             .groupby(['EF_GROUP', 'lead']).size().reset_index(name='tornadoes'))
        return alt.Chart(d).mark_rect().encode(x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)'),
                                               y=alt.Y('EF_GROUP:N', title='Strength'), color='tornadoes:Q', tooltip='tornadoes'
                                               ).properties(title='Tornadoes per cell: small cells mean little overlap')
    return None


with assumptions:
    st.subheader('What does each model assume, and does it hold?')
    st.markdown('Every model rests on assumptions. Here each one is checked against the data: '
                '🟢 holds, 🟡 partly, 🔴 does not hold, with the evidence and, where possible, a chart.')
    question = st.radio('Question', list(core.ASSUMPTIONS), horizontal=True)
    for model_name, rows in core.ASSUMPTIONS[question].items():
        with st.expander(model_name):
            for text, status, evidence, key in rows:
                st.markdown(f'**{text}** — {STATUS[status]}  \n{evidence}')
                chart = chart_for(key) if key else None
                if chart is not None:
                    st.altair_chart(chart.properties(height=240), width='stretch')
