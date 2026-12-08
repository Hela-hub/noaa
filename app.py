"""US Storm Risk Explorer: the data and the three questions of the reports, as an app.

Run (from the project root, after python fetch_data.py):
    streamlit run app.py

Tabs
    Data (EDA)          what is in the NOAA data: where, when, which hazards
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
STATUS = {'holds': '🟢 holds', 'partly': '🟡 partly', 'fails': '🔴 does not hold'}
STATES_SHAPES = alt.topo_feature('app/static/us-10m.json', 'states')
BLUE, RED, GREY = '#2c6fbb', '#d62728', '#8c8c8c'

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


@st.cache_data(show_spinner='Loading tornadoes...')
def tornadoes():
    return core.load_tornadoes()


# ---------------------------------------------------------------------------
# Chart helpers (titles are written above the chart, so they are never cut off)
# ---------------------------------------------------------------------------
def show(chart, title=None, height=300, note=None):
    if title:
        st.markdown(f'**{title}**')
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
    known = data[data.damage_musd.notna()]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric('Reported events', f'{len(ev):,}')
    k2.metric('Recorded property damage', f'USD {ev.damage_usd.sum() / 1e9:,.1f}bn')
    k3.metric('Damage field left blank', f'{ev.damage_usd.isna().mean():.0%} of events')
    k4.metric('State-months with no damage', f'{(known.damage_musd == 0).mean():.0%}')
    st.caption('NOAA Storm Events details files, January 2021 to August 2026 (pinned releases, see fetch_data.py). '
               'One row per event, for example one county hit by one hailstorm. 2026 covers January to August only.')

    by_state = ev.groupby('STATE').agg(damage=('damage_usd', 'sum'), events=('EVENT_ID', 'size')).reset_index()
    by_state['damage'] = (by_state.damage / 1e6).clip(lower=0.01)
    m1, m2 = st.columns(2)
    with m1:
        show(state_map(by_state, 'damage', alt.Scale(type='log', scheme='orangered'), 'USD m'),
             'Where is the damage? Total recorded damage per state (log colour scale)', 380)
    with m2:
        show(state_map(by_state, 'events', alt.Scale(scheme='blues'), 'events', ',.0f'),
             'Where are the events? Number of reported events per state', 380)

    by_year = ev.groupby('YEAR').agg(damage=('damage_usd', lambda s: s.sum() / 1e9), events=('EVENT_ID', 'size')).reset_index()
    y1, y2 = st.columns(2)
    with y1:
        show(alt.Chart(by_year).mark_bar(color=RED).encode(x=alt.X('YEAR:O', title=None, axis=alt.Axis(labelAngle=0)),
             y=alt.Y('damage:Q', title='USD bn'), tooltip=['YEAR', alt.Tooltip('damage:Q', format='.1f')]),
             'Damage per year: a few hurricanes make the big years (2026: Jan-Aug)')
    with y2:
        show(alt.Chart(by_year).mark_bar(color=BLUE).encode(x=alt.X('YEAR:O', title=None, axis=alt.Axis(labelAngle=0)),
             y=alt.Y('events:Q', title='events'), tooltip=['YEAR', 'events']),
             'Events per year: much steadier than damage (2026: Jan-Aug)')

    by_month = ev[ev.YEAR <= 2025].groupby('MONTH').agg(damage=('damage_usd', lambda s: s.sum() / 1e9),
                                                        events=('EVENT_ID', 'size')).reset_index()
    by_month['month'] = by_month.MONTH.map(lambda m: MONTHS[m - 1])
    s1, s2 = st.columns(2)
    with s1:
        show(alt.Chart(by_month).mark_bar(color=BLUE).encode(x=alt.X('month:N', sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
             y=alt.Y('events:Q', title='events')), 'Events by calendar month, 2021-2025: spring and summer storms')
    with s2:
        show(alt.Chart(by_month).mark_bar(color=RED).encode(x=alt.X('month:N', sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
             y=alt.Y('damage:Q', title='USD bn')), 'Damage by calendar month, 2021-2025: the hurricane season stands out')

    types = ev.groupby('EVENT_TYPE').agg(damage=('damage_usd', lambda s: s.sum() / 1e9), events=('EVENT_ID', 'size')).reset_index()
    t1, t2 = st.columns(2)
    with t1:
        show(alt.Chart(types.nlargest(12, 'damage')).mark_bar(color=RED).encode(
             y=alt.Y('EVENT_TYPE:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)), x=alt.X('damage:Q', title='USD bn'),
             tooltip=['EVENT_TYPE', alt.Tooltip('damage:Q', format='.2f')]), 'Which hazards cause the damage? (top 12)', 340)
    with t2:
        show(alt.Chart(types.nlargest(12, 'events')).mark_bar(color=BLUE).encode(
             y=alt.Y('EVENT_TYPE:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)), x=alt.X('events:Q', title='events'),
             tooltip=['EVENT_TYPE', 'events']), 'Which hazards are most frequent? (top 12)', 340)

    h1, h2 = st.columns(2)
    positive = known[known.damage_musd > 0].assign(log10=lambda d: np.log10(d.damage_musd * 1e6))
    with h1:
        show(alt.Chart(positive).mark_bar(color=GREY).encode(
             x=alt.X('log10:Q', bin=alt.Bin(step=0.5), title='Damage per state-month, USD (log10: 3 = 1,000, 6 = 1m, 9 = 1bn)'),
             y=alt.Y('count():Q', title='state-months')),
             'How big is a state-month? Positive months only, log scale',
             note=f'Not shown: {(known.damage_musd == 0).sum():,} state-months with exactly zero damage. Zeros plus a very long '
                  'tail are why the models use a Tweedie or Poisson loss and not ordinary least squares.')
    rec = core.state_recording(ev)
    with h2:
        show(state_map(rec, 'missing_share', alt.Scale(scheme='purples', domain=[0, 1]), 'blank', '.0%'),
             'How often is the damage field left blank? Share of events per state, 2021-2025', 340,
             note='Blank is not zero: these events are left out of damage totals, and states differ a lot.')

# ---------------------------------------------------------------------------
def chart_for(key):
    """Visual check behind an assumption: (chart, title) or None."""
    known = data[data.damage_musd.notna()]
    if key == 'season':
        d = known[known.STATE.isin(['FLORIDA', 'KANSAS', 'TEXAS'])].groupby(['STATE', 'MONTH']).damage_musd.mean().reset_index()
        d['month'] = d.MONTH.map(lambda m: MONTHS[m - 1])
        return alt.Chart(d).mark_line(point=True).encode(
            x=alt.X('month:N', sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y('damage_musd:Q', title='Mean damage, USD m (log)', scale=alt.Scale(type='symlog')),
            color=alt.Color('STATE:N', title=None)), 'Each state has its own season'
    if key == 'years':
        d = known.groupby('YEAR').damage_musd.sum().div(1000).reset_index()
        return alt.Chart(d).mark_bar(color=RED).encode(x=alt.X('YEAR:O', title=None, axis=alt.Axis(labelAngle=0)),
                                                       y=alt.Y('damage_musd:Q', title='USD bn')), 'Damage changes a lot from year to year'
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
        return alt.Chart(d).mark_rect().encode(
            x=alt.X('lead:N', sort=core.models.LEAD_TIME_BINS, title='Lead time (min)', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('EF_GROUP:N', title=None), color='tornadoes:Q', tooltip='tornadoes'), \
            'Tornadoes per cell: small cells mean little overlap'
    return None


with assumptions:
    st.subheader('What does each model assume, and does it hold?')
    st.markdown('Every model rests on assumptions. Each one is checked against the data: '
                '🟢 holds, 🟡 partly, 🔴 does not hold, with the evidence and, where possible, a chart.')
    question = st.radio('Question', list(core.ASSUMPTIONS), horizontal=True)
    for model_name, rows in core.ASSUMPTIONS[question].items():
        with st.expander(model_name):
            for text, status, evidence, key in rows:
                st.markdown(f'**{text}** — {STATUS[status]}  \n{evidence}')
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
    b.metric('80% interval', f"{result['low_musd']:,.1f} to {result['high_musd']:,.1f}m",
             help='8 in 10 months should fall in this range. Lower end 0: one in four state-months has no damage at all.')
    c.metric('What happened', 'not published yet' if result['observed_musd'] is None else f"USD {result['observed_musd']:,.1f}m")
    if result['high_musd'] < result['forecast_musd']:
        st.caption('The interval lies below the forecast: in 2025 most months came in lower than this model forecast, '
                   'and the interval is built from those 2025 errors.')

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
        '- **Then:** the best setting is frozen and the model is refitted on all months before each forecast month.')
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
