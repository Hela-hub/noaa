"""NOAA Storm Intelligence dashboard. Run: python -m streamlit run app.py"""
from pathlib import Path
import calendar
import html

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
MODEL_PATH = ROOT / 'models' / 'part1_logistic.joblib'
TEAL = '#0F9D92'

st.set_page_config(page_title='NOAA | Storm Intelligence', page_icon='⛈️', layout='wide', initial_sidebar_state='collapsed')
st.markdown('''<style>
.stApp {background:#F5F7FB;color:#17263D}
.block-container {max-width:1320px;padding-top:1.5rem;padding-bottom:3rem}
header[data-testid="stHeader"] {background:transparent}
h1,h2,h3 {color:#14253D;letter-spacing:-.025em}
div[data-testid="stMetric"] {background:#fff;border:1px solid #E5EAF2;border-radius:16px;padding:18px;box-shadow:0 3px 14px rgba(20,37,61,.035)}
div[data-testid="stMetricLabel"] {color:#63738B;font-weight:600}
div[data-testid="stMetricValue"] {color:#14253D;font-weight:750}
button[data-baseweb="tab"][aria-selected="true"] {color:#0F9D92!important}
div[data-testid="stDataFrame"] {border-radius:12px;overflow:hidden}
.hero {background:linear-gradient(115deg,#14253D 0%,#203F5A 68%,#126B72 100%);border-radius:22px;padding:33px 37px;margin-bottom:22px;color:white}
.hero .kicker {color:#83DED4;font-size:.75rem;font-weight:800;letter-spacing:.15em;text-transform:uppercase}
.hero .headline {font-size:clamp(2rem,3vw,2.9rem);font-weight:800;letter-spacing:-.045em;margin:9px 0}
.hero .description {color:#CEDBE6;max-width:770px;line-height:1.7}
.section-kicker {color:#0F9D92;font-size:.75rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase;margin-top:25px}
.soft-note {background:#EAF5F4;border-left:4px solid #0F9D92;border-radius:10px;padding:14px 19px;color:#235E60;line-height:1.6;margin:13px 0}
.footer {text-align:center;color:#8190A4;font-size:.8rem;padding:26px 0 6px}
</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def read_output(relative):
    p = OUT / relative
    if not p.is_file():
        return None
    try:
        return pd.read_csv(p)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f'Could not read {relative}: {exc}')
        return None


def section(kicker, heading, description=None):
    st.markdown(f'<div class="section-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.subheader(heading)
    if description:
        st.caption(description)


def note(message):
    st.markdown(f'<div class="soft-note">{html.escape(message)}</div>', unsafe_allow_html=True)


def image_small(relative, caption, ratio=(1, 5, 1)):
    p = OUT / relative
    if not p.is_file():
        st.info(f'Chart not available: {relative}')
        return
    _, middle, _ = st.columns(ratio)
    with middle:
        st.image(str(p), caption=caption, width='stretch')


def table_expander(relative, title):
    df = read_output(relative)
    if df is None:
        st.caption(f'Not available: {relative}')
    else:
        with st.expander(title):
            st.dataframe(df, width='stretch', hide_index=True)


def number(row, *names):
    for name in names:
        if name in row.index:
            x = pd.to_numeric(pd.Series([row[name]]), errors='coerce').iloc[0]
            if pd.notna(x):
                return float(x)
    return None


def metric(label, value, fmt='.3f', suffix=''):
    st.metric(label, '—' if value is None else f'{value:{fmt}}{suffix}')


st.markdown('''<div class="hero"><div class="kicker">NOAA · Model Development · 4EK481</div>
<div class="headline">Storm Intelligence</div><div class="description">Explore storm events, understand property damage, and evaluate predictive models across the 50 U.S. states, 2021–2025.</div></div>''', unsafe_allow_html=True)
st.caption('NOAA Storm Events Database  ·  Nominal USD  ·  Missing property damage is not zero')
eda, part1, part2, prediction = st.tabs(['◈  EDA Overview', '◎  Damage Probability', '▥  Damage Severity', '↗  Prediction Studio'])

with eda:
    section('01 / Data exploration', 'Understanding storm impacts', 'Exploratory analysis of NOAA Storm Events data.')
    a,b,c=st.columns(3)
    with a: st.metric('Study period','2021–2025')
    with b: st.metric('Geographic scope','50 states')
    with c: st.metric('Target','Property damage')
    section('Trends','Storm activity over time')
    image_small('01_years.png','Annual storm event counts and recorded losses')
    left,right=st.columns(2,gap='large')
    with left:
        section('Distribution','Damage and event types')
        p=OUT/'02_distribution_types.png'
        if p.exists(): st.image(str(p),width='stretch')
        else: st.info('Run eda.py to create distribution charts.')
    with right:
        section('Seasonality','When do storms occur?')
        p=OUT/'03_seasonality.png'
        if p.exists(): st.image(str(p),width='stretch')
        else: st.info('Run eda.py to create seasonality charts.')
    section('Data quality','Missing property damage')
    image_small('04_missingness.png','Missing outcomes by observed characteristics')
    note('A missing damage value is an unknown outcome, not evidence of zero loss. The model evaluation therefore applies to records with observed outcomes.')
    section('Geography','State-level comparison')
    states=read_output('state_summary.csv')
    if states is not None: st.dataframe(states,width='stretch',hide_index=True)
    else: st.info('Run eda.py to create state_summary.csv.')
    with st.expander('Explore additional EDA tables'):
        for f in ['year_summary.csv','month_summary.csv','event_type_summary.csv','missing_by_type.csv']:
            df=read_output(f)
            if df is not None:
                st.markdown(f'**{f}**')
                st.dataframe(df,width='stretch',hide_index=True)

with part1:
    section('02 / Classification','Will recorded property damage be positive?', 'Logistic regression with STATE, EVENT_TYPE and MONTH.')
    st.latex(r'P(Y>0\mid X)=\frac{1}{1+e^{-(\beta_0+\sum_j\beta_j x_j)}}')
    st.caption('Categorical inputs are one-hot encoded. The model estimates the probability of positive recorded damage, conditional on damage being observed.')
    section('Evaluation design','Why do we use two holdouts?')
    col1,col2=st.columns(2,gap='large')
    with col1:
        with st.container(border=True):
            st.markdown('#### Temporal holdout · 2025')
            st.markdown('**Train:** observed outcomes from 2021–2024.  **Test:** observed outcomes from 2025.')
            st.write('Simulates predicting events in a later year. Tests sensitivity to changes in storm patterns and reporting over time. This is the **primary forward-looking evaluation**.')
            st.caption('2025 must not be used for fitting, hyperparameter tuning or threshold selection.')
    with col2:
        with st.container(border=True):
            st.markdown('#### Group-aware holdout · episodes')
            st.markdown('**Train/test:** an approximately 80/20 split of episode groups, with no episode appearing in both subsets.')
            st.write('Tests predictions for **unseen storm episodes**, avoiding overly optimistic results caused by correlated records from the same episode.')
            st.caption('This split mixes years, so it is a retrospective robustness check, not a future-year forecast.')
    st.caption('An EPISODE_ID identifies a meteorological episode, which may generate several county/zone records. The split uses year + EPISODE_ID to form group keys.')
    section('Measured performance','Compare evaluation samples')
    metrics=read_output('part1/classification_metrics.csv')
    if metrics is None or metrics.empty:
        st.warning('Run: python part1_logistic.py --data data --out outputs/part1')
    else:
        if 'sample' in metrics:
            samples=metrics['sample'].astype(str).tolist()
            chosen=st.selectbox('Evaluation sample',samples,index=samples.index('temporal_2025') if 'temporal_2025' in samples else 0)
            row=metrics.loc[metrics['sample'].astype(str).eq(chosen)].iloc[0]
        else:
            chosen='temporal_2025';row=metrics.iloc[0]
        c1,c2,c3,c4=st.columns(4)
        with c1: metric('ROC AUC ↑',number(row,'roc_auc'))
        with c2: metric('Brier score ↓',number(row,'brier','brier_score'),'.4f')
        with c3: metric('Average precision ↑',number(row,'average_precision'))
        with c4: metric('Test observations',number(row,'n','n_test'),',.0f')
        c1,c2,c3=st.columns(3)
        with c1: metric('Precision @ 0.5',number(row,'precision_at_0_5'),'.1%')
        with c2: metric('Recall @ 0.5',number(row,'recall_at_0_5'),'.1%')
        with c3: metric('Observed positive rate',number(row,'positive_rate'),'.1%')
        st.caption('ROC AUC: ranking ability. Brier score: squared error of probabilities. Precision: how many predicted positives are correct. Recall: how many actual positives are detected.')
        section('Classification errors','Confusion matrix · threshold 0.5')
        counts=[number(row,x) for x in ['tn','fp','fn','tp']]
        if all(x is not None for x in counts):
            tn,fp,fn,tp=map(int,counts)
            matrix=pd.DataFrame([[tn,fp],[fn,tp]],index=['Actual zero','Actual positive'],columns=['Predicted zero','Predicted positive'])
            _,center,_=st.columns([1,2.4,1])
            with center:
                st.dataframe(matrix,width='stretch')
                st.caption('TN: correct zero · FP: false alarm · FN: missed positive damage · TP: correct positive')
        section('Probability reliability','Calibration curve')
        image_small(f'part1/{chosen}_calibration.png','Perfect calibration lies on the diagonal.',(1,2.4,1))
        note('Good discrimination does not guarantee calibrated probabilities. Compare the predicted probability with the observed positive-damage rate, not just ROC AUC.')
        with st.expander('All classification metrics'):
            st.dataframe(metrics,width='stretch',hide_index=True)
    section('Data limitations','What happens to missing damage values?')
    st.markdown('**Current approach:** If `DAMAGE_PROPERTY` is missing, the binary outcome is unknown. We **exclude that row from supervised training and scoring**; we never label it as zero. This makes the reported metrics conditional on observed outcomes.')
    st.markdown('**Why this matters:** Missingness varies across states and event types. If recording a damage amount depends on event severity even after accounting for predictors, the fitted probabilities can be biased for the full population of reported events.')
    with st.expander('Planned missing-data analysis · methodological roadmap',expanded=True):
        st.markdown('''1. **Audit completeness:** compare missing rates by state, event type and year; verify whether blank damage means unknown, not applicable or unreported.
2. **Model observability:** fit a separate classifier for whether the damage outcome is recorded, using only predictors available at reporting time.
3. **Sensitivity checks:** compare results across high- and low-completeness groups; consider inverse-probability weighting **only if** assumptions such as missing-at-random conditional on observed features are defensible.
4. **Report uncertainty:** missing-not-at-random (MNAR) cannot be ruled out from these data alone. Do not present complete-case estimates as unbiased population probabilities.''')
    for path,title in [('part1/missingness_by_year.csv','Missingness by year'),('part1/missingness_by_state.csv','Missingness by state'),('part1/missingness_by_event_type.csv','Missingness by event type')]:
        table_expander(path,title)

with part2:
    section('03 / Regression','How large is the damage when it is positive?', 'Severity models use only observed records with property damage > 0.')
    st.markdown('#### The two-part model')
    st.latex(r'E[Y\mid X]=P(Y>0\mid X)\;E[Y\mid Y>0,X]')
    st.write('Part 1 estimates the first factor. Part 2 investigates the second factor. The current Ridge/Lasso inverse-transformed predictions are **typical-loss proxies**, not yet validated estimates of the arithmetic conditional mean.')
    section('Model construction','How are Ridge and Lasso built?')
    with st.container(border=True):
        st.markdown('**Step 1 — Prepare the training sample**')
        st.write('Keep positive, observed property damage from 2021–2024. Hold out positive, observed records from 2025 for testing. Encode STATE, EVENT_TYPE and MONTH with one-hot indicators.')
        st.markdown('**Step 2 — Transform the target**')
        st.latex(r'z_i=\log(1+y_i),\qquad y_i>0')
        st.write('The log transformation compresses the enormous spread between small losses and catastrophic losses. It makes the regression less dominated by extreme dollar amounts.')
        st.markdown('**Step 3 — Fit a regularized linear regression**')
        st.latex(r'\hat z_i=\beta_0+\sum_{j=1}^{p}\beta_j x_{ij}')
        st.markdown('**Ridge (L2 penalty)**')
        st.latex(r'\min_{\beta_0,\beta}\;\sum_i(z_i-\beta_0-x_i^T\beta)^2+\lambda\sum_j\beta_j^2')
        st.write('Ridge shrinks coefficients smoothly toward zero. It helps stabilize estimates across many categorical indicators, but usually retains all coefficients.')
        st.markdown('**Lasso (L1 penalty)**')
        st.latex(r'\min_{\beta_0,\beta}\;\sum_i(z_i-\beta_0-x_i^T\beta)^2+\lambda\sum_j|\beta_j|')
        st.write('Lasso can shrink some coefficients exactly to zero, creating a simpler model. That can help interpretation, but it does not guarantee better prediction.')
        st.caption('Equations show the regularization concept. scikit-learn uses its own scaling of the loss and penalty; the script sets Ridge alpha=10 and Lasso alpha=0.01 without tuning on 2025.')
        st.markdown('**Step 4 — Convert predictions back to USD**')
        st.latex(r'\widehat y_{\mathrm{typical}}=\exp(\hat z)-1')
        st.write('Because exponentiation is nonlinear, this is **not generally** the conditional arithmetic mean of damage. Extreme losses can make the gap between typical and mean damage enormous. A smearing correction or a model such as Gamma GLM should be validated before reporting expected USD loss.')
    section('Model evaluation','Ridge vs. Lasso vs. baselines')
    df=read_output('part2/positive_amount_metrics.csv')
    if df is None or df.empty:
        st.warning('Run: python part2_amount.py --data data --out outputs/part2')
    else:
        names=df['model'].astype(str).tolist() if 'model' in df else []
        chosen=st.selectbox('Severity model',names,index=names.index('ridge_alpha_10') if 'ridge_alpha_10' in names else 0) if names else None
        row=df.loc[df['model'].astype(str).eq(chosen)].iloc[0] if chosen else df.iloc[0]
        c1,c2,c3=st.columns(3)
        with c1: metric('MAE · USD ↓',number(row,'test_mae_usd'),',.0f',' USD')
        with c2: metric('MAE · log1p ↓',number(row,'test_log1p_mae'))
        with c3: metric('RMSE · USD ↓',number(row,'test_rmse_usd'),',.0f',' USD')
        c1,c2=st.columns(2)
        with c1: metric('Mean predicted positive damage',number(row,'mean_pred_usd'),',.0f',' USD')
        with c2: metric('Mean observed positive damage',number(row,'mean_actual_usd'),',.0f',' USD')
        st.caption('MAE is the average absolute error. RMSE penalizes very large mistakes more heavily. Log-scale MAE emphasizes multiplicative differences rather than raw dollar differences.')
        if {'model','test_log1p_mae'}.issubset(df.columns):
            section('Comparison','Log-scale MAE across candidate models')
            _,center,_=st.columns([1,3,1])
            with center:
                comparison=df[['model','test_log1p_mae']].copy()
                comparison['test_log1p_mae']=pd.to_numeric(comparison['test_log1p_mae'],errors='coerce')
                st.bar_chart(comparison.dropna().set_index('model'),horizontal=True,color=TEAL,height=260)
                st.caption('Lower is better. The constant median and mean baselines are included for context.')
        with st.expander('Full severity metrics'):
            st.dataframe(df,width='stretch',hide_index=True)
    section('Diagnostics','Distribution of positive damage')
    image_small('part2/positive_amount_diagnostics.png','Observed positive damage and severity model comparison',(1,3,1))
    st.caption('The current diagnostic PNG does not contain a residual plot. A true residual distribution requires saving per-event test predictions or calculating an aggregated diagnostic during training; the dashboard will not fabricate one.')
    table_expander('part2/positive_damage_by_year.csv','Positive damage by year')
    note('The models are evaluated on 2025 positive losses only. The complete two-part expected loss in USD has not yet been calibrated or validated. Extreme events, missing outcomes and changing exposure remain limitations.')

with prediction:
    section('04 / Interactive model','Prediction Studio','Select a state, event type and month to estimate positive recorded-damage probability.')
    if not MODEL_PATH.is_file():
        with st.container(border=True):
            st.markdown('#### Prediction model not installed yet')
            st.write('The dashboard needs a trusted locally exported logistic regression model. The charts above work without it.')
            st.code('python export_part1_model.py --data data',language='bash')
            st.caption('Expected output: models/part1_logistic.joblib. Run this from the noaa_production folder; it requires your local NOAA CSV files in data/.')
            st.info('If export_part1_model.py is missing, it must be added before interactive predictions will work.')
    else:
        try:
            import joblib
            model=joblib.load(MODEL_PATH)  # Load only locally created, trusted artifacts.
            encoder=model.named_steps['prep'].named_transformers_['cat']
            states=sorted(map(str,encoder.categories_[0]))
            events=sorted(map(str,encoder.categories_[1]))
            months=sorted(map(int,encoder.categories_[2]))
            with st.container(border=True):
                a,b,c=st.columns(3)
                with a: state=st.selectbox('State',states)
                with b: event=st.selectbox('Event type',events)
                with c: month=st.selectbox('Month',months,format_func=lambda x:calendar.month_name[x])
                x=pd.DataFrame([{'STATE':state,'EVENT_TYPE':event,'MONTH':str(month)}])
                probability=float(model.predict_proba(x)[0,1])
            st.metric('Probability of positive recorded damage',f'{probability:.1%}')
            st.progress(max(0.0,min(1.0,probability)))
            note('This is a probability, not a dollar-loss estimate. It is based on training records with observed damage from 2021–2024.')
        except (ImportError,OSError,ValueError,KeyError,AttributeError) as exc:
            st.error('Could not load or use the saved model. Check its preprocessing pipeline and dependencies.')
            with st.expander('Technical details'): st.code(str(exc))
    st.caption('Expected loss in USD will be added only after the positive-severity component and combined two-part prediction are validated.')

st.markdown('<div class="footer">NOAA STORM INTELLIGENCE · MODEL DEVELOPMENT REPORT · 4EK481</div>',unsafe_allow_html=True)
