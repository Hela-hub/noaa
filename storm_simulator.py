
"""
NOAA Storm Impact Simulator
Course: 4EK481

Single-scenario interactive prediction interface.

Part 1:
    Logistic Regression predicts whether a reported storm
    event has positive recorded property damage.

Part 2:
    Optional Ridge/Lasso pipelines predict log1p positive
    damage, converted back to USD for exploration.

Historical context:
    Uses NOAA Storm Events records from 2021-2024,
    keeping the 2025 test year separate.

Expected files:
    models/part1_logistic.joblib

Optional:
    models/part2_ridge.joblib
    models/part2_lasso.joblib
"""

from pathlib import Path
import calendar

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

TEAL = "#0F9D92"

SEVERITY_FILES = {
    "Ridge": "part2_ridge.joblib",
    "Lasso": "part2_lasso.joblib",
}

HISTORY_COLUMNS = [
    "STATE",
    "EVENT_TYPE",
    "BEGIN_DATE_TIME",
    "DAMAGE_PROPERTY",
]


# ============================================================
# DATA AND MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model(path, modified_time):
    """
    Load a trusted model exported by this project.

    modified_time invalidates the cache when the model
    file is updated.
    """
    return joblib.load(path)


def parse_damage(series):
    """
    Convert NOAA property damage values to nominal USD.

    Examples:
        10K -> 10000
        2M  -> 2000000
        1B  -> 1000000000
        0   -> 0

    Missing and invalid values remain NaN.
    """

    text = (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace(",", "", regex=False)
    )

    suffix = text.str.extract(
        r"([KMB])$",
        expand=False,
    )

    numeric = pd.to_numeric(
        text.str.replace(
            r"[KMB]$",
            "",
            regex=True,
        ),
        errors="coerce",
    )

    multiplier = suffix.map({
        "K": 1_000,
        "M": 1_000_000,
        "B": 1_000_000_000,
    }).fillna(1)

    return numeric * multiplier


def find_history_files(root):
    """
    Find NOAA details CSVs for 2021-2024.

    These are training-period years.
    The 2025 holdout is deliberately excluded.
    """

    data_dir = Path(root) / "data"
    files = []

    for year in range(2021, 2025):

        matches = sorted(
            data_dir.glob(
                f"StormEvents_details*{year}*.csv"
            )
        )

        if matches:
            path = matches[0]

            files.append((
                year,
                str(path),
                path.stat().st_mtime_ns,
            ))

    return tuple(files)


@st.cache_data(show_spinner=False, max_entries=2)
def load_history(file_signature):
    """
    Load historical NOAA records and prepare
    damage, state, event type and month.
    """

    frames = []

    for year, filename, modified_time in file_signature:

        df = pd.read_csv(
            filename,
            usecols=HISTORY_COLUMNS,
            low_memory=False,
        )

        date = pd.to_datetime(
            df["BEGIN_DATE_TIME"],
            format="%d-%b-%y %H:%M:%S",
            errors="coerce",
        )

        # Fallback for alternative date formats.
        missing_dates = date.isna()

        if missing_dates.any():
            date.loc[missing_dates] = pd.to_datetime(
                df.loc[
                    missing_dates,
                    "BEGIN_DATE_TIME",
                ],
                errors="coerce",
            )

        frame = pd.DataFrame({
            "STATE": (
                df["STATE"]
                .astype("string")
                .str.strip()
            ),
            "EVENT_TYPE": (
                df["EVENT_TYPE"]
                .astype("string")
                .str.strip()
            ),
            "YEAR": year,
            "MONTH": date.dt.month,
            "DAMAGE_USD": parse_damage(
                df["DAMAGE_PROPERTY"]
            ),
        })

        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=[
                "STATE",
                "EVENT_TYPE",
                "YEAR",
                "MONTH",
                "DAMAGE_USD",
            ]
        )

    return pd.concat(
        frames,
        ignore_index=True,
    )


def load_severity_models(root):
    """
    Load optional fitted Ridge and Lasso pipelines.

    Each pipeline must accept:
        STATE, EVENT_TYPE, MONTH

    Each must predict:
        log1p(positive property damage)
    """

    loaded = {}

    for name, filename in SEVERITY_FILES.items():

        path = (
            Path(root)
            / "models"
            / filename
        )

        if not path.is_file():
            continue

        try:
            loaded[name] = load_model(
                str(path),
                path.stat().st_mtime_ns,
            )

        except Exception as exc:
            st.warning(
                f"Unable to load {name} model: {exc}"
            )

    return loaded


# ============================================================
# PREDICTION HELPERS
# ============================================================

def model_input(state, event_type, month):
    """
    Match the feature names and data types used
    by the saved classification pipeline.
    """

    return pd.DataFrame([{
        "STATE": state,
        "EVENT_TYPE": event_type,
        "MONTH": str(month),
    }])


def predict_probability(
    model,
    state,
    event_type,
    month,
):
    """
    Probability of positive recorded property damage.
    """

    x = model_input(
        state,
        event_type,
        month,
    )

    probability = model.predict_proba(x)[0, 1]

    return float(probability)


def predict_positive_severity(
    model,
    state,
    event_type,
    month,
):
    """
    Inverse-transform a log1p severity prediction.

    Important:
    expm1(E[log1p(Y)|X]) is not generally E[Y|X].
    """

    x = model_input(
        state,
        event_type,
        month,
    )

    log_prediction = float(
        np.asarray(
            model.predict(x)
        ).reshape(-1)[0]
    )

    return float(
        max(
            0,
            np.expm1(log_prediction),
        )
    )


# ============================================================
# FORMATTING
# ============================================================

def format_money(value):

    if value is None or pd.isna(value):
        return "—"

    value = float(value)

    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"

    if value >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"

    if value >= 1_000:
        return f"${value / 1_000:,.1f}K"

    return f"${value:,.0f}"


def format_percent(value):

    if value is None or pd.isna(value):
        return "—"

    return f"{value:.1%}"


# ============================================================
# HISTORICAL CONTEXT
# ============================================================

def select_similar_events(
    history,
    state,
    event_type,
    month,
    match_month=False,
):
    """
    Select historical events matching the storm scenario.

    Default:
        Same state and event type, all months.

    Optional:
        Same state, event type and month.
    """

    if history.empty:
        return history.copy()

    mask = (
        history["STATE"].eq(state)
        & history["EVENT_TYPE"].eq(event_type)
    )

    if match_month:
        mask &= history["MONTH"].eq(month)

    return history.loc[mask].copy()


def summarize_history(df):
    """
    Summarize historical records without treating
    missing damage as zero.
    """

    observed = df["DAMAGE_USD"].dropna()

    positive = observed.loc[
        observed > 0
    ]

    return {
        "events": int(len(df)),
        "observed": int(len(observed)),
        "missing": int(
            df["DAMAGE_USD"].isna().sum()
        ),
        "zero": int(
            (observed == 0).sum()
        ),
        "positive": int(len(positive)),
        "positive_rate": (
            float((observed > 0).mean())
            if len(observed)
            else None
        ),
        "median_positive": (
            float(positive.median())
            if len(positive)
            else None
        ),
        "p90_positive": (
            float(positive.quantile(0.90))
            if len(positive)
            else None
        ),
        "max_positive": (
            float(positive.max())
            if len(positive)
            else None
        ),
    }


def damage_distribution(df):
    """
    Build a histogram of positive damage.

    Log10(USD + 1) is used because NOAA damage
    is extremely right-skewed.
    """

    positive = df.loc[
        df["DAMAGE_USD"] > 0,
        "DAMAGE_USD",
    ]

    if positive.empty:
        return None

    values = np.log10(
        positive.to_numpy(dtype=float) + 1
    )

    counts, edges = np.histogram(
        values,
        bins=np.linspace(0, 10, 26),
    )

    return pd.DataFrame({
        "Log10 damage": [
            round(float(edge), 2)
            for edge in edges[:-1]
        ],
        "Historical events": counts,
    }).set_index("Log10 damage")


# ============================================================
# MAIN STREAMLIT COMPONENT
# ============================================================

def render_storm_simulator(root):

    root = Path(root)

    # --------------------------------------------------------
    # LOAD CLASSIFICATION MODEL
    # --------------------------------------------------------

    probability_path = (
        root
        / "models"
        / "part1_logistic.joblib"
    )

    if not probability_path.exists():

        st.warning(
            "The saved Logistic Regression model "
            "could not be found."
        )

        st.code(
            "python export_part1_model.py --data data",
            language="bash",
        )

        return

    try:

        probability_model = load_model(
            str(probability_path),
            probability_path.stat().st_mtime_ns,
        )

        encoder = (
            probability_model
            .named_steps["prep"]
            .named_transformers_["cat"]
        )

        states = sorted(
            str(x)
            for x in encoder.categories_[0]
        )

        event_types = sorted(
            str(x)
            for x in encoder.categories_[1]
        )

        months = sorted(
            int(x)
            for x in encoder.categories_[2]
        )

    except Exception as exc:

        st.error(
            "Could not initialize the saved "
            f"Logistic Regression pipeline: {exc}"
        )

        return

    # --------------------------------------------------------
    # LOAD HISTORICAL DATA
    # --------------------------------------------------------

    history_files = find_history_files(root)

    if history_files:

        try:
            history = load_history(
                history_files
            )

        except Exception as exc:

            st.warning(
                "Historical NOAA data could not "
                f"be loaded: {exc}"
            )

            history = pd.DataFrame(
                columns=[
                    "STATE",
                    "EVENT_TYPE",
                    "YEAR",
                    "MONTH",
                    "DAMAGE_USD",
                ]
            )

    else:

        history = pd.DataFrame(
            columns=[
                "STATE",
                "EVENT_TYPE",
                "YEAR",
                "MONTH",
                "DAMAGE_USD",
            ]
        )

        st.info(
            "Add NOAA detail CSV files from 2021–2024 "
            "to the data/ folder to enable historical "
            "comparisons."
        )

    severity_models = load_severity_models(root)

    # --------------------------------------------------------
    # INTRODUCTION
    # --------------------------------------------------------

    st.markdown(
        "### What could the property damage be "
        "for this storm?"
    )

    st.caption(
        "Describe one reported storm event. "
        "The simulator uses trained statistical "
        "models and historical NOAA records "
        "to explore its potential impact."
    )

    # --------------------------------------------------------
    # SINGLE SCENARIO SELECTOR
    # --------------------------------------------------------

    with st.container(border=True):

        st.markdown(
            "#### Describe your storm"
        )

        col1, col2, col3 = st.columns(
            3,
            gap="medium",
        )

        with col1:

            state = st.selectbox(
                "State",
                states,
                index=(
                    states.index("FLORIDA")
                    if "FLORIDA" in states
                    else 0
                ),
                key="impact_state",
            )

        with col2:

            event_type = st.selectbox(
                "Storm type",
                event_types,
                index=(
                    event_types.index("Tornado")
                    if "Tornado" in event_types
                    else 0
                ),
                key="impact_event_type",
            )

        with col3:

            month = st.selectbox(
                "Month",
                months,
                index=(
                    months.index(9)
                    if 9 in months
                    else 0
                ),
                format_func=lambda value: (
                    calendar.month_name[value]
                ),
                key="impact_month",
            )

        st.caption(
            "Predictions update automatically "
            "when you change an input."
        )

    # --------------------------------------------------------
    # CALCULATE PROBABILITY
    # --------------------------------------------------------

    try:

        probability = predict_probability(
            probability_model,
            state,
            event_type,
            month,
        )

    except Exception as exc:

        st.error(
            f"Unable to calculate probability: {exc}"
        )

        return

    # --------------------------------------------------------
    # SECTION 1: PREDICTION
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        "### 1. Will this storm have positive "
        "recorded property damage?"
    )

    left, right = st.columns(
        [1.1, 1],
        gap="large",
    )

    with left:

        with st.container(border=True):

            st.caption(
                "LOGISTIC REGRESSION PREDICTION"
            )

            st.metric(
                "Probability of positive damage",
                f"{probability:.1%}",
            )

            st.progress(
                max(
                    0.0,
                    min(1.0, probability),
                )
            )

            st.caption(
                "Probability for a reported event "
                "with these characteristics, "
                "conditional on the outcome being "
                "observed in the training data."
            )

    with right:

        with st.container(border=True):

            st.markdown(
                "#### What does this mean?"
            )

            st.write(
                f"For a reported **{event_type}** "
                f"event in **{state.title()}** "
                f"during **{calendar.month_name[month]}**, "
                f"the model estimates a "
                f"**{probability:.1%}** probability "
                "of positive recorded property damage."
            )

            st.caption(
                "This is not the probability "
                "that the storm itself will occur."
            )

    # --------------------------------------------------------
    # SECTION 2: SEVERITY
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        "### 2. How much damage might it cause?"
    )

    st.caption(
        "Severity concerns the size of property damage "
        "when recorded damage is greater than zero."
    )

    if severity_models:

        model_name = st.selectbox(
            "Severity model",
            list(severity_models),
            key="impact_severity_model",
        )

        try:

            severity = predict_positive_severity(
                severity_models[model_name],
                state,
                event_type,
                month,
            )

            with st.container(border=True):

                st.caption(
                    f"{model_name.upper()} REGRESSION"
                )

                st.metric(
                    "Positive damage estimate",
                    format_money(severity),
                )

                st.caption(
                    "Inverse-transformed log1p prediction, "
                    "conditional on positive damage."
                )

            st.warning(
                "This dollar estimate is exploratory. "
                "It is not a validated arithmetic "
                "expected-loss prediction. "
                "The inverse log transformation can "
                "introduce retransformation bias."
            )

        except Exception as exc:

            st.warning(
                "The saved severity model could not "
                f"produce a compatible prediction: {exc}"
            )

    else:

        st.info(
            "Ridge and Lasso were evaluated in the "
            "Damage Severity tab, but their fitted "
            "pipelines have not yet been exported "
            "for interactive predictions. "
            "Historical damage amounts are shown "
            "in the next section."
        )

    # --------------------------------------------------------
    # SECTION 3: HISTORICAL EVIDENCE
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        "### 3. What happened in similar storms?"
    )

    st.write(
        "Explore actual NOAA property damage "
        "for similar reported storm events "
        "during 2021–2024."
    )

    match_month = st.toggle(
        "Only include events from the selected month",
        value=False,
        key="impact_match_month",
        help=(
            "By default, historical events match "
            "the selected state and storm type "
            "across all months."
        ),
    )

    similar = select_similar_events(
        history,
        state,
        event_type,
        month,
        match_month=match_month,
    )

    summary = summarize_history(
        similar
    )

    if summary["events"] == 0:

        st.info(
            "No matching historical events were found "
            "for this selection."
        )

    else:

        a, b, c, d = st.columns(4)

        with a:
            st.metric(
                "Historical events",
                f"{summary['events']:,}",
            )

        with b:
            st.metric(
                "Positive damage rate",
                format_percent(
                    summary["positive_rate"]
                ),
            )

        with c:
            st.metric(
                "Median positive damage",
                format_money(
                    summary["median_positive"]
                ),
            )

        with d:
            st.metric(
                "90th percentile",
                format_money(
                    summary["p90_positive"]
                ),
            )

        st.caption(
            "The historical positive-damage rate "
            "is calculated only among records "
            "with observed damage outcomes."
        )

        st.markdown(
            "#### Data quality and extreme losses"
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Zero-damage records",
                f"{summary['zero']:,}",
            )

        with c2:
            st.metric(
                "Missing damage records",
                f"{summary['missing']:,}",
            )

        with c3:
            st.metric(
                "Largest recorded loss",
                format_money(
                    summary["max_positive"]
                ),
            )

        missing_rate = (
            summary["missing"] / summary["events"]
            if summary["events"]
            else 0
        )

        if missing_rate > 0.20:

            st.warning(
                f"{missing_rate:.1%} of similar historical "
                "events have missing property damage. "
                "Observed damage statistics may not "
                "represent all reported events."
            )

        else:

            st.caption(
                f"Missing damage rate: "
                f"{missing_rate:.1%}. "
                "Missing outcomes are never "
                "treated as zero."
            )

        with st.expander(
            "View historical summary"
        ):

            table = pd.DataFrame([
                {
                    "Measure": "Historical events",
                    "Value": summary["events"],
                },
                {
                    "Measure": "Observed outcomes",
                    "Value": summary["observed"],
                },
                {
                    "Measure": "Missing outcomes",
                    "Value": summary["missing"],
                },
                {
                    "Measure": "Zero-damage records",
                    "Value": summary["zero"],
                },
                {
                    "Measure": "Positive-damage records",
                    "Value": summary["positive"],
                },
                {
                    "Measure": "Positive damage rate",
                    "Value": format_percent(
                        summary["positive_rate"]
                    ),
                },
                {
                    "Measure": "Median positive damage",
                    "Value": format_money(
                        summary["median_positive"]
                    ),
                },
                {
                    "Measure": "90th percentile",
                    "Value": format_money(
                        summary["p90_positive"]
                    ),
                },
                {
                    "Measure": "Maximum positive damage",
                    "Value": format_money(
                        summary["max_positive"]
                    ),
                },
            ])

            st.dataframe(
                table,
                width="stretch",
                hide_index=True,
            )

    # --------------------------------------------------------
    # SECTION 4: SEASONAL PROBABILITY
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        "### 4. Does the predicted probability "
        "change throughout the year?"
    )

    st.write(
        "The chart keeps the selected state "
        "and storm type fixed and shows the "
        "model's prediction for each month."
    )

    monthly_rows = []

    for current_month in months:

        monthly_probability = predict_probability(
            probability_model,
            state,
            event_type,
            current_month,
        )

        monthly_rows.append({
            "Month": current_month,
            "Predicted probability": (
                monthly_probability
            ),
        })

    monthly_df = pd.DataFrame(
        monthly_rows
    ).set_index("Month")

    st.line_chart(
        monthly_df,
        color=TEAL,
        height=340,
    )

    st.caption(
        "The chart shows conditional model predictions, "
        "not the frequency of storm occurrence. "
        "Differences between months do not establish "
        "a causal effect of season."
    )

    # --------------------------------------------------------
    # METHODOLOGY
    # --------------------------------------------------------

    with st.expander(
        "How are these predictions calculated?",
        expanded=False,
    ):

        st.markdown(
            "#### Logistic Regression"
        )

        st.latex(
            r"P(Y>0\mid X)="
            r"\frac{1}{1+e^{-(\beta_0+\sum_j\beta_jx_j)}}"
        )

        st.write(
            "Part 1 uses STATE, EVENT_TYPE and MONTH "
            "as categorical predictors. "
            "They are one-hot encoded before "
            "the Logistic Regression model "
            "calculates a probability."
        )

        st.markdown(
            "**Training:** 2021–2024"
        )

        st.markdown(
            "**Temporal test:** 2025"
        )

        st.markdown(
            "#### Positive-damage severity"
        )

        st.latex(
            r"z=\log(1+Y),\quad Y>0"
        )

        st.latex(
            r"\widehat{Y}_{+}="
            r"\exp(\widehat z)-1"
        )

        st.write(
            "Ridge and Lasso are trained on "
            "positive-damage records. "
            "The inverse-transformed log-scale "
            "prediction is not automatically "
            "an unbiased estimate of arithmetic "
            "mean positive damage."
        )

        st.markdown(
            "#### The two-part modelling idea"
        )

        st.latex(
            r"E[Y\mid X]="
            r"P(Y>0\mid X)"
            r"\times E[Y\mid Y>0,X]"
        )

        st.write(
            "A complete expected-damage model "
            "would combine a calibrated positive-damage "
            "probability with a properly estimated "
            "conditional mean severity. "
            "That combined dollar prediction still "
            "requires held-out evaluation."
        )

        st.markdown(
            "#### Limitations"
        )

        st.markdown("""
- NOAA records are reported events, not all storms.
- Missing damage values are not zero.
- The model does not include wind speed, storm
  intensity, local exposure or population density.
- Extremely large losses are difficult to predict.
- Historical statistics describe the 2021–2024
  sample and are not forecasts.
- The model estimates associations, not causal effects.
""")

    st.caption(
        "NOAA Storm Impact Simulator · "
        "Single-event modelling · 4EK481"
    )
