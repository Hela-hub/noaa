
"""NOAA Storm Damage Modelling Dashboard.

Run from the noaa_production folder:
    python -m streamlit run app.py

The dashboard reads precomputed analysis outputs.
It does not retrain models when the page refreshes.
"""

from pathlib import Path
import calendar

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"

st.set_page_config(
    page_title="NOAA Storm Damage Dashboard",
    page_icon="⛈️",
    layout="wide",
)

st.title("⛈️ NOAA Storm Damage Modelling Dashboard")
st.caption(
    "50 U.S. states | 2021–2025 | "
    "Recorded property damage (nominal USD)"
)

st.info(
    "Results are calculated by separate analysis scripts. "
    "Missing property damage is unknown, not zero. "
    "Model evaluation uses events with observed damage."
)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def read_csv(relative_path):
    path = OUT / relative_path

    if not path.is_file():
        return None

    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError) as exc:
        st.warning(f"Cannot read {relative_path}: {exc}")
        return None


def show_image(relative_path, caption=None):
    path = OUT / relative_path

    if path.is_file():
        st.image(
            str(path),
            caption=caption or path.name,
            width="stretch",
        )
    else:
        st.warning(
            f"Missing output: {relative_path}. "
            "Run the relevant analysis script first."
        )


def show_table(relative_path, label, max_rows=100):
    df = read_csv(relative_path)

    if df is None:
        st.caption(f"Not yet available: {relative_path}")
        return

    with st.expander(label):
        st.dataframe(
            df.head(max_rows),
            width="stretch",
            hide_index=True,
        )

        if len(df) > max_rows:
            st.caption(
                f"Showing {max_rows} of {len(df)} rows."
            )


def show_metric(label, value, fmt=".3f"):
    if pd.notna(value):
        st.metric(label, format(value, fmt))
    else:
        st.metric(label, "N/A")


# --------------------------------------------------
# Tabs
# --------------------------------------------------

tab_eda, tab_p1, tab_p2, tab_prediction = st.tabs(
    [
        "📊 EDA Dashboard",
        "🎯 Part 1: Logistic Regression",
        "💰 Part 2: Damage Severity",
        "🔎 Prediction",
    ]
)


# ==================================================
# TAB 1: EDA
# ==================================================

with tab_eda:

    st.header("Exploratory Data Analysis")

    st.write(
        "Explore the frequency, distribution, seasonality, "
        "and geographical variation of reported storm damage."
    )

    key_metrics = read_csv("key_metrics.csv")

    if key_metrics is not None:
        with st.expander("Dataset summary"):
            st.dataframe(
                key_metrics,
                hide_index=True,
                width="stretch",
            )

    st.subheader("Annual storm events and damage")
    show_image(
        "01_years.png",
        "Annual event counts and reported property damage",
    )

    st.subheader("Damage distribution and event types")
    show_image(
        "02_distribution_types.png",
        "Damage distribution and differences by event type",
    )

    st.subheader("Seasonality")
    show_image(
        "03_seasonality.png",
        "Seasonal patterns in storm events and losses",
    )

    st.subheader("Missing property damage")
    show_image(
        "04_missingness.png",
        "Missing values by event type and other characteristics",
    )

    st.subheader("Comparison of U.S. states")

    state_data = read_csv("state_summary.csv")

    if state_data is not None:
        st.dataframe(
            state_data.head(50),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("Missing outputs/state_summary.csv")

    st.subheader("Additional EDA tables")

    show_table("year_summary.csv", "Annual summary")
    show_table("month_summary.csv", "Monthly summary")
    show_table(
        "event_type_summary.csv",
        "Event type summary",
    )
    show_table(
        "missing_by_type.csv",
        "Missingness by event type",
    )


# ==================================================
# TAB 2: LOGISTIC REGRESSION
# ==================================================

with tab_p1:

    st.header("Part 1: Logistic Regression")

    st.write(
        "Predicting the probability that a reported storm "
        "event has positive recorded property damage."
    )

    st.caption(
        "Predictors: STATE, EVENT_TYPE, MONTH. "
        "Primary temporal split: train 2021–2024, test 2025."
    )

    metrics = read_csv(
        "part1/classification_metrics.csv"
    )

    if metrics is None or metrics.empty:

        st.warning(
            "Part 1 results are missing. Run: "
            "python part1_logistic.py "
            "--data data --out outputs/part1"
        )

    else:

        available_splits = (
            metrics["sample"].astype(str).tolist()
        )

        default_index = (
            available_splits.index("temporal_2025")
            if "temporal_2025" in available_splits
            else 0
        )

        selected_split = st.selectbox(
            "Evaluation split",
            available_splits,
            index=default_index,
        )

        result = metrics.loc[
            metrics["sample"].astype(str).eq(
                selected_split
            )
        ].iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric("ROC AUC", result["roc_auc"])

        with c2:
            show_metric(
                "Brier score ↓",
                result["brier"],
                ".4f",
            )

        with c3:
            show_metric(
                "Average precision",
                result["average_precision"],
            )

        with c4:
            st.metric(
                "Test observations",
                f"{int(result['n']):,}",
            )

        st.subheader("Classification performance")

        c1, c2, c3 = st.columns(3)

        with c1:
            show_metric(
                "Precision at threshold 0.5",
                result["precision_at_0_5"],
                ".1%",
            )

        with c2:
            show_metric(
                "Recall at threshold 0.5",
                result["recall_at_0_5"],
                ".1%",
            )

        with c3:
            show_metric(
                "Observed positive rate",
                result["positive_rate"],
                ".1%",
            )

        st.subheader("Confusion matrix")

        confusion = pd.DataFrame(
            [
                [
                    int(result["tn"]),
                    int(result["fp"]),
                ],
                [
                    int(result["fn"]),
                    int(result["tp"]),
                ],
            ],
            index=[
                "Actual: zero damage",
                "Actual: positive damage",
            ],
            columns=[
                "Predicted: zero",
                "Predicted: positive",
            ],
        )

        st.dataframe(
            confusion,
            width="stretch",
        )

        st.caption(
            "The confusion matrix uses a probability "
            "threshold of 0.5."
        )

        st.subheader("Probability calibration")

        show_image(
            f"part1/{selected_split}_calibration.png",
            "Predicted probability versus observed "
            "positive-damage frequency",
        )

        st.info(
            "ROC AUC evaluates ranking performance, "
            "not probability calibration. "
            "Brier score and the calibration curve "
            "provide complementary information."
        )

        with st.expander("All classification metrics"):
            st.dataframe(
                metrics,
                hide_index=True,
                width="stretch",
            )

    st.subheader("Missing outcome diagnostics")

    show_table(
        "part1/missingness_by_year.csv",
        "Missingness by year",
    )

    show_table(
        "part1/missingness_by_state.csv",
        "Missingness by state",
    )

    show_table(
        "part1/missingness_by_event_type.csv",
        "Missingness by event type",
    )

    st.warning(
        "Events with missing property damage are "
        "excluded from classifier training and "
        "evaluation. This can introduce selection bias."
    )


# ==================================================
# TAB 3: POSITIVE DAMAGE SEVERITY
# ==================================================

with tab_p2:

    st.header("Part 2: Damage Severity")

    st.write(
        "Modelling the magnitude of property damage "
        "conditional on the recorded damage being positive."
    )

    st.caption(
        "Ridge and Lasso regressions use log1p(damage). "
        "Training: 2021–2024. Testing: 2025."
    )

    amount_metrics = read_csv(
        "part2/positive_amount_metrics.csv"
    )

    if amount_metrics is None or amount_metrics.empty:

        st.warning(
            "Part 2 results are missing. Run: "
            "python part2_amount.py "
            "--data data --out outputs/part2"
        )

    else:

        available_models = (
            amount_metrics["model"].astype(str).tolist()
        )

        default_model = (
            available_models.index("ridge_alpha_10")
            if "ridge_alpha_10" in available_models
            else 0
        )

        selected_model = st.selectbox(
            "Select a severity model",
            available_models,
            index=default_model,
        )

        result = amount_metrics.loc[
            amount_metrics["model"].astype(str).eq(
                selected_model
            )
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "MAE (USD) ↓",
                f"${result['test_mae_usd']:,.0f}",
            )

        with c2:
            show_metric(
                "MAE on log1p scale ↓",
                result["test_log1p_mae"],
            )

        with c3:
            st.metric(
                "RMSE (USD) ↓",
                f"${result['test_rmse_usd']:,.0f}",
            )

        st.subheader("Observed vs predicted amount")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Mean predicted positive damage",
                f"${result['mean_pred_usd']:,.0f}",
            )

        with c2:
            st.metric(
                "Mean observed positive damage",
                f"${result['mean_actual_usd']:,.0f}",
            )

        st.subheader("Ridge, Lasso and baselines")

        comparison = amount_metrics.set_index(
            "model"
        )[["test_log1p_mae"]]

        st.bar_chart(
            comparison,
            horizontal=True,
        )

        st.caption(
            "Lower MAE indicates better performance. "
            "This chart compares errors on the "
            "logarithmic scale."
        )

        with st.expander("Complete severity metrics"):
            st.dataframe(
                amount_metrics,
                hide_index=True,
                width="stretch",
            )

    st.subheader("Positive damage diagnostics")

    show_image(
        "part2/positive_amount_diagnostics.png",
        "Distribution of positive losses and "
        "severity-model diagnostics",
    )

    show_table(
        "part2/positive_damage_by_year.csv",
        "Positive damage by year",
    )

    st.warning(
        "Exponentiating predictions from a "
        "log-scale regression does not automatically "
        "produce the arithmetic expected loss in USD. "
        "These severity predictions are not yet "
        "calibrated estimates of mean damage."
    )


# ==================================================
# TAB 4: INTERACTIVE PREDICTION
# ==================================================

with tab_prediction:

    st.header("Interactive Prediction")

    st.write(
        "Select a U.S. state, storm event type "
        "and month to estimate the probability "
        "of positive recorded property damage."
    )

    model_path = (
        ROOT / "models" / "part1_logistic.joblib"
    )

    if not model_path.is_file():

        st.warning(
            "No saved logistic model found. "
            "Run the following command first:"
        )

        st.code(
            "python export_part1_model.py --data data",
            language="bash",
        )

    else:

        try:
            import joblib

            # Only load trusted models created locally.
            model = joblib.load(model_path)

            encoder = (
                model.named_steps["prep"]
                .named_transformers_["cat"]
            )

            categories = encoder.categories_

            states = sorted(
                str(value)
                for value in categories[0]
            )

            event_types = sorted(
                str(value)
                for value in categories[1]
            )

            months = sorted(
                int(value)
                for value in categories[2]
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                selected_state = st.selectbox(
                    "STATE",
                    states,
                )

            with c2:
                selected_event = st.selectbox(
                    "EVENT_TYPE",
                    event_types,
                )

            with c3:
                selected_month = st.selectbox(
                    "MONTH",
                    months,
                    format_func=lambda month: (
                        calendar.month_name[month]
                    ),
                )

            input_data = pd.DataFrame(
                [
                    {
                        "STATE": selected_state,
                        "EVENT_TYPE": selected_event,
                        "MONTH": str(selected_month),
                    }
                ]
            )

            probability = float(
                model.predict_proba(input_data)[0, 1]
            )

            st.subheader("Prediction result")

            st.metric(
                "Probability of positive recorded damage",
                f"{probability:.1%}",
            )

            st.progress(
                max(0.0, min(1.0, probability))
            )

            st.caption(
                "This is a model-based probability, "
                "not a prediction of the dollar amount."
            )

            st.info(
                "The classifier was trained using "
                "observed outcomes from 2021–2024. "
                "The year 2025 was reserved for "
                "temporal evaluation."
            )

        except (
            OSError,
            ValueError,
            KeyError,
            AttributeError,
            ImportError,
        ) as exc:

            st.error(
                f"Unable to load the prediction model: {exc}"
            )

    st.warning(
        "Expected property damage in USD is not "
        "shown yet. The positive-damage severity "
        "model requires additional calibration "
        "before the two parts can be combined "
        "into a reliable expected-loss estimate."
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "NOAA Storm Events Database | "
    "Model Development Project | 4EK481"
)
