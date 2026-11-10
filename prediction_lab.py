
"""Interactive comparison of NOAA logistic predictions."""

from pathlib import Path
import calendar

import joblib
import pandas as pd
import streamlit as st


TEAL = "#0F9D92"
ORANGE = "#E69A45"


@st.cache_resource(show_spinner=False)
def load_prediction_model(path, modified_time):
    # Load only trusted, locally generated model files.
    return joblib.load(path)


def predict(model, state, event, month):
    data = pd.DataFrame([
        {
            "STATE": state,
            "EVENT_TYPE": event,
            "MONTH": str(month),
        }
    ])

    return float(model.predict_proba(data)[0, 1])


def render_prediction_lab(root):

    st.markdown("### Interactive Prediction Lab")

    st.write(
        "Compare two storm scenarios using the trained "
        "logistic regression model, and explore how "
        "predicted probabilities change by month."
    )

    model_path = (
        Path(root) / "models" / "part1_logistic.joblib"
    )

    if not model_path.is_file():
        st.warning(
            "The trained logistic model is not available yet."
        )

        st.code(
            "python export_part1_model.py --data data",
            language="bash",
        )

        st.info(
            "Run this command from the noaa_production folder. "
            "The Prediction Lab requires a saved model; "
            "it does not display simulated results."
        )
        return

    try:
        model = load_prediction_model(
            str(model_path),
            model_path.stat().st_mtime_ns,
        )

        encoder = (
            model.named_steps["prep"]
            .named_transformers_["cat"]
        )

        states = sorted(
            str(value)
            for value in encoder.categories_[0]
        )

        events = sorted(
            str(value)
            for value in encoder.categories_[1]
        )

        months = sorted(
            int(value)
            for value in encoder.categories_[2]
        )

    except (
        OSError,
        ValueError,
        KeyError,
        AttributeError,
    ) as exc:
        st.error(f"Unable to load the prediction model: {exc}")
        return

    # --------------------------------------------------------
    # TWO SCENARIOS
    # --------------------------------------------------------

    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):

            st.markdown("#### Scenario A")

            state_a = st.selectbox(
                "State",
                states,
                key="lab_state_a",
            )

            event_a = st.selectbox(
                "Event type",
                events,
                key="lab_event_a",
            )

            month_a = st.selectbox(
                "Month",
                months,
                format_func=lambda x: calendar.month_name[x],
                key="lab_month_a",
            )

            probability_a = predict(
                model,
                state_a,
                event_a,
                month_a,
            )

            st.metric(
                "Predicted probability",
                f"{probability_a:.1%}",
            )

            st.progress(
                max(0.0, min(1.0, probability_a))
            )

    with right:
        with st.container(border=True):

            st.markdown("#### Scenario B")

            state_b = st.selectbox(
                "State",
                states,
                index=min(1, len(states) - 1),
                key="lab_state_b",
            )

            event_b = st.selectbox(
                "Event type",
                events,
                index=min(1, len(events) - 1),
                key="lab_event_b",
            )

            month_b = st.selectbox(
                "Month",
                months,
                index=min(6, len(months) - 1),
                format_func=lambda x: calendar.month_name[x],
                key="lab_month_b",
            )

            probability_b = predict(
                model,
                state_b,
                event_b,
                month_b,
            )

            st.metric(
                "Predicted probability",
                f"{probability_b:.1%}",
            )

            st.progress(
                max(0.0, min(1.0, probability_b))
            )

    # --------------------------------------------------------
    # SCENARIO COMPARISON
    # --------------------------------------------------------

    st.markdown("#### Comparing the two scenarios")

    difference = probability_b - probability_a

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Scenario A",
            f"{probability_a:.1%}",
        )

    with c2:
        st.metric(
            "Scenario B",
            f"{probability_b:.1%}",
        )

    with c3:
        st.metric(
            "B minus A",
            f"{difference * 100:+.1f} pp",
        )

    st.caption(
        "pp = percentage points. These are model-based "
        "comparisons, not causal effects of changing "
        "state, storm type or month."
    )

    # --------------------------------------------------------
    # MONTHLY PROBABILITY CURVE
    # --------------------------------------------------------

    st.divider()

    st.markdown("### How does predicted probability change?")
    st.write(
        "Hold the state and event type fixed while "
        "changing only the month."
    )

    curve_rows = []

    for month in months:
        curve_rows.append({
            "Month": month,
            "Scenario A": predict(
                model, state_a, event_a, month
            ),
            "Scenario B": predict(
                model, state_b, event_b, month
            ),
        })

    curves = pd.DataFrame(curve_rows)

    chart = (
        curves.set_index("Month")
        [["Scenario A", "Scenario B"]]
    )

    st.line_chart(
        chart,
        color=[TEAL, ORANGE],
        height=340,
    )

    st.caption(
        "The curves use the same fitted logistic model "
        "for every month. They show predicted probabilities "
        "rather than observed monthly damage frequencies."
    )

    # --------------------------------------------------------
    # COMPARISON BY EVENT TYPE
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Compare event types")

    st.write(
        "For one state and month, compare the model's "
        "estimated probability across different "
        "storm event types."
    )

    a, b = st.columns(2)

    with a:
        comparison_state = st.selectbox(
            "Comparison state",
            states,
            key="lab_comparison_state",
        )

    with b:
        comparison_month = st.selectbox(
            "Comparison month",
            months,
            format_func=lambda x: calendar.month_name[x],
            key="lab_comparison_month",
        )

    event_predictions = []

    for event in events:
        event_predictions.append({
            "Event type": event,
            "Probability": predict(
                model,
                comparison_state,
                event,
                comparison_month,
            ),
        })

    ranking = pd.DataFrame(event_predictions)

    ranking = (
        ranking.sort_values(
            "Probability",
            ascending=False,
        )
        .head(12)
    )

    st.bar_chart(
        ranking.set_index("Event type"),
        horizontal=True,
        color=TEAL,
        height=390,
    )

    st.caption(
        "Top 12 event types ranked by model probability "
        "for the selected state and month. "
        "These are conditional predictions based on "
        "the observed-outcome training data."
    )

    with st.expander("Show prediction values"):
        st.dataframe(
            ranking,
            width="stretch",
            hide_index=True,
            column_config={
                "Probability": st.column_config.NumberColumn(
                    "Probability",
                    format="%.3f",
                )
            },
        )

    st.info(
        "This model estimates the probability of positive "
        "recorded property damage. It does not estimate "
        "the dollar amount, and it does not forecast "
        "how many storms will occur."
    )
