
"""Interactive NOAA Storm Events map.

Import render_storm_map into the main Streamlit app.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk


COLORS = {
    "Tornado": [231, 83, 83, 190],
    "Flash Flood": [43, 125, 215, 190],
    "Flood": [52, 151, 227, 190],
    "Hail": [128, 95, 210, 190],
    "Thunderstorm Wind": [235, 157, 55, 190],
    "Hurricane (Typhoon)": [205, 65, 144, 190],
    "Tropical Storm": [192, 84, 154, 190],
    "Winter Storm": [57, 165, 180, 190],
    "High Wind": [234, 175, 70, 190],
}

DEFAULT_COLOR = [105, 126, 151, 175]

COLUMNS = [
    "EVENT_ID",
    "STATE",
    "EVENT_TYPE",
    "BEGIN_DATE_TIME",
    "BEGIN_LAT",
    "BEGIN_LON",
    "DAMAGE_PROPERTY",
]


@st.cache_data(show_spinner=False, max_entries=6)
def load_year(path_string, mtime):
    # Modification time helps invalidate cached results.
    df = pd.read_csv(
        path_string,
        usecols=COLUMNS,
        low_memory=False,
    )

    df["BEGIN_LAT"] = pd.to_numeric(
        df["BEGIN_LAT"],
        errors="coerce",
    )

    df["BEGIN_LON"] = pd.to_numeric(
        df["BEGIN_LON"],
        errors="coerce",
    )

    # Focus on the contiguous United States.
    df = df.loc[
        df["BEGIN_LAT"].between(24, 50)
        & df["BEGIN_LON"].between(-125, -66)
    ].copy()

    df["date"] = pd.to_datetime(
        df["BEGIN_DATE_TIME"],
        format="%d-%b-%y %H:%M:%S",
        errors="coerce",
    )

    # NOAA sometimes uses a different date format.
    bad = df["date"].isna()

    if bad.any():
        df.loc[bad, "date"] = pd.to_datetime(
            df.loc[bad, "BEGIN_DATE_TIME"],
            errors="coerce",
        )

    df = df.dropna(subset=["date"])

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    return df


def damage_usd(series):
    """Convert NOAA damage strings such as 50K or 2.5M."""

    s = (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(",", "", regex=False)
    )

    suffix = s.str.extract(
        r"([KMB])$",
        expand=False,
    )

    number = pd.to_numeric(
        s.str.replace(
            r"[KMB]$",
            "",
            regex=True,
        ),
        errors="coerce",
    )

    multipliers = suffix.map({
        "K": 1e3,
        "M": 1e6,
        "B": 1e9,
    }).fillna(1.0)

    return number * multipliers


def render_storm_map(root):

    st.markdown(
        "### Explore storms across the United States"
    )

    st.caption(
        "Reported NOAA event starting locations · "
        "2021–2025 · Contiguous United States"
    )

    data_dir = Path(root) / "data"

    files = {}

    for year in range(2021, 2026):
        matches = sorted(
            data_dir.glob(
                f"StormEvents_details*{year}*.csv"
            )
        )

        if matches:
            files[year] = matches[0]

    if not files:
        st.warning(
            "No NOAA detail CSVs found in data/. "
            "Place your StormEvents_details*.csv "
            "files there."
        )
        return

    # --------------------------------------------------------
    # YEAR SELECTOR
    # --------------------------------------------------------

    a, b = st.columns([1, 2])

    with a:
        year = st.selectbox(
            "Year",
            list(files),
            index=len(files) - 1,
            key="map_year",
        )

    try:
        source = files[year]

        df = load_year(
            str(source),
            source.stat().st_mtime_ns,
        )

    except (
        OSError,
        ValueError,
        KeyError,
        pd.errors.ParserError,
    ) as exc:

        st.error(
            f"Unable to load map data: {exc}"
        )
        return

    if df.empty:
        st.info(
            "No geolocated events found for this year."
        )
        return

    # --------------------------------------------------------
    # EVENT TYPE FILTER
    # --------------------------------------------------------

    with b:
        types = sorted(
            df["EVENT_TYPE"]
            .dropna()
            .astype(str)
            .unique()
        )

        defaults = [
            x for x in [
                "Tornado",
                "Flash Flood",
                "Flood",
                "Hail",
                "Thunderstorm Wind",
            ]
            if x in types
        ]

        chosen_types = st.multiselect(
            "Event types",
            types,
            default=defaults,
            key="map_types",
        )

    # --------------------------------------------------------
    # MONTH AND DAMAGE FILTERS
    # --------------------------------------------------------

    c, d = st.columns([2, 1])

    with c:
        month = st.slider(
            "Month",
            1,
            12,
            (1, 12),
            key="map_month",
        )

    with d:
        damage_only = st.checkbox(
            "Positive recorded damage only",
            value=False,
            key="map_damage_only",
        )

    # --------------------------------------------------------
    # APPLY FILTERS
    # --------------------------------------------------------

    filtered = df.loc[
        df["month"].between(*month)
        & df["EVENT_TYPE"].isin(chosen_types)
    ].copy()

    filtered["damage_usd"] = damage_usd(
        filtered["DAMAGE_PROPERTY"]
    )

    if damage_only:
        filtered = filtered.loc[
            filtered["damage_usd"] > 0
        ].copy()

    total = len(filtered)

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Geolocated events",
            f"{total:,}",
        )

    with c2:
        st.metric(
            "Event types selected",
            len(chosen_types),
        )

    with c3:
        missing_rate = (
            filtered["damage_usd"].isna().mean()
            if total
            else None
        )

        st.metric(
            "Damage unreported",
            f"{missing_rate:.1%}"
            if missing_rate is not None
            else "—",
        )

    if not total:
        st.info(
            "No events match these filters."
        )
        return

    # --------------------------------------------------------
    # LIMIT MAP POINTS FOR PERFORMANCE
    # --------------------------------------------------------

    max_points = 8000

    if total > max_points:
        shown = filtered.sample(
            n=max_points,
            random_state=42,
        )
    else:
        shown = filtered

    shown = shown.copy()

    # --------------------------------------------------------
    # MARKER COLORS
    # --------------------------------------------------------

    shown["color"] = (
        shown["EVENT_TYPE"]
        .map(COLORS)
        .apply(
            lambda x: (
                x
                if isinstance(x, list)
                else DEFAULT_COLOR
            )
        )
    )

    shown["date_label"] = (
        shown["date"]
        .dt.strftime("%b %d, %Y")
    )

    shown["damage_label"] = (
        shown["damage_usd"]
        .apply(
            lambda value: (
                "Not reported"
                if pd.isna(value)
                else f"${value:,.0f}"
            )
        )
    )

    shown["EVENT_TYPE"] = (
        shown["EVENT_TYPE"].astype(str)
    )

    shown["STATE"] = (
        shown["STATE"].astype(str)
    )

    # --------------------------------------------------------
    # INTERACTIVE MAP LAYER
    # --------------------------------------------------------

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=shown,
        get_position="[BEGIN_LON, BEGIN_LAT]",
        get_fill_color="color",
        get_radius=8500,
        radius_min_pixels=3,
        radius_max_pixels=12,
        pickable=True,
        auto_highlight=True,
        opacity=0.7,
    )

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=38.5,
            longitude=-96.5,
            zoom=3.4,
            pitch=0,
        ),
        map_style="light",
        tooltip={
            "html": (
                "<b>{EVENT_TYPE}</b>"
                "<br/>{STATE}"
                "<br/>{date_label}"
                "<br/>Property damage: {damage_label}"
            ),
            "style": {
                "backgroundColor": "#14253D",
                "color": "white",
                "fontSize": "13px",
            },
        },
    )

    st.pydeck_chart(
        deck,
        width="stretch",
    )

    # --------------------------------------------------------
    # MAP NOTES
    # --------------------------------------------------------

    if total > max_points:
        st.caption(
            f"Displaying a reproducible random sample "
            f"of {max_points:,} of {total:,} matching "
            "events for map performance. "
            "The metrics above count all matching "
            "geolocated records."
        )

    st.caption(
        "Markers show event starting coordinates, "
        "not complete storm footprints. "
        "Events without valid coordinates are excluded. "
        "The map focuses on the contiguous United States; "
        "Alaska, Hawaii and territories are not displayed."
    )

    
    # --------------------------------------------------------
    # LEGEND
    # --------------------------------------------------------

    st.markdown("#### Storm type legend")

    legend_items = [
        (name, color)
        for name, color in COLORS.items()
        if name in chosen_types
    ]

    other_types = [
        name for name in chosen_types
        if name not in COLORS
    ]

    if other_types:
        legend_items.append(
            ("Other event types", DEFAULT_COLOR)
        )

    if legend_items:
        columns = st.columns(3)

        for i, (name, color) in enumerate(legend_items):
            with columns[i % 3]:
                red, green, blue = color[:3]

                st.markdown(
                    f'<span style="color:rgb({red},{green},{blue});'
                    f'font-size:22px;">●</span> '
                    f'**{name}**',
                    unsafe_allow_html=True,
                )
    else:
        st.caption("Select event types to display the legend.")

    st.caption(
        "Colors represent storm types, not damage severity. "
        "Grey markers represent event types outside the "
        "main color categories."
    )

