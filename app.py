"""Streamlit EDA viewer. Prediction will be enabled after model validation."""
from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title='NOAA Storm Events Explorer',layout='wide')
st.title('NOAA Storm Events | EDA & Model Development')
st.caption('Exploratory analysis 2021–2025. No unvalidated production predictions.')
t1,t2,t3=st.tabs(['Data Explorer','Model Design','Prediction (planned)'])
with t1:
    st.write('Run `python eda.py --data data` first.')
    for name in ['01_years.png','02_distribution_types.png','03_seasonality.png','04_missingness.png']:
        p=Path('outputs')/name
        if p.exists():st.image(str(p),caption=name,use_container_width=True)
    p=Path('outputs/year_summary.csv')
    if p.exists():st.dataframe(pd.read_csv(p),use_container_width=True)
with t2:
    st.markdown('**Two-part model**: probability of positive damage + amount conditional on positive damage. Missing is not zero. Grouped and temporal validation should be compared. An exp-transformed log model is not automatically an unbiased USD mean.')
with t3:
    st.info('Predictions are intentionally disabled until validation and calibration are completed.')
