"""Home dashboard. Run: streamlit run dashboard/app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from dashboard.components.charts import state_distribution_chart
from dashboard.components.data import require_data
from dashboard.components.metrics import metric_card
from src.data_collection import load_metadata
from dashboard.components.theme import DISCLAIMER, notice, setup_page

setup_page("ISLAMABAD WEATHER INTELLIGENCE", "🌦️")
st.caption("Weather Prediction Using Markov Chains & Hidden Markov Models · Islamabad, Pakistan "
           "(33.68°N, 73.05°E) · CS-344L, Group G-05")
st.write("Daily weather is simplified to three states (Sunny, Cloudy, Rainy). A Markov chain models "
         "day-to-day transitions; a Hidden Markov Model infers the hidden state from humidity and pressure.")
df = require_data()
valid = df.dropna(subset=["weather_state"])
last = valid.iloc[-1]

c = st.columns(4)
with c[0]: metric_card("Dataset range", f"{df['date'].min():%Y-%m-%d} → {df['date'].max():%Y-%m-%d}")
with c[1]: metric_card("Observations", f"{len(df):,}")
with c[2]: metric_card("Weather states", "3")
with c[3]: metric_card("Latest classified day", f"{last['date']:%d %b %Y}: {last['weather_state']}")

left, right = st.columns([3, 2])
with left:
    st.plotly_chart(state_distribution_chart(valid["weather_state"].value_counts()
                                             .reindex(["Sunny", "Cloudy", "Rainy"], fill_value=0)))
with right:
    st.subheader("Models")
    st.markdown("- **Markov chain** — next-day, N-day, steady state\n"
                "- **Hidden Markov Model** — Forward likelihood, Viterbi decoding, posterior & next-state\n"
                "- **Seasonal analysis** — Monsoon vs Winter\n- **Evaluation** — chronological 80/20 split")
    st.subheader("Navigate")
    for page, label in [("pages/1_Historical_Weather.py", "Historical weather"), ("pages/2_Markov_Chain.py", "Markov chain"),
                        ("pages/3_Hidden_Markov_Model.py", "Hidden Markov model"), ("pages/4_Weather_Prediction.py", "Prediction"),
                        ("pages/5_Seasonal_Analysis.py", "Seasonal analysis"), ("pages/6_Model_Evaluation.py", "Evaluation"),
                        ("pages/7_About_Project.py", "About")]:
        st.page_link(page, label=label)
meta = load_metadata()
st.caption(f"Data source: {meta['source']} · retrieved {meta['retrieved_utc']} UTC" if meta else "Data source: not recorded (imported without metadata)")
notice(DISCLAIMER)
