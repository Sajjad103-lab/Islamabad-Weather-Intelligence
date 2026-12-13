import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.charts import forward_viterbi_chart, probability_bars
from dashboard.components.data import get_results, require_data
from dashboard.components.theme import DISCLAIMER, notice, setup_page
from src.config import STATES
from src.hmm.observations import HUMIDITY_LEVELS, PRESSURE_LEVELS, observation_names

setup_page("Hidden Markov Model", "🧠")
df = require_data()
res = get_results()
hmm, disc = res["hmm"], res["discretizer"]
st.write("Hidden states: **Sunny, Cloudy, Rainy** (not seen by the model). Observations: **humidity level × pressure level** "
         "(9 symbols). Parameters and thresholds come from the training period "
         f"({res['train_period'][0]} → {res['train_period'][1]}).")
st.write(f"Humidity thresholds (%): Low < {disc.humidity_thresholds[0]:.1f} ≤ Medium < {disc.humidity_thresholds[1]:.1f} ≤ High · "
         f"Pressure thresholds (hPa): Low < {disc.pressure_thresholds[0]:.1f} ≤ Normal < {disc.pressure_thresholds[1]:.1f} ≤ High")
with st.expander("Model parameters", expanded=False):
    st.write("Initial distribution π"); st.dataframe(pd.DataFrame([hmm.pi], columns=STATES, index=["π"]).style.format("{:.3f}"))
    st.write("Transition matrix A"); st.dataframe(pd.DataFrame(hmm.A, index=STATES, columns=STATES).style.format("{:.3f}"))
    st.write("Emission matrix B"); st.dataframe(pd.DataFrame(hmm.B, index=STATES, columns=observation_names()).style.format("{:.3f}"))

mode = st.radio("Input mode", ["Recent historical observations", "Enter my own observations"], horizontal=True)
if mode.startswith("Recent"):
    n = st.slider("Number of recent days", 2, 30, 7)
    recent = df.tail(n)
    humidity, pressure = recent["humidity_mean"].to_numpy(float), recent["pressure_mean"].to_numpy(float)
    labels = [f"{d:%d %b}" for d in recent["date"]]
else:
    start = df.tail(5)[["humidity_mean", "pressure_mean"]].rename(
        columns={"humidity_mean": "humidity (%)", "pressure_mean": "pressure (hPa)"}).reset_index(drop=True)
    edited = st.data_editor(start, num_rows="dynamic", key="obs_editor")
    humidity, pressure = pd.to_numeric(edited["humidity (%)"], errors="coerce").to_numpy(float), \
        pd.to_numeric(edited["pressure (hPa)"], errors="coerce").to_numpy(float)
    labels = [f"Day {i + 1}" for i in range(len(edited))]
if len(humidity) == 0:
    st.warning("Add at least one observation row."); st.stop()

obs = disc.transform(humidity, pressure)
path, vit_logp = hmm.decode(obs)
alpha = hmm.filtered_posteriors(obs)
loglik = hmm.log_likelihood(obs)
posterior, nxt = hmm.predict_next(obs)

st.subheader("Observation sequence → inferred hidden states")
table = pd.DataFrame({"Day": labels, "Humidity": humidity, "Pressure": pressure,
                      "Observation symbol": [disc.symbol_name(s) for s in obs],
                      "Viterbi state": [STATES[i] for i in path],
                      **{f"P({s})": alpha[:, i] for i, s in enumerate(STATES)}})
st.dataframe(table.style.format({f"P({s})": "{:.1%}" for s in STATES} | {"Humidity": "{:.1f}", "Pressure": "{:.1f}"}))
st.plotly_chart(forward_viterbi_chart(alpha, path, labels))
c1, c2 = st.columns(2)
c1.metric("Forward: log P(observations | model)", f"{loglik:.3f}")
c2.metric("Viterbi: log probability of best path", f"{vit_logp:.3f}")
st.caption("The Forward likelihood measures how well the model explains the observations. It is not a forecast.")
a, b = st.columns(2)
a.plotly_chart(probability_bars(posterior, "Posterior of latest day (Forward, filtered)"))
b.plotly_chart(probability_bars(nxt, "Next-state distribution (posterior × A)"))
notice("Probabilistic inference. " + DISCLAIMER)
