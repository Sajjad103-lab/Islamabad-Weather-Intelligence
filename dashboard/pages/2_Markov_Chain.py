import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.components.charts import matrix_heatmap, probability_bars
from dashboard.components.data import get_full_chain, require_data
from dashboard.components.network import transition_network
from dashboard.components.theme import DISCLAIMER, metric_cards, setup_page
from src.config import STATES
from src.markov.prediction import initial_distribution, most_probable_state, predict_next_day
from src.markov.steady_state import steady_state_distribution

setup_page("Markov Chain")
df = require_data()
chain = get_full_chain()
valid = df[df["weather_state"].isin(STATES)]
if valid.empty:
    st.warning("The historical dataset has no classified weather days.")
    st.stop()
latest = valid.iloc[-1]
st.caption(f"Full historical dataset · {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
if chain.empty_states:
    st.warning(f"States with no observed outgoing transitions use uniform probabilities: {', '.join(chain.empty_states)}.")

hero, side = st.columns([3, 2])
with side:
    state = st.selectbox("Explore a starting state", STATES, index=STATES.index(latest["weather_state"]))
    next_state = predict_next_day(chain.P, initial_distribution(state, STATES))
    metric_cards([("Latest historical state", latest["weather_state"]),
                  ("Most probable next state", most_probable_state(next_state, STATES))])
    st.plotly_chart(probability_bars(next_state, "Next-state probabilities"))
with hero:
    use_3d = st.toggle("Interactive 3D view", value=True)
    if use_3d:
        st.plotly_chart(transition_network(chain.P, selected=state))
        st.caption("Drag to rotate. Hover over a path for its probability. Play motion to trace transitions.")
    else:
        from matplotlib import pyplot as plt
        from src.visualization import plot_state_diagram

        diagram = plot_state_diagram(chain.P)
        st.pyplot(diagram)
        plt.close(diagram)

matrix, history = st.columns(2)
matrix.plotly_chart(matrix_heatmap(chain.P, "Transition probabilities"))
history.plotly_chart(matrix_heatmap(chain.counts, "Historical transition counts", percent=False))

steady, converged, _ = steady_state_distribution(chain.P)
if not converged:
    steady, converged, _ = steady_state_distribution(chain.P, lazy=True)
st.subheader("Steady-state distribution")
if converged:
    st.dataframe(pd.DataFrame([steady], columns=STATES).style.format("{:.1%}"), hide_index=True)
else:
    st.warning("The steady-state calculation did not converge.")
st.info(DISCLAIMER)