import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard.components.charts import matrix_heatmap, multi_day_chart, probability_bars, state_diagram_interactive
from dashboard.components.data import get_full_chain, require_data
from dashboard.components.theme import DISCLAIMER, notice, setup_page
from dashboard.components.visualizations import plot_state_diagram
from src.config import STATES
from src.markov.prediction import initial_distribution, most_probable_state, predict_n_days
from src.markov.steady_state import steady_state_distribution

setup_page("Markov Chain", "🔗")
df = require_data()
chain = get_full_chain()
st.write("**States:** Sunny (clear/mainly clear) · Cloudy (partly cloudy, overcast, fog) · "
         "Rainy (drizzle, rain, showers, thunderstorm). Snow/unknown codes are excluded.")
st.caption("Matrix fitted on the whole dataset for exploration; the evaluation page uses the training split only.")
if chain.empty_states:
    st.warning(f"No outgoing transitions observed for {chain.empty_states}; rows set uniform.")

a, b = st.columns(2)
a.subheader("Transition counts"); a.dataframe(chain.count_dataframe())
b.subheader("Transition probabilities"); b.dataframe(chain.probability_dataframe().style.format("{:.1%}"))
st.plotly_chart(matrix_heatmap(chain.P, "Transition probability matrix"))
st.plotly_chart(state_diagram_interactive(chain.P))
with st.expander("Static diagram (as used in the report)"):
    st.pyplot(plot_state_diagram(chain.P))

valid = df.dropna(subset=["weather_state"])
current = valid.iloc[-1]
st.subheader("Prediction")
st.write(f"Current observed state: **{current['weather_state']}** ({current['date']:%d %b %Y})")
horizon = st.slider("Prediction horizon (days)", 1, 14, 3)
dist = predict_n_days(chain.P, initial_distribution(current["weather_state"], STATES), horizon)
dates = [(current["date"] + pd.Timedelta(days=d + 1)).strftime("%d %b") for d in range(horizon)]
st.plotly_chart(probability_bars(dist[0], "Next-day distribution"))
st.dataframe(pd.DataFrame(dist, index=dates, columns=STATES).style.format("{:.1%}"))
st.plotly_chart(multi_day_chart(dates, dist, f"{horizon}-day distribution"))
st.write(f"Most probable state on day {horizon}: **{most_probable_state(dist[-1], STATES)}**")

pi, ok, iters = steady_state_distribution(chain.P)
st.subheader("Steady-state distribution (π P = π)")
if not ok:
    pi, ok, iters = steady_state_distribution(chain.P, lazy=True)
    st.info("Plain iteration did not converge (periodic chain); using the lazy chain (P+I)/2, which has the same π.")
st.dataframe(pd.DataFrame([pi], index=["π"], columns=STATES).style.format("{:.1%}"))
st.caption(f"Converged: {ok} after {iters} iterations.")
notice(DISCLAIMER)
