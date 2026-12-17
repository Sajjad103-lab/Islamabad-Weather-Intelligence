import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.components.charts import matrix_heatmap, probability_bars, probability_chart, styled
from dashboard.components.data import get_results, require_data
from dashboard.components.network import transition_network
from dashboard.components.theme import DISCLAIMER, metric_cards, setup_page
from src.config import STATES
from src.hmm.observations import observation_names

setup_page("Hidden Markov Model")
require_data()
results = get_results()
hmm, discretizer = results["hmm"], results["discretizer"]
st.caption(f"Training period · {results['train_period'][0]} to {results['train_period'][1]}")
st.write("Sunny, Cloudy, and Rainy are hidden states. The observed symbols pair humidity and pressure levels.")

days = st.slider("Days to decode", 2, 14, 7)
test = results["test_df"].set_index("date")
dates = pd.date_range(end=test.index.max(), periods=days, freq="D")
recent = test.reindex(dates)
symbols = discretizer.transform(recent["humidity_mean"], recent["pressure_mean"])
posterior = hmm.filtered_posteriors(symbols)
path, path_log_probability = hmm.decode(symbols)
metric_cards([("Forward log-likelihood", f"{hmm.log_likelihood(symbols):.3f}"),
              ("Viterbi path log probability", f"{path_log_probability:.3f}"),
              ("Latest decoded state", STATES[path[-1]])])

hero, side = st.columns([3, 2])
hero.plotly_chart(transition_network(hmm.A, title="Hidden-state transition network", animate=False))
side.plotly_chart(matrix_heatmap(hmm.A, "Hidden-state transition probabilities"))
side.plotly_chart(probability_bars(posterior[-1] @ hmm.A, "Next hidden-state probabilities"))
st.plotly_chart(matrix_heatmap(hmm.B, "Emission probabilities", columns=observation_names(),
                               x_title="Observed humidity and pressure symbol"))

posterior_panel, timeline = st.columns([3, 2])
posterior_panel.plotly_chart(probability_chart(pd.DataFrame(posterior, index=dates, columns=STATES),
                                              "Forward state likelihoods (filtered posterior)"))
fig = go.Figure(go.Scatter(x=dates, y=[STATES[i] for i in path], mode="lines+markers",
                          line=dict(shape="hv", color="#00FFC6")))
fig.update_yaxes(categoryorder="array", categoryarray=STATES)
timeline.plotly_chart(styled(fig, "Viterbi hidden-state timeline"))

with st.expander("Fitted model parameters"):
    st.write("Initial state probabilities")
    st.dataframe(pd.DataFrame([hmm.pi], columns=STATES).style.format("{:.1%}"), hide_index=True)
    st.write("Transition probabilities")
    st.dataframe(pd.DataFrame(hmm.A, index=STATES, columns=STATES).style.format("{:.1%}"))
    st.write("Emission probabilities")
    st.dataframe(pd.DataFrame(hmm.B, index=STATES, columns=observation_names()).style.format("{:.1%}"))

st.subheader("Decoded observations")
table = pd.DataFrame(posterior, columns=STATES)
table.insert(0, "Date", dates.strftime("%d %b %Y"))
table.insert(1, "Observed symbol", [discretizer.symbol_name(symbol) for symbol in symbols])
table.insert(2, "Viterbi state", [STATES[index] for index in path])
st.dataframe(table.style.format({state: "{:.1%}" for state in STATES}), hide_index=True)
st.info(DISCLAIMER)