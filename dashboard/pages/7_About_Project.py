import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from dashboard.components.theme import notice, setup_page

setup_page("About Project", "ℹ️")
st.markdown("""
**Objective.** Model and predict Islamabad's daily weather state with Markov chains and an HMM implemented from scratch.

**Problem statement.** Given historical daily weather, estimate transition probabilities, forecast state probabilities
for the next days, and infer hidden weather states from humidity and pressure.

**Methodology.** Open-Meteo data → cleaning → Sunny/Cloudy/Rainy classification → Markov chain (counts, P, S₀Pⁿ, steady state)
→ HMM (π, A, B; scaled Forward; log-space Viterbi) → chronological evaluation → Monsoon vs Winter analysis.

**Dataset.** Open-Meteo Historical Weather API (reanalysis-based), Islamabad 33.6844°N 73.0479°E, timezone Asia/Karachi.

**Technologies.** Python, Pandas, NumPy, scikit-learn (metrics only), Matplotlib, Seaborn, Plotly, NetworkX, Streamlit, Pytest.

**Group members.** *(fill in names and roll numbers)*

**Ethical considerations.** Reanalysis data is not identical to official station observations; probabilities can be misread as
guarantees; records can be incomplete or biased toward certain seasons; a first-order model ignores large-scale weather systems.
Responsible use in Pakistan and elsewhere means deferring to the Pakistan Meteorological Department for warnings.

**Limitations.** Few years of data; first-order Markov assumption; coarse 3-state simplification; discretised humidity/pressure
lose information; seasonal matrices rest on limited transitions.

**Future work.** Higher-order chains, more observation variables, Baum-Welch training, longer history, station data.
""")
notice("This system is an educational AI project. Its outputs are probabilistic estimates based on historical weather "
       "patterns and must not be treated as official meteorological forecasts or used as the sole basis for "
       "safety-critical decisions.")
