import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard.components.charts import matrix_heatmap
from dashboard.components.data import require_data
from dashboard.components.theme import notice, setup_page
from dashboard.components.visualizations import plot_state_diagram
from src.config import STATES
from src.seasonal_analysis import compare_seasons

setup_page("Seasonal Analysis", "🍂")
df = require_data()
comp = compare_seasons(df)
cols = st.columns(2)
for col, season in zip(cols, ["Monsoon", "Winter"]):
    r = comp[season]
    with col:
        st.subheader(f"{season} (months {r['months']})")
        st.caption(f"{r['n_days']} days · {r['n_transitions']} transitions")
        if r["empty_states"]:
            st.warning(f"No outgoing transitions observed for {r['empty_states']}.")
        st.plotly_chart(matrix_heatmap(r["P"], f"{season} transition matrix"))
        st.pyplot(plot_state_diagram(r["P"], f"{season} transitions"))
dist = pd.DataFrame({s: comp[s]["distribution"] for s in ["Monsoon", "Winter"]}, index=STATES)
st.subheader("State distribution comparison")
st.dataframe(dist.style.format("{:.1%}"))
st.bar_chart(dist)
st.subheader("Difference (Monsoon − Winter), percentage points")
st.dataframe((comp["difference"] * 100).style.format("{:+.1f}"))
st.subheader("Comparison")
for line in comp["summary"]:
    st.write("• " + line)
notice("Transitions are never counted across days outside the season or across data gaps.")
