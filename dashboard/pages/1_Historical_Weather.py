import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from dashboard.components.charts import line_chart, precipitation_chart, state_distribution_chart
from dashboard.components.data import require_data
from dashboard.components.theme import setup_page

setup_page("Historical Weather", "📈")
df = require_data()
lo, hi = df["date"].min().date(), df["date"].max().date()
start, end = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi) if True else (lo, hi)
view = df[(df["date"].dt.date >= start) & (df["date"].dt.date <= end)]
st.write(f"{len(view):,} days selected")
st.dataframe(view)
st.download_button("Download CSV", view.to_csv(index=False).encode(), "islamabad_weather_filtered.csv", "text/csv")
for col, title, label in [("temp_mean", "Mean temperature", "°C"), ("humidity_mean", "Mean relative humidity", "%"),
                          ("pressure_mean", "Mean surface pressure", "hPa")]:
    if view[col].notna().any():
        st.plotly_chart(line_chart(view, col, title, label))
    else:
        st.info(f"No {title.lower()} data in the dataset.")
if view["precipitation"].notna().any():
    st.plotly_chart(precipitation_chart(view))
st.plotly_chart(state_distribution_chart(view["weather_state"].value_counts()
                                         .reindex(["Sunny", "Cloudy", "Rainy"], fill_value=0)))
