import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dashboard.components.charts import COLORS, matrix_heatmap, probability_chart, styled
from dashboard.components.data import require_data
from dashboard.components.theme import metric_cards, notice, setup_page
from src.config import SEASONS, STATES
from src.seasonal_analysis import compare_seasons

setup_page("Seasonal Analysis")
df = require_data()
if df.empty:
    st.warning("No historical records are available.")
    st.stop()
start, end = df["date"].min().date(), df["date"].max().date()
dates_col, season_col = st.columns([3, 2])
dates = dates_col.date_input("Historical date range", (start, end), min_value=start, max_value=end)
season = season_col.selectbox("Season for historical trends", ["All months", *SEASONS])
if len(dates) != 2:
    st.info("Select both dates to update the analysis.")
    st.stop()

selected = df.loc[df["date"].between(*map(pd.Timestamp, dates))]
if selected.empty:
    st.warning("No records fall within this date range.")
    st.stop()
trend = selected if season == "All months" else selected[selected["date"].dt.month.isin(SEASONS[season])]
classified = trend[trend["weather_state"].isin(STATES)]
metric_cards([("Records in date range", f"{len(selected):,}"),
              ("Classified days in trend", f"{len(classified):,}"),
              ("Selected season", season)])

if classified.empty:
    st.info("No classified days match the selected trend filter.")
else:
    months = classified["date"].dt.to_period("M").dt.to_timestamp()
    monthly = pd.crosstab(months, classified["weather_state"]).reindex(columns=STATES, fill_value=0)
    monthly = monthly.div(monthly.sum(axis=1), axis=0)
    monthly = monthly.reindex(pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS"))
    left, right = st.columns([3, 2])
    left.plotly_chart(probability_chart(monthly, "Monthly weather-state distribution", stacked=True))
    temperature = trend.dropna(subset=["temp_mean"]) if "temp_mean" in trend else pd.DataFrame()
    if not temperature.empty:
        fig = px.line(temperature, x="date", y="temp_mean", labels={"date": "Date", "temp_mean": "Mean temperature (°C)"})
        fig.update_traces(line_color="#00FFC6", fill="tozeroy", fillcolor="rgba(0,255,198,.10)")
        right.plotly_chart(styled(fig, "Daily mean temperature"))

    years = sorted(classified["date"].dt.year.unique())
    year = st.selectbox("Calendar year", years, index=len(years) - 1)
    first = pd.Timestamp(int(year), 1, 1)
    calendar = classified[classified["date"].dt.year == year].copy()
    calendar["week"] = ((calendar["date"] - first).dt.days + first.day_of_week) // 7 + 1
    calendar["weekday"] = calendar["date"].dt.day_of_week
    values = calendar.pivot(index="weekday", columns="week", values="weather_state").reindex(
        index=range(7), columns=range(1, ((pd.Timestamp(int(year), 12, 31) - first).days + first.day_of_week) // 7 + 2))
    encoded = values.apply(lambda column: column.map(dict(zip(STATES, range(len(STATES))))))
    day_labels = calendar.pivot(index="weekday", columns="week", values="date").reindex_like(values)
    hover_dates = day_labels.apply(lambda column: pd.to_datetime(column).dt.strftime("%d %b %Y")).to_numpy()
    colorscale = [(0, COLORS["Sunny"]), (.25, COLORS["Sunny"]), (.25, COLORS["Cloudy"]),
                  (.75, COLORS["Cloudy"]), (.75, COLORS["Rainy"]), (1, COLORS["Rainy"])]
    fig = go.Figure(go.Heatmap(z=encoded, x=values.columns,
                               y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                               text=values, customdata=hover_dates, colorscale=colorscale, zmin=0, zmax=2,
                               xgap=3, ygap=3, hoverongaps=False, hovertemplate="%{customdata}<br>%{text}<extra></extra>",
                               colorbar=dict(tickvals=[0, 1, 2], ticktext=STATES)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Week of calendar year")
    st.plotly_chart(styled(fig, f"Daily weather states · {year}", 260))

comparison = compare_seasons(selected)
st.subheader("Monsoon and winter transitions")
for column, name in zip(st.columns(2), SEASONS):
    result = comparison[name]
    with column:
        st.caption(f"{name} · {result['n_days']} classified days · {result['n_transitions']} transitions")
        if result["empty_states"]:
            st.warning(f"No outgoing transitions observed for {', '.join(result['empty_states'])}.")
        if result["n_transitions"]:
            st.plotly_chart(matrix_heatmap(result["P"], f"{name} transition matrix"))
dist = pd.DataFrame({name: comparison[name]["distribution"] for name in SEASONS}, index=STATES)
st.dataframe(dist.style.format("{:.1%}", na_rep="—"))
fig = px.bar(dist, barmode="group", labels={"value": "Observed fraction", "index": "Weather state"})
fig.update_yaxes(range=[0, 1], tickformat=".0%")
st.plotly_chart(styled(fig, "Seasonal weather-state distribution", 300))
with st.expander("Seasonal comparison details"):
    for line in comparison["summary"]:
        st.write(line)
notice("Consecutive transitions are counted only between dates within the same season and date range.")