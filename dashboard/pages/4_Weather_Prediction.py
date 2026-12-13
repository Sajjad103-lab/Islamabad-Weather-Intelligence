import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    COLORS,
    predicted_state_chart,
    probability_trend_chart,
)
from dashboard.components.data import get_full_chain, get_results, require_data
from dashboard.components.theme import DISCLAIMER, notice, setup_page
from src.config import STATES
from src.weather_prediction import (
    future_prediction_dates,
    hmm_forecast,
    hmm_observation_sequence,
    islamabad_now,
    latest_classified_observation,
    markov_forecast,
)
from src.weather_service import WeatherServiceError, get_current_weather


def _metric_value(value, suffix=""):
    return "—" if value is None or pd.isna(value) else f"{value:.1f}{suffix}"


def _render_historical_fallback(frame):
    historical = latest_classified_observation(frame)
    if historical is None:
        st.info("No classified historical observation is available as a fallback.")
        return None
    st.subheader("Latest historical observation (not live)")
    st.caption(f"Historical training data · {pd.Timestamp(historical['date']):%d %b %Y}")
    columns = st.columns(5)
    columns[0].metric("Temperature", _metric_value(historical.get("temp_mean"), " °C"))
    columns[1].metric("Condition", historical["weather_state"])
    columns[2].metric("Humidity", _metric_value(historical.get("humidity_mean"), " %"))
    columns[3].metric("Pressure", _metric_value(historical.get("pressure_mean"), " hPa"))
    columns[4].metric("Wind speed", _metric_value(historical.get("wind_speed_max"), " km/h"))
    return historical


def _render_live_weather(weather):
    st.subheader("Today's Weather — Islamabad")
    if weather is None:
        return
    columns = st.columns(5)
    columns[0].metric("Temperature", _metric_value(weather.temperature_c, " °C"))
    condition = weather.condition
    if weather.state is not None:
        condition = f"{weather.state} · {condition}"
    columns[1].metric("Condition", condition)
    columns[2].metric("Humidity", _metric_value(weather.humidity_percent, " %"))
    columns[3].metric("Pressure", _metric_value(weather.pressure_hpa, " hPa"))
    columns[4].metric("Wind speed", _metric_value(weather.wind_speed_kmh, " km/h"))
    st.caption(
        f"Live observation · {weather.observed_at:%A, %d %B %Y at %H:%M %Z} "
        "· Open-Meteo · WMO condition codes use the same classification policy as historical data."
    )
    if weather.state is None:
        st.warning(
            f"Current condition '{condition}' is excluded from the three-state weather model; "
            "it will not be used as a Markov starting state."
        )


setup_page("Weather Prediction", "🔮")
df = require_data()
now = islamabad_now()
today = now.date()

live_weather = None
live_error = None
try:
    live_weather = get_current_weather()
except WeatherServiceError as exc:
    live_error = str(exc)

_render_live_weather(live_weather)
if live_error:
    st.warning(f"Live weather is unavailable. Historical data is not live weather. {live_error}")
    historical = _render_historical_fallback(df)
else:
    historical = latest_classified_observation(df)

if df.empty:
    st.warning("The historical dataset is empty, so the Markov and HMM models cannot be trained.")
    st.stop()

st.subheader("Model Selection")
model = st.radio("Prediction model", ["Markov Chain", "Hidden Markov Model"], horizontal=True)
horizon = st.slider("Prediction horizon (days)", min_value=1, max_value=7, value=3)

if model == "Markov Chain":
    if live_weather is not None and live_weather.state in STATES:
        starting_state = live_weather.state
        starting_date = live_weather.observed_at.date()
        data_source = "Live Open-Meteo weather state"
    else:
        if historical is None:
            st.warning("No valid live or historical weather state is available for a Markov prediction.")
            st.stop()
        starting_state = historical["weather_state"]
        starting_date = pd.Timestamp(historical["date"]).date()
        data_source = "Latest classified historical observation (not live)"
    distributions = markov_forecast(get_full_chain().P, starting_state, horizon)
    start_state_text = starting_state
    last_update = (
        live_weather.observed_at.strftime("%d %b %Y, %H:%M %Z")
        if live_weather is not None
        else "Live weather unavailable"
    )
else:
    results = get_results()
    discretizer, hmm = results["discretizer"], results["hmm"]
    try:
        observations, starting_date, used_live_observation = hmm_observation_sequence(
            df, discretizer, live_weather=live_weather, today=today
        )
        posterior, distributions = hmm_forecast(hmm, observations, horizon)
    except ValueError as exc:
        st.warning(f"Cannot generate an HMM prediction: {exc}")
        st.stop()
    starting_state = STATES[int(np.argmax(posterior))]
    start_state_text = f"{starting_state} (latest posterior)"
    data_source = (
        "Live humidity/pressure plus recent historical observations"
        if used_live_observation
        else "Recent historical humidity/pressure observations (not live)"
    )
    last_update = (
        live_weather.observed_at.strftime("%d %b %Y, %H:%M %Z")
        if used_live_observation
        else "Live humidity/pressure unavailable; historical observations used"
    )
    if live_weather is not None and not used_live_observation:
        st.info(
            "The live humidity/pressure pair is incomplete. The HMM uses the latest "
            "complete historical observations instead."
        )

dates = future_prediction_dates(horizon, today=today)
states = np.asarray(STATES)[distributions.argmax(axis=1)]
table = pd.DataFrame(distributions * 100, columns=STATES)
table.insert(0, "Date", [day.strftime("%a, %d %b %Y") for day in dates])
table["Most Probable"] = states
st.subheader("Future Predictions")
st.caption("Model probabilities are predictions, not live observations or official forecasts.")
st.dataframe(
    table.style.format({state: "{:.1f}%" for state in STATES}),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Probability Trends")
chart_dates = [day.strftime("%d %b") for day in dates]
left, right = st.columns(2)
with left:
    st.plotly_chart(
        probability_trend_chart(chart_dates, distributions, "Weather-state probability by day"),
        use_container_width=True,
    )
with right:
    st.plotly_chart(
        predicted_state_chart(chart_dates, distributions, "Most probable state by day"),
        use_container_width=True,
    )

st.subheader("Daily Prediction Cards")
for first in range(0, horizon, 4):
    day_columns = st.columns(min(4, horizon - first))
    for offset, column in enumerate(day_columns):
        day_index = first + offset
        state = states[day_index]
        with column:
            st.markdown(
                f'<div class="card" style="border-top:3px solid {COLORS[state]}">'
                f'<div class="label">{dates[day_index]:%A, %d %b}</div>'
                f'<div class="value">{state}</div>'
                f'<div>Sunny {distributions[day_index, 0]:.0%} · '
                f'Cloudy {distributions[day_index, 1]:.0%} · '
                f'Rainy {distributions[day_index, 2]:.0%}</div></div>',
                unsafe_allow_html=True,
            )

st.subheader("Model Information")
info = st.columns(5)
info[0].metric("Starting observation date", starting_date.strftime("%d %b %Y"))
info[1].metric("Starting weather state", start_state_text)
info[2].metric("Selected model", model)
info[3].metric("Data source", data_source)
info[4].metric("Last update time", last_update)
notice(DISCLAIMER)
