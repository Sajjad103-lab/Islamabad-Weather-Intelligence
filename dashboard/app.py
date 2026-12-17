"""Run with streamlit run dashboard/app.py."""
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.components.charts import probability_bars, probability_chart
from dashboard.components.data import get_full_chain, require_data
from dashboard.components.theme import DISCLAIMER, metric_cards, setup_page
from src.config import STATES, TIMEZONE
from src.markov.prediction import initial_distribution, predict_n_days
from src.weather_service import WeatherServiceError, get_current_weather

setup_page("Islamabad Weather Intelligence")
st.subheader("Live Islamabad weather")
weather = None
try:
    with st.spinner("Retrieving Open-Meteo conditions"):
        weather = get_current_weather()
except WeatherServiceError:
    st.warning("Live weather from Open-Meteo is temporarily unavailable.")
else:
    readings = [
        ("Temperature", weather.temperature_c, "°C"),
        ("Humidity", weather.humidity_percent, "%"),
        ("Pressure", weather.pressure_hpa, "hPa"),
        ("Wind speed", weather.wind_speed_kmh, "km/h"),
    ]
    metric_cards([("Condition", weather.condition)] + [
        (label, "Unavailable" if value is None else f"{value:.1f} {unit}") for label, value, unit in readings
    ])
    st.caption(f"Open-Meteo current conditions · {weather.observed_at:%d %b %Y, %H:%M %Z}")

df = require_data()
valid = df[df["weather_state"].isin(STATES)]
if valid.empty:
    st.warning("The historical dataset has no classified weather days.")
    st.stop()

st.caption(f"Historical dataset · {len(df):,} days · {df['date'].min():%d %b %Y} to "
           f"{df['date'].max():%d %b %Y} · {len(valid):,} classified days")
today = datetime.now(ZoneInfo(TIMEZONE)).date()
if weather is not None and weather.state in STATES and weather.observed_at.date() == today:
    state, start = weather.state, today
    st.subheader("Markov forecast")
    st.caption(f"Starting from today's live state · {state}")
else:
    latest = valid.iloc[-1]
    state, start = latest["weather_state"], latest["date"].date()
    st.subheader("Historical prediction example")
    st.caption(f"Starting from the last classified historical day · {start:%d %b %Y} · {state}")

horizon = st.slider("Days ahead", 1, 7, 7)
chain = get_full_chain()
probabilities = predict_n_days(chain.P, initial_distribution(state, STATES), horizon)
dates = [start + timedelta(days=day) for day in range(1, horizon + 1)]
distribution = pd.DataFrame(probabilities, index=pd.to_datetime(dates), columns=STATES)
hero, next_day = st.columns([3, 2])
hero.plotly_chart(probability_chart(distribution, "Weather-state outlook"))
next_day.plotly_chart(probability_bars(probabilities[0], f"Next day · {dates[0]:%d %b}"))
forecast = distribution.reset_index(drop=True)
forecast.insert(0, "Date", [day.strftime("%d %b %Y") for day in dates])
forecast["Most probable"] = forecast[STATES].idxmax(axis=1)
st.dataframe(forecast.style.format({label: "{:.1%}" for label in STATES}), hide_index=True)
st.info(DISCLAIMER)