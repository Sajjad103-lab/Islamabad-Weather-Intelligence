"""Date and inference helpers for the dashboard's live weather predictions."""
from datetime import date, datetime, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.config import STATES, TIMEZONE
from src.hmm.observations import MISSING
from src.markov.prediction import initial_distribution, predict_n_days


def islamabad_now(now=None):
    """Return a timezone-aware Islamabad datetime; naive inputs are treated as local."""
    timezone = ZoneInfo(TIMEZONE)
    if now is None:
        return datetime.now(timezone)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone)
    return now.astimezone(timezone)


def future_prediction_dates(horizon, today=None):
    """Generate dates starting tomorrow in Islamabad, independent of data freshness."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 7:
        raise ValueError("Prediction horizon must be an integer from 1 to 7.")
    if today is None:
        today = islamabad_now().date()
    elif isinstance(today, datetime):
        today = islamabad_now(today).date()
    if not isinstance(today, date):
        raise TypeError("today must be a date or datetime.")
    return [today + timedelta(days=offset) for offset in range(1, horizon + 1)]


def latest_classified_observation(frame):
    """Return the latest row with a modeled weather state, or None for empty data."""
    if frame.empty or "weather_state" not in frame.columns:
        return None
    valid = frame.dropna(subset=["weather_state"])
    if valid.empty:
        return None
    return valid.sort_values("date").iloc[-1]


def markov_forecast(transition_matrix, starting_state, horizon):
    """Forecast from a classified live or historical state using the project's chain."""
    initial = initial_distribution(starting_state, STATES)
    return predict_n_days(transition_matrix, initial, horizon)


def hmm_observation_sequence(frame, discretizer, live_weather=None, today=None, window=14):
    """Prepare recent Forward-algorithm symbols ending in live data when complete.

    A current humidity/pressure pair replaces a same-day historical row. If either live
    measurement is absent, inference falls back to the latest complete historical pair.
    Historical missing pairs remain the project's uninformative MISSING symbols.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("Observation window must be a positive integer.")
    if today is None:
        today = islamabad_now().date()
    elif isinstance(today, datetime):
        today = islamabad_now(today).date()

    has_live_pair = (
        live_weather is not None
        and live_weather.humidity_percent is not None
        and live_weather.pressure_hpa is not None
        and isfinite(live_weather.humidity_percent)
        and isfinite(live_weather.pressure_hpa)
    )
    if frame.empty:
        if not has_live_pair:
            raise ValueError("No historical or live humidity/pressure pair is available for the HMM.")
        symbols = discretizer.transform(
            [live_weather.humidity_percent], [live_weather.pressure_hpa]
        )
        return symbols, live_weather.observed_at.date(), True

    required = {"date", "humidity_mean", "pressure_mean"}
    if not required.issubset(frame.columns):
        raise ValueError("Historical data is missing date, humidity, or pressure columns.")

    history = frame.copy()
    history["_observation_date"] = pd.to_datetime(history["date"], errors="coerce").dt.date
    history = history.loc[history["_observation_date"].notna()]
    if has_live_pair:
        history = history.loc[history["_observation_date"] < today].tail(max(window - 1, 0))
        humidity = pd.to_numeric(history["humidity_mean"], errors="coerce").to_numpy(dtype=float)
        pressure = pd.to_numeric(history["pressure_mean"], errors="coerce").to_numpy(dtype=float)
        humidity = np.append(humidity, live_weather.humidity_percent)
        pressure = np.append(pressure, live_weather.pressure_hpa)
        symbols = discretizer.transform(humidity, pressure)
        return symbols, live_weather.observed_at.date(), True

    history = history.loc[history["_observation_date"] <= today]
    humidity_values = pd.to_numeric(history["humidity_mean"], errors="coerce")
    pressure_values = pd.to_numeric(history["pressure_mean"], errors="coerce")
    complete = humidity_values.notna() & pressure_values.notna()
    if not complete.any():
        raise ValueError("No complete humidity and pressure pair is available for the HMM.")
    latest_valid_index = history.index[complete][-1]
    history = history.loc[:latest_valid_index].tail(window)
    humidity = pd.to_numeric(history["humidity_mean"], errors="coerce").to_numpy(dtype=float)
    pressure = pd.to_numeric(history["pressure_mean"], errors="coerce").to_numpy(dtype=float)
    symbols = discretizer.transform(humidity, pressure)
    if (symbols != MISSING).sum() == 0:
        raise ValueError("No complete humidity and pressure pair is available for the HMM.")
    return symbols, history["_observation_date"].iloc[-1], False


def hmm_forecast(hmm, observations, horizon):
    """Use the last filtered Forward posterior as the initial future-state distribution."""
    observations = np.asarray(observations, dtype=int)
    if observations.size == 0 or np.all(observations == MISSING):
        raise ValueError("At least one complete humidity and pressure observation is required.")
    posterior = hmm.filtered_posteriors(observations)[-1]
    distributions = predict_n_days(hmm.A, posterior, horizon)
    return posterior, distributions
