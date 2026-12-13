"""Current Islamabad weather from Open-Meteo, separate from historical training data."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Optional
from zoneinfo import ZoneInfo

import requests
import streamlit as st

from src.config import LATITUDE, LONGITUDE, TIMEZONE
from src.weather_states import classify_weather_code, describe_code

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT = (3.05, 8)


class WeatherServiceError(RuntimeError):
    """Raised when Open-Meteo cannot provide a usable current observation."""


@dataclass(frozen=True)
class CurrentWeather:
    temperature_c: Optional[float]
    humidity_percent: Optional[float]
    pressure_hpa: Optional[float]
    wind_speed_kmh: Optional[float]
    weather_code: Optional[int]
    observed_at: datetime

    @property
    def state(self):
        """Use the same WMO-code policy as the historical weather classifier."""
        return classify_weather_code(self.weather_code)

    @property
    def condition(self):
        return describe_code(self.weather_code)


def _optional_float(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _optional_weather_code(value):
    number = _optional_float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def parse_current_weather(payload):
    """Parse Open-Meteo's ``current`` object and localize its observation time."""
    if not isinstance(payload, dict) or not isinstance(payload.get("current"), dict):
        raise WeatherServiceError("Open-Meteo response is missing its current observation.")

    current = payload["current"]
    timestamp = current.get("time")
    if not isinstance(timestamp, str):
        raise WeatherServiceError("Open-Meteo response is missing the observation time.")

    try:
        observed_at = datetime.fromisoformat(timestamp)
        timezone = ZoneInfo(payload.get("timezone") or TIMEZONE)
    except (ValueError, TypeError, KeyError) as exc:
        raise WeatherServiceError("Open-Meteo returned an invalid observation time or timezone.") from exc
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone)
    else:
        observed_at = observed_at.astimezone(timezone)

    return CurrentWeather(
        temperature_c=_optional_float(current.get("temperature_2m")),
        humidity_percent=_optional_float(current.get("relative_humidity_2m")),
        pressure_hpa=_optional_float(current.get("surface_pressure")),
        wind_speed_kmh=_optional_float(current.get("wind_speed_10m")),
        weather_code=_optional_weather_code(current.get("weather_code")),
        observed_at=observed_at,
    )


def fetch_current_weather():
    """Make one bounded request for the current Islamabad observation."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,weather_code",
        "timezone": TIMEZONE,
    }
    try:
        response = requests.get(OPEN_METEO_URL, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise WeatherServiceError(f"Unable to retrieve live weather from Open-Meteo: {exc}") from exc
    return parse_current_weather(payload)


@st.cache_data(ttl=600, show_spinner=False)
def get_current_weather():
    """Return a cached live observation; refresh it at least every ten minutes."""
    return fetch_current_weather()
