from datetime import datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest
import requests

from src.weather_service import (
    OPEN_METEO_URL,
    REQUEST_TIMEOUT,
    WeatherServiceError,
    fetch_current_weather,
    parse_current_weather,
)


def current_payload(**values):
    current = {
        "time": "2026-12-13T17:00",
        "temperature_2m": 12.5,
        "relative_humidity_2m": 61,
        "surface_pressure": 954.2,
        "wind_speed_10m": 8.4,
        "weather_code": 3,
    }
    current.update(values)
    return {"timezone": "Asia/Karachi", "current": current}


def test_parse_current_weather_uses_live_wmo_classification_and_local_time():
    weather = parse_current_weather(current_payload())

    assert weather.temperature_c == 12.5
    assert weather.humidity_percent == 61
    assert weather.pressure_hpa == 954.2
    assert weather.wind_speed_kmh == 8.4
    assert weather.condition == "Overcast"
    assert weather.state == "Cloudy"
    assert weather.observed_at == datetime(
        2026, 12, 13, 17, 0, tzinfo=ZoneInfo("Asia/Karachi")
    )


def test_parse_current_weather_preserves_missing_measurements():
    weather = parse_current_weather(
        current_payload(relative_humidity_2m=None, surface_pressure=None)
    )

    assert weather.humidity_percent is None
    assert weather.pressure_hpa is None


@pytest.mark.parametrize(
    "weather_code,expected_state",
    [(0, "Sunny"), (3, "Cloudy"), (61, "Rainy")],
)
def test_live_weather_uses_the_project_weather_classification(
    weather_code, expected_state
):
    weather = parse_current_weather(current_payload(weather_code=weather_code))

    assert weather.state == expected_state


def test_parse_current_weather_converts_offset_timestamp_to_api_timezone():
    payload = current_payload(time="2026-12-13T19:01:00+00:00")

    weather = parse_current_weather(payload)

    assert weather.observed_at == datetime(
        2026, 12, 14, 0, 1, tzinfo=ZoneInfo("Asia/Karachi")
    )


def test_fetch_current_weather_uses_open_meteo_current_endpoint_and_timeout(monkeypatch):
    response = Mock()
    response.json.return_value = current_payload()
    monkeypatch.setattr("src.weather_service.requests.get", Mock(return_value=response))

    weather = fetch_current_weather()

    request = requests.get.call_args
    assert request.args == (OPEN_METEO_URL,)
    assert request.kwargs["timeout"] == REQUEST_TIMEOUT
    assert request.kwargs["params"]["latitude"] == 33.6844
    assert request.kwargs["params"]["longitude"] == 73.0479
    assert request.kwargs["params"]["timezone"] == "Asia/Karachi"
    assert "surface_pressure" in request.kwargs["params"]["current"]
    response.raise_for_status.assert_called_once()
    assert weather.state == "Cloudy"


@pytest.mark.parametrize(
    "error", [requests.Timeout("request timed out"), requests.ConnectionError("offline")]
)
def test_fetch_current_weather_surfaces_request_failures(monkeypatch, error):
    monkeypatch.setattr("src.weather_service.requests.get", Mock(side_effect=error))

    with pytest.raises(WeatherServiceError, match="Unable to retrieve live weather"):
        fetch_current_weather()


def test_fetch_current_weather_surfaces_http_failures(monkeypatch):
    response = Mock()
    response.raise_for_status.side_effect = requests.HTTPError("503 unavailable")
    monkeypatch.setattr("src.weather_service.requests.get", Mock(return_value=response))

    with pytest.raises(WeatherServiceError, match="503 unavailable"):
        fetch_current_weather()


def test_parse_current_weather_rejects_malformed_response():
    with pytest.raises(WeatherServiceError, match="missing its current observation"):
        parse_current_weather({"hourly": {}})
