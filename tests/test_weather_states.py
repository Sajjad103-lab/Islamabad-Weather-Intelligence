import numpy as np
import pandas as pd
import pytest
from src.weather_states import classify_series, classify_weather_code, describe_code


@pytest.mark.parametrize("code,expected", [
    (0, "Sunny"), (1, "Sunny"),            # clear sky
    (2, "Cloudy"), (3, "Cloudy"),          # partly cloudy, overcast
    (45, "Cloudy"), (48, "Cloudy"),        # fog
    (51, "Rainy"), (57, "Rainy"),          # drizzle
    (61, "Rainy"), (65, "Rainy"),          # rain
    (80, "Rainy"), (82, "Rainy"),          # showers
    (95, "Rainy"), (99, "Rainy"),          # thunderstorm
    (71, None), (75, None), (86, None),    # snow excluded
    (999, None), (-1, None), (np.nan, None), (None, None),  # unknown / missing
])
def test_classification(code, expected):
    assert classify_weather_code(code) == expected


def test_describe_and_series_report():
    assert describe_code(71) == "Snow" and describe_code(999) == "Unknown"
    states, report = classify_series(pd.Series([0, 3, 61, 71, 999]))
    assert list(states.dropna()) == ["Sunny", "Cloudy", "Rainy"]
    assert report["excluded_days"] == 2 and report["classified_days"] == 3
