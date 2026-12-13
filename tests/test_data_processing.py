import numpy as np
import pandas as pd
import pytest
import requests
from src import data_collection as dc
from src.preprocessing import (calendar_state_sequence, chronological_split, clean_weather_data)


def fake_payload(n_days=2, drop_humidity_hours=0):
    days = pd.date_range("2024-01-01", periods=n_days)
    hours = pd.date_range("2024-01-01", periods=24 * n_days, freq="h")
    hum = [50.0] * len(hours)
    for i in range(drop_humidity_hours):
        hum[i] = None
    return {"daily": {"time": [d.strftime("%Y-%m-%d") for d in days], "weather_code": [0, 61][:n_days],
                      "temperature_2m_mean": [10.0] * n_days, "temperature_2m_max": [15.0] * n_days,
                      "temperature_2m_min": [5.0] * n_days, "precipitation_sum": [0.0, 3.0][:n_days],
                      "wind_speed_10m_max": [8.0] * n_days},
            "hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
                       "relative_humidity_2m": hum, "surface_pressure": [950.0] * len(hours)}}


def test_parse_aggregates_hourly_and_preserves_missing():
    df = dc.parse_open_meteo_response(fake_payload(drop_humidity_hours=24))
    assert list(df.columns) == dc.RAW_COLUMNS and len(df) == 2
    assert np.isnan(df.loc[0, "humidity_mean"]) and df.loc[0, "humidity_hours"] == 0
    assert df.loc[1, "humidity_mean"] == 50.0 and df.loc[1, "pressure_hours"] == 24


def test_invalid_payloads_rejected():
    with pytest.raises(dc.DataCollectionError):
        dc.parse_open_meteo_response({"daily": {}})
    bad = fake_payload(); del bad["hourly"]["surface_pressure"]
    with pytest.raises(dc.DataCollectionError):
        dc.parse_open_meteo_response(bad)


def test_connection_failure_gives_clear_error(monkeypatch):
    def boom(*a, **k): raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(dc.time, "sleep", lambda s: None)
    with pytest.raises(dc.DataCollectionError, match="import --csv"):
        dc.fetch_open_meteo("2024-01-01", "2024-01-02", retries=2)


def test_import_csv_validates_columns(tmp_path):
    good = tmp_path / "g.csv"; pd.DataFrame({"date": ["2024-01-01"], "weather_code": [0],
                                              "humidity_mean": [50], "pressure_mean": [950]}).to_csv(good, index=False)
    df = dc.import_csv(good)
    assert list(df.columns) == dc.RAW_COLUMNS and df["temp_mean"].isna().all()   # absent -> NaN, not invented
    bad = tmp_path / "b.csv"; pd.DataFrame({"date": ["2024-01-01"]}).to_csv(bad, index=False)
    with pytest.raises(dc.DataCollectionError):
        dc.import_csv(bad)
    with pytest.raises(dc.DataCollectionError):
        dc.import_csv(tmp_path / "missing.csv")


def test_cleaning_dedup_sort_missing_and_ranges():
    raw = pd.DataFrame({"date": ["2024-01-03", "2024-01-01", "2024-01-01", "bad", "2024-01-05"],
                        "weather_code": [61, 0, 0, 3, 999],
                        "humidity_mean": [50, 40, 40, 30, 150], "pressure_mean": [950, np.nan, np.nan, 950, 950]})
    df, rep = clean_weather_data(raw)
    assert rep["duplicate_dates_dropped"] == 1 and rep["invalid_dates_dropped"] == 1
    assert list(df["date"].dt.day) == [1, 3, 5]
    assert rep["out_of_range_humidity"] == 1 and np.isnan(df.loc[2, "humidity_mean"])
    assert pd.isna(df.loc[2, "weather_state"]) and rep["missing_calendar_days"] == 2
    assert list(df["weather_state"].iloc[:2]) == ["Sunny", "Rainy"]


def test_calendar_sequence_inserts_gaps_and_split_is_chronological():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-03"]), "weather_state": ["Sunny", "Rainy"]})
    assert calendar_state_sequence(df) == ["Sunny", None, "Rainy"]
    d = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=10)})
    tr, te = chronological_split(d.iloc[::-1], 0.8)
    assert len(tr) == 8 and len(te) == 2 and tr["date"].max() < te["date"].min()
