from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.hmm.hmm_model import HiddenMarkovModel
from src.hmm.observations import MISSING, ObservationDiscretizer
from src.weather_prediction import (
    future_prediction_dates,
    hmm_forecast,
    hmm_observation_sequence,
    islamabad_now,
    latest_classified_observation,
    markov_forecast,
)
from src.weather_service import CurrentWeather


def trained_hmm():
    humidity = [20, 35, 45, 55, 70, 85]
    pressure = [930, 940, 950, 960, 970, 980]
    states = np.array([0, 0, 1, 1, 2, 2])
    discretizer = ObservationDiscretizer().fit(humidity, pressure)
    observations = discretizer.transform(humidity, pressure)
    hmm = HiddenMarkovModel().fit([(states, observations)])
    return discretizer, hmm


def historical_frame():
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-12-09", periods=3, freq="D"),
            "humidity_mean": [40.0, 50.0, 60.0],
            "pressure_mean": [945.0, 955.0, 965.0],
            "weather_state": ["Sunny", "Cloudy", "Rainy"],
        }
    )


def test_islamabad_now_converts_aware_datetimes_and_assumes_local_for_naive():
    utc = datetime(2026, 12, 13, 19, 1, tzinfo=timezone.utc)
    assert islamabad_now(utc).date() == date(2026, 12, 14)
    assert islamabad_now(datetime(2026, 12, 13, 8, 0)).date() == date(2026, 12, 13)


def test_future_prediction_dates_begin_tomorrow_and_support_seven_days():
    dates = future_prediction_dates(7, today=date(2026, 12, 13))

    assert dates == [date(2026, 12, day) for day in range(14, 21)]
    assert future_prediction_dates(1)[0] == islamabad_now().date() + timedelta(days=1)


@pytest.mark.parametrize("horizon", [0, 8, True, 1.5])
def test_future_prediction_dates_reject_invalid_horizons(horizon):
    with pytest.raises(ValueError):
        future_prediction_dates(horizon, today=date(2026, 12, 13))


def test_markov_forecast_starts_from_live_weather_state():
    transition = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]])

    predictions = markov_forecast(transition, "Cloudy", 3)

    np.testing.assert_allclose(predictions[0], transition[1])
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0)


def test_hmm_forecast_uses_latest_forward_posterior_not_likelihood():
    _, hmm = trained_hmm()
    observations = np.array([1, 4, 7])
    posterior = hmm.filtered_posteriors(observations)[-1]

    actual_posterior, predictions = hmm_forecast(hmm, observations, 4)

    np.testing.assert_allclose(actual_posterior, posterior)
    np.testing.assert_allclose(predictions[0], posterior @ hmm.A)
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "missing_field",
    ["humidity_percent", "pressure_hpa"],
)
def test_hmm_uses_latest_complete_historical_pair_if_live_pair_is_incomplete(missing_field):
    discretizer, _ = trained_hmm()
    live_values = {
        "temperature_c": 10.0,
        "humidity_percent": 65.0,
        "pressure_hpa": 958.0,
        "wind_speed_kmh": 3.0,
        "weather_code": 2,
        "observed_at": datetime(2026, 12, 13, 12),
    }
    live_values[missing_field] = None
    live = CurrentWeather(**live_values)

    symbols, observation_date, used_live = hmm_observation_sequence(
        historical_frame(), discretizer, live_weather=live, today=date(2026, 12, 13)
    )

    assert not used_live
    assert observation_date == date(2026, 12, 11)
    assert symbols[-1] != MISSING


def test_hmm_observation_sequence_includes_live_pair_and_avoids_same_day_duplication():
    discretizer, _ = trained_hmm()
    history = historical_frame()
    history.loc[2, "date"] = pd.Timestamp("2026-12-13")
    live = CurrentWeather(
        temperature_c=12.0,
        humidity_percent=72.0,
        pressure_hpa=955.0,
        wind_speed_kmh=5.0,
        weather_code=3,
        observed_at=datetime(2026, 12, 13, 14),
    )

    symbols, observation_date, used_live = hmm_observation_sequence(
        history, discretizer, live_weather=live, today=date(2026, 12, 13)
    )

    assert used_live
    assert observation_date == date(2026, 12, 13)
    assert len(symbols) == 3
    assert symbols[-1] == discretizer.transform_one(72.0, 955.0)


def test_hmm_reports_missing_observations_and_empty_historical_data():
    discretizer, _ = trained_hmm()
    empty = pd.DataFrame(columns=["date", "humidity_mean", "pressure_mean"])

    assert latest_classified_observation(empty) is None
    with pytest.raises(ValueError, match="No historical or live humidity/pressure pair"):
        hmm_observation_sequence(empty, discretizer, today=date(2026, 12, 13))


def test_hmm_observation_sequence_rejects_history_without_complete_pair():
    discretizer, _ = trained_hmm()
    frame = historical_frame()
    frame["humidity_mean"] = np.nan

    with pytest.raises(ValueError, match="No complete humidity and pressure pair"):
        hmm_observation_sequence(frame, discretizer, today=date(2026, 12, 13))


def test_hmm_forecast_rejects_only_missing_symbols():
    _, hmm = trained_hmm()

    with pytest.raises(ValueError, match="At least one complete"):
        hmm_forecast(hmm, [MISSING, MISSING], 2)
