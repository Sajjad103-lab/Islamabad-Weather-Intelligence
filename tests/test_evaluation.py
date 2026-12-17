import numpy as np
import pytest

from src.evaluation import evaluate_models
from src.weather_states import classify_series
from tests.helpers import make_synthetic_weather


def test_chronological_markov_comparison_uses_same_test_days():
    df = make_synthetic_weather(1000, seed=3)
    df["weather_state"], _ = classify_series(df["weather_code"])

    results = evaluate_models(df)

    assert results["train_days"] == 800
    assert results["train_period"][1] < results["test_period"][0]
    assert list(results["table"]["Model"]) == ["Same-as-today baseline", "Markov Chain"]
    assert len(results["next_day_predictions"]["Same-as-today baseline"]) == len(
        results["next_day_actual"]
    )
    assert len(results["next_day_predictions"]["Markov Chain"]) == len(
        results["next_day_actual"]
    )
    for metric in results["metrics"].values():
        assert 0 <= metric["accuracy"] <= 1
        assert metric["n"] == len(results["next_day_actual"])

    training_humidity = df.iloc[:800]["humidity_mean"]
    assert results["discretizer"].humidity_thresholds == pytest.approx(
        list(np.quantile(training_humidity, [1 / 3, 2 / 3]))
    )
