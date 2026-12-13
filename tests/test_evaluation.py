import numpy as np
import pytest
from src.evaluation import compute_metrics, evaluate_models, next_day_pairs
from src.markov.transition_matrix import MarkovChain
from src.preprocessing import calendar_state_sequence
from tests.helpers import make_synthetic_weather
from src.weather_states import classify_series

S, C, R = "Sunny", "Cloudy", "Rainy"


def test_metrics_manual_example():
    m = compute_metrics([S, S, C, R], [S, C, C, R])
    assert m["accuracy"] == 0.75
    assert np.isclose(m["precision_macro"], (1 + 0.5 + 1) / 3)
    assert np.isclose(m["recall_macro"], (0.5 + 1 + 1) / 3)
    assert (m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]).all()


def test_class_missing_from_test_is_excluded_from_macro():
    m = compute_metrics([S, S, C], [S, S, C])
    assert m["classes_missing_in_test"] == [R] and m["f1_macro"] == 1.0
    assert m["per_class"].loc[R, "support"] == 0


def test_baseline_on_known_sequence():
    import pandas as pd
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5),
                       "weather_state": [S, S, C, C, R]})
    pairs = next_day_pairs(df)
    base_pred = [a for a, _, _ in pairs]
    assert base_pred == [S, S, C, C] and [b for _, b, _ in pairs] == [S, C, C, R]
    assert compute_metrics([b for _, b, _ in pairs], base_pred)["accuracy"] == 0.5


def test_pipeline_smoke_on_synthetic_data():
    df = make_synthetic_weather(1000, seed=3)
    df["weather_state"], _ = classify_series(df["weather_code"])
    res = evaluate_models(df)
    assert res["train_days"] == 800 and res["train_period"][1] < res["test_period"][0]   # chronological, no overlap
    table = res["table"].set_index("Model")
    assert {"Same-as-today baseline", "Markov Chain", "HMM (next-day)",
            "HMM state inference (Viterbi)"} <= set(table.index)
    assert ((table[["Accuracy", "F1 (macro)"]] >= 0) & (table[["Accuracy", "F1 (macro)"]] <= 1)).all().all()
    # planted structure: humidity/pressure carry real signal, so inference beats random (1/3)
    assert table.loc["HMM state inference (Viterbi)", "Accuracy"] > 0.6
    # thresholds were learned from training data only
    train_h = df.iloc[:800]["humidity_mean"]
    assert res["humidity_thresholds"] == pytest.approx(list(np.quantile(train_h, [1 / 3, 2 / 3])))
