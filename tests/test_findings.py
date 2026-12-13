from src.evaluation import evaluate_models
from src.findings import findings, mcnemar_exact
from src.seasonal_analysis import compare_seasons
from src.weather_states import classify_series
from tests.helpers import make_synthetic_weather


def test_mcnemar_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(5, 5) - 1.0) < 1e-12
    assert abs(mcnemar_exact(0, 5) - 2 / 32) < 1e-12      # 2 * C(5,0)/2^5
    assert abs(mcnemar_exact(1, 9) - 2 * (1 + 10) / 1024) < 1e-12


def test_all_next_day_models_use_identical_test_days():
    df = make_synthetic_weather(900, seed=11)
    df["weather_state"], _ = classify_series(df["weather_code"])
    res = evaluate_models(df)
    n = len(res["next_day_actual"])
    assert all(len(p) == n for p in res["next_day_predictions"].values())
    assert len({res["metrics"][m]["n"] for m in ("Same-as-today baseline", "Markov Chain", "HMM (next-day)")}) == 1
    assert len(res["next_day_dates"]) == n


def test_findings_only_state_computed_numbers():
    df = make_synthetic_weather(900, seed=11)
    df["weather_state"], _ = classify_series(df["weather_code"])
    res = evaluate_models(df)
    text = findings(res, compare_seasons(df))
    base_acc = f"{res['metrics']['Same-as-today baseline']['accuracy']:.1%}"
    assert base_acc in text["discussion"][0] and "McNemar" in text["discussion"][0]
    assert len(text["discussion"]) >= 6 and len(text["conclusion"]) == 3
    assert "not official forecasts" in text["conclusion"][-1]


def test_results_summary_markdown(tmp_path, monkeypatch):
    from src import results_summary
    monkeypatch.setattr(results_summary, "RESULTS_DIR", tmp_path)
    df = make_synthetic_weather(900, seed=11)
    df["weather_state"], _ = classify_series(df["weather_code"])
    out = results_summary.build(df, path=tmp_path / "R.md")
    text = out.read_text()
    for heading in ("Weather-state distribution", "Markov transition matrix", "Steady-state", "Monsoon matrix", "Winter matrix", "Key findings"):
        assert heading in text
    assert (tmp_path / "key_findings.json").exists()
