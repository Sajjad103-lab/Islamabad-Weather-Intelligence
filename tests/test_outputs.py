"""Figure and LaTeX-asset generation, run on TEST-ONLY synthetic data in a temp folder."""
import numpy as np
from src.evaluation import evaluate_models
from src.figures import generate_all
from src.report_assets import build, matrix_table
from src.weather_states import classify_series
from tests.helpers import make_synthetic_weather


def synthetic_df():
    df = make_synthetic_weather(1000, seed=7)
    df["weather_state"], _ = classify_series(df["weather_code"])
    return df


def test_figures_are_created(tmp_path):
    paths = generate_all(synthetic_df(), tmp_path)
    names = {p.name for p in paths}
    assert {"markov_state_diagram.png", "accuracy_comparison.png", "hmm_emission.png",
            "seasonal_monsoon_matrix.png", "seasonal_winter_matrix.png",
            "forward_posterior.png", "viterbi_decoding.png"} <= names
    assert all(p.stat().st_size > 1000 for p in paths)


def test_latex_assets_use_real_numbers(tmp_path):
    df = synthetic_df()
    res = evaluate_models(df)
    build(df, tmp_path, results=res, preprocessing_report=None)
    comparison = (tmp_path / "comparison.tex").read_text()
    assert f"{res['table'].iloc[0]['Accuracy']:.3f}" in comparison
    assert "\\NDays" in (tmp_path / "macros.tex").read_text()
    assert f"{{{len(df)}}}" in (tmp_path / "macros.tex").read_text()
    assert not (tmp_path / "markov_counts.tex").exists()


def test_matrix_table_formatting():
    tex = matrix_table(np.array([[0.5, 0.5, 0], [0, 1, 0], [0.25, 0.25, 0.5]]), "cap", "tab:x")
    assert "50.0\\%" in tex and "\\label{tab:x}" in tex and tex.count("\\\\") >= 4
