"""Smoke-run every dashboard page with Streamlit's AppTest on TEST-ONLY synthetic data."""
import os
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from pathlib import Path
from tests.helpers import make_synthetic_weather
from src.weather_states import classify_series

ROOT = Path(__file__).resolve().parent.parent
PAGES = [str(ROOT / "dashboard/app.py")] + sorted(str(p) for p in (ROOT / "dashboard/pages").glob("*.py"))


@pytest.fixture(scope="module", autouse=True)
def synthetic_data(tmp_path_factory):
    df = make_synthetic_weather(1000, seed=5)
    df["weather_state"], _ = classify_series(df["weather_code"])
    df["temp_mean"], df["precipitation"] = 15.0, 1.0
    path = tmp_path_factory.mktemp("d") / "cleaned.csv"
    df.to_csv(path, index=False)
    os.environ["WEATHER_PROCESSED_PATH"] = str(path)
    yield
    os.environ.pop("WEATHER_PROCESSED_PATH", None)


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page):
    at = AppTest.from_file(page, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    # must have really rendered (not just hit the "no data" guard)
    assert not any("No processed dataset" in w.value for w in at.warning)
    assert len(at.markdown) + len(at.dataframe) + len(at.metric) > 0


def test_missing_data_shows_setup_help(monkeypatch, tmp_path):
    monkeypatch.setenv("WEATHER_PROCESSED_PATH", str(tmp_path / "nope.csv"))
    at = AppTest.from_file(str(ROOT / "dashboard/pages/2_Markov_Chain.py"), default_timeout=60).run()
    assert not at.exception and any("No processed dataset" in w.value for w in at.warning)
