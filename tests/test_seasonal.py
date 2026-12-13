import numpy as np
import pandas as pd
from src.seasonal_analysis import analyse_season, compare_seasons, seasonal_sequence

S, C, R = "Sunny", "Cloudy", "Rainy"


def frame(start, states):
    return pd.DataFrame({"date": pd.date_range(start, periods=len(states)), "weather_state": states})


def test_transition_across_season_boundary_not_counted():
    # Sep 29, Sep 30 (Monsoon), Oct 1, Oct 2 (not Monsoon)
    df = frame("2024-09-29", [S, C, R, R])
    res = analyse_season(df, "Monsoon")
    assert res["n_transitions"] == 1 and res["counts"][0, 1] == 1     # only Sep29 -> Sep30
    assert res["n_days"] == 2


def test_winter_counts_across_new_year_but_not_outside():
    df = frame("2023-11-30", [S, C, R, R, C])   # Nov30, Dec1, Dec2, Dec3, Dec4 ... all Dec after first
    res = analyse_season(df, "Winter")
    assert res["n_transitions"] == 3             # Nov30->Dec1 excluded
    df2 = frame("2023-12-31", [S, C])            # Dec 31 -> Jan 1 is inside Winter
    assert analyse_season(df2, "Winter")["n_transitions"] == 1


def test_seasonal_matrices_and_comparison():
    summer = frame("2024-07-01", [R, R, R, C, R])                       # monsoon
    winter = frame("2024-12-01", [S, S, S, C, S])
    df = pd.concat([summer, winter], ignore_index=True)
    comp = compare_seasons(df)
    assert np.allclose(comp["Monsoon"]["P"].sum(axis=1), 1) and np.allclose(comp["Winter"]["P"].sum(axis=1), 1)
    assert np.isclose(comp["Monsoon"]["distribution"].sum(), 1)
    assert comp["Monsoon"]["P"][2, 2] > comp["Winter"]["P"][2, 2]       # rain persists more in monsoon sample
    assert len(comp["summary"]) >= 5 and comp["difference"].shape == (3, 3)
    assert seasonal_sequence(df, "Winter").count(None) > 0
