"""Separate Markov chains for Monsoon (Jun-Sep) and Winter (Dec-Feb).

A transition is counted only if BOTH days are consecutive calendar days inside the
same seasonal subset. Days outside the season are set to None, so e.g. Sep 30 -> Oct 1
is never counted for Monsoon, but Dec 31 -> Jan 1 is counted for Winter.
"""
import numpy as np
import pandas as pd

from src.config import SEASONS, STATES
from src.markov.transition_matrix import MarkovChain


def seasonal_sequence(df, season):
    """Calendar-day sequence where days outside `season` are None."""
    months = SEASONS[season]
    series = df.set_index("date")["weather_state"]
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
    return [None if (pd.isna(v) or d.month not in months) else v for d, v in full.items()]


def analyse_season(df, season, smoothing=0.0):
    seq = seasonal_sequence(df, season)
    chain = MarkovChain(smoothing=smoothing).fit(seq)
    days = pd.Series([s for s in seq if s is not None]).value_counts().reindex(STATES, fill_value=0)
    total = int(days.sum())
    return {"season": season, "months": SEASONS[season], "chain": chain, "counts": chain.counts,
            "P": chain.P, "n_days": total, "n_transitions": int(chain.counts.sum()),
            "distribution": (days / total).to_numpy() if total else np.full(len(STATES), np.nan),
            "empty_states": chain.empty_states}


def compare_seasons(df, smoothing=0.0):
    monsoon, winter = analyse_season(df, "Monsoon", smoothing), analyse_season(df, "Winter", smoothing)
    diff = pd.DataFrame(monsoon["P"] - winter["P"], index=STATES, columns=STATES)
    return {"Monsoon": monsoon, "Winter": winter, "difference": diff,
            "summary": build_summary(monsoon, winter)}


def build_summary(monsoon, winter):
    """Plain-language comparison generated from the computed numbers."""
    lines = []
    for res in (monsoon, winter):
        d = dict(zip(STATES, res["distribution"]))
        lines.append(f"{res['season']}: {res['n_days']} days, {res['n_transitions']} transitions; "
                     + ", ".join(f"{s} {d[s]:.1%}" for s in STATES) + ".")
    for i, s in enumerate(STATES):
        m, w = monsoon["P"][i, i], winter["P"][i, i]
        lines.append(f"Persistence of {s}: Monsoon {m:.1%} vs Winter {w:.1%}.")
    diff = monsoon["P"] - winter["P"]
    i, j = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
    lines.append(f"Largest difference: P({STATES[i]}->{STATES[j]}) is {monsoon['P'][i, j]:.1%} in Monsoon "
                 f"and {winter['P'][i, j]:.1%} in Winter.")
    lines.append("Limitation: only a few seasons of data are available, so each season's matrix rests on "
                 "a limited number of transitions; rare transitions are poorly estimated.")
    return lines
