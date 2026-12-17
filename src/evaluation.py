"""Chronological evaluation of the Markov chain against a persistence baseline."""
import json

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, STATES, TRAIN_RATIO
from src.hmm.hmm_model import HiddenMarkovModel
from src.hmm.observations import ObservationDiscretizer
from src.markov.transition_matrix import MarkovChain
from src.preprocessing import calendar_state_sequence, chronological_split


def build_segments(df, discretizer):
    """Split weather records into consecutive-day HMM training sequences."""
    df = df.sort_values("date").reset_index(drop=True)
    gaps = df["date"].diff().dt.days.fillna(1) != 1
    segments = []
    for _, part in df.groupby(gaps.cumsum()):
        states = part["weather_state"].map(
            lambda state: STATES.index(state) if isinstance(state, str) else -1
        ).to_numpy(dtype=int)
        observations = discretizer.transform(
            part["humidity_mean"].to_numpy(dtype=float),
            part["pressure_mean"].to_numpy(dtype=float),
        )
        segments.append({"dates": part["date"].to_numpy(), "states": states, "obs": observations})
    return segments


def _next_day_pairs(df):
    """Return consecutive classified-day state pairs in chronological order."""
    frame = df.sort_values("date").reset_index(drop=True)
    pairs = []
    for index in range(len(frame) - 1):
        if (frame.loc[index + 1, "date"] - frame.loc[index, "date"]).days != 1:
            continue
        today, tomorrow = frame.loc[index:index + 1, "weather_state"]
        if isinstance(today, str) and isinstance(tomorrow, str):
            pairs.append((today, tomorrow))
    return pairs


def evaluate_models(df, train_ratio=TRAIN_RATIO):
    """Fit on the earlier period and compare Markov accuracy with same-as-today."""
    train, test = chronological_split(df, train_ratio)
    if len(test) < 3:
        raise ValueError("Test set too small")

    chain = MarkovChain().fit(calendar_state_sequence(train))
    pairs = _next_day_pairs(test)
    if not pairs:
        raise ValueError("No consecutive valid days in the test set")

    actual = [tomorrow for _, tomorrow in pairs]
    predictions = {
        "Same-as-today baseline": [today for today, _ in pairs],
        "Markov Chain": [
            STATES[int(np.argmax(chain.P[chain.state_index(today)]))]
            for today, _ in pairs
        ],
    }
    metrics = {
        name: {
            "accuracy": float(np.mean(np.asarray(actual) == np.asarray(predicted))),
            "n": len(actual),
        }
        for name, predicted in predictions.items()
    }
    table = pd.DataFrame([
        {"Model": name, "Accuracy": result["accuracy"], "Samples": result["n"]}
        for name, result in metrics.items()
    ])

    discretizer = ObservationDiscretizer().fit(
        train["humidity_mean"], train["pressure_mean"]
    )
    train_segments = [
        (segment["states"], segment["obs"])
        for segment in build_segments(train, discretizer)
    ]
    hmm = HiddenMarkovModel().fit(train_segments)

    return {
        "train_period": (str(train["date"].min().date()), str(train["date"].max().date())),
        "test_period": (str(test["date"].min().date()), str(test["date"].max().date())),
        "train_days": len(train),
        "test_days": len(test),
        "markov": chain,
        "hmm": hmm,
        "discretizer": discretizer,
        "humidity_thresholds": discretizer.humidity_thresholds,
        "pressure_thresholds": discretizer.pressure_thresholds,
        "next_day_actual": actual,
        "next_day_predictions": predictions,
        "train_df": train,
        "test_df": test,
        "metrics": metrics,
        "table": table,
    }


def save_results(results, directory=RESULTS_DIR):
    """Write the two-model accuracy comparison and required fitted matrices."""
    directory.mkdir(parents=True, exist_ok=True)
    results["table"].to_csv(directory / "model_comparison.csv", index=False)
    summary = {
        "train_period": results["train_period"],
        "test_period": results["test_period"],
        "train_days": results["train_days"],
        "test_days": results["test_days"],
        "accuracy": {
            name: result["accuracy"]
            for name, result in results["metrics"].items()
        },
        "markov_transition_matrix": results["markov"].P.tolist(),
        "markov_counts": results["markov"].counts.tolist(),
        "hmm": {
            "pi": results["hmm"].pi.tolist(),
            "A": results["hmm"].A.tolist(),
            "B": results["hmm"].B.tolist(),
        },
    }
    with (directory / "evaluation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
