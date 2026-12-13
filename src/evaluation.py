"""Chronological evaluation of the baseline, Markov chain and HMM.

Tasks
-----
* Next-day forecast : same-as-today baseline, majority-class reference, Markov chain,
                      HMM (posterior @ A).  Today's data -> tomorrow's state.
* State inference   : HMM Viterbi (uses the whole segment, offline) and HMM filtering
                      (uses only observations up to day t). Compared with that day's label.
The two tasks are different and are reported separately.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.config import (HMM_SMOOTHING, MARKOV_SMOOTHING, RESULTS_DIR, STATES, TRAIN_RATIO)
from src.hmm.hmm_model import HiddenMarkovModel
from src.hmm.observations import MISSING, ObservationDiscretizer
from src.markov.transition_matrix import MarkovChain
from src.preprocessing import calendar_state_sequence, chronological_split


def compute_metrics(y_true, y_pred, labels=STATES):
    """Accuracy + macro/per-class precision, recall, F1 and confusion matrix.

    Macro averages use only classes that occur in y_true (support > 0); classes absent from
    the test set are reported with support 0 and excluded from the macro average.
    """
    y_true, y_pred = list(y_true), list(y_pred)
    if len(y_true) == 0:
        raise ValueError("No samples to evaluate")
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    present = support > 0
    per_class = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": support}, index=labels)
    return {
        "n": len(y_true),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "precision_macro": float(p[present].mean()),
        "recall_macro": float(r[present].mean()),
        "f1_macro": float(f[present].mean()),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "classes_missing_in_test": [l for l, ok in zip(labels, present) if not ok],
    }


def next_day_pairs(df):
    """(today_state, tomorrow_state, today_date) for consecutive valid days only."""
    seq = calendar_state_sequence(df)
    start = df["date"].min()
    pairs = []
    for i in range(len(seq) - 1):
        if seq[i] is not None and seq[i + 1] is not None:
            pairs.append((seq[i], seq[i + 1], start + pd.Timedelta(days=i)))
    return pairs


def build_segments(df, discretizer):
    """Split df into runs of consecutive calendar days -> list of dicts (dates, states, obs)."""
    df = df.sort_values("date").reset_index(drop=True)
    gaps = df["date"].diff().dt.days.fillna(1) != 1
    segments = []
    for _, part in df.groupby(gaps.cumsum()):
        states = part["weather_state"].map(
            lambda s: STATES.index(s) if isinstance(s, str) else -1).to_numpy(dtype=int)
        obs = discretizer.transform(part["humidity_mean"].to_numpy(dtype=float),
                                    part["pressure_mean"].to_numpy(dtype=float))
        segments.append({"dates": part["date"].to_numpy(), "states": states, "obs": obs})
    return segments


def evaluate_models(df, train_ratio=TRAIN_RATIO, hmm_smoothing=HMM_SMOOTHING,
                    markov_smoothing=MARKOV_SMOOTHING):
    """Fit on the earlier part, evaluate on the later part. Returns a results dict."""
    train, test = chronological_split(df, train_ratio)
    if len(test) < 3:
        raise ValueError("Test set too small")

    # ---- Markov chain (training transitions only)
    chain = MarkovChain(smoothing=markov_smoothing).fit(calendar_state_sequence(train))
    pairs = next_day_pairs(test)
    if not pairs:
        raise ValueError("No consecutive valid days in the test set")
    actual = [t for _, t, _ in pairs]
    majority = train["weather_state"].value_counts().idxmax()
    predictions = {
        "Same-as-today baseline": [s for s, _, _ in pairs],
        "Majority-class reference": [majority] * len(pairs),
        "Markov Chain": [STATES[int(np.argmax(chain.P[chain.state_index(s)]))] for s, _, _ in pairs],
    }

    # ---- HMM (thresholds + parameters from training only)
    disc = ObservationDiscretizer().fit(train["humidity_mean"], train["pressure_mean"])
    train_segments = [(s["states"], s["obs"]) for s in build_segments(train, disc)]
    hmm = HiddenMarkovModel(smoothing=hmm_smoothing).fit(train_segments)

    nd_true, nd_pred, vit_true, vit_pred, filt_true, filt_pred = [], [], [], [], [], []
    for seg in build_segments(test, disc):
        states, obs = seg["states"], seg["obs"]
        path, _ = hmm.decode(obs)
        alpha = hmm.filtered_posteriors(obs)
        for t in range(len(states)):
            if states[t] >= 0:
                vit_true.append(STATES[states[t]]); vit_pred.append(STATES[path[t]])
                filt_true.append(STATES[states[t]]); filt_pred.append(STATES[int(np.argmax(alpha[t]))])
            if t + 1 < len(states) and states[t] >= 0 and states[t + 1] >= 0:   # same pairs as baseline/Markov
                nd_true.append(STATES[states[t + 1]])
                nd_pred.append(STATES[int(np.argmax(alpha[t] @ hmm.A))])
    if nd_true != actual:   # safety check: all next-day models must be scored on identical test days
        raise RuntimeError("HMM next-day samples differ from the baseline/Markov test pairs")
    predictions["HMM (next-day)"] = nd_pred

    metrics = {name: compute_metrics(actual, pred) for name, pred in predictions.items()}
    metrics["HMM state inference (Viterbi)"] = compute_metrics(vit_true, vit_pred)
    metrics["HMM state inference (filtering)"] = compute_metrics(filt_true, filt_pred)

    table = pd.DataFrame([{"Model": name, "Task": ("State inference" if "inference" in name else "Next-day forecast"),
                           "Accuracy": m["accuracy"], "Precision (macro)": m["precision_macro"],
                           "Recall (macro)": m["recall_macro"], "F1 (macro)": m["f1_macro"], "Samples": m["n"]}
                          for name, m in metrics.items()])
    return {
        "train_period": (str(train["date"].min().date()), str(train["date"].max().date())),
        "test_period": (str(test["date"].min().date()), str(test["date"].max().date())),
        "train_days": len(train), "test_days": len(test),
        "majority_state": majority,
        "humidity_thresholds": disc.humidity_thresholds, "pressure_thresholds": disc.pressure_thresholds,
        "markov": chain, "hmm": hmm, "discretizer": disc,
        "next_day_actual": actual, "next_day_predictions": predictions,
        "next_day_dates": [str(d.date()) for _, _, d in pairs],
        "train_df": train, "test_df": test,
        "metrics": metrics, "table": table,
    }


def save_results(results, directory=RESULTS_DIR):
    """Write the comparison table, confusion matrices and summary JSON to outputs/results."""
    directory.mkdir(parents=True, exist_ok=True)
    results["table"].to_csv(directory / "model_comparison.csv", index=False)
    summary = {k: results[k] for k in ("train_period", "test_period", "train_days", "test_days",
                                       "majority_state", "humidity_thresholds", "pressure_thresholds")}
    summary["markov_transition_matrix"] = results["markov"].P.tolist()
    summary["markov_counts"] = results["markov"].counts.tolist()
    summary["hmm"] = {"pi": results["hmm"].pi.tolist(), "A": results["hmm"].A.tolist(),
                      "B": results["hmm"].B.tolist()}
    summary["confusion_matrices"] = {n: m["confusion_matrix"].tolist() for n, m in results["metrics"].items()}
    summary["per_class"] = {n: m["per_class"].round(4).to_dict() for n, m in results["metrics"].items()}
    with open(directory / "evaluation_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
