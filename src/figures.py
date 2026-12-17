"""Generate the small set of figures used to explain the required models and results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import FIGURES_DIR, STATES
from src.evaluation import build_segments, evaluate_models
from src.hmm.observations import observation_names
from src.markov.prediction import initial_distribution, predict_n_days
from src.markov.steady_state import steady_state_distribution
from src.seasonal_analysis import compare_seasons
from src.visualization import plot_matrix_heatmap, plot_state_diagram


def _save(figure, directory, name):
    path = directory / name
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return path


def generate_all(df, directory=FIGURES_DIR, results=None):
    """Create the Markov, HMM, seasonal, prediction and evaluation figures."""
    directory.mkdir(parents=True, exist_ok=True)
    res = results or evaluate_models(df)
    chain = res["markov"]
    saved = [
        _save(plot_matrix_heatmap(chain.P, "Markov transition probabilities (train)", percent=True),
              directory, "markov_probabilities.png"),
        _save(plot_state_diagram(chain.P, "Markov state transitions (train)"),
              directory, "markov_state_diagram.png"),
    ]

    steady, converged, _ = steady_state_distribution(chain.P)
    if not converged:
        steady, converged, _ = steady_state_distribution(chain.P, lazy=True)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(STATES, steady * 100, color=["#f5b335", "#8da2b8", "#3d8bfd"])
    ax.set_ylabel("Probability (%)")
    ax.set_title("Markov steady-state distribution")
    saved.append(_save(fig, directory, "steady_state.png"))

    hmm = res["hmm"]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    names = [name.replace(" humidity + ", "\n").replace(" pressure", "") for name in observation_names()]
    sns.heatmap(hmm.B, annot=True, fmt=".2f", cmap="Blues", cbar=False,
                yticklabels=STATES, xticklabels=names, ax=ax)
    ax.set_title("HMM emission probabilities B")
    saved.append(_save(fig, directory, "hmm_emission.png"))
    saved.append(_save(plot_matrix_heatmap(hmm.A, "HMM transition probabilities A", percent=True),
                       directory, "hmm_transition.png"))

    seasonal = compare_seasons(df)
    for season in ("Monsoon", "Winter"):
        saved.append(_save(
            plot_matrix_heatmap(seasonal[season]["P"], f"{season} transition probabilities", percent=True),
            directory, f"seasonal_{season.lower()}_matrix.png",
        ))

    table = res["table"]
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.bar(table["Model"], table["Accuracy"], color=["#8da2b8", "#3d8bfd"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Next-day accuracy on the chronological test set")
    ax.tick_params(axis="x", rotation=10)
    for bar, value in zip(bars, table["Accuracy"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.1%}", ha="center")
    saved.append(_save(fig, directory, "accuracy_comparison.png"))

    if df[["humidity_mean", "pressure_mean"]].notna().any().any():
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(df["date"], df["humidity_mean"], lw=0.6, label="Humidity (%)")
        ax.set_ylabel("Humidity (%)")
        pressure_ax = ax.twinx()
        pressure_ax.plot(df["date"], df["pressure_mean"], lw=0.6, color="tab:red", label="Pressure (hPa)")
        pressure_ax.set_ylabel("Pressure (hPa)")
        ax.set_title("Observed humidity and pressure")
        saved.append(_save(fig, directory, "humidity_pressure.png"))

    if {"temp_mean", "temp_max", "temp_min"}.issubset(df.columns):
        temperature = df[["temp_mean", "temp_max", "temp_min"]].notna().any().any()
        if temperature:
            fig, ax = plt.subplots(figsize=(9, 3))
            for column, label in (("temp_max", "Maximum"), ("temp_mean", "Mean"), ("temp_min", "Minimum")):
                if df[column].notna().any():
                    ax.plot(df["date"], df[column], lw=0.5, label=label)
            ax.set_ylabel("Temperature (°C)")
            ax.set_title("Historical daily temperature")
            ax.legend()
            saved.append(_save(fig, directory, "historical_temperature.png"))

    valid_states = df["weather_state"].dropna().value_counts().reindex(STATES, fill_value=0)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(STATES, valid_states.values, color=["#f5b335", "#8da2b8", "#3d8bfd"])
    ax.set_ylabel("Days")
    ax.set_title("Historical weather-state distribution")
    saved.append(_save(fig, directory, "state_distribution.png"))

    valid = df.dropna(subset=["weather_state"])
    latest = valid.iloc[-1]
    distributions = predict_n_days(
        chain.P, initial_distribution(latest["weather_state"], STATES), 7
    )
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for index, state in enumerate(STATES):
        ax.plot(range(1, 8), distributions[:, index] * 100, marker="o", label=state)
    ax.set_xlabel("Days ahead")
    ax.set_ylabel("Probability (%)")
    ax.set_title("Seven-day Markov prediction")
    ax.legend()
    ax.grid(alpha=0.3)
    saved.append(_save(fig, directory, "prediction_n_day.png"))

    segments = build_segments(res["test_df"], res["discretizer"])
    if segments:
        segment = max(segments, key=lambda item: len(item["obs"]))
        count = min(60, len(segment["obs"]))
        observations = segment["obs"][-count:]
        truth = segment["states"][-count:]
        posterior = hmm.filtered_posteriors(observations)
        path, _ = hmm.decode(observations)

        fig, ax = plt.subplots(figsize=(9, 3))
        ax.stackplot(range(count), posterior.T * 100, labels=STATES)
        ax.set_ylabel("Posterior probability (%)")
        ax.set_xlabel("Day index in test window")
        ax.set_title("Forward posterior over hidden weather states")
        ax.legend(loc="upper right", fontsize=8, ncol=3)
        saved.append(_save(fig, directory, "forward_posterior.png"))

        fig, ax = plt.subplots(figsize=(9, 3))
        valid = truth >= 0
        ax.step(range(count), path, where="mid", label="Viterbi decoded")
        ax.plot(np.arange(count)[valid], truth[valid], "o", ms=3, label="Historical state")
        ax.set_yticks(range(len(STATES)), STATES)
        ax.set_xlabel("Day index in test window")
        ax.set_title("Viterbi decoding compared with historical states")
        ax.legend()
        saved.append(_save(fig, directory, "viterbi_decoding.png"))
    return saved
