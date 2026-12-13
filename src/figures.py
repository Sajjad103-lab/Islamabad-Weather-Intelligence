"""Save every figure used by the report and slides into outputs/figures (from real results)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import FIGURES_DIR, STATES, TRAIN_RATIO
from src.evaluation import evaluate_models
from src.hmm.observations import observation_names
from src.markov.steady_state import steady_state_distribution
from src.seasonal_analysis import compare_seasons
from src.evaluation import build_segments
from src.markov.prediction import initial_distribution, predict_n_days
from src.visualization import plot_matrix_heatmap, plot_state_diagram


def _save(fig, directory, name):
    path = directory / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all(df, directory=FIGURES_DIR, results=None):
    """Create all figures; returns list of saved paths."""
    directory.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in ("temp_mean", "temp_max", "temp_min", "precipitation"):   # optional columns of imported CSVs
        if col not in df:
            df[col] = float("nan")
    res = results or evaluate_models(df)
    saved = []
    chain = res["markov"]
    saved.append(_save(plot_matrix_heatmap(chain.counts, "Transition counts (train)"), directory, "markov_counts.png"))
    saved.append(_save(plot_matrix_heatmap(chain.P, "Transition probabilities (train)", percent=True), directory, "markov_probabilities.png"))
    saved.append(_save(plot_state_diagram(chain.P, "Markov chain state diagram (train)"), directory, "markov_state_diagram.png"))

    pi, ok, _ = steady_state_distribution(chain.P, lazy=False)
    if not ok:
        pi, ok, _ = steady_state_distribution(chain.P, lazy=True)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(STATES, pi * 100, color=["#f5b335", "#8da2b8", "#3d8bfd"]); ax.set_ylabel("%"); ax.set_title("Steady-state distribution")
    saved.append(_save(fig, directory, "steady_state.png"))

    hmm = res["hmm"]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    sns.heatmap(hmm.B, annot=True, fmt=".2f", cmap="Blues", cbar=False, yticklabels=STATES,
                xticklabels=[n.replace(" humidity + ", "\n").replace(" pressure", "") for n in observation_names()], ax=ax)
    ax.set_title("HMM emission matrix B (rows: hidden state)")
    saved.append(_save(fig, directory, "hmm_emission.png"))
    saved.append(_save(plot_matrix_heatmap(hmm.A, "HMM transition matrix A", percent=True), directory, "hmm_transition.png"))

    comp = compare_seasons(df)
    for season in ("Monsoon", "Winter"):
        saved.append(_save(plot_matrix_heatmap(comp[season]["P"], f"{season} transition probabilities", percent=True),
                           directory, f"seasonal_{season.lower()}_matrix.png"))
        saved.append(_save(plot_state_diagram(comp[season]["P"], f"{season} state diagram"),
                           directory, f"seasonal_{season.lower()}_diagram.png"))

    for name, m in res["metrics"].items():
        slug = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
        saved.append(_save(plot_matrix_heatmap(m["confusion_matrix"], f"Confusion: {name}", labels=STATES),
                           directory, f"confusion_{slug}.png"))

    table = res["table"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(table["Model"], table["Accuracy"], color=["#3d8bfd" if t == "Next-day forecast" else "#38d6f5" for t in table["Task"]])
    ax.set_xlim(0, 1); ax.set_xlabel("Accuracy"); ax.invert_yaxis(); ax.set_title("Accuracy by model (test period)")
    for y, v in enumerate(table["Accuracy"]):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center")
    saved.append(_save(fig, directory, "accuracy_comparison.png"))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, name in zip(axes, ["Same-as-today baseline", "Markov Chain", "HMM (next-day)"]):
        res["metrics"][name]["per_class"][["precision", "recall", "f1"]].plot.bar(ax=ax, legend=False)
        ax.set_title(name, fontsize=9); ax.set_ylim(0, 1); ax.tick_params(axis="x", rotation=0)
    axes[0].legend(loc="upper left", fontsize=8)
    saved.append(_save(fig, directory, "per_class_performance.png"))

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(df["date"], df["humidity_mean"], lw=0.6, label="Humidity (%)")
    ax.set_ylabel("Humidity (%)"); ax2 = ax.twinx()
    ax2.plot(df["date"], df["pressure_mean"], lw=0.6, color="tab:red", label="Pressure (hPa)"); ax2.set_ylabel("Pressure (hPa)")
    ax.set_title("Daily mean humidity and surface pressure")
    saved.append(_save(fig, directory, "humidity_pressure.png"))

    # ---- historical charts from the real dataset
    def line(col, ylabel, name, title, color="tab:blue"):
        fig, ax = plt.subplots(figsize=(9, 2.8)); ax.plot(df["date"], df[col], lw=0.6, color=color)
        ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=0.3)
        saved.append(_save(fig, directory, name))
    if df[["temp_max", "temp_mean", "temp_min"]].notna().any().any():
        fig, ax = plt.subplots(figsize=(9, 2.8))
        for col, lab, c in [("temp_max", "Max", "tab:red"), ("temp_mean", "Mean", "black"), ("temp_min", "Min", "tab:blue")]:
            if df[col].notna().any():
                ax.plot(df["date"], df[col], lw=0.5, label=lab, color=c)
        ax.set_ylabel("deg C"); ax.set_title("Daily temperature"); ax.legend(ncol=3, fontsize=8); ax.grid(alpha=0.3)
        saved.append(_save(fig, directory, "historical_temperature.png"))
    if df["precipitation"].notna().any():
        fig, ax = plt.subplots(figsize=(9, 2.8))
        ax.bar(df["date"], df["precipitation"].fillna(0), width=1.0, color="tab:blue")
        ax.set_ylabel("mm"); ax.set_title("Daily precipitation")
        saved.append(_save(fig, directory, "historical_precipitation.png"))
    line("humidity_mean", "%", "historical_humidity.png", "Daily mean relative humidity")
    line("pressure_mean", "hPa", "historical_pressure.png", "Daily mean surface pressure", "tab:red")
    counts = df["weather_state"].value_counts().reindex(STATES, fill_value=0)
    fig, ax = plt.subplots(figsize=(4.5, 3)); ax.bar(STATES, counts.values, color=["#f5b335", "#8da2b8", "#3d8bfd"])
    for i, v in enumerate(counts.values): ax.text(i, v, f"{v / counts.sum():.0%}", ha="center", va="bottom")
    ax.set_ylabel("Days"); ax.set_title("Weather-state distribution")
    saved.append(_save(fig, directory, "state_distribution.png"))

    # ---- prediction charts (Markov chain trained on the training period, start = last observed day)
    last = df.dropna(subset=["weather_state"]).iloc[-1]
    s0 = initial_distribution(last["weather_state"], STATES)
    dist = predict_n_days(chain.P, s0, 7)
    fig, ax = plt.subplots(figsize=(4.5, 3)); ax.bar(STATES, dist[0] * 100, color=["#f5b335", "#8da2b8", "#3d8bfd"])
    ax.set_ylabel("Probability (%)"); ax.set_title(f"Next day after {last['date']:%d %b %Y} ({last['weather_state']})")
    saved.append(_save(fig, directory, "prediction_next_day.png"))
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for i, st_ in enumerate(STATES):
        ax.plot(range(1, 8), dist[:, i] * 100, marker="o", label=st_, color=["#f5b335", "#8da2b8", "#3d8bfd"][i])
    ax.set_xlabel("Days ahead"); ax.set_ylabel("Probability (%)"); ax.set_title("7-day Markov prediction"); ax.legend(); ax.grid(alpha=0.3)
    saved.append(_save(fig, directory, "prediction_n_day.png"))

    # ---- Forward / Viterbi visualisation on the last (up to) 60 days of the test period
    disc = res["discretizer"]
    seg = max(build_segments(res["test_df"], disc), key=lambda x: len(x["obs"]))
    k = min(60, len(seg["obs"])); obs, truth = seg["obs"][-k:], seg["states"][-k:]
    alpha = hmm.filtered_posteriors(obs); path, vit_logp = hmm.decode(obs); loglik = hmm.log_likelihood(obs)
    colors = ["#f5b335", "#8da2b8", "#3d8bfd"]
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.stackplot(range(k), alpha.T * 100, labels=STATES, colors=colors)
    ax.set_ylabel("Posterior (%)"); ax.set_xlabel("Day index in window"); ax.legend(loc="upper right", fontsize=7, ncol=3)
    ax.set_title(f"Forward algorithm: filtered posterior P(state | observations so far); log-likelihood {loglik:.1f}")
    saved.append(_save(fig, directory, "forward_posterior.png"))
    fig, ax = plt.subplots(figsize=(9, 2.8))
    valid = truth >= 0
    ax.step(range(k), path, where="mid", label="Viterbi decoded", color="tab:blue")
    ax.plot(np.arange(k)[valid], truth[valid], "o", ms=3, color="black", label="Actual label")
    ax.set_yticks(range(3)); ax.set_yticklabels(STATES); ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Viterbi decoding vs actual states (log path probability {vit_logp:.1f})"); ax.set_xlabel("Day index in window")
    saved.append(_save(fig, directory, "viterbi_decoding.png"))

    # ---- seasonal comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    width = 0.38; x = np.arange(3)
    axes[0].bar(x - width / 2, comp["Monsoon"]["distribution"] * 100, width, label="Monsoon")
    axes[0].bar(x + width / 2, comp["Winter"]["distribution"] * 100, width, label="Winter")
    axes[0].set_xticks(x); axes[0].set_xticklabels(STATES); axes[0].set_ylabel("% of days"); axes[0].set_title("State distribution"); axes[0].legend()
    axes[1].bar(x - width / 2, np.diag(comp["Monsoon"]["P"]) * 100, width, label="Monsoon")
    axes[1].bar(x + width / 2, np.diag(comp["Winter"]["P"]) * 100, width, label="Winter")
    axes[1].set_xticks(x); axes[1].set_xticklabels(STATES); axes[1].set_ylabel("P(stay) %"); axes[1].set_title("Persistence"); axes[1].legend()
    saved.append(_save(fig, directory, "seasonal_comparison.png"))
    return saved
