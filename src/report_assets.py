"""Turn real results into LaTeX tables/macros (docs/report/generated/) used by main.tex."""
import json

from src.config import RESULTS_DIR, STATES
from src.data_collection import load_metadata
from src.evaluation import evaluate_models
from src.seasonal_analysis import compare_seasons

def _tex(text):
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def matrix_table(matrix, caption, label, percent=True, labels=STATES):
    rows = []
    for name, row in zip(labels, matrix):
        cells = " & ".join(f"{v * 100:.1f}\\%" if percent else f"{int(v)}" for v in row)
        rows.append(f"{name} & {cells} \\\\")
    return ("\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\\label{" + label + "}\n"
            "\\begin{tabular}{lccc}\n\\hline\n\\textbf{Today $\\backslash$ Tomorrow} & " + " & ".join(labels) +
            " \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")


def comparison_table(table):
    rows = [f"{_tex(row.Model)} & {row.Accuracy:.3f} & {row.Samples} \\\\"
            for row in table.itertuples()]
    return ("\\begin{table}[t]\n\\centering\n\\caption{Next-day accuracy on the chronological test set.}\\label{tab:comparison}\n"
            "\\begin{tabular}{lcc}\n\\hline\n\\textbf{Model} & Accuracy & $n$ \\\\\n\\hline\n"
            + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")


def build(df, directory, results=None, preprocessing_report=None):
    """Write generated/*.tex. Returns list of written file names."""
    directory.mkdir(parents=True, exist_ok=True)
    res = results or evaluate_models(df)
    comp = compare_seasons(df)
    files = {}
    files["markov_probs.tex"] = matrix_table(res["markov"].P, "Transition probability matrix $P$ (training period).", "tab:probs")
    files["season_monsoon.tex"] = matrix_table(comp["Monsoon"]["P"], "Monsoon (Jun--Sep) transition probabilities.", "tab:monsoon")
    files["season_winter.tex"] = matrix_table(comp["Winter"]["P"], "Winter (Dec--Feb) transition probabilities.", "tab:winter")
    files["comparison.tex"] = comparison_table(res["table"])
    files["season_summary.tex"] = "\\begin{itemize}\n" + "\n".join(
        f"\\item {_tex(l)}" for l in comp["summary"]) + "\n\\end{itemize}\n"
    rep = preprocessing_report
    if rep is None and (RESULTS_DIR / "preprocessing_report.json").exists():
        rep = json.loads((RESULTS_DIR / "preprocessing_report.json").read_text())
    valid = df["weather_state"].value_counts()
    macros = [
        f"\\newcommand{{\\NDays}}{{{len(df)}}}",
        f"\\newcommand{{\\FirstDate}}{{{df['date'].min():%Y-%m-%d}}}",
        f"\\newcommand{{\\LastDate}}{{{df['date'].max():%Y-%m-%d}}}",
        f"\\newcommand{{\\TrainPeriod}}{{{res['train_period'][0]} to {res['train_period'][1]}}}",
        f"\\newcommand{{\\TestPeriod}}{{{res['test_period'][0]} to {res['test_period'][1]}}}",
        f"\\newcommand{{\\NTrain}}{{{res['train_days']}}}",
        f"\\newcommand{{\\NTest}}{{{res['test_days']}}}",
        f"\\newcommand{{\\HumThr}}{{{res['humidity_thresholds'][0]:.1f}, {res['humidity_thresholds'][1]:.1f}}}",
        f"\\newcommand{{\\PresThr}}{{{res['pressure_thresholds'][0]:.1f}, {res['pressure_thresholds'][1]:.1f}}}",
    ]
    for s in STATES:
        macros.append(f"\\newcommand{{\\N{s}}}{{{int(valid.get(s, 0))}}}")
    if rep:
        macros.append(f"\\newcommand{{\\NExcluded}}{{{rep['state_classification']['excluded_days']}}}")
        macros.append(f"\\newcommand{{\\NMissingDays}}{{{rep['missing_calendar_days']}}}")
    meta = load_metadata() or {}
    macros += [f"\\newcommand{{\\DataProvider}}{{{_tex(meta.get('source', 'not recorded'))}}}",
               f"\\newcommand{{\\RetrievedOn}}{{{meta.get('retrieved_utc', 'not recorded')} UTC}}"]
    baseline = res["metrics"]["Same-as-today baseline"]["accuracy"]
    markov = res["metrics"]["Markov Chain"]["accuracy"]
    difference = (markov - baseline) * 100
    result_text = (
        f"On {res['metrics']['Markov Chain']['n']} shared next-day test cases, the Markov chain "
        f"achieved {markov:.1%} accuracy and the same-as-today baseline achieved {baseline:.1%} "
        f"({difference:+.1f} percentage points). These results describe this chronological test "
        "period and do not establish performance on future weather."
    )
    files["discussion.tex"] = _tex(result_text) + "\n"
    files["conclusion.tex"] = _tex(
        f"The Markov chain and same-as-today baseline achieved {markov:.1%} and {baseline:.1%} "
        "next-day accuracy, respectively. Predictions remain educational estimates, not official forecasts."
    ) + "\n"
    files["macros.tex"] = "\n".join(macros) + "\n"
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8")
    return list(files)
